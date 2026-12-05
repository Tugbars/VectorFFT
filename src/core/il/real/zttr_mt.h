/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file zttr_mt.h
 * @brief The real ZTURN-T on several threads: the threaded run of ZTURN-T, with the fold still
 *        inside its stages.
 *
 * The real ZTURN-T is ZTURN-T at M = N/2, with the fold of a real transform inside its last
 * forward stage (the kernel tlfhc) and inside its first backward stage (the kernel t0h).
 * Every stage between is a stage of ZTURN-T, and the threaded run of ZTURN-T
 * (il/rank1/ztt_mt.h) already cuts those by their units: columns (the first stage, and the
 * last backward stage), groups (a middle stage) and tiles (the tiled stages). The two
 * kernels with the fold are loops over the same columns, so they take a range in the same
 * way:
 * @verbatim
 *   tlfhc  the steps k of [0, L/2), VFFT_ZTTR_VW columns each. The run stays in the
 *          destination plane, without a scratch, where the input of the stage is split
 *          blocks and its output is interleaved pairs. The block at the boundary of two
 *          ranges is read by both neighbours and overwritten by both, so each boundary
 *          block is copied before the workers start: one range takes the copy as its
 *          carry, and the other as its last partner block. The centre column, which the
 *          kernel treats apart, is computed before the workers start, and stored after
 *          they join
 *   t0h    the steps k of [0, ncol/2), VFFT_ZTTR_VW/2 columns each. The input is only
 *          read, and every step writes blocks of its own; the centre column comes after
 *          the join
 * @endverbatim
 * The two forms are those of ZTURN-T: 1 blocks (every stage is cut by its units, one hand-out
 * to the thread pool for each stage), and 2 tiles (one worker runs all the tiled stages of a
 * tile). The form is raced for the plan, and recorded for each thread count (eng=zttr ...
 * mt=); this file is the execute only. There is no separate fold pass, and no hand-out for
 * one: the threaded form of zr2c pays for both.
 *
 * Only vfft.c includes this file, after il/rank1/ztt_mt.h: the state of the thread pool
 * belongs to one translation unit. It runs on the calling thread of a plan with more than one
 * thread, never from a worker: the thread pool does not nest.
 */
#ifndef VFFT_ZTTR_MT_H
#define VFFT_ZTTR_MT_H

#include "zttr.h"
#include "il/rank1/ztt_mt.h"

extern long _vfft_zttr_mt_count; //!< defined in vfft.c: counts the threaded runs

#if defined(__AVX2__)
//! The work of one worker: one call of a kernel with the fold, on a range of steps.
typedef struct { _zttr_job_fn fn; _zttr_job_t jb; const double *a; double *b; } _zttr_mt_arg;
//! Runs the work of one worker; an empty range does nothing.
static void _zttr_mt_tramp(void *v)
{
    _zttr_mt_arg *w = (_zttr_mt_arg *)v;
    if (w->jb.lo < w->jb.hi)
        _zttr_call_job(w->fn, &w->jb, w->a, w->b);
}

/*! Sets the threaded form of the plan for T threads. Returns 0, with no form set, when T is
 *  below 2, when the last forward stage is not the kernel tlfhc (which alone takes a range),
 *  or when the form by tiles has fewer than two tiles. */
static inline int vfft_zttr_mt_bind(vfft_zttr_plan_t *p, int T, int arm)
{
    const vfft_ztt_plan_t *zt = p->zt;
    p->mt = 0; p->mt_t = 0;
    if (T < 2 || arm < 1 || arm > 2 || p->blocked != 2) return 0;
    if (arm == 2 && (zt->tile == 0 || (size_t)p->M / zt->tile < 2)) return 0;
    p->mt = arm;
    p->mt_t = T;
    return 1;
}

/*! The threaded execute, from in to out through the plane W, as _zttr_run_fwd and
 *  _zttr_run_bwd. Returns 1 when it ran threaded, and 0 when the caller has to run serial: no
 *  form is set, or the thread pool gives fewer threads than the form was raced for. */
static inline int vfft_zttr_execute_mt(const vfft_zttr_plan_t *p, const double *in, double *W, double *out, int bwd)
{
    const vfft_ztt_plan_t *zt = p->zt;
    const int T = thread_pool_workers_for(p->mt_t), nf = zt->nf;
    const size_t M = (size_t)p->M, tile = zt->tile;
    const double *tw = bwd ? zt->twb : zt->tw;
    const vfft_ztt_kfn *st = bwd ? zt->st_bwd : zt->st_fwd;
    _zttr_mt_arg a[THREAD_POOL_MAX_DISPATCH];
    //! The copies of the boundary blocks: at most 8 legs, of one block each.
    double snapL[THREAD_POOL_MAX_DISPATCH][8 * VFFT_ZTTR_REC], snapH[THREAD_POOL_MAX_DISPATCH][8 * VFFT_ZTTR_REC];
    int s, w;
    if (p->mt <= 0 || T < 2 || T != p->mt_t || p->blocked != 2) return 0;
    if (p->mt == 2 && (tile == 0 || M / tile < 2)) return 0;
    if (!bwd)
        _ztt_mt_columns(T, st[0], in, W, 0, 0, 0, 0, (size_t)zt->ncol, 0, (size_t)zt->ncol, zt->rb);
    else
    {
        /* The first backward stage, with the fold: ranges of steps, each half a vector of
         * columns; and then the centre column. */
        enum { HV = VFFT_ZTTR_VW / 2 };
        const _zttr_job_fn fn = _zttr_t0h_fn(zt->chain[0]);
        const long np = (long)(zt->ncol / 2) / HV; //! the steps of HV columns over [0, ncol/2)
        for (w = 0; w < T; w++)
        {
            a[w].fn = fn; a[w].a = in; a[w].b = W;
            a[w].jb.p = p; a[w].jb.mode = 0; a[w].jb.cen = NULL; a[w].jb.carry = NULL; a[w].jb.edge = NULL;
            a[w].jb.lo = HV * (np * w / T); a[w].jb.hi = HV * (np * (w + 1) / T);
        }
        thread_pool_run(T, _zttr_mt_tramp, a, sizeof a[0]);
        {
            const _zttr_job_t jc = { p, 0, 0, 2, NULL, NULL, NULL };
            _zttr_call_job(fn, &jc, in, W);
        }
    }
    if (p->mt == 2)
        _ztt_mt_tiles(T, zt, 1, tw, W, 0, 0, bwd, M / tile);
    for (s = 1; s < nf - 1; s++)
    {
        const size_t RL = (size_t)zt->L[s] * (size_t)zt->chain[s];
        if (p->mt == 1 || tile % RL)
            _ztt_mt_groups(T, st[s], W, 2 * RL, tw + zt->twoff[s], (size_t)zt->L[s], (size_t)zt->Gs[s], (size_t)zt->L[s]);
    }
    /* The last forward stage, with the fold: the centre column first; then ranges of steps of
     * VFFT_ZTTR_VW columns; and the store of the centre column last. */
    if (!bwd)
    {
        const _zttr_job_fn fn = p->R == 4 ? _zttr_tlfhc4 : _zttr_tlfhc8;
        const long nq = (p->L / 2) / VFFT_ZTTR_VW;
        double cen[16];
        {
            const _zttr_job_t jc = { p, 0, 0, 1, cen, NULL, NULL };
            _zttr_call_job(fn, &jc, W, out);
        }
        for (w = 0; w < T; w++)
        {
            a[w].fn = fn; a[w].a = W; a[w].b = out;
            const long lo = VFFT_ZTTR_VW * (nq * w / T), hi = VFFT_ZTTR_VW * (nq * (w + 1) / T);
            a[w].jb.p = p; a[w].jb.mode = 0; a[w].jb.cen = cen; a[w].jb.carry = NULL; a[w].jb.edge = NULL;
            a[w].jb.lo = lo; a[w].jb.hi = hi;
            //! The two boundary blocks are copied as they are, before any worker stores.
            if (lo < hi)
            {
                for (int r = 0; r < p->R; r++)
                {
                    if (lo > 0) memcpy(snapL[w] + VFFT_ZTTR_REC * r, W + 2 * ((size_t)r * (size_t)p->L + (size_t)(p->L - lo)), VFFT_ZTTR_REC * sizeof(double));
                    if (2 * hi != p->L) memcpy(snapH[w] + VFFT_ZTTR_REC * r, W + 2 * ((size_t)r * (size_t)p->L + (size_t)(p->L - hi)), VFFT_ZTTR_REC * sizeof(double));
                }
                if (lo > 0) a[w].jb.carry = snapL[w];
                if (2 * hi != p->L) a[w].jb.edge = snapH[w];
            }
        }
        thread_pool_run(T, _zttr_mt_tramp, a, sizeof a[0]);
        for (int r = 0; r < p->R; r++)
        {
            double *o = out + 2 * ((size_t)r * (size_t)p->L + (size_t)(p->L / 2));
            o[0] = cen[2 * r];
            o[1] = cen[2 * r + 1];
        }
    }
    else
    {
        //! The last backward stage is that of ZTURN-T, cut by columns.
        const size_t L = (size_t)zt->L[nf - 1];
        const int Rl = zt->chain[nf - 1];
        const vfft_ztt_kfn last = (W != out && zt->tl_bwd_plane) ? zt->tl_bwd_plane : st[nf - 1];
        _ztt_mt_columns(T, last, W, out, 1, tw + zt->twoff[nf - 1], 0, (Rl - 1) * 8, L, L, L, 0);
    }
    _vfft_zttr_mt_count++;
    return 1;
}
#else
static inline int vfft_zttr_mt_bind(vfft_zttr_plan_t *p, int T, int arm) { (void)T; (void)arm; p->mt = 0; p->mt_t = 0; return 0; }
static inline int vfft_zttr_execute_mt(const vfft_zttr_plan_t *p, const double *in, double *W, double *out, int bwd)
{ (void)p; (void)in; (void)W; (void)out; (void)bwd; return 0; }
#endif

#endif // VFFT_ZTTR_MT_H
