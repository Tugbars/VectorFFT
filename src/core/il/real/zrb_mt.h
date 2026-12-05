/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file zrb_mt.h
 * @brief The real Bluestein on several threads (il/real/zrb.h).
 *
 * One transform of the real Bluestein is a convolution of length M between two edge passes.
 * On several threads, the inner ZTURN-T runs its own threaded run (il/rank1/ztt_mt.h: 1
 * blocks, 2 tiles; the form is that of the plan), and the passes around it are cut into
 * ranges on the same thread pool, one hand-out each:
 * @verbatim
 *   R2C   the product with the chirp at the input, with the zero padding; the pointwise
 *         product, over M; the product with the chirp at the output, for the bins 0 .. h
 *   C2R   the spread of the half spectrum, with the zero padding; the pointwise product;
 *         the store of the N real samples
 * @endverbatim
 * The edge kernels are vectorized (four reals, or two complex values, in a step, with a
 * scalar tail), so every cut lies on a step of theirs: each element goes through the code
 * that the serial run gives it, and the threaded output equals that of the serial plan bit
 * for bit. An inner four-step that was built for T threads threads itself, and the passes
 * are cut over that T. A plan with any other inner transform has no threaded form. One
 * transform only: a lane-major batch does not run through this file.
 *
 * The create of an odd length records the form for each thread count (il/real/odd_build.h:
 * eng=zrb ... mt=); this file is the execute only. Only vfft.c includes it, after
 * il/rank1/ztt_mt.h. It runs on the calling thread of a plan with more than one thread,
 * never from a worker: the thread pool does not nest.
 */
#ifndef VFFT_ZRB_MT_H
#define VFFT_ZRB_MT_H

#include "zrb.h"
#include "il/rank1/ztt_mt.h"

extern long _vfft_zrb_mt_count; //!< defined in vfft.c: counts the threaded runs

/*! Sets the threaded form of the plan for T threads. With an inner ZTURN-T: its form, 1 blocks
 *  or 2 tiles. With an inner four-step that was built for T threads: 1, its own threaded
 *  run, with the passes cut over T, as in il/rank1/il_prime_mt.h. Returns 0, with no form
 *  set, when the form is refused: the plan then runs serial. */
static inline int vfft_zrb_mt_bind(vfft_zrb_plan_t *p, int T, int arm)
{
    p->mt = 0;
    p->mt_t = 0;
    //! The four-step threads itself, at the T that it was built for; its one form cuts the passes.
    if (p->inner.fs)
    {
        if (arm < 1 || T < 2 || p->inner.fs_t != T)
            return 0;
        p->mt = 1;
        p->mt_t = T;
        return 1;
    }
    if (!p->inner.pt)
        return 0;
    if (!vfft_ztt_mt_bind(p->inner.pt, T, arm))
        return 0;
    p->mt = arm;
    p->mt_t = T;
    return 1;
}

//! The ranges of one worker in one pass.
typedef struct
{
    int pass;        //!< 0 R2C input, 1 product, 2 R2C output, 3 C2R input, 4 C2R output
    const vfft_zrb_plan_t *p;
    const double *in, *k;
    double *out;
    size_t lo, hi;   //!< the range of the edge pass
    size_t zlo, zhi; //!< the range of the zero padding (passes 0 and 3)
} _zrb_mt_arg;
//! Runs the ranges of one worker.
static void _zrb_mt_tramp(void *v)
{
    const _zrb_mt_arg *a = (const _zrb_mt_arg *)v;
    const vfft_zrb_plan_t *p = a->p;
    double *za = p->za;
    size_t k;
    switch (a->pass)
    {
    case 0:
        if (a->lo < a->hi) _zrb_chirp_in(a->in + a->lo, p->c + 2 * a->lo, za + 2 * a->lo, (int)(a->hi - a->lo));
        break;
    case 1:
        if (a->lo < a->hi) _zrb_cmul(p->zb + 2 * a->lo, a->k + 2 * a->lo, (int)(a->hi - a->lo));
        break;
    case 2:
        if (a->lo < a->hi) _zrb_cmul_out(za + 2 * a->lo, p->c + 2 * a->lo, a->out + 2 * a->lo, (int)(a->hi - a->lo));
        break;
    case 3:
        //! g[k] conj(c[k]), with g[k] = 2 X[k]; bin 0 is taken as real.
        for (k = a->lo; k < a->hi; k++)
        {
            if (k == 0) { za[0] = a->in[0]; za[1] = 0.0; continue; }
            {
                const double gr = 2.0 * a->in[2 * k], gi = 2.0 * a->in[2 * k + 1], cr = p->c[2 * k], ci = p->c[2 * k + 1];
                za[2 * k] = gr * cr + gi * ci;
                za[2 * k + 1] = gi * cr - gr * ci;
            }
        }
        break;
    default:
        if (a->lo < a->hi) _zrb_real_out(za + 2 * a->lo, p->c + 2 * a->lo, a->out + a->lo, (int)(a->hi - a->lo));
        break;
    }
    if ((a->pass == 0 || a->pass == 3) && a->zlo < a->zhi)
        memset(za + 2 * a->zlo, 0, 2 * (a->zhi - a->zlo) * sizeof(double));
}
/*! Hands out one pass: the edge over [0, n), cut at multiples of `step`; and, in the passes 0
 *  and 3, the zero padding over [z0, z1), cut evenly. */
static void _zrb_mt_pass(int T, const _zrb_mt_arg *proto, size_t n, size_t step, size_t z0, size_t z1)
{
    _zrb_mt_arg a[THREAD_POOL_MAX_DISPATCH];
    int w;
    for (w = 0; w < T; w++)
    {
        a[w] = *proto;
        a[w].lo = (n * (size_t)w / (size_t)T) / step * step;
        a[w].hi = (w == T - 1) ? n : (n * (size_t)(w + 1) / (size_t)T) / step * step;
        a[w].zlo = z0 + (z1 - z0) * (size_t)w / (size_t)T;
        a[w].zhi = z0 + (z1 - z0) * (size_t)(w + 1) / (size_t)T;
    }
    thread_pool_run(T, _zrb_mt_tramp, a, sizeof a[0]);
}
/*! Runs the inner transform: the threaded run of ZTURN-T. An inner four-step that was built
 *  for T threads threads itself, through the serial call. */
static inline void _zrb_mt_inner(const vfft_zrb_plan_t *p, const double *zi, double *zo, int bwd)
{
    if (p->inner.pt && vfft_ztt_execute_mt(p->inner.pt, zi, zo, bwd))
        return;
    if (bwd) _ilprime_inner_bwd(&p->inner, zi, zo);
    else     _ilprime_inner_fwd(&p->inner, zi, zo);
}

/*! The threaded execute. Returns 1 when it ran threaded, and 0 when the caller has to run
 *  serial: no form is set, the inner transform has none, T is below 2, or the thread pool
 *  gives fewer threads than the form was set for. in == out is allowed in both directions,
 *  as in the serial run. */
static inline int vfft_zrb_execute_mt(const vfft_zrb_plan_t *p, const double *in, double *out, int c2r)
{
    const int T = thread_pool_workers_for(p->mt_t);
    const size_t N = (size_t)p->N, M = (size_t)p->M, h = (size_t)p->h;
    _zrb_mt_arg a;
    if (p->mt <= 0 || T < 2 || T != p->mt_t || (!p->inner.pt && !p->inner.fs))
        return 0;
    memset(&a, 0, sizeof a);
    a.p = p;
    a.in = in;
    a.out = out;
    if (!c2r)
    {
        a.k = p->kf;
        a.pass = 0; _zrb_mt_pass(T, &a, N, 4, N, M);
        _zrb_mt_inner(p, p->za, p->zb, 0);
        a.pass = 1; _zrb_mt_pass(T, &a, M, 2, 0, 0);
        _zrb_mt_inner(p, p->zb, p->za, 1);
        a.pass = 2; _zrb_mt_pass(T, &a, h + 1, 2, 0, 0);
    }
    else
    {
        a.k = p->kb;
        a.pass = 3; _zrb_mt_pass(T, &a, h + 1, 1, h + 1, M);
        _zrb_mt_inner(p, p->za, p->zb, 0);
        a.pass = 1; _zrb_mt_pass(T, &a, M, 2, 0, 0);
        _zrb_mt_inner(p, p->zb, p->za, 1);
        a.pass = 4; _zrb_mt_pass(T, &a, N, 4, 0, 0);
    }
    _vfft_zrb_mt_count++;
    return 1;
}

#endif // VFFT_ZRB_MT_H
