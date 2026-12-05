/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file zrf_mt.h
 * @brief The real flat chain on several threads: the threaded tiles of the flat chain
 *        (il/rank1/il_flatdit_mt.h) on the levels of the real engine, in two forms.
 *
 * Every cut only limits a loop: the kernels, the tables and the order inside an element are
 * the same, so the threaded output equals that of the serial plan bit for bit. The units of
 * a level:
 * @verbatim
 *   the first stage  by ranges of columns, in whole vectors. The complex digits of a range
 *                    go to their own columns of the blocks 1 .. h. Its real run of digit 0
 *                    cannot take the same shift of the pointer (one double for a column,
 *                    against two), so it goes into the unused half of block 0, at twice
 *                    the start of the range, and is moved together after the join (N/R0
 *                    doubles, serial). C2R spreads the run in the same way before its
 *                    first stage
 *   a wide stage     by ranges of columns of every block at once: the twiddles of a stage
 *                    are constant along the run of a block
 *   the tiles        by ranges of the order of the walk (il/real/zrf.h: ascending
 *                    min(Q, P - Q)). A contiguous range of the walk of a level has a
 *                    contiguous set of the output residues of that level, so the last
 *                    stages of the workers write separate lines of the half spectrum
 * @endverbatim
 * The two forms are raced at the thread count of the plan, and recorded on the row of the
 * threaded plan (eng=zrf ... mt=1|2):
 * @verbatim
 *   1  first level  the units of the first level are cut. The levels under it (the real
 *                   run of N/R0: 1/R0 of the work) run serial on the calling thread,
 *                   inside the hand-out of the tiles, and that thread takes that much
 *                   less of the tiles. One hand-out for the first stage, one for each
 *                   wide stage, and one for the tiles
 *   2  levels       every level that has a tile for each worker is cut: the first stages
 *                   level by level; the wide calls of one index of every level in one
 *                   hand-out; and then one hand-out of the tiles over the walks of all
 *                   those levels, with the ranges balanced by the work of the tiles. The
 *                   small levels and the one-kernel transform run serial on worker 0,
 *                   and are counted as its work. More hand-outs, and no serial run that
 *                   the other workers wait for
 * @endverbatim
 * Why two forms. Under the first, the calling thread also runs the serial levels, and can
 * take longer than the others; under the second, the extra hand-outs cost time. Which wins
 * differs between R2C and C2R at the same length, so the race decides.
 *
 * This file is the execute only. Only vfft.c includes it, after il/real/zrf.h and the thread
 * pool, whose state belongs to one translation unit. It runs on the calling thread of a plan
 * with more than one thread, never from a worker: the thread pool does not nest.
 */
#ifndef VFFT_ZRF_MT_H
#define VFFT_ZRF_MT_H

#include "zrf.h"

extern long _vfft_zrf_mt_count; //!< defined in vfft.c: counts the threaded runs

#if defined(__AVX2__)
//! The work of one worker in one hand-out.
typedef struct {
    const vfft_zrf_plan_t *p;
    const _zrf_level_t *lv;      //!< kinds 0, 1: the level; kind 2, form 1: the first level
    const double *in;            //!< the first stage's input (R2C), or the half spectrum (C2R)
    double *out;                 //!< the half spectrum (R2C), or the first stage's output (C2R)
    const vfft_ilfd_call_t *rec; //!< kind 1: the wide call
    size_t lo, hi;               //!< kinds 0, 1: columns; kind 2, form 1: the range of the walk
    const size_t *tlo, *thi;     //!< kind 2, form 2: the range of this worker in each level
    //! kind: 0 the first stage, 1 a wide stage, 2 the tiles. deep: it runs the serial levels too.
    int kind, bwd, deep, arm;
} _zrf_mt_arg;

//! Runs the serial levels and the one-kernel transform, forward, from the real run of level j0 - 1.
static inline void _zrf_serial_tail_fwd(const vfft_zrf_plan_t *p, int j0, double *out)
{
    const double *src = p->lv[j0 - 1].plane;
    int j;
    for (j = j0; j < p->J; j++)
    {
        const _zrf_level_t *lv = &p->lv[j];
        lv->lf(src, NULL, lv->plane, NULL, NULL, NULL, lv->D, 0, lv->D, 0, lv->D);
        _zrf_level_fwd(lv, out);
        src = lv->plane;
    }
    p->mf(src, NULL, out, NULL, NULL, NULL, 1, 0, p->MJ, 0, 1);
}
//! The same backward, down to the real run of level j0 - 1.
static inline void _zrf_serial_tail_bwd(const vfft_zrf_plan_t *p, int j0, const double *in)
{
    int j;
    p->mb(in, NULL, p->lv[p->J - 1].plane, NULL, NULL, NULL, p->MJ, 0, 1, 0, 1);
    for (j = p->J - 1; j >= j0; j--)
    {
        const _zrf_level_t *lv = &p->lv[j];
        _zrf_level_bwd(lv, in);
        lv->lb(lv->plane, NULL, p->lv[j - 1].plane, NULL, NULL, NULL, lv->D, 0, lv->D, 0, lv->D);
    }
}

//! Runs the tiles at the entries [k0, k1) of the walk of one level, in one direction.
static inline void _zrf_mt_tiles_run(const _zrf_level_t *lv, const double *in, double *out, size_t k0, size_t k1,
                                     int bwd)
{
    if (!bwd) _zrf_tiles_fwd(lv, out, k0, k1);
    else _zrf_tiles_bwd(lv, in, k0, k1);
}

//! Runs the work of one worker.
static void _zrf_mt_tramp(void *v)
{
    const _zrf_mt_arg *a = (const _zrf_mt_arg *)v;
    const _zrf_level_t *lv = a->lv;
    if (a->kind == 0)
    {
        if (a->lo >= a->hi) return;
        if (!a->bwd) lv->lf(a->in + a->lo, NULL, lv->plane + 2 * a->lo, NULL, NULL, NULL, lv->D, 0, lv->D, 0, a->hi - a->lo);
        else lv->lb(lv->plane + 2 * a->lo, NULL, a->out + a->lo, NULL, NULL, NULL, lv->D, 0, lv->D, 0, a->hi - a->lo);
        return;
    }
    if (a->kind == 1)
    {
        vfft_ilfd_call_t c;
        if (a->lo >= a->hi) return;
        c = *a->rec;
        c.count = a->hi - a->lo;
        _ilfd_call(lv->fd, &c, 1, lv->plane + 2 * a->lo, lv->plane + 2 * a->lo);
        return;
    }
    {
        const vfft_zrf_plan_t *p = a->p;
        const int j0 = a->arm == 2 ? p->mt_lv : 1; //! the first serial level
        int j;
        if (a->deep && a->bwd) _zrf_serial_tail_bwd(p, j0, a->in);
        if (a->arm == 2)
            for (j = 0; j < p->mt_lv; j++)
                _zrf_mt_tiles_run(&p->lv[j], a->in, a->out, a->tlo[j], a->thi[j], a->bwd);
        else
            _zrf_mt_tiles_run(lv, a->in, a->out, a->lo, a->hi, a->bwd);
        if (a->deep && !a->bwd) _zrf_serial_tail_fwd(p, j0, a->out);
    }
}

//! Tells whether a level can run threaded: it has tiles, and a tile or more for each worker.
static inline int _zrf_mt_level_ok(const _zrf_level_t *lv, int T)
{
    return lv->tw && lv->t1 - lv->t0 >= (size_t)T;
}

/*! Sets the threaded form of the plan for T threads. Form 1 needs a first level with two tiles
 *  or more. Form 2 needs a first level with a tile for each worker; it cuts the range of the
 *  walk of each worker in each threaded level, balanced by the work of the tiles (the width
 *  of a tile times its stages), with the work of the serial levels counted for worker 0.
 *  Returns 0 when the form is refused. */
static inline int vfft_zrf_mt_bind(vfft_zrf_plan_t *p, int T, int arm)
{
    p->mt = 0; p->mt_t = 0; p->mt_lv = 0;
    if (T < 2 || T > THREAD_POOL_MAX_DISPATCH || arm < 1 || arm > 2 || !p->lv[0].tw) return 0;
    if (arm == 1)
    {
        if (p->lv[0].t1 - p->lv[0].t0 < 2) return 0;
        p->mt_lv = 1;
    }
    else
    {
        double wt[VFFT_ZRF_MAX_LV], W = 0, deep = 0, s0, rest;
        int j, w;
        if (!_zrf_mt_level_ok(&p->lv[0], T)) return 0;
        for (j = 0; j < p->J && _zrf_mt_level_ok(&p->lv[j], T); j++) p->mt_lv = j + 1;
        for (j = 0; j < p->mt_lv; j++)
        {
            const _zrf_level_t *lv = &p->lv[j];
            //! The work of one tile: its width times its stages.
            wt[j] = (double)lv->tw * (double)(lv->ns - lv->nwide);
            W += wt[j] * (double)(lv->t1 - lv->t0);
        }
        //! The work of the serial levels (first stage and stages), and of the one-kernel transform.
        for (j = p->mt_lv; j < p->J; j++)
            deep += (double)p->lv[j].Nj * (double)(p->lv[j].ns + 1) / 2.0;
        deep += (double)p->NJ * 4.0;
        s0 = (W + deep) / (double)T - deep;
        if (s0 < 0.0) s0 = 0.0;
        rest = W - s0;
        /* The walks of the threaded levels, one after another in the order of the levels, are
         * cut at the range [lo, hi) of each worker on the axis of the work. The cuts are then
         * made exact and contiguous. */
        for (w = 0; w < T; w++)
        {
            const double lo = w == 0 ? 0.0 : s0 + rest * (double)(w - 1) / (double)(T - 1);
            const double hi = w == 0 ? s0 : s0 + rest * (double)w / (double)(T - 1);
            double base = 0.0;
            for (j = 0; j < p->mt_lv; j++)
            {
                const _zrf_level_t *lv = &p->lv[j];
                const size_t nt = lv->t1 - lv->t0;
                const double top = base + wt[j] * (double)nt;
                const double a = lo > base ? lo : base, b = hi < top ? hi : top;
                size_t ka = 0, kb = 0;
                if (b > a)
                {
                    ka = (size_t)((a - base) / wt[j] + 0.5);
                    kb = (size_t)((b - base) / wt[j] + 0.5);
                    if (kb > nt) kb = nt;
                    if (ka > kb) ka = kb;
                }
                p->mt_lo[w][j] = ka; p->mt_hi[w][j] = kb;
                base = top;
            }
        }
        for (j = 0; j < p->mt_lv; j++)
        {
            size_t at = 0;
            for (w = 0; w < T; w++)
            {
                size_t kb = p->mt_hi[w][j];
                if (kb < at) kb = at;
                p->mt_lo[w][j] = at; p->mt_hi[w][j] = kb; at = kb;
            }
            p->mt_hi[T - 1][j] = p->lv[j].t1 - p->lv[j].t0;
        }
    }
    p->mt = arm;
    p->mt_t = T;
    return 1;
}

/*! Sets ranges of columns in whole vectors of VFFT_IL_VW, the wide iteration of the kernels:
 *  worker w takes [VW (q w / T), VW (q (w + 1) / T)), and the last worker the rest. So every
 *  range runs the vectors of the serial plan, and the threaded output has the same bits
 *  as the serial one. */
static inline void _zrf_mt_cols(_zrf_mt_arg *a, int T, size_t D)
{
    const size_t q = D / VFFT_IL_VW;
    int w;
    for (w = 0; w < T; w++)
    {
        a[w].lo = VFFT_IL_VW * (q * (size_t)w / (size_t)T);
        a[w].hi = (w == T - 1) ? D : VFFT_IL_VW * (q * (size_t)(w + 1) / (size_t)T);
    }
}

//! R2C: the first stage of one level, by ranges of columns; then the real run is moved together.
static inline void _zrf_mt_leaf_fwd(const _zrf_level_t *lv, const double *src, _zrf_mt_arg *a, int T)
{
    int w;
    for (w = 0; w < T; w++) { a[w].kind = 0; a[w].lv = lv; a[w].in = src; a[w].rec = NULL; }
    _zrf_mt_cols(a, T, lv->D);
    thread_pool_run(T, _zrf_mt_tramp, a, sizeof a[0]);
    for (w = 0; w < T; w++) //! ascending: no range lands on the source of a later one
        if (a[w].lo && a[w].hi > a[w].lo)
            memmove(lv->plane + a[w].lo, lv->plane + 2 * a[w].lo, (a[w].hi - a[w].lo) * sizeof(double));
}
//! C2R: the real run is spread, and then the first stage of one level runs by ranges of columns.
static inline void _zrf_mt_leaf_bwd(const _zrf_level_t *lv, double *dst, _zrf_mt_arg *a, int T)
{
    int w;
    for (w = 0; w < T; w++) { a[w].kind = 0; a[w].lv = lv; a[w].out = dst; a[w].rec = NULL; }
    _zrf_mt_cols(a, T, lv->D);
    for (w = T - 1; w >= 1; w--) //! descending: the mirror of the move above
        if (a[w].lo && a[w].hi > a[w].lo)
            memmove(lv->plane + 2 * a[w].lo, lv->plane + a[w].lo, (a[w].hi - a[w].lo) * sizeof(double));
    thread_pool_run(T, _zrf_mt_tramp, a, sizeof a[0]);
}
//! Hands out one wide call of one level, by ranges of columns.
static inline void _zrf_mt_wide(const _zrf_level_t *lv, const vfft_ilfd_call_t *rec, _zrf_mt_arg *a, int T)
{
    int w;
    for (w = 0; w < T; w++) { a[w].kind = 1; a[w].lv = lv; a[w].rec = rec; }
    _zrf_mt_cols(a, T, rec->count);
    thread_pool_run(T, _zrf_mt_tramp, a, sizeof a[0]);
}

/*! The threaded execute. Returns 1 when it ran threaded, and 0 when the caller has to run
 *  serial: no form is set, or the thread pool gives fewer threads than the count that the
 *  form was raced for. */
static inline int vfft_zrf_execute_mt(const vfft_zrf_plan_t *p, const double *in, double *out, int bwd)
{
    const int T = thread_pool_workers_for(p->mt_t);
    const _zrf_level_t *lv = &p->lv[0];
    _zrf_mt_arg a[THREAD_POOL_MAX_DISPATCH];
    const int nlv = p->mt == 2 ? p->mt_lv : 1;
    int w, j, i;
    if (p->mt <= 0 || T < 2 || T != p->mt_t || p->mt_lv < 1 || !lv->tw) return 0;
    for (w = 0; w < T; w++)
    {
        a[w].p = p; a[w].lv = lv; a[w].in = in; a[w].out = out; a[w].rec = NULL; a[w].bwd = bwd; a[w].deep = 0; a[w].arm = p->mt;
        a[w].tlo = p->mt_lo[w]; a[w].thi = p->mt_hi[w];
    }
    /* Form 1: worker 0 runs the serial levels (1/R0 of the work), and that much less of the
     * tiles; the others share the rest evenly. */
    if (p->mt == 1)
    {
        const size_t nt = lv->t1 - lv->t0;
        const double f = 1.0 / (double)lv->R, s0 = 1.0 / (double)T - f;
        const size_t n0 = s0 > 0.0 ? (size_t)((double)nt * s0 / (1.0 - f)) : 0, rest = nt - n0;
        for (w = 0; w < T; w++)
        {
            a[w].tlo = a[w].thi = NULL;
            if (w == 0) { a[w].lo = 0; a[w].hi = n0; }
            else { a[w].lo = n0 + rest * (size_t)(w - 1) / (size_t)(T - 1); a[w].hi = n0 + rest * (size_t)w / (size_t)(T - 1); }
        }
    }
    if (!bwd)
    {
        const double *src = in;
        _zrf_mt_arg b[THREAD_POOL_MAX_DISPATCH];
        memcpy(b, a, sizeof b);
        for (j = 0; j < nlv; j++) { _zrf_mt_leaf_fwd(&p->lv[j], src, b, T); src = p->lv[j].plane; }
        for (i = 0; ; i++)
        {
            int any = 0;
            for (j = 0; j < nlv; j++)
                if (i < p->lv[j].nwide) { _zrf_mt_wide(&p->lv[j], &p->lv[j].cf[i], b, T); any = 1; }
            if (!any) break;
        }
        for (w = 0; w < T; w++) { a[w].kind = 2; a[w].deep = (w == 0); }
        thread_pool_run(T, _zrf_mt_tramp, a, sizeof a[0]);
    }
    else
    {
        _zrf_mt_arg b[THREAD_POOL_MAX_DISPATCH];
        for (w = 0; w < T; w++) { a[w].kind = 2; a[w].deep = (w == 0); }
        thread_pool_run(T, _zrf_mt_tramp, a, sizeof a[0]);
        memcpy(b, a, sizeof b);
        for (w = 0; w < T; w++) b[w].deep = 0;
        //! In ct the transposed wide calls follow the tiled ones: index ntl + i.
        for (i = 0; ; i++)
        {
            int any = 0;
            for (j = 0; j < nlv; j++)
            {
                const _zrf_level_t *l2 = &p->lv[j];
                const int ntl = l2->ns - l2->nwide;
                if (ntl + i < l2->ns) { _zrf_mt_wide(l2, &l2->ct[ntl + i], b, T); any = 1; }
            }
            if (!any) break;
        }
        for (j = nlv - 1; j >= 0; j--)
            _zrf_mt_leaf_bwd(&p->lv[j], j ? p->lv[j - 1].plane : out, b, T);
    }
    _vfft_zrf_mt_count++;
    return 1;
}
#else
static inline int vfft_zrf_mt_bind(vfft_zrf_plan_t *p, int T, int arm) { (void)T; (void)arm; p->mt = 0; p->mt_t = 0; p->mt_lv = 0; return 0; }
static inline int vfft_zrf_execute_mt(const vfft_zrf_plan_t *p, const double *in, double *out, int bwd)
{ (void)p; (void)in; (void)out; (void)bwd; return 0; }
#endif

#endif // VFFT_ZRF_MT_H
