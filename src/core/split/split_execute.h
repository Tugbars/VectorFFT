/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file split_execute.h
 * @brief Execute for the split layout.
 *
 * Why this file is short. The split layout serves complex transforms only, and all of them
 * on one engine, zturn-ts (split/rank1/zts.h). So there is no engine to choose here, only the
 * shape of the plan: a plan of rank 2 or 3, whose axes are 1D plans that run one after
 * another, or a 1D plan, which is one transform, a contiguous batch or a lane-major batch.
 * What varies is how the plan uses its threads. Each threaded form below is tried when the
 * plan was built with it, and the serial run serves the call when the form cannot start.
 *
 * Where it sits: vfft_execute.h includes this file, in vfft.c only.
 */
#ifndef VFFT_SPLIT_EXECUTE_H
#define VFFT_SPLIT_EXECUTE_H

/*! One thread's share of a contiguous batch: cnt whole transforms from number t0, on the
 *  thread's own work plane. */
typedef struct
{
    const vfft_zts_plan_t *p;
    int bwd;
    const double *ire, *iim;
    double *ore, *oim;
    size_t t0, cnt;
    const double *plane;
} _zts_mt_arg;
//! Runs that share; the pool calls it on every thread.
static void _zts_mt_tramp(void *v)
{
    const _zts_mt_arg *a = (const _zts_mt_arg *)v;
    vfft_zts_run_slab(a->p, a->bwd, a->ire, a->iim, a->ore, a->oim, a->t0, a->cnt, a->plane);
}
/*! One thread's share of the middle axis of a 3D plan: the planes p0 to p1 - 1, each as a
 *  lane-major pass run serially, on the thread's own work planes. */
typedef struct
{
    const vfft_zts_plan_t *p;
    int bwd;
    double *re, *im;
    size_t plane, p0, p1;
    double *pre, *pim;
} _zts_pl_arg;
//! Runs that share.
static void _zts_pl_tramp(void *v)
{
    const _zts_pl_arg *a = (const _zts_pl_arg *)v;
    size_t p;
    for (p = a->p0; p < a->p1; p++)
        vfft_zts_run_lanes(a->p, a->bwd, a->re + p * a->plane, a->im + p * a->plane,
                           a->re + p * a->plane, a->im + p * a->plane, 0, (size_t)a->p->lanes, a->pre, a->pim);
}
/*! One thread's share of a lane-major batch: the lanes g0 to g1 - 1, on the thread's own work
 *  planes. */
typedef struct
{
    const vfft_zts_plan_t *p;
    int bwd;
    const double *ire, *iim;
    double *ore, *oim;
    size_t g0, g1;
    double *pre, *pim;
} _zts_lm_arg;
//! Runs that share.
static void _zts_lm_tramp(void *v)
{
    const _zts_lm_arg *a = (const _zts_lm_arg *)v;
    vfft_zts_run_lanes(a->p, a->bwd, a->ire, a->iim, a->ore, a->oim, a->g0, a->g1, a->pre, a->pim);
}

/*!
 * @brief Execute of a split plan.
 *
 * A plan of rank 2 or 3 runs its axes one after another, the last axis first, by calling
 * this function again for each axis plan. The passes of the axes commute, so the backward
 * transform runs them in the same order, each backward. A 1D plan runs zturn-ts in the form
 * that the plan was built for.
 *
 * @param h    the plan
 * @param dir  the direction
 * @param sre  the real parts of the source
 * @param sim  the imaginary parts of the source
 * @param dre  the real parts of the destination; not read by an in-place plan
 * @param dim  the imaginary parts of the destination; not read by an in-place plan
 */
static void _vfft_split_execute(vfft_plan h, vfft_dir_t dir,
                                double *sre, double *sim, double *dre, double *dim)
{
    /* Rank 2 and 3: the axes in turn, last to first. The rows run as a contiguous batch in the
     * plan's placement, and every later pass works in place where the rows landed: the middle
     * axis of a 3D plan plane by plane, then the first axis as a lane-major pass. */
    if (h->zts_row && h->transform == VFFT_C2C)
    {
        double *ore = h->placement == VFFT_INPLACE ? sre : dre;
        double *oim = h->placement == VFFT_INPLACE ? sim : dim;
        _vfft_split_execute(h->zts_row, dir, sre, sim, dre, dim);
        if (h->zts_mid)
        {
            const size_t plane = (size_t)h->N2 * (size_t)h->N3;
            size_t p;
            int done = 0;
            /* The planes shared among the threads: each thread runs the middle axis serially
             * on its range of planes. One dispatch then serves the whole axis, where a threaded
             * pass over each plane would dispatch once for every plane. */
            if (h->zts_pmt && h->zts_mid->zts && h->zts_mid->zts->mt_n > 0)
            {
                int T;
                _vfft_pool_arm(h->nthreads);
                T = thread_pool_workers_for(1 + h->zts_mid->zts->mt_n);
                if (T > 1)
                {
                    const size_t NP = (size_t)h->N, S = (NP + (size_t)T - 1) / (size_t)T;
                    _zts_pl_arg a[THREAD_POOL_MAX_DISPATCH];
                    int n = 0, t;
                    for (t = 0; t < T; t++)
                    {
                        const size_t p0 = (size_t)t * S;
                        size_t p1 = p0 + S;
                        if (p0 >= NP) break;
                        if (p1 > NP) p1 = NP;
                        a[n].p = h->zts_mid->zts;
                        a[n].bwd = dir != VFFT_FORWARD;
                        a[n].re = ore;
                        a[n].im = oim;
                        a[n].plane = plane;
                        a[n].p0 = p0;
                        a[n].p1 = p1;
                        a[n].pre = t == 0 ? h->zts_mid->zts->plane_re : h->zts_mid->zts->mtplane[t - 1];
                        a[n].pim = t == 0 ? h->zts_mid->zts->plane_im : NULL;
                        n++;
                    }
                    thread_pool_run(n, _zts_pl_tramp, a, sizeof a[0]);
                    _vfft_tc_mt_dispatch_count += n - 1;
                    done = 1;
                }
            }
            if (!done)
                for (p = 0; p < (size_t)h->N; p++)
                    _vfft_split_execute(h->zts_mid, dir, ore + p * plane, oim + p * plane, ore + p * plane, oim + p * plane);
        }
        _vfft_split_execute(h->zts_col, dir, ore, oim, ore, oim);
        return;
    }
// Not part of the build: no build defines the macro.
#ifdef VFFT_SPLIT_BLUESTEIN
    /* Bluestein's method over zturn-ts: its threaded form when the plan has one, else its
     * serial run. */
    if (h->zts_blu && h->transform == VFFT_C2C)
    {
        double *ore = h->placement == VFFT_INPLACE ? sre : dre;
        double *oim = h->placement == VFFT_INPLACE ? sim : dim;
        const vfft_zts_blu_t *b = h->zts_blu;
        const size_t K = b->lanes > 1 ? 1 : h->K;
        if (b->mt)
        {
            int T;
            _vfft_pool_arm(h->nthreads);
            T = thread_pool_workers_for(b->mt_sect ? h->nthreads : 1 + b->mt_n);
            if (T > 1 && vfft_zts_blu_execute_mt(b, T, dir != VFFT_FORWARD, K, sre, sim, ore, oim))
            {
                _vfft_tc_mt_dispatch_count += T - 1;
                return;
            }
        }
        vfft_zts_blu_execute(b, dir != VFFT_FORWARD, sre, sim, ore, oim, K);
        return;
    }
#endif
    if (!h->zts || h->transform != VFFT_C2C)
    {
        _vfft_warn("vfft_execute: a split plan without its zturn-ts engine — create/execute wiring bug");
        return;
    }
    /* A 1D plan on zturn-ts. In place, the caller's arrays are both ends. The plan's lanes tell
     * the form of the batch: one lane runs h->K contiguous transforms, K lanes run one
     * lane-major batch. Each threaded form below is the one that was measured fastest for the
     * plan at its thread count. When it cannot start, the serial run at the end serves the
     * call. */
    {
        double *ore = h->placement == VFFT_INPLACE ? sre : dre;
        double *oim = h->placement == VFFT_INPLACE ? sim : dim;
        const size_t K = h->zts->lanes == 1 ? h->K : 1;
        const int bwd = dir != VFFT_FORWARD;
        /* The sectioned walk (split/rank1/zts_mt.h): the stages of one transform spread over
         * the threads, or a few transforms sharing the dispatch of every stage. */
        if (h->zts->mt && h->zts->lanes == 1 && (K == 1 || (K > 1 && h->zts->mt_sect)))
        {
            int T;
            _vfft_pool_arm(h->nthreads);
            T = thread_pool_workers_for(h->nthreads);
            if (T > 1 && vfft_zts_execute_sect(h->zts, T, bwd, K, sre, sim, ore, oim))
            {
                _vfft_tc_mt_dispatch_count += T - 1;
                return;
            }
        }
        //! The lane-major batch, sectioned: block by block, every stage over the threads.
        if (h->zts->mt && h->zts->lanes > 1 && h->zts->mt_sect)
        {
            int T;
            _vfft_pool_arm(h->nthreads);
            T = thread_pool_workers_for(h->nthreads);
            if (T > 1 && vfft_zts_execute_sect(h->zts, T, bwd, 1, sre, sim, ore, oim))
            {
                _vfft_tc_mt_dispatch_count += T - 1;
                return;
            }
        }
        /* The contiguous batch in slabs: every thread takes ceil(K / T) whole transforms, the
         * calling thread on the plan's work plane and each worker on a plane of its own. The
         * unit of work is one transform, so nothing is left over. */
        if (K > 1 && h->zts->mt && h->zts->mt_n > 0 && !h->zts->mt_sect)
        {
            int T;
            _vfft_pool_arm(h->nthreads);
            T = thread_pool_workers_for(1 + h->zts->mt_n);
            if (T > 1)
            {
                const size_t S = (K + (size_t)T - 1) / (size_t)T;
                _zts_mt_arg a[THREAD_POOL_MAX_DISPATCH];
                int n = 0, t;
                for (t = 0; t < T; t++)
                {
                    const size_t t0 = (size_t)t * S;
                    size_t te = t0 + S;
                    if (t0 >= K)
                        break;
                    if (te > K)
                        te = K;
                    a[n].p = h->zts;
                    a[n].bwd = bwd;
                    a[n].ire = sre;
                    a[n].iim = sim;
                    a[n].ore = ore;
                    a[n].oim = oim;
                    a[n].t0 = t0;
                    a[n].cnt = te - t0;
                    a[n].plane = t == 0 ? h->zts->plane : h->zts->mtplane[t - 1];
                    n++;
                }
                thread_pool_run(n, _zts_mt_tramp, a, sizeof a[0]);
                _vfft_tc_mt_dispatch_count += n - 1; //! one for each worker dispatched
                return;
            }
        }
        /* The lane-major batch in ranges of lanes, one range for each thread: the calling
         * thread on the plan's work planes, each worker on its own. Every range is a multiple
         * of the block size, so each thread makes the same blocked passes as the serial run,
         * and the result is the same bit for bit. */
        if (h->zts->lanes > 1 && h->zts->mt && h->zts->mt_n > 0 && !h->zts->mt_sect)
        {
            int T;
            _vfft_pool_arm(h->nthreads);
            T = thread_pool_workers_for(1 + h->zts->mt_n);
            if (T > 1)
            {
                const size_t all = (size_t)h->zts->lanes;
                //! Whole vectors of lanes; the tail runs with the last range.
                const size_t lanes = all - all % (size_t)VFFT_ZTS_VW;
                //! The lanes in one unit of a range: a block, or the unit that was measured.
                const size_t unit = h->zts->mt_unit ? h->zts->mt_unit : (size_t)h->zts->blk * (size_t)VFFT_ZTS_VW;
                const size_t nb = (lanes + unit - 1) / unit;                //! the number of units
                const size_t S = ((nb + (size_t)T - 1) / (size_t)T) * unit; //! the lanes for one thread
                _zts_lm_arg a[THREAD_POOL_MAX_DISPATCH];
                int n = 0, t;
                for (t = 0; t < T; t++)
                {
                    const size_t g0 = (size_t)t * S;
                    size_t g1 = g0 + S;
                    if (g0 >= lanes)
                        break;
                    //! The last range runs to the end and takes the tail.
                    if (g1 >= lanes)
                        g1 = all;
                    a[n].p = h->zts;
                    a[n].bwd = bwd;
                    a[n].ire = sre;
                    a[n].iim = sim;
                    a[n].ore = ore;
                    a[n].oim = oim;
                    a[n].g0 = g0;
                    a[n].g1 = g1;
                    a[n].pre = t == 0 ? h->zts->plane_re : h->zts->mtplane[t - 1];
                    a[n].pim = t == 0 ? h->zts->plane_im : NULL;
                    n++;
                }
                thread_pool_run(n, _zts_lm_tramp, a, sizeof a[0]);
                _vfft_tc_mt_dispatch_count += n - 1;
                return;
            }
        }
        //! The serial run.
        if (!bwd)
            vfft_zts_execute_fwd(h->zts, sre, sim, ore, oim, K);
        else
            vfft_zts_execute_bwd(h->zts, sre, sim, ore, oim, K);
    }
}

#endif // VFFT_SPLIT_EXECUTE_H
