/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file real_create_il.h
 * @brief The create of a 1D real transform, R2C or C2R, in the interleaved layout.
 *
 * One transform for a plan. The engines depend on the parity of N:
 * @verbatim
 *   even  il/real/zrp_build.h: zr2c (the half spectrum read as z[N/2], a complex child
 *         plan, and the fold of a real transform), zrp (the real pair), zttr (the real
 *         ZTURN-T), zfsr (the real four-step) and zrm (the one-kernel real transform)
 *   odd   il/real/odd_build.h: zrm (the one-kernel real transform), zrf (the real flat
 *         chain) and zrb (the real Bluestein), in both placements
 * @endverbatim
 * The engine of a length is on the real row of the store (il/wisdom/wisdom2_real_il.h); when
 * the row is missing, the engines are raced. _vfft_create_real_door, at the end of this
 * file, is what vfft.c calls: it decides what can be built, and warns when it refuses.
 *
 * A batch does not come here. A contiguous batch is a wrapper in vfft.c that runs K of these
 * plans, and a lane-major batch is created in il/rank1/lm_batch_il.h.
 *
 * It calls statics of vfft.c, which includes it after those are defined.
 */
#ifndef VFFT_IL_REAL_CREATE_IL_H
#define VFFT_IL_REAL_CREATE_IL_H

/*! Creates the plan by the parity of N. Returns the plan, or NULL when no engine could be
 *  built for N. *refused is set to 1 when a warning was given here (out of memory, an odd N,
 *  a request in place); with *refused = 0 the caller warns. */
static struct vfft_plan_s *_vfft_create_real_il(const vfft_cfg_t *cfg,
                                                struct vfft_wisdom_s *W,
                                                int N, int *refused)
{
    int oom = 0;
    struct vfft_plan_s *hz = (N & 1) ? _real_il_odd_build(cfg, N, W) : _real_il_build(cfg, N, W, &oom);
    *refused = 0;
    if (hz)
        return hz; //! the engine of the row, or the winner of the race, which recorded its row
    //! Out of memory: the race has warned, and that warning stands.
    if (oom)
    {
        *refused = 1;
        return NULL;
    }
    if (N & 1)
    {
        _vfft_warn("vfft_create: %s odd N=%d %s: no IL real engine built at this cell "
                   "(every arm failed to build or was gated out); unsupported",
                   _vfft_tname(cfg->transform), N,
                   cfg->placement == VFFT_INPLACE ? "in place" : "out of place");
        *refused = 1;
        return NULL;
    }
    /* An even N in place is refused here, with a warning of its own: the warning of the caller
     * says "out of place". The engines of this file are the only real engines that run in
     * place, so without one there is no in-place plan to give. Nothing else may run in its
     * place: an out-of-place engine writes N + 2 doubles from N reals, and was never checked
     * with its source as its destination. */
    if (cfg->placement == VFFT_INPLACE)
    {
        _vfft_warn("vfft_create: in-place %s N=%d could not build the zr2c route "
                   "(the only in-place real path); no out-of-place fallback exists "
                   "for an in-place plan -- use VFFT_PLACEMENT_OUT",
                   _vfft_tname(cfg->transform), N);
        *refused = 1;
    }
    return NULL;
}

//! Defined in il/il_execute.h: binds the executor of a 1D real plan.
static vfft_plan _vfft_real_bind_exec(vfft_plan hp);
//! The one exit of the creates of this file: the plan with its executor bound.
static vfft_plan _real_finish(struct vfft_plan_s *h)
{
    return _vfft_real_bind_exec((vfft_plan)h);
}

/*! Creates the plan of one 1D interleaved real transform: this is what vfft.c calls. An odd N
 *  goes to the engines of an odd length (the one-kernel transform, the real flat chain, the
 *  real Bluestein), and an even N to those of an even length (zr2c, the real pair, the real
 *  ZTURN-T, the real four-step, the one-kernel transform). Each builds the plan, or the
 *  request is refused with a warning that names it. A batch does not reach this function: a
 *  contiguous batch is a wrapper in vfft.c that runs K of these plans, and a lane-major
 *  batch is created in il/rank1/lm_batch_il.h; K > 1 here is refused. */
static vfft_plan _vfft_create_real_door(const vfft_cfg_t *cfg, struct vfft_wisdom_s *W, int N, size_t K)
{
    int refused = 0;
    struct vfft_plan_s *h;
    if (K > 1)
    {
        _vfft_warn("vfft_create: %s N=%d howmany=%zu: no native interleaved engine serves the real "
                   "lane-major geometry yet -- name batch=VFFT_BATCH_CONTIGUOUS",
                   _vfft_tname(cfg->transform), N, K);
        return NULL;
    }
    //! An odd N that has an engine: built, or refused with the warning of that create.
    if (_real_il_odd_admits(N, cfg->transform == VFFT_C2R))
    {
        h = _vfft_create_real_il(cfg, W, N, &refused);
        return h ? _real_finish(h) : NULL;
    }
    /* An odd N that no engine takes: no one-kernel transform (up to 64), no flat chain, and
     * the real Bluestein does not reach it (_zrb_ok in il/real/zrp_build.h). Up to the last
     * 1D length that is the measuring create alone, which stops where the inner length,
     * (3N-1)/2, passes VFFT_K1FS_MAX_N; the estimate plans such a length. */
    if (N & 1)
    {
        if (N <= VFFT_K1FS_MAX_N)
            _vfft_warn("vfft_create: %s odd N=%d %s: the measuring planner does not plan this length (no mono "
                       "kernel at N, no flat chain, and the real Bluestein's inner (3N-1)/2 = %ld passes %d, "
                       "the last inner length it measures); the default planner, the estimate, serves it",
                       _vfft_tname(cfg->transform), N,
                       cfg->placement == VFFT_INPLACE ? "in place" : "out of place",
                       (3L * N - 1) / 2, VFFT_K1FS_MAX_N);
        else
            _vfft_warn("vfft_create: %s odd N=%d %s: no IL real engine serves this cell (no mono "
                       "kernel at N, no flat chain, and N is above %d, the last length of the real "
                       "Bluestein); unsupported",
                       _vfft_tname(cfg->transform), N,
                       cfg->placement == VFFT_INPLACE ? "in place" : "out of place", VFFT_K1FS_MAX_N);
        return NULL;
    }
    //! An even N: built, or refused.
    h = _vfft_create_real_il(cfg, W, N, &refused);
    if (h)
        return _real_finish(h);
    if (!refused)
        _vfft_warn("vfft_create: %s N=%d out of place: no IL real engine built at this cell; unsupported",
                   _vfft_tname(cfg->transform), N);
    return NULL;
}

#endif // VFFT_IL_REAL_CREATE_IL_H
