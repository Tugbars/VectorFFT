/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file il_create.h
 * @brief Create for the interleaved layout: each request goes to the create of its kind.
 *
 * Why this file is only a switch. Each kind of plan (a rank, a batch geometry, a placement)
 * has a create of its own, in its own file, which knows nothing of the others. This file is
 * the one place that tells them apart, so a new kind is added by one test here and one new
 * file.
 *
 * _vfft_create_inner (vfft.c) has checked the request. It built a contiguous batch of 1D
 * transforms itself, and it sent 1D real transforms, lane-major real batches and
 * real-to-real transforms to creates of their own. Every other interleaved request arrives
 * here. The interleaved layout never falls back on the split one: each create below serves
 * the request with interleaved code, or refuses it and says why.
 * @verbatim
 *   rank 3 to 7   il/rank3/fftnd_il.h            one transform: complex, and real at rank 3
 *                 il/rank3/lm_batch3d_il.h       a lane-major batch of complex transforms
 *                 il/rank2/fft2d_create_il.h     a contiguous batch, complex or real
 *   rank 2        il/rank2/fft2d_create_il.h     one transform, complex or real;
 *                                                a contiguous batch of them
 *                 il/rank2/lm_batch2d_il.h       a lane-major batch of complex transforms
 *   rank 1        il/rank1/lm_zcp.h              a lane-major batch of complex transforms
 *                 il/rank1/c2c_ip_create_il.h    one complex transform in place
 *                 il/rank1/c2c_oop_create_il.h   one complex transform out of place
 * @endverbatim
 * Where it sits: vfft.c includes this file after the creates named above and before
 * _vfft_create_inner, which calls _vfft_il_create.
 */
#ifndef VFFT_IL_CREATE_H
#define VFFT_IL_CREATE_H

#include "il/rank2/fft2d_create_il.h"
#include "il/rank1/c2c_ip_create_il.h"
#include "il/rank1/c2c_oop_create_il.h"

/*!
 * @brief Says whether the rows of a real transform of rank 2 or 3 can be served at a last length.
 *
 * It is asked before any axis is planned, so that a request whose rows no engine serves is
 * refused at once, not after seconds of measuring its other axes. An odd length runs complex
 * rows, so the rule for complex rows applies. An even length runs 1D real rows, which hold a
 * complex transform of half the length; that one cannot be built when N/2 has a prime factor
 * above 47 and its Bluestein length passes the limit.
 *
 * @param N         the last extent
 * @param measured  as for vfft_policy_c2c_row_refused
 * @return NULL when the rows can be served, else the reason
 */
static const char *_il_real_row_refused(int N, int measured)
{
    if (N < 2)
        return "a real length below 2";
    if (N & 1)
        return vfft_policy_c2c_row_refused(N, measured);
    if (vfft_policy_prime_cell_unservable(N / 2))
        return "an even length whose composite half has a prime factor above 47 and a Bluestein inner past the 33554432 inner ceiling";
    return NULL;
}

/*!
 * @brief Create for the interleaved layout: sends the request to the create of its kind.
 *
 * The kinds are tested from the highest rank down and, within a rank, batches before one
 * transform. Each create below serves exactly one kind and relies on the others having been
 * taken out before it, so the order of the tests is part of the logic.
 *
 * @param cfg  the request
 * @param W    the wisdom store to plan with
 * @param N    the first extent, n[0]
 * @param K    the batch count
 * @return the plan, or NULL with the reason recorded
 */
static vfft_plan _vfft_il_create(const vfft_cfg_t *cfg,
                                 struct vfft_wisdom_s *W,
                                 int N,
                                 size_t K)
{
    /* A transform of rank 2 or more runs 1D transforms along its last axis. When no 1D engine
     * serves that length, the request is refused here, at once and under its own name,
     * before any axis is measured. */
    if (cfg->dims >= 2)
    {
        const int Nr = cfg->n[cfg->dims - 1];
        const int measured = !vfft_replaying(); //! the build of an estimate plan measures nothing
        const char *why = cfg->transform == VFFT_C2C ? vfft_policy_c2c_row_refused(Nr, measured)
                        : _il_real_row_refused(Nr, measured);
        if (why)
        {
            char shape[96];
            size_t off = 0;
            int i;
            shape[0] = 0;
            for (i = 0; i < cfg->dims && off < sizeof shape; i++)
            {
                const int r = snprintf(shape + off, sizeof shape - off, "%s%d", i ? "x" : "", cfg->n[i]);
                if (r < 0)
                    break;
                off += (size_t)r;
            }
            _vfft_warn("vfft_create: %dD INTERLEAVED %s %s (K=%zu): its rows at the last axis N=%d "
                       "have no 1D %sengine: %s; unsupported",
                       cfg->dims, _vfft_tname(cfg->transform), shape, K, Nr,
                       cfg->transform == VFFT_C2C ? "" : "real ", why);
            return NULL;
        }
    }
#ifndef VFFT_FLOAT                              // the float library serves 1D interleaved complex transforms only
    if (cfg->dims >= 3 && K > 1 && cfg->transform == VFFT_C2C && cfg->batch_geom == VFFT_BATCH_LANE_MAJOR)
        return _vfft_create_lm3d_il(cfg, W, K); //! a lane-major batch of complex transforms of rank 3 to 7
    //! A contiguous batch of volumes, complex or real: a queue over the plan of one volume.
    if (cfg->dims == 3 && K > 1 && (vfft_policy_ilndr_batch_ok(cfg, K) || vfft_policy_ilnd_batch_ok(cfg, K)))
        return _vfft_create_pq_il(cfg, W, K);
    if (cfg->dims >= 4 && K > 1 && (vfft_policy_ilnd_batch_ok(cfg, K) || vfft_policy_ilrn_batch_ok(cfg, K)))
        return _vfft_create_pq_il(cfg, W, K); //! a contiguous batch of rank 4 to 7, in the same way
    if (cfg->dims >= 3)                       //! rank 3 to 7: _vfft_create_inner bounded the rank
        return _vfft_create_rank34_il(cfg, W, K);
    if (cfg->dims == 2)
    {
        //! Where a column pass by Bluestein's method finds its inner chain during this create.
        _il2d_blu_ctx.W = W;
        _il2d_blu_ctx.cfg = cfg;
        _il2d_blu_ctx.N2 = cfg->n[1];
        _il2d_blu_chain_hook = _il2d_blu_m_chain;
        /* The 2D code runs one plane. A batch of planes is served by a wrapper over the plan
         * of one plane (il/rank2/plane_queue.h): it runs the planes one after another, or
         * gives each worker thread whole planes on a clone, whichever was measured faster.
         * The planes are contiguous; in place each is the padded plane of one transform. */
        if (K > 1 && cfg->transform == VFFT_C2C && cfg->batch_geom == VFFT_BATCH_LANE_MAJOR)
            return _vfft_create_lm2d_il(cfg, W, K); //! a lane-major batch of 2D complex transforms
        if (K != 1)
            return _vfft_create_pq_il(cfg, W, K);
        /* One 2D transform: complex in either placement, real out of place, and real in place
         * where the policy admits it. */
        return _vfft_create_2d_il(cfg, W, K);
    }
    if (K > 1 && cfg->transform == VFFT_C2C && cfg->batch_geom == VFFT_BATCH_LANE_MAJOR)
        return _vfft_create_lm1d_il(cfg, W, N, K); //! a lane-major batch of 1D complex transforms
#else
    /* The float library: the 2D complex plan that a four-step builds as its child (vfft_api.h
     * refuses every 2D request from a caller), and the lane-major batch of 1D transforms. */
    if (cfg->dims == 2 && K == 1 && cfg->transform == VFFT_C2C)
        return _vfft_create_2d_il(cfg, W, K);
    if (cfg->dims >= 2)
        return NULL;
    if (K > 1 && cfg->transform == VFFT_C2C && cfg->batch_geom == VFFT_BATCH_LANE_MAJOR)
        return _vfft_create_lm1d_il(cfg, W, N, K); //! a lane-major batch of 1D complex transforms
#endif
    if (cfg->transform == VFFT_C2C && cfg->placement == VFFT_INPLACE)
        return _c2c_ip_create_il(cfg, W, N, K);  //! one complex transform in place
    if (cfg->transform == VFFT_C2C && cfg->placement == VFFT_OUTOFPLACE)
        return _vfft_create_c2c_oop_il(cfg, W, N, K);
    //! Not reached: _vfft_create_inner sent every other request elsewhere.
    return NULL;
}

#endif // VFFT_IL_CREATE_H
