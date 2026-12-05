/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file split_create.h
 * @brief Create for the split layout.
 *
 * Why the split layout is small. It serves a caller whose data lies in two arrays, one of
 * real parts and one of imaginary parts. It serves complex transforms of rank 1 to 3 on one
 * engine, zturn-ts: rank 1 in split/rank1/c2c_create_split.h, ranks 2 and 3 as their axes in
 * split/rankn/c2c_nd_create_split.h. Everything else is refused here, and every refusal
 * names the interleaved layout, which serves it. Below this file nothing tests the layout
 * again: the split code includes only split/ and common/.
 *
 * Where it sits: vfft.c includes this file before _vfft_create_inner, which calls
 * _vfft_split_create, and after the functions of vfft.c that the creates call.
 */
#ifndef VFFT_SPLIT_CREATE_H
#define VFFT_SPLIT_CREATE_H

#include "split/rank1/c2c_create_split.h"
#include "split/rankn/c2c_nd_create_split.h"

/*!
 * @brief Create for the split layout: refuses what the layout does not serve, then sends the
 *        request to the create of its rank.
 *
 * The refusals stand here, in one place, so that the creates below can assume a complex
 * transform of a rank that they serve.
 *
 * @param cfg  the request
 * @param W    the wisdom store to plan with
 * @param N    the first extent, n[0]
 * @param K    the batch count
 * @return the plan, or NULL with the reason recorded
 */
static vfft_plan _vfft_split_create(const vfft_cfg_t *cfg,
                                    struct vfft_wisdom_s *W,
                                    int N,
                                    size_t K)
{
    if (cfg->dims >= 4)
    {
        _vfft_warn("vfft_create: rank %d %s on the SPLIT layout is not served (the split side serves "
                   "rank 1, 2 and 3 C2C) — use VFFT_LAYOUT_INTERLEAVED",
                   cfg->dims, _vfft_tname(cfg->transform));
        return NULL;
    }
    if (cfg->dims >= 2 && cfg->transform == VFFT_C2C)
        return _vfft_create_c2c_nd_split(cfg, W, K);
    if (_VFFT_IS_TRIG(cfg->transform))
    {
        _vfft_warn("vfft_create: %s N=%d is not served: of the real-to-real transforms this version "
                   "serves VFFT_DCT1 to VFFT_DCT4 and VFFT_DST1 to VFFT_DST4 (VFFT_DHT was retired with the split "
                   "stride engine)",
                   _vfft_tname(cfg->transform), N);
        return NULL;
    }
    if (cfg->transform != VFFT_C2C)
    {
        _vfft_warn("vfft_create: %s N=%d K=%zu on the SPLIT layout: the split side serves "
                   "C2C only — use VFFT_LAYOUT_INTERLEAVED",
                   _vfft_tname(cfg->transform), N, K);
        return NULL; //! a split R2C or C2R request ends here
    }
    return _vfft_create_c2c_split(cfg, W, N, K);
}

#endif // VFFT_SPLIT_CREATE_H
