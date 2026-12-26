/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file zcp_band.h
 * @brief The lengths, and the lane-major batches, that ZCP serves in this build.
 *
 * It stands in a file of its own, without the engine, so that the planning policy can ask it
 * (il/planning/policy_il.h). The engine is in il/rank1/zcp.h and the files beside it.
 */
#ifndef VFFT_ZCP_BAND_H
#define VFFT_ZCP_BAND_H
#include "il_isa.h" // VFFT_ZCP_REGISTRY_H, defined where the kernels exist
#include <stddef.h>

//! 1 in a build that has the kernels: AVX2, double precision.
#ifdef VFFT_ZCP_REGISTRY_H
#define VFFT_ZCP_ON 1
#else
#define VFFT_ZCP_ON 0
#endif

#define VFFT_ZCP_MIN_N 8         //!< the shortest transform
#define VFFT_ZCP_MAX_N (1 << 24) //!< the longest

//! Tells whether the engine has the length N in this build: a power of two, in natural order.
static inline int vfft_zcp_band(long long N)
{
    return VFFT_ZCP_ON && N >= VFFT_ZCP_MIN_N && N <= VFFT_ZCP_MAX_N && (N & (N - 1)) == 0;
}

//! Tells whether the engine has a lane-major batch of K transforms of N points in this build.
static inline int vfft_zcp_band_lanes(long long N, size_t K)
{
    return vfft_zcp_band(N) && (K == 4 || K == 8 || K == 16 || K == 32 || K == 64);
}

#endif // VFFT_ZCP_BAND_H
