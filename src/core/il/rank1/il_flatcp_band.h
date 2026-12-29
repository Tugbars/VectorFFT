/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file il_flatcp_band.h
 * @brief The lengths that FCP serves in this build, and the radices of its chains.
 *
 * It stands in a file of its own, without the engine, so that the front door and the planning
 * policy can ask it (vfft_api.h, il/planning/policy_il.h). The engine is in il/rank1/il_flatcp.h, its
 * form for several threads in il_flatcp_mt.h, and the plan that the library holds in il_flatcp_plan.h.
 */
#ifndef VFFT_IL_FLATCP_BAND_H
#define VFFT_IL_FLATCP_BAND_H
#include "il_isa.h" // VFFT_FCP_REGISTRY_H, defined where the kernels exist

//! 1 in a build that has the kernels: the float library.
#ifdef VFFT_FCP_REGISTRY_H
#define VFFT_FCP_ON 1
#else
#define VFFT_FCP_ON 0
#endif

#define VFFT_FCP_MAX_N  (1 << 24) //!< the longest transform
#define VFFT_FCP_MAX_NF 10        //!< the most stages of a chain: what a row holds (il_flat, wisdom2_oop_il.h)

//! The radices of the stages after the first one.
static const int VFFT_FCP_LATER[] = { 3, 4, 5, 7, 8, 9, 11, 13, 17, 19 };
/*! The radices of the first stage. It has no twiddles, and it writes to other places than it reads
 *  from, so there a radix of two steps in the registers saves a pass over the plane. */
static const int VFFT_FCP_FIRST[] = { 2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12,
                                       13, 14, 15, 16, 17, 19, 20, 21, 24, 25, 28 };

#define VFFT_FCP_COUNT(list) ((int)(sizeof(list) / sizeof(list)[0]))

/*! The values that `points` points take in the plane of a chain whose first radix is R0: a run of the
 *  first stage is rounded up to whole vectors of 4 values. */
static inline long long vfft_fcp_padded(long long points, int R0)
{
    return points / R0 * ((R0 + 3) / 4 * 4);
}

/*! Tells whether FCP has the length N in this build: from 3 to 16777216, with no prime factor above 19,
 *  powers of two apart, which have engines of their own. Each has a chain of at most VFFT_FCP_MAX_NF
 *  stages or, the shortest ones, a kernel for the whole transform. */
static inline int vfft_fcp_band(long long N)
{
    static const int prime[] = { 2, 3, 5, 7, 11, 13, 17, 19 };
    int i;
    if (!VFFT_FCP_ON || N < 3 || N > VFFT_FCP_MAX_N || (N & (N - 1)) == 0) return 0;
    for (i = 0; i < VFFT_FCP_COUNT(prime); i++)
        while (N % prime[i] == 0) N /= prime[i];
    return N == 1;
}

#endif // VFFT_IL_FLATCP_BAND_H
