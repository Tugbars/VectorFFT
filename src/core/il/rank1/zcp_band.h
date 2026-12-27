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
#include "vfft_prec.h"
#include <stddef.h>

//! 1 in a build that has the kernels: AVX2, and AVX-512 in double precision.
#ifdef VFFT_ZCP_REGISTRY_H
#define VFFT_ZCP_ON 1
#else
#define VFFT_ZCP_ON 0
#endif

/*! The complex values of a line of the work plane, which is a vector of real parts and one of imaginary parts:
 *  64 bytes with AVX2, 128 with AVX-512. A line of floats, and one of doubles with AVX-512, holds eight. */
#define VFFT_ZCP_LINE_POINTS VFFT_IL_VW
#define VFFT_ZCP_WIDE (VFFT_IL_VW == 8) //!< 1 where a line holds eight values

//! 1 where the build has the functions of whole short transforms: AVX2 in double precision.
#define VFFT_ZCP_SHORT (VFFT_IL_VW == 4)
//! 1 where it has the two passes of the longest transforms (il/rank1/zcp_long.h): AVX2.
#define VFFT_ZCP_LONG (VFFT_ZCP_ON && !VFFT_IL_ZMM)

/*! The shortest transform that runs alone or in a contiguous batch, and the shortest one of a lane-major
 *  batch. Without the functions of whole short transforms the other engines run up to 128 points, in float up
 *  to 256, and a lane-major batch begins with the stages. */
#if VFFT_ZCP_SHORT
#define VFFT_ZCP_MIN_N 8
#define VFFT_ZCP_LANES_MIN_N 8
#elif defined(VFFT_FLOAT)
#define VFFT_ZCP_MIN_N 512
#define VFFT_ZCP_LANES_MIN_N 256
#else
#define VFFT_ZCP_MIN_N 256
#define VFFT_ZCP_LANES_MIN_N 256
#endif
//! The longest: with the two passes 16777216 points, else the longest plane of the stages, 8 MB.
#define VFFT_ZCP_MAX_N (VFFT_ZCP_LONG ? 1 << 24 : (int)((8L << 20) / VFFT_CX_BYTES))

//! Tells whether N is a power of two from `shortest` to the longest that this build has.
static inline int _zcp_length(long long N, int shortest)
{
    return VFFT_ZCP_ON && N >= shortest && N <= VFFT_ZCP_MAX_N && (N & (N - 1)) == 0;
}

//! Tells whether the engine has the length N in this build: a power of two, in natural order.
static inline int vfft_zcp_band(long long N) { return _zcp_length(N, VFFT_ZCP_MIN_N); }

/*! Tells whether the engine has a lane-major batch of K transforms of N points in this build: up to 64
 *  transforms, a power of two, and whole lines of them. */
static inline int vfft_zcp_band_lanes(long long N, size_t K)
{
    return _zcp_length(N, VFFT_ZCP_LANES_MIN_N) && K >= (size_t)VFFT_ZCP_LINE_POINTS && K <= 64 && (K & (K - 1)) == 0;
}

#endif // VFFT_ZCP_BAND_H
