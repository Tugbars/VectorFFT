/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file k1_fourstep_band.h
 * @brief Which lengths the four-step serves, and the sides that its splits may take.
 *
 * The engine is in il/rank1/k1_fourstep.h. These questions stand in a file of their own,
 * which includes nothing, so that a benchmark can ask them without the plan types of the
 * library.
 */
#ifndef VFFT_K1_FOURSTEP_BAND_H
#define VFFT_K1_FOURSTEP_BAND_H

#ifdef VFFT_FLOAT
#define VFFT_K1FS_MIN_N 1048576 //!< the float library: the last length of its ZTURN-T
#else
#define VFFT_K1FS_MIN_N 262144 //!< the last length of ZTURN-T, where both are measured
#endif
/*! The last length: 2^24 = 4096 x 4096, the largest split of a power of two. The lengths
 *  that are not powers of two end there too, although their sides may be longer. */
#define VFFT_K1FS_MAX_N 16777216
/*! The last length of an inner transform: 2^25 = 4096 x 8192. Bluestein's method at N needs an
 *  inner transform of at least 2N - 1 points, so this limit, twice the one above, lets it
 *  serve every N up to VFFT_K1FS_MAX_N. The lengths between the two limits are inner
 *  transforms only (vfft_k1fs_inner_band). */
#define VFFT_K1FS_INNER_MAX_N 33554432

/*! The sides that a split of a power of two may take. The 1D create serves each of them as a
 *  row length, and the 2D engine has a column chain for each. */
static const int VFFT_K1FS_SIDES[] = { 256, 512, 1024, 2048, 4096 };
#define VFFT_K1FS_NSIDES 5

/* A length that is not a power of two: a split N1 x N2 with both sides from
 * VFFT_K1FS_SIDE_MIN to VFFT_K1FS_SIDE_MAX, whose column side has a chain of the 2D engine
 * and whose row side the 1D create serves (vfft_k1fs_splits in il/rank1/k1_fourstep.h asks
 * both). The VFFT_K1FS_MAX_SPLITS most balanced are the candidates of the race. This file
 * asks only whether such a pair of divisors exists. */
#define VFFT_K1FS_SIDE_MIN 64
#define VFFT_K1FS_SIDE_MAX 16384
#define VFFT_K1FS_MAX_SPLITS 8

/*! Tells whether a length has a pair of divisors that are both in the range of sides. In the float
 *  library the four-step serves powers of two only: never. */
static inline int vfft_k1fs_has_side_pair(int N)
{
    int d;
#ifdef VFFT_FLOAT
    return 0;
#endif
    for (d = VFFT_K1FS_SIDE_MIN; d <= VFFT_K1FS_SIDE_MAX && (long)d * d <= (long)N; d++)
        if (N % d == 0 && N / d >= VFFT_K1FS_SIDE_MIN && N / d <= VFFT_K1FS_SIDE_MAX)
            return 1;
    return 0;
}

/*! Tells whether the four-step serves N at any thread count: every power of two from
 *  VFFT_K1FS_MIN_N to VFFT_K1FS_MAX_N, and every other length between them that has a pair
 *  of divisors in the range of sides. The splits of such a length may still all be refused,
 *  for a side with no chain or no row plan; the length then has no four-step candidate. */
static inline int vfft_k1fs_band(int N)
{
    if (N < VFFT_K1FS_MIN_N || N > VFFT_K1FS_MAX_N) return 0;
    if ((N & (N - 1)) == 0) return 1;
    return vfft_k1fs_has_side_pair(N);
}

/* A composite length with a prime factor above the chain radices. It splits with that prime
 * in one side. The 2D child serves that side as a column chain that starts with a Rader
 * stage, or as a row that the 1D create serves, and the split is a four-step like any
 * other. The alternative, Bluestein's method over the whole length, runs two transforms of
 * at least twice the length; the split keeps the prime inside one short side.
 *
 * Such a length takes a wider range of sides: a column side from VFFT_K1FS_PSIDE_MIN, the
 * least that vfft_k1fs_create takes, to VFFT_K1FS_SIDE_MAX, and a row side up to
 * VFFT_K1FS_PSIDE_ROW_MAX, since a longer row would be a four-step itself. So
 * 1048577 = 17 x 61681 and 8388607 = 47 x 178481 each have their one split.
 *
 * Above VFFT_K1FS_MIN_N the split is offered at any thread count. From
 * VFFT_K1FS_PRIME_MIN_N up to it, only to a plan on several threads: there the engines over
 * the whole length serve one thread, and the split is what scales with the threads. */
#define VFFT_K1FS_PSIDE_MIN 4
#define VFFT_K1FS_PSIDE_ROW_MAX 262144
#define VFFT_K1FS_PRIME_MIN_N 4096
/*! The least number of columns over which the prime of such a length is better in the column
 *  side than in the rows. A Rader stage works on several columns side by side in the vector
 *  registers, and the threads share the columns: with fewer, its vectors are not full. Over 17
 *  or 19 columns it is not better: the rows would each be one prime kernel on one transform,
 *  where the other split runs that kernel on many columns side by side. */
#define VFFT_K1FS_PSIDE_COLS 16
//! Tells whether m columns are enough for the prime of such a length in the column side.
static inline int vfft_k1fs_pside_cols_ok(int m)
{
    return m >= VFFT_K1FS_PSIDE_COLS && m != 17 && m != 19;
}
/*! The largest prime radix of the chain kernels: VFFT_POLICY_CHAIN_MAX_PRIME of
 *  il/planning/policy_il.h, repeated here because this file includes nothing. */
#define VFFT_K1FS_CHAIN_MAX_PRIME 47

/*! Tells whether N is composite and has a prime factor above VFFT_K1FS_CHAIN_MAX_PRIME. In the float
 *  library the four-step does not serve such a length: never. */
static inline int vfft_k1fs_prime_composite(int N)
{
    int m = N, p, small = 0;
#ifdef VFFT_FLOAT
    return 0;
#endif
    if (N < 4)
        return 0;
    for (p = 2; p <= VFFT_K1FS_CHAIN_MAX_PRIME; p++)
        while (m % p == 0)
        {
            m /= p;
            small = 1;
        }
    if (m == 1)
        return 0;     //! every factor is a chain radix
    if (small)
        return 1;     //! a chain radix times larger factors
    for (p = VFFT_K1FS_CHAIN_MAX_PRIME + 2; (long long)p * p <= m; p += 2)
        if (m % p == 0)
            return 1; //! two factors above the chain radices
    return 0;         //! N is prime
}
/*! Gives the column sides of such a length, from lo to hi. The low end is at least
 *  VFFT_K1FS_PSIDE_MIN, and large enough that the row side N / d is at most
 *  VFFT_K1FS_PSIDE_ROW_MAX. The high end is at most VFFT_K1FS_SIDE_MAX, the longest column
 *  chain of the 2D engine, and small enough that the row side is at least
 *  VFFT_K1FS_PSIDE_MIN. vfft_k1fs_splits scans exactly these. */
static inline void vfft_k1fs_prime_col_range(int N, int *lo, int *hi)
{
    const long l = ((long)N + VFFT_K1FS_PSIDE_ROW_MAX - 1) / VFFT_K1FS_PSIDE_ROW_MAX;
    const long h = (long)N / VFFT_K1FS_PSIDE_MIN;
    *lo = (int)(l > VFFT_K1FS_PSIDE_MIN ? l : VFFT_K1FS_PSIDE_MIN);
    *hi = (int)(h < VFFT_K1FS_SIDE_MAX ? h : VFFT_K1FS_SIDE_MAX);
}
//! Tells whether such a length has a split: a column side in that range that divides N.
static inline int vfft_k1fs_has_prime_pair(int N)
{
    int d, lo, hi;
    vfft_k1fs_prime_col_range(N, &lo, &hi);
    for (d = lo; d <= hi; d++)
        if (N % d == 0)
            return 1;
    return 0;
}
/*! Tells whether the four-step serves N at T threads: the lengths of vfft_k1fs_band, and the
 *  composite lengths with a prime factor above the chain radices that have a split, above
 *  VFFT_K1FS_MIN_N at any thread count and from VFFT_K1FS_PRIME_MIN_N on several threads. */
static inline int vfft_k1fs_band_t(int N, int T)
{
    if (vfft_k1fs_band(N))
        return 1;
    if (N > VFFT_K1FS_MAX_N || N < VFFT_K1FS_PRIME_MIN_N || (N <= VFFT_K1FS_MIN_N && T < 2))
        return 0;
    return vfft_k1fs_prime_composite(N) && vfft_k1fs_has_prime_pair(N);
}
/*! Tells whether the four-step serves an inner transform of M on one thread: the lengths of
 *  vfft_k1fs_band_t, and above VFFT_K1FS_MAX_N, up to VFFT_K1FS_INNER_MAX_N, those that have a
 *  pair of divisors in the range of sides. Only Bluestein's method has an inner transform that
 *  long, and its lengths have small prime factors only. */
static inline int vfft_k1fs_inner_band(int M)
{
    if (M <= VFFT_K1FS_MAX_N)
        return vfft_k1fs_band_t(M, 1);
    return M <= VFFT_K1FS_INNER_MAX_N && !vfft_k1fs_prime_composite(M) && vfft_k1fs_has_side_pair(M);
}
/*! Tells whether the four-step with a prime side serves N at T threads and not on one
 *  thread: a composite with a prime factor above the chain radices that has a split, from
 *  VFFT_K1FS_PRIME_MIN_N to VFFT_K1FS_MIN_N, on several threads. On one thread an engine over
 *  the whole length serves such a length, so the plan of one thread never holds the split.
 *  A plan for T threads chooses between that engine and the split again: the complex create
 *  measures both at T (_k1_il_t_race in il/rank1/k1_commit.h), the real create gives its
 *  half-length child the same choice (il/real/zrp_build.h), and the estimate takes the split
 *  first where one transform runs on the T threads (est_c2c in il/estimate/estimate_il.h). */
static inline int vfft_k1fs_prime_t_only(int N, int T)
{
    return T > 1 && vfft_k1fs_prime_composite(N) && vfft_k1fs_band_t(N, T) && !vfft_k1fs_band_t(N, 1);
}

#endif // VFFT_K1_FOURSTEP_BAND_H
