/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file policy_il.h
 * @brief The planning policy of the interleaved layout: every rule about a request, in one
 *        place.
 *
 * Why the rules stand in one file. For a request (a length, an order, a placement, a thread
 * count) several places have to agree on the same answers: which engines may serve it and
 * take part in its race, up to which length a race runs, which forms of a plan are measured,
 * and what is refused. If each create, each planner and each test spelled those conditions
 * itself, they would drift apart, and a request would be planned by one rule and served by
 * another. So all of them ask the functions of this file, and none keeps a copy.
 *
 * What this file is not. It does not choose: it says which engines and forms are measured,
 * never which one wins. That is the answer of the measurement, kept in the wisdom store. It
 * builds no plan, allocates nothing and reads no store.
 *
 * It returns names, small structs and integers, and no type of any engine. So it can stand
 * above the engines in the include order, after the headers that say which lengths ZTURN-T,
 * the four-step and ZCP serve (il/rank1/ztt.h, il/rank1/k1_fourstep_band.h, and
 * il/rank1/zcp_band.h, which is included below), and below every planner and create, which
 * call it. src/tools/gates/policy_gate.c checks it against
 * the engines.
 *
 * In reading order:
 * @verbatim
 *   vfft_policy_race_max_n, the limits of ZTURN-T   up to which length a race runs
 *   vfft_policy_batch_lane_major                    the lane-major batches that are served
 *   vfft_policy_il2d_*                              which forms of a 2D plan are measured
 *   vfft_policy_pool, vfft_policy_races             which engines a 1D transform measures
 *   vfft_policy_il2d_*, vfft_policy_ilnd*           the rules of real plans and of rank 3
 *                                                   and above
 *   vfft_policy_il_tail_arm                         the columns that do not fill a vector
 * @endverbatim
 * The rules that do not depend on the layout (the order's row and the cell, the tests against
 * the cache sizes) are in common/policy/ and are included below. The split layout is not
 * under these rules.
 */
#ifndef VFFT_PLANNING_POLICY_H
#define VFFT_PLANNING_POLICY_H

/* The one header that the rules need: the cache sizes of the CPU. It is included here so that
 * a test can compile this file on its own; in the library it is in scope already. */
#include <limits.h> // LONG_MAX, for vfft_policy_fits_l2_lanes
#include <stdlib.h>
#include "cpu_cache.h"
#include "il/rank1/zcp_band.h"       // the lengths of ZCP
#include "il/rank1/il_flatcp_band.h" // the lengths of FCP

/* Up to which length a race runs. These limits stand here and not beside their engines,
 * because a create combines them into one question, "may this length be measured at all?",
 * and that question is policy. Which lengths an engine can serve stays with the engine
 * (vfft_ztt_band, vfft_k1fs_band). */
#ifndef VFFT_K1_IL_PLAN_MAX_N
//! The lengths that the planner's planes are first allocated for; a longer length makes them grow.
#define VFFT_K1_IL_PLAN_MAX_N 16384
#endif
#ifndef VFFT_K1_IL_PLAN_ODD_MAX_N
/*! The largest length that is measured where neither ZTURN-T nor the four-step serves: the lengths
 *  of the flat chain. */
#define VFFT_K1_IL_PLAN_ODD_MAX_N 262144
#endif

/*! The smallest power of two that ZTURN-T serves in this build. It follows VFFT_ZTT_VW, the
 *  number of lanes that the build's kernels work on. At 4 lanes it is 16, the engine's own
 *  lowest length. At 8 lanes it is 64: no chain of that build exists below 8 x 8, and the
 *  one-kernel transforms and the pairs serve 16 and 32. The rules below ask this, and never
 *  vfft_ztt_band directly. */
#if VFFT_ZTT_VW >= 16
#define VFFT_POLICY_ZTT_MIN_N 256 //!< 16 lanes: the first radix is 16, and N / 16 is a multiple of 16
#elif VFFT_ZTT_VW == 8
#define VFFT_POLICY_ZTT_MIN_N 64
#else
#define VFFT_POLICY_ZTT_MIN_N 16
#endif
//! Tells whether ZTURN-T serves N, a power of two, in this build.
static inline int vfft_policy_ztt_band(int N)
{
    return N >= VFFT_POLICY_ZTT_MIN_N && vfft_ztt_band(N);
}

/*!
 * @brief Tells whether ZTURN-T serves N, an odd number times a power of two, in this build.
 *
 * The engine's own answer (vfft_ztt_odd_band, il/rank1/ztt.h) is narrowed to the lengths
 * whose power-of-two part is at least VFFT_POLICY_ZTT_MIN_N. At 8 lanes the plain schedule,
 * which writes scrambled order, needs that, and so does natural order in the float library:
 * their first or last radix is 8, and what remains must be a multiple of 8. So the lengths
 * with a power-of-two part of 16 or 32 have no such plan there, and the flat chain and the
 * short engines serve them, or FCP in the float library. At 4 lanes nothing is narrowed. The
 * rules of scrambled order and the limits below ask this, never vfft_ztt_odd_band.
 *
 * @param N  the length
 * @return 1 when ZTURN-T serves it
 */
static inline int vfft_policy_ztt_odd_band(int N)
{
    return (N & -N) >= VFFT_POLICY_ZTT_MIN_N && vfft_ztt_odd_band(N);
}
/*! The same for natural order. Where the natural first stage takes any number of columns and
 *  the natural last stage may be radix 2 (VFFT_ZTT_NAT_ANY_COLS, il/rank1/ztt.h: the double
 *  library at 8 lanes), natural order keeps the engine's whole range. Every other build keeps
 *  the narrowed range above. */
static inline int vfft_policy_ztt_odd_band_nat(int N)
{
    return VFFT_ZTT_NAT_ANY_COLS ? vfft_ztt_odd_band(N) : vfft_policy_ztt_odd_band(N);
}

/*!
 * @brief Gives the largest length that is measured, for the kind of length that N is.
 *
 * A power of two, and a length that the four-step can split, are measured up to the limit of
 * the four-step. An odd number times a power of two that ZTURN-T serves is measured up to
 * the limit of ZTURN-T, and a length of FCP, in the float library, up to the limit of FCP. Every
 * other length is measured up to VFFT_K1_IL_PLAN_ODD_MAX_N.
 *
 * @param N  the length
 * @return the limit for lengths of the kind of N
 */
static inline long vfft_policy_race_max_n(int N)
{
    const int pow2 = (N & (N - 1)) == 0;
    const int oddband = vfft_policy_ztt_odd_band(N);
    if (vfft_fcp_serves(N))
        return (long)VFFT_FCP_MAX_N;
    if (pow2 || vfft_k1fs_band_t(N, 1)) //! a length that the four-step splits on one thread counts too
        return (long)VFFT_K1FS_MAX_N;
    if (oddband)
        return (long)VFFT_ZTT_MAX_N;
    return (long)VFFT_K1_IL_PLAN_ODD_MAX_N;
}

#include "common/policy/policy_order.h" // the order's row and the cell, for both layouts

/*!
 * @brief Tells whether a four-step may read the 1D rows of the caller's store for its rows.
 *
 * A four-step above 262144 holds a 2D child plan, whose rows are 1D transforms of length N2.
 * With VFFT_HIGHN_PLAN=borrow, the default, the child takes the rows that the store holds
 * for N2 and measures only those that are missing, into the plan's private store. It reads
 * only: a four-step never writes a 1D row, so measuring 2048 x 4096 can never overwrite the
 * rows of 2048 and of 4096. With VFFT_HIGHN_PLAN=scratch, every row is measured into the
 * private store, as it runs inside the four-step. The variable is read at create, never at
 * execute.
 *
 * @return 1 for borrow
 */
static inline int vfft_policy_highn_borrow(void)
{
    const char *e = getenv("VFFT_HIGHN_PLAN");
    return !(e && (e[0] == 's' || e[0] == 'S'));
}

//! The largest prime radix of the chain kernels of the double library: the largest prime that a chain holds there.
#define VFFT_POLICY_CHAIN_MAX_PRIME 47

/*! Tells whether FCP has the length N to itself in the float library: the prime engine is then neither built nor
 *  measured there. That saves the planning of its convolutions.
 *
 *  - Every length without a prime factor above 19.
 *  - A length with such factors P, none above VFFT_FCP_MAX_WHOLE, whose other factors multiply to 16 or more. The
 *    stage of P then has four full vectors of columns at least, with P^2 / 2 additions for each, and the two
 *    transforms of a convolution, of at least twice the length, take much longer. With fewer columns or a larger
 *    P the chain and the prime engine come close, and both are measured.
 *  - A prime whose own kernel has a table of at most half the L1 data cache: (P - 1)^2 / 2 factors, each twice. */
static inline int vfft_policy_f32_chains_only(long long N)
{
    int prime[VFFT_FCP_MAX_PRIMES], n;
    if (vfft_fcp_band(N)) return 1;
    if (vfft_fcp_short_prime(N)) return 8 * (N - 1) * (N - 1) <= vfft_cpu_l1d_bytes();
    n = vfft_fcp_primes(N, prime);
    return n > 0 && prime[n - 1] <= VFFT_FCP_MAX_WHOLE && N / _fcp_rough(N) >= 16;
}

/*! Tells whether N needs the prime engine: N has a prime factor above the radices of the
 *  chains. Every other N factors over those radices, and its chains are measured. In the float
 *  library: whether the prime engine takes part, alone or beside the chains of FCP. */
static inline int vfft_policy_prime_cell(int N)
{
    int m = N, p;
    if (N < 2)
        return 0;
#ifdef VFFT_FLOAT
    return (N & (N - 1)) != 0 && !vfft_policy_f32_chains_only(N);
#endif
    for (p = 2; p <= VFFT_POLICY_CHAIN_MAX_PRIME; p++)
        while (m % p == 0)
            m /= p;
    return m > 1; //! what is left is a product of primes above the chain radices
}

//! Tells whether N is prime, by trial division: at most 4096 steps up to 2^24, once in a create.
static inline int vfft_policy_is_prime(int N)
{
    int d;
    if (N < 2) return 0;
    if (N % 2 == 0) return N == 2;
    for (d = 3; (long long)d * d <= N; d += 2)
        if (N % d == 0) return 0;
    return 1;
}

//! Divides every prime up to the largest chain radix out of n, and returns what is left.
static inline int vfft_policy_rough47(int n)
{
    int q;
    for (q = 2; q <= VFFT_POLICY_CHAIN_MAX_PRIME; q++)
        while (n % q == 0) n /= q;
    return n;
}
//! Tells whether r, with no prime factor up to 47, is prime: odd trial divisors from 53.
static inline int vfft_policy_rough47_is_prime(int r)
{
    int q;
    for (q = 53; (long long)q * q <= r; q += 2)
        if (r % q == 0) return 0;
    return 1;
}
/*!
 * @brief Tells whether a request is a lane-major batch that the library serves.
 *
 * In a lane-major batch of K transforms, element e of transform t stands at z[2 (e K + t)]:
 * the K transforms run side by side, and a pass over columns serves them with no pass over
 * rows (il/rank1/lm_batch_il.h). The two geometries of a batch are never measured against
 * each other in a create: a request that names lane-major is served lane-major, or refused
 * with the reason. For an interleaved request with a batch count of at least 2, what is
 * admitted:
 * @verbatim
 *   C2C, rank 1 to 7     the request names VFFT_BATCH_LANE_MAJOR; every extent at least 2
 *   real, rank 1         R2C and C2R, N of at least 2, in both placements; the geometry
 *                        named or not: lane-major is the default of a real interleaved
 *                        batch
 *   real, rank 2 to 7    the geometry named; every extent at least 2
 * @endverbatim
 * An even last extent of at least 4 runs the half-length chain with a fold; 2 and an odd one up
 * to 11 run one real kernel over all the lanes (vfft_policy_lm_real_short); a longer odd one
 * reads the lanes in pairs as complex lanes (il/rank1/lm_pair_il.h).
 *
 * @param cfg  the request
 * @return 1 when it is a lane-major batch that is served
 */
static inline int vfft_policy_batch_lane_major(const vfft_cfg_t *cfg)
{
    if (!cfg || cfg->dims > 7 || cfg->layout != VFI_LAYOUT_IL || cfg->howmany < 2)
        return 0;
    //! C2C, rank 1 to 7: the geometry named, and every extent at least 2.
    if (cfg->transform == VFFT_C2C)
    {
        int i;
        if (cfg->batch_geom != VFFT_BATCH_LANE_MAJOR || cfg->n[0] < 2)
            return 0;
        for (i = 1; i < cfg->dims; i++)
            if (cfg->n[i] < 2)
                return 0;
        return 1;
    }
    //! Real, rank 4 to 7: named; every extent at least 2.
    if (cfg->dims > 3)
    {
        int i;
        if (!(cfg->transform == VFFT_R2C || cfg->transform == VFFT_C2R) || cfg->batch_geom != VFFT_BATCH_LANE_MAJOR)
            return 0;
        for (i = 0; i < cfg->dims; i++)
            if (cfg->n[i] < 2)
                return 0;
        return 1;
    }
    //! Real, rank 3: named; every extent at least 2.
    if (cfg->dims == 3)
        return (cfg->transform == VFFT_R2C || cfg->transform == VFFT_C2R) &&
               cfg->batch_geom == VFFT_BATCH_LANE_MAJOR && cfg->n[0] >= 2 && cfg->n[1] >= 2 && cfg->n[2] >= 2;
    //! Real, rank 2: named; every extent at least 2.
    if (cfg->dims == 2)
        return (cfg->transform == VFFT_R2C || cfg->transform == VFFT_C2R) &&
               cfg->batch_geom == VFFT_BATCH_LANE_MAJOR && cfg->n[0] >= 2 && cfg->n[1] >= 2;
    //! Real, rank 1: N of at least 2, in both placements, the geometry named or not.
    if (cfg->transform == VFFT_R2C || cfg->transform == VFFT_C2R)
        return (cfg->batch_geom == VFFT_BATCH_LANE_MAJOR || cfg->batch_geom == VFFT_BATCH_DEFAULT) && cfg->n[0] >= 2;
    return 0;
}

/*!
 * @brief Tells whether a lane-major real batch of the last extent L runs one real kernel over
 *        all its lanes (il/rank1/lm_pair_il.h) instead of its lanes in pairs.
 *
 * A short transform is one kernel that reads the L reals of a lane and writes its bins: one
 * read and one write of the plane, where the lanes in pairs read and write it three times
 * (the pass, the separation, and the pass's own scratch). The one-kernel real transform
 * (il/real/zrm.h) holds its values in registers up to 11 points; from 13 on it spills, and the
 * pair is faster. L = 2 is the two-point butterfly. An even L of 4 or more is not here: it
 * runs the half-length chain with a fold.
 *
 * @param L  the last extent
 * @return 1 for L = 2 or an odd L from 3 to 11
 */
static inline int vfft_policy_lm_real_short(int L)
{
    return L == 2 || ((L & 1) && L >= 3 && L <= 11);
}

/*!
 * @brief Tells whether a serial lane-major C2C batch of scrambled order runs in dense tiles.
 *
 * A chain of kernels runs in dense tiles: lanes are copied into a small dense buffer,
 * transformed there, and copied back. That never loses to walking the plane, whose columns
 * collide in the cache; a chain of one stage is another matter (vfft_policy_lm_walk_races).
 * A chain that opens with a Rader stage walks the plane: the cost of the Rader stage hides the
 * collisions, and the copies of a tile only add to it, so no widths are measured for it. The
 * widest tile stays below K: the whole plane as one tile would be the walk plus two copies.
 * With fewer than eight lanes there is no width, and the walk serves. The real batches and
 * natural order are not under this rule: they measure their forms themselves.
 *
 * @param rader_stage  1 when the chain opens with a Rader stage
 * @return 1 for dense tiles, 0 for the walk
 */
static inline int vfft_policy_lm_serial_tiles(int rader_stage)
{
    return !rader_stage;
}

/*! 1: a serial lane-major C2C batch whose chain has one stage times the walk over the plane beside
 *  its dense tiles (vfft_policy_lm_walk_races). Such a chain reads the plane once and writes it once,
 *  and a tile adds two copies to that. The walk wins while the rows that the kernel takes together
 *  find room in the L1 data cache: a short axis, or a batch whose rows are no power of two apart.
 *  Where they collide the tile wins, so neither is taken by rule. On several threads the plan keeps
 *  a scratch for its serial tile, so the form that was timed is the form that runs, from the row too.
 *  In double the measuring planner times the tiles alone; the estimate takes the walk. */
#define VFFT_POLICY_LM_WALK (VFFT_CX_BYTES == 8)
/*! Tells whether the walk is timed.
 *
 *  @param one_stage  1 when the chain has one stage */
static inline int vfft_policy_lm_walk_races(int one_stage)
{
    return VFFT_POLICY_LM_WALK && one_stage;
}

/*!
 * @brief Tells whether Bluestein's method is measured against a column chain.
 *
 * Only where the chain opens with a Rader stage. A chain of kernels, odd radices included,
 * is one pass of kernels over the axis. Bluestein's method is two transforms of a length of
 * at least 2N - 1 and three passes over it, so it cannot win there. The cost of a Rader
 * stage depends on the factors of p - 1, so against such a chain the two are measured. This
 * holds for the column axes of 2D plans, of 3D plans and of lane-major batches alike.
 *
 * @param rader_stage  1 when the chain opens with a Rader stage
 * @return 1 when Bluestein's method takes part
 */
static inline int vfft_policy_il2d_blu_races(int rader_stage)
{
    return rader_stage;
}

/* Which forms of a 2D C2C plan are measured on a column that is composite or odd
 * (il/rank2/fft2d_create_il.h asks). Each form below wins nowhere, or almost nowhere, under
 * the conditions that its rule names, and every form that is measured costs planning time. A
 * form that a rule leaves out is neither built nor timed. A row that names a form left out
 * is measured again, and is never served by another form. The rules do not apply to columns
 * that are a power of two or that need the prime engine, nor to real plans, 3D plans and
 * lane-major batches.
 *
 * A column is composite (even) or odd when N1 is not a power of two and every prime factor
 * of it is a chain radix. The level of a plane is the cache that holds its input and its
 * output together, two complex values for each point. */
/*! The kind of a column length: 1 composite, 2 odd, 0 neither (a power of two, or a length for
 *  the prime engine). */
static inline int vfft_policy_il2d_colclass(int N1)
{
    if (N1 < 2 || (N1 & (N1 - 1)) == 0 || (VFFT_CX_BYTES == 8 ? _fcp_rough(N1) > 1 : vfft_policy_prime_cell(N1)))
        return 0;
    return (N1 & 1) ? 2 : 1;
}
//! The level of a plane: 1 fits the L1 data cache, 2 fits L2, 3 fits L3, 4 fits none.
static inline int vfft_policy_il2d_level(int N1, long long lanes)
{
    const long long b = 2LL * VFFT_CX_BYTES * (long long)N1 * lanes; //! the input and the output
    const long long l1 = vfft_cpu_l1d_bytes(), l2 = vfft_cpu_l2_bytes(), l3 = vfft_cpu_l3_bytes();
    if (b <= l1)
        return 1;
    if (b <= l2)
        return 2;
    return (l3 <= 0 || b <= l3) ? 3 : 4; //! a CPU without L3: nothing is past it
}
//! Defined below, with the limits of the prime engine.
static inline int vfft_policy_c2c_1d_served(long long N);
#ifdef VFFT_FLOAT
static inline int vfft_policy_f32_served(long long N); //!< likewise
#endif
/*! The turn: not on an odd column, nor on a composite one on one thread above the L1 data
 *  cache. Its child is the in-place 1D plan of N1, so there is no turn where no 1D engine
 *  serves N1 (vfft_policy_c2c_1d_served): the create would only try a child that cannot be
 *  built, and the estimate would carry the recipe of a plan that does not exist. */
static inline int vfft_policy_il2d_turn_races(int N1, long long N2, int T)
{
    const int c = vfft_policy_il2d_colclass(N1);
    if (!vfft_policy_c2c_1d_served(N1))
        return 0;
    return !(c == 2 || (c == 1 && T <= 1 && vfft_policy_il2d_level(N1, N2) > 1));
}
//! The banded walk: not on one thread where the plane fits L2.
static inline int vfft_policy_il2d_bands_race(int N1, long long N2, int T)
{
    return !(T <= 1 && vfft_policy_il2d_colclass(N1) && vfft_policy_il2d_level(N1, N2) <= 2);
}
//! The serial form at several threads: not above the L1 data cache.
static inline int vfft_policy_il2d_serial_races(int N1, long long N2, int T)
{
    return !(T > 1 && vfft_policy_il2d_colclass(N1) && vfft_policy_il2d_level(N1, N2) > 1);
}
//! The threaded blocks: not on a composite column past L3, nor on an odd column that needs L3.
static inline int vfft_policy_il2d_blocks_race(int N1, long long N2, int T)
{
    const int c = vfft_policy_il2d_colclass(N1), L = vfft_policy_il2d_level(N1, N2);
    return !(T > 1 && ((c == 1 && L == 4) || (c == 2 && L == 3)));
}
// How many stages more than the fewest a column chain may have and still be measured.
#ifndef VFFT_POLICY_IL2D_CHAIN_EXTRA
#define VFFT_POLICY_IL2D_CHAIN_EXTRA 1
#endif
/*!
 * @brief Tells whether a column chain takes part in the race of chains of a 2D C2C plan.
 *
 * On a composite or odd column, on one thread, the race takes the chains with at most
 * VFFT_POLICY_IL2D_CHAIN_EXTRA stages more than the fewest (of two or more) that compose N1.
 * A longer chain is neither built nor timed, and a row that names one is measured again. A
 * chain of many small radices used to win where a stage of 15 or more inputs crowded one
 * set of the L1 data cache. The buffers of the natural pass stand at a padded row pitch
 * (VFFT_IL2D_NAT_PITCH, il/rank2/il2d_col.h), which removes that crowding, and with it the
 * case for the long chains: the rule depends on that pitch. A chain of one stage always
 * takes part. Powers of two and lengths for the prime engine are not under the rule. It holds
 * under the key of a 2D complex plan, which every plan built as one has: the plan of a 2D
 * request and the copies of a batch of them, the plane child of a plan of rank 3 and above,
 * the column of the real axis of a 2D real plan, and the 2D child of the four-step
 * (_il2d_chain_cap in il/rank2/il2d_tier.h). The columns of a real plan, the axes of a plan
 * of rank 3 and above, and lane-major batches have keys of their own, and are not under it.
 *
 * @param N1      the column length
 * @param T       the thread count
 * @param nst     the stages of the chain
 * @param fewest  the fewest stages, of two or more, among the chains of N1
 * @return 1 when the chain takes part
 */
static inline int vfft_policy_il2d_chain_races(int N1, int T, int nst, int fewest)
{
    return !(T <= 1 && nst >= 2 && nst > fewest + VFFT_POLICY_IL2D_CHAIN_EXTRA && vfft_policy_il2d_colclass(N1));
}
/*!
 * @brief Lists the strip widths at which the rows-first form of a 2D plan is measured.
 *
 * A plan of natural order on one thread runs its column chain out of place twice over the
 * plane and then its rows in place. On a composite or odd column the sweep of the last
 * column stage costs the moving of data, not the arithmetic. The other order
 * (_il2d_rfw_exec, il/rank2/il2d_tier.h) runs the rows first, from source to destination,
 * and then the chain in place on the destination, strip by strip through a dense buffer, so
 * that the stores of a strip land on the lines that its loads have just fetched. It is a
 * candidate, measured on the whole transform against the form that the race of the axis
 * chose (_il2d_rfw_race_1t). The widths are those of the list below that are narrower than
 * the plane and whose strip fits the L1 data cache twice, once for the buffer and once for
 * the plane's own lines. One thread, composite and odd columns only.
 *
 * @param N1   the column length
 * @param N2   the row length
 * @param T    the thread count
 * @param out  receives the widths, the widest first
 * @param max  the room in out
 * @return how many widths were written; 0 when the form does not take part
 */
static inline int vfft_policy_il2d_rowsfirst_widths(int N1, long long N2, int T, int *out, int max)
{
    static const int SW[] = { 8, 16, 32, 64, 128, 256 };
    const long long l1 = vfft_cpu_l1d_bytes();
    int i, n = 0, all[6];
    if (T > 1 || !vfft_policy_il2d_colclass(N1) || l1 <= 0)
        return 0;
    for (i = 0; i < 6; i++)
        if ((long long)SW[i] < N2 && 2LL * (long long)N1 * SW[i] * VFFT_CX_BYTES <= l1)
            all[n++] = SW[i];
    for (i = 0; i < n && i < max; i++)
        out[i] = all[n - 1 - i]; //! the widest first
    return n < max ? n : max;
}
/*!
 * @brief Tells whether the finished rows of a natural last stage are stored through the cache.
 *
 * The natural last stage that runs the rows of a block in its work buffer writes the finished
 * rows to the plane either with ordinary stores or with stores that bypass the cache
 * (_il2d_row_stream, il/rank2/il2d_cols.h). The bypass is right for a plane that the caches
 * cannot hold: an ordinary store would first fetch the lines that it overwrites. On a plane
 * that the caches hold, the bypass only pushes the result out of them, and whoever reads the
 * result next fetches it from memory. An output is computed to be read, so the rule serves
 * the reader: the rows go through the cache where the three planes of the walk (the source,
 * the plane before the last stage, the destination) fit L2 together, or where the input and
 * the output of the plane take less than half of L3; everywhere else they bypass it. A cache
 * size that the CPU does not report admits nothing.
 *
 * @param N1     the column length
 * @param lanes  the row length, in complex elements
 * @return 1 for ordinary stores, 0 for stores that bypass the cache
 */
static inline int vfft_policy_il2d_rows_cached(int N1, long long lanes)
{
    const long long l2 = vfft_cpu_l2_bytes(), l3 = vfft_cpu_l3_bytes();
    const long long plane = (long long)N1 * lanes * VFFT_CX_BYTES;
    return (l2 > 0 && 3 * plane <= l2) || (l3 > 0 && 4 * plane < l3);
}
/*!
 * @brief The same for a plane that is one of several: the planes of a volume, or of a batch.
 *
 * The reader of the result reads all of them, so in the float library the rule is the one of a
 * single plane for the bytes of all planes together. The double library stores the rows of such
 * a plane past the cache whatever their size.
 *
 * In a volume that runs its planes first (VFFT_POLICY_ILND_PLANES_FIRST), the reader is axis 0 of
 * the same transform. Past the cache is then right only where the cache would have lost the rows
 * in any case: where the last level does not hold the volume and its source.
 *
 * @param N1      the column length
 * @param lanes   the row length, in complex elements
 * @param planes  the planes of the volume or of the batch; 1 for a plan of its own
 * @param again   the planes that the first axis of the volume reads again; 0 for none
 * @return 1 for ordinary stores, 0 for stores that bypass the cache
 */
static inline int vfft_policy_il2d_part_rows_cached(int N1, long long lanes, size_t planes, size_t again)
{
#ifdef VFFT_FLOAT
    if (again)
    {
        const long long l2 = vfft_cpu_l2_bytes(), l3 = vfft_cpu_l3_bytes(), last = l3 > 0 ? l3 : l2;
        return last <= 0 || 2 * (long long)N1 * lanes * (long long)again * VFFT_CX_BYTES <= last;
    }
    return vfft_policy_il2d_rows_cached(N1, lanes * (long long)planes);
#else
    (void)again;
    return planes == 1 && vfft_policy_il2d_rows_cached(N1, lanes);
#endif
}
/*! Tells whether complex plans of rank 2 and above race forms that store their finished rows past
 *  the cache through a staging (_il2d_digit_past in il/rank2/il2d_cols.h), where the caches do not
 *  hold the data (vfft_policy_il2d_part_rows_cached). The double library does not race them. */
#define VFFT_POLICY_IL_PAST (VFFT_CX_BYTES == 8)
/*!
 * @brief Gives the columns that one call of a stage kernel puts into that staging.
 *
 * R rows of them fill half of the L1 data cache; the input of the kernel comes through the other
 * half.
 *
 * @param R  the rows that the kernel stores: its radix
 * @return the columns, a multiple of 16
 */
static inline size_t vfft_policy_il2d_past_run(int R)
{
    const size_t n = ((size_t)vfft_cpu_l1d_bytes() / 2 / ((size_t)R * VFFT_CX_BYTES)) & ~(size_t)15;
    return n < 16 ? 16 : n;
}
/*!
 * @brief Gives the planes that a race of one plane of a volume or of a batch goes through in turn.
 *
 * Where the caches do not hold all the planes, every plane is cold when its turn comes. A race on
 * one plane would find it warm, and choose the wrong form. So the race goes on to the next plane
 * with every run, over as many of them as fill the last cache twice.
 *
 * @param bytes   the source and the destination of one plane
 * @param planes  the planes of the volume or of the batch
 * @return the planes, 1 or more
 */
static inline size_t vfft_policy_il2d_cold_planes(size_t bytes, size_t planes)
{
    const long l2 = vfft_cpu_l2_bytes(), l3 = vfft_cpu_l3_bytes(), last = l3 > 0 ? l3 : l2;
    const size_t n = last > 0 && bytes ? 2 * (size_t)last / bytes + 1 : 1;
    return n < planes ? n : planes ? planes : 1;
}
/*!
 * @brief Tells whether the plan that runs one transform of a contiguous batch is stored for the batch,
 *        and not shared with the plan of a single transform.
 *
 * A single transform that the caches hold is raced warm. In a batch that they do not hold, the same
 * transform is raced cold (vfft_policy_il2d_cold_planes), and other forms win: the choice of one is
 * the wrong one for the other. A batch that the caches hold races what the single transform races;
 * and a transform that the last cache does not hold is cold in its own race too. Both share its row.
 * In double no race depends on it, and the row is always shared.
 *
 * @param N1       the extent of the first axis
 * @param rest     the product of the other extents, in complex elements
 * @param K        the transforms of the batch
 * @param inplace  1 for a batch in place
 * @return 1 for rows of its own, on the row of the batch (one_)
 */
static inline int vfft_policy_pq_own_rows(int N1, long long rest, size_t K, int inplace)
{
    const long long l2 = vfft_cpu_l2_bytes(), l3 = vfft_cpu_l3_bytes(), last = l3 > 0 ? l3 : l2;
    return VFFT_POLICY_IL_PAST && K > 1 && !vfft_policy_il2d_part_rows_cached(N1, rest, K, 0) &&
           (inplace ? 1 : 2) * (long long)N1 * rest * VFFT_CX_BYTES <= last;
}
/*! Tells whether a tile width w is legal over K lanes in a serial lane-major batch: below K
 *  for scrambled order, up to K for natural order, where the whole plane may be one dense
 *  strip. A negative w is always legal. */
static inline int vfft_policy_lm_tile_ok(int w, size_t K, int nat)
{
    return w < 0 || (size_t)w < K || nat;
}

/*!
 * @brief Gives how many row blocks the row pass of a real 2D lane-major batch takes together.
 *
 * The row pass (il/rank2/lm_batch2dr_il.h) takes G row blocks, each of N2 points over K
 * lanes, through one dense buffer, so the chain sees G x K lanes, and the setup of a row is
 * paid once for the group. G is chosen so that:
 * @verbatim
 *   the buffer, 8 x N2 x G x K bytes, stays within a quarter of the L1 data cache, so that
 *       every stage runs in L1 beside the lines of the blocks themselves;
 *   a group has at most 32 lanes: past that the gain is flat and only the buffer grows;
 *   below eight lanes in a block, the group fills whole registers of four lanes (two blocks
 *       at 2 or 6 lanes, four at an odd count): a block of 2 or 3 lanes alone leaves every
 *       register half empty;
 *   a block of more than 16 lanes goes alone.
 * @endverbatim
 *
 * @param N1   the number of row blocks
 * @param N2   the row length
 * @param K    the lanes
 * @param l1d  the size of the L1 data cache, in bytes
 * @return the size of a group, in blocks; 1 for one block at a time
 */
static inline int vfft_policy_lm_row_group(int N1, int N2, size_t K, long l1d)
{
    const size_t cap = 32;
    size_t unit, G;
    if (N1 < 2 || N2 < 4 || K < 2 || K > cap / 2)
        return 1;
    unit = (K >= 8 || !(K & 3)) ? 1 : (K & 1) ? 4 : 2;
    G = (size_t)(l1d > 0 ? l1d / 4 : 0) / (8 * (size_t)N2 * K);
    if (G > cap / K)
        G = cap / K;
    G -= G % unit;
    if (G < unit)
        G = unit;
    if (G > (size_t)N1)
        G = (size_t)N1;
    return G >= 2 ? (int)G : 1;
}

/*!
 * @brief Tells whether a column length can open its chain with a Rader stage, and with which
 *        prime.
 *
 * A column length N1 whose part above the chain radices is one prime p, once, takes p as the
 * first stage of its column chain: a Rader stage, followed by a chain for N1 / p. That needs
 * p - 1 to have a chain itself: every prime factor of p - 1 is a chain radix, or p - 1 has
 * one prime q above them, once, whose q - 1 has chain radices only (one Rader stage inside
 * another, and no deeper). A column length that fails this takes Bluestein's method. This is
 * the arithmetic only; whether the kernels exist is the engine's answer
 * (il/rank2/il2d_cols.h).
 *
 * @param N1  the column length
 * @return the prime p, or 0
 */
static inline int vfft_policy_il2d_rader_prime(int N1)
{
    int p, r;
    if (N1 < 2) return 0;
    p = vfft_policy_rough47(N1);
    if (p == 1 || !vfft_policy_rough47_is_prime(p)) return 0;
    r = vfft_policy_rough47(p - 1);
    if (r == 1) return p;                           //! p - 1 has chain radices only
    if (!vfft_policy_rough47_is_prime(r)) return 0;
    return vfft_policy_rough47(r - 1) == 1 ? p : 0; //! one Rader stage inside the first, and no deeper
}

//! The largest inner transform that the prime engine can build: the limit of the four-step there.
#define VFFT_POLICY_INNER_MAX_N VFFT_K1FS_INNER_MAX_N
/*!
 * @brief Tells whether an engine of the 1D complex create other than Rader's method reaches N.
 *
 * The engines and their reach:
 *  - a power of two: the chains, ZTURN-T and the four-step, up to VFFT_K1FS_MAX_N;
 *  - any other length: the chains and ZTURN-T up to the lengths that are measured, and
 *    Bluestein's method while its inner transform of at least 2N - 1 points stays within
 *    VFFT_POLICY_INNER_MAX_N (the next power of two is one of its inner lengths); past that,
 *    the four-step where it splits N (vfft_k1fs_band_t).
 * A length below 2 has no 1D plan. Past these, only a prime has an engine left, Rader's
 * method (vfft_policy_c2c_1d_served).
 *
 * @param N  the length
 * @return 1 when one of these engines may serve N
 */
static inline int vfft_policy_c2c_1d_served_nonrader(long long N)
{
    if (N < 2 || N > INT_MAX)
        return 0;
    if ((N & (N - 1)) == 0)
        return N <= VFFT_K1FS_MAX_N;
    return 2 * N - 1 <= (long long)VFFT_POLICY_INNER_MAX_N || vfft_k1fs_band_t((int)N, 1);
}
//! The prime engine's own answer for Rader's method past ZTURN-T (il/rank1/k1_commit.h).
static int _ilprime_rader_fs_fd_ok(int N);
/*!
 * @brief Tells whether a 1D complex plan of N can be served: 0 where no engine of the 1D
 *        create reaches N.
 *
 * The engines other than Rader's method answer by their reach
 * (vfft_policy_c2c_1d_served_nonrader). Past it, a prime still has Rader's method, with its
 * inner transform of N - 1. Of the inner transforms of the prime engine, only two kinds reach
 * such a length: a split of the four-step and a flat chain with a Rader stage, and the engine
 * answers whether one of them may build (_ilprime_rader_fs_fd_ok in il/rank1/k1_commit.h).
 * Any other length has nothing there.
 *
 * Several plans hold the in-place 1D plan of one of their axes as a child that they may go
 * without: the turned prime pass of a Bluestein column (il/rank2/il2d_tier.h), the turned walk
 * of a 2D plane (vfft_policy_il2d_turn_races). They offer it only where this rule allows it,
 * and so does the estimate that plans them. Where it allows it, the child may still fail to
 * build (a split of the four-step whose sides do not build), and the create then goes
 * without it. Where it does not, no candidate of the 1D create can build.
 *
 * @param N  the length
 * @return 1 when an engine may serve N, in place or out of place
 */
static inline int vfft_policy_c2c_1d_served(long long N)
{
#ifdef VFFT_FLOAT
    return vfft_policy_f32_served(N);
#endif
    if (vfft_policy_c2c_1d_served_nonrader(N))
        return 1;
    return N > 2 && N <= INT_MAX && vfft_policy_is_prime((int)N) && _ilprime_rader_fs_fd_ok((int)N);
}
/*!
 * @brief Tells whether N is a composite that needs the prime engine and cannot be served by it.
 *
 * A composite N with a prime factor above the chain radices can use Bluestein's method only
 * (Rader's needs a prime N), and its inner transform, of at least 2N - 1 points, cannot be
 * built past VFFT_POLICY_INNER_MAX_N. Such an N is served only where the four-step can split
 * it (vfft_policy_c2c_1d_served_nonrader). With no engine there is nothing to measure, and
 * the create refuses at once.
 *
 * @param N  the length
 * @return 1 when no engine serves N
 */
static inline int vfft_policy_prime_cell_unservable(int N)
{
#ifdef VFFT_FLOAT
    return !vfft_policy_f32_served(N);
#endif
    return vfft_policy_prime_cell(N) && !vfft_policy_is_prime(N) && !vfft_policy_c2c_1d_served_nonrader(N);
}

/*! Tells whether the create may turn to the prime engine where no other engine was built. In the float
 *  library it may not where FCP has the length to itself: there the create of FCP ran out of memory. */
static inline int vfft_policy_prime_engine(int N)
{
    return VFFT_CX_BYTES == 16 || vfft_policy_prime_cell(N);
}

/*! The threads of the prime engine in the race for the one-thread row. In the float library it meets chains on
 *  one thread there, and those for T threads in the race at T; where it is alone it is built for the request. */
static inline int vfft_policy_prime_threads(int N, int T)
{
    return VFFT_CX_BYTES == 8 && vfft_fcp_serves(N) ? 1 : T;
}
/*! Tells whether the prime engine takes part in the race at T threads: at one class of lengths
 *  (vfft_k1fs_prime_t_only), and in the float library where FCP has chains for a length that needs it. */
static inline int vfft_policy_prime_at_T(int N, int T)
{
    return VFFT_CX_BYTES == 8 ? T > 1 && vfft_policy_prime_cell(N) && vfft_fcp_serves(N) : vfft_k1fs_prime_t_only(N, T);
}

#ifdef VFFT_FLOAT
/*! Tells whether the float library runs Bluestein's method with a convolution of M points: M is a power of two or
 *  has no prime factor above 19. The plan of such an M needs no convolution of its own, so a row of the store
 *  cannot name a method that leads back to itself. */
static inline int vfft_policy_prime_inner(long long M)
{
    return M >= 4 && M <= VFFT_FCP_MAX_N && ((M & (M - 1)) == 0 || vfft_fcp_band(M));
}
/*! Tells whether the float library serves a 1D transform of N: every N from 2 to 16777216. A power of two has
 *  engines of its own, and FCP has chains. Any other N that is no prime can be split, and its largest prime factor
 *  is at most half of the longest length. Up to that length, 8388608, Bluestein's method serves a prime. A longer
 *  prime has Rader's method: its N - 1 is even, so it is no prime and has a plan by the rules above. */
static inline int vfft_policy_f32_served(long long N)
{
    return N >= 2 && N <= VFFT_FCP_MAX_N;
}
#define VFFT_POLICY_F32_BLUE_M 2 //!< how many lengths of its convolution Bluestein's method is measured with
/*! Lists them: of the even lengths from 2N - 1 on with no prime factor above 7, those whose transforms should be
 *  the shortest. A length counts for 2 % more points with each factor of two that it has less than eight, because
 *  its chain needs more odd radices, and shorter runs. A power of two counts for an eighth less: it has the kernels
 *  of ZCP. The planner times both on the whole convolution. The estimate takes the first on one thread, and compares
 *  both on several. Returns how many there are. */
static inline int vfft_policy_f32_blue_m(int N, int out[VFFT_POLICY_F32_BLUE_M])
{
    double cost[VFFT_POLICY_F32_BLUE_M];
    long long m;
    int n = 0, i;
    for (m = 2LL * N; m <= VFFT_FCP_MAX_N; m += 2)
    {
        long long rest = m;
        int twos = 0;
        double c;
        if (n == VFFT_POLICY_F32_BLUE_M && 0.875 * (double)m > cost[n - 1]) break; //! no later one can be shorter
        while (rest % 2 == 0) { rest /= 2; twos++; }
        while (rest % 3 == 0) rest /= 3;
        while (rest % 5 == 0) rest /= 5;
        while (rest % 7 == 0) rest /= 7;
        if (rest != 1) continue;
        c = (double)m * ((m & (m - 1)) == 0 ? 0.875 : twos < 8 ? 1.16 - 0.02 * twos : 1.0);
        if (n == VFFT_POLICY_F32_BLUE_M && c >= cost[n - 1]) continue;
        for (i = n < VFFT_POLICY_F32_BLUE_M ? n++ : n - 1; i > 0 && cost[i - 1] > c; i--)
        {
            cost[i] = cost[i - 1];
            out[i] = out[i - 1];
        }
        cost[i] = c;
        out[i] = (int)m;
    }
    return n;
}
/*! Tells whether Rader's method takes part for N: at a prime N where N - 1 has no prime factor above 47. With a
 *  larger one, both inner transforms have a stage of that radix, which takes longer than the longer transforms of
 *  Bluestein's method, or they are splits with convolutions of their own. So there it is only for the lengths that
 *  Bluestein's method does not reach. */
static inline int vfft_policy_f32_rader(int N)
{
    return vfft_policy_is_prime(N) && (vfft_policy_rough47(N - 1) == 1 || 2LL * N - 1 > VFFT_FCP_MAX_N);
}
/*! Gives the side N1 of the split of N (il/rank1/il_prime_split_f32.h): the largest prime factor of a length that is
 *  no prime. 0 for a prime, and for a length of FCP where that factor is at most VFFT_FCP_MAX_WHOLE: such a stage
 *  of a chain is faster than a pass of its own. */
static inline int vfft_policy_f32_split(int N)
{
    int rest = N, p;
    for (p = 2; (long long)p * p <= rest; p++)
        while (rest % p == 0 && rest > p) rest /= p;
    return rest < N && (rest > VFFT_FCP_MAX_WHOLE || !vfft_fcp_serves(N)) ? rest : 0;
}
/*! Tells whether the split of N on T threads is planned without Bluestein's method over all of N beside it, whose
 *  long transforms take minutes to plan. That method runs two transforms of 2N points or more, which is 4 log2(2N)
 *  levels of butterflies for each of the N points. The split runs two of about 2 N1 points in each column, or shorter
 *  ones, and then those of N2 = N / N1 points: 4 log2(2 N1) + log2(N2) levels. So it has 3 log2(N2) levels fewer: 15
 *  and more here, where its copy and its twiddles cost as much as a few. N2 has a chain here, and enough columns to
 *  keep the threads evenly busy. */
static inline int vfft_policy_f32_split_alone(int N, int T)
{
    const int N1 = vfft_policy_f32_split(N), N2 = N1 ? N / N1 : 0;
    return N2 >= 32 && N2 >= 2 * T && _fcp_rough(N2) == 1;
}
/*! Tells whether an axis of N rows has no chain of column kernels: a prime factor of N is above 19. Its columns
 *  go through the 1D plan of N (il/rank2/il2d_turned_f32.h). */
static inline int vfft_policy_il2d_turned(long long N)
{
    return _fcp_rough(N) > 1;
}
/*! Gives the columns of a block of that pass: 32, which are four lines of the cache in each row of the plane.
 *  Four neighbouring lines arrive sooner than single lines a row apart, and need one address translation. Where
 *  half of the L2 cache does not hold such a block, it has fewer columns, in whole lines. */
static inline size_t vfft_policy_il2d_turned_lanes(size_t N)
{
    const size_t fit = (size_t)vfft_cpu_l2_bytes() / 2 / (N * VFFT_CX_BYTES) & ~(size_t)7;
    return fit < 8 ? 8 : fit > 32 ? 32 : fit;
}
#endif

//! How many lengths of small factors Bluestein's method is measured with, beside the power of two.
#define VFFT_POLICY_ILPRIME_SMOOTH_M 3
/*!
 * @brief Lists the inner lengths that Bluestein's method is measured with.
 *
 * The convolution needs any M of at least 2N - 1. The next power of two is listed first, and
 * then the VFFT_POLICY_ILPRIME_SMOOTH_M smallest even lengths between 2N - 1 and it whose
 * prime factors are 2, 3, 5 and 7: the power of two can be nearly twice the smallest such
 * length. Even, because the pointwise product runs in pairs. This is a list to measure, not
 * a choice: the inner transforms of every length are timed on the whole convolution
 * (il/rank1/k1_commit.h).
 *
 * @param N    the length
 * @param out  receives the lengths, the power of two first
 * @param max  the room in out
 * @return how many were written
 */
static inline int vfft_policy_ilprime_blue_m(int N, int *out, int max)
{
    int n = 0, pow2 = 16, m;
    while (pow2 < 2 * N - 1)
        pow2 <<= 1;
    if (n < max)
        out[n++] = pow2;
    for (m = 2 * N - 1; m < pow2 && n < max && n < 1 + VFFT_POLICY_ILPRIME_SMOOTH_M; m++)
    {
        int r = m;
        if (m & 1)
            continue;
        while (r % 2 == 0) r /= 2;
        while (r % 3 == 0) r /= 3;
        while (r % 5 == 0) r /= 5;
        while (r % 7 == 0) r /= 7;
        if (r == 1)
            out[n++] = m;
    }
    return n;
}

//! The engines of a 1D interleaved complex transform, as the policy names them.
typedef enum
{
    VFFT_FAM_MONO = 0, //!< the one-kernel transforms: one call, every form
    VFFT_FAM_PAIR,     //!< the pairs, R1 x R2, with their kernel forms
    VFFT_FAM_CHAIN3,   //!< the three-stage chain
    VFFT_FAM_FLAT,     //!< the flat chain, for lengths with odd factors
    VFFT_FAM_ZTT,      //!< ZTURN-T at a power of two
    VFFT_FAM_ZTT_ODD,  //!< ZTURN-T at an odd number times a power of two
    VFFT_FAM_ZCP,      //!< ZCP: ZTURN-T with conjugate-pair twiddles, at a power of two
    VFFT_FAM_FS,       //!< the four-step
    VFFT_FAM_PRIME,    //!< the prime engine: Rader's or Bluestein's method, in the float library also a split
    VFFT_FAM_FCP,      //!< the flat chain of the float library, at the lengths of vfft_fcp_serves
    VFFT_FAM_NFAM
} vfft_fam_t;

//! The name of an engine, for a message.
static inline const char *vfft_policy_fam_name(vfft_fam_t f)
{
    static const char *N[VFFT_FAM_NFAM] = {"mono", "pair", "chain3", "flat", "ztt", "ztt_odd", "zcp", "fs", "prime", "fcp"};
    return (f >= 0 && f < VFFT_FAM_NFAM) ? N[f] : "?";
}

/*!
 * @brief Lists the engines that are measured for a cell.
 *
 * This is the map of the 1D interleaved complex transform: which engines take part at which
 * lengths. Where several are listed, all enter one race and the measurement decides. An
 * engine that is listed still answers for itself whether it has anything for N: a kernel, a
 * pair of radices, a chain. An empty list is a refusal, and never a reason to take the
 * engines of another range.
 * @verbatim
 *   Natural order
 *     a power of two that ZCP has    ZCP alone, with every chain and block that it lists. The
 *                                    child of R2C and C2R (for_real) has the two lines below
 *                                    instead
 *     in the float library a length  FCP where it serves N, with the chains that its search
 *     with a prime factor above 2    finds; the prime engine where N has a prime factor above
 *                                    19, unless vfft_policy_f32_chains_only leaves N to FCP
 *     another power of two from      ZTURN-T up to its limit, 262144; the four-step from its
 *     2048                           lowest length
 *     not a power of two, and the    the four-step and the flat chain; the prime engine too
 *     four-step can split it         when a prime factor is above the chain radices
 *     every other N                  the one-kernel transform, the pair and the three-stage
 *                                    chain; ZTURN-T where it serves N; the flat chain when N is
 *                                    not a power of two and ZTURN-T does not serve it; the
 *                                    prime engine when a prime factor needs it
 *
 *   Scrambled order: only engines that write scrambled order themselves
 *     a power of two in the range    ZTURN-T alone
 *     of ZTURN-T
 *     a power of two in the range    the four-step alone
 *     of the four-step
 *     odd x 2^a in the range of      ZTURN-T alone
 *     ZTURN-T
 *     not a power of two, and the    the four-step and the flat chain; the prime engine
 *     four-step can split it         when needed
 *     every other N that is not a    the engines of natural order, whose output is one
 *     power of two, and powers of    legal scrambled order; the flat chain in its
 *     two below 2048                 scrambled form when N is not a power of two
 *     any other power of two         nothing: refused
 * @endverbatim
 * Why the map looks like this. ZCP does the work of ZTURN-T with fewer operations and fewer
 * twiddles, and at the long lengths it makes two passes over the memory. At each length that it
 * has, it takes less time than every other engine, on one thread and on several, so nothing is
 * measured against it. It has natural order only, and only some builds have it
 * (vfft_zcp_band). The other engines serve the rest: ZTURN-T, to its limit, and the four-step,
 * from there on, exist in every build and in both orders. The child of R2C and C2R has them
 * too: its executors are written for their plans (il/real/zr2c.h). FCP stands alone because no
 * other engine has kernels for these lengths in the float library. There the prime engine serves
 * the lengths with a prime factor above 19 that FCP does not have, and the two are measured where
 * either may win (vfft_policy_f32_chains_only). At the other powers of two
 * from 2048 the pairs lose everywhere, and are left out. The prime engine serves the lengths
 * that no chain can hold: those with a prime factor above the chain radices. Where such a
 * length is composite and the four-step can split it, with the prime on one side, the four-step
 * and the flat chain are measured first, and the prime engine on the whole length only when
 * neither builds (_k1_il_plan_race_ex, il/rank1/k1_commit.h).
 *
 * @param c    the cell
 * @param out  receives the engines, in the sequence in which they are to be listed
 * @param max  the room in out
 * @return how many engines the cell has; it may be more than max
 */
static inline int vfft_policy_pool(const vfft_cell_t *c, vfft_fam_t *out, int max)
{
    const int N = c->N;
    const int pow2 = (N & (N - 1)) == 0;
    int n = 0;
#define VFFT__POOL_PUSH(f) \
    do                     \
    {                      \
        if (n < (max))     \
            out[n] = (f);  \
        n++;               \
    } while (0)
    //! Scrambled order: only engines that write scrambled order themselves, one for each range.
    if (c->ord == VW2_ORD_SCR)
    {
        if (vfft_policy_ztt_band(N))
        {
            VFFT__POOL_PUSH(VFFT_FAM_ZTT);
            return n;
        }
        if (pow2 && vfft_k1fs_band(N))
        {
            VFFT__POOL_PUSH(VFFT_FAM_FS);
            return n;
        }
        if (vfft_policy_ztt_odd_band(N))
        {
            VFFT__POOL_PUSH(VFFT_FAM_ZTT_ODD);
            return n;
        }
        /* Not a power of two, and the four-step can split it: the four-step and the flat
         * chain, both in scrambled order; the prime engine when a prime factor needs it. */
        if (!pow2 && vfft_k1fs_band_t(N, c->T))
        {
            VFFT__POOL_PUSH(VFFT_FAM_FS);
            VFFT__POOL_PUSH(VFFT_FAM_FLAT);
            if (vfft_policy_prime_cell(N))
                VFFT__POOL_PUSH(VFFT_FAM_PRIME);
            return n;
        }
        /* Outside those ranges, every engine that can answer a request for scrambled order
         * takes part: the engines of natural order, because natural order is one legal
         * scrambled order, and the flat chain's scrambled form when N is not a power of two. A
         * power of two from 2048 outside the ranges has no engine: the list stays empty. */
        if (!pow2 || N < 2048)
        {
            VFFT__POOL_PUSH(VFFT_FAM_MONO);
            VFFT__POOL_PUSH(VFFT_FAM_PAIR);
            VFFT__POOL_PUSH(VFFT_FAM_CHAIN3);
            if (vfft_policy_ztt_band(N))
                VFFT__POOL_PUSH(VFFT_FAM_ZTT);
            if (!pow2)
                VFFT__POOL_PUSH(VFFT_FAM_FLAT);
            if (vfft_policy_prime_cell(N))
                VFFT__POOL_PUSH(VFFT_FAM_PRIME); //! no chain holds N
        }
        return n;                                //! an empty list: the cell is refused
    }
    //! A power of two that ZCP has: ZCP alone.
    if (vfft_zcp_band(N) && !c->for_real)
    {
        VFFT__POOL_PUSH(VFFT_FAM_ZCP);
        return n;
    }
    //! The float library, not a power of two: FCP where it serves the length, and the prime engine.
    if (VFFT_CX_BYTES == 8 && !pow2 && !c->for_real)
    {
        if (vfft_fcp_serves(N))
            VFFT__POOL_PUSH(VFFT_FAM_FCP);
        if (vfft_policy_prime_cell(N))
            VFFT__POOL_PUSH(VFFT_FAM_PRIME);
        return n;
    }
    //! Another power of two from 2048: ZTURN-T to its limit, the four-step above, both at the limit.
    if (pow2 && N >= 2048)
    {
        if (N <= VFFT_ZTT_MAX_N)
            VFFT__POOL_PUSH(VFFT_FAM_ZTT);
        if (vfft_k1fs_band(N))
            VFFT__POOL_PUSH(VFFT_FAM_FS);
        return n;
    }
    /* Not a power of two, and the four-step can split it: its splits against the flat chain.
     * The prime engine is listed too where a prime factor is above the chain radices; it is
     * built only when no split builds. */
    if (!pow2 && vfft_k1fs_band_t(N, c->T))
    {
        VFFT__POOL_PUSH(VFFT_FAM_FS);
        VFFT__POOL_PUSH(VFFT_FAM_FLAT);
        if (vfft_policy_prime_cell(N))
            VFFT__POOL_PUSH(VFFT_FAM_PRIME);
        return n;
    }
    //! Every other N.
    if (vfft_policy_ztt_odd_band_nat(N))
        VFFT__POOL_PUSH(VFFT_FAM_ZTT_ODD);
    VFFT__POOL_PUSH(VFFT_FAM_MONO);
    VFFT__POOL_PUSH(VFFT_FAM_PAIR);
    VFFT__POOL_PUSH(VFFT_FAM_CHAIN3);
    if (!pow2 && !vfft_policy_ztt_odd_band_nat(N))
        VFFT__POOL_PUSH(VFFT_FAM_FLAT);  //! not a power of two, and not served by ZTURN-T
    if (vfft_policy_ztt_band(N))
        VFFT__POOL_PUSH(VFFT_FAM_ZTT);
    if (vfft_policy_prime_cell(N))
        VFFT__POOL_PUSH(VFFT_FAM_PRIME); //! a prime factor above the chain radices
#undef VFFT__POOL_PUSH
    return n;
}

/*!
 * @brief Tells whether the 1D interleaved complex path serves a cell at all.
 *
 * It does below 2048, at every N that is not a power of two, and at the powers of two of
 * ZTURN-T and of the four-step. This is wider than vfft_policy_races, on purpose: above the
 * limit of the races, an odd N is still served, by the prime engine, without a race. So the
 * two questions have two functions.
 *
 * @param c  the cell
 * @return 1 when the path serves it
 */
static inline int vfft_policy_k1_direct_cell(const vfft_cell_t *c)
{
    const int N = c->N;
    return N > 0 && (N < 2048 || (N & (N - 1)) != 0 ||
                     vfft_policy_ztt_band(N) || vfft_k1fs_band(N));
}

/*!
 * @brief Tells whether a request for scrambled order at this length can only be served by an
 *        engine that writes scrambled order itself.
 *
 * It can at a power of two, and at the odd-times-power-of-two lengths of ZTURN-T. There, a
 * request for scrambled order whose race produced no row gets no plan: a pair, which writes
 * natural order, is not a plan of scrambled order, and no other engine may stand in.
 * Elsewhere the engines of natural order take part, and a race without a row is simply no
 * result. The test is "a power of two, or ZTURN-T's odd range", and not "the list has one
 * engine": at 4 or 8, below ZTURN-T, the list holds the short engines, and the rule still
 * holds.
 *
 * @param c  the cell
 * @return 1 when only such an engine may serve
 */
static inline int vfft_policy_scr_writer_band(const vfft_cell_t *c)
{
    return ((c->N & (c->N - 1)) == 0) || vfft_policy_ztt_odd_band(c->N);
}

/*!
 * @brief Tells whether a cell is measured at all.
 *
 * A length above the limit of its kind (vfft_policy_race_max_n) is not: the planes that a
 * race needs are not worth it there. A length that no engine can serve is not either.
 *
 * @param c  the cell
 * @return 1 when a race may run
 */
static inline int vfft_policy_races(const vfft_cell_t *c)
{
    const int N = c->N;
    const int pow2 = (N & (N - 1)) == 0;
    const int oddband = vfft_policy_ztt_odd_band(N);
    if (vfft_policy_prime_cell_unservable(N))
        return 0; //! no engine could win: the create refuses, and names the limit
    if (vfft_fcp_serves(N))
        return 1;
    if (pow2 || vfft_k1fs_band_t(N, c->T))
        return (long)N <= (long)VFFT_K1FS_MAX_N;
    if (oddband)
        return (long)N <= (long)VFFT_ZTT_MAX_N;
    return (long)N <= (long)VFFT_K1_IL_PLAN_ODD_MAX_N;
}

/*!
 * @brief Gives the reason when a length cannot be the row length of a 2D or 3D plan.
 *
 * The rows of a 2D or 3D plan are 1D complex transforms of the last extent. Three kinds of
 * length are refused as rows: a length below 2 and a power of two above VFFT_K1FS_MAX_N,
 * where no 1D engine reaches (vfft_policy_c2c_1d_served); a length that is not a power of
 * two, above VFFT_K1_IL_PLAN_ODD_MAX_N, that the four-step cannot split; and a composite
 * length with a prime factor above the chain radices whose Bluestein inner transform passes
 * VFFT_POLICY_INNER_MAX_N. The first and the third kind have no 1D plan at all. A length of
 * the second kind may still have one through the prime engine (Bluestein's method while
 * 2N - 1 stays within VFFT_POLICY_INNER_MAX_N, or Rader's method). The measuring create
 * refuses it as a row all the same: it asks this before it measures its other axes, so that
 * such a request is refused at once and under its own name, and not after minutes inside the
 * create of its rows. A plan made by formulas measures nothing, and takes such a row
 * wherever a 1D plan serves the length (vfft_policy_c2c_1d_served).
 *
 * @param N         the row length
 * @param measured  1 for the measuring create; 0 for a plan made by formulas (the estimate,
 *                  and the create that builds its plan from the rows of the estimate)
 * @return the reason, or NULL when the length may be served
 */
static inline const char *vfft_policy_c2c_row_refused(int N, int measured)
{
#ifdef VFFT_FLOAT
    return vfft_policy_f32_served(N) ? NULL : "a length that the FP32 library does not serve (include/vfftf.h)";
#endif
    if (N < 2048 || (N & (N - 1)) == 0)
        return vfft_policy_c2c_1d_served(N) ? NULL
               : N < 2                      ? "a length below 2 (no 1D plan of one point)"
                                            : "a power of two above 16777216 (past the four-step's reach)";
    if ((long)N > (long)VFFT_K1_IL_PLAN_ODD_MAX_N && !vfft_k1fs_band_t(N, 1) && (measured || !vfft_policy_c2c_1d_served(N)))
        return (long)N > (long)VFFT_K1FS_MAX_N
                   ? "a non-power-of-two length above 16777216 (past the four-step's reach)"
                   : "a non-power-of-two length above 262144 with no four-step split (no divisor pair with both sides in "
                     "64..16384, or, with a prime factor above 47, a column side of 4..16384 and a row side of at most 262144)";
    if (vfft_policy_prime_cell_unservable(N))
        return "a composite length with a prime factor above 47 whose Bluestein inner (2N-1) passes the 33554432 inner ceiling";
    return NULL;
}

//! Tells whether one engine is among those that are measured for a cell.
static inline int vfft_policy_admits(const vfft_cell_t *c, vfft_fam_t f)
{
    vfft_fam_t pool[VFFT_FAM_NFAM];
    const int n = vfft_policy_pool(c, pool, VFFT_FAM_NFAM);
    int i;
    for (i = 0; i < n && i < VFFT_FAM_NFAM; i++)
        if (pool[i] == f)
            return 1;
    return 0;
}

/*! The room for the column chains of one length. The column axis of a 2D or 3D plan lists
 *  every ordered composition of N1 over the radices (_il2d_enum_rec, il/rank2/il2d_cols.h)
 *  and measures them all. This is the storage and not a limit: the largest list up to
 *  N1 = 200000 has 720 chains (780 in the float library), and a list that does not fit is
 *  reported by the lister. It stands here, ahead of every user, because the four-step sizes
 *  arrays by it (il/rank1/k1_fourstep.h) and is included long before the lister. */
#define VFFT_IL2D_POOL_MAX 1024
//! The most chains in one heat of that race; the winners of the heats meet in a final.
#define VFFT_IL2D_HEAT 32
/*! The stages of a column chain. The lister offers every composition of up to
 *  VFFT_IL2D_CHAIN_REACH stages. A length with none there takes every composition of the
 *  fewest stages that compose it, up to VFFT_IL2D_CHAIN_MAX, the most that a column
 *  description holds: the odd radices are single factors up to 47, so 12005 = 5 x 7^4 needs
 *  five stages. Without that, such a length would have no chain, and its column pass would
 *  take Bluestein's method, which is several times slower. A length with a chain within the
 *  reach keeps exactly that list: fewer stages are fewer passes over the plane. */
#define VFFT_IL2D_CHAIN_REACH 4
#define VFFT_IL2D_CHAIN_MAX 8

/*! The widths of a column band that the 2D complex, the 2D real and the 3D plans may measure.
 *  It is a list to measure: the race decides. The lists of strip widths are not here: the 2D
 *  and the 3D plans have different ones, on purpose. */
static const int VFFT_IL2D_WL_LADDER[] = {8, 16, 32, 64, 128, 256};
/*! The tile widths of ZTURN-T, in points, that the planner measures beside no tiles at a power
 *  of two (il/planning/dp_planner_il.h). The estimate keeps its tile width in that range. */
static const int VFFT_ZTT_TILE_LADDER[] = {1024, 2048};
#define VFFT_ZTT_TILE_LADDER_N \
    ((int)(sizeof VFFT_ZTT_TILE_LADDER / sizeof VFFT_ZTT_TILE_LADDER[0]))
/*! The radices of a column chain beside the powers of two, in the sequence of the lister
 *  (il/rank2/il2d_cols.h), as lists: X(r) for each. The estimate reads the odd ones too.
 *
 *  Those of the first list have a kernel with twiddles and one without them. Those of the second have
 *  the one without only, so they can only close a chain. In double precision a column of 2 x prime has
 *  no other chain. The float library has the radices of FCP (il/rank1/il_flatcp_band.h). The one
 *  above 19 with twiddles is 25: without it 5^10 would take more stages than a chain can have. */
#if VFFT_FCP_ON
#define VFFT_IL2D_COL_ODD_RADICES(X) X(25) X(19) X(17) X(13) X(11) X(9) X(7) X(5) X(3)
#define VFFT_IL2D_COL_CLOSING_RADICES(X) X(28) X(24) X(21) X(20) X(15) X(14) X(12) X(10) X(6) X(2)
#else
#define VFFT_IL2D_COL_ODD_RADICES(X) \
    X(47) X(43) X(41) X(37) X(31) X(29) X(27) X(25) X(23) X(21) X(19) X(17) X(15) X(13) X(11) X(9) X(7) X(5) X(3)
#define VFFT_IL2D_COL_CLOSING_RADICES(X) X(26) X(22) X(14) X(12) X(10) X(6) X(2)
#endif
#define VFFT_IL2D_WL_LADDER_N \
    ((int)(sizeof VFFT_IL2D_WL_LADDER / sizeof VFFT_IL2D_WL_LADDER[0]))

/*! Finds the stage at which a band of width wl cuts a column chain: the first stage whose span
 *  divides wl. It is for a width that was admitted already, which always has one. Returns -1
 *  when there is none. */
static inline int vfft_policy_il2d_cut_of(int nst, const int *L, int wl)
{
    int s;
    for (s = 0; s < nst; s++)
        if (wl % L[s] == 0)
            return s;
    return -1;
}
/*! Tells whether a band width is legal for a column chain, and where it cuts: wl divides N,
 *  and the span of some stage divides wl. Returns the first such stage, or -1 when the width
 *  is not legal. */
static inline int vfft_policy_il2d_wl_cut(int N, int nst, const int *L, int wl)
{
    if (wl <= 0 || wl > N || N % wl != 0)
        return -1;
    return vfft_policy_il2d_cut_of(nst, L, wl);
}

/*! Tells whether the span of a stage may be measured as a band width: at least 8 rows, and
 *  legal for the chain. One test for the 2D complex, the 2D real and the 3D plans. The test
 *  against L2 (vfft_policy_fits_l2_lanes) stays beside it at each caller: it is about the
 *  hardware. */
static inline int vfft_policy_il2d_band_ok(int N, int nst, const int *L, int w)
{
    return w >= 8 && vfft_policy_il2d_wl_cut(N, nst, L, w) >= 0;
}

/*! Tells whether every worker of the queue of a contiguous batch starts on a range of planes of
 *  its own (_pq_tramp_own in il/rank2/plane_queue.h), in place of one counter for all. */
#define VFFT_POLICY_PQ_OWN (VFFT_CX_BYTES == 8)
/*!
 * @brief Tells whether the workers of that queue leave each other's planes alone.
 *
 * Where the input and the output of a range fit the L2 of a core, its planes stay there from one
 * execute to the next. Another core that takes one of them moves its lines first, and that lasts
 * longer than the plane itself. Every worker then runs its own range and no more, and the
 * caller, which waits for all of them in any case, helps a worker that is late. Where a range does
 * not fit, its planes come from farther away for every worker alike, and helping at once evens
 * out how long they wait for them.
 *
 * @param P      the planes of the batch
 * @param T      the workers
 * @param bytes  the input and the output of one plane
 * @return 1 when they do, 0 when a worker that is done helps the others at once
 */
static inline int vfft_policy_pq_stay(size_t P, int T, size_t bytes)
{
    const long long l2 = vfft_cpu_l2_bytes();
    return l2 > 0 && (P + (size_t)T - 1) / (size_t)T <= (size_t)l2 / (bytes ? bytes : 1);
}
/*!
 * @brief Gives the planes that a worker of that queue takes in one turn.
 *
 * About 16 KB of input and output, so that taking them costs nothing beside running them, but no
 * more than a quarter of a range, so that a range which a slow core has not finished can still be
 * shared.
 *
 * @param P      the planes of the batch
 * @param T      the workers
 * @param bytes  the input and the output of one plane
 * @return the planes of a turn, 1 or more
 */
static inline size_t vfft_policy_pq_turn(size_t P, int T, size_t bytes)
{
    const size_t by_size = 16384 / (bytes ? bytes : 1), quarter = P / (size_t)(T > 0 ? T : 1) / 4;
    const size_t n = by_size < quarter ? by_size : quarter;
    return n ? n : 1;
}

/*! Tells whether complex plans of rank 2 and above that never fork get executors of their own
 *  (_k2x_il2d_c2c_2k and _k3x_ilnd_c2c in il/il_execute.h), and rows that are one kernel are called
 *  without their plan (_il2d_rows_mono). A plane or a row takes half as long in float as in double,
 *  so the way through the general path weighs twice as much there: a plane of 4 x 4 takes less time
 *  than the way to its two kernels. */
#define VFFT_POLICY_IL_ND_EXEC (VFFT_CX_BYTES == 8)
/*! Whether a complex plan of rank 2 and above, or a lane-major batch of any rank, keeps a row
 *  for each placement (place=ip beside place=oop). In double one row serves both: the plan in
 *  place runs the choice that was measured out of place, or the other way round. In float each
 *  placement is measured for itself. The placement changes what a form costs: a walk that needs a
 *  second plane has one for nothing out of place and pays for it in place, where the plane alone may
 *  still lie in the last cache and the two no longer do. */
#define VFFT_POLICY_IL_ND_IP_ROWS (VFFT_CX_BYTES == 8)

/*! Tells whether a complex volume of rank 3 to 7 in natural order runs its planes before axis 0 in
 *  the forward direction too, as every backward transform does. Out of place the planes then go
 *  from the source to the destination, and axis 0, whose rows lie far apart, runs in place: it
 *  touches one volume and not two, so half as many lines compete for the same sets of the
 *  caches. In place the count of the passes is the same in both orders. The double library runs
 *  axis 0 first. */
#define VFFT_POLICY_ILND_PLANES_FIRST (VFFT_CX_BYTES == 8)

/*! Tells whether a 2D complex plan of natural order races the walk that runs the rows first, each
 *  to its scrambled place, and the column stages in place after them (il/rank2/il2d_srow.h),
 *  against the walks that run the columns first. A complex volume of rank 3 to 7 races it along its
 *  first axis, with whole planes as the rows, against its other forms. The double library runs the
 *  columns first. */
#define VFFT_POLICY_IL2D_SROW (VFFT_CX_BYTES == 8)

//! The longest row that a one-pass row kernel holds whole in registers: half the register file.
#define VFFT_POLICY_IL2D_ROW_WHOLE_MAX ((VFFT_IL_ZMM ? 16 : 8) * (VFFT_IL_VW / 2))
/*!
 * @brief Tells whether the one-pass row kernel is the row engine of a 2D C2C plan without a
 *        race.
 *
 * It is when the kernel exists and holds its row in the vector registers: a whole-row form
 * of up to VFFT_POLICY_IL2D_ROW_WHOLE_MAX points, which is half the register file (16 points
 * with 16 registers of 2, 64 with 32 registers of 4; twice that in the float library, whose
 * registers hold twice the points), or a split form (vfft_il_row_split).
 * The 1D plan for each row and the two-pass rows are then not measured against it: where
 * the row stays in the registers they do not win. A split form at a length that ZCP has
 * (vfft_zcp_band) is measured: ZCP needs fewer operations for a row, and the row kernel fewer
 * calls, so which one is faster depends on the plane and on the machine. The same rule serves
 * both vector widths, each by its own register file. The 2D estimate asks the same test.
 *
 * @param N2          the row length
 * @param has_kernel  1 when a one-pass row kernel exists for N2
 * @param split       1 when that kernel is a split form
 * @return 1 when the kernel is the row engine without a race
 */
static inline int vfft_policy_il2d_row_fixed(int N2, int has_kernel, int split)
{
    return has_kernel && (N2 <= VFFT_POLICY_IL2D_ROW_WHOLE_MAX || (split && !vfft_zcp_band(N2)));
}

/*!
 * @brief Tells whether a 2D C2R plan on one thread may run its column pass in place on the
 *        caller's spectrum, using the permission to destroy the input.
 *
 * A C2R request may allow the plan to overwrite its input (destroy_input). On one thread the
 * permission is used in one case: the column pass is a single kernel call (a chain of one
 * stage, or a one-kernel pass at N1), which runs in place on the caller's spectrum; the row
 * pass then reads it, and the plan's own plane for the column result is not touched. A chain
 * of two stages or more runs through its own buffer wherever it lands, so there is nothing
 * to save. Out of place only: in place the rule below covers it. Not on a column that takes
 * Bluestein's method or the turned pass. Only the request's own plan: a plan never passes
 * the permission to a child plan. There is no rule of size: a plan that is eligible measures
 * the in-place form against the form with its own plane, and takes the faster.
 *
 * @param cfg        the request
 * @param nthreads   the thread count
 * @param one_stage  1 when the column chain has one stage
 * @param nleaf      above 0 when a one-kernel column pass exists at N1
 * @param prime_col  1 when the column takes Bluestein's method or the turned pass
 * @return 1 when the form is a candidate
 */
static inline int vfft_policy_il2d_c2r_destroy_ok(const vfft_cfg_t *cfg, int nthreads, int one_stage,
                                                  int nleaf, int prime_col)
{
    return cfg && cfg->destroy_input && cfg->placement != VFFT_INPLACE &&
           cfg->transform == VFFT_C2R && nthreads <= 1 && !prime_col &&
           (one_stage || nleaf > 0);
}

/*!
 * @brief Tells whether the column pass of a 2D C2R plan lands on the caller's spectrum.
 *
 * Where the plan may overwrite its input (in place always; out of place with destroy_input),
 * the column pass, whatever its form and its threading, writes onto the caller's spectrum,
 * and the row pass reads it there. The plan's own plane for the column result is then
 * neither written nor read. It is always on, with no race: a second plane costs a pass three
 * transfers of each line where one plane costs two, and from about half of L3 for a plane,
 * two planes no longer fit where one does. Every column form gathers its part of the source
 * before it writes that part, so writing onto the source is safe.
 *
 * In place it holds at every thread count: on the caller's plane each row already stands
 * where its in-place row transform runs, while a private plane costs one more read and write
 * of the plane to move the rows back. Out of place it holds at several threads only: on one
 * thread the private plane costs nothing below L2, and the rows land with no copy. One
 * exception on one thread: a column pass that is one kernel at a pitch where it aliases
 * itself in place (vfft_policy_il2d_onek_aliases) keeps the private plane.
 *
 * @param cfg         the request
 * @param nthreads    the thread count
 * @param onek_alias  1 when the column pass is one kernel at an aliasing pitch
 * @return 1 when the column pass lands on the caller's spectrum
 */
static inline int vfft_policy_il2d_c2r_cols_inplace_ok(const vfft_cfg_t *cfg, int nthreads, int onek_alias)
{
    return cfg && cfg->transform == VFFT_C2R && !(onek_alias && nthreads <= 1) &&
           (cfg->placement == VFFT_INPLACE || (cfg->destroy_input && nthreads > 1));
}

//! The largest column length whose one-kernel column pass in place suffers from the alias.
#define VFFT_POLICY_IL2D_ALIAS_N1 63
/*!
 * @brief Tells whether a one-kernel column pass, run in place, would alias itself at this
 *        pitch.
 *
 * A column pass that is one kernel of N1 points, run in place on a plane whose row pitch is
 * 16 bytes past a multiple of 4096 (a row length N2 that is a multiple of 512), loads the
 * next pair of columns from lines whose low twelve address bits equal those of the stores
 * that it has just made. The processor cannot tell the two apart early, and the loads wait
 * for the stores. The loss is large at short columns and gone from 64 points. On a private
 * plane at another pitch there is no alias. This is a matter of one thread: at several
 * threads the pass on the caller's plane is the faster.
 *
 * @param N1   the column length
 * @param hp1  the row pitch of the spectrum plane, in complex elements: N2 / 2 + 1
 * @return 1 when the pass would alias
 */
static inline int vfft_policy_il2d_onek_aliases(int N1, size_t hp1)
{
    return N1 <= VFFT_POLICY_IL2D_ALIAS_N1 && hp1 % 256 == 1; //! 16 x hp1 bytes is 16 past a multiple of 4096
}

/*! The row engines of a 2D real plan, by the parity of N2. The row plan measures engines in
 *  the place of the rows (il/rank2/il2d_real_plan.h), and which engines are candidates
 *  follows the parity of N2, as in the 1D real create: at an even N2 the engines of even
 *  lengths, at an odd N2 the engines of odd lengths. An engine of even lengths that is asked
 *  at an odd N2 is not only slow: it builds, measures its child plan and records it before
 *  any check drops it. This one tells whether the engines of even lengths are candidates. */
static inline int vfft_policy_il2d_rows_even_door(int N2)
{
    return (N2 & 1) == 0;
}
//! Tells whether the engines of odd lengths are candidates at N2.
static inline int vfft_policy_il2d_rows_odd_door(int N2)
{
    return (N2 & 1) != 0;
}
/*! Tells whether a 2D real plane of N1 rows of N2 has a row pass. At an odd N2 each row runs
 *  through the 1D complex plan of N2. At an even N2 the rows are a contiguous batch of N1 1D
 *  real transforms, and the pass runs the plan of one transform that the wrapper of that
 *  batch holds (il/rank2/il2d_real_plan.h). The 1D create makes that wrapper for a batch of
 *  two or more only (vfft.c), so a plane of one row at an even N2 has no row pass. The 2D
 *  create and the estimate both refuse such a plane before they plan its column. */
static inline int vfft_policy_il2d_real_rows_run(int N1, int N2)
{
    return (N2 & 1) != 0 || N1 >= 2;
}

/*!
 * @brief Tells whether a request is an in-place 2D real transform that the library serves.
 *
 * In place, a 2D real transform works on one interleaved plane in which every row is padded
 * to 2 (N2 / 2 + 1) reals, the layout that FFTW and MKL use, with the output on the input.
 * Such a request measures its own forms and records them on its own in-place row: every
 * form that can run in place is a candidate. Admitted are R2C and C2R (a C2R in place
 * destroys its input by nature), one transform, any thread count, in natural order or with
 * no order named.
 *
 * @param cfg       the request
 * @param nthreads  not read: every thread count is served
 * @return 1 when the request is served
 */
static inline int vfft_policy_il2d_ip_ok(const vfft_cfg_t *cfg, int nthreads)
{
    (void)nthreads; //! not read: every thread count is served
    return cfg && (cfg->transform == VFFT_R2C || cfg->transform == VFFT_C2R) && cfg->dims == 2 && cfg->howmany == 1 &&
           cfg->layout == VFI_LAYOUT_IL && cfg->placement == VFFT_INPLACE &&
           (cfg->order == VFI_ORDER_DEFAULT || cfg->order == VFI_ORDER_NATURAL);
}
/*!
 * @brief Tells whether a request is a contiguous batch of in-place 2D real transforms that
 *        the library serves.
 *
 * K padded planes stand one after another, each the in-place plane of the rule above, and
 * the plane queue (il/rank2/plane_queue.h) runs them over the plan of one plane. R2C and
 * C2R, the contiguous geometry named or not, natural order or none named. It is a rule of
 * its own and not a wider form of the rule above: the create that owns the plane
 * (_vfft_create_outer, vfft.c) admits through the rule above and reads the pitch from the
 * plan of one plane, which the wrapper of the queue does not have.
 *
 * @param cfg  the request
 * @return 1 when the request is served
 */
static inline int vfft_policy_il2d_ip_batch_ok(const vfft_cfg_t *cfg)
{
    return cfg && (cfg->transform == VFFT_R2C || cfg->transform == VFFT_C2R) && cfg->dims == 2 && cfg->howmany >= 2 &&
           cfg->layout == VFI_LAYOUT_IL && cfg->placement == VFFT_INPLACE &&
           (cfg->batch_geom == VFFT_BATCH_DEFAULT || cfg->batch_geom == VFFT_BATCH_CONTIGUOUS) &&
           (cfg->order == VFI_ORDER_DEFAULT || cfg->order == VFI_ORDER_NATURAL);
}
/*!
 * @brief Gives the row pitch of the spectrum plane for a plan that owns its plane.
 *
 * The caller's pitch hp1 where it is harmless. Where 16 x hp1 bytes is 16 bytes before or
 * after a multiple of 4096, the pitch at which a one-kernel column pass in place aliases
 * itself (il/rank2/il2d_real_pitch.h), it is hp1 + 8. A plan at another pitch than hp1
 * measures the choices that depend on the pitch for itself, and records them in fields of
 * their own on the in-place row.
 *
 * @param hp1  the caller's row pitch, in complex elements: N2 / 2 + 1
 * @return the pitch that the plan uses, in complex elements
 */
static inline size_t vfft_policy_il2d_ip_pitch(size_t hp1)
{
    const size_t m = (16 * hp1) % 4096;
    return (m == 16 || m == 4096 - 16) ? hp1 + 8 : hp1;
}

/*!
 * @brief Tells whether the form with the real axis on N1 is a candidate for a 2D R2C plan.
 *
 * In this form (il/rank2/il2d_real_axis.h) the step from real to complex runs along the
 * columns: pairs of rows are packed into one complex row, the complex column chain runs at
 * N1 / 2, the fold is made across the columns, and complex transforms of length N2 run on
 * N1 / 2 + 1 rows. It is a candidate wherever it can be built and has a chance: an
 * interleaved, out-of-place R2C request with an even N1 of at least 4 and an odd N2, where
 * the rows of the usual form are the engines of odd lengths, each near the cost of a full
 * complex transform at a prime N2. The race against the usual form decides, with no rule of
 * size. An even N2 is not admitted: the form loses there. One thread, and only the
 * request's own plan.
 *
 * @param cfg       the request
 * @param nthreads  the thread count
 * @param N1        the first extent
 * @param N2        the last extent
 * @return 1 when the form is a candidate
 */
static inline int vfft_policy_il2d_raxis_ok(const vfft_cfg_t *cfg, int nthreads, int N1, int N2)
{
    return cfg && cfg->transform == VFFT_R2C && cfg->layout == VFI_LAYOUT_IL &&
           cfg->placement == VFFT_OUTOFPLACE && nthreads <= 1 &&
           N1 >= 4 && (N1 & 1) == 0 && (N2 & 1) != 0;
}

/*!
 * @brief Tells whether the fused walk is a candidate for a 2D real plan.
 *
 * In the fused walk (il/rank2/il2d_real_fuse.h) the row pass runs the set of rows that one
 * digit of the first column stage needs into a dense buffer, and the first column stage
 * reads that buffer at once; the later stages then run on one part of the plane at a time.
 * That saves one write and one read of the plane against rows first, columns after. It is a
 * candidate for every interleaved real request on one thread, and the race against the
 * usual walk decides, with no rule of size: the gain appears past L2, and a plan within L2
 * keeps the usual walk by its race. Both directions, each with its own result. Both
 * placements: the walk reads every row before its first write to the plane.
 *
 * @param cfg       the request
 * @param nthreads  the thread count
 * @return 1 when the form is a candidate
 */
static inline int vfft_policy_il2d_tfuse_ok(const vfft_cfg_t *cfg, int nthreads)
{
    return cfg && (cfg->transform == VFFT_R2C || cfg->transform == VFFT_C2R) &&
           cfg->layout == VFI_LAYOUT_IL && nthreads <= 1;
}

/*!
 * @brief Tells whether a 2D C2R plan may put its column result on a private plane at a
 *        shifted pitch.
 *
 * The pitch of the spectrum plane, hp1 = N2 / 2 + 1, is the caller's. Two planes that the
 * caller never sees may leave it, to avoid the pitch at which a one-kernel column pass in
 * place aliases itself (vfft_policy_il2d_onek_aliases; il/rank2/il2d_real_pitch.h):
 * @verbatim
 *   C2R   the plane of the column result, at hp1 + 1, or at hp1 + 3 where hp1 + 1 is itself
 *         at the aliasing pitch. The one-kernel pass writes it and the rows read it. Only
 *         where hp1 is odd: an even hp1 is off the aliasing pitch already.
 *   R2C   the one-kernel pass on a private plane at hp1 + 8, with the rows landing there and
 *         copied out afterwards. The copy pays only where the loss of the kernel was large.
 * @endverbatim
 * Both are candidates, measured against the plan as it stands on the whole transform, with
 * no rule of size. One thread: the threaded passes keep hp1.
 *
 * @param cfg       the request
 * @param nthreads  the thread count
 * @param N2        the last extent
 * @return 1 when the C2R form is a candidate
 */
static inline int vfft_policy_il2d_cxp_ok(const vfft_cfg_t *cfg, int nthreads, int N2)
{
    return cfg && cfg->transform == VFFT_C2R && cfg->layout == VFI_LAYOUT_IL &&
           nthreads <= 1 && ((N2 / 2 + 1) & 1) != 0;
}
//! The pitch of that plane: hp1 + 1, or hp1 + 3 where hp1 + 1 is at the aliasing pitch.
static inline size_t vfft_policy_il2d_cxp_pitch(size_t hp1)
{
    return ((16 * (hp1 + 1)) % 4096 == 0) ? hp1 + 3 : hp1 + 1;
}
//! Tells whether the R2C form on a private plane at a shifted pitch is a candidate.
static inline int vfft_policy_il2d_rcsk_ok(const vfft_cfg_t *cfg, int nthreads)
{
    return cfg && cfg->transform == VFFT_R2C && cfg->layout == VFI_LAYOUT_IL && nthreads <= 1;
}
//! The pitch of that plane: hp1 + 8.
static inline size_t vfft_policy_il2d_rcsk_pitch(size_t hp1)
{
    return hp1 + 8;
}

/*!
 * @brief Tells which pass a column axis of a 2D or 3D plan runs: the one that writes natural
 *        order, or the one that writes scrambled order.
 *
 * It follows the rank, the axis and the order, not the caller. A 2D plan runs the pass of
 * the request's order. In a 3D plan the first axis always runs the scrambled pass: a plan
 * of natural order puts its planes in order in its pass over planes, never in the column
 * pass (il/rank3/fftnd_il.h). The second axis runs the pass of the request's order. A race
 * must time the pass that this function names, and not the pass that the order of the row
 * suggests: at the first axis of a 3D plan those differ, and the race would time a pass
 * that the plan never runs.
 *
 * @param rank  the rank of the plan
 * @param axis  the axis, from 0
 * @param ord   VW2_ORD_NAT or VW2_ORD_SCR
 * @return 1 for the natural pass
 */
static inline int vfft_policy_rankn_axis_nat(int rank, int axis, int ord)
{
    if (rank >= 3 && axis == 0)
        return 0;
    return ord == VW2_ORD_NAT;
}
/*! The same for the lane-major batches of rank 2 and 3. Every axis of such a batch is a
 *  column pass and no pass over planes follows, so the first axis runs the pass of the
 *  request's order at every rank. The rule above does not apply: its scrambled first axis
 *  relies on a pass over planes, which a batch never runs. */
static inline int vfft_policy_lm_axis_nat(int ord)
{
    return ord == VW2_ORD_NAT;
}
/*!
 * @brief Tells whether an interleaved request may name scrambled order: where that order is
 *        served, written once.
 *
 * Scrambled order is a contract, not one permutation: a plan may leave its forward output in
 * any order that its own backward accepts, natural order included (_vfft_create_inner in
 * vfft.c). It is served for a complex transform up to rank 3: in 1D the engines write their
 * own order, and at rank 2 and 3 the column passes run the pass of the request's order (the
 * two rules above), for one transform and for either kind of batch. Above rank 3 no scrambled
 * form is built, and a real spectrum is natural by its nature. Who reads it:
 *   - the create (_vfft_create_inner in vfft.c). Its order check refuses scrambled order
 *     for every transform but VFFT_C2C, in either layout, before it reads this function;
 *     on the interleaved layout this function then adds the bound on the rank.
 *   - the estimate (_vfft_create_estimate in il/estimate/c2c_estimate_il.h), before any
 *     formula. It plans a request of rank 2 or 3 that names the order as its natural twin.
 *   - the creates of rank 3 to 7 (il/rank3/fftnd_il.h, il/rank3/lm_batch3d_il.h), so that
 *     neither builds a form it does not have. A request reaches them only through
 *     _vfft_create_inner, which has refused it already.
 * The split layout is not under this rule: its engines are natural by construction, and its
 * creates refuse the order themselves.
 *
 * @param cfg  the request
 * @return 1 when the request may name scrambled order
 */
static inline int vfft_policy_scr_ok(const vfft_cfg_t *cfg)
{
    return cfg && cfg->transform == VFFT_C2C && cfg->layout == VFI_LAYOUT_IL && cfg->dims <= 3;
}

/*!
 * @brief Tells whether a request is a 3D real transform that the library serves out of place.
 *
 * R2C and C2R, one transform, out of place (for in place see vfft_policy_ilndr_ip_ok),
 * natural order or none named (no real transform has a scrambled order), every extent at
 * least 2. One volume for each plan: a batch belongs to the queue of volumes
 * (vfft_policy_ilndr_batch_ok).
 *
 * @param cfg      the request
 * @param howmany  the batch count
 * @return 1 when the request is served
 */
static inline int vfft_policy_ilndr_ok(const vfft_cfg_t *cfg, size_t howmany)
{
    return cfg && (cfg->transform == VFFT_R2C || cfg->transform == VFFT_C2R) && cfg->dims == 3 && howmany == 1 &&
           cfg->layout == VFI_LAYOUT_IL && cfg->placement == VFFT_OUTOFPLACE &&
           (cfg->order == VFI_ORDER_DEFAULT || cfg->order == VFI_ORDER_NATURAL) &&
           cfg->n[0] >= 2 && cfg->n[1] >= 2 && cfg->n[2] >= 2;
}
/*!
 * @brief Tells whether a request is an in-place 3D real transform that the library serves.
 *
 * One volume in which every row is padded to 2 (N3 / 2 + 1) reals, the layout that FFTW and
 * MKL use, with the output on the input. R2C and C2R, any thread count, natural order or
 * none named, every extent at least 2. A C2R in place destroys its input by nature: its
 * first axis runs in the caller's volume. One volume for each plan: a batch belongs to the
 * queue of volumes.
 *
 * @param cfg       the request
 * @param howmany   the batch count
 * @param nthreads  not read: every thread count is served
 * @return 1 when the request is served
 */
static inline int vfft_policy_ilndr_ip_ok(const vfft_cfg_t *cfg, size_t howmany, int nthreads)
{
    (void)nthreads; //! not read: every thread count is served
    return cfg && (cfg->transform == VFFT_R2C || cfg->transform == VFFT_C2R) && cfg->dims == 3 && howmany == 1 &&
           cfg->layout == VFI_LAYOUT_IL && cfg->placement == VFFT_INPLACE &&
           (cfg->order == VFI_ORDER_DEFAULT || cfg->order == VFI_ORDER_NATURAL) &&
           cfg->n[0] >= 2 && cfg->n[1] >= 2 && cfg->n[2] >= 2;
}
/*!
 * @brief Tells whether the plan of a request may choose its own row pitch
 *        (VFFT_FLAG_OWN_PITCH).
 *
 * The flag is served on one in-place interleaved real transform of rank 2 or 3, the
 * requests of vfft_policy_il2d_ip_ok and vfft_policy_ilndr_ip_ok: such a plan works in one
 * buffer of padded rows, and the flag lets the plan name the pad. The measuring create
 * admits the flag by this rule and refuses it on every other request (_vfft_create_outer,
 * vfft.c); the estimate create of a 2D or 3D real transform admits it by the same rule
 * (il/estimate/real_estimate_nd_il.h). The pitch itself is each planner's own choice: the
 * measuring create builds at vfft_policy_il2d_ip_pitch, the estimate at the caller's pitch,
 * N_last / 2 + 1 complex values.
 *
 * @param cfg       the request
 * @param nthreads  the thread count of the plan; not read by the rules above
 * @return 1 when the flag is served on the request
 */
static inline int vfft_policy_own_pitch_ok(const vfft_cfg_t *cfg, int nthreads)
{
    return cfg && (vfft_policy_il2d_ip_ok(cfg, nthreads) || vfft_policy_ilndr_ip_ok(cfg, cfg->howmany, nthreads));
}
/*!
 * @brief Tells whether a request is a contiguous batch of 3D real transforms that the library
 *        serves.
 *
 * K volumes stand one after another, each as in the rules above. R2C and C2R, either
 * placement, the contiguous geometry named or not (it is the default of a real batch of
 * rank 3), natural order or none named, every extent at least 2. The queue of volumes
 * (il/rank2/plane_queue.h, one rank up) runs them over the plan of one volume, reads only
 * the rows of that plan, and records its own choice between a loop and a queue on the row
 * of the batch. It is a rule of its own and not a wider form of the two above, for the
 * reason given at vfft_policy_il2d_ip_batch_ok. A batch that names the lane-major geometry
 * is not under this rule (vfft_policy_batch_lane_major).
 *
 * @param cfg      the request
 * @param howmany  the batch count
 * @return 1 when the request is served
 */
static inline int vfft_policy_ilndr_batch_ok(const vfft_cfg_t *cfg, size_t howmany)
{
    return cfg && (cfg->transform == VFFT_R2C || cfg->transform == VFFT_C2R) && cfg->dims == 3 && howmany >= 2 &&
           cfg->layout == VFI_LAYOUT_IL &&
           (cfg->placement == VFFT_OUTOFPLACE || cfg->placement == VFFT_INPLACE) &&
           (cfg->batch_geom == VFFT_BATCH_DEFAULT || cfg->batch_geom == VFFT_BATCH_CONTIGUOUS) &&
           (cfg->order == VFI_ORDER_DEFAULT || cfg->order == VFI_ORDER_NATURAL) &&
           cfg->n[0] >= 2 && cfg->n[1] >= 2 && cfg->n[2] >= 2;
}
/*! Tells whether a request is one in-place real transform of rank 4 to 7 that the library
 *  serves: R2C and C2R, any thread count, natural order or none named, every extent at least
 *  2. The buffer is that of an in-place real transform of rank 2 or 3: every row of the last
 *  axis is padded to 2 (Nr / 2 + 1) doubles, with the reals first and the bins over them
 *  (il/rank3/fftnd_realn_il.h). One transform for each plan: a batch belongs to the queue. */
static inline int vfft_policy_ilrn_ip_ok(const vfft_cfg_t *cfg, size_t howmany)
{
    int i;
    if (!(cfg && (cfg->transform == VFFT_R2C || cfg->transform == VFFT_C2R) && cfg->dims >= 4 && cfg->dims <= 7 &&
          howmany == 1 && cfg->layout == VFI_LAYOUT_IL && cfg->placement == VFFT_INPLACE &&
          (cfg->order == VFI_ORDER_DEFAULT || cfg->order == VFI_ORDER_NATURAL)))
        return 0;
    for (i = 0; i < cfg->dims; i++)
        if (cfg->n[i] < 2)
            return 0;
    return 1;
}
/*! Tells whether a request is a contiguous batch of real transforms of rank 4 to 7 that the
 *  library serves: in either placement, the contiguous geometry named or not, natural order
 *  or none named, every extent at least 2. The queue runs them over the plan of one transform
 *  (il/rank3/fftnd_realn_il.h), as at rank 3; in place, each transform is a padded block of
 *  its own (vfft_policy_ilrn_ip_ok). Not lane-major (vfft_policy_batch_lane_major). */
static inline int vfft_policy_ilrn_batch_ok(const vfft_cfg_t *cfg, size_t howmany)
{
    int i;
    if (!(cfg && (cfg->transform == VFFT_R2C || cfg->transform == VFFT_C2R) && cfg->dims >= 4 && cfg->dims <= 7 &&
          howmany >= 2 && cfg->layout == VFI_LAYOUT_IL &&
          (cfg->placement == VFFT_OUTOFPLACE || cfg->placement == VFFT_INPLACE) &&
          (cfg->batch_geom == VFFT_BATCH_DEFAULT || cfg->batch_geom == VFFT_BATCH_CONTIGUOUS) &&
          (cfg->order == VFI_ORDER_DEFAULT || cfg->order == VFI_ORDER_NATURAL)))
        return 0;
    for (i = 0; i < cfg->dims; i++)
        if (cfg->n[i] < 2)
            return 0;
    return 1;
}
/*!
 * @brief Tells whether a contiguous batch may be run as groups of threads, one transform to a
 *        group.
 *
 * In this form (il/rank2/plane_queue.h) the K transforms run all at once, each on its own
 * group of G = T / K threads. It is measured at create against the loop, which runs the plan
 * for T threads K times, and the queue, which runs K serial copies and leaves T - K cores
 * idle. It pays where a few threads on each transform scale better than all threads on one.
 * It is a candidate for a contiguous real batch of rank 3 whose extents are all powers of
 * two, and for a contiguous complex batch of rank 4 to 7, with at least 4 threads and K
 * between 2 and T / 2, so that a group has two threads or more: with one thread to a group
 * the form would be the queue. Not for C2R in place. The threads that are left over, T
 * minus K x G, idle: a batch lasts as long as its slowest group, and uneven groups cannot
 * shorten it. Whether the plan for G threads can run as a group is the plan's own answer,
 * and the race decides.
 *
 * @param cfg       the request
 * @param howmany   the batch count
 * @param nthreads  the thread count
 * @return 1 when the form is a candidate
 */
static inline int vfft_policy_pq_groups_ok(const vfft_cfg_t *cfg, size_t howmany, int nthreads)
{
    //! Complex, rank 4 to 7: any extents. Complex batches of rank 2 and 3 do not have this form.
    if (cfg && cfg->transform == VFFT_C2C)
    {
        int i;
        if (cfg->dims < 4 || cfg->dims > 7 || cfg->layout != VFI_LAYOUT_IL || nthreads < 4 || howmany < 2 ||
            howmany > (size_t)nthreads / 2 ||
            !(cfg->batch_geom == VFFT_BATCH_DEFAULT || cfg->batch_geom == VFFT_BATCH_CONTIGUOUS))
            return 0;
        for (i = 0; i < cfg->dims; i++)
            if (cfg->n[i] < 2)
                return 0;
        return 1;
    }
    return vfft_policy_ilndr_batch_ok(cfg, howmany) && nthreads >= 4 && howmany >= 2 &&
           howmany <= (size_t)nthreads / 2 &&
           (cfg->n[0] & (cfg->n[0] - 1)) == 0 && (cfg->n[1] & (cfg->n[1] - 1)) == 0 &&
           (cfg->n[2] & (cfg->n[2] - 1)) == 0 &&
           !(cfg->transform == VFFT_C2R && cfg->placement == VFFT_INPLACE);
}
/*! Tells whether a request is a contiguous batch of complex transforms of rank 3 to 7 that the
 *  library serves: K volumes one after another, in either placement and in any order, every
 *  extent at least 2, the contiguous geometry named or not (it is the default of a complex
 *  batch). The queue runs them over the plan of one transform. A batch that names the
 *  lane-major geometry is under vfft_policy_batch_lane_major. */
static inline int vfft_policy_ilnd_batch_ok(const vfft_cfg_t *cfg, size_t howmany)
{
    int i;
    if (!(cfg && cfg->transform == VFFT_C2C && cfg->dims >= 3 && cfg->dims <= 7 && howmany >= 2 &&
          cfg->layout == VFI_LAYOUT_IL &&
          (cfg->batch_geom == VFFT_BATCH_DEFAULT || cfg->batch_geom == VFFT_BATCH_CONTIGUOUS)))
        return 0;
    for (i = 0; i < cfg->dims; i++)
        if (cfg->n[i] < 2)
            return 0;
    return 1;
}
/*! The default strip width of a 3D real plan: N1 x w complex elements within 256 KB, at least
 *  8 columns, at most the row. A width that was measured replaces it. */
static inline int vfft_policy_ilndr_strip_w(int N1, size_t plane)
{
    size_t w = (256u * 1024u) / (16u * (size_t)N1);
    if (w > plane)
        w = plane;
    if (w < 8)
        w = 8;
    return (int)w;
}

/*! Tells whether the plane pass of an R2C volume out of place fetches a spectrum plane for
 *  writing before its row pass, on several threads (_ilndr_plane_own in
 *  il/rank3/fftnd_real_il.h). A plane within the L1 cache: there the fetch is faster or
 *  level, by a fifth on planes within half of it. On a larger plane it costs more than it
 *  saves, up to a fifth at eight threads.
 *
 *  The rows kernels of 36 and 40 points, which wait longest for a line that another core
 *  holds, need no rule of their own here: they ask for the rows of each iteration themselves
 *  (the generator's --cil-own), on a plane of any size, and a fetch of the whole plane ahead
 *  of them costs a tenth at 4 and 8 threads on a plane larger than the L1.
 *
 *  @param plane_bytes  the bytes of one spectrum plane */
static inline int vfft_policy_ilndr_owns(size_t plane_bytes)
{
    return plane_bytes <= (size_t)vfft_cpu_l1d_bytes();
}

//! The largest volume, in bytes, whose threaded 3D race includes the serial form.
#define VFFT_POLICY_ILND_SERIAL_MAX_BYTES (512L * 1024L)
/*! Tells whether the serial form takes part in the threaded race of a 3D plan
 *  (il/rank3/fftnd_il.h). It does only on a small volume, where starting the threads costs
 *  more than the transform. Above the limit the serial form never wins and only spends the
 *  time of the race: it is the slowest candidate to sample. */
static inline int vfft_policy_ilnd_mt_serial_arm(long bytes)
{
    return bytes <= VFFT_POLICY_ILND_SERIAL_MAX_BYTES;
}

/* A rule that has no function here: a threaded 3D plan of natural order runs the strips form
 * wherever its first axis permutes (a chain of two stages or more, not Bluestein's method)
 * and the buffers of the strips exist. The cycle form runs threaded only where the strips
 * cannot. The two are not measured against each other at several threads; on one thread both
 * are measured. A complex plan that runs its planes first (VFFT_POLICY_ILND_PLANES_FIRST)
 * measures both on several threads too: its planes go to their scrambled places on the way, so
 * the cycle form moves none of them after axis 0. The rule is applied where the threaded race
 * builds its candidates (_ilnd_mt_race, il/rank3/fftnd_il.h). */

/* A second rule that has no function here: a threaded 3D R2C plan may share out its first
 * axis by stage and by group of butterflies, with one start of the threads for each stage
 * and whole planes for every worker, where it would otherwise share it out by block of
 * rows. The form is measured wherever the first axis is a chain of kernels with two stages
 * or more and no Rader stage. It is for R2C only: the first axis of an R2C plan reads the
 * output of the planes while that output still stands, modified, in the caches of the other
 * workers, in a pattern that the prefetchers do not follow; the first axis of a C2R plan
 * reads the caller's volume, which no worker has written. The rule is applied where the
 * threaded race builds its candidates (il/rank3/fftnd_real_il.h). */

/*!
 * @brief Gives the order of the 2D plan inside a four-step: always scrambled.
 *
 * The four-step (il/rank1/k1_fourstep.h) serves N = N1 x N2 through an inner 2D plan. The
 * order of that inner plan belongs to the algorithm and not to the caller. The result of a
 * four-step is transposed by its nature, so natural order needs one transpose pass whatever
 * the inner plan does, and that pass can read each row from its scrambled position and
 * write it to its natural place in the same sweep. An inner plan of natural order would
 * spend a reordering pass of its own, and the transpose would still follow: the same output
 * for one more sweep over all the data. A request for scrambled order takes the plane as it
 * is. The twiddle table and the transpose are built for the scrambled order, and the create
 * refuses an inner plan of natural order. An inner plan always names its order: "no order
 * named" is the caller's to give, and a plan that borrowed it would change with its rule.
 *
 * @return VFI_ORDER_SCRAMBLED
 */
static inline int vfft_policy_k1fs_inner_order(void)
{
    return VFI_ORDER_SCRAMBLED;
}


/*!
 * @brief Tells whether any engine was built for a 1D interleaved complex plan.
 *
 * Three creates ask this, and they ask through one list of parameters, so that a new engine
 * cannot be built and recorded and then be refused by a create that never learned of it. It
 * is a list of parameters on purpose. A struct would let a new engine default to 0 at a
 * caller that nobody updated, which is the very defect; a new parameter is a compile error
 * at every caller. A list of plan pointers would not do either: out of place, the
 * one-kernel transform has no plan object, and each create passes its own way of saying
 * that the engine is there. The parameters are folded into one "or", so their sequence
 * cannot change the answer.
 *
 * @param mono    the one-kernel transform
 * @param pair    the pair
 * @param chain3  the three-stage chain
 * @param flat    the flat chain
 * @param ztt     ZTURN-T
 * @param zcp     ZCP
 * @param fcp     FCP
 * @param fs      the four-step
 * @param prime   the prime engine
 * @return 1 when at least one is present
 */
static inline int vfft_policy_k1_engine_present(int mono, int pair, int chain3,
                                                int flat, int ztt, int zcp, int fcp, int fs,
                                                int prime)
{
    return (mono || pair || chain3 || flat || ztt || zcp || fcp || fs || prime) ? 1 : 0;
}

#include "common/policy/policy_cache.h" // the two tests against the cache sizes, for both layouts

/*! Tells whether rows x lanes complex elements fit in L2, for a lane count that is a size_t.
 *  The bytes are formed in size_t and not in the long that vfft_policy_fits_l2 takes: long
 *  has 32 bits on Windows, where (long)rows * lanes * 16 wraps from 2 GiB on. A working set
 *  past what a long holds fits no L2. */
static inline int vfft_policy_fits_l2_lanes(size_t rows, size_t lanes)
{
    const size_t cx = (size_t)VFFT_CX_BYTES;
    if (rows && lanes > (size_t)LONG_MAX / cx / rows)
        return 0;
    return vfft_policy_fits_l2((long)(rows * lanes * cx));
}

/*!
 * @brief Tells where the arrays of a contiguous batch lie, seen from the caches of its threads.
 *
 * While the transforms of a thread fit its L2 cache, each finds its data there, like one transform
 * that runs again and again. Past that each is read from the shared cache, and past all the caches
 * from the memory, and it wants stages that read well from there. With two buffers there is one case
 * more: the output leaves the caches before the batch is over, and writing it past them saves reading
 * it first, which a store to a line outside the caches does. In the L2 cache one buffer counts with
 * the plane of the stages. In all the caches it counts for one and a half: it is read once, and
 * written back once. An engine that has such forms takes them by this rule, whether the plan was
 * measured or estimated: the measurement of one transform cannot see the batch.
 *
 * @param N        the length of one transform
 * @param K        the number of transforms
 * @param threads  how many threads run transforms of their own; each brings its L2 cache
 * @param inplace  1 for one buffer
 * @return 0 when the transforms of each thread fit its L2 cache; 1 when the arrays fit the caches
 *         together; 2 when they do not; 3 when, with two buffers, they are more than one and a half
 *         times as large as the caches
 */
static inline int vfft_policy_batch_reach(int N, size_t K, int threads, int inplace)
{
    const double one = (double)N * (double)VFFT_CX_BYTES, l2 = (double)vfft_cpu_l2_bytes();
    const double most = (double)((K + (size_t)threads - 1) / (size_t)threads); //!< the transforms of the busiest thread
    const double bytes = one * (double)K * (inplace ? 1.5 : 2.0);
    const double caches = (double)vfft_cpu_l3_bytes() + (double)threads * l2;
    if (one * (inplace ? most + 1.0 : 2.0 * most) <= l2) return 0;
    return !inplace && bytes > 1.5 * caches ? 3 : bytes > caches ? 2 : 1;
}

/*!
 * @brief Tells whether the transforms of a contiguous batch on FCP write their results past the caches.
 *
 * Where the arrays of a batch do not fit the caches, the lines of an output are in the memory when its
 * transform begins, and an ordinary store reads each of them before it changes it. Past the caches a line
 * makes one trip and not two. The stages then work in a plane of the plan, and the results are copied from
 * there. This pays while that plane stays in the caches beside the input that passes through them.
 *
 * A chain that pads its runs has such a plane in any case, and for it the copy is extra work. It gains when
 * enough threads share the memory that the trips take the time, and not the copies.
 *
 * With one buffer the input has brought the lines.
 *
 * @param N        the length of one transform
 * @param K        the number of transforms
 * @param planes   the plans that work at the same time, each in a plane of its own
 * @param threads  the threads that run them: one for each plan, or all of them on one
 * @param inplace  1 for one buffer
 * @param padded   1 when the chain pads its runs (vfft_fcp_plan_padded)
 * @return 1 for results past the caches
 */
static inline int vfft_policy_fcp_batch_past(int N, size_t K, int planes, int threads, int inplace, int padded)
{
    const double work = (double)planes * (double)N * (double)VFFT_CX_BYTES;
    const double caches = (double)vfft_cpu_l3_bytes() + (double)threads * (double)vfft_cpu_l2_bytes();
    if (inplace || vfft_policy_batch_reach(N, K, threads, 0) < 2) return 0;
    return 2.0 * work <= caches && (!padded || threads >= 4);
}

/*!
 * @brief Tells whether the threaded strips of an in-place 2D C2C plan run their sub-strips
 *        from the last to the first.
 *
 * The strips give each worker a block of lanes of every row, in sub-strips of sw lanes, each
 * read whole from the plane and then written (_il2d_c2c_mt, il/rank2/il2d_tier.h). The reads
 * of a worker draw the hardware prefetcher ahead of them along the row, past the end of its
 * block and into the first lanes of its neighbour. In place, running first to last, every
 * worker has written those lanes before its neighbour reads beside them, so the prefetcher
 * takes shared copies of written lines, and the rows that follow pay for every line that
 * two cores hold. Running last to first, a worker reads beside its neighbour before the
 * neighbour writes there. Out of place the reads are on a plane that no worker writes, and
 * the order does not matter.
 *
 * The rule: last to first where the block of a worker is one sub-strip and a remainder of at
 * most seven eighths of one, sw x T < lanes <= 15 x sw x T / 8. It is decided for the plane,
 * for all workers alike: neighbours that run in different orders are slower than both. With
 * a larger remainder, with two full sub-strips, and with three sub-strips or more, the two
 * orders are level or first to last is the faster, so first to last stands.
 *
 * @param lanes  the lanes of a row
 * @param T      the thread count
 * @param sw     the width of a sub-strip, in lanes
 * @return 1 for last to first
 */
static inline int vfft_policy_il2d_strips_last_first(size_t lanes, int T, int sw)
{
    return sw > 0 && T > 1 && lanes > (size_t)sw * (size_t)T && 8 * lanes <= 15 * (size_t)sw * (size_t)T;
}

/* The lines that the threaded passes of a 2D plan fetch ahead of their kernels.
 *
 * Why. On several threads the two passes of a 2D plan cut the plane in two directions: the
 * column pass by ranges of columns, and the row pass by ranges of rows. So most of the lines
 * that a pass reads or writes were written last by another core, and come out of its cache.
 * A core overlaps such waits inside one butterfly only: the runs of a strip are a few lines,
 * too short for the hardware prefetcher to follow, and the loads of the next butterfly stand
 * behind the arithmetic of this one. When the lines of the next butterfly are fetched while
 * the kernel works on this one, the waits of both overlap. One butterfly ahead is enough:
 * its lines already fill the misses that the L1 data cache of a core can hold at once. */
//! The most rows in a group: the misses of one butterfly of more rows overlap by themselves.
#define VFFT_POLICY_IL2D_AHEAD_ROWS 16
//! The longest run in a row, in bytes: the hardware prefetcher follows the longer ones.
#define VFFT_POLICY_IL2D_AHEAD_RUN 512
//! The longest row that a row pass fetches ahead, as a fraction of the L1 data cache.
#define VFFT_POLICY_IL2D_AHEAD_ROW_DIV 12 //!< a row transformed in place
#define VFFT_POLICY_IL2D_AHEAD_MOVE_DIV 6 //!< a row that moves from one plane to another
/*!
 * @brief Tells whether a threaded column pass fetches the next group of rows while its kernel
 *        works on one.
 *
 * A group is what one call of a kernel reads or writes in the plane: the R rows of one
 * butterfly, and a run of a few columns in each. It is not fetched when it has more than
 * VFFT_POLICY_IL2D_AHEAD_ROWS rows, or runs of more than VFFT_POLICY_IL2D_AHEAD_RUN bytes;
 * nor when the lines would not stay in the L1 data cache: the rows of one group fall into so
 * few of its sets that they evict each other, or two groups together take more than half of
 * the ways of a set. That is so on planes whose row length holds a large power of two.
 *
 * @param R     the rows of a group
 * @param step  the distance between two rows of a group, in bytes
 * @param next  the distance between a group and the next one, in bytes, or a divisor of it
 * @param run   the bytes of a group in each row
 * @return 1 when the next group is fetched
 */
static inline int vfft_policy_il2d_fetch_next(int R, size_t step, size_t next, size_t run)
{
    const size_t way = 4096, l1 = (size_t)vfft_cpu_l1d_bytes(); //! one way of an x86 L1 data cache is a page
    const size_t ls = step & (0 - step), ln = next & (0 - next); //! the power of two in each
    return R <= VFFT_POLICY_IL2D_AHEAD_ROWS && run <= VFFT_POLICY_IL2D_AHEAD_RUN &&
           (size_t)R * (ls < way ? ls : way) <= l1 && 4 * (size_t)R * (ln < way ? ln : way) <= l1;
}
/*!
 * @brief Tells whether a threaded row pass of a 2D complex plan fetches the next row while it
 *        transforms one.
 *
 * The gain falls with the length of the row. The runs of a long row are long enough for the
 * hardware prefetcher, and the lines of the next row then only take the misses that this one
 * needs. A row that moves gains up to twice that length: its destination is only written, and
 * stores reach the cache in program order, so the wait for one line holds back all the stores
 * after it.
 *
 * @param row   the bytes of a row
 * @param move  1: the row moves from one plane to another; 0: it is transformed in place
 * @return 1 when the next row is fetched
 */
static inline int vfft_policy_il2d_fetch_row(size_t row, int move)
{
    const size_t div = move ? VFFT_POLICY_IL2D_AHEAD_MOVE_DIV : VFFT_POLICY_IL2D_AHEAD_ROW_DIV;
    return row * div <= (size_t)vfft_cpu_l1d_bytes();
}

/*!
 * @brief Gives the rows that the row kernel transforms in one call of a threaded row pass that
 *        fetches the next rows: eight cache lines of them, or one row that is longer.
 *
 * Eight lines read and eight written are the misses that a core can hold at once.
 *
 * @param row  the bytes of a row
 * @return the rows of a call, 1 or more
 */
static inline size_t vfft_policy_il2d_fetch_rows(size_t row)
{
    return row < 512 ? 512 / row : 1;
}

/*!
 * @brief How a kernel serves the columns that do not fill a vector.
 *
 * The column loop of an interleaved kernel runs whole vectors. With 4 complex elements in a
 * vector, 1 to 3 columns can be left over, and they run in a remainder pass. That pass is
 * compiled into each kernel by the generator, so this rule is applied when the kernels are
 * generated, not at run time: the tail_policy of the generator (gen/c2c_il.ml) is its one
 * implementation, and must follow this table. Each choice is the fastest way to serve that
 * many columns:
 * @verbatim
 *   left over   pass                       why
 *   1           one 128-bit pass           a masked 512-bit pass pays a whole vector for one
 *                                          column
 *   2           one 256-bit pass           faster than a masked 512-bit pass, and than two
 *                                          128-bit passes
 *   3           one masked 512-bit pass    a 256-bit pass and a 128-bit pass together lose at
 *                                          large radices
 * @endverbatim
 * Exceptions. A kernel that stores one column for each vector takes one 128-bit pass for
 * each column left over: a pass of two columns cannot store through it. A kernel whose
 * columns stand a stride apart, and not side by side, takes a 256-bit and then a 128-bit
 * pass at 3: one contiguous masked access cannot reach its columns. The one-kernel real
 * transform takes 128-bit passes, so that its remainder is bit for bit the code of the
 * narrower build. With 2 complex elements in a vector, at most one column is left over, and
 * it takes one 128-bit pass.
 *
 * The kernels of the float library have a rule of their own, in the same function of the
 * generator. A complex element there is 64 bits. With 4 of them in a vector, a 128-bit pass takes
 * two columns that are left over, and a 64-bit pass the last one. With 8, one masked 512-bit pass
 * takes them all. A kernel that stores one column for each vector takes them one at a time. The
 * stages of FCP over columns (generator/lib/gen/fcp_columns.ml) take all that are left over in one
 * pass, with a mask, at both widths.
 */
typedef enum
{
    VFFT_TAIL_NONE = 0,  //!< no column is left over
    VFFT_TAIL_XMM,       //!< one 128-bit pass for each column left over
    VFFT_TAIL_YMM,       //!< one 256-bit pass: 2 columns
    VFFT_TAIL_ZMM_MASKED //!< one masked 512-bit pass
} vfft_tail_arm_t;

/*!
 * @brief Gives the first remainder pass of a kernel.
 *
 * After it, the next pass is this function applied to what is still left over.
 *
 * @param per        the complex elements in a vector
 * @param rem        the columns left over: count % per
 * @param turned     1 for a kernel that stores one column for each vector
 * @param colstride  1 for a kernel whose columns stand a stride apart
 * @return the pass
 */
static inline vfft_tail_arm_t vfft_policy_il_tail_arm(int per, int rem, int turned, int colstride)
{
    if (rem <= 0)
        return VFFT_TAIL_NONE;
    if (per <= 2 || turned || rem == 1)
        return VFFT_TAIL_XMM;
    return (rem == 2 || colstride) ? VFFT_TAIL_YMM : VFFT_TAIL_ZMM_MASKED;
}

#endif // VFFT_PLANNING_POLICY_H
