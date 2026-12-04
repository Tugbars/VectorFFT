/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* policy_il.h (was planning/policy.h) — THE planning policy: the one place a law about a REQUEST is
 * written (docs/design/planning_policy_design.md).
 *
 * For a request (N, layout, order, placement, T) this module answers the
 * questions that are POLICY: which contract cell it is, which engine
 * families may serve and race there, which wisdom row serves it,
 * race-or-replay, and what a refusal is. Every door, planner, calibrator
 * and bench asks; none keeps a copy.
 *
 * Three things this module is NOT.
 *   - not a heuristic: it says which pool RACES, never which arm wins —
 *     wisdom decides that;
 *   - not a plan builder: no create, no execute, no allocation;
 *   - not a wisdom reader: it says which ROW KEY serves a cell;
 *     vw2_key_serves matches.
 *
 * DECLARATIVE by construction: it returns names, small structs and
 * integers — never a function pointer, never an engine header's type — so
 * it sits ABOVE every engine in the one-TU include order (after the band
 * headers ztt.h and k1_fourstep_band.h) and BELOW every planner and door
 * (dp_planner_il.h, k1_commit.h, the two c2c doors, the 2D/3D tiers),
 * which all call it. src/tools/gates/policy_gate.c asserts it against
 * the predicates the sites used to spell inline.
 *
 * SPLIT is out of scope: SPLIT and IL are two libraries. The layout-neutral
 * laws (L4 order + the cell, L8 cache) live in common/policy/ and are included
 * below where their text was; everything else here is the interleaved
 * library's own policy (layout separation phase 5). */
#ifndef VFFT_PLANNING_POLICY_H
#define VFFT_PLANNING_POLICY_H

/* The ONE dependency: L8 asks the hardware how big a cache level is. Spelled
 * bare because the include path carries src/core/support (dp_planner_il.h
 * does the same); the guard makes it a no-op in the one-TU build, where
 * cpu_cache.h is already in scope, and lets policy_gate.c compile this
 * module on its own. */
#include <limits.h>   /* LONG_MAX: the L2 law over a lane count (vfft_policy_fits_l2_lanes) */
#include <stdlib.h>
#include "cpu_cache.h"

/* ── L9. the race CEILINGS ──────────────────────────────────────────────
 * How far up each band the K=1 IL planner may race. They live here, not
 * beside their engines, because the door combines them into ONE question
 * ("may this N race at all?") and that question is policy. The engines'
 * own bands (vfft_ztt_band, vfft_k1fs_band) stay with their engines. */
#ifndef VFFT_K1_IL_PLAN_MAX_N
#define VFFT_K1_IL_PLAN_MAX_N 16384 /* the planner's INITIAL scratch planes (4 of \
                                     * this size); a larger cell grows them */
#endif
#ifndef VFFT_K1_IL_PLAN_ODD_MAX_N
#define VFFT_K1_IL_PLAN_ODD_MAX_N 262144 /* the flat DIT's cells race to the odd \
                                          * band's ceiling: every non-pow2 N outside \
                                          * the odd band and the four-step's band \
                                          * (2026-10-12: the factor-of-4 cells too -- \
                                          * field trial V17; the flat's pool holds 4, \
                                          * 8 and 16, the 16384 cap was the planes') */
#endif

/* ZTURN-T's FLOOR (owner, 2026-10-21): the smallest power of two ZTURN-T
 * serves. At 4 lanes it is the engine's own, 16 (4.4). At 8 lanes it is 64:
 * the 8-lane laws (ztt.h) admit no chain below 64 = 8.8, and 16 and 32 are
 * not ZTURN-T's sizes there -- the solo kernels and the pairs serve them, in
 * both order classes. The band map below asks this, never vfft_ztt_band. */
#if VFFT_ZTT_VW >= 16
#define VFFT_POLICY_ZTT_MIN_N 256   /* 16 lanes: R0 = 16 and (N / R0) % 16 == 0 */
#elif VFFT_ZTT_VW == 8
#define VFFT_POLICY_ZTT_MIN_N 64
#else
#define VFFT_POLICY_ZTT_MIN_N 16
#endif
static inline int vfft_policy_ztt_band(int N)
{
    return N >= VFFT_POLICY_ZTT_MIN_N && vfft_ztt_band(N);
}

/* ZTURN-T's ODD BAND at this ISA (owner, 2026-10-21: ZTURN-T's size range
 * follows what the build has): the engine's odd band (ztt.h) keeps the N
 * whose power-of-two part is VFFT_POLICY_ZTT_MIN_N or more. At 8 lanes the
 * plain class needs it -- R_last = 8 with (N / R_last) % 8 == 0 -- and so does
 * the FP32 natural class -- R0 = 8 with (N / R0) % 8 == 0 -- so the 2^4 * odd
 * and 2^5 * odd lengths (121 of them, 2160..252000) have no plain ZTURN-T plan
 * there: a scrambled request there is no writer band's, and the flat DIT and
 * the small engines race it. The FP64 natural class has the wider band below
 * (vfft_policy_ztt_odd_band_nat). Every odd-band N this keeps has a lawful
 * chain in both classes. At 4 lanes the engine's band already starts at 2^4,
 * the floor: nothing narrows. The scrambled pool, the ceilings and the
 * writer-band law ask this, never vfft_ztt_odd_band. */
static inline int vfft_policy_ztt_odd_band(int N)
{
    return (N & -N) >= VFFT_POLICY_ZTT_MIN_N && vfft_ztt_odd_band(N);
}
/* THE NATURAL CLASS'S ODD BAND at this ISA. At 8 lanes FP64 the natural ingest
 * runs any column count and the natural terminator takes radix 2 (ztt.h
 * VFFT_ZTT_NAT_ANY_COLS), so 2^5 * odd has 8 . mids . 4 and 2^4 * odd has
 * 8 . mids . 2: the natural class keeps the engine's whole odd band, a >= 4, as
 * at 4 lanes, and its pool races ZTURN-T there in place of the flat DIT. Every
 * other build's natural class keeps the band above. The natural pool asks
 * this; the scrambled pool and the writer-band law ask vfft_policy_ztt_odd_band. */
static inline int vfft_policy_ztt_odd_band_nat(int N)
{
    return VFFT_ZTT_NAT_ANY_COLS ? vfft_ztt_odd_band(N) : vfft_policy_ztt_odd_band(N);
}

/* The largest N the K=1 interleaved planner races for this N's band:
 * pow2 -> the four-step's ceiling; any N in the four-step's non-pow2 band
 * (a split in its side range, 2026-10-12) -> the same ceiling; 2^a*odd in
 * ZTURN-T's odd band -> that band's; every other N -> the flat DIT's
 * ceiling (the odd band's, since 2026-10-12 for the factor-of-4 cells as
 * well). */
static inline long vfft_policy_race_max_n(int N)
{
    const int pow2 = (N & (N - 1)) == 0;
    const int oddband = vfft_policy_ztt_odd_band(N);
    if (pow2 || vfft_k1fs_band_t(N, 1))   /* the prime sides at one thread too (2026-11-20) */
        return (long)VFFT_K1FS_MAX_N;
    if (oddband)
        return (long)VFFT_ZTT_MAX_N;
    return (long)VFFT_K1_IL_PLAN_ODD_MAX_N;
}

#include "common/policy/policy_order.h" /* L4 order law + the cell (layout-neutral) */

/* THE HIGH-N PLAN'S ROW CELLS (owner, 2026-10-12). A four-step above 262144
 * carries a 2D child whose row plan is a 1D cell at N2. VFFT_HIGHN_PLAN=borrow
 * (the default) lets the child take the store's banked 1D verdicts at N2 --
 * READ ONLY: a four-step never writes a 1D row, so the raced 2048 x 4096 can
 * never overwrite the 2048 and 4096 cells -- and races only the rows the
 * store lacks, into the plan's private store. VFFT_HIGHN_PLAN=scratch races
 * every row cell into the private store as the four-step's own, the
 * in-role form. Read at create, never at execute. */
static inline int vfft_policy_highn_borrow(void)
{
    const char *e = getenv("VFFT_HIGHN_PLAN");
    return !(e && (e[0] == 's' || e[0] == 'S'));
}

/* ── L1 + L2. the BAND MAP: which engine families race in a cell ────────
 *
 * THE MAP (K=1 interleaved c2c; read it as N grows). "compete" means both
 * families enter the SAME race and the measurement decides:
 *
 *   N              NATURAL cell                     SCRAMBLED cell
 *   ---------------------------------------------------------------------
 *   < 16 pow2      mono + pair + chain3             the same engines
 *   16..1024 pow2  mono + pair + chain3 + ZTURN-T   ZTURN-T alone
 *   2048..131072   ZTURN-T ALONE                    ZTURN-T alone
 *   262144         ZTURN-T + FOUR-STEP              ZTURN-T alone
 *   2^19..2^22     FOUR-STEP ALONE                  FOUR-STEP alone
 *   2^a*odd band   ZTURN-T odd + mono/pair/chain3   ZTURN-T odd alone
 *   other N < 2048 mono + pair + chain3 + flat      the same + flat's scr class
 *   or (N & 3)
 *   non-pow2 in    FOUR-STEP + flat (+ prime where   the same (both are
 *   (2^18, 2^24]   a factor past 47 leaves no chain) scrambled writers)
 *   with a split
 *   other N        nothing — the cell REFUSES       nothing
 *
 * At 8 lanes ZTURN-T's rows start at 64 (VFFT_POLICY_ZTT_MIN_N: 16 and 32
 * join the small engines' row) and its odd band keeps 2^a*odd with a >= 6 in
 * the scrambled cell and in the FP32 natural cell (vfft_policy_ztt_odd_band:
 * there the 2^4 and 2^5 multiples join "other N"); the FP64 natural cell
 * keeps the whole odd band, a >= 4 (vfft_policy_ztt_odd_band_nat).
 *
 * Behind it: the pairs lost every pow2 cell at 2048 and above, so they are
 * out of that search; ZTURN-T is ALONE to its ceiling in both classes;
 * above the ceiling the four-step is alone, and AT the ceiling the natural
 * cell races the two while the scrambled cell stays ZTURN-T's.
 *
 * ADMITTED, not "produces candidates": a family admitted here still answers
 * for itself whether a kernel exists for this N — the mono forms, the pair
 * radices, the ZTURN-T registry cell, the flat compositions. Policy says who
 * may race; the family says what it has. (ZTURN-T's band and its registry
 * agree exactly — cells at every pow2 VFFT_POLICY_ZTT_MIN_N..262144 — and policy_gate proves
 * it over the whole domain.)
 *
 * PRIME fills the lengths NO CHAIN CAN CARRY: Rader or Bluestein on the
 * WHOLE length, its inner the prime shard's own raced verdict, at an N with
 * a prime factor past the chain radices (vfft_policy_prime_cell). Above the
 * race ceiling the door builds it unraced (its only route).
 *
 * THE PRIME SIDES (owner, 2026-11-20; docs/design/k1_fourstep_prime_sides.md):
 * such an N, when composite, also SPLITS -- the four-step with the prime on
 * one side, a column chain led by a Rader stage or a row the door serves
 * (k1_fourstep_band.h vfft_k1fs_band_t). Above VFFT_K1FS_MIN_N at any thread
 * count, and from VFFT_K1FS_PRIME_MIN_N for a threaded plan. Above
 * VFFT_K1FS_MIN_N the planner is LEAN: a composite with a split races the
 * four-step and the flat chain (whose Rader stage carries one such prime),
 * never the whole-length cell, which the probes saw lose everywhere (2.0-2.3x
 * at one thread, 6-7x at eight); the whole-length cell races there only when
 * nothing of that race builds (k1_commit.h _k1_il_plan_race_ex). Primes keep
 * the whole-length cell: they have no split. */
/* the largest prime a chain carries: the chain kernels' largest prime radix
 * (n1c / t2cp / t2cs / n1t / t2 / n1 all stop at 47; il_registry_<isa>.h,
 * checked by policy_gate). */
#define VFFT_POLICY_CHAIN_MAX_PRIME 47

/* THE PRIME CELL's admission: N has a prime factor no chain radix carries.
 * Every other N factors over the chain radices, and its chains race. */
static inline int vfft_policy_prime_cell(int N)
{
    int m = N, p;
    if (N < 2)
        return 0;
    for (p = 2; p <= VFFT_POLICY_CHAIN_MAX_PRIME; p++)
        while (m % p == 0)
            m /= p;
    return m > 1; /* what is left is a product of primes past the chain radices */
}

/* is N prime? (trial division; N <= 2^24 is at most 4096 steps, once per create) */
static inline int vfft_policy_is_prime(int N)
{
    int d;
    if (N < 2) return 0;
    if (N % 2 == 0) return N == 2;
    for (d = 3; (long)d * d <= N; d += 2)
        if (N % d == 0) return 0;
    return 1;
}

/* THE COLUMN RADER STAGE's admission (docs/roadmap/rader_leaf_design.md section 13,
 * 2026-10-14): a column length N1 whose part above the chain radices is ONE prime p
 * (p once; p^2 or p * q has no stage) takes p as stage 0 of its column chain, the Rader
 * engine over the lanes with the pool's compositions of N1 / p after it (the chain [p]
 * alone at a prime N1), when p - 1 is itself a column chain: every prime factor of p - 1
 * within the chain radices, or one prime q above them (once) whose q - 1 is within them
 * (the nested leaf, one level). Returns p, or 0 (such an N1 is the column Bluestein's as
 * before). The engine's build has the last word on a kernel's existence (il2d_cols.h asks
 * it); this is the arithmetic law, mirrored by the policy gate.
 * N1's 47-rough part: trial division by the chain primes, then the rough part's primality
 * by odd trial division from 53 (at most sqrt(N1) / 2 steps, once per create). */
static inline int vfft_policy_rough47(int n)
{
    int q;
    for (q = 2; q <= VFFT_POLICY_CHAIN_MAX_PRIME; q++)
        while (n % q == 0) n /= q;
    return n;
}
static inline int vfft_policy_rough47_is_prime(int r)
{   /* r > 1 is 47-rough: prime unless an odd q >= 53 with q * q <= r divides it */
    int q;
    for (q = 53; (long)q * q <= r; q += 2)
        if (r % q == 0) return 0;
    return 1;
}
/* THE LANE-MAJOR 1D BATCH (docs/roadmap/lane_major_batch_design.md, 2026-10-14): K >= 2
 * transforms of length N, element e of transform t at z[2 (e K + t)], served by the column
 * pass with no row pass (il/rank1/lm_batch_il.h). Admitted: a 1D interleaved C2C request of
 * howmany >= 2 at N >= 2 that names the geometry (VFFT_BATCH_LANE_MAJOR; DEFAULT stays
 * transform-contiguous for c2c), and the 2D and 3D interleaved C2C requests the same way (step 6,
 * il/rank2/lm_batch2d_il.h: the first axis one column pass over the plane's width, the last
 * axis the 1D batch per block; il/rank3/lm_batch3d_il.h: the first axis over the volume's
 * width, then the 2D batch per block), and the real 2D and 3D requests the same way
 * (il/rank2/lm_batch2dr_il.h: N1 blocks of the 1D real batch, then the first axis over the spectrum;
 * il/rank3/lm_batch3dr_il.h: N1 blocks of the 2D real batch, then the first axis over N2 H K lanes).
 * Rank 4 to 7 (2026-11-22), C2C: the 3D batch's door one rank up (il/rank3/lm_batch3d_il.h: the first axis
 * over the lanes of every later extent, then the batch one rank down per block).
 * The real 1D batches: below. The geometries never race each other in a create (the owner's rule):
 * a lane-major request is served lane-major or refused with its reason. */
static inline int vfft_policy_batch_lane_major(const vfft_cfg_t *cfg)
{
    if (!cfg || cfg->dims > 7 || cfg->layout != VFI_LAYOUT_IL || cfg->howmany < 2)
        return 0;
    if (cfg->transform == VFFT_C2C)
    {   /* rank 1, ranks 2 and 3 (step 6: every axis a column pass), ranks 4 to 7 the same way */
        int i;
        if (cfg->batch_geom != VFFT_BATCH_LANE_MAJOR || cfg->n[0] < 2)
            return 0;
        for (i = 1; i < cfg->dims; i++)
            if (cfg->n[i] < 2)
                return 0;
        return 1;
    }
    if (cfg->dims > 3)
    {   /* the real batch of rank 4 to 7 (il/rank3/lm_batch3dr_il.h one rank up, 2026-11-22): the named geometry, out
         * of place, every extent >= 2, and the 1D real batch's law on the last one: even, >= 4 */
        int i;
        if (!(cfg->transform == VFFT_R2C || cfg->transform == VFFT_C2R) || cfg->batch_geom != VFFT_BATCH_LANE_MAJOR ||
            cfg->placement == VFFT_INPLACE || cfg->n[cfg->dims - 1] < 4 || (cfg->n[cfg->dims - 1] % 2))
            return 0;
        for (i = 0; i < cfg->dims - 1; i++)
            if (cfg->n[i] < 2)
                return 0;
        return 1;
    }
    if (cfg->dims == 3)   /* the real 3D batch (il/rank3/lm_batch3dr_il.h, 2026-10-19): the named geometry (DEFAULT
                           * stays contiguous volumes at rank 3: the volume queue's law below), N1 >= 2 (a column
                           * pass of N1 rows: the c2c law's floor), and the 2D real child's own law at (N2, N3):
                           * N2 >= 2, an even N3 >= 4 (an odd N3 has no real column engine) */
        return (cfg->transform == VFFT_R2C || cfg->transform == VFFT_C2R) &&
               cfg->batch_geom == VFFT_BATCH_LANE_MAJOR && cfg->n[0] >= 2 && cfg->n[1] >= 2 &&
               cfg->n[2] >= 4 && (cfg->n[2] % 2) == 0;
    if (cfg->dims == 2)   /* the real 2D batch (step 6): the named geometry (DEFAULT stays contiguous planes at
                           * rank 2), N1 >= 2, an even N2 >= 4 (an odd N2 has no real column engine) */
        return (cfg->transform == VFFT_R2C || cfg->transform == VFFT_C2R) &&
               cfg->batch_geom == VFFT_BATCH_LANE_MAJOR && cfg->n[0] >= 2 && cfg->n[1] >= 4 && (cfg->n[1] % 2) == 0;
    /* the real batch (steps 2, 3 and 5): r2c and c2r at an even N >= 4, both placements (in place:
     * one buffer of (N + 2) K doubles, the reals first, the bins over them), on the DEFAULT geometry
     * (the header's promise: a real interleaved batch's DEFAULT is lane-major) or the explicit one;
     * an odd N has no real column engine */
    if (cfg->transform == VFFT_R2C || cfg->transform == VFFT_C2R)
        return (cfg->batch_geom == VFFT_BATCH_LANE_MAJOR || cfg->batch_geom == VFFT_BATCH_DEFAULT) &&
               cfg->n[0] >= 4 && (cfg->n[0] % 2) == 0;
    return 0;
}

/* -- the lane-major c2c batch's SERIAL form, the SCRAMBLED class (owner, 2026-10-15) --
 * A chain with a Rader stage (stage 0 the prime engine) walks the plane, no width
 * race: the engine's cost hides the walk's cache aliasing and a dense tile's copies
 * only add (raced: the walk won by a fifth at 131x1024 and 53x1024, tied at 524x256,
 * 1048x64 and 2101x64). A smooth chain runs the DENSE TILES and the walk is no arm:
 * the tile never lost to it (16x4096 by 16 to 64 percent, 64x1024 by 6, ties from
 * 256x256 to 2101x64). The widths are the serial ladder's; the widest tile stays
 * below K, since the whole plane as one tile is the walk plus two copies. Where no
 * width exists (fewer than eight lanes), the walk serves. The real batches are not
 * under this law: their fused strips win at every chain, the Rader ones too. The
 * NATURAL class is not under it either (2026-11-28): its transposed pass races the
 * plane form and the dense strips at every width, the whole plane as one strip too,
 * for every chain (il/rank1/lm_batch_il.h) -- the plane form (in place, through its
 * scratch plane) won 61 of the 128 runs of the grid that adopted it, Rader chains
 * among them, and the dense strips 16. */
static inline int vfft_policy_lm_serial_tiles(int rader_stage)
{
    return !rader_stage;
}

/* -- a column axis's BLUESTEIN ARM in the N-arm race (2026-11-18, the threading census) --
 * Bluestein races a column chain only when the chain carries a Rader stage (stage 0 a
 * prime above the kernel pool, il2d_cols.h VFFT_IL2D_RADER_RADIX). A chain of kernel
 * radices, odd ones included, is one pass of kernels over the axis; Bluestein is two FFTs
 * at M >= 2 N - 1 and three passes over M, so it cannot win there: the census (14900KF,
 * T = 1 to 8) raced it 356 times on such axes and it lost every race, by 2.60x at the
 * least (median 6.64x). Against a Rader chain (61, 1031, 4099, 4483) it lost its 40 races
 * by 1.36x at the least (median 2.27x), and the Rader stage's cost turns on the factors
 * of p - 1, so there it still races. The 2D, 3D and lane-major column axes alike. */
static inline int vfft_policy_il2d_blu_races(int rader_stage)
{
    return rader_stage;
}

/* -- THE 2D C2C PRUNING LAWS FOR COMPOSITE AND ODD COLUMNS (owner, 2026-11-23: "eliminate them please, prune them") --
 * The machineries below never, or almost never, win where the door races them on such a column, and racing them
 * costs planning time. Evidence: every banked 2D c2c verdict of the 14900KF store (src/wisdom/14900KF/wisdom2_2d.txt,
 * natural order, 2026-11-23: 139 composite-column and 72 odd-column verdicts at one thread, 459 and 159 at T > 1), each
 * machinery's wins counted against the planes where the door admits it (a row names only its winner; the admitted
 * set is the door's own admission, fft2d_create_il.h). A plane's level is its input and output, 32 bytes a point,
 * against the CPU's L1d, L2 and L3 (the tiles of docs/architecture/machinery/tiling_2d.html). A column is COMPOSITE
 * (even) or ODD when N1 is no power of two and every prime factor is a chain radix (no prime cell); the powers of two,
 * the prime-factor columns, the real tier, the 3D tier's own passes and the lane-major batches are not under these
 * laws.
 *   - THE TURN on an odd column won 0 of 34 planes at every level (one thread 0 of 12, T > 1 0 of 22); on a composite
 *     column at one thread above the L1d 0 of 12 (within it 4 of 12; at T > 1 9 of 34: still raced there);
 *   - THE BANDED WALK on a composite or odd column at one thread within the L2 won 0 of 71 (past the L2 65 of 75);
 *   - THE SERIAL VERDICT at T > 1 on a composite or odd column above the L1d won 2 of 489 (the L3 0 of 190); where no
 *     threaded form engages at T the serial walks still race (the plane cannot thread);
 *   - THE THREADED BLOCKS at T > 1 won 0 of 44 composite columns past the L3 and 0 of 60 odd columns above the L2
 *     within the L3 (13 of 489 elsewhere above the L1d: still raced there).
 * A pruned machinery is neither built nor timed: the turn's N1 plan is not created, and its 1D race in role goes with
 * it. A banked verdict that names a pruned route re-races; it is never served by another route. */
static inline int vfft_policy_il2d_colclass(int N1)   /* 1 composite, 2 odd, 0 neither (a power of two, a prime cell) */
{
    if (N1 < 2 || (N1 & (N1 - 1)) == 0 || vfft_policy_prime_cell(N1))
        return 0;
    return (N1 & 1) ? 2 : 1;
}
static inline int vfft_policy_il2d_level(int N1, long long lanes)   /* 1 L1d, 2 L2, 3 L3, 4 past it: input and output */
{
    const long long b = 32LL * (long long)N1 * lanes;
    const long long l1 = vfft_cpu_l1d_bytes(), l2 = vfft_cpu_l2_bytes(), l3 = vfft_cpu_l3_bytes();
    if (b <= l1)
        return 1;
    if (b <= l2)
        return 2;
    return (l3 <= 0 || b <= l3) ? 3 : 4;   /* an L3 the CPU does not report: nothing is past it */
}
static inline int vfft_policy_il2d_turn_races(int N1, long long N2, int T)
{
    const int c = vfft_policy_il2d_colclass(N1);
    return !(c == 2 || (c == 1 && T <= 1 && vfft_policy_il2d_level(N1, N2) > 1));
}
static inline int vfft_policy_il2d_bands_race(int N1, long long N2, int T)
{
    return !(T <= 1 && vfft_policy_il2d_colclass(N1) && vfft_policy_il2d_level(N1, N2) <= 2);
}
static inline int vfft_policy_il2d_serial_races(int N1, long long N2, int T)
{
    return !(T > 1 && vfft_policy_il2d_colclass(N1) && vfft_policy_il2d_level(N1, N2) > 1);
}
static inline int vfft_policy_il2d_blocks_race(int N1, long long N2, int T)
{
    const int c = vfft_policy_il2d_colclass(N1), L = vfft_policy_il2d_level(N1, N2);
    return !(T > 1 && ((c == 1 && L == 4) || (c == 2 && L == 3)));
}
/* -- THE LONG CHAINS IN THE CHAIN RACE (owner, 2026-11-24: "clean the obsoleted old methods so that the code stays
 * clean and the planner doesn't take hours") --
 * On a 2D c2c composite or odd column at one thread the chain race takes the chains of at most
 * VFFT_POLICY_IL2D_CHAIN_EXTRA stages more than the fewest stages (of two or more) that compose N1; a longer chain is
 * neither built nor timed. A one-stage candidate is not under the law. A banked row that names a longer chain
 * re-races (the chain, and the axis verdicts raced on it); it is never served (the owner, 2026-11-24: "prune them,
 * throw away them too").
 * Why they are obsolete: a chain of many small radices won where a stage of 15 legs or more crowded an L1d set, on
 * rows that are a multiple of one L1d way (225x256 5.5.3.3, 315x256 7.5.3.3, 525x256 7.5.5.3 were the 14900KF
 * planner's picks). The natural pass's own buffers lie at a padded row pitch since 2026-11-24 (il2d_col.h
 * VFFT_IL2D_NAT_PITCH) and the crowding those chains dodged is gone.
 * Evidence (14900KF, AVX2, one thread; docs/roadmap/3d_odd_composite_open_work.md): 427 planes, 61 composite and odd
 * column lengths of 12 to 630 over rows of 16, 42, 64, 250, 256, 1024, 1050 (planes up to 10 MiB), every chain of the
 * fewest stages and the eight most balanced of one, two and three stages more (3857 chains), the natural pass and the
 * rows. The fastest chain's stages past the fewest: +0 at 358 planes, +1 at 68, +2 at 1 (within 3 % of the best of +0
 * and +1), +3 at none; racing only +0 and +1 costs nothing past 3 % at any plane. With the buffers at the plane's
 * pitch a chain of +2 was the fastest at 6 of the 183 planes on rows of 64, 256, 1024 (by up to 15 %): the law stands
 * on the padded pitch. Not measured: T > 1 (the threaded forms are raced on the chain this race crowns), the powers of
 * two, the prime cells, the real tier, the 3D tier's own passes, the lane-major batches: not under the law. */
#ifndef VFFT_POLICY_IL2D_CHAIN_EXTRA
#define VFFT_POLICY_IL2D_CHAIN_EXTRA 1
#endif
static inline int vfft_policy_il2d_chain_races(int N1, int T, int nst, int fewest)
{   /* nst: the chain's stages; fewest: the fewest stages of two or more among the pool's chains at N1 */
    return !(T <= 1 && nst >= 2 && nst > fewest + VFFT_POLICY_IL2D_CHAIN_EXTRA && vfft_policy_il2d_colclass(N1));
}
/* -- THE ROWS-FIRST WALK'S STRIP WIDTHS (2026-11-24) --
 * A natural chain plan at one thread walks its column chain out of place twice over the plane (the stages into the
 * pre-leaf plane, the leaf into the destination) and then runs the rows in place. On a composite or odd column the
 * leaf's sweep costs the move, not the arithmetic: 14900KF, AVX2, one thread, a leaf's time over the plane against the
 * same leaf on a block in the L1d -- 18x1050 (9.2) 5.9 us against 2.0, 42x1050 (7.6) 18.5 against 7.1, 35x1029 (7.5)
 * 17.9 against 5.2 -- and the column pass as a whole ran 1.3 to 1.8 times MKL's on the same plane while the rows ran
 * at MKL's time. The other order (il2d_tier.h, _il2d_rfw_exec): the rows first, source to destination, then the chain
 * IN PLACE on the destination, strip by strip through the dense strip scratch, so each strip's stores land on the lines
 * its loads just fetched. Same plans, kernels and tables, the whole forward transform, the served walk against the
 * other order at its best width: 18x1050 37.97 -> 34.71 us (w 32), 42x1050 99.09 -> 85.01 (16), 70x1050 165.2 -> 148.3
 * (16), 18x4374 228.1 -> 199.2 (32), 35x1029 91.41 -> 74.58 (16), 75x1029 198.4 -> 190.9 (8); 150x1050 0.97, 135x1029
 * 0.96 and 270x1050 1.01 of the served walk (a strip of that many rows leaves the L1d at any width worth a kernel
 * call). The best width was the widest whose strip, twice (the scratch and the plane's own lines), stays in about
 * three quarters of the L1d.
 * So the form is an ARM, raced on the whole transform against the walk the axis race crowned (_il2d_rfw_race_1t), at
 * the widths below: the ladder's widths narrower than the plane whose strip fits the L1d twice, the widest `max` of
 * them. One thread, composite and odd columns (the powers of two and the prime cells keep their walks: not measured).
 * Returns the count (0: no arm). */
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
        out[i] = all[n - 1 - i];   /* the widest first */
    return n < max ? n : max;
}
/* -- THE STAGED LEAF'S FINISHED ROWS: PAST THE CACHE, OR THROUGH IT (2026-11-24) --
 * The natural leaf that runs a block's rows in its staging writes the finished rows to the plane with stores that
 * bypass the cache (il2d_cols.h, _il2d_row_stream) or with cached stores. The bypass is right for a plane the caches
 * cannot hold, where a cached store would first fetch the lines it overwrites; on a plane the caches hold it only
 * pushes the result out of them, and whoever reads the result next fetches it from memory.
 * 14900KF, AVX2, the same plan with the two stores, time streamed over time cached (above 1: the cached store is
 * faster), in three protocols: out of place with the output never read (the gauntlet's), out of place with the
 * output read once after each transform, in place on the evolving plane. ONE THREAD, THE BACKWARD (it always runs
 * through the staging):
 *      plane       18x150  150x42  128x128  128x256  256x256  384x384  150x1050  512x512  270x1050  512x640
 *      bytes        42 K    98 K    256 K    512 K     1 M     2.3 M    2.4 M      4 M     4.3 M      5 M
 *      unread       1.21    1.17    1.15     1.10     0.98     0.93     0.89      0.91     0.90      0.92
 *      read         1.98    1.79    1.59     1.49     1.26     1.19     1.13      1.15     1.12      1.18
 *      in place     2.79    2.22    1.96     1.45     1.31     1.08     1.06      0.92     0.95      1.01
 *      plane      600x600  512x768  640x768  1024x512  768x768  1024x1024  2048x1024  2048x2048
 *      bytes       5.5 M     6 M     7.5 M     8 M       9 M      16 M       32 M       64 M
 *      unread       0.93     0.91     0.88     0.90     0.89      0.83       0.83       0.87
 *      read         1.15     1.15     1.09     1.08     1.02      0.91       0.87       0.93
 *      in place     0.98     1.00     0.95     0.93     0.98      0.94       0.82       0.90
 * THE FORWARD with its leaf staged, on the ten planes of 1 M to 8 M above in their order, then 768x768 and 1024x1024:
 *      unread       0.96  0.99  1.00  0.99  0.95  0.93  0.92  0.89  0.89  0.89  |  0.89  0.84
 *      read         1.25  1.21  1.17  1.19  1.14  1.16  1.14  1.06  1.11  1.12  |  1.06  0.90
 *      in place     1.32  1.16  1.10  1.04  1.01  0.98  0.95  0.95  0.97  0.98  |  0.95  0.93
 * EIGHT THREADS: the stores are reached where a threaded backward runs its rows in the staging, and there the cached
 * store is faster or equal in every protocol (256x256 1.49 / 1.42 / 1.23, 600x600 1.13 / 1.46 / 1.23, 640x768 0.99 /
 * 1.50 / 1.24); the other threaded planes do not pass these stores.
 * So up to 512 K the cached store is faster or equal in every protocol and both directions. From 1 M to 8 M it
 * serves a caller that reads the output 6 to 26 % faster and a caller that never reads it up to 12 % slower; in
 * place it is ahead below 4 M and within 8 % either way from there. At 9 M the reader's gain is 2 to 6 %, at 16 M
 * the bypass wins in every protocol. A transform's output is computed to be read, so THE LAW serves the reader (the
 * owner's ruling, 2026-11-24): the rows go THROUGH the cache where the walk's three planes (the source, the pre-leaf
 * plane, the destination) fit the L2 together, or where the plane's input and output (32 bytes a point, the measure
 * of vfft_policy_il2d_level) take less than half the L3 (a plane under 9 M here: 1024x512 in, 768x768 out), and past
 * the cache everywhere else. A cache size the CPU does not report admits nothing by its term. */
static inline int vfft_policy_il2d_rows_cached(int N1, long long lanes)
{
    const long long l2 = vfft_cpu_l2_bytes(), l3 = vfft_cpu_l3_bytes();
    const long long plane = (long long)N1 * lanes * VFFT_CX_BYTES;
    return (l2 > 0 && 3 * plane <= l2) || (l3 > 0 && 4 * plane < l3);
}
/* a serial tile width w over K lanes: below K for the scrambled class (above), up to K for the natural one (the
 * transposed pass's whole plane as one dense strip) -- the estimate's lane-major rules ask it */
static inline int vfft_policy_lm_tile_ok(int w, size_t K, int nat)   /* K: the lanes, size_t (w a ladder width) */
{
    return w < 0 || (size_t)w < K || nat;
}

/* -- the 2D real lane-major batch's ROW GROUP (il/rank2/lm_batch2dr_il.h) --------
 * The row pass takes G row blocks (N2 points over K lanes each) through one dense
 * scratch of N2 / 2 rows of G K complexes: the chain sees G K lanes, and a row's
 * setup is paid once a group. The group's size, in blocks (1 = a block at a time):
 *   - the scratch (8 N2 G K bytes) stays within a quarter of L1d, so every stage of
 *     the chain runs in L1 beside the blocks' own lines;
 *   - at most 32 lanes a group: past that the gain is flat and the scratch only grows;
 *   - below eight lanes a block the group fills whole registers of four lanes (two
 *     blocks at 2 or 6 lanes, four at an odd count), whatever the row's length: a
 *     block of 2 or 3 lanes alone leaves every register half empty;
 *   - a block of more than 16 lanes goes alone (two of them pass the lane cap). */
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

static inline int vfft_policy_il2d_rader_prime(int N1)
{
    int p, r;
    if (N1 < 2) return 0;
    p = vfft_policy_rough47(N1);
    if (p == 1 || !vfft_policy_rough47_is_prime(p)) return 0;
    r = vfft_policy_rough47(p - 1);
    if (r == 1) return p;                       /* the inner chain within the pool */
    if (!vfft_policy_rough47_is_prime(r)) return 0;
    return vfft_policy_rough47(r - 1) == 1 ? p : 0;   /* one nested leaf */
}

/* A COMPOSITE prime cell past the inner pool's ceiling: only the Bluestein
 * method serves a prime cell that is not itself prime (Rader is prime-only),
 * and its inner, 2N - 1 rounded up to the pool, cannot be built past the
 * four-step's reach (VFFT_K1FS_MAX_N, since 2026-10-12: the four-step is an
 * inner; ZTURN-T's ceiling before). No engine, no race: the door refuses at
 * once. */
#define VFFT_POLICY_INNER_MAX_N VFFT_K1FS_MAX_N
static inline int vfft_policy_prime_cell_unservable(int N)
{   /* since 2026-11-20 such an N is served when it splits: the four-step's prime sides (16777215 = 4095 x 4097) */
    return vfft_policy_prime_cell(N) && !vfft_policy_is_prime(N) && 2L * N - 1 > (long)VFFT_POLICY_INNER_MAX_N &&
           !vfft_k1fs_band_t(N, 1);
}

/* THE BLUESTEIN INNER SIZES the prime cell races: the next power of two at or past 2N - 1, and
 * the VFFT_POLICY_ILPRIME_SMOOTH_M smallest EVEN 7-smooth sizes between 2N - 1 and it. The
 * convolution needs only M >= 2N - 1, and the power of two can cost up to twice the inner work
 * of the smallest smooth size (N = 530: 2048 against 1120; 2135: 8192 against 4320). Even: the
 * packed pointwise multiply runs in pairs. The pool, never the pick: every size's inners race on
 * the whole convolution (k1_commit.h). Returns the count, the power of two first. */
#define VFFT_POLICY_ILPRIME_SMOOTH_M 3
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

typedef enum
{
    VFFT_FAM_MONO = 0, /* the solo kernels (one call, every registry form) */
    VFFT_FAM_PAIR,     /* the Bailey pairs, R1 x R2 with the form axis     */
    VFFT_FAM_CHAIN3,   /* the 3-stage chain                                */
    VFFT_FAM_FLAT,     /* the flat mixed-radix DIT (odd N)                 */
    VFFT_FAM_ZTT,      /* ZTURN-T, the run-contiguous DIT at pow2          */
    VFFT_FAM_ZTT_ODD,  /* ZTURN-T's staged chains at 2^a * odd             */
    VFFT_FAM_FS,       /* the four-step on the 2D tier                     */
    VFFT_FAM_PRIME,    /* the prime cell: Rader/Bluestein on the whole N   */
    VFFT_FAM_NFAM
} vfft_fam_t;

static inline const char *vfft_policy_fam_name(vfft_fam_t f)
{
    static const char *N[VFFT_FAM_NFAM] = {"mono", "pair", "chain3", "flat", "ztt", "ztt_odd", "fs", "prime"};
    return (f >= 0 && f < VFFT_FAM_NFAM) ? N[f] : "?";
}

/* the families that race in this cell, most-specific band first. Returns the
 * count; writes at most `max`. An empty pool is a REFUSAL, never a licence to
 * fill the cell from another band (NO FALLBACKS). */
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
    if (c->ord == VW2_ORD_SCR)
    { /* ORDER IS A CONTRACT: the scrambled pool races SCRAMBLED WRITERS
       * only — one family per band, never the natural engines */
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
        if (!pow2 && vfft_k1fs_band_t(N, c->T))
        {   /* the non-pow2 upper band (2026-10-12): the four-step's scrambled
             * class against the flat DIT's, both scrambled writers; the prime
             * family where a factor past the chain radices leaves no chain
             * (the prime sides, 2026-11-20: band_t) */
            VFFT__POOL_PUSH(VFFT_FAM_FS);
            VFFT__POOL_PUSH(VFFT_FAM_FLAT);
            if (vfft_policy_prime_cell(N))
                VFFT__POOL_PUSH(VFFT_FAM_PRIME);
            return n;
        }
        if (!pow2 || N < 2048) /* a pow2 above the four-step's band has no scrambled writer: empty */
        {                      /* outside the bands every engine that legally answers a scrambled
                                * request competes: the natural writers (identity is a legal
                                * scrambled permutation) and, at a non-pow2, the flat's own
                                * scrambled class. */
            VFFT__POOL_PUSH(VFFT_FAM_MONO);
            VFFT__POOL_PUSH(VFFT_FAM_PAIR);
            VFFT__POOL_PUSH(VFFT_FAM_CHAIN3);
            if (vfft_policy_ztt_band(N))
                VFFT__POOL_PUSH(VFFT_FAM_ZTT);
            if (!pow2)
                VFFT__POOL_PUSH(VFFT_FAM_FLAT);
            if (vfft_policy_prime_cell(N))
                VFFT__POOL_PUSH(VFFT_FAM_PRIME); /* no chain carries N; natural output: a legal scrambled permutation */
        }
        return n; /* else: empty — the cell refuses */
    }
    if (pow2 && N >= 2048)
    { /* ZTURN-T ALONE to its ceiling; the four-step above it; both AT it */
        if (N <= VFFT_ZTT_MAX_N)
            VFFT__POOL_PUSH(VFFT_FAM_ZTT);
        if (vfft_k1fs_band(N))
            VFFT__POOL_PUSH(VFFT_FAM_FS);
        return n;
    }
    if (!pow2 && vfft_k1fs_band_t(N, c->T))
    {   /* the non-pow2 upper band (2026-10-12, field trial item 1): the
         * four-step's splits against the flat DIT; the prime family where
         * a factor past the chain radices leaves no chain (the prime sides,
         * 2026-11-20: band_t; the prime family's arm is built only where no
         * split builds, k1_commit.h _k1_il_plan_race_ex) */
        VFFT__POOL_PUSH(VFFT_FAM_FS);
        VFFT__POOL_PUSH(VFFT_FAM_FLAT);
        if (vfft_policy_prime_cell(N))
            VFFT__POOL_PUSH(VFFT_FAM_PRIME);
        return n;
    }
    /* the competition band and everything below/beside it */
    if (vfft_policy_ztt_odd_band_nat(N))
        VFFT__POOL_PUSH(VFFT_FAM_ZTT_ODD);
    VFFT__POOL_PUSH(VFFT_FAM_MONO);
    VFFT__POOL_PUSH(VFFT_FAM_PAIR);
    VFFT__POOL_PUSH(VFFT_FAM_CHAIN3);
    if (!pow2 && !vfft_policy_ztt_odd_band_nat(N))
        VFFT__POOL_PUSH(VFFT_FAM_FLAT); /* every non-pow2 cell but the odd band's */
    if (vfft_policy_ztt_band(N))
        VFFT__POOL_PUSH(VFFT_FAM_ZTT);
    if (vfft_policy_prime_cell(N))
        VFFT__POOL_PUSH(VFFT_FAM_PRIME); /* the lengths no chain carries */
#undef VFFT__POOL_PUSH
    return n;
}

/* The cells the K=1 INTERLEAVED path SERVES directly — what a bench or a
 * calibrator means by "this N is the K=1 IL tier's". Below 2048; every
 * non-pow2 N; ZTURN-T's pow2 band; the four-step's band.
 *
 * WIDER THAN `vfft_policy_races`, on purpose: above the race ceiling an odd
 * N is still SERVED — by the prime engine (Rader/Bluestein) at the door,
 * unraced. At N = 262145 the planner refuses to race it and the door serves
 * it, which is why these are two named laws and not one. */
static inline int vfft_policy_k1_direct_cell(const vfft_cell_t *c)
{
    const int N = c->N;
    return N > 0 && (N < 2048 || (N & (N - 1)) != 0 ||
                     vfft_policy_ztt_band(N) || vfft_k1fs_band(N));
}

/* Does the SCRAMBLED class of this cell belong to a WRITER BAND — a band
 * whose own scrambled writer is the ONLY legal answer? At a power of two
 * (ZTURN-T to its ceiling, the four-step above it) and in ZTURN-T's odd
 * band it does, so a scrambled request whose race produced no row builds
 * NOTHING here: a natural-writing pair is not a scrambled plan (NO
 * FALLBACKS). Elsewhere the scrambled pool is the small engines' own race
 * and a miss is simply no verdict.
 *
 * It is (pow2 || odd band), NOT "the pool has one writer": at N = 4 or 8 —
 * a power of two BELOW ZTURN-T's band, where the pool is the small engines
 * — the law still holds and the cell still refuses; narrowing the
 * predicate would change those cells. */
static inline int vfft_policy_scr_writer_band(const vfft_cell_t *c)
{
    return ((c->N & (c->N - 1)) == 0) || vfft_policy_ztt_odd_band(c->N);
}

/* MAY THIS CELL RACE AT ALL? The K=1 interleaved planner's own gate. ONE
 * refusal:
 *
 *   BUDGET     N above the band's race ceiling (vfft_policy_race_max_n):
 *              the scratch planes the race needs are not worth it. */
static inline int vfft_policy_races(const vfft_cell_t *c)
{
    const int N = c->N;
    const int pow2 = (N & (N - 1)) == 0;
    const int oddband = vfft_policy_ztt_odd_band(N);
    if (vfft_policy_prime_cell_unservable(N))
        return 0; /* nothing could win: no race (the door refuses, naming the ceiling) */
    if (pow2 || vfft_k1fs_band_t(N, c->T))
        return (long)N <= (long)VFFT_K1FS_MAX_N;
    if (oddband)
        return (long)N <= (long)VFFT_ZTT_MAX_N;
    return (long)N <= (long)VFFT_K1_IL_PLAN_ODD_MAX_N;
}

/* THE ROW LAW OF A RANK-2/3 REQUEST (2026-10-12). A 2D or 3D plan's rows
 * are 1D c2c cells at the request's last axis (the real tiers' odd rows
 * included), and the K=1 door refuses two kinds of length for want of an
 * engine, with certainty: a non-power-of-two N above the odd band's ceiling
 * (VFFT_K1_IL_PLAN_ODD_MAX_N: no chain races there, ZTURN-T stops there) and
 * outside the four-step's band (no split in its side range, or past 2^24),
 * and a COMPOSITE prime cell (a prime
 * factor above 47, so only the Bluestein method serves it; Rader is prime-
 * only) whose Bluestein inner, 2N - 1 rounded up to the pool, passes the
 * inner pool's ceiling (VFFT_POLICY_INNER_MAX_N). The rank-2/3 doors ask this BEFORE
 * racing their other axes, so such a request refuses at once and in its own
 * name, not after minutes in the row child's. Nothing the door may still
 * serve (a default chain, a raced chain, the prime cell within its inner,
 * Rader at a prime N) is named here. Returns the reason, or NULL. */
static inline const char *vfft_policy_c2c_row_refused(int N)
{
    if (N < 2048 || (N & (N - 1)) == 0)
        return NULL;
    if ((long)N > (long)VFFT_K1_IL_PLAN_ODD_MAX_N && !vfft_k1fs_band_t(N, 1))
        return (long)N > (long)VFFT_K1FS_MAX_N
                   ? "a non-power-of-two length above 16777216 (past the four-step's reach)"
                   : "a non-power-of-two length above 262144 with no four-step split (no divisor pair with both sides in "
                     "64..16384, or, with a prime factor above 47, a column side of 4..16384 and a row side of at most 262144)";
    if (vfft_policy_prime_cell_unservable(N))
        return "a composite length with a prime factor above 47 whose Bluestein inner (2N-1) passes the 16777216 inner ceiling";
    return NULL;
}

/* does this family race in this cell? (the single-family spelling of the
 * pool, for a door that wants to ask about one engine) */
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

/* -- L2, rank >= 2: the COLUMN CHAIN POOL's cap ---------------------------
 * The 2D/3D interleaved column axis enumerates every ordered composition of
 * N1 over the radix pool (il2d_cols.h, _il2d_enum_rec) and races them all
 * (owner, 2026-10-03: the pool is complete, raced in heats). POOL_MAX is the
 * pool's STORAGE, not a cap: the largest pool within the enumerator's reach
 * (VFFT_IL2D_CHAIN_REACH stages) is 170 chains, at N1 = 8640; the largest
 * pool past it (the fewest stages of an N1 with none within the reach) is
 * 720 chains up to N1 = 200000 (196560 = 2^4 3^3 5 7 13, five stages).
 * HEAT is the race's heat: the
 * pool races in balanced heats of at most HEAT arms and the heat winners
 * meet in a final (il2d_tier.h, _il2d_race_chains), so no race holds more
 * chains' tables at once. They live here, ahead of every consumer, because
 * the four-step's super-band (il/rank1/k1_fourstep.h) sizes its arrays by
 * the pool and is included long before the enumerator. The no-silent-caps
 * law is enforced by the enumerator itself. */
#define VFFT_IL2D_POOL_MAX 1024
#define VFFT_IL2D_HEAT 32
/* -- L2, rank >= 2: the COLUMN CHAIN's REACH (2026-11-18; the threading census) ----
 * The enumerator offers every composition within VFFT_IL2D_CHAIN_REACH stages. An N1
 * with none there takes every composition at the fewest stages that compose it, up to
 * VFFT_IL2D_CHAIN_MAX (the column descriptor's 8 stages): the pool's odd radices are
 * single factors up to 47 (no 35, no 49), so 12005 = 5 7^4 needs five, and so do 1513
 * of the 14113 N1 <= 200000 whose primes the pool carries (6860 = 4 5 7^3 the first).
 * Before, such an N1 had no chain and its column pass ran Bluestein or the turned prime
 * pass: 12005 x 32 lane-major 1.6 times slower on one thread than the pinned chain
 * 7.7.7.7.5 and about 10 times at eight threads. An N1 with a chain within the reach
 * keeps exactly its pool (the fewer stages, the fewer passes over the plane). */
#define VFFT_IL2D_CHAIN_REACH 4
#define VFFT_IL2D_CHAIN_MAX 8

/* -- L2, rank >= 2: the BAND-WIDTH LADDER ---------------------------------
 * The widths the 2D c2c tier, the 2D real tier and the 3D tier may race for
 * their column band (wl). A ladder is a pool: the RACE decides. The STRIP
 * ladders are NOT here on purpose: the 2D tier's {16..256} and the 3D
 * tier's {8..1024} are different lists by design. */
static const int VFFT_IL2D_WL_LADDER[] = {8, 16, 32, 64, 128, 256};
/* The ZTURN-T tile widths (in points) the planner races beside untiled at a power of two
 * (dp_planner_il.h); the estimate keeps its tile within the same range. */
static const int VFFT_ZTT_TILE_LADDER[] = {1024, 2048};
#define VFFT_ZTT_TILE_LADDER_N \
    ((int)(sizeof VFFT_ZTT_TILE_LADDER / sizeof VFFT_ZTT_TILE_LADDER[0]))
/* The 2D tier's odd column radices in the column enumerator's order (il2d_cols.h), as a list:
 * X(r) for each. The estimate reads the same list. */
#define VFFT_IL2D_COL_ODD_RADICES(X) \
    X(47) X(43) X(41) X(37) X(31) X(29) X(27) X(25) X(23) X(21) X(19) X(17) X(15) X(13) X(11) X(9) X(7) X(5) X(3)
#define VFFT_IL2D_WL_LADDER_N \
    ((int)(sizeof VFFT_IL2D_WL_LADDER / sizeof VFFT_IL2D_WL_LADDER[0]))

/* -- rank >= 2: the TCUT law, as TWO laws -----------------------------------
 * vfft_policy_il2d_wl_cut: a band width wl is LEGAL for a column chain iff wl
 * divides N and some stage span L[s] divides wl; the cut is the FIRST such
 * stage (-1 = illegal). vfft_policy_il2d_cut_of: the cut of a width ALREADY
 * admitted (the c2c axis race), which always has one. Two predicates, so two
 * functions; each site keeps its exact meaning. */
static inline int vfft_policy_il2d_cut_of(int nst, const int *L, int wl)
{
    int s;
    for (s = 0; s < nst; s++)
        if (wl % L[s] == 0)
            return s;
    return -1;
}
static inline int vfft_policy_il2d_wl_cut(int N, int nst, const int *L, int wl)
{
    if (wl <= 0 || wl > N || N % wl != 0)
        return -1;
    return vfft_policy_il2d_cut_of(nst, L, wl);
}

/* -- rank >= 2: a legal CASCADE band width ---------------------------------
 * A stage span may join the band-width race iff it is at least 8 rows and
 * the tcut law admits it — one predicate for the 2D c2c, 2D real and 3D
 * tiers. The L2 gate (vfft_policy_fits_l2) stays beside it at each site:
 * hardware, not law. */
static inline int vfft_policy_il2d_band_ok(int N, int nst, const int *L, int w)
{
    return w >= 8 && vfft_policy_il2d_wl_cut(N, nst, L, w) >= 0;
}

/* -- rank 2, c2c: the row engine FIXED by admission (2026-11-08) -----------
 * The one-pass row kernel at N2 is THE row engine of the plane -- the per-row
 * 1D plan and the two-pass rows are not raced against it -- when it exists
 * and holds its row in the vector registers: a whole-row form up to
 * VFFT_POLICY_IL2D_ROW_WHOLE_MAX points, half the register file (16 on AVX2:
 * 16 ymm of 2 points; 64 on AVX-512: 32 zmm of 4, where the one-pass row
 * kernels of 16, 32 and 64 are whole-row forms), or a split form
 * (vfft_il_row_split: AVX2 32 and 64, AVX-512 128). The odd rows of 25 and 27
 * are inside the rule like every other length (the owner, 2026-11-24: "we can
 * include them in ... larger kernels can benefit avx512 even more, because zmm
 * registers are 32 there"): they kept their race while their whole-row kernels
 * were the direct conjugate-pair form through a spill array; since 2026-11-24
 * the row kernels of 15, 21, 25, 27 are the factored ones (n1ccs_ct, no spill
 * array; alone 1.3 to 2.0 times faster on the 14900KF, AVX2). The change reaches
 * AVX-512 alone (on AVX2 both lie past the 16 points of the whole-row bound) and
 * is NOT MEASURED there. AVX-512 takes the
 * same rule by its own register file (owner, 2026-11-09: a fix for AVX2 is a
 * fix for AVX-512, adjusted as its data comes in; on Emerald Rapids the
 * two-pass rows the old bound left at 32 and 64 lost to MKL, 0.68-0.74).
 * Evidence (AVX2),
 * 2026-11-08: over the 159 power-of-two
 * planes the planner never banked the per-row plan where a one-pass kernel
 * exists, and the two-pass rows tied the kernel at rows of 32 and 64 (within
 * the control's spread) at all 14 planes that had banked them; the odd rows of
 * 25, 27, 35, 45, 49, 60, 63 (whole-row forms above 16) keep their race, as the
 * 2026-10-26 record banks the per-row plan there. Pure arithmetic over the
 * facts the caller holds (the kernel's existence and form). The 2D estimate
 * asks the same predicate (est__ro_2d). */
#define VFFT_POLICY_IL2D_ROW_WHOLE_MAX (VFFT_IL_VW == 8 ? 64 : 16)
static inline int vfft_policy_il2d_row_fixed(int N2, int has_kernel, int split)
{
    return has_kernel && (N2 <= VFFT_POLICY_IL2D_ROW_WHOLE_MAX || split);
}

/* -- rank 2, real: the DESTROYING c2r -------------------------------------
 * A c2r request may permit the plan to overwrite its input
 * (vfft_config_t.destroy_input). At one thread the permission is used in ONE
 * structure (on T > 1 threads: the law below): the
 * reverse column pass served as a SINGLE KERNEL CALL -- a one-stage chain
 * (one_stage), or a one-kernel leaf registered at N1 (nleaf) -- run in place
 * on the caller's CCE plane, the row pass reading it, the column-inverse
 * plane untouched. A chain of two stages or more runs through its own scratch
 * whatever plane it lands on: there is nothing to save (measured 2026-10-06,
 * one plan both ways: 256x256 and 512x512 at 1.00; the one-kernel cells
 * 1.06-1.27 once the planes leave L1). One thread; never a prime-column route
 * (Bluestein, the turned pass). The request's own K = 1 plan only: a plan
 * never hands the permission to a child (the 2D plane queue clears it for its
 * inner plans). NO SIZE RULE: an eligible cell RACES the
 * in-place form against the scratch form (L1-sized planes go either way),
 * and the scratch form serves everywhere else, whatever the request
 * permits. In place the column pass lands on the caller's plane by the law
 * below at every thread count (2026-12-03): the destroying form is that law's
 * one-kernel case there, so it serves out of place only, where its rows read
 * the input plane and write the output (every row engine takes that call, the
 * rows kernel included: its in-place-safe form, 2026-12-03). */
static inline int vfft_policy_il2d_c2r_destroy_ok(const vfft_cfg_t *cfg, int nthreads, int one_stage,
                                                  int nleaf, int prime_col)
{
    return cfg && cfg->destroy_input && cfg->placement != VFFT_INPLACE &&
           cfg->transform == VFFT_C2R && nthreads <= 1 && !prime_col &&
           (one_stage || nleaf > 0);
}

/* -- rank 2, real: C2R'S COLUMN PASS ON THE CALLER'S PLANE ------------------
 * On T > 1 threads, where the request lets the plan overwrite its input (in
 * place: destroyed by nature; out of place: vfft_config_t.destroy_input), the
 * reverse column pass -- whatever its form and threading, a chain of any
 * length -- lands on the caller's CCE plane and the row pass reads it there:
 * the column-inverse plane is neither written nor read back. ALWAYS ON (owner,
 * 2026-12-02), no race and no token: the second plane costs a pass three line
 * transfers where one plane costs two (read, write-back; the second plane's
 * read-for-ownership on top), and from about half the L3 per plane the two
 * planes no longer fit where the one does. Measured 2026-12-02, 24 planes of 1 -
 * 64 MB over rows of 588, 1050, 2058, the estimate's plans, bitwise the same
 * output: in place 0.61 - 0.93 of the second plane's time at 8 threads, 0.72 -
 * 0.92 at 4, none slower; out of place under the permission 0.73 - 1.00 at 8,
 * 0.83 - 0.98 at 4. Every column form gathers its part of the source before it
 * writes that part (the strips, the matched partition, the tile, the serial
 * natural pass; a one-stage pass is the kernel in place, as the r2c pass and
 * the destroying c2r run it). In place the rows then read the plane they
 * write, row by row: every row engine, the rows kernel included (its
 * in-place-safe form, 2026-12-03).
 * IN PLACE AT EVERY THREAD COUNT (2026-12-03): on the private plane an in-place
 * plan's row pass moved each row back onto the caller's row before its in-place
 * inner ran (the per-row route's copy, il2d_tier.h _il2d_door_ip_range): one
 * more read and write of the plane, the whole in-place cost of the one-thread
 * planes (1.05 - 1.27 against out of place on L1 planes, 2026-11-30). On the
 * caller's plane each row is already where its in-place inner runs. One thread
 * out of place keeps the private plane: its rows land with no copy, and below
 * the L2 the second plane costs a chain nothing (2026-10-06); the destroying
 * c2r above races the one-kernel pass there. The PRIME-COLUMN ROUTES too
 * (2026-12-03): the Bluestein pipeline reads a window's lanes of every row into
 * its scratch before it writes them back (il2d_cols.h _il2d_blu_cols_range: the
 * serial pass one window, the threaded pass a window a worker), the turned pass
 * turns its lanes into its scratch before it turns them out (serial), its
 * threaded form reads the whole plane in its first phase and writes in its last
 * (il2d_tier.h _il2d_tpc_cols_mt). onek_alias: the plan's column pass is one
 * kernel at a pitch where it aliases itself in place
 * (vfft_policy_il2d_onek_aliases, below): at one thread the column pass
 * keeps the private plane there. */
static inline int vfft_policy_il2d_c2r_cols_inplace_ok(const vfft_cfg_t *cfg, int nthreads, int onek_alias)
{
    return cfg && cfg->transform == VFFT_C2R && !(onek_alias && nthreads <= 1) &&
           (cfg->placement == VFFT_INPLACE || (cfg->destroy_input && nthreads > 1));
}

/* -- rank 2, real: A ONE-KERNEL COLUMN PASS IN PLACE AT AN ALIASING PITCH -----
 * A reverse column pass that is one kernel (a one-stage chain) of N1 points,
 * run in place on a plane whose pitch hp1 is 16 bytes past a multiple of 4096
 * (hp1 = 1 mod 256: 512 | N2), loads the next column pair from the lines
 * whose stores of the pair just written are still in flight, 4 KB apart in
 * the low twelve address bits: the loads wait on them (the pitch forms below:
 * n1c_16 2.4 - 2.8x at 16x1024 and 16x4096, 1.06 - 1.16x at N1 = 32, nothing
 * from 64; 2026-10-06). Off the caller's plane the pass writes a private plane
 * at the pitch form's pitch and the alias is gone. Measured 2026-12-03 (one
 * thread, in place, the estimate's plans; the caller's plane against the
 * private plane at hp1 + 3, the same plan in one process, bitwise): at
 * 512 | N2, N1 = 16 1.17 - 1.39 from 16 x 512 to 16 x 4096 (1.02 at 16 x 8192),
 * 8 x 512 1.21, 13 x 1024 1.06, N1 = 32 0.97 - 1.03, 12 x 1024 1.00; faster
 * on the caller's plane at 8 x 1024 and 8 x 4096 (0.91 - 0.94) and at N1 = 2
 * and 4 (0.86 - 0.91), which this class keeps on the private plane all the
 * same (the pitch forms' documented class, not refitted); from 64 0.75 - 0.85
 * and off this pitch 0.75 - 0.96 (hp1 = 0 or 129 mod 256 too, but for two odd
 * N2 with an engine's rows, 11 x 257 and 16 x 257, 1.03). On T > 1 threads the
 * threaded pass on the caller's plane was faster on every one of the 33 cells
 * (8 threads, 0.44 - 0.96): the class is one thread's. */
#define VFFT_POLICY_IL2D_ALIAS_N1 63
static inline int vfft_policy_il2d_onek_aliases(int N1, size_t hp1)
{
    return N1 <= VFFT_POLICY_IL2D_ALIAS_N1 && hp1 % 256 == 1;   /* 16 hp1 = 16 mod 4096 */
}

/* -- rank 2, real: the ROW ENGINES' DOORS by the parity of N2 --------------
 * The 2D real row plan races per-row engines in the row role
 * (il2d_real_plan.h). Which door's engines are candidates is a law of N2's
 * parity, the law the 1D real door keeps (real_create_il.h): the EVEN door's
 * -- the rows kernel, zr2c at its routes, the real pairs, ZTT-r -- at an
 * even N2; the ODD door's -- the real flat DIT, the real Bluestein -- at an
 * odd N2; the real mono at either parity inside its own band. An even-door
 * engine asked at an odd N2 is not merely slow: zr2c builds, races its child
 * and banks the recipe before any gate drops it (2026-10-07). The row route
 * the tier has (the row child) is arm 0 at every N2. */
static inline int vfft_policy_il2d_rows_even_door(int N2)
{
    return (N2 & 1) == 0;
}
static inline int vfft_policy_il2d_rows_odd_door(int N2)
{
    return (N2 & 1) != 0;
}

/* -- rank 2, real: IN PLACE (docs/roadmap/real_inplace_design.md, 2026-10-08) --
 * The in-place real contract at rank 2: ONE interleaved plane, every row
 * padded to 2 (N2/2 + 1) doubles (FFTW's and MKL's in-place real layout),
 * in == out. The cell races its own forms and banks on its own pl=ip row
 * (the wisdom key's placement); every walk shape that can serve in place
 * is a candidate, and placement is per PASS inside the plan (a private
 * landing can sit anywhere). Admitted: R2C and C2R (a C2R in place
 * destroys its input by nature: the column pass lands on the private plane
 * or, as the destroying form, on the caller's; the rows land row by row),
 * one transform, any thread count (the row pass by row ranges -- an engine
 * through its clones, the door route across the batch's clones -- and the
 * column pass under the colmt verdict; the whole-plan forms stay one thread,
 * as out of place), DEFAULT or NATURAL order -- the out-of-place tier's own
 * classes.
 * The rows kernel (r2zr) serves both placements (2026-12-03): it takes an
 * aliased call, each row onto its own row (its planes are not __restrict__,
 * every iteration loads its rows before it stores them, and a lone last row
 * runs in both lanes on its own row) -- R2C in place on the one plane, C2R's
 * rows from the column-inverse plane, the fused walk's staging or the
 * caller's plane. */
static inline int vfft_policy_il2d_ip_ok(const vfft_cfg_t *cfg, int nthreads)
{
    (void)nthreads;   /* every thread count since 2026-10-08 night */
    return cfg && (cfg->transform == VFFT_R2C || cfg->transform == VFFT_C2R) && cfg->dims == 2 && cfg->howmany == 1 &&
           cfg->layout == VFI_LAYOUT_IL && cfg->placement == VFFT_INPLACE &&
           (cfg->order == VFI_ORDER_DEFAULT || cfg->order == VFI_ORDER_NATURAL);
}
/* THE CONTIGUOUS BATCH OF PLANES IN PLACE (the plane queue, il/rank2/plane_queue.h,
 * 2026-10-18): K >= 2 padded planes one after another -- plane t at
 * x + t N1 2 (N2/2 + 1) doubles, every row padded to 2 (N2/2 + 1) -- each the
 * in-place plane above, run by the queue over the K = 1 in-place plan (the
 * out-of-place batch of planes has been the queue's since its first day; the
 * queue reads the K = 1 pl=ip row only and banks its loop-vs-queue verdict
 * there). R2C and C2R, the DEFAULT geometry (a rank-2 batch is contiguous
 * planes) or the explicit one, DEFAULT/NATURAL order. A law of its own, never
 * a widening of the one above: door 2 (vfft.c, _vfft_create_outer) admits
 * through il2d_ip_ok and reads the plan's pitch off the tier's handle, which
 * the queue's wrapper has not. */
static inline int vfft_policy_il2d_ip_batch_ok(const vfft_cfg_t *cfg)
{
    return cfg && (cfg->transform == VFFT_R2C || cfg->transform == VFFT_C2R) && cfg->dims == 2 && cfg->howmany >= 2 &&
           cfg->layout == VFI_LAYOUT_IL && cfg->placement == VFFT_INPLACE &&
           (cfg->batch_geom == VFFT_BATCH_DEFAULT || cfg->batch_geom == VFFT_BATCH_CONTIGUOUS) &&
           (cfg->order == VFI_ORDER_DEFAULT || cfg->order == VFI_ORDER_NATURAL);
}
/* DOOR 2, the plan's own plane (owned_buffers = 1): the CCE pitch the plan
 * names, in complex. The caller's layout (hp1) where it is harmless; hp1 + 8
 * where 16 hp1 bytes is 16 bytes past or before a 4 KB multiple -- the pitch
 * at which a one-kernel column pass in place aliases its loads against the
 * stores of the pair just written (il2d_real_pitch.h: 512 | N2 and its
 * neighbours). A plan at another pitch than hp1 is the cell's PITCH TWIN: it
 * races its own pitch-sensitive verdicts, the _p token set on the cell's
 * pl=ip row (owner, 2026-10-08). */
static inline size_t vfft_policy_il2d_ip_pitch(size_t hp1)
{
    const size_t m = (16 * hp1) % 4096;
    return (m == 16 || m == 4096 - 16) ? hp1 + 8 : hp1;
}

/* -- rank 2, real: THE REAL AXIS ON N1 --------------------------------------
 * The r2c plan's whole-plan form (il2d_real_axis.h): row pairs packed into
 * one complex row, the c2c column chain at N1/2, the fold across columns,
 * c2c(N2) on N1/2+1 rows. It is a CANDIDATE wherever the walk can be built
 * -- an interleaved out-of-place r2c request at an even N1 >= 4 (a half
 * plane with a column chain) and an odd N2 (where the standard walk's rows
 * are the odd door's engines, each near a full c2c at a prime N2) -- and the
 * race against the standard walk decides per cell, never a size rule
 * (measured 2026-10-07: it wins every prime N2 with N1/2 >= 4 by 1.08-1.44x
 * and N2 = 15, and loses every composite odd N2 raced). One thread: the
 * serial form; the threaded form is its own piece. An even N2 is never
 * admitted: the standard walk's rows are the even door's engines there and
 * the form lost at every even N2 measured (0.50-0.98,
 * docs/research/il2d_real_levers). The request's own plan only, never a
 * child's. */
static inline int vfft_policy_il2d_raxis_ok(const vfft_cfg_t *cfg, int nthreads, int N1, int N2)
{
    return cfg && cfg->transform == VFFT_R2C && cfg->layout == VFI_LAYOUT_IL &&
           cfg->placement == VFFT_OUTOFPLACE && nthreads <= 1 &&
           N1 >= 4 && (N1 & 1) == 0 && (N2 & 1) != 0;
}

/* -- rank 2, real: THE FUSED WALK (the rows fused into column stage 0) ------
 * The r2c plan's whole-walk form (il2d_real_fuse.h): the row pass runs a
 * stage-0 digit's row set {d + j N1/R0} at a time into a dense staging, and
 * stage 0's digit butterfly reads the staging straight away; the suffix and
 * the natural leaf then run per stage-0 sub-problem (a tile of N1/R0 rows).
 * One plane write and one plane read fewer than rows-then-columns. It is a
 * CANDIDATE at every interleaved out-of-place r2c request on a natural
 * column chain of two stages or more (the structural part the planner
 * keeps) at one thread, and the race against the standard walk decides per
 * cell -- NO SIZE RULE, although the gain was measured past L2 only (2026-10-07,
 * docs/research/il2d_real_levers: L3 gm 1.10 r2c, 1.19 c2r, up to 1.38 /
 * 1.46; L2 0.99 / 1.02): an L2 cell races and keeps the standard walk. The
 * two-phase law's rationale stands (every row is complete before any column
 * stage reads it); its letter (the row PASS complete before stage 0) is what
 * this form gives up (owner, 2026-10-07). Both directions: the c2r twin runs
 * the reverse leaf and the mids per tile, then stage 0's digit d into the
 * staging and that digit's backward rows from it -- the column-inverse plane
 * never written. Each direction's verdict is its own (tf= / tf_c2r=). The
 * threaded form is its own piece. */
static inline int vfft_policy_il2d_tfuse_ok(const vfft_cfg_t *cfg, int nthreads)
{   /* both placements: the walk reads every row before its first write to the plane */
    return cfg && (cfg->transform == VFFT_R2C || cfg->transform == VFFT_C2R) &&
           cfg->layout == VFI_LAYOUT_IL && nthreads <= 1;
}

/* -- rank 2, real: THE PITCH FORMS (il2d_real_pitch.h) ----------------------
 * The CCE plane's pitch hp1 = N2/2 + 1 is the caller's. Two planes the
 * caller never sees may leave it, where the one-kernel column pass (the
 * N1-point leaf at N1 <= 64, the blocked leaf at 128) runs in place on a
 * plane whose pitch is 16 bytes past a multiple of 4096 (512 | N2) and its
 * 32-byte loads of the next column pair alias the stores of the pair just
 * written (measured 2026-10-06: n1c_16 2.4-2.8x slower at 16x1024 and
 * 16x4096; 1.06-1.16x at N1 = 32; nothing from 64; docs/research/il2d_real_levers):
 *   cxp  a c2r plan's column-inverse plane at hp1 + d: the one-kernel pass
 *        writes it, the rows read it, nothing else sees it. Only where hp1 is
 *        ODD (N2 = 0 mod 4): an even hp1 is already off the aliasing pitch.
 *        The law of d: 1, unless 16 (hp1 + 1) is itself a multiple of 4096
 *        (N2 = 1020, 1021 mod 1024: the kernel ran 2.1x slower there), then 3.
 *   csk  an r2c plan's one-kernel pass on a SKEWED private plane at hp1 + 8
 *        (the c2c tier's skewed column pass keeps the same +8 complex), the
 *        rows landing there and copied out afterwards: the copy pays only
 *        where the kernel's loss was large (N1 = 16, the plane in L2:
 *        1.15-1.31; 0.80-0.99 everywhere else measured).
 * Both are CANDIDATES raced against the plan as it stands, whole transform,
 * no size rule; one thread (the threaded passes keep hp1). The c2r plan's
 * destroying form and the fused walk have their own planes and are not
 * combined with these. */
static inline int vfft_policy_il2d_cxp_ok(const vfft_cfg_t *cfg, int nthreads, int N2)
{   /* both placements: the column-inverse plane is a private landing */
    return cfg && cfg->transform == VFFT_C2R && cfg->layout == VFI_LAYOUT_IL &&
           nthreads <= 1 && ((N2 / 2 + 1) & 1) != 0;
}
static inline size_t vfft_policy_il2d_cxp_pitch(size_t hp1)
{
    return ((16 * (hp1 + 1)) % 4096 == 0) ? hp1 + 3 : hp1 + 1;
}
static inline int vfft_policy_il2d_rcsk_ok(const vfft_cfg_t *cfg, int nthreads)
{   /* both placements: a private landing, the rows copied out onto the caller's plane */
    return cfg && cfg->transform == VFFT_R2C && cfg->layout == VFI_LAYOUT_IL && nthreads <= 1;
}
static inline size_t vfft_policy_il2d_rcsk_pitch(size_t hp1)
{
    return hp1 + 8;
}

/* -- rank >= 2: which PASS an axis runs ------------------------------------
 * The shared column builder races and builds either the NATURAL-leaf pass
 * or the SCRAMBLED pass for one axis. Which one is a law of (rank, axis,
 * order class), not of the caller: 2D = the request's class; 3D axis 0 =
 * the scrambled class for BOTH (the natural class orders planes in its
 * plane pass, never in the column pass -- fftnd_il.h); 3D axis 1 = the
 * request's class. Race on this, never on the row LABEL: the label
 * disagrees at 3D axis 0, where it would time a pass the tier never runs. */
static inline int vfft_policy_rankn_axis_nat(int rank, int axis, int ord)
{
    if (rank >= 3 && axis == 0)
        return 0;
    return ord == VW2_ORD_NAT;
}
/* the LANE-MAJOR batches of rank 2 and 3 (il/rank2/lm_batch2d_il.h, il/rank3/lm_batch3d_il.h):
 * every axis a column pass and no plane pass after it, so the first axis leaves the cell's
 * class at every rank -- natural for a natural cell, the scrambled comb otherwise. The
 * rank-N law above does not apply to them: its scrambled first axis is ordered by the
 * tier's plane pass, which the batch never runs (gated: a natural 3D batch under that law
 * is wrong by 1.4 at every smooth first axis). */
static inline int vfft_policy_lm_axis_nat(int ord)
{
    return ord == VW2_ORD_NAT;
}

/* -- rank 3, REAL (fftnd_real_il.h, 2026-10-07) ---------------------------
 * The contract of the rank-3 interleaved real tier: R2C and C2R, one
 * transform, OUT OF PLACE (the 2D real law: in place needs the padded-pitch
 * caller contract), DEFAULT/NATURAL order (SCRAMBLED exists for no real
 * transform), every dim >= 2. The threaded forms are the next phase; a
 * threaded request is served by the serial walk until then. One volume per
 * plan: a batch is the volume queue's (vfft_policy_ilndr_batch_ok below). */
static inline int vfft_policy_ilndr_ok(const vfft_cfg_t *cfg, size_t howmany)
{
    return cfg && (cfg->transform == VFFT_R2C || cfg->transform == VFFT_C2R) && cfg->dims == 3 && howmany == 1 &&
           cfg->layout == VFI_LAYOUT_IL && cfg->placement == VFFT_OUTOFPLACE &&
           (cfg->order == VFI_ORDER_DEFAULT || cfg->order == VFI_ORDER_NATURAL) &&
           cfg->n[0] >= 2 && cfg->n[1] >= 2 && cfg->n[2] >= 2;
}
/* IN PLACE at rank 3 (docs/roadmap/real_inplace_design.md, 2026-10-08): one
 * volume, every row padded to 2 (N3/2 + 1) doubles (FFTW's and MKL's in-place
 * real layout), in == out; R2C and C2R, any thread count (the plane arm in
 * place on the workers' clones; a threaded c2r deals the cycles of the planes'
 * positions to the workers), DEFAULT/NATURAL order, every dim >= 2. A c2r in
 * place destroys its input by nature: axis 0 runs in the caller's volume, and
 * the planes walk the cycles of their positions through the plan's buffers.
 * One volume per plan: a batch is the volume queue's (below). */
static inline int vfft_policy_ilndr_ip_ok(const vfft_cfg_t *cfg, size_t howmany, int nthreads)
{
    (void)nthreads;   /* every thread count since 2026-10-08 night: the plane arm in place, the c2r planes by cycles */
    return cfg && (cfg->transform == VFFT_R2C || cfg->transform == VFFT_C2R) && cfg->dims == 3 && howmany == 1 &&
           cfg->layout == VFI_LAYOUT_IL && cfg->placement == VFFT_INPLACE &&
           (cfg->order == VFI_ORDER_DEFAULT || cfg->order == VFI_ORDER_NATURAL) &&
           cfg->n[0] >= 2 && cfg->n[1] >= 2 && cfg->n[2] >= 2;
}
/* THE CONTIGUOUS BATCH OF VOLUMES (the VOLUME QUEUE: il/rank2/plane_queue.h one
 * rank up, 2026-10-18): K >= 2 volumes one after another -- volume t at
 * x + t N1 N2 N3 reals and its bins at z + t 2 N1 N2 (N3/2 + 1) doubles out of
 * place; in place one buffer of K volumes, every row padded to 2 (N3/2 + 1)
 * doubles -- each the single-volume contract above. R2C and C2R, either
 * placement, on the DEFAULT geometry (the header's promise: a real batch of
 * rank 3 is contiguous volumes) or the explicit one, DEFAULT/NATURAL order,
 * every dim >= 2. Served by the queue over the K = 1 plan (the primary at the
 * caller's T, serial clones for the queue arm), which reads the single-volume
 * rows only -- place=oop or place=ip as the request is -- and banks its
 * loop-vs-queue verdict on the batch's own row (pq=, q = K; plane_queue.h).
 * A law of its own, never a widening
 * of the two above: door 2 (vfft.c, _vfft_create_outer) admits through
 * ilndr_ip_ok and reads the tier's descriptor off the plan, which the queue's
 * wrapper has not. The lane-major geometry is not this law's: named, it is
 * the lane-major door's (il/rank3/lm_batch3dr_il.h, vfft_policy_batch_lane_major). */
static inline int vfft_policy_ilndr_batch_ok(const vfft_cfg_t *cfg, size_t howmany)
{
    return cfg && (cfg->transform == VFFT_R2C || cfg->transform == VFFT_C2R) && cfg->dims == 3 && howmany >= 2 &&
           cfg->layout == VFI_LAYOUT_IL &&
           (cfg->placement == VFFT_OUTOFPLACE || cfg->placement == VFFT_INPLACE) &&
           (cfg->batch_geom == VFFT_BATCH_DEFAULT || cfg->batch_geom == VFFT_BATCH_CONTIGUOUS) &&
           (cfg->order == VFI_ORDER_DEFAULT || cfg->order == VFI_ORDER_NATURAL) &&
           cfg->n[0] >= 2 && cfg->n[1] >= 2 && cfg->n[2] >= 2;
}
/* -- rank 4 to 7, REAL, THE CONTIGUOUS BATCH (2026-11-22): K >= 2 transforms one after another, out of place --
 * transform t at x + t N1 .. Nr reals, its bins at z + t 2 N1 .. N(r-1) (Nr/2 + 1) doubles -- each the
 * single-transform contract of il/rank3/fftnd_realn_il.h, on the DEFAULT geometry or the explicit one. Served by
 * the queue over that plan, as the volume queue at rank 3. In place and lane-major are not this law's. */
static inline int vfft_policy_ilrn_batch_ok(const vfft_cfg_t *cfg, size_t howmany)
{
    int i;
    if (!(cfg && (cfg->transform == VFFT_R2C || cfg->transform == VFFT_C2R) && cfg->dims >= 4 && cfg->dims <= 7 &&
          howmany >= 2 && cfg->layout == VFI_LAYOUT_IL && cfg->placement == VFFT_OUTOFPLACE &&
          (cfg->batch_geom == VFFT_BATCH_DEFAULT || cfg->batch_geom == VFFT_BATCH_CONTIGUOUS) &&
          (cfg->order == VFI_ORDER_DEFAULT || cfg->order == VFI_ORDER_NATURAL)))
        return 0;
    for (i = 0; i < cfg->dims; i++)
        if (cfg->n[i] < 2)
            return 0;
    return 1;
}
/* -- the GROUPS arm of the volume queue (plane_queue.h, 2026-10-19): K groups of
 * G = T / K threads, one volume each, all at once in one pool run, raced at create
 * against the loop (the primary at T, K times) and the queue (K serial clones, T - K
 * cores idle). Measured 64x64x64 x 4 at T = 8 R2C: loop 274 us, queue 353 us, MKL's
 * contiguous batch 190 us, where the one-volume plan runs 76.6 us at T = 8 against
 * 302-329 us at one thread (eight threads buy 4.0-4.3x): two threads per volume at
 * near-ideal halves beat eight threads at four volumes. The arm's domain: a contiguous
 * rank-3 real batch (ilndr_batch_ok) with EVERY EXTENT A POWER OF TWO (the owner's rule:
 * the arm races at pow2 cells only; a pow2 first axis also never carries a Rader
 * column stage), at 2 <= K <= T / 2, so G >= 2 (at G = 1 the arm IS the queue: K serial
 * instances on K workers), T >= 4; in place r2c as the tier serves it, in place c2r
 * not yet (the pieces walk is dealt per execute). The remainder
 * T - K G idles: a batch takes as long as its slowest group, and uneven groups cannot
 * shorten it. Whether the G-thread plan can run as a group is the tier's
 * (_ilndr_group_ok: a threaded verdict at G, no Rader column stage), and the race
 * decides, never this law. -- */
static inline int vfft_policy_pq_groups_ok(const vfft_cfg_t *cfg, size_t howmany, int nthreads)
{
    if (cfg && cfg->transform == VFFT_C2C)
    {   /* COMPLEX, rank 4 to 7 (2026-11-22): a contiguous batch of K <= T / 2 transforms, any extents; whether the
         * plan at G threads can run as a group is the tier's (fftnd_il.h _ilnd_group_ok). Rank 2 and 3 complex
         * batches have no groups arm. */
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
/* -- rank 3, C2C, the CONTIGUOUS BATCH (fftnd_il.h through the volume queue,
 * 2026-10-18): K >= 2 volumes one after another, volume t at z + t 2 N1 N2 N3
 * doubles, either placement (the single-volume plan serves both from its one
 * placement-blind row), every order (the inner plan's class: natural by
 * default), every dim >= 2, on the DEFAULT geometry (a C2C batch's DEFAULT is
 * contiguous) or the explicit one; lane-major when named is the lane-major
 * door's (vfft_policy_batch_lane_major). The tier itself stays one volume per
 * plan. */
static inline int vfft_policy_ilnd_batch_ok(const vfft_cfg_t *cfg, size_t howmany)
{   /* rank 3; rank 4 to 7 too since 2026-11-22 (the same queue over the tier's plan of that rank) */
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
/* the strip form's default width: N1 x w complex within 256 KB (half of L2's
 * way set, measured 2026-10-07 on the probe), at least 8 columns, at most the
 * virtual row; the raced width (nsw=) replaces it */
static inline int vfft_policy_ilndr_strip_w(int N1, size_t plane)
{
    size_t w = (256u * 1024u) / (16u * (size_t)N1);
    if (w > plane)
        w = plane;
    if (w < 8)
        w = 8;
    return (int)w;
}

/* -- rank 3, threaded: where the SERIAL arm is raced ----------------------
 * The rank-3 tier's threaded race (fftnd_il.h) runs the plane partition
 * over both structures; serial joins it only on a cube this small. Measured
 * over the eight-thread verdicts of 2026-09-24/25 (about 1,500 cells): serial
 * won up to 256 KB and never above (2x2x2 by 20x, 8x8x8 by 2.5x: a fork-join
 * costs more than the transform). The bound is one doubling past the
 * largest win. Above it the serial arm only spends the race's time: it is
 * the slowest arm to sample (7.7 ms per execute at 8x128x2048 against 3 ms
 * threaded). */
#define VFFT_POLICY_ILND_SERIAL_MAX_BYTES (512L * 1024L)
static inline int vfft_policy_ilnd_mt_serial_arm(long bytes)
{
    return bytes <= VFFT_POLICY_ILND_SERIAL_MAX_BYTES;
}

/* -- rank 3, threaded, natural order: the STRIPS form wherever axis 0
 * permutes -------------------------------------------------------------
 * A note, not a helper: the law is applied where the threaded race builds
 * its arms (_ilnd_mt_race, fftnd_il.h, on `strip_ok`). At T > 1 the natural
 * class threads the strips form whenever axis 0 permutes (a chain of two or
 * more stages, no Bluestein) and its strip scratches exist; the cycle form
 * threads only where the strips cannot run (a single-stage or Bluestein
 * axis 0). The two forms are not raced against each other threaded.
 * Measured over the eight-thread grid (2026-09-26, the longer race): strips
 * won every such cell but one, 64x4096x4, where the cycle form was 2-9%
 * faster. At ONE thread both forms stay raced (nf=): there the cycle form
 * keeps the cubes that fit L3. */

/* -- rank 3, REAL, threaded: the STAGE-WISE axis 0 (fftnd_real_il.h, nf = 3,
 * cmtf=3, 2026-10-19) -----------------------------------------------------
 * A note, not a helper: the admission is applied where the tier's threaded
 * race builds its arms (`stages_mt`). The r2c pay-once twin's axis 0 dealt
 * by STAGE and by BUTTERFLY GROUP (one fork-join per stage, every worker
 * whole planes) instead of by row block, raced beside the leaf-oop and strips
 * forms wherever the pay-once pieces exist over a plain kernel chain of TWO
 * STAGES OR MORE (at one stage the deal is the leaf-oop's own) and no Rader
 * stage (the engine's scratch is the pool slot's, not a group's). Never c2r:
 * its axis 0 reads the caller's clean volume, and the penalty the form
 * removes is r2c's alone -- its axis 0 reads the planes' output while it sits
 * modified in the other workers' L2s, in a column-strided pattern the
 * prefetchers do not cover (measured 2026-10-19 at 64^3 T=8: ~8 us of a
 * 33-41 us axis 0 against c2r's 20-24). The same pass runs cooperatively
 * inside the volume queue's groups arm (_ilndr_execute_group). */

/* -- rank 1, the FOUR-STEP: its inner 2D plan is SCRAMBLED, whatever the
 * request asked ----------------------------------------------------------
 * The K=1 four-step (il/rank1/k1_fourstep.h) serves N = N1 x N2 through an
 * inner 2D interleaved plan. The order of that intermediate belongs to the
 * algorithm, not to the caller, and it is SCRAMBLED for both order classes:
 *   - the four-step's result is transposed by construction (frequency
 *     k1 + N1*k2 lands at plane position p(k1)*N2 + k2), so a NATURAL result
 *     needs one transpose whatever the inner plan does. That transpose reads
 *     each row from its scrambled position and writes it to its natural
 *     place in the same sweep; a SCRAMBLED result is the plane as it is;
 *   - a natural inner plan would spend its own reordering pass and the
 *     transpose would still follow: the same output, one more sweep over the
 *     whole signal;
 *   - the per-position twiddle table and the transpose are built around the
 *     scrambled column comb, and the create refuses a natural inner plan
 *     rather than compute a wrong result.
 * An inner plan names its order and never passes DEFAULT: DEFAULT is the
 * caller's contract (L4), and a plan that borrowed it would change with it. */
static inline int vfft_policy_k1fs_inner_order(void)
{
    return VFI_ORDER_SCRAMBLED;
}

/* -- L3 (retired 2026-09-25). The per-thread-count fence lived here while a
 * threaded verdict was a payload token tagged with the T it was raced at.
 * Since wisdom2 v1.3 the thread count is a KEY axis (nthreads=): a threaded
 * plan's row is its own and a lookup at the plan's T can only find a
 * verdict raced at that T. The K>1 batch verdicts (tcmt, pq) are keyed by
 * it as well since 2026-11-01. */

/* -- L6. ENGINE PRESENCE: "a K=1 interleaved handle exists for this cell" -
 * THREE doors ask this; one list, so a new engine cannot be built and
 * banked and then refused at a door that never learned it. It is a
 * PARAMETER LIST on purpose:
 *
 *   - NOT a struct. A struct with designated initializers lets a new engine
 *     default to 0 at a site nobody updated -- which IS the defect. Adding
 *     a parameter here is a hard compile error at every call site; that
 *     error is the mechanism.
 *   - NOT a pointer list. Presence is not spelled the same way at the two
 *     doors: OUT OF PLACE, MONO has no plan object -- it is admitted by
 *     ROUTE and its function pointers are resolved ~30 lines BELOW the
 *     guard -- so a pointer-list helper drops every out-of-place MONO cell,
 *     and the fall-through then REFUSES the create (c2c_oop_create.h).
 *     Each door passes its own term.
 *   - ORDER-FREE: every term is a boolean folded into one OR, so a
 *     mis-ordered call cannot change the answer.
 *   - What is NOT engine presence stays AT the call site: the SPLIT axis's
 *     route (spr >= 0) and each door's LAYOUT gate.
 *
 * PRIME is a parameter like the rest: a raced family below the ceiling
 * and the door's unraced route above it; either way the question here is
 * "did something build", not "who races". */
static inline int vfft_policy_k1_engine_present(int mono, int pair, int chain3,
                                                int flat, int ztt, int fs,
                                                int prime)
{
    return (mono || pair || chain3 || flat || ztt || fs || prime) ? 1 : 0;
}

#include "common/policy/policy_cache.h" /* L8 cache laws (layout-neutral) */

/* L8 OVER A LANE COUNT (2026-11-16): the L2 ladder's law (vfft_policy_fits_l2) for a working set of rows x
 * lanes complexes whose lane count is a size_t -- a lane-major batch's lanes (K, N2 K, N2 N3 K and the real
 * batches' H K) and the strips cut from them. The bytes are formed in size_t, never in the long the law
 * takes (32 bits on Windows, where (long)rows * lanes * 16 wraps from 2 GiB on), and a working set past
 * what a long holds fits no L2 the CPU reports. Below 2^31 bytes this is the law's own answer. */
static inline int vfft_policy_fits_l2_lanes(size_t rows, size_t lanes)
{
    const size_t cx = (size_t)VFFT_CX_BYTES;
    if (rows && lanes > (size_t)LONG_MAX / cx / rows)
        return 0;
    return vfft_policy_fits_l2((long)(rows * lanes * cx));
}

/* THE THREADED STRIPS IN PLACE: THE SUB-STRIPS LAST TO FIRST (2026-12-04; il2d_tier.h, _il2d_c2c_mt and its
 * trampoline's mode 13). The strips give worker t the lanes [lanes t / T, lanes (t + 1) / T) of every row -- its
 * block -- in sub-strips of sw lanes, each read whole from the plane and then written.
 * THE CAUSE: a worker's reads run the hardware prefetch ahead of them along the row, past the end of its block
 * into its neighbour's first lanes. Run first to last in place, every worker has written those lanes before its
 * neighbour reads beside them, so the prefetch takes shared copies of written lines, and the rows that follow pay
 * for every line two cores hold. Out of place the reads are on a plane no worker writes. Run last to first, a
 * worker reads beside its neighbour before the neighbour writes there.
 * Measured (14900KF, AVX2, the estimate's plans, the two phases timed apart in one process). The rows, over the
 * rows after the out-of-place strips, 8 threads: in place first to last 1.35 (150x588), 1.29 (588x588), 1.17
 * (270x150); last to first 1.06, 1.03, 1.04. The sharing alone reproduces it: out of place, then every strip
 * worker reads the lines past its block in every row -- 2 lines 1.02-1.04, 4 lines 1.18, 8 lines 1.35-1.41, 16
 * lines 1.7-1.9 (the walk's own excess is that of about 8).
 * THE RULE: 1 = last to first where the blocks are a strip and a REMAINDER of at most seven eighths of it:
 * sw T < lanes <= 15 sw T / 8. Decided on the plane, for every worker alike: where the blocks differ by a lane (15
 * and 16 lanes at sw = 8), neighbours in different orders ran 1.08-1.16 of first to last (32 x 125 .. 127, 8
 * threads).
 * Last to first over first to last, the whole walk, by the remainder's share of the strip (N1 150, 270 and 588,
 * sw 8 .. 128): 8 threads, 105 planes, 0.94 below an eighth, 0.87-0.89 from there to three quarters, 0.95 to
 * seven eighths (one plane slower by 3 %: 150x72, 1.035); 4 threads, 82 planes, 0.96, 0.91-0.93 and 0.97 (none
 * slower by 3 %). Above seven eighths the two orders are level (0.97 at 8 threads, 1.01 at 4), as two full strips
 * are (0.996, 29 planes): the rows have less to gain there and the strips give up more, so first to last stands.
 * With three sub-strips or more it stands too, measured: no other order of them is as fast -- in place the
 * first-to-last strips run faster than out of place, and an order that leaves it gives up more there than the
 * rows gain: 70x588 at 4 threads (ten sub-strips), strips + rows, first to last 12.6 + 15.5 us, the first
 * sub-strip moved to the end 14.8 + 16.4, last to first 17.9 + 14.3 (out of place 16.1 + 12.6). */
static inline int vfft_policy_il2d_strips_last_first(size_t lanes, int T, int sw)
{
    return sw > 0 && T > 1 && lanes > (size_t)sw * (size_t)T && 8 * lanes <= 15 * (size_t)sw * (size_t)T;
}

/* ── L10. the IL REMAINDER (tail) law at 4 complex per vector ──────────
 * An IL codelet's column loop runs whole vectors; the 1..3 columns left over
 * when count % 4 != 0 at AVX-512 (per = 4 complex per zmm) run the TAIL.
 * The tail is COMPILED INTO each codelet by the generator, so this law is
 * enforced at emission, not at run time: gen/c2c_il.ml (tail_policy,
 * "ladder_m3") is its one implementation and must follow this table.
 * Chosen by measurement on Emerald Rapids (every arm bit-identical; the
 * study: docs/design/avx512_tail_handling.md):
 *
 *   leftover  arm                      why
 *   1         one xmm pass (128-bit)   masked zmm pays the full vector for one
 *                                      column: 1.3-1.9x slower, 1.8x at K=1
 *   2         one ymm pass (256-bit)   beats masked zmm and two xmm passes
 *   3         one k-masked zmm pass    the ymm+xmm ladder loses 25% at large
 *                                      radices (43/23); masked ties it at 32
 *
 * Corner-turned kinds (n1t, t2t, t2tg, the *r / *tan row twins) take the
 * per-column xmm arm at every leftover: their store addresses one column per
 * vector, so a two-column ymm rung cannot store through it.
 * Column-stride kinds (n1ccs, t2cs, t2csg, t2csgn and their backward and
 * transposed twins) take the ymm + xmm ladder at 3: their columns sit Gs
 * apart, not side by side, so one contiguous masked zmm access cannot reach
 * them (the ymm and xmm rungs gather each column through loadu2/storeu2).
 * The real mono (rn1, rn1b48, rn1b444) takes the per-column xmm arm at every
 * leftover, as at AVX2 -- the monolithic DAG, and at 32 and 64 its blocked
 * passes -- so its tail, the code the library's one-row call runs, is the
 * AVX2 kernel's bit for bit.
 * At AVX2 (per = 2) the leftover is at most one column: one xmm pass. The
 * odd blocked kernels from radix 11 run it as their blocked passes, the rest
 * as the monolithic DAG ("blk_narrow" / "narrow" in tail_policy). No 256-bit
 * arm wins a one-column remainder on Raptor Lake: a ymm pass costs what an
 * xmm pass costs and the mask adds 4-14%, so a masked pass pays only where
 * it replaces two narrow passes -- never with one column left. */
typedef enum
{
    VFFT_TAIL_NONE = 0,  /* count % per == 0: no tail */
    VFFT_TAIL_XMM,       /* one 128-bit pass per leftover column */
    VFFT_TAIL_YMM,       /* one 256-bit pass: 2 columns */
    VFFT_TAIL_ZMM_MASKED /* one k-masked 512-bit pass */
} vfft_tail_arm_t;

/* The arm that serves the FIRST leftover pass of a codelet with `per`
 * complex per vector and `rem` = count % per leftover columns (after it the
 * next arm is the law applied to what remains: 3 -> masked, done; 2 -> ymm,
 * done; 1 -> xmm). `turned` = a corner-turned kind, `colstride` = a
 * column-stride kind (3 -> ymm, then 1 -> xmm). */
static inline vfft_tail_arm_t vfft_policy_il_tail_arm(int per, int rem, int turned, int colstride)
{
    if (rem <= 0)
        return VFFT_TAIL_NONE;
    if (per <= 2 || turned || rem == 1)
        return VFFT_TAIL_XMM;
    return (rem == 2 || colstride) ? VFFT_TAIL_YMM : VFFT_TAIL_ZMM_MASKED;
}

#endif /* VFFT_PLANNING_POLICY_H */
