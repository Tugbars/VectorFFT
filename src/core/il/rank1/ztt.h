/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file ztt.h
 * @brief ZTURN-T: the engine of the 1D interleaved complex transform from 16 to 262144 points
 *        (1048576 in the float library).
 *
 * The idea. A transform is a chain of stages, N = R[0] x ... x R[nf-1]. ZTURN-T keeps the
 * data of every partial transform in one contiguous run, so that each stage only combines
 * runs that lie side by side. Every stage after the first then walks memory at unit stride,
 * and no pass reorders data: the first stage puts each input where the later stages need
 * it, and the last stage writes natural order.
 * @verbatim
 *   first stage    t0tp   reads the caller's interleaved input, legs N / R0 apart, and
 *                         writes the plane: for each column one run of R0 values, at the
 *                         position rb[c], in blocks of 64 bytes, four real parts and then
 *                         four imaginary parts. No twiddles.
 *   middle stages  tmg    each combines R adjacent runs of length L into one run of length
 *                         R x L, in place, with a twiddle that varies along the run. One
 *                         twiddle stream for a stage serves all of its groups.
 *   last stage     tlf    the same combination, with stores in the interleaved format: the
 *                         output is in natural order.
 *   backward              the same stages with conjugated twiddles; not normalized.
 * @endverbatim
 * The chain. The first and the last radix are 4 or 8. A middle radix is 4, 8, or one of the
 * odd radices 3, 5, 7, 9 and 15, which serve the lengths that are an odd number times a
 * power of two. Wider vectors add conditions of their own (_ztt_create).
 *
 * One call for a transform. At a power of two, the plan holds for each direction one
 * generated function that is the whole transform: the bodies of the stage kernels inlined,
 * the loop counts as constants, and the twiddle pointer in a register, with no call inside.
 * A length with an odd factor has no such function and runs stage by stage, one kernel call
 * for each stage and block.
 *
 * Out of place and in place. Out of place, the whole transform runs in the destination. In
 * place, it runs in a work plane of the plan, and the last stage writes the caller's buffer.
 * By then that buffer has left the cache, and a store into it would wait for its line to be
 * fetched; so the in-place last stage (tlfi) prefetches the lines that it will write. The
 * arithmetic is the same: both placements give the same bits.
 *
 * Tiles. The middle stages whose runs are no longer than a tile run tile by tile: a span of
 * `tile` complex elements of the plane holds whole groups of each such stage, so it stays in
 * the L1 data cache through all of them. The later stages sweep the whole plane. The first
 * stage is not tiled: it would read every line of the input once for each tile. A tile
 * changes only the sequence of the groups, so every width gives the same bits. The width is
 * measured, never set by rule; vfft_ztt_tile_legal says which widths are legal.
 *
 * Twiddles without trigonometry. Up to a run length of 16384, every twiddle stream is
 * expanded from one stored quarter wave (ztt_qw16384.h) by a shift of the index, a
 * reflection and a change of sign. Above it, a twiddle is the product of a table value and
 * one of a few fine values, which a create computes: the only trigonometry of a create.
 *
 * A chain that is not legal, a length out of range, or a power of two without its generated
 * function gets no plan, and the reason is said. There is no default chain: the planner is
 * the only source of one.
 */
#ifndef VFFT_ZTT_H
#define VFFT_ZTT_H
#include "vfft_prec.h" // vfft_real: double, or float in the float library

#include "tw_exact.h" // cos and sin of 2 pi p / n, rounded once, for the twiddle tables
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h> // for the fine twiddles above 16384
#include "common/math/pi.h"

/* The generated functions that a plan of a power of two holds are whole transforms, one for
 * each length, chain, direction and buffer mode, with the stage kernels inlined and the loop
 * counts as constants. Each serves that one plan and cannot be combined with another. The
 * stage kernels themselves (t0tp, tmg, tlf, tlfi, and those of the plain schedule: t0d, tmgd,
 * tld, tldb) are what every other use is built from. */
#include "il_isa.h"
#include VFFT_ZTT_REGISTRY_H // the chains of each power of two, and their generated functions
#if defined(VFFT_FLOAT) && defined(VFFT_BUILD_ISA_AVX512)
#define VFFT_ZTT_NCELLS VFFT_ZTT_NCELLS_AVX512_F32
#define vfft_ztt_cells  vfft_ztt_cells_avx512_f32
#elif defined(VFFT_FLOAT)
#define VFFT_ZTT_NCELLS VFFT_ZTT_NCELLS_AVX2_F32
#define vfft_ztt_cells  vfft_ztt_cells_avx2_f32
#elif defined(VFFT_BUILD_ISA_AVX512)
#define VFFT_ZTT_NCELLS VFFT_ZTT_NCELLS_AVX512
#define vfft_ztt_cells  vfft_ztt_cells_avx512
#else
#define VFFT_ZTT_NCELLS VFFT_ZTT_NCELLS_AVX2
#define vfft_ztt_cells  vfft_ztt_cells_avx2
#endif
#include "ztt_qw16384.h" // the stored quarter wave
/*! The signature of a stage kernel: that of every interleaved kernel (il/rank1/il2p.h), with
 *  the loop over groups inside the kernel. A plan without a generated function, which is
 *  every plan of an odd number times a power of two, runs its stages through these, one call
 *  for each stage and block. The lookups below come from the generated lists of radices, so a
 *  chain with a radix that has no kernel is refused at create and never at run time. The odd
 *  radices exist for the middle stages only: the first and the last stage are 4 or 8. */
typedef void (*vfft_ztt_kfn)(const vfft_real *, const vfft_real *, vfft_real *, vfft_real *,
                             const vfft_real *, const vfft_real *,
                             size_t, size_t, size_t, size_t, size_t);
//! Defines the lookup of one kind of stage kernel: NAME(R, bwd) returns the kernel, or 0.
#define _ZTT_KFN2(NAME, KIND, MF, MB) static inline vfft_ztt_kfn NAME(int R, int bwd) {     if (bwd) { switch (R) { MB(_ZTT_KB_##KIND) default: return 0; } }     switch (R) { MF(_ZTT_KF_##KIND) default: return 0; } }
#define _ZTT_KF_t0tp(R) case R: return VFFT_IL_SYM(radix##R##_z_t0tp_fwd);
#define _ZTT_KB_t0tp(R) case R: return VFFT_IL_SYM(radix##R##_z_t0tp_bwd);
#define _ZTT_KF_tmg(R)  case R: return VFFT_IL_SYM(radix##R##_z_tmg_fwd);
#define _ZTT_KB_tmg(R)  case R: return VFFT_IL_SYM(radix##R##_z_tmg_bwd);
#define _ZTT_KF_tlf(R)  case R: return VFFT_IL_SYM(radix##R##_z_tlf_fwd);
#define _ZTT_KB_tlf(R)  case R: return VFFT_IL_SYM(radix##R##_z_tlf_bwd);
#define _ZTT_KF_tlfi(R) case R: return VFFT_IL_SYM(radix##R##_z_tlfi_fwd);
#define _ZTT_KB_tlfi(R) case R: return VFFT_IL_SYM(radix##R##_z_tlfi_bwd);
#define _ZTT_KF_tld(R)  case R: return VFFT_IL_SYM(radix##R##_z_tld_fwd);
#define _ZTT_KB_tld(R)  case R: return VFFT_IL_SYM(radix##R##_z_tld_bwd);
#define _ZTT_KF_t0d(R)  case R: return VFFT_IL_SYM(radix##R##_z_t0d_fwd);
#define _ZTT_KB_t0d(R)
#define _ZTT_KF_tmgd(R) case R: return VFFT_IL_SYM(radix##R##_z_tmgd_fwd);
#define _ZTT_KB_tmgd(R)
#define _ZTT_NONE(X)
_ZTT_KFN2(_ztt_kfn_t0tp, t0tp, VFFT_IL_T0TP_FWD_RADICES, VFFT_IL_T0TP_BWD_RADICES)
_ZTT_KFN2(_ztt_kfn_tmg,  tmg,  VFFT_IL_TMG_FWD_RADICES,  VFFT_IL_TMG_BWD_RADICES)
_ZTT_KFN2(_ztt_kfn_tlf,  tlf,  VFFT_IL_TLF_FWD_RADICES,  VFFT_IL_TLF_BWD_RADICES)
_ZTT_KFN2(_ztt_kfn_tlfi, tlfi, VFFT_IL_TLFI_FWD_RADICES, VFFT_IL_TLFI_BWD_RADICES)
_ZTT_KFN2(_ztt_kfn_tld,  tld,  VFFT_IL_TLD_FWD_RADICES,  VFFT_IL_TLD_BWD_RADICES)
_ZTT_KFN2(_ztt_kfn_t0d,  t0d,  VFFT_IL_T0D_FWD_RADICES,  _ZTT_NONE)
_ZTT_KFN2(_ztt_kfn_tmgd, tmgd, VFFT_IL_TMGD_FWD_RADICES, _ZTT_NONE)

#define VFFT_ZTT_MAX_NF 7 //!< the most stages of a chain
#ifdef VFFT_FLOAT
#define VFFT_ZTT_MAX_N 1048576 //!< the float library: 2^20, where the table of fine twiddles is full
#define VFFT_ZTT_MAX_N_STR "1048576"
#else
#define VFFT_ZTT_MAX_N 262144 //!< the largest length; above 16384 the twiddles are products of two tables
#define VFFT_ZTT_MAX_N_STR "262144"
#endif
//! The stored quarter wave: a sine wave of M points, of which the first quarter is stored.
#define VFFT_ZTT_QW_M 16384
#define VFFT_ZTT_QW_LGM 14 //!< log2 M
#define VFFT_ZTT_QW_Q 4096 //!< M / 4
#define VFFT_ZTT_QW_LGQ 12

#include "common/support/zalloc.h" // aligned allocation

//! The plan of ZTURN-T.
typedef struct
{
    int N, nf;
    int chain[VFFT_ZTT_MAX_NF];
    long ncol;                   //!< N / chain[0]: the columns of the first stage, and the entries of rb
    long L[VFFT_ZTT_MAX_NF];     //!< the run length before stage s, for s from 1
    long Gs[VFFT_ZTT_MAX_NF];    //!< the number of groups of stage s
    /*! The twiddle streams of all stages, one after another: forward, and backward with the sines
     *  negated. */
    vfft_real *tw, *twb;
    size_t twdoubles;
    size_t *rb;                  //!< where the run of each column starts: ncol entries
    /*! The work plane of an in-place run: N complex elements and 4 KB of slack. Each in-place call
     *  starts in it 2 KB, modulo 4 KB, away from the caller's buffer (_ztt_plane_for). */
    vfft_real *plane;
    const vfft_ztt_cell_t *cell; //!< the entry of the generated table: its four functions
    vfft_ztt_fn fwd, bwd;        //!< the functions for the placement of the plan (vfft_ztt_bind)
    int inplace;
    size_t tile;                 //!< the tile width in complex elements; 0 for no tiles (vfft_ztt_set_tile)
    /*! The plain schedule, which writes scrambled order. With scr = 1 the plan runs the
     *  functions of scrambled order of its entry, which take no plane and no table of run
     *  starts, and run in place as they run out of place. tw and twb then hold the tables in
     *  the layout of the plain schedule; rb and plane stay NULL; len[] holds the block
     *  lengths; and perm[k] is the output position of frequency k, built once for tests and
     *  never read by an execute. A plan has one order for its whole life. */
    int scr;
    //! Plain schedule: len[s] is the product of the radices from stage s on; len[nf] = 1.
    long len[VFFT_ZTT_MAX_NF + 1];
    size_t *perm;                //!< plain schedule: N entries, from frequency to position
    /*! Running stage by stage. staged = 1 when the plan has no generated function (cell is
     *  NULL): the table of stages below runs the same loops with bounds from the plan, one
     *  call for each stage and block. st_fwd[s] and st_bwd[s] are the kernels of stage s, the
     *  backward ones indexed by the forward stage that they undo. tl_fwd_plane and
     *  tl_bwd_plane are the in-place last stage of natural order. twoff[s] is where the
     *  twiddles of stage s start in tw and twb. */
    int staged;
    vfft_ztt_kfn st_fwd[VFFT_ZTT_MAX_NF], st_bwd[VFFT_ZTT_MAX_NF];
    vfft_ztt_kfn tl_fwd_plane, tl_bwd_plane;
    size_t twoff[VFFT_ZTT_MAX_NF];
    /*! The threaded form (il/rank1/ztt_mt.h): mt is the form that was measured (0 serial,
     *  1 blocks, 2 tiles), and mt_t the thread count that it was set up for. On several
     *  threads every plan runs stage by stage; the generated function is the serial form. */
    int mt, mt_t;
} vfft_ztt_plan_t;

//! Finds the entry of the generated table for a length and a chain; NULL when there is none.
static inline const vfft_ztt_cell_t *vfft_ztt_lookup(int N, const int *chain, int nf)
{
    int i, s;
    for (i = 0; i < VFFT_ZTT_NCELLS; i++)
    {
        const vfft_ztt_cell_t *c = &vfft_ztt_cells[i];
        if (c->n != N || c->nf != nf) continue;
        for (s = 0; s < nf; s++)
            if (c->chain[s] != chain[s]) break;
        if (s == nf) return c;
    }
    return NULL;
}

//! Destroys a plan of ZTURN-T.
static inline void vfft_ztt_destroy(vfft_ztt_plan_t *p)
{
    if (!p) return;
    vfft_aligned_free(p->tw);
    vfft_aligned_free(p->twb);
    vfft_aligned_free(p->rb);
    vfft_aligned_free(p->plane);
    vfft_aligned_free(p->perm);
    free(p);
}

/*! Reverses the digits of n in the mixed radix system R[0..nR-1]: n = d0 + R0 (d1 + ...), with
 *  d0 the fastest digit. Digit d_s gets the weight of the product of the radices after it. */
static inline long _ztt_digitrev(long n, const int *R, int nR)
{
    long out = 0;
    int s, u;
    for (s = 0; s < nR; s++)
    {
        const int d = (int)(n % R[s]);
        long wt = 1;
        n /= R[s];
        for (u = s + 1; u < nR; u++) wt *= R[u];
        out += (long)d * wt;
    }
    return out;
}

/*! sin(2 pi u / M) from the stored quarter wave, for u in [0, M). The second quadrant mirrors
 *  the first, and the two upper quadrants are negated by a flip of the sign bit, so that the
 *  negative zero that a twiddle record needs at angle 0 comes out bit for bit. */
static inline double _ztt_qsin(long u)
{
    const long q = u >> VFFT_ZTT_QW_LGQ;
    const long rem = u & (VFFT_ZTT_QW_Q - 1);
    const double v = (q & 1) ? VFFT_ZTT_QW16384_SIN[VFFT_ZTT_QW_Q - rem]
                             : VFFT_ZTT_QW16384_SIN[rem];
    return (q & 2) ? -v : v;
}

//! The smallest k with 2^k >= v.
static inline int _ztt_log2(long v)
{
    int k = 0;
    while ((1L << k) < v) k++;
    return k;
}

/*!
 * @brief Fills the twiddle stream of one stage.
 *
 * For each group of four columns k and each leg r from 1 to R - 1 there is one record of 8
 * values: the cosines and then the sines of w^(r b), where w is the RL-th root of unity and
 * b = k + lane. The forward stream holds minus the sine, so that the factor is e^(-i t); the
 * backward stream holds the sine.
 *
 * @param tw   receives the stream
 * @param L    the run length before the stage
 * @param R    the radix of the stage
 * @param RL   R x L
 * @param bwd  1 for the backward stream
 * @return the number of values written: 2 (R - 1) L
 */
static inline size_t _ztt_fill_stage(vfft_real *tw, long L, int R, long RL, int bwd)
{
#if VFFT_ZTT_VW >= 8
    return vfft_vtw512_ztt_stage(tw, L, R, RL, bwd); //! the records of 8 columns
#endif
    /* A modulus with an odd factor (an odd middle stage, and every stage after it): the
     * quarter wave does not apply, and each angle 2 pi pw / RL, reduced to [-pi, pi], is
     * computed. At angle 0 the forward sine is negative zero, as a record needs. */
    if (RL & (RL - 1))
    {
        long k;
        int r, lane;
        for (k = 0; k < L; k += 4)
            for (r = 1; r < R; r++)
            {
                vfft_real *rec = tw + ((size_t)(k / 4) * (size_t)(R - 1) + (size_t)(r - 1)) * 8;
                for (lane = 0; lane < 4; lane++)
                {
                    const long b = k + lane;
                    long pw = ((long)r * b) % RL;
                    double c, sn; //! the angle is 2 pi pw / RL
                    if (2 * pw > RL) pw -= RL;
                    vfft_cs2pi_exact((long long)pw, (long long)RL, &c, &sn);
                    rec[lane] = c;
                    rec[4 + lane] = bwd ? sn : -sn;
                }
            }
        return (size_t)2 * (size_t)(R - 1) * (size_t)L;
    }
    const int lg = _ztt_log2(RL);
    /* `up` is the number of bits of pw above the table (0 within it). The table of fine
     * twiddles has 2^up entries, cos and sin of 2 pi b / RL, at most 16 (64 in the float
     * library): the only trigonometry that a create computes. */
    const int up = lg > VFFT_ZTT_QW_LGM ? lg - VFFT_ZTT_QW_LGM : 0;
    const int sh = up ? 0 : VFFT_ZTT_QW_LGM - lg; //! the shift that brings pw to the index of the table
    double fc[64], fs[64];
    long k, bf;
    int r, lane;
    if (up)
        for (bf = 0; bf < (1L << up); bf++)
        {
            vfft_cs2pi_exact((long long)bf, (long long)RL, &fc[bf], &fs[bf]);
        }
    for (k = 0; k < L; k += 4)
        for (r = 1; r < R; r++)
        {
            vfft_real *rec = tw + ((size_t)(k / 4) * (size_t)(R - 1) + (size_t)(r - 1)) * 8;
            for (lane = 0; lane < 4; lane++)
            {
                const long b = k + lane;
                const long pw = ((long)r * b) % RL;
                double c, s;
                if (!up)
                {
                    const long idx = pw << sh;
                    s = _ztt_qsin(idx);
                    c = _ztt_qsin((idx + VFFT_ZTT_QW_Q) & (VFFT_ZTT_QW_M - 1));
                }
                else
                {
                    //! pw = a 2^up + bb: the twiddle is table(a) times fine(bb).
                    const long a = pw >> up, bb = pw & ((1L << up) - 1);
                    const double sa = _ztt_qsin(a);
                    const double ca = _ztt_qsin((a + VFFT_ZTT_QW_Q) & (VFFT_ZTT_QW_M - 1));
                    c = ca * fc[bb] - sa * fs[bb];
                    s = sa * fc[bb] + ca * fs[bb];
                }
                rec[lane] = c;
                rec[4 + lane] = bwd ? s : -s;
            }
        }
    return (size_t)2 * (size_t)(R - 1) * (size_t)L;
}

/*! Tells whether R is a legal radix of a chain. The first and the last radix are 4 or 8: the
 *  first stage and the last stage exist for those. A middle radix (mid = 1) may also be 3, 5,
 *  7, 9 or 15. */
static inline int _ztt_radix_ok(int R, int mid)
{
    if (R == 4 || R == 8) return 1;
    return mid && (R == 3 || R == 5 || R == 7 || R == 9 || R == 15);
}
//! Tells whether R is a legal first radix: 4 or 8, and 16 where a vector has 16 lanes.
static inline int _ztt_ingest_ok(int R)
{
#if VFFT_ZTT_VW >= 16
    if (R == 16) return 1;
#endif
    return _ztt_radix_ok(R, 0);
}
/*! 1 where the natural first stage takes any number of columns and the natural last stage may
 *  be radix 2: the double library at 8 lanes. There the first-stage kernel of radix 8 serves
 *  the 1 to 7 columns that do not fill a vector with a masked pass, so N / R0 need not be a
 *  multiple of the lanes; and a last stage of radix 2 closes the chains 8 x odd x 2 of the
 *  lengths 16 x odd. The plain schedule and every other build keep their conditions. */
#if VFFT_ZTT_VW == 8 && !defined(VFFT_FLOAT)
#define VFFT_ZTT_NAT_ANY_COLS 1
#else
#define VFFT_ZTT_NAT_ANY_COLS 0
#endif
//! Tells whether 2 is a legal last radix here.
static inline int _ztt_nat_term2_ok(int R, int scr)
{
    return VFFT_ZTT_NAT_ANY_COLS && !scr && R == 2;
}

/*!
 * @brief Creates a plan of ZTURN-T for a chain.
 *
 * The create decides what is legal: a chain or a length that it refuses returns NULL, with
 * the reason on stderr under VFFT_NAT_LOG. The plan is set up for out-of-place runs;
 * vfft_ztt_bind(p, 1) sets it up for in-place runs. A power of two takes its generated
 * function. A length with an odd factor runs stage by stage: its stage kernels are looked up
 * here, and a radix without a kernel refuses the plan.
 *
 * @param N             the length
 * @param chain         the radices, the first stage first
 * @param nf            the number of stages
 * @param scr           1 for the plain schedule, which writes scrambled order
 * @param force_staged  1 builds the stage-by-stage form at a power of two as well: for a
 *                      test that compares it with the generated function
 * @return the plan, or NULL
 */
static inline vfft_ztt_plan_t *_ztt_create(int N, const int *chain, int nf, int scr, int force_staged)
{
    vfft_ztt_plan_t *p;
    const vfft_ztt_cell_t *cell;
    long prod = 1, j;
    int s, staged = 0;
    size_t off;
    const char *why = NULL;
    if (nf < 2 || nf > VFFT_ZTT_MAX_NF) why = "nf outside 2..7";
    else if (N < 16 || N > VFFT_ZTT_MAX_N) why = "N outside 16.." VFFT_ZTT_MAX_N_STR;
    for (s = 0; !why && s < nf; s++)
    {
        if (!(s == 0 ? _ztt_ingest_ok(chain[s]) : _ztt_radix_ok(chain[s], s < nf - 1)) &&
            !(s == nf - 1 && s > 0 && _ztt_nat_term2_ok(chain[s], scr)))
            why = "radix not in {4, 8} at an end (16 for a 16-lane ingest, 2 for an 8-lane FP64 natural terminator), "
                  "or not in {4, 8, 3, 5, 7, 9, 15} in a mid";
        prod *= chain[s];
    }
    if (!why && prod != (long)N) why = "chain product != N";
    if (!why && (N / chain[0]) % 4 && !(VFFT_ZTT_NAT_ANY_COLS && !scr)) why = "(N / R0) % 4 != 0";
#if VFFT_ZTT_VW >= 8
    /* The conditions of wider vectors (8 or 16 columns in a vector). The natural first stage
     * writes its runs as whole blocks of that many columns; the last stage of the plain
     * schedule runs whole iterations of that many columns. They hold for both ways of
     * running a plan. At 4 lanes every legal chain meets them. The condition on N / R0 binds
     * the plain schedule and the natural first stage of the float library; the double
     * library at 8 lanes serves the remaining columns (VFFT_ZTT_NAT_ANY_COLS). */
    if (!why && (N / chain[0]) % VFFT_ZTT_VW && !(VFFT_ZTT_NAT_ANY_COLS && !scr))
        why = "(N / R0) is not a multiple of the lane count";
    if (!why && !scr && chain[0] % VFFT_ZTT_VW)
        why = "natural: R0 is not a multiple of the lane count (the ingest's runs are not whole blocks)";
    if (!why && scr && (chain[nf - 1] % VFFT_ZTT_VW || (N / chain[nf - 1]) % VFFT_ZTT_VW))
        why = "scrambled: R_last or (N / R_last) is not a multiple of the lane count";
#endif
    cell = why ? NULL : vfft_ztt_lookup(N, chain, nf);
#if VFFT_ZTT_VW >= 8
    /* An entry of a wide-vector build may hold the functions of one order only. An entry
     * without the functions that this request needs counts as no entry. */
    if (cell && !(scr ? (cell->fwd_scr && cell->bwd_scr)
                      : (cell->fwd_dest && cell->fwd_plane && cell->bwd_dest && cell->bwd_plane)))
        cell = NULL;
#endif
    if (!why) staged = force_staged || !cell;
    if (!why && staged && !force_staged && (N & (N - 1)) == 0)
        why = "no fused driver for this pow2 cell (ztt_registry_" VFFT_IL_ISA_NAME ".h)";
    if (why)
    {
        if (getenv("VFFT_NAT_LOG"))
            fprintf(stderr, "[ztt] N=%d: refused: %s\n", N, why);
        return NULL;
    }
    p = (vfft_ztt_plan_t *)vfft_plain_calloc(1, sizeof *p);
    if (!p) return NULL;
    p->N = N;
    p->nf = nf;
    for (s = 0; s < nf; s++) p->chain[s] = chain[s];
    p->cell = cell;
    p->ncol = N / chain[0];
    p->scr = scr ? 1 : 0;
    p->staged = staged;
    /* The table of stage kernels: every kernel is looked up now, none at run time. Every plan
     * gets it, those with a generated function too: the threaded form (il/rank1/ztt_mt.h) runs
     * any plan stage by stage. */
    {
        int ok = 1;
        for (s = 0; s < nf; s++)
        {
            const int R = chain[s];
            if (p->scr)
            {
                if (s == 0)           { p->st_fwd[s] = _ztt_kfn_t0d(R, 0);  p->st_bwd[s] = _ztt_kfn_tlf(R, 1); }
                else if (s == nf - 1) { p->st_fwd[s] = _ztt_kfn_tld(R, 0);  p->st_bwd[s] = _ztt_kfn_tld(R, 1); }
                else                  { p->st_fwd[s] = _ztt_kfn_tmgd(R, 0); p->st_bwd[s] = _ztt_kfn_tmg(R, 1); }
            }
            else
            {
                if (s == 0)           { p->st_fwd[s] = _ztt_kfn_t0tp(R, 0); p->st_bwd[s] = _ztt_kfn_t0tp(R, 1); }
                else if (s == nf - 1) { p->st_fwd[s] = _ztt_kfn_tlf(R, 0);  p->st_bwd[s] = _ztt_kfn_tlf(R, 1);
                                        p->tl_fwd_plane = _ztt_kfn_tlfi(R, 0); p->tl_bwd_plane = _ztt_kfn_tlfi(R, 1);
                                        ok = ok && p->tl_fwd_plane && p->tl_bwd_plane; }
                else                  { p->st_fwd[s] = _ztt_kfn_tmg(R, 0);  p->st_bwd[s] = _ztt_kfn_tmg(R, 1); }
            }
            ok = ok && p->st_fwd[s] && p->st_bwd[s];
        }
#ifdef VFFT_FLOAT
        /* The float library: a plan with a generated function runs without its stage kernels.
         * Only the threaded form and the stage-by-stage run need them, so where one is
         * missing the table is cleared, and the threaded form then declines. */
        if (!ok && !staged)
        {
            for (s = 0; s < nf; s++) p->st_fwd[s] = p->st_bwd[s] = 0;
            p->tl_fwd_plane = p->tl_bwd_plane = 0;
            ok = 1;
        }
#endif
        if (!ok)
        {
            if (getenv("VFFT_NAT_LOG"))
                fprintf(stderr, "[ztt] N=%d: refused: no stage kernel for a radix in this chain\n", N);
            free(p);
            return NULL;
        }
    }
    if (p->scr)
    {
        /* The plain schedule. Its block lengths are len[0] = N and len[s+1] = len[s] / R[s].
         * Stage s, before the last, has len[s+1] columns and twiddles of the len[s]-th root,
         * so its stream is filled like a natural one with those two numbers. The last stage
         * takes no twiddles. There is no table of run starts and no plane. */
        p->len[nf] = 1;
        for (s = nf - 1; s >= 0; s--) p->len[s] = p->len[s + 1] * chain[s];
        p->twdoubles = 0;
        for (s = 0; s < nf - 1; s++)
            p->twdoubles += (size_t)2 * (size_t)(chain[s] - 1) * (size_t)p->len[s + 1];
        p->tw = (vfft_real *)vfft_aligned_alloc(p->twdoubles * sizeof(vfft_real));
        p->twb = (vfft_real *)vfft_aligned_alloc(p->twdoubles * sizeof(vfft_real));
        p->perm = (size_t *)vfft_aligned_alloc((size_t)N * sizeof(size_t));
        if (!p->tw || !p->twb || !p->perm) { vfft_ztt_destroy(p); return NULL; }
        for (s = 0, off = 0; s < nf - 1; s++)
        {
            const size_t n = _ztt_fill_stage(p->tw + off, p->len[s + 1], chain[s], p->len[s], 0);
            (void)_ztt_fill_stage(p->twb + off, p->len[s + 1], chain[s], p->len[s], 1);
            p->twoff[s] = off;
            off += n;
        }
        p->twoff[nf - 1] = off; //! the last stage has no stream
        /* The order of the output: frequency k stands where an in-place transform leaves it,
         * its digits reversed over the chain, and then, inside each span of four columns of
         * the last stage, in the lane order in which the last kernel unpacks them:
         *     R (col & ~3) + 4 p + [0, 2, 1, 3][col & 3],   col = ic / R,  p = ic % R. */
#if VFFT_ZTT_VW >= 8
        /* At 8 lanes the span is 8 columns, and the unpacking leaves the even columns first
         * and then the odd ones: column c stands at (c >> 1) + (c & 1) x 4. */
        {
            const long R = chain[nf - 1], VW = VFFT_ZTT_VW;
            for (j = 0; j < (long)N; j++)
            {
                const long ic = _ztt_digitrev(j, chain, nf);
                const long col = ic / R, pp = ic % R, c = col & (VW - 1);
#ifdef VFFT_FLOAT
                /* The float library at 8 lanes unpacks in another order: column c stands at
                 * lane (c & 1) + 2 (c >> 2) + 4 ((c >> 1) & 1). */
                p->perm[j] = (size_t)(R * (col & ~(VW - 1)) + VW * pp + ((c & 1) + 2 * (c >> 2) + 4 * ((c >> 1) & 1)));
#else
                p->perm[j] = (size_t)(R * (col & ~(VW - 1)) + VW * pp + ((c >> 1) + (c & 1) * (VW / 2)));
#endif
            }
        }
#else
        {
            static const size_t sig[4] = { 0, 2, 1, 3 };
            const long R = chain[nf - 1];
            for (j = 0; j < (long)N; j++)
            {
                const long ic = _ztt_digitrev(j, chain, nf);
                const long col = ic / R, pp = ic % R;
                p->perm[j] = (size_t)(R * (col & ~3L) + 4 * pp) + sig[col & 3];
            }
        }
#endif
        p->inplace = 0;
        p->tile = 0;
        p->fwd = NULL; //! the functions of the plain schedule are reached through cell
        p->bwd = NULL;
        return p;
    }
    //! The geometry: L[1] = R0, L[s+1] = L[s] x R[s], and Gs[s] = N / (R[s] x L[s]).
    p->L[1] = chain[0];
    p->twdoubles = 0;
    for (s = 1; s < nf; s++)
    {
        const long RL = p->L[s] * chain[s];
        p->Gs[s] = N / RL;
        p->twdoubles += (size_t)2 * (size_t)(chain[s] - 1) * (size_t)p->L[s];
        if (s + 1 < nf) p->L[s + 1] = RL;
    }
    p->tw = (vfft_real *)vfft_aligned_alloc(p->twdoubles * sizeof(vfft_real));
    p->twb = (vfft_real *)vfft_aligned_alloc(p->twdoubles * sizeof(vfft_real));
    p->rb = (size_t *)vfft_aligned_alloc((size_t)p->ncol * sizeof(size_t));
    p->plane = (vfft_real *)vfft_aligned_alloc((size_t)2 * (size_t)N * sizeof(vfft_real) + 4096u);
    if (!p->tw || !p->twb || !p->rb || !p->plane) { vfft_ztt_destroy(p); return NULL; }
    /* The streams of all stages in one allocation, in stage sequence: the generated function
     * walks its twiddle pointer straight from the end of one stage into the next. */
    for (s = 1, off = 0; s < nf; s++)
    {
        const size_t n = _ztt_fill_stage(p->tw + off, p->L[s], chain[s], p->L[s] * chain[s], 0);
        (void)_ztt_fill_stage(p->twb + off, p->L[s], chain[s], p->L[s] * chain[s], 1);
        p->twoff[s] = off;
        off += n;
    }
    /* Where each run starts: rb[c] is the run j whose digit reversal, over the radices after
     * the first, is column c. A table that is not a bijection refuses the plan. */
    for (j = 0; j < p->ncol; j++) p->rb[j] = (size_t)-1;
    for (j = 0; j < p->ncol; j++)
    {
        const long c = _ztt_digitrev(j, chain + 1, nf - 1);
        if (c < 0 || c >= p->ncol || p->rb[c] != (size_t)-1)
        {
            if (getenv("VFFT_NAT_LOG"))
                fprintf(stderr, "[ztt] N=%d: run-base table is not a bijection (c=%ld)\n", N, c);
            vfft_ztt_destroy(p);
            return NULL;
        }
        p->rb[c] = (size_t)j;
    }
    p->inplace = 0;
    p->tile = 0;
    p->fwd = cell ? cell->fwd_dest : NULL; //! NULL for a plan that runs stage by stage
    p->bwd = cell ? cell->bwd_dest : NULL;
    return p;
}

/*! Creates a plan of ZTURN-T in one order: scr = 0 for natural order, 1 for the plain
 *  schedule. The plan takes its generated function where one exists, and runs stage by stage
 *  where none does. */
static inline vfft_ztt_plan_t *vfft_ztt_create_chain_ord(int N, const int *chain, int nf, int scr)
{
    return _ztt_create(N, chain, nf, scr, 0);
}

//! Creates a plan of ZTURN-T in natural order. A plan has one order for its whole life.
static inline vfft_ztt_plan_t *vfft_ztt_create_chain(int N, const int *chain, int nf)
{
    return _ztt_create(N, chain, nf, 0, 0);
}

//! The output position of frequency k, for tests. In natural order it is k.
static inline size_t vfft_ztt_perm(const vfft_ztt_plan_t *p, long k)
{
    return p->scr ? p->perm[k] : (size_t)k;
}

/*! Sets a plan up for one placement. Out of place, the transform runs in the destination. In
 *  place, it runs in the work plane: the first stage reads all of the input before the last
 *  stage writes the output, so the two may be one buffer. */
static inline void vfft_ztt_bind(vfft_ztt_plan_t *p, int inplace)
{
    p->inplace = inplace ? 1 : 0;
    //! The plain schedule serves both placements; a stage-by-stage run reads inplace itself.
    if (p->scr || p->staged) return;
    p->fwd = inplace ? p->cell->fwd_plane : p->cell->fwd_dest;
    p->bwd = inplace ? p->cell->bwd_plane : p->cell->bwd_dest;
}

/*! Tells whether N is a power of two that ZTURN-T serves: 16 to VFFT_ZTT_MAX_N. Which engines
 *  are measured there is the decision of the policy (il/planning/policy_il.h), which also
 *  raises the lower limit for wider vectors. */
static inline int vfft_ztt_band(int N)
{
    return N >= 16 && N <= VFFT_ZTT_MAX_N && (N & (N - 1)) == 0;
}

/*! The odd middle radices of ZTURN-T, the largest first: the sequence in which the odd part of
 *  a length is cut. The planner and the estimate read this list too. */
static const int VFFT_ZTT_ODD_MIDS[] = { 15, 9, 7, 5, 3 };
#define VFFT_ZTT_ODD_MIDS_N ((int)(sizeof VFFT_ZTT_ODD_MIDS / sizeof VFFT_ZTT_ODD_MIDS[0]))

/*! Tells whether N is an odd number times a power of two that ZTURN-T serves: N = 2^a x m
 *  with a at least 4, m above 1 and a product of the radices 3, 5, 7, 9 and 15 in at most
 *  five middle stages, and N from 2048 to the largest length. The chains of such a length
 *  are listed by the planner (_il_dp_enumerate_ztt_odd, il/planning/dp_planner_il.h). The
 *  policy narrows this for wider vectors (vfft_policy_ztt_odd_band). */
static inline int vfft_ztt_odd_band(int N)
{
    int m = N, a = 0, nm = 0, i;
    if (N < 2048 || N > VFFT_ZTT_MAX_N) return 0;
    while ((m & 1) == 0) { m >>= 1; a++; }
    if (m == 1 || a < 4) return 0;
    for (i = 0; i < VFFT_ZTT_ODD_MIDS_N; i++)
        while (m % VFFT_ZTT_ODD_MIDS[i] == 0) { m /= VFFT_ZTT_ODD_MIDS[i]; nm++; }
    return m == 1 && nm <= VFFT_ZTT_MAX_NF - 2;
}

/*!
 * @brief Tells whether a tile width is legal for a chain.
 *
 * 0, no tiles, is always legal. Any other width must divide N, because the tiles cut up the
 * plane; must be a multiple of R0 x R1, the group of the first middle stage, because a tile
 * holds whole groups of every stage that it serves, and below that no stage is tiled; and
 * must be less than N. A chain without a middle stage has nothing to tile, and refuses every
 * width. The create, the planner's list of widths and the tests share this one rule.
 *
 * @param N      the length
 * @param chain  the radices
 * @param nf     the number of stages
 * @param tile   the width in complex elements
 * @return 1 when the width is legal
 */
static inline int vfft_ztt_tile_legal(int N, const int *chain, int nf, size_t tile)
{
    if (tile == 0) return 1;
    if (nf < 3) return 0;
    if ((size_t)N % tile) return 0;
    if (tile % ((size_t)chain[0] * (size_t)chain[1])) return 0;
    return tile < (size_t)N;
}

/*! The same for either order. In the plain schedule the tiled stages are the last ones, since
 *  its blocks shrink from stage to stage, so the smallest block that tiles anything is that
 *  of the last middle stage, R[nf-2] x R[nf-1]. */
static inline int vfft_ztt_tile_legal_ord(int N, const int *chain, int nf, size_t tile, int scr)
{
    if (!scr) return vfft_ztt_tile_legal(N, chain, nf, tile);
    if (tile == 0) return 1;
    if (nf < 3) return 0;
    if ((size_t)N % tile) return 0;
    if (tile % ((size_t)chain[nf - 2] * (size_t)chain[nf - 1])) return 0;
    /* Every block must hold whole iterations of the last stage, which runs VFFT_ZTT_VW blocks
     * of R[nf-1] in one step and does nothing with a shorter rest. A width that fails this
     * would leave part of every block untouched: a wrong transform. */
    if ((tile / (size_t)chain[nf - 1]) % VFFT_ZTT_VW) return 0;
    return tile < (size_t)N;
}

//! Sets the tile width of a plan. Returns 0, and changes nothing, when the width is not legal.
static inline int vfft_ztt_set_tile(vfft_ztt_plan_t *p, size_t tile)
{
    if (!vfft_ztt_tile_legal_ord(p->N, p->chain, p->nf, tile, p->scr)) return 0;
    p->tile = tile;
    return 1;
}

/*! Gives the start of the work plane for an in-place call, at an offset of 2 KB, modulo 4 KB,
 *  from the caller's buffer. With the plane at the same offset within a 4 KB page as the
 *  output, the stores of the last stage would fall on addresses that match, in their low
 *  twelve bits, the loads from the plane a few columns ahead, and the processor would hold
 *  those loads back. That cost is separate from the one that the prefetch of tlfi removes;
 *  both remedies are needed. The plane has 4 KB of slack for this. The arithmetic is not
 *  affected. */
static inline vfft_real *_ztt_plane_for(const vfft_ztt_plan_t *p, const vfft_real *zout)
{
    const uintptr_t base = (uintptr_t)p->plane;
    const uintptr_t want = ((uintptr_t)zout + 2048u) & 4095u;
    const uintptr_t off = ((want - (base & 4095u)) & 4095u) & ~(uintptr_t)63u;
    return (vfft_real *)(base + off);
}

/*!
 * @brief Runs a plan stage by stage.
 *
 * These are the loops of the generated functions, with their bounds read from the plan. A
 * middle stage runs tile by tile when its group divides the tile width, and sweeps the plane
 * otherwise.
 * @verbatim
 *   natural order     the first stage over the whole input; in each tile the middle stages
 *                     that fit it; the other middle stages as sweeps; the last stage (tlf
 *                     into the destination, or tlfi from the work plane in place)
 *   plain, forward    the first stage; the middle stages that sweep, in stage sequence; in
 *                     each block the middle stages that fit it, then the last stage
 *   plain, backward   in each block the last stage and then the middle stages that fit it,
 *                     from the last to the first; the other middle stages as sweeps, from
 *                     the last to the first; then the first stage, in place
 * @endverbatim
 *
 * @param p     the plan
 * @param zin   the input
 * @param zout  the output; it may be zin
 * @param bwd   1 for the backward transform
 */
static inline void _ztt_staged_run(const vfft_ztt_plan_t *p, const vfft_real *zin, vfft_real *zout, int bwd)
{
    const int nf = p->nf;
    const size_t N = (size_t)p->N, tile = p->tile;
    const vfft_ztt_kfn *st = bwd ? p->st_bwd : p->st_fwd;
    const vfft_real *tw = bwd ? p->twb : p->tw;
    int s;
    size_t t;
    if (p->scr)
    {
        const size_t Rl = (size_t)p->chain[nf - 1];
        if (!bwd)
        {
            st[0](zin, 0, zout, 0, tw, 0, (size_t)p->len[1], 1, 0, 0, (size_t)p->len[1]);
            for (s = 1; s < nf - 1; s++)
                if (!tile || tile % (size_t)p->len[s])
                    st[s](zout, 0, zout, 0, tw + p->twoff[s], 0,
                          (size_t)p->len[s + 1], N / (size_t)p->len[s], 0, 0, (size_t)p->len[s + 1]);
            if (tile)
                for (t = 0; t < N / tile; t++)
                {
                    vfft_real *B = zout + t * tile * 2;
                    for (s = 1; s < nf - 1; s++)
                        if (tile % (size_t)p->len[s] == 0)
                            st[s](B, 0, B, 0, tw + p->twoff[s], 0,
                                  (size_t)p->len[s + 1], tile / (size_t)p->len[s], 0, 0, (size_t)p->len[s + 1]);
                    st[nf - 1](B, 0, B, 0, tw, 0, 0, 1, 0, 0, tile / Rl);
                }
            else
                st[nf - 1](zout, 0, zout, 0, tw, 0, 0, 1, 0, 0, N / Rl);
        }
        else
        {
            if (tile)
                for (t = 0; t < N / tile; t++)
                {
                    const vfft_real *Bi = zin + t * tile * 2;
                    vfft_real *B = zout + t * tile * 2;
                    st[nf - 1](Bi, 0, B, 0, tw, 0, 0, 1, 0, 0, tile / Rl);
                    for (s = nf - 2; s >= 1; s--)
                        if (tile % (size_t)p->len[s] == 0)
                            st[s](B, 0, B, 0, tw + p->twoff[s], 0,
                                  (size_t)p->len[s + 1], tile / (size_t)p->len[s], 0, 0, (size_t)p->len[s + 1]);
                }
            else
                st[nf - 1](zin, 0, zout, 0, tw, 0, 0, 1, 0, 0, N / Rl);
            for (s = nf - 2; s >= 1; s--)
                if (!tile || tile % (size_t)p->len[s])
                    st[s](zout, 0, zout, 0, tw + p->twoff[s], 0,
                          (size_t)p->len[s + 1], N / (size_t)p->len[s], 0, 0, (size_t)p->len[s + 1]);
            st[0](zout, 0, zout, 0, tw, 0, (size_t)p->len[1], 1, (size_t)p->len[1], 0, (size_t)p->len[1]);
        }
        return;
    }
    {
        const int ip = (zin == zout || p->inplace);
        vfft_real *W = ip ? _ztt_plane_for(p, zout) : zout;
        const vfft_ztt_kfn last = ip ? (bwd ? p->tl_bwd_plane : p->tl_fwd_plane) : st[nf - 1];
        const size_t L = (size_t)p->L[nf - 1];
        st[0](zin, 0, W, 0, 0, (const vfft_real *)p->rb, (size_t)p->ncol, 0, 0, 0, (size_t)p->ncol);
        if (tile)
            for (t = 0; t < N / tile; t++)
            {
                vfft_real *B = W + t * tile * 2;
                for (s = 1; s < nf - 1; s++)
                {
                    const size_t RL = (size_t)p->L[s] * (size_t)p->chain[s];
                    if (tile % RL == 0)
                        st[s](B, 0, B, 0, tw + p->twoff[s], 0, (size_t)p->L[s], tile / RL, 0, 0, (size_t)p->L[s]);
                }
            }
        for (s = 1; s < nf - 1; s++)
        {
            const size_t RL = (size_t)p->L[s] * (size_t)p->chain[s];
            if (!tile || tile % RL)
                st[s](W, 0, W, 0, tw + p->twoff[s], 0, (size_t)p->L[s], (size_t)p->Gs[s], 0, 0, (size_t)p->L[s]);
        }
        last(W, 0, zout, 0, tw + p->twoff[nf - 1], 0, L, 1, L, 0, L);
    }
}

/*! Runs a plan forward. One compare of the two buffers keeps a call with one buffer correct on
 *  a plan that was set up for out-of-place runs. */
static inline void vfft_ztt_execute_fwd(const vfft_ztt_plan_t *p,
                                        const vfft_real *zin, vfft_real *zout)
{
    if (p->staged) { _ztt_staged_run(p, zin, zout, 0); return; }
    //! The plain schedule: one function for both placements.
    if (p->scr) { p->cell->fwd_scr(zin, zout, p->tw, p->tile); return; }
    if (zin == zout || p->inplace)
        p->cell->fwd_plane(zin, zout, _ztt_plane_for(p, zout), p->tw, p->rb, p->tile);
    else
        p->fwd(zin, zout, p->plane, p->tw, p->rb, p->tile);
}

//! Runs a plan backward; not normalized.
static inline void vfft_ztt_execute_bwd(const vfft_ztt_plan_t *p,
                                        const vfft_real *zin, vfft_real *zout)
{
    if (p->staged) { _ztt_staged_run(p, zin, zout, 1); return; }
    if (p->scr) { p->cell->bwd_scr(zin, zout, p->twb, p->tile); return; } //! the plain schedule, undone stage by stage
    if (zin == zout || p->inplace)
        p->cell->bwd_plane(zin, zout, _ztt_plane_for(p, zout), p->twb, p->rb, p->tile);
    else
        p->bwd(zin, zout, p->plane, p->twb, p->rb, p->tile);
}

//! Writes the chain as text, like 4.4.8: for the log and for the row.
static inline int vfft_ztt_chain_str(const vfft_ztt_plan_t *p, char *buf, size_t n)
{
    int s, off = 0;
    for (s = 0; s < p->nf && (size_t)off < n; s++)
        off += snprintf(buf + off, n - (size_t)off, "%s%d", s ? "." : "", p->chain[s]);
    return off;
}

#endif // VFFT_ZTT_H
