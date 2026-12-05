/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file vtw_avx512.h
 * @brief The twiddle tables of the interleaved engines for wide vectors, and nothing else.
 *
 * It is included when a vector holds 8 values or more (il/isa/il_isa.h): the double library
 * with AVX-512, and the float library with either instruction set. Each builder of a table
 * for 4 values in the engines has its counterpart here, with the same inputs. The site of the
 * call keeps its narrow code as it was, and calls the counterpart under a test of
 * VFFT_IL_VW. The narrow builders never see this file, and nothing here reads a narrow
 * table.
 *
 * The records. This is the contract that the wide kernels state in their headers. A record
 * is one vector of cosines and then one vector of sines: 16 doubles with AVX-512. For a
 * twiddle w, c = Re w and t = Im w:
 * @verbatim
 *   pair    4 complex columns in a record, column j in slot j:
 *           [c0 c0 c1 c1 c2 c2 c3 c3] [-t0 +t0 -t1 +t1 -t2 +t2 -t3 +t3]
 *           For the kinds t2, t2t, t2tg and t2cs, for the first table of t2csg, and for the
 *           middle stages of the pair engine and of the chain of three.
 *   bcast   the same twiddle in all four slots: one digit in a record. For the second
 *           table of t2csg.
 *   splat   [c x 8] [t x 8]. For msz.
 *   lane    8 columns in a record, column i in lane i: [c0 .. c7] [t0 .. t7]. For the
 *           streams of the stages of ZTURN-T.
 * @endverbatim
 * The t2c kinds read no record of this file: their record of 16 bytes is the same for both
 * instruction sets (vfft_il_t2c_fill, il/isa/il_isa.h).
 *
 * A table of `cols` columns has ceil(cols / 4) pair records for each leg. The slots past the
 * last column hold the angle of the next column: valid values that are never read, as in
 * the narrow tables. The tails for an odd count read their columns at the offset of the
 * lane.
 *
 * The values. Every angle goes through vfft_cs2pi_exact with the same integer arguments that
 * the narrow builder passes, so the twiddle of a column has the bits that its narrow table
 * holds; only the placement differs. The streams of ZTURN-T at powers of two are expanded
 * from the stored quarter wave (common/math/ztt_qw16384.h), as il/rank1/ztt.h does.
 */
#ifndef VFFT_VTW_AVX512_H
#define VFFT_VTW_AVX512_H
#include "vfft_prec.h" // vfft_real: the element type of the library (float in vfftf.c)

#include <stddef.h>
#include "tw_exact.h"
#include "ztt_qw16384.h"

#ifdef VFFT_FLOAT
/* The float library (vfftf.c): the same records in floats, at its count of lanes. With AVX2
 * a vector holds 8 floats, and the layouts above hold exactly: 4 complex columns in a pair
 * record. With AVX-512 it holds 16, and a pair record 8 columns. The lane records of ZTURN-T
 * follow the lanes of ZTURN-T (VFFT_ZTT_VW, il/isa/il_isa.h). */
#define VFFT_VTW512_VW  VFFT_IL_VW
#define VFFT_VTW512_PER (VFFT_IL_VW / 2)
#define VFFT_VTW512_REC (2 * VFFT_IL_VW)
#define VFFT_VTW512_ZVW VFFT_ZTT_VW
#define VFFT_VTW512_ZREC (2 * VFFT_ZTT_VW)
#else
#define VFFT_VTW512_VW  8   //!< the doubles in a vector
#define VFFT_VTW512_PER 4   //!< the complex columns of a pair record
#define VFFT_VTW512_REC 16  //!< the doubles in a record
#define VFFT_VTW512_ZVW 8   //!< the lanes of ZTURN-T
#define VFFT_VTW512_ZREC 16 //!< the doubles in a lane record
#endif

//! Maps a block to its natural index, for the sets of a table. NULL stands for the identity.
typedef size_t (*vfft_vtw512_q_fn)(const void *ctx, size_t b);

/*!
 * @name The records
 * @{
 */

//! Gives w = exp(-2 pi i p / n) as c = Re w and t = Im w; with conj, the conjugate.
static inline void _vtw512_w(long long p, long long n, int conj, double *c, double *t)
{
    double s;
    vfft_cs2pi_exact(p, n, c, &s);
    *t = conj ? s : -s;
}
//! Puts the twiddle (c, t) in slot j of a pair record.
static inline void vfft_vtw512_pair_put(vfft_real *rec, int j, double c, double t)
{
    rec[2 * j] = c;
    rec[2 * j + 1] = c;
    rec[VFFT_VTW512_VW + 2 * j] = -t;
    rec[VFFT_VTW512_VW + 2 * j + 1] = t;
}
//! Puts the twiddle (c, t) in every slot of a pair record: a bcast record.
static inline void vfft_vtw512_bcast(vfft_real *rec, double c, double t)
{
    int j;
    for (j = 0; j < VFFT_VTW512_PER; j++) vfft_vtw512_pair_put(rec, j, c, t);
}
//! Writes a splat record: c in every lane of the first vector, t in every lane of the second.
static inline void vfft_vtw512_splat(vfft_real *rec, double c, double t)
{
    int i;
    for (i = 0; i < VFFT_VTW512_VW; i++) { rec[i] = c; rec[VFFT_VTW512_VW + i] = t; }
}
//! Returns the pair records that `cols` columns need for each leg.
static inline size_t vfft_vtw512_groups(size_t cols)
{
    return (cols + VFFT_VTW512_PER - 1) / VFFT_VTW512_PER;
}

//! @}

/*!
 * @name For the pair engine and the chain of three (il/rank1/il2p.h)
 * @{
 */

/*! The stream of the t2 middle stage of the pair engine. For column k in [0, R2) and leg l in
 *  [1, R1), w = exp(-2 pi i l k / N). The record of group k / 4 and leg l is at
 *  ((k / 4) (R1 - 1) + l - 1) x 16. Returns the size of the table in values. */
static inline size_t vfft_vtw512_pair2p_doubles(int R1, int R2)
{
    return vfft_vtw512_groups((size_t)R2) * (size_t)(R1 - 1) * VFFT_VTW512_REC;
}
//! Fills that stream; conj gives the table of the backward direction.
static inline void vfft_vtw512_pair2p_fill(vfft_real *tw, int R1, int R2, int N, int conj)
{
    const size_t ng = vfft_vtw512_groups((size_t)R2);
    size_t g;
    int l, j;
    for (g = 0; g < ng; g++)
        for (l = 1; l < R1; l++) {
            vfft_real *rec = tw + (g * (size_t)(R1 - 1) + (size_t)(l - 1)) * VFFT_VTW512_REC;
            for (j = 0; j < VFFT_VTW512_PER; j++) {
                double c, t;
                _vtw512_w((long long)l * (long long)(VFFT_VTW512_PER * g + (size_t)j),
                          (long long)N, conj, &c, &t);
                vfft_vtw512_pair_put(rec, j, c, t);
            }
        }
}

/*! The table of the chain of three stages (_vfft_il3p_vtw2): for each block, `cols` columns.
 *  The column of a twiddle is the global index blk x cols + local, and
 *  w = exp(-2 pi i l k / modulus). Each block has the ceiling of its count of groups, so the
 *  odd tail of a block has a record of its own: the kernel pairs the columns from its own
 *  base. Returns the pair records of one block and leg. */
static inline size_t vfft_vtw512_il3p_recs(int cols)
{
    return vfft_vtw512_groups((size_t)cols);
}
//! Returns the size of that table in values.
static inline size_t vfft_vtw512_il3p_doubles(int legs, int blocks, int cols)
{
    return (size_t)blocks * vfft_vtw512_il3p_recs(cols) * (size_t)(legs - 1) * VFFT_VTW512_REC;
}
//! Fills that table; conj gives the table of the backward direction.
static inline void vfft_vtw512_il3p_fill(vfft_real *tw, int legs, int blocks, int cols,
                                         int modulus, int conj)
{
    const size_t ng = vfft_vtw512_il3p_recs(cols);
    size_t g;
    int blk, l, j;
    for (blk = 0; blk < blocks; blk++)
        for (g = 0; g < ng; g++)
            for (l = 1; l < legs; l++) {
                vfft_real *rec = tw + (((size_t)blk * ng + g) * (size_t)(legs - 1)
                                    + (size_t)(l - 1)) * VFFT_VTW512_REC;
                for (j = 0; j < VFFT_VTW512_PER; j++) {
                    double c, t;
                    _vtw512_w((long long)l * ((long long)blk * cols
                                              + (long long)(VFFT_VTW512_PER * g + (size_t)j)),
                              (long long)modulus, conj, &c, &t);
                    vfft_vtw512_pair_put(rec, j, c, t);
                }
            }
}

//! @}

/*!
 * @name For the flat chain (il/rank1/il_flatdit.h)
 * @{
 */

/*! One twiddle for each block and leg, as splat records: the msz stages of the flat chain.
 *  Block b has the natural index Q = q(ctx, b), or b when q is NULL. The record of block b
 *  and leg l is at (b (R - 1) + l - 1) x 16 and holds w = exp(-2 pi i (l Q mod L) / L).
 *  Returns the size of the table in values. */
static inline size_t vfft_vtw512_blocks_doubles(size_t nb, int R)
{
    return nb * (size_t)(R - 1) * VFFT_VTW512_REC;
}
//! Fills that table; conj gives the table of the backward direction.
static inline void vfft_vtw512_blocks_splat(vfft_real *tw, size_t nb, int R, size_t L,
                                            vfft_vtw512_q_fn q, const void *ctx, int conj)
{
    size_t b;
    int l;
    for (b = 0; b < nb; b++) {
        const size_t Q = q ? q(ctx, b) : b;
        for (l = 1; l < R; l++) {
            vfft_real *rec = tw + (b * (size_t)(R - 1) + (size_t)(l - 1)) * VFFT_VTW512_REC;
            double c, t;
            _vtw512_w((long long)((size_t)l * Q % L), (long long)L, conj, &c, &t);
            vfft_vtw512_splat(rec, c, t);
        }
    }
}

/*! The first table of t2csg: one pair record for every 4 blocks of a group. For column jj in
 *  [0, G), w = exp(-2 pi i (W jj mod L) / L): the step inside the group. The kernel forms
 *  the first power from its two tables, and derives the higher legs from that power.
 *  Returns the size of the table in values. */
static inline size_t vfft_vtw512_step_doubles(size_t G)
{
    return vfft_vtw512_groups(G) * VFFT_VTW512_REC;
}
//! Fills that table; conj gives the table of the backward direction.
static inline void vfft_vtw512_step_fill(vfft_real *tw, size_t G, size_t W, size_t L, int conj)
{
    const size_t ng = vfft_vtw512_groups(G);
    size_t g;
    int j;
    for (g = 0; g < ng; g++) {
        vfft_real *rec = tw + g * VFFT_VTW512_REC;
        for (j = 0; j < VFFT_VTW512_PER; j++) {
            const size_t jj = VFFT_VTW512_PER * g + (size_t)j;
            double c, t;
            _vtw512_w((long long)((W * jj) % L), (long long)L, conj, &c, &t);
            vfft_vtw512_pair_put(rec, j, c, t);
        }
    }
}

/*! The tables of the base powers of t2csg; vfft_il2p_gen2_bases gives the powers b[0..nb) of
 *  a radix. First table: pair set g holds nb records, and record t holds
 *  w^(b[t] (W jj mod L)) over the 4 columns jj of the set. Second table: group g holds nb
 *  records, and record t holds w^(b[t] Q_g). The stride of the records is what the kernel
 *  reads: nb x 16 values for each pair set and for each group. Returns the size, in values,
 *  of the first of the two tables. */
static inline size_t vfft_vtw512_step_bases_doubles(size_t G, int nb)
{
    return vfft_vtw512_groups(G) * (size_t)nb * VFFT_VTW512_REC;
}
//! Fills the first table of the base powers.
static inline void vfft_vtw512_step_fill_bases(vfft_real *tw, size_t G, size_t W, size_t L,
                                               const int *b, int nb, int conj)
{
    const size_t ng = vfft_vtw512_groups(G);
    size_t g;
    int t, j;
    for (g = 0; g < ng; g++)
        for (t = 0; t < nb; t++) {
            vfft_real *rec = tw + (g * (size_t)nb + (size_t)t) * VFFT_VTW512_REC;
            for (j = 0; j < VFFT_VTW512_PER; j++) {
                const size_t jj = VFFT_VTW512_PER * g + (size_t)j;
                double c, tt;
                _vtw512_w((long long)(((unsigned long long)b[t] * ((W * jj) % L)) % L), (long long)L, conj, &c, &tt);
                vfft_vtw512_pair_put(rec, j, c, tt);
            }
        }
}
//! Returns the size of the second table of the base powers, in values.
static inline size_t vfft_vtw512_group_bases_doubles(size_t ngrp, int nb)
{
    return ngrp * (size_t)nb * VFFT_VTW512_REC;
}
//! Fills the second table of the base powers, in bcast records.
static inline void vfft_vtw512_group_bases_bcast(vfft_real *tw, size_t ngrp, size_t L,
                                                 vfft_vtw512_q_fn q, const void *ctx,
                                                 const int *b, int nb, int conj)
{
    size_t g;
    int t;
    for (g = 0; g < ngrp; g++) {
        const size_t Q = q ? q(ctx, g) : g;
        for (t = 0; t < nb; t++) {
            double c, tt;
            _vtw512_w((long long)(((unsigned long long)b[t] * (Q % L)) % L), (long long)L, conj, &c, &tt);
            vfft_vtw512_bcast(tw + (g * (size_t)nb + (size_t)t) * VFFT_VTW512_REC, c, tt);
        }
    }
}

/*! The table of t2cs: its columns are the G blocks of a group. Each group g has ceil(G / 4)
 *  pair records for each leg. Slot j of record pp is block b2 = g G + 4 pp + j, with
 *  Q = q(b2), and 0 past the last block; w = exp(-2 pi i (l Q mod L) / L). Forward only:
 *  t2cs has no backward kernel. Returns the size of the table in values. */
static inline size_t vfft_vtw512_groups_doubles(size_t ngrp, size_t G, int R)
{
    return ngrp * vfft_vtw512_groups(G) * (size_t)(R - 1) * VFFT_VTW512_REC;
}
//! Fills that table.
static inline void vfft_vtw512_groups_fill(vfft_real *tw, size_t ngrp, size_t G, size_t nb,
                                           int R, size_t L, vfft_vtw512_q_fn q, const void *ctx)
{
    const size_t np = vfft_vtw512_groups(G), recs_blk = (size_t)(R - 1);
    size_t g, pp;
    int l, j;
    for (g = 0; g < ngrp; g++)
        for (pp = 0; pp < np; pp++)
            for (l = 1; l < R; l++) {
                vfft_real *rec = tw + ((g * np + pp) * recs_blk + (size_t)(l - 1)) * VFFT_VTW512_REC;
                for (j = 0; j < VFFT_VTW512_PER; j++) {
                    const size_t b2 = g * G + VFFT_VTW512_PER * pp + (size_t)j;
                    const size_t Q = (b2 < nb) ? (q ? q(ctx, b2) : b2) : 0;
                    double c, t;
                    _vtw512_w((long long)((size_t)l * Q % L), (long long)L, 0, &c, &t);
                    vfft_vtw512_pair_put(rec, j, c, t);
                }
            }
}

//! @}

/*!
 * @name For ZTURN-T (il/rank1/ztt.h)
 * @{
 */
#define _VTW512_QW_M   16384L //!< the whole circle of the stored quarter wave (ztt_qw16384.h)
#define _VTW512_QW_LGM 14     //!< its base-2 logarithm
#define _VTW512_QW_Q   4096L  //!< a quarter of the circle
#define _VTW512_QW_LGQ 12     //!< its base-2 logarithm
//! Returns sin(2 pi u / 16384) from the quarter wave, for u in [0, 16384).
static inline double _vtw512_qsin(long u)
{
    const long q = u >> _VTW512_QW_LGQ;
    const long rem = u & (_VTW512_QW_Q - 1);
    const double v = (q & 1) ? VFFT_ZTT_QW16384_SIN[_VTW512_QW_Q - rem]
                             : VFFT_ZTT_QW16384_SIN[rem];
    return (q & 2) ? -v : v;
}
/*!
 * @brief Fills the stream of one stage of ZTURN-T (_ztt_fill_stage, il/rank1/ztt.h).
 *
 * The record of the block of columns k / 8 and leg r >= 1 is at ((k / 8) (R - 1) + r - 1) x 16
 * and holds [c(k .. k+7)] [s(k .. k+7)] of w_RL^(r b), with b = k + lane. Forward, s = -sin;
 * backward, s = +sin: the plain sine, lane by lane. L is a whole number of blocks of 8
 * columns, which is the condition of ZTURN-T at this width. The values are those of ztt.h: a
 * modulus that is an odd number times a power of two goes through vfft_cs2pi_exact; a power
 * of two is expanded from the stored quarter wave, with its fine table above 16384.
 *
 * @param tw   the table to fill
 * @param L    the length of a run, in columns
 * @param R    the radix of the stage
 * @param RL   R x L, the modulus of the twiddles
 * @param bwd  1 for the backward direction
 * @return the values written: 2 (R - 1) L
 */
static inline size_t vfft_vtw512_ztt_stage(vfft_real *tw, long L, int R, long RL, int bwd)
{
    long k;
    int r, lane;
    //! Not a power of two: every value through vfft_cs2pi_exact.
    if (RL & (RL - 1)) {
        for (k = 0; k < L; k += VFFT_VTW512_ZVW)
            for (r = 1; r < R; r++) {
                vfft_real *rec = tw + ((size_t)(k / VFFT_VTW512_ZVW) * (size_t)(R - 1)
                                    + (size_t)(r - 1)) * VFFT_VTW512_ZREC;
                for (lane = 0; lane < VFFT_VTW512_ZVW; lane++) {
                    const long b = k + lane;
                    long pw = ((long)r * b) % RL;
                    double c, sn; //! the angle is 2 pi pw / RL
                    if (2 * pw > RL) pw -= RL;
                    vfft_cs2pi_exact((long long)pw, (long long)RL, &c, &sn);
                    rec[lane] = c;
                    rec[VFFT_VTW512_ZVW + lane] = bwd ? sn : -sn;
                }
            }
        return (size_t)2 * (size_t)(R - 1) * (size_t)L;
    }
    //! A power of two: from the quarter wave; above 16384, times a fine value.
    {
        int lg = 0, up, sh;
        double fc[64], fs[64];
        long bf;
        while ((1L << lg) < RL) lg++;
        up = lg > _VTW512_QW_LGM ? lg - _VTW512_QW_LGM : 0;
        sh = up ? 0 : _VTW512_QW_LGM - lg;
        if (up)
            for (bf = 0; bf < (1L << up); bf++)
                vfft_cs2pi_exact((long long)bf, (long long)RL, &fc[bf], &fs[bf]);
        for (k = 0; k < L; k += VFFT_VTW512_ZVW)
            for (r = 1; r < R; r++) {
                vfft_real *rec = tw + ((size_t)(k / VFFT_VTW512_ZVW) * (size_t)(R - 1)
                                    + (size_t)(r - 1)) * VFFT_VTW512_ZREC;
                for (lane = 0; lane < VFFT_VTW512_ZVW; lane++) {
                    const long b = k + lane;
                    const long pw = ((long)r * b) % RL;
                    double c, s;
                    if (!up) {
                        const long idx = pw << sh;
                        s = _vtw512_qsin(idx);
                        c = _vtw512_qsin((idx + _VTW512_QW_Q) & (_VTW512_QW_M - 1));
                    } else { //! pw = a x 2^up + bb: w = table(a) x fine(bb)
                        const long a = pw >> up, bb = pw & ((1L << up) - 1);
                        const double sa = _vtw512_qsin(a);
                        const double ca = _vtw512_qsin((a + _VTW512_QW_Q) & (_VTW512_QW_M - 1));
                        c = ca * fc[bb] - sa * fs[bb];
                        s = sa * fc[bb] + ca * fs[bb];
                    }
                    rec[lane] = c;
                    rec[VFFT_VTW512_ZVW + lane] = bwd ? s : -s;
                }
            }
    }
    return (size_t)2 * (size_t)(R - 1) * (size_t)L;
}

//! @}

#endif // VFFT_VTW_AVX512_H
