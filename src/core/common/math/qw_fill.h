/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file qw_fill.h
 * @brief The twiddle streams of ZTURN-T, expanded from the stored quarter wave, for either
 *        layout.
 *
 * A stage of ZTURN-T combines R adjacent runs of length L, with a twiddle that varies along
 * the run: w_(RL)^(r b), where b is the column inside the run and r = 1..R-1 the leg. Two
 * shapes of record carry it. Both hold the same angles, in 2 (R - 1) L values for a stage:
 * @verbatim
 *   quad   for the block of columns that starts at k, and leg r: LANES cosines and then
 *          LANES sines, at tw + ((k / LANES) (R - 1) + (r - 1)) x 2 LANES. The stream of
 *          ZTURN-T itself (il/rank1/ztt.h), and of the split engine for one transform
 *          (split/rank1/zts.h).
 *   pair   for column b and leg r: the pair [c, s] at tw + 2 ((R - 1) b + (r - 1)), which
 *          the kernels of a batch broadcast: one twiddle serves every lane.
 * @endverbatim
 * Forward, s = -sin, so that c + i s = exp(-i angle); backward, s = +sin. Up to RL = 16384
 * every value is an entry of the table: a shift of the index, a reflection in the quarter
 * and a change of sign, with no trigonometry. Above it, a value is the product of a table
 * value and a fine value, from one small table of cosines and sines for the stage. A length
 * that is an odd number times a power of two goes through vfft_cs2pi_exact. The -0.0 at
 * r b = 0 comes from the change of sign, and the records of ZTURN-T are defined with it.
 *
 * The file is in common/ because the split layout cannot include il/. il/rank1/ztt.h has
 * builders of its own for the same streams.
 */
#ifndef VFFT_QW_FILL_H
#define VFFT_QW_FILL_H

#include <stddef.h>
#include "ztt_qw16384.h" // VFFT_ZTT_QW16384_SIN[0..4096]: sin(2 pi k / 16384)
#include "tw_exact.h"    // vfft_cs2pi_exact: cos and sin of 2 pi p / n, rounded once

#define VFFT_QW_M   16384L //!< the whole circle of the stored table
#define VFFT_QW_LGM 14
#define VFFT_QW_Q   4096L //!< a quarter of it
#define VFFT_QW_LGQ 12

/*! Returns sin(2 pi u / M) from the quarter wave, for u in [0, M). With the quarter
 *  q = u / Q and rem = u % Q: q = 0 gives T[rem]; q = 1 gives T[Q - rem], the mirror about
 *  pi / 2; q = 2 and q = 3 give the same two with the sign changed. */
static inline double vfft_qw_sin(long u)
{
    const long q = u >> VFFT_QW_LGQ;
    const long rem = u & (VFFT_QW_Q - 1);
    const double v = (q & 1) ? VFFT_ZTT_QW16384_SIN[VFFT_QW_Q - rem]
                             : VFFT_ZTT_QW16384_SIN[rem];
    return (q & 2) ? -v : v;
}

//! Returns the least k with 2^k >= v: the base-2 logarithm of a power of two.
static inline int _vfft_qw_log2(long v)
{
    int k = 0;
    while ((1L << k) < v) k++;
    return k;
}

/*! Gives the cosine and the sine of 2 pi pw / RL for one entry of a record: from the table up
 *  to 16384; above it as the product of a table value and a fine value; from
 *  vfft_cs2pi_exact for a length that is not a power of two. The caller built the fine
 *  tables fc and fs where `up` is above 0. */
static inline void _vfft_qw_cs(long pw, long RL, int pow2, int up, int sh,
                               const double *fc, const double *fs, double *c, double *s)
{
    if (!pow2)
    {
        double cc, ss;
        if (2 * pw > RL) pw -= RL;
        vfft_cs2pi_exact((long long)pw, (long long)RL, &cc, &ss);
        *c = cc;
        *s = ss;
    }
    else if (!up)
    {
        const long idx = pw << sh;
        *s = vfft_qw_sin(idx);
        *c = vfft_qw_sin((idx + VFFT_QW_Q) & (VFFT_QW_M - 1));
    }
    else
    { //! pw = a x 2^up + bb: w = table(a) x fine(bb)
        const long a = pw >> up, bb = pw & ((1L << up) - 1);
        const double sa = vfft_qw_sin(a);
        const double ca = vfft_qw_sin((a + VFFT_QW_Q) & (VFFT_QW_M - 1));
        *c = ca * fc[bb] - sa * fs[bb];
        *s = sa * fc[bb] + ca * fs[bb];
    }
}

//! What both shapes set up for a stage: power of two or not, table or product, the fine table.
#define _VFFT_QW_STAGE_SETUP(RL, pow2, up, sh, fc, fs)                                  \
    const int pow2 = ((RL) & ((RL) - 1)) == 0;                                          \
    const int lg_ = pow2 ? _vfft_qw_log2(RL) : 0;                                       \
    const int up = (pow2 && lg_ > VFFT_QW_LGM) ? lg_ - VFFT_QW_LGM : 0;                 \
    const int sh = (pow2 && !up) ? VFFT_QW_LGM - lg_ : 0;                               \
    double fc[64], fs[64];                                                              \
    if (up)                                                                             \
        for (long bf_ = 0; bf_ < (1L << up); bf_++)                                     \
            vfft_cs2pi_exact((long long)bf_, (long long)(RL), &fc[bf_], &fs[bf_]);

/*! Fills the records of the quad shape for one stage, with `lanes` columns in a block (4 at
 *  256 bits, 8 at 512). Returns the number of values written, 2 (R - 1) L. */
static inline size_t vfft_qw_fill_stage_quad(double *tw, long L, int R, long RL, int bwd, int lanes)
{
    _VFFT_QW_STAGE_SETUP(RL, pow2, up, sh, fc, fs)
    long k;
    int r, lane;
    for (k = 0; k < L; k += lanes)
        for (r = 1; r < R; r++)
        {
            double *rec = tw + ((size_t)(k / lanes) * (size_t)(R - 1) + (size_t)(r - 1)) * (size_t)(2 * lanes);
            for (lane = 0; lane < lanes; lane++)
            {
                const long b = k + lane;
                double c, s;
                _vfft_qw_cs(((long)r * b) % RL, RL, pow2, up, sh, fc, fs, &c, &s);
                rec[lane] = c;
                rec[lanes + lane] = bwd ? s : -s;
            }
        }
    return (size_t)2 * (size_t)(R - 1) * (size_t)L;
}

/*! Fills the pairs [c, s] of one stage, one for each column and leg. Returns the number of
 *  values written, 2 (R - 1) L. */
static inline size_t vfft_qw_fill_stage_pair(double *tw, long L, int R, long RL, int bwd)
{
    _VFFT_QW_STAGE_SETUP(RL, pow2, up, sh, fc, fs)
    long b;
    int r;
    for (b = 0; b < L; b++)
        for (r = 1; r < R; r++)
        {
            double *rec = tw + 2 * ((size_t)(R - 1) * (size_t)b + (size_t)(r - 1));
            double c, s;
            _vfft_qw_cs(((long)r * b) % RL, RL, pow2, up, sh, fc, fs, &c, &s);
            rec[0] = c;
            rec[1] = bwd ? s : -s;
        }
    return (size_t)2 * (size_t)(R - 1) * (size_t)L;
}

#undef _VFFT_QW_STAGE_SETUP

/*! Returns the digit reversal of n over the radices R[0..nR-1]: n = d0 + R0 (d1 + ...), with
 *  d0 the fastest digit, and digit d_s takes the weight of the product of the radices after
 *  s. It gives the table of positions of the first stage: rb[digitrev(j)] = j. */
static inline long vfft_qw_digitrev(long n, const int *R, int nR)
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

#endif // VFFT_QW_FILL_H
