/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file zr2c.h
 * @brief The folds of the real transform on a complex child: the two passes that turn a
 *        complex transform of half the length into a real transform.
 *
 * The engine, for an even N; an odd N has engines of its own (il/real/odd_build.h):
 * @verbatim
 *   R2C   x[N] is read as z[N/2], interleaved, at no cost
 *         the complex transform of N/2, forward, in natural order: Z
 *         _zr2c_fold_fwd: X[0 .. N/2], the half spectrum, interleaved (N + 2 doubles)
 *   C2R   _zr2c_fold_bwd: X to Zhat[N/2], scaled by 2
 *         the complex transform of N/2, backward, without normalization: N times x, as
 *         pairs that are read as reals
 * @endverbatim
 * Both folds read and write interleaved values, and the transform between them is the
 * ordinary complex one: the engine needs no kernels of its own.
 *
 * The forward fold. With
 * @verbatim
 *   S~[f] = 1/2 - 1/2 sin(2 pi f / N),   C~[f] = 1/2 cos(2 pi f / N),   f = 0 .. N/4
 * @endverbatim
 * and, for a pair (f, m = N/2 - f), with A = Z[f] and B = Z[m]:
 * @verbatim
 *   t1 = Ar - Br            t2 = Ai + Bi
 *   xr = S~ t1 + C~ t2      xi = S~ t2 - C~ t1
 *   X[f] = (Br + xr, xi - Bi)          X[m] = (Ar - xr, xi - Ai)
 *   bins 0 and N/2    X[0] = Zr0 + Zi0, X[N/2] = Zr0 - Zi0; imaginary parts written as +0.0
 *   the centre        N/2 even, f = N/4: X[f] = conj(Z[f])
 * @endverbatim
 * The backward fold comes from the exact inverse, and includes the factor 2, so that the
 * backward complex transform of N/2 gives bwd(fwd(x)) = N x, as everywhere in the library.
 * With F = X[f], M = X[m], and c and s the cosine and the sine of 2 pi f / N:
 * @verbatim
 *   t1 = Fr - Mr            t2 = Fi + Mi
 *   yr = c t2 + s t1        yi = c t1 - s t2
 *   Zhat[f] = (Fr + Mr - yr, Fi - Mi + yi)      Zhat[m] = (Fr + Mr + yr, yi - Fi + Mi)
 *   bins 0 and N/2    Zhat[0] = (X0 + XN, X0 - XN)
 *   the centre        Zhat[f] = (2 Xr, -2 Xi)
 * @endverbatim
 * The imaginary parts of X[0] and X[N/2] are never read.
 *
 * Vectors along the frequency. One step takes 4 ascending bins and their 4 mirror bins, which
 * are reversed. The loop works on the packed pairs as they are: the math is one complex
 * product, so nothing is separated into real and imaginary parts. Why: the form that
 * separates them needs twice as many shuffles in a step, and on this family of CPUs every
 * one of those shuffles goes to the same port, so the count of the shuffles is the time of
 * the step. The tables are held ready for the loop (plain loads, and no shuffle of a
 * table), and the signs are explicit XORs, which can go to other ports.
 *
 * At 512 bits a step takes 8 bins and their 8 mirrors, on the same tables; the 4-bin loop and
 * the scalar loop take the rest. Each mirror vector is reversed whole by one shuffle of
 * 128-bit lanes, and is never conjugated: the conjugations are in the alternating add and
 * subtract of a fused multiply by 1 (or by +1, -1 for each pair), so no operation is spent
 * on a sign. Bin for bin the values equal those of the 4-bin loop: the same operations, each
 * rounded once. Only the sign of an exact zero can differ.
 *
 * In place. Each pair is read whole before either of its bins is written, and the writes of
 * the bins 0 and N/2 touch bin 0 and the padding only. So the same function runs in place
 * and out of place; X == z needs the 2 (N/2 + 1) doubles of the padded array.
 *
 * A batch is contiguous: transform t has its input at z + t zs (zs >= N doubles) and its
 * output at X + t xs (xs >= N + 2). The vectors run along the frequency, inside one
 * transform, so one transform alone runs at the full vector width.
 */
#ifndef VFFT_ZR2C_H
#define VFFT_ZR2C_H

#include <stddef.h>
#include <math.h>
#if defined(__AVX2__) || defined(__AVX512F__)
#include <immintrin.h>
#endif

#include "common/math/pi.h"
#include "common/math/tw_exact.h"   // cos and sin of 2 pi f / N, rounded once: the fold tables
#include "common/support/threads.h" // the thread pool, for the threaded fold

//! Counts the folds that ran threaded; defined in vfft.c.
extern long _vfft_zr2c_fold_mt_count;

// The bins of one vector step of the folds: 8 at 512 bits, else 4. The threaded fold cuts by it.
#if defined(__AVX512F__)
#define VFFT_ZR2C_FOLD_STEP 8
#else
#define VFFT_ZR2C_FOLD_STEP 4
#endif

/*! Fills the tables of the pairs, N/4 + 1 entries each: f = 0 .. N/4 covers the index of every
 *  pair of any even N; entry 0 is never read, and is there so that f indexes directly. There
 *  are four tables. The forward fold takes the pair (1/2 - 1/2 sin, 1/2 cos) almost as it
 *  is. The backward fold needs the sine and the cosine themselves: deriving them from the
 *  forward pair would cost two operations and two constants in every step, where two more
 *  tables cost N/4 doubles each, once. */
static void _zr2c_init_aff(int N, double *affS, double *affC,
                           double *bwdS, double *bwdC)
{
    int top = N / 4;
    double *tc = (double *)malloc(2 * (size_t)(top + 1) * sizeof(double)), *ts = tc ? tc + top + 1 : NULL;
    if (tc)
        vfft_cs2pi_table(N, top + 1, tc, ts); //! cos and sin of 2 pi f / N, each rounded once
    for (int f = 0; f <= top; f++)
    {
        double sn, cs;
        if (tc) { cs = tc[f]; sn = ts[f]; }
        else vfft_cs2pi_exact(f, N, &cs, &sn);
        affS[f] = 0.5 - 0.5 * sn; //! forward: 1/2 - 1/2 sin
        affC[f] = 0.5 * cs;
        /* bwdC holds -cos: the conjugated coefficient. The backward fold needs
         * cy = conj(conj(t) w), which is t conj(w). So the product of t with conj(w) = (sin, -cos)
         * gives cy directly, with no conjugation before it or after it. */
        bwdS[f] = sn;  //! backward: sin
        bwdC[f] = -cs; //! backward: -cos
    }
    free(tc);
}

/*! Folds the pairs f0 <= f < f1, with their mirrors half - f, of one transform, forward: the
 *  vector steps, and then the scalar rest. The whole fold is the range (1, (half + 1) / 2).
 *  Separate ranges touch separate bins, so the ranges can run on different threads, also
 *  when the fold is in place. */
static void _zr2c_fold_fwd_pairs(const double *z, double *o,
        const double *affS, const double *affC, int half, int f0, int f1)
{
    int f = f0;
#if defined(__AVX512F__)
    //! 512 bits: eight bins and their eight mirrors in a step (see the file header).
    {
        const __m512d ONE = _mm512_set1_pd(1.0);
        const __m512d PM = _mm512_setr_pd(1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0);
        const __m512i LO = _mm512_setr_epi64(0, 0, 1, 1, 2, 2, 3, 3);
        const __m512i HI = _mm512_setr_epi64(4, 4, 5, 5, 6, 6, 7, 7);
        for (; f + 8 <= f1 && 2 * (f + 7) < half; f += 8)
        {
            const int m7 = half - f - 7;
            const __m512d a0 = _mm512_loadu_pd(z + 2 * f);         //! A: the bins f .. f+3
            const __m512d a1 = _mm512_loadu_pd(z + 2 * f + 8);     //! f+4 .. f+7
            const __m512d b0 = _mm512_loadu_pd(z + 2 * m7);        //! B: the mirrors of f+7 .. f+4
            const __m512d b1 = _mm512_loadu_pd(z + 2 * m7 + 8);    //! the mirrors of f+3 .. f
            const __m512d S8 = _mm512_loadu_pd(affS + f);
            const __m512d C8 = _mm512_loadu_pd(affC + f);
            const __m512d r0 = _mm512_shuffle_f64x2(b1, b1, 0x1B); //! B in the order of A
            const __m512d r1 = _mm512_shuffle_f64x2(b0, b0, 0x1B);
            const __m512d t0 = _mm512_fmaddsub_pd(a0, ONE, r0);    //! t = A - conj(B)
            const __m512d t1 = _mm512_fmaddsub_pd(a1, ONE, r1);
            const __m512d x0 = _mm512_fmsubadd_pd(_mm512_permutexvar_pd(LO, S8), t0,
                                   _mm512_mul_pd(_mm512_permutexvar_pd(LO, C8), _mm512_permute_pd(t0, 0x55)));
            const __m512d x1 = _mm512_fmsubadd_pd(_mm512_permutexvar_pd(HI, S8), t1,
                                   _mm512_mul_pd(_mm512_permutexvar_pd(HI, C8), _mm512_permute_pd(t1, 0x55)));
            //! X[f] = conj(B) + x, and X[m] = conj(A - x), reversed.
            _mm512_storeu_pd(o + 2 * f,     _mm512_fmsubadd_pd(x0, ONE, r0));
            _mm512_storeu_pd(o + 2 * f + 8, _mm512_fmsubadd_pd(x1, ONE, r1));
            const __m512d m0 = _mm512_fmaddsub_pd(a0, PM, x0);
            const __m512d m1 = _mm512_fmaddsub_pd(a1, PM, x1);
            _mm512_storeu_pd(o + 2 * m7,     _mm512_shuffle_f64x2(m1, m1, 0x1B));
            _mm512_storeu_pd(o + 2 * m7 + 8, _mm512_shuffle_f64x2(m0, m0, 0x1B));
        }
    }
#endif
#if defined(__AVX2__)
    {
        const __m256d CONJ = _mm256_setr_pd(0.0, -0.0, 0.0, -0.0);
        for (; f + 4 <= f1 && 2 * (f + 3) < half; f += 4)
        {
            int m3 = half - f - 3;
            //! A: the bins f .. f+3, interleaved as they are: no shuffle.
            __m256d a0 = _mm256_loadu_pd(z + 2 * f);
            __m256d a1 = _mm256_loadu_pd(z + 2 * f + 4);
            /* B: the mirror bins, reversed, so that each meets its partner. Reversing four
             * complex values in two registers is a swap of the registers (free) and one swap
             * of lanes in each. */
            __m256d b0 = _mm256_loadu_pd(z + 2 * m3);
            __m256d b1 = _mm256_loadu_pd(z + 2 * m3 + 4);
            __m256d cb0 = _mm256_xor_pd(_mm256_permute2f128_pd(b1, b1, 0x01), CONJ);
            __m256d cb1 = _mm256_xor_pd(_mm256_permute2f128_pd(b0, b0, 0x01), CONJ);
            __m256d t0 = _mm256_sub_pd(a0, cb0); //! t = A - conj(B)
            __m256d t1 = _mm256_sub_pd(a1, cb1);
            __m256d S4 = _mm256_loadu_pd(affS + f);
            __m256d C4 = _mm256_loadu_pd(affC + f);
            __m256d nC4 = _mm256_sub_pd(_mm256_setzero_pd(), C4);
            __m256d wr0 = _mm256_permute4x64_pd(S4, 0x50);
            __m256d wr1 = _mm256_permute4x64_pd(S4, 0xFA);
            __m256d wi0 = _mm256_permute4x64_pd(nC4, 0x50);
            __m256d wi1 = _mm256_permute4x64_pd(nC4, 0xFA);
            __m256d ts0 = _mm256_permute_pd(t0, 0x5);
            __m256d ts1 = _mm256_permute_pd(t1, 0x5);
            __m256d x0 = _mm256_fmaddsub_pd(wr0, t0, _mm256_mul_pd(wi0, ts0));
            __m256d x1 = _mm256_fmaddsub_pd(wr1, t1, _mm256_mul_pd(wi1, ts1));
            //! X[f] = conj(B) + x: stored as it is, with no shuffle.
            _mm256_storeu_pd(o + 2 * f,     _mm256_add_pd(cb0, x0));
            _mm256_storeu_pd(o + 2 * f + 4, _mm256_add_pd(cb1, x1));
            //! X[m] = conj(A - x), reversed back to the order in memory.
            __m256d m0 = _mm256_xor_pd(_mm256_sub_pd(a0, x0), CONJ);
            __m256d m1 = _mm256_xor_pd(_mm256_sub_pd(a1, x1), CONJ);
            _mm256_storeu_pd(o + 2 * m3,     _mm256_permute2f128_pd(m1, m1, 0x01));
            _mm256_storeu_pd(o + 2 * m3 + 4, _mm256_permute2f128_pd(m0, m0, 0x01));
        }
    }
#endif
    for (; f < f1 && 2 * f < half; f++)
    {
        int m = half - f;
        double Ar = z[2 * f], Ai = z[2 * f + 1];
        double Br = z[2 * m], Bi = z[2 * m + 1];
        double S = affS[f], C = affC[f];
        double t1 = Ar - Br, t2 = Ai + Bi;
        double xr = S * t1 + C * t2, xi = S * t2 - C * t1;
        o[2 * f] = Br + xr; o[2 * f + 1] = xi - Bi;
        o[2 * m] = Ar - xr; o[2 * m + 1] = xi - Ai;
    }
}

/*!
 * @brief The forward fold: from Z (N/2 complex values, natural order, interleaved) to X (the
 *        half spectrum, N/2 + 1 complex values, interleaved), for K contiguous transforms.
 *
 * X may be Z: in place, which needs the padded array.
 *
 * Why no restrict on the data. Both folds are called with one pointer for the input and the
 * output: _exec_zr2c (il/real/zr2c_build.h) passes the same buffer whenever the plan runs in
 * place. restrict would promise the compiler that the two never overlap, and breaking that
 * promise is undefined behaviour, even though the loop itself is safe: every step loads bin
 * f and its mirror before it stores either, and no index comes back. In place is part of
 * what the plan offers, so the promise is not made.
 */
static void _zr2c_fold_fwd(const double *z_in,
                           double *X_out,
                           const double *affS, const double *affC,
                           int N, size_t K, size_t zs, size_t xs)
{
    const int half = N / 2;
    for (size_t t = 0; t < K; t++)
    {
        const double *z = z_in + t * zs;
        double *o = X_out + t * xs;
        double z0r = z[0], z0i = z[1];
        _zr2c_fold_fwd_pairs(z, o, affS, affC, half, 1, (half + 1) / 2);
        //! The centre bin: X = conj(Z).
        if ((half & 1) == 0)
        {
            int cb = half / 2;
            double cr = z[2 * cb], cim = z[2 * cb + 1];
            o[2 * cb] = cr; o[2 * cb + 1] = -cim;
        }
        //! The bins 0 and N/2 last; in place, z[0] and z[1] were saved before the pairs.
        o[0] = z0r + z0i; o[1] = 0.0;
        o[2 * half] = z0r - z0i; o[2 * half + 1] = 0.0;
    }
}

/*! Folds the pairs f0 <= f < f1, with their mirrors, of one transform, backward; the ranges
 *  are as in _zr2c_fold_fwd_pairs. */
static void _zr2c_fold_bwd_pairs(const double *x, double *o,
        const double *bwdS, const double *bwdC, int half, int f0, int f1)
{
    int f = f0;
#if defined(__AVX512F__)
    //! 512 bits: eight bins and their eight mirrors in a step (see the file header).
    {
        const __m512d ONE = _mm512_set1_pd(1.0);
        const __m512d PM = _mm512_setr_pd(1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0);
        const __m512i LO = _mm512_setr_epi64(0, 0, 1, 1, 2, 2, 3, 3);
        const __m512i HI = _mm512_setr_epi64(4, 4, 5, 5, 6, 6, 7, 7);
        for (; f + 8 <= f1 && 2 * (f + 7) < half; f += 8)
        {
            const int m7 = half - f - 7;
            const __m512d a0 = _mm512_loadu_pd(x + 2 * f);         //! F: the bins f .. f+3
            const __m512d a1 = _mm512_loadu_pd(x + 2 * f + 8);     //! f+4 .. f+7
            const __m512d b0 = _mm512_loadu_pd(x + 2 * m7);        //! M: the mirrors of f+7 .. f+4
            const __m512d b1 = _mm512_loadu_pd(x + 2 * m7 + 8);    //! the mirrors of f+3 .. f
            const __m512d s8 = _mm512_loadu_pd(bwdS + f);
            const __m512d c8 = _mm512_loadu_pd(bwdC + f);          //! -cos
            const __m512d r0 = _mm512_shuffle_f64x2(b1, b1, 0x1B); //! M in the order of F
            const __m512d r1 = _mm512_shuffle_f64x2(b0, b0, 0x1B);
            const __m512d t0 = _mm512_fmaddsub_pd(a0, ONE, r0);    //! t = F - conj(M)
            const __m512d t1 = _mm512_fmaddsub_pd(a1, ONE, r1);
            const __m512d e0 = _mm512_fmsubadd_pd(a0, ONE, r0);    //! Ep = F + conj(M)
            const __m512d e1 = _mm512_fmsubadd_pd(a1, ONE, r1);
            const __m512d cy0 = _mm512_fmaddsub_pd(_mm512_permutexvar_pd(LO, s8), t0,
                                    _mm512_mul_pd(_mm512_permutexvar_pd(LO, c8), _mm512_permute_pd(t0, 0x55)));
            const __m512d cy1 = _mm512_fmaddsub_pd(_mm512_permutexvar_pd(HI, s8), t1,
                                    _mm512_mul_pd(_mm512_permutexvar_pd(HI, c8), _mm512_permute_pd(t1, 0x55)));
            _mm512_storeu_pd(o + 2 * f,     _mm512_sub_pd(e0, cy0));
            _mm512_storeu_pd(o + 2 * f + 8, _mm512_sub_pd(e1, cy1));
            const __m512d zm0 = _mm512_fmsubadd_pd(e0, PM, cy0); //! Zhat[m] = conj(Ep + cy)
            const __m512d zm1 = _mm512_fmsubadd_pd(e1, PM, cy1);
            _mm512_storeu_pd(o + 2 * m7,     _mm512_shuffle_f64x2(zm1, zm1, 0x1B));
            _mm512_storeu_pd(o + 2 * m7 + 8, _mm512_shuffle_f64x2(zm0, zm0, 0x1B));
        }
    }
#endif
#if defined(__AVX2__)
    {
        const __m256d CONJ = _mm256_setr_pd(0.0, -0.0, 0.0, -0.0);
        for (; f + 4 <= f1 && 2 * (f + 3) < half; f += 4)
        {
            int m3 = half - f - 3;
            __m256d a0 = _mm256_loadu_pd(x + 2 * f);  //! F
            __m256d a1 = _mm256_loadu_pd(x + 2 * f + 4);
            __m256d b0 = _mm256_loadu_pd(x + 2 * m3); //! M, reversed
            __m256d b1 = _mm256_loadu_pd(x + 2 * m3 + 4);
            __m256d cm0 = _mm256_xor_pd(_mm256_permute2f128_pd(b1, b1, 0x01), CONJ);
            __m256d cm1 = _mm256_xor_pd(_mm256_permute2f128_pd(b0, b0, 0x01), CONJ);
            __m256d t0 = _mm256_sub_pd(a0, cm0);      //! t = F - conj(M)
            __m256d t1 = _mm256_sub_pd(a1, cm1);
            __m256d e0 = _mm256_add_pd(a0, cm0);      //! Ep = F + conj(M)
            __m256d e1 = _mm256_add_pd(a1, cm1);
            /* conj(w) = (sin, -cos) is in the tables. cy = t conj(w) is exactly conj(conj(t) w),
             * so both conjugations are gone from the loop: the same products, the same signs. */
            __m256d s4 = _mm256_loadu_pd(bwdS + f);
            __m256d c4 = _mm256_loadu_pd(bwdC + f);
            __m256d wr0 = _mm256_permute4x64_pd(s4, 0x50);
            __m256d wr1 = _mm256_permute4x64_pd(s4, 0xFA);
            __m256d wi0 = _mm256_permute4x64_pd(c4, 0x50);
            __m256d wi1 = _mm256_permute4x64_pd(c4, 0xFA);
            __m256d ts0 = _mm256_permute_pd(t0, 0x5);
            __m256d ts1 = _mm256_permute_pd(t1, 0x5);
            __m256d cy0 = _mm256_fmaddsub_pd(wr0, t0, _mm256_mul_pd(wi0, ts0));
            __m256d cy1 = _mm256_fmaddsub_pd(wr1, t1, _mm256_mul_pd(wi1, ts1));
            _mm256_storeu_pd(o + 2 * f,     _mm256_sub_pd(e0, cy0));
            _mm256_storeu_pd(o + 2 * f + 4, _mm256_sub_pd(e1, cy1));
            __m256d zm0 = _mm256_xor_pd(_mm256_add_pd(e0, cy0), CONJ);
            __m256d zm1 = _mm256_xor_pd(_mm256_add_pd(e1, cy1), CONJ);
            _mm256_storeu_pd(o + 2 * m3,     _mm256_permute2f128_pd(zm1, zm1, 0x01));
            _mm256_storeu_pd(o + 2 * m3 + 4, _mm256_permute2f128_pd(zm0, zm0, 0x01));
        }
    }
#endif
    for (; f < f1 && 2 * f < half; f++)
    {
        int m = half - f;
        double Fr = x[2 * f], Fi = x[2 * f + 1];
        double Mr = x[2 * m], Mi = x[2 * m + 1];
        double s = bwdS[f], c = -bwdC[f]; //! bwdC holds -cos
        double t1 = Fr - Mr, t2 = Fi + Mi;
        double yr = c * t2 + s * t1, yi = c * t1 - s * t2;
        double Epr = Fr + Mr, Epi = Fi - Mi;
        o[2 * f] = Epr - yr; o[2 * f + 1] = Epi + yi;
        o[2 * m] = Epr + yr; o[2 * m + 1] = yi - Epi;
    }
}

/*! The backward fold: from X (the half spectrum, N/2 + 1 complex values) to Zhat (N/2 complex
 *  values, natural order), scaled by 2, so that the backward complex transform of N/2, which
 *  is not normalized, gives N x. Zhat may be X: in place. The imaginary parts of X[0] and
 *  X[N/2] are never read. No restrict on the data, as in _zr2c_fold_fwd: every C2R in place
 *  calls it with one buffer. */
static void _zr2c_fold_bwd(const double *X_in,
                           double *z_out,
                           const double *bwdS, const double *bwdC,
                           int N, size_t K, size_t xs, size_t zs)
{
    const int half = N / 2;
    for (size_t t = 0; t < K; t++)
    {
        const double *x = X_in + t * xs;
        double *o = z_out + t * zs;
        double X0 = x[0], XN = x[2 * half];
        _zr2c_fold_bwd_pairs(x, o, bwdS, bwdC, half, 1, (half + 1) / 2);
        //! The centre bin: Zhat = 2 conj(X).
        if ((half & 1) == 0)
        {
            int cb = half / 2;
            double cr = x[2 * cb], cim = x[2 * cb + 1];
            o[2 * cb] = 2.0 * cr; o[2 * cb + 1] = -2.0 * cim;
        }
        o[0] = X0 + XN; o[1] = X0 - XN; //! the bins 0 and N/2, from the saved values
    }
}

/* The fold on the threads of the plan, for one transform. After a threaded child, the data lies
 * in the caches of the cores that wrote it, and a serial fold has to pull every line across
 * the cores: the fold then costs several times what it costs alone, and the plan hardly gains
 * from its threads. Cut over the index of the pairs, each worker folds its own range of pairs
 * and their mirrors: separate bins, in place too. The centre and the bins 0 and N/2 are read
 * before the workers start, and written after they join. Whether a plan folds this way is
 * raced, never ruled (il/real/zrp_build.h): fold=mt, on the row of the thread count. */

//! The range of one worker.
typedef struct { const double *in; double *out; const double *S, *C; int half, f0, f1, bwd; } _zr2c_fold_arg_t;
//! Folds the range of one worker.
static void _zr2c_fold_tramp(void *v)
{
    const _zr2c_fold_arg_t *a = (const _zr2c_fold_arg_t *)v;
    if (a->f0 >= a->f1) return;
    if (a->bwd) _zr2c_fold_bwd_pairs(a->in, a->out, a->S, a->C, a->half, a->f0, a->f1);
    else _zr2c_fold_fwd_pairs(a->in, a->out, a->S, a->C, a->half, a->f0, a->f1);
}
//! Folds one transform on T threads, in the direction bwd; T <= 1 folds on the calling thread.
static void _zr2c_fold_mt(const double *in, double *out, const double *S, const double *C,
                          int N, int bwd, int T)
{
    const int half = N / 2, fe = (half + 1) / 2, cb = half / 2;
    const double a0 = in[0], a1 = bwd ? in[2 * half] : in[1];
    const double cr = in[2 * cb], ci = in[2 * cb + 1];
    if (T > THREAD_POOL_MAX_DISPATCH) T = THREAD_POOL_MAX_DISPATCH;
    if (T <= 1)
    {
        if (bwd) _zr2c_fold_bwd_pairs(in, out, S, C, half, 1, fe);
        else _zr2c_fold_fwd_pairs(in, out, S, C, half, 1, fe);
    }
    else
    {
        _zr2c_fold_arg_t a[THREAD_POOL_MAX_DISPATCH];
        //! The cuts fall between whole vector steps.
        const int steps = (fe - 1) / VFFT_ZR2C_FOLD_STEP;
        int t;
        for (t = 0; t < T; t++)
        {
            a[t].in = in; a[t].out = out; a[t].S = S; a[t].C = C; a[t].half = half; a[t].bwd = bwd;
            a[t].f0 = 1 + VFFT_ZR2C_FOLD_STEP * (int)((long)steps * t / T);
            a[t].f1 = t == T - 1 ? fe : 1 + VFFT_ZR2C_FOLD_STEP * (int)((long)steps * (t + 1) / T);
        }
        thread_pool_run(T, _zr2c_fold_tramp, a, sizeof a[0]);
        _vfft_zr2c_fold_mt_count++;
    }
    if ((half & 1) == 0)
    {
        if (bwd) { out[2 * cb] = 2.0 * cr; out[2 * cb + 1] = -2.0 * ci; }
        else     { out[2 * cb] = cr;       out[2 * cb + 1] = -ci; }
    }
    if (bwd) { out[0] = a0 + a1; out[1] = a0 - a1; }
    else     { out[0] = a0 + a1; out[1] = 0.0; out[2 * half] = a0 - a1; out[2 * half + 1] = 0.0; }
}

/*! Builds the permutation of a mixed-radix digit reversal, with the factors in the order given.
 *  It gives iperm[slot] = frequency and perm[frequency] = slot. Which of the two builders
 *  fits a plan has to be found by a check against the reference, and never assumed. No code
 *  of the library calls the two builders, or the two folds below that take a permutation. */
static void _zr2c_perm_dit(const int *factors, int nf, int N, int *perm, int *iperm)
{
    for (int n = 0; n < N; n++)
    {
        int idx = n, rev = 0, rp = 1;
        for (int s = 0; s < nf; s++)
        {
            int R = factors[s];
            rev += (idx % R) * (N / (rp * R));
            idx /= R; rp *= R;
        }
        perm[n] = rev;
    }
    for (int n = 0; n < N; n++) iperm[perm[n]] = n;
}
//! The same, with the factors in the reverse order.
static void _zr2c_perm_dif(const int *factors, int nf, int N, int *perm, int *iperm)
{
    for (int s = 0; s < N; s++)
    {
        int idx = s, rev = 0, rp = 1;
        for (int k = nf - 1; k >= 0; k--)
        {
            int R = factors[k];
            rev += (idx % R) * (N / (rp * R));
            idx /= R; rp *= R;
        }
        iperm[s] = rev;
    }
    for (int s = 0; s < N; s++) perm[iperm[s]] = s;
}

/* The folds for a child that leaves scrambled order. They read or write the scrambled positions
 * directly: one stream in the order of the positions, with the mirror wherever the
 * permutation puts it. So neither a separation of the parts nor a pass that reorders is
 * needed. They take iperm[slot] = frequency and perm[frequency] = slot, inverse to each
 * other; any such pair works. They are scalar on purpose: a scrambled order breaks the
 * contiguous blocks of bins of the folds above, and whether a form with gathers pays is a
 * question for a race. */

/*! Forward: from Zs (scrambled positions, interleaved) to X (the half spectrum, in natural
 *  order). Not in place: the mirrors are read at scattered positions, which an earlier
 *  write could have reached. */
static void _zr2c_fold_fwd_perm(const double *__restrict__ zs_in,
                                double *__restrict__ X_out,
                                const double *affS, const double *affC,
                                const int *iperm, const int *perm,
                                int N, size_t K, size_t zs, size_t xs)
{
    const int half = N / 2;
    for (size_t t = 0; t < K; t++)
    {
        const double *z = zs_in + t * zs;
        double *o = X_out + t * xs;
        //! The bins 0 and N/2: frequency 0 is at the position perm[0].
        {
            int p0 = perm[0];
            double z0r = z[2 * p0], z0i = z[2 * p0 + 1];
            o[0] = z0r + z0i; o[1] = 0.0;
            o[2 * half] = z0r - z0i; o[2 * half + 1] = 0.0;
        }
        for (int p = 0; p < half; p++)
        {
            int f = iperm[p];
            if (f == 0) continue;
            int m = half - f;
            if (f > m) continue; //! its partner did it already
            double Ar = z[2 * p], Ai = z[2 * p + 1];
            if (f == m) { o[2 * f] = Ar; o[2 * f + 1] = -Ai; continue; }
            int q = perm[m];
            double Br = z[2 * q], Bi = z[2 * q + 1];
            double S = affS[f], C = affC[f];
            double t1 = Ar - Br, t2 = Ai + Bi;
            double xr = S * t1 + C * t2, xi = S * t2 - C * t1;
            o[2 * f] = Br + xr; o[2 * f + 1] = xi - Bi;
            o[2 * m] = Ar - xr; o[2 * m + 1] = xi - Ai;
        }
    }
}

/*! Backward: from X (the half spectrum, in natural order) to Zs_hat (scrambled positions,
 *  scaled by 2), for a child whose backward transform takes the scrambled order that its
 *  forward transform leaves. Not in place. */
static void _zr2c_fold_bwd_perm(const double *__restrict__ X_in,
                                double *__restrict__ zs_out,
                                const double *bwdS, const double *bwdC,
                                const int *iperm, const int *perm,
                                int N, size_t K, size_t xs, size_t zs)
{
    const int half = N / 2;
    for (size_t t = 0; t < K; t++)
    {
        const double *x = X_in + t * xs;
        double *o = zs_out + t * zs;
        //! The bins 0 and N/2 go to the position perm[0].
        {
            int p0 = perm[0];
            double X0 = x[0], XN = x[2 * half];
            o[2 * p0] = X0 + XN; o[2 * p0 + 1] = X0 - XN;
        }
        for (int p = 0; p < half; p++)
        {
            int f = iperm[p];
            if (f == 0) continue;
            int m = half - f;
            if (f > m) continue;
            if (f == m)
            {
                o[2 * p] = 2.0 * x[2 * f]; o[2 * p + 1] = -2.0 * x[2 * f + 1];
                continue;
            }
            int q = perm[m];
            double Fr = x[2 * f], Fi = x[2 * f + 1];
            double Mr = x[2 * m], Mi = x[2 * m + 1];
            double s = bwdS[f], c = -bwdC[f]; //! bwdC holds -cos
            double t1 = Fr - Mr, t2 = Fi + Mi;
            double yr = c * t2 + s * t1, yi = c * t1 - s * t2;
            double Epr = Fr + Mr, Epi = Fi - Mi;
            o[2 * p] = Epr - yr; o[2 * p + 1] = Epi + yi;
            o[2 * q] = Epr + yr; o[2 * q + 1] = yi - Epi;
        }
    }
}


/* The folds below are disabled. They are the earlier form, which separates each packed pair
 * into Ar, Ai, Br and Bi, computes on the separated parts, and interleaves again to store.
 * They are kept as a reference for two things that are easy to get wrong when a fold is
 * rewritten: the exact pairing of a bin with its mirror, with the reversal by 0x1B; and what
 * to minimize. That form has twice the shuffles of the form above in a step of 4 bins, and
 * on this family of CPUs all of them go to one port, the unpacks inside a lane included. Its
 * time for a step is the same at every length, which shows a limit of that port, and not of
 * the cache. So the count of all the shuffles is what to minimize, and not the count of the
 * shuffles that cross lanes. */
#if 0
// The forward fold, in the form that separates the parts.
#if defined(__AVX2__)
        for (; 2 * (f + 3) < half; f += 4)
        {
            int m3 = half - f - 3;
            __m256d a0 = _mm256_loadu_pd(z + 2 * f);
            __m256d a1 = _mm256_loadu_pd(z + 2 * f + 4);
            __m256d t0 = _mm256_permute2f128_pd(a0, a1, 0x20);
            __m256d t1 = _mm256_permute2f128_pd(a0, a1, 0x31);
            __m256d Ar = _mm256_unpacklo_pd(t0, t1), Ai = _mm256_unpackhi_pd(t0, t1);
            __m256d b0 = _mm256_loadu_pd(z + 2 * m3);
            __m256d b1 = _mm256_loadu_pd(z + 2 * m3 + 4);
            __m256d u0 = _mm256_permute2f128_pd(b0, b1, 0x20);
            __m256d u1 = _mm256_permute2f128_pd(b0, b1, 0x31);
            __m256d Br = _mm256_permute4x64_pd(_mm256_unpacklo_pd(u0, u1), 0x1B);
            __m256d Bi = _mm256_permute4x64_pd(_mm256_unpackhi_pd(u0, u1), 0x1B);
            __m256d S = _mm256_loadu_pd(affS + f);
            __m256d C = _mm256_loadu_pd(affC + f);
            __m256d t1v = _mm256_sub_pd(Ar, Br), t2v = _mm256_add_pd(Ai, Bi);
            __m256d xr = _mm256_fmadd_pd(S, t1v, _mm256_mul_pd(C, t2v));
            __m256d xi = _mm256_fmsub_pd(S, t2v, _mm256_mul_pd(C, t1v));
            __m256d Xfr = _mm256_add_pd(Br, xr), Xfi = _mm256_sub_pd(xi, Bi);
            __m256d Xmr = _mm256_sub_pd(Ar, xr), Xmi = _mm256_sub_pd(xi, Ai);
            __m256d lo = _mm256_unpacklo_pd(Xfr, Xfi), hi = _mm256_unpackhi_pd(Xfr, Xfi);
            _mm256_storeu_pd(o + 2 * f,     _mm256_permute2f128_pd(lo, hi, 0x20));
            _mm256_storeu_pd(o + 2 * f + 4, _mm256_permute2f128_pd(lo, hi, 0x31));
            __m256d Rr = _mm256_permute4x64_pd(Xmr, 0x1B);
            __m256d Ri = _mm256_permute4x64_pd(Xmi, 0x1B);
            __m256d ml = _mm256_unpacklo_pd(Rr, Ri), mh = _mm256_unpackhi_pd(Rr, Ri);
            _mm256_storeu_pd(o + 2 * m3,     _mm256_permute2f128_pd(ml, mh, 0x20));
            _mm256_storeu_pd(o + 2 * m3 + 4, _mm256_permute2f128_pd(ml, mh, 0x31));
        }
#endif
// The backward fold, in the form that separates the parts.
#if defined(__AVX2__)
        {
            const __m256d one = _mm256_set1_pd(1.0), two = _mm256_set1_pd(2.0);
            for (; 2 * (f + 3) < half; f += 4)
            {
                int m3 = half - f - 3;
                __m256d a0 = _mm256_loadu_pd(x + 2 * f);
                __m256d a1 = _mm256_loadu_pd(x + 2 * f + 4);
                __m256d t0 = _mm256_permute2f128_pd(a0, a1, 0x20);
                __m256d t1 = _mm256_permute2f128_pd(a0, a1, 0x31);
                __m256d Fr = _mm256_unpacklo_pd(t0, t1), Fi = _mm256_unpackhi_pd(t0, t1);
                __m256d b0 = _mm256_loadu_pd(x + 2 * m3);
                __m256d b1 = _mm256_loadu_pd(x + 2 * m3 + 4);
                __m256d u0 = _mm256_permute2f128_pd(b0, b1, 0x20);
                __m256d u1 = _mm256_permute2f128_pd(b0, b1, 0x31);
                __m256d Mr = _mm256_permute4x64_pd(_mm256_unpacklo_pd(u0, u1), 0x1B);
                __m256d Mi = _mm256_permute4x64_pd(_mm256_unpackhi_pd(u0, u1), 0x1B);
                __m256d S = _mm256_loadu_pd(affS + f);
                __m256d C = _mm256_loadu_pd(affC + f);
                __m256d c = _mm256_mul_pd(two, C);         //!< 2 C~
                __m256d s = _mm256_fnmadd_pd(two, S, one); //!< 1 - 2 S~
                __m256d t1v = _mm256_sub_pd(Fr, Mr), t2v = _mm256_add_pd(Fi, Mi);
                __m256d yr = _mm256_fmadd_pd(c, t2v, _mm256_mul_pd(s, t1v));
                __m256d yi = _mm256_fmsub_pd(c, t1v, _mm256_mul_pd(s, t2v));
                __m256d Epr = _mm256_add_pd(Fr, Mr), Epi = _mm256_sub_pd(Fi, Mi);
                __m256d Zfr = _mm256_sub_pd(Epr, yr), Zfi = _mm256_add_pd(Epi, yi);
                __m256d Zmr = _mm256_add_pd(Epr, yr), Zmi = _mm256_sub_pd(yi, Epi);
                __m256d lo = _mm256_unpacklo_pd(Zfr, Zfi), hi = _mm256_unpackhi_pd(Zfr, Zfi);
                _mm256_storeu_pd(o + 2 * f,     _mm256_permute2f128_pd(lo, hi, 0x20));
                _mm256_storeu_pd(o + 2 * f + 4, _mm256_permute2f128_pd(lo, hi, 0x31));
                __m256d Rr = _mm256_permute4x64_pd(Zmr, 0x1B);
                __m256d Ri = _mm256_permute4x64_pd(Zmi, 0x1B);
                __m256d ml = _mm256_unpacklo_pd(Rr, Ri), mh = _mm256_unpackhi_pd(Rr, Ri);
                _mm256_storeu_pd(o + 2 * m3,     _mm256_permute2f128_pd(ml, mh, 0x20));
                _mm256_storeu_pd(o + 2 * m3 + 4, _mm256_permute2f128_pd(ml, mh, 0x31));
            }
        }
#endif
#endif                                                     // the disabled folds

#endif                                                     // VFFT_ZR2C_H
