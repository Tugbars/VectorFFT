/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file tw_exact.h
 * @brief cos and sin of 2 pi p / n, computed from the integers and rounded once.
 *
 * Why. Every table that a create builds takes its cosines and sines from here. A twiddle
 * built as cos(a) and sin(a) of an angle a = 2 pi p / n that was first formed in double
 * carries the rounding of the angle into the value: hundreds of units in the last place
 * where the value is small. And mirror angles, k and n - k, or k and n/2 - k, come out as
 * different doubles. That rounding was most of the error of the transforms: with the tables
 * from here, the median error of the 1D transforms fell by about a third.
 *
 * What it does. vfft_cs2pi_exact(p, n, &c, &s) gives c = cos(2 pi p / n) and
 * s = sin(2 pi p / n) for integers p and n, n > 0:
 * @verbatim
 *   1. p is reduced modulo n, in integers
 *   2. the fraction of a turn, t / (8n) with t = 8p, is folded into [0, 1/8] by exact
 *      comparisons of integers; each fold notes a change of sign, or an exchange of cos
 *      and sin
 *   3. only then is the angle pi t / (4n), at most pi / 4, formed and evaluated
 *   4. the result is rounded once to double, and the noted exchange and signs are applied
 * @endverbatim
 * Mirror angles fold to the same t, so they give the same bits. A caller whose angle has a
 * sign, -2 pi p / n, negates s itself; a caller whose angle is pi m / n passes (m, 2n).
 *
 * The evaluation is in long double (cosl, sinl). With GCC that is the 80-bit format, and
 * the result is the correctly rounded double, near ties apart. Where long double is 64
 * bits, as with the compilers of the MSVC family on Windows, the fold is still exact and
 * the evaluation loses some accuracy; nothing guards against such a build.
 *
 * These functions run in a create only: nothing here is on the path of an execute.
 *
 * The streams of ZTURN-T at powers of two do not come from here: they are expanded from
 * the stored quarter wave (common/math/ztt_qw16384.h). Do not rebuild that table with this
 * function. About a quarter of its entries would move by one unit in the last place, toward
 * the exact sine, and a textbook FFT on such a table is more accurate; but ZTURN-T at
 * powers of two becomes less accurate, and the prime engine, whose convolution runs it,
 * markedly so. The cause is not known.
 */
#ifndef VFFT_TW_EXACT_H
#define VFFT_TW_EXACT_H
#include "common/math/pi.h"

#include <math.h>
#include <stdlib.h>

//! Gives c = cos(2 pi p / n) and s = sin(2 pi p / n), rounded once: see the file header.
static inline void vfft_cs2pi_exact(long long p, long long n, double *c, double *s)
{
    long long t;
    int flip_s = 0, flip_c = 0, swap = 0;
    long double th;
    double cv, sv;

    p %= n;
    if (p < 0) p += n;
    t = 8 * p;                                    //! t / (8n) of a turn, t in [0, 8n)
    if (t > 4 * n) { t = 8 * n - t; flip_s = 1; } //! (1/2, 1): cos is even, sin is odd
    if (t > 2 * n) { t = 4 * n - t; flip_c = 1; } //! (1/4, 1/2]: cos(pi - x) = -cos x
    if (t > n)     { t = 2 * n - t; swap = 1; }   //! (1/8, 1/4]: cos(pi/2 - x) = sin x

    th = VFFT_PI_L * (long double)t / (4.0L * (long double)n);
    cv = (double)cosl(th);
    sv = (double)sinl(th);
    if (swap) { const double tmp = cv; cv = sv; sv = tmp; }
    if (flip_c) cv = -cv;
    if (flip_s) sv = -sv;
    *c = cv;
    *s = sv;
}

/*!
 * @brief Fills the table c[f] = cos(2 pi f / n), s[f] = sin(2 pi f / n) for f below count.
 *
 * Each entry has the bits that vfft_cs2pi_exact(f, n) gives, at the cost of the first
 * eighth of the circle. The fold maps f to t = 8f, folded into [0, n], with an exchange and
 * two signs. Where t is a multiple of 8, which is every f when 4 divides n, the entry is the
 * value at f' = t / 8 <= n / 8 with the same exchange and signs: so only the entries up to
 * n / 8 are evaluated. The other entries, when n = 2 modulo 4, are evaluated directly. For
 * the tables of many entries.
 */
static inline void vfft_cs2pi_table(long long n, long long count, double *c, double *s)
{
    const long long nb = n / 8 + 1;
    double *bc = (double *)malloc(2 * (size_t)nb * sizeof(double)), *bs = bc ? bc + nb : NULL;
    long long f;
    if (!bc)
    {
        for (f = 0; f < count; f++)
            vfft_cs2pi_exact(f, n, &c[f], &s[f]);
        return;
    }
    for (f = 0; f < nb; f++)
        vfft_cs2pi_exact(f, n, &bc[f], &bs[f]); //! t = 8f <= n: no fold
    for (f = 0; f < count; f++)
    {
        long long t = 8 * (f % n);
        int flip_s = 0, flip_c = 0, swap = 0;
        double cv, sv;
        if (t > 4 * n) { t = 8 * n - t; flip_s = 1; }
        if (t > 2 * n) { t = 4 * n - t; flip_c = 1; }
        if (t > n)     { t = 2 * n - t; swap = 1; }
        if (t % 8 != 0)
        {
            vfft_cs2pi_exact(f, n, &c[f], &s[f]);
            continue;
        }
        cv = bc[t / 8];
        sv = bs[t / 8];
        if (swap) { const double tmp = cv; cv = sv; sv = tmp; }
        if (flip_c) cv = -cv;
        if (flip_s) sv = -sv;
        c[f] = cv;
        s[f] = sv;
    }
    free(bc);
}

//! The same fold, with the value kept in long double, for sums that must not round each term.
static inline void vfft_cs2pi_ld(long long p, long long n, long double *c, long double *s)
{
    long long t;
    int flip_s = 0, flip_c = 0, swap = 0;
    long double th, cv, sv;

    p %= n;
    if (p < 0) p += n;
    t = 8 * p;
    if (t > 4 * n) { t = 8 * n - t; flip_s = 1; }
    if (t > 2 * n) { t = 4 * n - t; flip_c = 1; }
    if (t > n)     { t = 2 * n - t; swap = 1; }

    th = VFFT_PI_L * (long double)t / (4.0L * (long double)n);
    cv = cosl(th);
    sv = sinl(th);
    if (swap) { const long double tmp = cv; cv = sv; sv = tmp; }
    if (flip_c) cv = -cv;
    if (flip_s) sv = -sv;
    *c = cv;
    *s = sv;
}

#endif // VFFT_TW_EXACT_H
