/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file fft2d_real_il.h
 * @brief Row helpers of the 2D real plans: the moves of data for a row of odd length, and
 *        the product of a row with one complex number.
 *
 * The functions that run the row pass are in il/rank2/il2d_tier.h; this file holds the loops
 * that move the data. A row of even length runs the 1D real engine for each row, or the row
 * plan (il/rank2/il2d_real_plan.h); a row of odd length goes through the helpers below.
 */
#ifndef VFFT_FFT2D_REAL_IL_H
#define VFFT_FFT2D_REAL_IL_H

#include <immintrin.h>
#include <stddef.h>

/* A row of odd length N2 runs as a complex transform. Forward, the real row is promoted to
 * complex, transformed, and the first N2/2 + 1 bins are kept. Backward, the half row is
 * extended to the full Hermitian row of N2, transformed back, and the real parts are taken.
 * It holds for any odd N2: the complex plan serves odd and prime lengths. An odd N2 has no
 * Nyquist bin, so the mirror is exact up to the last bin. */

//! Promotes a real row to complex: z[n] = (x[n], 0).
static inline void _il2d_row_promote(const double *x, double *z, size_t n)
{
    size_t j = 0;
#if defined(__AVX512F__)
    /* Eight reals in a step: one permute spreads each half of the vector to the real lanes,
     * and its mask clears the imaginary lanes. */
    {
        const __m512i lo = _mm512_setr_epi64(0, 0, 1, 1, 2, 2, 3, 3);
        const __m512i hi = _mm512_setr_epi64(4, 4, 5, 5, 6, 6, 7, 7);
        for (; j + 8 <= n; j += 8) {
            const __m512d v = _mm512_loadu_pd(x + j);
            _mm512_storeu_pd(z + 2 * j,     _mm512_maskz_permutexvar_pd(0x55, lo, v));
            _mm512_storeu_pd(z + 2 * j + 8, _mm512_maskz_permutexvar_pd(0x55, hi, v));
        }
    }
#endif
#if defined(__AVX2__)
    /* unpack works inside the 128-bit lanes, so the vector is permuted across the lanes
     * first: [x0 x1 x2 x3] becomes [x0 x2 x1 x3]. Then unpacklo with zero gives
     * (x0, 0, x1, 0), and unpackhi gives (x2, 0, x3, 0). _il2d_row_re below is the mirror:
     * it unpacks first and permutes after. */
    const __m256d zero = _mm256_setzero_pd();
    for (; j + 4 <= n; j += 4) {
        const __m256d v =
            _mm256_permute4x64_pd(_mm256_loadu_pd(x + j), 0xD8);
        _mm256_storeu_pd(z + 2 * j,     _mm256_unpacklo_pd(v, zero));
        _mm256_storeu_pd(z + 2 * j + 4, _mm256_unpackhi_pd(v, zero));
    }
#endif
    for (; j < n; j++) { z[2 * j] = x[j]; z[2 * j + 1] = 0.0; }
}

//! Takes the real parts of a complex row: x[n] = Re z[n].
static inline void _il2d_row_re(const double *z, double *x, size_t n)
{
    size_t j = 0;
#if defined(__AVX512F__)
    //! Eight complex values in a step: one permute of two sources gathers their real lanes.
    {
        const __m512i re = _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14);
        for (; j + 8 <= n; j += 8) {
            const __m512d a = _mm512_loadu_pd(z + 2 * j);
            const __m512d b = _mm512_loadu_pd(z + 2 * j + 8);
            _mm512_storeu_pd(x + j, _mm512_permutex2var_pd(a, re, b));
        }
    }
#endif
#if defined(__AVX2__)
    for (; j + 4 <= n; j += 4) {
        const __m256d a = _mm256_loadu_pd(z + 2 * j);     //! r0 i0 r1 i1
        const __m256d b = _mm256_loadu_pd(z + 2 * j + 4); //! r2 i2 r3 i3
        _mm256_storeu_pd(x + j, _mm256_permute4x64_pd(
            _mm256_unpacklo_pd(a, b), 0xD8));             //! r0 r1 r2 r3
    }
#endif
    for (; j < n; j++) x[j] = z[2 * j];
}

/*! Extends a half row of hp1 bins to the full Hermitian row of n = 2 hp1 - 1 points, n odd:
 *  z[n - j] = conj(z[j]) for j in 1 .. hp1-1. */
static inline void _il2d_row_extend(const double *h, double *z, size_t n,
                                    size_t hp1)
{
    size_t j;
    memcpy(z, h, 2 * hp1 * sizeof(double));
    for (j = 1; j < hp1; j++) {
        z[2 * (n - j)]     =  h[2 * j];
        z[2 * (n - j) + 1] = -h[2 * j + 1];
    }
}

/*! Multiplies a row of n complex values by one complex number: dst[k] = src[k] (cr + i ci).
 *  The column Bluestein uses it for the products with the chirp and with the kernel. */
static inline void _il2d_row_cmul(double *dst, const double *src,
                                  double cr, double ci, size_t n)
{
    size_t k = 0;
#if defined(__AVX512F__)
    //! Four values in a step; the sign of the even lanes is in the constant (-ci, +ci).
    {
        const __m512d vcr = _mm512_set1_pd(cr);
        const __m512d vci = _mm512_setr_pd(-ci, ci, -ci, ci, -ci, ci, -ci, ci);
        for (; k + 4 <= n; k += 4) {
            const __m512d v = _mm512_loadu_pd(src + 2 * k);
            _mm512_storeu_pd(dst + 2 * k, _mm512_fmadd_pd(v, vcr, _mm512_mul_pd(_mm512_permute_pd(v, 0x55), vci)));
        }
    }
#endif
#if defined(__AVX2__)
    /* The even lanes take -ci, so t = [-si ci, +sr ci], and fmadd(v, cr, t) gives
     * (sr cr - si ci, si cr + sr ci). */
    static const __m256d RM = { -0.0, 0.0, -0.0, 0.0 };
    const __m256d vcr = _mm256_set1_pd(cr);
    const __m256d vci = _mm256_set1_pd(ci);
    for (; k + 2 <= n; k += 2) {
        const __m256d v = _mm256_loadu_pd(src + 2 * k);
        const __m256d sw = _mm256_permute_pd(v, 0x5);
        const __m256d tt = _mm256_mul_pd(_mm256_xor_pd(sw, RM), vci);
        _mm256_storeu_pd(dst + 2 * k, _mm256_fmadd_pd(v, vcr, tt));
    }
#endif
    for (; k < n; k++) {
        const double sr = src[2 * k], si = src[2 * k + 1];
        dst[2 * k] = sr * cr - si * ci;
        dst[2 * k + 1] = si * cr + sr * ci;
    }
}

#endif // VFFT_FFT2D_REAL_IL_H
