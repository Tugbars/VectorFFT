/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file vfft_prec.h
 * @brief The element type of this translation unit: double, or float in the float library.
 *
 * The library is one translation unit, vfft.c. The float library is the same source compiled
 * a second time with VFFT_FLOAT defined (vfftf.c): vfft_real is then float, and so are the
 * kernels, the kernel lists, the twiddle tables and the buffers of the path that it serves.
 * Everything that is not sample data stays double in both: times, tolerances, and the
 * cosines and sines of every table, which are computed in double or long double and rounded
 * once when they are stored.
 *
 * The float library serves complex transforms, interleaved: of rank 1 at the lengths without a
 * prime factor above 19, and of rank 2 to 7 where every extent is a power of two
 * (include/vfftf.h). Its front door refuses the rest.
 */
#ifndef VFFT_PREC_H
#define VFFT_PREC_H

#include <stddef.h>
#include <stdint.h>

#ifdef VFFT_FLOAT
typedef float vfft_real;
#define VFFT_PREC_TAG "f32"
#include <immintrin.h>
/*! Turns 2 x 2 complex floats: from the rows sa = [x0, x1] and sb = [y0, y1] to
 *  dlo = [x0, y0] and dhi = [x1, y1], with one 128-bit register for each row. This and the
 *  two functions after it are the float forms of moves that the library writes by hand; a
 *  complex value is 64 bits here. The double forms stand where they are used. */
static inline void vfftf__turn2(float *dlo, float *dhi, const float *sa, const float *sb)
{
    const __m128 a = _mm_loadu_ps(sa), b = _mm_loadu_ps(sb);
    _mm_storeu_ps(dlo, _mm_movelh_ps(a, b));
    _mm_storeu_ps(dhi, _mm_movehl_ps(b, a));
}
//! Copies one complex float.
static inline void vfftf__cx1(float *d, const float *s)
{
    d[0] = s[0];
    d[1] = s[1];
}
/*! Copies n floats, n even: whole 256-bit vectors, then one complex value at a time. With nt
 *  set and both pointers aligned to 32 bytes the stores bypass the cache; the caller then
 *  issues the store fence. */
static inline void vfftf__copy(float *d, const float *s, size_t n, int nt)
{
    size_t q = 0;
    if (nt && (((uintptr_t)d | (uintptr_t)s) & 31) == 0)
        for (; q + 8 <= n; q += 8) _mm256_stream_ps(d + q, _mm256_load_ps(s + q));
    else
        for (; q + 8 <= n; q += 8) _mm256_storeu_ps(d + q, _mm256_loadu_ps(s + q));
    for (; q < n; q += 2) vfftf__cx1(d + q, s + q);
}
#else
typedef double vfft_real;
#define VFFT_PREC_TAG "f64"
#endif

//! The bytes of one complex number: 16 in double, 8 in float. The planning rules are in bytes.
#define VFFT_CX_BYTES ((long)(2 * sizeof(vfft_real)))

/*! How far two plans of one transform may differ, as a part of the largest output, before a check
 *  calls one of them wrong. Two right plans differ by their rounding, a few units in the last
 *  place of the largest value; a kernel in the wrong place differs in the first digits. The
 *  limit lies far from both. */
#ifdef VFFT_FLOAT
#define VFFT_SAME_TOL 1e-5
#else
#define VFFT_SAME_TOL 1e-10
#endif

#endif // VFFT_PREC_H
