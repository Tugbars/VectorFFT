/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file transpose.h
 * @brief A transpose out of place for split-complex data in double: N1 x N2 into N2 x N1,
 *        with the kernel and the tile chosen by the size of the working set.
 *
 * No engine of the library includes this file at present. It is kept as a tool.
 *
 * The kernels. The two larger ones write whole cache lines of the destination: 64 bytes for
 * each row of a tile.
 * @verbatim
 *   4 x 4, AVX2      unpack and permute2f128. For a working set inside the L1, where the
 *                    fixed cost of a larger kernel is more than its gain, and for what is
 *                    left of the rows and the columns.
 *   8 x 4, AVX2      two 4 x 4 transposes, one above the other, whose outputs lie side by
 *                    side in the rows of the destination: two adjacent stores of 32 bytes
 *                    fill one line. 8 of the 16 registers are live at the peak.
 *   8 x 8, AVX-512   three stages of shuffles: unpack_pd, permutex2var_pd, shuffle_f64x2.
 *                    Each row of the destination is one line, written by one store: 8
 *                    loads, 24 shuffles and 8 stores for 64 elements. About 16 of the 32
 *                    registers are live at the peak.
 * @endverbatim
 * The choice is by the bytes of the working set against the L1 and the L2 of this CPU
 * (common/support/cpu_cache.h). Each regime is a recursion that halves the longer side down
 * to a base tile:
 * @verbatim
 *   inside the L1   the 4 x 4 kernel, base tile 16
 *   inside the L2   the 8 x 4 kernel, or the 8 x 8 kernel with AVX-512; base tile 32
 *   above the L2    the same kernel; base tile 32 with AVX2 and 64 with AVX-512
 * @endverbatim
 * A shape with one short side takes a path of its own (_tp_skinny_8x4).
 *
 * The transpose of a pair of planes runs the recursion of one plane twice, once for the real
 * plane and once for the imaginary one: two independent chains that the CPU overlaps. One
 * kernel for both planes would double the live registers, and with AVX2 it spills.
 *
 * What does not pay, so that it is not tried again:
 * @verbatim
 *   non-temporal stores in the 4 x 4 kernel   far slower when the destination is in cache
 *   prefetching the rows of the source        no gain, or a loss
 *   one kernel for both planes, with AVX2     16 registers are not enough: it spills
 *   a base tile of 48 or 64 with AVX2         slower at small sizes
 * @endverbatim
 */
#ifndef VFFT_COMMON_TRANSPOSE_H
#define VFFT_COMMON_TRANSPOSE_H

#include "build_isa.h" // VFFT_BUILD_ISA_AVX512: the instruction set of the build
#include <stddef.h>
#include <string.h>

#if defined(__AVX2__) || defined(__AVX512F__)
#include <immintrin.h>
#endif

/* The two cache sizes, in bytes. They come from cpu_cache.h, which reports what this CPU
 * has: constants of 32 KB and 1 MB would be wrong by a factor of 1.5 to 2 on a CPU with 48 KB
 * and 2 MB. There is no #ifndef default here, because in a build of one translation unit a
 * second definition would win without a word. -DTP_L1_BYTES and -DTP_L2_BYTES still replace
 * the values, for a cross build to a named target. */
#include "../support/cpu_cache.h"
#ifdef TP_L1_BYTES
#define _TP_L1B ((size_t)(TP_L1_BYTES))
#else
#define _TP_L1B ((size_t)vfft_cpu_l1d_bytes())
#endif
#ifdef TP_L2_BYTES
#define _TP_L2B ((size_t)(TP_L2_BYTES))
#else
#define _TP_L2B ((size_t)vfft_cpu_l2_bytes())
#endif

/* The base tiles. The 8 x 8 kernel moves 64 doubles in a step, so the fixed cost of a tile
 * is spread over more work and a larger tile pays: above the L2, a base of 64 is a few
 * percent faster than 32 with AVX-512. With AVX2 it is slower at small sizes: 32 stays. */
#define TP_BASE_SMALL 16  //!< inside the L1: the 4 x 4 kernel
#define TP_BASE_MEDIUM 32 //!< inside the L2: the 8 x 4 or the 8 x 8 kernel
#if defined(VFFT_BUILD_ISA_AVX512)
#define TP_BASE_LARGE 64 //!< above the L2, with AVX-512
#else
#define TP_BASE_LARGE 32 //!< above the L2, with AVX2: as inside the L2
#endif

/*!
 * @name The kernels
 * @{
 */

#if defined(__AVX2__) || defined(__AVX512F__)
/*! The 4 x 4 kernel: unpack, then permute2f128. src and dst are the corners of the block and
 *  of its transpose; lds and ldd are the distances between two rows, in doubles. */
__attribute__((target("avx2,fma"))) static inline void _t4x4(const double *__restrict__ src, size_t lds,
                                                             double *__restrict__ dst, size_t ldd)
{
    __m256d r0 = _mm256_loadu_pd(src);
    __m256d r1 = _mm256_loadu_pd(src + lds);
    __m256d r2 = _mm256_loadu_pd(src + 2 * lds);
    __m256d r3 = _mm256_loadu_pd(src + 3 * lds);

    __m256d t0 = _mm256_unpacklo_pd(r0, r1);
    __m256d t1 = _mm256_unpackhi_pd(r0, r1);
    __m256d t2 = _mm256_unpacklo_pd(r2, r3);
    __m256d t3 = _mm256_unpackhi_pd(r2, r3);

    _mm256_storeu_pd(dst, _mm256_permute2f128_pd(t0, t2, 0x20));
    _mm256_storeu_pd(dst + ldd, _mm256_permute2f128_pd(t1, t3, 0x20));
    _mm256_storeu_pd(dst + 2 * ldd, _mm256_permute2f128_pd(t0, t2, 0x31));
    _mm256_storeu_pd(dst + 3 * ldd, _mm256_permute2f128_pd(t1, t3, 0x31));
}

/*! The 8 x 4 kernel: two 4 x 4 transposes, one above the other. Their outputs are written
 *  side by side: each row of the destination gets two adjacent stores, one cache line. */
__attribute__((target("avx2,fma"))) static inline void _t8x4(const double *__restrict__ src, size_t lds,
                                                             double *__restrict__ dst, size_t ldd)
{
    __m256d r0 = _mm256_loadu_pd(src + 0 * lds);
    __m256d r1 = _mm256_loadu_pd(src + 1 * lds);
    __m256d r2 = _mm256_loadu_pd(src + 2 * lds);
    __m256d r3 = _mm256_loadu_pd(src + 3 * lds);
    __m256d r4 = _mm256_loadu_pd(src + 4 * lds);
    __m256d r5 = _mm256_loadu_pd(src + 5 * lds);
    __m256d r6 = _mm256_loadu_pd(src + 6 * lds);
    __m256d r7 = _mm256_loadu_pd(src + 7 * lds);

    __m256d ta = _mm256_unpacklo_pd(r0, r1);
    __m256d tb = _mm256_unpackhi_pd(r0, r1);
    __m256d tc = _mm256_unpacklo_pd(r2, r3);
    __m256d td = _mm256_unpackhi_pd(r2, r3);
    __m256d o0L = _mm256_permute2f128_pd(ta, tc, 0x20);
    __m256d o1L = _mm256_permute2f128_pd(tb, td, 0x20);
    __m256d o2L = _mm256_permute2f128_pd(ta, tc, 0x31);
    __m256d o3L = _mm256_permute2f128_pd(tb, td, 0x31);

    __m256d te = _mm256_unpacklo_pd(r4, r5);
    __m256d tf = _mm256_unpackhi_pd(r4, r5);
    __m256d tg = _mm256_unpacklo_pd(r6, r7);
    __m256d th = _mm256_unpackhi_pd(r6, r7);
    __m256d o0H = _mm256_permute2f128_pd(te, tg, 0x20);
    __m256d o1H = _mm256_permute2f128_pd(tf, th, 0x20);
    __m256d o2H = _mm256_permute2f128_pd(te, tg, 0x31);
    __m256d o3H = _mm256_permute2f128_pd(tf, th, 0x31);

    _mm256_storeu_pd(dst + 0 * ldd + 0, o0L);
    _mm256_storeu_pd(dst + 0 * ldd + 4, o0H);
    _mm256_storeu_pd(dst + 1 * ldd + 0, o1L);
    _mm256_storeu_pd(dst + 1 * ldd + 4, o1H);
    _mm256_storeu_pd(dst + 2 * ldd + 0, o2L);
    _mm256_storeu_pd(dst + 2 * ldd + 4, o2H);
    _mm256_storeu_pd(dst + 3 * ldd + 0, o3L);
    _mm256_storeu_pd(dst + 3 * ldd + 4, o3H);
}
#endif // AVX2

#if defined(VFFT_BUILD_ISA_AVX512)
/*! The 8 x 8 kernel, in three stages of 8 instructions each:
 * @verbatim
 *   1   unpack_pd inside the 128-bit lanes
 *   2   permutex2var_pd joins pairs of rows into groups of four rows, in the order that
 *       lets stage 3 be one shuffle_f64x2
 *   3   shuffle_f64x2 joins the group of rows 0-3 with the group of rows 4-7 into the rows
 *       of the result
 * @endverbatim
 *  Each store is one cache line. About 16 of the 32 registers are live at the peak. */
__attribute__((target("avx512f"))) static inline void _t8x8(const double *__restrict__ src, size_t lds,
                                                            double *__restrict__ dst, size_t ldd)
{
    __m512d r0 = _mm512_loadu_pd(src + 0 * lds);
    __m512d r1 = _mm512_loadu_pd(src + 1 * lds);
    __m512d r2 = _mm512_loadu_pd(src + 2 * lds);
    __m512d r3 = _mm512_loadu_pd(src + 3 * lds);
    __m512d r4 = _mm512_loadu_pd(src + 4 * lds);
    __m512d r5 = _mm512_loadu_pd(src + 5 * lds);
    __m512d r6 = _mm512_loadu_pd(src + 6 * lds);
    __m512d r7 = _mm512_loadu_pd(src + 7 * lds);

    //! Stage 1: unpack inside the 128-bit lanes.
    __m512d t0 = _mm512_unpacklo_pd(r0, r1);
    __m512d t1 = _mm512_unpackhi_pd(r0, r1);
    __m512d t2 = _mm512_unpacklo_pd(r2, r3);
    __m512d t3 = _mm512_unpackhi_pd(r2, r3);
    __m512d t4 = _mm512_unpacklo_pd(r4, r5);
    __m512d t5 = _mm512_unpackhi_pd(r4, r5);
    __m512d t6 = _mm512_unpacklo_pd(r6, r7);
    __m512d t7 = _mm512_unpackhi_pd(r6, r7);

    //! Stage 2. idx_lo takes the even columns across the lanes, and idx_hi the odd ones.
    const __m512i idx_lo = _mm512_set_epi64(13, 12, 5, 4, 9, 8, 1, 0);
    const __m512i idx_hi = _mm512_set_epi64(15, 14, 7, 6, 11, 10, 3, 2);

    __m512d x0 = _mm512_permutex2var_pd(t0, idx_lo, t2);
    __m512d x1 = _mm512_permutex2var_pd(t1, idx_lo, t3);
    __m512d x2 = _mm512_permutex2var_pd(t0, idx_hi, t2);
    __m512d x3 = _mm512_permutex2var_pd(t1, idx_hi, t3);
    __m512d x4 = _mm512_permutex2var_pd(t4, idx_lo, t6);
    __m512d x5 = _mm512_permutex2var_pd(t5, idx_lo, t7);
    __m512d x6 = _mm512_permutex2var_pd(t4, idx_hi, t6);
    __m512d x7 = _mm512_permutex2var_pd(t5, idx_hi, t7);

    //! Stage 3: the groups of four rows are joined.
    __m512d o0 = _mm512_shuffle_f64x2(x0, x4, 0x44);
    __m512d o1 = _mm512_shuffle_f64x2(x1, x5, 0x44);
    __m512d o2 = _mm512_shuffle_f64x2(x2, x6, 0x44);
    __m512d o3 = _mm512_shuffle_f64x2(x3, x7, 0x44);
    __m512d o4 = _mm512_shuffle_f64x2(x0, x4, 0xEE);
    __m512d o5 = _mm512_shuffle_f64x2(x1, x5, 0xEE);
    __m512d o6 = _mm512_shuffle_f64x2(x2, x6, 0xEE);
    __m512d o7 = _mm512_shuffle_f64x2(x3, x7, 0xEE);

    _mm512_storeu_pd(dst + 0 * ldd, o0);
    _mm512_storeu_pd(dst + 1 * ldd, o1);
    _mm512_storeu_pd(dst + 2 * ldd, o2);
    _mm512_storeu_pd(dst + 3 * ldd, o3);
    _mm512_storeu_pd(dst + 4 * ldd, o4);
    _mm512_storeu_pd(dst + 5 * ldd, o5);
    _mm512_storeu_pd(dst + 6 * ldd, o6);
    _mm512_storeu_pd(dst + 7 * ldd, o7);
}
#endif // AVX-512

//! @}

/*!
 * @name The base tiles
 * @{
 */

//! Transposes a tile of rows x cols with the 4 x 4 kernel, and its edges one element at a time.
static void _base_A(const double *__restrict__ src, size_t lds,
                    double *__restrict__ dst, size_t ldd,
                    size_t rows, size_t cols)
{
    size_t ii = 0;
#if defined(__AVX2__) || defined(__AVX512F__)
    for (; ii + 4 <= rows; ii += 4)
    {
        size_t jj = 0;
        for (; jj + 4 <= cols; jj += 4)
            _t4x4(src + ii * lds + jj, lds, dst + jj * ldd + ii, ldd);
        for (size_t j2 = jj; j2 < cols; j2++)
            for (size_t i2 = ii; i2 < ii + 4; i2++)
                dst[j2 * ldd + i2] = src[i2 * lds + j2];
    }
#endif
    for (size_t i2 = ii; i2 < rows; i2++)
        for (size_t j2 = 0; j2 < cols; j2++)
            dst[j2 * ldd + i2] = src[i2 * lds + j2];
}

/*! Transposes a tile of rows x cols with the kernels that fill a line:
 * @verbatim
 *   AVX-512   steps of 8 x 8; 8 x 4 for 4 to 7 columns left; 4 x 4 for 4 to 7 rows left
 *   AVX2      steps of 8 x 4; 4 x 4 for 4 to 7 rows left
 * @endverbatim
 *  What is left after that goes one element at a time. */
static void _base_B(const double *__restrict__ src, size_t lds,
                    double *__restrict__ dst, size_t ldd,
                    size_t rows, size_t cols)
{
    size_t ii = 0;

#if defined(VFFT_BUILD_ISA_AVX512)
    //! The steps of 8 x 8.
    for (; ii + 8 <= rows; ii += 8)
    {
        size_t jj = 0;
        for (; jj + 8 <= cols; jj += 8)
            _t8x8(src + ii * lds + jj, lds, dst + jj * ldd + ii, ldd);
        //! 4 to 7 columns are left: the 8 x 4 kernel.
        for (; jj + 4 <= cols; jj += 4)
            _t8x4(src + ii * lds + jj, lds, dst + jj * ldd + ii, ldd);
        //! The last columns, one element at a time.
        for (size_t j2 = jj; j2 < cols; j2++)
            for (size_t i2 = ii; i2 < ii + 8; i2++)
                dst[j2 * ldd + i2] = src[i2 * lds + j2];
    }
#elif defined(__AVX2__)
    //! The steps of 8 x 4.
    for (; ii + 8 <= rows; ii += 8)
    {
        size_t jj = 0;
        for (; jj + 4 <= cols; jj += 4)
            _t8x4(src + ii * lds + jj, lds, dst + jj * ldd + ii, ldd);
        for (size_t j2 = jj; j2 < cols; j2++)
            for (size_t i2 = ii; i2 < ii + 8; i2++)
                dst[j2 * ldd + i2] = src[i2 * lds + j2];
    }
#endif

#if defined(__AVX2__) || defined(__AVX512F__)
    //! 4 to 7 rows are left: the 4 x 4 kernel.
    for (; ii + 4 <= rows; ii += 4)
    {
        size_t jj = 0;
        for (; jj + 4 <= cols; jj += 4)
            _t4x4(src + ii * lds + jj, lds, dst + jj * ldd + ii, ldd);
        for (size_t j2 = jj; j2 < cols; j2++)
            for (size_t i2 = ii; i2 < ii + 4; i2++)
                dst[j2 * ldd + i2] = src[i2 * lds + j2];
    }
#endif

    //! The last rows, one element at a time.
    for (size_t i2 = ii; i2 < rows; i2++)
        for (size_t j2 = 0; j2 < cols; j2++)
            dst[j2 * ldd + i2] = src[i2 * lds + j2];
}

//! @}

/*!
 * @name The recursion
 * @{
 */

/* Defines _rec_NAME: it halves the longer side until both sides are at most BASE, and gives
 * each tile to BASEFN. The order of the tiles follows from the halving alone: no cache size
 * enters the recursion itself. */
#define _TP_DEFINE_REC(NAME, BASE, BASEFN)                                       \
    static void _rec_##NAME(const double *__restrict__ src, size_t lds,          \
                            double *__restrict__ dst, size_t ldd,                \
                            size_t rows, size_t cols)                            \
    {                                                                            \
        if (rows <= (BASE) && cols <= (BASE))                                    \
        {                                                                        \
            BASEFN(src, lds, dst, ldd, rows, cols);                              \
            return;                                                              \
        }                                                                        \
        if (rows >= cols)                                                        \
        {                                                                        \
            size_t mid = rows / 2;                                               \
            _rec_##NAME(src, lds, dst, ldd, mid, cols);                          \
            _rec_##NAME(src + mid * lds, lds, dst + mid, ldd, rows - mid, cols); \
        }                                                                        \
        else                                                                     \
        {                                                                        \
            size_t mid = cols / 2;                                               \
            _rec_##NAME(src, lds, dst, ldd, rows, mid);                          \
            _rec_##NAME(src + mid, lds, dst + mid * ldd, ldd, rows, cols - mid); \
        }                                                                        \
    }

_TP_DEFINE_REC(small, TP_BASE_SMALL, _base_A)
_TP_DEFINE_REC(medium, TP_BASE_MEDIUM, _base_B)
_TP_DEFINE_REC(large, TP_BASE_LARGE, _base_B)

//! @}

/*!
 * @name The transposes
 * @{
 */

#if defined(__AVX2__) || defined(__AVX512F__)
/*! The path for a shape with one short side. The tiles of the recursion are made for panels
 *  that are near square. Where one side is at most 8, a plain sweep in blocks of 8 x 4 is
 *  clearly faster while the working set is inside the L1; past the L1 the recursion wins
 *  again. So the condition in vfft_transpose is on the shape and on the size. Only a shape
 *  that the 8 x 4 grid divides exactly comes here: R a multiple of 8, and C of 4. */
static void _tp_skinny_8x4(const double *__restrict__ src, size_t ld_src,
                           double *__restrict__ dst, size_t ld_dst,
                           size_t R, size_t C)
{
    for (size_t r = 0; r < R; r += 8)
        for (size_t c = 0; c < C; c += 4) {
            const double *sp = src + r * ld_src + c;
            __m256d a0=_mm256_loadu_pd(sp),          a1=_mm256_loadu_pd(sp+ld_src),
                    a2=_mm256_loadu_pd(sp+2*ld_src), a3=_mm256_loadu_pd(sp+3*ld_src),
                    a4=_mm256_loadu_pd(sp+4*ld_src), a5=_mm256_loadu_pd(sp+5*ld_src),
                    a6=_mm256_loadu_pd(sp+6*ld_src), a7=_mm256_loadu_pd(sp+7*ld_src);
            __m256d t0=_mm256_unpacklo_pd(a0,a1), t1=_mm256_unpackhi_pd(a0,a1);
            __m256d t2=_mm256_unpacklo_pd(a2,a3), t3=_mm256_unpackhi_pd(a2,a3);
            __m256d t4=_mm256_unpacklo_pd(a4,a5), t5=_mm256_unpackhi_pd(a4,a5);
            __m256d t6=_mm256_unpacklo_pd(a6,a7), t7=_mm256_unpackhi_pd(a6,a7);
            __m256d r0=_mm256_permute2f128_pd(t0,t2,0x20), r1=_mm256_permute2f128_pd(t1,t3,0x20);
            __m256d r2=_mm256_permute2f128_pd(t0,t2,0x31), r3=_mm256_permute2f128_pd(t1,t3,0x31);
            __m256d r4=_mm256_permute2f128_pd(t4,t6,0x20), r5=_mm256_permute2f128_pd(t5,t7,0x20);
            __m256d r6=_mm256_permute2f128_pd(t4,t6,0x31), r7=_mm256_permute2f128_pd(t5,t7,0x31);
            double *dp = dst + c * ld_dst + r;
            _mm256_storeu_pd(dp, r0);            _mm256_storeu_pd(dp+4, r4);
            _mm256_storeu_pd(dp+ld_dst, r1);     _mm256_storeu_pd(dp+ld_dst+4, r5);
            _mm256_storeu_pd(dp+2*ld_dst, r2);   _mm256_storeu_pd(dp+2*ld_dst+4, r6);
            _mm256_storeu_pd(dp+3*ld_dst, r3);   _mm256_storeu_pd(dp+3*ld_dst+4, r7);
        }
}
#endif

/*!
 * @brief Transposes src, N1 x N2, into dst, N2 x N1. The two must not overlap.
 *
 * @param src     the source: N1 rows of N2 doubles
 * @param ld_src  the distance between two rows of src, in doubles
 * @param dst     the destination: N2 rows of N1 doubles
 * @param ld_dst  the distance between two rows of dst, in doubles
 * @param N1      the rows of the source
 * @param N2      the columns of the source
 */
static void vfft_transpose(
    const double *__restrict__ src, size_t ld_src,
    double *__restrict__ dst, size_t ld_dst,
    size_t N1, size_t N2)
{
    size_t ws = 2 * N1 * N2 * sizeof(double); //! the working set: the source and the destination
#if defined(__AVX2__) || defined(__AVX512F__)
    if ((N1 <= 8 || N2 <= 8) && ws <= _TP_L1B
        && (N1 % 8) == 0 && (N2 % 4) == 0) {
        _tp_skinny_8x4(src, ld_src, dst, ld_dst, N1, N2);
        return;
    }
#endif
    if (ws <= _TP_L1B)
        _rec_small(src, ld_src, dst, ld_dst, N1, N2);
    else if (ws <= _TP_L2B)
        _rec_medium(src, ld_src, dst, ld_dst, N1, N2);
    else
        _rec_large(src, ld_src, dst, ld_dst, N1, N2);
}

/*!
 * @brief Transposes a split-complex matrix: the planes (src_re, src_im), N1 x N2, into
 *        (dst_re, dst_im), N2 x N1.
 *
 * The recursion of one plane runs twice. The regime is chosen by the bytes of all four
 * planes.
 *
 * @param src_re  the real plane of the source
 * @param src_im  the imaginary plane of the source
 * @param dst_re  the real plane of the destination
 * @param dst_im  the imaginary plane of the destination
 * @param ld_src  the distance between two rows of a source plane, in doubles
 * @param ld_dst  the distance between two rows of a destination plane, in doubles
 * @param N1      the rows of the source
 * @param N2      the columns of the source
 */
static void vfft_transpose_pair(
    const double *__restrict__ src_re, const double *__restrict__ src_im,
    double *__restrict__ dst_re, double *__restrict__ dst_im,
    size_t ld_src, size_t ld_dst,
    size_t N1, size_t N2)
{
    size_t ws = 4 * N1 * N2 * sizeof(double);
    void (*rec)(const double *, size_t, double *, size_t, size_t, size_t);
    if (ws <= _TP_L1B)
        rec = _rec_small;
    else if (ws <= _TP_L2B)
        rec = _rec_medium;
    else
        rec = _rec_large;

    rec(src_re, ld_src, dst_re, ld_dst, N1, N2);
    rec(src_im, ld_src, dst_im, ld_dst, N1, N2);
}

//! @}

/*!
 * @name The transpose with a twiddle
 * @{
 */

/*! The base tile of the transpose with a twiddle: each element is multiplied by its twiddle
 *  and written transposed. The products decide the cost here, 4 for each element, so the
 *  kernel of the transpose matters less: it is the 4 x 4 AVX2 kernel for every instruction
 *  set, and there is no 8 x 8 kernel with a twiddle. i0 and j0 are the place of the tile in
 *  the matrix, which the index of the twiddle needs. */
static void _twiddle_transpose_base(
    const double *__restrict__ src_re, const double *__restrict__ src_im,
    double *__restrict__ dst_re, double *__restrict__ dst_im,
    const double *__restrict__ tw_re, const double *__restrict__ tw_im,
    size_t ld_src, size_t ld_dst, size_t ld_tw,
    size_t i0, size_t j0, size_t rows, size_t cols)
{
    size_t ii = 0;
#if defined(__AVX2__) || defined(__AVX512F__)
    for (; ii + 4 <= rows; ii += 4)
    {
        size_t jj = 0;
        for (; jj + 4 <= cols; jj += 4)
        {
            __m256d yr0, yr1, yr2, yr3, yi0, yi1, yi2, yi3;

//! Row row_off of the block times its twiddles: (xr + i xi)(wr + i wi).
#define TWIDDLE_ROW(R, row_off)                                  \
    do                                                           \
    {                                                            \
        size_t ri = i0 + ii + (row_off);                         \
        size_t cj = j0 + jj;                                     \
        __m256d xr = _mm256_loadu_pd(src_re + ri * ld_src + cj); \
        __m256d xi = _mm256_loadu_pd(src_im + ri * ld_src + cj); \
        __m256d wr = _mm256_loadu_pd(tw_re + ri * ld_tw + cj);   \
        __m256d wi = _mm256_loadu_pd(tw_im + ri * ld_tw + cj);   \
        yr##R = _mm256_fmsub_pd(xr, wr, _mm256_mul_pd(xi, wi));  \
        yi##R = _mm256_fmadd_pd(xr, wi, _mm256_mul_pd(xi, wr));  \
    } while (0)

            TWIDDLE_ROW(0, 0);
            TWIDDLE_ROW(1, 1);
            TWIDDLE_ROW(2, 2);
            TWIDDLE_ROW(3, 3);
#undef TWIDDLE_ROW

            __m256d rt0 = _mm256_unpacklo_pd(yr0, yr1);
            __m256d it0 = _mm256_unpacklo_pd(yi0, yi1);
            __m256d rt1 = _mm256_unpackhi_pd(yr0, yr1);
            __m256d it1 = _mm256_unpackhi_pd(yi0, yi1);
            __m256d rt2 = _mm256_unpacklo_pd(yr2, yr3);
            __m256d it2 = _mm256_unpacklo_pd(yi2, yi3);
            __m256d rt3 = _mm256_unpackhi_pd(yr2, yr3);
            __m256d it3 = _mm256_unpackhi_pd(yi2, yi3);

            double *qr = dst_re + (j0 + jj) * ld_dst + (i0 + ii);
            double *qi = dst_im + (j0 + jj) * ld_dst + (i0 + ii);
            _mm256_storeu_pd(qr, _mm256_permute2f128_pd(rt0, rt2, 0x20));
            _mm256_storeu_pd(qi, _mm256_permute2f128_pd(it0, it2, 0x20));
            _mm256_storeu_pd(qr + ld_dst, _mm256_permute2f128_pd(rt1, rt3, 0x20));
            _mm256_storeu_pd(qi + ld_dst, _mm256_permute2f128_pd(it1, it3, 0x20));
            _mm256_storeu_pd(qr + 2 * ld_dst, _mm256_permute2f128_pd(rt0, rt2, 0x31));
            _mm256_storeu_pd(qi + 2 * ld_dst, _mm256_permute2f128_pd(it0, it2, 0x31));
            _mm256_storeu_pd(qr + 3 * ld_dst, _mm256_permute2f128_pd(rt1, rt3, 0x31));
            _mm256_storeu_pd(qi + 3 * ld_dst, _mm256_permute2f128_pd(it1, it3, 0x31));
        }
        for (size_t j2 = jj; j2 < cols; j2++)
        {
            for (size_t i2 = ii; i2 < ii + 4; i2++)
            {
                size_t ri = i0 + i2, cj = j0 + j2;
                double xr = src_re[ri * ld_src + cj];
                double xi = src_im[ri * ld_src + cj];
                double wr = tw_re[ri * ld_tw + cj];
                double wi = tw_im[ri * ld_tw + cj];
                dst_re[cj * ld_dst + ri] = xr * wr - xi * wi;
                dst_im[cj * ld_dst + ri] = xr * wi + xi * wr;
            }
        }
    }
#endif
    for (size_t i2 = ii; i2 < rows; i2++)
    {
        size_t ri = i0 + i2;
        for (size_t j2 = 0; j2 < cols; j2++)
        {
            size_t cj = j0 + j2;
            double xr = src_re[ri * ld_src + cj];
            double xi = src_im[ri * ld_src + cj];
            double wr = tw_re[ri * ld_tw + cj];
            double wi = tw_im[ri * ld_tw + cj];
            dst_re[cj * ld_dst + ri] = xr * wr - xi * wi;
            dst_im[cj * ld_dst + ri] = xr * wi + xi * wr;
        }
    }
}

//! The recursion of the transpose with a twiddle: the longer side is halved down to TP_BASE_LARGE.
static void _twiddle_transpose_rec(
    const double *__restrict__ src_re, const double *__restrict__ src_im,
    double *__restrict__ dst_re, double *__restrict__ dst_im,
    const double *__restrict__ tw_re, const double *__restrict__ tw_im,
    size_t ld_src, size_t ld_dst, size_t ld_tw,
    size_t i0, size_t j0, size_t rows, size_t cols)
{
    if (rows <= TP_BASE_LARGE && cols <= TP_BASE_LARGE)
    {
        _twiddle_transpose_base(src_re, src_im, dst_re, dst_im,
                                tw_re, tw_im, ld_src, ld_dst, ld_tw,
                                i0, j0, rows, cols);
        return;
    }
    if (rows >= cols)
    {
        size_t mid = rows / 2;
        _twiddle_transpose_rec(src_re, src_im, dst_re, dst_im,
                               tw_re, tw_im, ld_src, ld_dst, ld_tw,
                               i0, j0, mid, cols);
        _twiddle_transpose_rec(src_re, src_im, dst_re, dst_im,
                               tw_re, tw_im, ld_src, ld_dst, ld_tw,
                               i0 + mid, j0, rows - mid, cols);
    }
    else
    {
        size_t mid = cols / 2;
        _twiddle_transpose_rec(src_re, src_im, dst_re, dst_im,
                               tw_re, tw_im, ld_src, ld_dst, ld_tw,
                               i0, j0, rows, mid);
        _twiddle_transpose_rec(src_re, src_im, dst_re, dst_im,
                               tw_re, tw_im, ld_src, ld_dst, ld_tw,
                               i0, j0 + mid, rows, cols - mid);
    }
}

/*!
 * @brief Multiplies by a twiddle and transposes in one pass: dst[j][i] = tw[i][j] x src[i][j].
 *
 * In a four-step transform, tw[i][j] is W^(i j).
 *
 * @param src_re  the real plane of the source, N1 x N2
 * @param src_im  the imaginary plane of the source
 * @param dst_re  the real plane of the destination, N2 x N1
 * @param dst_im  the imaginary plane of the destination
 * @param tw_re   the real plane of the twiddles, in the shape of the source
 * @param tw_im   the imaginary plane of the twiddles
 * @param ld_src  the distance between two rows of a source plane, in doubles
 * @param ld_dst  the distance between two rows of a destination plane, in doubles
 * @param ld_tw   the distance between two rows of a twiddle plane, in doubles
 * @param N1      the rows of the source
 * @param N2      the columns of the source
 */
static void vfft_twiddle_transpose(
    const double *__restrict__ src_re, const double *__restrict__ src_im,
    double *__restrict__ dst_re, double *__restrict__ dst_im,
    const double *__restrict__ tw_re, const double *__restrict__ tw_im,
    size_t ld_src, size_t ld_dst, size_t ld_tw,
    size_t N1, size_t N2)
{
    _twiddle_transpose_rec(src_re, src_im, dst_re, dst_im,
                           tw_re, tw_im, ld_src, ld_dst, ld_tw,
                           0, 0, N1, N2);
}

//! @}

#endif // VFFT_COMMON_TRANSPOSE_H