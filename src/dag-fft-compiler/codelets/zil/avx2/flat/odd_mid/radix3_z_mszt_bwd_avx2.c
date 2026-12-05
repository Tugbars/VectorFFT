/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix3_z_mszt_bwd_avx2 - a backward stage of the flat chain, of radix 3, in place, with the
 * real and the imaginary parts apart in the registers.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   The data is interleaved in memory on both sides: the kernel takes the real and the imaginary
 *   parts apart as it loads, works on them without a shuffle, and joins them as it stores. One
 *   call runs Gs blocks. For each of the `count` columns k of a block, the backward DFT of the 3
 *   legs zin[2*(l*Ls + k)] is taken, and then output p, for p = 1..2, is multiplied by its
 *   twiddle: the transposed stage, for the backward transform of scrambled order. Output p goes
 *   to the place of leg p. Not normalized.
 *   tw_re holds, for each block, 2 records of 8 values: one cosine and then one sine, each
 *   broadcast to all the lanes. The kernel moves on by one set for each block. The caller passes
 *   the table conjugated. tw_im is not used.
 *   A kernel of the interleaved library: the caller's data is interleaved complex, and the work
 *   plane of ZTURN-T is in blocks of 4 real parts and then 4 imaginary parts.
 *   Any count of at least 1: 4 columns for each iteration of the main loop, then two columns in
 *   128-bit vectors, and then one column in scalar code.
 *
 * Figures, one iteration of the column loop: 4 columns
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             20: 6 add/sub, 4 mul, 10 fused multiply-add, 0 sign flips
 *   shuffles               12
 *   loads / stores         10 / 6
 *   values alive at once   9 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 3 --zp-mszt --isa avx2 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static __attribute__((always_inline)) inline void _zsg3b_body(
    const double * __restrict__ zin, double * __restrict__ zout,
    const double *tw_re, size_t Ls, size_t count)
{
    size_t k = 0;
    for (; k + 4 <= count; k += 4) {
        /* Z load edge (DEINT) */
        const __m256d _zl_0 = _mm256_loadu_pd(&zin[2*(size_t)k]);
        const __m256d _zh_0 = _mm256_loadu_pd(&zin[2*(size_t)k + 4]);
        const __m256d lane_re_0 = _mm256_unpacklo_pd(_zl_0, _zh_0);
        const __m256d lane_im_0 = _mm256_unpackhi_pd(_zl_0, _zh_0);
        const __m256d _zl_1 = _mm256_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m256d _zh_1 = _mm256_loadu_pd(&zin[2*((size_t)1*Ls + k) + 4]);
        const __m256d lane_re_1 = _mm256_unpacklo_pd(_zl_1, _zh_1);
        const __m256d lane_im_1 = _mm256_unpackhi_pd(_zl_1, _zh_1);
        const __m256d _zl_2 = _mm256_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m256d _zh_2 = _mm256_loadu_pd(&zin[2*((size_t)2*Ls + k) + 4]);
        const __m256d lane_re_2 = _mm256_unpacklo_pd(_zl_2, _zh_2);
        const __m256d lane_im_2 = _mm256_unpackhi_pd(_zl_2, _zh_2);
        /* SU-scheduled body (pipeline) */
        const __m256d t14 = _mm256_set1_pd(0.49999999999999978);
        const __m256d t10 = _mm256_set1_pd(0.86602540378443871);
        const __m256d t0 = lane_re_2;
        const __m256d t1 = lane_re_1;
        const __m256d t2 = _mm256_add_pd(t0, t1);
        const __m256d t19 = _mm256_sub_pd(t1, t0);
        const __m256d t3 = lane_re_0;
        const __m256d t4 = _mm256_add_pd(t2, t3);
        const __m256d t34 = _mm256_fnmadd_pd(t2, t14, t3);
        const __m256d t5 = lane_im_2;
        const __m256d t6 = lane_im_1;
        const __m256d t7 = _mm256_add_pd(t5, t6);
        const __m256d t11 = _mm256_sub_pd(t6, t5);
        const __m256d t44 = _mm256_fnmadd_pd(t10, t11, t34);
        const __m256d t48 = _mm256_fmadd_pd(t10, t11, t34);
        const __m256d t8 = lane_im_0;
        const __m256d t9 = _mm256_add_pd(t7, t8);
        const __m256d t36 = _mm256_fnmadd_pd(t7, t14, t8);
        const __m256d t45 = _mm256_fmadd_pd(t10, t19, t36);
        const __m256d t49 = _mm256_fnmadd_pd(t10, t19, t36);
        const __m256d t18 = _mm256_loadu_pd(&tw_re[0]);
        const __m256d t25 = _mm256_loadu_pd(&tw_re[4]);
        const __m256d t46 = _mm256_fnmadd_pd(t45, t25, _mm256_mul_pd(t44, t18));
        const __m256d t47 = _mm256_fmadd_pd(t44, t25, _mm256_mul_pd(t45, t18));
        const __m256d t29 = _mm256_loadu_pd(&tw_re[8]);
        const __m256d t31 = _mm256_loadu_pd(&tw_re[12]);
        const __m256d t50 = _mm256_fnmadd_pd(t49, t31, _mm256_mul_pd(t48, t29));
        const __m256d t51 = _mm256_fmadd_pd(t48, t31, _mm256_mul_pd(t49, t29));
        /* Z store edge (REINT) */
        const __m256d _pr_0 = t4;
        const __m256d _qi_0 = t9;
        _mm256_storeu_pd(&zout[2*(size_t)k], _mm256_unpacklo_pd(_pr_0, _qi_0));
        _mm256_storeu_pd(&zout[2*(size_t)k + 4], _mm256_unpackhi_pd(_pr_0, _qi_0));
        const __m256d _pr_1 = t46;
        const __m256d _qi_1 = t47;
        _mm256_storeu_pd(&zout[2*((size_t)1*Ls + k)], _mm256_unpacklo_pd(_pr_1, _qi_1));
        _mm256_storeu_pd(&zout[2*((size_t)1*Ls + k) + 4], _mm256_unpackhi_pd(_pr_1, _qi_1));
        const __m256d _pr_2 = t50;
        const __m256d _qi_2 = t51;
        _mm256_storeu_pd(&zout[2*((size_t)2*Ls + k)], _mm256_unpacklo_pd(_pr_2, _qi_2));
        _mm256_storeu_pd(&zout[2*((size_t)2*Ls + k) + 4], _mm256_unpackhi_pd(_pr_2, _qi_2));
    }
    /* odd-count arms (il_odd_count_tail.md §3): 2 columns at VEX-128, then 1 column scalar */
    for (; k + 2 <= count; k += 2) {
        /* Z load edge (DEINT) */
        const __m128d _zl_0 = _mm_loadu_pd(&zin[2*(size_t)k]);
        const __m128d _zh_0 = _mm_loadu_pd(&zin[2*(size_t)k + 2]);
        const __m128d lane_re_0 = _mm_unpacklo_pd(_zl_0, _zh_0);
        const __m128d lane_im_0 = _mm_unpackhi_pd(_zl_0, _zh_0);
        const __m128d _zl_1 = _mm_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m128d _zh_1 = _mm_loadu_pd(&zin[2*((size_t)1*Ls + k) + 2]);
        const __m128d lane_re_1 = _mm_unpacklo_pd(_zl_1, _zh_1);
        const __m128d lane_im_1 = _mm_unpackhi_pd(_zl_1, _zh_1);
        const __m128d _zl_2 = _mm_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m128d _zh_2 = _mm_loadu_pd(&zin[2*((size_t)2*Ls + k) + 2]);
        const __m128d lane_re_2 = _mm_unpacklo_pd(_zl_2, _zh_2);
        const __m128d lane_im_2 = _mm_unpackhi_pd(_zl_2, _zh_2);
        /* SU-scheduled body (pipeline) */
        const __m128d t14 = _mm_set1_pd(0.49999999999999978);
        const __m128d t10 = _mm_set1_pd(0.86602540378443871);
        const __m128d t0 = lane_re_2;
        const __m128d t1 = lane_re_1;
        const __m128d t2 = _mm_add_pd(t0, t1);
        const __m128d t19 = _mm_sub_pd(t1, t0);
        const __m128d t3 = lane_re_0;
        const __m128d t4 = _mm_add_pd(t2, t3);
        const __m128d t34 = _mm_fnmadd_pd(t2, t14, t3);
        const __m128d t5 = lane_im_2;
        const __m128d t6 = lane_im_1;
        const __m128d t7 = _mm_add_pd(t5, t6);
        const __m128d t11 = _mm_sub_pd(t6, t5);
        const __m128d t44 = _mm_fnmadd_pd(t10, t11, t34);
        const __m128d t48 = _mm_fmadd_pd(t10, t11, t34);
        const __m128d t8 = lane_im_0;
        const __m128d t9 = _mm_add_pd(t7, t8);
        const __m128d t36 = _mm_fnmadd_pd(t7, t14, t8);
        const __m128d t45 = _mm_fmadd_pd(t10, t19, t36);
        const __m128d t49 = _mm_fnmadd_pd(t10, t19, t36);
        const __m128d t18 = _mm_loadu_pd(&tw_re[0]);
        const __m128d t25 = _mm_loadu_pd(&tw_re[4]);
        const __m128d t46 = _mm_fnmadd_pd(t45, t25, _mm_mul_pd(t44, t18));
        const __m128d t47 = _mm_fmadd_pd(t44, t25, _mm_mul_pd(t45, t18));
        const __m128d t29 = _mm_loadu_pd(&tw_re[8]);
        const __m128d t31 = _mm_loadu_pd(&tw_re[12]);
        const __m128d t50 = _mm_fnmadd_pd(t49, t31, _mm_mul_pd(t48, t29));
        const __m128d t51 = _mm_fmadd_pd(t48, t31, _mm_mul_pd(t49, t29));
        /* Z store edge (REINT) */
        const __m128d _pr_0 = t4;
        const __m128d _qi_0 = t9;
        _mm_storeu_pd(&zout[2*(size_t)k], _mm_unpacklo_pd(_pr_0, _qi_0));
        _mm_storeu_pd(&zout[2*(size_t)k + 2], _mm_unpackhi_pd(_pr_0, _qi_0));
        const __m128d _pr_1 = t46;
        const __m128d _qi_1 = t47;
        _mm_storeu_pd(&zout[2*((size_t)1*Ls + k)], _mm_unpacklo_pd(_pr_1, _qi_1));
        _mm_storeu_pd(&zout[2*((size_t)1*Ls + k) + 2], _mm_unpackhi_pd(_pr_1, _qi_1));
        const __m128d _pr_2 = t50;
        const __m128d _qi_2 = t51;
        _mm_storeu_pd(&zout[2*((size_t)2*Ls + k)], _mm_unpacklo_pd(_pr_2, _qi_2));
        _mm_storeu_pd(&zout[2*((size_t)2*Ls + k) + 2], _mm_unpackhi_pd(_pr_2, _qi_2));
    }
    for (; k < count; ++k) {
        /* Z load edge (DEINT) */
        const double _zl_0 = zin[2*(size_t)k];
        const double _zh_0 = zin[2*(size_t)k + 1];
        const double lane_re_0 = _zl_0;
        const double lane_im_0 = _zh_0;
        const double _zl_1 = zin[2*((size_t)1*Ls + k)];
        const double _zh_1 = zin[2*((size_t)1*Ls + k) + 1];
        const double lane_re_1 = _zl_1;
        const double lane_im_1 = _zh_1;
        const double _zl_2 = zin[2*((size_t)2*Ls + k)];
        const double _zh_2 = zin[2*((size_t)2*Ls + k) + 1];
        const double lane_re_2 = _zl_2;
        const double lane_im_2 = _zh_2;
        /* SU-scheduled body (pipeline) */
        const double t14 = (0.49999999999999978);
        const double t10 = (0.86602540378443871);
        const double t0 = lane_re_2;
        const double t1 = lane_re_1;
        const double t2 = (t0 + t1);
        const double t19 = (t1 - t0);
        const double t3 = lane_re_0;
        const double t4 = (t2 + t3);
        const double t34 = __builtin_fma(-(t2), t14, t3);
        const double t5 = lane_im_2;
        const double t6 = lane_im_1;
        const double t7 = (t5 + t6);
        const double t11 = (t6 - t5);
        const double t44 = __builtin_fma(-(t10), t11, t34);
        const double t48 = __builtin_fma(t10, t11, t34);
        const double t8 = lane_im_0;
        const double t9 = (t7 + t8);
        const double t36 = __builtin_fma(-(t7), t14, t8);
        const double t45 = __builtin_fma(t10, t19, t36);
        const double t49 = __builtin_fma(-(t10), t19, t36);
        const double t18 = tw_re[0];
        const double t25 = tw_re[4];
        const double t46 = __builtin_fma(-(t45), t25, (t44 * t18));
        const double t47 = __builtin_fma(t44, t25, (t45 * t18));
        const double t29 = tw_re[8];
        const double t31 = tw_re[12];
        const double t50 = __builtin_fma(-(t49), t31, (t48 * t29));
        const double t51 = __builtin_fma(t48, t31, (t49 * t29));
        /* Z store edge (REINT) */
        const double _pr_0 = t4;
        const double _qi_0 = t9;
        zout[2*(size_t)k] = _pr_0;
        zout[2*(size_t)k + 1] = _qi_0;
        const double _pr_1 = t46;
        const double _qi_1 = t47;
        zout[2*((size_t)1*Ls + k)] = _pr_1;
        zout[2*((size_t)1*Ls + k) + 1] = _qi_1;
        const double _pr_2 = t50;
        const double _qi_2 = t51;
        zout[2*((size_t)2*Ls + k)] = _pr_2;
        zout[2*((size_t)2*Ls + k) + 1] = _qi_2;
    }
}

__attribute__((target("avx2,fma")))
void radix3_z_mszt_bwd_avx2(
    const double * __restrict__ zin,
    const double * __restrict__ zin_unused,
    double       * __restrict__ zout,
    double       * __restrict__ zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin; (void)zin_unused; (void)zout_unused; (void)tw_im;
    (void)OLs; (void)OGs;
    double *bp = zout;
    const double *twg = tw_re;
    for (size_t g = 0; g < Gs; g++) {
        _zsg3b_body(bp, bp, twg, Ls, count);
        bp += 2 * (size_t)3 * Ls;
        twg += 16;
    }
}
