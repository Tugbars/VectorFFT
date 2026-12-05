/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix3_z_msz_bwd_avx2 - a backward stage of the flat chain, of radix 3, in place, with the real
 * and the imaginary parts apart in the registers.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   The data is interleaved in memory on both sides: the kernel takes the real and the imaginary
 *   parts apart as it loads, works on them without a shuffle, and joins them as it stores. One
 *   call runs Gs blocks. For each of the `count` columns k of a block, leg l, for l = 1..2, is
 *   multiplied by its twiddle, and then the backward DFT of the 3 legs zin[2*(l*Ls + k)] is
 *   taken. Output p goes to the place of leg p. Not normalized.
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
 *   values alive at once   11 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 3 --zp-mszb --isa avx2 --uarch raptor_lake_avx2 --emit-c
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
        const __m256d t16 = _mm256_set1_pd(0.49999999999999978);
        const __m256d t0 = _mm256_set1_pd(0.86602540378443871);
        const __m256d t1 = lane_re_2;
        const __m256d t2 = _mm256_loadu_pd(&tw_re[12]);
        const __m256d t3 = lane_im_2;
        const __m256d t4 = _mm256_loadu_pd(&tw_re[8]);
        const __m256d t5 = _mm256_fnmadd_pd(t3, t2, _mm256_mul_pd(t1, t4));
        const __m256d t6 = _mm256_fmadd_pd(t1, t2, _mm256_mul_pd(t3, t4));
        const __m256d t7 = lane_re_1;
        const __m256d t8 = _mm256_loadu_pd(&tw_re[4]);
        const __m256d t9 = lane_im_1;
        const __m256d t10 = _mm256_loadu_pd(&tw_re[0]);
        const __m256d t11 = _mm256_fnmadd_pd(t9, t8, _mm256_mul_pd(t7, t10));
        const __m256d t12 = _mm256_fmadd_pd(t7, t8, _mm256_mul_pd(t9, t10));
        const __m256d t17 = _mm256_add_pd(t5, t11);
        const __m256d t25 = _mm256_add_pd(t6, t12);
        const __m256d t13 = _mm256_sub_pd(t12, t6);
        const __m256d t22 = _mm256_sub_pd(t11, t5);
        const __m256d t19 = lane_re_0;
        const __m256d t32 = _mm256_add_pd(t17, t19);
        const __m256d t34 = _mm256_fnmadd_pd(t16, t17, t19);
        const __m256d t40 = _mm256_fmadd_pd(t0, t13, t34);
        const __m256d t42 = _mm256_fnmadd_pd(t0, t13, t34);
        const __m256d t27 = lane_im_0;
        const __m256d t33 = _mm256_add_pd(t25, t27);
        const __m256d t36 = _mm256_fnmadd_pd(t16, t25, t27);
        const __m256d t41 = _mm256_fnmadd_pd(t0, t22, t36);
        const __m256d t43 = _mm256_fmadd_pd(t0, t22, t36);
        /* Z store edge (REINT) */
        const __m256d _pr_0 = t32;
        const __m256d _qi_0 = t33;
        _mm256_storeu_pd(&zout[2*(size_t)k], _mm256_unpacklo_pd(_pr_0, _qi_0));
        _mm256_storeu_pd(&zout[2*(size_t)k + 4], _mm256_unpackhi_pd(_pr_0, _qi_0));
        const __m256d _pr_1 = t42;
        const __m256d _qi_1 = t43;
        _mm256_storeu_pd(&zout[2*((size_t)1*Ls + k)], _mm256_unpacklo_pd(_pr_1, _qi_1));
        _mm256_storeu_pd(&zout[2*((size_t)1*Ls + k) + 4], _mm256_unpackhi_pd(_pr_1, _qi_1));
        const __m256d _pr_2 = t40;
        const __m256d _qi_2 = t41;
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
        const __m128d t16 = _mm_set1_pd(0.49999999999999978);
        const __m128d t0 = _mm_set1_pd(0.86602540378443871);
        const __m128d t1 = lane_re_2;
        const __m128d t2 = _mm_loadu_pd(&tw_re[12]);
        const __m128d t3 = lane_im_2;
        const __m128d t4 = _mm_loadu_pd(&tw_re[8]);
        const __m128d t5 = _mm_fnmadd_pd(t3, t2, _mm_mul_pd(t1, t4));
        const __m128d t6 = _mm_fmadd_pd(t1, t2, _mm_mul_pd(t3, t4));
        const __m128d t7 = lane_re_1;
        const __m128d t8 = _mm_loadu_pd(&tw_re[4]);
        const __m128d t9 = lane_im_1;
        const __m128d t10 = _mm_loadu_pd(&tw_re[0]);
        const __m128d t11 = _mm_fnmadd_pd(t9, t8, _mm_mul_pd(t7, t10));
        const __m128d t12 = _mm_fmadd_pd(t7, t8, _mm_mul_pd(t9, t10));
        const __m128d t17 = _mm_add_pd(t5, t11);
        const __m128d t25 = _mm_add_pd(t6, t12);
        const __m128d t13 = _mm_sub_pd(t12, t6);
        const __m128d t22 = _mm_sub_pd(t11, t5);
        const __m128d t19 = lane_re_0;
        const __m128d t32 = _mm_add_pd(t17, t19);
        const __m128d t34 = _mm_fnmadd_pd(t16, t17, t19);
        const __m128d t40 = _mm_fmadd_pd(t0, t13, t34);
        const __m128d t42 = _mm_fnmadd_pd(t0, t13, t34);
        const __m128d t27 = lane_im_0;
        const __m128d t33 = _mm_add_pd(t25, t27);
        const __m128d t36 = _mm_fnmadd_pd(t16, t25, t27);
        const __m128d t41 = _mm_fnmadd_pd(t0, t22, t36);
        const __m128d t43 = _mm_fmadd_pd(t0, t22, t36);
        /* Z store edge (REINT) */
        const __m128d _pr_0 = t32;
        const __m128d _qi_0 = t33;
        _mm_storeu_pd(&zout[2*(size_t)k], _mm_unpacklo_pd(_pr_0, _qi_0));
        _mm_storeu_pd(&zout[2*(size_t)k + 2], _mm_unpackhi_pd(_pr_0, _qi_0));
        const __m128d _pr_1 = t42;
        const __m128d _qi_1 = t43;
        _mm_storeu_pd(&zout[2*((size_t)1*Ls + k)], _mm_unpacklo_pd(_pr_1, _qi_1));
        _mm_storeu_pd(&zout[2*((size_t)1*Ls + k) + 2], _mm_unpackhi_pd(_pr_1, _qi_1));
        const __m128d _pr_2 = t40;
        const __m128d _qi_2 = t41;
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
        const double t16 = (0.49999999999999978);
        const double t0 = (0.86602540378443871);
        const double t1 = lane_re_2;
        const double t2 = tw_re[12];
        const double t3 = lane_im_2;
        const double t4 = tw_re[8];
        const double t5 = __builtin_fma(-(t3), t2, (t1 * t4));
        const double t6 = __builtin_fma(t1, t2, (t3 * t4));
        const double t7 = lane_re_1;
        const double t8 = tw_re[4];
        const double t9 = lane_im_1;
        const double t10 = tw_re[0];
        const double t11 = __builtin_fma(-(t9), t8, (t7 * t10));
        const double t12 = __builtin_fma(t7, t8, (t9 * t10));
        const double t17 = (t5 + t11);
        const double t25 = (t6 + t12);
        const double t13 = (t12 - t6);
        const double t22 = (t11 - t5);
        const double t19 = lane_re_0;
        const double t32 = (t17 + t19);
        const double t34 = __builtin_fma(-(t16), t17, t19);
        const double t40 = __builtin_fma(t0, t13, t34);
        const double t42 = __builtin_fma(-(t0), t13, t34);
        const double t27 = lane_im_0;
        const double t33 = (t25 + t27);
        const double t36 = __builtin_fma(-(t16), t25, t27);
        const double t41 = __builtin_fma(-(t0), t22, t36);
        const double t43 = __builtin_fma(t0, t22, t36);
        /* Z store edge (REINT) */
        const double _pr_0 = t32;
        const double _qi_0 = t33;
        zout[2*(size_t)k] = _pr_0;
        zout[2*(size_t)k + 1] = _qi_0;
        const double _pr_1 = t42;
        const double _qi_1 = t43;
        zout[2*((size_t)1*Ls + k)] = _pr_1;
        zout[2*((size_t)1*Ls + k) + 1] = _qi_1;
        const double _pr_2 = t40;
        const double _qi_2 = t41;
        zout[2*((size_t)2*Ls + k)] = _pr_2;
        zout[2*((size_t)2*Ls + k) + 1] = _qi_2;
    }
}

__attribute__((target("avx2,fma")))
void radix3_z_msz_bwd_avx2(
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
