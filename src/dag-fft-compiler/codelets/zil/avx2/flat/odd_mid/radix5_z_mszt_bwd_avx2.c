/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix5_z_mszt_bwd_avx2 - a backward stage of the flat chain, of radix 5, in place, with the
 * real and the imaginary parts apart in the registers.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   The data is interleaved in memory on both sides: the kernel takes the real and the imaginary
 *   parts apart as it loads, works on them without a shuffle, and joins them as it stores. One
 *   call runs Gs blocks. For each of the `count` columns k of a block, the backward DFT of the 5
 *   legs zin[2*(l*Ls + k)] is taken, and then output p, for p = 1..4, is multiplied by its
 *   twiddle: the transposed stage, for the backward transform of scrambled order. Output p goes
 *   to the place of leg p. Not normalized.
 *   tw_re holds, for each block, 4 records of 8 values: one cosine and then one sine, each
 *   broadcast to all the lanes. The kernel moves on by one set for each block. The caller passes
 *   the table conjugated. tw_im is not used.
 *   A kernel of the interleaved library: the caller's data is interleaved complex, and the work
 *   plane of ZTURN-T is in blocks of 4 real parts and then 4 imaginary parts.
 *   Any count of at least 1: 4 columns for each iteration of the main loop, then two columns in
 *   128-bit vectors, and then one column in scalar code.
 *
 * Figures, one iteration of the column loop: 4 columns
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             48: 14 add/sub, 8 mul, 26 fused multiply-add, 0 sign flips
 *   shuffles               20
 *   loads / stores         18 / 10
 *   values alive at once   16 at most, in the order written
 *   stack, GCC 16.2 -O3    9 stores, 10 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 5 --zp-mszt --isa avx2 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static __attribute__((always_inline)) inline void _zsg5b_body(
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
        const __m256d _zl_3 = _mm256_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m256d _zh_3 = _mm256_loadu_pd(&zin[2*((size_t)3*Ls + k) + 4]);
        const __m256d lane_re_3 = _mm256_unpacklo_pd(_zl_3, _zh_3);
        const __m256d lane_im_3 = _mm256_unpackhi_pd(_zl_3, _zh_3);
        const __m256d _zl_4 = _mm256_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m256d _zh_4 = _mm256_loadu_pd(&zin[2*((size_t)4*Ls + k) + 4]);
        const __m256d lane_re_4 = _mm256_unpacklo_pd(_zl_4, _zh_4);
        const __m256d lane_im_4 = _mm256_unpackhi_pd(_zl_4, _zh_4);
        /* SU-scheduled body (pipeline) */
        const __m256d t30 = _mm256_set1_pd(0.25);
        const __m256d t19 = _mm256_set1_pd(0.6180339887498949);
        const __m256d t28 = _mm256_set1_pd(0.55901699437494745);
        const __m256d t23 = _mm256_set1_pd(0.95105651629515353);
        const __m256d t0 = lane_re_3;
        const __m256d t1 = lane_re_2;
        const __m256d t2 = _mm256_add_pd(t0, t1);
        const __m256d t36 = _mm256_sub_pd(t1, t0);
        const __m256d t3 = lane_re_4;
        const __m256d t4 = lane_re_1;
        const __m256d t5 = _mm256_add_pd(t3, t4);
        const __m256d t6 = _mm256_add_pd(t2, t5);
        const __m256d t38 = _mm256_sub_pd(t4, t3);
        const __m256d t27 = _mm256_sub_pd(t5, t2);
        const __m256d t84 = _mm256_fmadd_pd(t19, t36, t38);
        const __m256d t96 = _mm256_fnmadd_pd(t19, t38, t36);
        const __m256d t7 = lane_re_0;
        const __m256d t8 = _mm256_add_pd(t6, t7);
        const __m256d t79 = _mm256_fnmadd_pd(t6, t30, t7);
        const __m256d t109 = _mm256_fmadd_pd(t27, t28, t79);
        const __m256d t115 = _mm256_fnmadd_pd(t27, t28, t79);
        const __m256d t9 = lane_im_3;
        const __m256d t10 = lane_im_2;
        const __m256d t11 = _mm256_add_pd(t9, t10);
        const __m256d t18 = _mm256_sub_pd(t10, t9);
        const __m256d t12 = lane_im_4;
        const __m256d t13 = lane_im_1;
        const __m256d t14 = _mm256_add_pd(t12, t13);
        const __m256d t15 = _mm256_add_pd(t11, t14);
        const __m256d t21 = _mm256_sub_pd(t13, t12);
        const __m256d t42 = _mm256_sub_pd(t14, t11);
        const __m256d t81 = _mm256_fmadd_pd(t18, t19, t21);
        const __m256d t91 = _mm256_fnmadd_pd(t19, t21, t18);
        const __m256d t110 = _mm256_fnmadd_pd(t23, t81, t109);
        const __m256d t116 = _mm256_fmadd_pd(t23, t91, t115);
        const __m256d t121 = _mm256_fnmadd_pd(t23, t91, t115);
        const __m256d t125 = _mm256_fmadd_pd(t23, t81, t109);
        const __m256d t16 = lane_im_0;
        const __m256d t17 = _mm256_add_pd(t15, t16);
        const __m256d t86 = _mm256_fnmadd_pd(t15, t30, t16);
        const __m256d t111 = _mm256_fmadd_pd(t28, t42, t86);
        const __m256d t117 = _mm256_fnmadd_pd(t28, t42, t86);
        const __m256d t112 = _mm256_fmadd_pd(t23, t84, t111);
        const __m256d t118 = _mm256_fnmadd_pd(t23, t96, t117);
        const __m256d t122 = _mm256_fmadd_pd(t23, t96, t117);
        const __m256d t126 = _mm256_fnmadd_pd(t23, t84, t111);
        const __m256d t35 = _mm256_loadu_pd(&tw_re[0]);
        const __m256d t48 = _mm256_loadu_pd(&tw_re[4]);
        const __m256d t113 = _mm256_fnmadd_pd(t112, t48, _mm256_mul_pd(t110, t35));
        const __m256d t114 = _mm256_fmadd_pd(t110, t48, _mm256_mul_pd(t112, t35));
        const __m256d t57 = _mm256_loadu_pd(&tw_re[8]);
        const __m256d t64 = _mm256_loadu_pd(&tw_re[12]);
        const __m256d t119 = _mm256_fnmadd_pd(t118, t64, _mm256_mul_pd(t116, t57));
        const __m256d t120 = _mm256_fmadd_pd(t116, t64, _mm256_mul_pd(t118, t57));
        const __m256d t68 = _mm256_loadu_pd(&tw_re[16]);
        const __m256d t70 = _mm256_loadu_pd(&tw_re[20]);
        const __m256d t123 = _mm256_fnmadd_pd(t122, t70, _mm256_mul_pd(t121, t68));
        const __m256d t124 = _mm256_fmadd_pd(t121, t70, _mm256_mul_pd(t122, t68));
        const __m256d t74 = _mm256_loadu_pd(&tw_re[24]);
        const __m256d t76 = _mm256_loadu_pd(&tw_re[28]);
        const __m256d t127 = _mm256_fnmadd_pd(t126, t76, _mm256_mul_pd(t125, t74));
        const __m256d t128 = _mm256_fmadd_pd(t125, t76, _mm256_mul_pd(t126, t74));
        /* Z store edge (REINT) */
        const __m256d _pr_0 = t8;
        const __m256d _qi_0 = t17;
        _mm256_storeu_pd(&zout[2*(size_t)k], _mm256_unpacklo_pd(_pr_0, _qi_0));
        _mm256_storeu_pd(&zout[2*(size_t)k + 4], _mm256_unpackhi_pd(_pr_0, _qi_0));
        const __m256d _pr_1 = t113;
        const __m256d _qi_1 = t114;
        _mm256_storeu_pd(&zout[2*((size_t)1*Ls + k)], _mm256_unpacklo_pd(_pr_1, _qi_1));
        _mm256_storeu_pd(&zout[2*((size_t)1*Ls + k) + 4], _mm256_unpackhi_pd(_pr_1, _qi_1));
        const __m256d _pr_2 = t119;
        const __m256d _qi_2 = t120;
        _mm256_storeu_pd(&zout[2*((size_t)2*Ls + k)], _mm256_unpacklo_pd(_pr_2, _qi_2));
        _mm256_storeu_pd(&zout[2*((size_t)2*Ls + k) + 4], _mm256_unpackhi_pd(_pr_2, _qi_2));
        const __m256d _pr_3 = t123;
        const __m256d _qi_3 = t124;
        _mm256_storeu_pd(&zout[2*((size_t)3*Ls + k)], _mm256_unpacklo_pd(_pr_3, _qi_3));
        _mm256_storeu_pd(&zout[2*((size_t)3*Ls + k) + 4], _mm256_unpackhi_pd(_pr_3, _qi_3));
        const __m256d _pr_4 = t127;
        const __m256d _qi_4 = t128;
        _mm256_storeu_pd(&zout[2*((size_t)4*Ls + k)], _mm256_unpacklo_pd(_pr_4, _qi_4));
        _mm256_storeu_pd(&zout[2*((size_t)4*Ls + k) + 4], _mm256_unpackhi_pd(_pr_4, _qi_4));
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
        const __m128d _zl_3 = _mm_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m128d _zh_3 = _mm_loadu_pd(&zin[2*((size_t)3*Ls + k) + 2]);
        const __m128d lane_re_3 = _mm_unpacklo_pd(_zl_3, _zh_3);
        const __m128d lane_im_3 = _mm_unpackhi_pd(_zl_3, _zh_3);
        const __m128d _zl_4 = _mm_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m128d _zh_4 = _mm_loadu_pd(&zin[2*((size_t)4*Ls + k) + 2]);
        const __m128d lane_re_4 = _mm_unpacklo_pd(_zl_4, _zh_4);
        const __m128d lane_im_4 = _mm_unpackhi_pd(_zl_4, _zh_4);
        /* SU-scheduled body (pipeline) */
        const __m128d t30 = _mm_set1_pd(0.25);
        const __m128d t19 = _mm_set1_pd(0.6180339887498949);
        const __m128d t28 = _mm_set1_pd(0.55901699437494745);
        const __m128d t23 = _mm_set1_pd(0.95105651629515353);
        const __m128d t0 = lane_re_3;
        const __m128d t1 = lane_re_2;
        const __m128d t2 = _mm_add_pd(t0, t1);
        const __m128d t36 = _mm_sub_pd(t1, t0);
        const __m128d t3 = lane_re_4;
        const __m128d t4 = lane_re_1;
        const __m128d t5 = _mm_add_pd(t3, t4);
        const __m128d t6 = _mm_add_pd(t2, t5);
        const __m128d t38 = _mm_sub_pd(t4, t3);
        const __m128d t27 = _mm_sub_pd(t5, t2);
        const __m128d t84 = _mm_fmadd_pd(t19, t36, t38);
        const __m128d t96 = _mm_fnmadd_pd(t19, t38, t36);
        const __m128d t7 = lane_re_0;
        const __m128d t8 = _mm_add_pd(t6, t7);
        const __m128d t79 = _mm_fnmadd_pd(t6, t30, t7);
        const __m128d t109 = _mm_fmadd_pd(t27, t28, t79);
        const __m128d t115 = _mm_fnmadd_pd(t27, t28, t79);
        const __m128d t9 = lane_im_3;
        const __m128d t10 = lane_im_2;
        const __m128d t11 = _mm_add_pd(t9, t10);
        const __m128d t18 = _mm_sub_pd(t10, t9);
        const __m128d t12 = lane_im_4;
        const __m128d t13 = lane_im_1;
        const __m128d t14 = _mm_add_pd(t12, t13);
        const __m128d t15 = _mm_add_pd(t11, t14);
        const __m128d t21 = _mm_sub_pd(t13, t12);
        const __m128d t42 = _mm_sub_pd(t14, t11);
        const __m128d t81 = _mm_fmadd_pd(t18, t19, t21);
        const __m128d t91 = _mm_fnmadd_pd(t19, t21, t18);
        const __m128d t110 = _mm_fnmadd_pd(t23, t81, t109);
        const __m128d t116 = _mm_fmadd_pd(t23, t91, t115);
        const __m128d t121 = _mm_fnmadd_pd(t23, t91, t115);
        const __m128d t125 = _mm_fmadd_pd(t23, t81, t109);
        const __m128d t16 = lane_im_0;
        const __m128d t17 = _mm_add_pd(t15, t16);
        const __m128d t86 = _mm_fnmadd_pd(t15, t30, t16);
        const __m128d t111 = _mm_fmadd_pd(t28, t42, t86);
        const __m128d t117 = _mm_fnmadd_pd(t28, t42, t86);
        const __m128d t112 = _mm_fmadd_pd(t23, t84, t111);
        const __m128d t118 = _mm_fnmadd_pd(t23, t96, t117);
        const __m128d t122 = _mm_fmadd_pd(t23, t96, t117);
        const __m128d t126 = _mm_fnmadd_pd(t23, t84, t111);
        const __m128d t35 = _mm_loadu_pd(&tw_re[0]);
        const __m128d t48 = _mm_loadu_pd(&tw_re[4]);
        const __m128d t113 = _mm_fnmadd_pd(t112, t48, _mm_mul_pd(t110, t35));
        const __m128d t114 = _mm_fmadd_pd(t110, t48, _mm_mul_pd(t112, t35));
        const __m128d t57 = _mm_loadu_pd(&tw_re[8]);
        const __m128d t64 = _mm_loadu_pd(&tw_re[12]);
        const __m128d t119 = _mm_fnmadd_pd(t118, t64, _mm_mul_pd(t116, t57));
        const __m128d t120 = _mm_fmadd_pd(t116, t64, _mm_mul_pd(t118, t57));
        const __m128d t68 = _mm_loadu_pd(&tw_re[16]);
        const __m128d t70 = _mm_loadu_pd(&tw_re[20]);
        const __m128d t123 = _mm_fnmadd_pd(t122, t70, _mm_mul_pd(t121, t68));
        const __m128d t124 = _mm_fmadd_pd(t121, t70, _mm_mul_pd(t122, t68));
        const __m128d t74 = _mm_loadu_pd(&tw_re[24]);
        const __m128d t76 = _mm_loadu_pd(&tw_re[28]);
        const __m128d t127 = _mm_fnmadd_pd(t126, t76, _mm_mul_pd(t125, t74));
        const __m128d t128 = _mm_fmadd_pd(t125, t76, _mm_mul_pd(t126, t74));
        /* Z store edge (REINT) */
        const __m128d _pr_0 = t8;
        const __m128d _qi_0 = t17;
        _mm_storeu_pd(&zout[2*(size_t)k], _mm_unpacklo_pd(_pr_0, _qi_0));
        _mm_storeu_pd(&zout[2*(size_t)k + 2], _mm_unpackhi_pd(_pr_0, _qi_0));
        const __m128d _pr_1 = t113;
        const __m128d _qi_1 = t114;
        _mm_storeu_pd(&zout[2*((size_t)1*Ls + k)], _mm_unpacklo_pd(_pr_1, _qi_1));
        _mm_storeu_pd(&zout[2*((size_t)1*Ls + k) + 2], _mm_unpackhi_pd(_pr_1, _qi_1));
        const __m128d _pr_2 = t119;
        const __m128d _qi_2 = t120;
        _mm_storeu_pd(&zout[2*((size_t)2*Ls + k)], _mm_unpacklo_pd(_pr_2, _qi_2));
        _mm_storeu_pd(&zout[2*((size_t)2*Ls + k) + 2], _mm_unpackhi_pd(_pr_2, _qi_2));
        const __m128d _pr_3 = t123;
        const __m128d _qi_3 = t124;
        _mm_storeu_pd(&zout[2*((size_t)3*Ls + k)], _mm_unpacklo_pd(_pr_3, _qi_3));
        _mm_storeu_pd(&zout[2*((size_t)3*Ls + k) + 2], _mm_unpackhi_pd(_pr_3, _qi_3));
        const __m128d _pr_4 = t127;
        const __m128d _qi_4 = t128;
        _mm_storeu_pd(&zout[2*((size_t)4*Ls + k)], _mm_unpacklo_pd(_pr_4, _qi_4));
        _mm_storeu_pd(&zout[2*((size_t)4*Ls + k) + 2], _mm_unpackhi_pd(_pr_4, _qi_4));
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
        const double _zl_3 = zin[2*((size_t)3*Ls + k)];
        const double _zh_3 = zin[2*((size_t)3*Ls + k) + 1];
        const double lane_re_3 = _zl_3;
        const double lane_im_3 = _zh_3;
        const double _zl_4 = zin[2*((size_t)4*Ls + k)];
        const double _zh_4 = zin[2*((size_t)4*Ls + k) + 1];
        const double lane_re_4 = _zl_4;
        const double lane_im_4 = _zh_4;
        /* SU-scheduled body (pipeline) */
        const double t30 = (0.25);
        const double t19 = (0.6180339887498949);
        const double t28 = (0.55901699437494745);
        const double t23 = (0.95105651629515353);
        const double t0 = lane_re_3;
        const double t1 = lane_re_2;
        const double t2 = (t0 + t1);
        const double t36 = (t1 - t0);
        const double t3 = lane_re_4;
        const double t4 = lane_re_1;
        const double t5 = (t3 + t4);
        const double t6 = (t2 + t5);
        const double t38 = (t4 - t3);
        const double t27 = (t5 - t2);
        const double t84 = __builtin_fma(t19, t36, t38);
        const double t96 = __builtin_fma(-(t19), t38, t36);
        const double t7 = lane_re_0;
        const double t8 = (t6 + t7);
        const double t79 = __builtin_fma(-(t6), t30, t7);
        const double t109 = __builtin_fma(t27, t28, t79);
        const double t115 = __builtin_fma(-(t27), t28, t79);
        const double t9 = lane_im_3;
        const double t10 = lane_im_2;
        const double t11 = (t9 + t10);
        const double t18 = (t10 - t9);
        const double t12 = lane_im_4;
        const double t13 = lane_im_1;
        const double t14 = (t12 + t13);
        const double t15 = (t11 + t14);
        const double t21 = (t13 - t12);
        const double t42 = (t14 - t11);
        const double t81 = __builtin_fma(t18, t19, t21);
        const double t91 = __builtin_fma(-(t19), t21, t18);
        const double t110 = __builtin_fma(-(t23), t81, t109);
        const double t116 = __builtin_fma(t23, t91, t115);
        const double t121 = __builtin_fma(-(t23), t91, t115);
        const double t125 = __builtin_fma(t23, t81, t109);
        const double t16 = lane_im_0;
        const double t17 = (t15 + t16);
        const double t86 = __builtin_fma(-(t15), t30, t16);
        const double t111 = __builtin_fma(t28, t42, t86);
        const double t117 = __builtin_fma(-(t28), t42, t86);
        const double t112 = __builtin_fma(t23, t84, t111);
        const double t118 = __builtin_fma(-(t23), t96, t117);
        const double t122 = __builtin_fma(t23, t96, t117);
        const double t126 = __builtin_fma(-(t23), t84, t111);
        const double t35 = tw_re[0];
        const double t48 = tw_re[4];
        const double t113 = __builtin_fma(-(t112), t48, (t110 * t35));
        const double t114 = __builtin_fma(t110, t48, (t112 * t35));
        const double t57 = tw_re[8];
        const double t64 = tw_re[12];
        const double t119 = __builtin_fma(-(t118), t64, (t116 * t57));
        const double t120 = __builtin_fma(t116, t64, (t118 * t57));
        const double t68 = tw_re[16];
        const double t70 = tw_re[20];
        const double t123 = __builtin_fma(-(t122), t70, (t121 * t68));
        const double t124 = __builtin_fma(t121, t70, (t122 * t68));
        const double t74 = tw_re[24];
        const double t76 = tw_re[28];
        const double t127 = __builtin_fma(-(t126), t76, (t125 * t74));
        const double t128 = __builtin_fma(t125, t76, (t126 * t74));
        /* Z store edge (REINT) */
        const double _pr_0 = t8;
        const double _qi_0 = t17;
        zout[2*(size_t)k] = _pr_0;
        zout[2*(size_t)k + 1] = _qi_0;
        const double _pr_1 = t113;
        const double _qi_1 = t114;
        zout[2*((size_t)1*Ls + k)] = _pr_1;
        zout[2*((size_t)1*Ls + k) + 1] = _qi_1;
        const double _pr_2 = t119;
        const double _qi_2 = t120;
        zout[2*((size_t)2*Ls + k)] = _pr_2;
        zout[2*((size_t)2*Ls + k) + 1] = _qi_2;
        const double _pr_3 = t123;
        const double _qi_3 = t124;
        zout[2*((size_t)3*Ls + k)] = _pr_3;
        zout[2*((size_t)3*Ls + k) + 1] = _qi_3;
        const double _pr_4 = t127;
        const double _qi_4 = t128;
        zout[2*((size_t)4*Ls + k)] = _pr_4;
        zout[2*((size_t)4*Ls + k) + 1] = _qi_4;
    }
}

__attribute__((target("avx2,fma")))
void radix5_z_mszt_bwd_avx2(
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
        _zsg5b_body(bp, bp, twg, Ls, count);
        bp += 2 * (size_t)5 * Ls;
        twg += 32;
    }
}
