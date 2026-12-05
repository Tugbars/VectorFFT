/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix9_z_msz_bwd_avx2 - a backward stage of the flat chain, of radix 9, in place, with the real
 * and the imaginary parts apart in the registers.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   The data is interleaved in memory on both sides: the kernel takes the real and the imaginary
 *   parts apart as it loads, works on them without a shuffle, and joins them as it stores. One
 *   call runs Gs blocks. For each of the `count` columns k of a block, leg l, for l = 1..8, is
 *   multiplied by its twiddle, and then the backward DFT of the 9 legs zin[2*(l*Ls + k)] is
 *   taken. Output p goes to the place of leg p. Not normalized.
 *   tw_re holds, for each block, 8 records of 8 values: one cosine and then one sine, each
 *   broadcast to all the lanes. The kernel moves on by one set for each block. The caller passes
 *   the table conjugated. tw_im is not used.
 *   A kernel of the interleaved library: the caller's data is interleaved complex, and the work
 *   plane of ZTURN-T is in blocks of 4 real parts and then 4 imaginary parts.
 *   Any count of at least 1: 4 columns for each iteration of the main loop, then two columns in
 *   128-bit vectors, and then one column in scalar code.
 *
 * Figures, one iteration of the column loop: 4 columns
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             132: 42 add/sub, 22 mul, 68 fused multiply-add, 0 sign flips
 *   shuffles               36
 *   loads / stores         34 / 18
 *   values alive at once   30 at most, in the order written
 *   stack, GCC 16.2 -O3    43 stores, 47 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 9 --zp-mszb --isa avx2 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static __attribute__((always_inline)) inline void _zsg9b_body(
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
        const __m256d _zl_5 = _mm256_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m256d _zh_5 = _mm256_loadu_pd(&zin[2*((size_t)5*Ls + k) + 4]);
        const __m256d lane_re_5 = _mm256_unpacklo_pd(_zl_5, _zh_5);
        const __m256d lane_im_5 = _mm256_unpackhi_pd(_zl_5, _zh_5);
        const __m256d _zl_6 = _mm256_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m256d _zh_6 = _mm256_loadu_pd(&zin[2*((size_t)6*Ls + k) + 4]);
        const __m256d lane_re_6 = _mm256_unpacklo_pd(_zl_6, _zh_6);
        const __m256d lane_im_6 = _mm256_unpackhi_pd(_zl_6, _zh_6);
        const __m256d _zl_7 = _mm256_loadu_pd(&zin[2*((size_t)7*Ls + k)]);
        const __m256d _zh_7 = _mm256_loadu_pd(&zin[2*((size_t)7*Ls + k) + 4]);
        const __m256d lane_re_7 = _mm256_unpacklo_pd(_zl_7, _zh_7);
        const __m256d lane_im_7 = _mm256_unpackhi_pd(_zl_7, _zh_7);
        const __m256d _zl_8 = _mm256_loadu_pd(&zin[2*((size_t)8*Ls + k)]);
        const __m256d _zh_8 = _mm256_loadu_pd(&zin[2*((size_t)8*Ls + k) + 4]);
        const __m256d lane_re_8 = _mm256_unpacklo_pd(_zl_8, _zh_8);
        const __m256d lane_im_8 = _mm256_unpackhi_pd(_zl_8, _zh_8);
        /* SU-scheduled body (pipeline) */
        const __m256d t0 = _mm256_set1_pd(0.34202014332566888);
        const __m256d t30 = _mm256_set1_pd(0.98480775301220802);
        const __m256d t64 = _mm256_set1_pd(0.93969262078590832);
        const __m256d t67 = _mm256_set1_pd(0.49999999999999978);
        const __m256d t70 = _mm256_set1_pd(0.17364817766693041);
        const __m256d t73 = _mm256_set1_pd(0.76604444311897801);
        const __m256d t45 = _mm256_set1_pd(0.64278760968653925);
        const __m256d t15 = _mm256_set1_pd(0.86602540378443871);
        const __m256d t1 = lane_re_5;
        const __m256d t2 = _mm256_loadu_pd(&tw_re[36]);
        const __m256d t3 = lane_im_5;
        const __m256d t4 = _mm256_loadu_pd(&tw_re[32]);
        const __m256d t5 = _mm256_fnmadd_pd(t3, t2, _mm256_mul_pd(t1, t4));
        const __m256d t6 = _mm256_fmadd_pd(t1, t2, _mm256_mul_pd(t3, t4));
        const __m256d t7 = lane_re_4;
        const __m256d t8 = _mm256_loadu_pd(&tw_re[28]);
        const __m256d t9 = lane_im_4;
        const __m256d t10 = _mm256_loadu_pd(&tw_re[24]);
        const __m256d t11 = _mm256_fnmadd_pd(t9, t8, _mm256_mul_pd(t7, t10));
        const __m256d t12 = _mm256_fmadd_pd(t7, t8, _mm256_mul_pd(t9, t10));
        const __m256d t13 = _mm256_sub_pd(t12, t6);
        const __m256d t65 = _mm256_add_pd(t5, t11);
        const __m256d t82 = _mm256_sub_pd(t11, t5);
        const __m256d t94 = _mm256_add_pd(t6, t12);
        const __m256d t16 = lane_re_6;
        const __m256d t17 = _mm256_loadu_pd(&tw_re[44]);
        const __m256d t18 = lane_im_6;
        const __m256d t19 = _mm256_loadu_pd(&tw_re[40]);
        const __m256d t20 = _mm256_fnmadd_pd(t18, t17, _mm256_mul_pd(t16, t19));
        const __m256d t21 = _mm256_fmadd_pd(t16, t17, _mm256_mul_pd(t18, t19));
        const __m256d t22 = lane_re_3;
        const __m256d t23 = _mm256_loadu_pd(&tw_re[20]);
        const __m256d t24 = lane_im_3;
        const __m256d t25 = _mm256_loadu_pd(&tw_re[16]);
        const __m256d t26 = _mm256_fnmadd_pd(t24, t23, _mm256_mul_pd(t22, t25));
        const __m256d t27 = _mm256_fmadd_pd(t22, t23, _mm256_mul_pd(t24, t25));
        const __m256d t28 = _mm256_sub_pd(t27, t21);
        const __m256d t68 = _mm256_add_pd(t20, t26);
        const __m256d t84 = _mm256_sub_pd(t26, t20);
        const __m256d t96 = _mm256_add_pd(t21, t27);
        const __m256d t31 = lane_re_7;
        const __m256d t32 = _mm256_loadu_pd(&tw_re[52]);
        const __m256d t33 = lane_im_7;
        const __m256d t34 = _mm256_loadu_pd(&tw_re[48]);
        const __m256d t35 = _mm256_fnmadd_pd(t33, t32, _mm256_mul_pd(t31, t34));
        const __m256d t36 = _mm256_fmadd_pd(t31, t32, _mm256_mul_pd(t33, t34));
        const __m256d t37 = lane_re_2;
        const __m256d t38 = _mm256_loadu_pd(&tw_re[12]);
        const __m256d t39 = lane_im_2;
        const __m256d t40 = _mm256_loadu_pd(&tw_re[8]);
        const __m256d t41 = _mm256_fnmadd_pd(t39, t38, _mm256_mul_pd(t37, t40));
        const __m256d t42 = _mm256_fmadd_pd(t37, t38, _mm256_mul_pd(t39, t40));
        const __m256d t43 = _mm256_sub_pd(t42, t36);
        const __m256d t86 = _mm256_sub_pd(t41, t35);
        const __m256d t71 = _mm256_add_pd(t35, t41);
        const __m256d t98 = _mm256_add_pd(t36, t42);
        const __m256d t46 = lane_re_8;
        const __m256d t47 = _mm256_loadu_pd(&tw_re[60]);
        const __m256d t48 = lane_im_8;
        const __m256d t49 = _mm256_loadu_pd(&tw_re[56]);
        const __m256d t50 = _mm256_fnmadd_pd(t48, t47, _mm256_mul_pd(t46, t49));
        const __m256d t51 = _mm256_fmadd_pd(t46, t47, _mm256_mul_pd(t48, t49));
        const __m256d t52 = lane_re_1;
        const __m256d t53 = _mm256_loadu_pd(&tw_re[4]);
        const __m256d t54 = lane_im_1;
        const __m256d t55 = _mm256_loadu_pd(&tw_re[0]);
        const __m256d t56 = _mm256_fnmadd_pd(t54, t53, _mm256_mul_pd(t52, t55));
        const __m256d t57 = _mm256_fmadd_pd(t52, t53, _mm256_mul_pd(t54, t55));
        const __m256d t58 = _mm256_sub_pd(t57, t51);
        const __m256d t74 = _mm256_add_pd(t50, t56);
        const __m256d t88 = _mm256_sub_pd(t56, t50);
        const __m256d t100 = _mm256_add_pd(t51, t57);
        const __m256d t279 = _mm256_fnmadd_pd(t0, t13, _mm256_fnmadd_pd(t15, t28, _mm256_fnmsub_pd(t45, t58, _mm256_mul_pd(t30, t43))));
        const __m256d t282 = _mm256_fnmadd_pd(t0, t82, _mm256_fnmadd_pd(t15, t84, _mm256_fnmsub_pd(t45, t88, _mm256_mul_pd(t30, t86))));
        const __m256d t289 = _mm256_fmadd_pd(t13, t45, _mm256_fmadd_pd(t15, t28, _mm256_fnmsub_pd(t30, t58, _mm256_mul_pd(t0, t43))));
        const __m256d t292 = _mm256_fmadd_pd(t45, t82, _mm256_fmadd_pd(t15, t84, _mm256_fnmsub_pd(t30, t88, _mm256_mul_pd(t0, t86))));
        const __m256d t299 = _mm256_fmadd_pd(t13, t30, _mm256_fnmadd_pd(t15, t28, _mm256_fmsub_pd(t43, t45, _mm256_mul_pd(t0, t58))));
        const __m256d t302 = _mm256_fmadd_pd(t30, t82, _mm256_fnmadd_pd(t15, t84, _mm256_fmsub_pd(t45, t86, _mm256_mul_pd(t0, t88))));
        const __m256d t322 = _mm256_sub_pd(_mm256_sub_pd(t43, t58), t13);
        const __m256d t325 = _mm256_sub_pd(_mm256_sub_pd(t86, t88), t82);
        const __m256d t76 = lane_re_0;
        const __m256d t209 = _mm256_add_pd(t65, _mm256_add_pd(t68, _mm256_add_pd(t71, _mm256_add_pd(t74, t76))));
        const __m256d t241 = _mm256_fnmadd_pd(t65, t67, _mm256_add_pd(t68, _mm256_fnmadd_pd(t67, t71, _mm256_fnmadd_pd(t67, t74, t76))));
        const __m256d t330 = _mm256_fnmadd_pd(t15, t322, t241);
        const __m256d t332 = _mm256_fmadd_pd(t15, t322, t241);
        const __m256d t277 = _mm256_fnmadd_pd(t64, t65, _mm256_fnmadd_pd(t67, t68, _mm256_fmadd_pd(t70, t71, _mm256_fmadd_pd(t73, t74, t76))));
        const __m256d t280 = _mm256_sub_pd(t277, t279);
        const __m256d t310 = _mm256_add_pd(t277, t279);
        const __m256d t287 = _mm256_fmadd_pd(t65, t73, _mm256_fnmadd_pd(t67, t68, _mm256_fnmadd_pd(t64, t71, _mm256_fmadd_pd(t70, t74, t76))));
        const __m256d t290 = _mm256_sub_pd(t287, t289);
        const __m256d t308 = _mm256_add_pd(t287, t289);
        const __m256d t297 = _mm256_fmadd_pd(t65, t70, _mm256_fnmadd_pd(t67, t68, _mm256_fmadd_pd(t71, t73, _mm256_fnmadd_pd(t64, t74, t76))));
        const __m256d t300 = _mm256_sub_pd(t297, t299);
        const __m256d t306 = _mm256_add_pd(t297, t299);
        const __m256d t102 = lane_im_0;
        const __m256d t213 = _mm256_add_pd(t94, _mm256_add_pd(t96, _mm256_add_pd(t98, _mm256_add_pd(t100, t102))));
        const __m256d t250 = _mm256_fnmadd_pd(t67, t94, _mm256_add_pd(t96, _mm256_fnmadd_pd(t67, t98, _mm256_fnmadd_pd(t67, t100, t102))));
        const __m256d t331 = _mm256_fmadd_pd(t15, t325, t250);
        const __m256d t333 = _mm256_fnmadd_pd(t15, t325, t250);
        const __m256d t284 = _mm256_fnmadd_pd(t64, t94, _mm256_fnmadd_pd(t67, t96, _mm256_fmadd_pd(t70, t98, _mm256_fmadd_pd(t73, t100, t102))));
        const __m256d t285 = _mm256_add_pd(t282, t284);
        const __m256d t311 = _mm256_sub_pd(t284, t282);
        const __m256d t294 = _mm256_fmadd_pd(t73, t94, _mm256_fnmadd_pd(t67, t96, _mm256_fnmadd_pd(t64, t98, _mm256_fmadd_pd(t70, t100, t102))));
        const __m256d t295 = _mm256_add_pd(t292, t294);
        const __m256d t309 = _mm256_sub_pd(t294, t292);
        const __m256d t304 = _mm256_fmadd_pd(t70, t94, _mm256_fnmadd_pd(t67, t96, _mm256_fmadd_pd(t73, t98, _mm256_fnmadd_pd(t64, t100, t102))));
        const __m256d t305 = _mm256_add_pd(t302, t304);
        const __m256d t307 = _mm256_sub_pd(t304, t302);
        /* Z store edge (REINT) */
        const __m256d _pr_0 = t209;
        const __m256d _qi_0 = t213;
        _mm256_storeu_pd(&zout[2*(size_t)k], _mm256_unpacklo_pd(_pr_0, _qi_0));
        _mm256_storeu_pd(&zout[2*(size_t)k + 4], _mm256_unpackhi_pd(_pr_0, _qi_0));
        const __m256d _pr_1 = t310;
        const __m256d _qi_1 = t311;
        _mm256_storeu_pd(&zout[2*((size_t)1*Ls + k)], _mm256_unpacklo_pd(_pr_1, _qi_1));
        _mm256_storeu_pd(&zout[2*((size_t)1*Ls + k) + 4], _mm256_unpackhi_pd(_pr_1, _qi_1));
        const __m256d _pr_2 = t308;
        const __m256d _qi_2 = t309;
        _mm256_storeu_pd(&zout[2*((size_t)2*Ls + k)], _mm256_unpacklo_pd(_pr_2, _qi_2));
        _mm256_storeu_pd(&zout[2*((size_t)2*Ls + k) + 4], _mm256_unpackhi_pd(_pr_2, _qi_2));
        const __m256d _pr_3 = t332;
        const __m256d _qi_3 = t333;
        _mm256_storeu_pd(&zout[2*((size_t)3*Ls + k)], _mm256_unpacklo_pd(_pr_3, _qi_3));
        _mm256_storeu_pd(&zout[2*((size_t)3*Ls + k) + 4], _mm256_unpackhi_pd(_pr_3, _qi_3));
        const __m256d _pr_4 = t306;
        const __m256d _qi_4 = t307;
        _mm256_storeu_pd(&zout[2*((size_t)4*Ls + k)], _mm256_unpacklo_pd(_pr_4, _qi_4));
        _mm256_storeu_pd(&zout[2*((size_t)4*Ls + k) + 4], _mm256_unpackhi_pd(_pr_4, _qi_4));
        const __m256d _pr_5 = t300;
        const __m256d _qi_5 = t305;
        _mm256_storeu_pd(&zout[2*((size_t)5*Ls + k)], _mm256_unpacklo_pd(_pr_5, _qi_5));
        _mm256_storeu_pd(&zout[2*((size_t)5*Ls + k) + 4], _mm256_unpackhi_pd(_pr_5, _qi_5));
        const __m256d _pr_6 = t330;
        const __m256d _qi_6 = t331;
        _mm256_storeu_pd(&zout[2*((size_t)6*Ls + k)], _mm256_unpacklo_pd(_pr_6, _qi_6));
        _mm256_storeu_pd(&zout[2*((size_t)6*Ls + k) + 4], _mm256_unpackhi_pd(_pr_6, _qi_6));
        const __m256d _pr_7 = t290;
        const __m256d _qi_7 = t295;
        _mm256_storeu_pd(&zout[2*((size_t)7*Ls + k)], _mm256_unpacklo_pd(_pr_7, _qi_7));
        _mm256_storeu_pd(&zout[2*((size_t)7*Ls + k) + 4], _mm256_unpackhi_pd(_pr_7, _qi_7));
        const __m256d _pr_8 = t280;
        const __m256d _qi_8 = t285;
        _mm256_storeu_pd(&zout[2*((size_t)8*Ls + k)], _mm256_unpacklo_pd(_pr_8, _qi_8));
        _mm256_storeu_pd(&zout[2*((size_t)8*Ls + k) + 4], _mm256_unpackhi_pd(_pr_8, _qi_8));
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
        const __m128d _zl_5 = _mm_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m128d _zh_5 = _mm_loadu_pd(&zin[2*((size_t)5*Ls + k) + 2]);
        const __m128d lane_re_5 = _mm_unpacklo_pd(_zl_5, _zh_5);
        const __m128d lane_im_5 = _mm_unpackhi_pd(_zl_5, _zh_5);
        const __m128d _zl_6 = _mm_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m128d _zh_6 = _mm_loadu_pd(&zin[2*((size_t)6*Ls + k) + 2]);
        const __m128d lane_re_6 = _mm_unpacklo_pd(_zl_6, _zh_6);
        const __m128d lane_im_6 = _mm_unpackhi_pd(_zl_6, _zh_6);
        const __m128d _zl_7 = _mm_loadu_pd(&zin[2*((size_t)7*Ls + k)]);
        const __m128d _zh_7 = _mm_loadu_pd(&zin[2*((size_t)7*Ls + k) + 2]);
        const __m128d lane_re_7 = _mm_unpacklo_pd(_zl_7, _zh_7);
        const __m128d lane_im_7 = _mm_unpackhi_pd(_zl_7, _zh_7);
        const __m128d _zl_8 = _mm_loadu_pd(&zin[2*((size_t)8*Ls + k)]);
        const __m128d _zh_8 = _mm_loadu_pd(&zin[2*((size_t)8*Ls + k) + 2]);
        const __m128d lane_re_8 = _mm_unpacklo_pd(_zl_8, _zh_8);
        const __m128d lane_im_8 = _mm_unpackhi_pd(_zl_8, _zh_8);
        /* SU-scheduled body (pipeline) */
        const __m128d t0 = _mm_set1_pd(0.34202014332566888);
        const __m128d t30 = _mm_set1_pd(0.98480775301220802);
        const __m128d t64 = _mm_set1_pd(0.93969262078590832);
        const __m128d t67 = _mm_set1_pd(0.49999999999999978);
        const __m128d t70 = _mm_set1_pd(0.17364817766693041);
        const __m128d t73 = _mm_set1_pd(0.76604444311897801);
        const __m128d t45 = _mm_set1_pd(0.64278760968653925);
        const __m128d t15 = _mm_set1_pd(0.86602540378443871);
        const __m128d t1 = lane_re_5;
        const __m128d t2 = _mm_loadu_pd(&tw_re[36]);
        const __m128d t3 = lane_im_5;
        const __m128d t4 = _mm_loadu_pd(&tw_re[32]);
        const __m128d t5 = _mm_fnmadd_pd(t3, t2, _mm_mul_pd(t1, t4));
        const __m128d t6 = _mm_fmadd_pd(t1, t2, _mm_mul_pd(t3, t4));
        const __m128d t7 = lane_re_4;
        const __m128d t8 = _mm_loadu_pd(&tw_re[28]);
        const __m128d t9 = lane_im_4;
        const __m128d t10 = _mm_loadu_pd(&tw_re[24]);
        const __m128d t11 = _mm_fnmadd_pd(t9, t8, _mm_mul_pd(t7, t10));
        const __m128d t12 = _mm_fmadd_pd(t7, t8, _mm_mul_pd(t9, t10));
        const __m128d t13 = _mm_sub_pd(t12, t6);
        const __m128d t65 = _mm_add_pd(t5, t11);
        const __m128d t82 = _mm_sub_pd(t11, t5);
        const __m128d t94 = _mm_add_pd(t6, t12);
        const __m128d t16 = lane_re_6;
        const __m128d t17 = _mm_loadu_pd(&tw_re[44]);
        const __m128d t18 = lane_im_6;
        const __m128d t19 = _mm_loadu_pd(&tw_re[40]);
        const __m128d t20 = _mm_fnmadd_pd(t18, t17, _mm_mul_pd(t16, t19));
        const __m128d t21 = _mm_fmadd_pd(t16, t17, _mm_mul_pd(t18, t19));
        const __m128d t22 = lane_re_3;
        const __m128d t23 = _mm_loadu_pd(&tw_re[20]);
        const __m128d t24 = lane_im_3;
        const __m128d t25 = _mm_loadu_pd(&tw_re[16]);
        const __m128d t26 = _mm_fnmadd_pd(t24, t23, _mm_mul_pd(t22, t25));
        const __m128d t27 = _mm_fmadd_pd(t22, t23, _mm_mul_pd(t24, t25));
        const __m128d t28 = _mm_sub_pd(t27, t21);
        const __m128d t68 = _mm_add_pd(t20, t26);
        const __m128d t84 = _mm_sub_pd(t26, t20);
        const __m128d t96 = _mm_add_pd(t21, t27);
        const __m128d t31 = lane_re_7;
        const __m128d t32 = _mm_loadu_pd(&tw_re[52]);
        const __m128d t33 = lane_im_7;
        const __m128d t34 = _mm_loadu_pd(&tw_re[48]);
        const __m128d t35 = _mm_fnmadd_pd(t33, t32, _mm_mul_pd(t31, t34));
        const __m128d t36 = _mm_fmadd_pd(t31, t32, _mm_mul_pd(t33, t34));
        const __m128d t37 = lane_re_2;
        const __m128d t38 = _mm_loadu_pd(&tw_re[12]);
        const __m128d t39 = lane_im_2;
        const __m128d t40 = _mm_loadu_pd(&tw_re[8]);
        const __m128d t41 = _mm_fnmadd_pd(t39, t38, _mm_mul_pd(t37, t40));
        const __m128d t42 = _mm_fmadd_pd(t37, t38, _mm_mul_pd(t39, t40));
        const __m128d t43 = _mm_sub_pd(t42, t36);
        const __m128d t86 = _mm_sub_pd(t41, t35);
        const __m128d t71 = _mm_add_pd(t35, t41);
        const __m128d t98 = _mm_add_pd(t36, t42);
        const __m128d t46 = lane_re_8;
        const __m128d t47 = _mm_loadu_pd(&tw_re[60]);
        const __m128d t48 = lane_im_8;
        const __m128d t49 = _mm_loadu_pd(&tw_re[56]);
        const __m128d t50 = _mm_fnmadd_pd(t48, t47, _mm_mul_pd(t46, t49));
        const __m128d t51 = _mm_fmadd_pd(t46, t47, _mm_mul_pd(t48, t49));
        const __m128d t52 = lane_re_1;
        const __m128d t53 = _mm_loadu_pd(&tw_re[4]);
        const __m128d t54 = lane_im_1;
        const __m128d t55 = _mm_loadu_pd(&tw_re[0]);
        const __m128d t56 = _mm_fnmadd_pd(t54, t53, _mm_mul_pd(t52, t55));
        const __m128d t57 = _mm_fmadd_pd(t52, t53, _mm_mul_pd(t54, t55));
        const __m128d t58 = _mm_sub_pd(t57, t51);
        const __m128d t74 = _mm_add_pd(t50, t56);
        const __m128d t88 = _mm_sub_pd(t56, t50);
        const __m128d t100 = _mm_add_pd(t51, t57);
        const __m128d t279 = _mm_fnmadd_pd(t0, t13, _mm_fnmadd_pd(t15, t28, _mm_fnmsub_pd(t45, t58, _mm_mul_pd(t30, t43))));
        const __m128d t282 = _mm_fnmadd_pd(t0, t82, _mm_fnmadd_pd(t15, t84, _mm_fnmsub_pd(t45, t88, _mm_mul_pd(t30, t86))));
        const __m128d t289 = _mm_fmadd_pd(t13, t45, _mm_fmadd_pd(t15, t28, _mm_fnmsub_pd(t30, t58, _mm_mul_pd(t0, t43))));
        const __m128d t292 = _mm_fmadd_pd(t45, t82, _mm_fmadd_pd(t15, t84, _mm_fnmsub_pd(t30, t88, _mm_mul_pd(t0, t86))));
        const __m128d t299 = _mm_fmadd_pd(t13, t30, _mm_fnmadd_pd(t15, t28, _mm_fmsub_pd(t43, t45, _mm_mul_pd(t0, t58))));
        const __m128d t302 = _mm_fmadd_pd(t30, t82, _mm_fnmadd_pd(t15, t84, _mm_fmsub_pd(t45, t86, _mm_mul_pd(t0, t88))));
        const __m128d t322 = _mm_sub_pd(_mm_sub_pd(t43, t58), t13);
        const __m128d t325 = _mm_sub_pd(_mm_sub_pd(t86, t88), t82);
        const __m128d t76 = lane_re_0;
        const __m128d t209 = _mm_add_pd(t65, _mm_add_pd(t68, _mm_add_pd(t71, _mm_add_pd(t74, t76))));
        const __m128d t241 = _mm_fnmadd_pd(t65, t67, _mm_add_pd(t68, _mm_fnmadd_pd(t67, t71, _mm_fnmadd_pd(t67, t74, t76))));
        const __m128d t330 = _mm_fnmadd_pd(t15, t322, t241);
        const __m128d t332 = _mm_fmadd_pd(t15, t322, t241);
        const __m128d t277 = _mm_fnmadd_pd(t64, t65, _mm_fnmadd_pd(t67, t68, _mm_fmadd_pd(t70, t71, _mm_fmadd_pd(t73, t74, t76))));
        const __m128d t280 = _mm_sub_pd(t277, t279);
        const __m128d t310 = _mm_add_pd(t277, t279);
        const __m128d t287 = _mm_fmadd_pd(t65, t73, _mm_fnmadd_pd(t67, t68, _mm_fnmadd_pd(t64, t71, _mm_fmadd_pd(t70, t74, t76))));
        const __m128d t290 = _mm_sub_pd(t287, t289);
        const __m128d t308 = _mm_add_pd(t287, t289);
        const __m128d t297 = _mm_fmadd_pd(t65, t70, _mm_fnmadd_pd(t67, t68, _mm_fmadd_pd(t71, t73, _mm_fnmadd_pd(t64, t74, t76))));
        const __m128d t300 = _mm_sub_pd(t297, t299);
        const __m128d t306 = _mm_add_pd(t297, t299);
        const __m128d t102 = lane_im_0;
        const __m128d t213 = _mm_add_pd(t94, _mm_add_pd(t96, _mm_add_pd(t98, _mm_add_pd(t100, t102))));
        const __m128d t250 = _mm_fnmadd_pd(t67, t94, _mm_add_pd(t96, _mm_fnmadd_pd(t67, t98, _mm_fnmadd_pd(t67, t100, t102))));
        const __m128d t331 = _mm_fmadd_pd(t15, t325, t250);
        const __m128d t333 = _mm_fnmadd_pd(t15, t325, t250);
        const __m128d t284 = _mm_fnmadd_pd(t64, t94, _mm_fnmadd_pd(t67, t96, _mm_fmadd_pd(t70, t98, _mm_fmadd_pd(t73, t100, t102))));
        const __m128d t285 = _mm_add_pd(t282, t284);
        const __m128d t311 = _mm_sub_pd(t284, t282);
        const __m128d t294 = _mm_fmadd_pd(t73, t94, _mm_fnmadd_pd(t67, t96, _mm_fnmadd_pd(t64, t98, _mm_fmadd_pd(t70, t100, t102))));
        const __m128d t295 = _mm_add_pd(t292, t294);
        const __m128d t309 = _mm_sub_pd(t294, t292);
        const __m128d t304 = _mm_fmadd_pd(t70, t94, _mm_fnmadd_pd(t67, t96, _mm_fmadd_pd(t73, t98, _mm_fnmadd_pd(t64, t100, t102))));
        const __m128d t305 = _mm_add_pd(t302, t304);
        const __m128d t307 = _mm_sub_pd(t304, t302);
        /* Z store edge (REINT) */
        const __m128d _pr_0 = t209;
        const __m128d _qi_0 = t213;
        _mm_storeu_pd(&zout[2*(size_t)k], _mm_unpacklo_pd(_pr_0, _qi_0));
        _mm_storeu_pd(&zout[2*(size_t)k + 2], _mm_unpackhi_pd(_pr_0, _qi_0));
        const __m128d _pr_1 = t310;
        const __m128d _qi_1 = t311;
        _mm_storeu_pd(&zout[2*((size_t)1*Ls + k)], _mm_unpacklo_pd(_pr_1, _qi_1));
        _mm_storeu_pd(&zout[2*((size_t)1*Ls + k) + 2], _mm_unpackhi_pd(_pr_1, _qi_1));
        const __m128d _pr_2 = t308;
        const __m128d _qi_2 = t309;
        _mm_storeu_pd(&zout[2*((size_t)2*Ls + k)], _mm_unpacklo_pd(_pr_2, _qi_2));
        _mm_storeu_pd(&zout[2*((size_t)2*Ls + k) + 2], _mm_unpackhi_pd(_pr_2, _qi_2));
        const __m128d _pr_3 = t332;
        const __m128d _qi_3 = t333;
        _mm_storeu_pd(&zout[2*((size_t)3*Ls + k)], _mm_unpacklo_pd(_pr_3, _qi_3));
        _mm_storeu_pd(&zout[2*((size_t)3*Ls + k) + 2], _mm_unpackhi_pd(_pr_3, _qi_3));
        const __m128d _pr_4 = t306;
        const __m128d _qi_4 = t307;
        _mm_storeu_pd(&zout[2*((size_t)4*Ls + k)], _mm_unpacklo_pd(_pr_4, _qi_4));
        _mm_storeu_pd(&zout[2*((size_t)4*Ls + k) + 2], _mm_unpackhi_pd(_pr_4, _qi_4));
        const __m128d _pr_5 = t300;
        const __m128d _qi_5 = t305;
        _mm_storeu_pd(&zout[2*((size_t)5*Ls + k)], _mm_unpacklo_pd(_pr_5, _qi_5));
        _mm_storeu_pd(&zout[2*((size_t)5*Ls + k) + 2], _mm_unpackhi_pd(_pr_5, _qi_5));
        const __m128d _pr_6 = t330;
        const __m128d _qi_6 = t331;
        _mm_storeu_pd(&zout[2*((size_t)6*Ls + k)], _mm_unpacklo_pd(_pr_6, _qi_6));
        _mm_storeu_pd(&zout[2*((size_t)6*Ls + k) + 2], _mm_unpackhi_pd(_pr_6, _qi_6));
        const __m128d _pr_7 = t290;
        const __m128d _qi_7 = t295;
        _mm_storeu_pd(&zout[2*((size_t)7*Ls + k)], _mm_unpacklo_pd(_pr_7, _qi_7));
        _mm_storeu_pd(&zout[2*((size_t)7*Ls + k) + 2], _mm_unpackhi_pd(_pr_7, _qi_7));
        const __m128d _pr_8 = t280;
        const __m128d _qi_8 = t285;
        _mm_storeu_pd(&zout[2*((size_t)8*Ls + k)], _mm_unpacklo_pd(_pr_8, _qi_8));
        _mm_storeu_pd(&zout[2*((size_t)8*Ls + k) + 2], _mm_unpackhi_pd(_pr_8, _qi_8));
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
        const double _zl_5 = zin[2*((size_t)5*Ls + k)];
        const double _zh_5 = zin[2*((size_t)5*Ls + k) + 1];
        const double lane_re_5 = _zl_5;
        const double lane_im_5 = _zh_5;
        const double _zl_6 = zin[2*((size_t)6*Ls + k)];
        const double _zh_6 = zin[2*((size_t)6*Ls + k) + 1];
        const double lane_re_6 = _zl_6;
        const double lane_im_6 = _zh_6;
        const double _zl_7 = zin[2*((size_t)7*Ls + k)];
        const double _zh_7 = zin[2*((size_t)7*Ls + k) + 1];
        const double lane_re_7 = _zl_7;
        const double lane_im_7 = _zh_7;
        const double _zl_8 = zin[2*((size_t)8*Ls + k)];
        const double _zh_8 = zin[2*((size_t)8*Ls + k) + 1];
        const double lane_re_8 = _zl_8;
        const double lane_im_8 = _zh_8;
        /* SU-scheduled body (pipeline) */
        const double t0 = (0.34202014332566888);
        const double t30 = (0.98480775301220802);
        const double t64 = (0.93969262078590832);
        const double t67 = (0.49999999999999978);
        const double t70 = (0.17364817766693041);
        const double t73 = (0.76604444311897801);
        const double t45 = (0.64278760968653925);
        const double t15 = (0.86602540378443871);
        const double t1 = lane_re_5;
        const double t2 = tw_re[36];
        const double t3 = lane_im_5;
        const double t4 = tw_re[32];
        const double t5 = __builtin_fma(-(t3), t2, (t1 * t4));
        const double t6 = __builtin_fma(t1, t2, (t3 * t4));
        const double t7 = lane_re_4;
        const double t8 = tw_re[28];
        const double t9 = lane_im_4;
        const double t10 = tw_re[24];
        const double t11 = __builtin_fma(-(t9), t8, (t7 * t10));
        const double t12 = __builtin_fma(t7, t8, (t9 * t10));
        const double t13 = (t12 - t6);
        const double t65 = (t5 + t11);
        const double t82 = (t11 - t5);
        const double t94 = (t6 + t12);
        const double t16 = lane_re_6;
        const double t17 = tw_re[44];
        const double t18 = lane_im_6;
        const double t19 = tw_re[40];
        const double t20 = __builtin_fma(-(t18), t17, (t16 * t19));
        const double t21 = __builtin_fma(t16, t17, (t18 * t19));
        const double t22 = lane_re_3;
        const double t23 = tw_re[20];
        const double t24 = lane_im_3;
        const double t25 = tw_re[16];
        const double t26 = __builtin_fma(-(t24), t23, (t22 * t25));
        const double t27 = __builtin_fma(t22, t23, (t24 * t25));
        const double t28 = (t27 - t21);
        const double t68 = (t20 + t26);
        const double t84 = (t26 - t20);
        const double t96 = (t21 + t27);
        const double t31 = lane_re_7;
        const double t32 = tw_re[52];
        const double t33 = lane_im_7;
        const double t34 = tw_re[48];
        const double t35 = __builtin_fma(-(t33), t32, (t31 * t34));
        const double t36 = __builtin_fma(t31, t32, (t33 * t34));
        const double t37 = lane_re_2;
        const double t38 = tw_re[12];
        const double t39 = lane_im_2;
        const double t40 = tw_re[8];
        const double t41 = __builtin_fma(-(t39), t38, (t37 * t40));
        const double t42 = __builtin_fma(t37, t38, (t39 * t40));
        const double t43 = (t42 - t36);
        const double t86 = (t41 - t35);
        const double t71 = (t35 + t41);
        const double t98 = (t36 + t42);
        const double t46 = lane_re_8;
        const double t47 = tw_re[60];
        const double t48 = lane_im_8;
        const double t49 = tw_re[56];
        const double t50 = __builtin_fma(-(t48), t47, (t46 * t49));
        const double t51 = __builtin_fma(t46, t47, (t48 * t49));
        const double t52 = lane_re_1;
        const double t53 = tw_re[4];
        const double t54 = lane_im_1;
        const double t55 = tw_re[0];
        const double t56 = __builtin_fma(-(t54), t53, (t52 * t55));
        const double t57 = __builtin_fma(t52, t53, (t54 * t55));
        const double t58 = (t57 - t51);
        const double t74 = (t50 + t56);
        const double t88 = (t56 - t50);
        const double t100 = (t51 + t57);
        const double t279 = __builtin_fma(-(t0), t13, __builtin_fma(-(t15), t28, __builtin_fma(-(t45), t58, -((t30 * t43)))));
        const double t282 = __builtin_fma(-(t0), t82, __builtin_fma(-(t15), t84, __builtin_fma(-(t45), t88, -((t30 * t86)))));
        const double t289 = __builtin_fma(t13, t45, __builtin_fma(t15, t28, __builtin_fma(-(t30), t58, -((t0 * t43)))));
        const double t292 = __builtin_fma(t45, t82, __builtin_fma(t15, t84, __builtin_fma(-(t30), t88, -((t0 * t86)))));
        const double t299 = __builtin_fma(t13, t30, __builtin_fma(-(t15), t28, __builtin_fma(t43, t45, -((t0 * t58)))));
        const double t302 = __builtin_fma(t30, t82, __builtin_fma(-(t15), t84, __builtin_fma(t45, t86, -((t0 * t88)))));
        const double t322 = ((t43 - t58) - t13);
        const double t325 = ((t86 - t88) - t82);
        const double t76 = lane_re_0;
        const double t209 = (t65 + (t68 + (t71 + (t74 + t76))));
        const double t241 = __builtin_fma(-(t65), t67, (t68 + __builtin_fma(-(t67), t71, __builtin_fma(-(t67), t74, t76))));
        const double t330 = __builtin_fma(-(t15), t322, t241);
        const double t332 = __builtin_fma(t15, t322, t241);
        const double t277 = __builtin_fma(-(t64), t65, __builtin_fma(-(t67), t68, __builtin_fma(t70, t71, __builtin_fma(t73, t74, t76))));
        const double t280 = (t277 - t279);
        const double t310 = (t277 + t279);
        const double t287 = __builtin_fma(t65, t73, __builtin_fma(-(t67), t68, __builtin_fma(-(t64), t71, __builtin_fma(t70, t74, t76))));
        const double t290 = (t287 - t289);
        const double t308 = (t287 + t289);
        const double t297 = __builtin_fma(t65, t70, __builtin_fma(-(t67), t68, __builtin_fma(t71, t73, __builtin_fma(-(t64), t74, t76))));
        const double t300 = (t297 - t299);
        const double t306 = (t297 + t299);
        const double t102 = lane_im_0;
        const double t213 = (t94 + (t96 + (t98 + (t100 + t102))));
        const double t250 = __builtin_fma(-(t67), t94, (t96 + __builtin_fma(-(t67), t98, __builtin_fma(-(t67), t100, t102))));
        const double t331 = __builtin_fma(t15, t325, t250);
        const double t333 = __builtin_fma(-(t15), t325, t250);
        const double t284 = __builtin_fma(-(t64), t94, __builtin_fma(-(t67), t96, __builtin_fma(t70, t98, __builtin_fma(t73, t100, t102))));
        const double t285 = (t282 + t284);
        const double t311 = (t284 - t282);
        const double t294 = __builtin_fma(t73, t94, __builtin_fma(-(t67), t96, __builtin_fma(-(t64), t98, __builtin_fma(t70, t100, t102))));
        const double t295 = (t292 + t294);
        const double t309 = (t294 - t292);
        const double t304 = __builtin_fma(t70, t94, __builtin_fma(-(t67), t96, __builtin_fma(t73, t98, __builtin_fma(-(t64), t100, t102))));
        const double t305 = (t302 + t304);
        const double t307 = (t304 - t302);
        /* Z store edge (REINT) */
        const double _pr_0 = t209;
        const double _qi_0 = t213;
        zout[2*(size_t)k] = _pr_0;
        zout[2*(size_t)k + 1] = _qi_0;
        const double _pr_1 = t310;
        const double _qi_1 = t311;
        zout[2*((size_t)1*Ls + k)] = _pr_1;
        zout[2*((size_t)1*Ls + k) + 1] = _qi_1;
        const double _pr_2 = t308;
        const double _qi_2 = t309;
        zout[2*((size_t)2*Ls + k)] = _pr_2;
        zout[2*((size_t)2*Ls + k) + 1] = _qi_2;
        const double _pr_3 = t332;
        const double _qi_3 = t333;
        zout[2*((size_t)3*Ls + k)] = _pr_3;
        zout[2*((size_t)3*Ls + k) + 1] = _qi_3;
        const double _pr_4 = t306;
        const double _qi_4 = t307;
        zout[2*((size_t)4*Ls + k)] = _pr_4;
        zout[2*((size_t)4*Ls + k) + 1] = _qi_4;
        const double _pr_5 = t300;
        const double _qi_5 = t305;
        zout[2*((size_t)5*Ls + k)] = _pr_5;
        zout[2*((size_t)5*Ls + k) + 1] = _qi_5;
        const double _pr_6 = t330;
        const double _qi_6 = t331;
        zout[2*((size_t)6*Ls + k)] = _pr_6;
        zout[2*((size_t)6*Ls + k) + 1] = _qi_6;
        const double _pr_7 = t290;
        const double _qi_7 = t295;
        zout[2*((size_t)7*Ls + k)] = _pr_7;
        zout[2*((size_t)7*Ls + k) + 1] = _qi_7;
        const double _pr_8 = t280;
        const double _qi_8 = t285;
        zout[2*((size_t)8*Ls + k)] = _pr_8;
        zout[2*((size_t)8*Ls + k) + 1] = _qi_8;
    }
}

__attribute__((target("avx2,fma")))
void radix9_z_msz_bwd_avx2(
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
        _zsg9b_body(bp, bp, twg, Ls, count);
        bp += 2 * (size_t)9 * Ls;
        twg += 64;
    }
}
