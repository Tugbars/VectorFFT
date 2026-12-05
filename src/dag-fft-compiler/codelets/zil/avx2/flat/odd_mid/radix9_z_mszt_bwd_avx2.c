/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix9_z_mszt_bwd_avx2 - a backward stage of the flat chain, of radix 9, in place, with the
 * real and the imaginary parts apart in the registers.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   The data is interleaved in memory on both sides: the kernel takes the real and the imaginary
 *   parts apart as it loads, works on them without a shuffle, and joins them as it stores. One
 *   call runs Gs blocks. For each of the `count` columns k of a block, the backward DFT of the 9
 *   legs zin[2*(l*Ls + k)] is taken, and then output p, for p = 1..8, is multiplied by its
 *   twiddle: the transposed stage, for the backward transform of scrambled order. Output p goes
 *   to the place of leg p. Not normalized.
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
 *   stack, GCC 16.2 -O3    40 stores, 37 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 9 --zp-mszt --isa avx2 --uarch raptor_lake_avx2 --emit-c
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
        const __m256d t34 = _mm256_set1_pd(0.34202014332566888);
        const __m256d t40 = _mm256_set1_pd(0.98480775301220802);
        const __m256d t50 = _mm256_set1_pd(0.93969262078590832);
        const __m256d t52 = _mm256_set1_pd(0.49999999999999978);
        const __m256d t54 = _mm256_set1_pd(0.17364817766693041);
        const __m256d t56 = _mm256_set1_pd(0.76604444311897801);
        const __m256d t43 = _mm256_set1_pd(0.64278760968653925);
        const __m256d t37 = _mm256_set1_pd(0.86602540378443871);
        const __m256d t0 = lane_re_5;
        const __m256d t1 = lane_re_4;
        const __m256d t2 = _mm256_add_pd(t0, t1);
        const __m256d t64 = _mm256_sub_pd(t1, t0);
        const __m256d t3 = lane_re_6;
        const __m256d t4 = lane_re_3;
        const __m256d t5 = _mm256_add_pd(t3, t4);
        const __m256d t66 = _mm256_sub_pd(t4, t3);
        const __m256d t6 = lane_re_7;
        const __m256d t7 = lane_re_2;
        const __m256d t68 = _mm256_sub_pd(t7, t6);
        const __m256d t8 = _mm256_add_pd(t6, t7);
        const __m256d t9 = lane_re_8;
        const __m256d t10 = lane_re_1;
        const __m256d t11 = _mm256_add_pd(t9, t10);
        const __m256d t70 = _mm256_sub_pd(t10, t9);
        const __m256d t300 = _mm256_fnmadd_pd(t34, t64, _mm256_fnmadd_pd(t37, t66, _mm256_fnmsub_pd(t43, t70, _mm256_mul_pd(t40, t68))));
        const __m256d t312 = _mm256_fmadd_pd(t43, t64, _mm256_fmadd_pd(t37, t66, _mm256_fnmsub_pd(t40, t70, _mm256_mul_pd(t34, t68))));
        const __m256d t324 = _mm256_fmadd_pd(t40, t64, _mm256_fnmadd_pd(t37, t66, _mm256_fmsub_pd(t43, t68, _mm256_mul_pd(t34, t70))));
        const __m256d t357 = _mm256_sub_pd(_mm256_sub_pd(t68, t70), t64);
        const __m256d t12 = lane_re_0;
        const __m256d t247 = _mm256_fnmadd_pd(t2, t52, _mm256_add_pd(t5, _mm256_fnmadd_pd(t8, t52, _mm256_fnmadd_pd(t11, t52, t12))));
        const __m256d t295 = _mm256_fnmadd_pd(t2, t50, _mm256_fnmadd_pd(t5, t52, _mm256_fmadd_pd(t8, t54, _mm256_fmadd_pd(t11, t56, t12))));
        const __m256d t307 = _mm256_fmadd_pd(t2, t56, _mm256_fnmadd_pd(t5, t52, _mm256_fnmadd_pd(t8, t50, _mm256_fmadd_pd(t11, t54, t12))));
        const __m256d t319 = _mm256_fmadd_pd(t2, t54, _mm256_fnmadd_pd(t5, t52, _mm256_fmadd_pd(t8, t56, _mm256_fnmadd_pd(t11, t50, t12))));
        const __m256d t16 = _mm256_add_pd(t2, _mm256_add_pd(t5, _mm256_add_pd(t8, _mm256_add_pd(t11, t12))));
        const __m256d t17 = lane_im_5;
        const __m256d t18 = lane_im_4;
        const __m256d t19 = _mm256_add_pd(t17, t18);
        const __m256d t35 = _mm256_sub_pd(t18, t17);
        const __m256d t20 = lane_im_6;
        const __m256d t21 = lane_im_3;
        const __m256d t22 = _mm256_add_pd(t20, t21);
        const __m256d t38 = _mm256_sub_pd(t21, t20);
        const __m256d t23 = lane_im_7;
        const __m256d t24 = lane_im_2;
        const __m256d t41 = _mm256_sub_pd(t24, t23);
        const __m256d t25 = _mm256_add_pd(t23, t24);
        const __m256d t26 = lane_im_8;
        const __m256d t27 = lane_im_1;
        const __m256d t28 = _mm256_add_pd(t26, t27);
        const __m256d t44 = _mm256_sub_pd(t27, t26);
        const __m256d t293 = _mm256_fnmadd_pd(t34, t35, _mm256_fnmadd_pd(t37, t38, _mm256_fnmsub_pd(t43, t44, _mm256_mul_pd(t40, t41))));
        const __m256d t305 = _mm256_fmadd_pd(t35, t43, _mm256_fmadd_pd(t37, t38, _mm256_fnmsub_pd(t40, t44, _mm256_mul_pd(t34, t41))));
        const __m256d t317 = _mm256_fmadd_pd(t35, t40, _mm256_fnmadd_pd(t37, t38, _mm256_fmsub_pd(t41, t43, _mm256_mul_pd(t34, t44))));
        const __m256d t354 = _mm256_sub_pd(_mm256_sub_pd(t41, t44), t35);
        const __m256d t296 = _mm256_add_pd(t293, t295);
        const __m256d t308 = _mm256_add_pd(t305, t307);
        const __m256d t320 = _mm256_add_pd(t317, t319);
        const __m256d t328 = _mm256_sub_pd(t319, t317);
        const __m256d t332 = _mm256_sub_pd(t307, t305);
        const __m256d t336 = _mm256_sub_pd(t295, t293);
        const __m256d t366 = _mm256_fmadd_pd(t37, t354, t247);
        const __m256d t370 = _mm256_fnmadd_pd(t37, t354, t247);
        const __m256d t29 = lane_im_0;
        const __m256d t252 = _mm256_fnmadd_pd(t19, t52, _mm256_add_pd(t22, _mm256_fnmadd_pd(t25, t52, _mm256_fnmadd_pd(t28, t52, t29))));
        const __m256d t298 = _mm256_fnmadd_pd(t19, t50, _mm256_fnmadd_pd(t22, t52, _mm256_fmadd_pd(t25, t54, _mm256_fmadd_pd(t28, t56, t29))));
        const __m256d t310 = _mm256_fmadd_pd(t19, t56, _mm256_fnmadd_pd(t22, t52, _mm256_fnmadd_pd(t25, t50, _mm256_fmadd_pd(t28, t54, t29))));
        const __m256d t322 = _mm256_fmadd_pd(t19, t54, _mm256_fnmadd_pd(t22, t52, _mm256_fmadd_pd(t25, t56, _mm256_fnmadd_pd(t28, t50, t29))));
        const __m256d t33 = _mm256_add_pd(t19, _mm256_add_pd(t22, _mm256_add_pd(t25, _mm256_add_pd(t28, t29))));
        const __m256d t301 = _mm256_sub_pd(t298, t300);
        const __m256d t313 = _mm256_sub_pd(t310, t312);
        const __m256d t325 = _mm256_sub_pd(t322, t324);
        const __m256d t329 = _mm256_add_pd(t322, t324);
        const __m256d t333 = _mm256_add_pd(t310, t312);
        const __m256d t337 = _mm256_add_pd(t298, t300);
        const __m256d t367 = _mm256_fnmadd_pd(t37, t357, t252);
        const __m256d t371 = _mm256_fmadd_pd(t37, t357, t252);
        const __m256d t63 = _mm256_loadu_pd(&tw_re[0]);
        const __m256d t85 = _mm256_loadu_pd(&tw_re[4]);
        const __m256d t302 = _mm256_fnmadd_pd(t301, t85, _mm256_mul_pd(t296, t63));
        const __m256d t303 = _mm256_fmadd_pd(t296, t85, _mm256_mul_pd(t301, t63));
        const __m256d t103 = _mm256_loadu_pd(&tw_re[8]);
        const __m256d t119 = _mm256_loadu_pd(&tw_re[12]);
        const __m256d t314 = _mm256_fnmadd_pd(t313, t119, _mm256_mul_pd(t308, t103));
        const __m256d t315 = _mm256_fmadd_pd(t308, t119, _mm256_mul_pd(t313, t103));
        const __m256d t138 = _mm256_loadu_pd(&tw_re[16]);
        const __m256d t153 = _mm256_loadu_pd(&tw_re[20]);
        const __m256d t368 = _mm256_fnmadd_pd(t367, t153, _mm256_mul_pd(t366, t138));
        const __m256d t369 = _mm256_fmadd_pd(t366, t153, _mm256_mul_pd(t367, t138));
        const __m256d t171 = _mm256_loadu_pd(&tw_re[24]);
        const __m256d t187 = _mm256_loadu_pd(&tw_re[28]);
        const __m256d t326 = _mm256_fnmadd_pd(t325, t187, _mm256_mul_pd(t320, t171));
        const __m256d t327 = _mm256_fmadd_pd(t320, t187, _mm256_mul_pd(t325, t171));
        const __m256d t191 = _mm256_loadu_pd(&tw_re[32]);
        const __m256d t193 = _mm256_loadu_pd(&tw_re[36]);
        const __m256d t330 = _mm256_fnmadd_pd(t329, t193, _mm256_mul_pd(t328, t191));
        const __m256d t331 = _mm256_fmadd_pd(t328, t193, _mm256_mul_pd(t329, t191));
        const __m256d t197 = _mm256_loadu_pd(&tw_re[40]);
        const __m256d t199 = _mm256_loadu_pd(&tw_re[44]);
        const __m256d t372 = _mm256_fnmadd_pd(t371, t199, _mm256_mul_pd(t370, t197));
        const __m256d t373 = _mm256_fmadd_pd(t370, t199, _mm256_mul_pd(t371, t197));
        const __m256d t203 = _mm256_loadu_pd(&tw_re[48]);
        const __m256d t205 = _mm256_loadu_pd(&tw_re[52]);
        const __m256d t334 = _mm256_fnmadd_pd(t333, t205, _mm256_mul_pd(t332, t203));
        const __m256d t335 = _mm256_fmadd_pd(t332, t205, _mm256_mul_pd(t333, t203));
        const __m256d t209 = _mm256_loadu_pd(&tw_re[56]);
        const __m256d t211 = _mm256_loadu_pd(&tw_re[60]);
        const __m256d t338 = _mm256_fnmadd_pd(t337, t211, _mm256_mul_pd(t336, t209));
        const __m256d t339 = _mm256_fmadd_pd(t336, t211, _mm256_mul_pd(t337, t209));
        /* Z store edge (REINT) */
        const __m256d _pr_0 = t16;
        const __m256d _qi_0 = t33;
        _mm256_storeu_pd(&zout[2*(size_t)k], _mm256_unpacklo_pd(_pr_0, _qi_0));
        _mm256_storeu_pd(&zout[2*(size_t)k + 4], _mm256_unpackhi_pd(_pr_0, _qi_0));
        const __m256d _pr_1 = t302;
        const __m256d _qi_1 = t303;
        _mm256_storeu_pd(&zout[2*((size_t)1*Ls + k)], _mm256_unpacklo_pd(_pr_1, _qi_1));
        _mm256_storeu_pd(&zout[2*((size_t)1*Ls + k) + 4], _mm256_unpackhi_pd(_pr_1, _qi_1));
        const __m256d _pr_2 = t314;
        const __m256d _qi_2 = t315;
        _mm256_storeu_pd(&zout[2*((size_t)2*Ls + k)], _mm256_unpacklo_pd(_pr_2, _qi_2));
        _mm256_storeu_pd(&zout[2*((size_t)2*Ls + k) + 4], _mm256_unpackhi_pd(_pr_2, _qi_2));
        const __m256d _pr_3 = t368;
        const __m256d _qi_3 = t369;
        _mm256_storeu_pd(&zout[2*((size_t)3*Ls + k)], _mm256_unpacklo_pd(_pr_3, _qi_3));
        _mm256_storeu_pd(&zout[2*((size_t)3*Ls + k) + 4], _mm256_unpackhi_pd(_pr_3, _qi_3));
        const __m256d _pr_4 = t326;
        const __m256d _qi_4 = t327;
        _mm256_storeu_pd(&zout[2*((size_t)4*Ls + k)], _mm256_unpacklo_pd(_pr_4, _qi_4));
        _mm256_storeu_pd(&zout[2*((size_t)4*Ls + k) + 4], _mm256_unpackhi_pd(_pr_4, _qi_4));
        const __m256d _pr_5 = t330;
        const __m256d _qi_5 = t331;
        _mm256_storeu_pd(&zout[2*((size_t)5*Ls + k)], _mm256_unpacklo_pd(_pr_5, _qi_5));
        _mm256_storeu_pd(&zout[2*((size_t)5*Ls + k) + 4], _mm256_unpackhi_pd(_pr_5, _qi_5));
        const __m256d _pr_6 = t372;
        const __m256d _qi_6 = t373;
        _mm256_storeu_pd(&zout[2*((size_t)6*Ls + k)], _mm256_unpacklo_pd(_pr_6, _qi_6));
        _mm256_storeu_pd(&zout[2*((size_t)6*Ls + k) + 4], _mm256_unpackhi_pd(_pr_6, _qi_6));
        const __m256d _pr_7 = t334;
        const __m256d _qi_7 = t335;
        _mm256_storeu_pd(&zout[2*((size_t)7*Ls + k)], _mm256_unpacklo_pd(_pr_7, _qi_7));
        _mm256_storeu_pd(&zout[2*((size_t)7*Ls + k) + 4], _mm256_unpackhi_pd(_pr_7, _qi_7));
        const __m256d _pr_8 = t338;
        const __m256d _qi_8 = t339;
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
        const __m128d t34 = _mm_set1_pd(0.34202014332566888);
        const __m128d t40 = _mm_set1_pd(0.98480775301220802);
        const __m128d t50 = _mm_set1_pd(0.93969262078590832);
        const __m128d t52 = _mm_set1_pd(0.49999999999999978);
        const __m128d t54 = _mm_set1_pd(0.17364817766693041);
        const __m128d t56 = _mm_set1_pd(0.76604444311897801);
        const __m128d t43 = _mm_set1_pd(0.64278760968653925);
        const __m128d t37 = _mm_set1_pd(0.86602540378443871);
        const __m128d t0 = lane_re_5;
        const __m128d t1 = lane_re_4;
        const __m128d t2 = _mm_add_pd(t0, t1);
        const __m128d t64 = _mm_sub_pd(t1, t0);
        const __m128d t3 = lane_re_6;
        const __m128d t4 = lane_re_3;
        const __m128d t5 = _mm_add_pd(t3, t4);
        const __m128d t66 = _mm_sub_pd(t4, t3);
        const __m128d t6 = lane_re_7;
        const __m128d t7 = lane_re_2;
        const __m128d t68 = _mm_sub_pd(t7, t6);
        const __m128d t8 = _mm_add_pd(t6, t7);
        const __m128d t9 = lane_re_8;
        const __m128d t10 = lane_re_1;
        const __m128d t11 = _mm_add_pd(t9, t10);
        const __m128d t70 = _mm_sub_pd(t10, t9);
        const __m128d t300 = _mm_fnmadd_pd(t34, t64, _mm_fnmadd_pd(t37, t66, _mm_fnmsub_pd(t43, t70, _mm_mul_pd(t40, t68))));
        const __m128d t312 = _mm_fmadd_pd(t43, t64, _mm_fmadd_pd(t37, t66, _mm_fnmsub_pd(t40, t70, _mm_mul_pd(t34, t68))));
        const __m128d t324 = _mm_fmadd_pd(t40, t64, _mm_fnmadd_pd(t37, t66, _mm_fmsub_pd(t43, t68, _mm_mul_pd(t34, t70))));
        const __m128d t357 = _mm_sub_pd(_mm_sub_pd(t68, t70), t64);
        const __m128d t12 = lane_re_0;
        const __m128d t247 = _mm_fnmadd_pd(t2, t52, _mm_add_pd(t5, _mm_fnmadd_pd(t8, t52, _mm_fnmadd_pd(t11, t52, t12))));
        const __m128d t295 = _mm_fnmadd_pd(t2, t50, _mm_fnmadd_pd(t5, t52, _mm_fmadd_pd(t8, t54, _mm_fmadd_pd(t11, t56, t12))));
        const __m128d t307 = _mm_fmadd_pd(t2, t56, _mm_fnmadd_pd(t5, t52, _mm_fnmadd_pd(t8, t50, _mm_fmadd_pd(t11, t54, t12))));
        const __m128d t319 = _mm_fmadd_pd(t2, t54, _mm_fnmadd_pd(t5, t52, _mm_fmadd_pd(t8, t56, _mm_fnmadd_pd(t11, t50, t12))));
        const __m128d t16 = _mm_add_pd(t2, _mm_add_pd(t5, _mm_add_pd(t8, _mm_add_pd(t11, t12))));
        const __m128d t17 = lane_im_5;
        const __m128d t18 = lane_im_4;
        const __m128d t19 = _mm_add_pd(t17, t18);
        const __m128d t35 = _mm_sub_pd(t18, t17);
        const __m128d t20 = lane_im_6;
        const __m128d t21 = lane_im_3;
        const __m128d t22 = _mm_add_pd(t20, t21);
        const __m128d t38 = _mm_sub_pd(t21, t20);
        const __m128d t23 = lane_im_7;
        const __m128d t24 = lane_im_2;
        const __m128d t41 = _mm_sub_pd(t24, t23);
        const __m128d t25 = _mm_add_pd(t23, t24);
        const __m128d t26 = lane_im_8;
        const __m128d t27 = lane_im_1;
        const __m128d t28 = _mm_add_pd(t26, t27);
        const __m128d t44 = _mm_sub_pd(t27, t26);
        const __m128d t293 = _mm_fnmadd_pd(t34, t35, _mm_fnmadd_pd(t37, t38, _mm_fnmsub_pd(t43, t44, _mm_mul_pd(t40, t41))));
        const __m128d t305 = _mm_fmadd_pd(t35, t43, _mm_fmadd_pd(t37, t38, _mm_fnmsub_pd(t40, t44, _mm_mul_pd(t34, t41))));
        const __m128d t317 = _mm_fmadd_pd(t35, t40, _mm_fnmadd_pd(t37, t38, _mm_fmsub_pd(t41, t43, _mm_mul_pd(t34, t44))));
        const __m128d t354 = _mm_sub_pd(_mm_sub_pd(t41, t44), t35);
        const __m128d t296 = _mm_add_pd(t293, t295);
        const __m128d t308 = _mm_add_pd(t305, t307);
        const __m128d t320 = _mm_add_pd(t317, t319);
        const __m128d t328 = _mm_sub_pd(t319, t317);
        const __m128d t332 = _mm_sub_pd(t307, t305);
        const __m128d t336 = _mm_sub_pd(t295, t293);
        const __m128d t366 = _mm_fmadd_pd(t37, t354, t247);
        const __m128d t370 = _mm_fnmadd_pd(t37, t354, t247);
        const __m128d t29 = lane_im_0;
        const __m128d t252 = _mm_fnmadd_pd(t19, t52, _mm_add_pd(t22, _mm_fnmadd_pd(t25, t52, _mm_fnmadd_pd(t28, t52, t29))));
        const __m128d t298 = _mm_fnmadd_pd(t19, t50, _mm_fnmadd_pd(t22, t52, _mm_fmadd_pd(t25, t54, _mm_fmadd_pd(t28, t56, t29))));
        const __m128d t310 = _mm_fmadd_pd(t19, t56, _mm_fnmadd_pd(t22, t52, _mm_fnmadd_pd(t25, t50, _mm_fmadd_pd(t28, t54, t29))));
        const __m128d t322 = _mm_fmadd_pd(t19, t54, _mm_fnmadd_pd(t22, t52, _mm_fmadd_pd(t25, t56, _mm_fnmadd_pd(t28, t50, t29))));
        const __m128d t33 = _mm_add_pd(t19, _mm_add_pd(t22, _mm_add_pd(t25, _mm_add_pd(t28, t29))));
        const __m128d t301 = _mm_sub_pd(t298, t300);
        const __m128d t313 = _mm_sub_pd(t310, t312);
        const __m128d t325 = _mm_sub_pd(t322, t324);
        const __m128d t329 = _mm_add_pd(t322, t324);
        const __m128d t333 = _mm_add_pd(t310, t312);
        const __m128d t337 = _mm_add_pd(t298, t300);
        const __m128d t367 = _mm_fnmadd_pd(t37, t357, t252);
        const __m128d t371 = _mm_fmadd_pd(t37, t357, t252);
        const __m128d t63 = _mm_loadu_pd(&tw_re[0]);
        const __m128d t85 = _mm_loadu_pd(&tw_re[4]);
        const __m128d t302 = _mm_fnmadd_pd(t301, t85, _mm_mul_pd(t296, t63));
        const __m128d t303 = _mm_fmadd_pd(t296, t85, _mm_mul_pd(t301, t63));
        const __m128d t103 = _mm_loadu_pd(&tw_re[8]);
        const __m128d t119 = _mm_loadu_pd(&tw_re[12]);
        const __m128d t314 = _mm_fnmadd_pd(t313, t119, _mm_mul_pd(t308, t103));
        const __m128d t315 = _mm_fmadd_pd(t308, t119, _mm_mul_pd(t313, t103));
        const __m128d t138 = _mm_loadu_pd(&tw_re[16]);
        const __m128d t153 = _mm_loadu_pd(&tw_re[20]);
        const __m128d t368 = _mm_fnmadd_pd(t367, t153, _mm_mul_pd(t366, t138));
        const __m128d t369 = _mm_fmadd_pd(t366, t153, _mm_mul_pd(t367, t138));
        const __m128d t171 = _mm_loadu_pd(&tw_re[24]);
        const __m128d t187 = _mm_loadu_pd(&tw_re[28]);
        const __m128d t326 = _mm_fnmadd_pd(t325, t187, _mm_mul_pd(t320, t171));
        const __m128d t327 = _mm_fmadd_pd(t320, t187, _mm_mul_pd(t325, t171));
        const __m128d t191 = _mm_loadu_pd(&tw_re[32]);
        const __m128d t193 = _mm_loadu_pd(&tw_re[36]);
        const __m128d t330 = _mm_fnmadd_pd(t329, t193, _mm_mul_pd(t328, t191));
        const __m128d t331 = _mm_fmadd_pd(t328, t193, _mm_mul_pd(t329, t191));
        const __m128d t197 = _mm_loadu_pd(&tw_re[40]);
        const __m128d t199 = _mm_loadu_pd(&tw_re[44]);
        const __m128d t372 = _mm_fnmadd_pd(t371, t199, _mm_mul_pd(t370, t197));
        const __m128d t373 = _mm_fmadd_pd(t370, t199, _mm_mul_pd(t371, t197));
        const __m128d t203 = _mm_loadu_pd(&tw_re[48]);
        const __m128d t205 = _mm_loadu_pd(&tw_re[52]);
        const __m128d t334 = _mm_fnmadd_pd(t333, t205, _mm_mul_pd(t332, t203));
        const __m128d t335 = _mm_fmadd_pd(t332, t205, _mm_mul_pd(t333, t203));
        const __m128d t209 = _mm_loadu_pd(&tw_re[56]);
        const __m128d t211 = _mm_loadu_pd(&tw_re[60]);
        const __m128d t338 = _mm_fnmadd_pd(t337, t211, _mm_mul_pd(t336, t209));
        const __m128d t339 = _mm_fmadd_pd(t336, t211, _mm_mul_pd(t337, t209));
        /* Z store edge (REINT) */
        const __m128d _pr_0 = t16;
        const __m128d _qi_0 = t33;
        _mm_storeu_pd(&zout[2*(size_t)k], _mm_unpacklo_pd(_pr_0, _qi_0));
        _mm_storeu_pd(&zout[2*(size_t)k + 2], _mm_unpackhi_pd(_pr_0, _qi_0));
        const __m128d _pr_1 = t302;
        const __m128d _qi_1 = t303;
        _mm_storeu_pd(&zout[2*((size_t)1*Ls + k)], _mm_unpacklo_pd(_pr_1, _qi_1));
        _mm_storeu_pd(&zout[2*((size_t)1*Ls + k) + 2], _mm_unpackhi_pd(_pr_1, _qi_1));
        const __m128d _pr_2 = t314;
        const __m128d _qi_2 = t315;
        _mm_storeu_pd(&zout[2*((size_t)2*Ls + k)], _mm_unpacklo_pd(_pr_2, _qi_2));
        _mm_storeu_pd(&zout[2*((size_t)2*Ls + k) + 2], _mm_unpackhi_pd(_pr_2, _qi_2));
        const __m128d _pr_3 = t368;
        const __m128d _qi_3 = t369;
        _mm_storeu_pd(&zout[2*((size_t)3*Ls + k)], _mm_unpacklo_pd(_pr_3, _qi_3));
        _mm_storeu_pd(&zout[2*((size_t)3*Ls + k) + 2], _mm_unpackhi_pd(_pr_3, _qi_3));
        const __m128d _pr_4 = t326;
        const __m128d _qi_4 = t327;
        _mm_storeu_pd(&zout[2*((size_t)4*Ls + k)], _mm_unpacklo_pd(_pr_4, _qi_4));
        _mm_storeu_pd(&zout[2*((size_t)4*Ls + k) + 2], _mm_unpackhi_pd(_pr_4, _qi_4));
        const __m128d _pr_5 = t330;
        const __m128d _qi_5 = t331;
        _mm_storeu_pd(&zout[2*((size_t)5*Ls + k)], _mm_unpacklo_pd(_pr_5, _qi_5));
        _mm_storeu_pd(&zout[2*((size_t)5*Ls + k) + 2], _mm_unpackhi_pd(_pr_5, _qi_5));
        const __m128d _pr_6 = t372;
        const __m128d _qi_6 = t373;
        _mm_storeu_pd(&zout[2*((size_t)6*Ls + k)], _mm_unpacklo_pd(_pr_6, _qi_6));
        _mm_storeu_pd(&zout[2*((size_t)6*Ls + k) + 2], _mm_unpackhi_pd(_pr_6, _qi_6));
        const __m128d _pr_7 = t334;
        const __m128d _qi_7 = t335;
        _mm_storeu_pd(&zout[2*((size_t)7*Ls + k)], _mm_unpacklo_pd(_pr_7, _qi_7));
        _mm_storeu_pd(&zout[2*((size_t)7*Ls + k) + 2], _mm_unpackhi_pd(_pr_7, _qi_7));
        const __m128d _pr_8 = t338;
        const __m128d _qi_8 = t339;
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
        const double t34 = (0.34202014332566888);
        const double t40 = (0.98480775301220802);
        const double t50 = (0.93969262078590832);
        const double t52 = (0.49999999999999978);
        const double t54 = (0.17364817766693041);
        const double t56 = (0.76604444311897801);
        const double t43 = (0.64278760968653925);
        const double t37 = (0.86602540378443871);
        const double t0 = lane_re_5;
        const double t1 = lane_re_4;
        const double t2 = (t0 + t1);
        const double t64 = (t1 - t0);
        const double t3 = lane_re_6;
        const double t4 = lane_re_3;
        const double t5 = (t3 + t4);
        const double t66 = (t4 - t3);
        const double t6 = lane_re_7;
        const double t7 = lane_re_2;
        const double t68 = (t7 - t6);
        const double t8 = (t6 + t7);
        const double t9 = lane_re_8;
        const double t10 = lane_re_1;
        const double t11 = (t9 + t10);
        const double t70 = (t10 - t9);
        const double t300 = __builtin_fma(-(t34), t64, __builtin_fma(-(t37), t66, __builtin_fma(-(t43), t70, -((t40 * t68)))));
        const double t312 = __builtin_fma(t43, t64, __builtin_fma(t37, t66, __builtin_fma(-(t40), t70, -((t34 * t68)))));
        const double t324 = __builtin_fma(t40, t64, __builtin_fma(-(t37), t66, __builtin_fma(t43, t68, -((t34 * t70)))));
        const double t357 = ((t68 - t70) - t64);
        const double t12 = lane_re_0;
        const double t247 = __builtin_fma(-(t2), t52, (t5 + __builtin_fma(-(t8), t52, __builtin_fma(-(t11), t52, t12))));
        const double t295 = __builtin_fma(-(t2), t50, __builtin_fma(-(t5), t52, __builtin_fma(t8, t54, __builtin_fma(t11, t56, t12))));
        const double t307 = __builtin_fma(t2, t56, __builtin_fma(-(t5), t52, __builtin_fma(-(t8), t50, __builtin_fma(t11, t54, t12))));
        const double t319 = __builtin_fma(t2, t54, __builtin_fma(-(t5), t52, __builtin_fma(t8, t56, __builtin_fma(-(t11), t50, t12))));
        const double t16 = (t2 + (t5 + (t8 + (t11 + t12))));
        const double t17 = lane_im_5;
        const double t18 = lane_im_4;
        const double t19 = (t17 + t18);
        const double t35 = (t18 - t17);
        const double t20 = lane_im_6;
        const double t21 = lane_im_3;
        const double t22 = (t20 + t21);
        const double t38 = (t21 - t20);
        const double t23 = lane_im_7;
        const double t24 = lane_im_2;
        const double t41 = (t24 - t23);
        const double t25 = (t23 + t24);
        const double t26 = lane_im_8;
        const double t27 = lane_im_1;
        const double t28 = (t26 + t27);
        const double t44 = (t27 - t26);
        const double t293 = __builtin_fma(-(t34), t35, __builtin_fma(-(t37), t38, __builtin_fma(-(t43), t44, -((t40 * t41)))));
        const double t305 = __builtin_fma(t35, t43, __builtin_fma(t37, t38, __builtin_fma(-(t40), t44, -((t34 * t41)))));
        const double t317 = __builtin_fma(t35, t40, __builtin_fma(-(t37), t38, __builtin_fma(t41, t43, -((t34 * t44)))));
        const double t354 = ((t41 - t44) - t35);
        const double t296 = (t293 + t295);
        const double t308 = (t305 + t307);
        const double t320 = (t317 + t319);
        const double t328 = (t319 - t317);
        const double t332 = (t307 - t305);
        const double t336 = (t295 - t293);
        const double t366 = __builtin_fma(t37, t354, t247);
        const double t370 = __builtin_fma(-(t37), t354, t247);
        const double t29 = lane_im_0;
        const double t252 = __builtin_fma(-(t19), t52, (t22 + __builtin_fma(-(t25), t52, __builtin_fma(-(t28), t52, t29))));
        const double t298 = __builtin_fma(-(t19), t50, __builtin_fma(-(t22), t52, __builtin_fma(t25, t54, __builtin_fma(t28, t56, t29))));
        const double t310 = __builtin_fma(t19, t56, __builtin_fma(-(t22), t52, __builtin_fma(-(t25), t50, __builtin_fma(t28, t54, t29))));
        const double t322 = __builtin_fma(t19, t54, __builtin_fma(-(t22), t52, __builtin_fma(t25, t56, __builtin_fma(-(t28), t50, t29))));
        const double t33 = (t19 + (t22 + (t25 + (t28 + t29))));
        const double t301 = (t298 - t300);
        const double t313 = (t310 - t312);
        const double t325 = (t322 - t324);
        const double t329 = (t322 + t324);
        const double t333 = (t310 + t312);
        const double t337 = (t298 + t300);
        const double t367 = __builtin_fma(-(t37), t357, t252);
        const double t371 = __builtin_fma(t37, t357, t252);
        const double t63 = tw_re[0];
        const double t85 = tw_re[4];
        const double t302 = __builtin_fma(-(t301), t85, (t296 * t63));
        const double t303 = __builtin_fma(t296, t85, (t301 * t63));
        const double t103 = tw_re[8];
        const double t119 = tw_re[12];
        const double t314 = __builtin_fma(-(t313), t119, (t308 * t103));
        const double t315 = __builtin_fma(t308, t119, (t313 * t103));
        const double t138 = tw_re[16];
        const double t153 = tw_re[20];
        const double t368 = __builtin_fma(-(t367), t153, (t366 * t138));
        const double t369 = __builtin_fma(t366, t153, (t367 * t138));
        const double t171 = tw_re[24];
        const double t187 = tw_re[28];
        const double t326 = __builtin_fma(-(t325), t187, (t320 * t171));
        const double t327 = __builtin_fma(t320, t187, (t325 * t171));
        const double t191 = tw_re[32];
        const double t193 = tw_re[36];
        const double t330 = __builtin_fma(-(t329), t193, (t328 * t191));
        const double t331 = __builtin_fma(t328, t193, (t329 * t191));
        const double t197 = tw_re[40];
        const double t199 = tw_re[44];
        const double t372 = __builtin_fma(-(t371), t199, (t370 * t197));
        const double t373 = __builtin_fma(t370, t199, (t371 * t197));
        const double t203 = tw_re[48];
        const double t205 = tw_re[52];
        const double t334 = __builtin_fma(-(t333), t205, (t332 * t203));
        const double t335 = __builtin_fma(t332, t205, (t333 * t203));
        const double t209 = tw_re[56];
        const double t211 = tw_re[60];
        const double t338 = __builtin_fma(-(t337), t211, (t336 * t209));
        const double t339 = __builtin_fma(t336, t211, (t337 * t209));
        /* Z store edge (REINT) */
        const double _pr_0 = t16;
        const double _qi_0 = t33;
        zout[2*(size_t)k] = _pr_0;
        zout[2*(size_t)k + 1] = _qi_0;
        const double _pr_1 = t302;
        const double _qi_1 = t303;
        zout[2*((size_t)1*Ls + k)] = _pr_1;
        zout[2*((size_t)1*Ls + k) + 1] = _qi_1;
        const double _pr_2 = t314;
        const double _qi_2 = t315;
        zout[2*((size_t)2*Ls + k)] = _pr_2;
        zout[2*((size_t)2*Ls + k) + 1] = _qi_2;
        const double _pr_3 = t368;
        const double _qi_3 = t369;
        zout[2*((size_t)3*Ls + k)] = _pr_3;
        zout[2*((size_t)3*Ls + k) + 1] = _qi_3;
        const double _pr_4 = t326;
        const double _qi_4 = t327;
        zout[2*((size_t)4*Ls + k)] = _pr_4;
        zout[2*((size_t)4*Ls + k) + 1] = _qi_4;
        const double _pr_5 = t330;
        const double _qi_5 = t331;
        zout[2*((size_t)5*Ls + k)] = _pr_5;
        zout[2*((size_t)5*Ls + k) + 1] = _qi_5;
        const double _pr_6 = t372;
        const double _qi_6 = t373;
        zout[2*((size_t)6*Ls + k)] = _pr_6;
        zout[2*((size_t)6*Ls + k) + 1] = _qi_6;
        const double _pr_7 = t334;
        const double _qi_7 = t335;
        zout[2*((size_t)7*Ls + k)] = _pr_7;
        zout[2*((size_t)7*Ls + k) + 1] = _qi_7;
        const double _pr_8 = t338;
        const double _qi_8 = t339;
        zout[2*((size_t)8*Ls + k)] = _pr_8;
        zout[2*((size_t)8*Ls + k) + 1] = _qi_8;
    }
}

__attribute__((target("avx2,fma")))
void radix9_z_mszt_bwd_avx2(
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
