/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix7_z_mszt_bwd_avx2 - a backward stage of the flat chain, of radix 7, in place, with the
 * real and the imaginary parts apart in the registers.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   The data is interleaved in memory on both sides: the kernel takes the real and the imaginary
 *   parts apart as it loads, works on them without a shuffle, and joins them as it stores. One
 *   call runs Gs blocks. For each of the `count` columns k of a block, the backward DFT of the 7
 *   legs zin[2*(l*Ls + k)] is taken, and then output p, for p = 1..6, is multiplied by its
 *   twiddle: the transposed stage, for the backward transform of scrambled order. Output p goes
 *   to the place of leg p. Not normalized.
 *   tw_re holds, for each block, 6 records of 8 values: one cosine and then one sine, each
 *   broadcast to all the lanes. The kernel moves on by one set for each block. The caller passes
 *   the table conjugated. tw_im is not used.
 *   A kernel of the interleaved library: the caller's data is interleaved complex, and the work
 *   plane of ZTURN-T is in blocks of 4 real parts and then 4 imaginary parts.
 *   Any count of at least 1: 4 columns for each iteration of the main loop, then two columns in
 *   128-bit vectors, and then one column in scalar code.
 *
 * Figures, one iteration of the column loop: 4 columns
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             84: 18 add/sub, 12 mul, 54 fused multiply-add, 0 sign flips
 *   shuffles               28
 *   loads / stores         26 / 14
 *   values alive at once   23 at most, in the order written
 *   stack, GCC 16.2 -O3    22 stores, 22 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 7 --zp-mszt --isa avx2 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static __attribute__((always_inline)) inline void _zsg7b_body(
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
        /* SU-scheduled body (pipeline) */
        const __m256d t39 = _mm256_set1_pd(0.35689586789220945);
        const __m256d t27 = _mm256_set1_pd(0.55495813208737121);
        const __m256d t42 = _mm256_set1_pd(0.69202147163009586);
        const __m256d t31 = _mm256_set1_pd(0.80193773580483829);
        const __m256d t45 = _mm256_set1_pd(0.90096886790241915);
        const __m256d t35 = _mm256_set1_pd(0.97492791218182362);
        const __m256d t0 = lane_re_4;
        const __m256d t1 = lane_re_3;
        const __m256d t2 = _mm256_add_pd(t0, t1);
        const __m256d t50 = _mm256_sub_pd(t0, t1);
        const __m256d t3 = lane_re_5;
        const __m256d t4 = lane_re_2;
        const __m256d t5 = _mm256_add_pd(t3, t4);
        const __m256d t55 = _mm256_sub_pd(t3, t4);
        const __m256d t6 = lane_re_6;
        const __m256d t7 = lane_re_1;
        const __m256d t8 = _mm256_add_pd(t6, t7);
        const __m256d t52 = _mm256_sub_pd(t6, t7);
        const __m256d t234 = _mm256_fmadd_pd(t31, _mm256_fmadd_pd(t27, t50, t52), t55);
        const __m256d t248 = _mm256_fnmadd_pd(t31, _mm256_fmadd_pd(t27, t55, t50), t52);
        const __m256d t262 = _mm256_fnmadd_pd(t31, _mm256_fnmadd_pd(t27, t52, t55), t50);
        const __m256d t9 = lane_re_0;
        const __m256d t279 = _mm256_fnmadd_pd(t45, _mm256_fnmadd_pd(t42, _mm256_fnmadd_pd(t5, t39, t8), t2), t9);
        const __m256d t285 = _mm256_fnmadd_pd(t45, _mm256_fnmadd_pd(t42, _mm256_fnmadd_pd(t8, t39, t2), t5), t9);
        const __m256d t291 = _mm256_fnmadd_pd(t45, _mm256_fnmadd_pd(t42, _mm256_fnmadd_pd(t2, t39, t5), t8), t9);
        const __m256d t12 = _mm256_add_pd(t2, _mm256_add_pd(t5, _mm256_add_pd(t8, t9)));
        const __m256d t13 = lane_im_4;
        const __m256d t14 = lane_im_3;
        const __m256d t15 = _mm256_add_pd(t13, t14);
        const __m256d t26 = _mm256_sub_pd(t14, t13);
        const __m256d t16 = lane_im_5;
        const __m256d t17 = lane_im_2;
        const __m256d t18 = _mm256_add_pd(t16, t17);
        const __m256d t33 = _mm256_sub_pd(t17, t16);
        const __m256d t19 = lane_im_6;
        const __m256d t20 = lane_im_1;
        const __m256d t21 = _mm256_add_pd(t19, t20);
        const __m256d t29 = _mm256_sub_pd(t20, t19);
        const __m256d t228 = _mm256_fmadd_pd(t31, _mm256_fmadd_pd(t26, t27, t29), t33);
        const __m256d t242 = _mm256_fnmadd_pd(t31, _mm256_fmadd_pd(t27, t33, t26), t29);
        const __m256d t256 = _mm256_fnmadd_pd(t31, _mm256_fnmadd_pd(t27, t29, t33), t26);
        const __m256d t280 = _mm256_fnmadd_pd(t35, t228, t279);
        const __m256d t286 = _mm256_fnmadd_pd(t35, t242, t285);
        const __m256d t292 = _mm256_fnmadd_pd(t35, t256, t291);
        const __m256d t297 = _mm256_fmadd_pd(t35, t256, t291);
        const __m256d t301 = _mm256_fmadd_pd(t35, t242, t285);
        const __m256d t305 = _mm256_fmadd_pd(t35, t228, t279);
        const __m256d t22 = lane_im_0;
        const __m256d t281 = _mm256_fnmadd_pd(t45, _mm256_fnmadd_pd(t42, _mm256_fnmadd_pd(t18, t39, t21), t15), t22);
        const __m256d t287 = _mm256_fnmadd_pd(t45, _mm256_fnmadd_pd(t42, _mm256_fnmadd_pd(t21, t39, t15), t18), t22);
        const __m256d t293 = _mm256_fnmadd_pd(t45, _mm256_fnmadd_pd(t42, _mm256_fnmadd_pd(t15, t39, t18), t21), t22);
        const __m256d t25 = _mm256_add_pd(t15, _mm256_add_pd(t18, _mm256_add_pd(t21, t22)));
        const __m256d t282 = _mm256_fnmadd_pd(t35, t234, t281);
        const __m256d t288 = _mm256_fnmadd_pd(t35, t248, t287);
        const __m256d t294 = _mm256_fnmadd_pd(t35, t262, t293);
        const __m256d t298 = _mm256_fmadd_pd(t35, t262, t293);
        const __m256d t302 = _mm256_fmadd_pd(t35, t248, t287);
        const __m256d t306 = _mm256_fmadd_pd(t35, t234, t281);
        const __m256d t49 = _mm256_loadu_pd(&tw_re[0]);
        const __m256d t66 = _mm256_loadu_pd(&tw_re[4]);
        const __m256d t283 = _mm256_fnmadd_pd(t282, t66, _mm256_mul_pd(t280, t49));
        const __m256d t284 = _mm256_fmadd_pd(t280, t66, _mm256_mul_pd(t282, t49));
        const __m256d t82 = _mm256_loadu_pd(&tw_re[8]);
        const __m256d t96 = _mm256_loadu_pd(&tw_re[12]);
        const __m256d t289 = _mm256_fnmadd_pd(t288, t96, _mm256_mul_pd(t286, t82));
        const __m256d t290 = _mm256_fmadd_pd(t286, t96, _mm256_mul_pd(t288, t82));
        const __m256d t112 = _mm256_loadu_pd(&tw_re[16]);
        const __m256d t126 = _mm256_loadu_pd(&tw_re[20]);
        const __m256d t295 = _mm256_fnmadd_pd(t294, t126, _mm256_mul_pd(t292, t112));
        const __m256d t296 = _mm256_fmadd_pd(t292, t126, _mm256_mul_pd(t294, t112));
        const __m256d t130 = _mm256_loadu_pd(&tw_re[24]);
        const __m256d t132 = _mm256_loadu_pd(&tw_re[28]);
        const __m256d t299 = _mm256_fnmadd_pd(t298, t132, _mm256_mul_pd(t297, t130));
        const __m256d t300 = _mm256_fmadd_pd(t297, t132, _mm256_mul_pd(t298, t130));
        const __m256d t136 = _mm256_loadu_pd(&tw_re[32]);
        const __m256d t138 = _mm256_loadu_pd(&tw_re[36]);
        const __m256d t303 = _mm256_fnmadd_pd(t302, t138, _mm256_mul_pd(t301, t136));
        const __m256d t304 = _mm256_fmadd_pd(t301, t138, _mm256_mul_pd(t302, t136));
        const __m256d t142 = _mm256_loadu_pd(&tw_re[40]);
        const __m256d t144 = _mm256_loadu_pd(&tw_re[44]);
        const __m256d t307 = _mm256_fnmadd_pd(t306, t144, _mm256_mul_pd(t305, t142));
        const __m256d t308 = _mm256_fmadd_pd(t305, t144, _mm256_mul_pd(t306, t142));
        /* Z store edge (REINT) */
        const __m256d _pr_0 = t12;
        const __m256d _qi_0 = t25;
        _mm256_storeu_pd(&zout[2*(size_t)k], _mm256_unpacklo_pd(_pr_0, _qi_0));
        _mm256_storeu_pd(&zout[2*(size_t)k + 4], _mm256_unpackhi_pd(_pr_0, _qi_0));
        const __m256d _pr_1 = t283;
        const __m256d _qi_1 = t284;
        _mm256_storeu_pd(&zout[2*((size_t)1*Ls + k)], _mm256_unpacklo_pd(_pr_1, _qi_1));
        _mm256_storeu_pd(&zout[2*((size_t)1*Ls + k) + 4], _mm256_unpackhi_pd(_pr_1, _qi_1));
        const __m256d _pr_2 = t289;
        const __m256d _qi_2 = t290;
        _mm256_storeu_pd(&zout[2*((size_t)2*Ls + k)], _mm256_unpacklo_pd(_pr_2, _qi_2));
        _mm256_storeu_pd(&zout[2*((size_t)2*Ls + k) + 4], _mm256_unpackhi_pd(_pr_2, _qi_2));
        const __m256d _pr_3 = t295;
        const __m256d _qi_3 = t296;
        _mm256_storeu_pd(&zout[2*((size_t)3*Ls + k)], _mm256_unpacklo_pd(_pr_3, _qi_3));
        _mm256_storeu_pd(&zout[2*((size_t)3*Ls + k) + 4], _mm256_unpackhi_pd(_pr_3, _qi_3));
        const __m256d _pr_4 = t299;
        const __m256d _qi_4 = t300;
        _mm256_storeu_pd(&zout[2*((size_t)4*Ls + k)], _mm256_unpacklo_pd(_pr_4, _qi_4));
        _mm256_storeu_pd(&zout[2*((size_t)4*Ls + k) + 4], _mm256_unpackhi_pd(_pr_4, _qi_4));
        const __m256d _pr_5 = t303;
        const __m256d _qi_5 = t304;
        _mm256_storeu_pd(&zout[2*((size_t)5*Ls + k)], _mm256_unpacklo_pd(_pr_5, _qi_5));
        _mm256_storeu_pd(&zout[2*((size_t)5*Ls + k) + 4], _mm256_unpackhi_pd(_pr_5, _qi_5));
        const __m256d _pr_6 = t307;
        const __m256d _qi_6 = t308;
        _mm256_storeu_pd(&zout[2*((size_t)6*Ls + k)], _mm256_unpacklo_pd(_pr_6, _qi_6));
        _mm256_storeu_pd(&zout[2*((size_t)6*Ls + k) + 4], _mm256_unpackhi_pd(_pr_6, _qi_6));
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
        /* SU-scheduled body (pipeline) */
        const __m128d t39 = _mm_set1_pd(0.35689586789220945);
        const __m128d t27 = _mm_set1_pd(0.55495813208737121);
        const __m128d t42 = _mm_set1_pd(0.69202147163009586);
        const __m128d t31 = _mm_set1_pd(0.80193773580483829);
        const __m128d t45 = _mm_set1_pd(0.90096886790241915);
        const __m128d t35 = _mm_set1_pd(0.97492791218182362);
        const __m128d t0 = lane_re_4;
        const __m128d t1 = lane_re_3;
        const __m128d t2 = _mm_add_pd(t0, t1);
        const __m128d t50 = _mm_sub_pd(t0, t1);
        const __m128d t3 = lane_re_5;
        const __m128d t4 = lane_re_2;
        const __m128d t5 = _mm_add_pd(t3, t4);
        const __m128d t55 = _mm_sub_pd(t3, t4);
        const __m128d t6 = lane_re_6;
        const __m128d t7 = lane_re_1;
        const __m128d t8 = _mm_add_pd(t6, t7);
        const __m128d t52 = _mm_sub_pd(t6, t7);
        const __m128d t234 = _mm_fmadd_pd(t31, _mm_fmadd_pd(t27, t50, t52), t55);
        const __m128d t248 = _mm_fnmadd_pd(t31, _mm_fmadd_pd(t27, t55, t50), t52);
        const __m128d t262 = _mm_fnmadd_pd(t31, _mm_fnmadd_pd(t27, t52, t55), t50);
        const __m128d t9 = lane_re_0;
        const __m128d t279 = _mm_fnmadd_pd(t45, _mm_fnmadd_pd(t42, _mm_fnmadd_pd(t5, t39, t8), t2), t9);
        const __m128d t285 = _mm_fnmadd_pd(t45, _mm_fnmadd_pd(t42, _mm_fnmadd_pd(t8, t39, t2), t5), t9);
        const __m128d t291 = _mm_fnmadd_pd(t45, _mm_fnmadd_pd(t42, _mm_fnmadd_pd(t2, t39, t5), t8), t9);
        const __m128d t12 = _mm_add_pd(t2, _mm_add_pd(t5, _mm_add_pd(t8, t9)));
        const __m128d t13 = lane_im_4;
        const __m128d t14 = lane_im_3;
        const __m128d t15 = _mm_add_pd(t13, t14);
        const __m128d t26 = _mm_sub_pd(t14, t13);
        const __m128d t16 = lane_im_5;
        const __m128d t17 = lane_im_2;
        const __m128d t18 = _mm_add_pd(t16, t17);
        const __m128d t33 = _mm_sub_pd(t17, t16);
        const __m128d t19 = lane_im_6;
        const __m128d t20 = lane_im_1;
        const __m128d t21 = _mm_add_pd(t19, t20);
        const __m128d t29 = _mm_sub_pd(t20, t19);
        const __m128d t228 = _mm_fmadd_pd(t31, _mm_fmadd_pd(t26, t27, t29), t33);
        const __m128d t242 = _mm_fnmadd_pd(t31, _mm_fmadd_pd(t27, t33, t26), t29);
        const __m128d t256 = _mm_fnmadd_pd(t31, _mm_fnmadd_pd(t27, t29, t33), t26);
        const __m128d t280 = _mm_fnmadd_pd(t35, t228, t279);
        const __m128d t286 = _mm_fnmadd_pd(t35, t242, t285);
        const __m128d t292 = _mm_fnmadd_pd(t35, t256, t291);
        const __m128d t297 = _mm_fmadd_pd(t35, t256, t291);
        const __m128d t301 = _mm_fmadd_pd(t35, t242, t285);
        const __m128d t305 = _mm_fmadd_pd(t35, t228, t279);
        const __m128d t22 = lane_im_0;
        const __m128d t281 = _mm_fnmadd_pd(t45, _mm_fnmadd_pd(t42, _mm_fnmadd_pd(t18, t39, t21), t15), t22);
        const __m128d t287 = _mm_fnmadd_pd(t45, _mm_fnmadd_pd(t42, _mm_fnmadd_pd(t21, t39, t15), t18), t22);
        const __m128d t293 = _mm_fnmadd_pd(t45, _mm_fnmadd_pd(t42, _mm_fnmadd_pd(t15, t39, t18), t21), t22);
        const __m128d t25 = _mm_add_pd(t15, _mm_add_pd(t18, _mm_add_pd(t21, t22)));
        const __m128d t282 = _mm_fnmadd_pd(t35, t234, t281);
        const __m128d t288 = _mm_fnmadd_pd(t35, t248, t287);
        const __m128d t294 = _mm_fnmadd_pd(t35, t262, t293);
        const __m128d t298 = _mm_fmadd_pd(t35, t262, t293);
        const __m128d t302 = _mm_fmadd_pd(t35, t248, t287);
        const __m128d t306 = _mm_fmadd_pd(t35, t234, t281);
        const __m128d t49 = _mm_loadu_pd(&tw_re[0]);
        const __m128d t66 = _mm_loadu_pd(&tw_re[4]);
        const __m128d t283 = _mm_fnmadd_pd(t282, t66, _mm_mul_pd(t280, t49));
        const __m128d t284 = _mm_fmadd_pd(t280, t66, _mm_mul_pd(t282, t49));
        const __m128d t82 = _mm_loadu_pd(&tw_re[8]);
        const __m128d t96 = _mm_loadu_pd(&tw_re[12]);
        const __m128d t289 = _mm_fnmadd_pd(t288, t96, _mm_mul_pd(t286, t82));
        const __m128d t290 = _mm_fmadd_pd(t286, t96, _mm_mul_pd(t288, t82));
        const __m128d t112 = _mm_loadu_pd(&tw_re[16]);
        const __m128d t126 = _mm_loadu_pd(&tw_re[20]);
        const __m128d t295 = _mm_fnmadd_pd(t294, t126, _mm_mul_pd(t292, t112));
        const __m128d t296 = _mm_fmadd_pd(t292, t126, _mm_mul_pd(t294, t112));
        const __m128d t130 = _mm_loadu_pd(&tw_re[24]);
        const __m128d t132 = _mm_loadu_pd(&tw_re[28]);
        const __m128d t299 = _mm_fnmadd_pd(t298, t132, _mm_mul_pd(t297, t130));
        const __m128d t300 = _mm_fmadd_pd(t297, t132, _mm_mul_pd(t298, t130));
        const __m128d t136 = _mm_loadu_pd(&tw_re[32]);
        const __m128d t138 = _mm_loadu_pd(&tw_re[36]);
        const __m128d t303 = _mm_fnmadd_pd(t302, t138, _mm_mul_pd(t301, t136));
        const __m128d t304 = _mm_fmadd_pd(t301, t138, _mm_mul_pd(t302, t136));
        const __m128d t142 = _mm_loadu_pd(&tw_re[40]);
        const __m128d t144 = _mm_loadu_pd(&tw_re[44]);
        const __m128d t307 = _mm_fnmadd_pd(t306, t144, _mm_mul_pd(t305, t142));
        const __m128d t308 = _mm_fmadd_pd(t305, t144, _mm_mul_pd(t306, t142));
        /* Z store edge (REINT) */
        const __m128d _pr_0 = t12;
        const __m128d _qi_0 = t25;
        _mm_storeu_pd(&zout[2*(size_t)k], _mm_unpacklo_pd(_pr_0, _qi_0));
        _mm_storeu_pd(&zout[2*(size_t)k + 2], _mm_unpackhi_pd(_pr_0, _qi_0));
        const __m128d _pr_1 = t283;
        const __m128d _qi_1 = t284;
        _mm_storeu_pd(&zout[2*((size_t)1*Ls + k)], _mm_unpacklo_pd(_pr_1, _qi_1));
        _mm_storeu_pd(&zout[2*((size_t)1*Ls + k) + 2], _mm_unpackhi_pd(_pr_1, _qi_1));
        const __m128d _pr_2 = t289;
        const __m128d _qi_2 = t290;
        _mm_storeu_pd(&zout[2*((size_t)2*Ls + k)], _mm_unpacklo_pd(_pr_2, _qi_2));
        _mm_storeu_pd(&zout[2*((size_t)2*Ls + k) + 2], _mm_unpackhi_pd(_pr_2, _qi_2));
        const __m128d _pr_3 = t295;
        const __m128d _qi_3 = t296;
        _mm_storeu_pd(&zout[2*((size_t)3*Ls + k)], _mm_unpacklo_pd(_pr_3, _qi_3));
        _mm_storeu_pd(&zout[2*((size_t)3*Ls + k) + 2], _mm_unpackhi_pd(_pr_3, _qi_3));
        const __m128d _pr_4 = t299;
        const __m128d _qi_4 = t300;
        _mm_storeu_pd(&zout[2*((size_t)4*Ls + k)], _mm_unpacklo_pd(_pr_4, _qi_4));
        _mm_storeu_pd(&zout[2*((size_t)4*Ls + k) + 2], _mm_unpackhi_pd(_pr_4, _qi_4));
        const __m128d _pr_5 = t303;
        const __m128d _qi_5 = t304;
        _mm_storeu_pd(&zout[2*((size_t)5*Ls + k)], _mm_unpacklo_pd(_pr_5, _qi_5));
        _mm_storeu_pd(&zout[2*((size_t)5*Ls + k) + 2], _mm_unpackhi_pd(_pr_5, _qi_5));
        const __m128d _pr_6 = t307;
        const __m128d _qi_6 = t308;
        _mm_storeu_pd(&zout[2*((size_t)6*Ls + k)], _mm_unpacklo_pd(_pr_6, _qi_6));
        _mm_storeu_pd(&zout[2*((size_t)6*Ls + k) + 2], _mm_unpackhi_pd(_pr_6, _qi_6));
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
        /* SU-scheduled body (pipeline) */
        const double t39 = (0.35689586789220945);
        const double t27 = (0.55495813208737121);
        const double t42 = (0.69202147163009586);
        const double t31 = (0.80193773580483829);
        const double t45 = (0.90096886790241915);
        const double t35 = (0.97492791218182362);
        const double t0 = lane_re_4;
        const double t1 = lane_re_3;
        const double t2 = (t0 + t1);
        const double t50 = (t0 - t1);
        const double t3 = lane_re_5;
        const double t4 = lane_re_2;
        const double t5 = (t3 + t4);
        const double t55 = (t3 - t4);
        const double t6 = lane_re_6;
        const double t7 = lane_re_1;
        const double t8 = (t6 + t7);
        const double t52 = (t6 - t7);
        const double t234 = __builtin_fma(t31, __builtin_fma(t27, t50, t52), t55);
        const double t248 = __builtin_fma(-(t31), __builtin_fma(t27, t55, t50), t52);
        const double t262 = __builtin_fma(-(t31), __builtin_fma(-(t27), t52, t55), t50);
        const double t9 = lane_re_0;
        const double t279 = __builtin_fma(-(t45), __builtin_fma(-(t42), __builtin_fma(-(t5), t39, t8), t2), t9);
        const double t285 = __builtin_fma(-(t45), __builtin_fma(-(t42), __builtin_fma(-(t8), t39, t2), t5), t9);
        const double t291 = __builtin_fma(-(t45), __builtin_fma(-(t42), __builtin_fma(-(t2), t39, t5), t8), t9);
        const double t12 = (t2 + (t5 + (t8 + t9)));
        const double t13 = lane_im_4;
        const double t14 = lane_im_3;
        const double t15 = (t13 + t14);
        const double t26 = (t14 - t13);
        const double t16 = lane_im_5;
        const double t17 = lane_im_2;
        const double t18 = (t16 + t17);
        const double t33 = (t17 - t16);
        const double t19 = lane_im_6;
        const double t20 = lane_im_1;
        const double t21 = (t19 + t20);
        const double t29 = (t20 - t19);
        const double t228 = __builtin_fma(t31, __builtin_fma(t26, t27, t29), t33);
        const double t242 = __builtin_fma(-(t31), __builtin_fma(t27, t33, t26), t29);
        const double t256 = __builtin_fma(-(t31), __builtin_fma(-(t27), t29, t33), t26);
        const double t280 = __builtin_fma(-(t35), t228, t279);
        const double t286 = __builtin_fma(-(t35), t242, t285);
        const double t292 = __builtin_fma(-(t35), t256, t291);
        const double t297 = __builtin_fma(t35, t256, t291);
        const double t301 = __builtin_fma(t35, t242, t285);
        const double t305 = __builtin_fma(t35, t228, t279);
        const double t22 = lane_im_0;
        const double t281 = __builtin_fma(-(t45), __builtin_fma(-(t42), __builtin_fma(-(t18), t39, t21), t15), t22);
        const double t287 = __builtin_fma(-(t45), __builtin_fma(-(t42), __builtin_fma(-(t21), t39, t15), t18), t22);
        const double t293 = __builtin_fma(-(t45), __builtin_fma(-(t42), __builtin_fma(-(t15), t39, t18), t21), t22);
        const double t25 = (t15 + (t18 + (t21 + t22)));
        const double t282 = __builtin_fma(-(t35), t234, t281);
        const double t288 = __builtin_fma(-(t35), t248, t287);
        const double t294 = __builtin_fma(-(t35), t262, t293);
        const double t298 = __builtin_fma(t35, t262, t293);
        const double t302 = __builtin_fma(t35, t248, t287);
        const double t306 = __builtin_fma(t35, t234, t281);
        const double t49 = tw_re[0];
        const double t66 = tw_re[4];
        const double t283 = __builtin_fma(-(t282), t66, (t280 * t49));
        const double t284 = __builtin_fma(t280, t66, (t282 * t49));
        const double t82 = tw_re[8];
        const double t96 = tw_re[12];
        const double t289 = __builtin_fma(-(t288), t96, (t286 * t82));
        const double t290 = __builtin_fma(t286, t96, (t288 * t82));
        const double t112 = tw_re[16];
        const double t126 = tw_re[20];
        const double t295 = __builtin_fma(-(t294), t126, (t292 * t112));
        const double t296 = __builtin_fma(t292, t126, (t294 * t112));
        const double t130 = tw_re[24];
        const double t132 = tw_re[28];
        const double t299 = __builtin_fma(-(t298), t132, (t297 * t130));
        const double t300 = __builtin_fma(t297, t132, (t298 * t130));
        const double t136 = tw_re[32];
        const double t138 = tw_re[36];
        const double t303 = __builtin_fma(-(t302), t138, (t301 * t136));
        const double t304 = __builtin_fma(t301, t138, (t302 * t136));
        const double t142 = tw_re[40];
        const double t144 = tw_re[44];
        const double t307 = __builtin_fma(-(t306), t144, (t305 * t142));
        const double t308 = __builtin_fma(t305, t144, (t306 * t142));
        /* Z store edge (REINT) */
        const double _pr_0 = t12;
        const double _qi_0 = t25;
        zout[2*(size_t)k] = _pr_0;
        zout[2*(size_t)k + 1] = _qi_0;
        const double _pr_1 = t283;
        const double _qi_1 = t284;
        zout[2*((size_t)1*Ls + k)] = _pr_1;
        zout[2*((size_t)1*Ls + k) + 1] = _qi_1;
        const double _pr_2 = t289;
        const double _qi_2 = t290;
        zout[2*((size_t)2*Ls + k)] = _pr_2;
        zout[2*((size_t)2*Ls + k) + 1] = _qi_2;
        const double _pr_3 = t295;
        const double _qi_3 = t296;
        zout[2*((size_t)3*Ls + k)] = _pr_3;
        zout[2*((size_t)3*Ls + k) + 1] = _qi_3;
        const double _pr_4 = t299;
        const double _qi_4 = t300;
        zout[2*((size_t)4*Ls + k)] = _pr_4;
        zout[2*((size_t)4*Ls + k) + 1] = _qi_4;
        const double _pr_5 = t303;
        const double _qi_5 = t304;
        zout[2*((size_t)5*Ls + k)] = _pr_5;
        zout[2*((size_t)5*Ls + k) + 1] = _qi_5;
        const double _pr_6 = t307;
        const double _qi_6 = t308;
        zout[2*((size_t)6*Ls + k)] = _pr_6;
        zout[2*((size_t)6*Ls + k) + 1] = _qi_6;
    }
}

__attribute__((target("avx2,fma")))
void radix7_z_mszt_bwd_avx2(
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
        _zsg7b_body(bp, bp, twg, Ls, count);
        bp += 2 * (size_t)7 * Ls;
        twg += 48;
    }
}
