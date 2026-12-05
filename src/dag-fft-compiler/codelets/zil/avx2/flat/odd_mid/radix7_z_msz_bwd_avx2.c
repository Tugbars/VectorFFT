/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix7_z_msz_bwd_avx2 - a backward stage of the flat chain, of radix 7, in place, with the real
 * and the imaginary parts apart in the registers.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   The data is interleaved in memory on both sides: the kernel takes the real and the imaginary
 *   parts apart as it loads, works on them without a shuffle, and joins them as it stores. One
 *   call runs Gs blocks. For each of the `count` columns k of a block, leg l, for l = 1..6, is
 *   multiplied by its twiddle, and then the backward DFT of the 7 legs zin[2*(l*Ls + k)] is
 *   taken. Output p goes to the place of leg p. Not normalized.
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
 *   values alive at once   24 at most, in the order written
 *   stack, GCC 16.2 -O3    22 stores, 19 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 7 --zp-mszb --isa avx2 --uarch raptor_lake_avx2 --emit-c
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
        const __m256d t50 = _mm256_set1_pd(0.35689586789220945);
        const __m256d t13 = _mm256_set1_pd(0.55495813208737121);
        const __m256d t54 = _mm256_set1_pd(0.69202147163009586);
        const __m256d t29 = _mm256_set1_pd(0.80193773580483829);
        const __m256d t58 = _mm256_set1_pd(0.90096886790241915);
        const __m256d t45 = _mm256_set1_pd(0.97492791218182362);
        const __m256d t0 = lane_re_4;
        const __m256d t1 = _mm256_loadu_pd(&tw_re[28]);
        const __m256d t2 = lane_im_4;
        const __m256d t3 = _mm256_loadu_pd(&tw_re[24]);
        const __m256d t4 = _mm256_fnmadd_pd(t2, t1, _mm256_mul_pd(t0, t3));
        const __m256d t5 = _mm256_fmadd_pd(t0, t1, _mm256_mul_pd(t2, t3));
        const __m256d t6 = lane_re_3;
        const __m256d t7 = _mm256_loadu_pd(&tw_re[20]);
        const __m256d t8 = lane_im_3;
        const __m256d t9 = _mm256_loadu_pd(&tw_re[16]);
        const __m256d t10 = _mm256_fnmadd_pd(t8, t7, _mm256_mul_pd(t6, t9));
        const __m256d t11 = _mm256_fmadd_pd(t6, t7, _mm256_mul_pd(t8, t9));
        const __m256d t56 = _mm256_add_pd(t4, t10);
        const __m256d t77 = _mm256_add_pd(t5, t11);
        const __m256d t12 = _mm256_sub_pd(t11, t5);
        const __m256d t63 = _mm256_sub_pd(t4, t10);
        const __m256d t15 = lane_re_6;
        const __m256d t16 = _mm256_loadu_pd(&tw_re[44]);
        const __m256d t17 = lane_im_6;
        const __m256d t18 = _mm256_loadu_pd(&tw_re[40]);
        const __m256d t19 = _mm256_fnmadd_pd(t17, t16, _mm256_mul_pd(t15, t18));
        const __m256d t20 = _mm256_fmadd_pd(t15, t16, _mm256_mul_pd(t17, t18));
        const __m256d t21 = lane_re_1;
        const __m256d t22 = _mm256_loadu_pd(&tw_re[4]);
        const __m256d t23 = lane_im_1;
        const __m256d t24 = _mm256_loadu_pd(&tw_re[0]);
        const __m256d t25 = _mm256_fnmadd_pd(t23, t22, _mm256_mul_pd(t21, t24));
        const __m256d t26 = _mm256_fmadd_pd(t21, t22, _mm256_mul_pd(t23, t24));
        const __m256d t52 = _mm256_add_pd(t19, t25);
        const __m256d t74 = _mm256_add_pd(t20, t26);
        const __m256d t27 = _mm256_sub_pd(t26, t20);
        const __m256d t65 = _mm256_sub_pd(t19, t25);
        const __m256d t31 = lane_re_5;
        const __m256d t32 = _mm256_loadu_pd(&tw_re[36]);
        const __m256d t33 = lane_im_5;
        const __m256d t34 = _mm256_loadu_pd(&tw_re[32]);
        const __m256d t35 = _mm256_fnmadd_pd(t33, t32, _mm256_mul_pd(t31, t34));
        const __m256d t36 = _mm256_fmadd_pd(t31, t32, _mm256_mul_pd(t33, t34));
        const __m256d t37 = lane_re_2;
        const __m256d t38 = _mm256_loadu_pd(&tw_re[12]);
        const __m256d t39 = lane_im_2;
        const __m256d t40 = _mm256_loadu_pd(&tw_re[8]);
        const __m256d t41 = _mm256_fnmadd_pd(t39, t38, _mm256_mul_pd(t37, t40));
        const __m256d t42 = _mm256_fmadd_pd(t37, t38, _mm256_mul_pd(t39, t40));
        const __m256d t49 = _mm256_add_pd(t35, t41);
        const __m256d t72 = _mm256_add_pd(t36, t42);
        const __m256d t43 = _mm256_sub_pd(t42, t36);
        const __m256d t68 = _mm256_sub_pd(t35, t41);
        const __m256d t213 = _mm256_fmadd_pd(t29, _mm256_fmadd_pd(t12, t13, t27), t43);
        const __m256d t219 = _mm256_fmadd_pd(t29, _mm256_fmadd_pd(t13, t63, t65), t68);
        const __m256d t225 = _mm256_fnmadd_pd(t29, _mm256_fmadd_pd(t13, t43, t12), t27);
        const __m256d t231 = _mm256_fnmadd_pd(t29, _mm256_fmadd_pd(t13, t68, t63), t65);
        const __m256d t237 = _mm256_fnmadd_pd(t29, _mm256_fnmadd_pd(t13, t27, t43), t12);
        const __m256d t243 = _mm256_fnmadd_pd(t29, _mm256_fnmadd_pd(t13, t65, t68), t63);
        const __m256d t60 = lane_re_0;
        const __m256d t143 = _mm256_add_pd(t56, _mm256_add_pd(t49, _mm256_add_pd(t52, t60)));
        const __m256d t255 = _mm256_fnmadd_pd(t58, _mm256_fnmadd_pd(t54, _mm256_fnmadd_pd(t49, t50, t52), t56), t60);
        const __m256d t256 = _mm256_fmadd_pd(t45, t213, t255);
        const __m256d t271 = _mm256_fnmadd_pd(t45, t213, t255);
        const __m256d t259 = _mm256_fnmadd_pd(t58, _mm256_fnmadd_pd(t54, _mm256_fnmadd_pd(t50, t52, t56), t49), t60);
        const __m256d t260 = _mm256_fmadd_pd(t45, t225, t259);
        const __m256d t269 = _mm256_fnmadd_pd(t45, t225, t259);
        const __m256d t263 = _mm256_fnmadd_pd(t58, _mm256_fnmadd_pd(t54, _mm256_fnmadd_pd(t50, t56, t49), t52), t60);
        const __m256d t264 = _mm256_fmadd_pd(t45, t237, t263);
        const __m256d t267 = _mm256_fnmadd_pd(t45, t237, t263);
        const __m256d t80 = lane_im_0;
        const __m256d t146 = _mm256_add_pd(t77, _mm256_add_pd(t72, _mm256_add_pd(t74, t80)));
        const __m256d t257 = _mm256_fnmadd_pd(t58, _mm256_fnmadd_pd(t54, _mm256_fnmadd_pd(t50, t72, t74), t77), t80);
        const __m256d t258 = _mm256_fmadd_pd(t45, t219, t257);
        const __m256d t272 = _mm256_fnmadd_pd(t45, t219, t257);
        const __m256d t261 = _mm256_fnmadd_pd(t58, _mm256_fnmadd_pd(t54, _mm256_fnmadd_pd(t50, t74, t77), t72), t80);
        const __m256d t262 = _mm256_fmadd_pd(t45, t231, t261);
        const __m256d t270 = _mm256_fnmadd_pd(t45, t231, t261);
        const __m256d t265 = _mm256_fnmadd_pd(t58, _mm256_fnmadd_pd(t54, _mm256_fnmadd_pd(t50, t77, t72), t74), t80);
        const __m256d t266 = _mm256_fmadd_pd(t45, t243, t265);
        const __m256d t268 = _mm256_fnmadd_pd(t45, t243, t265);
        /* Z store edge (REINT) */
        const __m256d _pr_0 = t143;
        const __m256d _qi_0 = t146;
        _mm256_storeu_pd(&zout[2*(size_t)k], _mm256_unpacklo_pd(_pr_0, _qi_0));
        _mm256_storeu_pd(&zout[2*(size_t)k + 4], _mm256_unpackhi_pd(_pr_0, _qi_0));
        const __m256d _pr_1 = t271;
        const __m256d _qi_1 = t272;
        _mm256_storeu_pd(&zout[2*((size_t)1*Ls + k)], _mm256_unpacklo_pd(_pr_1, _qi_1));
        _mm256_storeu_pd(&zout[2*((size_t)1*Ls + k) + 4], _mm256_unpackhi_pd(_pr_1, _qi_1));
        const __m256d _pr_2 = t269;
        const __m256d _qi_2 = t270;
        _mm256_storeu_pd(&zout[2*((size_t)2*Ls + k)], _mm256_unpacklo_pd(_pr_2, _qi_2));
        _mm256_storeu_pd(&zout[2*((size_t)2*Ls + k) + 4], _mm256_unpackhi_pd(_pr_2, _qi_2));
        const __m256d _pr_3 = t267;
        const __m256d _qi_3 = t268;
        _mm256_storeu_pd(&zout[2*((size_t)3*Ls + k)], _mm256_unpacklo_pd(_pr_3, _qi_3));
        _mm256_storeu_pd(&zout[2*((size_t)3*Ls + k) + 4], _mm256_unpackhi_pd(_pr_3, _qi_3));
        const __m256d _pr_4 = t264;
        const __m256d _qi_4 = t266;
        _mm256_storeu_pd(&zout[2*((size_t)4*Ls + k)], _mm256_unpacklo_pd(_pr_4, _qi_4));
        _mm256_storeu_pd(&zout[2*((size_t)4*Ls + k) + 4], _mm256_unpackhi_pd(_pr_4, _qi_4));
        const __m256d _pr_5 = t260;
        const __m256d _qi_5 = t262;
        _mm256_storeu_pd(&zout[2*((size_t)5*Ls + k)], _mm256_unpacklo_pd(_pr_5, _qi_5));
        _mm256_storeu_pd(&zout[2*((size_t)5*Ls + k) + 4], _mm256_unpackhi_pd(_pr_5, _qi_5));
        const __m256d _pr_6 = t256;
        const __m256d _qi_6 = t258;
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
        const __m128d t50 = _mm_set1_pd(0.35689586789220945);
        const __m128d t13 = _mm_set1_pd(0.55495813208737121);
        const __m128d t54 = _mm_set1_pd(0.69202147163009586);
        const __m128d t29 = _mm_set1_pd(0.80193773580483829);
        const __m128d t58 = _mm_set1_pd(0.90096886790241915);
        const __m128d t45 = _mm_set1_pd(0.97492791218182362);
        const __m128d t0 = lane_re_4;
        const __m128d t1 = _mm_loadu_pd(&tw_re[28]);
        const __m128d t2 = lane_im_4;
        const __m128d t3 = _mm_loadu_pd(&tw_re[24]);
        const __m128d t4 = _mm_fnmadd_pd(t2, t1, _mm_mul_pd(t0, t3));
        const __m128d t5 = _mm_fmadd_pd(t0, t1, _mm_mul_pd(t2, t3));
        const __m128d t6 = lane_re_3;
        const __m128d t7 = _mm_loadu_pd(&tw_re[20]);
        const __m128d t8 = lane_im_3;
        const __m128d t9 = _mm_loadu_pd(&tw_re[16]);
        const __m128d t10 = _mm_fnmadd_pd(t8, t7, _mm_mul_pd(t6, t9));
        const __m128d t11 = _mm_fmadd_pd(t6, t7, _mm_mul_pd(t8, t9));
        const __m128d t56 = _mm_add_pd(t4, t10);
        const __m128d t77 = _mm_add_pd(t5, t11);
        const __m128d t12 = _mm_sub_pd(t11, t5);
        const __m128d t63 = _mm_sub_pd(t4, t10);
        const __m128d t15 = lane_re_6;
        const __m128d t16 = _mm_loadu_pd(&tw_re[44]);
        const __m128d t17 = lane_im_6;
        const __m128d t18 = _mm_loadu_pd(&tw_re[40]);
        const __m128d t19 = _mm_fnmadd_pd(t17, t16, _mm_mul_pd(t15, t18));
        const __m128d t20 = _mm_fmadd_pd(t15, t16, _mm_mul_pd(t17, t18));
        const __m128d t21 = lane_re_1;
        const __m128d t22 = _mm_loadu_pd(&tw_re[4]);
        const __m128d t23 = lane_im_1;
        const __m128d t24 = _mm_loadu_pd(&tw_re[0]);
        const __m128d t25 = _mm_fnmadd_pd(t23, t22, _mm_mul_pd(t21, t24));
        const __m128d t26 = _mm_fmadd_pd(t21, t22, _mm_mul_pd(t23, t24));
        const __m128d t52 = _mm_add_pd(t19, t25);
        const __m128d t74 = _mm_add_pd(t20, t26);
        const __m128d t27 = _mm_sub_pd(t26, t20);
        const __m128d t65 = _mm_sub_pd(t19, t25);
        const __m128d t31 = lane_re_5;
        const __m128d t32 = _mm_loadu_pd(&tw_re[36]);
        const __m128d t33 = lane_im_5;
        const __m128d t34 = _mm_loadu_pd(&tw_re[32]);
        const __m128d t35 = _mm_fnmadd_pd(t33, t32, _mm_mul_pd(t31, t34));
        const __m128d t36 = _mm_fmadd_pd(t31, t32, _mm_mul_pd(t33, t34));
        const __m128d t37 = lane_re_2;
        const __m128d t38 = _mm_loadu_pd(&tw_re[12]);
        const __m128d t39 = lane_im_2;
        const __m128d t40 = _mm_loadu_pd(&tw_re[8]);
        const __m128d t41 = _mm_fnmadd_pd(t39, t38, _mm_mul_pd(t37, t40));
        const __m128d t42 = _mm_fmadd_pd(t37, t38, _mm_mul_pd(t39, t40));
        const __m128d t49 = _mm_add_pd(t35, t41);
        const __m128d t72 = _mm_add_pd(t36, t42);
        const __m128d t43 = _mm_sub_pd(t42, t36);
        const __m128d t68 = _mm_sub_pd(t35, t41);
        const __m128d t213 = _mm_fmadd_pd(t29, _mm_fmadd_pd(t12, t13, t27), t43);
        const __m128d t219 = _mm_fmadd_pd(t29, _mm_fmadd_pd(t13, t63, t65), t68);
        const __m128d t225 = _mm_fnmadd_pd(t29, _mm_fmadd_pd(t13, t43, t12), t27);
        const __m128d t231 = _mm_fnmadd_pd(t29, _mm_fmadd_pd(t13, t68, t63), t65);
        const __m128d t237 = _mm_fnmadd_pd(t29, _mm_fnmadd_pd(t13, t27, t43), t12);
        const __m128d t243 = _mm_fnmadd_pd(t29, _mm_fnmadd_pd(t13, t65, t68), t63);
        const __m128d t60 = lane_re_0;
        const __m128d t143 = _mm_add_pd(t56, _mm_add_pd(t49, _mm_add_pd(t52, t60)));
        const __m128d t255 = _mm_fnmadd_pd(t58, _mm_fnmadd_pd(t54, _mm_fnmadd_pd(t49, t50, t52), t56), t60);
        const __m128d t256 = _mm_fmadd_pd(t45, t213, t255);
        const __m128d t271 = _mm_fnmadd_pd(t45, t213, t255);
        const __m128d t259 = _mm_fnmadd_pd(t58, _mm_fnmadd_pd(t54, _mm_fnmadd_pd(t50, t52, t56), t49), t60);
        const __m128d t260 = _mm_fmadd_pd(t45, t225, t259);
        const __m128d t269 = _mm_fnmadd_pd(t45, t225, t259);
        const __m128d t263 = _mm_fnmadd_pd(t58, _mm_fnmadd_pd(t54, _mm_fnmadd_pd(t50, t56, t49), t52), t60);
        const __m128d t264 = _mm_fmadd_pd(t45, t237, t263);
        const __m128d t267 = _mm_fnmadd_pd(t45, t237, t263);
        const __m128d t80 = lane_im_0;
        const __m128d t146 = _mm_add_pd(t77, _mm_add_pd(t72, _mm_add_pd(t74, t80)));
        const __m128d t257 = _mm_fnmadd_pd(t58, _mm_fnmadd_pd(t54, _mm_fnmadd_pd(t50, t72, t74), t77), t80);
        const __m128d t258 = _mm_fmadd_pd(t45, t219, t257);
        const __m128d t272 = _mm_fnmadd_pd(t45, t219, t257);
        const __m128d t261 = _mm_fnmadd_pd(t58, _mm_fnmadd_pd(t54, _mm_fnmadd_pd(t50, t74, t77), t72), t80);
        const __m128d t262 = _mm_fmadd_pd(t45, t231, t261);
        const __m128d t270 = _mm_fnmadd_pd(t45, t231, t261);
        const __m128d t265 = _mm_fnmadd_pd(t58, _mm_fnmadd_pd(t54, _mm_fnmadd_pd(t50, t77, t72), t74), t80);
        const __m128d t266 = _mm_fmadd_pd(t45, t243, t265);
        const __m128d t268 = _mm_fnmadd_pd(t45, t243, t265);
        /* Z store edge (REINT) */
        const __m128d _pr_0 = t143;
        const __m128d _qi_0 = t146;
        _mm_storeu_pd(&zout[2*(size_t)k], _mm_unpacklo_pd(_pr_0, _qi_0));
        _mm_storeu_pd(&zout[2*(size_t)k + 2], _mm_unpackhi_pd(_pr_0, _qi_0));
        const __m128d _pr_1 = t271;
        const __m128d _qi_1 = t272;
        _mm_storeu_pd(&zout[2*((size_t)1*Ls + k)], _mm_unpacklo_pd(_pr_1, _qi_1));
        _mm_storeu_pd(&zout[2*((size_t)1*Ls + k) + 2], _mm_unpackhi_pd(_pr_1, _qi_1));
        const __m128d _pr_2 = t269;
        const __m128d _qi_2 = t270;
        _mm_storeu_pd(&zout[2*((size_t)2*Ls + k)], _mm_unpacklo_pd(_pr_2, _qi_2));
        _mm_storeu_pd(&zout[2*((size_t)2*Ls + k) + 2], _mm_unpackhi_pd(_pr_2, _qi_2));
        const __m128d _pr_3 = t267;
        const __m128d _qi_3 = t268;
        _mm_storeu_pd(&zout[2*((size_t)3*Ls + k)], _mm_unpacklo_pd(_pr_3, _qi_3));
        _mm_storeu_pd(&zout[2*((size_t)3*Ls + k) + 2], _mm_unpackhi_pd(_pr_3, _qi_3));
        const __m128d _pr_4 = t264;
        const __m128d _qi_4 = t266;
        _mm_storeu_pd(&zout[2*((size_t)4*Ls + k)], _mm_unpacklo_pd(_pr_4, _qi_4));
        _mm_storeu_pd(&zout[2*((size_t)4*Ls + k) + 2], _mm_unpackhi_pd(_pr_4, _qi_4));
        const __m128d _pr_5 = t260;
        const __m128d _qi_5 = t262;
        _mm_storeu_pd(&zout[2*((size_t)5*Ls + k)], _mm_unpacklo_pd(_pr_5, _qi_5));
        _mm_storeu_pd(&zout[2*((size_t)5*Ls + k) + 2], _mm_unpackhi_pd(_pr_5, _qi_5));
        const __m128d _pr_6 = t256;
        const __m128d _qi_6 = t258;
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
        const double t50 = (0.35689586789220945);
        const double t13 = (0.55495813208737121);
        const double t54 = (0.69202147163009586);
        const double t29 = (0.80193773580483829);
        const double t58 = (0.90096886790241915);
        const double t45 = (0.97492791218182362);
        const double t0 = lane_re_4;
        const double t1 = tw_re[28];
        const double t2 = lane_im_4;
        const double t3 = tw_re[24];
        const double t4 = __builtin_fma(-(t2), t1, (t0 * t3));
        const double t5 = __builtin_fma(t0, t1, (t2 * t3));
        const double t6 = lane_re_3;
        const double t7 = tw_re[20];
        const double t8 = lane_im_3;
        const double t9 = tw_re[16];
        const double t10 = __builtin_fma(-(t8), t7, (t6 * t9));
        const double t11 = __builtin_fma(t6, t7, (t8 * t9));
        const double t56 = (t4 + t10);
        const double t77 = (t5 + t11);
        const double t12 = (t11 - t5);
        const double t63 = (t4 - t10);
        const double t15 = lane_re_6;
        const double t16 = tw_re[44];
        const double t17 = lane_im_6;
        const double t18 = tw_re[40];
        const double t19 = __builtin_fma(-(t17), t16, (t15 * t18));
        const double t20 = __builtin_fma(t15, t16, (t17 * t18));
        const double t21 = lane_re_1;
        const double t22 = tw_re[4];
        const double t23 = lane_im_1;
        const double t24 = tw_re[0];
        const double t25 = __builtin_fma(-(t23), t22, (t21 * t24));
        const double t26 = __builtin_fma(t21, t22, (t23 * t24));
        const double t52 = (t19 + t25);
        const double t74 = (t20 + t26);
        const double t27 = (t26 - t20);
        const double t65 = (t19 - t25);
        const double t31 = lane_re_5;
        const double t32 = tw_re[36];
        const double t33 = lane_im_5;
        const double t34 = tw_re[32];
        const double t35 = __builtin_fma(-(t33), t32, (t31 * t34));
        const double t36 = __builtin_fma(t31, t32, (t33 * t34));
        const double t37 = lane_re_2;
        const double t38 = tw_re[12];
        const double t39 = lane_im_2;
        const double t40 = tw_re[8];
        const double t41 = __builtin_fma(-(t39), t38, (t37 * t40));
        const double t42 = __builtin_fma(t37, t38, (t39 * t40));
        const double t49 = (t35 + t41);
        const double t72 = (t36 + t42);
        const double t43 = (t42 - t36);
        const double t68 = (t35 - t41);
        const double t213 = __builtin_fma(t29, __builtin_fma(t12, t13, t27), t43);
        const double t219 = __builtin_fma(t29, __builtin_fma(t13, t63, t65), t68);
        const double t225 = __builtin_fma(-(t29), __builtin_fma(t13, t43, t12), t27);
        const double t231 = __builtin_fma(-(t29), __builtin_fma(t13, t68, t63), t65);
        const double t237 = __builtin_fma(-(t29), __builtin_fma(-(t13), t27, t43), t12);
        const double t243 = __builtin_fma(-(t29), __builtin_fma(-(t13), t65, t68), t63);
        const double t60 = lane_re_0;
        const double t143 = (t56 + (t49 + (t52 + t60)));
        const double t255 = __builtin_fma(-(t58), __builtin_fma(-(t54), __builtin_fma(-(t49), t50, t52), t56), t60);
        const double t256 = __builtin_fma(t45, t213, t255);
        const double t271 = __builtin_fma(-(t45), t213, t255);
        const double t259 = __builtin_fma(-(t58), __builtin_fma(-(t54), __builtin_fma(-(t50), t52, t56), t49), t60);
        const double t260 = __builtin_fma(t45, t225, t259);
        const double t269 = __builtin_fma(-(t45), t225, t259);
        const double t263 = __builtin_fma(-(t58), __builtin_fma(-(t54), __builtin_fma(-(t50), t56, t49), t52), t60);
        const double t264 = __builtin_fma(t45, t237, t263);
        const double t267 = __builtin_fma(-(t45), t237, t263);
        const double t80 = lane_im_0;
        const double t146 = (t77 + (t72 + (t74 + t80)));
        const double t257 = __builtin_fma(-(t58), __builtin_fma(-(t54), __builtin_fma(-(t50), t72, t74), t77), t80);
        const double t258 = __builtin_fma(t45, t219, t257);
        const double t272 = __builtin_fma(-(t45), t219, t257);
        const double t261 = __builtin_fma(-(t58), __builtin_fma(-(t54), __builtin_fma(-(t50), t74, t77), t72), t80);
        const double t262 = __builtin_fma(t45, t231, t261);
        const double t270 = __builtin_fma(-(t45), t231, t261);
        const double t265 = __builtin_fma(-(t58), __builtin_fma(-(t54), __builtin_fma(-(t50), t77, t72), t74), t80);
        const double t266 = __builtin_fma(t45, t243, t265);
        const double t268 = __builtin_fma(-(t45), t243, t265);
        /* Z store edge (REINT) */
        const double _pr_0 = t143;
        const double _qi_0 = t146;
        zout[2*(size_t)k] = _pr_0;
        zout[2*(size_t)k + 1] = _qi_0;
        const double _pr_1 = t271;
        const double _qi_1 = t272;
        zout[2*((size_t)1*Ls + k)] = _pr_1;
        zout[2*((size_t)1*Ls + k) + 1] = _qi_1;
        const double _pr_2 = t269;
        const double _qi_2 = t270;
        zout[2*((size_t)2*Ls + k)] = _pr_2;
        zout[2*((size_t)2*Ls + k) + 1] = _qi_2;
        const double _pr_3 = t267;
        const double _qi_3 = t268;
        zout[2*((size_t)3*Ls + k)] = _pr_3;
        zout[2*((size_t)3*Ls + k) + 1] = _qi_3;
        const double _pr_4 = t264;
        const double _qi_4 = t266;
        zout[2*((size_t)4*Ls + k)] = _pr_4;
        zout[2*((size_t)4*Ls + k) + 1] = _qi_4;
        const double _pr_5 = t260;
        const double _qi_5 = t262;
        zout[2*((size_t)5*Ls + k)] = _pr_5;
        zout[2*((size_t)5*Ls + k) + 1] = _qi_5;
        const double _pr_6 = t256;
        const double _qi_6 = t258;
        zout[2*((size_t)6*Ls + k)] = _pr_6;
        zout[2*((size_t)6*Ls + k) + 1] = _qi_6;
    }
}

__attribute__((target("avx2,fma")))
void radix7_z_msz_bwd_avx2(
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
