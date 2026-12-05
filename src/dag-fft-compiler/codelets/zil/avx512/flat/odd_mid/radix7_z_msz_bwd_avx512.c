/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix7_z_msz_bwd_avx512 - a backward stage of the flat chain, of radix 7, in place, with the
 * real and the imaginary parts apart in the registers.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   The data is interleaved in memory on both sides: the kernel takes the real and the imaginary
 *   parts apart as it loads, works on them without a shuffle, and joins them as it stores. One
 *   call runs Gs blocks. For each of the `count` columns k of a block, leg l, for l = 1..6, is
 *   multiplied by its twiddle, and then the backward DFT of the 7 legs zin[2*(l*Ls + k)] is
 *   taken. Output p goes to the place of leg p. Not normalized.
 *   tw_re holds, for each block, 6 records of 16 values: one cosine and then one sine, each
 *   broadcast to all the lanes. The kernel moves on by one set for each block. The caller passes
 *   the table conjugated. tw_im is not used.
 *   A kernel of the interleaved library: the caller's data is interleaved complex, and the work
 *   plane of ZTURN-T is in blocks of 8 real parts and then 8 imaginary parts.
 *   Any count of at least 1: 8 columns for each iteration of the main loop, then one masked pass
 *   for the 1 to 7 columns that are left.
 *
 * Figures, one iteration of the column loop: 8 columns
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             84: 18 add/sub, 12 mul, 54 fused multiply-add, 0 sign flips
 *   shuffles               28
 *   loads / stores         26 / 14
 *   values alive at once   24 at most, in the order written
 *   stack, GCC 16.2 -O3    16 stores, 16 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 7 --zp-mszb --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static __attribute__((always_inline)) inline void _zsg7b_body(
    const double * __restrict__ zin, double * __restrict__ zout,
    const double *tw_re, size_t Ls, size_t count)
{
    size_t k = 0;
    for (; k + 8 <= count; k += 8) {
        /* Z load edge (DEINT) */
        const __m512d _zl_0 = _mm512_loadu_pd(&zin[2*(size_t)k]);
        const __m512d _zh_0 = _mm512_loadu_pd(&zin[2*(size_t)k + 8]);
        const __m512d lane_re_0 = _mm512_unpacklo_pd(_zl_0, _zh_0);
        const __m512d lane_im_0 = _mm512_unpackhi_pd(_zl_0, _zh_0);
        const __m512d _zl_1 = _mm512_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m512d _zh_1 = _mm512_loadu_pd(&zin[2*((size_t)1*Ls + k) + 8]);
        const __m512d lane_re_1 = _mm512_unpacklo_pd(_zl_1, _zh_1);
        const __m512d lane_im_1 = _mm512_unpackhi_pd(_zl_1, _zh_1);
        const __m512d _zl_2 = _mm512_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m512d _zh_2 = _mm512_loadu_pd(&zin[2*((size_t)2*Ls + k) + 8]);
        const __m512d lane_re_2 = _mm512_unpacklo_pd(_zl_2, _zh_2);
        const __m512d lane_im_2 = _mm512_unpackhi_pd(_zl_2, _zh_2);
        const __m512d _zl_3 = _mm512_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m512d _zh_3 = _mm512_loadu_pd(&zin[2*((size_t)3*Ls + k) + 8]);
        const __m512d lane_re_3 = _mm512_unpacklo_pd(_zl_3, _zh_3);
        const __m512d lane_im_3 = _mm512_unpackhi_pd(_zl_3, _zh_3);
        const __m512d _zl_4 = _mm512_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m512d _zh_4 = _mm512_loadu_pd(&zin[2*((size_t)4*Ls + k) + 8]);
        const __m512d lane_re_4 = _mm512_unpacklo_pd(_zl_4, _zh_4);
        const __m512d lane_im_4 = _mm512_unpackhi_pd(_zl_4, _zh_4);
        const __m512d _zl_5 = _mm512_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m512d _zh_5 = _mm512_loadu_pd(&zin[2*((size_t)5*Ls + k) + 8]);
        const __m512d lane_re_5 = _mm512_unpacklo_pd(_zl_5, _zh_5);
        const __m512d lane_im_5 = _mm512_unpackhi_pd(_zl_5, _zh_5);
        const __m512d _zl_6 = _mm512_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m512d _zh_6 = _mm512_loadu_pd(&zin[2*((size_t)6*Ls + k) + 8]);
        const __m512d lane_re_6 = _mm512_unpacklo_pd(_zl_6, _zh_6);
        const __m512d lane_im_6 = _mm512_unpackhi_pd(_zl_6, _zh_6);
        /* SU-scheduled body (pipeline) */
        const __m512d t50 = _mm512_set1_pd(0.35689586789220945);
        const __m512d t13 = _mm512_set1_pd(0.55495813208737121);
        const __m512d t54 = _mm512_set1_pd(0.69202147163009586);
        const __m512d t29 = _mm512_set1_pd(0.80193773580483829);
        const __m512d t58 = _mm512_set1_pd(0.90096886790241915);
        const __m512d t45 = _mm512_set1_pd(0.97492791218182362);
        const __m512d t0 = lane_re_4;
        const __m512d t1 = _mm512_loadu_pd(&tw_re[56]);
        const __m512d t2 = lane_im_4;
        const __m512d t3 = _mm512_loadu_pd(&tw_re[48]);
        const __m512d t4 = _mm512_fnmadd_pd(t2, t1, _mm512_mul_pd(t0, t3));
        const __m512d t5 = _mm512_fmadd_pd(t0, t1, _mm512_mul_pd(t2, t3));
        const __m512d t6 = lane_re_3;
        const __m512d t7 = _mm512_loadu_pd(&tw_re[40]);
        const __m512d t8 = lane_im_3;
        const __m512d t9 = _mm512_loadu_pd(&tw_re[32]);
        const __m512d t10 = _mm512_fnmadd_pd(t8, t7, _mm512_mul_pd(t6, t9));
        const __m512d t11 = _mm512_fmadd_pd(t6, t7, _mm512_mul_pd(t8, t9));
        const __m512d t56 = _mm512_add_pd(t4, t10);
        const __m512d t77 = _mm512_add_pd(t5, t11);
        const __m512d t12 = _mm512_sub_pd(t11, t5);
        const __m512d t63 = _mm512_sub_pd(t4, t10);
        const __m512d t15 = lane_re_6;
        const __m512d t16 = _mm512_loadu_pd(&tw_re[88]);
        const __m512d t17 = lane_im_6;
        const __m512d t18 = _mm512_loadu_pd(&tw_re[80]);
        const __m512d t19 = _mm512_fnmadd_pd(t17, t16, _mm512_mul_pd(t15, t18));
        const __m512d t20 = _mm512_fmadd_pd(t15, t16, _mm512_mul_pd(t17, t18));
        const __m512d t21 = lane_re_1;
        const __m512d t22 = _mm512_loadu_pd(&tw_re[8]);
        const __m512d t23 = lane_im_1;
        const __m512d t24 = _mm512_loadu_pd(&tw_re[0]);
        const __m512d t25 = _mm512_fnmadd_pd(t23, t22, _mm512_mul_pd(t21, t24));
        const __m512d t26 = _mm512_fmadd_pd(t21, t22, _mm512_mul_pd(t23, t24));
        const __m512d t52 = _mm512_add_pd(t19, t25);
        const __m512d t74 = _mm512_add_pd(t20, t26);
        const __m512d t27 = _mm512_sub_pd(t26, t20);
        const __m512d t65 = _mm512_sub_pd(t19, t25);
        const __m512d t31 = lane_re_5;
        const __m512d t32 = _mm512_loadu_pd(&tw_re[72]);
        const __m512d t33 = lane_im_5;
        const __m512d t34 = _mm512_loadu_pd(&tw_re[64]);
        const __m512d t35 = _mm512_fnmadd_pd(t33, t32, _mm512_mul_pd(t31, t34));
        const __m512d t36 = _mm512_fmadd_pd(t31, t32, _mm512_mul_pd(t33, t34));
        const __m512d t37 = lane_re_2;
        const __m512d t38 = _mm512_loadu_pd(&tw_re[24]);
        const __m512d t39 = lane_im_2;
        const __m512d t40 = _mm512_loadu_pd(&tw_re[16]);
        const __m512d t41 = _mm512_fnmadd_pd(t39, t38, _mm512_mul_pd(t37, t40));
        const __m512d t42 = _mm512_fmadd_pd(t37, t38, _mm512_mul_pd(t39, t40));
        const __m512d t49 = _mm512_add_pd(t35, t41);
        const __m512d t72 = _mm512_add_pd(t36, t42);
        const __m512d t43 = _mm512_sub_pd(t42, t36);
        const __m512d t68 = _mm512_sub_pd(t35, t41);
        const __m512d t213 = _mm512_fmadd_pd(t29, _mm512_fmadd_pd(t12, t13, t27), t43);
        const __m512d t219 = _mm512_fmadd_pd(t29, _mm512_fmadd_pd(t13, t63, t65), t68);
        const __m512d t225 = _mm512_fnmadd_pd(t29, _mm512_fmadd_pd(t13, t43, t12), t27);
        const __m512d t231 = _mm512_fnmadd_pd(t29, _mm512_fmadd_pd(t13, t68, t63), t65);
        const __m512d t237 = _mm512_fnmadd_pd(t29, _mm512_fnmadd_pd(t13, t27, t43), t12);
        const __m512d t243 = _mm512_fnmadd_pd(t29, _mm512_fnmadd_pd(t13, t65, t68), t63);
        const __m512d t60 = lane_re_0;
        const __m512d t143 = _mm512_add_pd(t56, _mm512_add_pd(t49, _mm512_add_pd(t52, t60)));
        const __m512d t255 = _mm512_fnmadd_pd(t58, _mm512_fnmadd_pd(t54, _mm512_fnmadd_pd(t49, t50, t52), t56), t60);
        const __m512d t256 = _mm512_fmadd_pd(t45, t213, t255);
        const __m512d t271 = _mm512_fnmadd_pd(t45, t213, t255);
        const __m512d t259 = _mm512_fnmadd_pd(t58, _mm512_fnmadd_pd(t54, _mm512_fnmadd_pd(t50, t52, t56), t49), t60);
        const __m512d t260 = _mm512_fmadd_pd(t45, t225, t259);
        const __m512d t269 = _mm512_fnmadd_pd(t45, t225, t259);
        const __m512d t263 = _mm512_fnmadd_pd(t58, _mm512_fnmadd_pd(t54, _mm512_fnmadd_pd(t50, t56, t49), t52), t60);
        const __m512d t264 = _mm512_fmadd_pd(t45, t237, t263);
        const __m512d t267 = _mm512_fnmadd_pd(t45, t237, t263);
        const __m512d t80 = lane_im_0;
        const __m512d t146 = _mm512_add_pd(t77, _mm512_add_pd(t72, _mm512_add_pd(t74, t80)));
        const __m512d t257 = _mm512_fnmadd_pd(t58, _mm512_fnmadd_pd(t54, _mm512_fnmadd_pd(t50, t72, t74), t77), t80);
        const __m512d t258 = _mm512_fmadd_pd(t45, t219, t257);
        const __m512d t272 = _mm512_fnmadd_pd(t45, t219, t257);
        const __m512d t261 = _mm512_fnmadd_pd(t58, _mm512_fnmadd_pd(t54, _mm512_fnmadd_pd(t50, t74, t77), t72), t80);
        const __m512d t262 = _mm512_fmadd_pd(t45, t231, t261);
        const __m512d t270 = _mm512_fnmadd_pd(t45, t231, t261);
        const __m512d t265 = _mm512_fnmadd_pd(t58, _mm512_fnmadd_pd(t54, _mm512_fnmadd_pd(t50, t77, t72), t74), t80);
        const __m512d t266 = _mm512_fmadd_pd(t45, t243, t265);
        const __m512d t268 = _mm512_fnmadd_pd(t45, t243, t265);
        /* Z store edge (REINT) */
        const __m512d _pr_0 = t143;
        const __m512d _qi_0 = t146;
        _mm512_storeu_pd(&zout[2*(size_t)k], _mm512_unpacklo_pd(_pr_0, _qi_0));
        _mm512_storeu_pd(&zout[2*(size_t)k + 8], _mm512_unpackhi_pd(_pr_0, _qi_0));
        const __m512d _pr_1 = t271;
        const __m512d _qi_1 = t272;
        _mm512_storeu_pd(&zout[2*((size_t)1*Ls + k)], _mm512_unpacklo_pd(_pr_1, _qi_1));
        _mm512_storeu_pd(&zout[2*((size_t)1*Ls + k) + 8], _mm512_unpackhi_pd(_pr_1, _qi_1));
        const __m512d _pr_2 = t269;
        const __m512d _qi_2 = t270;
        _mm512_storeu_pd(&zout[2*((size_t)2*Ls + k)], _mm512_unpacklo_pd(_pr_2, _qi_2));
        _mm512_storeu_pd(&zout[2*((size_t)2*Ls + k) + 8], _mm512_unpackhi_pd(_pr_2, _qi_2));
        const __m512d _pr_3 = t267;
        const __m512d _qi_3 = t268;
        _mm512_storeu_pd(&zout[2*((size_t)3*Ls + k)], _mm512_unpacklo_pd(_pr_3, _qi_3));
        _mm512_storeu_pd(&zout[2*((size_t)3*Ls + k) + 8], _mm512_unpackhi_pd(_pr_3, _qi_3));
        const __m512d _pr_4 = t264;
        const __m512d _qi_4 = t266;
        _mm512_storeu_pd(&zout[2*((size_t)4*Ls + k)], _mm512_unpacklo_pd(_pr_4, _qi_4));
        _mm512_storeu_pd(&zout[2*((size_t)4*Ls + k) + 8], _mm512_unpackhi_pd(_pr_4, _qi_4));
        const __m512d _pr_5 = t260;
        const __m512d _qi_5 = t262;
        _mm512_storeu_pd(&zout[2*((size_t)5*Ls + k)], _mm512_unpacklo_pd(_pr_5, _qi_5));
        _mm512_storeu_pd(&zout[2*((size_t)5*Ls + k) + 8], _mm512_unpackhi_pd(_pr_5, _qi_5));
        const __m512d _pr_6 = t256;
        const __m512d _qi_6 = t258;
        _mm512_storeu_pd(&zout[2*((size_t)6*Ls + k)], _mm512_unpacklo_pd(_pr_6, _qi_6));
        _mm512_storeu_pd(&zout[2*((size_t)6*Ls + k) + 8], _mm512_unpackhi_pd(_pr_6, _qi_6));
    }
    if (k < count) {   /* masked remainder: 1..7 columns */
        const unsigned _zmb = (1u << (2u * (unsigned)(count - k))) - 1u;
        const __mmask8 _zm0 = (__mmask8)_zmb, _zm1 = (__mmask8)(_zmb >> 8);
        /* Z load edge (DEINT) */
        const __m512d _zl_0 = _mm512_maskz_loadu_pd(_zm0, &zin[2*(size_t)k]);
        const __m512d _zh_0 = _mm512_maskz_loadu_pd(_zm1, &zin[2*(size_t)k + 8]);
        const __m512d lane_re_0 = _mm512_unpacklo_pd(_zl_0, _zh_0);
        const __m512d lane_im_0 = _mm512_unpackhi_pd(_zl_0, _zh_0);
        const __m512d _zl_1 = _mm512_maskz_loadu_pd(_zm0, &zin[2*((size_t)1*Ls + k)]);
        const __m512d _zh_1 = _mm512_maskz_loadu_pd(_zm1, &zin[2*((size_t)1*Ls + k) + 8]);
        const __m512d lane_re_1 = _mm512_unpacklo_pd(_zl_1, _zh_1);
        const __m512d lane_im_1 = _mm512_unpackhi_pd(_zl_1, _zh_1);
        const __m512d _zl_2 = _mm512_maskz_loadu_pd(_zm0, &zin[2*((size_t)2*Ls + k)]);
        const __m512d _zh_2 = _mm512_maskz_loadu_pd(_zm1, &zin[2*((size_t)2*Ls + k) + 8]);
        const __m512d lane_re_2 = _mm512_unpacklo_pd(_zl_2, _zh_2);
        const __m512d lane_im_2 = _mm512_unpackhi_pd(_zl_2, _zh_2);
        const __m512d _zl_3 = _mm512_maskz_loadu_pd(_zm0, &zin[2*((size_t)3*Ls + k)]);
        const __m512d _zh_3 = _mm512_maskz_loadu_pd(_zm1, &zin[2*((size_t)3*Ls + k) + 8]);
        const __m512d lane_re_3 = _mm512_unpacklo_pd(_zl_3, _zh_3);
        const __m512d lane_im_3 = _mm512_unpackhi_pd(_zl_3, _zh_3);
        const __m512d _zl_4 = _mm512_maskz_loadu_pd(_zm0, &zin[2*((size_t)4*Ls + k)]);
        const __m512d _zh_4 = _mm512_maskz_loadu_pd(_zm1, &zin[2*((size_t)4*Ls + k) + 8]);
        const __m512d lane_re_4 = _mm512_unpacklo_pd(_zl_4, _zh_4);
        const __m512d lane_im_4 = _mm512_unpackhi_pd(_zl_4, _zh_4);
        const __m512d _zl_5 = _mm512_maskz_loadu_pd(_zm0, &zin[2*((size_t)5*Ls + k)]);
        const __m512d _zh_5 = _mm512_maskz_loadu_pd(_zm1, &zin[2*((size_t)5*Ls + k) + 8]);
        const __m512d lane_re_5 = _mm512_unpacklo_pd(_zl_5, _zh_5);
        const __m512d lane_im_5 = _mm512_unpackhi_pd(_zl_5, _zh_5);
        const __m512d _zl_6 = _mm512_maskz_loadu_pd(_zm0, &zin[2*((size_t)6*Ls + k)]);
        const __m512d _zh_6 = _mm512_maskz_loadu_pd(_zm1, &zin[2*((size_t)6*Ls + k) + 8]);
        const __m512d lane_re_6 = _mm512_unpacklo_pd(_zl_6, _zh_6);
        const __m512d lane_im_6 = _mm512_unpackhi_pd(_zl_6, _zh_6);
        /* SU-scheduled body (pipeline) */
        const __m512d t50 = _mm512_set1_pd(0.35689586789220945);
        const __m512d t13 = _mm512_set1_pd(0.55495813208737121);
        const __m512d t54 = _mm512_set1_pd(0.69202147163009586);
        const __m512d t29 = _mm512_set1_pd(0.80193773580483829);
        const __m512d t58 = _mm512_set1_pd(0.90096886790241915);
        const __m512d t45 = _mm512_set1_pd(0.97492791218182362);
        const __m512d t0 = lane_re_4;
        const __m512d t1 = _mm512_loadu_pd(&tw_re[56]);
        const __m512d t2 = lane_im_4;
        const __m512d t3 = _mm512_loadu_pd(&tw_re[48]);
        const __m512d t4 = _mm512_fnmadd_pd(t2, t1, _mm512_mul_pd(t0, t3));
        const __m512d t5 = _mm512_fmadd_pd(t0, t1, _mm512_mul_pd(t2, t3));
        const __m512d t6 = lane_re_3;
        const __m512d t7 = _mm512_loadu_pd(&tw_re[40]);
        const __m512d t8 = lane_im_3;
        const __m512d t9 = _mm512_loadu_pd(&tw_re[32]);
        const __m512d t10 = _mm512_fnmadd_pd(t8, t7, _mm512_mul_pd(t6, t9));
        const __m512d t11 = _mm512_fmadd_pd(t6, t7, _mm512_mul_pd(t8, t9));
        const __m512d t56 = _mm512_add_pd(t4, t10);
        const __m512d t77 = _mm512_add_pd(t5, t11);
        const __m512d t12 = _mm512_sub_pd(t11, t5);
        const __m512d t63 = _mm512_sub_pd(t4, t10);
        const __m512d t15 = lane_re_6;
        const __m512d t16 = _mm512_loadu_pd(&tw_re[88]);
        const __m512d t17 = lane_im_6;
        const __m512d t18 = _mm512_loadu_pd(&tw_re[80]);
        const __m512d t19 = _mm512_fnmadd_pd(t17, t16, _mm512_mul_pd(t15, t18));
        const __m512d t20 = _mm512_fmadd_pd(t15, t16, _mm512_mul_pd(t17, t18));
        const __m512d t21 = lane_re_1;
        const __m512d t22 = _mm512_loadu_pd(&tw_re[8]);
        const __m512d t23 = lane_im_1;
        const __m512d t24 = _mm512_loadu_pd(&tw_re[0]);
        const __m512d t25 = _mm512_fnmadd_pd(t23, t22, _mm512_mul_pd(t21, t24));
        const __m512d t26 = _mm512_fmadd_pd(t21, t22, _mm512_mul_pd(t23, t24));
        const __m512d t52 = _mm512_add_pd(t19, t25);
        const __m512d t74 = _mm512_add_pd(t20, t26);
        const __m512d t27 = _mm512_sub_pd(t26, t20);
        const __m512d t65 = _mm512_sub_pd(t19, t25);
        const __m512d t31 = lane_re_5;
        const __m512d t32 = _mm512_loadu_pd(&tw_re[72]);
        const __m512d t33 = lane_im_5;
        const __m512d t34 = _mm512_loadu_pd(&tw_re[64]);
        const __m512d t35 = _mm512_fnmadd_pd(t33, t32, _mm512_mul_pd(t31, t34));
        const __m512d t36 = _mm512_fmadd_pd(t31, t32, _mm512_mul_pd(t33, t34));
        const __m512d t37 = lane_re_2;
        const __m512d t38 = _mm512_loadu_pd(&tw_re[24]);
        const __m512d t39 = lane_im_2;
        const __m512d t40 = _mm512_loadu_pd(&tw_re[16]);
        const __m512d t41 = _mm512_fnmadd_pd(t39, t38, _mm512_mul_pd(t37, t40));
        const __m512d t42 = _mm512_fmadd_pd(t37, t38, _mm512_mul_pd(t39, t40));
        const __m512d t49 = _mm512_add_pd(t35, t41);
        const __m512d t72 = _mm512_add_pd(t36, t42);
        const __m512d t43 = _mm512_sub_pd(t42, t36);
        const __m512d t68 = _mm512_sub_pd(t35, t41);
        const __m512d t213 = _mm512_fmadd_pd(t29, _mm512_fmadd_pd(t12, t13, t27), t43);
        const __m512d t219 = _mm512_fmadd_pd(t29, _mm512_fmadd_pd(t13, t63, t65), t68);
        const __m512d t225 = _mm512_fnmadd_pd(t29, _mm512_fmadd_pd(t13, t43, t12), t27);
        const __m512d t231 = _mm512_fnmadd_pd(t29, _mm512_fmadd_pd(t13, t68, t63), t65);
        const __m512d t237 = _mm512_fnmadd_pd(t29, _mm512_fnmadd_pd(t13, t27, t43), t12);
        const __m512d t243 = _mm512_fnmadd_pd(t29, _mm512_fnmadd_pd(t13, t65, t68), t63);
        const __m512d t60 = lane_re_0;
        const __m512d t143 = _mm512_add_pd(t56, _mm512_add_pd(t49, _mm512_add_pd(t52, t60)));
        const __m512d t255 = _mm512_fnmadd_pd(t58, _mm512_fnmadd_pd(t54, _mm512_fnmadd_pd(t49, t50, t52), t56), t60);
        const __m512d t256 = _mm512_fmadd_pd(t45, t213, t255);
        const __m512d t271 = _mm512_fnmadd_pd(t45, t213, t255);
        const __m512d t259 = _mm512_fnmadd_pd(t58, _mm512_fnmadd_pd(t54, _mm512_fnmadd_pd(t50, t52, t56), t49), t60);
        const __m512d t260 = _mm512_fmadd_pd(t45, t225, t259);
        const __m512d t269 = _mm512_fnmadd_pd(t45, t225, t259);
        const __m512d t263 = _mm512_fnmadd_pd(t58, _mm512_fnmadd_pd(t54, _mm512_fnmadd_pd(t50, t56, t49), t52), t60);
        const __m512d t264 = _mm512_fmadd_pd(t45, t237, t263);
        const __m512d t267 = _mm512_fnmadd_pd(t45, t237, t263);
        const __m512d t80 = lane_im_0;
        const __m512d t146 = _mm512_add_pd(t77, _mm512_add_pd(t72, _mm512_add_pd(t74, t80)));
        const __m512d t257 = _mm512_fnmadd_pd(t58, _mm512_fnmadd_pd(t54, _mm512_fnmadd_pd(t50, t72, t74), t77), t80);
        const __m512d t258 = _mm512_fmadd_pd(t45, t219, t257);
        const __m512d t272 = _mm512_fnmadd_pd(t45, t219, t257);
        const __m512d t261 = _mm512_fnmadd_pd(t58, _mm512_fnmadd_pd(t54, _mm512_fnmadd_pd(t50, t74, t77), t72), t80);
        const __m512d t262 = _mm512_fmadd_pd(t45, t231, t261);
        const __m512d t270 = _mm512_fnmadd_pd(t45, t231, t261);
        const __m512d t265 = _mm512_fnmadd_pd(t58, _mm512_fnmadd_pd(t54, _mm512_fnmadd_pd(t50, t77, t72), t74), t80);
        const __m512d t266 = _mm512_fmadd_pd(t45, t243, t265);
        const __m512d t268 = _mm512_fnmadd_pd(t45, t243, t265);
        /* Z store edge (REINT) */
        const __m512d _pr_0 = t143;
        const __m512d _qi_0 = t146;
        _mm512_mask_storeu_pd(&zout[2*(size_t)k], _zm0, _mm512_unpacklo_pd(_pr_0, _qi_0));
        _mm512_mask_storeu_pd(&zout[2*(size_t)k + 8], _zm1, _mm512_unpackhi_pd(_pr_0, _qi_0));
        const __m512d _pr_1 = t271;
        const __m512d _qi_1 = t272;
        _mm512_mask_storeu_pd(&zout[2*((size_t)1*Ls + k)], _zm0, _mm512_unpacklo_pd(_pr_1, _qi_1));
        _mm512_mask_storeu_pd(&zout[2*((size_t)1*Ls + k) + 8], _zm1, _mm512_unpackhi_pd(_pr_1, _qi_1));
        const __m512d _pr_2 = t269;
        const __m512d _qi_2 = t270;
        _mm512_mask_storeu_pd(&zout[2*((size_t)2*Ls + k)], _zm0, _mm512_unpacklo_pd(_pr_2, _qi_2));
        _mm512_mask_storeu_pd(&zout[2*((size_t)2*Ls + k) + 8], _zm1, _mm512_unpackhi_pd(_pr_2, _qi_2));
        const __m512d _pr_3 = t267;
        const __m512d _qi_3 = t268;
        _mm512_mask_storeu_pd(&zout[2*((size_t)3*Ls + k)], _zm0, _mm512_unpacklo_pd(_pr_3, _qi_3));
        _mm512_mask_storeu_pd(&zout[2*((size_t)3*Ls + k) + 8], _zm1, _mm512_unpackhi_pd(_pr_3, _qi_3));
        const __m512d _pr_4 = t264;
        const __m512d _qi_4 = t266;
        _mm512_mask_storeu_pd(&zout[2*((size_t)4*Ls + k)], _zm0, _mm512_unpacklo_pd(_pr_4, _qi_4));
        _mm512_mask_storeu_pd(&zout[2*((size_t)4*Ls + k) + 8], _zm1, _mm512_unpackhi_pd(_pr_4, _qi_4));
        const __m512d _pr_5 = t260;
        const __m512d _qi_5 = t262;
        _mm512_mask_storeu_pd(&zout[2*((size_t)5*Ls + k)], _zm0, _mm512_unpacklo_pd(_pr_5, _qi_5));
        _mm512_mask_storeu_pd(&zout[2*((size_t)5*Ls + k) + 8], _zm1, _mm512_unpackhi_pd(_pr_5, _qi_5));
        const __m512d _pr_6 = t256;
        const __m512d _qi_6 = t258;
        _mm512_mask_storeu_pd(&zout[2*((size_t)6*Ls + k)], _zm0, _mm512_unpacklo_pd(_pr_6, _qi_6));
        _mm512_mask_storeu_pd(&zout[2*((size_t)6*Ls + k) + 8], _zm1, _mm512_unpackhi_pd(_pr_6, _qi_6));
    }
}

__attribute__((target("avx512f")))
void radix7_z_msz_bwd_avx512(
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
        twg += 96;
    }
}
