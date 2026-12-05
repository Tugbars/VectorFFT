/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix9_z_mszt_bwd_avx512 - a backward stage of the flat chain, of radix 9, in place, with the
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
 *   tw_re holds, for each block, 8 records of 16 values: one cosine and then one sine, each
 *   broadcast to all the lanes. The kernel moves on by one set for each block. The caller passes
 *   the table conjugated. tw_im is not used.
 *   A kernel of the interleaved library: the caller's data is interleaved complex, and the work
 *   plane of ZTURN-T is in blocks of 8 real parts and then 8 imaginary parts.
 *   Any count of at least 1: 8 columns for each iteration of the main loop, then one masked pass
 *   for the 1 to 7 columns that are left.
 *
 * Figures, one iteration of the column loop: 8 columns
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             132: 42 add/sub, 22 mul, 68 fused multiply-add, 0 sign flips
 *   shuffles               36
 *   loads / stores         34 / 18
 *   values alive at once   30 at most, in the order written
 *   stack, GCC 16.2 -O3    16 stores, 16 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 9 --zp-mszt --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static __attribute__((always_inline)) inline void _zsg9b_body(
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
        const __m512d _zl_7 = _mm512_loadu_pd(&zin[2*((size_t)7*Ls + k)]);
        const __m512d _zh_7 = _mm512_loadu_pd(&zin[2*((size_t)7*Ls + k) + 8]);
        const __m512d lane_re_7 = _mm512_unpacklo_pd(_zl_7, _zh_7);
        const __m512d lane_im_7 = _mm512_unpackhi_pd(_zl_7, _zh_7);
        const __m512d _zl_8 = _mm512_loadu_pd(&zin[2*((size_t)8*Ls + k)]);
        const __m512d _zh_8 = _mm512_loadu_pd(&zin[2*((size_t)8*Ls + k) + 8]);
        const __m512d lane_re_8 = _mm512_unpacklo_pd(_zl_8, _zh_8);
        const __m512d lane_im_8 = _mm512_unpackhi_pd(_zl_8, _zh_8);
        /* SU-scheduled body (pipeline) */
        const __m512d t34 = _mm512_set1_pd(0.34202014332566888);
        const __m512d t40 = _mm512_set1_pd(0.98480775301220802);
        const __m512d t50 = _mm512_set1_pd(0.93969262078590832);
        const __m512d t52 = _mm512_set1_pd(0.49999999999999978);
        const __m512d t54 = _mm512_set1_pd(0.17364817766693041);
        const __m512d t56 = _mm512_set1_pd(0.76604444311897801);
        const __m512d t43 = _mm512_set1_pd(0.64278760968653925);
        const __m512d t37 = _mm512_set1_pd(0.86602540378443871);
        const __m512d t0 = lane_re_5;
        const __m512d t1 = lane_re_4;
        const __m512d t2 = _mm512_add_pd(t0, t1);
        const __m512d t64 = _mm512_sub_pd(t1, t0);
        const __m512d t3 = lane_re_6;
        const __m512d t4 = lane_re_3;
        const __m512d t5 = _mm512_add_pd(t3, t4);
        const __m512d t66 = _mm512_sub_pd(t4, t3);
        const __m512d t6 = lane_re_7;
        const __m512d t7 = lane_re_2;
        const __m512d t68 = _mm512_sub_pd(t7, t6);
        const __m512d t8 = _mm512_add_pd(t6, t7);
        const __m512d t9 = lane_re_8;
        const __m512d t10 = lane_re_1;
        const __m512d t11 = _mm512_add_pd(t9, t10);
        const __m512d t70 = _mm512_sub_pd(t10, t9);
        const __m512d t300 = _mm512_fnmadd_pd(t34, t64, _mm512_fnmadd_pd(t37, t66, _mm512_fnmsub_pd(t43, t70, _mm512_mul_pd(t40, t68))));
        const __m512d t312 = _mm512_fmadd_pd(t43, t64, _mm512_fmadd_pd(t37, t66, _mm512_fnmsub_pd(t40, t70, _mm512_mul_pd(t34, t68))));
        const __m512d t324 = _mm512_fmadd_pd(t40, t64, _mm512_fnmadd_pd(t37, t66, _mm512_fmsub_pd(t43, t68, _mm512_mul_pd(t34, t70))));
        const __m512d t357 = _mm512_sub_pd(_mm512_sub_pd(t68, t70), t64);
        const __m512d t12 = lane_re_0;
        const __m512d t247 = _mm512_fnmadd_pd(t2, t52, _mm512_add_pd(t5, _mm512_fnmadd_pd(t8, t52, _mm512_fnmadd_pd(t11, t52, t12))));
        const __m512d t295 = _mm512_fnmadd_pd(t2, t50, _mm512_fnmadd_pd(t5, t52, _mm512_fmadd_pd(t8, t54, _mm512_fmadd_pd(t11, t56, t12))));
        const __m512d t307 = _mm512_fmadd_pd(t2, t56, _mm512_fnmadd_pd(t5, t52, _mm512_fnmadd_pd(t8, t50, _mm512_fmadd_pd(t11, t54, t12))));
        const __m512d t319 = _mm512_fmadd_pd(t2, t54, _mm512_fnmadd_pd(t5, t52, _mm512_fmadd_pd(t8, t56, _mm512_fnmadd_pd(t11, t50, t12))));
        const __m512d t16 = _mm512_add_pd(t2, _mm512_add_pd(t5, _mm512_add_pd(t8, _mm512_add_pd(t11, t12))));
        const __m512d t17 = lane_im_5;
        const __m512d t18 = lane_im_4;
        const __m512d t19 = _mm512_add_pd(t17, t18);
        const __m512d t35 = _mm512_sub_pd(t18, t17);
        const __m512d t20 = lane_im_6;
        const __m512d t21 = lane_im_3;
        const __m512d t22 = _mm512_add_pd(t20, t21);
        const __m512d t38 = _mm512_sub_pd(t21, t20);
        const __m512d t23 = lane_im_7;
        const __m512d t24 = lane_im_2;
        const __m512d t41 = _mm512_sub_pd(t24, t23);
        const __m512d t25 = _mm512_add_pd(t23, t24);
        const __m512d t26 = lane_im_8;
        const __m512d t27 = lane_im_1;
        const __m512d t28 = _mm512_add_pd(t26, t27);
        const __m512d t44 = _mm512_sub_pd(t27, t26);
        const __m512d t293 = _mm512_fnmadd_pd(t34, t35, _mm512_fnmadd_pd(t37, t38, _mm512_fnmsub_pd(t43, t44, _mm512_mul_pd(t40, t41))));
        const __m512d t305 = _mm512_fmadd_pd(t35, t43, _mm512_fmadd_pd(t37, t38, _mm512_fnmsub_pd(t40, t44, _mm512_mul_pd(t34, t41))));
        const __m512d t317 = _mm512_fmadd_pd(t35, t40, _mm512_fnmadd_pd(t37, t38, _mm512_fmsub_pd(t41, t43, _mm512_mul_pd(t34, t44))));
        const __m512d t354 = _mm512_sub_pd(_mm512_sub_pd(t41, t44), t35);
        const __m512d t296 = _mm512_add_pd(t293, t295);
        const __m512d t308 = _mm512_add_pd(t305, t307);
        const __m512d t320 = _mm512_add_pd(t317, t319);
        const __m512d t328 = _mm512_sub_pd(t319, t317);
        const __m512d t332 = _mm512_sub_pd(t307, t305);
        const __m512d t336 = _mm512_sub_pd(t295, t293);
        const __m512d t366 = _mm512_fmadd_pd(t37, t354, t247);
        const __m512d t370 = _mm512_fnmadd_pd(t37, t354, t247);
        const __m512d t29 = lane_im_0;
        const __m512d t252 = _mm512_fnmadd_pd(t19, t52, _mm512_add_pd(t22, _mm512_fnmadd_pd(t25, t52, _mm512_fnmadd_pd(t28, t52, t29))));
        const __m512d t298 = _mm512_fnmadd_pd(t19, t50, _mm512_fnmadd_pd(t22, t52, _mm512_fmadd_pd(t25, t54, _mm512_fmadd_pd(t28, t56, t29))));
        const __m512d t310 = _mm512_fmadd_pd(t19, t56, _mm512_fnmadd_pd(t22, t52, _mm512_fnmadd_pd(t25, t50, _mm512_fmadd_pd(t28, t54, t29))));
        const __m512d t322 = _mm512_fmadd_pd(t19, t54, _mm512_fnmadd_pd(t22, t52, _mm512_fmadd_pd(t25, t56, _mm512_fnmadd_pd(t28, t50, t29))));
        const __m512d t33 = _mm512_add_pd(t19, _mm512_add_pd(t22, _mm512_add_pd(t25, _mm512_add_pd(t28, t29))));
        const __m512d t301 = _mm512_sub_pd(t298, t300);
        const __m512d t313 = _mm512_sub_pd(t310, t312);
        const __m512d t325 = _mm512_sub_pd(t322, t324);
        const __m512d t329 = _mm512_add_pd(t322, t324);
        const __m512d t333 = _mm512_add_pd(t310, t312);
        const __m512d t337 = _mm512_add_pd(t298, t300);
        const __m512d t367 = _mm512_fnmadd_pd(t37, t357, t252);
        const __m512d t371 = _mm512_fmadd_pd(t37, t357, t252);
        const __m512d t63 = _mm512_loadu_pd(&tw_re[0]);
        const __m512d t85 = _mm512_loadu_pd(&tw_re[8]);
        const __m512d t302 = _mm512_fnmadd_pd(t301, t85, _mm512_mul_pd(t296, t63));
        const __m512d t303 = _mm512_fmadd_pd(t296, t85, _mm512_mul_pd(t301, t63));
        const __m512d t103 = _mm512_loadu_pd(&tw_re[16]);
        const __m512d t119 = _mm512_loadu_pd(&tw_re[24]);
        const __m512d t314 = _mm512_fnmadd_pd(t313, t119, _mm512_mul_pd(t308, t103));
        const __m512d t315 = _mm512_fmadd_pd(t308, t119, _mm512_mul_pd(t313, t103));
        const __m512d t138 = _mm512_loadu_pd(&tw_re[32]);
        const __m512d t153 = _mm512_loadu_pd(&tw_re[40]);
        const __m512d t368 = _mm512_fnmadd_pd(t367, t153, _mm512_mul_pd(t366, t138));
        const __m512d t369 = _mm512_fmadd_pd(t366, t153, _mm512_mul_pd(t367, t138));
        const __m512d t171 = _mm512_loadu_pd(&tw_re[48]);
        const __m512d t187 = _mm512_loadu_pd(&tw_re[56]);
        const __m512d t326 = _mm512_fnmadd_pd(t325, t187, _mm512_mul_pd(t320, t171));
        const __m512d t327 = _mm512_fmadd_pd(t320, t187, _mm512_mul_pd(t325, t171));
        const __m512d t191 = _mm512_loadu_pd(&tw_re[64]);
        const __m512d t193 = _mm512_loadu_pd(&tw_re[72]);
        const __m512d t330 = _mm512_fnmadd_pd(t329, t193, _mm512_mul_pd(t328, t191));
        const __m512d t331 = _mm512_fmadd_pd(t328, t193, _mm512_mul_pd(t329, t191));
        const __m512d t197 = _mm512_loadu_pd(&tw_re[80]);
        const __m512d t199 = _mm512_loadu_pd(&tw_re[88]);
        const __m512d t372 = _mm512_fnmadd_pd(t371, t199, _mm512_mul_pd(t370, t197));
        const __m512d t373 = _mm512_fmadd_pd(t370, t199, _mm512_mul_pd(t371, t197));
        const __m512d t203 = _mm512_loadu_pd(&tw_re[96]);
        const __m512d t205 = _mm512_loadu_pd(&tw_re[104]);
        const __m512d t334 = _mm512_fnmadd_pd(t333, t205, _mm512_mul_pd(t332, t203));
        const __m512d t335 = _mm512_fmadd_pd(t332, t205, _mm512_mul_pd(t333, t203));
        const __m512d t209 = _mm512_loadu_pd(&tw_re[112]);
        const __m512d t211 = _mm512_loadu_pd(&tw_re[120]);
        const __m512d t338 = _mm512_fnmadd_pd(t337, t211, _mm512_mul_pd(t336, t209));
        const __m512d t339 = _mm512_fmadd_pd(t336, t211, _mm512_mul_pd(t337, t209));
        /* Z store edge (REINT) */
        const __m512d _pr_0 = t16;
        const __m512d _qi_0 = t33;
        _mm512_storeu_pd(&zout[2*(size_t)k], _mm512_unpacklo_pd(_pr_0, _qi_0));
        _mm512_storeu_pd(&zout[2*(size_t)k + 8], _mm512_unpackhi_pd(_pr_0, _qi_0));
        const __m512d _pr_1 = t302;
        const __m512d _qi_1 = t303;
        _mm512_storeu_pd(&zout[2*((size_t)1*Ls + k)], _mm512_unpacklo_pd(_pr_1, _qi_1));
        _mm512_storeu_pd(&zout[2*((size_t)1*Ls + k) + 8], _mm512_unpackhi_pd(_pr_1, _qi_1));
        const __m512d _pr_2 = t314;
        const __m512d _qi_2 = t315;
        _mm512_storeu_pd(&zout[2*((size_t)2*Ls + k)], _mm512_unpacklo_pd(_pr_2, _qi_2));
        _mm512_storeu_pd(&zout[2*((size_t)2*Ls + k) + 8], _mm512_unpackhi_pd(_pr_2, _qi_2));
        const __m512d _pr_3 = t368;
        const __m512d _qi_3 = t369;
        _mm512_storeu_pd(&zout[2*((size_t)3*Ls + k)], _mm512_unpacklo_pd(_pr_3, _qi_3));
        _mm512_storeu_pd(&zout[2*((size_t)3*Ls + k) + 8], _mm512_unpackhi_pd(_pr_3, _qi_3));
        const __m512d _pr_4 = t326;
        const __m512d _qi_4 = t327;
        _mm512_storeu_pd(&zout[2*((size_t)4*Ls + k)], _mm512_unpacklo_pd(_pr_4, _qi_4));
        _mm512_storeu_pd(&zout[2*((size_t)4*Ls + k) + 8], _mm512_unpackhi_pd(_pr_4, _qi_4));
        const __m512d _pr_5 = t330;
        const __m512d _qi_5 = t331;
        _mm512_storeu_pd(&zout[2*((size_t)5*Ls + k)], _mm512_unpacklo_pd(_pr_5, _qi_5));
        _mm512_storeu_pd(&zout[2*((size_t)5*Ls + k) + 8], _mm512_unpackhi_pd(_pr_5, _qi_5));
        const __m512d _pr_6 = t372;
        const __m512d _qi_6 = t373;
        _mm512_storeu_pd(&zout[2*((size_t)6*Ls + k)], _mm512_unpacklo_pd(_pr_6, _qi_6));
        _mm512_storeu_pd(&zout[2*((size_t)6*Ls + k) + 8], _mm512_unpackhi_pd(_pr_6, _qi_6));
        const __m512d _pr_7 = t334;
        const __m512d _qi_7 = t335;
        _mm512_storeu_pd(&zout[2*((size_t)7*Ls + k)], _mm512_unpacklo_pd(_pr_7, _qi_7));
        _mm512_storeu_pd(&zout[2*((size_t)7*Ls + k) + 8], _mm512_unpackhi_pd(_pr_7, _qi_7));
        const __m512d _pr_8 = t338;
        const __m512d _qi_8 = t339;
        _mm512_storeu_pd(&zout[2*((size_t)8*Ls + k)], _mm512_unpacklo_pd(_pr_8, _qi_8));
        _mm512_storeu_pd(&zout[2*((size_t)8*Ls + k) + 8], _mm512_unpackhi_pd(_pr_8, _qi_8));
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
        const __m512d _zl_7 = _mm512_maskz_loadu_pd(_zm0, &zin[2*((size_t)7*Ls + k)]);
        const __m512d _zh_7 = _mm512_maskz_loadu_pd(_zm1, &zin[2*((size_t)7*Ls + k) + 8]);
        const __m512d lane_re_7 = _mm512_unpacklo_pd(_zl_7, _zh_7);
        const __m512d lane_im_7 = _mm512_unpackhi_pd(_zl_7, _zh_7);
        const __m512d _zl_8 = _mm512_maskz_loadu_pd(_zm0, &zin[2*((size_t)8*Ls + k)]);
        const __m512d _zh_8 = _mm512_maskz_loadu_pd(_zm1, &zin[2*((size_t)8*Ls + k) + 8]);
        const __m512d lane_re_8 = _mm512_unpacklo_pd(_zl_8, _zh_8);
        const __m512d lane_im_8 = _mm512_unpackhi_pd(_zl_8, _zh_8);
        /* SU-scheduled body (pipeline) */
        const __m512d t34 = _mm512_set1_pd(0.34202014332566888);
        const __m512d t40 = _mm512_set1_pd(0.98480775301220802);
        const __m512d t50 = _mm512_set1_pd(0.93969262078590832);
        const __m512d t52 = _mm512_set1_pd(0.49999999999999978);
        const __m512d t54 = _mm512_set1_pd(0.17364817766693041);
        const __m512d t56 = _mm512_set1_pd(0.76604444311897801);
        const __m512d t43 = _mm512_set1_pd(0.64278760968653925);
        const __m512d t37 = _mm512_set1_pd(0.86602540378443871);
        const __m512d t0 = lane_re_5;
        const __m512d t1 = lane_re_4;
        const __m512d t2 = _mm512_add_pd(t0, t1);
        const __m512d t64 = _mm512_sub_pd(t1, t0);
        const __m512d t3 = lane_re_6;
        const __m512d t4 = lane_re_3;
        const __m512d t5 = _mm512_add_pd(t3, t4);
        const __m512d t66 = _mm512_sub_pd(t4, t3);
        const __m512d t6 = lane_re_7;
        const __m512d t7 = lane_re_2;
        const __m512d t68 = _mm512_sub_pd(t7, t6);
        const __m512d t8 = _mm512_add_pd(t6, t7);
        const __m512d t9 = lane_re_8;
        const __m512d t10 = lane_re_1;
        const __m512d t11 = _mm512_add_pd(t9, t10);
        const __m512d t70 = _mm512_sub_pd(t10, t9);
        const __m512d t300 = _mm512_fnmadd_pd(t34, t64, _mm512_fnmadd_pd(t37, t66, _mm512_fnmsub_pd(t43, t70, _mm512_mul_pd(t40, t68))));
        const __m512d t312 = _mm512_fmadd_pd(t43, t64, _mm512_fmadd_pd(t37, t66, _mm512_fnmsub_pd(t40, t70, _mm512_mul_pd(t34, t68))));
        const __m512d t324 = _mm512_fmadd_pd(t40, t64, _mm512_fnmadd_pd(t37, t66, _mm512_fmsub_pd(t43, t68, _mm512_mul_pd(t34, t70))));
        const __m512d t357 = _mm512_sub_pd(_mm512_sub_pd(t68, t70), t64);
        const __m512d t12 = lane_re_0;
        const __m512d t247 = _mm512_fnmadd_pd(t2, t52, _mm512_add_pd(t5, _mm512_fnmadd_pd(t8, t52, _mm512_fnmadd_pd(t11, t52, t12))));
        const __m512d t295 = _mm512_fnmadd_pd(t2, t50, _mm512_fnmadd_pd(t5, t52, _mm512_fmadd_pd(t8, t54, _mm512_fmadd_pd(t11, t56, t12))));
        const __m512d t307 = _mm512_fmadd_pd(t2, t56, _mm512_fnmadd_pd(t5, t52, _mm512_fnmadd_pd(t8, t50, _mm512_fmadd_pd(t11, t54, t12))));
        const __m512d t319 = _mm512_fmadd_pd(t2, t54, _mm512_fnmadd_pd(t5, t52, _mm512_fmadd_pd(t8, t56, _mm512_fnmadd_pd(t11, t50, t12))));
        const __m512d t16 = _mm512_add_pd(t2, _mm512_add_pd(t5, _mm512_add_pd(t8, _mm512_add_pd(t11, t12))));
        const __m512d t17 = lane_im_5;
        const __m512d t18 = lane_im_4;
        const __m512d t19 = _mm512_add_pd(t17, t18);
        const __m512d t35 = _mm512_sub_pd(t18, t17);
        const __m512d t20 = lane_im_6;
        const __m512d t21 = lane_im_3;
        const __m512d t22 = _mm512_add_pd(t20, t21);
        const __m512d t38 = _mm512_sub_pd(t21, t20);
        const __m512d t23 = lane_im_7;
        const __m512d t24 = lane_im_2;
        const __m512d t41 = _mm512_sub_pd(t24, t23);
        const __m512d t25 = _mm512_add_pd(t23, t24);
        const __m512d t26 = lane_im_8;
        const __m512d t27 = lane_im_1;
        const __m512d t28 = _mm512_add_pd(t26, t27);
        const __m512d t44 = _mm512_sub_pd(t27, t26);
        const __m512d t293 = _mm512_fnmadd_pd(t34, t35, _mm512_fnmadd_pd(t37, t38, _mm512_fnmsub_pd(t43, t44, _mm512_mul_pd(t40, t41))));
        const __m512d t305 = _mm512_fmadd_pd(t35, t43, _mm512_fmadd_pd(t37, t38, _mm512_fnmsub_pd(t40, t44, _mm512_mul_pd(t34, t41))));
        const __m512d t317 = _mm512_fmadd_pd(t35, t40, _mm512_fnmadd_pd(t37, t38, _mm512_fmsub_pd(t41, t43, _mm512_mul_pd(t34, t44))));
        const __m512d t354 = _mm512_sub_pd(_mm512_sub_pd(t41, t44), t35);
        const __m512d t296 = _mm512_add_pd(t293, t295);
        const __m512d t308 = _mm512_add_pd(t305, t307);
        const __m512d t320 = _mm512_add_pd(t317, t319);
        const __m512d t328 = _mm512_sub_pd(t319, t317);
        const __m512d t332 = _mm512_sub_pd(t307, t305);
        const __m512d t336 = _mm512_sub_pd(t295, t293);
        const __m512d t366 = _mm512_fmadd_pd(t37, t354, t247);
        const __m512d t370 = _mm512_fnmadd_pd(t37, t354, t247);
        const __m512d t29 = lane_im_0;
        const __m512d t252 = _mm512_fnmadd_pd(t19, t52, _mm512_add_pd(t22, _mm512_fnmadd_pd(t25, t52, _mm512_fnmadd_pd(t28, t52, t29))));
        const __m512d t298 = _mm512_fnmadd_pd(t19, t50, _mm512_fnmadd_pd(t22, t52, _mm512_fmadd_pd(t25, t54, _mm512_fmadd_pd(t28, t56, t29))));
        const __m512d t310 = _mm512_fmadd_pd(t19, t56, _mm512_fnmadd_pd(t22, t52, _mm512_fnmadd_pd(t25, t50, _mm512_fmadd_pd(t28, t54, t29))));
        const __m512d t322 = _mm512_fmadd_pd(t19, t54, _mm512_fnmadd_pd(t22, t52, _mm512_fmadd_pd(t25, t56, _mm512_fnmadd_pd(t28, t50, t29))));
        const __m512d t33 = _mm512_add_pd(t19, _mm512_add_pd(t22, _mm512_add_pd(t25, _mm512_add_pd(t28, t29))));
        const __m512d t301 = _mm512_sub_pd(t298, t300);
        const __m512d t313 = _mm512_sub_pd(t310, t312);
        const __m512d t325 = _mm512_sub_pd(t322, t324);
        const __m512d t329 = _mm512_add_pd(t322, t324);
        const __m512d t333 = _mm512_add_pd(t310, t312);
        const __m512d t337 = _mm512_add_pd(t298, t300);
        const __m512d t367 = _mm512_fnmadd_pd(t37, t357, t252);
        const __m512d t371 = _mm512_fmadd_pd(t37, t357, t252);
        const __m512d t63 = _mm512_loadu_pd(&tw_re[0]);
        const __m512d t85 = _mm512_loadu_pd(&tw_re[8]);
        const __m512d t302 = _mm512_fnmadd_pd(t301, t85, _mm512_mul_pd(t296, t63));
        const __m512d t303 = _mm512_fmadd_pd(t296, t85, _mm512_mul_pd(t301, t63));
        const __m512d t103 = _mm512_loadu_pd(&tw_re[16]);
        const __m512d t119 = _mm512_loadu_pd(&tw_re[24]);
        const __m512d t314 = _mm512_fnmadd_pd(t313, t119, _mm512_mul_pd(t308, t103));
        const __m512d t315 = _mm512_fmadd_pd(t308, t119, _mm512_mul_pd(t313, t103));
        const __m512d t138 = _mm512_loadu_pd(&tw_re[32]);
        const __m512d t153 = _mm512_loadu_pd(&tw_re[40]);
        const __m512d t368 = _mm512_fnmadd_pd(t367, t153, _mm512_mul_pd(t366, t138));
        const __m512d t369 = _mm512_fmadd_pd(t366, t153, _mm512_mul_pd(t367, t138));
        const __m512d t171 = _mm512_loadu_pd(&tw_re[48]);
        const __m512d t187 = _mm512_loadu_pd(&tw_re[56]);
        const __m512d t326 = _mm512_fnmadd_pd(t325, t187, _mm512_mul_pd(t320, t171));
        const __m512d t327 = _mm512_fmadd_pd(t320, t187, _mm512_mul_pd(t325, t171));
        const __m512d t191 = _mm512_loadu_pd(&tw_re[64]);
        const __m512d t193 = _mm512_loadu_pd(&tw_re[72]);
        const __m512d t330 = _mm512_fnmadd_pd(t329, t193, _mm512_mul_pd(t328, t191));
        const __m512d t331 = _mm512_fmadd_pd(t328, t193, _mm512_mul_pd(t329, t191));
        const __m512d t197 = _mm512_loadu_pd(&tw_re[80]);
        const __m512d t199 = _mm512_loadu_pd(&tw_re[88]);
        const __m512d t372 = _mm512_fnmadd_pd(t371, t199, _mm512_mul_pd(t370, t197));
        const __m512d t373 = _mm512_fmadd_pd(t370, t199, _mm512_mul_pd(t371, t197));
        const __m512d t203 = _mm512_loadu_pd(&tw_re[96]);
        const __m512d t205 = _mm512_loadu_pd(&tw_re[104]);
        const __m512d t334 = _mm512_fnmadd_pd(t333, t205, _mm512_mul_pd(t332, t203));
        const __m512d t335 = _mm512_fmadd_pd(t332, t205, _mm512_mul_pd(t333, t203));
        const __m512d t209 = _mm512_loadu_pd(&tw_re[112]);
        const __m512d t211 = _mm512_loadu_pd(&tw_re[120]);
        const __m512d t338 = _mm512_fnmadd_pd(t337, t211, _mm512_mul_pd(t336, t209));
        const __m512d t339 = _mm512_fmadd_pd(t336, t211, _mm512_mul_pd(t337, t209));
        /* Z store edge (REINT) */
        const __m512d _pr_0 = t16;
        const __m512d _qi_0 = t33;
        _mm512_mask_storeu_pd(&zout[2*(size_t)k], _zm0, _mm512_unpacklo_pd(_pr_0, _qi_0));
        _mm512_mask_storeu_pd(&zout[2*(size_t)k + 8], _zm1, _mm512_unpackhi_pd(_pr_0, _qi_0));
        const __m512d _pr_1 = t302;
        const __m512d _qi_1 = t303;
        _mm512_mask_storeu_pd(&zout[2*((size_t)1*Ls + k)], _zm0, _mm512_unpacklo_pd(_pr_1, _qi_1));
        _mm512_mask_storeu_pd(&zout[2*((size_t)1*Ls + k) + 8], _zm1, _mm512_unpackhi_pd(_pr_1, _qi_1));
        const __m512d _pr_2 = t314;
        const __m512d _qi_2 = t315;
        _mm512_mask_storeu_pd(&zout[2*((size_t)2*Ls + k)], _zm0, _mm512_unpacklo_pd(_pr_2, _qi_2));
        _mm512_mask_storeu_pd(&zout[2*((size_t)2*Ls + k) + 8], _zm1, _mm512_unpackhi_pd(_pr_2, _qi_2));
        const __m512d _pr_3 = t368;
        const __m512d _qi_3 = t369;
        _mm512_mask_storeu_pd(&zout[2*((size_t)3*Ls + k)], _zm0, _mm512_unpacklo_pd(_pr_3, _qi_3));
        _mm512_mask_storeu_pd(&zout[2*((size_t)3*Ls + k) + 8], _zm1, _mm512_unpackhi_pd(_pr_3, _qi_3));
        const __m512d _pr_4 = t326;
        const __m512d _qi_4 = t327;
        _mm512_mask_storeu_pd(&zout[2*((size_t)4*Ls + k)], _zm0, _mm512_unpacklo_pd(_pr_4, _qi_4));
        _mm512_mask_storeu_pd(&zout[2*((size_t)4*Ls + k) + 8], _zm1, _mm512_unpackhi_pd(_pr_4, _qi_4));
        const __m512d _pr_5 = t330;
        const __m512d _qi_5 = t331;
        _mm512_mask_storeu_pd(&zout[2*((size_t)5*Ls + k)], _zm0, _mm512_unpacklo_pd(_pr_5, _qi_5));
        _mm512_mask_storeu_pd(&zout[2*((size_t)5*Ls + k) + 8], _zm1, _mm512_unpackhi_pd(_pr_5, _qi_5));
        const __m512d _pr_6 = t372;
        const __m512d _qi_6 = t373;
        _mm512_mask_storeu_pd(&zout[2*((size_t)6*Ls + k)], _zm0, _mm512_unpacklo_pd(_pr_6, _qi_6));
        _mm512_mask_storeu_pd(&zout[2*((size_t)6*Ls + k) + 8], _zm1, _mm512_unpackhi_pd(_pr_6, _qi_6));
        const __m512d _pr_7 = t334;
        const __m512d _qi_7 = t335;
        _mm512_mask_storeu_pd(&zout[2*((size_t)7*Ls + k)], _zm0, _mm512_unpacklo_pd(_pr_7, _qi_7));
        _mm512_mask_storeu_pd(&zout[2*((size_t)7*Ls + k) + 8], _zm1, _mm512_unpackhi_pd(_pr_7, _qi_7));
        const __m512d _pr_8 = t338;
        const __m512d _qi_8 = t339;
        _mm512_mask_storeu_pd(&zout[2*((size_t)8*Ls + k)], _zm0, _mm512_unpacklo_pd(_pr_8, _qi_8));
        _mm512_mask_storeu_pd(&zout[2*((size_t)8*Ls + k) + 8], _zm1, _mm512_unpackhi_pd(_pr_8, _qi_8));
    }
}

__attribute__((target("avx512f")))
void radix9_z_mszt_bwd_avx512(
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
        twg += 128;
    }
}
