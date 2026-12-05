/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix5_z_msz_bwd_avx512 - a backward stage of the flat chain, of radix 5, in place, with the
 * real and the imaginary parts apart in the registers.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   The data is interleaved in memory on both sides: the kernel takes the real and the imaginary
 *   parts apart as it loads, works on them without a shuffle, and joins them as it stores. One
 *   call runs Gs blocks. For each of the `count` columns k of a block, leg l, for l = 1..4, is
 *   multiplied by its twiddle, and then the backward DFT of the 5 legs zin[2*(l*Ls + k)] is
 *   taken. Output p goes to the place of leg p. Not normalized.
 *   tw_re holds, for each block, 4 records of 16 values: one cosine and then one sine, each
 *   broadcast to all the lanes. The kernel moves on by one set for each block. The caller passes
 *   the table conjugated. tw_im is not used.
 *   A kernel of the interleaved library: the caller's data is interleaved complex, and the work
 *   plane of ZTURN-T is in blocks of 8 real parts and then 8 imaginary parts.
 *   Any count of at least 1: 8 columns for each iteration of the main loop, then one masked pass
 *   for the 1 to 7 columns that are left.
 *
 * Figures, one iteration of the column loop: 8 columns
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             48: 14 add/sub, 8 mul, 26 fused multiply-add, 0 sign flips
 *   shuffles               20
 *   loads / stores         18 / 10
 *   values alive at once   18 at most, in the order written
 *   stack, GCC 16.2 -O3    2 stores, 2 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 5 --zp-mszb --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static __attribute__((always_inline)) inline void _zsg5b_body(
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
        /* SU-scheduled body (pipeline) */
        const __m512d t39 = _mm512_set1_pd(0.25);
        const __m512d t13 = _mm512_set1_pd(0.6180339887498949);
        const __m512d t36 = _mm512_set1_pd(0.55901699437494745);
        const __m512d t29 = _mm512_set1_pd(0.95105651629515353);
        const __m512d t0 = lane_re_3;
        const __m512d t1 = _mm512_loadu_pd(&tw_re[40]);
        const __m512d t2 = lane_im_3;
        const __m512d t3 = _mm512_loadu_pd(&tw_re[32]);
        const __m512d t4 = _mm512_fnmadd_pd(t2, t1, _mm512_mul_pd(t0, t3));
        const __m512d t5 = _mm512_fmadd_pd(t0, t1, _mm512_mul_pd(t2, t3));
        const __m512d t6 = lane_re_2;
        const __m512d t7 = _mm512_loadu_pd(&tw_re[24]);
        const __m512d t8 = lane_im_2;
        const __m512d t9 = _mm512_loadu_pd(&tw_re[16]);
        const __m512d t10 = _mm512_fnmadd_pd(t8, t7, _mm512_mul_pd(t6, t9));
        const __m512d t11 = _mm512_fmadd_pd(t6, t7, _mm512_mul_pd(t8, t9));
        const __m512d t33 = _mm512_add_pd(t4, t10);
        const __m512d t51 = _mm512_add_pd(t5, t11);
        const __m512d t12 = _mm512_sub_pd(t11, t5);
        const __m512d t45 = _mm512_sub_pd(t10, t4);
        const __m512d t15 = lane_re_4;
        const __m512d t16 = _mm512_loadu_pd(&tw_re[56]);
        const __m512d t17 = lane_im_4;
        const __m512d t18 = _mm512_loadu_pd(&tw_re[48]);
        const __m512d t19 = _mm512_fnmadd_pd(t17, t16, _mm512_mul_pd(t15, t18));
        const __m512d t20 = _mm512_fmadd_pd(t15, t16, _mm512_mul_pd(t17, t18));
        const __m512d t21 = lane_re_1;
        const __m512d t22 = _mm512_loadu_pd(&tw_re[8]);
        const __m512d t23 = lane_im_1;
        const __m512d t24 = _mm512_loadu_pd(&tw_re[0]);
        const __m512d t25 = _mm512_fnmadd_pd(t23, t22, _mm512_mul_pd(t21, t24));
        const __m512d t26 = _mm512_fmadd_pd(t21, t22, _mm512_mul_pd(t23, t24));
        const __m512d t34 = _mm512_add_pd(t19, t25);
        const __m512d t52 = _mm512_add_pd(t20, t26);
        const __m512d t38 = _mm512_add_pd(t33, t34);
        const __m512d t55 = _mm512_add_pd(t51, t52);
        const __m512d t27 = _mm512_sub_pd(t26, t20);
        const __m512d t47 = _mm512_sub_pd(t25, t19);
        const __m512d t35 = _mm512_sub_pd(t34, t33);
        const __m512d t53 = _mm512_sub_pd(t52, t51);
        const __m512d t79 = _mm512_fmadd_pd(t12, t13, t27);
        const __m512d t86 = _mm512_fmadd_pd(t13, t45, t47);
        const __m512d t90 = _mm512_fnmadd_pd(t13, t27, t12);
        const __m512d t93 = _mm512_fnmadd_pd(t13, t47, t45);
        const __m512d t41 = lane_re_0;
        const __m512d t77 = _mm512_add_pd(t38, t41);
        const __m512d t81 = _mm512_fnmadd_pd(t38, t39, t41);
        const __m512d t101 = _mm512_fmadd_pd(t35, t36, t81);
        const __m512d t102 = _mm512_fmadd_pd(t29, t79, t101);
        const __m512d t111 = _mm512_fnmadd_pd(t29, t79, t101);
        const __m512d t105 = _mm512_fnmadd_pd(t35, t36, t81);
        const __m512d t106 = _mm512_fnmadd_pd(t29, t90, t105);
        const __m512d t109 = _mm512_fmadd_pd(t29, t90, t105);
        const __m512d t57 = lane_im_0;
        const __m512d t78 = _mm512_add_pd(t55, t57);
        const __m512d t84 = _mm512_fnmadd_pd(t39, t55, t57);
        const __m512d t103 = _mm512_fmadd_pd(t36, t53, t84);
        const __m512d t104 = _mm512_fnmadd_pd(t29, t86, t103);
        const __m512d t112 = _mm512_fmadd_pd(t29, t86, t103);
        const __m512d t107 = _mm512_fnmadd_pd(t36, t53, t84);
        const __m512d t108 = _mm512_fmadd_pd(t29, t93, t107);
        const __m512d t110 = _mm512_fnmadd_pd(t29, t93, t107);
        /* Z store edge (REINT) */
        const __m512d _pr_0 = t77;
        const __m512d _qi_0 = t78;
        _mm512_storeu_pd(&zout[2*(size_t)k], _mm512_unpacklo_pd(_pr_0, _qi_0));
        _mm512_storeu_pd(&zout[2*(size_t)k + 8], _mm512_unpackhi_pd(_pr_0, _qi_0));
        const __m512d _pr_1 = t111;
        const __m512d _qi_1 = t112;
        _mm512_storeu_pd(&zout[2*((size_t)1*Ls + k)], _mm512_unpacklo_pd(_pr_1, _qi_1));
        _mm512_storeu_pd(&zout[2*((size_t)1*Ls + k) + 8], _mm512_unpackhi_pd(_pr_1, _qi_1));
        const __m512d _pr_2 = t109;
        const __m512d _qi_2 = t110;
        _mm512_storeu_pd(&zout[2*((size_t)2*Ls + k)], _mm512_unpacklo_pd(_pr_2, _qi_2));
        _mm512_storeu_pd(&zout[2*((size_t)2*Ls + k) + 8], _mm512_unpackhi_pd(_pr_2, _qi_2));
        const __m512d _pr_3 = t106;
        const __m512d _qi_3 = t108;
        _mm512_storeu_pd(&zout[2*((size_t)3*Ls + k)], _mm512_unpacklo_pd(_pr_3, _qi_3));
        _mm512_storeu_pd(&zout[2*((size_t)3*Ls + k) + 8], _mm512_unpackhi_pd(_pr_3, _qi_3));
        const __m512d _pr_4 = t102;
        const __m512d _qi_4 = t104;
        _mm512_storeu_pd(&zout[2*((size_t)4*Ls + k)], _mm512_unpacklo_pd(_pr_4, _qi_4));
        _mm512_storeu_pd(&zout[2*((size_t)4*Ls + k) + 8], _mm512_unpackhi_pd(_pr_4, _qi_4));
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
        /* SU-scheduled body (pipeline) */
        const __m512d t39 = _mm512_set1_pd(0.25);
        const __m512d t13 = _mm512_set1_pd(0.6180339887498949);
        const __m512d t36 = _mm512_set1_pd(0.55901699437494745);
        const __m512d t29 = _mm512_set1_pd(0.95105651629515353);
        const __m512d t0 = lane_re_3;
        const __m512d t1 = _mm512_loadu_pd(&tw_re[40]);
        const __m512d t2 = lane_im_3;
        const __m512d t3 = _mm512_loadu_pd(&tw_re[32]);
        const __m512d t4 = _mm512_fnmadd_pd(t2, t1, _mm512_mul_pd(t0, t3));
        const __m512d t5 = _mm512_fmadd_pd(t0, t1, _mm512_mul_pd(t2, t3));
        const __m512d t6 = lane_re_2;
        const __m512d t7 = _mm512_loadu_pd(&tw_re[24]);
        const __m512d t8 = lane_im_2;
        const __m512d t9 = _mm512_loadu_pd(&tw_re[16]);
        const __m512d t10 = _mm512_fnmadd_pd(t8, t7, _mm512_mul_pd(t6, t9));
        const __m512d t11 = _mm512_fmadd_pd(t6, t7, _mm512_mul_pd(t8, t9));
        const __m512d t33 = _mm512_add_pd(t4, t10);
        const __m512d t51 = _mm512_add_pd(t5, t11);
        const __m512d t12 = _mm512_sub_pd(t11, t5);
        const __m512d t45 = _mm512_sub_pd(t10, t4);
        const __m512d t15 = lane_re_4;
        const __m512d t16 = _mm512_loadu_pd(&tw_re[56]);
        const __m512d t17 = lane_im_4;
        const __m512d t18 = _mm512_loadu_pd(&tw_re[48]);
        const __m512d t19 = _mm512_fnmadd_pd(t17, t16, _mm512_mul_pd(t15, t18));
        const __m512d t20 = _mm512_fmadd_pd(t15, t16, _mm512_mul_pd(t17, t18));
        const __m512d t21 = lane_re_1;
        const __m512d t22 = _mm512_loadu_pd(&tw_re[8]);
        const __m512d t23 = lane_im_1;
        const __m512d t24 = _mm512_loadu_pd(&tw_re[0]);
        const __m512d t25 = _mm512_fnmadd_pd(t23, t22, _mm512_mul_pd(t21, t24));
        const __m512d t26 = _mm512_fmadd_pd(t21, t22, _mm512_mul_pd(t23, t24));
        const __m512d t34 = _mm512_add_pd(t19, t25);
        const __m512d t52 = _mm512_add_pd(t20, t26);
        const __m512d t38 = _mm512_add_pd(t33, t34);
        const __m512d t55 = _mm512_add_pd(t51, t52);
        const __m512d t27 = _mm512_sub_pd(t26, t20);
        const __m512d t47 = _mm512_sub_pd(t25, t19);
        const __m512d t35 = _mm512_sub_pd(t34, t33);
        const __m512d t53 = _mm512_sub_pd(t52, t51);
        const __m512d t79 = _mm512_fmadd_pd(t12, t13, t27);
        const __m512d t86 = _mm512_fmadd_pd(t13, t45, t47);
        const __m512d t90 = _mm512_fnmadd_pd(t13, t27, t12);
        const __m512d t93 = _mm512_fnmadd_pd(t13, t47, t45);
        const __m512d t41 = lane_re_0;
        const __m512d t77 = _mm512_add_pd(t38, t41);
        const __m512d t81 = _mm512_fnmadd_pd(t38, t39, t41);
        const __m512d t101 = _mm512_fmadd_pd(t35, t36, t81);
        const __m512d t102 = _mm512_fmadd_pd(t29, t79, t101);
        const __m512d t111 = _mm512_fnmadd_pd(t29, t79, t101);
        const __m512d t105 = _mm512_fnmadd_pd(t35, t36, t81);
        const __m512d t106 = _mm512_fnmadd_pd(t29, t90, t105);
        const __m512d t109 = _mm512_fmadd_pd(t29, t90, t105);
        const __m512d t57 = lane_im_0;
        const __m512d t78 = _mm512_add_pd(t55, t57);
        const __m512d t84 = _mm512_fnmadd_pd(t39, t55, t57);
        const __m512d t103 = _mm512_fmadd_pd(t36, t53, t84);
        const __m512d t104 = _mm512_fnmadd_pd(t29, t86, t103);
        const __m512d t112 = _mm512_fmadd_pd(t29, t86, t103);
        const __m512d t107 = _mm512_fnmadd_pd(t36, t53, t84);
        const __m512d t108 = _mm512_fmadd_pd(t29, t93, t107);
        const __m512d t110 = _mm512_fnmadd_pd(t29, t93, t107);
        /* Z store edge (REINT) */
        const __m512d _pr_0 = t77;
        const __m512d _qi_0 = t78;
        _mm512_mask_storeu_pd(&zout[2*(size_t)k], _zm0, _mm512_unpacklo_pd(_pr_0, _qi_0));
        _mm512_mask_storeu_pd(&zout[2*(size_t)k + 8], _zm1, _mm512_unpackhi_pd(_pr_0, _qi_0));
        const __m512d _pr_1 = t111;
        const __m512d _qi_1 = t112;
        _mm512_mask_storeu_pd(&zout[2*((size_t)1*Ls + k)], _zm0, _mm512_unpacklo_pd(_pr_1, _qi_1));
        _mm512_mask_storeu_pd(&zout[2*((size_t)1*Ls + k) + 8], _zm1, _mm512_unpackhi_pd(_pr_1, _qi_1));
        const __m512d _pr_2 = t109;
        const __m512d _qi_2 = t110;
        _mm512_mask_storeu_pd(&zout[2*((size_t)2*Ls + k)], _zm0, _mm512_unpacklo_pd(_pr_2, _qi_2));
        _mm512_mask_storeu_pd(&zout[2*((size_t)2*Ls + k) + 8], _zm1, _mm512_unpackhi_pd(_pr_2, _qi_2));
        const __m512d _pr_3 = t106;
        const __m512d _qi_3 = t108;
        _mm512_mask_storeu_pd(&zout[2*((size_t)3*Ls + k)], _zm0, _mm512_unpacklo_pd(_pr_3, _qi_3));
        _mm512_mask_storeu_pd(&zout[2*((size_t)3*Ls + k) + 8], _zm1, _mm512_unpackhi_pd(_pr_3, _qi_3));
        const __m512d _pr_4 = t102;
        const __m512d _qi_4 = t104;
        _mm512_mask_storeu_pd(&zout[2*((size_t)4*Ls + k)], _zm0, _mm512_unpacklo_pd(_pr_4, _qi_4));
        _mm512_mask_storeu_pd(&zout[2*((size_t)4*Ls + k) + 8], _zm1, _mm512_unpackhi_pd(_pr_4, _qi_4));
    }
}

__attribute__((target("avx512f")))
void radix5_z_msz_bwd_avx512(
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
        twg += 64;
    }
}
