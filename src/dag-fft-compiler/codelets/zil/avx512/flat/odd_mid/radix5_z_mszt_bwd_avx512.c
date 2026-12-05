/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix5_z_mszt_bwd_avx512 - a backward stage of the flat chain, of radix 5, in place, with the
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
 *   values alive at once   16 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 5 --zp-mszt --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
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
        const __m512d t30 = _mm512_set1_pd(0.25);
        const __m512d t19 = _mm512_set1_pd(0.6180339887498949);
        const __m512d t28 = _mm512_set1_pd(0.55901699437494745);
        const __m512d t23 = _mm512_set1_pd(0.95105651629515353);
        const __m512d t0 = lane_re_3;
        const __m512d t1 = lane_re_2;
        const __m512d t2 = _mm512_add_pd(t0, t1);
        const __m512d t36 = _mm512_sub_pd(t1, t0);
        const __m512d t3 = lane_re_4;
        const __m512d t4 = lane_re_1;
        const __m512d t5 = _mm512_add_pd(t3, t4);
        const __m512d t6 = _mm512_add_pd(t2, t5);
        const __m512d t38 = _mm512_sub_pd(t4, t3);
        const __m512d t27 = _mm512_sub_pd(t5, t2);
        const __m512d t84 = _mm512_fmadd_pd(t19, t36, t38);
        const __m512d t96 = _mm512_fnmadd_pd(t19, t38, t36);
        const __m512d t7 = lane_re_0;
        const __m512d t8 = _mm512_add_pd(t6, t7);
        const __m512d t79 = _mm512_fnmadd_pd(t6, t30, t7);
        const __m512d t109 = _mm512_fmadd_pd(t27, t28, t79);
        const __m512d t115 = _mm512_fnmadd_pd(t27, t28, t79);
        const __m512d t9 = lane_im_3;
        const __m512d t10 = lane_im_2;
        const __m512d t11 = _mm512_add_pd(t9, t10);
        const __m512d t18 = _mm512_sub_pd(t10, t9);
        const __m512d t12 = lane_im_4;
        const __m512d t13 = lane_im_1;
        const __m512d t14 = _mm512_add_pd(t12, t13);
        const __m512d t15 = _mm512_add_pd(t11, t14);
        const __m512d t21 = _mm512_sub_pd(t13, t12);
        const __m512d t42 = _mm512_sub_pd(t14, t11);
        const __m512d t81 = _mm512_fmadd_pd(t18, t19, t21);
        const __m512d t91 = _mm512_fnmadd_pd(t19, t21, t18);
        const __m512d t110 = _mm512_fnmadd_pd(t23, t81, t109);
        const __m512d t116 = _mm512_fmadd_pd(t23, t91, t115);
        const __m512d t121 = _mm512_fnmadd_pd(t23, t91, t115);
        const __m512d t125 = _mm512_fmadd_pd(t23, t81, t109);
        const __m512d t16 = lane_im_0;
        const __m512d t17 = _mm512_add_pd(t15, t16);
        const __m512d t86 = _mm512_fnmadd_pd(t15, t30, t16);
        const __m512d t111 = _mm512_fmadd_pd(t28, t42, t86);
        const __m512d t117 = _mm512_fnmadd_pd(t28, t42, t86);
        const __m512d t112 = _mm512_fmadd_pd(t23, t84, t111);
        const __m512d t118 = _mm512_fnmadd_pd(t23, t96, t117);
        const __m512d t122 = _mm512_fmadd_pd(t23, t96, t117);
        const __m512d t126 = _mm512_fnmadd_pd(t23, t84, t111);
        const __m512d t35 = _mm512_loadu_pd(&tw_re[0]);
        const __m512d t48 = _mm512_loadu_pd(&tw_re[8]);
        const __m512d t113 = _mm512_fnmadd_pd(t112, t48, _mm512_mul_pd(t110, t35));
        const __m512d t114 = _mm512_fmadd_pd(t110, t48, _mm512_mul_pd(t112, t35));
        const __m512d t57 = _mm512_loadu_pd(&tw_re[16]);
        const __m512d t64 = _mm512_loadu_pd(&tw_re[24]);
        const __m512d t119 = _mm512_fnmadd_pd(t118, t64, _mm512_mul_pd(t116, t57));
        const __m512d t120 = _mm512_fmadd_pd(t116, t64, _mm512_mul_pd(t118, t57));
        const __m512d t68 = _mm512_loadu_pd(&tw_re[32]);
        const __m512d t70 = _mm512_loadu_pd(&tw_re[40]);
        const __m512d t123 = _mm512_fnmadd_pd(t122, t70, _mm512_mul_pd(t121, t68));
        const __m512d t124 = _mm512_fmadd_pd(t121, t70, _mm512_mul_pd(t122, t68));
        const __m512d t74 = _mm512_loadu_pd(&tw_re[48]);
        const __m512d t76 = _mm512_loadu_pd(&tw_re[56]);
        const __m512d t127 = _mm512_fnmadd_pd(t126, t76, _mm512_mul_pd(t125, t74));
        const __m512d t128 = _mm512_fmadd_pd(t125, t76, _mm512_mul_pd(t126, t74));
        /* Z store edge (REINT) */
        const __m512d _pr_0 = t8;
        const __m512d _qi_0 = t17;
        _mm512_storeu_pd(&zout[2*(size_t)k], _mm512_unpacklo_pd(_pr_0, _qi_0));
        _mm512_storeu_pd(&zout[2*(size_t)k + 8], _mm512_unpackhi_pd(_pr_0, _qi_0));
        const __m512d _pr_1 = t113;
        const __m512d _qi_1 = t114;
        _mm512_storeu_pd(&zout[2*((size_t)1*Ls + k)], _mm512_unpacklo_pd(_pr_1, _qi_1));
        _mm512_storeu_pd(&zout[2*((size_t)1*Ls + k) + 8], _mm512_unpackhi_pd(_pr_1, _qi_1));
        const __m512d _pr_2 = t119;
        const __m512d _qi_2 = t120;
        _mm512_storeu_pd(&zout[2*((size_t)2*Ls + k)], _mm512_unpacklo_pd(_pr_2, _qi_2));
        _mm512_storeu_pd(&zout[2*((size_t)2*Ls + k) + 8], _mm512_unpackhi_pd(_pr_2, _qi_2));
        const __m512d _pr_3 = t123;
        const __m512d _qi_3 = t124;
        _mm512_storeu_pd(&zout[2*((size_t)3*Ls + k)], _mm512_unpacklo_pd(_pr_3, _qi_3));
        _mm512_storeu_pd(&zout[2*((size_t)3*Ls + k) + 8], _mm512_unpackhi_pd(_pr_3, _qi_3));
        const __m512d _pr_4 = t127;
        const __m512d _qi_4 = t128;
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
        const __m512d t30 = _mm512_set1_pd(0.25);
        const __m512d t19 = _mm512_set1_pd(0.6180339887498949);
        const __m512d t28 = _mm512_set1_pd(0.55901699437494745);
        const __m512d t23 = _mm512_set1_pd(0.95105651629515353);
        const __m512d t0 = lane_re_3;
        const __m512d t1 = lane_re_2;
        const __m512d t2 = _mm512_add_pd(t0, t1);
        const __m512d t36 = _mm512_sub_pd(t1, t0);
        const __m512d t3 = lane_re_4;
        const __m512d t4 = lane_re_1;
        const __m512d t5 = _mm512_add_pd(t3, t4);
        const __m512d t6 = _mm512_add_pd(t2, t5);
        const __m512d t38 = _mm512_sub_pd(t4, t3);
        const __m512d t27 = _mm512_sub_pd(t5, t2);
        const __m512d t84 = _mm512_fmadd_pd(t19, t36, t38);
        const __m512d t96 = _mm512_fnmadd_pd(t19, t38, t36);
        const __m512d t7 = lane_re_0;
        const __m512d t8 = _mm512_add_pd(t6, t7);
        const __m512d t79 = _mm512_fnmadd_pd(t6, t30, t7);
        const __m512d t109 = _mm512_fmadd_pd(t27, t28, t79);
        const __m512d t115 = _mm512_fnmadd_pd(t27, t28, t79);
        const __m512d t9 = lane_im_3;
        const __m512d t10 = lane_im_2;
        const __m512d t11 = _mm512_add_pd(t9, t10);
        const __m512d t18 = _mm512_sub_pd(t10, t9);
        const __m512d t12 = lane_im_4;
        const __m512d t13 = lane_im_1;
        const __m512d t14 = _mm512_add_pd(t12, t13);
        const __m512d t15 = _mm512_add_pd(t11, t14);
        const __m512d t21 = _mm512_sub_pd(t13, t12);
        const __m512d t42 = _mm512_sub_pd(t14, t11);
        const __m512d t81 = _mm512_fmadd_pd(t18, t19, t21);
        const __m512d t91 = _mm512_fnmadd_pd(t19, t21, t18);
        const __m512d t110 = _mm512_fnmadd_pd(t23, t81, t109);
        const __m512d t116 = _mm512_fmadd_pd(t23, t91, t115);
        const __m512d t121 = _mm512_fnmadd_pd(t23, t91, t115);
        const __m512d t125 = _mm512_fmadd_pd(t23, t81, t109);
        const __m512d t16 = lane_im_0;
        const __m512d t17 = _mm512_add_pd(t15, t16);
        const __m512d t86 = _mm512_fnmadd_pd(t15, t30, t16);
        const __m512d t111 = _mm512_fmadd_pd(t28, t42, t86);
        const __m512d t117 = _mm512_fnmadd_pd(t28, t42, t86);
        const __m512d t112 = _mm512_fmadd_pd(t23, t84, t111);
        const __m512d t118 = _mm512_fnmadd_pd(t23, t96, t117);
        const __m512d t122 = _mm512_fmadd_pd(t23, t96, t117);
        const __m512d t126 = _mm512_fnmadd_pd(t23, t84, t111);
        const __m512d t35 = _mm512_loadu_pd(&tw_re[0]);
        const __m512d t48 = _mm512_loadu_pd(&tw_re[8]);
        const __m512d t113 = _mm512_fnmadd_pd(t112, t48, _mm512_mul_pd(t110, t35));
        const __m512d t114 = _mm512_fmadd_pd(t110, t48, _mm512_mul_pd(t112, t35));
        const __m512d t57 = _mm512_loadu_pd(&tw_re[16]);
        const __m512d t64 = _mm512_loadu_pd(&tw_re[24]);
        const __m512d t119 = _mm512_fnmadd_pd(t118, t64, _mm512_mul_pd(t116, t57));
        const __m512d t120 = _mm512_fmadd_pd(t116, t64, _mm512_mul_pd(t118, t57));
        const __m512d t68 = _mm512_loadu_pd(&tw_re[32]);
        const __m512d t70 = _mm512_loadu_pd(&tw_re[40]);
        const __m512d t123 = _mm512_fnmadd_pd(t122, t70, _mm512_mul_pd(t121, t68));
        const __m512d t124 = _mm512_fmadd_pd(t121, t70, _mm512_mul_pd(t122, t68));
        const __m512d t74 = _mm512_loadu_pd(&tw_re[48]);
        const __m512d t76 = _mm512_loadu_pd(&tw_re[56]);
        const __m512d t127 = _mm512_fnmadd_pd(t126, t76, _mm512_mul_pd(t125, t74));
        const __m512d t128 = _mm512_fmadd_pd(t125, t76, _mm512_mul_pd(t126, t74));
        /* Z store edge (REINT) */
        const __m512d _pr_0 = t8;
        const __m512d _qi_0 = t17;
        _mm512_mask_storeu_pd(&zout[2*(size_t)k], _zm0, _mm512_unpacklo_pd(_pr_0, _qi_0));
        _mm512_mask_storeu_pd(&zout[2*(size_t)k + 8], _zm1, _mm512_unpackhi_pd(_pr_0, _qi_0));
        const __m512d _pr_1 = t113;
        const __m512d _qi_1 = t114;
        _mm512_mask_storeu_pd(&zout[2*((size_t)1*Ls + k)], _zm0, _mm512_unpacklo_pd(_pr_1, _qi_1));
        _mm512_mask_storeu_pd(&zout[2*((size_t)1*Ls + k) + 8], _zm1, _mm512_unpackhi_pd(_pr_1, _qi_1));
        const __m512d _pr_2 = t119;
        const __m512d _qi_2 = t120;
        _mm512_mask_storeu_pd(&zout[2*((size_t)2*Ls + k)], _zm0, _mm512_unpacklo_pd(_pr_2, _qi_2));
        _mm512_mask_storeu_pd(&zout[2*((size_t)2*Ls + k) + 8], _zm1, _mm512_unpackhi_pd(_pr_2, _qi_2));
        const __m512d _pr_3 = t123;
        const __m512d _qi_3 = t124;
        _mm512_mask_storeu_pd(&zout[2*((size_t)3*Ls + k)], _zm0, _mm512_unpacklo_pd(_pr_3, _qi_3));
        _mm512_mask_storeu_pd(&zout[2*((size_t)3*Ls + k) + 8], _zm1, _mm512_unpackhi_pd(_pr_3, _qi_3));
        const __m512d _pr_4 = t127;
        const __m512d _qi_4 = t128;
        _mm512_mask_storeu_pd(&zout[2*((size_t)4*Ls + k)], _zm0, _mm512_unpacklo_pd(_pr_4, _qi_4));
        _mm512_mask_storeu_pd(&zout[2*((size_t)4*Ls + k) + 8], _zm1, _mm512_unpackhi_pd(_pr_4, _qi_4));
    }
}

__attribute__((target("avx512f")))
void radix5_z_mszt_bwd_avx512(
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
