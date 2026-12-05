/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix3_z_mszt_bwd_avx512 - a backward stage of the flat chain, of radix 3, in place, with the
 * real and the imaginary parts apart in the registers.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   The data is interleaved in memory on both sides: the kernel takes the real and the imaginary
 *   parts apart as it loads, works on them without a shuffle, and joins them as it stores. One
 *   call runs Gs blocks. For each of the `count` columns k of a block, the backward DFT of the 3
 *   legs zin[2*(l*Ls + k)] is taken, and then output p, for p = 1..2, is multiplied by its
 *   twiddle: the transposed stage, for the backward transform of scrambled order. Output p goes
 *   to the place of leg p. Not normalized.
 *   tw_re holds, for each block, 2 records of 16 values: one cosine and then one sine, each
 *   broadcast to all the lanes. The kernel moves on by one set for each block. The caller passes
 *   the table conjugated. tw_im is not used.
 *   A kernel of the interleaved library: the caller's data is interleaved complex, and the work
 *   plane of ZTURN-T is in blocks of 8 real parts and then 8 imaginary parts.
 *   Any count of at least 1: 8 columns for each iteration of the main loop, then one masked pass
 *   for the 1 to 7 columns that are left.
 *
 * Figures, one iteration of the column loop: 8 columns
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             20: 6 add/sub, 4 mul, 10 fused multiply-add, 0 sign flips
 *   shuffles               12
 *   loads / stores         10 / 6
 *   values alive at once   9 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 3 --zp-mszt --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static __attribute__((always_inline)) inline void _zsg3b_body(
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
        /* SU-scheduled body (pipeline) */
        const __m512d t14 = _mm512_set1_pd(0.49999999999999978);
        const __m512d t10 = _mm512_set1_pd(0.86602540378443871);
        const __m512d t0 = lane_re_2;
        const __m512d t1 = lane_re_1;
        const __m512d t2 = _mm512_add_pd(t0, t1);
        const __m512d t19 = _mm512_sub_pd(t1, t0);
        const __m512d t3 = lane_re_0;
        const __m512d t4 = _mm512_add_pd(t2, t3);
        const __m512d t34 = _mm512_fnmadd_pd(t2, t14, t3);
        const __m512d t5 = lane_im_2;
        const __m512d t6 = lane_im_1;
        const __m512d t7 = _mm512_add_pd(t5, t6);
        const __m512d t11 = _mm512_sub_pd(t6, t5);
        const __m512d t44 = _mm512_fnmadd_pd(t10, t11, t34);
        const __m512d t48 = _mm512_fmadd_pd(t10, t11, t34);
        const __m512d t8 = lane_im_0;
        const __m512d t9 = _mm512_add_pd(t7, t8);
        const __m512d t36 = _mm512_fnmadd_pd(t7, t14, t8);
        const __m512d t45 = _mm512_fmadd_pd(t10, t19, t36);
        const __m512d t49 = _mm512_fnmadd_pd(t10, t19, t36);
        const __m512d t18 = _mm512_loadu_pd(&tw_re[0]);
        const __m512d t25 = _mm512_loadu_pd(&tw_re[8]);
        const __m512d t46 = _mm512_fnmadd_pd(t45, t25, _mm512_mul_pd(t44, t18));
        const __m512d t47 = _mm512_fmadd_pd(t44, t25, _mm512_mul_pd(t45, t18));
        const __m512d t29 = _mm512_loadu_pd(&tw_re[16]);
        const __m512d t31 = _mm512_loadu_pd(&tw_re[24]);
        const __m512d t50 = _mm512_fnmadd_pd(t49, t31, _mm512_mul_pd(t48, t29));
        const __m512d t51 = _mm512_fmadd_pd(t48, t31, _mm512_mul_pd(t49, t29));
        /* Z store edge (REINT) */
        const __m512d _pr_0 = t4;
        const __m512d _qi_0 = t9;
        _mm512_storeu_pd(&zout[2*(size_t)k], _mm512_unpacklo_pd(_pr_0, _qi_0));
        _mm512_storeu_pd(&zout[2*(size_t)k + 8], _mm512_unpackhi_pd(_pr_0, _qi_0));
        const __m512d _pr_1 = t46;
        const __m512d _qi_1 = t47;
        _mm512_storeu_pd(&zout[2*((size_t)1*Ls + k)], _mm512_unpacklo_pd(_pr_1, _qi_1));
        _mm512_storeu_pd(&zout[2*((size_t)1*Ls + k) + 8], _mm512_unpackhi_pd(_pr_1, _qi_1));
        const __m512d _pr_2 = t50;
        const __m512d _qi_2 = t51;
        _mm512_storeu_pd(&zout[2*((size_t)2*Ls + k)], _mm512_unpacklo_pd(_pr_2, _qi_2));
        _mm512_storeu_pd(&zout[2*((size_t)2*Ls + k) + 8], _mm512_unpackhi_pd(_pr_2, _qi_2));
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
        /* SU-scheduled body (pipeline) */
        const __m512d t14 = _mm512_set1_pd(0.49999999999999978);
        const __m512d t10 = _mm512_set1_pd(0.86602540378443871);
        const __m512d t0 = lane_re_2;
        const __m512d t1 = lane_re_1;
        const __m512d t2 = _mm512_add_pd(t0, t1);
        const __m512d t19 = _mm512_sub_pd(t1, t0);
        const __m512d t3 = lane_re_0;
        const __m512d t4 = _mm512_add_pd(t2, t3);
        const __m512d t34 = _mm512_fnmadd_pd(t2, t14, t3);
        const __m512d t5 = lane_im_2;
        const __m512d t6 = lane_im_1;
        const __m512d t7 = _mm512_add_pd(t5, t6);
        const __m512d t11 = _mm512_sub_pd(t6, t5);
        const __m512d t44 = _mm512_fnmadd_pd(t10, t11, t34);
        const __m512d t48 = _mm512_fmadd_pd(t10, t11, t34);
        const __m512d t8 = lane_im_0;
        const __m512d t9 = _mm512_add_pd(t7, t8);
        const __m512d t36 = _mm512_fnmadd_pd(t7, t14, t8);
        const __m512d t45 = _mm512_fmadd_pd(t10, t19, t36);
        const __m512d t49 = _mm512_fnmadd_pd(t10, t19, t36);
        const __m512d t18 = _mm512_loadu_pd(&tw_re[0]);
        const __m512d t25 = _mm512_loadu_pd(&tw_re[8]);
        const __m512d t46 = _mm512_fnmadd_pd(t45, t25, _mm512_mul_pd(t44, t18));
        const __m512d t47 = _mm512_fmadd_pd(t44, t25, _mm512_mul_pd(t45, t18));
        const __m512d t29 = _mm512_loadu_pd(&tw_re[16]);
        const __m512d t31 = _mm512_loadu_pd(&tw_re[24]);
        const __m512d t50 = _mm512_fnmadd_pd(t49, t31, _mm512_mul_pd(t48, t29));
        const __m512d t51 = _mm512_fmadd_pd(t48, t31, _mm512_mul_pd(t49, t29));
        /* Z store edge (REINT) */
        const __m512d _pr_0 = t4;
        const __m512d _qi_0 = t9;
        _mm512_mask_storeu_pd(&zout[2*(size_t)k], _zm0, _mm512_unpacklo_pd(_pr_0, _qi_0));
        _mm512_mask_storeu_pd(&zout[2*(size_t)k + 8], _zm1, _mm512_unpackhi_pd(_pr_0, _qi_0));
        const __m512d _pr_1 = t46;
        const __m512d _qi_1 = t47;
        _mm512_mask_storeu_pd(&zout[2*((size_t)1*Ls + k)], _zm0, _mm512_unpacklo_pd(_pr_1, _qi_1));
        _mm512_mask_storeu_pd(&zout[2*((size_t)1*Ls + k) + 8], _zm1, _mm512_unpackhi_pd(_pr_1, _qi_1));
        const __m512d _pr_2 = t50;
        const __m512d _qi_2 = t51;
        _mm512_mask_storeu_pd(&zout[2*((size_t)2*Ls + k)], _zm0, _mm512_unpacklo_pd(_pr_2, _qi_2));
        _mm512_mask_storeu_pd(&zout[2*((size_t)2*Ls + k) + 8], _zm1, _mm512_unpackhi_pd(_pr_2, _qi_2));
    }
}

__attribute__((target("avx512f")))
void radix3_z_mszt_bwd_avx512(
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
        twg += 32;
    }
}
