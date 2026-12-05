/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix3_z_tmg_bwd_avx512 - a middle stage of ZTURN-T, of radix 3: combines 3 adjacent runs of
 * the work plane into one, in place.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   The plane holds runs of Ls complex elements side by side. One call runs Gs groups: in each, 3
 *   adjacent runs become one run of 3 x Ls elements, in place. For each of the `count` columns of
 *   a run, leg l, for l = 1..2, is multiplied by its twiddle, and then the backward DFT of the 3
 *   legs is taken. Not normalized.
 *   tw_re is one stream for the stage: for each group of 8 columns, 2 records of 8 cosines and
 *   then 8 sines. The twiddle varies along a run and is the same in every group, so the stream
 *   starts again for each group. The caller passes the table conjugated. tw_im is not used.
 *   A kernel of the interleaved library: the caller's data is interleaved complex, and the work
 *   plane of ZTURN-T is in blocks of 8 real parts and then 8 imaginary parts.
 *   count must be a multiple of 8: the loop takes 8 columns for each iteration.
 *
 * Figures, one iteration of the column loop: 8 columns
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             20: 6 add/sub, 4 mul, 10 fused multiply-add, 0 sign flips
 *   shuffles               0
 *   loads / stores         10 / 6
 *   values alive at once   11 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 3 --zp-tmgb --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static __attribute__((always_inline)) inline void _ztmg3b_body(
    const double * zin, double * zout,
    const double *tw_re, size_t Ls, size_t count)
{
    for (size_t k = 0; k + 8 <= count; k += 8) {
        /* ZBlockSplit load edge */
        const __m512d lane_re_0 = _mm512_loadu_pd(&zin[2*(size_t)k]);
        const __m512d lane_im_0 = _mm512_loadu_pd(&zin[2*(size_t)k + 8]);
        const __m512d lane_re_1 = _mm512_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m512d lane_im_1 = _mm512_loadu_pd(&zin[2*((size_t)1*Ls + k) + 8]);
        const __m512d lane_re_2 = _mm512_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m512d lane_im_2 = _mm512_loadu_pd(&zin[2*((size_t)2*Ls + k) + 8]);
        /* SU-scheduled body (pipeline) */
        const __m512d t16 = _mm512_set1_pd(0.49999999999999978);
        const __m512d t0 = _mm512_set1_pd(0.86602540378443871);
        const __m512d t1 = lane_re_2;
        const __m512d t2 = _mm512_loadu_pd(&tw_re[4*(size_t)k + 24]);
        const __m512d t3 = lane_im_2;
        const __m512d t4 = _mm512_loadu_pd(&tw_re[4*(size_t)k + 16]);
        const __m512d t5 = _mm512_fnmadd_pd(t3, t2, _mm512_mul_pd(t1, t4));
        const __m512d t6 = _mm512_fmadd_pd(t1, t2, _mm512_mul_pd(t3, t4));
        const __m512d t7 = lane_re_1;
        const __m512d t8 = _mm512_loadu_pd(&tw_re[4*(size_t)k + 8]);
        const __m512d t9 = lane_im_1;
        const __m512d t10 = _mm512_loadu_pd(&tw_re[4*(size_t)k + 0]);
        const __m512d t11 = _mm512_fnmadd_pd(t9, t8, _mm512_mul_pd(t7, t10));
        const __m512d t12 = _mm512_fmadd_pd(t7, t8, _mm512_mul_pd(t9, t10));
        const __m512d t17 = _mm512_add_pd(t5, t11);
        const __m512d t25 = _mm512_add_pd(t6, t12);
        const __m512d t13 = _mm512_sub_pd(t12, t6);
        const __m512d t22 = _mm512_sub_pd(t11, t5);
        const __m512d t19 = lane_re_0;
        const __m512d t32 = _mm512_add_pd(t17, t19);
        const __m512d t34 = _mm512_fnmadd_pd(t16, t17, t19);
        const __m512d t40 = _mm512_fmadd_pd(t0, t13, t34);
        const __m512d t42 = _mm512_fnmadd_pd(t0, t13, t34);
        const __m512d t27 = lane_im_0;
        const __m512d t33 = _mm512_add_pd(t25, t27);
        const __m512d t36 = _mm512_fnmadd_pd(t16, t25, t27);
        const __m512d t41 = _mm512_fnmadd_pd(t0, t22, t36);
        const __m512d t43 = _mm512_fmadd_pd(t0, t22, t36);
        /* ZBlockSplit store edge */
        _mm512_storeu_pd(&zout[2*(size_t)k], t32);
        _mm512_storeu_pd(&zout[2*(size_t)k + 8], t33);
        _mm512_storeu_pd(&zout[2*((size_t)1*Ls + k)], t42);
        _mm512_storeu_pd(&zout[2*((size_t)1*Ls + k) + 8], t43);
        _mm512_storeu_pd(&zout[2*((size_t)2*Ls + k)], t40);
        _mm512_storeu_pd(&zout[2*((size_t)2*Ls + k) + 8], t41);
    }
}

__attribute__((target("avx512f")))
void radix3_z_tmg_bwd_avx512(
    const double *            zin,
    const double *            zin_unused,
    double       *            zout,
    double       *            zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin; (void)zin_unused; (void)zout_unused; (void)tw_im;
    (void)OLs; (void)OGs;
    double *bp = zout;
    const double *twg = tw_re;
    for (size_t g = 0; g < Gs; g++) {
        _ztmg3b_body(bp, bp, twg, Ls, count);
        bp += 2 * (size_t)3 * Ls;
        /* ZTURN-T: the cursor RESETS per group (CONTRACT.md 3) */
    }
}
