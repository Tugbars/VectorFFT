/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix3_ztv_t0tp_bwd_avx512 - the first stage of ZTURN-T, of radix 3: a 3-point backward DFT
 * without twiddles, into runs of the work plane.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns c: the backward DFT of the 3 legs of the column, which stand Ls =
 *   N / 3 apart in the caller's input. The 3 outputs of a column are stored as one contiguous run
 *   of the work plane, at the position 3*rb[c] in complex elements: rb is a table with one size_t
 *   for each column. From here on every stage finds the data of a partial transform side by side,
 *   and no pass reorders. No twiddles: tw_re is not used. Not normalized.
 *   A kernel of the split library, for a batch of 8 transforms side by side: one vector holds one
 *   element of all the transforms, so nothing is turned and the twiddles are broadcast. An
 *   element of the caller's arrays is a number of values that the caller passes; in the work
 *   plane it is 8.
 *   count must be a multiple of 8: the loop takes 8 columns for each iteration.
 *
 * Figures, one iteration of the column loop: 8 columns
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             12: 6 add/sub, 0 mul, 6 fused multiply-add, 0 sign flips
 *   shuffles               0
 *   loads / stores         6 / 6
 *   values alive at once   9 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 3 --zp-tv0tpb --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static __attribute__((always_inline)) inline void _ztvt0tp3b_body(
    const double *in_re, const double *in_im, double *out_re, double *out_im,
    const size_t *rb, size_t Ls, size_t ep, size_t nb, size_t gp, size_t count)
{
    const double *const in_re0 = in_re, *const in_im0 = in_im;
    double *const out_re0 = out_re, *const out_im0 = out_im;
    for (size_t k = 0; k + 1 <= count; k += 1) {
    for (size_t g = 0; g < nb; g++) {
        const double *in_re = in_re0 + g * 8, *in_im = in_im0 + g * 8;
        double *out_re = out_re0 + g * gp, *out_im = out_im0 + g * gp;
        /* zturn-ts lane-major load edge (element pitch ep) */
        const __m512d lane_re_0 = _mm512_loadu_pd(&in_re[ep*(size_t)k]);
        const __m512d lane_im_0 = _mm512_loadu_pd(&in_im[ep*(size_t)k]);
        const __m512d lane_re_1 = _mm512_loadu_pd(&in_re[ep*((size_t)1*Ls + k)]);
        const __m512d lane_im_1 = _mm512_loadu_pd(&in_im[ep*((size_t)1*Ls + k)]);
        const __m512d lane_re_2 = _mm512_loadu_pd(&in_re[ep*((size_t)2*Ls + k)]);
        const __m512d lane_im_2 = _mm512_loadu_pd(&in_im[ep*((size_t)2*Ls + k)]);
        /* zturn-ts lane-batched run store (rb[]) */
        const size_t _rbi = (size_t)24 * rb[k];
        /* SU-scheduled body (pipeline) */
        const __m512d t6 = _mm512_set1_pd(0.49999999999999978);
        const __m512d t0 = _mm512_set1_pd(0.86602540378443871);
        const __m512d t1 = lane_im_2;
        const __m512d t2 = lane_im_1;
        const __m512d t17 = _mm512_add_pd(t1, t2);
        const __m512d t3 = _mm512_sub_pd(t2, t1);
        const __m512d t7 = lane_re_2;
        const __m512d t8 = lane_re_1;
        const __m512d t9 = _mm512_add_pd(t7, t8);
        const __m512d t14 = _mm512_sub_pd(t8, t7);
        const __m512d t11 = lane_re_0;
        const __m512d t24 = _mm512_add_pd(t9, t11);
        const __m512d t26 = _mm512_fnmadd_pd(t6, t9, t11);
        const __m512d t32 = _mm512_fmadd_pd(t0, t3, t26);
        const __m512d t34 = _mm512_fnmadd_pd(t0, t3, t26);
        const __m512d t19 = lane_im_0;
        const __m512d t25 = _mm512_add_pd(t17, t19);
        _mm512_storeu_pd(&out_re[_rbi], t24);
        _mm512_storeu_pd(&out_im[_rbi], t25);
        const __m512d t28 = _mm512_fnmadd_pd(t6, t17, t19);
        const __m512d t33 = _mm512_fnmadd_pd(t0, t14, t28);
        _mm512_storeu_pd(&out_re[_rbi + 16], t32);
        _mm512_storeu_pd(&out_im[_rbi + 16], t33);
        const __m512d t35 = _mm512_fmadd_pd(t0, t14, t28);
        _mm512_storeu_pd(&out_re[_rbi + 8], t34);
        _mm512_storeu_pd(&out_im[_rbi + 8], t35);
    }
    }
}

__attribute__((target("avx512f")))
void radix3_ztv_t0tp_bwd_avx512(
    const double *in_re, const double *in_im, double *out_re, double *out_im,
    const double *tw_re, const size_t *rb, size_t Ls, size_t Gs, size_t OLs, size_t count, size_t ep, size_t nb, size_t gp)
{
    (void)tw_re; (void)Gs; (void)OLs;
    _ztvt0tp3b_body(in_re, in_im, out_re, out_im, rb, Ls, ep, nb, gp, count);
}
