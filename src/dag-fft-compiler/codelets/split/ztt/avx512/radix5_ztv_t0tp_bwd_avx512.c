/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix5_ztv_t0tp_bwd_avx512 - the first stage of ZTURN-T, of radix 5: a 5-point backward DFT
 * without twiddles, into runs of the work plane.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns c: the backward DFT of the 5 legs of the column, which stand Ls =
 *   N / 5 apart in the caller's input. The 5 outputs of a column are stored as one contiguous run
 *   of the work plane, at the position 5*rb[c] in complex elements: rb is a table with one size_t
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
 *   arithmetic             32: 14 add/sub, 0 mul, 18 fused multiply-add, 0 sign flips
 *   shuffles               0
 *   loads / stores         10 / 10
 *   values alive at once   16 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 5 --zp-tv0tpb --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static __attribute__((always_inline)) inline void _ztvt0tp5b_body(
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
        const __m512d lane_re_3 = _mm512_loadu_pd(&in_re[ep*((size_t)3*Ls + k)]);
        const __m512d lane_im_3 = _mm512_loadu_pd(&in_im[ep*((size_t)3*Ls + k)]);
        const __m512d lane_re_4 = _mm512_loadu_pd(&in_re[ep*((size_t)4*Ls + k)]);
        const __m512d lane_im_4 = _mm512_loadu_pd(&in_im[ep*((size_t)4*Ls + k)]);
        /* zturn-ts lane-batched run store (rb[]) */
        const size_t _rbi = (size_t)40 * rb[k];
        /* SU-scheduled body (pipeline) */
        const __m512d t23 = _mm512_set1_pd(0.25);
        const __m512d t3 = _mm512_set1_pd(0.6180339887498949);
        const __m512d t20 = _mm512_set1_pd(0.55901699437494745);
        const __m512d t9 = _mm512_set1_pd(0.95105651629515353);
        const __m512d t0 = lane_im_3;
        const __m512d t1 = lane_im_2;
        const __m512d t35 = _mm512_add_pd(t0, t1);
        const __m512d t2 = _mm512_sub_pd(t1, t0);
        const __m512d t5 = lane_im_4;
        const __m512d t6 = lane_im_1;
        const __m512d t36 = _mm512_add_pd(t5, t6);
        const __m512d t39 = _mm512_add_pd(t35, t36);
        const __m512d t7 = _mm512_sub_pd(t6, t5);
        const __m512d t37 = _mm512_sub_pd(t36, t35);
        const __m512d t63 = _mm512_fmadd_pd(t2, t3, t7);
        const __m512d t74 = _mm512_fnmadd_pd(t3, t7, t2);
        const __m512d t13 = lane_re_3;
        const __m512d t14 = lane_re_2;
        const __m512d t15 = _mm512_add_pd(t13, t14);
        const __m512d t29 = _mm512_sub_pd(t14, t13);
        const __m512d t16 = lane_re_4;
        const __m512d t17 = lane_re_1;
        const __m512d t18 = _mm512_add_pd(t16, t17);
        const __m512d t22 = _mm512_add_pd(t15, t18);
        const __m512d t31 = _mm512_sub_pd(t17, t16);
        const __m512d t19 = _mm512_sub_pd(t18, t15);
        const __m512d t70 = _mm512_fmadd_pd(t3, t29, t31);
        const __m512d t77 = _mm512_fnmadd_pd(t3, t31, t29);
        const __m512d t25 = lane_re_0;
        const __m512d t61 = _mm512_add_pd(t22, t25);
        const __m512d t65 = _mm512_fnmadd_pd(t22, t23, t25);
        const __m512d t85 = _mm512_fmadd_pd(t19, t20, t65);
        const __m512d t86 = _mm512_fmadd_pd(t9, t63, t85);
        const __m512d t95 = _mm512_fnmadd_pd(t9, t63, t85);
        const __m512d t89 = _mm512_fnmadd_pd(t19, t20, t65);
        const __m512d t90 = _mm512_fnmadd_pd(t9, t74, t89);
        const __m512d t93 = _mm512_fmadd_pd(t9, t74, t89);
        const __m512d t41 = lane_im_0;
        const __m512d t62 = _mm512_add_pd(t39, t41);
        _mm512_storeu_pd(&out_re[_rbi], t61);
        _mm512_storeu_pd(&out_im[_rbi], t62);
        const __m512d t68 = _mm512_fnmadd_pd(t23, t39, t41);
        const __m512d t87 = _mm512_fmadd_pd(t20, t37, t68);
        const __m512d t88 = _mm512_fnmadd_pd(t9, t70, t87);
        _mm512_storeu_pd(&out_re[_rbi + 32], t86);
        _mm512_storeu_pd(&out_im[_rbi + 32], t88);
        const __m512d t96 = _mm512_fmadd_pd(t9, t70, t87);
        _mm512_storeu_pd(&out_re[_rbi + 8], t95);
        _mm512_storeu_pd(&out_im[_rbi + 8], t96);
        const __m512d t91 = _mm512_fnmadd_pd(t20, t37, t68);
        const __m512d t92 = _mm512_fmadd_pd(t9, t77, t91);
        _mm512_storeu_pd(&out_re[_rbi + 24], t90);
        _mm512_storeu_pd(&out_im[_rbi + 24], t92);
        const __m512d t94 = _mm512_fnmadd_pd(t9, t77, t91);
        _mm512_storeu_pd(&out_re[_rbi + 16], t93);
        _mm512_storeu_pd(&out_im[_rbi + 16], t94);
    }
    }
}

__attribute__((target("avx512f")))
void radix5_ztv_t0tp_bwd_avx512(
    const double *in_re, const double *in_im, double *out_re, double *out_im,
    const double *tw_re, const size_t *rb, size_t Ls, size_t Gs, size_t OLs, size_t count, size_t ep, size_t nb, size_t gp)
{
    (void)tw_re; (void)Gs; (void)OLs;
    _ztvt0tp5b_body(in_re, in_im, out_re, out_im, rb, Ls, ep, nb, gp, count);
}
