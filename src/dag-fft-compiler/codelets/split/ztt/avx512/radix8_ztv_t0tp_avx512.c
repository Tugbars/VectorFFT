/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix8_ztv_t0tp_fwd_avx512 - the first stage of ZTURN-T, of radix 8: an 8-point forward DFT
 * without twiddles, into runs of the work plane.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns c: the forward DFT of the 8 legs of the column, which stand Ls =
 *   N / 8 apart in the caller's input. The 8 outputs of a column are stored as one contiguous run
 *   of the work plane, at the position 8*rb[c] in complex elements: rb is a table with one size_t
 *   for each column. From here on every stage finds the data of a partial transform side by side,
 *   and no pass reorders. No twiddles: tw_re is not used.
 *   A kernel of the split library, for a batch of 8 transforms side by side: one vector holds one
 *   element of all the transforms, so nothing is turned and the twiddles are broadcast. An
 *   element of the caller's arrays is a number of values that the caller passes; in the work
 *   plane it is 8.
 *   count must be a multiple of 8: the loop takes 8 columns for each iteration.
 *
 * Figures, one iteration of the column loop: 8 columns
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             52: 44 add/sub, 0 mul, 8 fused multiply-add, 0 sign flips
 *   shuffles               0
 *   loads / stores         16 / 16
 *   values alive at once   20 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 8 --zp-tv0tp --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static __attribute__((always_inline)) inline void _ztvt0tp8f_body(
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
        const __m512d lane_re_5 = _mm512_loadu_pd(&in_re[ep*((size_t)5*Ls + k)]);
        const __m512d lane_im_5 = _mm512_loadu_pd(&in_im[ep*((size_t)5*Ls + k)]);
        const __m512d lane_re_6 = _mm512_loadu_pd(&in_re[ep*((size_t)6*Ls + k)]);
        const __m512d lane_im_6 = _mm512_loadu_pd(&in_im[ep*((size_t)6*Ls + k)]);
        const __m512d lane_re_7 = _mm512_loadu_pd(&in_re[ep*((size_t)7*Ls + k)]);
        const __m512d lane_im_7 = _mm512_loadu_pd(&in_im[ep*((size_t)7*Ls + k)]);
        /* zturn-ts lane-batched run store (rb[]) */
        const size_t _rbi = (size_t)64 * rb[k];
        /* SU-scheduled body (pipeline) */
        const __m512d t24 = _mm512_set1_pd(0.70710678118654757);
        const __m512d t0 = lane_re_7;
        const __m512d t2 = lane_im_7;
        const __m512d t5 = lane_re_3;
        const __m512d t10 = _mm512_sub_pd(t5, t0);
        const __m512d t54 = _mm512_add_pd(t0, t5);
        const __m512d t6 = lane_im_3;
        const __m512d t8 = _mm512_sub_pd(t6, t2);
        const __m512d t53 = _mm512_add_pd(t2, t6);
        const __m512d t13 = lane_re_5;
        const __m512d t14 = lane_im_5;
        const __m512d t16 = lane_re_1;
        const __m512d t20 = _mm512_sub_pd(t16, t13);
        const __m512d t57 = _mm512_add_pd(t13, t16);
        const __m512d t22 = _mm512_sub_pd(t20, t8);
        const __m512d t75 = _mm512_add_pd(t8, t20);
        const __m512d t60 = _mm512_sub_pd(t57, t54);
        const __m512d t88 = _mm512_add_pd(t54, t57);
        const __m512d t17 = lane_im_1;
        const __m512d t18 = _mm512_sub_pd(t17, t14);
        const __m512d t56 = _mm512_add_pd(t14, t17);
        const __m512d t21 = _mm512_add_pd(t10, t18);
        const __m512d t73 = _mm512_sub_pd(t18, t10);
        const __m512d t58 = _mm512_sub_pd(t56, t53);
        const __m512d t87 = _mm512_add_pd(t53, t56);
        const __m512d t23 = _mm512_sub_pd(t22, t21);
        const __m512d t28 = _mm512_add_pd(t21, t22);
        const __m512d t76 = _mm512_add_pd(t73, t75);
        const __m512d t79 = _mm512_sub_pd(t73, t75);
        const __m512d t31 = lane_re_6;
        const __m512d t32 = lane_im_6;
        const __m512d t34 = lane_re_2;
        const __m512d t38 = _mm512_sub_pd(t34, t31);
        const __m512d t64 = _mm512_add_pd(t31, t34);
        const __m512d t35 = lane_im_2;
        const __m512d t36 = _mm512_sub_pd(t35, t32);
        const __m512d t63 = _mm512_add_pd(t32, t35);
        const __m512d t41 = lane_re_4;
        const __m512d t42 = lane_im_4;
        const __m512d t44 = lane_re_0;
        const __m512d t48 = _mm512_sub_pd(t44, t41);
        const __m512d t67 = _mm512_add_pd(t41, t44);
        const __m512d t50 = _mm512_sub_pd(t48, t36);
        const __m512d t103 = _mm512_fmadd_pd(t23, t24, t50);
        const __m512d t107 = _mm512_fnmadd_pd(t23, t24, t50);
        const __m512d t70 = _mm512_sub_pd(t67, t64);
        const __m512d t71 = _mm512_sub_pd(t70, t58);
        const __m512d t97 = _mm512_add_pd(t58, t70);
        const __m512d t83 = _mm512_add_pd(t36, t48);
        const __m512d t105 = _mm512_fnmadd_pd(t24, t76, t83);
        const __m512d t109 = _mm512_fmadd_pd(t24, t76, t83);
        const __m512d t91 = _mm512_add_pd(t64, t67);
        const __m512d t92 = _mm512_sub_pd(t91, t88);
        const __m512d t101 = _mm512_add_pd(t88, t91);
        const __m512d t45 = lane_im_0;
        const __m512d t46 = _mm512_sub_pd(t45, t42);
        const __m512d t66 = _mm512_add_pd(t42, t45);
        const __m512d t49 = _mm512_add_pd(t38, t46);
        const __m512d t104 = _mm512_fmadd_pd(t24, t28, t49);
        _mm512_storeu_pd(&out_re[_rbi + 56], t103);
        _mm512_storeu_pd(&out_im[_rbi + 56], t104);
        const __m512d t108 = _mm512_fnmadd_pd(t24, t28, t49);
        _mm512_storeu_pd(&out_re[_rbi + 24], t107);
        _mm512_storeu_pd(&out_im[_rbi + 24], t108);
        const __m512d t68 = _mm512_sub_pd(t66, t63);
        const __m512d t72 = _mm512_add_pd(t60, t68);
        _mm512_storeu_pd(&out_re[_rbi + 48], t71);
        _mm512_storeu_pd(&out_im[_rbi + 48], t72);
        const __m512d t98 = _mm512_sub_pd(t68, t60);
        _mm512_storeu_pd(&out_re[_rbi + 16], t97);
        _mm512_storeu_pd(&out_im[_rbi + 16], t98);
        const __m512d t82 = _mm512_sub_pd(t46, t38);
        const __m512d t106 = _mm512_fnmadd_pd(t24, t79, t82);
        _mm512_storeu_pd(&out_re[_rbi + 40], t105);
        _mm512_storeu_pd(&out_im[_rbi + 40], t106);
        const __m512d t110 = _mm512_fmadd_pd(t24, t79, t82);
        _mm512_storeu_pd(&out_re[_rbi + 8], t109);
        _mm512_storeu_pd(&out_im[_rbi + 8], t110);
        const __m512d t90 = _mm512_add_pd(t63, t66);
        const __m512d t94 = _mm512_sub_pd(t90, t87);
        _mm512_storeu_pd(&out_re[_rbi + 32], t92);
        _mm512_storeu_pd(&out_im[_rbi + 32], t94);
        const __m512d t102 = _mm512_add_pd(t87, t90);
        _mm512_storeu_pd(&out_re[_rbi], t101);
        _mm512_storeu_pd(&out_im[_rbi], t102);
    }
    }
}

__attribute__((target("avx512f")))
void radix8_ztv_t0tp_fwd_avx512(
    const double *in_re, const double *in_im, double *out_re, double *out_im,
    const double *tw_re, const size_t *rb, size_t Ls, size_t Gs, size_t OLs, size_t count, size_t ep, size_t nb, size_t gp)
{
    (void)tw_re; (void)Gs; (void)OLs;
    _ztvt0tp8f_body(in_re, in_im, out_re, out_im, rb, Ls, ep, nb, gp, count);
}
