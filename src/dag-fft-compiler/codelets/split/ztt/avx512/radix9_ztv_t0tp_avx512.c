/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix9_ztv_t0tp_fwd_avx512 - the first stage of ZTURN-T, of radix 9: a 9-point forward DFT
 * without twiddles, into runs of the work plane.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns c: the forward DFT of the 9 legs of the column, which stand Ls =
 *   N / 9 apart in the caller's input. The 9 outputs of a column are stored as one contiguous run
 *   of the work plane, at the position 9*rb[c] in complex elements: rb is a table with one size_t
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
 *   arithmetic             100: 42 add/sub, 6 mul, 52 fused multiply-add, 0 sign flips
 *   shuffles               0
 *   loads / stores         18 / 18
 *   values alive at once   28 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 9 --zp-tv0tp --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static __attribute__((always_inline)) inline void _ztvt0tp9f_body(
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
        const __m512d lane_re_8 = _mm512_loadu_pd(&in_re[ep*((size_t)8*Ls + k)]);
        const __m512d lane_im_8 = _mm512_loadu_pd(&in_im[ep*((size_t)8*Ls + k)]);
        /* zturn-ts lane-batched run store (rb[]) */
        const size_t _rbi = (size_t)72 * rb[k];
        /* SU-scheduled body (pipeline) */
        const __m512d t13 = _mm512_set1_pd(0.64278760968653925);
        const __m512d t17 = _mm512_set1_pd(0.98480775301220802);
        const __m512d t23 = _mm512_set1_pd(0.93969262078590832);
        const __m512d t28 = _mm512_set1_pd(0.49999999999999978);
        const __m512d t33 = _mm512_set1_pd(0.17364817766693041);
        const __m512d t38 = _mm512_set1_pd(0.76604444311897801);
        const __m512d t0 = _mm512_set1_pd(0.34202014332566888);
        const __m512d t5 = _mm512_set1_pd(0.86602540378443871);
        const __m512d t1 = lane_im_5;
        const __m512d t2 = lane_im_4;
        const __m512d t3 = _mm512_sub_pd(t2, t1);
        const __m512d t60 = _mm512_add_pd(t1, t2);
        const __m512d t6 = lane_im_6;
        const __m512d t7 = lane_im_3;
        const __m512d t8 = _mm512_sub_pd(t7, t6);
        const __m512d t62 = _mm512_add_pd(t6, t7);
        const __m512d t10 = lane_im_8;
        const __m512d t11 = lane_im_1;
        const __m512d t12 = _mm512_sub_pd(t11, t10);
        const __m512d t66 = _mm512_add_pd(t10, t11);
        const __m512d t14 = lane_im_7;
        const __m512d t15 = lane_im_2;
        const __m512d t16 = _mm512_sub_pd(t15, t14);
        const __m512d t64 = _mm512_add_pd(t14, t15);
        const __m512d t247 = _mm512_fmadd_pd(t0, t3, _mm512_fmadd_pd(t5, t8, _mm512_fmadd_pd(t16, t17, _mm512_mul_pd(t12, t13))));
        const __m512d t257 = _mm512_fnmadd_pd(t3, t13, _mm512_fnmadd_pd(t5, t8, _mm512_fmadd_pd(t0, t16, _mm512_mul_pd(t12, t17))));
        const __m512d t267 = _mm512_fnmadd_pd(t3, t17, _mm512_fmadd_pd(t5, t8, _mm512_fmsub_pd(t0, t12, _mm512_mul_pd(t13, t16))));
        const __m512d t290 = _mm512_add_pd(t3, _mm512_sub_pd(t12, t16));
        const __m512d t24 = lane_re_5;
        const __m512d t25 = lane_re_4;
        const __m512d t26 = _mm512_add_pd(t24, t25);
        const __m512d t49 = _mm512_sub_pd(t25, t24);
        const __m512d t29 = lane_re_6;
        const __m512d t30 = lane_re_3;
        const __m512d t31 = _mm512_add_pd(t29, t30);
        const __m512d t51 = _mm512_sub_pd(t30, t29);
        const __m512d t34 = lane_re_7;
        const __m512d t35 = lane_re_2;
        const __m512d t54 = _mm512_sub_pd(t35, t34);
        const __m512d t36 = _mm512_add_pd(t34, t35);
        const __m512d t39 = lane_re_8;
        const __m512d t40 = lane_re_1;
        const __m512d t41 = _mm512_add_pd(t39, t40);
        const __m512d t53 = _mm512_sub_pd(t40, t39);
        const __m512d t250 = _mm512_fmadd_pd(t0, t49, _mm512_fmadd_pd(t5, t51, _mm512_fmadd_pd(t17, t54, _mm512_mul_pd(t13, t53))));
        const __m512d t260 = _mm512_fnmadd_pd(t13, t49, _mm512_fnmadd_pd(t5, t51, _mm512_fmadd_pd(t0, t54, _mm512_mul_pd(t17, t53))));
        const __m512d t270 = _mm512_fnmadd_pd(t17, t49, _mm512_fmadd_pd(t5, t51, _mm512_fmsub_pd(t0, t53, _mm512_mul_pd(t13, t54))));
        const __m512d t293 = _mm512_add_pd(t49, _mm512_sub_pd(t53, t54));
        const __m512d t43 = lane_re_0;
        const __m512d t169 = _mm512_add_pd(t26, _mm512_add_pd(t31, _mm512_add_pd(t36, _mm512_add_pd(t41, t43))));
        const __m512d t209 = _mm512_fnmadd_pd(t26, t28, _mm512_add_pd(t31, _mm512_fnmadd_pd(t28, t36, _mm512_fnmadd_pd(t28, t41, t43))));
        const __m512d t298 = _mm512_fnmadd_pd(t5, t290, t209);
        const __m512d t300 = _mm512_fmadd_pd(t5, t290, t209);
        const __m512d t245 = _mm512_fnmadd_pd(t23, t26, _mm512_fnmadd_pd(t28, t31, _mm512_fmadd_pd(t33, t36, _mm512_fmadd_pd(t38, t41, t43))));
        const __m512d t248 = _mm512_sub_pd(t245, t247);
        const __m512d t278 = _mm512_add_pd(t245, t247);
        const __m512d t255 = _mm512_fmadd_pd(t26, t38, _mm512_fnmadd_pd(t28, t31, _mm512_fnmadd_pd(t23, t36, _mm512_fmadd_pd(t33, t41, t43))));
        const __m512d t258 = _mm512_sub_pd(t255, t257);
        const __m512d t276 = _mm512_add_pd(t255, t257);
        const __m512d t265 = _mm512_fmadd_pd(t26, t33, _mm512_fnmadd_pd(t28, t31, _mm512_fmadd_pd(t36, t38, _mm512_fnmadd_pd(t23, t41, t43))));
        const __m512d t268 = _mm512_sub_pd(t265, t267);
        const __m512d t274 = _mm512_add_pd(t265, t267);
        const __m512d t68 = lane_im_0;
        const __m512d t173 = _mm512_add_pd(t60, _mm512_add_pd(t62, _mm512_add_pd(t64, _mm512_add_pd(t66, t68))));
        _mm512_storeu_pd(&out_re[_rbi], t169);
        _mm512_storeu_pd(&out_im[_rbi], t173);
        const __m512d t218 = _mm512_fnmadd_pd(t28, t60, _mm512_add_pd(t62, _mm512_fnmadd_pd(t28, t64, _mm512_fnmadd_pd(t28, t66, t68))));
        const __m512d t299 = _mm512_fmadd_pd(t5, t293, t218);
        _mm512_storeu_pd(&out_re[_rbi + 48], t298);
        _mm512_storeu_pd(&out_im[_rbi + 48], t299);
        const __m512d t301 = _mm512_fnmadd_pd(t5, t293, t218);
        _mm512_storeu_pd(&out_re[_rbi + 24], t300);
        _mm512_storeu_pd(&out_im[_rbi + 24], t301);
        const __m512d t252 = _mm512_fnmadd_pd(t23, t60, _mm512_fnmadd_pd(t28, t62, _mm512_fmadd_pd(t33, t64, _mm512_fmadd_pd(t38, t66, t68))));
        const __m512d t253 = _mm512_add_pd(t250, t252);
        _mm512_storeu_pd(&out_re[_rbi + 64], t248);
        _mm512_storeu_pd(&out_im[_rbi + 64], t253);
        const __m512d t279 = _mm512_sub_pd(t252, t250);
        _mm512_storeu_pd(&out_re[_rbi + 8], t278);
        _mm512_storeu_pd(&out_im[_rbi + 8], t279);
        const __m512d t262 = _mm512_fmadd_pd(t38, t60, _mm512_fnmadd_pd(t28, t62, _mm512_fnmadd_pd(t23, t64, _mm512_fmadd_pd(t33, t66, t68))));
        const __m512d t263 = _mm512_add_pd(t260, t262);
        _mm512_storeu_pd(&out_re[_rbi + 56], t258);
        _mm512_storeu_pd(&out_im[_rbi + 56], t263);
        const __m512d t277 = _mm512_sub_pd(t262, t260);
        _mm512_storeu_pd(&out_re[_rbi + 16], t276);
        _mm512_storeu_pd(&out_im[_rbi + 16], t277);
        const __m512d t272 = _mm512_fmadd_pd(t33, t60, _mm512_fnmadd_pd(t28, t62, _mm512_fmadd_pd(t38, t64, _mm512_fnmadd_pd(t23, t66, t68))));
        const __m512d t273 = _mm512_add_pd(t270, t272);
        _mm512_storeu_pd(&out_re[_rbi + 40], t268);
        _mm512_storeu_pd(&out_im[_rbi + 40], t273);
        const __m512d t275 = _mm512_sub_pd(t272, t270);
        _mm512_storeu_pd(&out_re[_rbi + 32], t274);
        _mm512_storeu_pd(&out_im[_rbi + 32], t275);
    }
    }
}

__attribute__((target("avx512f")))
void radix9_ztv_t0tp_fwd_avx512(
    const double *in_re, const double *in_im, double *out_re, double *out_im,
    const double *tw_re, const size_t *rb, size_t Ls, size_t Gs, size_t OLs, size_t count, size_t ep, size_t nb, size_t gp)
{
    (void)tw_re; (void)Gs; (void)OLs;
    _ztvt0tp9f_body(in_re, in_im, out_re, out_im, rb, Ls, ep, nb, gp, count);
}
