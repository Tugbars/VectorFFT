/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix7_ztv_t0tp_bwd_avx512 - the first stage of ZTURN-T, of radix 7: a 7-point backward DFT
 * without twiddles, into runs of the work plane.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns c: the backward DFT of the 7 legs of the column, which stand Ls =
 *   N / 7 apart in the caller's input. The 7 outputs of a column are stored as one contiguous run
 *   of the work plane, at the position 7*rb[c] in complex elements: rb is a table with one size_t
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
 *   arithmetic             60: 18 add/sub, 0 mul, 42 fused multiply-add, 0 sign flips
 *   shuffles               0
 *   loads / stores         14 / 14
 *   values alive at once   22 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 7 --zp-tv0tpb --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static __attribute__((always_inline)) inline void _ztvt0tp7b_body(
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
        /* zturn-ts lane-batched run store (rb[]) */
        const size_t _rbi = (size_t)56 * rb[k];
        /* SU-scheduled body (pipeline) */
        const __m512d t22 = _mm512_set1_pd(0.35689586789220945);
        const __m512d t3 = _mm512_set1_pd(0.55495813208737121);
        const __m512d t28 = _mm512_set1_pd(0.69202147163009586);
        const __m512d t9 = _mm512_set1_pd(0.80193773580483829);
        const __m512d t34 = _mm512_set1_pd(0.90096886790241915);
        const __m512d t15 = _mm512_set1_pd(0.97492791218182362);
        const __m512d t0 = lane_im_4;
        const __m512d t1 = lane_im_3;
        const __m512d t53 = _mm512_add_pd(t0, t1);
        const __m512d t2 = _mm512_sub_pd(t1, t0);
        const __m512d t5 = lane_im_6;
        const __m512d t6 = lane_im_1;
        const __m512d t50 = _mm512_add_pd(t5, t6);
        const __m512d t7 = _mm512_sub_pd(t6, t5);
        const __m512d t11 = lane_im_5;
        const __m512d t12 = lane_im_2;
        const __m512d t48 = _mm512_add_pd(t11, t12);
        const __m512d t13 = _mm512_sub_pd(t12, t11);
        const __m512d t189 = _mm512_fmadd_pd(t9, _mm512_fmadd_pd(t2, t3, t7), t13);
        const __m512d t201 = _mm512_fnmadd_pd(t9, _mm512_fmadd_pd(t3, t13, t2), t7);
        const __m512d t213 = _mm512_fnmadd_pd(t9, _mm512_fnmadd_pd(t3, t7, t13), t2);
        const __m512d t19 = lane_re_5;
        const __m512d t20 = lane_re_2;
        const __m512d t21 = _mm512_add_pd(t19, t20);
        const __m512d t44 = _mm512_sub_pd(t19, t20);
        const __m512d t24 = lane_re_6;
        const __m512d t25 = lane_re_1;
        const __m512d t26 = _mm512_add_pd(t24, t25);
        const __m512d t41 = _mm512_sub_pd(t24, t25);
        const __m512d t30 = lane_re_4;
        const __m512d t31 = lane_re_3;
        const __m512d t32 = _mm512_add_pd(t30, t31);
        const __m512d t39 = _mm512_sub_pd(t30, t31);
        const __m512d t195 = _mm512_fmadd_pd(t9, _mm512_fmadd_pd(t3, t39, t41), t44);
        const __m512d t207 = _mm512_fnmadd_pd(t9, _mm512_fmadd_pd(t3, t44, t39), t41);
        const __m512d t219 = _mm512_fnmadd_pd(t9, _mm512_fnmadd_pd(t3, t41, t44), t39);
        const __m512d t36 = lane_re_0;
        const __m512d t119 = _mm512_add_pd(t32, _mm512_add_pd(t21, _mm512_add_pd(t26, t36)));
        const __m512d t231 = _mm512_fnmadd_pd(t34, _mm512_fnmadd_pd(t28, _mm512_fnmadd_pd(t21, t22, t26), t32), t36);
        const __m512d t232 = _mm512_fmadd_pd(t15, t189, t231);
        const __m512d t247 = _mm512_fnmadd_pd(t15, t189, t231);
        const __m512d t235 = _mm512_fnmadd_pd(t34, _mm512_fnmadd_pd(t28, _mm512_fnmadd_pd(t22, t26, t32), t21), t36);
        const __m512d t236 = _mm512_fmadd_pd(t15, t201, t235);
        const __m512d t245 = _mm512_fnmadd_pd(t15, t201, t235);
        const __m512d t239 = _mm512_fnmadd_pd(t34, _mm512_fnmadd_pd(t28, _mm512_fnmadd_pd(t22, t32, t21), t26), t36);
        const __m512d t240 = _mm512_fmadd_pd(t15, t213, t239);
        const __m512d t243 = _mm512_fnmadd_pd(t15, t213, t239);
        const __m512d t56 = lane_im_0;
        const __m512d t122 = _mm512_add_pd(t53, _mm512_add_pd(t48, _mm512_add_pd(t50, t56)));
        _mm512_storeu_pd(&out_re[_rbi], t119);
        _mm512_storeu_pd(&out_im[_rbi], t122);
        const __m512d t233 = _mm512_fnmadd_pd(t34, _mm512_fnmadd_pd(t28, _mm512_fnmadd_pd(t22, t48, t50), t53), t56);
        const __m512d t234 = _mm512_fmadd_pd(t15, t195, t233);
        _mm512_storeu_pd(&out_re[_rbi + 48], t232);
        _mm512_storeu_pd(&out_im[_rbi + 48], t234);
        const __m512d t248 = _mm512_fnmadd_pd(t15, t195, t233);
        _mm512_storeu_pd(&out_re[_rbi + 8], t247);
        _mm512_storeu_pd(&out_im[_rbi + 8], t248);
        const __m512d t237 = _mm512_fnmadd_pd(t34, _mm512_fnmadd_pd(t28, _mm512_fnmadd_pd(t22, t50, t53), t48), t56);
        const __m512d t238 = _mm512_fmadd_pd(t15, t207, t237);
        _mm512_storeu_pd(&out_re[_rbi + 40], t236);
        _mm512_storeu_pd(&out_im[_rbi + 40], t238);
        const __m512d t246 = _mm512_fnmadd_pd(t15, t207, t237);
        _mm512_storeu_pd(&out_re[_rbi + 16], t245);
        _mm512_storeu_pd(&out_im[_rbi + 16], t246);
        const __m512d t241 = _mm512_fnmadd_pd(t34, _mm512_fnmadd_pd(t28, _mm512_fnmadd_pd(t22, t53, t48), t50), t56);
        const __m512d t242 = _mm512_fmadd_pd(t15, t219, t241);
        _mm512_storeu_pd(&out_re[_rbi + 32], t240);
        _mm512_storeu_pd(&out_im[_rbi + 32], t242);
        const __m512d t244 = _mm512_fnmadd_pd(t15, t219, t241);
        _mm512_storeu_pd(&out_re[_rbi + 24], t243);
        _mm512_storeu_pd(&out_im[_rbi + 24], t244);
    }
    }
}

__attribute__((target("avx512f")))
void radix7_ztv_t0tp_bwd_avx512(
    const double *in_re, const double *in_im, double *out_re, double *out_im,
    const double *tw_re, const size_t *rb, size_t Ls, size_t Gs, size_t OLs, size_t count, size_t ep, size_t nb, size_t gp)
{
    (void)tw_re; (void)Gs; (void)OLs;
    _ztvt0tp7b_body(in_re, in_im, out_re, out_im, rb, Ls, ep, nb, gp, count);
}
