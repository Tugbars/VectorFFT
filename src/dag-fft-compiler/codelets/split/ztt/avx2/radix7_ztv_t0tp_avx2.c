/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix7_ztv_t0tp_fwd_avx2 - the first stage of ZTURN-T, of radix 7: a 7-point forward DFT
 * without twiddles, into runs of the work plane.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns c: the forward DFT of the 7 legs of the column, which stand Ls =
 *   N / 7 apart in the caller's input. The 7 outputs of a column are stored as one contiguous run
 *   of the work plane, at the position 7*rb[c] in complex elements: rb is a table with one size_t
 *   for each column. From here on every stage finds the data of a partial transform side by side,
 *   and no pass reorders. No twiddles: tw_re is not used.
 *   A kernel of the split library, for a batch of 4 transforms side by side: one vector holds one
 *   element of all the transforms, so nothing is turned and the twiddles are broadcast. An
 *   element of the caller's arrays is a number of values that the caller passes; in the work
 *   plane it is 4.
 *   count must be a multiple of 4: the loop takes 4 columns for each iteration.
 *
 * Figures, one iteration of the column loop: 4 columns
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             60: 18 add/sub, 0 mul, 42 fused multiply-add, 0 sign flips
 *   shuffles               0
 *   loads / stores         14 / 14
 *   values alive at once   22 at most, in the order written
 *   stack, GCC 16.2 -O3    7 stores, 8 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 7 --zp-tv0tp --isa avx2 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static __attribute__((always_inline)) inline void _ztvt0tp7f_body(
    const double *in_re, const double *in_im, double *out_re, double *out_im,
    const size_t *rb, size_t Ls, size_t ep, size_t nb, size_t gp, size_t count)
{
    const double *const in_re0 = in_re, *const in_im0 = in_im;
    double *const out_re0 = out_re, *const out_im0 = out_im;
    for (size_t k = 0; k + 1 <= count; k += 1) {
    for (size_t g = 0; g < nb; g++) {
        const double *in_re = in_re0 + g * 4, *in_im = in_im0 + g * 4;
        double *out_re = out_re0 + g * gp, *out_im = out_im0 + g * gp;
        /* zturn-ts lane-major load edge (element pitch ep) */
        const __m256d lane_re_0 = _mm256_loadu_pd(&in_re[ep*(size_t)k]);
        const __m256d lane_im_0 = _mm256_loadu_pd(&in_im[ep*(size_t)k]);
        const __m256d lane_re_1 = _mm256_loadu_pd(&in_re[ep*((size_t)1*Ls + k)]);
        const __m256d lane_im_1 = _mm256_loadu_pd(&in_im[ep*((size_t)1*Ls + k)]);
        const __m256d lane_re_2 = _mm256_loadu_pd(&in_re[ep*((size_t)2*Ls + k)]);
        const __m256d lane_im_2 = _mm256_loadu_pd(&in_im[ep*((size_t)2*Ls + k)]);
        const __m256d lane_re_3 = _mm256_loadu_pd(&in_re[ep*((size_t)3*Ls + k)]);
        const __m256d lane_im_3 = _mm256_loadu_pd(&in_im[ep*((size_t)3*Ls + k)]);
        const __m256d lane_re_4 = _mm256_loadu_pd(&in_re[ep*((size_t)4*Ls + k)]);
        const __m256d lane_im_4 = _mm256_loadu_pd(&in_im[ep*((size_t)4*Ls + k)]);
        const __m256d lane_re_5 = _mm256_loadu_pd(&in_re[ep*((size_t)5*Ls + k)]);
        const __m256d lane_im_5 = _mm256_loadu_pd(&in_im[ep*((size_t)5*Ls + k)]);
        const __m256d lane_re_6 = _mm256_loadu_pd(&in_re[ep*((size_t)6*Ls + k)]);
        const __m256d lane_im_6 = _mm256_loadu_pd(&in_im[ep*((size_t)6*Ls + k)]);
        /* zturn-ts lane-batched run store (rb[]) */
        const size_t _rbi = (size_t)28 * rb[k];
        /* SU-scheduled body (pipeline) */
        const __m256d t20 = _mm256_set1_pd(0.35689586789220945);
        const __m256d t3 = _mm256_set1_pd(0.55495813208737121);
        const __m256d t26 = _mm256_set1_pd(0.69202147163009586);
        const __m256d t9 = _mm256_set1_pd(0.80193773580483829);
        const __m256d t32 = _mm256_set1_pd(0.90096886790241915);
        const __m256d t15 = _mm256_set1_pd(0.97492791218182362);
        const __m256d t0 = lane_im_4;
        const __m256d t1 = lane_im_3;
        const __m256d t50 = _mm256_add_pd(t0, t1);
        const __m256d t2 = _mm256_sub_pd(t1, t0);
        const __m256d t5 = lane_im_6;
        const __m256d t6 = lane_im_1;
        const __m256d t47 = _mm256_add_pd(t5, t6);
        const __m256d t7 = _mm256_sub_pd(t6, t5);
        const __m256d t11 = lane_im_5;
        const __m256d t12 = lane_im_2;
        const __m256d t45 = _mm256_add_pd(t11, t12);
        const __m256d t13 = _mm256_sub_pd(t12, t11);
        const __m256d t185 = _mm256_fmadd_pd(t9, _mm256_fmadd_pd(t2, t3, t7), t13);
        const __m256d t197 = _mm256_fnmadd_pd(t9, _mm256_fmadd_pd(t3, t13, t2), t7);
        const __m256d t209 = _mm256_fnmadd_pd(t9, _mm256_fnmadd_pd(t3, t7, t13), t2);
        const __m256d t17 = lane_re_5;
        const __m256d t18 = lane_re_2;
        const __m256d t19 = _mm256_add_pd(t17, t18);
        const __m256d t42 = _mm256_sub_pd(t17, t18);
        const __m256d t22 = lane_re_6;
        const __m256d t23 = lane_re_1;
        const __m256d t24 = _mm256_add_pd(t22, t23);
        const __m256d t39 = _mm256_sub_pd(t22, t23);
        const __m256d t28 = lane_re_4;
        const __m256d t29 = lane_re_3;
        const __m256d t30 = _mm256_add_pd(t28, t29);
        const __m256d t37 = _mm256_sub_pd(t28, t29);
        const __m256d t191 = _mm256_fmadd_pd(t9, _mm256_fmadd_pd(t3, t37, t39), t42);
        const __m256d t203 = _mm256_fnmadd_pd(t9, _mm256_fmadd_pd(t3, t42, t37), t39);
        const __m256d t215 = _mm256_fnmadd_pd(t9, _mm256_fnmadd_pd(t3, t39, t42), t37);
        const __m256d t34 = lane_re_0;
        const __m256d t112 = _mm256_add_pd(t30, _mm256_add_pd(t19, _mm256_add_pd(t24, t34)));
        const __m256d t224 = _mm256_fnmadd_pd(t32, _mm256_fnmadd_pd(t26, _mm256_fnmadd_pd(t19, t20, t24), t30), t34);
        const __m256d t225 = _mm256_fnmadd_pd(t15, t185, t224);
        const __m256d t240 = _mm256_fmadd_pd(t15, t185, t224);
        const __m256d t228 = _mm256_fnmadd_pd(t32, _mm256_fnmadd_pd(t26, _mm256_fnmadd_pd(t20, t24, t30), t19), t34);
        const __m256d t229 = _mm256_fnmadd_pd(t15, t197, t228);
        const __m256d t238 = _mm256_fmadd_pd(t15, t197, t228);
        const __m256d t232 = _mm256_fnmadd_pd(t32, _mm256_fnmadd_pd(t26, _mm256_fnmadd_pd(t20, t30, t19), t24), t34);
        const __m256d t233 = _mm256_fnmadd_pd(t15, t209, t232);
        const __m256d t236 = _mm256_fmadd_pd(t15, t209, t232);
        const __m256d t53 = lane_im_0;
        const __m256d t115 = _mm256_add_pd(t50, _mm256_add_pd(t45, _mm256_add_pd(t47, t53)));
        _mm256_storeu_pd(&out_re[_rbi], t112);
        _mm256_storeu_pd(&out_im[_rbi], t115);
        const __m256d t226 = _mm256_fnmadd_pd(t32, _mm256_fnmadd_pd(t26, _mm256_fnmadd_pd(t20, t45, t47), t50), t53);
        const __m256d t227 = _mm256_fnmadd_pd(t15, t191, t226);
        _mm256_storeu_pd(&out_re[_rbi + 24], t225);
        _mm256_storeu_pd(&out_im[_rbi + 24], t227);
        const __m256d t241 = _mm256_fmadd_pd(t15, t191, t226);
        _mm256_storeu_pd(&out_re[_rbi + 4], t240);
        _mm256_storeu_pd(&out_im[_rbi + 4], t241);
        const __m256d t230 = _mm256_fnmadd_pd(t32, _mm256_fnmadd_pd(t26, _mm256_fnmadd_pd(t20, t47, t50), t45), t53);
        const __m256d t231 = _mm256_fnmadd_pd(t15, t203, t230);
        _mm256_storeu_pd(&out_re[_rbi + 20], t229);
        _mm256_storeu_pd(&out_im[_rbi + 20], t231);
        const __m256d t239 = _mm256_fmadd_pd(t15, t203, t230);
        _mm256_storeu_pd(&out_re[_rbi + 8], t238);
        _mm256_storeu_pd(&out_im[_rbi + 8], t239);
        const __m256d t234 = _mm256_fnmadd_pd(t32, _mm256_fnmadd_pd(t26, _mm256_fnmadd_pd(t20, t50, t45), t47), t53);
        const __m256d t235 = _mm256_fnmadd_pd(t15, t215, t234);
        _mm256_storeu_pd(&out_re[_rbi + 16], t233);
        _mm256_storeu_pd(&out_im[_rbi + 16], t235);
        const __m256d t237 = _mm256_fmadd_pd(t15, t215, t234);
        _mm256_storeu_pd(&out_re[_rbi + 12], t236);
        _mm256_storeu_pd(&out_im[_rbi + 12], t237);
    }
    }
}

__attribute__((target("avx2,fma")))
void radix7_ztv_t0tp_fwd_avx2(
    const double *in_re, const double *in_im, double *out_re, double *out_im,
    const double *tw_re, const size_t *rb, size_t Ls, size_t Gs, size_t OLs, size_t count, size_t ep, size_t nb, size_t gp)
{
    (void)tw_re; (void)Gs; (void)OLs;
    _ztvt0tp7f_body(in_re, in_im, out_re, out_im, rb, Ls, ep, nb, gp, count);
}
