/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix5_ztv_t0tp_fwd_avx2 - the first stage of ZTURN-T, of radix 5: a 5-point forward DFT
 * without twiddles, into runs of the work plane.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns c: the forward DFT of the 5 legs of the column, which stand Ls =
 *   N / 5 apart in the caller's input. The 5 outputs of a column are stored as one contiguous run
 *   of the work plane, at the position 5*rb[c] in complex elements: rb is a table with one size_t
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
 *   arithmetic             32: 14 add/sub, 0 mul, 18 fused multiply-add, 0 sign flips
 *   shuffles               0
 *   loads / stores         10 / 10
 *   values alive at once   16 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 5 --zp-tv0tp --isa avx2 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static __attribute__((always_inline)) inline void _ztvt0tp5f_body(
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
        /* zturn-ts lane-batched run store (rb[]) */
        const size_t _rbi = (size_t)20 * rb[k];
        /* SU-scheduled body (pipeline) */
        const __m256d t21 = _mm256_set1_pd(0.25);
        const __m256d t3 = _mm256_set1_pd(0.6180339887498949);
        const __m256d t18 = _mm256_set1_pd(0.55901699437494745);
        const __m256d t9 = _mm256_set1_pd(0.95105651629515353);
        const __m256d t0 = lane_im_3;
        const __m256d t1 = lane_im_2;
        const __m256d t32 = _mm256_add_pd(t0, t1);
        const __m256d t2 = _mm256_sub_pd(t1, t0);
        const __m256d t5 = lane_im_4;
        const __m256d t6 = lane_im_1;
        const __m256d t33 = _mm256_add_pd(t5, t6);
        const __m256d t36 = _mm256_add_pd(t32, t33);
        const __m256d t7 = _mm256_sub_pd(t6, t5);
        const __m256d t34 = _mm256_sub_pd(t33, t32);
        const __m256d t60 = _mm256_fmadd_pd(t2, t3, t7);
        const __m256d t68 = _mm256_fnmadd_pd(t3, t7, t2);
        const __m256d t11 = lane_re_3;
        const __m256d t12 = lane_re_2;
        const __m256d t13 = _mm256_add_pd(t11, t12);
        const __m256d t27 = _mm256_sub_pd(t12, t11);
        const __m256d t14 = lane_re_4;
        const __m256d t15 = lane_re_1;
        const __m256d t16 = _mm256_add_pd(t14, t15);
        const __m256d t20 = _mm256_add_pd(t13, t16);
        const __m256d t29 = _mm256_sub_pd(t15, t14);
        const __m256d t17 = _mm256_sub_pd(t16, t13);
        const __m256d t63 = _mm256_fmadd_pd(t3, t27, t29);
        const __m256d t73 = _mm256_fnmadd_pd(t3, t29, t27);
        const __m256d t23 = lane_re_0;
        const __m256d t56 = _mm256_add_pd(t20, t23);
        const __m256d t58 = _mm256_fnmadd_pd(t20, t21, t23);
        const __m256d t80 = _mm256_fmadd_pd(t17, t18, t58);
        const __m256d t81 = _mm256_fnmadd_pd(t9, t60, t80);
        const __m256d t90 = _mm256_fmadd_pd(t9, t60, t80);
        const __m256d t84 = _mm256_fnmadd_pd(t17, t18, t58);
        const __m256d t85 = _mm256_fmadd_pd(t9, t68, t84);
        const __m256d t88 = _mm256_fnmadd_pd(t9, t68, t84);
        const __m256d t38 = lane_im_0;
        const __m256d t57 = _mm256_add_pd(t36, t38);
        _mm256_storeu_pd(&out_re[_rbi], t56);
        _mm256_storeu_pd(&out_im[_rbi], t57);
        const __m256d t65 = _mm256_fnmadd_pd(t21, t36, t38);
        const __m256d t82 = _mm256_fmadd_pd(t18, t34, t65);
        const __m256d t83 = _mm256_fmadd_pd(t9, t63, t82);
        _mm256_storeu_pd(&out_re[_rbi + 16], t81);
        _mm256_storeu_pd(&out_im[_rbi + 16], t83);
        const __m256d t91 = _mm256_fnmadd_pd(t9, t63, t82);
        _mm256_storeu_pd(&out_re[_rbi + 4], t90);
        _mm256_storeu_pd(&out_im[_rbi + 4], t91);
        const __m256d t86 = _mm256_fnmadd_pd(t18, t34, t65);
        const __m256d t87 = _mm256_fnmadd_pd(t9, t73, t86);
        _mm256_storeu_pd(&out_re[_rbi + 12], t85);
        _mm256_storeu_pd(&out_im[_rbi + 12], t87);
        const __m256d t89 = _mm256_fmadd_pd(t9, t73, t86);
        _mm256_storeu_pd(&out_re[_rbi + 8], t88);
        _mm256_storeu_pd(&out_im[_rbi + 8], t89);
    }
    }
}

__attribute__((target("avx2,fma")))
void radix5_ztv_t0tp_fwd_avx2(
    const double *in_re, const double *in_im, double *out_re, double *out_im,
    const double *tw_re, const size_t *rb, size_t Ls, size_t Gs, size_t OLs, size_t count, size_t ep, size_t nb, size_t gp)
{
    (void)tw_re; (void)Gs; (void)OLs;
    _ztvt0tp5f_body(in_re, in_im, out_re, out_im, rb, Ls, ep, nb, gp, count);
}
