/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix5_ztv_tlfi_bwd_avx512 - the last stage of ZTURN-T, of radix 5: combines 5 runs of the work
 * plane and stores the output in natural order, with a prefetch of the destination.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   The combination is that of a middle stage: for each of the `count` columns of a run of Ls
 *   elements, leg l, for l = 1..4, is multiplied by its twiddle, and then the backward DFT of the
 *   5 legs is taken. But the output leaves the plane: output p of column k goes to the caller's
 *   output, with the outputs OLs apart, which is natural order. Not normalized.
 *   tw_re is one stream for the stage: for each group of 8 columns, 4 records of 8 cosines and
 *   then 8 sines. The twiddle varies along a run and is the same in every group, so the stream
 *   starts again for each group. The caller passes the table conjugated. tw_im is not used.
 *   This is the kernel for a transform in place. The destination is then the caller's array,
 *   which left the cache while the plane was worked on, and a store into it would wait for its
 *   line. So before each group of columns the kernel prefetches the lines that it will write 4
 *   groups later. The arithmetic is that of tlf, bit for bit.
 *   A kernel of the split library, for a batch of 8 transforms side by side: one vector holds one
 *   element of all the transforms, so nothing is turned and the twiddles are broadcast. An
 *   element of the caller's arrays is a number of values that the caller passes; in the work
 *   plane it is 8.
 *   count must be a multiple of 8: the loop takes 8 columns for each iteration.
 *
 * Figures, one iteration of the column loop: 8 columns
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             48: 14 add/sub, 8 mul, 26 fused multiply-add, 0 sign flips
 *   shuffles               0
 *   loads / stores         10 / 10, and 8 broadcasts of a scalar
 *   prefetches             10
 *   values alive at once   18 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 5 --zp-tvlfib --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static __attribute__((always_inline)) inline void _ztvtlfi5b_body(
    const double *in_re, const double *in_im, double *out_re, double *out_im,
    const double *tw_re, size_t Ls, size_t OLs, size_t ep, size_t nb, size_t gp, size_t count)
{
    const double *const in_re0 = in_re, *const in_im0 = in_im;
    double *const out_re0 = out_re, *const out_im0 = out_im;
    for (size_t k = 0; k + 1 <= count; k += 1) {
    for (size_t g = 0; g < nb; g++) {
        const double *in_re = in_re0 + g * gp, *in_im = in_im0 + g * gp;
        double *out_re = out_re0 + g * 8, *out_im = out_im0 + g * 8;
        _mm_prefetch((const char *)&out_re[ep*((size_t)0*OLs + k + 8)], _MM_HINT_T0);
        _mm_prefetch((const char *)&out_im[ep*((size_t)0*OLs + k + 8)], _MM_HINT_T0);
        _mm_prefetch((const char *)&out_re[ep*((size_t)1*OLs + k + 8)], _MM_HINT_T0);
        _mm_prefetch((const char *)&out_im[ep*((size_t)1*OLs + k + 8)], _MM_HINT_T0);
        _mm_prefetch((const char *)&out_re[ep*((size_t)2*OLs + k + 8)], _MM_HINT_T0);
        _mm_prefetch((const char *)&out_im[ep*((size_t)2*OLs + k + 8)], _MM_HINT_T0);
        _mm_prefetch((const char *)&out_re[ep*((size_t)3*OLs + k + 8)], _MM_HINT_T0);
        _mm_prefetch((const char *)&out_im[ep*((size_t)3*OLs + k + 8)], _MM_HINT_T0);
        _mm_prefetch((const char *)&out_re[ep*((size_t)4*OLs + k + 8)], _MM_HINT_T0);
        _mm_prefetch((const char *)&out_im[ep*((size_t)4*OLs + k + 8)], _MM_HINT_T0);
        /* zturn-ts lane-batched load edge */
        const __m512d lane_re_0 = _mm512_loadu_pd(&in_re[8*(size_t)k]);
        const __m512d lane_im_0 = _mm512_loadu_pd(&in_im[8*(size_t)k]);
        const __m512d lane_re_1 = _mm512_loadu_pd(&in_re[8*((size_t)1*Ls + k)]);
        const __m512d lane_im_1 = _mm512_loadu_pd(&in_im[8*((size_t)1*Ls + k)]);
        const __m512d lane_re_2 = _mm512_loadu_pd(&in_re[8*((size_t)2*Ls + k)]);
        const __m512d lane_im_2 = _mm512_loadu_pd(&in_im[8*((size_t)2*Ls + k)]);
        const __m512d lane_re_3 = _mm512_loadu_pd(&in_re[8*((size_t)3*Ls + k)]);
        const __m512d lane_im_3 = _mm512_loadu_pd(&in_im[8*((size_t)3*Ls + k)]);
        const __m512d lane_re_4 = _mm512_loadu_pd(&in_re[8*((size_t)4*Ls + k)]);
        const __m512d lane_im_4 = _mm512_loadu_pd(&in_im[8*((size_t)4*Ls + k)]);
        /* zturn-ts lane-major store edge (element pitch ep) */
        /* SU-scheduled body (pipeline) */
        const __m512d t39 = _mm512_set1_pd(0.25);
        const __m512d t13 = _mm512_set1_pd(0.6180339887498949);
        const __m512d t36 = _mm512_set1_pd(0.55901699437494745);
        const __m512d t29 = _mm512_set1_pd(0.95105651629515353);
        const __m512d t0 = lane_re_3;
        const __m512d t1 = _mm512_set1_pd(tw_re[8*(size_t)k + 5]);
        const __m512d t2 = lane_im_3;
        const __m512d t3 = _mm512_set1_pd(tw_re[8*(size_t)k + 4]);
        const __m512d t4 = _mm512_fnmadd_pd(t2, t1, _mm512_mul_pd(t0, t3));
        const __m512d t5 = _mm512_fmadd_pd(t0, t1, _mm512_mul_pd(t2, t3));
        const __m512d t6 = lane_re_2;
        const __m512d t7 = _mm512_set1_pd(tw_re[8*(size_t)k + 3]);
        const __m512d t8 = lane_im_2;
        const __m512d t9 = _mm512_set1_pd(tw_re[8*(size_t)k + 2]);
        const __m512d t10 = _mm512_fnmadd_pd(t8, t7, _mm512_mul_pd(t6, t9));
        const __m512d t11 = _mm512_fmadd_pd(t6, t7, _mm512_mul_pd(t8, t9));
        const __m512d t33 = _mm512_add_pd(t4, t10);
        const __m512d t51 = _mm512_add_pd(t5, t11);
        const __m512d t12 = _mm512_sub_pd(t11, t5);
        const __m512d t45 = _mm512_sub_pd(t10, t4);
        const __m512d t15 = lane_re_4;
        const __m512d t16 = _mm512_set1_pd(tw_re[8*(size_t)k + 7]);
        const __m512d t17 = lane_im_4;
        const __m512d t18 = _mm512_set1_pd(tw_re[8*(size_t)k + 6]);
        const __m512d t19 = _mm512_fnmadd_pd(t17, t16, _mm512_mul_pd(t15, t18));
        const __m512d t20 = _mm512_fmadd_pd(t15, t16, _mm512_mul_pd(t17, t18));
        const __m512d t21 = lane_re_1;
        const __m512d t22 = _mm512_set1_pd(tw_re[8*(size_t)k + 1]);
        const __m512d t23 = lane_im_1;
        const __m512d t24 = _mm512_set1_pd(tw_re[8*(size_t)k + 0]);
        const __m512d t25 = _mm512_fnmadd_pd(t23, t22, _mm512_mul_pd(t21, t24));
        const __m512d t26 = _mm512_fmadd_pd(t21, t22, _mm512_mul_pd(t23, t24));
        const __m512d t34 = _mm512_add_pd(t19, t25);
        const __m512d t52 = _mm512_add_pd(t20, t26);
        const __m512d t38 = _mm512_add_pd(t33, t34);
        const __m512d t55 = _mm512_add_pd(t51, t52);
        const __m512d t27 = _mm512_sub_pd(t26, t20);
        const __m512d t47 = _mm512_sub_pd(t25, t19);
        const __m512d t35 = _mm512_sub_pd(t34, t33);
        const __m512d t53 = _mm512_sub_pd(t52, t51);
        const __m512d t79 = _mm512_fmadd_pd(t12, t13, t27);
        const __m512d t86 = _mm512_fmadd_pd(t13, t45, t47);
        const __m512d t90 = _mm512_fnmadd_pd(t13, t27, t12);
        const __m512d t93 = _mm512_fnmadd_pd(t13, t47, t45);
        const __m512d t41 = lane_re_0;
        const __m512d t77 = _mm512_add_pd(t38, t41);
        const __m512d t81 = _mm512_fnmadd_pd(t38, t39, t41);
        const __m512d t101 = _mm512_fmadd_pd(t35, t36, t81);
        const __m512d t102 = _mm512_fmadd_pd(t29, t79, t101);
        const __m512d t111 = _mm512_fnmadd_pd(t29, t79, t101);
        const __m512d t105 = _mm512_fnmadd_pd(t35, t36, t81);
        const __m512d t106 = _mm512_fnmadd_pd(t29, t90, t105);
        const __m512d t109 = _mm512_fmadd_pd(t29, t90, t105);
        const __m512d t57 = lane_im_0;
        const __m512d t78 = _mm512_add_pd(t55, t57);
        _mm512_storeu_pd(&out_re[ep*(size_t)k], t77);
        _mm512_storeu_pd(&out_im[ep*(size_t)k], t78);
        const __m512d t84 = _mm512_fnmadd_pd(t39, t55, t57);
        const __m512d t103 = _mm512_fmadd_pd(t36, t53, t84);
        const __m512d t104 = _mm512_fnmadd_pd(t29, t86, t103);
        _mm512_storeu_pd(&out_re[ep*((size_t)4*OLs + k)], t102);
        _mm512_storeu_pd(&out_im[ep*((size_t)4*OLs + k)], t104);
        const __m512d t112 = _mm512_fmadd_pd(t29, t86, t103);
        _mm512_storeu_pd(&out_re[ep*((size_t)1*OLs + k)], t111);
        _mm512_storeu_pd(&out_im[ep*((size_t)1*OLs + k)], t112);
        const __m512d t107 = _mm512_fnmadd_pd(t36, t53, t84);
        const __m512d t108 = _mm512_fmadd_pd(t29, t93, t107);
        _mm512_storeu_pd(&out_re[ep*((size_t)3*OLs + k)], t106);
        _mm512_storeu_pd(&out_im[ep*((size_t)3*OLs + k)], t108);
        const __m512d t110 = _mm512_fnmadd_pd(t29, t93, t107);
        _mm512_storeu_pd(&out_re[ep*((size_t)2*OLs + k)], t109);
        _mm512_storeu_pd(&out_im[ep*((size_t)2*OLs + k)], t110);
    }
    }
}

__attribute__((target("avx512f")))
void radix5_ztv_tlfi_bwd_avx512(
    const double *in_re, const double *in_im, double *out_re, double *out_im,
    const double *tw_re, const size_t *rb, size_t Ls, size_t Gs, size_t OLs, size_t count, size_t ep, size_t nb, size_t gp)
{
    (void)rb;
    for (size_t g = 0; g < Gs; g++)
        _ztvtlfi5b_body(in_re + g * 40 * Ls, in_im + g * 40 * Ls, out_re + g * ep * 5 * OLs, out_im + g * ep * 5 * OLs, tw_re, Ls, OLs, ep, nb, gp, count);
}
