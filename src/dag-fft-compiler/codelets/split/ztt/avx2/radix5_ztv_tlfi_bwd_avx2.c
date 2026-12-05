/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix5_ztv_tlfi_bwd_avx2 - the last stage of ZTURN-T, of radix 5: combines 5 runs of the work
 * plane and stores the output in natural order, with a prefetch of the destination.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   The combination is that of a middle stage: for each of the `count` columns of a run of Ls
 *   elements, leg l, for l = 1..4, is multiplied by its twiddle, and then the backward DFT of the
 *   5 legs is taken. But the output leaves the plane: output p of column k goes to the caller's
 *   output, with the outputs OLs apart, which is natural order. Not normalized.
 *   tw_re is one stream for the stage: for each group of 4 columns, 4 records of 4 cosines and
 *   then 4 sines. The twiddle varies along a run and is the same in every group, so the stream
 *   starts again for each group. The caller passes the table conjugated. tw_im is not used.
 *   This is the kernel for a transform in place. The destination is then the caller's array,
 *   which left the cache while the plane was worked on, and a store into it would wait for its
 *   line. So before each group of columns the kernel prefetches the lines that it will write 4
 *   groups later. The arithmetic is that of tlf, bit for bit.
 *   A kernel of the split library, for a batch of 4 transforms side by side: one vector holds one
 *   element of all the transforms, so nothing is turned and the twiddles are broadcast. An
 *   element of the caller's arrays is a number of values that the caller passes; in the work
 *   plane it is 4.
 *   count must be a multiple of 4: the loop takes 4 columns for each iteration.
 *
 * Figures, one iteration of the column loop: 4 columns
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             48: 14 add/sub, 8 mul, 26 fused multiply-add, 0 sign flips
 *   shuffles               0
 *   loads / stores         10 / 10, and 8 broadcasts of a scalar
 *   prefetches             10
 *   values alive at once   18 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 5 --zp-tvlfib --isa avx2 --uarch raptor_lake_avx2 --emit-c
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
        double *out_re = out_re0 + g * 4, *out_im = out_im0 + g * 4;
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
        const __m256d lane_re_0 = _mm256_loadu_pd(&in_re[4*(size_t)k]);
        const __m256d lane_im_0 = _mm256_loadu_pd(&in_im[4*(size_t)k]);
        const __m256d lane_re_1 = _mm256_loadu_pd(&in_re[4*((size_t)1*Ls + k)]);
        const __m256d lane_im_1 = _mm256_loadu_pd(&in_im[4*((size_t)1*Ls + k)]);
        const __m256d lane_re_2 = _mm256_loadu_pd(&in_re[4*((size_t)2*Ls + k)]);
        const __m256d lane_im_2 = _mm256_loadu_pd(&in_im[4*((size_t)2*Ls + k)]);
        const __m256d lane_re_3 = _mm256_loadu_pd(&in_re[4*((size_t)3*Ls + k)]);
        const __m256d lane_im_3 = _mm256_loadu_pd(&in_im[4*((size_t)3*Ls + k)]);
        const __m256d lane_re_4 = _mm256_loadu_pd(&in_re[4*((size_t)4*Ls + k)]);
        const __m256d lane_im_4 = _mm256_loadu_pd(&in_im[4*((size_t)4*Ls + k)]);
        /* zturn-ts lane-major store edge (element pitch ep) */
        /* SU-scheduled body (pipeline) */
        const __m256d t39 = _mm256_set1_pd(0.25);
        const __m256d t13 = _mm256_set1_pd(0.6180339887498949);
        const __m256d t36 = _mm256_set1_pd(0.55901699437494745);
        const __m256d t29 = _mm256_set1_pd(0.95105651629515353);
        const __m256d t0 = lane_re_3;
        const __m256d t1 = _mm256_set1_pd(tw_re[8*(size_t)k + 5]);
        const __m256d t2 = lane_im_3;
        const __m256d t3 = _mm256_set1_pd(tw_re[8*(size_t)k + 4]);
        const __m256d t4 = _mm256_fnmadd_pd(t2, t1, _mm256_mul_pd(t0, t3));
        const __m256d t5 = _mm256_fmadd_pd(t0, t1, _mm256_mul_pd(t2, t3));
        const __m256d t6 = lane_re_2;
        const __m256d t7 = _mm256_set1_pd(tw_re[8*(size_t)k + 3]);
        const __m256d t8 = lane_im_2;
        const __m256d t9 = _mm256_set1_pd(tw_re[8*(size_t)k + 2]);
        const __m256d t10 = _mm256_fnmadd_pd(t8, t7, _mm256_mul_pd(t6, t9));
        const __m256d t11 = _mm256_fmadd_pd(t6, t7, _mm256_mul_pd(t8, t9));
        const __m256d t33 = _mm256_add_pd(t4, t10);
        const __m256d t51 = _mm256_add_pd(t5, t11);
        const __m256d t12 = _mm256_sub_pd(t11, t5);
        const __m256d t45 = _mm256_sub_pd(t10, t4);
        const __m256d t15 = lane_re_4;
        const __m256d t16 = _mm256_set1_pd(tw_re[8*(size_t)k + 7]);
        const __m256d t17 = lane_im_4;
        const __m256d t18 = _mm256_set1_pd(tw_re[8*(size_t)k + 6]);
        const __m256d t19 = _mm256_fnmadd_pd(t17, t16, _mm256_mul_pd(t15, t18));
        const __m256d t20 = _mm256_fmadd_pd(t15, t16, _mm256_mul_pd(t17, t18));
        const __m256d t21 = lane_re_1;
        const __m256d t22 = _mm256_set1_pd(tw_re[8*(size_t)k + 1]);
        const __m256d t23 = lane_im_1;
        const __m256d t24 = _mm256_set1_pd(tw_re[8*(size_t)k + 0]);
        const __m256d t25 = _mm256_fnmadd_pd(t23, t22, _mm256_mul_pd(t21, t24));
        const __m256d t26 = _mm256_fmadd_pd(t21, t22, _mm256_mul_pd(t23, t24));
        const __m256d t34 = _mm256_add_pd(t19, t25);
        const __m256d t52 = _mm256_add_pd(t20, t26);
        const __m256d t38 = _mm256_add_pd(t33, t34);
        const __m256d t55 = _mm256_add_pd(t51, t52);
        const __m256d t27 = _mm256_sub_pd(t26, t20);
        const __m256d t47 = _mm256_sub_pd(t25, t19);
        const __m256d t35 = _mm256_sub_pd(t34, t33);
        const __m256d t53 = _mm256_sub_pd(t52, t51);
        const __m256d t79 = _mm256_fmadd_pd(t12, t13, t27);
        const __m256d t86 = _mm256_fmadd_pd(t13, t45, t47);
        const __m256d t90 = _mm256_fnmadd_pd(t13, t27, t12);
        const __m256d t93 = _mm256_fnmadd_pd(t13, t47, t45);
        const __m256d t41 = lane_re_0;
        const __m256d t77 = _mm256_add_pd(t38, t41);
        const __m256d t81 = _mm256_fnmadd_pd(t38, t39, t41);
        const __m256d t101 = _mm256_fmadd_pd(t35, t36, t81);
        const __m256d t102 = _mm256_fmadd_pd(t29, t79, t101);
        const __m256d t111 = _mm256_fnmadd_pd(t29, t79, t101);
        const __m256d t105 = _mm256_fnmadd_pd(t35, t36, t81);
        const __m256d t106 = _mm256_fnmadd_pd(t29, t90, t105);
        const __m256d t109 = _mm256_fmadd_pd(t29, t90, t105);
        const __m256d t57 = lane_im_0;
        const __m256d t78 = _mm256_add_pd(t55, t57);
        _mm256_storeu_pd(&out_re[ep*(size_t)k], t77);
        _mm256_storeu_pd(&out_im[ep*(size_t)k], t78);
        const __m256d t84 = _mm256_fnmadd_pd(t39, t55, t57);
        const __m256d t103 = _mm256_fmadd_pd(t36, t53, t84);
        const __m256d t104 = _mm256_fnmadd_pd(t29, t86, t103);
        _mm256_storeu_pd(&out_re[ep*((size_t)4*OLs + k)], t102);
        _mm256_storeu_pd(&out_im[ep*((size_t)4*OLs + k)], t104);
        const __m256d t112 = _mm256_fmadd_pd(t29, t86, t103);
        _mm256_storeu_pd(&out_re[ep*((size_t)1*OLs + k)], t111);
        _mm256_storeu_pd(&out_im[ep*((size_t)1*OLs + k)], t112);
        const __m256d t107 = _mm256_fnmadd_pd(t36, t53, t84);
        const __m256d t108 = _mm256_fmadd_pd(t29, t93, t107);
        _mm256_storeu_pd(&out_re[ep*((size_t)3*OLs + k)], t106);
        _mm256_storeu_pd(&out_im[ep*((size_t)3*OLs + k)], t108);
        const __m256d t110 = _mm256_fnmadd_pd(t29, t93, t107);
        _mm256_storeu_pd(&out_re[ep*((size_t)2*OLs + k)], t109);
        _mm256_storeu_pd(&out_im[ep*((size_t)2*OLs + k)], t110);
    }
    }
}

__attribute__((target("avx2,fma")))
void radix5_ztv_tlfi_bwd_avx2(
    const double *in_re, const double *in_im, double *out_re, double *out_im,
    const double *tw_re, const size_t *rb, size_t Ls, size_t Gs, size_t OLs, size_t count, size_t ep, size_t nb, size_t gp)
{
    (void)rb;
    for (size_t g = 0; g < Gs; g++)
        _ztvtlfi5b_body(in_re + g * 20 * Ls, in_im + g * 20 * Ls, out_re + g * ep * 5 * OLs, out_im + g * ep * 5 * OLs, tw_re, Ls, OLs, ep, nb, gp, count);
}
