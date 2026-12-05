/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix4_ztv_tlfi_bwd_avx2 - the last stage of ZTURN-T, of radix 4: combines 4 runs of the work
 * plane and stores the output in natural order, with a prefetch of the destination.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   The combination is that of a middle stage: for each of the `count` columns of a run of Ls
 *   elements, leg l, for l = 1..3, is multiplied by its twiddle, and then the backward DFT of the
 *   4 legs is taken. But the output leaves the plane: output p of column k goes to the caller's
 *   output, with the outputs OLs apart, which is natural order. Not normalized.
 *   tw_re is one stream for the stage: for each group of 4 columns, 3 records of 4 cosines and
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
 *   arithmetic             28: 16 add/sub, 6 mul, 6 fused multiply-add, 0 sign flips
 *   shuffles               0
 *   loads / stores         8 / 8, and 6 broadcasts of a scalar
 *   prefetches             8
 *   values alive at once   11 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 4 --zp-tvlfib --isa avx2 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static __attribute__((always_inline)) inline void _ztvtlfi4b_body(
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
        /* zturn-ts lane-batched load edge */
        const __m256d lane_re_0 = _mm256_loadu_pd(&in_re[4*(size_t)k]);
        const __m256d lane_im_0 = _mm256_loadu_pd(&in_im[4*(size_t)k]);
        const __m256d lane_re_1 = _mm256_loadu_pd(&in_re[4*((size_t)1*Ls + k)]);
        const __m256d lane_im_1 = _mm256_loadu_pd(&in_im[4*((size_t)1*Ls + k)]);
        const __m256d lane_re_2 = _mm256_loadu_pd(&in_re[4*((size_t)2*Ls + k)]);
        const __m256d lane_im_2 = _mm256_loadu_pd(&in_im[4*((size_t)2*Ls + k)]);
        const __m256d lane_re_3 = _mm256_loadu_pd(&in_re[4*((size_t)3*Ls + k)]);
        const __m256d lane_im_3 = _mm256_loadu_pd(&in_im[4*((size_t)3*Ls + k)]);
        /* zturn-ts lane-major store edge (element pitch ep) */
        /* SU-scheduled body (pipeline) */
        const __m256d t0 = lane_re_3;
        const __m256d t1 = _mm256_set1_pd(tw_re[6*(size_t)k + 4]);
        const __m256d t2 = lane_im_3;
        const __m256d t3 = _mm256_set1_pd(tw_re[6*(size_t)k + 5]);
        const __m256d t4 = _mm256_fnmadd_pd(t2, t3, _mm256_mul_pd(t0, t1));
        const __m256d t5 = _mm256_fmadd_pd(t0, t3, _mm256_mul_pd(t2, t1));
        const __m256d t9 = lane_re_1;
        const __m256d t10 = _mm256_set1_pd(tw_re[6*(size_t)k + 0]);
        const __m256d t11 = lane_im_1;
        const __m256d t12 = _mm256_set1_pd(tw_re[6*(size_t)k + 1]);
        const __m256d t13 = _mm256_fnmadd_pd(t11, t12, _mm256_mul_pd(t9, t10));
        const __m256d t14 = _mm256_fmadd_pd(t9, t12, _mm256_mul_pd(t11, t10));
        const __m256d t16 = _mm256_sub_pd(t14, t5);
        const __m256d t18 = _mm256_sub_pd(t13, t4);
        const __m256d t35 = _mm256_add_pd(t5, t14);
        const __m256d t36 = _mm256_add_pd(t4, t13);
        const __m256d t20 = lane_re_2;
        const __m256d t21 = _mm256_set1_pd(tw_re[6*(size_t)k + 2]);
        const __m256d t22 = lane_im_2;
        const __m256d t23 = _mm256_set1_pd(tw_re[6*(size_t)k + 3]);
        const __m256d t24 = _mm256_fnmadd_pd(t22, t23, _mm256_mul_pd(t20, t21));
        const __m256d t25 = _mm256_fmadd_pd(t20, t23, _mm256_mul_pd(t22, t21));
        const __m256d t27 = lane_re_0;
        const __m256d t31 = _mm256_sub_pd(t27, t24);
        const __m256d t32 = _mm256_add_pd(t16, t31);
        const __m256d t43 = _mm256_sub_pd(t31, t16);
        const __m256d t39 = _mm256_add_pd(t24, t27);
        const __m256d t40 = _mm256_sub_pd(t39, t36);
        const __m256d t45 = _mm256_add_pd(t36, t39);
        const __m256d t28 = lane_im_0;
        const __m256d t29 = _mm256_sub_pd(t28, t25);
        const __m256d t34 = _mm256_sub_pd(t29, t18);
        _mm256_storeu_pd(&out_re[ep*((size_t)3*OLs + k)], t32);
        _mm256_storeu_pd(&out_im[ep*((size_t)3*OLs + k)], t34);
        const __m256d t44 = _mm256_add_pd(t18, t29);
        _mm256_storeu_pd(&out_re[ep*((size_t)1*OLs + k)], t43);
        _mm256_storeu_pd(&out_im[ep*((size_t)1*OLs + k)], t44);
        const __m256d t38 = _mm256_add_pd(t25, t28);
        const __m256d t42 = _mm256_sub_pd(t38, t35);
        _mm256_storeu_pd(&out_re[ep*((size_t)2*OLs + k)], t40);
        _mm256_storeu_pd(&out_im[ep*((size_t)2*OLs + k)], t42);
        const __m256d t46 = _mm256_add_pd(t35, t38);
        _mm256_storeu_pd(&out_re[ep*(size_t)k], t45);
        _mm256_storeu_pd(&out_im[ep*(size_t)k], t46);
    }
    }
}

__attribute__((target("avx2,fma")))
void radix4_ztv_tlfi_bwd_avx2(
    const double *in_re, const double *in_im, double *out_re, double *out_im,
    const double *tw_re, const size_t *rb, size_t Ls, size_t Gs, size_t OLs, size_t count, size_t ep, size_t nb, size_t gp)
{
    (void)rb;
    for (size_t g = 0; g < Gs; g++)
        _ztvtlfi4b_body(in_re + g * 16 * Ls, in_im + g * 16 * Ls, out_re + g * ep * 4 * OLs, out_im + g * ep * 4 * OLs, tw_re, Ls, OLs, ep, nb, gp, count);
}
