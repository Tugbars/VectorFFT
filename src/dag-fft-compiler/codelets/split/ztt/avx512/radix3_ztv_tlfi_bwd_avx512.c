/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix3_ztv_tlfi_bwd_avx512 - the last stage of ZTURN-T, of radix 3: combines 3 runs of the work
 * plane and stores the output in natural order, with a prefetch of the destination.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   The combination is that of a middle stage: for each of the `count` columns of a run of Ls
 *   elements, leg l, for l = 1..2, is multiplied by its twiddle, and then the backward DFT of the
 *   3 legs is taken. But the output leaves the plane: output p of column k goes to the caller's
 *   output, with the outputs OLs apart, which is natural order. Not normalized.
 *   tw_re is one stream for the stage: for each group of 8 columns, 2 records of 8 cosines and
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
 *   arithmetic             20: 6 add/sub, 4 mul, 10 fused multiply-add, 0 sign flips
 *   shuffles               0
 *   loads / stores         6 / 6, and 4 broadcasts of a scalar
 *   prefetches             6
 *   values alive at once   11 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 3 --zp-tvlfib --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static __attribute__((always_inline)) inline void _ztvtlfi3b_body(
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
        /* zturn-ts lane-batched load edge */
        const __m512d lane_re_0 = _mm512_loadu_pd(&in_re[8*(size_t)k]);
        const __m512d lane_im_0 = _mm512_loadu_pd(&in_im[8*(size_t)k]);
        const __m512d lane_re_1 = _mm512_loadu_pd(&in_re[8*((size_t)1*Ls + k)]);
        const __m512d lane_im_1 = _mm512_loadu_pd(&in_im[8*((size_t)1*Ls + k)]);
        const __m512d lane_re_2 = _mm512_loadu_pd(&in_re[8*((size_t)2*Ls + k)]);
        const __m512d lane_im_2 = _mm512_loadu_pd(&in_im[8*((size_t)2*Ls + k)]);
        /* zturn-ts lane-major store edge (element pitch ep) */
        /* SU-scheduled body (pipeline) */
        const __m512d t16 = _mm512_set1_pd(0.49999999999999978);
        const __m512d t0 = _mm512_set1_pd(0.86602540378443871);
        const __m512d t1 = lane_re_2;
        const __m512d t2 = _mm512_set1_pd(tw_re[4*(size_t)k + 3]);
        const __m512d t3 = lane_im_2;
        const __m512d t4 = _mm512_set1_pd(tw_re[4*(size_t)k + 2]);
        const __m512d t5 = _mm512_fnmadd_pd(t3, t2, _mm512_mul_pd(t1, t4));
        const __m512d t6 = _mm512_fmadd_pd(t1, t2, _mm512_mul_pd(t3, t4));
        const __m512d t7 = lane_re_1;
        const __m512d t8 = _mm512_set1_pd(tw_re[4*(size_t)k + 1]);
        const __m512d t9 = lane_im_1;
        const __m512d t10 = _mm512_set1_pd(tw_re[4*(size_t)k + 0]);
        const __m512d t11 = _mm512_fnmadd_pd(t9, t8, _mm512_mul_pd(t7, t10));
        const __m512d t12 = _mm512_fmadd_pd(t7, t8, _mm512_mul_pd(t9, t10));
        const __m512d t17 = _mm512_add_pd(t5, t11);
        const __m512d t25 = _mm512_add_pd(t6, t12);
        const __m512d t13 = _mm512_sub_pd(t12, t6);
        const __m512d t22 = _mm512_sub_pd(t11, t5);
        const __m512d t19 = lane_re_0;
        const __m512d t32 = _mm512_add_pd(t17, t19);
        const __m512d t34 = _mm512_fnmadd_pd(t16, t17, t19);
        const __m512d t40 = _mm512_fmadd_pd(t0, t13, t34);
        const __m512d t42 = _mm512_fnmadd_pd(t0, t13, t34);
        const __m512d t27 = lane_im_0;
        const __m512d t33 = _mm512_add_pd(t25, t27);
        _mm512_storeu_pd(&out_re[ep*(size_t)k], t32);
        _mm512_storeu_pd(&out_im[ep*(size_t)k], t33);
        const __m512d t36 = _mm512_fnmadd_pd(t16, t25, t27);
        const __m512d t41 = _mm512_fnmadd_pd(t0, t22, t36);
        _mm512_storeu_pd(&out_re[ep*((size_t)2*OLs + k)], t40);
        _mm512_storeu_pd(&out_im[ep*((size_t)2*OLs + k)], t41);
        const __m512d t43 = _mm512_fmadd_pd(t0, t22, t36);
        _mm512_storeu_pd(&out_re[ep*((size_t)1*OLs + k)], t42);
        _mm512_storeu_pd(&out_im[ep*((size_t)1*OLs + k)], t43);
    }
    }
}

__attribute__((target("avx512f")))
void radix3_ztv_tlfi_bwd_avx512(
    const double *in_re, const double *in_im, double *out_re, double *out_im,
    const double *tw_re, const size_t *rb, size_t Ls, size_t Gs, size_t OLs, size_t count, size_t ep, size_t nb, size_t gp)
{
    (void)rb;
    for (size_t g = 0; g < Gs; g++)
        _ztvtlfi3b_body(in_re + g * 24 * Ls, in_im + g * 24 * Ls, out_re + g * ep * 3 * OLs, out_im + g * ep * 3 * OLs, tw_re, Ls, OLs, ep, nb, gp, count);
}
