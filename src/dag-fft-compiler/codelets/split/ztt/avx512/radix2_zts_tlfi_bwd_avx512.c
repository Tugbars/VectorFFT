/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix2_zts_tlfi_bwd_avx512 - the last stage of ZTURN-T, of radix 2: combines 2 runs of the work
 * plane and stores the output in natural order, with a prefetch of the destination.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   The combination is that of a middle stage: for each of the `count` columns of a run of Ls
 *   elements, leg l, for l = 1..1, is multiplied by its twiddle, and then the backward DFT of the
 *   2 legs is taken. But the output leaves the plane: output p of column k goes to the caller's
 *   output, with the outputs OLs apart, which is natural order. Not normalized.
 *   tw_re is one stream for the stage: for each group of 8 columns, 1 records of 8 cosines and
 *   then 8 sines. The twiddle varies along a run and is the same in every group, so the stream
 *   starts again for each group. The caller passes the table conjugated. tw_im is not used.
 *   This is the kernel for a transform in place. The destination is then the caller's array,
 *   which left the cache while the plane was worked on, and a store into it would wait for its
 *   line. So before each group of columns the kernel prefetches the lines that it will write 4
 *   groups later. The arithmetic is that of tlf, bit for bit.
 *   A kernel of the split library, for one transform: the caller's data is two arrays, the real
 *   and the imaginary parts, and the work plane is in blocks of 8 real parts and then 8 imaginary
 *   parts.
 *   count must be a multiple of 8: the loop takes 8 columns for each iteration.
 *
 * Figures, one iteration of the column loop: 8 columns
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             8: 4 add/sub, 2 mul, 2 fused multiply-add, 0 sign flips
 *   shuffles               0
 *   loads / stores         6 / 4
 *   prefetches             4
 *   values alive at once   7 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 2 --zp-tslfib --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static __attribute__((always_inline)) inline void _ztstlfi2b_body(
    const double *zin, double *out_re, double *out_im,
    const double *tw_re, size_t Ls, size_t OLs, size_t count)
{
    for (size_t k = 0; k + 8 <= count; k += 8) {
        _mm_prefetch((const char *)&out_re[(size_t)0*OLs + k + 64], _MM_HINT_T0);
        _mm_prefetch((const char *)&out_im[(size_t)0*OLs + k + 64], _MM_HINT_T0);
        _mm_prefetch((const char *)&out_re[(size_t)1*OLs + k + 64], _MM_HINT_T0);
        _mm_prefetch((const char *)&out_im[(size_t)1*OLs + k + 64], _MM_HINT_T0);
        /* ZBlockSplit load edge */
        const __m512d lane_re_0 = _mm512_loadu_pd(&zin[2*(size_t)k]);
        const __m512d lane_im_0 = _mm512_loadu_pd(&zin[2*(size_t)k + 8]);
        const __m512d lane_re_1 = _mm512_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m512d lane_im_1 = _mm512_loadu_pd(&zin[2*((size_t)1*Ls + k) + 8]);
        /* zturn-ts split-plane store edge */
        /* SU-scheduled body (pipeline) */
        const __m512d t0 = lane_re_1;
        const __m512d t1 = _mm512_loadu_pd(&tw_re[2*(size_t)k + 0]);
        const __m512d t2 = lane_im_1;
        const __m512d t3 = _mm512_loadu_pd(&tw_re[2*(size_t)k + 8]);
        const __m512d t4 = _mm512_fnmadd_pd(t2, t3, _mm512_mul_pd(t0, t1));
        const __m512d t5 = _mm512_fmadd_pd(t0, t3, _mm512_mul_pd(t2, t1));
        const __m512d t9 = lane_re_0;
        const __m512d t12 = _mm512_sub_pd(t9, t4);
        const __m512d t15 = _mm512_add_pd(t4, t9);
        const __m512d t11 = lane_im_0;
        const __m512d t14 = _mm512_sub_pd(t11, t5);
        _mm512_storeu_pd(&out_re[(size_t)1*OLs + k], t12);
        _mm512_storeu_pd(&out_im[(size_t)1*OLs + k], t14);
        const __m512d t16 = _mm512_add_pd(t5, t11);
        _mm512_storeu_pd(&out_re[(size_t)k], t15);
        _mm512_storeu_pd(&out_im[(size_t)k], t16);
    }
}

__attribute__((target("avx512f")))
void radix2_zts_tlfi_bwd_avx512(
    const double *zin, double *out_re, double *out_im,
    const double *tw_re, const size_t *rb, size_t Ls, size_t Gs, size_t OLs, size_t count)
{
    (void)rb;
    for (size_t g = 0; g < Gs; g++)
        _ztstlfi2b_body(zin + g * 4 * Ls, out_re + g * 2 * OLs, out_im + g * 2 * OLs, tw_re, Ls, OLs, count);
}
