/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix3_z_n1t_bwd_avx512 - a 3-point backward DFT on interleaved complex data, stored
 * transposed.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns k: the backward DFT of the 3 values zin[2*(l*Ls + k)], l = 0..2.
 *   Output p of column k goes to zout[2*(k*OLs + p)]. The outputs of one column are adjacent, so
 *   the next pass reads whole columns and no pass transposes. The backward DFT is not normalized.
 *   No twiddle table: tw_re and tw_im are not used.
 *   Any count of at least 1. The main loop takes 4 columns for each iteration; what it leaves:
 *   one column at a time in 128-bit vectors.
 *
 * Figures, one iteration of the main loop: 4 columns
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             8: 5 add/sub, 1 mul, 1 fused multiply-add, 1 sign flip
 *   shuffles               9
 *   loads / stores         3 / 4
 *   values alive at once   5 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 3 --cil-n1t --cil-bwd --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m512d _M_RE = { -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0 };  /* negate re lanes: x*(+i) */
static const __m128d _M_RE_n = { -0.0, 0.0 };  /* tail twin */
static const __m512d _ZW0_c = { 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871 };
static const __m512d _ZW0_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m128d _ZW1_c = { 0.86602540378443871, 0.86602540378443871 };
static const __m128d _ZW1_s = { -0, 0 };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix3_z_n1t_bwd_avx512(
    const double * __restrict__ zin,
    const double * __restrict__ zin_unused,
    double       * __restrict__ zout,
    double       * __restrict__ zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im; (void)Gs; (void)OGs; (void)tw_re;
    size_t k = 0;
    for (; k + 4 <= count; k += 4) {
        const __m512d z0 = _mm512_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m512d z1 = _mm512_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m512d z2 = _mm512_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m512d z4 = _mm512_sub_pd(z1, z2);
        const __m512d z3 = _mm512_add_pd(z1, z2);
        const __m512d z6 = _mm512_add_pd(z0, z3);
        const __m512d z5 = _mm512_xor_pd(_mm512_permute_pd(z4, 0x55), _M_RE);
        const __m512d z7 = _mm512_fnmadd_pd(_mm512_set1_pd(0.49999999999999978), z3, z0);
        const __m512d z8 = _mm512_mul_pd(_ZW0_c, z5);
        const __m512d z9 = _mm512_sub_pd(z7, z8);
        const __m512d z10 = _mm512_add_pd(z7, z8);
        const __m512d z11 = _mm512_shuffle_f64x2(z6, z10, 0x88);
        const __m512d z13 = _mm512_shuffle_f64x2(z9, z9, 0x88);
        const __m512d z12 = _mm512_shuffle_f64x2(z6, z10, 0xDD);
        const __m512d z14 = _mm512_shuffle_f64x2(z9, z9, 0xDD);
        _mm512_mask_storeu_pd(&zout[2*((size_t)k*OLs + 0)], (__mmask8)0x3F, _mm512_shuffle_f64x2(z11, z13, 0x88));
        _mm512_mask_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 0)], (__mmask8)0x3F, _mm512_shuffle_f64x2(z12, z14, 0x88));
        _mm512_mask_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 0)], (__mmask8)0x3F, _mm512_shuffle_f64x2(z11, z13, 0xDD));
        _mm512_mask_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 0)], (__mmask8)0x3F, _mm512_shuffle_f64x2(z12, z14, 0xDD));
    }
    /* odd-count tail: same DAG at VEX-128, one complex per iteration */
    for (; k < count; ++k) {
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m128d z1 = _mm_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m128d z2 = _mm_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m128d z4 = _mm_sub_pd(z1, z2);
        const __m128d z3 = _mm_add_pd(z1, z2);
        const __m128d z6 = _mm_add_pd(z0, z3);
        const __m128d z5 = _mm_xor_pd(_mm_permute_pd(z4, 0x1), _M_RE_n);
        const __m128d z7 = _mm_fnmadd_pd(_mm_set1_pd(0.49999999999999978), z3, z0);
        const __m128d z8 = _mm_mul_pd(_ZW1_c, z5);
        const __m128d z9 = _mm_sub_pd(z7, z8);
        const __m128d z10 = _mm_add_pd(z7, z8);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 0)], z6);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 1)], z10);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 2)], z9);
    }
}
