/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix4_z_r2z_fwd_avx512 - the forward DFT of 4 real points down each column, stored as a packed
 * half spectrum.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` real columns k: the forward DFT of the 4 real values zin[l*Ls + k], l =
 *   0..3 (real numbers, so no factor 2 in the address), in real arithmetic throughout. Only the
 *   half of the spectrum that a real input does not repeat is stored, at zout[2*(k*OLs + p)]:
 *   slot 0 holds the two real bins X[0] and X[2] as one pair, and slot p, for p = 1..1, holds
 *   X[p].
 *   No twiddle table: tw_re, tw_im, Gs and OGs are not used.
 *   `count` is a multiple of 2. The main loop takes 8 columns for each iteration, then four at
 *   256 bits; two columns that are left run in 128-bit vectors.
 *
 * Figures, one iteration of the main loop: 8 real columns
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             7: 6 add/sub, 0 mul, 0 fused multiply-add, 1 sign flip
 *   shuffles               16
 *   loads / stores         4 / 16
 *   values alive at once   5 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 4 --cil-r2z --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>


__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix4_z_r2z_fwd_avx512(
    const double * __restrict__ zin,
    const double * __restrict__ zin_unused,
    double       * __restrict__ zout,
    double       * __restrict__ zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_re; (void)tw_im; (void)Gs; (void)OGs;
    size_t k = 0;
    for (; k + 8 <= count; k += 8) {
        { /* eight real columns */
        const __m512d z0 = _mm512_loadu_pd(&zin[(size_t)0*Ls + k]);
        const __m512d z1 = _mm512_loadu_pd(&zin[(size_t)1*Ls + k]);
        const __m512d z2 = _mm512_loadu_pd(&zin[(size_t)2*Ls + k]);
        const __m512d z3 = _mm512_loadu_pd(&zin[(size_t)3*Ls + k]);
        const __m512d z5 = _mm512_add_pd(z0, z2);
        const __m512d z4 = _mm512_sub_pd(z0, z2);
        const __m512d z6 = _mm512_sub_pd(z1, z3);
        const __m512d z7 = _mm512_add_pd(z1, z3);
        const __m512d z10 = _mm512_xor_pd(z6, _mm512_set1_pd(-0.0));
        const __m512d z13 = _mm512_unpacklo_pd(z4, z10);
        const __m512d z14 = _mm512_unpackhi_pd(z4, z10);
        const __m512d z8 = _mm512_add_pd(z5, z7);
        const __m512d z9 = _mm512_sub_pd(z5, z7);
        const __m512d z11 = _mm512_unpacklo_pd(z8, z9);
        const __m512d z12 = _mm512_unpackhi_pd(z8, z9);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 0)], _mm512_castpd512_pd128(z11));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 0)], _mm512_castpd512_pd128(z12));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 0)], _mm512_extractf64x2_pd(z11, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 0)], _mm512_extractf64x2_pd(z12, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 4)*OLs + 0)], _mm512_extractf64x2_pd(z11, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 5)*OLs + 0)], _mm512_extractf64x2_pd(z12, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 6)*OLs + 0)], _mm512_extractf64x2_pd(z11, 3));
        _mm_storeu_pd(&zout[2*(((size_t)k + 7)*OLs + 0)], _mm512_extractf64x2_pd(z12, 3));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 1)], _mm512_castpd512_pd128(z13));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 1)], _mm512_castpd512_pd128(z14));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 1)], _mm512_extractf64x2_pd(z13, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 1)], _mm512_extractf64x2_pd(z14, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 4)*OLs + 1)], _mm512_extractf64x2_pd(z13, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 5)*OLs + 1)], _mm512_extractf64x2_pd(z14, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 6)*OLs + 1)], _mm512_extractf64x2_pd(z13, 3));
        _mm_storeu_pd(&zout[2*(((size_t)k + 7)*OLs + 1)], _mm512_extractf64x2_pd(z14, 3));
        }
    }
    if (k + 4 <= count) {  /* four columns at 256 bits */
        { /* four real columns at 256 bits */
        const __m256d z0 = _mm256_loadu_pd(&zin[(size_t)0*Ls + k]);
        const __m256d z1 = _mm256_loadu_pd(&zin[(size_t)1*Ls + k]);
        const __m256d z2 = _mm256_loadu_pd(&zin[(size_t)2*Ls + k]);
        const __m256d z3 = _mm256_loadu_pd(&zin[(size_t)3*Ls + k]);
        const __m256d z5 = _mm256_add_pd(z0, z2);
        const __m256d z4 = _mm256_sub_pd(z0, z2);
        const __m256d z6 = _mm256_sub_pd(z1, z3);
        const __m256d z7 = _mm256_add_pd(z1, z3);
        const __m256d z10 = _mm256_xor_pd(z6, _mm256_set1_pd(-0.0));
        const __m256d z8 = _mm256_add_pd(z5, z7);
        const __m256d z9 = _mm256_sub_pd(z5, z7);
        const __m256d z13 = _mm256_unpacklo_pd(z4, z10);
        const __m256d z14 = _mm256_unpackhi_pd(z4, z10);
        const __m256d z11 = _mm256_unpacklo_pd(z8, z9);
        const __m256d z15 = _mm256_permute2f128_pd(z11, z13, 0x20);
        const __m256d z16 = _mm256_permute2f128_pd(z11, z13, 0x31);
        const __m256d z12 = _mm256_unpackhi_pd(z8, z9);
        const __m256d z17 = _mm256_permute2f128_pd(z12, z14, 0x20);
        const __m256d z18 = _mm256_permute2f128_pd(z12, z14, 0x31);
        _mm256_storeu_pd(&zout[2*((size_t)k*OLs + 0)], z15);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 0)], z17);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 0)], z16);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 0)], z18);
        }
        k += 4;
    }
    if (k < count) {  /* two columns at VEX-128 */
        { /* the two-column remainder at VEX-128 */
        const __m128d z0 = _mm_loadu_pd(&zin[(size_t)0*Ls + k]);
        const __m128d z1 = _mm_loadu_pd(&zin[(size_t)1*Ls + k]);
        const __m128d z2 = _mm_loadu_pd(&zin[(size_t)2*Ls + k]);
        const __m128d z3 = _mm_loadu_pd(&zin[(size_t)3*Ls + k]);
        const __m128d z5 = _mm_add_pd(z0, z2);
        const __m128d z4 = _mm_sub_pd(z0, z2);
        const __m128d z6 = _mm_sub_pd(z1, z3);
        const __m128d z7 = _mm_add_pd(z1, z3);
        const __m128d z10 = _mm_xor_pd(z6, _mm_set1_pd(-0.0));
        const __m128d z13 = _mm_unpacklo_pd(z4, z10);
        const __m128d z14 = _mm_unpackhi_pd(z4, z10);
        const __m128d z8 = _mm_add_pd(z5, z7);
        const __m128d z9 = _mm_sub_pd(z5, z7);
        const __m128d z11 = _mm_unpacklo_pd(z8, z9);
        const __m128d z12 = _mm_unpackhi_pd(z8, z9);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 0)], z11);
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 0)], z12);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 1)], z13);
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 1)], z14);
        }
    }
}
