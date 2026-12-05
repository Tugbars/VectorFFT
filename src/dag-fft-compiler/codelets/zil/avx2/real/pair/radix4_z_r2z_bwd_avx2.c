/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix4_z_r2z_bwd_avx2 - the backward DFT from a packed half spectrum to 4 real points down each
 * column.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns k: the input is the half spectrum of the column, stored turned:
 *   slot p is at zin[2*(p*Ls + k)], and slot 0 holds the two real bins X[0] and X[2] as one pair.
 *   The backward real DFT gives the 4 real values zout[l*OLs + k], l = 0..3 (real numbers, so no
 *   factor 2 in the address). Not normalized: forward and then backward gives 4 times the input.
 *   No twiddle table: tw_re, tw_im, Gs and OGs are not used.
 *   `count` is a multiple of 2. The main loop takes 4 columns for each iteration; two columns
 *   that are left run in 128-bit vectors.
 *
 * Figures, one iteration of the main loop: 4 real columns
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             9: 6 add/sub, 2 mul, 0 fused multiply-add, 1 sign flip
 *   shuffles               8
 *   loads / stores         4 / 4
 *   values alive at once   5 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 4 --cil-r2z --cil-bwd --isa avx2 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m256d _ZW0_c = { 2, 2, 2, 2 };
static const __m256d _ZW0_s = { -0, 0, -0, 0 };
static const __m128d _ZW1_c = { 2, 2 };
static const __m128d _ZW1_s = { -0, 0 };

__attribute__((target("avx2,fma")))
void radix4_z_r2z_bwd_avx2(
    const double * __restrict__ zin,
    const double * __restrict__ zin_unused,
    double       * __restrict__ zout,
    double       * __restrict__ zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_re; (void)tw_im; (void)Gs; (void)OGs;
    size_t k = 0;
    for (; k + 4 <= count; k += 4) {
        { /* four real columns */
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)0*Ls + k + 2)]);
        const __m256d z6 = _mm256_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m256d z7 = _mm256_loadu_pd(&zin[2*((size_t)1*Ls + k + 2)]);
        const __m256d z2 = _mm256_permute2f128_pd(z0, z1, 0x20);
        const __m256d z3 = _mm256_permute2f128_pd(z0, z1, 0x31);
        const __m256d z4 = _mm256_unpackhi_pd(z2, z3);
        const __m256d z5 = _mm256_unpacklo_pd(z2, z3);
        const __m256d z12 = _mm256_add_pd(z5, z4);
        const __m256d z13 = _mm256_sub_pd(z5, z4);
        const __m256d z8 = _mm256_permute2f128_pd(z6, z7, 0x20);
        const __m256d z9 = _mm256_permute2f128_pd(z6, z7, 0x31);
        const __m256d z10 = _mm256_unpackhi_pd(z8, z9);
        const __m256d z11 = _mm256_unpacklo_pd(z8, z9);
        const __m256d z14 = _mm256_mul_pd(_ZW0_c, z10);
        const __m256d z15 = _mm256_mul_pd(_ZW0_c, z11);
        const __m256d z17 = _mm256_sub_pd(z12, z15);
        const __m256d z18 = _mm256_add_pd(z12, z15);
        const __m256d z16 = _mm256_xor_pd(z14, _mm256_set1_pd(-0.0));
        const __m256d z19 = _mm256_sub_pd(z13, z16);
        const __m256d z20 = _mm256_add_pd(z13, z16);
        _mm256_storeu_pd(&zout[(size_t)0*OLs + k], z18);
        _mm256_storeu_pd(&zout[(size_t)1*OLs + k], z20);
        _mm256_storeu_pd(&zout[(size_t)2*OLs + k], z17);
        _mm256_storeu_pd(&zout[(size_t)3*OLs + k], z19);
        }
    }
    if (k < count) {  /* two columns at VEX-128 */
        { /* the two-column remainder at VEX-128 */
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m128d z1 = _mm_loadu_pd(&zin[2*((size_t)0*Ls + k + 1)]);
        const __m128d z4 = _mm_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m128d z5 = _mm_loadu_pd(&zin[2*((size_t)1*Ls + k + 1)]);
        const __m128d z2 = _mm_unpackhi_pd(z0, z1);
        const __m128d z3 = _mm_unpacklo_pd(z0, z1);
        const __m128d z8 = _mm_add_pd(z3, z2);
        const __m128d z9 = _mm_sub_pd(z3, z2);
        const __m128d z6 = _mm_unpackhi_pd(z4, z5);
        const __m128d z7 = _mm_unpacklo_pd(z4, z5);
        const __m128d z10 = _mm_mul_pd(_ZW1_c, z6);
        const __m128d z11 = _mm_mul_pd(_ZW1_c, z7);
        const __m128d z13 = _mm_sub_pd(z8, z11);
        const __m128d z14 = _mm_add_pd(z8, z11);
        const __m128d z12 = _mm_xor_pd(z10, _mm_set1_pd(-0.0));
        const __m128d z15 = _mm_sub_pd(z9, z12);
        const __m128d z16 = _mm_add_pd(z9, z12);
        _mm_storeu_pd(&zout[(size_t)0*OLs + k], z14);
        _mm_storeu_pd(&zout[(size_t)1*OLs + k], z16);
        _mm_storeu_pd(&zout[(size_t)2*OLs + k], z13);
        _mm_storeu_pd(&zout[(size_t)3*OLs + k], z15);
        }
    }
}
