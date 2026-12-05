/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix6_z_r2z_fwd_avx512 - the forward DFT of 6 real points down each column, stored as a packed
 * half spectrum.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` real columns k: the forward DFT of the 6 real values zin[l*Ls + k], l =
 *   0..5 (real numbers, so no factor 2 in the address), in real arithmetic throughout. Only the
 *   half of the spectrum that a real input does not repeat is stored, at zout[2*(k*OLs + p)]:
 *   slot 0 holds the two real bins X[0] and X[3] as one pair, and slot p, for p = 1..2, holds
 *   X[p].
 *   No twiddle table: tw_re, tw_im, Gs and OGs are not used.
 *   `count` is a multiple of 2. The main loop takes 8 columns for each iteration, then four at
 *   256 bits; two columns that are left run in 128-bit vectors.
 *
 * Figures, one iteration of the main loop: 8 real columns
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             20: 12 add/sub, 4 mul, 4 fused multiply-add, 0 sign flips
 *   shuffles               24
 *   loads / stores         6 / 24
 *   values alive at once   9 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 6 --cil-r2z --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m512d _ZW0_c = { -0.86602540378443871, -0.86602540378443871, -0.86602540378443871, -0.86602540378443871, -0.86602540378443871, -0.86602540378443871, -0.86602540378443871, -0.86602540378443871 };
static const __m512d _ZW0_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m512d _ZW1_c = { 0.8660254037844386, 0.8660254037844386, 0.8660254037844386, 0.8660254037844386, 0.8660254037844386, 0.8660254037844386, 0.8660254037844386, 0.8660254037844386 };
static const __m512d _ZW1_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m512d _ZW2_c = { 0.50000000000000011, 0.50000000000000011, 0.50000000000000011, 0.50000000000000011, 0.50000000000000011, 0.50000000000000011, 0.50000000000000011, 0.50000000000000011 };
static const __m512d _ZW2_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m256d _ZW3_c = { -0.86602540378443871, -0.86602540378443871, -0.86602540378443871, -0.86602540378443871 };
static const __m256d _ZW3_s = { -0, 0, -0, 0 };
static const __m256d _ZW4_c = { 0.8660254037844386, 0.8660254037844386, 0.8660254037844386, 0.8660254037844386 };
static const __m256d _ZW4_s = { -0, 0, -0, 0 };
static const __m256d _ZW5_c = { 0.50000000000000011, 0.50000000000000011, 0.50000000000000011, 0.50000000000000011 };
static const __m256d _ZW5_s = { -0, 0, -0, 0 };
static const __m128d _ZW6_c = { -0.86602540378443871, -0.86602540378443871 };
static const __m128d _ZW6_s = { -0, 0 };
static const __m128d _ZW7_c = { 0.8660254037844386, 0.8660254037844386 };
static const __m128d _ZW7_s = { -0, 0 };
static const __m128d _ZW8_c = { 0.50000000000000011, 0.50000000000000011 };
static const __m128d _ZW8_s = { -0, 0 };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix6_z_r2z_fwd_avx512(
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
        const __m512d z4 = _mm512_loadu_pd(&zin[(size_t)4*Ls + k]);
        const __m512d z5 = _mm512_loadu_pd(&zin[(size_t)5*Ls + k]);
        const __m512d z6 = _mm512_add_pd(z2, z4);
        const __m512d z7 = _mm512_sub_pd(z2, z4);
        const __m512d z8 = _mm512_add_pd(z0, z6);
        const __m512d z9 = _mm512_fmadd_pd(_mm512_set1_pd(-0.49999999999999978), z6, z0);
        const __m512d z10 = _mm512_mul_pd(_ZW0_c, z7);
        const __m512d z12 = _mm512_sub_pd(z3, z5);
        const __m512d z11 = _mm512_add_pd(z3, z5);
        const __m512d z15 = _mm512_mul_pd(_ZW0_c, z12);
        const __m512d z14 = _mm512_fmadd_pd(_mm512_set1_pd(-0.49999999999999978), z11, z1);
        const __m512d z18 = _mm512_mul_pd(_ZW1_c, z15);
        const __m512d z20 = _mm512_mul_pd(_ZW2_c, z15);
        const __m512d z13 = _mm512_add_pd(z1, z11);
        const __m512d z19 = _mm512_fmadd_pd(_mm512_set1_pd(0.50000000000000011), z14, z18);
        const __m512d z21 = _mm512_fmadd_pd(_mm512_set1_pd(-0.8660254037844386), z14, z20);
        const __m512d z16 = _mm512_add_pd(z8, z13);
        const __m512d z17 = _mm512_sub_pd(z8, z13);
        const __m512d z26 = _mm512_unpacklo_pd(z16, z17);
        const __m512d z27 = _mm512_unpackhi_pd(z16, z17);
        const __m512d z22 = _mm512_add_pd(z10, z21);
        const __m512d z23 = _mm512_add_pd(z9, z19);
        const __m512d z28 = _mm512_unpacklo_pd(z23, z22);
        const __m512d z29 = _mm512_unpackhi_pd(z23, z22);
        const __m512d z24 = _mm512_sub_pd(z21, z10);
        const __m512d z25 = _mm512_sub_pd(z9, z19);
        const __m512d z30 = _mm512_unpacklo_pd(z25, z24);
        const __m512d z31 = _mm512_unpackhi_pd(z25, z24);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 0)], _mm512_castpd512_pd128(z26));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 0)], _mm512_castpd512_pd128(z27));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 0)], _mm512_extractf64x2_pd(z26, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 0)], _mm512_extractf64x2_pd(z27, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 4)*OLs + 0)], _mm512_extractf64x2_pd(z26, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 5)*OLs + 0)], _mm512_extractf64x2_pd(z27, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 6)*OLs + 0)], _mm512_extractf64x2_pd(z26, 3));
        _mm_storeu_pd(&zout[2*(((size_t)k + 7)*OLs + 0)], _mm512_extractf64x2_pd(z27, 3));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 1)], _mm512_castpd512_pd128(z28));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 1)], _mm512_castpd512_pd128(z29));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 1)], _mm512_extractf64x2_pd(z28, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 1)], _mm512_extractf64x2_pd(z29, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 4)*OLs + 1)], _mm512_extractf64x2_pd(z28, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 5)*OLs + 1)], _mm512_extractf64x2_pd(z29, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 6)*OLs + 1)], _mm512_extractf64x2_pd(z28, 3));
        _mm_storeu_pd(&zout[2*(((size_t)k + 7)*OLs + 1)], _mm512_extractf64x2_pd(z29, 3));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 2)], _mm512_castpd512_pd128(z30));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 2)], _mm512_castpd512_pd128(z31));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 2)], _mm512_extractf64x2_pd(z30, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 2)], _mm512_extractf64x2_pd(z31, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 4)*OLs + 2)], _mm512_extractf64x2_pd(z30, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 5)*OLs + 2)], _mm512_extractf64x2_pd(z31, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 6)*OLs + 2)], _mm512_extractf64x2_pd(z30, 3));
        _mm_storeu_pd(&zout[2*(((size_t)k + 7)*OLs + 2)], _mm512_extractf64x2_pd(z31, 3));
        }
    }
    if (k + 4 <= count) {  /* four columns at 256 bits */
        { /* four real columns at 256 bits */
        const __m256d z0 = _mm256_loadu_pd(&zin[(size_t)0*Ls + k]);
        const __m256d z1 = _mm256_loadu_pd(&zin[(size_t)1*Ls + k]);
        const __m256d z2 = _mm256_loadu_pd(&zin[(size_t)2*Ls + k]);
        const __m256d z3 = _mm256_loadu_pd(&zin[(size_t)3*Ls + k]);
        const __m256d z4 = _mm256_loadu_pd(&zin[(size_t)4*Ls + k]);
        const __m256d z5 = _mm256_loadu_pd(&zin[(size_t)5*Ls + k]);
        const __m256d z6 = _mm256_add_pd(z2, z4);
        const __m256d z7 = _mm256_sub_pd(z2, z4);
        const __m256d z8 = _mm256_add_pd(z0, z6);
        const __m256d z9 = _mm256_fmadd_pd(_mm256_set1_pd(-0.49999999999999978), z6, z0);
        const __m256d z10 = _mm256_mul_pd(_ZW3_c, z7);
        const __m256d z12 = _mm256_sub_pd(z3, z5);
        const __m256d z11 = _mm256_add_pd(z3, z5);
        const __m256d z15 = _mm256_mul_pd(_ZW3_c, z12);
        const __m256d z14 = _mm256_fmadd_pd(_mm256_set1_pd(-0.49999999999999978), z11, z1);
        const __m256d z18 = _mm256_mul_pd(_ZW4_c, z15);
        const __m256d z20 = _mm256_mul_pd(_ZW5_c, z15);
        const __m256d z13 = _mm256_add_pd(z1, z11);
        const __m256d z19 = _mm256_fmadd_pd(_mm256_set1_pd(0.50000000000000011), z14, z18);
        const __m256d z21 = _mm256_fmadd_pd(_mm256_set1_pd(-0.8660254037844386), z14, z20);
        const __m256d z16 = _mm256_add_pd(z8, z13);
        const __m256d z17 = _mm256_sub_pd(z8, z13);
        const __m256d z22 = _mm256_add_pd(z10, z21);
        const __m256d z23 = _mm256_add_pd(z9, z19);
        const __m256d z24 = _mm256_sub_pd(z21, z10);
        const __m256d z25 = _mm256_sub_pd(z9, z19);
        const __m256d z34 = _mm256_unpacklo_pd(z25, z24);
        const __m256d z35 = _mm256_unpackhi_pd(z25, z24);
        const __m256d z26 = _mm256_unpacklo_pd(z16, z17);
        const __m256d z27 = _mm256_unpackhi_pd(z16, z17);
        const __m256d z28 = _mm256_unpacklo_pd(z23, z22);
        const __m256d z30 = _mm256_permute2f128_pd(z26, z28, 0x20);
        const __m256d z31 = _mm256_permute2f128_pd(z26, z28, 0x31);
        const __m256d z29 = _mm256_unpackhi_pd(z23, z22);
        const __m256d z32 = _mm256_permute2f128_pd(z27, z29, 0x20);
        const __m256d z33 = _mm256_permute2f128_pd(z27, z29, 0x31);
        _mm256_storeu_pd(&zout[2*((size_t)k*OLs + 0)], z30);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 0)], z32);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 0)], z31);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 0)], z33);
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 2)], _mm256_extractf128_pd(z35, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 2)], _mm256_castpd256_pd128(z35));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 2)], _mm256_extractf128_pd(z34, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 2)], _mm256_castpd256_pd128(z34));
        }
        k += 4;
    }
    if (k < count) {  /* two columns at VEX-128 */
        { /* the two-column remainder at VEX-128 */
        const __m128d z0 = _mm_loadu_pd(&zin[(size_t)0*Ls + k]);
        const __m128d z1 = _mm_loadu_pd(&zin[(size_t)1*Ls + k]);
        const __m128d z2 = _mm_loadu_pd(&zin[(size_t)2*Ls + k]);
        const __m128d z3 = _mm_loadu_pd(&zin[(size_t)3*Ls + k]);
        const __m128d z4 = _mm_loadu_pd(&zin[(size_t)4*Ls + k]);
        const __m128d z5 = _mm_loadu_pd(&zin[(size_t)5*Ls + k]);
        const __m128d z6 = _mm_add_pd(z2, z4);
        const __m128d z7 = _mm_sub_pd(z2, z4);
        const __m128d z8 = _mm_add_pd(z0, z6);
        const __m128d z9 = _mm_fmadd_pd(_mm_set1_pd(-0.49999999999999978), z6, z0);
        const __m128d z10 = _mm_mul_pd(_ZW6_c, z7);
        const __m128d z12 = _mm_sub_pd(z3, z5);
        const __m128d z11 = _mm_add_pd(z3, z5);
        const __m128d z15 = _mm_mul_pd(_ZW6_c, z12);
        const __m128d z14 = _mm_fmadd_pd(_mm_set1_pd(-0.49999999999999978), z11, z1);
        const __m128d z18 = _mm_mul_pd(_ZW7_c, z15);
        const __m128d z20 = _mm_mul_pd(_ZW8_c, z15);
        const __m128d z13 = _mm_add_pd(z1, z11);
        const __m128d z19 = _mm_fmadd_pd(_mm_set1_pd(0.50000000000000011), z14, z18);
        const __m128d z21 = _mm_fmadd_pd(_mm_set1_pd(-0.8660254037844386), z14, z20);
        const __m128d z16 = _mm_add_pd(z8, z13);
        const __m128d z17 = _mm_sub_pd(z8, z13);
        const __m128d z26 = _mm_unpacklo_pd(z16, z17);
        const __m128d z27 = _mm_unpackhi_pd(z16, z17);
        const __m128d z22 = _mm_add_pd(z10, z21);
        const __m128d z23 = _mm_add_pd(z9, z19);
        const __m128d z28 = _mm_unpacklo_pd(z23, z22);
        const __m128d z29 = _mm_unpackhi_pd(z23, z22);
        const __m128d z24 = _mm_sub_pd(z21, z10);
        const __m128d z25 = _mm_sub_pd(z9, z19);
        const __m128d z30 = _mm_unpacklo_pd(z25, z24);
        const __m128d z31 = _mm_unpackhi_pd(z25, z24);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 0)], z26);
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 0)], z27);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 1)], z28);
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 1)], z29);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 2)], z30);
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 2)], z31);
        }
    }
}
