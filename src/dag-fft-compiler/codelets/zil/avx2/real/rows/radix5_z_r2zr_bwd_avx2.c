/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix5_z_r2zr_bwd_avx2 - the backward DFT from a half spectrum to 5 real points, of each row of
 * a batch.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   Each of `count` rows is one whole real transform. The bins 0..2 of row k are
 *   zin[2*(k*Ls + p)], and its 5 real values go to zout[k*OLs + j], j = 0..4. The arithmetic is
 *   real throughout, and the imaginary part of the bin 0 is never read. Not normalized: forward
 *   and then backward gives 5 times the input. A lane is a row. In place is legal, with zout =
 *   zin and OLs = 2*Ls.
 *   No twiddle table: tw_re, tw_im, Gs and OGs are not used.
 *   Any count of at least 1. The main loop takes 4 rows for each iteration; the rows that are
 *   left run two at a time in 128-bit vectors, and a single last row runs in both lanes.
 *
 * Figures, one iteration of the main loop: 4 rows
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             14: 4 add/sub, 2 mul, 8 fused multiply-add, 0 sign flips
 *   shuffles               25
 *   loads / stores         6 / 8
 *   values alive at once   10 at most, in the order written
 *   stack, GCC 16.2 -O3    7 stores, 7 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 5 --cil-r2zr --cil-bwd --isa avx2 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m256d _ZW0_c = { 1.9021130325903071, 1.9021130325903071, 1.9021130325903071, 1.9021130325903071 };
static const __m256d _ZW0_s = { -0, 0, -0, 0 };
static const __m256d _ZW1_c = { 1.1755705045849465, 1.1755705045849465, 1.1755705045849465, 1.1755705045849465 };
static const __m256d _ZW1_s = { -0, 0, -0, 0 };
static const __m128d _ZW2_c = { 1.9021130325903071, 1.9021130325903071 };
static const __m128d _ZW2_s = { -0, 0 };
static const __m128d _ZW3_c = { 1.1755705045849465, 1.1755705045849465 };
static const __m128d _ZW3_s = { -0, 0 };

__attribute__((target("avx2,fma")))
void radix5_z_r2zr_bwd_avx2(
    const double *            zin,
    const double *            zin_unused,
    double       *            zout,
    double       *            zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_re; (void)tw_im; (void)Gs; (void)OGs;
    size_t k = 0;
    for (; k + 4 <= count; k += 4) {
        { /* four rows */
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)k*Ls + 0)]);
        const __m256d z1 = _mm256_loadu_pd(&zin[2*(((size_t)k + 1)*Ls + 0)]);
        const __m256d z2 = _mm256_loadu_pd(&zin[2*(((size_t)k + 2)*Ls + 0)]);
        const __m256d z3 = _mm256_loadu_pd(&zin[2*(((size_t)k + 3)*Ls + 0)]);
        const __m256d z11 = _mm256_loadu2_m128d(&zin[2*(((size_t)k + 2)*Ls + 2)], &zin[2*((size_t)k*Ls + 2)]);
        const __m256d z12 = _mm256_loadu2_m128d(&zin[2*(((size_t)k + 3)*Ls + 2)], &zin[2*(((size_t)k + 1)*Ls + 2)]);
        const __m256d z4 = _mm256_permute2f128_pd(z0, z2, 0x20);
        const __m256d z6 = _mm256_permute2f128_pd(z0, z2, 0x31);
        const __m256d z5 = _mm256_permute2f128_pd(z1, z3, 0x20);
        const __m256d z7 = _mm256_permute2f128_pd(z1, z3, 0x31);
        const __m256d z8 = _mm256_unpacklo_pd(z4, z5);
        const __m256d z9 = _mm256_unpacklo_pd(z6, z7);
        const __m256d z10 = _mm256_unpackhi_pd(z6, z7);
        const __m256d z18 = _mm256_mul_pd(_ZW0_c, z10);
        const __m256d z24 = _mm256_mul_pd(_ZW1_c, z10);
        const __m256d z17 = _mm256_fmadd_pd(_mm256_set1_pd(0.6180339887498949), z9, z8);
        const __m256d z23 = _mm256_fmadd_pd(_mm256_set1_pd(-1.6180339887498947), z9, z8);
        const __m256d z15 = _mm256_fmadd_pd(_mm256_set1_pd(2), z9, z8);
        const __m256d z13 = _mm256_unpacklo_pd(z11, z12);
        const __m256d z14 = _mm256_unpackhi_pd(z11, z12);
        const __m256d z20 = _mm256_fmadd_pd(_mm256_set1_pd(1.1755705045849465), z14, z18);
        const __m256d z26 = _mm256_fmadd_pd(_mm256_set1_pd(-1.9021130325903073), z14, z24);
        const __m256d z19 = _mm256_fmadd_pd(_mm256_set1_pd(-1.6180339887498947), z13, z17);
        const __m256d z25 = _mm256_fmadd_pd(_mm256_set1_pd(0.61803398874989446), z13, z23);
        const __m256d z16 = _mm256_fmadd_pd(_mm256_set1_pd(2), z13, z15);
        const __m256d z21 = _mm256_sub_pd(z19, z20);
        const __m256d z22 = _mm256_add_pd(z19, z20);
        const __m256d z27 = _mm256_sub_pd(z25, z26);
        const __m256d z28 = _mm256_add_pd(z25, z26);
        const __m256d z29 = _mm256_unpacklo_pd(z16, z21);
        const __m256d z30 = _mm256_unpackhi_pd(z16, z21);
        const __m256d z31 = _mm256_unpacklo_pd(z27, z28);
        const __m256d z34 = _mm256_permute2f128_pd(z29, z31, 0x31);
        const __m256d z36 = _mm256_permute2f128_pd(z29, z31, 0x20);
        const __m256d z32 = _mm256_unpackhi_pd(z27, z28);
        const __m256d z33 = _mm256_permute2f128_pd(z30, z32, 0x31);
        const __m256d z35 = _mm256_permute2f128_pd(z30, z32, 0x20);
        const __m256d z37 = _mm256_unpacklo_pd(z21, z27);
        const __m256d z38 = _mm256_unpackhi_pd(z21, z27);
        const __m256d z39 = _mm256_unpacklo_pd(z28, z22);
        const __m256d z42 = _mm256_permute2f128_pd(z37, z39, 0x31);
        const __m256d z44 = _mm256_permute2f128_pd(z37, z39, 0x20);
        const __m256d z40 = _mm256_unpackhi_pd(z28, z22);
        const __m256d z41 = _mm256_permute2f128_pd(z38, z40, 0x31);
        const __m256d z43 = _mm256_permute2f128_pd(z38, z40, 0x20);
        _mm256_storeu_pd(&zout[(size_t)k*OLs + 0], z36);
        _mm256_storeu_pd(&zout[((size_t)k + 1)*OLs + 0], z35);
        _mm256_storeu_pd(&zout[((size_t)k + 2)*OLs + 0], z34);
        _mm256_storeu_pd(&zout[((size_t)k + 3)*OLs + 0], z33);
        _mm256_storeu_pd(&zout[(size_t)k*OLs + 1], z44);
        _mm256_storeu_pd(&zout[((size_t)k + 1)*OLs + 1], z43);
        _mm256_storeu_pd(&zout[((size_t)k + 2)*OLs + 1], z42);
        _mm256_storeu_pd(&zout[((size_t)k + 3)*OLs + 1], z41);
        }
    }
    while (k < count) {  /* two rows at VEX-128 */
        const size_t k1 = k + 1 < count ? k + 1 : k;  /* a lone last row: both lanes on it */
        const double *x0 = &zin[2*((size_t)k*Ls)], *x1 = &zin[2*((size_t)k1*Ls)];
        double *y0 = &zout[(size_t)k*OLs], *y1 = &zout[(size_t)k1*OLs];
        { /* two rows at VEX-128 */
        const __m128d z0 = _mm_loadu_pd(&x0[0]);
        const __m128d z1 = _mm_loadu_pd(&x1[0]);
        const __m128d z3 = _mm_loadu_pd(&x0[2]);
        const __m128d z4 = _mm_loadu_pd(&x1[2]);
        const __m128d z7 = _mm_loadu_pd(&x0[4]);
        const __m128d z8 = _mm_loadu_pd(&x1[4]);
        const __m128d z2 = _mm_unpacklo_pd(z0, z1);
        const __m128d z5 = _mm_unpacklo_pd(z3, z4);
        const __m128d z6 = _mm_unpackhi_pd(z3, z4);
        const __m128d z14 = _mm_mul_pd(_ZW2_c, z6);
        const __m128d z20 = _mm_mul_pd(_ZW3_c, z6);
        const __m128d z13 = _mm_fmadd_pd(_mm_set1_pd(0.6180339887498949), z5, z2);
        const __m128d z19 = _mm_fmadd_pd(_mm_set1_pd(-1.6180339887498947), z5, z2);
        const __m128d z11 = _mm_fmadd_pd(_mm_set1_pd(2), z5, z2);
        const __m128d z9 = _mm_unpacklo_pd(z7, z8);
        const __m128d z10 = _mm_unpackhi_pd(z7, z8);
        const __m128d z15 = _mm_fmadd_pd(_mm_set1_pd(-1.6180339887498947), z9, z13);
        const __m128d z16 = _mm_fmadd_pd(_mm_set1_pd(1.1755705045849465), z10, z14);
        const __m128d z21 = _mm_fmadd_pd(_mm_set1_pd(0.61803398874989446), z9, z19);
        const __m128d z22 = _mm_fmadd_pd(_mm_set1_pd(-1.9021130325903073), z10, z20);
        const __m128d z12 = _mm_fmadd_pd(_mm_set1_pd(2), z9, z11);
        const __m128d z17 = _mm_sub_pd(z15, z16);
        const __m128d z25 = _mm_unpacklo_pd(z12, z17);
        const __m128d z26 = _mm_unpackhi_pd(z12, z17);
        const __m128d z18 = _mm_add_pd(z15, z16);
        const __m128d z23 = _mm_sub_pd(z21, z22);
        const __m128d z24 = _mm_add_pd(z21, z22);
        const __m128d z27 = _mm_unpacklo_pd(z23, z24);
        const __m128d z28 = _mm_unpackhi_pd(z23, z24);
        const __m128d z29 = _mm_unpacklo_pd(z24, z18);
        const __m128d z30 = _mm_unpackhi_pd(z24, z18);
        _mm_storeu_pd(&y0[0], z25);
        _mm_storeu_pd(&y1[0], z26);
        _mm_storeu_pd(&y0[2], z27);
        _mm_storeu_pd(&y1[2], z28);
        _mm_storeu_pd(&y0[3], z29);
        _mm_storeu_pd(&y1[3], z30);
        }
        k += 2;
    }
}
