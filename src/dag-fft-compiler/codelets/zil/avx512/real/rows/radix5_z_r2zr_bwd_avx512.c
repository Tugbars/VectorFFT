/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix5_z_r2zr_bwd_avx512 - the backward DFT from a half spectrum to 5 real points, of each row
 * of a batch.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   Each of `count` rows is one whole real transform. The bins 0..2 of row k are
 *   zin[2*(k*Ls + p)], and its 5 real values go to zout[k*OLs + j], j = 0..4. The arithmetic is
 *   real throughout, and the imaginary part of the bin 0 is never read. Not normalized: forward
 *   and then backward gives 5 times the input. A lane is a row. In place is legal, with zout =
 *   zin and OLs = 2*Ls.
 *   No twiddle table: tw_re, tw_im, Gs and OGs are not used.
 *   Any count of at least 1. The main loop takes 8 rows for each iteration, then four at 256
 *   bits; the rows that are left run two at a time in 128-bit vectors, and a single last row runs
 *   in both lanes.
 *
 * Figures, one iteration of the main loop: 8 rows
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             14: 4 add/sub, 2 mul, 8 fused multiply-add, 0 sign flips
 *   shuffles               35
 *   loads / stores         12 / 24
 *   values alive at once   8 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 5 --cil-r2zr --cil-bwd --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m512d _ZW0_c = { 1.9021130325903071, 1.9021130325903071, 1.9021130325903071, 1.9021130325903071, 1.9021130325903071, 1.9021130325903071, 1.9021130325903071, 1.9021130325903071 };
static const __m512d _ZW0_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m512d _ZW1_c = { 1.1755705045849465, 1.1755705045849465, 1.1755705045849465, 1.1755705045849465, 1.1755705045849465, 1.1755705045849465, 1.1755705045849465, 1.1755705045849465 };
static const __m512d _ZW1_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m256d _ZW2_c = { 1.9021130325903071, 1.9021130325903071, 1.9021130325903071, 1.9021130325903071 };
static const __m256d _ZW2_s = { -0, 0, -0, 0 };
static const __m256d _ZW3_c = { 1.1755705045849465, 1.1755705045849465, 1.1755705045849465, 1.1755705045849465 };
static const __m256d _ZW3_s = { -0, 0, -0, 0 };
static const __m128d _ZW4_c = { 1.9021130325903071, 1.9021130325903071 };
static const __m128d _ZW4_s = { -0, 0 };
static const __m128d _ZW5_c = { 1.1755705045849465, 1.1755705045849465 };
static const __m128d _ZW5_s = { -0, 0 };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix5_z_r2zr_bwd_avx512(
    const double *            zin,
    const double *            zin_unused,
    double       *            zout,
    double       *            zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_re; (void)tw_im; (void)Gs; (void)OGs;
    size_t k = 0;
    for (; k + 8 <= count; k += 8) {
        { /* eight rows */
        const __m512d z0 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(&zin[2*(((size_t)k + 2)*Ls + 0)], &zin[2*((size_t)k*Ls + 0)])), _mm256_loadu2_m128d(&zin[2*(((size_t)k + 6)*Ls + 0)], &zin[2*(((size_t)k + 4)*Ls + 0)]), 1);
        const __m512d z1 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(&zin[2*(((size_t)k + 3)*Ls + 0)], &zin[2*(((size_t)k + 1)*Ls + 0)])), _mm256_loadu2_m128d(&zin[2*(((size_t)k + 7)*Ls + 0)], &zin[2*(((size_t)k + 5)*Ls + 0)]), 1);
        const __m512d z3 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(&zin[2*(((size_t)k + 2)*Ls + 1)], &zin[2*((size_t)k*Ls + 1)])), _mm256_loadu2_m128d(&zin[2*(((size_t)k + 6)*Ls + 1)], &zin[2*(((size_t)k + 4)*Ls + 1)]), 1);
        const __m512d z4 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(&zin[2*(((size_t)k + 3)*Ls + 1)], &zin[2*(((size_t)k + 1)*Ls + 1)])), _mm256_loadu2_m128d(&zin[2*(((size_t)k + 7)*Ls + 1)], &zin[2*(((size_t)k + 5)*Ls + 1)]), 1);
        const __m512d z7 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(&zin[2*(((size_t)k + 2)*Ls + 2)], &zin[2*((size_t)k*Ls + 2)])), _mm256_loadu2_m128d(&zin[2*(((size_t)k + 6)*Ls + 2)], &zin[2*(((size_t)k + 4)*Ls + 2)]), 1);
        const __m512d z8 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(&zin[2*(((size_t)k + 3)*Ls + 2)], &zin[2*(((size_t)k + 1)*Ls + 2)])), _mm256_loadu2_m128d(&zin[2*(((size_t)k + 7)*Ls + 2)], &zin[2*(((size_t)k + 5)*Ls + 2)]), 1);
        const __m512d z2 = _mm512_unpacklo_pd(z0, z1);
        const __m512d z5 = _mm512_unpacklo_pd(z3, z4);
        const __m512d z6 = _mm512_unpackhi_pd(z3, z4);
        const __m512d z14 = _mm512_mul_pd(_ZW0_c, z6);
        const __m512d z20 = _mm512_mul_pd(_ZW1_c, z6);
        const __m512d z13 = _mm512_fmadd_pd(_mm512_set1_pd(0.6180339887498949), z5, z2);
        const __m512d z19 = _mm512_fmadd_pd(_mm512_set1_pd(-1.6180339887498947), z5, z2);
        const __m512d z11 = _mm512_fmadd_pd(_mm512_set1_pd(2), z5, z2);
        const __m512d z9 = _mm512_unpacklo_pd(z7, z8);
        const __m512d z10 = _mm512_unpackhi_pd(z7, z8);
        const __m512d z15 = _mm512_fmadd_pd(_mm512_set1_pd(-1.6180339887498947), z9, z13);
        const __m512d z16 = _mm512_fmadd_pd(_mm512_set1_pd(1.1755705045849465), z10, z14);
        const __m512d z21 = _mm512_fmadd_pd(_mm512_set1_pd(0.61803398874989446), z9, z19);
        const __m512d z22 = _mm512_fmadd_pd(_mm512_set1_pd(-1.9021130325903073), z10, z20);
        const __m512d z12 = _mm512_fmadd_pd(_mm512_set1_pd(2), z9, z11);
        const __m512d z17 = _mm512_sub_pd(z15, z16);
        const __m512d z25 = _mm512_unpacklo_pd(z12, z17);
        const __m512d z26 = _mm512_unpackhi_pd(z12, z17);
        const __m512d z18 = _mm512_add_pd(z15, z16);
        const __m512d z23 = _mm512_sub_pd(z21, z22);
        const __m512d z24 = _mm512_add_pd(z21, z22);
        const __m512d z27 = _mm512_unpacklo_pd(z23, z24);
        const __m512d z28 = _mm512_unpackhi_pd(z23, z24);
        const __m512d z29 = _mm512_unpacklo_pd(z24, z18);
        const __m512d z30 = _mm512_unpackhi_pd(z24, z18);
        _mm_storeu_pd(&zout[(size_t)k*OLs + 0], _mm512_castpd512_pd128(z25));
        _mm_storeu_pd(&zout[((size_t)k + 1)*OLs + 0], _mm512_castpd512_pd128(z26));
        _mm_storeu_pd(&zout[((size_t)k + 2)*OLs + 0], _mm512_extractf64x2_pd(z25, 1));
        _mm_storeu_pd(&zout[((size_t)k + 3)*OLs + 0], _mm512_extractf64x2_pd(z26, 1));
        _mm_storeu_pd(&zout[((size_t)k + 4)*OLs + 0], _mm512_extractf64x2_pd(z25, 2));
        _mm_storeu_pd(&zout[((size_t)k + 5)*OLs + 0], _mm512_extractf64x2_pd(z26, 2));
        _mm_storeu_pd(&zout[((size_t)k + 6)*OLs + 0], _mm512_extractf64x2_pd(z25, 3));
        _mm_storeu_pd(&zout[((size_t)k + 7)*OLs + 0], _mm512_extractf64x2_pd(z26, 3));
        _mm_storeu_pd(&zout[(size_t)k*OLs + 2], _mm512_castpd512_pd128(z27));
        _mm_storeu_pd(&zout[((size_t)k + 1)*OLs + 2], _mm512_castpd512_pd128(z28));
        _mm_storeu_pd(&zout[((size_t)k + 2)*OLs + 2], _mm512_extractf64x2_pd(z27, 1));
        _mm_storeu_pd(&zout[((size_t)k + 3)*OLs + 2], _mm512_extractf64x2_pd(z28, 1));
        _mm_storeu_pd(&zout[((size_t)k + 4)*OLs + 2], _mm512_extractf64x2_pd(z27, 2));
        _mm_storeu_pd(&zout[((size_t)k + 5)*OLs + 2], _mm512_extractf64x2_pd(z28, 2));
        _mm_storeu_pd(&zout[((size_t)k + 6)*OLs + 2], _mm512_extractf64x2_pd(z27, 3));
        _mm_storeu_pd(&zout[((size_t)k + 7)*OLs + 2], _mm512_extractf64x2_pd(z28, 3));
        _mm_storeu_pd(&zout[(size_t)k*OLs + 3], _mm512_castpd512_pd128(z29));
        _mm_storeu_pd(&zout[((size_t)k + 1)*OLs + 3], _mm512_castpd512_pd128(z30));
        _mm_storeu_pd(&zout[((size_t)k + 2)*OLs + 3], _mm512_extractf64x2_pd(z29, 1));
        _mm_storeu_pd(&zout[((size_t)k + 3)*OLs + 3], _mm512_extractf64x2_pd(z30, 1));
        _mm_storeu_pd(&zout[((size_t)k + 4)*OLs + 3], _mm512_extractf64x2_pd(z29, 2));
        _mm_storeu_pd(&zout[((size_t)k + 5)*OLs + 3], _mm512_extractf64x2_pd(z30, 2));
        _mm_storeu_pd(&zout[((size_t)k + 6)*OLs + 3], _mm512_extractf64x2_pd(z29, 3));
        _mm_storeu_pd(&zout[((size_t)k + 7)*OLs + 3], _mm512_extractf64x2_pd(z30, 3));
        }
    }
    if (k + 4 <= count) {  /* four rows at 256 bits */
        { /* four rows at 256 bits */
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
        const __m256d z18 = _mm256_mul_pd(_ZW2_c, z10);
        const __m256d z24 = _mm256_mul_pd(_ZW3_c, z10);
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
        k += 4;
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
        const __m128d z14 = _mm_mul_pd(_ZW4_c, z6);
        const __m128d z20 = _mm_mul_pd(_ZW5_c, z6);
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
