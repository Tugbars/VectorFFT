/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix8_z_r2zr_bwd_avx512 - the backward DFT from a half spectrum to 8 real points, of each row
 * of a batch.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   Each of `count` rows is one whole real transform. The bins 0..4 of row k are
 *   zin[2*(k*Ls + p)], and its 8 real values go to zout[k*OLs + j], j = 0..7. The arithmetic is
 *   real throughout, and the imaginary parts of the bins 0 and 4 are never read. Not normalized:
 *   forward and then backward gives 8 times the input. A lane is a row. In place is legal, with
 *   zout = zin and OLs = 2*Ls.
 *   No twiddle table: tw_re, tw_im, Gs and OGs are not used.
 *   Any count of at least 1. The main loop takes 8 rows for each iteration, then four at 256
 *   bits; the rows that are left run two at a time in 128-bit vectors, and a single last row runs
 *   in both lanes.
 *
 * Figures, one iteration of the main loop: 8 rows
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             31: 18 add/sub, 8 mul, 2 fused multiply-add, 3 sign flips
 *   shuffles               50
 *   loads / stores         12 / 8
 *   values alive at once   14 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 8 --cil-r2zr --cil-bwd --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m512d _ZW0_c = { 0.70710678118654757, 0.70710678118654757, 0.70710678118654757, 0.70710678118654757, 0.70710678118654757, 0.70710678118654757, 0.70710678118654757, 0.70710678118654757 };
static const __m512d _ZW0_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m512d _ZW1_c = { 2, 2, 2, 2, 2, 2, 2, 2 };
static const __m512d _ZW1_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m256d _ZW2_c = { 0.70710678118654757, 0.70710678118654757, 0.70710678118654757, 0.70710678118654757 };
static const __m256d _ZW2_s = { -0, 0, -0, 0 };
static const __m256d _ZW3_c = { 2, 2, 2, 2 };
static const __m256d _ZW3_s = { -0, 0, -0, 0 };
static const __m128d _ZW4_c = { 2, 2 };
static const __m128d _ZW4_s = { -0, 0 };
static const __m128d _ZW5_c = { 0.70710678118654757, 0.70710678118654757 };
static const __m128d _ZW5_s = { -0, 0 };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix8_z_r2zr_bwd_avx512(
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
        const __m512d z0 = _mm512_loadu_pd(&zin[2*((size_t)k*Ls + 0)]);
        const __m512d z1 = _mm512_loadu_pd(&zin[2*(((size_t)k + 1)*Ls + 0)]);
        const __m512d z2 = _mm512_loadu_pd(&zin[2*(((size_t)k + 2)*Ls + 0)]);
        const __m512d z3 = _mm512_loadu_pd(&zin[2*(((size_t)k + 3)*Ls + 0)]);
        const __m512d z4 = _mm512_loadu_pd(&zin[2*(((size_t)k + 4)*Ls + 0)]);
        const __m512d z5 = _mm512_loadu_pd(&zin[2*(((size_t)k + 5)*Ls + 0)]);
        const __m512d z6 = _mm512_loadu_pd(&zin[2*(((size_t)k + 6)*Ls + 0)]);
        const __m512d z7 = _mm512_loadu_pd(&zin[2*(((size_t)k + 7)*Ls + 0)]);
        const __m512d z31 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(&zin[2*(((size_t)k + 2)*Ls + 4)], &zin[2*((size_t)k*Ls + 4)])), _mm256_loadu2_m128d(&zin[2*(((size_t)k + 6)*Ls + 4)], &zin[2*(((size_t)k + 4)*Ls + 4)]), 1);
        const __m512d z32 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(&zin[2*(((size_t)k + 3)*Ls + 4)], &zin[2*(((size_t)k + 1)*Ls + 4)])), _mm256_loadu2_m128d(&zin[2*(((size_t)k + 7)*Ls + 4)], &zin[2*(((size_t)k + 5)*Ls + 4)]), 1);
        const __m512d z9 = _mm512_shuffle_f64x2(z0, z2, 0xDD);
        const __m512d z8 = _mm512_shuffle_f64x2(z0, z2, 0x88);
        const __m512d z17 = _mm512_shuffle_f64x2(z1, z3, 0xDD);
        const __m512d z16 = _mm512_shuffle_f64x2(z1, z3, 0x88);
        const __m512d z11 = _mm512_shuffle_f64x2(z4, z6, 0xDD);
        const __m512d z14 = _mm512_shuffle_f64x2(z9, z11, 0x88);
        const __m512d z15 = _mm512_shuffle_f64x2(z9, z11, 0xDD);
        const __m512d z10 = _mm512_shuffle_f64x2(z4, z6, 0x88);
        const __m512d z13 = _mm512_shuffle_f64x2(z8, z10, 0xDD);
        const __m512d z12 = _mm512_shuffle_f64x2(z8, z10, 0x88);
        const __m512d z19 = _mm512_shuffle_f64x2(z5, z7, 0xDD);
        const __m512d z22 = _mm512_shuffle_f64x2(z17, z19, 0x88);
        const __m512d z23 = _mm512_shuffle_f64x2(z17, z19, 0xDD);
        const __m512d z18 = _mm512_shuffle_f64x2(z5, z7, 0x88);
        const __m512d z26 = _mm512_unpackhi_pd(z14, z22);
        const __m512d z30 = _mm512_unpackhi_pd(z15, z23);
        const __m512d z21 = _mm512_shuffle_f64x2(z16, z18, 0xDD);
        const __m512d z25 = _mm512_unpacklo_pd(z14, z22);
        const __m512d z29 = _mm512_unpacklo_pd(z15, z23);
        const __m512d z39 = _mm512_add_pd(z26, z30);
        const __m512d z20 = _mm512_shuffle_f64x2(z16, z18, 0x88);
        const __m512d z28 = _mm512_unpackhi_pd(z13, z21);
        const __m512d z38 = _mm512_sub_pd(z25, z29);
        const __m512d z40 = _mm512_mul_pd(_ZW0_c, z39);
        const __m512d z24 = _mm512_unpacklo_pd(z12, z20);
        const __m512d z27 = _mm512_unpacklo_pd(z13, z21);
        const __m512d z44 = _mm512_mul_pd(_ZW1_c, z28);
        const __m512d z37 = _mm512_sub_pd(z26, z30);
        const __m512d z42 = _mm512_mul_pd(_ZW0_c, z38);
        const __m512d z41 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654746), z38, z40);
        const __m512d z45 = _mm512_mul_pd(_ZW1_c, z27);
        const __m512d z46 = _mm512_xor_pd(z44, _mm512_set1_pd(-0.0));
        const __m512d z36 = _mm512_add_pd(z25, z29);
        const __m512d z49 = _mm512_mul_pd(_ZW1_c, z37);
        const __m512d z43 = _mm512_fmadd_pd(_mm512_set1_pd(-0.70710678118654746), z39, z42);
        const __m512d z58 = _mm512_mul_pd(_ZW1_c, z41);
        const __m512d z50 = _mm512_mul_pd(_ZW1_c, z36);
        const __m512d z51 = _mm512_xor_pd(z49, _mm512_set1_pd(-0.0));
        const __m512d z59 = _mm512_mul_pd(_ZW1_c, z43);
        const __m512d z60 = _mm512_xor_pd(z58, _mm512_set1_pd(-0.0));
        const __m512d z33 = _mm512_unpacklo_pd(z31, z32);
        const __m512d z34 = _mm512_add_pd(z24, z33);
        const __m512d z35 = _mm512_sub_pd(z24, z33);
        const __m512d z47 = _mm512_add_pd(z34, z45);
        const __m512d z48 = _mm512_sub_pd(z34, z45);
        const __m512d z56 = _mm512_add_pd(z35, z46);
        const __m512d z57 = _mm512_sub_pd(z35, z46);
        const __m512d z52 = _mm512_sub_pd(z47, z50);
        const __m512d z53 = _mm512_add_pd(z47, z50);
        const __m512d z54 = _mm512_sub_pd(z48, z51);
        const __m512d z55 = _mm512_add_pd(z48, z51);
        const __m512d z61 = _mm512_sub_pd(z56, z59);
        const __m512d z62 = _mm512_add_pd(z56, z59);
        const __m512d z63 = _mm512_sub_pd(z57, z60);
        const __m512d z64 = _mm512_add_pd(z57, z60);
        const __m512d z65 = _mm512_unpacklo_pd(z53, z62);
        const __m512d z66 = _mm512_unpacklo_pd(z55, z64);
        const __m512d z67 = _mm512_unpacklo_pd(z52, z61);
        const __m512d z68 = _mm512_unpacklo_pd(z54, z63);
        const __m512d z69 = _mm512_unpackhi_pd(z53, z62);
        const __m512d z70 = _mm512_unpackhi_pd(z55, z64);
        const __m512d z71 = _mm512_unpackhi_pd(z52, z61);
        const __m512d z72 = _mm512_unpackhi_pd(z54, z63);
        const __m512d z73 = _mm512_shuffle_f64x2(z65, z66, 0x88);
        const __m512d z74 = _mm512_shuffle_f64x2(z65, z66, 0xDD);
        const __m512d z75 = _mm512_shuffle_f64x2(z67, z68, 0x88);
        const __m512d z77 = _mm512_shuffle_f64x2(z73, z75, 0x88);
        const __m512d z78 = _mm512_shuffle_f64x2(z73, z75, 0xDD);
        const __m512d z76 = _mm512_shuffle_f64x2(z67, z68, 0xDD);
        const __m512d z79 = _mm512_shuffle_f64x2(z74, z76, 0x88);
        const __m512d z80 = _mm512_shuffle_f64x2(z74, z76, 0xDD);
        const __m512d z81 = _mm512_shuffle_f64x2(z69, z70, 0x88);
        const __m512d z82 = _mm512_shuffle_f64x2(z69, z70, 0xDD);
        const __m512d z83 = _mm512_shuffle_f64x2(z71, z72, 0x88);
        const __m512d z85 = _mm512_shuffle_f64x2(z81, z83, 0x88);
        const __m512d z86 = _mm512_shuffle_f64x2(z81, z83, 0xDD);
        const __m512d z84 = _mm512_shuffle_f64x2(z71, z72, 0xDD);
        const __m512d z87 = _mm512_shuffle_f64x2(z82, z84, 0x88);
        const __m512d z88 = _mm512_shuffle_f64x2(z82, z84, 0xDD);
        _mm512_storeu_pd(&zout[(size_t)k*OLs + 0], z77);
        _mm512_storeu_pd(&zout[((size_t)k + 1)*OLs + 0], z85);
        _mm512_storeu_pd(&zout[((size_t)k + 2)*OLs + 0], z79);
        _mm512_storeu_pd(&zout[((size_t)k + 3)*OLs + 0], z87);
        _mm512_storeu_pd(&zout[((size_t)k + 4)*OLs + 0], z78);
        _mm512_storeu_pd(&zout[((size_t)k + 5)*OLs + 0], z86);
        _mm512_storeu_pd(&zout[((size_t)k + 6)*OLs + 0], z80);
        _mm512_storeu_pd(&zout[((size_t)k + 7)*OLs + 0], z88);
        }
    }
    if (k + 4 <= count) {  /* four rows at 256 bits */
        { /* four rows at 256 bits */
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)k*Ls + 0)]);
        const __m256d z1 = _mm256_loadu_pd(&zin[2*(((size_t)k + 1)*Ls + 0)]);
        const __m256d z2 = _mm256_loadu_pd(&zin[2*(((size_t)k + 2)*Ls + 0)]);
        const __m256d z3 = _mm256_loadu_pd(&zin[2*(((size_t)k + 3)*Ls + 0)]);
        const __m256d z11 = _mm256_loadu_pd(&zin[2*((size_t)k*Ls + 2)]);
        const __m256d z12 = _mm256_loadu_pd(&zin[2*(((size_t)k + 1)*Ls + 2)]);
        const __m256d z13 = _mm256_loadu_pd(&zin[2*(((size_t)k + 2)*Ls + 2)]);
        const __m256d z14 = _mm256_loadu_pd(&zin[2*(((size_t)k + 3)*Ls + 2)]);
        const __m256d z23 = _mm256_loadu2_m128d(&zin[2*(((size_t)k + 2)*Ls + 4)], &zin[2*((size_t)k*Ls + 4)]);
        const __m256d z24 = _mm256_loadu2_m128d(&zin[2*(((size_t)k + 3)*Ls + 4)], &zin[2*(((size_t)k + 1)*Ls + 4)]);
        const __m256d z6 = _mm256_permute2f128_pd(z0, z2, 0x31);
        const __m256d z4 = _mm256_permute2f128_pd(z0, z2, 0x20);
        const __m256d z7 = _mm256_permute2f128_pd(z1, z3, 0x31);
        const __m256d z10 = _mm256_unpackhi_pd(z6, z7);
        const __m256d z9 = _mm256_unpacklo_pd(z6, z7);
        const __m256d z5 = _mm256_permute2f128_pd(z1, z3, 0x20);
        const __m256d z8 = _mm256_unpacklo_pd(z4, z5);
        const __m256d z17 = _mm256_permute2f128_pd(z11, z13, 0x31);
        const __m256d z15 = _mm256_permute2f128_pd(z11, z13, 0x20);
        const __m256d z18 = _mm256_permute2f128_pd(z12, z14, 0x31);
        const __m256d z22 = _mm256_unpackhi_pd(z17, z18);
        const __m256d z16 = _mm256_permute2f128_pd(z12, z14, 0x20);
        const __m256d z21 = _mm256_unpacklo_pd(z17, z18);
        const __m256d z31 = _mm256_add_pd(z10, z22);
        const __m256d z20 = _mm256_unpackhi_pd(z15, z16);
        const __m256d z30 = _mm256_sub_pd(z9, z21);
        const __m256d z32 = _mm256_mul_pd(_ZW2_c, z31);
        const __m256d z19 = _mm256_unpacklo_pd(z15, z16);
        const __m256d z36 = _mm256_mul_pd(_ZW3_c, z20);
        const __m256d z29 = _mm256_sub_pd(z10, z22);
        const __m256d z34 = _mm256_mul_pd(_ZW2_c, z30);
        const __m256d z33 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654746), z30, z32);
        const __m256d z37 = _mm256_mul_pd(_ZW3_c, z19);
        const __m256d z38 = _mm256_xor_pd(z36, _mm256_set1_pd(-0.0));
        const __m256d z28 = _mm256_add_pd(z9, z21);
        const __m256d z41 = _mm256_mul_pd(_ZW3_c, z29);
        const __m256d z35 = _mm256_fmadd_pd(_mm256_set1_pd(-0.70710678118654746), z31, z34);
        const __m256d z50 = _mm256_mul_pd(_ZW3_c, z33);
        const __m256d z42 = _mm256_mul_pd(_ZW3_c, z28);
        const __m256d z43 = _mm256_xor_pd(z41, _mm256_set1_pd(-0.0));
        const __m256d z51 = _mm256_mul_pd(_ZW3_c, z35);
        const __m256d z52 = _mm256_xor_pd(z50, _mm256_set1_pd(-0.0));
        const __m256d z25 = _mm256_unpacklo_pd(z23, z24);
        const __m256d z26 = _mm256_add_pd(z8, z25);
        const __m256d z27 = _mm256_sub_pd(z8, z25);
        const __m256d z39 = _mm256_add_pd(z26, z37);
        const __m256d z40 = _mm256_sub_pd(z26, z37);
        const __m256d z48 = _mm256_add_pd(z27, z38);
        const __m256d z49 = _mm256_sub_pd(z27, z38);
        const __m256d z44 = _mm256_sub_pd(z39, z42);
        const __m256d z45 = _mm256_add_pd(z39, z42);
        const __m256d z46 = _mm256_sub_pd(z40, z43);
        const __m256d z47 = _mm256_add_pd(z40, z43);
        const __m256d z53 = _mm256_sub_pd(z48, z51);
        const __m256d z54 = _mm256_add_pd(z48, z51);
        const __m256d z55 = _mm256_sub_pd(z49, z52);
        const __m256d z56 = _mm256_add_pd(z49, z52);
        const __m256d z57 = _mm256_unpacklo_pd(z45, z54);
        const __m256d z58 = _mm256_unpackhi_pd(z45, z54);
        const __m256d z59 = _mm256_unpacklo_pd(z47, z56);
        const __m256d z62 = _mm256_permute2f128_pd(z57, z59, 0x31);
        const __m256d z64 = _mm256_permute2f128_pd(z57, z59, 0x20);
        const __m256d z60 = _mm256_unpackhi_pd(z47, z56);
        const __m256d z61 = _mm256_permute2f128_pd(z58, z60, 0x31);
        const __m256d z63 = _mm256_permute2f128_pd(z58, z60, 0x20);
        const __m256d z65 = _mm256_unpacklo_pd(z44, z53);
        const __m256d z66 = _mm256_unpackhi_pd(z44, z53);
        const __m256d z67 = _mm256_unpacklo_pd(z46, z55);
        const __m256d z70 = _mm256_permute2f128_pd(z65, z67, 0x31);
        const __m256d z72 = _mm256_permute2f128_pd(z65, z67, 0x20);
        const __m256d z68 = _mm256_unpackhi_pd(z46, z55);
        const __m256d z69 = _mm256_permute2f128_pd(z66, z68, 0x31);
        const __m256d z71 = _mm256_permute2f128_pd(z66, z68, 0x20);
        _mm256_storeu_pd(&zout[(size_t)k*OLs + 0], z64);
        _mm256_storeu_pd(&zout[((size_t)k + 1)*OLs + 0], z63);
        _mm256_storeu_pd(&zout[((size_t)k + 2)*OLs + 0], z62);
        _mm256_storeu_pd(&zout[((size_t)k + 3)*OLs + 0], z61);
        _mm256_storeu_pd(&zout[(size_t)k*OLs + 4], z72);
        _mm256_storeu_pd(&zout[((size_t)k + 1)*OLs + 4], z71);
        _mm256_storeu_pd(&zout[((size_t)k + 2)*OLs + 4], z70);
        _mm256_storeu_pd(&zout[((size_t)k + 3)*OLs + 4], z69);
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
        const __m128d z11 = _mm_loadu_pd(&x0[6]);
        const __m128d z12 = _mm_loadu_pd(&x1[6]);
        const __m128d z15 = _mm_loadu_pd(&x0[8]);
        const __m128d z16 = _mm_loadu_pd(&x1[8]);
        const __m128d z2 = _mm_unpacklo_pd(z0, z1);
        const __m128d z6 = _mm_unpackhi_pd(z3, z4);
        const __m128d z5 = _mm_unpacklo_pd(z3, z4);
        const __m128d z10 = _mm_unpackhi_pd(z7, z8);
        const __m128d z9 = _mm_unpacklo_pd(z7, z8);
        const __m128d z28 = _mm_mul_pd(_ZW4_c, z10);
        const __m128d z29 = _mm_mul_pd(_ZW4_c, z9);
        const __m128d z30 = _mm_xor_pd(z28, _mm_set1_pd(-0.0));
        const __m128d z14 = _mm_unpackhi_pd(z11, z12);
        const __m128d z13 = _mm_unpacklo_pd(z11, z12);
        const __m128d z23 = _mm_add_pd(z6, z14);
        const __m128d z22 = _mm_sub_pd(z5, z13);
        const __m128d z24 = _mm_mul_pd(_ZW5_c, z23);
        const __m128d z21 = _mm_sub_pd(z6, z14);
        const __m128d z26 = _mm_mul_pd(_ZW5_c, z22);
        const __m128d z25 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654746), z22, z24);
        const __m128d z20 = _mm_add_pd(z5, z13);
        const __m128d z33 = _mm_mul_pd(_ZW4_c, z21);
        const __m128d z27 = _mm_fmadd_pd(_mm_set1_pd(-0.70710678118654746), z23, z26);
        const __m128d z42 = _mm_mul_pd(_ZW4_c, z25);
        const __m128d z34 = _mm_mul_pd(_ZW4_c, z20);
        const __m128d z35 = _mm_xor_pd(z33, _mm_set1_pd(-0.0));
        const __m128d z43 = _mm_mul_pd(_ZW4_c, z27);
        const __m128d z44 = _mm_xor_pd(z42, _mm_set1_pd(-0.0));
        const __m128d z17 = _mm_unpacklo_pd(z15, z16);
        const __m128d z18 = _mm_add_pd(z2, z17);
        const __m128d z19 = _mm_sub_pd(z2, z17);
        const __m128d z31 = _mm_add_pd(z18, z29);
        const __m128d z32 = _mm_sub_pd(z18, z29);
        const __m128d z40 = _mm_add_pd(z19, z30);
        const __m128d z41 = _mm_sub_pd(z19, z30);
        const __m128d z36 = _mm_sub_pd(z31, z34);
        const __m128d z37 = _mm_add_pd(z31, z34);
        const __m128d z38 = _mm_sub_pd(z32, z35);
        const __m128d z39 = _mm_add_pd(z32, z35);
        const __m128d z45 = _mm_sub_pd(z40, z43);
        const __m128d z53 = _mm_unpacklo_pd(z36, z45);
        const __m128d z54 = _mm_unpackhi_pd(z36, z45);
        const __m128d z46 = _mm_add_pd(z40, z43);
        const __m128d z49 = _mm_unpacklo_pd(z37, z46);
        const __m128d z50 = _mm_unpackhi_pd(z37, z46);
        const __m128d z47 = _mm_sub_pd(z41, z44);
        const __m128d z55 = _mm_unpacklo_pd(z38, z47);
        const __m128d z56 = _mm_unpackhi_pd(z38, z47);
        const __m128d z48 = _mm_add_pd(z41, z44);
        const __m128d z51 = _mm_unpacklo_pd(z39, z48);
        const __m128d z52 = _mm_unpackhi_pd(z39, z48);
        _mm_storeu_pd(&y0[0], z49);
        _mm_storeu_pd(&y1[0], z50);
        _mm_storeu_pd(&y0[2], z51);
        _mm_storeu_pd(&y1[2], z52);
        _mm_storeu_pd(&y0[4], z53);
        _mm_storeu_pd(&y1[4], z54);
        _mm_storeu_pd(&y0[6], z55);
        _mm_storeu_pd(&y1[6], z56);
        }
        k += 2;
    }
}
