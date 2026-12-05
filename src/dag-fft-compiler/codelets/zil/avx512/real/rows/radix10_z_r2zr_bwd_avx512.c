/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix10_z_r2zr_bwd_avx512 - the backward DFT from a half spectrum to 10 real points, of each
 * row of a batch.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   Each of `count` rows is one whole real transform. The bins 0..5 of row k are
 *   zin[2*(k*Ls + p)], and its 10 real values go to zout[k*OLs + j], j = 0..9. The arithmetic is
 *   real throughout, and the imaginary parts of the bins 0 and 5 are never read. Not normalized:
 *   forward and then backward gives 10 times the input. A lane is a row. In place is legal, with
 *   zout = zin and OLs = 2*Ls.
 *   No twiddle table: tw_re, tw_im, Gs and OGs are not used.
 *   Any count of at least 1. The main loop takes 8 rows for each iteration, then four at 256
 *   bits; the rows that are left run two at a time in 128-bit vectors, and a single last row runs
 *   in both lanes.
 *
 * Figures, one iteration of the main loop: 8 rows
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             46: 18 add/sub, 8 mul, 20 fused multiply-add, 0 sign flips
 *   shuffles               62
 *   loads / stores         16 / 16
 *   values alive at once   16 at most, in the order written
 *   stack, GCC 16.2 -O3    10 stores, 10 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 10 --cil-r2zr --cil-bwd --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m512d _ZW0_c = { 0.30901699437494745, 0.30901699437494745, 0.30901699437494745, 0.30901699437494745, 0.30901699437494745, 0.30901699437494745, 0.30901699437494745, 0.30901699437494745 };
static const __m512d _ZW0_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m512d _ZW1_c = { 0.80901699437494745, 0.80901699437494745, 0.80901699437494745, 0.80901699437494745, 0.80901699437494745, 0.80901699437494745, 0.80901699437494745, 0.80901699437494745 };
static const __m512d _ZW1_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m128d _ZW10_c = { 1.9021130325903071, 1.9021130325903071 };
static const __m128d _ZW10_s = { -0, 0 };
static const __m128d _ZW11_c = { 1.1755705045849465, 1.1755705045849465 };
static const __m128d _ZW11_s = { -0, 0 };
static const __m512d _ZW2_c = { 1.9021130325903071, 1.9021130325903071, 1.9021130325903071, 1.9021130325903071, 1.9021130325903071, 1.9021130325903071, 1.9021130325903071, 1.9021130325903071 };
static const __m512d _ZW2_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m512d _ZW3_c = { 1.1755705045849465, 1.1755705045849465, 1.1755705045849465, 1.1755705045849465, 1.1755705045849465, 1.1755705045849465, 1.1755705045849465, 1.1755705045849465 };
static const __m512d _ZW3_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m256d _ZW4_c = { 0.30901699437494745, 0.30901699437494745, 0.30901699437494745, 0.30901699437494745 };
static const __m256d _ZW4_s = { -0, 0, -0, 0 };
static const __m256d _ZW5_c = { 0.80901699437494745, 0.80901699437494745, 0.80901699437494745, 0.80901699437494745 };
static const __m256d _ZW5_s = { -0, 0, -0, 0 };
static const __m256d _ZW6_c = { 1.9021130325903071, 1.9021130325903071, 1.9021130325903071, 1.9021130325903071 };
static const __m256d _ZW6_s = { -0, 0, -0, 0 };
static const __m256d _ZW7_c = { 1.1755705045849465, 1.1755705045849465, 1.1755705045849465, 1.1755705045849465 };
static const __m256d _ZW7_s = { -0, 0, -0, 0 };
static const __m128d _ZW8_c = { 0.30901699437494745, 0.30901699437494745 };
static const __m128d _ZW8_s = { -0, 0 };
static const __m128d _ZW9_c = { 0.80901699437494745, 0.80901699437494745 };
static const __m128d _ZW9_s = { -0, 0 };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix10_z_r2zr_bwd_avx512(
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
        const __m512d z35 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(&zin[2*(((size_t)k + 2)*Ls + 5)], &zin[2*((size_t)k*Ls + 5)])), _mm256_loadu2_m128d(&zin[2*(((size_t)k + 6)*Ls + 5)], &zin[2*(((size_t)k + 4)*Ls + 5)]), 1);
        const __m512d z36 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(&zin[2*(((size_t)k + 3)*Ls + 5)], &zin[2*(((size_t)k + 1)*Ls + 5)])), _mm256_loadu2_m128d(&zin[2*(((size_t)k + 7)*Ls + 5)], &zin[2*(((size_t)k + 5)*Ls + 5)]), 1);
        const __m512d z9 = _mm512_shuffle_f64x2(z0, z2, 0xDD);
        const __m512d z8 = _mm512_shuffle_f64x2(z0, z2, 0x88);
        const __m512d z17 = _mm512_shuffle_f64x2(z1, z3, 0xDD);
        const __m512d z16 = _mm512_shuffle_f64x2(z1, z3, 0x88);
        const __m512d z11 = _mm512_shuffle_f64x2(z4, z6, 0xDD);
        const __m512d z10 = _mm512_shuffle_f64x2(z4, z6, 0x88);
        const __m512d z14 = _mm512_shuffle_f64x2(z9, z11, 0x88);
        const __m512d z13 = _mm512_shuffle_f64x2(z8, z10, 0xDD);
        const __m512d z15 = _mm512_shuffle_f64x2(z9, z11, 0xDD);
        const __m512d z12 = _mm512_shuffle_f64x2(z8, z10, 0x88);
        const __m512d z19 = _mm512_shuffle_f64x2(z5, z7, 0xDD);
        const __m512d z18 = _mm512_shuffle_f64x2(z5, z7, 0x88);
        const __m512d z22 = _mm512_shuffle_f64x2(z17, z19, 0x88);
        const __m512d z21 = _mm512_shuffle_f64x2(z16, z18, 0xDD);
        const __m512d z23 = _mm512_shuffle_f64x2(z17, z19, 0xDD);
        const __m512d z25 = _mm512_unpacklo_pd(z14, z22);
        const __m512d z26 = _mm512_unpackhi_pd(z14, z22);
        const __m512d z20 = _mm512_shuffle_f64x2(z16, z18, 0x88);
        const __m512d z27 = _mm512_unpacklo_pd(z13, z21);
        const __m512d z28 = _mm512_unpackhi_pd(z13, z21);
        const __m512d z29 = _mm512_unpacklo_pd(z15, z23);
        const __m512d z30 = _mm512_unpackhi_pd(z15, z23);
        const __m512d z24 = _mm512_unpacklo_pd(z12, z20);
        const __m512d z50 = _mm512_sub_pd(z27, z29);
        const __m512d z51 = _mm512_add_pd(z28, z30);
        const __m512d z52 = _mm512_mul_pd(_ZW0_c, z51);
        const __m512d z54 = _mm512_mul_pd(_ZW0_c, z50);
        const __m512d z48 = _mm512_add_pd(z27, z29);
        const __m512d z49 = _mm512_sub_pd(z28, z30);
        const __m512d z53 = _mm512_fmadd_pd(_mm512_set1_pd(0.95105651629515353), z50, z52);
        const __m512d z55 = _mm512_fmadd_pd(_mm512_set1_pd(-0.95105651629515353), z51, z54);
        const __m512d z33 = _mm512_unpacklo_pd(z31, z32);
        const __m512d z34 = _mm512_unpackhi_pd(z31, z32);
        const __m512d z42 = _mm512_sub_pd(z25, z33);
        const __m512d z43 = _mm512_add_pd(z26, z34);
        const __m512d z44 = _mm512_mul_pd(_ZW1_c, z43);
        const __m512d z46 = _mm512_mul_pd(_ZW1_c, z42);
        const __m512d z40 = _mm512_add_pd(z25, z33);
        const __m512d z41 = _mm512_sub_pd(z26, z34);
        const __m512d z45 = _mm512_fmadd_pd(_mm512_set1_pd(0.58778525229247314), z42, z44);
        const __m512d z47 = _mm512_fmadd_pd(_mm512_set1_pd(-0.58778525229247314), z43, z46);
        const __m512d z59 = _mm512_mul_pd(_ZW2_c, z41);
        const __m512d z65 = _mm512_mul_pd(_ZW3_c, z41);
        const __m512d z73 = _mm512_mul_pd(_ZW2_c, z45);
        const __m512d z79 = _mm512_mul_pd(_ZW3_c, z45);
        const __m512d z61 = _mm512_fmadd_pd(_mm512_set1_pd(1.1755705045849465), z49, z59);
        const __m512d z67 = _mm512_fmadd_pd(_mm512_set1_pd(-1.9021130325903073), z49, z65);
        const __m512d z75 = _mm512_fmadd_pd(_mm512_set1_pd(1.1755705045849465), z53, z73);
        const __m512d z81 = _mm512_fmadd_pd(_mm512_set1_pd(-1.9021130325903073), z53, z79);
        const __m512d z37 = _mm512_unpacklo_pd(z35, z36);
        const __m512d z38 = _mm512_add_pd(z24, z37);
        const __m512d z39 = _mm512_sub_pd(z24, z37);
        const __m512d z58 = _mm512_fmadd_pd(_mm512_set1_pd(0.6180339887498949), z40, z38);
        const __m512d z64 = _mm512_fmadd_pd(_mm512_set1_pd(-1.6180339887498947), z40, z38);
        const __m512d z72 = _mm512_fmadd_pd(_mm512_set1_pd(0.6180339887498949), z47, z39);
        const __m512d z78 = _mm512_fmadd_pd(_mm512_set1_pd(-1.6180339887498947), z47, z39);
        const __m512d z56 = _mm512_fmadd_pd(_mm512_set1_pd(2), z40, z38);
        const __m512d z70 = _mm512_fmadd_pd(_mm512_set1_pd(2), z47, z39);
        const __m512d z60 = _mm512_fmadd_pd(_mm512_set1_pd(-1.6180339887498947), z48, z58);
        const __m512d z66 = _mm512_fmadd_pd(_mm512_set1_pd(0.61803398874989446), z48, z64);
        const __m512d z74 = _mm512_fmadd_pd(_mm512_set1_pd(-1.6180339887498947), z55, z72);
        const __m512d z80 = _mm512_fmadd_pd(_mm512_set1_pd(0.61803398874989446), z55, z78);
        const __m512d z57 = _mm512_fmadd_pd(_mm512_set1_pd(2), z48, z56);
        const __m512d z62 = _mm512_sub_pd(z60, z61);
        const __m512d z68 = _mm512_sub_pd(z66, z67);
        const __m512d z69 = _mm512_add_pd(z66, z67);
        const __m512d z71 = _mm512_fmadd_pd(_mm512_set1_pd(2), z55, z70);
        const __m512d z76 = _mm512_sub_pd(z74, z75);
        const __m512d z82 = _mm512_sub_pd(z80, z81);
        const __m512d z83 = _mm512_add_pd(z80, z81);
        const __m512d z84 = _mm512_unpacklo_pd(z57, z71);
        const __m512d z85 = _mm512_unpacklo_pd(z62, z76);
        const __m512d z86 = _mm512_unpacklo_pd(z68, z82);
        const __m512d z87 = _mm512_unpacklo_pd(z69, z83);
        const __m512d z88 = _mm512_unpackhi_pd(z57, z71);
        const __m512d z89 = _mm512_unpackhi_pd(z62, z76);
        const __m512d z90 = _mm512_unpackhi_pd(z68, z82);
        const __m512d z91 = _mm512_unpackhi_pd(z69, z83);
        const __m512d z63 = _mm512_add_pd(z60, z61);
        const __m512d z77 = _mm512_add_pd(z74, z75);
        const __m512d z108 = _mm512_unpacklo_pd(z63, z77);
        const __m512d z109 = _mm512_unpackhi_pd(z63, z77);
        const __m512d z92 = _mm512_shuffle_f64x2(z84, z85, 0x88);
        const __m512d z93 = _mm512_shuffle_f64x2(z84, z85, 0xDD);
        const __m512d z94 = _mm512_shuffle_f64x2(z86, z87, 0x88);
        const __m512d z96 = _mm512_shuffle_f64x2(z92, z94, 0x88);
        const __m512d z97 = _mm512_shuffle_f64x2(z92, z94, 0xDD);
        const __m512d z95 = _mm512_shuffle_f64x2(z86, z87, 0xDD);
        const __m512d z98 = _mm512_shuffle_f64x2(z93, z95, 0x88);
        const __m512d z99 = _mm512_shuffle_f64x2(z93, z95, 0xDD);
        const __m512d z100 = _mm512_shuffle_f64x2(z88, z89, 0x88);
        const __m512d z101 = _mm512_shuffle_f64x2(z88, z89, 0xDD);
        const __m512d z102 = _mm512_shuffle_f64x2(z90, z91, 0x88);
        const __m512d z104 = _mm512_shuffle_f64x2(z100, z102, 0x88);
        const __m512d z105 = _mm512_shuffle_f64x2(z100, z102, 0xDD);
        const __m512d z103 = _mm512_shuffle_f64x2(z90, z91, 0xDD);
        const __m512d z106 = _mm512_shuffle_f64x2(z101, z103, 0x88);
        const __m512d z107 = _mm512_shuffle_f64x2(z101, z103, 0xDD);
        _mm512_storeu_pd(&zout[(size_t)k*OLs + 0], z96);
        _mm512_storeu_pd(&zout[((size_t)k + 1)*OLs + 0], z104);
        _mm512_storeu_pd(&zout[((size_t)k + 2)*OLs + 0], z98);
        _mm512_storeu_pd(&zout[((size_t)k + 3)*OLs + 0], z106);
        _mm512_storeu_pd(&zout[((size_t)k + 4)*OLs + 0], z97);
        _mm512_storeu_pd(&zout[((size_t)k + 5)*OLs + 0], z105);
        _mm512_storeu_pd(&zout[((size_t)k + 6)*OLs + 0], z99);
        _mm512_storeu_pd(&zout[((size_t)k + 7)*OLs + 0], z107);
        _mm_storeu_pd(&zout[(size_t)k*OLs + 8], _mm512_castpd512_pd128(z108));
        _mm_storeu_pd(&zout[((size_t)k + 1)*OLs + 8], _mm512_castpd512_pd128(z109));
        _mm_storeu_pd(&zout[((size_t)k + 2)*OLs + 8], _mm512_extractf64x2_pd(z108, 1));
        _mm_storeu_pd(&zout[((size_t)k + 3)*OLs + 8], _mm512_extractf64x2_pd(z109, 1));
        _mm_storeu_pd(&zout[((size_t)k + 4)*OLs + 8], _mm512_extractf64x2_pd(z108, 2));
        _mm_storeu_pd(&zout[((size_t)k + 5)*OLs + 8], _mm512_extractf64x2_pd(z109, 2));
        _mm_storeu_pd(&zout[((size_t)k + 6)*OLs + 8], _mm512_extractf64x2_pd(z108, 3));
        _mm_storeu_pd(&zout[((size_t)k + 7)*OLs + 8], _mm512_extractf64x2_pd(z109, 3));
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
        const __m256d z23 = _mm256_loadu_pd(&zin[2*((size_t)k*Ls + 4)]);
        const __m256d z24 = _mm256_loadu_pd(&zin[2*(((size_t)k + 1)*Ls + 4)]);
        const __m256d z25 = _mm256_loadu_pd(&zin[2*(((size_t)k + 2)*Ls + 4)]);
        const __m256d z26 = _mm256_loadu_pd(&zin[2*(((size_t)k + 3)*Ls + 4)]);
        const __m256d z6 = _mm256_permute2f128_pd(z0, z2, 0x31);
        const __m256d z4 = _mm256_permute2f128_pd(z0, z2, 0x20);
        const __m256d z7 = _mm256_permute2f128_pd(z1, z3, 0x31);
        const __m256d z9 = _mm256_unpacklo_pd(z6, z7);
        const __m256d z10 = _mm256_unpackhi_pd(z6, z7);
        const __m256d z5 = _mm256_permute2f128_pd(z1, z3, 0x20);
        const __m256d z8 = _mm256_unpacklo_pd(z4, z5);
        const __m256d z15 = _mm256_permute2f128_pd(z11, z13, 0x20);
        const __m256d z17 = _mm256_permute2f128_pd(z11, z13, 0x31);
        const __m256d z16 = _mm256_permute2f128_pd(z12, z14, 0x20);
        const __m256d z18 = _mm256_permute2f128_pd(z12, z14, 0x31);
        const __m256d z19 = _mm256_unpacklo_pd(z15, z16);
        const __m256d z20 = _mm256_unpackhi_pd(z15, z16);
        const __m256d z21 = _mm256_unpacklo_pd(z17, z18);
        const __m256d z22 = _mm256_unpackhi_pd(z17, z18);
        const __m256d z46 = _mm256_sub_pd(z19, z21);
        const __m256d z47 = _mm256_add_pd(z20, z22);
        const __m256d z48 = _mm256_mul_pd(_ZW4_c, z47);
        const __m256d z50 = _mm256_mul_pd(_ZW4_c, z46);
        const __m256d z44 = _mm256_add_pd(z19, z21);
        const __m256d z45 = _mm256_sub_pd(z20, z22);
        const __m256d z49 = _mm256_fmadd_pd(_mm256_set1_pd(0.95105651629515353), z46, z48);
        const __m256d z51 = _mm256_fmadd_pd(_mm256_set1_pd(-0.95105651629515353), z47, z50);
        const __m256d z27 = _mm256_permute2f128_pd(z23, z25, 0x20);
        const __m256d z29 = _mm256_permute2f128_pd(z23, z25, 0x31);
        const __m256d z28 = _mm256_permute2f128_pd(z24, z26, 0x20);
        const __m256d z31 = _mm256_unpacklo_pd(z27, z28);
        const __m256d z32 = _mm256_unpackhi_pd(z27, z28);
        const __m256d z30 = _mm256_permute2f128_pd(z24, z26, 0x31);
        const __m256d z38 = _mm256_sub_pd(z9, z31);
        const __m256d z39 = _mm256_add_pd(z10, z32);
        const __m256d z33 = _mm256_unpacklo_pd(z29, z30);
        const __m256d z40 = _mm256_mul_pd(_ZW5_c, z39);
        const __m256d z42 = _mm256_mul_pd(_ZW5_c, z38);
        const __m256d z34 = _mm256_add_pd(z8, z33);
        const __m256d z35 = _mm256_sub_pd(z8, z33);
        const __m256d z36 = _mm256_add_pd(z9, z31);
        const __m256d z37 = _mm256_sub_pd(z10, z32);
        const __m256d z41 = _mm256_fmadd_pd(_mm256_set1_pd(0.58778525229247314), z38, z40);
        const __m256d z43 = _mm256_fmadd_pd(_mm256_set1_pd(-0.58778525229247314), z39, z42);
        const __m256d z55 = _mm256_mul_pd(_ZW6_c, z37);
        const __m256d z61 = _mm256_mul_pd(_ZW7_c, z37);
        const __m256d z54 = _mm256_fmadd_pd(_mm256_set1_pd(0.6180339887498949), z36, z34);
        const __m256d z60 = _mm256_fmadd_pd(_mm256_set1_pd(-1.6180339887498947), z36, z34);
        const __m256d z68 = _mm256_fmadd_pd(_mm256_set1_pd(0.6180339887498949), z43, z35);
        const __m256d z69 = _mm256_mul_pd(_ZW6_c, z41);
        const __m256d z74 = _mm256_fmadd_pd(_mm256_set1_pd(-1.6180339887498947), z43, z35);
        const __m256d z75 = _mm256_mul_pd(_ZW7_c, z41);
        const __m256d z52 = _mm256_fmadd_pd(_mm256_set1_pd(2), z36, z34);
        const __m256d z56 = _mm256_fmadd_pd(_mm256_set1_pd(-1.6180339887498947), z44, z54);
        const __m256d z57 = _mm256_fmadd_pd(_mm256_set1_pd(1.1755705045849465), z45, z55);
        const __m256d z62 = _mm256_fmadd_pd(_mm256_set1_pd(0.61803398874989446), z44, z60);
        const __m256d z63 = _mm256_fmadd_pd(_mm256_set1_pd(-1.9021130325903073), z45, z61);
        const __m256d z66 = _mm256_fmadd_pd(_mm256_set1_pd(2), z43, z35);
        const __m256d z70 = _mm256_fmadd_pd(_mm256_set1_pd(-1.6180339887498947), z51, z68);
        const __m256d z71 = _mm256_fmadd_pd(_mm256_set1_pd(1.1755705045849465), z49, z69);
        const __m256d z76 = _mm256_fmadd_pd(_mm256_set1_pd(0.61803398874989446), z51, z74);
        const __m256d z77 = _mm256_fmadd_pd(_mm256_set1_pd(-1.9021130325903073), z49, z75);
        const __m256d z53 = _mm256_fmadd_pd(_mm256_set1_pd(2), z44, z52);
        const __m256d z58 = _mm256_sub_pd(z56, z57);
        const __m256d z64 = _mm256_sub_pd(z62, z63);
        const __m256d z65 = _mm256_add_pd(z62, z63);
        const __m256d z67 = _mm256_fmadd_pd(_mm256_set1_pd(2), z51, z66);
        const __m256d z72 = _mm256_sub_pd(z70, z71);
        const __m256d z78 = _mm256_sub_pd(z76, z77);
        const __m256d z79 = _mm256_add_pd(z76, z77);
        const __m256d z59 = _mm256_add_pd(z56, z57);
        const __m256d z80 = _mm256_unpacklo_pd(z53, z67);
        const __m256d z81 = _mm256_unpackhi_pd(z53, z67);
        const __m256d z73 = _mm256_add_pd(z70, z71);
        const __m256d z96 = _mm256_unpacklo_pd(z59, z73);
        const __m256d z97 = _mm256_unpackhi_pd(z59, z73);
        const __m256d z82 = _mm256_unpacklo_pd(z58, z72);
        const __m256d z85 = _mm256_permute2f128_pd(z80, z82, 0x31);
        const __m256d z87 = _mm256_permute2f128_pd(z80, z82, 0x20);
        const __m256d z83 = _mm256_unpackhi_pd(z58, z72);
        const __m256d z84 = _mm256_permute2f128_pd(z81, z83, 0x31);
        const __m256d z86 = _mm256_permute2f128_pd(z81, z83, 0x20);
        const __m256d z88 = _mm256_unpacklo_pd(z64, z78);
        const __m256d z89 = _mm256_unpackhi_pd(z64, z78);
        const __m256d z90 = _mm256_unpacklo_pd(z65, z79);
        const __m256d z93 = _mm256_permute2f128_pd(z88, z90, 0x31);
        const __m256d z95 = _mm256_permute2f128_pd(z88, z90, 0x20);
        const __m256d z91 = _mm256_unpackhi_pd(z65, z79);
        const __m256d z92 = _mm256_permute2f128_pd(z89, z91, 0x31);
        const __m256d z94 = _mm256_permute2f128_pd(z89, z91, 0x20);
        _mm256_storeu_pd(&zout[(size_t)k*OLs + 0], z87);
        _mm256_storeu_pd(&zout[((size_t)k + 1)*OLs + 0], z86);
        _mm256_storeu_pd(&zout[((size_t)k + 2)*OLs + 0], z85);
        _mm256_storeu_pd(&zout[((size_t)k + 3)*OLs + 0], z84);
        _mm256_storeu_pd(&zout[(size_t)k*OLs + 4], z95);
        _mm256_storeu_pd(&zout[((size_t)k + 1)*OLs + 4], z94);
        _mm256_storeu_pd(&zout[((size_t)k + 2)*OLs + 4], z93);
        _mm256_storeu_pd(&zout[((size_t)k + 3)*OLs + 4], z92);
        _mm_storeu_pd(&zout[((size_t)k + 3)*OLs + 8], _mm256_extractf128_pd(z97, 1));
        _mm_storeu_pd(&zout[((size_t)k + 1)*OLs + 8], _mm256_castpd256_pd128(z97));
        _mm_storeu_pd(&zout[((size_t)k + 2)*OLs + 8], _mm256_extractf128_pd(z96, 1));
        _mm_storeu_pd(&zout[(size_t)k*OLs + 8], _mm256_castpd256_pd128(z96));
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
        const __m128d z19 = _mm_loadu_pd(&x0[10]);
        const __m128d z20 = _mm_loadu_pd(&x1[10]);
        const __m128d z2 = _mm_unpacklo_pd(z0, z1);
        const __m128d z5 = _mm_unpacklo_pd(z3, z4);
        const __m128d z6 = _mm_unpackhi_pd(z3, z4);
        const __m128d z9 = _mm_unpacklo_pd(z7, z8);
        const __m128d z10 = _mm_unpackhi_pd(z7, z8);
        const __m128d z13 = _mm_unpacklo_pd(z11, z12);
        const __m128d z14 = _mm_unpackhi_pd(z11, z12);
        const __m128d z34 = _mm_sub_pd(z9, z13);
        const __m128d z35 = _mm_add_pd(z10, z14);
        const __m128d z36 = _mm_mul_pd(_ZW8_c, z35);
        const __m128d z38 = _mm_mul_pd(_ZW8_c, z34);
        const __m128d z32 = _mm_add_pd(z9, z13);
        const __m128d z33 = _mm_sub_pd(z10, z14);
        const __m128d z37 = _mm_fmadd_pd(_mm_set1_pd(0.95105651629515353), z34, z36);
        const __m128d z39 = _mm_fmadd_pd(_mm_set1_pd(-0.95105651629515353), z35, z38);
        const __m128d z17 = _mm_unpacklo_pd(z15, z16);
        const __m128d z18 = _mm_unpackhi_pd(z15, z16);
        const __m128d z26 = _mm_sub_pd(z5, z17);
        const __m128d z27 = _mm_add_pd(z6, z18);
        const __m128d z28 = _mm_mul_pd(_ZW9_c, z27);
        const __m128d z30 = _mm_mul_pd(_ZW9_c, z26);
        const __m128d z24 = _mm_add_pd(z5, z17);
        const __m128d z25 = _mm_sub_pd(z6, z18);
        const __m128d z29 = _mm_fmadd_pd(_mm_set1_pd(0.58778525229247314), z26, z28);
        const __m128d z31 = _mm_fmadd_pd(_mm_set1_pd(-0.58778525229247314), z27, z30);
        const __m128d z43 = _mm_mul_pd(_ZW10_c, z25);
        const __m128d z49 = _mm_mul_pd(_ZW11_c, z25);
        const __m128d z57 = _mm_mul_pd(_ZW10_c, z29);
        const __m128d z63 = _mm_mul_pd(_ZW11_c, z29);
        const __m128d z45 = _mm_fmadd_pd(_mm_set1_pd(1.1755705045849465), z33, z43);
        const __m128d z51 = _mm_fmadd_pd(_mm_set1_pd(-1.9021130325903073), z33, z49);
        const __m128d z59 = _mm_fmadd_pd(_mm_set1_pd(1.1755705045849465), z37, z57);
        const __m128d z65 = _mm_fmadd_pd(_mm_set1_pd(-1.9021130325903073), z37, z63);
        const __m128d z21 = _mm_unpacklo_pd(z19, z20);
        const __m128d z22 = _mm_add_pd(z2, z21);
        const __m128d z23 = _mm_sub_pd(z2, z21);
        const __m128d z42 = _mm_fmadd_pd(_mm_set1_pd(0.6180339887498949), z24, z22);
        const __m128d z48 = _mm_fmadd_pd(_mm_set1_pd(-1.6180339887498947), z24, z22);
        const __m128d z56 = _mm_fmadd_pd(_mm_set1_pd(0.6180339887498949), z31, z23);
        const __m128d z62 = _mm_fmadd_pd(_mm_set1_pd(-1.6180339887498947), z31, z23);
        const __m128d z40 = _mm_fmadd_pd(_mm_set1_pd(2), z24, z22);
        const __m128d z44 = _mm_fmadd_pd(_mm_set1_pd(-1.6180339887498947), z32, z42);
        const __m128d z50 = _mm_fmadd_pd(_mm_set1_pd(0.61803398874989446), z32, z48);
        const __m128d z54 = _mm_fmadd_pd(_mm_set1_pd(2), z31, z23);
        const __m128d z58 = _mm_fmadd_pd(_mm_set1_pd(-1.6180339887498947), z39, z56);
        const __m128d z64 = _mm_fmadd_pd(_mm_set1_pd(0.61803398874989446), z39, z62);
        const __m128d z41 = _mm_fmadd_pd(_mm_set1_pd(2), z32, z40);
        const __m128d z46 = _mm_sub_pd(z44, z45);
        const __m128d z47 = _mm_add_pd(z44, z45);
        const __m128d z52 = _mm_sub_pd(z50, z51);
        const __m128d z53 = _mm_add_pd(z50, z51);
        const __m128d z55 = _mm_fmadd_pd(_mm_set1_pd(2), z39, z54);
        const __m128d z68 = _mm_unpacklo_pd(z41, z55);
        const __m128d z69 = _mm_unpackhi_pd(z41, z55);
        const __m128d z60 = _mm_sub_pd(z58, z59);
        const __m128d z70 = _mm_unpacklo_pd(z46, z60);
        const __m128d z71 = _mm_unpackhi_pd(z46, z60);
        const __m128d z61 = _mm_add_pd(z58, z59);
        const __m128d z76 = _mm_unpacklo_pd(z47, z61);
        const __m128d z77 = _mm_unpackhi_pd(z47, z61);
        const __m128d z66 = _mm_sub_pd(z64, z65);
        const __m128d z72 = _mm_unpacklo_pd(z52, z66);
        const __m128d z73 = _mm_unpackhi_pd(z52, z66);
        const __m128d z67 = _mm_add_pd(z64, z65);
        const __m128d z74 = _mm_unpacklo_pd(z53, z67);
        const __m128d z75 = _mm_unpackhi_pd(z53, z67);
        _mm_storeu_pd(&y0[0], z68);
        _mm_storeu_pd(&y1[0], z69);
        _mm_storeu_pd(&y0[2], z70);
        _mm_storeu_pd(&y1[2], z71);
        _mm_storeu_pd(&y0[4], z72);
        _mm_storeu_pd(&y1[4], z73);
        _mm_storeu_pd(&y0[6], z74);
        _mm_storeu_pd(&y1[6], z75);
        _mm_storeu_pd(&y0[8], z76);
        _mm_storeu_pd(&y1[8], z77);
        }
        k += 2;
    }
}
