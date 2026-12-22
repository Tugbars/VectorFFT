/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix7_z_r2zr_fwd_avx512 - the forward DFT of 7 real points of each row of a batch.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   Each of `count` rows is one whole real transform. The 7 real values of row k are
 *   zin[k*Ls + j], j = 0..6, and its bins 0..3, the half of the spectrum that a real input does
 *   not repeat, go to zout[2*(k*OLs + p)]. The arithmetic is real throughout, and the bin 0 is
 *   stored with an imaginary part of zero. A lane is a row. In place is legal, with zout = zin
 *   and Ls = 2*OLs.
 *   No twiddle table: tw_re, tw_im, Gs and OGs are not used.
 *   Any count of at least 1. The main loop takes 8 rows for each iteration, then four at 256
 *   bits; the rows that are left run two at a time in 128-bit vectors, and a single last row runs
 *   in both lanes.
 *
 * Figures, one iteration of the main loop: 8 rows
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             27: 9 add/sub, 3 mul, 15 fused multiply-add, 0 sign flips
 *   shuffles               47
 *   loads / stores         16 / 8
 *   values alive at once   13 at most, in the order written
 *   stack, GCC 16.2 -O3    2 stores, 2 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 7 --cil-r2zr --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m512d _ZW0_c = { -0.7818314824680298, -0.7818314824680298, -0.7818314824680298, -0.7818314824680298, -0.7818314824680298, -0.7818314824680298, -0.7818314824680298, -0.7818314824680298 };
static const __m512d _ZW0_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m512d _ZW1_c = { -0.97492791218182362, -0.97492791218182362, -0.97492791218182362, -0.97492791218182362, -0.97492791218182362, -0.97492791218182362, -0.97492791218182362, -0.97492791218182362 };
static const __m512d _ZW1_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m512d _ZW2_c = { -0.43388373911755823, -0.43388373911755823, -0.43388373911755823, -0.43388373911755823, -0.43388373911755823, -0.43388373911755823, -0.43388373911755823, -0.43388373911755823 };
static const __m512d _ZW2_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m256d _ZW3_c = { -0.7818314824680298, -0.7818314824680298, -0.7818314824680298, -0.7818314824680298 };
static const __m256d _ZW3_s = { -0, 0, -0, 0 };
static const __m256d _ZW4_c = { -0.97492791218182362, -0.97492791218182362, -0.97492791218182362, -0.97492791218182362 };
static const __m256d _ZW4_s = { -0, 0, -0, 0 };
static const __m256d _ZW5_c = { -0.43388373911755823, -0.43388373911755823, -0.43388373911755823, -0.43388373911755823 };
static const __m256d _ZW5_s = { -0, 0, -0, 0 };
static const __m128d _ZW6_c = { -0.7818314824680298, -0.7818314824680298 };
static const __m128d _ZW6_s = { -0, 0 };
static const __m128d _ZW7_c = { -0.97492791218182362, -0.97492791218182362 };
static const __m128d _ZW7_s = { -0, 0 };
static const __m128d _ZW8_c = { -0.43388373911755823, -0.43388373911755823 };
static const __m128d _ZW8_s = { -0, 0 };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix7_z_r2zr_fwd_avx512(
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
        const __m512d z0 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu_pd(&zin[(size_t)k*Ls + 0])), _mm256_loadu_pd(&zin[((size_t)k + 2)*Ls + 0]), 1);
        const __m512d z1 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu_pd(&zin[((size_t)k + 1)*Ls + 0])), _mm256_loadu_pd(&zin[((size_t)k + 3)*Ls + 0]), 1);
        const __m512d z2 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu_pd(&zin[((size_t)k + 4)*Ls + 0])), _mm256_loadu_pd(&zin[((size_t)k + 6)*Ls + 0]), 1);
        const __m512d z3 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu_pd(&zin[((size_t)k + 5)*Ls + 0])), _mm256_loadu_pd(&zin[((size_t)k + 7)*Ls + 0]), 1);
        const __m512d z12 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu_pd(&zin[(size_t)k*Ls + 3])), _mm256_loadu_pd(&zin[((size_t)k + 2)*Ls + 3]), 1);
        const __m512d z13 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu_pd(&zin[((size_t)k + 1)*Ls + 3])), _mm256_loadu_pd(&zin[((size_t)k + 3)*Ls + 3]), 1);
        const __m512d z14 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu_pd(&zin[((size_t)k + 4)*Ls + 3])), _mm256_loadu_pd(&zin[((size_t)k + 6)*Ls + 3]), 1);
        const __m512d z15 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu_pd(&zin[((size_t)k + 5)*Ls + 3])), _mm256_loadu_pd(&zin[((size_t)k + 7)*Ls + 3]), 1);
        const __m512d z51 = _mm512_setzero_pd();
        const __m512d z5 = _mm512_unpackhi_pd(z0, z1);
        const __m512d z4 = _mm512_unpacklo_pd(z0, z1);
        const __m512d z7 = _mm512_unpackhi_pd(z2, z3);
        const __m512d z6 = _mm512_unpacklo_pd(z2, z3);
        const __m512d z10 = _mm512_shuffle_f64x2(z5, z7, 0x88);
        const __m512d z9 = _mm512_shuffle_f64x2(z4, z6, 0xDD);
        const __m512d z11 = _mm512_shuffle_f64x2(z4, z6, 0x88);
        const __m512d z8 = _mm512_shuffle_f64x2(z5, z7, 0xDD);
        const __m512d z17 = _mm512_unpackhi_pd(z12, z13);
        const __m512d z16 = _mm512_unpacklo_pd(z12, z13);
        const __m512d z19 = _mm512_unpackhi_pd(z14, z15);
        const __m512d z18 = _mm512_unpacklo_pd(z14, z15);
        const __m512d z20 = _mm512_shuffle_f64x2(z17, z19, 0xDD);
        const __m512d z21 = _mm512_shuffle_f64x2(z16, z18, 0xDD);
        const __m512d z24 = _mm512_add_pd(z10, z20);
        const __m512d z27 = _mm512_sub_pd(z10, z20);
        const __m512d z22 = _mm512_shuffle_f64x2(z17, z19, 0x88);
        const __m512d z25 = _mm512_add_pd(z9, z21);
        const __m512d z28 = _mm512_sub_pd(z9, z21);
        const __m512d z30 = _mm512_add_pd(z11, z24);
        const __m512d z33 = _mm512_fmadd_pd(_mm512_set1_pd(0.62348980185873359), z24, z11);
        const __m512d z34 = _mm512_mul_pd(_ZW0_c, z27);
        const __m512d z39 = _mm512_fmadd_pd(_mm512_set1_pd(-0.22252093395631434), z24, z11);
        const __m512d z40 = _mm512_mul_pd(_ZW1_c, z27);
        const __m512d z45 = _mm512_fmadd_pd(_mm512_set1_pd(-0.90096886790241903), z24, z11);
        const __m512d z46 = _mm512_mul_pd(_ZW2_c, z27);
        const __m512d z26 = _mm512_add_pd(z8, z22);
        const __m512d z29 = _mm512_sub_pd(z8, z22);
        const __m512d z31 = _mm512_add_pd(z30, z25);
        const __m512d z35 = _mm512_fmadd_pd(_mm512_set1_pd(-0.22252093395631434), z25, z33);
        const __m512d z36 = _mm512_fmadd_pd(_mm512_set1_pd(-0.97492791218182362), z28, z34);
        const __m512d z41 = _mm512_fmadd_pd(_mm512_set1_pd(-0.90096886790241915), z25, z39);
        const __m512d z42 = _mm512_fmadd_pd(_mm512_set1_pd(0.43388373911755801), z28, z40);
        const __m512d z47 = _mm512_fmadd_pd(_mm512_set1_pd(0.62348980185873337), z25, z45);
        const __m512d z48 = _mm512_fmadd_pd(_mm512_set1_pd(0.78183148246802991), z28, z46);
        const __m512d z32 = _mm512_add_pd(z31, z26);
        const __m512d z37 = _mm512_fmadd_pd(_mm512_set1_pd(-0.90096886790241903), z26, z35);
        const __m512d z38 = _mm512_fmadd_pd(_mm512_set1_pd(-0.43388373911755823), z29, z36);
        const __m512d z43 = _mm512_fmadd_pd(_mm512_set1_pd(0.62348980185873337), z26, z41);
        const __m512d z44 = _mm512_fmadd_pd(_mm512_set1_pd(0.78183148246802991), z29, z42);
        const __m512d z49 = _mm512_fmadd_pd(_mm512_set1_pd(-0.22252093395631434), z26, z47);
        const __m512d z50 = _mm512_fmadd_pd(_mm512_set1_pd(-0.97492791218182362), z29, z48);
        const __m512d z53 = _mm512_unpacklo_pd(z37, z38);
        const __m512d z54 = _mm512_unpacklo_pd(z43, z44);
        const __m512d z55 = _mm512_unpacklo_pd(z49, z50);
        const __m512d z57 = _mm512_unpackhi_pd(z37, z38);
        const __m512d z58 = _mm512_unpackhi_pd(z43, z44);
        const __m512d z59 = _mm512_unpackhi_pd(z49, z50);
        const __m512d z62 = _mm512_shuffle_f64x2(z54, z55, 0x88);
        const __m512d z63 = _mm512_shuffle_f64x2(z54, z55, 0xDD);
        const __m512d z70 = _mm512_shuffle_f64x2(z58, z59, 0x88);
        const __m512d z71 = _mm512_shuffle_f64x2(z58, z59, 0xDD);
        const __m512d z52 = _mm512_unpacklo_pd(z32, z51);
        const __m512d z56 = _mm512_unpackhi_pd(z32, z51);
        const __m512d z60 = _mm512_shuffle_f64x2(z52, z53, 0x88);
        const __m512d z64 = _mm512_shuffle_f64x2(z60, z62, 0x88);
        const __m512d z65 = _mm512_shuffle_f64x2(z60, z62, 0xDD);
        const __m512d z61 = _mm512_shuffle_f64x2(z52, z53, 0xDD);
        const __m512d z66 = _mm512_shuffle_f64x2(z61, z63, 0x88);
        const __m512d z67 = _mm512_shuffle_f64x2(z61, z63, 0xDD);
        const __m512d z68 = _mm512_shuffle_f64x2(z56, z57, 0x88);
        const __m512d z72 = _mm512_shuffle_f64x2(z68, z70, 0x88);
        const __m512d z73 = _mm512_shuffle_f64x2(z68, z70, 0xDD);
        const __m512d z69 = _mm512_shuffle_f64x2(z56, z57, 0xDD);
        const __m512d z74 = _mm512_shuffle_f64x2(z69, z71, 0x88);
        const __m512d z75 = _mm512_shuffle_f64x2(z69, z71, 0xDD);
        _mm512_storeu_pd(&zout[2*((size_t)k*OLs + 0)], z64);
        _mm512_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 0)], z72);
        _mm512_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 0)], z66);
        _mm512_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 0)], z74);
        _mm512_storeu_pd(&zout[2*(((size_t)k + 4)*OLs + 0)], z65);
        _mm512_storeu_pd(&zout[2*(((size_t)k + 5)*OLs + 0)], z73);
        _mm512_storeu_pd(&zout[2*(((size_t)k + 6)*OLs + 0)], z67);
        _mm512_storeu_pd(&zout[2*(((size_t)k + 7)*OLs + 0)], z75);
        }
    }
    if (k + 4 <= count) {  /* four rows at 256 bits */
        { /* four rows at 256 bits */
        const __m256d z0 = _mm256_loadu_pd(&zin[(size_t)k*Ls + 0]);
        const __m256d z1 = _mm256_loadu_pd(&zin[((size_t)k + 1)*Ls + 0]);
        const __m256d z2 = _mm256_loadu_pd(&zin[((size_t)k + 2)*Ls + 0]);
        const __m256d z3 = _mm256_loadu_pd(&zin[((size_t)k + 3)*Ls + 0]);
        const __m256d z12 = _mm256_loadu_pd(&zin[(size_t)k*Ls + 3]);
        const __m256d z13 = _mm256_loadu_pd(&zin[((size_t)k + 1)*Ls + 3]);
        const __m256d z14 = _mm256_loadu_pd(&zin[((size_t)k + 2)*Ls + 3]);
        const __m256d z15 = _mm256_loadu_pd(&zin[((size_t)k + 3)*Ls + 3]);
        const __m256d z51 = _mm256_setzero_pd();
        const __m256d z5 = _mm256_unpackhi_pd(z0, z1);
        const __m256d z4 = _mm256_unpacklo_pd(z0, z1);
        const __m256d z7 = _mm256_unpackhi_pd(z2, z3);
        const __m256d z6 = _mm256_unpacklo_pd(z2, z3);
        const __m256d z10 = _mm256_permute2f128_pd(z5, z7, 0x20);
        const __m256d z9 = _mm256_permute2f128_pd(z4, z6, 0x31);
        const __m256d z11 = _mm256_permute2f128_pd(z4, z6, 0x20);
        const __m256d z8 = _mm256_permute2f128_pd(z5, z7, 0x31);
        const __m256d z17 = _mm256_unpackhi_pd(z12, z13);
        const __m256d z16 = _mm256_unpacklo_pd(z12, z13);
        const __m256d z19 = _mm256_unpackhi_pd(z14, z15);
        const __m256d z18 = _mm256_unpacklo_pd(z14, z15);
        const __m256d z20 = _mm256_permute2f128_pd(z17, z19, 0x31);
        const __m256d z21 = _mm256_permute2f128_pd(z16, z18, 0x31);
        const __m256d z24 = _mm256_add_pd(z10, z20);
        const __m256d z27 = _mm256_sub_pd(z10, z20);
        const __m256d z22 = _mm256_permute2f128_pd(z17, z19, 0x20);
        const __m256d z25 = _mm256_add_pd(z9, z21);
        const __m256d z28 = _mm256_sub_pd(z9, z21);
        const __m256d z30 = _mm256_add_pd(z11, z24);
        const __m256d z33 = _mm256_fmadd_pd(_mm256_set1_pd(0.62348980185873359), z24, z11);
        const __m256d z34 = _mm256_mul_pd(_ZW3_c, z27);
        const __m256d z39 = _mm256_fmadd_pd(_mm256_set1_pd(-0.22252093395631434), z24, z11);
        const __m256d z40 = _mm256_mul_pd(_ZW4_c, z27);
        const __m256d z45 = _mm256_fmadd_pd(_mm256_set1_pd(-0.90096886790241903), z24, z11);
        const __m256d z46 = _mm256_mul_pd(_ZW5_c, z27);
        const __m256d z26 = _mm256_add_pd(z8, z22);
        const __m256d z29 = _mm256_sub_pd(z8, z22);
        const __m256d z31 = _mm256_add_pd(z30, z25);
        const __m256d z35 = _mm256_fmadd_pd(_mm256_set1_pd(-0.22252093395631434), z25, z33);
        const __m256d z36 = _mm256_fmadd_pd(_mm256_set1_pd(-0.97492791218182362), z28, z34);
        const __m256d z41 = _mm256_fmadd_pd(_mm256_set1_pd(-0.90096886790241915), z25, z39);
        const __m256d z42 = _mm256_fmadd_pd(_mm256_set1_pd(0.43388373911755801), z28, z40);
        const __m256d z47 = _mm256_fmadd_pd(_mm256_set1_pd(0.62348980185873337), z25, z45);
        const __m256d z48 = _mm256_fmadd_pd(_mm256_set1_pd(0.78183148246802991), z28, z46);
        const __m256d z32 = _mm256_add_pd(z31, z26);
        const __m256d z37 = _mm256_fmadd_pd(_mm256_set1_pd(-0.90096886790241903), z26, z35);
        const __m256d z38 = _mm256_fmadd_pd(_mm256_set1_pd(-0.43388373911755823), z29, z36);
        const __m256d z43 = _mm256_fmadd_pd(_mm256_set1_pd(0.62348980185873337), z26, z41);
        const __m256d z44 = _mm256_fmadd_pd(_mm256_set1_pd(0.78183148246802991), z29, z42);
        const __m256d z49 = _mm256_fmadd_pd(_mm256_set1_pd(-0.22252093395631434), z26, z47);
        const __m256d z50 = _mm256_fmadd_pd(_mm256_set1_pd(-0.97492791218182362), z29, z48);
        const __m256d z54 = _mm256_unpacklo_pd(z37, z38);
        const __m256d z55 = _mm256_unpackhi_pd(z37, z38);
        const __m256d z60 = _mm256_unpacklo_pd(z43, z44);
        const __m256d z61 = _mm256_unpackhi_pd(z43, z44);
        const __m256d z62 = _mm256_unpacklo_pd(z49, z50);
        const __m256d z64 = _mm256_permute2f128_pd(z60, z62, 0x20);
        const __m256d z65 = _mm256_permute2f128_pd(z60, z62, 0x31);
        const __m256d z63 = _mm256_unpackhi_pd(z49, z50);
        const __m256d z66 = _mm256_permute2f128_pd(z61, z63, 0x20);
        const __m256d z67 = _mm256_permute2f128_pd(z61, z63, 0x31);
        const __m256d z52 = _mm256_unpacklo_pd(z32, z51);
        const __m256d z56 = _mm256_permute2f128_pd(z52, z54, 0x20);
        const __m256d z57 = _mm256_permute2f128_pd(z52, z54, 0x31);
        const __m256d z53 = _mm256_unpackhi_pd(z32, z51);
        const __m256d z58 = _mm256_permute2f128_pd(z53, z55, 0x20);
        const __m256d z59 = _mm256_permute2f128_pd(z53, z55, 0x31);
        _mm256_storeu_pd(&zout[2*((size_t)k*OLs + 0)], z56);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 0)], z58);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 0)], z57);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 0)], z59);
        _mm256_storeu_pd(&zout[2*((size_t)k*OLs + 2)], z64);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 2)], z66);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 2)], z65);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 2)], z67);
        }
        k += 4;
    }
    while (k < count) {  /* two rows at VEX-128 */
        const size_t k1 = k + 1 < count ? k + 1 : k;  /* a lone last row: both lanes on it */
        const double *x0 = &zin[(size_t)k*Ls], *x1 = &zin[(size_t)k1*Ls];
        double *y0 = &zout[2*((size_t)k*OLs)], *y1 = &zout[2*((size_t)k1*OLs)];
        { /* two rows at VEX-128 */
        const __m128d z0 = _mm_loadu_pd(&x0[0]);
        const __m128d z1 = _mm_loadu_pd(&x1[0]);
        const __m128d z4 = _mm_loadu_pd(&x0[2]);
        const __m128d z5 = _mm_loadu_pd(&x1[2]);
        const __m128d z8 = _mm_loadu_pd(&x0[4]);
        const __m128d z9 = _mm_loadu_pd(&x1[4]);
        const __m128d z12 = _mm_loadu_pd(&x0[5]);
        const __m128d z13 = _mm_loadu_pd(&x1[5]);
        const __m128d z43 = _mm_setzero_pd();
        const __m128d z2 = _mm_unpackhi_pd(z0, z1);
        const __m128d z3 = _mm_unpacklo_pd(z0, z1);
        const __m128d z7 = _mm_unpacklo_pd(z4, z5);
        const __m128d z6 = _mm_unpackhi_pd(z4, z5);
        const __m128d z10 = _mm_unpackhi_pd(z8, z9);
        const __m128d z11 = _mm_unpacklo_pd(z8, z9);
        const __m128d z17 = _mm_add_pd(z7, z10);
        const __m128d z20 = _mm_sub_pd(z7, z10);
        const __m128d z18 = _mm_add_pd(z6, z11);
        const __m128d z21 = _mm_sub_pd(z6, z11);
        const __m128d z14 = _mm_unpackhi_pd(z12, z13);
        const __m128d z16 = _mm_add_pd(z2, z14);
        const __m128d z19 = _mm_sub_pd(z2, z14);
        const __m128d z22 = _mm_add_pd(z3, z16);
        const __m128d z25 = _mm_fmadd_pd(_mm_set1_pd(0.62348980185873359), z16, z3);
        const __m128d z26 = _mm_mul_pd(_ZW6_c, z19);
        const __m128d z31 = _mm_fmadd_pd(_mm_set1_pd(-0.22252093395631434), z16, z3);
        const __m128d z32 = _mm_mul_pd(_ZW7_c, z19);
        const __m128d z37 = _mm_fmadd_pd(_mm_set1_pd(-0.90096886790241903), z16, z3);
        const __m128d z38 = _mm_mul_pd(_ZW8_c, z19);
        const __m128d z23 = _mm_add_pd(z22, z17);
        const __m128d z27 = _mm_fmadd_pd(_mm_set1_pd(-0.22252093395631434), z17, z25);
        const __m128d z28 = _mm_fmadd_pd(_mm_set1_pd(-0.97492791218182362), z20, z26);
        const __m128d z33 = _mm_fmadd_pd(_mm_set1_pd(-0.90096886790241915), z17, z31);
        const __m128d z34 = _mm_fmadd_pd(_mm_set1_pd(0.43388373911755801), z20, z32);
        const __m128d z39 = _mm_fmadd_pd(_mm_set1_pd(0.62348980185873337), z17, z37);
        const __m128d z40 = _mm_fmadd_pd(_mm_set1_pd(0.78183148246802991), z20, z38);
        const __m128d z24 = _mm_add_pd(z23, z18);
        const __m128d z29 = _mm_fmadd_pd(_mm_set1_pd(-0.90096886790241903), z18, z27);
        const __m128d z30 = _mm_fmadd_pd(_mm_set1_pd(-0.43388373911755823), z21, z28);
        const __m128d z46 = _mm_unpacklo_pd(z29, z30);
        const __m128d z47 = _mm_unpackhi_pd(z29, z30);
        const __m128d z35 = _mm_fmadd_pd(_mm_set1_pd(0.62348980185873337), z18, z33);
        const __m128d z36 = _mm_fmadd_pd(_mm_set1_pd(0.78183148246802991), z21, z34);
        const __m128d z48 = _mm_unpacklo_pd(z35, z36);
        const __m128d z49 = _mm_unpackhi_pd(z35, z36);
        const __m128d z41 = _mm_fmadd_pd(_mm_set1_pd(-0.22252093395631434), z18, z39);
        const __m128d z42 = _mm_fmadd_pd(_mm_set1_pd(-0.97492791218182362), z21, z40);
        const __m128d z50 = _mm_unpacklo_pd(z41, z42);
        const __m128d z51 = _mm_unpackhi_pd(z41, z42);
        const __m128d z44 = _mm_unpacklo_pd(z24, z43);
        const __m128d z45 = _mm_unpackhi_pd(z24, z43);
        _mm_storeu_pd(&y0[0], z44);
        _mm_storeu_pd(&y1[0], z45);
        _mm_storeu_pd(&y0[2], z46);
        _mm_storeu_pd(&y1[2], z47);
        _mm_storeu_pd(&y0[4], z48);
        _mm_storeu_pd(&y1[4], z49);
        _mm_storeu_pd(&y0[6], z50);
        _mm_storeu_pd(&y1[6], z51);
        }
        k += 2;
    }
}
