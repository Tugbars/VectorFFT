/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix14_z_r2zr_bwd_avx2 - the backward DFT from a half spectrum to 14 real points, of each row
 * of a batch.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   Each of `count` rows is one whole real transform. The bins 0..7 of row k are
 *   zin[2*(k*Ls + p)], and its 14 real values go to zout[k*OLs + j], j = 0..13. The arithmetic is
 *   real throughout, and the imaginary parts of the bins 0 and 7 are never read. Not normalized:
 *   forward and then backward gives 14 times the input. A lane is a row. In place is legal, with
 *   zout = zin and OLs = 2*Ls.
 *   No twiddle table: tw_re, tw_im, Gs and OGs are not used.
 *   Any count of at least 1. The main loop takes 4 rows for each iteration; the rows that are
 *   left run two at a time in 128-bit vectors, and a single last row runs in both lanes.
 *
 * Figures, one iteration of the main loop: 4 rows
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             80: 26 add/sub, 12 mul, 42 fused multiply-add, 0 sign flips
 *   shuffles               58
 *   loads / stores         16 / 16
 *   values alive at once   24 at most, in the order written
 *   stack, GCC 16.2 -O3    28 stores, 25 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 14 --cil-r2zr --cil-bwd --isa avx2 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m256d _ZW0_c = { 0.62348980185873359, 0.62348980185873359, 0.62348980185873359, 0.62348980185873359 };
static const __m256d _ZW0_s = { -0, 0, -0, 0 };
static const __m256d _ZW1_c = { 0.22252093395631445, 0.22252093395631445, 0.22252093395631445, 0.22252093395631445 };
static const __m256d _ZW1_s = { -0, 0, -0, 0 };
static const __m128d _ZW10_c = { 1.9498558243636472, 1.9498558243636472 };
static const __m128d _ZW10_s = { -0, 0 };
static const __m128d _ZW11_c = { 0.86776747823511646, 0.86776747823511646 };
static const __m128d _ZW11_s = { -0, 0 };
static const __m256d _ZW2_c = { 0.90096886790241915, 0.90096886790241915, 0.90096886790241915, 0.90096886790241915 };
static const __m256d _ZW2_s = { -0, 0, -0, 0 };
static const __m256d _ZW3_c = { 1.5636629649360596, 1.5636629649360596, 1.5636629649360596, 1.5636629649360596 };
static const __m256d _ZW3_s = { -0, 0, -0, 0 };
static const __m256d _ZW4_c = { 1.9498558243636472, 1.9498558243636472, 1.9498558243636472, 1.9498558243636472 };
static const __m256d _ZW4_s = { -0, 0, -0, 0 };
static const __m256d _ZW5_c = { 0.86776747823511646, 0.86776747823511646, 0.86776747823511646, 0.86776747823511646 };
static const __m256d _ZW5_s = { -0, 0, -0, 0 };
static const __m128d _ZW6_c = { 0.22252093395631445, 0.22252093395631445 };
static const __m128d _ZW6_s = { -0, 0 };
static const __m128d _ZW7_c = { 0.62348980185873359, 0.62348980185873359 };
static const __m128d _ZW7_s = { -0, 0 };
static const __m128d _ZW8_c = { 0.90096886790241915, 0.90096886790241915 };
static const __m128d _ZW8_s = { -0, 0 };
static const __m128d _ZW9_c = { 1.5636629649360596, 1.5636629649360596 };
static const __m128d _ZW9_s = { -0, 0 };

__attribute__((target("avx2,fma")))
void radix14_z_r2zr_bwd_avx2(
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
        const __m256d z11 = _mm256_loadu_pd(&zin[2*((size_t)k*Ls + 2)]);
        const __m256d z12 = _mm256_loadu_pd(&zin[2*(((size_t)k + 1)*Ls + 2)]);
        const __m256d z13 = _mm256_loadu_pd(&zin[2*(((size_t)k + 2)*Ls + 2)]);
        const __m256d z14 = _mm256_loadu_pd(&zin[2*(((size_t)k + 3)*Ls + 2)]);
        const __m256d z23 = _mm256_loadu_pd(&zin[2*((size_t)k*Ls + 4)]);
        const __m256d z24 = _mm256_loadu_pd(&zin[2*(((size_t)k + 1)*Ls + 4)]);
        const __m256d z25 = _mm256_loadu_pd(&zin[2*(((size_t)k + 2)*Ls + 4)]);
        const __m256d z26 = _mm256_loadu_pd(&zin[2*(((size_t)k + 3)*Ls + 4)]);
        const __m256d z35 = _mm256_loadu_pd(&zin[2*((size_t)k*Ls + 6)]);
        const __m256d z36 = _mm256_loadu_pd(&zin[2*(((size_t)k + 1)*Ls + 6)]);
        const __m256d z37 = _mm256_loadu_pd(&zin[2*(((size_t)k + 2)*Ls + 6)]);
        const __m256d z38 = _mm256_loadu_pd(&zin[2*(((size_t)k + 3)*Ls + 6)]);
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
        const __m256d z29 = _mm256_permute2f128_pd(z23, z25, 0x31);
        const __m256d z27 = _mm256_permute2f128_pd(z23, z25, 0x20);
        const __m256d z30 = _mm256_permute2f128_pd(z24, z26, 0x31);
        const __m256d z28 = _mm256_permute2f128_pd(z24, z26, 0x20);
        const __m256d z33 = _mm256_unpacklo_pd(z29, z30);
        const __m256d z34 = _mm256_unpackhi_pd(z29, z30);
        const __m256d z31 = _mm256_unpacklo_pd(z27, z28);
        const __m256d z32 = _mm256_unpackhi_pd(z27, z28);
        const __m256d z58 = _mm256_sub_pd(z19, z33);
        const __m256d z59 = _mm256_add_pd(z20, z34);
        const __m256d z60 = _mm256_mul_pd(_ZW0_c, z59);
        const __m256d z62 = _mm256_mul_pd(_ZW0_c, z58);
        const __m256d z66 = _mm256_sub_pd(z21, z31);
        const __m256d z67 = _mm256_add_pd(z22, z32);
        const __m256d z56 = _mm256_add_pd(z19, z33);
        const __m256d z57 = _mm256_sub_pd(z20, z34);
        const __m256d z68 = _mm256_mul_pd(_ZW1_c, z67);
        const __m256d z70 = _mm256_mul_pd(_ZW1_c, z66);
        const __m256d z61 = _mm256_fmadd_pd(_mm256_set1_pd(0.7818314824680298), z58, z60);
        const __m256d z63 = _mm256_fmadd_pd(_mm256_set1_pd(-0.7818314824680298), z59, z62);
        const __m256d z64 = _mm256_add_pd(z21, z31);
        const __m256d z65 = _mm256_sub_pd(z22, z32);
        const __m256d z69 = _mm256_fmadd_pd(_mm256_set1_pd(0.97492791218182362), z66, z68);
        const __m256d z71 = _mm256_fmadd_pd(_mm256_set1_pd(-0.97492791218182362), z67, z70);
        const __m256d z39 = _mm256_permute2f128_pd(z35, z37, 0x20);
        const __m256d z41 = _mm256_permute2f128_pd(z35, z37, 0x31);
        const __m256d z40 = _mm256_permute2f128_pd(z36, z38, 0x20);
        const __m256d z43 = _mm256_unpacklo_pd(z39, z40);
        const __m256d z44 = _mm256_unpackhi_pd(z39, z40);
        const __m256d z42 = _mm256_permute2f128_pd(z36, z38, 0x31);
        const __m256d z50 = _mm256_sub_pd(z9, z43);
        const __m256d z51 = _mm256_add_pd(z10, z44);
        const __m256d z45 = _mm256_unpacklo_pd(z41, z42);
        const __m256d z52 = _mm256_mul_pd(_ZW2_c, z51);
        const __m256d z54 = _mm256_mul_pd(_ZW2_c, z50);
        const __m256d z46 = _mm256_add_pd(z8, z45);
        const __m256d z47 = _mm256_sub_pd(z8, z45);
        const __m256d z48 = _mm256_add_pd(z9, z43);
        const __m256d z49 = _mm256_sub_pd(z10, z44);
        const __m256d z53 = _mm256_fmadd_pd(_mm256_set1_pd(0.43388373911755812), z50, z52);
        const __m256d z55 = _mm256_fmadd_pd(_mm256_set1_pd(-0.43388373911755812), z51, z54);
        const __m256d z76 = _mm256_mul_pd(_ZW3_c, z49);
        const __m256d z84 = _mm256_mul_pd(_ZW4_c, z49);
        const __m256d z92 = _mm256_mul_pd(_ZW5_c, z49);
        const __m256d z75 = _mm256_fmadd_pd(_mm256_set1_pd(1.2469796037174672), z48, z46);
        const __m256d z83 = _mm256_fmadd_pd(_mm256_set1_pd(-0.44504186791262867), z48, z46);
        const __m256d z91 = _mm256_fmadd_pd(_mm256_set1_pd(-1.8019377358048381), z48, z46);
        const __m256d z102 = _mm256_fmadd_pd(_mm256_set1_pd(1.2469796037174672), z55, z47);
        const __m256d z103 = _mm256_mul_pd(_ZW3_c, z53);
        const __m256d z110 = _mm256_fmadd_pd(_mm256_set1_pd(-0.44504186791262867), z55, z47);
        const __m256d z111 = _mm256_mul_pd(_ZW4_c, z53);
        const __m256d z118 = _mm256_fmadd_pd(_mm256_set1_pd(-1.8019377358048381), z55, z47);
        const __m256d z119 = _mm256_mul_pd(_ZW5_c, z53);
        const __m256d z72 = _mm256_fmadd_pd(_mm256_set1_pd(2), z48, z46);
        const __m256d z77 = _mm256_fmadd_pd(_mm256_set1_pd(-0.44504186791262867), z56, z75);
        const __m256d z78 = _mm256_fmadd_pd(_mm256_set1_pd(1.9498558243636472), z57, z76);
        const __m256d z85 = _mm256_fmadd_pd(_mm256_set1_pd(-1.8019377358048383), z56, z83);
        const __m256d z86 = _mm256_fmadd_pd(_mm256_set1_pd(-0.86776747823511602), z57, z84);
        const __m256d z93 = _mm256_fmadd_pd(_mm256_set1_pd(1.2469796037174667), z56, z91);
        const __m256d z94 = _mm256_fmadd_pd(_mm256_set1_pd(-1.5636629649360598), z57, z92);
        const __m256d z99 = _mm256_fmadd_pd(_mm256_set1_pd(2), z55, z47);
        const __m256d z104 = _mm256_fmadd_pd(_mm256_set1_pd(-0.44504186791262867), z63, z102);
        const __m256d z105 = _mm256_fmadd_pd(_mm256_set1_pd(1.9498558243636472), z61, z103);
        const __m256d z112 = _mm256_fmadd_pd(_mm256_set1_pd(-1.8019377358048383), z63, z110);
        const __m256d z113 = _mm256_fmadd_pd(_mm256_set1_pd(-0.86776747823511602), z61, z111);
        const __m256d z120 = _mm256_fmadd_pd(_mm256_set1_pd(1.2469796037174667), z63, z118);
        const __m256d z121 = _mm256_fmadd_pd(_mm256_set1_pd(-1.5636629649360598), z61, z119);
        const __m256d z73 = _mm256_fmadd_pd(_mm256_set1_pd(2), z56, z72);
        const __m256d z79 = _mm256_fmadd_pd(_mm256_set1_pd(-1.8019377358048381), z64, z77);
        const __m256d z80 = _mm256_fmadd_pd(_mm256_set1_pd(0.86776747823511646), z65, z78);
        const __m256d z87 = _mm256_fmadd_pd(_mm256_set1_pd(1.2469796037174667), z64, z85);
        const __m256d z88 = _mm256_fmadd_pd(_mm256_set1_pd(-1.5636629649360598), z65, z86);
        const __m256d z95 = _mm256_fmadd_pd(_mm256_set1_pd(-0.44504186791262867), z64, z93);
        const __m256d z96 = _mm256_fmadd_pd(_mm256_set1_pd(1.9498558243636472), z65, z94);
        const __m256d z100 = _mm256_fmadd_pd(_mm256_set1_pd(2), z63, z99);
        const __m256d z106 = _mm256_fmadd_pd(_mm256_set1_pd(-1.8019377358048381), z71, z104);
        const __m256d z107 = _mm256_fmadd_pd(_mm256_set1_pd(0.86776747823511646), z69, z105);
        const __m256d z114 = _mm256_fmadd_pd(_mm256_set1_pd(1.2469796037174667), z71, z112);
        const __m256d z115 = _mm256_fmadd_pd(_mm256_set1_pd(-1.5636629649360598), z69, z113);
        const __m256d z122 = _mm256_fmadd_pd(_mm256_set1_pd(-0.44504186791262867), z71, z120);
        const __m256d z123 = _mm256_fmadd_pd(_mm256_set1_pd(1.9498558243636472), z69, z121);
        const __m256d z74 = _mm256_fmadd_pd(_mm256_set1_pd(2), z64, z73);
        const __m256d z81 = _mm256_sub_pd(z79, z80);
        const __m256d z89 = _mm256_sub_pd(z87, z88);
        const __m256d z90 = _mm256_add_pd(z87, z88);
        const __m256d z97 = _mm256_sub_pd(z95, z96);
        const __m256d z98 = _mm256_add_pd(z95, z96);
        const __m256d z101 = _mm256_fmadd_pd(_mm256_set1_pd(2), z71, z100);
        const __m256d z108 = _mm256_sub_pd(z106, z107);
        const __m256d z116 = _mm256_sub_pd(z114, z115);
        const __m256d z117 = _mm256_add_pd(z114, z115);
        const __m256d z124 = _mm256_sub_pd(z122, z123);
        const __m256d z125 = _mm256_add_pd(z122, z123);
        const __m256d z82 = _mm256_add_pd(z79, z80);
        const __m256d z126 = _mm256_unpacklo_pd(z74, z101);
        const __m256d z127 = _mm256_unpackhi_pd(z74, z101);
        const __m256d z109 = _mm256_add_pd(z106, z107);
        const __m256d z150 = _mm256_unpacklo_pd(z82, z109);
        const __m256d z151 = _mm256_unpackhi_pd(z82, z109);
        const __m256d z128 = _mm256_unpacklo_pd(z81, z108);
        const __m256d z131 = _mm256_permute2f128_pd(z126, z128, 0x31);
        const __m256d z133 = _mm256_permute2f128_pd(z126, z128, 0x20);
        const __m256d z129 = _mm256_unpackhi_pd(z81, z108);
        const __m256d z130 = _mm256_permute2f128_pd(z127, z129, 0x31);
        const __m256d z132 = _mm256_permute2f128_pd(z127, z129, 0x20);
        const __m256d z134 = _mm256_unpacklo_pd(z89, z116);
        const __m256d z135 = _mm256_unpackhi_pd(z89, z116);
        const __m256d z136 = _mm256_unpacklo_pd(z97, z124);
        const __m256d z139 = _mm256_permute2f128_pd(z134, z136, 0x31);
        const __m256d z141 = _mm256_permute2f128_pd(z134, z136, 0x20);
        const __m256d z137 = _mm256_unpackhi_pd(z97, z124);
        const __m256d z138 = _mm256_permute2f128_pd(z135, z137, 0x31);
        const __m256d z140 = _mm256_permute2f128_pd(z135, z137, 0x20);
        const __m256d z142 = _mm256_unpacklo_pd(z98, z125);
        const __m256d z143 = _mm256_unpackhi_pd(z98, z125);
        const __m256d z144 = _mm256_unpacklo_pd(z90, z117);
        const __m256d z147 = _mm256_permute2f128_pd(z142, z144, 0x31);
        const __m256d z149 = _mm256_permute2f128_pd(z142, z144, 0x20);
        const __m256d z145 = _mm256_unpackhi_pd(z90, z117);
        const __m256d z146 = _mm256_permute2f128_pd(z143, z145, 0x31);
        const __m256d z148 = _mm256_permute2f128_pd(z143, z145, 0x20);
        _mm256_storeu_pd(&zout[(size_t)k*OLs + 0], z133);
        _mm256_storeu_pd(&zout[((size_t)k + 1)*OLs + 0], z132);
        _mm256_storeu_pd(&zout[((size_t)k + 2)*OLs + 0], z131);
        _mm256_storeu_pd(&zout[((size_t)k + 3)*OLs + 0], z130);
        _mm256_storeu_pd(&zout[(size_t)k*OLs + 4], z141);
        _mm256_storeu_pd(&zout[((size_t)k + 1)*OLs + 4], z140);
        _mm256_storeu_pd(&zout[((size_t)k + 2)*OLs + 4], z139);
        _mm256_storeu_pd(&zout[((size_t)k + 3)*OLs + 4], z138);
        _mm256_storeu_pd(&zout[(size_t)k*OLs + 8], z149);
        _mm256_storeu_pd(&zout[((size_t)k + 1)*OLs + 8], z148);
        _mm256_storeu_pd(&zout[((size_t)k + 2)*OLs + 8], z147);
        _mm256_storeu_pd(&zout[((size_t)k + 3)*OLs + 8], z146);
        _mm_storeu_pd(&zout[((size_t)k + 3)*OLs + 12], _mm256_extractf128_pd(z151, 1));
        _mm_storeu_pd(&zout[((size_t)k + 1)*OLs + 12], _mm256_castpd256_pd128(z151));
        _mm_storeu_pd(&zout[((size_t)k + 2)*OLs + 12], _mm256_extractf128_pd(z150, 1));
        _mm_storeu_pd(&zout[(size_t)k*OLs + 12], _mm256_castpd256_pd128(z150));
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
        const __m128d z11 = _mm_loadu_pd(&x0[6]);
        const __m128d z12 = _mm_loadu_pd(&x1[6]);
        const __m128d z15 = _mm_loadu_pd(&x0[8]);
        const __m128d z16 = _mm_loadu_pd(&x1[8]);
        const __m128d z19 = _mm_loadu_pd(&x0[10]);
        const __m128d z20 = _mm_loadu_pd(&x1[10]);
        const __m128d z23 = _mm_loadu_pd(&x0[12]);
        const __m128d z24 = _mm_loadu_pd(&x1[12]);
        const __m128d z27 = _mm_loadu_pd(&x0[14]);
        const __m128d z28 = _mm_loadu_pd(&x1[14]);
        const __m128d z2 = _mm_unpacklo_pd(z0, z1);
        const __m128d z5 = _mm_unpacklo_pd(z3, z4);
        const __m128d z6 = _mm_unpackhi_pd(z3, z4);
        const __m128d z9 = _mm_unpacklo_pd(z7, z8);
        const __m128d z10 = _mm_unpackhi_pd(z7, z8);
        const __m128d z13 = _mm_unpacklo_pd(z11, z12);
        const __m128d z14 = _mm_unpackhi_pd(z11, z12);
        const __m128d z17 = _mm_unpacklo_pd(z15, z16);
        const __m128d z18 = _mm_unpackhi_pd(z15, z16);
        const __m128d z50 = _mm_sub_pd(z13, z17);
        const __m128d z51 = _mm_add_pd(z14, z18);
        const __m128d z52 = _mm_mul_pd(_ZW6_c, z51);
        const __m128d z54 = _mm_mul_pd(_ZW6_c, z50);
        const __m128d z48 = _mm_add_pd(z13, z17);
        const __m128d z49 = _mm_sub_pd(z14, z18);
        const __m128d z53 = _mm_fmadd_pd(_mm_set1_pd(0.97492791218182362), z50, z52);
        const __m128d z55 = _mm_fmadd_pd(_mm_set1_pd(-0.97492791218182362), z51, z54);
        const __m128d z21 = _mm_unpacklo_pd(z19, z20);
        const __m128d z22 = _mm_unpackhi_pd(z19, z20);
        const __m128d z42 = _mm_sub_pd(z9, z21);
        const __m128d z43 = _mm_add_pd(z10, z22);
        const __m128d z44 = _mm_mul_pd(_ZW7_c, z43);
        const __m128d z46 = _mm_mul_pd(_ZW7_c, z42);
        const __m128d z40 = _mm_add_pd(z9, z21);
        const __m128d z41 = _mm_sub_pd(z10, z22);
        const __m128d z45 = _mm_fmadd_pd(_mm_set1_pd(0.7818314824680298), z42, z44);
        const __m128d z47 = _mm_fmadd_pd(_mm_set1_pd(-0.7818314824680298), z43, z46);
        const __m128d z25 = _mm_unpacklo_pd(z23, z24);
        const __m128d z26 = _mm_unpackhi_pd(z23, z24);
        const __m128d z34 = _mm_sub_pd(z5, z25);
        const __m128d z35 = _mm_add_pd(z6, z26);
        const __m128d z36 = _mm_mul_pd(_ZW8_c, z35);
        const __m128d z38 = _mm_mul_pd(_ZW8_c, z34);
        const __m128d z32 = _mm_add_pd(z5, z25);
        const __m128d z33 = _mm_sub_pd(z6, z26);
        const __m128d z37 = _mm_fmadd_pd(_mm_set1_pd(0.43388373911755812), z34, z36);
        const __m128d z39 = _mm_fmadd_pd(_mm_set1_pd(-0.43388373911755812), z35, z38);
        const __m128d z60 = _mm_mul_pd(_ZW9_c, z33);
        const __m128d z68 = _mm_mul_pd(_ZW10_c, z33);
        const __m128d z76 = _mm_mul_pd(_ZW11_c, z33);
        const __m128d z87 = _mm_mul_pd(_ZW9_c, z37);
        const __m128d z95 = _mm_mul_pd(_ZW10_c, z37);
        const __m128d z103 = _mm_mul_pd(_ZW11_c, z37);
        const __m128d z62 = _mm_fmadd_pd(_mm_set1_pd(1.9498558243636472), z41, z60);
        const __m128d z70 = _mm_fmadd_pd(_mm_set1_pd(-0.86776747823511602), z41, z68);
        const __m128d z78 = _mm_fmadd_pd(_mm_set1_pd(-1.5636629649360598), z41, z76);
        const __m128d z89 = _mm_fmadd_pd(_mm_set1_pd(1.9498558243636472), z45, z87);
        const __m128d z97 = _mm_fmadd_pd(_mm_set1_pd(-0.86776747823511602), z45, z95);
        const __m128d z105 = _mm_fmadd_pd(_mm_set1_pd(-1.5636629649360598), z45, z103);
        const __m128d z64 = _mm_fmadd_pd(_mm_set1_pd(0.86776747823511646), z49, z62);
        const __m128d z72 = _mm_fmadd_pd(_mm_set1_pd(-1.5636629649360598), z49, z70);
        const __m128d z80 = _mm_fmadd_pd(_mm_set1_pd(1.9498558243636472), z49, z78);
        const __m128d z91 = _mm_fmadd_pd(_mm_set1_pd(0.86776747823511646), z53, z89);
        const __m128d z99 = _mm_fmadd_pd(_mm_set1_pd(-1.5636629649360598), z53, z97);
        const __m128d z107 = _mm_fmadd_pd(_mm_set1_pd(1.9498558243636472), z53, z105);
        const __m128d z29 = _mm_unpacklo_pd(z27, z28);
        const __m128d z30 = _mm_add_pd(z2, z29);
        const __m128d z31 = _mm_sub_pd(z2, z29);
        const __m128d z59 = _mm_fmadd_pd(_mm_set1_pd(1.2469796037174672), z32, z30);
        const __m128d z67 = _mm_fmadd_pd(_mm_set1_pd(-0.44504186791262867), z32, z30);
        const __m128d z75 = _mm_fmadd_pd(_mm_set1_pd(-1.8019377358048381), z32, z30);
        const __m128d z86 = _mm_fmadd_pd(_mm_set1_pd(1.2469796037174672), z39, z31);
        const __m128d z94 = _mm_fmadd_pd(_mm_set1_pd(-0.44504186791262867), z39, z31);
        const __m128d z102 = _mm_fmadd_pd(_mm_set1_pd(-1.8019377358048381), z39, z31);
        const __m128d z56 = _mm_fmadd_pd(_mm_set1_pd(2), z32, z30);
        const __m128d z61 = _mm_fmadd_pd(_mm_set1_pd(-0.44504186791262867), z40, z59);
        const __m128d z69 = _mm_fmadd_pd(_mm_set1_pd(-1.8019377358048383), z40, z67);
        const __m128d z77 = _mm_fmadd_pd(_mm_set1_pd(1.2469796037174667), z40, z75);
        const __m128d z83 = _mm_fmadd_pd(_mm_set1_pd(2), z39, z31);
        const __m128d z88 = _mm_fmadd_pd(_mm_set1_pd(-0.44504186791262867), z47, z86);
        const __m128d z96 = _mm_fmadd_pd(_mm_set1_pd(-1.8019377358048383), z47, z94);
        const __m128d z104 = _mm_fmadd_pd(_mm_set1_pd(1.2469796037174667), z47, z102);
        const __m128d z57 = _mm_fmadd_pd(_mm_set1_pd(2), z40, z56);
        const __m128d z63 = _mm_fmadd_pd(_mm_set1_pd(-1.8019377358048381), z48, z61);
        const __m128d z71 = _mm_fmadd_pd(_mm_set1_pd(1.2469796037174667), z48, z69);
        const __m128d z79 = _mm_fmadd_pd(_mm_set1_pd(-0.44504186791262867), z48, z77);
        const __m128d z84 = _mm_fmadd_pd(_mm_set1_pd(2), z47, z83);
        const __m128d z90 = _mm_fmadd_pd(_mm_set1_pd(-1.8019377358048381), z55, z88);
        const __m128d z98 = _mm_fmadd_pd(_mm_set1_pd(1.2469796037174667), z55, z96);
        const __m128d z106 = _mm_fmadd_pd(_mm_set1_pd(-0.44504186791262867), z55, z104);
        const __m128d z58 = _mm_fmadd_pd(_mm_set1_pd(2), z48, z57);
        const __m128d z65 = _mm_sub_pd(z63, z64);
        const __m128d z66 = _mm_add_pd(z63, z64);
        const __m128d z73 = _mm_sub_pd(z71, z72);
        const __m128d z74 = _mm_add_pd(z71, z72);
        const __m128d z81 = _mm_sub_pd(z79, z80);
        const __m128d z82 = _mm_add_pd(z79, z80);
        const __m128d z85 = _mm_fmadd_pd(_mm_set1_pd(2), z55, z84);
        const __m128d z110 = _mm_unpacklo_pd(z58, z85);
        const __m128d z111 = _mm_unpackhi_pd(z58, z85);
        const __m128d z92 = _mm_sub_pd(z90, z91);
        const __m128d z112 = _mm_unpacklo_pd(z65, z92);
        const __m128d z113 = _mm_unpackhi_pd(z65, z92);
        const __m128d z93 = _mm_add_pd(z90, z91);
        const __m128d z122 = _mm_unpacklo_pd(z66, z93);
        const __m128d z123 = _mm_unpackhi_pd(z66, z93);
        const __m128d z100 = _mm_sub_pd(z98, z99);
        const __m128d z114 = _mm_unpacklo_pd(z73, z100);
        const __m128d z115 = _mm_unpackhi_pd(z73, z100);
        const __m128d z101 = _mm_add_pd(z98, z99);
        const __m128d z120 = _mm_unpacklo_pd(z74, z101);
        const __m128d z121 = _mm_unpackhi_pd(z74, z101);
        const __m128d z108 = _mm_sub_pd(z106, z107);
        const __m128d z116 = _mm_unpacklo_pd(z81, z108);
        const __m128d z117 = _mm_unpackhi_pd(z81, z108);
        const __m128d z109 = _mm_add_pd(z106, z107);
        const __m128d z118 = _mm_unpacklo_pd(z82, z109);
        const __m128d z119 = _mm_unpackhi_pd(z82, z109);
        _mm_storeu_pd(&y0[0], z110);
        _mm_storeu_pd(&y1[0], z111);
        _mm_storeu_pd(&y0[2], z112);
        _mm_storeu_pd(&y1[2], z113);
        _mm_storeu_pd(&y0[4], z114);
        _mm_storeu_pd(&y1[4], z115);
        _mm_storeu_pd(&y0[6], z116);
        _mm_storeu_pd(&y1[6], z117);
        _mm_storeu_pd(&y0[8], z118);
        _mm_storeu_pd(&y1[8], z119);
        _mm_storeu_pd(&y0[10], z120);
        _mm_storeu_pd(&y1[10], z121);
        _mm_storeu_pd(&y0[12], z122);
        _mm_storeu_pd(&y1[12], z123);
        }
        k += 2;
    }
}
