/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix13_z_r2zr_fwd_avx2 - the forward DFT of 13 real points of each row of a batch.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   Each of `count` rows is one whole real transform. The 13 real values of row k are
 *   zin[k*Ls + j], j = 0..12, and its bins 0..6, the half of the spectrum that a real input does
 *   not repeat, go to zout[2*(k*OLs + p)]. The arithmetic is real throughout, and the bin 0 is
 *   stored with an imaginary part of zero. A lane is a row. In place is legal, with zout = zin
 *   and Ls = 2*OLs.
 *   No twiddle table: tw_re, tw_im, Gs and OGs are not used.
 *   Any count of at least 1. The main loop takes 4 rows for each iteration; the rows that are
 *   left run two at a time in 128-bit vectors, and a single last row runs in both lanes.
 *
 * Figures, one iteration of the main loop: 4 rows
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             90: 18 add/sub, 6 mul, 66 fused multiply-add, 0 sign flips
 *   shuffles               55
 *   loads / stores         16 / 16
 *   values alive at once   25 at most, in the order written
 *   stack, GCC 16.2 -O3    37 stores, 31 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 13 --cil-r2zr --isa avx2 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m256d _ZW0_c = { -0.46472317204376851, -0.46472317204376851, -0.46472317204376851, -0.46472317204376851 };
static const __m256d _ZW0_s = { -0, 0, -0, 0 };
static const __m256d _ZW1_c = { -0.82298386589365635, -0.82298386589365635, -0.82298386589365635, -0.82298386589365635 };
static const __m256d _ZW1_s = { -0, 0, -0, 0 };
static const __m128d _ZW10_c = { -0.66312265824079519, -0.66312265824079519 };
static const __m128d _ZW10_s = { -0, 0 };
static const __m128d _ZW11_c = { -0.23931566428755768, -0.23931566428755768 };
static const __m128d _ZW11_s = { -0, 0 };
static const __m256d _ZW2_c = { -0.99270887409805397, -0.99270887409805397, -0.99270887409805397, -0.99270887409805397 };
static const __m256d _ZW2_s = { -0, 0, -0, 0 };
static const __m256d _ZW3_c = { -0.93501624268541483, -0.93501624268541483, -0.93501624268541483, -0.93501624268541483 };
static const __m256d _ZW3_s = { -0, 0, -0, 0 };
static const __m256d _ZW4_c = { -0.66312265824079519, -0.66312265824079519, -0.66312265824079519, -0.66312265824079519 };
static const __m256d _ZW4_s = { -0, 0, -0, 0 };
static const __m256d _ZW5_c = { -0.23931566428755768, -0.23931566428755768, -0.23931566428755768, -0.23931566428755768 };
static const __m256d _ZW5_s = { -0, 0, -0, 0 };
static const __m128d _ZW6_c = { -0.46472317204376851, -0.46472317204376851 };
static const __m128d _ZW6_s = { -0, 0 };
static const __m128d _ZW7_c = { -0.82298386589365635, -0.82298386589365635 };
static const __m128d _ZW7_s = { -0, 0 };
static const __m128d _ZW8_c = { -0.99270887409805397, -0.99270887409805397 };
static const __m128d _ZW8_s = { -0, 0 };
static const __m128d _ZW9_c = { -0.93501624268541483, -0.93501624268541483 };
static const __m128d _ZW9_s = { -0, 0 };

__attribute__((target("avx2,fma")))
void radix13_z_r2zr_fwd_avx2(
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
        const __m256d z0 = _mm256_loadu_pd(&zin[(size_t)k*Ls + 0]);
        const __m256d z1 = _mm256_loadu_pd(&zin[((size_t)k + 1)*Ls + 0]);
        const __m256d z2 = _mm256_loadu_pd(&zin[((size_t)k + 2)*Ls + 0]);
        const __m256d z3 = _mm256_loadu_pd(&zin[((size_t)k + 3)*Ls + 0]);
        const __m256d z12 = _mm256_loadu_pd(&zin[(size_t)k*Ls + 4]);
        const __m256d z13 = _mm256_loadu_pd(&zin[((size_t)k + 1)*Ls + 4]);
        const __m256d z14 = _mm256_loadu_pd(&zin[((size_t)k + 2)*Ls + 4]);
        const __m256d z15 = _mm256_loadu_pd(&zin[((size_t)k + 3)*Ls + 4]);
        const __m256d z24 = _mm256_loadu_pd(&zin[(size_t)k*Ls + 8]);
        const __m256d z25 = _mm256_loadu_pd(&zin[((size_t)k + 1)*Ls + 8]);
        const __m256d z26 = _mm256_loadu_pd(&zin[((size_t)k + 2)*Ls + 8]);
        const __m256d z27 = _mm256_loadu_pd(&zin[((size_t)k + 3)*Ls + 8]);
        const __m256d z36 = _mm256_loadu_pd(&zin[(size_t)k*Ls + 9]);
        const __m256d z37 = _mm256_loadu_pd(&zin[((size_t)k + 1)*Ls + 9]);
        const __m256d z38 = _mm256_loadu_pd(&zin[((size_t)k + 2)*Ls + 9]);
        const __m256d z39 = _mm256_loadu_pd(&zin[((size_t)k + 3)*Ls + 9]);
        const __m256d z138 = _mm256_setzero_pd();
        const __m256d z5 = _mm256_unpackhi_pd(z0, z1);
        const __m256d z4 = _mm256_unpacklo_pd(z0, z1);
        const __m256d z7 = _mm256_unpackhi_pd(z2, z3);
        const __m256d z6 = _mm256_unpacklo_pd(z2, z3);
        const __m256d z10 = _mm256_permute2f128_pd(z5, z7, 0x20);
        const __m256d z9 = _mm256_permute2f128_pd(z4, z6, 0x31);
        const __m256d z11 = _mm256_permute2f128_pd(z4, z6, 0x20);
        const __m256d z8 = _mm256_permute2f128_pd(z5, z7, 0x31);
        const __m256d z16 = _mm256_unpacklo_pd(z12, z13);
        const __m256d z17 = _mm256_unpackhi_pd(z12, z13);
        const __m256d z18 = _mm256_unpacklo_pd(z14, z15);
        const __m256d z19 = _mm256_unpackhi_pd(z14, z15);
        const __m256d z23 = _mm256_permute2f128_pd(z16, z18, 0x20);
        const __m256d z22 = _mm256_permute2f128_pd(z17, z19, 0x20);
        const __m256d z20 = _mm256_permute2f128_pd(z17, z19, 0x31);
        const __m256d z21 = _mm256_permute2f128_pd(z16, z18, 0x31);
        const __m256d z53 = _mm256_add_pd(z21, z20);
        const __m256d z59 = _mm256_sub_pd(z21, z20);
        const __m256d z29 = _mm256_unpackhi_pd(z24, z25);
        const __m256d z28 = _mm256_unpacklo_pd(z24, z25);
        const __m256d z31 = _mm256_unpackhi_pd(z26, z27);
        const __m256d z30 = _mm256_unpacklo_pd(z26, z27);
        const __m256d z32 = _mm256_permute2f128_pd(z29, z31, 0x31);
        const __m256d z33 = _mm256_permute2f128_pd(z28, z30, 0x31);
        const __m256d z49 = _mm256_add_pd(z9, z32);
        const __m256d z55 = _mm256_sub_pd(z9, z32);
        const __m256d z34 = _mm256_permute2f128_pd(z29, z31, 0x20);
        const __m256d z50 = _mm256_add_pd(z8, z33);
        const __m256d z56 = _mm256_sub_pd(z8, z33);
        const __m256d z35 = _mm256_permute2f128_pd(z28, z30, 0x20);
        const __m256d z51 = _mm256_add_pd(z23, z34);
        const __m256d z57 = _mm256_sub_pd(z23, z34);
        const __m256d z52 = _mm256_add_pd(z22, z35);
        const __m256d z58 = _mm256_sub_pd(z22, z35);
        const __m256d z41 = _mm256_unpackhi_pd(z36, z37);
        const __m256d z43 = _mm256_unpackhi_pd(z38, z39);
        const __m256d z44 = _mm256_permute2f128_pd(z41, z43, 0x31);
        const __m256d z48 = _mm256_add_pd(z10, z44);
        const __m256d z54 = _mm256_sub_pd(z10, z44);
        const __m256d z60 = _mm256_add_pd(z11, z48);
        const __m256d z66 = _mm256_fmadd_pd(_mm256_set1_pd(0.88545602565320991), z48, z11);
        const __m256d z67 = _mm256_mul_pd(_ZW0_c, z54);
        const __m256d z78 = _mm256_fmadd_pd(_mm256_set1_pd(0.56806474673115592), z48, z11);
        const __m256d z79 = _mm256_mul_pd(_ZW1_c, z54);
        const __m256d z90 = _mm256_fmadd_pd(_mm256_set1_pd(0.12053668025532301), z48, z11);
        const __m256d z91 = _mm256_mul_pd(_ZW2_c, z54);
        const __m256d z102 = _mm256_fmadd_pd(_mm256_set1_pd(-0.35460488704253545), z48, z11);
        const __m256d z103 = _mm256_mul_pd(_ZW3_c, z54);
        const __m256d z114 = _mm256_fmadd_pd(_mm256_set1_pd(-0.74851074817110119), z48, z11);
        const __m256d z115 = _mm256_mul_pd(_ZW4_c, z54);
        const __m256d z126 = _mm256_fmadd_pd(_mm256_set1_pd(-0.97094181742605201), z48, z11);
        const __m256d z127 = _mm256_mul_pd(_ZW5_c, z54);
        const __m256d z61 = _mm256_add_pd(z60, z49);
        const __m256d z68 = _mm256_fmadd_pd(_mm256_set1_pd(0.56806474673115592), z49, z66);
        const __m256d z69 = _mm256_fmadd_pd(_mm256_set1_pd(-0.82298386589365635), z55, z67);
        const __m256d z80 = _mm256_fmadd_pd(_mm256_set1_pd(-0.35460488704253545), z49, z78);
        const __m256d z81 = _mm256_fmadd_pd(_mm256_set1_pd(-0.93501624268541483), z55, z79);
        const __m256d z92 = _mm256_fmadd_pd(_mm256_set1_pd(-0.97094181742605201), z49, z90);
        const __m256d z93 = _mm256_fmadd_pd(_mm256_set1_pd(-0.23931566428755768), z55, z91);
        const __m256d z104 = _mm256_fmadd_pd(_mm256_set1_pd(-0.7485107481711013), z49, z102);
        const __m256d z105 = _mm256_fmadd_pd(_mm256_set1_pd(0.66312265824079497), z55, z103);
        const __m256d z116 = _mm256_fmadd_pd(_mm256_set1_pd(0.1205366802553232), z49, z114);
        const __m256d z117 = _mm256_fmadd_pd(_mm256_set1_pd(0.99270887409805397), z55, z115);
        const __m256d z62 = _mm256_add_pd(z61, z50);
        const __m256d z70 = _mm256_fmadd_pd(_mm256_set1_pd(0.12053668025532301), z50, z68);
        const __m256d z71 = _mm256_fmadd_pd(_mm256_set1_pd(-0.99270887409805397), z56, z69);
        const __m256d z82 = _mm256_fmadd_pd(_mm256_set1_pd(-0.97094181742605201), z50, z80);
        const __m256d z83 = _mm256_fmadd_pd(_mm256_set1_pd(-0.23931566428755768), z56, z81);
        const __m256d z94 = _mm256_fmadd_pd(_mm256_set1_pd(-0.3546048870425359), z50, z92);
        const __m256d z95 = _mm256_fmadd_pd(_mm256_set1_pd(0.93501624268541472), z56, z93);
        const __m256d z106 = _mm256_fmadd_pd(_mm256_set1_pd(0.88545602565321002), z50, z104);
        const __m256d z107 = _mm256_fmadd_pd(_mm256_set1_pd(0.4647231720437684), z56, z105);
        const __m256d z118 = _mm256_fmadd_pd(_mm256_set1_pd(0.56806474673115592), z50, z116);
        const __m256d z119 = _mm256_fmadd_pd(_mm256_set1_pd(-0.82298386589365635), z56, z117);
        const __m256d z128 = _mm256_fmadd_pd(_mm256_set1_pd(0.88545602565321002), z49, z126);
        const __m256d z129 = _mm256_fmadd_pd(_mm256_set1_pd(0.4647231720437684), z55, z127);
        const __m256d z63 = _mm256_add_pd(z62, z51);
        const __m256d z72 = _mm256_fmadd_pd(_mm256_set1_pd(-0.35460488704253545), z51, z70);
        const __m256d z73 = _mm256_fmadd_pd(_mm256_set1_pd(-0.93501624268541483), z57, z71);
        const __m256d z84 = _mm256_fmadd_pd(_mm256_set1_pd(-0.7485107481711013), z51, z82);
        const __m256d z85 = _mm256_fmadd_pd(_mm256_set1_pd(0.66312265824079497), z57, z83);
        const __m256d z96 = _mm256_fmadd_pd(_mm256_set1_pd(0.88545602565321002), z51, z94);
        const __m256d z97 = _mm256_fmadd_pd(_mm256_set1_pd(0.4647231720437684), z57, z95);
        const __m256d z108 = _mm256_fmadd_pd(_mm256_set1_pd(0.12053668025532301), z51, z106);
        const __m256d z109 = _mm256_fmadd_pd(_mm256_set1_pd(-0.99270887409805397), z57, z107);
        const __m256d z120 = _mm256_fmadd_pd(_mm256_set1_pd(-0.97094181742605212), z51, z118);
        const __m256d z121 = _mm256_fmadd_pd(_mm256_set1_pd(0.23931566428755743), z57, z119);
        const __m256d z130 = _mm256_fmadd_pd(_mm256_set1_pd(-0.74851074817110119), z50, z128);
        const __m256d z131 = _mm256_fmadd_pd(_mm256_set1_pd(-0.66312265824079519), z56, z129);
        const __m256d z64 = _mm256_add_pd(z63, z52);
        const __m256d z74 = _mm256_fmadd_pd(_mm256_set1_pd(-0.74851074817110119), z52, z72);
        const __m256d z75 = _mm256_fmadd_pd(_mm256_set1_pd(-0.66312265824079519), z58, z73);
        const __m256d z86 = _mm256_fmadd_pd(_mm256_set1_pd(0.1205366802553232), z52, z84);
        const __m256d z87 = _mm256_fmadd_pd(_mm256_set1_pd(0.99270887409805397), z58, z85);
        const __m256d z98 = _mm256_fmadd_pd(_mm256_set1_pd(0.56806474673115592), z52, z96);
        const __m256d z99 = _mm256_fmadd_pd(_mm256_set1_pd(-0.82298386589365635), z58, z97);
        const __m256d z110 = _mm256_fmadd_pd(_mm256_set1_pd(-0.97094181742605212), z52, z108);
        const __m256d z111 = _mm256_fmadd_pd(_mm256_set1_pd(0.23931566428755743), z58, z109);
        const __m256d z122 = _mm256_fmadd_pd(_mm256_set1_pd(0.88545602565321002), z52, z120);
        const __m256d z123 = _mm256_fmadd_pd(_mm256_set1_pd(0.4647231720437684), z58, z121);
        const __m256d z132 = _mm256_fmadd_pd(_mm256_set1_pd(0.56806474673115481), z51, z130);
        const __m256d z133 = _mm256_fmadd_pd(_mm256_set1_pd(0.82298386589365702), z57, z131);
        const __m256d z65 = _mm256_add_pd(z64, z53);
        const __m256d z76 = _mm256_fmadd_pd(_mm256_set1_pd(-0.97094181742605201), z53, z74);
        const __m256d z77 = _mm256_fmadd_pd(_mm256_set1_pd(-0.23931566428755768), z59, z75);
        const __m256d z88 = _mm256_fmadd_pd(_mm256_set1_pd(0.88545602565321002), z53, z86);
        const __m256d z89 = _mm256_fmadd_pd(_mm256_set1_pd(0.4647231720437684), z59, z87);
        const __m256d z100 = _mm256_fmadd_pd(_mm256_set1_pd(-0.74851074817110119), z53, z98);
        const __m256d z101 = _mm256_fmadd_pd(_mm256_set1_pd(-0.66312265824079519), z59, z99);
        const __m256d z112 = _mm256_fmadd_pd(_mm256_set1_pd(0.56806474673115481), z53, z110);
        const __m256d z113 = _mm256_fmadd_pd(_mm256_set1_pd(0.82298386589365702), z59, z111);
        const __m256d z124 = _mm256_fmadd_pd(_mm256_set1_pd(-0.35460488704253545), z53, z122);
        const __m256d z125 = _mm256_fmadd_pd(_mm256_set1_pd(-0.93501624268541483), z59, z123);
        const __m256d z134 = _mm256_fmadd_pd(_mm256_set1_pd(-0.35460488704253545), z52, z132);
        const __m256d z135 = _mm256_fmadd_pd(_mm256_set1_pd(-0.93501624268541483), z58, z133);
        const __m256d z136 = _mm256_fmadd_pd(_mm256_set1_pd(0.1205366802553232), z53, z134);
        const __m256d z137 = _mm256_fmadd_pd(_mm256_set1_pd(0.99270887409805397), z59, z135);
        const __m256d z163 = _mm256_unpacklo_pd(z136, z137);
        const __m256d z164 = _mm256_unpackhi_pd(z136, z137);
        const __m256d z141 = _mm256_unpacklo_pd(z76, z77);
        const __m256d z142 = _mm256_unpackhi_pd(z76, z77);
        const __m256d z147 = _mm256_unpacklo_pd(z88, z89);
        const __m256d z148 = _mm256_unpackhi_pd(z88, z89);
        const __m256d z149 = _mm256_unpacklo_pd(z100, z101);
        const __m256d z151 = _mm256_permute2f128_pd(z147, z149, 0x20);
        const __m256d z152 = _mm256_permute2f128_pd(z147, z149, 0x31);
        const __m256d z150 = _mm256_unpackhi_pd(z100, z101);
        const __m256d z153 = _mm256_permute2f128_pd(z148, z150, 0x20);
        const __m256d z154 = _mm256_permute2f128_pd(z148, z150, 0x31);
        const __m256d z155 = _mm256_unpacklo_pd(z112, z113);
        const __m256d z156 = _mm256_unpackhi_pd(z112, z113);
        const __m256d z157 = _mm256_unpacklo_pd(z124, z125);
        const __m256d z159 = _mm256_permute2f128_pd(z155, z157, 0x20);
        const __m256d z160 = _mm256_permute2f128_pd(z155, z157, 0x31);
        const __m256d z158 = _mm256_unpackhi_pd(z124, z125);
        const __m256d z161 = _mm256_permute2f128_pd(z156, z158, 0x20);
        const __m256d z162 = _mm256_permute2f128_pd(z156, z158, 0x31);
        const __m256d z139 = _mm256_unpacklo_pd(z65, z138);
        const __m256d z143 = _mm256_permute2f128_pd(z139, z141, 0x20);
        const __m256d z144 = _mm256_permute2f128_pd(z139, z141, 0x31);
        const __m256d z140 = _mm256_unpackhi_pd(z65, z138);
        const __m256d z145 = _mm256_permute2f128_pd(z140, z142, 0x20);
        const __m256d z146 = _mm256_permute2f128_pd(z140, z142, 0x31);
        _mm256_storeu_pd(&zout[2*((size_t)k*OLs + 0)], z143);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 0)], z145);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 0)], z144);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 0)], z146);
        _mm256_storeu_pd(&zout[2*((size_t)k*OLs + 2)], z151);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 2)], z153);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 2)], z152);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 2)], z154);
        _mm256_storeu_pd(&zout[2*((size_t)k*OLs + 4)], z159);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 4)], z161);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 4)], z160);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 4)], z162);
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 6)], _mm256_extractf128_pd(z164, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 6)], _mm256_castpd256_pd128(z164));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 6)], _mm256_extractf128_pd(z163, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 6)], _mm256_castpd256_pd128(z163));
        }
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
        const __m128d z12 = _mm_loadu_pd(&x0[6]);
        const __m128d z13 = _mm_loadu_pd(&x1[6]);
        const __m128d z16 = _mm_loadu_pd(&x0[8]);
        const __m128d z17 = _mm_loadu_pd(&x1[8]);
        const __m128d z20 = _mm_loadu_pd(&x0[10]);
        const __m128d z21 = _mm_loadu_pd(&x1[10]);
        const __m128d z24 = _mm_loadu_pd(&x0[11]);
        const __m128d z25 = _mm_loadu_pd(&x1[11]);
        const __m128d z118 = _mm_setzero_pd();
        const __m128d z2 = _mm_unpackhi_pd(z0, z1);
        const __m128d z3 = _mm_unpacklo_pd(z0, z1);
        const __m128d z7 = _mm_unpacklo_pd(z4, z5);
        const __m128d z6 = _mm_unpackhi_pd(z4, z5);
        const __m128d z11 = _mm_unpacklo_pd(z8, z9);
        const __m128d z10 = _mm_unpackhi_pd(z8, z9);
        const __m128d z14 = _mm_unpackhi_pd(z12, z13);
        const __m128d z15 = _mm_unpacklo_pd(z12, z13);
        const __m128d z33 = _mm_add_pd(z15, z14);
        const __m128d z39 = _mm_sub_pd(z15, z14);
        const __m128d z18 = _mm_unpackhi_pd(z16, z17);
        const __m128d z19 = _mm_unpacklo_pd(z16, z17);
        const __m128d z31 = _mm_add_pd(z11, z18);
        const __m128d z37 = _mm_sub_pd(z11, z18);
        const __m128d z32 = _mm_add_pd(z10, z19);
        const __m128d z38 = _mm_sub_pd(z10, z19);
        const __m128d z22 = _mm_unpackhi_pd(z20, z21);
        const __m128d z23 = _mm_unpacklo_pd(z20, z21);
        const __m128d z29 = _mm_add_pd(z7, z22);
        const __m128d z35 = _mm_sub_pd(z7, z22);
        const __m128d z30 = _mm_add_pd(z6, z23);
        const __m128d z36 = _mm_sub_pd(z6, z23);
        const __m128d z26 = _mm_unpackhi_pd(z24, z25);
        const __m128d z28 = _mm_add_pd(z2, z26);
        const __m128d z34 = _mm_sub_pd(z2, z26);
        const __m128d z40 = _mm_add_pd(z3, z28);
        const __m128d z46 = _mm_fmadd_pd(_mm_set1_pd(0.88545602565320991), z28, z3);
        const __m128d z47 = _mm_mul_pd(_ZW6_c, z34);
        const __m128d z58 = _mm_fmadd_pd(_mm_set1_pd(0.56806474673115592), z28, z3);
        const __m128d z59 = _mm_mul_pd(_ZW7_c, z34);
        const __m128d z70 = _mm_fmadd_pd(_mm_set1_pd(0.12053668025532301), z28, z3);
        const __m128d z71 = _mm_mul_pd(_ZW8_c, z34);
        const __m128d z82 = _mm_fmadd_pd(_mm_set1_pd(-0.35460488704253545), z28, z3);
        const __m128d z83 = _mm_mul_pd(_ZW9_c, z34);
        const __m128d z94 = _mm_fmadd_pd(_mm_set1_pd(-0.74851074817110119), z28, z3);
        const __m128d z95 = _mm_mul_pd(_ZW10_c, z34);
        const __m128d z106 = _mm_fmadd_pd(_mm_set1_pd(-0.97094181742605201), z28, z3);
        const __m128d z107 = _mm_mul_pd(_ZW11_c, z34);
        const __m128d z41 = _mm_add_pd(z40, z29);
        const __m128d z48 = _mm_fmadd_pd(_mm_set1_pd(0.56806474673115592), z29, z46);
        const __m128d z49 = _mm_fmadd_pd(_mm_set1_pd(-0.82298386589365635), z35, z47);
        const __m128d z60 = _mm_fmadd_pd(_mm_set1_pd(-0.35460488704253545), z29, z58);
        const __m128d z61 = _mm_fmadd_pd(_mm_set1_pd(-0.93501624268541483), z35, z59);
        const __m128d z72 = _mm_fmadd_pd(_mm_set1_pd(-0.97094181742605201), z29, z70);
        const __m128d z73 = _mm_fmadd_pd(_mm_set1_pd(-0.23931566428755768), z35, z71);
        const __m128d z84 = _mm_fmadd_pd(_mm_set1_pd(-0.7485107481711013), z29, z82);
        const __m128d z85 = _mm_fmadd_pd(_mm_set1_pd(0.66312265824079497), z35, z83);
        const __m128d z96 = _mm_fmadd_pd(_mm_set1_pd(0.1205366802553232), z29, z94);
        const __m128d z97 = _mm_fmadd_pd(_mm_set1_pd(0.99270887409805397), z35, z95);
        const __m128d z108 = _mm_fmadd_pd(_mm_set1_pd(0.88545602565321002), z29, z106);
        const __m128d z109 = _mm_fmadd_pd(_mm_set1_pd(0.4647231720437684), z35, z107);
        const __m128d z42 = _mm_add_pd(z41, z30);
        const __m128d z50 = _mm_fmadd_pd(_mm_set1_pd(0.12053668025532301), z30, z48);
        const __m128d z51 = _mm_fmadd_pd(_mm_set1_pd(-0.99270887409805397), z36, z49);
        const __m128d z62 = _mm_fmadd_pd(_mm_set1_pd(-0.97094181742605201), z30, z60);
        const __m128d z63 = _mm_fmadd_pd(_mm_set1_pd(-0.23931566428755768), z36, z61);
        const __m128d z74 = _mm_fmadd_pd(_mm_set1_pd(-0.3546048870425359), z30, z72);
        const __m128d z75 = _mm_fmadd_pd(_mm_set1_pd(0.93501624268541472), z36, z73);
        const __m128d z86 = _mm_fmadd_pd(_mm_set1_pd(0.88545602565321002), z30, z84);
        const __m128d z87 = _mm_fmadd_pd(_mm_set1_pd(0.4647231720437684), z36, z85);
        const __m128d z98 = _mm_fmadd_pd(_mm_set1_pd(0.56806474673115592), z30, z96);
        const __m128d z99 = _mm_fmadd_pd(_mm_set1_pd(-0.82298386589365635), z36, z97);
        const __m128d z110 = _mm_fmadd_pd(_mm_set1_pd(-0.74851074817110119), z30, z108);
        const __m128d z111 = _mm_fmadd_pd(_mm_set1_pd(-0.66312265824079519), z36, z109);
        const __m128d z43 = _mm_add_pd(z42, z31);
        const __m128d z52 = _mm_fmadd_pd(_mm_set1_pd(-0.35460488704253545), z31, z50);
        const __m128d z53 = _mm_fmadd_pd(_mm_set1_pd(-0.93501624268541483), z37, z51);
        const __m128d z64 = _mm_fmadd_pd(_mm_set1_pd(-0.7485107481711013), z31, z62);
        const __m128d z65 = _mm_fmadd_pd(_mm_set1_pd(0.66312265824079497), z37, z63);
        const __m128d z76 = _mm_fmadd_pd(_mm_set1_pd(0.88545602565321002), z31, z74);
        const __m128d z77 = _mm_fmadd_pd(_mm_set1_pd(0.4647231720437684), z37, z75);
        const __m128d z88 = _mm_fmadd_pd(_mm_set1_pd(0.12053668025532301), z31, z86);
        const __m128d z89 = _mm_fmadd_pd(_mm_set1_pd(-0.99270887409805397), z37, z87);
        const __m128d z100 = _mm_fmadd_pd(_mm_set1_pd(-0.97094181742605212), z31, z98);
        const __m128d z101 = _mm_fmadd_pd(_mm_set1_pd(0.23931566428755743), z37, z99);
        const __m128d z112 = _mm_fmadd_pd(_mm_set1_pd(0.56806474673115481), z31, z110);
        const __m128d z113 = _mm_fmadd_pd(_mm_set1_pd(0.82298386589365702), z37, z111);
        const __m128d z44 = _mm_add_pd(z43, z32);
        const __m128d z54 = _mm_fmadd_pd(_mm_set1_pd(-0.74851074817110119), z32, z52);
        const __m128d z55 = _mm_fmadd_pd(_mm_set1_pd(-0.66312265824079519), z38, z53);
        const __m128d z66 = _mm_fmadd_pd(_mm_set1_pd(0.1205366802553232), z32, z64);
        const __m128d z67 = _mm_fmadd_pd(_mm_set1_pd(0.99270887409805397), z38, z65);
        const __m128d z78 = _mm_fmadd_pd(_mm_set1_pd(0.56806474673115592), z32, z76);
        const __m128d z79 = _mm_fmadd_pd(_mm_set1_pd(-0.82298386589365635), z38, z77);
        const __m128d z90 = _mm_fmadd_pd(_mm_set1_pd(-0.97094181742605212), z32, z88);
        const __m128d z91 = _mm_fmadd_pd(_mm_set1_pd(0.23931566428755743), z38, z89);
        const __m128d z102 = _mm_fmadd_pd(_mm_set1_pd(0.88545602565321002), z32, z100);
        const __m128d z103 = _mm_fmadd_pd(_mm_set1_pd(0.4647231720437684), z38, z101);
        const __m128d z114 = _mm_fmadd_pd(_mm_set1_pd(-0.35460488704253545), z32, z112);
        const __m128d z115 = _mm_fmadd_pd(_mm_set1_pd(-0.93501624268541483), z38, z113);
        const __m128d z45 = _mm_add_pd(z44, z33);
        const __m128d z56 = _mm_fmadd_pd(_mm_set1_pd(-0.97094181742605201), z33, z54);
        const __m128d z57 = _mm_fmadd_pd(_mm_set1_pd(-0.23931566428755768), z39, z55);
        const __m128d z121 = _mm_unpacklo_pd(z56, z57);
        const __m128d z122 = _mm_unpackhi_pd(z56, z57);
        const __m128d z68 = _mm_fmadd_pd(_mm_set1_pd(0.88545602565321002), z33, z66);
        const __m128d z69 = _mm_fmadd_pd(_mm_set1_pd(0.4647231720437684), z39, z67);
        const __m128d z123 = _mm_unpacklo_pd(z68, z69);
        const __m128d z124 = _mm_unpackhi_pd(z68, z69);
        const __m128d z80 = _mm_fmadd_pd(_mm_set1_pd(-0.74851074817110119), z33, z78);
        const __m128d z81 = _mm_fmadd_pd(_mm_set1_pd(-0.66312265824079519), z39, z79);
        const __m128d z125 = _mm_unpacklo_pd(z80, z81);
        const __m128d z126 = _mm_unpackhi_pd(z80, z81);
        const __m128d z92 = _mm_fmadd_pd(_mm_set1_pd(0.56806474673115481), z33, z90);
        const __m128d z93 = _mm_fmadd_pd(_mm_set1_pd(0.82298386589365702), z39, z91);
        const __m128d z127 = _mm_unpacklo_pd(z92, z93);
        const __m128d z128 = _mm_unpackhi_pd(z92, z93);
        const __m128d z104 = _mm_fmadd_pd(_mm_set1_pd(-0.35460488704253545), z33, z102);
        const __m128d z105 = _mm_fmadd_pd(_mm_set1_pd(-0.93501624268541483), z39, z103);
        const __m128d z129 = _mm_unpacklo_pd(z104, z105);
        const __m128d z130 = _mm_unpackhi_pd(z104, z105);
        const __m128d z116 = _mm_fmadd_pd(_mm_set1_pd(0.1205366802553232), z33, z114);
        const __m128d z117 = _mm_fmadd_pd(_mm_set1_pd(0.99270887409805397), z39, z115);
        const __m128d z131 = _mm_unpacklo_pd(z116, z117);
        const __m128d z132 = _mm_unpackhi_pd(z116, z117);
        const __m128d z119 = _mm_unpacklo_pd(z45, z118);
        const __m128d z120 = _mm_unpackhi_pd(z45, z118);
        _mm_storeu_pd(&y0[0], z119);
        _mm_storeu_pd(&y1[0], z120);
        _mm_storeu_pd(&y0[2], z121);
        _mm_storeu_pd(&y1[2], z122);
        _mm_storeu_pd(&y0[4], z123);
        _mm_storeu_pd(&y1[4], z124);
        _mm_storeu_pd(&y0[6], z125);
        _mm_storeu_pd(&y1[6], z126);
        _mm_storeu_pd(&y0[8], z127);
        _mm_storeu_pd(&y1[8], z128);
        _mm_storeu_pd(&y0[10], z129);
        _mm_storeu_pd(&y1[10], z130);
        _mm_storeu_pd(&y0[12], z131);
        _mm_storeu_pd(&y1[12], z132);
        }
        k += 2;
    }
}
