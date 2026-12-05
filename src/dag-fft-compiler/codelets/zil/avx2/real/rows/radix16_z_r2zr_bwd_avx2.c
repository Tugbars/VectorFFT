/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix16_z_r2zr_bwd_avx2 - the backward DFT from a half spectrum to 16 real points, of each row
 * of a batch.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   Each of `count` rows is one whole real transform. The bins 0..8 of row k are
 *   zin[2*(k*Ls + p)], and its 16 real values go to zout[k*OLs + j], j = 0..15. The arithmetic is
 *   real throughout, and the imaginary parts of the bins 0 and 8 are never read. Not normalized:
 *   forward and then backward gives 16 times the input. A lane is a row. In place is legal, with
 *   zout = zin and OLs = 2*Ls.
 *   No twiddle table: tw_re, tw_im, Gs and OGs are not used.
 *   Any count of at least 1. The main loop takes 4 rows for each iteration; the rows that are
 *   left run two at a time in 128-bit vectors, and a single last row runs in both lanes.
 *
 * Figures, one iteration of the main loop: 4 rows
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             91: 50 add/sub, 24 mul, 10 fused multiply-add, 7 sign flips
 *   shuffles               64
 *   loads / stores         18 / 16
 *   values alive at once   25 at most, in the order written
 *   stack, GCC 16.2 -O3    28 stores, 30 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 16 --cil-r2zr --cil-bwd --isa avx2 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m256d _ZW0_c = { 0.38268343236508984, 0.38268343236508984, 0.38268343236508984, 0.38268343236508984 };
static const __m256d _ZW0_s = { -0, 0, -0, 0 };
static const __m256d _ZW1_c = { 2, 2, 2, 2 };
static const __m256d _ZW1_s = { -0, 0, -0, 0 };
static const __m256d _ZW2_c = { 0.92387953251128674, 0.92387953251128674, 0.92387953251128674, 0.92387953251128674 };
static const __m256d _ZW2_s = { -0, 0, -0, 0 };
static const __m256d _ZW3_c = { 0.70710678118654757, 0.70710678118654757, 0.70710678118654757, 0.70710678118654757 };
static const __m256d _ZW3_s = { -0, 0, -0, 0 };
static const __m128d _ZW4_c = { 2, 2 };
static const __m128d _ZW4_s = { -0, 0 };
static const __m128d _ZW5_c = { 0.38268343236508984, 0.38268343236508984 };
static const __m128d _ZW5_s = { -0, 0 };
static const __m128d _ZW6_c = { 0.70710678118654757, 0.70710678118654757 };
static const __m128d _ZW6_s = { -0, 0 };
static const __m128d _ZW7_c = { 0.92387953251128674, 0.92387953251128674 };
static const __m128d _ZW7_s = { -0, 0 };

__attribute__((target("avx2,fma")))
void radix16_z_r2zr_bwd_avx2(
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
        const __m256d z47 = _mm256_loadu2_m128d(&zin[2*(((size_t)k + 2)*Ls + 8)], &zin[2*((size_t)k*Ls + 8)]);
        const __m256d z48 = _mm256_loadu2_m128d(&zin[2*(((size_t)k + 3)*Ls + 8)], &zin[2*(((size_t)k + 1)*Ls + 8)]);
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
        const __m256d z20 = _mm256_unpackhi_pd(z15, z16);
        const __m256d z19 = _mm256_unpacklo_pd(z15, z16);
        const __m256d z29 = _mm256_permute2f128_pd(z23, z25, 0x31);
        const __m256d z27 = _mm256_permute2f128_pd(z23, z25, 0x20);
        const __m256d z30 = _mm256_permute2f128_pd(z24, z26, 0x31);
        const __m256d z34 = _mm256_unpackhi_pd(z29, z30);
        const __m256d z33 = _mm256_unpacklo_pd(z29, z30);
        const __m256d z71 = _mm256_add_pd(z22, z34);
        const __m256d z70 = _mm256_sub_pd(z21, z33);
        const __m256d z72 = _mm256_mul_pd(_ZW0_c, z71);
        const __m256d z28 = _mm256_permute2f128_pd(z24, z26, 0x20);
        const __m256d z69 = _mm256_sub_pd(z22, z34);
        const __m256d z74 = _mm256_mul_pd(_ZW0_c, z70);
        const __m256d z73 = _mm256_fmadd_pd(_mm256_set1_pd(0.92387953251128674), z70, z72);
        const __m256d z32 = _mm256_unpackhi_pd(z27, z28);
        const __m256d z68 = _mm256_add_pd(z21, z33);
        const __m256d z75 = _mm256_fmadd_pd(_mm256_set1_pd(-0.92387953251128674), z71, z74);
        const __m256d z31 = _mm256_unpacklo_pd(z27, z28);
        const __m256d z76 = _mm256_mul_pd(_ZW1_c, z32);
        const __m256d z77 = _mm256_mul_pd(_ZW1_c, z31);
        const __m256d z78 = _mm256_xor_pd(z76, _mm256_set1_pd(-0.0));
        const __m256d z41 = _mm256_permute2f128_pd(z35, z37, 0x31);
        const __m256d z39 = _mm256_permute2f128_pd(z35, z37, 0x20);
        const __m256d z42 = _mm256_permute2f128_pd(z36, z38, 0x31);
        const __m256d z46 = _mm256_unpackhi_pd(z41, z42);
        const __m256d z40 = _mm256_permute2f128_pd(z36, z38, 0x20);
        const __m256d z45 = _mm256_unpacklo_pd(z41, z42);
        const __m256d z55 = _mm256_add_pd(z10, z46);
        const __m256d z44 = _mm256_unpackhi_pd(z39, z40);
        const __m256d z54 = _mm256_sub_pd(z9, z45);
        const __m256d z56 = _mm256_mul_pd(_ZW2_c, z55);
        const __m256d z43 = _mm256_unpacklo_pd(z39, z40);
        const __m256d z53 = _mm256_sub_pd(z10, z46);
        const __m256d z58 = _mm256_mul_pd(_ZW2_c, z54);
        const __m256d z63 = _mm256_add_pd(z20, z44);
        const __m256d z57 = _mm256_fmadd_pd(_mm256_set1_pd(0.38268343236508978), z54, z56);
        const __m256d z52 = _mm256_add_pd(z9, z45);
        const __m256d z62 = _mm256_sub_pd(z19, z43);
        const __m256d z64 = _mm256_mul_pd(_ZW3_c, z63);
        const __m256d z59 = _mm256_fmadd_pd(_mm256_set1_pd(-0.38268343236508978), z55, z58);
        const __m256d z84 = _mm256_add_pd(z53, z69);
        const __m256d z115 = _mm256_add_pd(z57, z73);
        const __m256d z61 = _mm256_sub_pd(z20, z44);
        const __m256d z66 = _mm256_mul_pd(_ZW3_c, z62);
        const __m256d z65 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654746), z62, z64);
        const __m256d z83 = _mm256_sub_pd(z52, z68);
        const __m256d z85 = _mm256_mul_pd(_ZW3_c, z84);
        const __m256d z114 = _mm256_sub_pd(z59, z75);
        const __m256d z116 = _mm256_mul_pd(_ZW3_c, z115);
        const __m256d z60 = _mm256_add_pd(z19, z43);
        const __m256d z89 = _mm256_mul_pd(_ZW1_c, z61);
        const __m256d z67 = _mm256_fmadd_pd(_mm256_set1_pd(-0.70710678118654746), z63, z66);
        const __m256d z82 = _mm256_sub_pd(z53, z69);
        const __m256d z87 = _mm256_mul_pd(_ZW3_c, z83);
        const __m256d z120 = _mm256_mul_pd(_ZW1_c, z65);
        const __m256d z86 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654746), z83, z85);
        const __m256d z113 = _mm256_sub_pd(z57, z73);
        const __m256d z118 = _mm256_mul_pd(_ZW3_c, z114);
        const __m256d z117 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654746), z114, z116);
        const __m256d z90 = _mm256_mul_pd(_ZW1_c, z60);
        const __m256d z91 = _mm256_xor_pd(z89, _mm256_set1_pd(-0.0));
        const __m256d z81 = _mm256_add_pd(z52, z68);
        const __m256d z94 = _mm256_mul_pd(_ZW1_c, z82);
        const __m256d z121 = _mm256_mul_pd(_ZW1_c, z67);
        const __m256d z122 = _mm256_xor_pd(z120, _mm256_set1_pd(-0.0));
        const __m256d z88 = _mm256_fmadd_pd(_mm256_set1_pd(-0.70710678118654746), z84, z87);
        const __m256d z103 = _mm256_mul_pd(_ZW1_c, z86);
        const __m256d z112 = _mm256_add_pd(z59, z75);
        const __m256d z125 = _mm256_mul_pd(_ZW1_c, z113);
        const __m256d z119 = _mm256_fmadd_pd(_mm256_set1_pd(-0.70710678118654746), z115, z118);
        const __m256d z134 = _mm256_mul_pd(_ZW1_c, z117);
        const __m256d z95 = _mm256_mul_pd(_ZW1_c, z81);
        const __m256d z96 = _mm256_xor_pd(z94, _mm256_set1_pd(-0.0));
        const __m256d z104 = _mm256_mul_pd(_ZW1_c, z88);
        const __m256d z105 = _mm256_xor_pd(z103, _mm256_set1_pd(-0.0));
        const __m256d z126 = _mm256_mul_pd(_ZW1_c, z112);
        const __m256d z127 = _mm256_xor_pd(z125, _mm256_set1_pd(-0.0));
        const __m256d z135 = _mm256_mul_pd(_ZW1_c, z119);
        const __m256d z136 = _mm256_xor_pd(z134, _mm256_set1_pd(-0.0));
        const __m256d z49 = _mm256_unpacklo_pd(z47, z48);
        const __m256d z50 = _mm256_add_pd(z8, z49);
        const __m256d z51 = _mm256_sub_pd(z8, z49);
        const __m256d z79 = _mm256_add_pd(z50, z77);
        const __m256d z80 = _mm256_sub_pd(z50, z77);
        const __m256d z110 = _mm256_add_pd(z51, z78);
        const __m256d z111 = _mm256_sub_pd(z51, z78);
        const __m256d z92 = _mm256_add_pd(z79, z90);
        const __m256d z93 = _mm256_sub_pd(z79, z90);
        const __m256d z101 = _mm256_add_pd(z80, z91);
        const __m256d z102 = _mm256_sub_pd(z80, z91);
        const __m256d z123 = _mm256_add_pd(z110, z121);
        const __m256d z124 = _mm256_sub_pd(z110, z121);
        const __m256d z132 = _mm256_add_pd(z111, z122);
        const __m256d z133 = _mm256_sub_pd(z111, z122);
        const __m256d z97 = _mm256_sub_pd(z92, z95);
        const __m256d z98 = _mm256_add_pd(z92, z95);
        const __m256d z99 = _mm256_sub_pd(z93, z96);
        const __m256d z100 = _mm256_add_pd(z93, z96);
        const __m256d z106 = _mm256_sub_pd(z101, z104);
        const __m256d z107 = _mm256_add_pd(z101, z104);
        const __m256d z108 = _mm256_sub_pd(z102, z105);
        const __m256d z109 = _mm256_add_pd(z102, z105);
        const __m256d z128 = _mm256_sub_pd(z123, z126);
        const __m256d z129 = _mm256_add_pd(z123, z126);
        const __m256d z130 = _mm256_sub_pd(z124, z127);
        const __m256d z131 = _mm256_add_pd(z124, z127);
        const __m256d z137 = _mm256_sub_pd(z132, z135);
        const __m256d z138 = _mm256_add_pd(z132, z135);
        const __m256d z139 = _mm256_sub_pd(z133, z136);
        const __m256d z140 = _mm256_add_pd(z133, z136);
        const __m256d z141 = _mm256_unpacklo_pd(z98, z129);
        const __m256d z142 = _mm256_unpackhi_pd(z98, z129);
        const __m256d z143 = _mm256_unpacklo_pd(z107, z138);
        const __m256d z146 = _mm256_permute2f128_pd(z141, z143, 0x31);
        const __m256d z148 = _mm256_permute2f128_pd(z141, z143, 0x20);
        const __m256d z144 = _mm256_unpackhi_pd(z107, z138);
        const __m256d z145 = _mm256_permute2f128_pd(z142, z144, 0x31);
        const __m256d z147 = _mm256_permute2f128_pd(z142, z144, 0x20);
        const __m256d z149 = _mm256_unpacklo_pd(z100, z131);
        const __m256d z150 = _mm256_unpackhi_pd(z100, z131);
        const __m256d z151 = _mm256_unpacklo_pd(z109, z140);
        const __m256d z154 = _mm256_permute2f128_pd(z149, z151, 0x31);
        const __m256d z156 = _mm256_permute2f128_pd(z149, z151, 0x20);
        const __m256d z152 = _mm256_unpackhi_pd(z109, z140);
        const __m256d z153 = _mm256_permute2f128_pd(z150, z152, 0x31);
        const __m256d z155 = _mm256_permute2f128_pd(z150, z152, 0x20);
        const __m256d z157 = _mm256_unpacklo_pd(z97, z128);
        const __m256d z158 = _mm256_unpackhi_pd(z97, z128);
        const __m256d z159 = _mm256_unpacklo_pd(z106, z137);
        const __m256d z162 = _mm256_permute2f128_pd(z157, z159, 0x31);
        const __m256d z164 = _mm256_permute2f128_pd(z157, z159, 0x20);
        const __m256d z160 = _mm256_unpackhi_pd(z106, z137);
        const __m256d z161 = _mm256_permute2f128_pd(z158, z160, 0x31);
        const __m256d z163 = _mm256_permute2f128_pd(z158, z160, 0x20);
        const __m256d z165 = _mm256_unpacklo_pd(z99, z130);
        const __m256d z166 = _mm256_unpackhi_pd(z99, z130);
        const __m256d z167 = _mm256_unpacklo_pd(z108, z139);
        const __m256d z170 = _mm256_permute2f128_pd(z165, z167, 0x31);
        const __m256d z172 = _mm256_permute2f128_pd(z165, z167, 0x20);
        const __m256d z168 = _mm256_unpackhi_pd(z108, z139);
        const __m256d z169 = _mm256_permute2f128_pd(z166, z168, 0x31);
        const __m256d z171 = _mm256_permute2f128_pd(z166, z168, 0x20);
        _mm256_storeu_pd(&zout[(size_t)k*OLs + 0], z148);
        _mm256_storeu_pd(&zout[((size_t)k + 1)*OLs + 0], z147);
        _mm256_storeu_pd(&zout[((size_t)k + 2)*OLs + 0], z146);
        _mm256_storeu_pd(&zout[((size_t)k + 3)*OLs + 0], z145);
        _mm256_storeu_pd(&zout[(size_t)k*OLs + 4], z156);
        _mm256_storeu_pd(&zout[((size_t)k + 1)*OLs + 4], z155);
        _mm256_storeu_pd(&zout[((size_t)k + 2)*OLs + 4], z154);
        _mm256_storeu_pd(&zout[((size_t)k + 3)*OLs + 4], z153);
        _mm256_storeu_pd(&zout[(size_t)k*OLs + 8], z164);
        _mm256_storeu_pd(&zout[((size_t)k + 1)*OLs + 8], z163);
        _mm256_storeu_pd(&zout[((size_t)k + 2)*OLs + 8], z162);
        _mm256_storeu_pd(&zout[((size_t)k + 3)*OLs + 8], z161);
        _mm256_storeu_pd(&zout[(size_t)k*OLs + 12], z172);
        _mm256_storeu_pd(&zout[((size_t)k + 1)*OLs + 12], z171);
        _mm256_storeu_pd(&zout[((size_t)k + 2)*OLs + 12], z170);
        _mm256_storeu_pd(&zout[((size_t)k + 3)*OLs + 12], z169);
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
        const __m128d z31 = _mm_loadu_pd(&x0[16]);
        const __m128d z32 = _mm_loadu_pd(&x1[16]);
        const __m128d z2 = _mm_unpacklo_pd(z0, z1);
        const __m128d z6 = _mm_unpackhi_pd(z3, z4);
        const __m128d z5 = _mm_unpacklo_pd(z3, z4);
        const __m128d z10 = _mm_unpackhi_pd(z7, z8);
        const __m128d z9 = _mm_unpacklo_pd(z7, z8);
        const __m128d z14 = _mm_unpackhi_pd(z11, z12);
        const __m128d z13 = _mm_unpacklo_pd(z11, z12);
        const __m128d z18 = _mm_unpackhi_pd(z15, z16);
        const __m128d z17 = _mm_unpacklo_pd(z15, z16);
        const __m128d z60 = _mm_mul_pd(_ZW4_c, z18);
        const __m128d z61 = _mm_mul_pd(_ZW4_c, z17);
        const __m128d z62 = _mm_xor_pd(z60, _mm_set1_pd(-0.0));
        const __m128d z22 = _mm_unpackhi_pd(z19, z20);
        const __m128d z21 = _mm_unpacklo_pd(z19, z20);
        const __m128d z55 = _mm_add_pd(z14, z22);
        const __m128d z54 = _mm_sub_pd(z13, z21);
        const __m128d z56 = _mm_mul_pd(_ZW5_c, z55);
        const __m128d z53 = _mm_sub_pd(z14, z22);
        const __m128d z58 = _mm_mul_pd(_ZW5_c, z54);
        const __m128d z57 = _mm_fmadd_pd(_mm_set1_pd(0.92387953251128674), z54, z56);
        const __m128d z52 = _mm_add_pd(z13, z21);
        const __m128d z59 = _mm_fmadd_pd(_mm_set1_pd(-0.92387953251128674), z55, z58);
        const __m128d z26 = _mm_unpackhi_pd(z23, z24);
        const __m128d z25 = _mm_unpacklo_pd(z23, z24);
        const __m128d z47 = _mm_add_pd(z10, z26);
        const __m128d z46 = _mm_sub_pd(z9, z25);
        const __m128d z48 = _mm_mul_pd(_ZW6_c, z47);
        const __m128d z45 = _mm_sub_pd(z10, z26);
        const __m128d z50 = _mm_mul_pd(_ZW6_c, z46);
        const __m128d z49 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654746), z46, z48);
        const __m128d z44 = _mm_add_pd(z9, z25);
        const __m128d z73 = _mm_mul_pd(_ZW4_c, z45);
        const __m128d z51 = _mm_fmadd_pd(_mm_set1_pd(-0.70710678118654746), z47, z50);
        const __m128d z104 = _mm_mul_pd(_ZW4_c, z49);
        const __m128d z74 = _mm_mul_pd(_ZW4_c, z44);
        const __m128d z75 = _mm_xor_pd(z73, _mm_set1_pd(-0.0));
        const __m128d z105 = _mm_mul_pd(_ZW4_c, z51);
        const __m128d z106 = _mm_xor_pd(z104, _mm_set1_pd(-0.0));
        const __m128d z30 = _mm_unpackhi_pd(z27, z28);
        const __m128d z29 = _mm_unpacklo_pd(z27, z28);
        const __m128d z39 = _mm_add_pd(z6, z30);
        const __m128d z38 = _mm_sub_pd(z5, z29);
        const __m128d z40 = _mm_mul_pd(_ZW7_c, z39);
        const __m128d z37 = _mm_sub_pd(z6, z30);
        const __m128d z42 = _mm_mul_pd(_ZW7_c, z38);
        const __m128d z41 = _mm_fmadd_pd(_mm_set1_pd(0.38268343236508978), z38, z40);
        const __m128d z36 = _mm_add_pd(z5, z29);
        const __m128d z43 = _mm_fmadd_pd(_mm_set1_pd(-0.38268343236508978), z39, z42);
        const __m128d z68 = _mm_add_pd(z37, z53);
        const __m128d z99 = _mm_add_pd(z41, z57);
        const __m128d z67 = _mm_sub_pd(z36, z52);
        const __m128d z69 = _mm_mul_pd(_ZW6_c, z68);
        const __m128d z98 = _mm_sub_pd(z43, z59);
        const __m128d z100 = _mm_mul_pd(_ZW6_c, z99);
        const __m128d z66 = _mm_sub_pd(z37, z53);
        const __m128d z71 = _mm_mul_pd(_ZW6_c, z67);
        const __m128d z70 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654746), z67, z69);
        const __m128d z97 = _mm_sub_pd(z41, z57);
        const __m128d z102 = _mm_mul_pd(_ZW6_c, z98);
        const __m128d z101 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654746), z98, z100);
        const __m128d z65 = _mm_add_pd(z36, z52);
        const __m128d z78 = _mm_mul_pd(_ZW4_c, z66);
        const __m128d z72 = _mm_fmadd_pd(_mm_set1_pd(-0.70710678118654746), z68, z71);
        const __m128d z87 = _mm_mul_pd(_ZW4_c, z70);
        const __m128d z96 = _mm_add_pd(z43, z59);
        const __m128d z109 = _mm_mul_pd(_ZW4_c, z97);
        const __m128d z103 = _mm_fmadd_pd(_mm_set1_pd(-0.70710678118654746), z99, z102);
        const __m128d z118 = _mm_mul_pd(_ZW4_c, z101);
        const __m128d z79 = _mm_mul_pd(_ZW4_c, z65);
        const __m128d z80 = _mm_xor_pd(z78, _mm_set1_pd(-0.0));
        const __m128d z88 = _mm_mul_pd(_ZW4_c, z72);
        const __m128d z89 = _mm_xor_pd(z87, _mm_set1_pd(-0.0));
        const __m128d z110 = _mm_mul_pd(_ZW4_c, z96);
        const __m128d z111 = _mm_xor_pd(z109, _mm_set1_pd(-0.0));
        const __m128d z119 = _mm_mul_pd(_ZW4_c, z103);
        const __m128d z120 = _mm_xor_pd(z118, _mm_set1_pd(-0.0));
        const __m128d z33 = _mm_unpacklo_pd(z31, z32);
        const __m128d z34 = _mm_add_pd(z2, z33);
        const __m128d z35 = _mm_sub_pd(z2, z33);
        const __m128d z63 = _mm_add_pd(z34, z61);
        const __m128d z64 = _mm_sub_pd(z34, z61);
        const __m128d z94 = _mm_add_pd(z35, z62);
        const __m128d z95 = _mm_sub_pd(z35, z62);
        const __m128d z76 = _mm_add_pd(z63, z74);
        const __m128d z77 = _mm_sub_pd(z63, z74);
        const __m128d z85 = _mm_add_pd(z64, z75);
        const __m128d z86 = _mm_sub_pd(z64, z75);
        const __m128d z107 = _mm_add_pd(z94, z105);
        const __m128d z108 = _mm_sub_pd(z94, z105);
        const __m128d z116 = _mm_add_pd(z95, z106);
        const __m128d z117 = _mm_sub_pd(z95, z106);
        const __m128d z81 = _mm_sub_pd(z76, z79);
        const __m128d z82 = _mm_add_pd(z76, z79);
        const __m128d z83 = _mm_sub_pd(z77, z80);
        const __m128d z84 = _mm_add_pd(z77, z80);
        const __m128d z90 = _mm_sub_pd(z85, z88);
        const __m128d z91 = _mm_add_pd(z85, z88);
        const __m128d z92 = _mm_sub_pd(z86, z89);
        const __m128d z93 = _mm_add_pd(z86, z89);
        const __m128d z112 = _mm_sub_pd(z107, z110);
        const __m128d z133 = _mm_unpacklo_pd(z81, z112);
        const __m128d z134 = _mm_unpackhi_pd(z81, z112);
        const __m128d z113 = _mm_add_pd(z107, z110);
        const __m128d z125 = _mm_unpacklo_pd(z82, z113);
        const __m128d z126 = _mm_unpackhi_pd(z82, z113);
        const __m128d z114 = _mm_sub_pd(z108, z111);
        const __m128d z137 = _mm_unpacklo_pd(z83, z114);
        const __m128d z138 = _mm_unpackhi_pd(z83, z114);
        const __m128d z115 = _mm_add_pd(z108, z111);
        const __m128d z129 = _mm_unpacklo_pd(z84, z115);
        const __m128d z130 = _mm_unpackhi_pd(z84, z115);
        const __m128d z121 = _mm_sub_pd(z116, z119);
        const __m128d z135 = _mm_unpacklo_pd(z90, z121);
        const __m128d z136 = _mm_unpackhi_pd(z90, z121);
        const __m128d z122 = _mm_add_pd(z116, z119);
        const __m128d z127 = _mm_unpacklo_pd(z91, z122);
        const __m128d z128 = _mm_unpackhi_pd(z91, z122);
        const __m128d z123 = _mm_sub_pd(z117, z120);
        const __m128d z139 = _mm_unpacklo_pd(z92, z123);
        const __m128d z140 = _mm_unpackhi_pd(z92, z123);
        const __m128d z124 = _mm_add_pd(z117, z120);
        const __m128d z131 = _mm_unpacklo_pd(z93, z124);
        const __m128d z132 = _mm_unpackhi_pd(z93, z124);
        _mm_storeu_pd(&y0[0], z125);
        _mm_storeu_pd(&y1[0], z126);
        _mm_storeu_pd(&y0[2], z127);
        _mm_storeu_pd(&y1[2], z128);
        _mm_storeu_pd(&y0[4], z129);
        _mm_storeu_pd(&y1[4], z130);
        _mm_storeu_pd(&y0[6], z131);
        _mm_storeu_pd(&y1[6], z132);
        _mm_storeu_pd(&y0[8], z133);
        _mm_storeu_pd(&y1[8], z134);
        _mm_storeu_pd(&y0[10], z135);
        _mm_storeu_pd(&y1[10], z136);
        _mm_storeu_pd(&y0[12], z137);
        _mm_storeu_pd(&y1[12], z138);
        _mm_storeu_pd(&y0[14], z139);
        _mm_storeu_pd(&y1[14], z140);
        }
        k += 2;
    }
}
