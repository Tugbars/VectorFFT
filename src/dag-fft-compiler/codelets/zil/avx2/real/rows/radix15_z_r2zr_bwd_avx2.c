/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix15_z_r2zr_bwd_avx2 - the backward DFT from a half spectrum to 15 real points, of each row
 * of a batch.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   Each of `count` rows is one whole real transform. The bins 0..7 of row k are
 *   zin[2*(k*Ls + p)], and its 15 real values go to zout[k*OLs + j], j = 0..14. The arithmetic is
 *   real throughout, and the imaginary part of the bin 0 is never read. Not normalized: forward
 *   and then backward gives 15 times the input. A lane is a row. In place is legal, with zout =
 *   zin and OLs = 2*Ls.
 *   No twiddle table: tw_re, tw_im, Gs and OGs are not used.
 *   Any count of at least 1. The main loop takes 4 rows for each iteration; the rows that are
 *   left run two at a time in 128-bit vectors, and a single last row runs in both lanes.
 *
 * Figures, one iteration of the main loop: 4 rows
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             115: 23 add/sub, 7 mul, 85 fused multiply-add, 0 sign flips
 *   shuffles               63
 *   loads / stores         16 / 16
 *   values alive at once   28 at most, in the order written
 *   stack, GCC 16.2 -O3    46 stores, 39 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 15 --cil-r2zr --cil-bwd --isa avx2 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m256d _ZW0_c = { 0.81347328615160031, 0.81347328615160031, 0.81347328615160031, 0.81347328615160031 };
static const __m256d _ZW0_s = { -0, 0, -0, 0 };
static const __m256d _ZW1_c = { 1.4862896509547883, 1.4862896509547883, 1.4862896509547883, 1.4862896509547883 };
static const __m256d _ZW1_s = { -0, 0, -0, 0 };
static const __m128d _ZW10_c = { 0.41582338163551863, 0.41582338163551863 };
static const __m128d _ZW10_s = { -0, 0 };
static const __m128d _ZW11_c = { 1.9021130325903071, 1.9021130325903071 };
static const __m128d _ZW11_s = { -0, 0 };
static const __m128d _ZW12_c = { 1.1755705045849465, 1.1755705045849465 };
static const __m128d _ZW12_s = { -0, 0 };
static const __m128d _ZW13_c = { 1.7320508075688774, 1.7320508075688774 };
static const __m128d _ZW13_s = { -0, 0 };
static const __m256d _ZW2_c = { 1.9890437907365468, 1.9890437907365468, 1.9890437907365468, 1.9890437907365468 };
static const __m256d _ZW2_s = { -0, 0, -0, 0 };
static const __m256d _ZW3_c = { 0.41582338163551863, 0.41582338163551863, 0.41582338163551863, 0.41582338163551863 };
static const __m256d _ZW3_s = { -0, 0, -0, 0 };
static const __m256d _ZW4_c = { 1.9021130325903071, 1.9021130325903071, 1.9021130325903071, 1.9021130325903071 };
static const __m256d _ZW4_s = { -0, 0, -0, 0 };
static const __m256d _ZW5_c = { 1.1755705045849465, 1.1755705045849465, 1.1755705045849465, 1.1755705045849465 };
static const __m256d _ZW5_s = { -0, 0, -0, 0 };
static const __m256d _ZW6_c = { 1.7320508075688774, 1.7320508075688774, 1.7320508075688774, 1.7320508075688774 };
static const __m256d _ZW6_s = { -0, 0, -0, 0 };
static const __m128d _ZW7_c = { 0.81347328615160031, 0.81347328615160031 };
static const __m128d _ZW7_s = { -0, 0 };
static const __m128d _ZW8_c = { 1.4862896509547883, 1.4862896509547883 };
static const __m128d _ZW8_s = { -0, 0 };
static const __m128d _ZW9_c = { 1.9890437907365468, 1.9890437907365468 };
static const __m128d _ZW9_s = { -0, 0 };

__attribute__((target("avx2,fma")))
void radix15_z_r2zr_bwd_avx2(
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
        const __m256d z4 = _mm256_permute2f128_pd(z0, z2, 0x20);
        const __m256d z6 = _mm256_permute2f128_pd(z0, z2, 0x31);
        const __m256d z5 = _mm256_permute2f128_pd(z1, z3, 0x20);
        const __m256d z7 = _mm256_permute2f128_pd(z1, z3, 0x31);
        const __m256d z8 = _mm256_unpacklo_pd(z4, z5);
        const __m256d z9 = _mm256_unpacklo_pd(z6, z7);
        const __m256d z10 = _mm256_unpackhi_pd(z6, z7);
        const __m256d z55 = _mm256_mul_pd(_ZW0_c, z10);
        const __m256d z71 = _mm256_mul_pd(_ZW1_c, z10);
        const __m256d z102 = _mm256_mul_pd(_ZW2_c, z10);
        const __m256d z147 = _mm256_mul_pd(_ZW3_c, z10);
        const __m256d z54 = _mm256_fmadd_pd(_mm256_set1_pd(1.8270909152852017), z9, z8);
        const __m256d z70 = _mm256_fmadd_pd(_mm256_set1_pd(1.3382612127177165), z9, z8);
        const __m256d z86 = _mm256_fmadd_pd(_mm256_set1_pd(0.6180339887498949), z9, z8);
        const __m256d z101 = _mm256_fmadd_pd(_mm256_set1_pd(-0.20905692653530666), z9, z8);
        const __m256d z117 = _mm256_sub_pd(z8, z9);
        const __m256d z131 = _mm256_fmadd_pd(_mm256_set1_pd(-1.6180339887498947), z9, z8);
        const __m256d z146 = _mm256_fmadd_pd(_mm256_set1_pd(-1.9562952014676114), z9, z8);
        const __m256d z87 = _mm256_mul_pd(_ZW4_c, z10);
        const __m256d z132 = _mm256_mul_pd(_ZW5_c, z10);
        const __m256d z47 = _mm256_fmadd_pd(_mm256_set1_pd(2), z9, z8);
        const __m256d z118 = _mm256_mul_pd(_ZW6_c, z10);
        const __m256d z15 = _mm256_permute2f128_pd(z11, z13, 0x20);
        const __m256d z17 = _mm256_permute2f128_pd(z11, z13, 0x31);
        const __m256d z16 = _mm256_permute2f128_pd(z12, z14, 0x20);
        const __m256d z18 = _mm256_permute2f128_pd(z12, z14, 0x31);
        const __m256d z19 = _mm256_unpacklo_pd(z15, z16);
        const __m256d z20 = _mm256_unpackhi_pd(z15, z16);
        const __m256d z21 = _mm256_unpacklo_pd(z17, z18);
        const __m256d z22 = _mm256_unpackhi_pd(z17, z18);
        const __m256d z56 = _mm256_fmadd_pd(_mm256_set1_pd(1.3382612127177165), z19, z54);
        const __m256d z57 = _mm256_fmadd_pd(_mm256_set1_pd(1.4862896509547883), z20, z55);
        const __m256d z72 = _mm256_fmadd_pd(_mm256_set1_pd(-0.20905692653530666), z19, z70);
        const __m256d z73 = _mm256_fmadd_pd(_mm256_set1_pd(1.9890437907365468), z20, z71);
        const __m256d z88 = _mm256_fmadd_pd(_mm256_set1_pd(-1.6180339887498947), z19, z86);
        const __m256d z103 = _mm256_fmadd_pd(_mm256_set1_pd(-1.9562952014676114), z19, z101);
        const __m256d z104 = _mm256_fmadd_pd(_mm256_set1_pd(-0.41582338163551813), z20, z102);
        const __m256d z119 = _mm256_sub_pd(z117, z19);
        const __m256d z133 = _mm256_fmadd_pd(_mm256_set1_pd(0.61803398874989446), z19, z131);
        const __m256d z148 = _mm256_fmadd_pd(_mm256_set1_pd(1.827090915285202), z19, z146);
        const __m256d z149 = _mm256_fmadd_pd(_mm256_set1_pd(-0.81347328615160031), z20, z147);
        const __m256d z48 = _mm256_fmadd_pd(_mm256_set1_pd(2), z19, z47);
        const __m256d z58 = _mm256_fmadd_pd(_mm256_set1_pd(0.6180339887498949), z21, z56);
        const __m256d z59 = _mm256_fmadd_pd(_mm256_set1_pd(1.9021130325903071), z22, z57);
        const __m256d z74 = _mm256_fmadd_pd(_mm256_set1_pd(-1.6180339887498947), z21, z72);
        const __m256d z75 = _mm256_fmadd_pd(_mm256_set1_pd(1.1755705045849465), z22, z73);
        const __m256d z89 = _mm256_fmadd_pd(_mm256_set1_pd(1.1755705045849465), z20, z87);
        const __m256d z90 = _mm256_fmadd_pd(_mm256_set1_pd(-1.6180339887498951), z21, z88);
        const __m256d z105 = _mm256_fmadd_pd(_mm256_set1_pd(0.61803398874989446), z21, z103);
        const __m256d z106 = _mm256_fmadd_pd(_mm256_set1_pd(-1.9021130325903073), z22, z104);
        const __m256d z121 = _mm256_fmadd_pd(_mm256_set1_pd(2), z21, z119);
        const __m256d z134 = _mm256_fmadd_pd(_mm256_set1_pd(-1.9021130325903073), z20, z132);
        const __m256d z135 = _mm256_fmadd_pd(_mm256_set1_pd(0.6180339887498949), z21, z133);
        const __m256d z150 = _mm256_fmadd_pd(_mm256_set1_pd(-1.6180339887498947), z21, z148);
        const __m256d z151 = _mm256_fmadd_pd(_mm256_set1_pd(1.1755705045849465), z22, z149);
        const __m256d z49 = _mm256_fmadd_pd(_mm256_set1_pd(2), z21, z48);
        const __m256d z91 = _mm256_fmadd_pd(_mm256_set1_pd(-1.1755705045849461), z22, z89);
        const __m256d z120 = _mm256_fmadd_pd(_mm256_set1_pd(-1.7320508075688767), z20, z118);
        const __m256d z136 = _mm256_fmadd_pd(_mm256_set1_pd(1.9021130325903071), z22, z134);
        const __m256d z27 = _mm256_permute2f128_pd(z23, z25, 0x20);
        const __m256d z29 = _mm256_permute2f128_pd(z23, z25, 0x31);
        const __m256d z28 = _mm256_permute2f128_pd(z24, z26, 0x20);
        const __m256d z30 = _mm256_permute2f128_pd(z24, z26, 0x31);
        const __m256d z31 = _mm256_unpacklo_pd(z27, z28);
        const __m256d z32 = _mm256_unpackhi_pd(z27, z28);
        const __m256d z33 = _mm256_unpacklo_pd(z29, z30);
        const __m256d z34 = _mm256_unpackhi_pd(z29, z30);
        const __m256d z60 = _mm256_fmadd_pd(_mm256_set1_pd(-0.20905692653530666), z31, z58);
        const __m256d z61 = _mm256_fmadd_pd(_mm256_set1_pd(1.9890437907365468), z32, z59);
        const __m256d z76 = _mm256_fmadd_pd(_mm256_set1_pd(-1.9562952014676114), z31, z74);
        const __m256d z77 = _mm256_fmadd_pd(_mm256_set1_pd(-0.41582338163551813), z32, z75);
        const __m256d z92 = _mm256_fmadd_pd(_mm256_set1_pd(0.61803398874989446), z31, z90);
        const __m256d z107 = _mm256_fmadd_pd(_mm256_set1_pd(1.8270909152852017), z31, z105);
        const __m256d z108 = _mm256_fmadd_pd(_mm256_set1_pd(0.81347328615160031), z32, z106);
        const __m256d z122 = _mm256_sub_pd(z121, z31);
        const __m256d z137 = _mm256_fmadd_pd(_mm256_set1_pd(-1.6180339887498951), z31, z135);
        const __m256d z152 = _mm256_fmadd_pd(_mm256_set1_pd(1.3382612127177169), z31, z150);
        const __m256d z153 = _mm256_fmadd_pd(_mm256_set1_pd(-1.486289650954788), z32, z151);
        const __m256d z50 = _mm256_fmadd_pd(_mm256_set1_pd(2), z31, z49);
        const __m256d z62 = _mm256_sub_pd(z60, z33);
        const __m256d z63 = _mm256_fmadd_pd(_mm256_set1_pd(1.7320508075688774), z34, z61);
        const __m256d z78 = _mm256_sub_pd(z76, z33);
        const __m256d z79 = _mm256_fmadd_pd(_mm256_set1_pd(-1.7320508075688767), z34, z77);
        const __m256d z93 = _mm256_fmadd_pd(_mm256_set1_pd(-1.9021130325903073), z32, z91);
        const __m256d z94 = _mm256_fmadd_pd(_mm256_set1_pd(2), z33, z92);
        const __m256d z109 = _mm256_sub_pd(z107, z33);
        const __m256d z110 = _mm256_fmadd_pd(_mm256_set1_pd(1.7320508075688774), z34, z108);
        const __m256d z123 = _mm256_fmadd_pd(_mm256_set1_pd(1.7320508075688774), z32, z120);
        const __m256d z124 = _mm256_sub_pd(z122, z33);
        const __m256d z138 = _mm256_fmadd_pd(_mm256_set1_pd(-1.1755705045849461), z32, z136);
        const __m256d z139 = _mm256_fmadd_pd(_mm256_set1_pd(2), z33, z137);
        const __m256d z154 = _mm256_sub_pd(z152, z33);
        const __m256d z155 = _mm256_fmadd_pd(_mm256_set1_pd(1.7320508075688774), z34, z153);
        const __m256d z51 = _mm256_fmadd_pd(_mm256_set1_pd(2), z33, z50);
        const __m256d z125 = _mm256_fmadd_pd(_mm256_set1_pd(-1.7320508075688767), z34, z123);
        const __m256d z39 = _mm256_permute2f128_pd(z35, z37, 0x20);
        const __m256d z41 = _mm256_permute2f128_pd(z35, z37, 0x31);
        const __m256d z40 = _mm256_permute2f128_pd(z36, z38, 0x20);
        const __m256d z42 = _mm256_permute2f128_pd(z36, z38, 0x31);
        const __m256d z43 = _mm256_unpacklo_pd(z39, z40);
        const __m256d z44 = _mm256_unpackhi_pd(z39, z40);
        const __m256d z45 = _mm256_unpacklo_pd(z41, z42);
        const __m256d z46 = _mm256_unpackhi_pd(z41, z42);
        const __m256d z64 = _mm256_fmadd_pd(_mm256_set1_pd(-1.6180339887498947), z43, z62);
        const __m256d z65 = _mm256_fmadd_pd(_mm256_set1_pd(1.1755705045849465), z44, z63);
        const __m256d z80 = _mm256_fmadd_pd(_mm256_set1_pd(0.61803398874989446), z43, z78);
        const __m256d z81 = _mm256_fmadd_pd(_mm256_set1_pd(-1.9021130325903073), z44, z79);
        const __m256d z95 = _mm256_fmadd_pd(_mm256_set1_pd(0.6180339887498949), z43, z94);
        const __m256d z96 = _mm256_fmadd_pd(_mm256_set1_pd(1.9021130325903071), z44, z93);
        const __m256d z111 = _mm256_fmadd_pd(_mm256_set1_pd(-1.6180339887498951), z43, z109);
        const __m256d z112 = _mm256_fmadd_pd(_mm256_set1_pd(-1.1755705045849461), z44, z110);
        const __m256d z126 = _mm256_fmadd_pd(_mm256_set1_pd(2), z43, z124);
        const __m256d z140 = _mm256_fmadd_pd(_mm256_set1_pd(-1.6180339887498947), z43, z139);
        const __m256d z141 = _mm256_fmadd_pd(_mm256_set1_pd(1.1755705045849465), z44, z138);
        const __m256d z156 = _mm256_fmadd_pd(_mm256_set1_pd(0.61803398874989446), z43, z154);
        const __m256d z157 = _mm256_fmadd_pd(_mm256_set1_pd(-1.9021130325903073), z44, z155);
        const __m256d z52 = _mm256_fmadd_pd(_mm256_set1_pd(2), z43, z51);
        const __m256d z66 = _mm256_fmadd_pd(_mm256_set1_pd(-1.9562952014676114), z45, z64);
        const __m256d z67 = _mm256_fmadd_pd(_mm256_set1_pd(0.41582338163551863), z46, z65);
        const __m256d z82 = _mm256_fmadd_pd(_mm256_set1_pd(1.827090915285202), z45, z80);
        const __m256d z83 = _mm256_fmadd_pd(_mm256_set1_pd(-0.81347328615160031), z46, z81);
        const __m256d z97 = _mm256_fmadd_pd(_mm256_set1_pd(-1.6180339887498947), z45, z95);
        const __m256d z98 = _mm256_fmadd_pd(_mm256_set1_pd(1.1755705045849465), z46, z96);
        const __m256d z113 = _mm256_fmadd_pd(_mm256_set1_pd(1.3382612127177169), z45, z111);
        const __m256d z114 = _mm256_fmadd_pd(_mm256_set1_pd(-1.486289650954788), z46, z112);
        const __m256d z127 = _mm256_sub_pd(z126, z45);
        const __m256d z128 = _mm256_fmadd_pd(_mm256_set1_pd(1.7320508075688774), z46, z125);
        const __m256d z142 = _mm256_fmadd_pd(_mm256_set1_pd(0.61803398874989446), z45, z140);
        const __m256d z143 = _mm256_fmadd_pd(_mm256_set1_pd(-1.9021130325903073), z46, z141);
        const __m256d z158 = _mm256_fmadd_pd(_mm256_set1_pd(-0.20905692653530666), z45, z156);
        const __m256d z159 = _mm256_fmadd_pd(_mm256_set1_pd(1.9890437907365468), z46, z157);
        const __m256d z53 = _mm256_fmadd_pd(_mm256_set1_pd(2), z45, z52);
        const __m256d z68 = _mm256_sub_pd(z66, z67);
        const __m256d z69 = _mm256_add_pd(z66, z67);
        const __m256d z84 = _mm256_sub_pd(z82, z83);
        const __m256d z85 = _mm256_add_pd(z82, z83);
        const __m256d z99 = _mm256_sub_pd(z97, z98);
        const __m256d z100 = _mm256_add_pd(z97, z98);
        const __m256d z115 = _mm256_sub_pd(z113, z114);
        const __m256d z116 = _mm256_add_pd(z113, z114);
        const __m256d z129 = _mm256_sub_pd(z127, z128);
        const __m256d z130 = _mm256_add_pd(z127, z128);
        const __m256d z144 = _mm256_sub_pd(z142, z143);
        const __m256d z145 = _mm256_add_pd(z142, z143);
        const __m256d z160 = _mm256_sub_pd(z158, z159);
        const __m256d z161 = _mm256_add_pd(z158, z159);
        const __m256d z162 = _mm256_unpacklo_pd(z53, z68);
        const __m256d z163 = _mm256_unpackhi_pd(z53, z68);
        const __m256d z164 = _mm256_unpacklo_pd(z84, z99);
        const __m256d z167 = _mm256_permute2f128_pd(z162, z164, 0x31);
        const __m256d z169 = _mm256_permute2f128_pd(z162, z164, 0x20);
        const __m256d z165 = _mm256_unpackhi_pd(z84, z99);
        const __m256d z166 = _mm256_permute2f128_pd(z163, z165, 0x31);
        const __m256d z168 = _mm256_permute2f128_pd(z163, z165, 0x20);
        const __m256d z170 = _mm256_unpacklo_pd(z115, z129);
        const __m256d z171 = _mm256_unpackhi_pd(z115, z129);
        const __m256d z172 = _mm256_unpacklo_pd(z144, z160);
        const __m256d z175 = _mm256_permute2f128_pd(z170, z172, 0x31);
        const __m256d z177 = _mm256_permute2f128_pd(z170, z172, 0x20);
        const __m256d z173 = _mm256_unpackhi_pd(z144, z160);
        const __m256d z174 = _mm256_permute2f128_pd(z171, z173, 0x31);
        const __m256d z176 = _mm256_permute2f128_pd(z171, z173, 0x20);
        const __m256d z178 = _mm256_unpacklo_pd(z161, z145);
        const __m256d z179 = _mm256_unpackhi_pd(z161, z145);
        const __m256d z180 = _mm256_unpacklo_pd(z130, z116);
        const __m256d z183 = _mm256_permute2f128_pd(z178, z180, 0x31);
        const __m256d z185 = _mm256_permute2f128_pd(z178, z180, 0x20);
        const __m256d z181 = _mm256_unpackhi_pd(z130, z116);
        const __m256d z182 = _mm256_permute2f128_pd(z179, z181, 0x31);
        const __m256d z184 = _mm256_permute2f128_pd(z179, z181, 0x20);
        const __m256d z186 = _mm256_unpacklo_pd(z116, z100);
        const __m256d z187 = _mm256_unpackhi_pd(z116, z100);
        const __m256d z188 = _mm256_unpacklo_pd(z85, z69);
        const __m256d z191 = _mm256_permute2f128_pd(z186, z188, 0x31);
        const __m256d z193 = _mm256_permute2f128_pd(z186, z188, 0x20);
        const __m256d z189 = _mm256_unpackhi_pd(z85, z69);
        const __m256d z190 = _mm256_permute2f128_pd(z187, z189, 0x31);
        const __m256d z192 = _mm256_permute2f128_pd(z187, z189, 0x20);
        _mm256_storeu_pd(&zout[(size_t)k*OLs + 0], z169);
        _mm256_storeu_pd(&zout[((size_t)k + 1)*OLs + 0], z168);
        _mm256_storeu_pd(&zout[((size_t)k + 2)*OLs + 0], z167);
        _mm256_storeu_pd(&zout[((size_t)k + 3)*OLs + 0], z166);
        _mm256_storeu_pd(&zout[(size_t)k*OLs + 4], z177);
        _mm256_storeu_pd(&zout[((size_t)k + 1)*OLs + 4], z176);
        _mm256_storeu_pd(&zout[((size_t)k + 2)*OLs + 4], z175);
        _mm256_storeu_pd(&zout[((size_t)k + 3)*OLs + 4], z174);
        _mm256_storeu_pd(&zout[(size_t)k*OLs + 8], z185);
        _mm256_storeu_pd(&zout[((size_t)k + 1)*OLs + 8], z184);
        _mm256_storeu_pd(&zout[((size_t)k + 2)*OLs + 8], z183);
        _mm256_storeu_pd(&zout[((size_t)k + 3)*OLs + 8], z182);
        _mm256_storeu_pd(&zout[(size_t)k*OLs + 11], z193);
        _mm256_storeu_pd(&zout[((size_t)k + 1)*OLs + 11], z192);
        _mm256_storeu_pd(&zout[((size_t)k + 2)*OLs + 11], z191);
        _mm256_storeu_pd(&zout[((size_t)k + 3)*OLs + 11], z190);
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
        const __m128d z39 = _mm_mul_pd(_ZW7_c, z6);
        const __m128d z55 = _mm_mul_pd(_ZW8_c, z6);
        const __m128d z86 = _mm_mul_pd(_ZW9_c, z6);
        const __m128d z131 = _mm_mul_pd(_ZW10_c, z6);
        const __m128d z38 = _mm_fmadd_pd(_mm_set1_pd(1.8270909152852017), z5, z2);
        const __m128d z54 = _mm_fmadd_pd(_mm_set1_pd(1.3382612127177165), z5, z2);
        const __m128d z70 = _mm_fmadd_pd(_mm_set1_pd(0.6180339887498949), z5, z2);
        const __m128d z85 = _mm_fmadd_pd(_mm_set1_pd(-0.20905692653530666), z5, z2);
        const __m128d z101 = _mm_sub_pd(z2, z5);
        const __m128d z115 = _mm_fmadd_pd(_mm_set1_pd(-1.6180339887498947), z5, z2);
        const __m128d z130 = _mm_fmadd_pd(_mm_set1_pd(-1.9562952014676114), z5, z2);
        const __m128d z71 = _mm_mul_pd(_ZW11_c, z6);
        const __m128d z116 = _mm_mul_pd(_ZW12_c, z6);
        const __m128d z31 = _mm_fmadd_pd(_mm_set1_pd(2), z5, z2);
        const __m128d z102 = _mm_mul_pd(_ZW13_c, z6);
        const __m128d z9 = _mm_unpacklo_pd(z7, z8);
        const __m128d z10 = _mm_unpackhi_pd(z7, z8);
        const __m128d z40 = _mm_fmadd_pd(_mm_set1_pd(1.3382612127177165), z9, z38);
        const __m128d z41 = _mm_fmadd_pd(_mm_set1_pd(1.4862896509547883), z10, z39);
        const __m128d z56 = _mm_fmadd_pd(_mm_set1_pd(-0.20905692653530666), z9, z54);
        const __m128d z57 = _mm_fmadd_pd(_mm_set1_pd(1.9890437907365468), z10, z55);
        const __m128d z72 = _mm_fmadd_pd(_mm_set1_pd(-1.6180339887498947), z9, z70);
        const __m128d z87 = _mm_fmadd_pd(_mm_set1_pd(-1.9562952014676114), z9, z85);
        const __m128d z88 = _mm_fmadd_pd(_mm_set1_pd(-0.41582338163551813), z10, z86);
        const __m128d z103 = _mm_sub_pd(z101, z9);
        const __m128d z117 = _mm_fmadd_pd(_mm_set1_pd(0.61803398874989446), z9, z115);
        const __m128d z132 = _mm_fmadd_pd(_mm_set1_pd(1.827090915285202), z9, z130);
        const __m128d z133 = _mm_fmadd_pd(_mm_set1_pd(-0.81347328615160031), z10, z131);
        const __m128d z32 = _mm_fmadd_pd(_mm_set1_pd(2), z9, z31);
        const __m128d z73 = _mm_fmadd_pd(_mm_set1_pd(1.1755705045849465), z10, z71);
        const __m128d z118 = _mm_fmadd_pd(_mm_set1_pd(-1.9021130325903073), z10, z116);
        const __m128d z104 = _mm_fmadd_pd(_mm_set1_pd(-1.7320508075688767), z10, z102);
        const __m128d z13 = _mm_unpacklo_pd(z11, z12);
        const __m128d z14 = _mm_unpackhi_pd(z11, z12);
        const __m128d z42 = _mm_fmadd_pd(_mm_set1_pd(0.6180339887498949), z13, z40);
        const __m128d z43 = _mm_fmadd_pd(_mm_set1_pd(1.9021130325903071), z14, z41);
        const __m128d z58 = _mm_fmadd_pd(_mm_set1_pd(-1.6180339887498947), z13, z56);
        const __m128d z59 = _mm_fmadd_pd(_mm_set1_pd(1.1755705045849465), z14, z57);
        const __m128d z74 = _mm_fmadd_pd(_mm_set1_pd(-1.6180339887498951), z13, z72);
        const __m128d z89 = _mm_fmadd_pd(_mm_set1_pd(0.61803398874989446), z13, z87);
        const __m128d z90 = _mm_fmadd_pd(_mm_set1_pd(-1.9021130325903073), z14, z88);
        const __m128d z105 = _mm_fmadd_pd(_mm_set1_pd(2), z13, z103);
        const __m128d z119 = _mm_fmadd_pd(_mm_set1_pd(0.6180339887498949), z13, z117);
        const __m128d z134 = _mm_fmadd_pd(_mm_set1_pd(-1.6180339887498947), z13, z132);
        const __m128d z135 = _mm_fmadd_pd(_mm_set1_pd(1.1755705045849465), z14, z133);
        const __m128d z33 = _mm_fmadd_pd(_mm_set1_pd(2), z13, z32);
        const __m128d z75 = _mm_fmadd_pd(_mm_set1_pd(-1.1755705045849461), z14, z73);
        const __m128d z120 = _mm_fmadd_pd(_mm_set1_pd(1.9021130325903071), z14, z118);
        const __m128d z17 = _mm_unpacklo_pd(z15, z16);
        const __m128d z18 = _mm_unpackhi_pd(z15, z16);
        const __m128d z44 = _mm_fmadd_pd(_mm_set1_pd(-0.20905692653530666), z17, z42);
        const __m128d z45 = _mm_fmadd_pd(_mm_set1_pd(1.9890437907365468), z18, z43);
        const __m128d z60 = _mm_fmadd_pd(_mm_set1_pd(-1.9562952014676114), z17, z58);
        const __m128d z61 = _mm_fmadd_pd(_mm_set1_pd(-0.41582338163551813), z18, z59);
        const __m128d z76 = _mm_fmadd_pd(_mm_set1_pd(0.61803398874989446), z17, z74);
        const __m128d z91 = _mm_fmadd_pd(_mm_set1_pd(1.8270909152852017), z17, z89);
        const __m128d z92 = _mm_fmadd_pd(_mm_set1_pd(0.81347328615160031), z18, z90);
        const __m128d z106 = _mm_sub_pd(z105, z17);
        const __m128d z121 = _mm_fmadd_pd(_mm_set1_pd(-1.6180339887498951), z17, z119);
        const __m128d z136 = _mm_fmadd_pd(_mm_set1_pd(1.3382612127177169), z17, z134);
        const __m128d z137 = _mm_fmadd_pd(_mm_set1_pd(-1.486289650954788), z18, z135);
        const __m128d z34 = _mm_fmadd_pd(_mm_set1_pd(2), z17, z33);
        const __m128d z77 = _mm_fmadd_pd(_mm_set1_pd(-1.9021130325903073), z18, z75);
        const __m128d z107 = _mm_fmadd_pd(_mm_set1_pd(1.7320508075688774), z18, z104);
        const __m128d z122 = _mm_fmadd_pd(_mm_set1_pd(-1.1755705045849461), z18, z120);
        const __m128d z21 = _mm_unpacklo_pd(z19, z20);
        const __m128d z22 = _mm_unpackhi_pd(z19, z20);
        const __m128d z46 = _mm_sub_pd(z44, z21);
        const __m128d z47 = _mm_fmadd_pd(_mm_set1_pd(1.7320508075688774), z22, z45);
        const __m128d z62 = _mm_sub_pd(z60, z21);
        const __m128d z63 = _mm_fmadd_pd(_mm_set1_pd(-1.7320508075688767), z22, z61);
        const __m128d z78 = _mm_fmadd_pd(_mm_set1_pd(2), z21, z76);
        const __m128d z93 = _mm_sub_pd(z91, z21);
        const __m128d z94 = _mm_fmadd_pd(_mm_set1_pd(1.7320508075688774), z22, z92);
        const __m128d z108 = _mm_sub_pd(z106, z21);
        const __m128d z123 = _mm_fmadd_pd(_mm_set1_pd(2), z21, z121);
        const __m128d z138 = _mm_sub_pd(z136, z21);
        const __m128d z139 = _mm_fmadd_pd(_mm_set1_pd(1.7320508075688774), z22, z137);
        const __m128d z35 = _mm_fmadd_pd(_mm_set1_pd(2), z21, z34);
        const __m128d z109 = _mm_fmadd_pd(_mm_set1_pd(-1.7320508075688767), z22, z107);
        const __m128d z25 = _mm_unpacklo_pd(z23, z24);
        const __m128d z26 = _mm_unpackhi_pd(z23, z24);
        const __m128d z48 = _mm_fmadd_pd(_mm_set1_pd(-1.6180339887498947), z25, z46);
        const __m128d z49 = _mm_fmadd_pd(_mm_set1_pd(1.1755705045849465), z26, z47);
        const __m128d z64 = _mm_fmadd_pd(_mm_set1_pd(0.61803398874989446), z25, z62);
        const __m128d z65 = _mm_fmadd_pd(_mm_set1_pd(-1.9021130325903073), z26, z63);
        const __m128d z79 = _mm_fmadd_pd(_mm_set1_pd(0.6180339887498949), z25, z78);
        const __m128d z80 = _mm_fmadd_pd(_mm_set1_pd(1.9021130325903071), z26, z77);
        const __m128d z95 = _mm_fmadd_pd(_mm_set1_pd(-1.6180339887498951), z25, z93);
        const __m128d z96 = _mm_fmadd_pd(_mm_set1_pd(-1.1755705045849461), z26, z94);
        const __m128d z110 = _mm_fmadd_pd(_mm_set1_pd(2), z25, z108);
        const __m128d z124 = _mm_fmadd_pd(_mm_set1_pd(-1.6180339887498947), z25, z123);
        const __m128d z125 = _mm_fmadd_pd(_mm_set1_pd(1.1755705045849465), z26, z122);
        const __m128d z140 = _mm_fmadd_pd(_mm_set1_pd(0.61803398874989446), z25, z138);
        const __m128d z141 = _mm_fmadd_pd(_mm_set1_pd(-1.9021130325903073), z26, z139);
        const __m128d z36 = _mm_fmadd_pd(_mm_set1_pd(2), z25, z35);
        const __m128d z29 = _mm_unpacklo_pd(z27, z28);
        const __m128d z30 = _mm_unpackhi_pd(z27, z28);
        const __m128d z50 = _mm_fmadd_pd(_mm_set1_pd(-1.9562952014676114), z29, z48);
        const __m128d z51 = _mm_fmadd_pd(_mm_set1_pd(0.41582338163551863), z30, z49);
        const __m128d z66 = _mm_fmadd_pd(_mm_set1_pd(1.827090915285202), z29, z64);
        const __m128d z67 = _mm_fmadd_pd(_mm_set1_pd(-0.81347328615160031), z30, z65);
        const __m128d z81 = _mm_fmadd_pd(_mm_set1_pd(-1.6180339887498947), z29, z79);
        const __m128d z82 = _mm_fmadd_pd(_mm_set1_pd(1.1755705045849465), z30, z80);
        const __m128d z97 = _mm_fmadd_pd(_mm_set1_pd(1.3382612127177169), z29, z95);
        const __m128d z98 = _mm_fmadd_pd(_mm_set1_pd(-1.486289650954788), z30, z96);
        const __m128d z111 = _mm_sub_pd(z110, z29);
        const __m128d z112 = _mm_fmadd_pd(_mm_set1_pd(1.7320508075688774), z30, z109);
        const __m128d z126 = _mm_fmadd_pd(_mm_set1_pd(0.61803398874989446), z29, z124);
        const __m128d z127 = _mm_fmadd_pd(_mm_set1_pd(-1.9021130325903073), z30, z125);
        const __m128d z142 = _mm_fmadd_pd(_mm_set1_pd(-0.20905692653530666), z29, z140);
        const __m128d z143 = _mm_fmadd_pd(_mm_set1_pd(1.9890437907365468), z30, z141);
        const __m128d z37 = _mm_fmadd_pd(_mm_set1_pd(2), z29, z36);
        const __m128d z52 = _mm_sub_pd(z50, z51);
        const __m128d z146 = _mm_unpacklo_pd(z37, z52);
        const __m128d z147 = _mm_unpackhi_pd(z37, z52);
        const __m128d z53 = _mm_add_pd(z50, z51);
        const __m128d z68 = _mm_sub_pd(z66, z67);
        const __m128d z69 = _mm_add_pd(z66, z67);
        const __m128d z160 = _mm_unpacklo_pd(z69, z53);
        const __m128d z161 = _mm_unpackhi_pd(z69, z53);
        const __m128d z83 = _mm_sub_pd(z81, z82);
        const __m128d z148 = _mm_unpacklo_pd(z68, z83);
        const __m128d z149 = _mm_unpackhi_pd(z68, z83);
        const __m128d z84 = _mm_add_pd(z81, z82);
        const __m128d z158 = _mm_unpacklo_pd(z84, z69);
        const __m128d z159 = _mm_unpackhi_pd(z84, z69);
        const __m128d z99 = _mm_sub_pd(z97, z98);
        const __m128d z100 = _mm_add_pd(z97, z98);
        const __m128d z113 = _mm_sub_pd(z111, z112);
        const __m128d z150 = _mm_unpacklo_pd(z99, z113);
        const __m128d z151 = _mm_unpackhi_pd(z99, z113);
        const __m128d z114 = _mm_add_pd(z111, z112);
        const __m128d z156 = _mm_unpacklo_pd(z114, z100);
        const __m128d z157 = _mm_unpackhi_pd(z114, z100);
        const __m128d z128 = _mm_sub_pd(z126, z127);
        const __m128d z129 = _mm_add_pd(z126, z127);
        const __m128d z144 = _mm_sub_pd(z142, z143);
        const __m128d z152 = _mm_unpacklo_pd(z128, z144);
        const __m128d z153 = _mm_unpackhi_pd(z128, z144);
        const __m128d z145 = _mm_add_pd(z142, z143);
        const __m128d z154 = _mm_unpacklo_pd(z145, z129);
        const __m128d z155 = _mm_unpackhi_pd(z145, z129);
        _mm_storeu_pd(&y0[0], z146);
        _mm_storeu_pd(&y1[0], z147);
        _mm_storeu_pd(&y0[2], z148);
        _mm_storeu_pd(&y1[2], z149);
        _mm_storeu_pd(&y0[4], z150);
        _mm_storeu_pd(&y1[4], z151);
        _mm_storeu_pd(&y0[6], z152);
        _mm_storeu_pd(&y1[6], z153);
        _mm_storeu_pd(&y0[8], z154);
        _mm_storeu_pd(&y1[8], z155);
        _mm_storeu_pd(&y0[10], z156);
        _mm_storeu_pd(&y1[10], z157);
        _mm_storeu_pd(&y0[12], z158);
        _mm_storeu_pd(&y1[12], z159);
        _mm_storeu_pd(&y0[13], z160);
        _mm_storeu_pd(&y1[13], z161);
        }
        k += 2;
    }
}
