/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix15_z_r2zr_fwd_avx2 - the forward DFT of 15 real points of each row of a batch.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   Each of `count` rows is one whole real transform. The 15 real values of row k are
 *   zin[k*Ls + j], j = 0..14, and its bins 0..7, the half of the spectrum that a real input does
 *   not repeat, go to zout[2*(k*OLs + p)]. The arithmetic is real throughout, and the bin 0 is
 *   stored with an imaginary part of zero. A lane is a row. In place is legal, with zout = zin
 *   and Ls = 2*OLs.
 *   No twiddle table: tw_re, tw_im, Gs and OGs are not used.
 *   Any count of at least 1. The main loop takes 4 rows for each iteration; the rows that are
 *   left run two at a time in 128-bit vectors, and a single last row runs in both lanes.
 *
 * Figures, one iteration of the main loop: 4 rows
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             115: 25 add/sub, 7 mul, 83 fused multiply-add, 0 sign flips
 *   shuffles               63
 *   loads / stores         16 / 16
 *   values alive at once   28 at most, in the order written
 *   stack, GCC 16.2 -O3    47 stores, 50 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 15 --cil-r2zr --isa avx2 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m256d _ZW0_c = { -0.40673664307580015, -0.40673664307580015, -0.40673664307580015, -0.40673664307580015 };
static const __m256d _ZW0_s = { -0, 0, -0, 0 };
static const __m256d _ZW1_c = { -0.74314482547739413, -0.74314482547739413, -0.74314482547739413, -0.74314482547739413 };
static const __m256d _ZW1_s = { -0, 0, -0, 0 };
static const __m128d _ZW10_c = { -0.20791169081775931, -0.20791169081775931 };
static const __m128d _ZW10_s = { -0, 0 };
static const __m128d _ZW11_c = { -0.95105651629515353, -0.95105651629515353 };
static const __m128d _ZW11_s = { -0, 0 };
static const __m128d _ZW12_c = { -0.58778525229247325, -0.58778525229247325 };
static const __m128d _ZW12_s = { -0, 0 };
static const __m128d _ZW13_c = { -0.86602540378443871, -0.86602540378443871 };
static const __m128d _ZW13_s = { -0, 0 };
static const __m256d _ZW2_c = { -0.9945218953682734, -0.9945218953682734, -0.9945218953682734, -0.9945218953682734 };
static const __m256d _ZW2_s = { -0, 0, -0, 0 };
static const __m256d _ZW3_c = { -0.20791169081775931, -0.20791169081775931, -0.20791169081775931, -0.20791169081775931 };
static const __m256d _ZW3_s = { -0, 0, -0, 0 };
static const __m256d _ZW4_c = { -0.95105651629515353, -0.95105651629515353, -0.95105651629515353, -0.95105651629515353 };
static const __m256d _ZW4_s = { -0, 0, -0, 0 };
static const __m256d _ZW5_c = { -0.58778525229247325, -0.58778525229247325, -0.58778525229247325, -0.58778525229247325 };
static const __m256d _ZW5_s = { -0, 0, -0, 0 };
static const __m256d _ZW6_c = { -0.86602540378443871, -0.86602540378443871, -0.86602540378443871, -0.86602540378443871 };
static const __m256d _ZW6_s = { -0, 0, -0, 0 };
static const __m128d _ZW7_c = { -0.40673664307580015, -0.40673664307580015 };
static const __m128d _ZW7_s = { -0, 0 };
static const __m128d _ZW8_c = { -0.74314482547739413, -0.74314482547739413 };
static const __m128d _ZW8_s = { -0, 0 };
static const __m128d _ZW9_c = { -0.9945218953682734, -0.9945218953682734 };
static const __m128d _ZW9_s = { -0, 0 };

__attribute__((target("avx2,fma")))
void radix15_z_r2zr_fwd_avx2(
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
        const __m256d z36 = _mm256_loadu_pd(&zin[(size_t)k*Ls + 11]);
        const __m256d z37 = _mm256_loadu_pd(&zin[((size_t)k + 1)*Ls + 11]);
        const __m256d z38 = _mm256_loadu_pd(&zin[((size_t)k + 2)*Ls + 11]);
        const __m256d z39 = _mm256_loadu_pd(&zin[((size_t)k + 3)*Ls + 11]);
        const __m256d z163 = _mm256_setzero_pd();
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
        const __m256d z21 = _mm256_permute2f128_pd(z16, z18, 0x31);
        const __m256d z20 = _mm256_permute2f128_pd(z17, z19, 0x31);
        const __m256d z29 = _mm256_unpackhi_pd(z24, z25);
        const __m256d z28 = _mm256_unpacklo_pd(z24, z25);
        const __m256d z31 = _mm256_unpackhi_pd(z26, z27);
        const __m256d z30 = _mm256_unpacklo_pd(z26, z27);
        const __m256d z32 = _mm256_permute2f128_pd(z29, z31, 0x31);
        const __m256d z33 = _mm256_permute2f128_pd(z28, z30, 0x31);
        const __m256d z51 = _mm256_add_pd(z23, z32);
        const __m256d z58 = _mm256_sub_pd(z23, z32);
        const __m256d z34 = _mm256_permute2f128_pd(z29, z31, 0x20);
        const __m256d z52 = _mm256_add_pd(z22, z33);
        const __m256d z59 = _mm256_sub_pd(z22, z33);
        const __m256d z35 = _mm256_permute2f128_pd(z28, z30, 0x20);
        const __m256d z53 = _mm256_add_pd(z21, z34);
        const __m256d z60 = _mm256_sub_pd(z21, z34);
        const __m256d z54 = _mm256_add_pd(z20, z35);
        const __m256d z61 = _mm256_sub_pd(z20, z35);
        const __m256d z41 = _mm256_unpackhi_pd(z36, z37);
        const __m256d z40 = _mm256_unpacklo_pd(z36, z37);
        const __m256d z43 = _mm256_unpackhi_pd(z38, z39);
        const __m256d z42 = _mm256_unpacklo_pd(z38, z39);
        const __m256d z44 = _mm256_permute2f128_pd(z41, z43, 0x31);
        const __m256d z45 = _mm256_permute2f128_pd(z40, z42, 0x31);
        const __m256d z48 = _mm256_add_pd(z10, z44);
        const __m256d z55 = _mm256_sub_pd(z10, z44);
        const __m256d z46 = _mm256_permute2f128_pd(z41, z43, 0x20);
        const __m256d z49 = _mm256_add_pd(z9, z45);
        const __m256d z56 = _mm256_sub_pd(z9, z45);
        const __m256d z62 = _mm256_add_pd(z11, z48);
        const __m256d z69 = _mm256_fmadd_pd(_mm256_set1_pd(0.91354545764260087), z48, z11);
        const __m256d z70 = _mm256_mul_pd(_ZW0_c, z55);
        const __m256d z83 = _mm256_fmadd_pd(_mm256_set1_pd(0.66913060635885824), z48, z11);
        const __m256d z84 = _mm256_mul_pd(_ZW1_c, z55);
        const __m256d z97 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494745), z48, z11);
        const __m256d z110 = _mm256_fmadd_pd(_mm256_set1_pd(-0.10452846326765333), z48, z11);
        const __m256d z111 = _mm256_mul_pd(_ZW2_c, z55);
        const __m256d z124 = _mm256_fmadd_pd(_mm256_set1_pd(-0.49999999999999978), z48, z11);
        const __m256d z136 = _mm256_fmadd_pd(_mm256_set1_pd(-0.80901699437494734), z48, z11);
        const __m256d z149 = _mm256_fmadd_pd(_mm256_set1_pd(-0.97814760073380569), z48, z11);
        const __m256d z150 = _mm256_mul_pd(_ZW3_c, z55);
        const __m256d z50 = _mm256_add_pd(z8, z46);
        const __m256d z57 = _mm256_sub_pd(z8, z46);
        const __m256d z98 = _mm256_mul_pd(_ZW4_c, z55);
        const __m256d z137 = _mm256_mul_pd(_ZW5_c, z55);
        const __m256d z63 = _mm256_add_pd(z62, z49);
        const __m256d z71 = _mm256_fmadd_pd(_mm256_set1_pd(0.66913060635885824), z49, z69);
        const __m256d z72 = _mm256_fmadd_pd(_mm256_set1_pd(-0.74314482547739413), z56, z70);
        const __m256d z85 = _mm256_fmadd_pd(_mm256_set1_pd(-0.10452846326765333), z49, z83);
        const __m256d z86 = _mm256_fmadd_pd(_mm256_set1_pd(-0.9945218953682734), z56, z84);
        const __m256d z99 = _mm256_fmadd_pd(_mm256_set1_pd(-0.80901699437494734), z49, z97);
        const __m256d z112 = _mm256_fmadd_pd(_mm256_set1_pd(-0.97814760073380569), z49, z110);
        const __m256d z113 = _mm256_fmadd_pd(_mm256_set1_pd(0.20791169081775907), z56, z111);
        const __m256d z126 = _mm256_fmadd_pd(_mm256_set1_pd(-0.50000000000000044), z49, z124);
        const __m256d z138 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494723), z49, z136);
        const __m256d z151 = _mm256_fmadd_pd(_mm256_set1_pd(0.91354545764260098), z49, z149);
        const __m256d z152 = _mm256_fmadd_pd(_mm256_set1_pd(0.40673664307580015), z56, z150);
        const __m256d z125 = _mm256_mul_pd(_ZW6_c, z55);
        const __m256d z64 = _mm256_add_pd(z63, z50);
        const __m256d z73 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494745), z50, z71);
        const __m256d z74 = _mm256_fmadd_pd(_mm256_set1_pd(-0.95105651629515353), z57, z72);
        const __m256d z87 = _mm256_fmadd_pd(_mm256_set1_pd(-0.80901699437494734), z50, z85);
        const __m256d z88 = _mm256_fmadd_pd(_mm256_set1_pd(-0.58778525229247325), z57, z86);
        const __m256d z100 = _mm256_fmadd_pd(_mm256_set1_pd(-0.58778525229247325), z56, z98);
        const __m256d z101 = _mm256_fmadd_pd(_mm256_set1_pd(-0.80901699437494756), z50, z99);
        const __m256d z114 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494723), z50, z112);
        const __m256d z115 = _mm256_fmadd_pd(_mm256_set1_pd(0.95105651629515364), z57, z113);
        const __m256d z128 = _mm256_add_pd(z126, z50);
        const __m256d z139 = _mm256_fmadd_pd(_mm256_set1_pd(0.95105651629515364), z56, z137);
        const __m256d z140 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494745), z50, z138);
        const __m256d z153 = _mm256_fmadd_pd(_mm256_set1_pd(-0.80901699437494734), z50, z151);
        const __m256d z154 = _mm256_fmadd_pd(_mm256_set1_pd(-0.58778525229247325), z57, z152);
        const __m256d z65 = _mm256_add_pd(z64, z51);
        const __m256d z75 = _mm256_fmadd_pd(_mm256_set1_pd(-0.10452846326765333), z51, z73);
        const __m256d z76 = _mm256_fmadd_pd(_mm256_set1_pd(-0.9945218953682734), z58, z74);
        const __m256d z89 = _mm256_fmadd_pd(_mm256_set1_pd(-0.97814760073380569), z51, z87);
        const __m256d z90 = _mm256_fmadd_pd(_mm256_set1_pd(0.20791169081775907), z58, z88);
        const __m256d z102 = _mm256_fmadd_pd(_mm256_set1_pd(0.58778525229247303), z57, z100);
        const __m256d z103 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494723), z51, z101);
        const __m256d z116 = _mm256_fmadd_pd(_mm256_set1_pd(0.91354545764260087), z51, z114);
        const __m256d z117 = _mm256_fmadd_pd(_mm256_set1_pd(-0.40673664307580015), z58, z115);
        const __m256d z127 = _mm256_fmadd_pd(_mm256_set1_pd(0.86602540378443837), z56, z125);
        const __m256d z129 = _mm256_fmadd_pd(_mm256_set1_pd(-0.49999999999999978), z51, z128);
        const __m256d z141 = _mm256_fmadd_pd(_mm256_set1_pd(-0.95105651629515353), z57, z139);
        const __m256d z142 = _mm256_fmadd_pd(_mm256_set1_pd(-0.80901699437494756), z51, z140);
        const __m256d z155 = _mm256_fmadd_pd(_mm256_set1_pd(0.66913060635885846), z51, z153);
        const __m256d z156 = _mm256_fmadd_pd(_mm256_set1_pd(0.74314482547739402), z58, z154);
        const __m256d z66 = _mm256_add_pd(z65, z52);
        const __m256d z77 = _mm256_fmadd_pd(_mm256_set1_pd(-0.49999999999999978), z52, z75);
        const __m256d z78 = _mm256_fmadd_pd(_mm256_set1_pd(-0.86602540378443871), z59, z76);
        const __m256d z91 = _mm256_fmadd_pd(_mm256_set1_pd(-0.50000000000000044), z52, z89);
        const __m256d z92 = _mm256_fmadd_pd(_mm256_set1_pd(0.86602540378443837), z59, z90);
        const __m256d z104 = _mm256_fmadd_pd(_mm256_set1_pd(0.95105651629515364), z58, z102);
        const __m256d z105 = _mm256_add_pd(z103, z52);
        const __m256d z118 = _mm256_fmadd_pd(_mm256_set1_pd(-0.49999999999999978), z52, z116);
        const __m256d z119 = _mm256_fmadd_pd(_mm256_set1_pd(-0.86602540378443871), z59, z117);
        const __m256d z130 = _mm256_fmadd_pd(_mm256_set1_pd(-0.86602540378443871), z58, z127);
        const __m256d z131 = _mm256_fmadd_pd(_mm256_set1_pd(-0.50000000000000044), z52, z129);
        const __m256d z143 = _mm256_fmadd_pd(_mm256_set1_pd(0.58778525229247303), z58, z141);
        const __m256d z144 = _mm256_add_pd(z142, z52);
        const __m256d z157 = _mm256_fmadd_pd(_mm256_set1_pd(-0.49999999999999978), z52, z155);
        const __m256d z158 = _mm256_fmadd_pd(_mm256_set1_pd(-0.86602540378443871), z59, z156);
        const __m256d z67 = _mm256_add_pd(z66, z53);
        const __m256d z79 = _mm256_fmadd_pd(_mm256_set1_pd(-0.80901699437494734), z53, z77);
        const __m256d z80 = _mm256_fmadd_pd(_mm256_set1_pd(-0.58778525229247325), z60, z78);
        const __m256d z93 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494723), z53, z91);
        const __m256d z94 = _mm256_fmadd_pd(_mm256_set1_pd(0.95105651629515364), z60, z92);
        const __m256d z106 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494745), z53, z105);
        const __m256d z107 = _mm256_fmadd_pd(_mm256_set1_pd(-0.95105651629515353), z60, z104);
        const __m256d z120 = _mm256_fmadd_pd(_mm256_set1_pd(-0.80901699437494756), z53, z118);
        const __m256d z121 = _mm256_fmadd_pd(_mm256_set1_pd(0.58778525229247303), z60, z119);
        const __m256d z132 = _mm256_fmadd_pd(_mm256_set1_pd(0.86602540378443837), z59, z130);
        const __m256d z133 = _mm256_add_pd(z131, z53);
        const __m256d z145 = _mm256_fmadd_pd(_mm256_set1_pd(-0.80901699437494734), z53, z144);
        const __m256d z146 = _mm256_fmadd_pd(_mm256_set1_pd(-0.58778525229247325), z60, z143);
        const __m256d z159 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494723), z53, z157);
        const __m256d z160 = _mm256_fmadd_pd(_mm256_set1_pd(0.95105651629515364), z60, z158);
        const __m256d z68 = _mm256_add_pd(z67, z54);
        const __m256d z81 = _mm256_fmadd_pd(_mm256_set1_pd(-0.97814760073380569), z54, z79);
        const __m256d z82 = _mm256_fmadd_pd(_mm256_set1_pd(-0.20791169081775931), z61, z80);
        const __m256d z95 = _mm256_fmadd_pd(_mm256_set1_pd(0.91354545764260098), z54, z93);
        const __m256d z96 = _mm256_fmadd_pd(_mm256_set1_pd(0.40673664307580015), z61, z94);
        const __m256d z108 = _mm256_fmadd_pd(_mm256_set1_pd(-0.80901699437494734), z54, z106);
        const __m256d z109 = _mm256_fmadd_pd(_mm256_set1_pd(-0.58778525229247325), z61, z107);
        const __m256d z122 = _mm256_fmadd_pd(_mm256_set1_pd(0.66913060635885846), z54, z120);
        const __m256d z123 = _mm256_fmadd_pd(_mm256_set1_pd(0.74314482547739402), z61, z121);
        const __m256d z134 = _mm256_fmadd_pd(_mm256_set1_pd(-0.49999999999999978), z54, z133);
        const __m256d z135 = _mm256_fmadd_pd(_mm256_set1_pd(-0.86602540378443871), z61, z132);
        const __m256d z147 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494723), z54, z145);
        const __m256d z148 = _mm256_fmadd_pd(_mm256_set1_pd(0.95105651629515364), z61, z146);
        const __m256d z161 = _mm256_fmadd_pd(_mm256_set1_pd(-0.10452846326765333), z54, z159);
        const __m256d z162 = _mm256_fmadd_pd(_mm256_set1_pd(-0.9945218953682734), z61, z160);
        const __m256d z166 = _mm256_unpacklo_pd(z81, z82);
        const __m256d z167 = _mm256_unpackhi_pd(z81, z82);
        const __m256d z172 = _mm256_unpacklo_pd(z95, z96);
        const __m256d z173 = _mm256_unpackhi_pd(z95, z96);
        const __m256d z174 = _mm256_unpacklo_pd(z108, z109);
        const __m256d z176 = _mm256_permute2f128_pd(z172, z174, 0x20);
        const __m256d z177 = _mm256_permute2f128_pd(z172, z174, 0x31);
        const __m256d z175 = _mm256_unpackhi_pd(z108, z109);
        const __m256d z178 = _mm256_permute2f128_pd(z173, z175, 0x20);
        const __m256d z179 = _mm256_permute2f128_pd(z173, z175, 0x31);
        const __m256d z180 = _mm256_unpacklo_pd(z122, z123);
        const __m256d z181 = _mm256_unpackhi_pd(z122, z123);
        const __m256d z182 = _mm256_unpacklo_pd(z134, z135);
        const __m256d z184 = _mm256_permute2f128_pd(z180, z182, 0x20);
        const __m256d z185 = _mm256_permute2f128_pd(z180, z182, 0x31);
        const __m256d z183 = _mm256_unpackhi_pd(z134, z135);
        const __m256d z186 = _mm256_permute2f128_pd(z181, z183, 0x20);
        const __m256d z187 = _mm256_permute2f128_pd(z181, z183, 0x31);
        const __m256d z188 = _mm256_unpacklo_pd(z147, z148);
        const __m256d z189 = _mm256_unpackhi_pd(z147, z148);
        const __m256d z190 = _mm256_unpacklo_pd(z161, z162);
        const __m256d z192 = _mm256_permute2f128_pd(z188, z190, 0x20);
        const __m256d z193 = _mm256_permute2f128_pd(z188, z190, 0x31);
        const __m256d z191 = _mm256_unpackhi_pd(z161, z162);
        const __m256d z194 = _mm256_permute2f128_pd(z189, z191, 0x20);
        const __m256d z195 = _mm256_permute2f128_pd(z189, z191, 0x31);
        const __m256d z164 = _mm256_unpacklo_pd(z68, z163);
        const __m256d z168 = _mm256_permute2f128_pd(z164, z166, 0x20);
        const __m256d z169 = _mm256_permute2f128_pd(z164, z166, 0x31);
        const __m256d z165 = _mm256_unpackhi_pd(z68, z163);
        const __m256d z170 = _mm256_permute2f128_pd(z165, z167, 0x20);
        const __m256d z171 = _mm256_permute2f128_pd(z165, z167, 0x31);
        _mm256_storeu_pd(&zout[2*((size_t)k*OLs + 0)], z168);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 0)], z170);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 0)], z169);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 0)], z171);
        _mm256_storeu_pd(&zout[2*((size_t)k*OLs + 2)], z176);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 2)], z178);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 2)], z177);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 2)], z179);
        _mm256_storeu_pd(&zout[2*((size_t)k*OLs + 4)], z184);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 4)], z186);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 4)], z185);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 4)], z187);
        _mm256_storeu_pd(&zout[2*((size_t)k*OLs + 6)], z192);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 6)], z194);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 6)], z193);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 6)], z195);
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
        const __m128d z24 = _mm_loadu_pd(&x0[12]);
        const __m128d z25 = _mm_loadu_pd(&x1[12]);
        const __m128d z28 = _mm_loadu_pd(&x0[13]);
        const __m128d z29 = _mm_loadu_pd(&x1[13]);
        const __m128d z147 = _mm_setzero_pd();
        const __m128d z2 = _mm_unpackhi_pd(z0, z1);
        const __m128d z3 = _mm_unpacklo_pd(z0, z1);
        const __m128d z7 = _mm_unpacklo_pd(z4, z5);
        const __m128d z6 = _mm_unpackhi_pd(z4, z5);
        const __m128d z11 = _mm_unpacklo_pd(z8, z9);
        const __m128d z10 = _mm_unpackhi_pd(z8, z9);
        const __m128d z15 = _mm_unpacklo_pd(z12, z13);
        const __m128d z14 = _mm_unpackhi_pd(z12, z13);
        const __m128d z18 = _mm_unpackhi_pd(z16, z17);
        const __m128d z19 = _mm_unpacklo_pd(z16, z17);
        const __m128d z37 = _mm_add_pd(z15, z18);
        const __m128d z44 = _mm_sub_pd(z15, z18);
        const __m128d z38 = _mm_add_pd(z14, z19);
        const __m128d z45 = _mm_sub_pd(z14, z19);
        const __m128d z22 = _mm_unpackhi_pd(z20, z21);
        const __m128d z23 = _mm_unpacklo_pd(z20, z21);
        const __m128d z35 = _mm_add_pd(z11, z22);
        const __m128d z42 = _mm_sub_pd(z11, z22);
        const __m128d z36 = _mm_add_pd(z10, z23);
        const __m128d z43 = _mm_sub_pd(z10, z23);
        const __m128d z26 = _mm_unpackhi_pd(z24, z25);
        const __m128d z27 = _mm_unpacklo_pd(z24, z25);
        const __m128d z33 = _mm_add_pd(z7, z26);
        const __m128d z40 = _mm_sub_pd(z7, z26);
        const __m128d z34 = _mm_add_pd(z6, z27);
        const __m128d z41 = _mm_sub_pd(z6, z27);
        const __m128d z30 = _mm_unpackhi_pd(z28, z29);
        const __m128d z32 = _mm_add_pd(z2, z30);
        const __m128d z39 = _mm_sub_pd(z2, z30);
        const __m128d z46 = _mm_add_pd(z3, z32);
        const __m128d z53 = _mm_fmadd_pd(_mm_set1_pd(0.91354545764260087), z32, z3);
        const __m128d z54 = _mm_mul_pd(_ZW7_c, z39);
        const __m128d z67 = _mm_fmadd_pd(_mm_set1_pd(0.66913060635885824), z32, z3);
        const __m128d z68 = _mm_mul_pd(_ZW8_c, z39);
        const __m128d z81 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494745), z32, z3);
        const __m128d z94 = _mm_fmadd_pd(_mm_set1_pd(-0.10452846326765333), z32, z3);
        const __m128d z95 = _mm_mul_pd(_ZW9_c, z39);
        const __m128d z108 = _mm_fmadd_pd(_mm_set1_pd(-0.49999999999999978), z32, z3);
        const __m128d z120 = _mm_fmadd_pd(_mm_set1_pd(-0.80901699437494734), z32, z3);
        const __m128d z133 = _mm_fmadd_pd(_mm_set1_pd(-0.97814760073380569), z32, z3);
        const __m128d z134 = _mm_mul_pd(_ZW10_c, z39);
        const __m128d z82 = _mm_mul_pd(_ZW11_c, z39);
        const __m128d z121 = _mm_mul_pd(_ZW12_c, z39);
        const __m128d z47 = _mm_add_pd(z46, z33);
        const __m128d z55 = _mm_fmadd_pd(_mm_set1_pd(0.66913060635885824), z33, z53);
        const __m128d z56 = _mm_fmadd_pd(_mm_set1_pd(-0.74314482547739413), z40, z54);
        const __m128d z69 = _mm_fmadd_pd(_mm_set1_pd(-0.10452846326765333), z33, z67);
        const __m128d z70 = _mm_fmadd_pd(_mm_set1_pd(-0.9945218953682734), z40, z68);
        const __m128d z83 = _mm_fmadd_pd(_mm_set1_pd(-0.80901699437494734), z33, z81);
        const __m128d z96 = _mm_fmadd_pd(_mm_set1_pd(-0.97814760073380569), z33, z94);
        const __m128d z97 = _mm_fmadd_pd(_mm_set1_pd(0.20791169081775907), z40, z95);
        const __m128d z110 = _mm_fmadd_pd(_mm_set1_pd(-0.50000000000000044), z33, z108);
        const __m128d z122 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494723), z33, z120);
        const __m128d z135 = _mm_fmadd_pd(_mm_set1_pd(0.91354545764260098), z33, z133);
        const __m128d z136 = _mm_fmadd_pd(_mm_set1_pd(0.40673664307580015), z40, z134);
        const __m128d z109 = _mm_mul_pd(_ZW13_c, z39);
        const __m128d z48 = _mm_add_pd(z47, z34);
        const __m128d z57 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494745), z34, z55);
        const __m128d z58 = _mm_fmadd_pd(_mm_set1_pd(-0.95105651629515353), z41, z56);
        const __m128d z71 = _mm_fmadd_pd(_mm_set1_pd(-0.80901699437494734), z34, z69);
        const __m128d z72 = _mm_fmadd_pd(_mm_set1_pd(-0.58778525229247325), z41, z70);
        const __m128d z84 = _mm_fmadd_pd(_mm_set1_pd(-0.58778525229247325), z40, z82);
        const __m128d z85 = _mm_fmadd_pd(_mm_set1_pd(-0.80901699437494756), z34, z83);
        const __m128d z98 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494723), z34, z96);
        const __m128d z99 = _mm_fmadd_pd(_mm_set1_pd(0.95105651629515364), z41, z97);
        const __m128d z112 = _mm_add_pd(z110, z34);
        const __m128d z123 = _mm_fmadd_pd(_mm_set1_pd(0.95105651629515364), z40, z121);
        const __m128d z124 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494745), z34, z122);
        const __m128d z137 = _mm_fmadd_pd(_mm_set1_pd(-0.80901699437494734), z34, z135);
        const __m128d z138 = _mm_fmadd_pd(_mm_set1_pd(-0.58778525229247325), z41, z136);
        const __m128d z49 = _mm_add_pd(z48, z35);
        const __m128d z59 = _mm_fmadd_pd(_mm_set1_pd(-0.10452846326765333), z35, z57);
        const __m128d z60 = _mm_fmadd_pd(_mm_set1_pd(-0.9945218953682734), z42, z58);
        const __m128d z73 = _mm_fmadd_pd(_mm_set1_pd(-0.97814760073380569), z35, z71);
        const __m128d z74 = _mm_fmadd_pd(_mm_set1_pd(0.20791169081775907), z42, z72);
        const __m128d z86 = _mm_fmadd_pd(_mm_set1_pd(0.58778525229247303), z41, z84);
        const __m128d z87 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494723), z35, z85);
        const __m128d z100 = _mm_fmadd_pd(_mm_set1_pd(0.91354545764260087), z35, z98);
        const __m128d z101 = _mm_fmadd_pd(_mm_set1_pd(-0.40673664307580015), z42, z99);
        const __m128d z111 = _mm_fmadd_pd(_mm_set1_pd(0.86602540378443837), z40, z109);
        const __m128d z113 = _mm_fmadd_pd(_mm_set1_pd(-0.49999999999999978), z35, z112);
        const __m128d z125 = _mm_fmadd_pd(_mm_set1_pd(-0.95105651629515353), z41, z123);
        const __m128d z126 = _mm_fmadd_pd(_mm_set1_pd(-0.80901699437494756), z35, z124);
        const __m128d z139 = _mm_fmadd_pd(_mm_set1_pd(0.66913060635885846), z35, z137);
        const __m128d z140 = _mm_fmadd_pd(_mm_set1_pd(0.74314482547739402), z42, z138);
        const __m128d z50 = _mm_add_pd(z49, z36);
        const __m128d z61 = _mm_fmadd_pd(_mm_set1_pd(-0.49999999999999978), z36, z59);
        const __m128d z62 = _mm_fmadd_pd(_mm_set1_pd(-0.86602540378443871), z43, z60);
        const __m128d z75 = _mm_fmadd_pd(_mm_set1_pd(-0.50000000000000044), z36, z73);
        const __m128d z76 = _mm_fmadd_pd(_mm_set1_pd(0.86602540378443837), z43, z74);
        const __m128d z88 = _mm_fmadd_pd(_mm_set1_pd(0.95105651629515364), z42, z86);
        const __m128d z89 = _mm_add_pd(z87, z36);
        const __m128d z102 = _mm_fmadd_pd(_mm_set1_pd(-0.49999999999999978), z36, z100);
        const __m128d z103 = _mm_fmadd_pd(_mm_set1_pd(-0.86602540378443871), z43, z101);
        const __m128d z114 = _mm_fmadd_pd(_mm_set1_pd(-0.86602540378443871), z42, z111);
        const __m128d z115 = _mm_fmadd_pd(_mm_set1_pd(-0.50000000000000044), z36, z113);
        const __m128d z127 = _mm_fmadd_pd(_mm_set1_pd(0.58778525229247303), z42, z125);
        const __m128d z128 = _mm_add_pd(z126, z36);
        const __m128d z141 = _mm_fmadd_pd(_mm_set1_pd(-0.49999999999999978), z36, z139);
        const __m128d z142 = _mm_fmadd_pd(_mm_set1_pd(-0.86602540378443871), z43, z140);
        const __m128d z51 = _mm_add_pd(z50, z37);
        const __m128d z63 = _mm_fmadd_pd(_mm_set1_pd(-0.80901699437494734), z37, z61);
        const __m128d z64 = _mm_fmadd_pd(_mm_set1_pd(-0.58778525229247325), z44, z62);
        const __m128d z77 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494723), z37, z75);
        const __m128d z78 = _mm_fmadd_pd(_mm_set1_pd(0.95105651629515364), z44, z76);
        const __m128d z90 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494745), z37, z89);
        const __m128d z91 = _mm_fmadd_pd(_mm_set1_pd(-0.95105651629515353), z44, z88);
        const __m128d z104 = _mm_fmadd_pd(_mm_set1_pd(-0.80901699437494756), z37, z102);
        const __m128d z105 = _mm_fmadd_pd(_mm_set1_pd(0.58778525229247303), z44, z103);
        const __m128d z116 = _mm_fmadd_pd(_mm_set1_pd(0.86602540378443837), z43, z114);
        const __m128d z117 = _mm_add_pd(z115, z37);
        const __m128d z129 = _mm_fmadd_pd(_mm_set1_pd(-0.80901699437494734), z37, z128);
        const __m128d z130 = _mm_fmadd_pd(_mm_set1_pd(-0.58778525229247325), z44, z127);
        const __m128d z143 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494723), z37, z141);
        const __m128d z144 = _mm_fmadd_pd(_mm_set1_pd(0.95105651629515364), z44, z142);
        const __m128d z52 = _mm_add_pd(z51, z38);
        const __m128d z65 = _mm_fmadd_pd(_mm_set1_pd(-0.97814760073380569), z38, z63);
        const __m128d z66 = _mm_fmadd_pd(_mm_set1_pd(-0.20791169081775931), z45, z64);
        const __m128d z150 = _mm_unpacklo_pd(z65, z66);
        const __m128d z151 = _mm_unpackhi_pd(z65, z66);
        const __m128d z79 = _mm_fmadd_pd(_mm_set1_pd(0.91354545764260098), z38, z77);
        const __m128d z80 = _mm_fmadd_pd(_mm_set1_pd(0.40673664307580015), z45, z78);
        const __m128d z152 = _mm_unpacklo_pd(z79, z80);
        const __m128d z153 = _mm_unpackhi_pd(z79, z80);
        const __m128d z92 = _mm_fmadd_pd(_mm_set1_pd(-0.80901699437494734), z38, z90);
        const __m128d z93 = _mm_fmadd_pd(_mm_set1_pd(-0.58778525229247325), z45, z91);
        const __m128d z154 = _mm_unpacklo_pd(z92, z93);
        const __m128d z155 = _mm_unpackhi_pd(z92, z93);
        const __m128d z106 = _mm_fmadd_pd(_mm_set1_pd(0.66913060635885846), z38, z104);
        const __m128d z107 = _mm_fmadd_pd(_mm_set1_pd(0.74314482547739402), z45, z105);
        const __m128d z156 = _mm_unpacklo_pd(z106, z107);
        const __m128d z157 = _mm_unpackhi_pd(z106, z107);
        const __m128d z118 = _mm_fmadd_pd(_mm_set1_pd(-0.49999999999999978), z38, z117);
        const __m128d z119 = _mm_fmadd_pd(_mm_set1_pd(-0.86602540378443871), z45, z116);
        const __m128d z158 = _mm_unpacklo_pd(z118, z119);
        const __m128d z159 = _mm_unpackhi_pd(z118, z119);
        const __m128d z131 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494723), z38, z129);
        const __m128d z132 = _mm_fmadd_pd(_mm_set1_pd(0.95105651629515364), z45, z130);
        const __m128d z160 = _mm_unpacklo_pd(z131, z132);
        const __m128d z161 = _mm_unpackhi_pd(z131, z132);
        const __m128d z145 = _mm_fmadd_pd(_mm_set1_pd(-0.10452846326765333), z38, z143);
        const __m128d z146 = _mm_fmadd_pd(_mm_set1_pd(-0.9945218953682734), z45, z144);
        const __m128d z162 = _mm_unpacklo_pd(z145, z146);
        const __m128d z163 = _mm_unpackhi_pd(z145, z146);
        const __m128d z148 = _mm_unpacklo_pd(z52, z147);
        const __m128d z149 = _mm_unpackhi_pd(z52, z147);
        _mm_storeu_pd(&y0[0], z148);
        _mm_storeu_pd(&y1[0], z149);
        _mm_storeu_pd(&y0[2], z150);
        _mm_storeu_pd(&y1[2], z151);
        _mm_storeu_pd(&y0[4], z152);
        _mm_storeu_pd(&y1[4], z153);
        _mm_storeu_pd(&y0[6], z154);
        _mm_storeu_pd(&y1[6], z155);
        _mm_storeu_pd(&y0[8], z156);
        _mm_storeu_pd(&y1[8], z157);
        _mm_storeu_pd(&y0[10], z158);
        _mm_storeu_pd(&y1[10], z159);
        _mm_storeu_pd(&y0[12], z160);
        _mm_storeu_pd(&y1[12], z161);
        _mm_storeu_pd(&y0[14], z162);
        _mm_storeu_pd(&y1[14], z163);
        }
        k += 2;
    }
}
