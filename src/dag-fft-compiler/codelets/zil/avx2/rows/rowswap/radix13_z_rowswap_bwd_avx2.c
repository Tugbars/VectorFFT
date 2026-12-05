/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix13_z_rowswap_bwd_avx2 - a 13-point backward DFT of each row of a batch.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   Each of `count` rows is one whole transform of 13 adjacent points: row k starts at zin +
 *   2*k*Gs. Its output goes to the row that starts at zout + 2*k*OGs. Natural order in and out.
 *   No twiddle table: tw_re and tw_im are not used, and neither are Ls and OLs. zout may be zin.
 *   The backward DFT is not normalized.
 *   A lane is a row: the main loop takes 2 rows for each iteration. The vectors of a row are
 *   loaded whole, and the 2 loads of one position are transposed in the registers into 2 legs,
 *   with one exchange of 128-bit halves for each vector. The transform of 13 points then runs
 *   across the registers, all lanes alike. The outputs are transposed back, and stored as whole
 *   vectors of a row.
 *   The last point of a row, which fills no whole vector, is loaded and stored in halves, one row
 *   to a lane.
 *   The rows that the main loop leaves run one at a time.
 *
 * Figures, one iteration of the main loop: 2 rows
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             103: 30 add/sub, 6 mul, 66 fused multiply-add, 1 sign flip
 *   shuffles               55
 *   loads / stores         13 / 13
 *   values alive at once   24 at most, in the order written
 *   stack, GCC 16.2 -O3    56 stores, 78 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 13 --cil-rowswap --cil-bwd --isa avx2 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m256d _M_RE = { -0.0, 0.0, -0.0, 0.0 };  /* negate re lanes: x*(+i) */
static const __m256d _ZW0_c = { 0.46472317204376851, 0.46472317204376851, 0.46472317204376851, 0.46472317204376851 };
static const __m256d _ZW0_s = { -0, 0, -0, 0 };
static const __m256d _ZW1_c = { 0.82298386589365635, 0.82298386589365635, 0.82298386589365635, 0.82298386589365635 };
static const __m256d _ZW1_s = { -0, 0, -0, 0 };
static const __m256d _ZW10_c = { 1, 1, 1, 1 };
static const __m256d _ZW10_s = { -0.99270887409805397, 0.99270887409805397, -0.99270887409805397, 0.99270887409805397 };
static const __m256d _ZW11_c = { 1, 1, 1, 1 };
static const __m256d _ZW11_s = { -0.4647231720437684, 0.4647231720437684, -0.4647231720437684, 0.4647231720437684 };
static const __m256d _ZW12_c = { 1, 1, 1, 1 };
static const __m256d _ZW12_s = { -0.93501624268541472, 0.93501624268541472, -0.93501624268541472, 0.93501624268541472 };
static const __m256d _ZW13_c = { 1, 1, 1, 1 };
static const __m256d _ZW13_s = { -0.66312265824079519, 0.66312265824079519, -0.66312265824079519, 0.66312265824079519 };
static const __m256d _ZW14_c = { 1, 1, 1, 1 };
static const __m256d _ZW14_s = { -0.23931566428755743, 0.23931566428755743, -0.23931566428755743, 0.23931566428755743 };
static const __m256d _ZW15_c = { 1, 1, 1, 1 };
static const __m256d _ZW15_s = { -0.82298386589365702, 0.82298386589365702, -0.82298386589365702, 0.82298386589365702 };
static const __m256d _ZW2_c = { 0.99270887409805397, 0.99270887409805397, 0.99270887409805397, 0.99270887409805397 };
static const __m256d _ZW2_s = { -0, 0, -0, 0 };
static const __m256d _ZW3_c = { 0.93501624268541483, 0.93501624268541483, 0.93501624268541483, 0.93501624268541483 };
static const __m256d _ZW3_s = { -0, 0, -0, 0 };
static const __m256d _ZW4_c = { 0.66312265824079519, 0.66312265824079519, 0.66312265824079519, 0.66312265824079519 };
static const __m256d _ZW4_s = { -0, 0, -0, 0 };
static const __m256d _ZW5_c = { 0.23931566428755768, 0.23931566428755768, 0.23931566428755768, 0.23931566428755768 };
static const __m256d _ZW5_s = { -0, 0, -0, 0 };
static const __m256d _ZW6_c = { 1, 1, 1, 1 };
static const __m256d _ZW6_s = { -0.82298386589365635, 0.82298386589365635, -0.82298386589365635, 0.82298386589365635 };
static const __m256d _ZW7_c = { 1, 1, 1, 1 };
static const __m256d _ZW7_s = { -0.93501624268541483, 0.93501624268541483, -0.93501624268541483, 0.93501624268541483 };
static const __m256d _ZW8_c = { 1, 1, 1, 1 };
static const __m256d _ZW8_s = { -0.23931566428755768, 0.23931566428755768, -0.23931566428755768, 0.23931566428755768 };
static const __m256d _ZW9_c = { 1, 1, 1, 1 };
static const __m256d _ZW9_s = { -0.66312265824079497, 0.66312265824079497, -0.66312265824079497, 0.66312265824079497 };

__attribute__((target("avx2,fma")))
void radix13_z_rowswap_bwd_avx2(
    const double *            zin,
    const double *            zin_unused,
    double       *            zout,
    double       *            zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_re; (void)tw_im; (void)Ls; (void)OLs;
    size_t k = 0;
    for (; k + 2 <= count; k += 2) {
        { /* 2 rows: whole-vector loads, 2x2 turns */
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)k*Gs + 0)]);
        const __m256d z2 = _mm256_loadu_pd(&zin[2*(((size_t)k + 1)*Gs + 0)]);
        const __m256d z5 = _mm256_loadu_pd(&zin[2*((size_t)k*Gs + 2)]);
        const __m256d z6 = _mm256_loadu_pd(&zin[2*(((size_t)k + 1)*Gs + 2)]);
        const __m256d z9 = _mm256_loadu_pd(&zin[2*((size_t)k*Gs + 4)]);
        const __m256d z10 = _mm256_loadu_pd(&zin[2*(((size_t)k + 1)*Gs + 4)]);
        const __m256d z13 = _mm256_loadu_pd(&zin[2*((size_t)k*Gs + 6)]);
        const __m256d z14 = _mm256_loadu_pd(&zin[2*(((size_t)k + 1)*Gs + 6)]);
        const __m256d z17 = _mm256_loadu_pd(&zin[2*((size_t)k*Gs + 8)]);
        const __m256d z18 = _mm256_loadu_pd(&zin[2*(((size_t)k + 1)*Gs + 8)]);
        const __m256d z21 = _mm256_loadu_pd(&zin[2*((size_t)k*Gs + 10)]);
        const __m256d z22 = _mm256_loadu_pd(&zin[2*(((size_t)k + 1)*Gs + 10)]);
        const __m256d z25 = _mm256_loadu2_m128d(&zin[2*((size_t)12*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)12*Ls + (size_t)k*Gs)]);
        const __m256d z4 = _mm256_permute2f128_pd(z1, z2, 0x31);
        const __m256d z3 = _mm256_permute2f128_pd(z1, z2, 0x20);
        const __m256d z7 = _mm256_permute2f128_pd(z5, z6, 0x20);
        const __m256d z8 = _mm256_permute2f128_pd(z5, z6, 0x31);
        const __m256d z11 = _mm256_permute2f128_pd(z9, z10, 0x20);
        const __m256d z12 = _mm256_permute2f128_pd(z9, z10, 0x31);
        const __m256d z15 = _mm256_permute2f128_pd(z13, z14, 0x20);
        const __m256d z16 = _mm256_permute2f128_pd(z13, z14, 0x31);
        const __m256d z42 = _mm256_sub_pd(z15, z16);
        const __m256d z31 = _mm256_add_pd(z15, z16);
        const __m256d z20 = _mm256_permute2f128_pd(z17, z18, 0x31);
        const __m256d z19 = _mm256_permute2f128_pd(z17, z18, 0x20);
        const __m256d z38 = _mm256_sub_pd(z11, z20);
        const __m256d z29 = _mm256_add_pd(z11, z20);
        const __m256d z40 = _mm256_sub_pd(z12, z19);
        const __m256d z30 = _mm256_add_pd(z12, z19);
        const __m256d z24 = _mm256_permute2f128_pd(z21, z22, 0x31);
        const __m256d z23 = _mm256_permute2f128_pd(z21, z22, 0x20);
        const __m256d z34 = _mm256_sub_pd(z7, z24);
        const __m256d z27 = _mm256_add_pd(z7, z24);
        const __m256d z36 = _mm256_sub_pd(z8, z23);
        const __m256d z28 = _mm256_add_pd(z8, z23);
        const __m256d z32 = _mm256_sub_pd(z4, z25);
        const __m256d z26 = _mm256_add_pd(z4, z25);
        const __m256d z33 = _mm256_xor_pd(_mm256_permute_pd(z32, 0x5), _M_RE);
        const __m256d z51 = _mm256_mul_pd(_ZW0_c, z33);
        const __m256d z65 = _mm256_mul_pd(_ZW1_c, z33);
        const __m256d z79 = _mm256_mul_pd(_ZW2_c, z33);
        const __m256d z93 = _mm256_mul_pd(_ZW3_c, z33);
        const __m256d z107 = _mm256_mul_pd(_ZW4_c, z33);
        const __m256d z121 = _mm256_mul_pd(_ZW5_c, z33);
        const __m256d z50 = _mm256_fmadd_pd(_mm256_set1_pd(0.88545602565320991), z26, z3);
        const __m256d z64 = _mm256_fmadd_pd(_mm256_set1_pd(0.56806474673115592), z26, z3);
        const __m256d z78 = _mm256_fmadd_pd(_mm256_set1_pd(0.12053668025532301), z26, z3);
        const __m256d z92 = _mm256_fnmadd_pd(_mm256_set1_pd(0.35460488704253545), z26, z3);
        const __m256d z106 = _mm256_fnmadd_pd(_mm256_set1_pd(0.74851074817110119), z26, z3);
        const __m256d z120 = _mm256_fnmadd_pd(_mm256_set1_pd(0.97094181742605201), z26, z3);
        const __m256d z44 = _mm256_add_pd(z3, z26);
        const __m256d z53 = _mm256_fmadd_pd(_ZW6_s, _mm256_permute_pd(z34, 0x5), z51);
        const __m256d z67 = _mm256_fmadd_pd(_ZW7_s, _mm256_permute_pd(z34, 0x5), z65);
        const __m256d z81 = _mm256_fmadd_pd(_ZW8_s, _mm256_permute_pd(z34, 0x5), z79);
        const __m256d z95 = _mm256_fnmadd_pd(_ZW9_s, _mm256_permute_pd(z34, 0x5), z93);
        const __m256d z109 = _mm256_fnmadd_pd(_ZW10_s, _mm256_permute_pd(z34, 0x5), z107);
        const __m256d z123 = _mm256_fnmadd_pd(_ZW11_s, _mm256_permute_pd(z34, 0x5), z121);
        const __m256d z52 = _mm256_fmadd_pd(_mm256_set1_pd(0.56806474673115592), z27, z50);
        const __m256d z66 = _mm256_fnmadd_pd(_mm256_set1_pd(0.35460488704253545), z27, z64);
        const __m256d z80 = _mm256_fnmadd_pd(_mm256_set1_pd(0.97094181742605201), z27, z78);
        const __m256d z94 = _mm256_fnmadd_pd(_mm256_set1_pd(0.7485107481711013), z27, z92);
        const __m256d z108 = _mm256_fmadd_pd(_mm256_set1_pd(0.1205366802553232), z27, z106);
        const __m256d z122 = _mm256_fmadd_pd(_mm256_set1_pd(0.88545602565321002), z27, z120);
        const __m256d z45 = _mm256_add_pd(z44, z27);
        const __m256d z54 = _mm256_fmadd_pd(_mm256_set1_pd(0.12053668025532301), z28, z52);
        const __m256d z55 = _mm256_fmadd_pd(_ZW10_s, _mm256_permute_pd(z36, 0x5), z53);
        const __m256d z68 = _mm256_fnmadd_pd(_mm256_set1_pd(0.97094181742605201), z28, z66);
        const __m256d z69 = _mm256_fmadd_pd(_ZW8_s, _mm256_permute_pd(z36, 0x5), z67);
        const __m256d z82 = _mm256_fnmadd_pd(_mm256_set1_pd(0.3546048870425359), z28, z80);
        const __m256d z83 = _mm256_fnmadd_pd(_ZW12_s, _mm256_permute_pd(z36, 0x5), z81);
        const __m256d z96 = _mm256_fmadd_pd(_mm256_set1_pd(0.88545602565321002), z28, z94);
        const __m256d z97 = _mm256_fnmadd_pd(_ZW11_s, _mm256_permute_pd(z36, 0x5), z95);
        const __m256d z110 = _mm256_fmadd_pd(_mm256_set1_pd(0.56806474673115592), z28, z108);
        const __m256d z111 = _mm256_fmadd_pd(_ZW6_s, _mm256_permute_pd(z36, 0x5), z109);
        const __m256d z124 = _mm256_fnmadd_pd(_mm256_set1_pd(0.74851074817110119), z28, z122);
        const __m256d z125 = _mm256_fmadd_pd(_ZW13_s, _mm256_permute_pd(z36, 0x5), z123);
        const __m256d z46 = _mm256_add_pd(z45, z28);
        const __m256d z56 = _mm256_fnmadd_pd(_mm256_set1_pd(0.35460488704253545), z29, z54);
        const __m256d z57 = _mm256_fmadd_pd(_ZW7_s, _mm256_permute_pd(z38, 0x5), z55);
        const __m256d z70 = _mm256_fnmadd_pd(_mm256_set1_pd(0.7485107481711013), z29, z68);
        const __m256d z71 = _mm256_fnmadd_pd(_ZW9_s, _mm256_permute_pd(z38, 0x5), z69);
        const __m256d z84 = _mm256_fmadd_pd(_mm256_set1_pd(0.88545602565321002), z29, z82);
        const __m256d z85 = _mm256_fnmadd_pd(_ZW11_s, _mm256_permute_pd(z38, 0x5), z83);
        const __m256d z98 = _mm256_fmadd_pd(_mm256_set1_pd(0.12053668025532301), z29, z96);
        const __m256d z99 = _mm256_fmadd_pd(_ZW10_s, _mm256_permute_pd(z38, 0x5), z97);
        const __m256d z112 = _mm256_fnmadd_pd(_mm256_set1_pd(0.97094181742605212), z29, z110);
        const __m256d z113 = _mm256_fnmadd_pd(_ZW14_s, _mm256_permute_pd(z38, 0x5), z111);
        const __m256d z126 = _mm256_fmadd_pd(_mm256_set1_pd(0.56806474673115481), z29, z124);
        const __m256d z127 = _mm256_fnmadd_pd(_ZW15_s, _mm256_permute_pd(z38, 0x5), z125);
        const __m256d z47 = _mm256_add_pd(z46, z29);
        const __m256d z58 = _mm256_fnmadd_pd(_mm256_set1_pd(0.74851074817110119), z30, z56);
        const __m256d z59 = _mm256_fmadd_pd(_ZW13_s, _mm256_permute_pd(z40, 0x5), z57);
        const __m256d z72 = _mm256_fmadd_pd(_mm256_set1_pd(0.1205366802553232), z30, z70);
        const __m256d z73 = _mm256_fnmadd_pd(_ZW10_s, _mm256_permute_pd(z40, 0x5), z71);
        const __m256d z86 = _mm256_fmadd_pd(_mm256_set1_pd(0.56806474673115592), z30, z84);
        const __m256d z87 = _mm256_fmadd_pd(_ZW6_s, _mm256_permute_pd(z40, 0x5), z85);
        const __m256d z100 = _mm256_fnmadd_pd(_mm256_set1_pd(0.97094181742605212), z30, z98);
        const __m256d z101 = _mm256_fnmadd_pd(_ZW14_s, _mm256_permute_pd(z40, 0x5), z99);
        const __m256d z114 = _mm256_fmadd_pd(_mm256_set1_pd(0.88545602565321002), z30, z112);
        const __m256d z115 = _mm256_fnmadd_pd(_ZW11_s, _mm256_permute_pd(z40, 0x5), z113);
        const __m256d z128 = _mm256_fnmadd_pd(_mm256_set1_pd(0.35460488704253545), z30, z126);
        const __m256d z129 = _mm256_fmadd_pd(_ZW7_s, _mm256_permute_pd(z40, 0x5), z127);
        const __m256d z48 = _mm256_add_pd(z47, z30);
        const __m256d z60 = _mm256_fnmadd_pd(_mm256_set1_pd(0.97094181742605201), z31, z58);
        const __m256d z61 = _mm256_fmadd_pd(_ZW8_s, _mm256_permute_pd(z42, 0x5), z59);
        const __m256d z62 = _mm256_sub_pd(z60, z61);
        const __m256d z74 = _mm256_fmadd_pd(_mm256_set1_pd(0.88545602565321002), z31, z72);
        const __m256d z75 = _mm256_fnmadd_pd(_ZW11_s, _mm256_permute_pd(z42, 0x5), z73);
        const __m256d z88 = _mm256_fnmadd_pd(_mm256_set1_pd(0.74851074817110119), z31, z86);
        const __m256d z89 = _mm256_fmadd_pd(_ZW13_s, _mm256_permute_pd(z42, 0x5), z87);
        const __m256d z102 = _mm256_fmadd_pd(_mm256_set1_pd(0.56806474673115481), z31, z100);
        const __m256d z103 = _mm256_fnmadd_pd(_ZW15_s, _mm256_permute_pd(z42, 0x5), z101);
        const __m256d z116 = _mm256_fnmadd_pd(_mm256_set1_pd(0.35460488704253545), z31, z114);
        const __m256d z117 = _mm256_fmadd_pd(_ZW7_s, _mm256_permute_pd(z42, 0x5), z115);
        const __m256d z130 = _mm256_fmadd_pd(_mm256_set1_pd(0.1205366802553232), z31, z128);
        const __m256d z131 = _mm256_fnmadd_pd(_ZW10_s, _mm256_permute_pd(z42, 0x5), z129);
        const __m256d z49 = _mm256_add_pd(z48, z31);
        const __m256d z63 = _mm256_add_pd(z60, z61);
        const __m256d z134 = _mm256_permute2f128_pd(z49, z63, 0x20);
        const __m256d z135 = _mm256_permute2f128_pd(z49, z63, 0x31);
        const __m256d z76 = _mm256_sub_pd(z74, z75);
        const __m256d z77 = _mm256_add_pd(z74, z75);
        const __m256d z90 = _mm256_sub_pd(z88, z89);
        const __m256d z144 = _mm256_permute2f128_pd(z90, z76, 0x20);
        const __m256d z145 = _mm256_permute2f128_pd(z90, z76, 0x31);
        const __m256d z91 = _mm256_add_pd(z88, z89);
        const __m256d z136 = _mm256_permute2f128_pd(z77, z91, 0x20);
        const __m256d z137 = _mm256_permute2f128_pd(z77, z91, 0x31);
        const __m256d z104 = _mm256_sub_pd(z102, z103);
        const __m256d z105 = _mm256_add_pd(z102, z103);
        const __m256d z118 = _mm256_sub_pd(z116, z117);
        const __m256d z142 = _mm256_permute2f128_pd(z118, z104, 0x20);
        const __m256d z143 = _mm256_permute2f128_pd(z118, z104, 0x31);
        const __m256d z119 = _mm256_add_pd(z116, z117);
        const __m256d z138 = _mm256_permute2f128_pd(z105, z119, 0x20);
        const __m256d z139 = _mm256_permute2f128_pd(z105, z119, 0x31);
        const __m256d z132 = _mm256_sub_pd(z130, z131);
        const __m256d z133 = _mm256_add_pd(z130, z131);
        const __m256d z140 = _mm256_permute2f128_pd(z133, z132, 0x20);
        const __m256d z141 = _mm256_permute2f128_pd(z133, z132, 0x31);
        _mm256_storeu_pd(&zout[2*((size_t)k*OGs + 0)], z134);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 1)*OGs + 0)], z135);
        _mm256_storeu_pd(&zout[2*((size_t)k*OGs + 2)], z136);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 1)*OGs + 2)], z137);
        _mm256_storeu_pd(&zout[2*((size_t)k*OGs + 4)], z138);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 1)*OGs + 4)], z139);
        _mm256_storeu_pd(&zout[2*((size_t)k*OGs + 6)], z140);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 1)*OGs + 6)], z141);
        _mm256_storeu_pd(&zout[2*((size_t)k*OGs + 8)], z142);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 1)*OGs + 8)], z143);
        _mm256_storeu_pd(&zout[2*((size_t)k*OGs + 10)], z144);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 1)*OGs + 10)], z145);
        _mm256_storeu2_m128d(&zout[2*((size_t)12*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)12*OLs + (size_t)k*OGs)], z62);
        }
    }
    for (; k < count; ++k) {  /* the leftover rows, one at a time */
        { /* one leftover row: lane 0 */
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)k*Gs + 0)]);
        const __m256d z4 = _mm256_loadu_pd(&zin[2*((size_t)k*Gs + 2)]);
        const __m256d z7 = _mm256_loadu_pd(&zin[2*((size_t)k*Gs + 4)]);
        const __m256d z10 = _mm256_loadu_pd(&zin[2*((size_t)k*Gs + 6)]);
        const __m256d z13 = _mm256_loadu_pd(&zin[2*((size_t)k*Gs + 8)]);
        const __m256d z16 = _mm256_loadu_pd(&zin[2*((size_t)k*Gs + 10)]);
        const __m256d z19 = _mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)k*Gs + 12)]));
        const __m256d z3 = _mm256_permute2f128_pd(z1, z1, 0x31);
        const __m256d z2 = _mm256_permute2f128_pd(z1, z1, 0x20);
        const __m256d z5 = _mm256_permute2f128_pd(z4, z4, 0x20);
        const __m256d z6 = _mm256_permute2f128_pd(z4, z4, 0x31);
        const __m256d z8 = _mm256_permute2f128_pd(z7, z7, 0x20);
        const __m256d z9 = _mm256_permute2f128_pd(z7, z7, 0x31);
        const __m256d z11 = _mm256_permute2f128_pd(z10, z10, 0x20);
        const __m256d z12 = _mm256_permute2f128_pd(z10, z10, 0x31);
        const __m256d z36 = _mm256_sub_pd(z11, z12);
        const __m256d z25 = _mm256_add_pd(z11, z12);
        const __m256d z15 = _mm256_permute2f128_pd(z13, z13, 0x31);
        const __m256d z14 = _mm256_permute2f128_pd(z13, z13, 0x20);
        const __m256d z32 = _mm256_sub_pd(z8, z15);
        const __m256d z23 = _mm256_add_pd(z8, z15);
        const __m256d z34 = _mm256_sub_pd(z9, z14);
        const __m256d z24 = _mm256_add_pd(z9, z14);
        const __m256d z18 = _mm256_permute2f128_pd(z16, z16, 0x31);
        const __m256d z17 = _mm256_permute2f128_pd(z16, z16, 0x20);
        const __m256d z28 = _mm256_sub_pd(z5, z18);
        const __m256d z21 = _mm256_add_pd(z5, z18);
        const __m256d z30 = _mm256_sub_pd(z6, z17);
        const __m256d z22 = _mm256_add_pd(z6, z17);
        const __m256d z26 = _mm256_sub_pd(z3, z19);
        const __m256d z20 = _mm256_add_pd(z3, z19);
        const __m256d z27 = _mm256_xor_pd(_mm256_permute_pd(z26, 0x5), _M_RE);
        const __m256d z45 = _mm256_mul_pd(_ZW0_c, z27);
        const __m256d z59 = _mm256_mul_pd(_ZW1_c, z27);
        const __m256d z73 = _mm256_mul_pd(_ZW2_c, z27);
        const __m256d z87 = _mm256_mul_pd(_ZW3_c, z27);
        const __m256d z101 = _mm256_mul_pd(_ZW4_c, z27);
        const __m256d z115 = _mm256_mul_pd(_ZW5_c, z27);
        const __m256d z44 = _mm256_fmadd_pd(_mm256_set1_pd(0.88545602565320991), z20, z2);
        const __m256d z58 = _mm256_fmadd_pd(_mm256_set1_pd(0.56806474673115592), z20, z2);
        const __m256d z72 = _mm256_fmadd_pd(_mm256_set1_pd(0.12053668025532301), z20, z2);
        const __m256d z86 = _mm256_fnmadd_pd(_mm256_set1_pd(0.35460488704253545), z20, z2);
        const __m256d z100 = _mm256_fnmadd_pd(_mm256_set1_pd(0.74851074817110119), z20, z2);
        const __m256d z114 = _mm256_fnmadd_pd(_mm256_set1_pd(0.97094181742605201), z20, z2);
        const __m256d z38 = _mm256_add_pd(z2, z20);
        const __m256d z47 = _mm256_fmadd_pd(_ZW6_s, _mm256_permute_pd(z28, 0x5), z45);
        const __m256d z61 = _mm256_fmadd_pd(_ZW7_s, _mm256_permute_pd(z28, 0x5), z59);
        const __m256d z75 = _mm256_fmadd_pd(_ZW8_s, _mm256_permute_pd(z28, 0x5), z73);
        const __m256d z89 = _mm256_fnmadd_pd(_ZW9_s, _mm256_permute_pd(z28, 0x5), z87);
        const __m256d z103 = _mm256_fnmadd_pd(_ZW10_s, _mm256_permute_pd(z28, 0x5), z101);
        const __m256d z117 = _mm256_fnmadd_pd(_ZW11_s, _mm256_permute_pd(z28, 0x5), z115);
        const __m256d z46 = _mm256_fmadd_pd(_mm256_set1_pd(0.56806474673115592), z21, z44);
        const __m256d z60 = _mm256_fnmadd_pd(_mm256_set1_pd(0.35460488704253545), z21, z58);
        const __m256d z74 = _mm256_fnmadd_pd(_mm256_set1_pd(0.97094181742605201), z21, z72);
        const __m256d z88 = _mm256_fnmadd_pd(_mm256_set1_pd(0.7485107481711013), z21, z86);
        const __m256d z102 = _mm256_fmadd_pd(_mm256_set1_pd(0.1205366802553232), z21, z100);
        const __m256d z116 = _mm256_fmadd_pd(_mm256_set1_pd(0.88545602565321002), z21, z114);
        const __m256d z39 = _mm256_add_pd(z38, z21);
        const __m256d z48 = _mm256_fmadd_pd(_mm256_set1_pd(0.12053668025532301), z22, z46);
        const __m256d z49 = _mm256_fmadd_pd(_ZW10_s, _mm256_permute_pd(z30, 0x5), z47);
        const __m256d z62 = _mm256_fnmadd_pd(_mm256_set1_pd(0.97094181742605201), z22, z60);
        const __m256d z63 = _mm256_fmadd_pd(_ZW8_s, _mm256_permute_pd(z30, 0x5), z61);
        const __m256d z76 = _mm256_fnmadd_pd(_mm256_set1_pd(0.3546048870425359), z22, z74);
        const __m256d z77 = _mm256_fnmadd_pd(_ZW12_s, _mm256_permute_pd(z30, 0x5), z75);
        const __m256d z90 = _mm256_fmadd_pd(_mm256_set1_pd(0.88545602565321002), z22, z88);
        const __m256d z91 = _mm256_fnmadd_pd(_ZW11_s, _mm256_permute_pd(z30, 0x5), z89);
        const __m256d z104 = _mm256_fmadd_pd(_mm256_set1_pd(0.56806474673115592), z22, z102);
        const __m256d z105 = _mm256_fmadd_pd(_ZW6_s, _mm256_permute_pd(z30, 0x5), z103);
        const __m256d z118 = _mm256_fnmadd_pd(_mm256_set1_pd(0.74851074817110119), z22, z116);
        const __m256d z119 = _mm256_fmadd_pd(_ZW13_s, _mm256_permute_pd(z30, 0x5), z117);
        const __m256d z40 = _mm256_add_pd(z39, z22);
        const __m256d z50 = _mm256_fnmadd_pd(_mm256_set1_pd(0.35460488704253545), z23, z48);
        const __m256d z51 = _mm256_fmadd_pd(_ZW7_s, _mm256_permute_pd(z32, 0x5), z49);
        const __m256d z64 = _mm256_fnmadd_pd(_mm256_set1_pd(0.7485107481711013), z23, z62);
        const __m256d z65 = _mm256_fnmadd_pd(_ZW9_s, _mm256_permute_pd(z32, 0x5), z63);
        const __m256d z78 = _mm256_fmadd_pd(_mm256_set1_pd(0.88545602565321002), z23, z76);
        const __m256d z79 = _mm256_fnmadd_pd(_ZW11_s, _mm256_permute_pd(z32, 0x5), z77);
        const __m256d z92 = _mm256_fmadd_pd(_mm256_set1_pd(0.12053668025532301), z23, z90);
        const __m256d z93 = _mm256_fmadd_pd(_ZW10_s, _mm256_permute_pd(z32, 0x5), z91);
        const __m256d z106 = _mm256_fnmadd_pd(_mm256_set1_pd(0.97094181742605212), z23, z104);
        const __m256d z107 = _mm256_fnmadd_pd(_ZW14_s, _mm256_permute_pd(z32, 0x5), z105);
        const __m256d z120 = _mm256_fmadd_pd(_mm256_set1_pd(0.56806474673115481), z23, z118);
        const __m256d z121 = _mm256_fnmadd_pd(_ZW15_s, _mm256_permute_pd(z32, 0x5), z119);
        const __m256d z41 = _mm256_add_pd(z40, z23);
        const __m256d z52 = _mm256_fnmadd_pd(_mm256_set1_pd(0.74851074817110119), z24, z50);
        const __m256d z53 = _mm256_fmadd_pd(_ZW13_s, _mm256_permute_pd(z34, 0x5), z51);
        const __m256d z66 = _mm256_fmadd_pd(_mm256_set1_pd(0.1205366802553232), z24, z64);
        const __m256d z67 = _mm256_fnmadd_pd(_ZW10_s, _mm256_permute_pd(z34, 0x5), z65);
        const __m256d z80 = _mm256_fmadd_pd(_mm256_set1_pd(0.56806474673115592), z24, z78);
        const __m256d z81 = _mm256_fmadd_pd(_ZW6_s, _mm256_permute_pd(z34, 0x5), z79);
        const __m256d z94 = _mm256_fnmadd_pd(_mm256_set1_pd(0.97094181742605212), z24, z92);
        const __m256d z95 = _mm256_fnmadd_pd(_ZW14_s, _mm256_permute_pd(z34, 0x5), z93);
        const __m256d z108 = _mm256_fmadd_pd(_mm256_set1_pd(0.88545602565321002), z24, z106);
        const __m256d z109 = _mm256_fnmadd_pd(_ZW11_s, _mm256_permute_pd(z34, 0x5), z107);
        const __m256d z122 = _mm256_fnmadd_pd(_mm256_set1_pd(0.35460488704253545), z24, z120);
        const __m256d z123 = _mm256_fmadd_pd(_ZW7_s, _mm256_permute_pd(z34, 0x5), z121);
        const __m256d z42 = _mm256_add_pd(z41, z24);
        const __m256d z54 = _mm256_fnmadd_pd(_mm256_set1_pd(0.97094181742605201), z25, z52);
        const __m256d z55 = _mm256_fmadd_pd(_ZW8_s, _mm256_permute_pd(z36, 0x5), z53);
        const __m256d z56 = _mm256_sub_pd(z54, z55);
        const __m256d z68 = _mm256_fmadd_pd(_mm256_set1_pd(0.88545602565321002), z25, z66);
        const __m256d z69 = _mm256_fnmadd_pd(_ZW11_s, _mm256_permute_pd(z36, 0x5), z67);
        const __m256d z82 = _mm256_fnmadd_pd(_mm256_set1_pd(0.74851074817110119), z25, z80);
        const __m256d z83 = _mm256_fmadd_pd(_ZW13_s, _mm256_permute_pd(z36, 0x5), z81);
        const __m256d z96 = _mm256_fmadd_pd(_mm256_set1_pd(0.56806474673115481), z25, z94);
        const __m256d z97 = _mm256_fnmadd_pd(_ZW15_s, _mm256_permute_pd(z36, 0x5), z95);
        const __m256d z110 = _mm256_fnmadd_pd(_mm256_set1_pd(0.35460488704253545), z25, z108);
        const __m256d z111 = _mm256_fmadd_pd(_ZW7_s, _mm256_permute_pd(z36, 0x5), z109);
        const __m256d z124 = _mm256_fmadd_pd(_mm256_set1_pd(0.1205366802553232), z25, z122);
        const __m256d z125 = _mm256_fnmadd_pd(_ZW10_s, _mm256_permute_pd(z36, 0x5), z123);
        const __m256d z43 = _mm256_add_pd(z42, z25);
        const __m256d z57 = _mm256_add_pd(z54, z55);
        const __m256d z128 = _mm256_permute2f128_pd(z43, z57, 0x20);
        const __m256d z70 = _mm256_sub_pd(z68, z69);
        const __m256d z71 = _mm256_add_pd(z68, z69);
        const __m256d z84 = _mm256_sub_pd(z82, z83);
        const __m256d z138 = _mm256_permute2f128_pd(z84, z70, 0x20);
        const __m256d z85 = _mm256_add_pd(z82, z83);
        const __m256d z130 = _mm256_permute2f128_pd(z71, z85, 0x20);
        const __m256d z98 = _mm256_sub_pd(z96, z97);
        const __m256d z99 = _mm256_add_pd(z96, z97);
        const __m256d z112 = _mm256_sub_pd(z110, z111);
        const __m256d z136 = _mm256_permute2f128_pd(z112, z98, 0x20);
        const __m256d z113 = _mm256_add_pd(z110, z111);
        const __m256d z132 = _mm256_permute2f128_pd(z99, z113, 0x20);
        const __m256d z126 = _mm256_sub_pd(z124, z125);
        const __m256d z127 = _mm256_add_pd(z124, z125);
        const __m256d z134 = _mm256_permute2f128_pd(z127, z126, 0x20);
        _mm256_storeu_pd(&zout[2*((size_t)k*OGs + 0)], z128);
        _mm256_storeu_pd(&zout[2*((size_t)k*OGs + 2)], z130);
        _mm256_storeu_pd(&zout[2*((size_t)k*OGs + 4)], z132);
        _mm256_storeu_pd(&zout[2*((size_t)k*OGs + 6)], z134);
        _mm256_storeu_pd(&zout[2*((size_t)k*OGs + 8)], z136);
        _mm256_storeu_pd(&zout[2*((size_t)k*OGs + 10)], z138);
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 12)], _mm256_castpd256_pd128(z56));
        }
    }
}
