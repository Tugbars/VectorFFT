/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix13_z_r1c_fwd_avx2 - the first stage, of radix 13, of a real flat chain: the forward DFT of
 * 13 real points down each column.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` adjacent columns k: the forward DFT of the 13 real values zin[l*Ls + k],
 *   l = 0..12, in real arithmetic. The output of a real input repeats itself, so only the outputs
 *   0..6 exist. Output 0 is real, and goes to zout[k]. Output p, for p = 1..6, is complex, and
 *   goes to zout[2*p*OLs + 2*k]: block p of the plane of the complex flat chain, whose stages
 *   then run on these blocks as they stand. The second half of block 0 is not used.
 *   Out of place only: the outputs of a block land on columns that the loop has not read yet. No
 *   twiddle table: tw_re, tw_im, Gs and OGs are not used.
 *   Any count. The main loop takes 4 columns for each iteration; then two in 128-bit vectors, and
 *   then a single last column.
 *
 * Figures, one iteration of the main loop: 4 real columns
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             90: 18 add/sub, 6 mul, 66 fused multiply-add, 0 sign flips
 *   shuffles               24
 *   loads / stores         13 / 13
 *   values alive at once   24 at most, in the order written
 *   stack, GCC 16.2 -O3    34 stores, 14 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 13 --cil-r1c --isa avx2 --uarch raptor_lake_avx2 --emit-c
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
void radix13_z_r1c_fwd_avx2(
    const double * __restrict__ zin,
    const double * __restrict__ zin_unused,
    double       * __restrict__ zout,
    double       * __restrict__ zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_re; (void)tw_im; (void)Gs; (void)OGs;
    size_t k = 0;
    for (; k + 4 <= count; k += 4) {
        { /* four real columns */
        const __m256d z0 = _mm256_loadu_pd(&zin[(size_t)0*Ls + k]);
        const __m256d z1 = _mm256_loadu_pd(&zin[(size_t)1*Ls + k]);
        const __m256d z2 = _mm256_loadu_pd(&zin[(size_t)2*Ls + k]);
        const __m256d z3 = _mm256_loadu_pd(&zin[(size_t)3*Ls + k]);
        const __m256d z4 = _mm256_loadu_pd(&zin[(size_t)4*Ls + k]);
        const __m256d z5 = _mm256_loadu_pd(&zin[(size_t)5*Ls + k]);
        const __m256d z6 = _mm256_loadu_pd(&zin[(size_t)6*Ls + k]);
        const __m256d z7 = _mm256_loadu_pd(&zin[(size_t)7*Ls + k]);
        const __m256d z8 = _mm256_loadu_pd(&zin[(size_t)8*Ls + k]);
        const __m256d z9 = _mm256_loadu_pd(&zin[(size_t)9*Ls + k]);
        const __m256d z10 = _mm256_loadu_pd(&zin[(size_t)10*Ls + k]);
        const __m256d z11 = _mm256_loadu_pd(&zin[(size_t)11*Ls + k]);
        const __m256d z12 = _mm256_loadu_pd(&zin[(size_t)12*Ls + k]);
        const __m256d z18 = _mm256_add_pd(z6, z7);
        const __m256d z24 = _mm256_sub_pd(z6, z7);
        const __m256d z17 = _mm256_add_pd(z5, z8);
        const __m256d z23 = _mm256_sub_pd(z5, z8);
        const __m256d z16 = _mm256_add_pd(z4, z9);
        const __m256d z22 = _mm256_sub_pd(z4, z9);
        const __m256d z15 = _mm256_add_pd(z3, z10);
        const __m256d z21 = _mm256_sub_pd(z3, z10);
        const __m256d z14 = _mm256_add_pd(z2, z11);
        const __m256d z20 = _mm256_sub_pd(z2, z11);
        const __m256d z13 = _mm256_add_pd(z1, z12);
        const __m256d z19 = _mm256_sub_pd(z1, z12);
        const __m256d z31 = _mm256_fmadd_pd(_mm256_set1_pd(0.88545602565320991), z13, z0);
        const __m256d z32 = _mm256_mul_pd(_ZW0_c, z19);
        const __m256d z43 = _mm256_fmadd_pd(_mm256_set1_pd(0.56806474673115592), z13, z0);
        const __m256d z44 = _mm256_mul_pd(_ZW1_c, z19);
        const __m256d z55 = _mm256_fmadd_pd(_mm256_set1_pd(0.12053668025532301), z13, z0);
        const __m256d z56 = _mm256_mul_pd(_ZW2_c, z19);
        const __m256d z67 = _mm256_fmadd_pd(_mm256_set1_pd(-0.35460488704253545), z13, z0);
        const __m256d z68 = _mm256_mul_pd(_ZW3_c, z19);
        const __m256d z79 = _mm256_fmadd_pd(_mm256_set1_pd(-0.74851074817110119), z13, z0);
        const __m256d z80 = _mm256_mul_pd(_ZW4_c, z19);
        const __m256d z91 = _mm256_fmadd_pd(_mm256_set1_pd(-0.97094181742605201), z13, z0);
        const __m256d z92 = _mm256_mul_pd(_ZW5_c, z19);
        const __m256d z33 = _mm256_fmadd_pd(_mm256_set1_pd(0.56806474673115592), z14, z31);
        const __m256d z34 = _mm256_fmadd_pd(_mm256_set1_pd(-0.82298386589365635), z20, z32);
        const __m256d z45 = _mm256_fmadd_pd(_mm256_set1_pd(-0.35460488704253545), z14, z43);
        const __m256d z46 = _mm256_fmadd_pd(_mm256_set1_pd(-0.93501624268541483), z20, z44);
        const __m256d z57 = _mm256_fmadd_pd(_mm256_set1_pd(-0.97094181742605201), z14, z55);
        const __m256d z58 = _mm256_fmadd_pd(_mm256_set1_pd(-0.23931566428755768), z20, z56);
        const __m256d z69 = _mm256_fmadd_pd(_mm256_set1_pd(-0.7485107481711013), z14, z67);
        const __m256d z70 = _mm256_fmadd_pd(_mm256_set1_pd(0.66312265824079497), z20, z68);
        const __m256d z81 = _mm256_fmadd_pd(_mm256_set1_pd(0.1205366802553232), z14, z79);
        const __m256d z82 = _mm256_fmadd_pd(_mm256_set1_pd(0.99270887409805397), z20, z80);
        const __m256d z93 = _mm256_fmadd_pd(_mm256_set1_pd(0.88545602565321002), z14, z91);
        const __m256d z94 = _mm256_fmadd_pd(_mm256_set1_pd(0.4647231720437684), z20, z92);
        const __m256d z25 = _mm256_add_pd(z0, z13);
        const __m256d z35 = _mm256_fmadd_pd(_mm256_set1_pd(0.12053668025532301), z15, z33);
        const __m256d z36 = _mm256_fmadd_pd(_mm256_set1_pd(-0.99270887409805397), z21, z34);
        const __m256d z47 = _mm256_fmadd_pd(_mm256_set1_pd(-0.97094181742605201), z15, z45);
        const __m256d z48 = _mm256_fmadd_pd(_mm256_set1_pd(-0.23931566428755768), z21, z46);
        const __m256d z59 = _mm256_fmadd_pd(_mm256_set1_pd(-0.3546048870425359), z15, z57);
        const __m256d z60 = _mm256_fmadd_pd(_mm256_set1_pd(0.93501624268541472), z21, z58);
        const __m256d z71 = _mm256_fmadd_pd(_mm256_set1_pd(0.88545602565321002), z15, z69);
        const __m256d z72 = _mm256_fmadd_pd(_mm256_set1_pd(0.4647231720437684), z21, z70);
        const __m256d z83 = _mm256_fmadd_pd(_mm256_set1_pd(0.56806474673115592), z15, z81);
        const __m256d z84 = _mm256_fmadd_pd(_mm256_set1_pd(-0.82298386589365635), z21, z82);
        const __m256d z95 = _mm256_fmadd_pd(_mm256_set1_pd(-0.74851074817110119), z15, z93);
        const __m256d z96 = _mm256_fmadd_pd(_mm256_set1_pd(-0.66312265824079519), z21, z94);
        const __m256d z26 = _mm256_add_pd(z25, z14);
        const __m256d z37 = _mm256_fmadd_pd(_mm256_set1_pd(-0.35460488704253545), z16, z35);
        const __m256d z38 = _mm256_fmadd_pd(_mm256_set1_pd(-0.93501624268541483), z22, z36);
        const __m256d z49 = _mm256_fmadd_pd(_mm256_set1_pd(-0.7485107481711013), z16, z47);
        const __m256d z50 = _mm256_fmadd_pd(_mm256_set1_pd(0.66312265824079497), z22, z48);
        const __m256d z61 = _mm256_fmadd_pd(_mm256_set1_pd(0.88545602565321002), z16, z59);
        const __m256d z62 = _mm256_fmadd_pd(_mm256_set1_pd(0.4647231720437684), z22, z60);
        const __m256d z73 = _mm256_fmadd_pd(_mm256_set1_pd(0.12053668025532301), z16, z71);
        const __m256d z74 = _mm256_fmadd_pd(_mm256_set1_pd(-0.99270887409805397), z22, z72);
        const __m256d z85 = _mm256_fmadd_pd(_mm256_set1_pd(-0.97094181742605212), z16, z83);
        const __m256d z86 = _mm256_fmadd_pd(_mm256_set1_pd(0.23931566428755743), z22, z84);
        const __m256d z97 = _mm256_fmadd_pd(_mm256_set1_pd(0.56806474673115481), z16, z95);
        const __m256d z98 = _mm256_fmadd_pd(_mm256_set1_pd(0.82298386589365702), z22, z96);
        const __m256d z27 = _mm256_add_pd(z26, z15);
        const __m256d z39 = _mm256_fmadd_pd(_mm256_set1_pd(-0.74851074817110119), z17, z37);
        const __m256d z40 = _mm256_fmadd_pd(_mm256_set1_pd(-0.66312265824079519), z23, z38);
        const __m256d z51 = _mm256_fmadd_pd(_mm256_set1_pd(0.1205366802553232), z17, z49);
        const __m256d z52 = _mm256_fmadd_pd(_mm256_set1_pd(0.99270887409805397), z23, z50);
        const __m256d z63 = _mm256_fmadd_pd(_mm256_set1_pd(0.56806474673115592), z17, z61);
        const __m256d z64 = _mm256_fmadd_pd(_mm256_set1_pd(-0.82298386589365635), z23, z62);
        const __m256d z75 = _mm256_fmadd_pd(_mm256_set1_pd(-0.97094181742605212), z17, z73);
        const __m256d z76 = _mm256_fmadd_pd(_mm256_set1_pd(0.23931566428755743), z23, z74);
        const __m256d z87 = _mm256_fmadd_pd(_mm256_set1_pd(0.88545602565321002), z17, z85);
        const __m256d z88 = _mm256_fmadd_pd(_mm256_set1_pd(0.4647231720437684), z23, z86);
        const __m256d z99 = _mm256_fmadd_pd(_mm256_set1_pd(-0.35460488704253545), z17, z97);
        const __m256d z100 = _mm256_fmadd_pd(_mm256_set1_pd(-0.93501624268541483), z23, z98);
        const __m256d z28 = _mm256_add_pd(z27, z16);
        const __m256d z41 = _mm256_fmadd_pd(_mm256_set1_pd(-0.97094181742605201), z18, z39);
        const __m256d z42 = _mm256_fmadd_pd(_mm256_set1_pd(-0.23931566428755768), z24, z40);
        const __m256d z53 = _mm256_fmadd_pd(_mm256_set1_pd(0.88545602565321002), z18, z51);
        const __m256d z54 = _mm256_fmadd_pd(_mm256_set1_pd(0.4647231720437684), z24, z52);
        const __m256d z65 = _mm256_fmadd_pd(_mm256_set1_pd(-0.74851074817110119), z18, z63);
        const __m256d z66 = _mm256_fmadd_pd(_mm256_set1_pd(-0.66312265824079519), z24, z64);
        const __m256d z77 = _mm256_fmadd_pd(_mm256_set1_pd(0.56806474673115481), z18, z75);
        const __m256d z78 = _mm256_fmadd_pd(_mm256_set1_pd(0.82298386589365702), z24, z76);
        const __m256d z89 = _mm256_fmadd_pd(_mm256_set1_pd(-0.35460488704253545), z18, z87);
        const __m256d z90 = _mm256_fmadd_pd(_mm256_set1_pd(-0.93501624268541483), z24, z88);
        const __m256d z101 = _mm256_fmadd_pd(_mm256_set1_pd(0.1205366802553232), z18, z99);
        const __m256d z102 = _mm256_fmadd_pd(_mm256_set1_pd(0.99270887409805397), z24, z100);
        const __m256d z29 = _mm256_add_pd(z28, z17);
        const __m256d z30 = _mm256_add_pd(z29, z18);
        const __m256d z103 = _mm256_unpacklo_pd(z41, z42);
        const __m256d z104 = _mm256_unpackhi_pd(z41, z42);
        const __m256d z105 = _mm256_permute2f128_pd(z103, z104, 0x20);
        const __m256d z106 = _mm256_permute2f128_pd(z103, z104, 0x31);
        const __m256d z107 = _mm256_unpacklo_pd(z53, z54);
        const __m256d z108 = _mm256_unpackhi_pd(z53, z54);
        const __m256d z109 = _mm256_permute2f128_pd(z107, z108, 0x20);
        const __m256d z110 = _mm256_permute2f128_pd(z107, z108, 0x31);
        const __m256d z111 = _mm256_unpacklo_pd(z65, z66);
        const __m256d z112 = _mm256_unpackhi_pd(z65, z66);
        const __m256d z113 = _mm256_permute2f128_pd(z111, z112, 0x20);
        const __m256d z114 = _mm256_permute2f128_pd(z111, z112, 0x31);
        const __m256d z115 = _mm256_unpacklo_pd(z77, z78);
        const __m256d z116 = _mm256_unpackhi_pd(z77, z78);
        const __m256d z117 = _mm256_permute2f128_pd(z115, z116, 0x20);
        const __m256d z118 = _mm256_permute2f128_pd(z115, z116, 0x31);
        const __m256d z119 = _mm256_unpacklo_pd(z89, z90);
        const __m256d z120 = _mm256_unpackhi_pd(z89, z90);
        const __m256d z121 = _mm256_permute2f128_pd(z119, z120, 0x20);
        const __m256d z122 = _mm256_permute2f128_pd(z119, z120, 0x31);
        const __m256d z123 = _mm256_unpacklo_pd(z101, z102);
        const __m256d z124 = _mm256_unpackhi_pd(z101, z102);
        const __m256d z125 = _mm256_permute2f128_pd(z123, z124, 0x20);
        const __m256d z126 = _mm256_permute2f128_pd(z123, z124, 0x31);
        _mm256_storeu_pd(&zout[(size_t)0*OLs + k], z30);
        _mm256_storeu_pd(&zout[(size_t)2*OLs + 2*k + 0], z105);
        _mm256_storeu_pd(&zout[(size_t)2*OLs + 2*k + 4], z106);
        _mm256_storeu_pd(&zout[(size_t)4*OLs + 2*k + 0], z109);
        _mm256_storeu_pd(&zout[(size_t)4*OLs + 2*k + 4], z110);
        _mm256_storeu_pd(&zout[(size_t)6*OLs + 2*k + 0], z113);
        _mm256_storeu_pd(&zout[(size_t)6*OLs + 2*k + 4], z114);
        _mm256_storeu_pd(&zout[(size_t)8*OLs + 2*k + 0], z117);
        _mm256_storeu_pd(&zout[(size_t)8*OLs + 2*k + 4], z118);
        _mm256_storeu_pd(&zout[(size_t)10*OLs + 2*k + 0], z121);
        _mm256_storeu_pd(&zout[(size_t)10*OLs + 2*k + 4], z122);
        _mm256_storeu_pd(&zout[(size_t)12*OLs + 2*k + 0], z125);
        _mm256_storeu_pd(&zout[(size_t)12*OLs + 2*k + 4], z126);
        }
    }
    if (k + 2 <= count) {  /* two columns at VEX-128 */
        { /* two columns at VEX-128 */
        const __m128d z0 = _mm_loadu_pd(&zin[(size_t)0*Ls + k]);
        const __m128d z1 = _mm_loadu_pd(&zin[(size_t)1*Ls + k]);
        const __m128d z2 = _mm_loadu_pd(&zin[(size_t)2*Ls + k]);
        const __m128d z3 = _mm_loadu_pd(&zin[(size_t)3*Ls + k]);
        const __m128d z4 = _mm_loadu_pd(&zin[(size_t)4*Ls + k]);
        const __m128d z5 = _mm_loadu_pd(&zin[(size_t)5*Ls + k]);
        const __m128d z6 = _mm_loadu_pd(&zin[(size_t)6*Ls + k]);
        const __m128d z7 = _mm_loadu_pd(&zin[(size_t)7*Ls + k]);
        const __m128d z8 = _mm_loadu_pd(&zin[(size_t)8*Ls + k]);
        const __m128d z9 = _mm_loadu_pd(&zin[(size_t)9*Ls + k]);
        const __m128d z10 = _mm_loadu_pd(&zin[(size_t)10*Ls + k]);
        const __m128d z11 = _mm_loadu_pd(&zin[(size_t)11*Ls + k]);
        const __m128d z12 = _mm_loadu_pd(&zin[(size_t)12*Ls + k]);
        const __m128d z18 = _mm_add_pd(z6, z7);
        const __m128d z24 = _mm_sub_pd(z6, z7);
        const __m128d z17 = _mm_add_pd(z5, z8);
        const __m128d z23 = _mm_sub_pd(z5, z8);
        const __m128d z16 = _mm_add_pd(z4, z9);
        const __m128d z22 = _mm_sub_pd(z4, z9);
        const __m128d z15 = _mm_add_pd(z3, z10);
        const __m128d z21 = _mm_sub_pd(z3, z10);
        const __m128d z14 = _mm_add_pd(z2, z11);
        const __m128d z20 = _mm_sub_pd(z2, z11);
        const __m128d z13 = _mm_add_pd(z1, z12);
        const __m128d z19 = _mm_sub_pd(z1, z12);
        const __m128d z31 = _mm_fmadd_pd(_mm_set1_pd(0.88545602565320991), z13, z0);
        const __m128d z32 = _mm_mul_pd(_ZW6_c, z19);
        const __m128d z43 = _mm_fmadd_pd(_mm_set1_pd(0.56806474673115592), z13, z0);
        const __m128d z44 = _mm_mul_pd(_ZW7_c, z19);
        const __m128d z55 = _mm_fmadd_pd(_mm_set1_pd(0.12053668025532301), z13, z0);
        const __m128d z56 = _mm_mul_pd(_ZW8_c, z19);
        const __m128d z67 = _mm_fmadd_pd(_mm_set1_pd(-0.35460488704253545), z13, z0);
        const __m128d z68 = _mm_mul_pd(_ZW9_c, z19);
        const __m128d z79 = _mm_fmadd_pd(_mm_set1_pd(-0.74851074817110119), z13, z0);
        const __m128d z80 = _mm_mul_pd(_ZW10_c, z19);
        const __m128d z91 = _mm_fmadd_pd(_mm_set1_pd(-0.97094181742605201), z13, z0);
        const __m128d z92 = _mm_mul_pd(_ZW11_c, z19);
        const __m128d z25 = _mm_add_pd(z0, z13);
        const __m128d z33 = _mm_fmadd_pd(_mm_set1_pd(0.56806474673115592), z14, z31);
        const __m128d z34 = _mm_fmadd_pd(_mm_set1_pd(-0.82298386589365635), z20, z32);
        const __m128d z45 = _mm_fmadd_pd(_mm_set1_pd(-0.35460488704253545), z14, z43);
        const __m128d z46 = _mm_fmadd_pd(_mm_set1_pd(-0.93501624268541483), z20, z44);
        const __m128d z57 = _mm_fmadd_pd(_mm_set1_pd(-0.97094181742605201), z14, z55);
        const __m128d z58 = _mm_fmadd_pd(_mm_set1_pd(-0.23931566428755768), z20, z56);
        const __m128d z69 = _mm_fmadd_pd(_mm_set1_pd(-0.7485107481711013), z14, z67);
        const __m128d z70 = _mm_fmadd_pd(_mm_set1_pd(0.66312265824079497), z20, z68);
        const __m128d z81 = _mm_fmadd_pd(_mm_set1_pd(0.1205366802553232), z14, z79);
        const __m128d z82 = _mm_fmadd_pd(_mm_set1_pd(0.99270887409805397), z20, z80);
        const __m128d z93 = _mm_fmadd_pd(_mm_set1_pd(0.88545602565321002), z14, z91);
        const __m128d z94 = _mm_fmadd_pd(_mm_set1_pd(0.4647231720437684), z20, z92);
        const __m128d z26 = _mm_add_pd(z25, z14);
        const __m128d z35 = _mm_fmadd_pd(_mm_set1_pd(0.12053668025532301), z15, z33);
        const __m128d z36 = _mm_fmadd_pd(_mm_set1_pd(-0.99270887409805397), z21, z34);
        const __m128d z47 = _mm_fmadd_pd(_mm_set1_pd(-0.97094181742605201), z15, z45);
        const __m128d z48 = _mm_fmadd_pd(_mm_set1_pd(-0.23931566428755768), z21, z46);
        const __m128d z59 = _mm_fmadd_pd(_mm_set1_pd(-0.3546048870425359), z15, z57);
        const __m128d z60 = _mm_fmadd_pd(_mm_set1_pd(0.93501624268541472), z21, z58);
        const __m128d z71 = _mm_fmadd_pd(_mm_set1_pd(0.88545602565321002), z15, z69);
        const __m128d z72 = _mm_fmadd_pd(_mm_set1_pd(0.4647231720437684), z21, z70);
        const __m128d z83 = _mm_fmadd_pd(_mm_set1_pd(0.56806474673115592), z15, z81);
        const __m128d z84 = _mm_fmadd_pd(_mm_set1_pd(-0.82298386589365635), z21, z82);
        const __m128d z95 = _mm_fmadd_pd(_mm_set1_pd(-0.74851074817110119), z15, z93);
        const __m128d z96 = _mm_fmadd_pd(_mm_set1_pd(-0.66312265824079519), z21, z94);
        const __m128d z27 = _mm_add_pd(z26, z15);
        const __m128d z37 = _mm_fmadd_pd(_mm_set1_pd(-0.35460488704253545), z16, z35);
        const __m128d z38 = _mm_fmadd_pd(_mm_set1_pd(-0.93501624268541483), z22, z36);
        const __m128d z49 = _mm_fmadd_pd(_mm_set1_pd(-0.7485107481711013), z16, z47);
        const __m128d z50 = _mm_fmadd_pd(_mm_set1_pd(0.66312265824079497), z22, z48);
        const __m128d z61 = _mm_fmadd_pd(_mm_set1_pd(0.88545602565321002), z16, z59);
        const __m128d z62 = _mm_fmadd_pd(_mm_set1_pd(0.4647231720437684), z22, z60);
        const __m128d z73 = _mm_fmadd_pd(_mm_set1_pd(0.12053668025532301), z16, z71);
        const __m128d z74 = _mm_fmadd_pd(_mm_set1_pd(-0.99270887409805397), z22, z72);
        const __m128d z85 = _mm_fmadd_pd(_mm_set1_pd(-0.97094181742605212), z16, z83);
        const __m128d z86 = _mm_fmadd_pd(_mm_set1_pd(0.23931566428755743), z22, z84);
        const __m128d z97 = _mm_fmadd_pd(_mm_set1_pd(0.56806474673115481), z16, z95);
        const __m128d z98 = _mm_fmadd_pd(_mm_set1_pd(0.82298386589365702), z22, z96);
        const __m128d z28 = _mm_add_pd(z27, z16);
        const __m128d z39 = _mm_fmadd_pd(_mm_set1_pd(-0.74851074817110119), z17, z37);
        const __m128d z40 = _mm_fmadd_pd(_mm_set1_pd(-0.66312265824079519), z23, z38);
        const __m128d z51 = _mm_fmadd_pd(_mm_set1_pd(0.1205366802553232), z17, z49);
        const __m128d z52 = _mm_fmadd_pd(_mm_set1_pd(0.99270887409805397), z23, z50);
        const __m128d z63 = _mm_fmadd_pd(_mm_set1_pd(0.56806474673115592), z17, z61);
        const __m128d z64 = _mm_fmadd_pd(_mm_set1_pd(-0.82298386589365635), z23, z62);
        const __m128d z75 = _mm_fmadd_pd(_mm_set1_pd(-0.97094181742605212), z17, z73);
        const __m128d z76 = _mm_fmadd_pd(_mm_set1_pd(0.23931566428755743), z23, z74);
        const __m128d z87 = _mm_fmadd_pd(_mm_set1_pd(0.88545602565321002), z17, z85);
        const __m128d z88 = _mm_fmadd_pd(_mm_set1_pd(0.4647231720437684), z23, z86);
        const __m128d z99 = _mm_fmadd_pd(_mm_set1_pd(-0.35460488704253545), z17, z97);
        const __m128d z100 = _mm_fmadd_pd(_mm_set1_pd(-0.93501624268541483), z23, z98);
        const __m128d z29 = _mm_add_pd(z28, z17);
        const __m128d z30 = _mm_add_pd(z29, z18);
        const __m128d z41 = _mm_fmadd_pd(_mm_set1_pd(-0.97094181742605201), z18, z39);
        const __m128d z42 = _mm_fmadd_pd(_mm_set1_pd(-0.23931566428755768), z24, z40);
        const __m128d z103 = _mm_unpacklo_pd(z41, z42);
        const __m128d z104 = _mm_unpackhi_pd(z41, z42);
        const __m128d z53 = _mm_fmadd_pd(_mm_set1_pd(0.88545602565321002), z18, z51);
        const __m128d z54 = _mm_fmadd_pd(_mm_set1_pd(0.4647231720437684), z24, z52);
        const __m128d z105 = _mm_unpacklo_pd(z53, z54);
        const __m128d z106 = _mm_unpackhi_pd(z53, z54);
        const __m128d z65 = _mm_fmadd_pd(_mm_set1_pd(-0.74851074817110119), z18, z63);
        const __m128d z66 = _mm_fmadd_pd(_mm_set1_pd(-0.66312265824079519), z24, z64);
        const __m128d z107 = _mm_unpacklo_pd(z65, z66);
        const __m128d z108 = _mm_unpackhi_pd(z65, z66);
        const __m128d z77 = _mm_fmadd_pd(_mm_set1_pd(0.56806474673115481), z18, z75);
        const __m128d z78 = _mm_fmadd_pd(_mm_set1_pd(0.82298386589365702), z24, z76);
        const __m128d z109 = _mm_unpacklo_pd(z77, z78);
        const __m128d z110 = _mm_unpackhi_pd(z77, z78);
        const __m128d z89 = _mm_fmadd_pd(_mm_set1_pd(-0.35460488704253545), z18, z87);
        const __m128d z90 = _mm_fmadd_pd(_mm_set1_pd(-0.93501624268541483), z24, z88);
        const __m128d z111 = _mm_unpacklo_pd(z89, z90);
        const __m128d z112 = _mm_unpackhi_pd(z89, z90);
        const __m128d z101 = _mm_fmadd_pd(_mm_set1_pd(0.1205366802553232), z18, z99);
        const __m128d z102 = _mm_fmadd_pd(_mm_set1_pd(0.99270887409805397), z24, z100);
        const __m128d z113 = _mm_unpacklo_pd(z101, z102);
        const __m128d z114 = _mm_unpackhi_pd(z101, z102);
        _mm_storeu_pd(&zout[(size_t)0*OLs + k], z30);
        _mm_storeu_pd(&zout[(size_t)2*OLs + 2*k + 0], z103);
        _mm_storeu_pd(&zout[(size_t)2*OLs + 2*k + 2], z104);
        _mm_storeu_pd(&zout[(size_t)4*OLs + 2*k + 0], z105);
        _mm_storeu_pd(&zout[(size_t)4*OLs + 2*k + 2], z106);
        _mm_storeu_pd(&zout[(size_t)6*OLs + 2*k + 0], z107);
        _mm_storeu_pd(&zout[(size_t)6*OLs + 2*k + 2], z108);
        _mm_storeu_pd(&zout[(size_t)8*OLs + 2*k + 0], z109);
        _mm_storeu_pd(&zout[(size_t)8*OLs + 2*k + 2], z110);
        _mm_storeu_pd(&zout[(size_t)10*OLs + 2*k + 0], z111);
        _mm_storeu_pd(&zout[(size_t)10*OLs + 2*k + 2], z112);
        _mm_storeu_pd(&zout[(size_t)12*OLs + 2*k + 0], z113);
        _mm_storeu_pd(&zout[(size_t)12*OLs + 2*k + 2], z114);
        }
        k += 2;
    }
    if (k < count) {  /* the last lone column */
        { /* the last lone column */
        const __m128d z0 = _mm_load_sd(&zin[(size_t)0*Ls + k]);
        const __m128d z1 = _mm_load_sd(&zin[(size_t)1*Ls + k]);
        const __m128d z2 = _mm_load_sd(&zin[(size_t)2*Ls + k]);
        const __m128d z3 = _mm_load_sd(&zin[(size_t)3*Ls + k]);
        const __m128d z4 = _mm_load_sd(&zin[(size_t)4*Ls + k]);
        const __m128d z5 = _mm_load_sd(&zin[(size_t)5*Ls + k]);
        const __m128d z6 = _mm_load_sd(&zin[(size_t)6*Ls + k]);
        const __m128d z7 = _mm_load_sd(&zin[(size_t)7*Ls + k]);
        const __m128d z8 = _mm_load_sd(&zin[(size_t)8*Ls + k]);
        const __m128d z9 = _mm_load_sd(&zin[(size_t)9*Ls + k]);
        const __m128d z10 = _mm_load_sd(&zin[(size_t)10*Ls + k]);
        const __m128d z11 = _mm_load_sd(&zin[(size_t)11*Ls + k]);
        const __m128d z12 = _mm_load_sd(&zin[(size_t)12*Ls + k]);
        const __m128d z18 = _mm_add_pd(z6, z7);
        const __m128d z24 = _mm_sub_pd(z6, z7);
        const __m128d z17 = _mm_add_pd(z5, z8);
        const __m128d z23 = _mm_sub_pd(z5, z8);
        const __m128d z16 = _mm_add_pd(z4, z9);
        const __m128d z22 = _mm_sub_pd(z4, z9);
        const __m128d z15 = _mm_add_pd(z3, z10);
        const __m128d z21 = _mm_sub_pd(z3, z10);
        const __m128d z14 = _mm_add_pd(z2, z11);
        const __m128d z20 = _mm_sub_pd(z2, z11);
        const __m128d z13 = _mm_add_pd(z1, z12);
        const __m128d z19 = _mm_sub_pd(z1, z12);
        const __m128d z31 = _mm_fmadd_pd(_mm_set1_pd(0.88545602565320991), z13, z0);
        const __m128d z32 = _mm_mul_pd(_ZW6_c, z19);
        const __m128d z43 = _mm_fmadd_pd(_mm_set1_pd(0.56806474673115592), z13, z0);
        const __m128d z44 = _mm_mul_pd(_ZW7_c, z19);
        const __m128d z55 = _mm_fmadd_pd(_mm_set1_pd(0.12053668025532301), z13, z0);
        const __m128d z56 = _mm_mul_pd(_ZW8_c, z19);
        const __m128d z67 = _mm_fmadd_pd(_mm_set1_pd(-0.35460488704253545), z13, z0);
        const __m128d z68 = _mm_mul_pd(_ZW9_c, z19);
        const __m128d z79 = _mm_fmadd_pd(_mm_set1_pd(-0.74851074817110119), z13, z0);
        const __m128d z80 = _mm_mul_pd(_ZW10_c, z19);
        const __m128d z91 = _mm_fmadd_pd(_mm_set1_pd(-0.97094181742605201), z13, z0);
        const __m128d z92 = _mm_mul_pd(_ZW11_c, z19);
        const __m128d z25 = _mm_add_pd(z0, z13);
        const __m128d z33 = _mm_fmadd_pd(_mm_set1_pd(0.56806474673115592), z14, z31);
        const __m128d z34 = _mm_fmadd_pd(_mm_set1_pd(-0.82298386589365635), z20, z32);
        const __m128d z45 = _mm_fmadd_pd(_mm_set1_pd(-0.35460488704253545), z14, z43);
        const __m128d z46 = _mm_fmadd_pd(_mm_set1_pd(-0.93501624268541483), z20, z44);
        const __m128d z57 = _mm_fmadd_pd(_mm_set1_pd(-0.97094181742605201), z14, z55);
        const __m128d z58 = _mm_fmadd_pd(_mm_set1_pd(-0.23931566428755768), z20, z56);
        const __m128d z69 = _mm_fmadd_pd(_mm_set1_pd(-0.7485107481711013), z14, z67);
        const __m128d z70 = _mm_fmadd_pd(_mm_set1_pd(0.66312265824079497), z20, z68);
        const __m128d z81 = _mm_fmadd_pd(_mm_set1_pd(0.1205366802553232), z14, z79);
        const __m128d z82 = _mm_fmadd_pd(_mm_set1_pd(0.99270887409805397), z20, z80);
        const __m128d z93 = _mm_fmadd_pd(_mm_set1_pd(0.88545602565321002), z14, z91);
        const __m128d z94 = _mm_fmadd_pd(_mm_set1_pd(0.4647231720437684), z20, z92);
        const __m128d z26 = _mm_add_pd(z25, z14);
        const __m128d z35 = _mm_fmadd_pd(_mm_set1_pd(0.12053668025532301), z15, z33);
        const __m128d z36 = _mm_fmadd_pd(_mm_set1_pd(-0.99270887409805397), z21, z34);
        const __m128d z47 = _mm_fmadd_pd(_mm_set1_pd(-0.97094181742605201), z15, z45);
        const __m128d z48 = _mm_fmadd_pd(_mm_set1_pd(-0.23931566428755768), z21, z46);
        const __m128d z59 = _mm_fmadd_pd(_mm_set1_pd(-0.3546048870425359), z15, z57);
        const __m128d z60 = _mm_fmadd_pd(_mm_set1_pd(0.93501624268541472), z21, z58);
        const __m128d z71 = _mm_fmadd_pd(_mm_set1_pd(0.88545602565321002), z15, z69);
        const __m128d z72 = _mm_fmadd_pd(_mm_set1_pd(0.4647231720437684), z21, z70);
        const __m128d z83 = _mm_fmadd_pd(_mm_set1_pd(0.56806474673115592), z15, z81);
        const __m128d z84 = _mm_fmadd_pd(_mm_set1_pd(-0.82298386589365635), z21, z82);
        const __m128d z95 = _mm_fmadd_pd(_mm_set1_pd(-0.74851074817110119), z15, z93);
        const __m128d z96 = _mm_fmadd_pd(_mm_set1_pd(-0.66312265824079519), z21, z94);
        const __m128d z27 = _mm_add_pd(z26, z15);
        const __m128d z37 = _mm_fmadd_pd(_mm_set1_pd(-0.35460488704253545), z16, z35);
        const __m128d z38 = _mm_fmadd_pd(_mm_set1_pd(-0.93501624268541483), z22, z36);
        const __m128d z49 = _mm_fmadd_pd(_mm_set1_pd(-0.7485107481711013), z16, z47);
        const __m128d z50 = _mm_fmadd_pd(_mm_set1_pd(0.66312265824079497), z22, z48);
        const __m128d z61 = _mm_fmadd_pd(_mm_set1_pd(0.88545602565321002), z16, z59);
        const __m128d z62 = _mm_fmadd_pd(_mm_set1_pd(0.4647231720437684), z22, z60);
        const __m128d z73 = _mm_fmadd_pd(_mm_set1_pd(0.12053668025532301), z16, z71);
        const __m128d z74 = _mm_fmadd_pd(_mm_set1_pd(-0.99270887409805397), z22, z72);
        const __m128d z85 = _mm_fmadd_pd(_mm_set1_pd(-0.97094181742605212), z16, z83);
        const __m128d z86 = _mm_fmadd_pd(_mm_set1_pd(0.23931566428755743), z22, z84);
        const __m128d z97 = _mm_fmadd_pd(_mm_set1_pd(0.56806474673115481), z16, z95);
        const __m128d z98 = _mm_fmadd_pd(_mm_set1_pd(0.82298386589365702), z22, z96);
        const __m128d z28 = _mm_add_pd(z27, z16);
        const __m128d z39 = _mm_fmadd_pd(_mm_set1_pd(-0.74851074817110119), z17, z37);
        const __m128d z40 = _mm_fmadd_pd(_mm_set1_pd(-0.66312265824079519), z23, z38);
        const __m128d z51 = _mm_fmadd_pd(_mm_set1_pd(0.1205366802553232), z17, z49);
        const __m128d z52 = _mm_fmadd_pd(_mm_set1_pd(0.99270887409805397), z23, z50);
        const __m128d z63 = _mm_fmadd_pd(_mm_set1_pd(0.56806474673115592), z17, z61);
        const __m128d z64 = _mm_fmadd_pd(_mm_set1_pd(-0.82298386589365635), z23, z62);
        const __m128d z75 = _mm_fmadd_pd(_mm_set1_pd(-0.97094181742605212), z17, z73);
        const __m128d z76 = _mm_fmadd_pd(_mm_set1_pd(0.23931566428755743), z23, z74);
        const __m128d z87 = _mm_fmadd_pd(_mm_set1_pd(0.88545602565321002), z17, z85);
        const __m128d z88 = _mm_fmadd_pd(_mm_set1_pd(0.4647231720437684), z23, z86);
        const __m128d z99 = _mm_fmadd_pd(_mm_set1_pd(-0.35460488704253545), z17, z97);
        const __m128d z100 = _mm_fmadd_pd(_mm_set1_pd(-0.93501624268541483), z23, z98);
        const __m128d z29 = _mm_add_pd(z28, z17);
        const __m128d z30 = _mm_add_pd(z29, z18);
        const __m128d z41 = _mm_fmadd_pd(_mm_set1_pd(-0.97094181742605201), z18, z39);
        const __m128d z42 = _mm_fmadd_pd(_mm_set1_pd(-0.23931566428755768), z24, z40);
        const __m128d z103 = _mm_unpacklo_pd(z41, z42);
        const __m128d z53 = _mm_fmadd_pd(_mm_set1_pd(0.88545602565321002), z18, z51);
        const __m128d z54 = _mm_fmadd_pd(_mm_set1_pd(0.4647231720437684), z24, z52);
        const __m128d z104 = _mm_unpacklo_pd(z53, z54);
        const __m128d z65 = _mm_fmadd_pd(_mm_set1_pd(-0.74851074817110119), z18, z63);
        const __m128d z66 = _mm_fmadd_pd(_mm_set1_pd(-0.66312265824079519), z24, z64);
        const __m128d z105 = _mm_unpacklo_pd(z65, z66);
        const __m128d z77 = _mm_fmadd_pd(_mm_set1_pd(0.56806474673115481), z18, z75);
        const __m128d z78 = _mm_fmadd_pd(_mm_set1_pd(0.82298386589365702), z24, z76);
        const __m128d z106 = _mm_unpacklo_pd(z77, z78);
        const __m128d z89 = _mm_fmadd_pd(_mm_set1_pd(-0.35460488704253545), z18, z87);
        const __m128d z90 = _mm_fmadd_pd(_mm_set1_pd(-0.93501624268541483), z24, z88);
        const __m128d z107 = _mm_unpacklo_pd(z89, z90);
        const __m128d z101 = _mm_fmadd_pd(_mm_set1_pd(0.1205366802553232), z18, z99);
        const __m128d z102 = _mm_fmadd_pd(_mm_set1_pd(0.99270887409805397), z24, z100);
        const __m128d z108 = _mm_unpacklo_pd(z101, z102);
        _mm_store_sd(&zout[(size_t)0*OLs + k], z30);
        _mm_storeu_pd(&zout[(size_t)2*OLs + 2*k + 0], z103);
        _mm_storeu_pd(&zout[(size_t)4*OLs + 2*k + 0], z104);
        _mm_storeu_pd(&zout[(size_t)6*OLs + 2*k + 0], z105);
        _mm_storeu_pd(&zout[(size_t)8*OLs + 2*k + 0], z106);
        _mm_storeu_pd(&zout[(size_t)10*OLs + 2*k + 0], z107);
        _mm_storeu_pd(&zout[(size_t)12*OLs + 2*k + 0], z108);
        }
    }
}
