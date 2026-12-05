/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix13_z_rn1_bwd_avx512 - the whole backward transform to 13 real points.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns k: the backward DFT that gives 13 real values. Its input is the
 *   half spectrum, bin p at zin[2*(p*Ls + k)] for p = 0..6; a bin above 6 is the conjugate of its
 *   mirror. The real output l goes to zout[l*OLs + k], l = 0..12. Not normalized. No twiddle
 *   table. With count = 1 the kernel is one whole real transform.
 *   Any count of at least 1. The main loop takes 4 columns for each iteration; what it leaves:
 *   one column at a time in 128-bit vectors.
 *
 * Figures, one iteration of the main loop: 4 columns
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             109: 30 add/sub, 6 mul, 66 fused multiply-add, 7 sign flips
 *   shuffles               44
 *   loads / stores         13 / 13
 *   values alive at once   24 at most, in the order written
 *   stack, GCC 16.2 -O3    18 stores, 18 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 13 --cil-rn1 --cil-bwd --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m512d _M_RE = { -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0 };  /* negate re lanes: x*(+i) */
static const __m128d _M_RE_n = { -0.0, 0.0 };  /* tail twin */
static const __m512d _ZW0_c = { 0.46472317204376851, 0.46472317204376851, 0.46472317204376851, 0.46472317204376851, 0.46472317204376851, 0.46472317204376851, 0.46472317204376851, 0.46472317204376851 };
static const __m512d _ZW0_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m512d _ZW1_c = { 0.82298386589365635, 0.82298386589365635, 0.82298386589365635, 0.82298386589365635, 0.82298386589365635, 0.82298386589365635, 0.82298386589365635, 0.82298386589365635 };
static const __m512d _ZW1_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m512d _ZW10_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW10_s = { -0.99270887409805397, 0.99270887409805397, -0.99270887409805397, 0.99270887409805397, -0.99270887409805397, 0.99270887409805397, -0.99270887409805397, 0.99270887409805397 };
static const __m512d _ZW11_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW11_s = { -0.4647231720437684, 0.4647231720437684, -0.4647231720437684, 0.4647231720437684, -0.4647231720437684, 0.4647231720437684, -0.4647231720437684, 0.4647231720437684 };
static const __m512d _ZW12_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW12_s = { -0.93501624268541472, 0.93501624268541472, -0.93501624268541472, 0.93501624268541472, -0.93501624268541472, 0.93501624268541472, -0.93501624268541472, 0.93501624268541472 };
static const __m512d _ZW13_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW13_s = { -0.66312265824079519, 0.66312265824079519, -0.66312265824079519, 0.66312265824079519, -0.66312265824079519, 0.66312265824079519, -0.66312265824079519, 0.66312265824079519 };
static const __m512d _ZW14_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW14_s = { -0.23931566428755743, 0.23931566428755743, -0.23931566428755743, 0.23931566428755743, -0.23931566428755743, 0.23931566428755743, -0.23931566428755743, 0.23931566428755743 };
static const __m512d _ZW15_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW15_s = { -0.82298386589365702, 0.82298386589365702, -0.82298386589365702, 0.82298386589365702, -0.82298386589365702, 0.82298386589365702, -0.82298386589365702, 0.82298386589365702 };
static const __m128d _ZW16_c = { 0.46472317204376851, 0.46472317204376851 };
static const __m128d _ZW16_s = { -0, 0 };
static const __m128d _ZW17_c = { 0.82298386589365635, 0.82298386589365635 };
static const __m128d _ZW17_s = { -0, 0 };
static const __m128d _ZW18_c = { 0.99270887409805397, 0.99270887409805397 };
static const __m128d _ZW18_s = { -0, 0 };
static const __m128d _ZW19_c = { 0.93501624268541483, 0.93501624268541483 };
static const __m128d _ZW19_s = { -0, 0 };
static const __m512d _ZW2_c = { 0.99270887409805397, 0.99270887409805397, 0.99270887409805397, 0.99270887409805397, 0.99270887409805397, 0.99270887409805397, 0.99270887409805397, 0.99270887409805397 };
static const __m512d _ZW2_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m128d _ZW20_c = { 0.66312265824079519, 0.66312265824079519 };
static const __m128d _ZW20_s = { -0, 0 };
static const __m128d _ZW21_c = { 0.23931566428755768, 0.23931566428755768 };
static const __m128d _ZW21_s = { -0, 0 };
static const __m128d _ZW22_c = { 1, 1 };
static const __m128d _ZW22_s = { -0.82298386589365635, 0.82298386589365635 };
static const __m128d _ZW23_c = { 1, 1 };
static const __m128d _ZW23_s = { -0.93501624268541483, 0.93501624268541483 };
static const __m128d _ZW24_c = { 1, 1 };
static const __m128d _ZW24_s = { -0.23931566428755768, 0.23931566428755768 };
static const __m128d _ZW25_c = { 1, 1 };
static const __m128d _ZW25_s = { -0.66312265824079497, 0.66312265824079497 };
static const __m128d _ZW26_c = { 1, 1 };
static const __m128d _ZW26_s = { -0.99270887409805397, 0.99270887409805397 };
static const __m128d _ZW27_c = { 1, 1 };
static const __m128d _ZW27_s = { -0.4647231720437684, 0.4647231720437684 };
static const __m128d _ZW28_c = { 1, 1 };
static const __m128d _ZW28_s = { -0.93501624268541472, 0.93501624268541472 };
static const __m128d _ZW29_c = { 1, 1 };
static const __m128d _ZW29_s = { -0.66312265824079519, 0.66312265824079519 };
static const __m512d _ZW3_c = { 0.93501624268541483, 0.93501624268541483, 0.93501624268541483, 0.93501624268541483, 0.93501624268541483, 0.93501624268541483, 0.93501624268541483, 0.93501624268541483 };
static const __m512d _ZW3_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m128d _ZW30_c = { 1, 1 };
static const __m128d _ZW30_s = { -0.23931566428755743, 0.23931566428755743 };
static const __m128d _ZW31_c = { 1, 1 };
static const __m128d _ZW31_s = { -0.82298386589365702, 0.82298386589365702 };
static const __m512d _ZW4_c = { 0.66312265824079519, 0.66312265824079519, 0.66312265824079519, 0.66312265824079519, 0.66312265824079519, 0.66312265824079519, 0.66312265824079519, 0.66312265824079519 };
static const __m512d _ZW4_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m512d _ZW5_c = { 0.23931566428755768, 0.23931566428755768, 0.23931566428755768, 0.23931566428755768, 0.23931566428755768, 0.23931566428755768, 0.23931566428755768, 0.23931566428755768 };
static const __m512d _ZW5_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m512d _ZW6_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW6_s = { -0.82298386589365635, 0.82298386589365635, -0.82298386589365635, 0.82298386589365635, -0.82298386589365635, 0.82298386589365635, -0.82298386589365635, 0.82298386589365635 };
static const __m512d _ZW7_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW7_s = { -0.93501624268541483, 0.93501624268541483, -0.93501624268541483, 0.93501624268541483, -0.93501624268541483, 0.93501624268541483, -0.93501624268541483, 0.93501624268541483 };
static const __m512d _ZW8_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW8_s = { -0.23931566428755768, 0.23931566428755768, -0.23931566428755768, 0.23931566428755768, -0.23931566428755768, 0.23931566428755768, -0.23931566428755768, 0.23931566428755768 };
static const __m512d _ZW9_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW9_s = { -0.66312265824079497, 0.66312265824079497, -0.66312265824079497, 0.66312265824079497, -0.66312265824079497, 0.66312265824079497, -0.66312265824079497, 0.66312265824079497 };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix13_z_rn1_bwd_avx512(
    const double *            zin,
    const double *            zin_unused,
    double       *            zout,
    double       *            zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im; (void)Gs; (void)OGs; (void)tw_re;
    size_t k = 0;
    for (; k + 4 <= count; k += 4) {
        const __m512d z0 = _mm512_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m512d z1 = _mm512_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m512d z2 = _mm512_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m512d z3 = _mm512_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m512d z4 = _mm512_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m512d z5 = _mm512_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m512d z6 = _mm512_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m512d z7 = _mm512_xor_pd(_mm512_loadu_pd(&zin[2*((size_t)6*Ls + k)]), _mm512_setr_pd(0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0));
        const __m512d z8 = _mm512_xor_pd(_mm512_loadu_pd(&zin[2*((size_t)5*Ls + k)]), _mm512_setr_pd(0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0));
        const __m512d z9 = _mm512_xor_pd(_mm512_loadu_pd(&zin[2*((size_t)4*Ls + k)]), _mm512_setr_pd(0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0));
        const __m512d z10 = _mm512_xor_pd(_mm512_loadu_pd(&zin[2*((size_t)3*Ls + k)]), _mm512_setr_pd(0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0));
        const __m512d z11 = _mm512_xor_pd(_mm512_loadu_pd(&zin[2*((size_t)2*Ls + k)]), _mm512_setr_pd(0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0));
        const __m512d z12 = _mm512_xor_pd(_mm512_loadu_pd(&zin[2*((size_t)1*Ls + k)]), _mm512_setr_pd(0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0));
        const __m512d z29 = _mm512_sub_pd(z6, z7);
        const __m512d z18 = _mm512_add_pd(z6, z7);
        const __m512d z27 = _mm512_sub_pd(z5, z8);
        const __m512d z17 = _mm512_add_pd(z5, z8);
        const __m512d z25 = _mm512_sub_pd(z4, z9);
        const __m512d z16 = _mm512_add_pd(z4, z9);
        const __m512d z23 = _mm512_sub_pd(z3, z10);
        const __m512d z15 = _mm512_add_pd(z3, z10);
        const __m512d z21 = _mm512_sub_pd(z2, z11);
        const __m512d z14 = _mm512_add_pd(z2, z11);
        const __m512d z19 = _mm512_sub_pd(z1, z12);
        const __m512d z13 = _mm512_add_pd(z1, z12);
        const __m512d z20 = _mm512_xor_pd(_mm512_permute_pd(z19, 0x55), _M_RE);
        const __m512d z37 = _mm512_fmadd_pd(_mm512_set1_pd(0.88545602565320991), z13, z0);
        const __m512d z38 = _mm512_mul_pd(_ZW0_c, z20);
        const __m512d z51 = _mm512_fmadd_pd(_mm512_set1_pd(0.56806474673115592), z13, z0);
        const __m512d z52 = _mm512_mul_pd(_ZW1_c, z20);
        const __m512d z65 = _mm512_fmadd_pd(_mm512_set1_pd(0.12053668025532301), z13, z0);
        const __m512d z66 = _mm512_mul_pd(_ZW2_c, z20);
        const __m512d z79 = _mm512_fnmadd_pd(_mm512_set1_pd(0.35460488704253545), z13, z0);
        const __m512d z80 = _mm512_mul_pd(_ZW3_c, z20);
        const __m512d z93 = _mm512_fnmadd_pd(_mm512_set1_pd(0.74851074817110119), z13, z0);
        const __m512d z94 = _mm512_mul_pd(_ZW4_c, z20);
        const __m512d z107 = _mm512_fnmadd_pd(_mm512_set1_pd(0.97094181742605201), z13, z0);
        const __m512d z108 = _mm512_mul_pd(_ZW5_c, z20);
        const __m512d z31 = _mm512_add_pd(z0, z13);
        const __m512d z39 = _mm512_fmadd_pd(_mm512_set1_pd(0.56806474673115592), z14, z37);
        const __m512d z40 = _mm512_fmadd_pd(_ZW6_s, _mm512_permute_pd(z21, 0x55), z38);
        const __m512d z53 = _mm512_fnmadd_pd(_mm512_set1_pd(0.35460488704253545), z14, z51);
        const __m512d z54 = _mm512_fmadd_pd(_ZW7_s, _mm512_permute_pd(z21, 0x55), z52);
        const __m512d z67 = _mm512_fnmadd_pd(_mm512_set1_pd(0.97094181742605201), z14, z65);
        const __m512d z68 = _mm512_fmadd_pd(_ZW8_s, _mm512_permute_pd(z21, 0x55), z66);
        const __m512d z81 = _mm512_fnmadd_pd(_mm512_set1_pd(0.7485107481711013), z14, z79);
        const __m512d z82 = _mm512_fnmadd_pd(_ZW9_s, _mm512_permute_pd(z21, 0x55), z80);
        const __m512d z95 = _mm512_fmadd_pd(_mm512_set1_pd(0.1205366802553232), z14, z93);
        const __m512d z96 = _mm512_fnmadd_pd(_ZW10_s, _mm512_permute_pd(z21, 0x55), z94);
        const __m512d z109 = _mm512_fmadd_pd(_mm512_set1_pd(0.88545602565321002), z14, z107);
        const __m512d z110 = _mm512_fnmadd_pd(_ZW11_s, _mm512_permute_pd(z21, 0x55), z108);
        const __m512d z32 = _mm512_add_pd(z31, z14);
        const __m512d z41 = _mm512_fmadd_pd(_mm512_set1_pd(0.12053668025532301), z15, z39);
        const __m512d z42 = _mm512_fmadd_pd(_ZW10_s, _mm512_permute_pd(z23, 0x55), z40);
        const __m512d z55 = _mm512_fnmadd_pd(_mm512_set1_pd(0.97094181742605201), z15, z53);
        const __m512d z56 = _mm512_fmadd_pd(_ZW8_s, _mm512_permute_pd(z23, 0x55), z54);
        const __m512d z69 = _mm512_fnmadd_pd(_mm512_set1_pd(0.3546048870425359), z15, z67);
        const __m512d z70 = _mm512_fnmadd_pd(_ZW12_s, _mm512_permute_pd(z23, 0x55), z68);
        const __m512d z83 = _mm512_fmadd_pd(_mm512_set1_pd(0.88545602565321002), z15, z81);
        const __m512d z84 = _mm512_fnmadd_pd(_ZW11_s, _mm512_permute_pd(z23, 0x55), z82);
        const __m512d z97 = _mm512_fmadd_pd(_mm512_set1_pd(0.56806474673115592), z15, z95);
        const __m512d z98 = _mm512_fmadd_pd(_ZW6_s, _mm512_permute_pd(z23, 0x55), z96);
        const __m512d z111 = _mm512_fnmadd_pd(_mm512_set1_pd(0.74851074817110119), z15, z109);
        const __m512d z112 = _mm512_fmadd_pd(_ZW13_s, _mm512_permute_pd(z23, 0x55), z110);
        const __m512d z33 = _mm512_add_pd(z32, z15);
        const __m512d z43 = _mm512_fnmadd_pd(_mm512_set1_pd(0.35460488704253545), z16, z41);
        const __m512d z44 = _mm512_fmadd_pd(_ZW7_s, _mm512_permute_pd(z25, 0x55), z42);
        const __m512d z57 = _mm512_fnmadd_pd(_mm512_set1_pd(0.7485107481711013), z16, z55);
        const __m512d z58 = _mm512_fnmadd_pd(_ZW9_s, _mm512_permute_pd(z25, 0x55), z56);
        const __m512d z71 = _mm512_fmadd_pd(_mm512_set1_pd(0.88545602565321002), z16, z69);
        const __m512d z72 = _mm512_fnmadd_pd(_ZW11_s, _mm512_permute_pd(z25, 0x55), z70);
        const __m512d z85 = _mm512_fmadd_pd(_mm512_set1_pd(0.12053668025532301), z16, z83);
        const __m512d z86 = _mm512_fmadd_pd(_ZW10_s, _mm512_permute_pd(z25, 0x55), z84);
        const __m512d z99 = _mm512_fnmadd_pd(_mm512_set1_pd(0.97094181742605212), z16, z97);
        const __m512d z100 = _mm512_fnmadd_pd(_ZW14_s, _mm512_permute_pd(z25, 0x55), z98);
        const __m512d z113 = _mm512_fmadd_pd(_mm512_set1_pd(0.56806474673115481), z16, z111);
        const __m512d z114 = _mm512_fnmadd_pd(_ZW15_s, _mm512_permute_pd(z25, 0x55), z112);
        const __m512d z34 = _mm512_add_pd(z33, z16);
        const __m512d z45 = _mm512_fnmadd_pd(_mm512_set1_pd(0.74851074817110119), z17, z43);
        const __m512d z46 = _mm512_fmadd_pd(_ZW13_s, _mm512_permute_pd(z27, 0x55), z44);
        const __m512d z59 = _mm512_fmadd_pd(_mm512_set1_pd(0.1205366802553232), z17, z57);
        const __m512d z60 = _mm512_fnmadd_pd(_ZW10_s, _mm512_permute_pd(z27, 0x55), z58);
        const __m512d z73 = _mm512_fmadd_pd(_mm512_set1_pd(0.56806474673115592), z17, z71);
        const __m512d z74 = _mm512_fmadd_pd(_ZW6_s, _mm512_permute_pd(z27, 0x55), z72);
        const __m512d z87 = _mm512_fnmadd_pd(_mm512_set1_pd(0.97094181742605212), z17, z85);
        const __m512d z88 = _mm512_fnmadd_pd(_ZW14_s, _mm512_permute_pd(z27, 0x55), z86);
        const __m512d z101 = _mm512_fmadd_pd(_mm512_set1_pd(0.88545602565321002), z17, z99);
        const __m512d z102 = _mm512_fnmadd_pd(_ZW11_s, _mm512_permute_pd(z27, 0x55), z100);
        const __m512d z115 = _mm512_fnmadd_pd(_mm512_set1_pd(0.35460488704253545), z17, z113);
        const __m512d z116 = _mm512_fmadd_pd(_ZW7_s, _mm512_permute_pd(z27, 0x55), z114);
        const __m512d z35 = _mm512_add_pd(z34, z17);
        const __m512d z36 = _mm512_add_pd(z35, z18);
        const __m512d z47 = _mm512_fnmadd_pd(_mm512_set1_pd(0.97094181742605201), z18, z45);
        const __m512d z48 = _mm512_fmadd_pd(_ZW8_s, _mm512_permute_pd(z29, 0x55), z46);
        const __m512d z49 = _mm512_sub_pd(z47, z48);
        const __m512d z50 = _mm512_add_pd(z47, z48);
        const __m512d z61 = _mm512_fmadd_pd(_mm512_set1_pd(0.88545602565321002), z18, z59);
        const __m512d z62 = _mm512_fnmadd_pd(_ZW11_s, _mm512_permute_pd(z29, 0x55), z60);
        const __m512d z63 = _mm512_sub_pd(z61, z62);
        const __m512d z64 = _mm512_add_pd(z61, z62);
        const __m512d z75 = _mm512_fnmadd_pd(_mm512_set1_pd(0.74851074817110119), z18, z73);
        const __m512d z76 = _mm512_fmadd_pd(_ZW13_s, _mm512_permute_pd(z29, 0x55), z74);
        const __m512d z77 = _mm512_sub_pd(z75, z76);
        const __m512d z78 = _mm512_add_pd(z75, z76);
        const __m512d z89 = _mm512_fmadd_pd(_mm512_set1_pd(0.56806474673115481), z18, z87);
        const __m512d z90 = _mm512_fnmadd_pd(_ZW15_s, _mm512_permute_pd(z29, 0x55), z88);
        const __m512d z91 = _mm512_sub_pd(z89, z90);
        const __m512d z92 = _mm512_add_pd(z89, z90);
        const __m512d z103 = _mm512_fnmadd_pd(_mm512_set1_pd(0.35460488704253545), z18, z101);
        const __m512d z104 = _mm512_fmadd_pd(_ZW7_s, _mm512_permute_pd(z29, 0x55), z102);
        const __m512d z105 = _mm512_sub_pd(z103, z104);
        const __m512d z106 = _mm512_add_pd(z103, z104);
        const __m512d z117 = _mm512_fmadd_pd(_mm512_set1_pd(0.1205366802553232), z18, z115);
        const __m512d z118 = _mm512_fnmadd_pd(_ZW10_s, _mm512_permute_pd(z29, 0x55), z116);
        const __m512d z119 = _mm512_sub_pd(z117, z118);
        const __m512d z120 = _mm512_add_pd(z117, z118);
        _mm256_storeu_pd(&zout[(size_t)0*OLs + k], _mm512_castpd512_pd256(_mm512_permutexvar_pd(_mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7), z36)));
        _mm256_storeu_pd(&zout[(size_t)1*OLs + k], _mm512_castpd512_pd256(_mm512_permutexvar_pd(_mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7), z50)));
        _mm256_storeu_pd(&zout[(size_t)2*OLs + k], _mm512_castpd512_pd256(_mm512_permutexvar_pd(_mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7), z64)));
        _mm256_storeu_pd(&zout[(size_t)3*OLs + k], _mm512_castpd512_pd256(_mm512_permutexvar_pd(_mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7), z78)));
        _mm256_storeu_pd(&zout[(size_t)4*OLs + k], _mm512_castpd512_pd256(_mm512_permutexvar_pd(_mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7), z92)));
        _mm256_storeu_pd(&zout[(size_t)5*OLs + k], _mm512_castpd512_pd256(_mm512_permutexvar_pd(_mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7), z106)));
        _mm256_storeu_pd(&zout[(size_t)6*OLs + k], _mm512_castpd512_pd256(_mm512_permutexvar_pd(_mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7), z120)));
        _mm256_storeu_pd(&zout[(size_t)7*OLs + k], _mm512_castpd512_pd256(_mm512_permutexvar_pd(_mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7), z119)));
        _mm256_storeu_pd(&zout[(size_t)8*OLs + k], _mm512_castpd512_pd256(_mm512_permutexvar_pd(_mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7), z105)));
        _mm256_storeu_pd(&zout[(size_t)9*OLs + k], _mm512_castpd512_pd256(_mm512_permutexvar_pd(_mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7), z91)));
        _mm256_storeu_pd(&zout[(size_t)10*OLs + k], _mm512_castpd512_pd256(_mm512_permutexvar_pd(_mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7), z77)));
        _mm256_storeu_pd(&zout[(size_t)11*OLs + k], _mm512_castpd512_pd256(_mm512_permutexvar_pd(_mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7), z63)));
        _mm256_storeu_pd(&zout[(size_t)12*OLs + k], _mm512_castpd512_pd256(_mm512_permutexvar_pd(_mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7), z49)));
    }
    /* odd-count tail: same DAG at VEX-128, one complex per iteration */
    for (; k < count; ++k) {
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m128d z1 = _mm_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m128d z2 = _mm_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m128d z3 = _mm_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m128d z4 = _mm_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m128d z5 = _mm_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m128d z6 = _mm_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m128d z7 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)6*Ls + k)]), _mm_setr_pd(0.0, -0.0));
        const __m128d z8 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)5*Ls + k)]), _mm_setr_pd(0.0, -0.0));
        const __m128d z9 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)4*Ls + k)]), _mm_setr_pd(0.0, -0.0));
        const __m128d z10 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)3*Ls + k)]), _mm_setr_pd(0.0, -0.0));
        const __m128d z11 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)2*Ls + k)]), _mm_setr_pd(0.0, -0.0));
        const __m128d z12 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)1*Ls + k)]), _mm_setr_pd(0.0, -0.0));
        const __m128d z29 = _mm_sub_pd(z6, z7);
        const __m128d z18 = _mm_add_pd(z6, z7);
        const __m128d z27 = _mm_sub_pd(z5, z8);
        const __m128d z17 = _mm_add_pd(z5, z8);
        const __m128d z25 = _mm_sub_pd(z4, z9);
        const __m128d z16 = _mm_add_pd(z4, z9);
        const __m128d z23 = _mm_sub_pd(z3, z10);
        const __m128d z15 = _mm_add_pd(z3, z10);
        const __m128d z21 = _mm_sub_pd(z2, z11);
        const __m128d z14 = _mm_add_pd(z2, z11);
        const __m128d z19 = _mm_sub_pd(z1, z12);
        const __m128d z13 = _mm_add_pd(z1, z12);
        const __m128d z20 = _mm_xor_pd(_mm_permute_pd(z19, 0x1), _M_RE_n);
        const __m128d z37 = _mm_fmadd_pd(_mm_set1_pd(0.88545602565320991), z13, z0);
        const __m128d z38 = _mm_mul_pd(_ZW16_c, z20);
        const __m128d z51 = _mm_fmadd_pd(_mm_set1_pd(0.56806474673115592), z13, z0);
        const __m128d z52 = _mm_mul_pd(_ZW17_c, z20);
        const __m128d z65 = _mm_fmadd_pd(_mm_set1_pd(0.12053668025532301), z13, z0);
        const __m128d z66 = _mm_mul_pd(_ZW18_c, z20);
        const __m128d z79 = _mm_fnmadd_pd(_mm_set1_pd(0.35460488704253545), z13, z0);
        const __m128d z80 = _mm_mul_pd(_ZW19_c, z20);
        const __m128d z93 = _mm_fnmadd_pd(_mm_set1_pd(0.74851074817110119), z13, z0);
        const __m128d z94 = _mm_mul_pd(_ZW20_c, z20);
        const __m128d z107 = _mm_fnmadd_pd(_mm_set1_pd(0.97094181742605201), z13, z0);
        const __m128d z108 = _mm_mul_pd(_ZW21_c, z20);
        const __m128d z31 = _mm_add_pd(z0, z13);
        const __m128d z39 = _mm_fmadd_pd(_mm_set1_pd(0.56806474673115592), z14, z37);
        const __m128d z40 = _mm_fmadd_pd(_ZW22_s, _mm_permute_pd(z21, 0x1), z38);
        const __m128d z53 = _mm_fnmadd_pd(_mm_set1_pd(0.35460488704253545), z14, z51);
        const __m128d z54 = _mm_fmadd_pd(_ZW23_s, _mm_permute_pd(z21, 0x1), z52);
        const __m128d z67 = _mm_fnmadd_pd(_mm_set1_pd(0.97094181742605201), z14, z65);
        const __m128d z68 = _mm_fmadd_pd(_ZW24_s, _mm_permute_pd(z21, 0x1), z66);
        const __m128d z81 = _mm_fnmadd_pd(_mm_set1_pd(0.7485107481711013), z14, z79);
        const __m128d z82 = _mm_fnmadd_pd(_ZW25_s, _mm_permute_pd(z21, 0x1), z80);
        const __m128d z95 = _mm_fmadd_pd(_mm_set1_pd(0.1205366802553232), z14, z93);
        const __m128d z96 = _mm_fnmadd_pd(_ZW26_s, _mm_permute_pd(z21, 0x1), z94);
        const __m128d z109 = _mm_fmadd_pd(_mm_set1_pd(0.88545602565321002), z14, z107);
        const __m128d z110 = _mm_fnmadd_pd(_ZW27_s, _mm_permute_pd(z21, 0x1), z108);
        const __m128d z32 = _mm_add_pd(z31, z14);
        const __m128d z41 = _mm_fmadd_pd(_mm_set1_pd(0.12053668025532301), z15, z39);
        const __m128d z42 = _mm_fmadd_pd(_ZW26_s, _mm_permute_pd(z23, 0x1), z40);
        const __m128d z55 = _mm_fnmadd_pd(_mm_set1_pd(0.97094181742605201), z15, z53);
        const __m128d z56 = _mm_fmadd_pd(_ZW24_s, _mm_permute_pd(z23, 0x1), z54);
        const __m128d z69 = _mm_fnmadd_pd(_mm_set1_pd(0.3546048870425359), z15, z67);
        const __m128d z70 = _mm_fnmadd_pd(_ZW28_s, _mm_permute_pd(z23, 0x1), z68);
        const __m128d z83 = _mm_fmadd_pd(_mm_set1_pd(0.88545602565321002), z15, z81);
        const __m128d z84 = _mm_fnmadd_pd(_ZW27_s, _mm_permute_pd(z23, 0x1), z82);
        const __m128d z97 = _mm_fmadd_pd(_mm_set1_pd(0.56806474673115592), z15, z95);
        const __m128d z98 = _mm_fmadd_pd(_ZW22_s, _mm_permute_pd(z23, 0x1), z96);
        const __m128d z111 = _mm_fnmadd_pd(_mm_set1_pd(0.74851074817110119), z15, z109);
        const __m128d z112 = _mm_fmadd_pd(_ZW29_s, _mm_permute_pd(z23, 0x1), z110);
        const __m128d z33 = _mm_add_pd(z32, z15);
        const __m128d z43 = _mm_fnmadd_pd(_mm_set1_pd(0.35460488704253545), z16, z41);
        const __m128d z44 = _mm_fmadd_pd(_ZW23_s, _mm_permute_pd(z25, 0x1), z42);
        const __m128d z57 = _mm_fnmadd_pd(_mm_set1_pd(0.7485107481711013), z16, z55);
        const __m128d z58 = _mm_fnmadd_pd(_ZW25_s, _mm_permute_pd(z25, 0x1), z56);
        const __m128d z71 = _mm_fmadd_pd(_mm_set1_pd(0.88545602565321002), z16, z69);
        const __m128d z72 = _mm_fnmadd_pd(_ZW27_s, _mm_permute_pd(z25, 0x1), z70);
        const __m128d z85 = _mm_fmadd_pd(_mm_set1_pd(0.12053668025532301), z16, z83);
        const __m128d z86 = _mm_fmadd_pd(_ZW26_s, _mm_permute_pd(z25, 0x1), z84);
        const __m128d z99 = _mm_fnmadd_pd(_mm_set1_pd(0.97094181742605212), z16, z97);
        const __m128d z100 = _mm_fnmadd_pd(_ZW30_s, _mm_permute_pd(z25, 0x1), z98);
        const __m128d z113 = _mm_fmadd_pd(_mm_set1_pd(0.56806474673115481), z16, z111);
        const __m128d z114 = _mm_fnmadd_pd(_ZW31_s, _mm_permute_pd(z25, 0x1), z112);
        const __m128d z34 = _mm_add_pd(z33, z16);
        const __m128d z45 = _mm_fnmadd_pd(_mm_set1_pd(0.74851074817110119), z17, z43);
        const __m128d z46 = _mm_fmadd_pd(_ZW29_s, _mm_permute_pd(z27, 0x1), z44);
        const __m128d z59 = _mm_fmadd_pd(_mm_set1_pd(0.1205366802553232), z17, z57);
        const __m128d z60 = _mm_fnmadd_pd(_ZW26_s, _mm_permute_pd(z27, 0x1), z58);
        const __m128d z73 = _mm_fmadd_pd(_mm_set1_pd(0.56806474673115592), z17, z71);
        const __m128d z74 = _mm_fmadd_pd(_ZW22_s, _mm_permute_pd(z27, 0x1), z72);
        const __m128d z87 = _mm_fnmadd_pd(_mm_set1_pd(0.97094181742605212), z17, z85);
        const __m128d z88 = _mm_fnmadd_pd(_ZW30_s, _mm_permute_pd(z27, 0x1), z86);
        const __m128d z101 = _mm_fmadd_pd(_mm_set1_pd(0.88545602565321002), z17, z99);
        const __m128d z102 = _mm_fnmadd_pd(_ZW27_s, _mm_permute_pd(z27, 0x1), z100);
        const __m128d z115 = _mm_fnmadd_pd(_mm_set1_pd(0.35460488704253545), z17, z113);
        const __m128d z116 = _mm_fmadd_pd(_ZW23_s, _mm_permute_pd(z27, 0x1), z114);
        const __m128d z35 = _mm_add_pd(z34, z17);
        const __m128d z36 = _mm_add_pd(z35, z18);
        const __m128d z47 = _mm_fnmadd_pd(_mm_set1_pd(0.97094181742605201), z18, z45);
        const __m128d z48 = _mm_fmadd_pd(_ZW24_s, _mm_permute_pd(z29, 0x1), z46);
        const __m128d z49 = _mm_sub_pd(z47, z48);
        const __m128d z50 = _mm_add_pd(z47, z48);
        const __m128d z61 = _mm_fmadd_pd(_mm_set1_pd(0.88545602565321002), z18, z59);
        const __m128d z62 = _mm_fnmadd_pd(_ZW27_s, _mm_permute_pd(z29, 0x1), z60);
        const __m128d z63 = _mm_sub_pd(z61, z62);
        const __m128d z64 = _mm_add_pd(z61, z62);
        const __m128d z75 = _mm_fnmadd_pd(_mm_set1_pd(0.74851074817110119), z18, z73);
        const __m128d z76 = _mm_fmadd_pd(_ZW29_s, _mm_permute_pd(z29, 0x1), z74);
        const __m128d z77 = _mm_sub_pd(z75, z76);
        const __m128d z78 = _mm_add_pd(z75, z76);
        const __m128d z89 = _mm_fmadd_pd(_mm_set1_pd(0.56806474673115481), z18, z87);
        const __m128d z90 = _mm_fnmadd_pd(_ZW31_s, _mm_permute_pd(z29, 0x1), z88);
        const __m128d z91 = _mm_sub_pd(z89, z90);
        const __m128d z92 = _mm_add_pd(z89, z90);
        const __m128d z103 = _mm_fnmadd_pd(_mm_set1_pd(0.35460488704253545), z18, z101);
        const __m128d z104 = _mm_fmadd_pd(_ZW23_s, _mm_permute_pd(z29, 0x1), z102);
        const __m128d z105 = _mm_sub_pd(z103, z104);
        const __m128d z106 = _mm_add_pd(z103, z104);
        const __m128d z117 = _mm_fmadd_pd(_mm_set1_pd(0.1205366802553232), z18, z115);
        const __m128d z118 = _mm_fnmadd_pd(_ZW26_s, _mm_permute_pd(z29, 0x1), z116);
        const __m128d z119 = _mm_sub_pd(z117, z118);
        const __m128d z120 = _mm_add_pd(z117, z118);
        _mm_store_sd(&zout[(size_t)0*OLs + k], z36);
        _mm_store_sd(&zout[(size_t)1*OLs + k], z50);
        _mm_store_sd(&zout[(size_t)2*OLs + k], z64);
        _mm_store_sd(&zout[(size_t)3*OLs + k], z78);
        _mm_store_sd(&zout[(size_t)4*OLs + k], z92);
        _mm_store_sd(&zout[(size_t)5*OLs + k], z106);
        _mm_store_sd(&zout[(size_t)6*OLs + k], z120);
        _mm_store_sd(&zout[(size_t)7*OLs + k], z119);
        _mm_store_sd(&zout[(size_t)8*OLs + k], z105);
        _mm_store_sd(&zout[(size_t)9*OLs + k], z91);
        _mm_store_sd(&zout[(size_t)10*OLs + k], z77);
        _mm_store_sd(&zout[(size_t)11*OLs + k], z63);
        _mm_store_sd(&zout[(size_t)12*OLs + k], z49);
    }
}
