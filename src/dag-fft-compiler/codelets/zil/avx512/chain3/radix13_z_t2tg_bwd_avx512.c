/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix13_z_t2tg_bwd_avx512 - a 13-point backward DFT with twiddles, stored transposed with its
 * outputs a stride apart.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns k: the backward DFT of the 13 legs zin[2*(l*Ls + k)] is taken,
 *   and then output p, for p = 1..12, is multiplied by its twiddle. Output p of column k goes to
 *   zout[2*(k*OLs + p*OGs)]. The outputs of one column stand OGs apart: this is a middle stage of
 *   a backward chain, and the next stage reads its legs at that stride. The backward DFT is not
 *   normalized.
 *   tw_re is a stream of twiddle records, one set for each group of 4 columns: for each leg 1..12
 *   one record of 16 values, the cosines of the columns, each twice, and then their sines with
 *   alternating sign, [c c ..][-s +s ..]. A set is 192 values, and the kernel reads the set of
 *   its group of columns. A twiddle costs one fused multiply-add and one swap of the real and the
 *   imaginary parts. The caller passes the conjugated table: the conjugation is in the table, not
 *   in the kernel. tw_im is not used.
 *   Any count of at least 1. The main loop takes 4 columns for each iteration; what it leaves:
 *   one column at a time in 128-bit vectors.
 *
 * Figures, one iteration of the main loop: 4 columns
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             127: 30 add/sub, 18 mul, 78 fused multiply-add, 1 sign flip
 *   shuffles               82
 *   loads / stores         37 / 52
 *   values alive at once   24 at most, in the order written
 *   stack, GCC 16.2 -O3    18 stores, 18 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 13 --cil-t2 --cil-turnst-gs --cil-bwd --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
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
void radix13_z_t2tg_bwd_avx512(
    const double * __restrict__ zin,
    const double * __restrict__ zin_unused,
    double       * __restrict__ zout,
    double       * __restrict__ zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im; (void)Gs;
    size_t k = 0;
    for (; k + 4 <= count; k += 4) {
        const double *twp = tw_re + (k / 4) * (size_t)192;
        const __m512d z0 = _mm512_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m512d z1 = _mm512_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m512d z2 = _mm512_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m512d z3 = _mm512_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m512d z4 = _mm512_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m512d z5 = _mm512_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m512d z6 = _mm512_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m512d z7 = _mm512_loadu_pd(&zin[2*((size_t)7*Ls + k)]);
        const __m512d z8 = _mm512_loadu_pd(&zin[2*((size_t)8*Ls + k)]);
        const __m512d z9 = _mm512_loadu_pd(&zin[2*((size_t)9*Ls + k)]);
        const __m512d z10 = _mm512_loadu_pd(&zin[2*((size_t)10*Ls + k)]);
        const __m512d z11 = _mm512_loadu_pd(&zin[2*((size_t)11*Ls + k)]);
        const __m512d z12 = _mm512_loadu_pd(&zin[2*((size_t)12*Ls + k)]);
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
        const __m512d z31 = _mm512_add_pd(z0, z13);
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
        const __m512d z32 = _mm512_add_pd(z31, z14);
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
        const __m512d z33 = _mm512_add_pd(z32, z15);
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
        const __m512d z34 = _mm512_add_pd(z33, z16);
        const __m512d z47 = _mm512_fnmadd_pd(_mm512_set1_pd(0.97094181742605201), z18, z45);
        const __m512d z48 = _mm512_fmadd_pd(_ZW8_s, _mm512_permute_pd(z29, 0x55), z46);
        const __m512d z61 = _mm512_fmadd_pd(_mm512_set1_pd(0.88545602565321002), z18, z59);
        const __m512d z62 = _mm512_fnmadd_pd(_ZW11_s, _mm512_permute_pd(z29, 0x55), z60);
        const __m512d z75 = _mm512_fnmadd_pd(_mm512_set1_pd(0.74851074817110119), z18, z73);
        const __m512d z76 = _mm512_fmadd_pd(_ZW13_s, _mm512_permute_pd(z29, 0x55), z74);
        const __m512d z89 = _mm512_fmadd_pd(_mm512_set1_pd(0.56806474673115481), z18, z87);
        const __m512d z90 = _mm512_fnmadd_pd(_ZW15_s, _mm512_permute_pd(z29, 0x55), z88);
        const __m512d z103 = _mm512_fnmadd_pd(_mm512_set1_pd(0.35460488704253545), z18, z101);
        const __m512d z104 = _mm512_fmadd_pd(_ZW7_s, _mm512_permute_pd(z29, 0x55), z102);
        const __m512d z117 = _mm512_fmadd_pd(_mm512_set1_pd(0.1205366802553232), z18, z115);
        const __m512d z118 = _mm512_fnmadd_pd(_ZW10_s, _mm512_permute_pd(z29, 0x55), z116);
        const __m512d z35 = _mm512_add_pd(z34, z17);
        const __m512d z36 = _mm512_add_pd(z35, z18);
        const __m512d z49 = _mm512_sub_pd(z47, z48);
        const __m512d z132 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[176]), z49, _mm512_mul_pd(_mm512_loadu_pd(&twp[184]), _mm512_permute_pd(z49, 0x55)));
        const __m512d z50 = _mm512_add_pd(z47, z48);
        const __m512d z121 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[0]), z50, _mm512_mul_pd(_mm512_loadu_pd(&twp[8]), _mm512_permute_pd(z50, 0x55)));
        const __m512d z63 = _mm512_sub_pd(z61, z62);
        const __m512d z131 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[160]), z63, _mm512_mul_pd(_mm512_loadu_pd(&twp[168]), _mm512_permute_pd(z63, 0x55)));
        const __m512d z64 = _mm512_add_pd(z61, z62);
        const __m512d z122 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[16]), z64, _mm512_mul_pd(_mm512_loadu_pd(&twp[24]), _mm512_permute_pd(z64, 0x55)));
        const __m512d z77 = _mm512_sub_pd(z75, z76);
        const __m512d z130 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[144]), z77, _mm512_mul_pd(_mm512_loadu_pd(&twp[152]), _mm512_permute_pd(z77, 0x55)));
        const __m512d z78 = _mm512_add_pd(z75, z76);
        const __m512d z123 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[32]), z78, _mm512_mul_pd(_mm512_loadu_pd(&twp[40]), _mm512_permute_pd(z78, 0x55)));
        const __m512d z91 = _mm512_sub_pd(z89, z90);
        const __m512d z129 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[128]), z91, _mm512_mul_pd(_mm512_loadu_pd(&twp[136]), _mm512_permute_pd(z91, 0x55)));
        const __m512d z92 = _mm512_add_pd(z89, z90);
        const __m512d z124 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[48]), z92, _mm512_mul_pd(_mm512_loadu_pd(&twp[56]), _mm512_permute_pd(z92, 0x55)));
        const __m512d z105 = _mm512_sub_pd(z103, z104);
        const __m512d z128 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[112]), z105, _mm512_mul_pd(_mm512_loadu_pd(&twp[120]), _mm512_permute_pd(z105, 0x55)));
        const __m512d z106 = _mm512_add_pd(z103, z104);
        const __m512d z125 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[64]), z106, _mm512_mul_pd(_mm512_loadu_pd(&twp[72]), _mm512_permute_pd(z106, 0x55)));
        const __m512d z119 = _mm512_sub_pd(z117, z118);
        const __m512d z127 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[96]), z119, _mm512_mul_pd(_mm512_loadu_pd(&twp[104]), _mm512_permute_pd(z119, 0x55)));
        const __m512d z120 = _mm512_add_pd(z117, z118);
        const __m512d z126 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[80]), z120, _mm512_mul_pd(_mm512_loadu_pd(&twp[88]), _mm512_permute_pd(z120, 0x55)));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)0*OGs)], _mm512_castpd512_pd128(z36));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)0*OGs)], _mm512_extractf64x2_pd(z36, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + (size_t)0*OGs)], _mm512_extractf64x2_pd(z36, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + (size_t)0*OGs)], _mm512_extractf64x2_pd(z36, 3));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)1*OGs)], _mm512_castpd512_pd128(z121));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)1*OGs)], _mm512_extractf64x2_pd(z121, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + (size_t)1*OGs)], _mm512_extractf64x2_pd(z121, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + (size_t)1*OGs)], _mm512_extractf64x2_pd(z121, 3));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)2*OGs)], _mm512_castpd512_pd128(z122));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)2*OGs)], _mm512_extractf64x2_pd(z122, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + (size_t)2*OGs)], _mm512_extractf64x2_pd(z122, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + (size_t)2*OGs)], _mm512_extractf64x2_pd(z122, 3));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)3*OGs)], _mm512_castpd512_pd128(z123));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)3*OGs)], _mm512_extractf64x2_pd(z123, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + (size_t)3*OGs)], _mm512_extractf64x2_pd(z123, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + (size_t)3*OGs)], _mm512_extractf64x2_pd(z123, 3));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)4*OGs)], _mm512_castpd512_pd128(z124));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)4*OGs)], _mm512_extractf64x2_pd(z124, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + (size_t)4*OGs)], _mm512_extractf64x2_pd(z124, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + (size_t)4*OGs)], _mm512_extractf64x2_pd(z124, 3));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)5*OGs)], _mm512_castpd512_pd128(z125));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)5*OGs)], _mm512_extractf64x2_pd(z125, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + (size_t)5*OGs)], _mm512_extractf64x2_pd(z125, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + (size_t)5*OGs)], _mm512_extractf64x2_pd(z125, 3));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)6*OGs)], _mm512_castpd512_pd128(z126));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)6*OGs)], _mm512_extractf64x2_pd(z126, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + (size_t)6*OGs)], _mm512_extractf64x2_pd(z126, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + (size_t)6*OGs)], _mm512_extractf64x2_pd(z126, 3));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)7*OGs)], _mm512_castpd512_pd128(z127));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)7*OGs)], _mm512_extractf64x2_pd(z127, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + (size_t)7*OGs)], _mm512_extractf64x2_pd(z127, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + (size_t)7*OGs)], _mm512_extractf64x2_pd(z127, 3));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)8*OGs)], _mm512_castpd512_pd128(z128));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)8*OGs)], _mm512_extractf64x2_pd(z128, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + (size_t)8*OGs)], _mm512_extractf64x2_pd(z128, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + (size_t)8*OGs)], _mm512_extractf64x2_pd(z128, 3));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)9*OGs)], _mm512_castpd512_pd128(z129));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)9*OGs)], _mm512_extractf64x2_pd(z129, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + (size_t)9*OGs)], _mm512_extractf64x2_pd(z129, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + (size_t)9*OGs)], _mm512_extractf64x2_pd(z129, 3));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)10*OGs)], _mm512_castpd512_pd128(z130));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)10*OGs)], _mm512_extractf64x2_pd(z130, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + (size_t)10*OGs)], _mm512_extractf64x2_pd(z130, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + (size_t)10*OGs)], _mm512_extractf64x2_pd(z130, 3));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)11*OGs)], _mm512_castpd512_pd128(z131));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)11*OGs)], _mm512_extractf64x2_pd(z131, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + (size_t)11*OGs)], _mm512_extractf64x2_pd(z131, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + (size_t)11*OGs)], _mm512_extractf64x2_pd(z131, 3));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)12*OGs)], _mm512_castpd512_pd128(z132));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)12*OGs)], _mm512_extractf64x2_pd(z132, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + (size_t)12*OGs)], _mm512_extractf64x2_pd(z132, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + (size_t)12*OGs)], _mm512_extractf64x2_pd(z132, 3));
    }
    /* odd-count tail: same DAG at VEX-128, one complex per iteration */
    for (; k < count; ++k) {
        const double *twp = tw_re + (k / 4) * (size_t)192 + 2 * (k % 4);
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m128d z1 = _mm_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m128d z2 = _mm_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m128d z3 = _mm_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m128d z4 = _mm_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m128d z5 = _mm_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m128d z6 = _mm_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m128d z7 = _mm_loadu_pd(&zin[2*((size_t)7*Ls + k)]);
        const __m128d z8 = _mm_loadu_pd(&zin[2*((size_t)8*Ls + k)]);
        const __m128d z9 = _mm_loadu_pd(&zin[2*((size_t)9*Ls + k)]);
        const __m128d z10 = _mm_loadu_pd(&zin[2*((size_t)10*Ls + k)]);
        const __m128d z11 = _mm_loadu_pd(&zin[2*((size_t)11*Ls + k)]);
        const __m128d z12 = _mm_loadu_pd(&zin[2*((size_t)12*Ls + k)]);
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
        const __m128d z31 = _mm_add_pd(z0, z13);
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
        const __m128d z32 = _mm_add_pd(z31, z14);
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
        const __m128d z33 = _mm_add_pd(z32, z15);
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
        const __m128d z34 = _mm_add_pd(z33, z16);
        const __m128d z47 = _mm_fnmadd_pd(_mm_set1_pd(0.97094181742605201), z18, z45);
        const __m128d z48 = _mm_fmadd_pd(_ZW24_s, _mm_permute_pd(z29, 0x1), z46);
        const __m128d z61 = _mm_fmadd_pd(_mm_set1_pd(0.88545602565321002), z18, z59);
        const __m128d z62 = _mm_fnmadd_pd(_ZW27_s, _mm_permute_pd(z29, 0x1), z60);
        const __m128d z75 = _mm_fnmadd_pd(_mm_set1_pd(0.74851074817110119), z18, z73);
        const __m128d z76 = _mm_fmadd_pd(_ZW29_s, _mm_permute_pd(z29, 0x1), z74);
        const __m128d z89 = _mm_fmadd_pd(_mm_set1_pd(0.56806474673115481), z18, z87);
        const __m128d z90 = _mm_fnmadd_pd(_ZW31_s, _mm_permute_pd(z29, 0x1), z88);
        const __m128d z103 = _mm_fnmadd_pd(_mm_set1_pd(0.35460488704253545), z18, z101);
        const __m128d z104 = _mm_fmadd_pd(_ZW23_s, _mm_permute_pd(z29, 0x1), z102);
        const __m128d z117 = _mm_fmadd_pd(_mm_set1_pd(0.1205366802553232), z18, z115);
        const __m128d z118 = _mm_fnmadd_pd(_ZW26_s, _mm_permute_pd(z29, 0x1), z116);
        const __m128d z35 = _mm_add_pd(z34, z17);
        const __m128d z36 = _mm_add_pd(z35, z18);
        const __m128d z49 = _mm_sub_pd(z47, z48);
        const __m128d z132 = _mm_fmadd_pd(_mm_loadu_pd(&twp[176]), z49, _mm_mul_pd(_mm_loadu_pd(&twp[184]), _mm_permute_pd(z49, 0x1)));
        const __m128d z50 = _mm_add_pd(z47, z48);
        const __m128d z121 = _mm_fmadd_pd(_mm_loadu_pd(&twp[0]), z50, _mm_mul_pd(_mm_loadu_pd(&twp[8]), _mm_permute_pd(z50, 0x1)));
        const __m128d z63 = _mm_sub_pd(z61, z62);
        const __m128d z131 = _mm_fmadd_pd(_mm_loadu_pd(&twp[160]), z63, _mm_mul_pd(_mm_loadu_pd(&twp[168]), _mm_permute_pd(z63, 0x1)));
        const __m128d z64 = _mm_add_pd(z61, z62);
        const __m128d z122 = _mm_fmadd_pd(_mm_loadu_pd(&twp[16]), z64, _mm_mul_pd(_mm_loadu_pd(&twp[24]), _mm_permute_pd(z64, 0x1)));
        const __m128d z77 = _mm_sub_pd(z75, z76);
        const __m128d z130 = _mm_fmadd_pd(_mm_loadu_pd(&twp[144]), z77, _mm_mul_pd(_mm_loadu_pd(&twp[152]), _mm_permute_pd(z77, 0x1)));
        const __m128d z78 = _mm_add_pd(z75, z76);
        const __m128d z123 = _mm_fmadd_pd(_mm_loadu_pd(&twp[32]), z78, _mm_mul_pd(_mm_loadu_pd(&twp[40]), _mm_permute_pd(z78, 0x1)));
        const __m128d z91 = _mm_sub_pd(z89, z90);
        const __m128d z129 = _mm_fmadd_pd(_mm_loadu_pd(&twp[128]), z91, _mm_mul_pd(_mm_loadu_pd(&twp[136]), _mm_permute_pd(z91, 0x1)));
        const __m128d z92 = _mm_add_pd(z89, z90);
        const __m128d z124 = _mm_fmadd_pd(_mm_loadu_pd(&twp[48]), z92, _mm_mul_pd(_mm_loadu_pd(&twp[56]), _mm_permute_pd(z92, 0x1)));
        const __m128d z105 = _mm_sub_pd(z103, z104);
        const __m128d z128 = _mm_fmadd_pd(_mm_loadu_pd(&twp[112]), z105, _mm_mul_pd(_mm_loadu_pd(&twp[120]), _mm_permute_pd(z105, 0x1)));
        const __m128d z106 = _mm_add_pd(z103, z104);
        const __m128d z125 = _mm_fmadd_pd(_mm_loadu_pd(&twp[64]), z106, _mm_mul_pd(_mm_loadu_pd(&twp[72]), _mm_permute_pd(z106, 0x1)));
        const __m128d z119 = _mm_sub_pd(z117, z118);
        const __m128d z127 = _mm_fmadd_pd(_mm_loadu_pd(&twp[96]), z119, _mm_mul_pd(_mm_loadu_pd(&twp[104]), _mm_permute_pd(z119, 0x1)));
        const __m128d z120 = _mm_add_pd(z117, z118);
        const __m128d z126 = _mm_fmadd_pd(_mm_loadu_pd(&twp[80]), z120, _mm_mul_pd(_mm_loadu_pd(&twp[88]), _mm_permute_pd(z120, 0x1)));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)0*OGs)], z36);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)1*OGs)], z121);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)2*OGs)], z122);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)3*OGs)], z123);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)4*OGs)], z124);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)5*OGs)], z125);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)6*OGs)], z126);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)7*OGs)], z127);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)8*OGs)], z128);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)9*OGs)], z129);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)10*OGs)], z130);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)11*OGs)], z131);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)12*OGs)], z132);
    }
}
