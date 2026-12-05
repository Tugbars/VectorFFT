/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix16_z_r2z_bwd_avx512 - the backward DFT from a packed half spectrum to 16 real points down
 * each column.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns k: the input is the half spectrum of the column, stored turned:
 *   slot p is at zin[2*(p*Ls + k)], and slot 0 holds the two real bins X[0] and X[8] as one pair.
 *   The backward real DFT gives the 16 real values zout[l*OLs + k], l = 0..15 (real numbers, so
 *   no factor 2 in the address). Not normalized: forward and then backward gives 16 times the
 *   input.
 *   No twiddle table: tw_re, tw_im, Gs and OGs are not used.
 *   `count` is a multiple of 2. The main loop takes 8 columns for each iteration, then four at
 *   256 bits; two columns that are left run in 128-bit vectors.
 *
 * Figures, one iteration of the main loop: 8 real columns
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             91: 50 add/sub, 24 mul, 10 fused multiply-add, 7 sign flips
 *   shuffles               32
 *   loads / stores         16 / 16
 *   values alive at once   22 at most, in the order written
 *   stack, GCC 16.2 -O3    7 stores, 5 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 16 --cil-r2z --cil-bwd --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m512d _ZW0_c = { 2, 2, 2, 2, 2, 2, 2, 2 };
static const __m512d _ZW0_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m512d _ZW1_c = { 0.38268343236508984, 0.38268343236508984, 0.38268343236508984, 0.38268343236508984, 0.38268343236508984, 0.38268343236508984, 0.38268343236508984, 0.38268343236508984 };
static const __m512d _ZW1_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m128d _ZW10_c = { 0.70710678118654757, 0.70710678118654757 };
static const __m128d _ZW10_s = { -0, 0 };
static const __m128d _ZW11_c = { 0.92387953251128674, 0.92387953251128674 };
static const __m128d _ZW11_s = { -0, 0 };
static const __m512d _ZW2_c = { 0.70710678118654757, 0.70710678118654757, 0.70710678118654757, 0.70710678118654757, 0.70710678118654757, 0.70710678118654757, 0.70710678118654757, 0.70710678118654757 };
static const __m512d _ZW2_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m512d _ZW3_c = { 0.92387953251128674, 0.92387953251128674, 0.92387953251128674, 0.92387953251128674, 0.92387953251128674, 0.92387953251128674, 0.92387953251128674, 0.92387953251128674 };
static const __m512d _ZW3_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m256d _ZW4_c = { 2, 2, 2, 2 };
static const __m256d _ZW4_s = { -0, 0, -0, 0 };
static const __m256d _ZW5_c = { 0.38268343236508984, 0.38268343236508984, 0.38268343236508984, 0.38268343236508984 };
static const __m256d _ZW5_s = { -0, 0, -0, 0 };
static const __m256d _ZW6_c = { 0.70710678118654757, 0.70710678118654757, 0.70710678118654757, 0.70710678118654757 };
static const __m256d _ZW6_s = { -0, 0, -0, 0 };
static const __m256d _ZW7_c = { 0.92387953251128674, 0.92387953251128674, 0.92387953251128674, 0.92387953251128674 };
static const __m256d _ZW7_s = { -0, 0, -0, 0 };
static const __m128d _ZW8_c = { 2, 2 };
static const __m128d _ZW8_s = { -0, 0 };
static const __m128d _ZW9_c = { 0.38268343236508984, 0.38268343236508984 };
static const __m128d _ZW9_s = { -0, 0 };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix16_z_r2z_bwd_avx512(
    const double * __restrict__ zin,
    const double * __restrict__ zin_unused,
    double       * __restrict__ zout,
    double       * __restrict__ zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_re; (void)tw_im; (void)Gs; (void)OGs;
    size_t k = 0;
    for (; k + 8 <= count; k += 8) {
        { /* eight real columns */
        const __m512d z0 = _mm512_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m512d z1 = _mm512_loadu_pd(&zin[2*((size_t)0*Ls + k + 4)]);
        const __m512d z6 = _mm512_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m512d z7 = _mm512_loadu_pd(&zin[2*((size_t)1*Ls + k + 4)]);
        const __m512d z12 = _mm512_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m512d z13 = _mm512_loadu_pd(&zin[2*((size_t)2*Ls + k + 4)]);
        const __m512d z18 = _mm512_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m512d z19 = _mm512_loadu_pd(&zin[2*((size_t)3*Ls + k + 4)]);
        const __m512d z24 = _mm512_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m512d z25 = _mm512_loadu_pd(&zin[2*((size_t)4*Ls + k + 4)]);
        const __m512d z30 = _mm512_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m512d z31 = _mm512_loadu_pd(&zin[2*((size_t)5*Ls + k + 4)]);
        const __m512d z36 = _mm512_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m512d z37 = _mm512_loadu_pd(&zin[2*((size_t)6*Ls + k + 4)]);
        const __m512d z42 = _mm512_loadu_pd(&zin[2*((size_t)7*Ls + k)]);
        const __m512d z43 = _mm512_loadu_pd(&zin[2*((size_t)7*Ls + k + 4)]);
        const __m512d z2 = _mm512_shuffle_f64x2(z0, z1, 0x88);
        const __m512d z3 = _mm512_shuffle_f64x2(z0, z1, 0xDD);
        const __m512d z4 = _mm512_unpackhi_pd(z2, z3);
        const __m512d z5 = _mm512_unpacklo_pd(z2, z3);
        const __m512d z48 = _mm512_add_pd(z5, z4);
        const __m512d z49 = _mm512_sub_pd(z5, z4);
        const __m512d z8 = _mm512_shuffle_f64x2(z6, z7, 0x88);
        const __m512d z9 = _mm512_shuffle_f64x2(z6, z7, 0xDD);
        const __m512d z10 = _mm512_unpackhi_pd(z8, z9);
        const __m512d z11 = _mm512_unpacklo_pd(z8, z9);
        const __m512d z14 = _mm512_shuffle_f64x2(z12, z13, 0x88);
        const __m512d z15 = _mm512_shuffle_f64x2(z12, z13, 0xDD);
        const __m512d z16 = _mm512_unpackhi_pd(z14, z15);
        const __m512d z17 = _mm512_unpacklo_pd(z14, z15);
        const __m512d z20 = _mm512_shuffle_f64x2(z18, z19, 0x88);
        const __m512d z21 = _mm512_shuffle_f64x2(z18, z19, 0xDD);
        const __m512d z22 = _mm512_unpackhi_pd(z20, z21);
        const __m512d z23 = _mm512_unpacklo_pd(z20, z21);
        const __m512d z26 = _mm512_shuffle_f64x2(z24, z25, 0x88);
        const __m512d z27 = _mm512_shuffle_f64x2(z24, z25, 0xDD);
        const __m512d z28 = _mm512_unpackhi_pd(z26, z27);
        const __m512d z29 = _mm512_unpacklo_pd(z26, z27);
        const __m512d z74 = _mm512_mul_pd(_ZW0_c, z28);
        const __m512d z75 = _mm512_mul_pd(_ZW0_c, z29);
        const __m512d z76 = _mm512_xor_pd(z74, _mm512_set1_pd(-0.0));
        const __m512d z77 = _mm512_add_pd(z48, z75);
        const __m512d z78 = _mm512_sub_pd(z48, z75);
        const __m512d z108 = _mm512_add_pd(z49, z76);
        const __m512d z109 = _mm512_sub_pd(z49, z76);
        const __m512d z32 = _mm512_shuffle_f64x2(z30, z31, 0x88);
        const __m512d z33 = _mm512_shuffle_f64x2(z30, z31, 0xDD);
        const __m512d z34 = _mm512_unpackhi_pd(z32, z33);
        const __m512d z35 = _mm512_unpacklo_pd(z32, z33);
        const __m512d z69 = _mm512_add_pd(z22, z34);
        const __m512d z68 = _mm512_sub_pd(z23, z35);
        const __m512d z70 = _mm512_mul_pd(_ZW1_c, z69);
        const __m512d z67 = _mm512_sub_pd(z22, z34);
        const __m512d z72 = _mm512_mul_pd(_ZW1_c, z68);
        const __m512d z71 = _mm512_fmadd_pd(_mm512_set1_pd(0.92387953251128674), z68, z70);
        const __m512d z66 = _mm512_add_pd(z23, z35);
        const __m512d z73 = _mm512_fmadd_pd(_mm512_set1_pd(-0.92387953251128674), z69, z72);
        const __m512d z38 = _mm512_shuffle_f64x2(z36, z37, 0x88);
        const __m512d z39 = _mm512_shuffle_f64x2(z36, z37, 0xDD);
        const __m512d z40 = _mm512_unpackhi_pd(z38, z39);
        const __m512d z41 = _mm512_unpacklo_pd(z38, z39);
        const __m512d z61 = _mm512_add_pd(z16, z40);
        const __m512d z60 = _mm512_sub_pd(z17, z41);
        const __m512d z62 = _mm512_mul_pd(_ZW2_c, z61);
        const __m512d z59 = _mm512_sub_pd(z16, z40);
        const __m512d z64 = _mm512_mul_pd(_ZW2_c, z60);
        const __m512d z63 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654746), z60, z62);
        const __m512d z58 = _mm512_add_pd(z17, z41);
        const __m512d z87 = _mm512_mul_pd(_ZW0_c, z59);
        const __m512d z65 = _mm512_fmadd_pd(_mm512_set1_pd(-0.70710678118654746), z61, z64);
        const __m512d z118 = _mm512_mul_pd(_ZW0_c, z63);
        const __m512d z88 = _mm512_mul_pd(_ZW0_c, z58);
        const __m512d z89 = _mm512_xor_pd(z87, _mm512_set1_pd(-0.0));
        const __m512d z119 = _mm512_mul_pd(_ZW0_c, z65);
        const __m512d z120 = _mm512_xor_pd(z118, _mm512_set1_pd(-0.0));
        const __m512d z90 = _mm512_add_pd(z77, z88);
        const __m512d z91 = _mm512_sub_pd(z77, z88);
        const __m512d z99 = _mm512_add_pd(z78, z89);
        const __m512d z100 = _mm512_sub_pd(z78, z89);
        const __m512d z121 = _mm512_add_pd(z108, z119);
        const __m512d z122 = _mm512_sub_pd(z108, z119);
        const __m512d z130 = _mm512_add_pd(z109, z120);
        const __m512d z131 = _mm512_sub_pd(z109, z120);
        const __m512d z44 = _mm512_shuffle_f64x2(z42, z43, 0x88);
        const __m512d z45 = _mm512_shuffle_f64x2(z42, z43, 0xDD);
        const __m512d z46 = _mm512_unpackhi_pd(z44, z45);
        const __m512d z47 = _mm512_unpacklo_pd(z44, z45);
        const __m512d z53 = _mm512_add_pd(z10, z46);
        const __m512d z52 = _mm512_sub_pd(z11, z47);
        const __m512d z54 = _mm512_mul_pd(_ZW3_c, z53);
        const __m512d z51 = _mm512_sub_pd(z10, z46);
        const __m512d z56 = _mm512_mul_pd(_ZW3_c, z52);
        const __m512d z55 = _mm512_fmadd_pd(_mm512_set1_pd(0.38268343236508978), z52, z54);
        const __m512d z50 = _mm512_add_pd(z11, z47);
        const __m512d z57 = _mm512_fmadd_pd(_mm512_set1_pd(-0.38268343236508978), z53, z56);
        const __m512d z82 = _mm512_add_pd(z51, z67);
        const __m512d z113 = _mm512_add_pd(z55, z71);
        const __m512d z81 = _mm512_sub_pd(z50, z66);
        const __m512d z83 = _mm512_mul_pd(_ZW2_c, z82);
        const __m512d z112 = _mm512_sub_pd(z57, z73);
        const __m512d z114 = _mm512_mul_pd(_ZW2_c, z113);
        const __m512d z80 = _mm512_sub_pd(z51, z67);
        const __m512d z85 = _mm512_mul_pd(_ZW2_c, z81);
        const __m512d z84 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654746), z81, z83);
        const __m512d z111 = _mm512_sub_pd(z55, z71);
        const __m512d z116 = _mm512_mul_pd(_ZW2_c, z112);
        const __m512d z115 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654746), z112, z114);
        const __m512d z79 = _mm512_add_pd(z50, z66);
        const __m512d z92 = _mm512_mul_pd(_ZW0_c, z80);
        const __m512d z86 = _mm512_fmadd_pd(_mm512_set1_pd(-0.70710678118654746), z82, z85);
        const __m512d z101 = _mm512_mul_pd(_ZW0_c, z84);
        const __m512d z110 = _mm512_add_pd(z57, z73);
        const __m512d z123 = _mm512_mul_pd(_ZW0_c, z111);
        const __m512d z117 = _mm512_fmadd_pd(_mm512_set1_pd(-0.70710678118654746), z113, z116);
        const __m512d z132 = _mm512_mul_pd(_ZW0_c, z115);
        const __m512d z93 = _mm512_mul_pd(_ZW0_c, z79);
        const __m512d z95 = _mm512_sub_pd(z90, z93);
        const __m512d z96 = _mm512_add_pd(z90, z93);
        const __m512d z94 = _mm512_xor_pd(z92, _mm512_set1_pd(-0.0));
        const __m512d z97 = _mm512_sub_pd(z91, z94);
        const __m512d z98 = _mm512_add_pd(z91, z94);
        const __m512d z102 = _mm512_mul_pd(_ZW0_c, z86);
        const __m512d z104 = _mm512_sub_pd(z99, z102);
        const __m512d z105 = _mm512_add_pd(z99, z102);
        const __m512d z103 = _mm512_xor_pd(z101, _mm512_set1_pd(-0.0));
        const __m512d z106 = _mm512_sub_pd(z100, z103);
        const __m512d z107 = _mm512_add_pd(z100, z103);
        const __m512d z124 = _mm512_mul_pd(_ZW0_c, z110);
        const __m512d z126 = _mm512_sub_pd(z121, z124);
        const __m512d z127 = _mm512_add_pd(z121, z124);
        const __m512d z125 = _mm512_xor_pd(z123, _mm512_set1_pd(-0.0));
        const __m512d z128 = _mm512_sub_pd(z122, z125);
        const __m512d z129 = _mm512_add_pd(z122, z125);
        const __m512d z133 = _mm512_mul_pd(_ZW0_c, z117);
        const __m512d z135 = _mm512_sub_pd(z130, z133);
        const __m512d z136 = _mm512_add_pd(z130, z133);
        const __m512d z134 = _mm512_xor_pd(z132, _mm512_set1_pd(-0.0));
        const __m512d z137 = _mm512_sub_pd(z131, z134);
        const __m512d z138 = _mm512_add_pd(z131, z134);
        _mm512_storeu_pd(&zout[(size_t)0*OLs + k], z96);
        _mm512_storeu_pd(&zout[(size_t)1*OLs + k], z127);
        _mm512_storeu_pd(&zout[(size_t)2*OLs + k], z105);
        _mm512_storeu_pd(&zout[(size_t)3*OLs + k], z136);
        _mm512_storeu_pd(&zout[(size_t)4*OLs + k], z98);
        _mm512_storeu_pd(&zout[(size_t)5*OLs + k], z129);
        _mm512_storeu_pd(&zout[(size_t)6*OLs + k], z107);
        _mm512_storeu_pd(&zout[(size_t)7*OLs + k], z138);
        _mm512_storeu_pd(&zout[(size_t)8*OLs + k], z95);
        _mm512_storeu_pd(&zout[(size_t)9*OLs + k], z126);
        _mm512_storeu_pd(&zout[(size_t)10*OLs + k], z104);
        _mm512_storeu_pd(&zout[(size_t)11*OLs + k], z135);
        _mm512_storeu_pd(&zout[(size_t)12*OLs + k], z97);
        _mm512_storeu_pd(&zout[(size_t)13*OLs + k], z128);
        _mm512_storeu_pd(&zout[(size_t)14*OLs + k], z106);
        _mm512_storeu_pd(&zout[(size_t)15*OLs + k], z137);
        }
    }
    if (k + 4 <= count) {  /* four columns at 256 bits */
        { /* four real columns at 256 bits */
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)0*Ls + k + 2)]);
        const __m256d z6 = _mm256_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m256d z7 = _mm256_loadu_pd(&zin[2*((size_t)1*Ls + k + 2)]);
        const __m256d z12 = _mm256_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m256d z13 = _mm256_loadu_pd(&zin[2*((size_t)2*Ls + k + 2)]);
        const __m256d z18 = _mm256_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m256d z19 = _mm256_loadu_pd(&zin[2*((size_t)3*Ls + k + 2)]);
        const __m256d z24 = _mm256_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m256d z25 = _mm256_loadu_pd(&zin[2*((size_t)4*Ls + k + 2)]);
        const __m256d z30 = _mm256_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m256d z31 = _mm256_loadu_pd(&zin[2*((size_t)5*Ls + k + 2)]);
        const __m256d z36 = _mm256_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m256d z37 = _mm256_loadu_pd(&zin[2*((size_t)6*Ls + k + 2)]);
        const __m256d z42 = _mm256_loadu_pd(&zin[2*((size_t)7*Ls + k)]);
        const __m256d z43 = _mm256_loadu_pd(&zin[2*((size_t)7*Ls + k + 2)]);
        const __m256d z2 = _mm256_permute2f128_pd(z0, z1, 0x20);
        const __m256d z3 = _mm256_permute2f128_pd(z0, z1, 0x31);
        const __m256d z4 = _mm256_unpackhi_pd(z2, z3);
        const __m256d z5 = _mm256_unpacklo_pd(z2, z3);
        const __m256d z48 = _mm256_add_pd(z5, z4);
        const __m256d z49 = _mm256_sub_pd(z5, z4);
        const __m256d z8 = _mm256_permute2f128_pd(z6, z7, 0x20);
        const __m256d z9 = _mm256_permute2f128_pd(z6, z7, 0x31);
        const __m256d z10 = _mm256_unpackhi_pd(z8, z9);
        const __m256d z11 = _mm256_unpacklo_pd(z8, z9);
        const __m256d z14 = _mm256_permute2f128_pd(z12, z13, 0x20);
        const __m256d z15 = _mm256_permute2f128_pd(z12, z13, 0x31);
        const __m256d z16 = _mm256_unpackhi_pd(z14, z15);
        const __m256d z17 = _mm256_unpacklo_pd(z14, z15);
        const __m256d z20 = _mm256_permute2f128_pd(z18, z19, 0x20);
        const __m256d z21 = _mm256_permute2f128_pd(z18, z19, 0x31);
        const __m256d z22 = _mm256_unpackhi_pd(z20, z21);
        const __m256d z23 = _mm256_unpacklo_pd(z20, z21);
        const __m256d z26 = _mm256_permute2f128_pd(z24, z25, 0x20);
        const __m256d z27 = _mm256_permute2f128_pd(z24, z25, 0x31);
        const __m256d z28 = _mm256_unpackhi_pd(z26, z27);
        const __m256d z29 = _mm256_unpacklo_pd(z26, z27);
        const __m256d z74 = _mm256_mul_pd(_ZW4_c, z28);
        const __m256d z75 = _mm256_mul_pd(_ZW4_c, z29);
        const __m256d z76 = _mm256_xor_pd(z74, _mm256_set1_pd(-0.0));
        const __m256d z77 = _mm256_add_pd(z48, z75);
        const __m256d z78 = _mm256_sub_pd(z48, z75);
        const __m256d z108 = _mm256_add_pd(z49, z76);
        const __m256d z109 = _mm256_sub_pd(z49, z76);
        const __m256d z32 = _mm256_permute2f128_pd(z30, z31, 0x20);
        const __m256d z33 = _mm256_permute2f128_pd(z30, z31, 0x31);
        const __m256d z34 = _mm256_unpackhi_pd(z32, z33);
        const __m256d z35 = _mm256_unpacklo_pd(z32, z33);
        const __m256d z69 = _mm256_add_pd(z22, z34);
        const __m256d z68 = _mm256_sub_pd(z23, z35);
        const __m256d z70 = _mm256_mul_pd(_ZW5_c, z69);
        const __m256d z67 = _mm256_sub_pd(z22, z34);
        const __m256d z72 = _mm256_mul_pd(_ZW5_c, z68);
        const __m256d z71 = _mm256_fmadd_pd(_mm256_set1_pd(0.92387953251128674), z68, z70);
        const __m256d z66 = _mm256_add_pd(z23, z35);
        const __m256d z73 = _mm256_fmadd_pd(_mm256_set1_pd(-0.92387953251128674), z69, z72);
        const __m256d z38 = _mm256_permute2f128_pd(z36, z37, 0x20);
        const __m256d z39 = _mm256_permute2f128_pd(z36, z37, 0x31);
        const __m256d z40 = _mm256_unpackhi_pd(z38, z39);
        const __m256d z41 = _mm256_unpacklo_pd(z38, z39);
        const __m256d z61 = _mm256_add_pd(z16, z40);
        const __m256d z60 = _mm256_sub_pd(z17, z41);
        const __m256d z62 = _mm256_mul_pd(_ZW6_c, z61);
        const __m256d z59 = _mm256_sub_pd(z16, z40);
        const __m256d z64 = _mm256_mul_pd(_ZW6_c, z60);
        const __m256d z63 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654746), z60, z62);
        const __m256d z58 = _mm256_add_pd(z17, z41);
        const __m256d z87 = _mm256_mul_pd(_ZW4_c, z59);
        const __m256d z65 = _mm256_fmadd_pd(_mm256_set1_pd(-0.70710678118654746), z61, z64);
        const __m256d z118 = _mm256_mul_pd(_ZW4_c, z63);
        const __m256d z88 = _mm256_mul_pd(_ZW4_c, z58);
        const __m256d z89 = _mm256_xor_pd(z87, _mm256_set1_pd(-0.0));
        const __m256d z119 = _mm256_mul_pd(_ZW4_c, z65);
        const __m256d z120 = _mm256_xor_pd(z118, _mm256_set1_pd(-0.0));
        const __m256d z90 = _mm256_add_pd(z77, z88);
        const __m256d z91 = _mm256_sub_pd(z77, z88);
        const __m256d z99 = _mm256_add_pd(z78, z89);
        const __m256d z100 = _mm256_sub_pd(z78, z89);
        const __m256d z121 = _mm256_add_pd(z108, z119);
        const __m256d z122 = _mm256_sub_pd(z108, z119);
        const __m256d z130 = _mm256_add_pd(z109, z120);
        const __m256d z131 = _mm256_sub_pd(z109, z120);
        const __m256d z44 = _mm256_permute2f128_pd(z42, z43, 0x20);
        const __m256d z45 = _mm256_permute2f128_pd(z42, z43, 0x31);
        const __m256d z46 = _mm256_unpackhi_pd(z44, z45);
        const __m256d z47 = _mm256_unpacklo_pd(z44, z45);
        const __m256d z53 = _mm256_add_pd(z10, z46);
        const __m256d z52 = _mm256_sub_pd(z11, z47);
        const __m256d z54 = _mm256_mul_pd(_ZW7_c, z53);
        const __m256d z51 = _mm256_sub_pd(z10, z46);
        const __m256d z56 = _mm256_mul_pd(_ZW7_c, z52);
        const __m256d z55 = _mm256_fmadd_pd(_mm256_set1_pd(0.38268343236508978), z52, z54);
        const __m256d z50 = _mm256_add_pd(z11, z47);
        const __m256d z57 = _mm256_fmadd_pd(_mm256_set1_pd(-0.38268343236508978), z53, z56);
        const __m256d z82 = _mm256_add_pd(z51, z67);
        const __m256d z113 = _mm256_add_pd(z55, z71);
        const __m256d z81 = _mm256_sub_pd(z50, z66);
        const __m256d z83 = _mm256_mul_pd(_ZW6_c, z82);
        const __m256d z112 = _mm256_sub_pd(z57, z73);
        const __m256d z114 = _mm256_mul_pd(_ZW6_c, z113);
        const __m256d z80 = _mm256_sub_pd(z51, z67);
        const __m256d z85 = _mm256_mul_pd(_ZW6_c, z81);
        const __m256d z84 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654746), z81, z83);
        const __m256d z111 = _mm256_sub_pd(z55, z71);
        const __m256d z116 = _mm256_mul_pd(_ZW6_c, z112);
        const __m256d z115 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654746), z112, z114);
        const __m256d z79 = _mm256_add_pd(z50, z66);
        const __m256d z92 = _mm256_mul_pd(_ZW4_c, z80);
        const __m256d z86 = _mm256_fmadd_pd(_mm256_set1_pd(-0.70710678118654746), z82, z85);
        const __m256d z101 = _mm256_mul_pd(_ZW4_c, z84);
        const __m256d z110 = _mm256_add_pd(z57, z73);
        const __m256d z123 = _mm256_mul_pd(_ZW4_c, z111);
        const __m256d z117 = _mm256_fmadd_pd(_mm256_set1_pd(-0.70710678118654746), z113, z116);
        const __m256d z132 = _mm256_mul_pd(_ZW4_c, z115);
        const __m256d z93 = _mm256_mul_pd(_ZW4_c, z79);
        const __m256d z95 = _mm256_sub_pd(z90, z93);
        const __m256d z96 = _mm256_add_pd(z90, z93);
        const __m256d z94 = _mm256_xor_pd(z92, _mm256_set1_pd(-0.0));
        const __m256d z97 = _mm256_sub_pd(z91, z94);
        const __m256d z98 = _mm256_add_pd(z91, z94);
        const __m256d z102 = _mm256_mul_pd(_ZW4_c, z86);
        const __m256d z104 = _mm256_sub_pd(z99, z102);
        const __m256d z105 = _mm256_add_pd(z99, z102);
        const __m256d z103 = _mm256_xor_pd(z101, _mm256_set1_pd(-0.0));
        const __m256d z106 = _mm256_sub_pd(z100, z103);
        const __m256d z107 = _mm256_add_pd(z100, z103);
        const __m256d z124 = _mm256_mul_pd(_ZW4_c, z110);
        const __m256d z126 = _mm256_sub_pd(z121, z124);
        const __m256d z127 = _mm256_add_pd(z121, z124);
        const __m256d z125 = _mm256_xor_pd(z123, _mm256_set1_pd(-0.0));
        const __m256d z128 = _mm256_sub_pd(z122, z125);
        const __m256d z129 = _mm256_add_pd(z122, z125);
        const __m256d z133 = _mm256_mul_pd(_ZW4_c, z117);
        const __m256d z135 = _mm256_sub_pd(z130, z133);
        const __m256d z136 = _mm256_add_pd(z130, z133);
        const __m256d z134 = _mm256_xor_pd(z132, _mm256_set1_pd(-0.0));
        const __m256d z137 = _mm256_sub_pd(z131, z134);
        const __m256d z138 = _mm256_add_pd(z131, z134);
        _mm256_storeu_pd(&zout[(size_t)0*OLs + k], z96);
        _mm256_storeu_pd(&zout[(size_t)1*OLs + k], z127);
        _mm256_storeu_pd(&zout[(size_t)2*OLs + k], z105);
        _mm256_storeu_pd(&zout[(size_t)3*OLs + k], z136);
        _mm256_storeu_pd(&zout[(size_t)4*OLs + k], z98);
        _mm256_storeu_pd(&zout[(size_t)5*OLs + k], z129);
        _mm256_storeu_pd(&zout[(size_t)6*OLs + k], z107);
        _mm256_storeu_pd(&zout[(size_t)7*OLs + k], z138);
        _mm256_storeu_pd(&zout[(size_t)8*OLs + k], z95);
        _mm256_storeu_pd(&zout[(size_t)9*OLs + k], z126);
        _mm256_storeu_pd(&zout[(size_t)10*OLs + k], z104);
        _mm256_storeu_pd(&zout[(size_t)11*OLs + k], z135);
        _mm256_storeu_pd(&zout[(size_t)12*OLs + k], z97);
        _mm256_storeu_pd(&zout[(size_t)13*OLs + k], z128);
        _mm256_storeu_pd(&zout[(size_t)14*OLs + k], z106);
        _mm256_storeu_pd(&zout[(size_t)15*OLs + k], z137);
        }
        k += 4;
    }
    if (k < count) {  /* two columns at VEX-128 */
        { /* the two-column remainder at VEX-128 */
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m128d z1 = _mm_loadu_pd(&zin[2*((size_t)0*Ls + k + 1)]);
        const __m128d z4 = _mm_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m128d z5 = _mm_loadu_pd(&zin[2*((size_t)1*Ls + k + 1)]);
        const __m128d z8 = _mm_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m128d z9 = _mm_loadu_pd(&zin[2*((size_t)2*Ls + k + 1)]);
        const __m128d z12 = _mm_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m128d z13 = _mm_loadu_pd(&zin[2*((size_t)3*Ls + k + 1)]);
        const __m128d z16 = _mm_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m128d z17 = _mm_loadu_pd(&zin[2*((size_t)4*Ls + k + 1)]);
        const __m128d z20 = _mm_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m128d z21 = _mm_loadu_pd(&zin[2*((size_t)5*Ls + k + 1)]);
        const __m128d z24 = _mm_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m128d z25 = _mm_loadu_pd(&zin[2*((size_t)6*Ls + k + 1)]);
        const __m128d z28 = _mm_loadu_pd(&zin[2*((size_t)7*Ls + k)]);
        const __m128d z29 = _mm_loadu_pd(&zin[2*((size_t)7*Ls + k + 1)]);
        const __m128d z2 = _mm_unpackhi_pd(z0, z1);
        const __m128d z3 = _mm_unpacklo_pd(z0, z1);
        const __m128d z32 = _mm_add_pd(z3, z2);
        const __m128d z33 = _mm_sub_pd(z3, z2);
        const __m128d z6 = _mm_unpackhi_pd(z4, z5);
        const __m128d z7 = _mm_unpacklo_pd(z4, z5);
        const __m128d z10 = _mm_unpackhi_pd(z8, z9);
        const __m128d z11 = _mm_unpacklo_pd(z8, z9);
        const __m128d z14 = _mm_unpackhi_pd(z12, z13);
        const __m128d z15 = _mm_unpacklo_pd(z12, z13);
        const __m128d z18 = _mm_unpackhi_pd(z16, z17);
        const __m128d z19 = _mm_unpacklo_pd(z16, z17);
        const __m128d z58 = _mm_mul_pd(_ZW8_c, z18);
        const __m128d z59 = _mm_mul_pd(_ZW8_c, z19);
        const __m128d z60 = _mm_xor_pd(z58, _mm_set1_pd(-0.0));
        const __m128d z61 = _mm_add_pd(z32, z59);
        const __m128d z62 = _mm_sub_pd(z32, z59);
        const __m128d z92 = _mm_add_pd(z33, z60);
        const __m128d z93 = _mm_sub_pd(z33, z60);
        const __m128d z22 = _mm_unpackhi_pd(z20, z21);
        const __m128d z23 = _mm_unpacklo_pd(z20, z21);
        const __m128d z53 = _mm_add_pd(z14, z22);
        const __m128d z52 = _mm_sub_pd(z15, z23);
        const __m128d z54 = _mm_mul_pd(_ZW9_c, z53);
        const __m128d z51 = _mm_sub_pd(z14, z22);
        const __m128d z56 = _mm_mul_pd(_ZW9_c, z52);
        const __m128d z55 = _mm_fmadd_pd(_mm_set1_pd(0.92387953251128674), z52, z54);
        const __m128d z50 = _mm_add_pd(z15, z23);
        const __m128d z57 = _mm_fmadd_pd(_mm_set1_pd(-0.92387953251128674), z53, z56);
        const __m128d z26 = _mm_unpackhi_pd(z24, z25);
        const __m128d z27 = _mm_unpacklo_pd(z24, z25);
        const __m128d z45 = _mm_add_pd(z10, z26);
        const __m128d z44 = _mm_sub_pd(z11, z27);
        const __m128d z46 = _mm_mul_pd(_ZW10_c, z45);
        const __m128d z43 = _mm_sub_pd(z10, z26);
        const __m128d z48 = _mm_mul_pd(_ZW10_c, z44);
        const __m128d z47 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654746), z44, z46);
        const __m128d z42 = _mm_add_pd(z11, z27);
        const __m128d z71 = _mm_mul_pd(_ZW8_c, z43);
        const __m128d z49 = _mm_fmadd_pd(_mm_set1_pd(-0.70710678118654746), z45, z48);
        const __m128d z102 = _mm_mul_pd(_ZW8_c, z47);
        const __m128d z72 = _mm_mul_pd(_ZW8_c, z42);
        const __m128d z73 = _mm_xor_pd(z71, _mm_set1_pd(-0.0));
        const __m128d z103 = _mm_mul_pd(_ZW8_c, z49);
        const __m128d z104 = _mm_xor_pd(z102, _mm_set1_pd(-0.0));
        const __m128d z74 = _mm_add_pd(z61, z72);
        const __m128d z75 = _mm_sub_pd(z61, z72);
        const __m128d z83 = _mm_add_pd(z62, z73);
        const __m128d z84 = _mm_sub_pd(z62, z73);
        const __m128d z105 = _mm_add_pd(z92, z103);
        const __m128d z106 = _mm_sub_pd(z92, z103);
        const __m128d z114 = _mm_add_pd(z93, z104);
        const __m128d z115 = _mm_sub_pd(z93, z104);
        const __m128d z30 = _mm_unpackhi_pd(z28, z29);
        const __m128d z31 = _mm_unpacklo_pd(z28, z29);
        const __m128d z37 = _mm_add_pd(z6, z30);
        const __m128d z36 = _mm_sub_pd(z7, z31);
        const __m128d z38 = _mm_mul_pd(_ZW11_c, z37);
        const __m128d z35 = _mm_sub_pd(z6, z30);
        const __m128d z40 = _mm_mul_pd(_ZW11_c, z36);
        const __m128d z39 = _mm_fmadd_pd(_mm_set1_pd(0.38268343236508978), z36, z38);
        const __m128d z34 = _mm_add_pd(z7, z31);
        const __m128d z41 = _mm_fmadd_pd(_mm_set1_pd(-0.38268343236508978), z37, z40);
        const __m128d z66 = _mm_add_pd(z35, z51);
        const __m128d z97 = _mm_add_pd(z39, z55);
        const __m128d z65 = _mm_sub_pd(z34, z50);
        const __m128d z67 = _mm_mul_pd(_ZW10_c, z66);
        const __m128d z96 = _mm_sub_pd(z41, z57);
        const __m128d z98 = _mm_mul_pd(_ZW10_c, z97);
        const __m128d z64 = _mm_sub_pd(z35, z51);
        const __m128d z69 = _mm_mul_pd(_ZW10_c, z65);
        const __m128d z68 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654746), z65, z67);
        const __m128d z95 = _mm_sub_pd(z39, z55);
        const __m128d z100 = _mm_mul_pd(_ZW10_c, z96);
        const __m128d z99 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654746), z96, z98);
        const __m128d z63 = _mm_add_pd(z34, z50);
        const __m128d z76 = _mm_mul_pd(_ZW8_c, z64);
        const __m128d z70 = _mm_fmadd_pd(_mm_set1_pd(-0.70710678118654746), z66, z69);
        const __m128d z85 = _mm_mul_pd(_ZW8_c, z68);
        const __m128d z94 = _mm_add_pd(z41, z57);
        const __m128d z107 = _mm_mul_pd(_ZW8_c, z95);
        const __m128d z101 = _mm_fmadd_pd(_mm_set1_pd(-0.70710678118654746), z97, z100);
        const __m128d z116 = _mm_mul_pd(_ZW8_c, z99);
        const __m128d z77 = _mm_mul_pd(_ZW8_c, z63);
        const __m128d z79 = _mm_sub_pd(z74, z77);
        const __m128d z80 = _mm_add_pd(z74, z77);
        const __m128d z78 = _mm_xor_pd(z76, _mm_set1_pd(-0.0));
        const __m128d z81 = _mm_sub_pd(z75, z78);
        const __m128d z82 = _mm_add_pd(z75, z78);
        const __m128d z86 = _mm_mul_pd(_ZW8_c, z70);
        const __m128d z88 = _mm_sub_pd(z83, z86);
        const __m128d z89 = _mm_add_pd(z83, z86);
        const __m128d z87 = _mm_xor_pd(z85, _mm_set1_pd(-0.0));
        const __m128d z90 = _mm_sub_pd(z84, z87);
        const __m128d z91 = _mm_add_pd(z84, z87);
        const __m128d z108 = _mm_mul_pd(_ZW8_c, z94);
        const __m128d z110 = _mm_sub_pd(z105, z108);
        const __m128d z111 = _mm_add_pd(z105, z108);
        const __m128d z109 = _mm_xor_pd(z107, _mm_set1_pd(-0.0));
        const __m128d z112 = _mm_sub_pd(z106, z109);
        const __m128d z113 = _mm_add_pd(z106, z109);
        const __m128d z117 = _mm_mul_pd(_ZW8_c, z101);
        const __m128d z119 = _mm_sub_pd(z114, z117);
        const __m128d z120 = _mm_add_pd(z114, z117);
        const __m128d z118 = _mm_xor_pd(z116, _mm_set1_pd(-0.0));
        const __m128d z121 = _mm_sub_pd(z115, z118);
        const __m128d z122 = _mm_add_pd(z115, z118);
        _mm_storeu_pd(&zout[(size_t)0*OLs + k], z80);
        _mm_storeu_pd(&zout[(size_t)1*OLs + k], z111);
        _mm_storeu_pd(&zout[(size_t)2*OLs + k], z89);
        _mm_storeu_pd(&zout[(size_t)3*OLs + k], z120);
        _mm_storeu_pd(&zout[(size_t)4*OLs + k], z82);
        _mm_storeu_pd(&zout[(size_t)5*OLs + k], z113);
        _mm_storeu_pd(&zout[(size_t)6*OLs + k], z91);
        _mm_storeu_pd(&zout[(size_t)7*OLs + k], z122);
        _mm_storeu_pd(&zout[(size_t)8*OLs + k], z79);
        _mm_storeu_pd(&zout[(size_t)9*OLs + k], z110);
        _mm_storeu_pd(&zout[(size_t)10*OLs + k], z88);
        _mm_storeu_pd(&zout[(size_t)11*OLs + k], z119);
        _mm_storeu_pd(&zout[(size_t)12*OLs + k], z81);
        _mm_storeu_pd(&zout[(size_t)13*OLs + k], z112);
        _mm_storeu_pd(&zout[(size_t)14*OLs + k], z90);
        _mm_storeu_pd(&zout[(size_t)15*OLs + k], z121);
        }
    }
}
