/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix16_z_r2z_fwd_avx2 - the forward DFT of 16 real points down each column, stored as a packed
 * half spectrum.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` real columns k: the forward DFT of the 16 real values zin[l*Ls + k], l =
 *   0..15 (real numbers, so no factor 2 in the address), in real arithmetic throughout. Only the
 *   half of the spectrum that a real input does not repeat is stored, at zout[2*(k*OLs + p)]:
 *   slot 0 holds the two real bins X[0] and X[8] as one pair, and slot p, for p = 1..7, holds
 *   X[p].
 *   No twiddle table: tw_re, tw_im, Gs and OGs are not used.
 *   `count` is a multiple of 2. The main loop takes 4 columns for each iteration; two columns
 *   that are left run in 128-bit vectors.
 *
 * Figures, one iteration of the main loop: 4 real columns
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             77: 50 add/sub, 10 mul, 10 fused multiply-add, 7 sign flips
 *   shuffles               32
 *   loads / stores         16 / 16
 *   values alive at once   20 at most, in the order written
 *   stack, GCC 16.2 -O3    16 stores, 9 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 16 --cil-r2z --isa avx2 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m256d _ZW0_c = { 0.70710678118654746, 0.70710678118654746, 0.70710678118654746, 0.70710678118654746 };
static const __m256d _ZW0_s = { -0, 0, -0, 0 };
static const __m256d _ZW1_c = { 0.70710678118654757, 0.70710678118654757, 0.70710678118654757, 0.70710678118654757 };
static const __m256d _ZW1_s = { -0, 0, -0, 0 };
static const __m256d _ZW2_c = { 0.38268343236508978, 0.38268343236508978, 0.38268343236508978, 0.38268343236508978 };
static const __m256d _ZW2_s = { -0, 0, -0, 0 };
static const __m256d _ZW3_c = { 0.92387953251128674, 0.92387953251128674, 0.92387953251128674, 0.92387953251128674 };
static const __m256d _ZW3_s = { -0, 0, -0, 0 };
static const __m256d _ZW4_c = { 0.38268343236508984, 0.38268343236508984, 0.38268343236508984, 0.38268343236508984 };
static const __m256d _ZW4_s = { -0, 0, -0, 0 };
static const __m128d _ZW5_c = { 0.70710678118654746, 0.70710678118654746 };
static const __m128d _ZW5_s = { -0, 0 };
static const __m128d _ZW6_c = { 0.70710678118654757, 0.70710678118654757 };
static const __m128d _ZW6_s = { -0, 0 };
static const __m128d _ZW7_c = { 0.38268343236508978, 0.38268343236508978 };
static const __m128d _ZW7_s = { -0, 0 };
static const __m128d _ZW8_c = { 0.92387953251128674, 0.92387953251128674 };
static const __m128d _ZW8_s = { -0, 0 };
static const __m128d _ZW9_c = { 0.38268343236508984, 0.38268343236508984 };
static const __m128d _ZW9_s = { -0, 0 };

__attribute__((target("avx2,fma")))
void radix16_z_r2z_fwd_avx2(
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
        const __m256d z13 = _mm256_loadu_pd(&zin[(size_t)13*Ls + k]);
        const __m256d z14 = _mm256_loadu_pd(&zin[(size_t)14*Ls + k]);
        const __m256d z15 = _mm256_loadu_pd(&zin[(size_t)15*Ls + k]);
        const __m256d z17 = _mm256_add_pd(z0, z8);
        const __m256d z16 = _mm256_sub_pd(z0, z8);
        const __m256d z41 = _mm256_sub_pd(z1, z9);
        const __m256d z42 = _mm256_add_pd(z1, z9);
        const __m256d z23 = _mm256_sub_pd(z2, z10);
        const __m256d z24 = _mm256_add_pd(z2, z10);
        const __m256d z48 = _mm256_sub_pd(z3, z11);
        const __m256d z49 = _mm256_add_pd(z3, z11);
        const __m256d z18 = _mm256_sub_pd(z4, z12);
        const __m256d z19 = _mm256_add_pd(z4, z12);
        const __m256d z22 = _mm256_xor_pd(z18, _mm256_set1_pd(-0.0));
        const __m256d z20 = _mm256_add_pd(z17, z19);
        const __m256d z21 = _mm256_sub_pd(z17, z19);
        const __m256d z43 = _mm256_sub_pd(z5, z13);
        const __m256d z47 = _mm256_xor_pd(z43, _mm256_set1_pd(-0.0));
        const __m256d z44 = _mm256_add_pd(z5, z13);
        const __m256d z45 = _mm256_add_pd(z42, z44);
        const __m256d z46 = _mm256_sub_pd(z42, z44);
        const __m256d z25 = _mm256_sub_pd(z6, z14);
        const __m256d z29 = _mm256_xor_pd(z25, _mm256_set1_pd(-0.0));
        const __m256d z26 = _mm256_add_pd(z6, z14);
        const __m256d z32 = _mm256_mul_pd(_ZW0_c, z29);
        const __m256d z34 = _mm256_mul_pd(_ZW1_c, z29);
        const __m256d z27 = _mm256_add_pd(z24, z26);
        const __m256d z28 = _mm256_sub_pd(z24, z26);
        const __m256d z33 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z23, z32);
        const __m256d z35 = _mm256_fmadd_pd(_mm256_set1_pd(-0.70710678118654746), z23, z34);
        const __m256d z36 = _mm256_add_pd(z22, z35);
        const __m256d z37 = _mm256_add_pd(z16, z33);
        const __m256d z38 = _mm256_sub_pd(z35, z22);
        const __m256d z39 = _mm256_sub_pd(z16, z33);
        const __m256d z40 = _mm256_xor_pd(z28, _mm256_set1_pd(-0.0));
        const __m256d z30 = _mm256_add_pd(z20, z27);
        const __m256d z31 = _mm256_sub_pd(z20, z27);
        const __m256d z50 = _mm256_sub_pd(z7, z15);
        const __m256d z54 = _mm256_xor_pd(z50, _mm256_set1_pd(-0.0));
        const __m256d z51 = _mm256_add_pd(z7, z15);
        const __m256d z59 = _mm256_mul_pd(_ZW1_c, z54);
        const __m256d z57 = _mm256_mul_pd(_ZW0_c, z54);
        const __m256d z53 = _mm256_sub_pd(z49, z51);
        const __m256d z60 = _mm256_fmadd_pd(_mm256_set1_pd(-0.70710678118654746), z48, z59);
        const __m256d z58 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z48, z57);
        const __m256d z61 = _mm256_add_pd(z47, z60);
        const __m256d z63 = _mm256_sub_pd(z60, z47);
        const __m256d z65 = _mm256_xor_pd(z53, _mm256_set1_pd(-0.0));
        const __m256d z52 = _mm256_add_pd(z49, z51);
        const __m256d z62 = _mm256_add_pd(z41, z58);
        const __m256d z64 = _mm256_sub_pd(z41, z58);
        const __m256d z68 = _mm256_mul_pd(_ZW2_c, z61);
        const __m256d z70 = _mm256_mul_pd(_ZW3_c, z61);
        const __m256d z76 = _mm256_mul_pd(_ZW0_c, z65);
        const __m256d z78 = _mm256_mul_pd(_ZW1_c, z65);
        const __m256d z84 = _mm256_mul_pd(_ZW3_c, z63);
        const __m256d z86 = _mm256_mul_pd(_ZW4_c, z63);
        const __m256d z55 = _mm256_add_pd(z45, z52);
        const __m256d z56 = _mm256_sub_pd(z45, z52);
        const __m256d z69 = _mm256_fmadd_pd(_mm256_set1_pd(0.92387953251128674), z62, z68);
        const __m256d z71 = _mm256_fmadd_pd(_mm256_set1_pd(-0.38268343236508978), z62, z70);
        const __m256d z77 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z46, z76);
        const __m256d z79 = _mm256_fmadd_pd(_mm256_set1_pd(-0.70710678118654746), z46, z78);
        const __m256d z85 = _mm256_fmadd_pd(_mm256_set1_pd(0.38268343236508984), z64, z84);
        const __m256d z87 = _mm256_fmadd_pd(_mm256_set1_pd(-0.92387953251128674), z64, z86);
        const __m256d z72 = _mm256_add_pd(z36, z71);
        const __m256d z73 = _mm256_add_pd(z37, z69);
        const __m256d z74 = _mm256_sub_pd(z71, z36);
        const __m256d z75 = _mm256_sub_pd(z37, z69);
        const __m256d z80 = _mm256_add_pd(z40, z79);
        const __m256d z81 = _mm256_add_pd(z21, z77);
        const __m256d z82 = _mm256_sub_pd(z79, z40);
        const __m256d z83 = _mm256_sub_pd(z21, z77);
        const __m256d z88 = _mm256_add_pd(z38, z87);
        const __m256d z89 = _mm256_add_pd(z39, z85);
        const __m256d z90 = _mm256_sub_pd(z87, z38);
        const __m256d z91 = _mm256_sub_pd(z39, z85);
        const __m256d z92 = _mm256_xor_pd(z56, _mm256_set1_pd(-0.0));
        const __m256d z66 = _mm256_add_pd(z30, z55);
        const __m256d z67 = _mm256_sub_pd(z30, z55);
        const __m256d z95 = _mm256_unpacklo_pd(z73, z72);
        const __m256d z96 = _mm256_unpackhi_pd(z73, z72);
        const __m256d z101 = _mm256_unpacklo_pd(z81, z80);
        const __m256d z102 = _mm256_unpackhi_pd(z81, z80);
        const __m256d z103 = _mm256_unpacklo_pd(z89, z88);
        const __m256d z105 = _mm256_permute2f128_pd(z101, z103, 0x20);
        const __m256d z106 = _mm256_permute2f128_pd(z101, z103, 0x31);
        const __m256d z104 = _mm256_unpackhi_pd(z89, z88);
        const __m256d z107 = _mm256_permute2f128_pd(z102, z104, 0x20);
        const __m256d z108 = _mm256_permute2f128_pd(z102, z104, 0x31);
        const __m256d z109 = _mm256_unpacklo_pd(z31, z92);
        const __m256d z110 = _mm256_unpackhi_pd(z31, z92);
        const __m256d z111 = _mm256_unpacklo_pd(z91, z90);
        const __m256d z113 = _mm256_permute2f128_pd(z109, z111, 0x20);
        const __m256d z114 = _mm256_permute2f128_pd(z109, z111, 0x31);
        const __m256d z112 = _mm256_unpackhi_pd(z91, z90);
        const __m256d z115 = _mm256_permute2f128_pd(z110, z112, 0x20);
        const __m256d z116 = _mm256_permute2f128_pd(z110, z112, 0x31);
        const __m256d z117 = _mm256_unpacklo_pd(z83, z82);
        const __m256d z118 = _mm256_unpackhi_pd(z83, z82);
        const __m256d z119 = _mm256_unpacklo_pd(z75, z74);
        const __m256d z121 = _mm256_permute2f128_pd(z117, z119, 0x20);
        const __m256d z122 = _mm256_permute2f128_pd(z117, z119, 0x31);
        const __m256d z120 = _mm256_unpackhi_pd(z75, z74);
        const __m256d z123 = _mm256_permute2f128_pd(z118, z120, 0x20);
        const __m256d z124 = _mm256_permute2f128_pd(z118, z120, 0x31);
        const __m256d z93 = _mm256_unpacklo_pd(z66, z67);
        const __m256d z97 = _mm256_permute2f128_pd(z93, z95, 0x20);
        const __m256d z98 = _mm256_permute2f128_pd(z93, z95, 0x31);
        const __m256d z94 = _mm256_unpackhi_pd(z66, z67);
        const __m256d z99 = _mm256_permute2f128_pd(z94, z96, 0x20);
        const __m256d z100 = _mm256_permute2f128_pd(z94, z96, 0x31);
        _mm256_storeu_pd(&zout[2*((size_t)k*OLs + 0)], z97);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 0)], z99);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 0)], z98);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 0)], z100);
        _mm256_storeu_pd(&zout[2*((size_t)k*OLs + 2)], z105);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 2)], z107);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 2)], z106);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 2)], z108);
        _mm256_storeu_pd(&zout[2*((size_t)k*OLs + 4)], z113);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 4)], z115);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 4)], z114);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 4)], z116);
        _mm256_storeu_pd(&zout[2*((size_t)k*OLs + 6)], z121);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 6)], z123);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 6)], z122);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 6)], z124);
        }
    }
    if (k < count) {  /* two columns at VEX-128 */
        { /* the two-column remainder at VEX-128 */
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
        const __m128d z13 = _mm_loadu_pd(&zin[(size_t)13*Ls + k]);
        const __m128d z14 = _mm_loadu_pd(&zin[(size_t)14*Ls + k]);
        const __m128d z15 = _mm_loadu_pd(&zin[(size_t)15*Ls + k]);
        const __m128d z17 = _mm_add_pd(z0, z8);
        const __m128d z16 = _mm_sub_pd(z0, z8);
        const __m128d z41 = _mm_sub_pd(z1, z9);
        const __m128d z42 = _mm_add_pd(z1, z9);
        const __m128d z23 = _mm_sub_pd(z2, z10);
        const __m128d z24 = _mm_add_pd(z2, z10);
        const __m128d z48 = _mm_sub_pd(z3, z11);
        const __m128d z49 = _mm_add_pd(z3, z11);
        const __m128d z18 = _mm_sub_pd(z4, z12);
        const __m128d z19 = _mm_add_pd(z4, z12);
        const __m128d z22 = _mm_xor_pd(z18, _mm_set1_pd(-0.0));
        const __m128d z20 = _mm_add_pd(z17, z19);
        const __m128d z21 = _mm_sub_pd(z17, z19);
        const __m128d z43 = _mm_sub_pd(z5, z13);
        const __m128d z47 = _mm_xor_pd(z43, _mm_set1_pd(-0.0));
        const __m128d z44 = _mm_add_pd(z5, z13);
        const __m128d z45 = _mm_add_pd(z42, z44);
        const __m128d z46 = _mm_sub_pd(z42, z44);
        const __m128d z25 = _mm_sub_pd(z6, z14);
        const __m128d z29 = _mm_xor_pd(z25, _mm_set1_pd(-0.0));
        const __m128d z26 = _mm_add_pd(z6, z14);
        const __m128d z32 = _mm_mul_pd(_ZW5_c, z29);
        const __m128d z34 = _mm_mul_pd(_ZW6_c, z29);
        const __m128d z27 = _mm_add_pd(z24, z26);
        const __m128d z28 = _mm_sub_pd(z24, z26);
        const __m128d z33 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z23, z32);
        const __m128d z35 = _mm_fmadd_pd(_mm_set1_pd(-0.70710678118654746), z23, z34);
        const __m128d z36 = _mm_add_pd(z22, z35);
        const __m128d z37 = _mm_add_pd(z16, z33);
        const __m128d z38 = _mm_sub_pd(z35, z22);
        const __m128d z39 = _mm_sub_pd(z16, z33);
        const __m128d z40 = _mm_xor_pd(z28, _mm_set1_pd(-0.0));
        const __m128d z30 = _mm_add_pd(z20, z27);
        const __m128d z31 = _mm_sub_pd(z20, z27);
        const __m128d z50 = _mm_sub_pd(z7, z15);
        const __m128d z54 = _mm_xor_pd(z50, _mm_set1_pd(-0.0));
        const __m128d z51 = _mm_add_pd(z7, z15);
        const __m128d z59 = _mm_mul_pd(_ZW6_c, z54);
        const __m128d z57 = _mm_mul_pd(_ZW5_c, z54);
        const __m128d z53 = _mm_sub_pd(z49, z51);
        const __m128d z60 = _mm_fmadd_pd(_mm_set1_pd(-0.70710678118654746), z48, z59);
        const __m128d z58 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z48, z57);
        const __m128d z61 = _mm_add_pd(z47, z60);
        const __m128d z63 = _mm_sub_pd(z60, z47);
        const __m128d z65 = _mm_xor_pd(z53, _mm_set1_pd(-0.0));
        const __m128d z52 = _mm_add_pd(z49, z51);
        const __m128d z62 = _mm_add_pd(z41, z58);
        const __m128d z64 = _mm_sub_pd(z41, z58);
        const __m128d z68 = _mm_mul_pd(_ZW7_c, z61);
        const __m128d z70 = _mm_mul_pd(_ZW8_c, z61);
        const __m128d z76 = _mm_mul_pd(_ZW5_c, z65);
        const __m128d z78 = _mm_mul_pd(_ZW6_c, z65);
        const __m128d z84 = _mm_mul_pd(_ZW8_c, z63);
        const __m128d z86 = _mm_mul_pd(_ZW9_c, z63);
        const __m128d z55 = _mm_add_pd(z45, z52);
        const __m128d z56 = _mm_sub_pd(z45, z52);
        const __m128d z69 = _mm_fmadd_pd(_mm_set1_pd(0.92387953251128674), z62, z68);
        const __m128d z71 = _mm_fmadd_pd(_mm_set1_pd(-0.38268343236508978), z62, z70);
        const __m128d z77 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z46, z76);
        const __m128d z79 = _mm_fmadd_pd(_mm_set1_pd(-0.70710678118654746), z46, z78);
        const __m128d z85 = _mm_fmadd_pd(_mm_set1_pd(0.38268343236508984), z64, z84);
        const __m128d z87 = _mm_fmadd_pd(_mm_set1_pd(-0.92387953251128674), z64, z86);
        const __m128d z72 = _mm_add_pd(z36, z71);
        const __m128d z73 = _mm_add_pd(z37, z69);
        const __m128d z95 = _mm_unpacklo_pd(z73, z72);
        const __m128d z96 = _mm_unpackhi_pd(z73, z72);
        const __m128d z74 = _mm_sub_pd(z71, z36);
        const __m128d z75 = _mm_sub_pd(z37, z69);
        const __m128d z107 = _mm_unpacklo_pd(z75, z74);
        const __m128d z108 = _mm_unpackhi_pd(z75, z74);
        const __m128d z80 = _mm_add_pd(z40, z79);
        const __m128d z81 = _mm_add_pd(z21, z77);
        const __m128d z97 = _mm_unpacklo_pd(z81, z80);
        const __m128d z98 = _mm_unpackhi_pd(z81, z80);
        const __m128d z82 = _mm_sub_pd(z79, z40);
        const __m128d z83 = _mm_sub_pd(z21, z77);
        const __m128d z105 = _mm_unpacklo_pd(z83, z82);
        const __m128d z106 = _mm_unpackhi_pd(z83, z82);
        const __m128d z88 = _mm_add_pd(z38, z87);
        const __m128d z89 = _mm_add_pd(z39, z85);
        const __m128d z99 = _mm_unpacklo_pd(z89, z88);
        const __m128d z100 = _mm_unpackhi_pd(z89, z88);
        const __m128d z90 = _mm_sub_pd(z87, z38);
        const __m128d z91 = _mm_sub_pd(z39, z85);
        const __m128d z103 = _mm_unpacklo_pd(z91, z90);
        const __m128d z104 = _mm_unpackhi_pd(z91, z90);
        const __m128d z92 = _mm_xor_pd(z56, _mm_set1_pd(-0.0));
        const __m128d z101 = _mm_unpacklo_pd(z31, z92);
        const __m128d z102 = _mm_unpackhi_pd(z31, z92);
        const __m128d z66 = _mm_add_pd(z30, z55);
        const __m128d z67 = _mm_sub_pd(z30, z55);
        const __m128d z93 = _mm_unpacklo_pd(z66, z67);
        const __m128d z94 = _mm_unpackhi_pd(z66, z67);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 0)], z93);
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 0)], z94);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 1)], z95);
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 1)], z96);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 2)], z97);
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 2)], z98);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 3)], z99);
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 3)], z100);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 4)], z101);
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 4)], z102);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 5)], z103);
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 5)], z104);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 6)], z105);
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 6)], z106);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 7)], z107);
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 7)], z108);
        }
    }
}
