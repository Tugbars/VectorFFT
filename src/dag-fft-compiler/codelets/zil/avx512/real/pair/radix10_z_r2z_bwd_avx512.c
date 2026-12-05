/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix10_z_r2z_bwd_avx512 - the backward DFT from a packed half spectrum to 10 real points down
 * each column.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns k: the input is the half spectrum of the column, stored turned:
 *   slot p is at zin[2*(p*Ls + k)], and slot 0 holds the two real bins X[0] and X[5] as one pair.
 *   The backward real DFT gives the 10 real values zout[l*OLs + k], l = 0..9 (real numbers, so no
 *   factor 2 in the address). Not normalized: forward and then backward gives 10 times the input.
 *   No twiddle table: tw_re, tw_im, Gs and OGs are not used.
 *   `count` is a multiple of 2. The main loop takes 8 columns for each iteration, then four at
 *   256 bits; two columns that are left run in 128-bit vectors.
 *
 * Figures, one iteration of the main loop: 8 real columns
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             46: 18 add/sub, 8 mul, 20 fused multiply-add, 0 sign flips
 *   shuffles               20
 *   loads / stores         10 / 10
 *   values alive at once   16 at most, in the order written
 *   stack, GCC 16.2 -O3    4 stores, 4 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 10 --cil-r2z --cil-bwd --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m512d _ZW0_c = { 0.30901699437494745, 0.30901699437494745, 0.30901699437494745, 0.30901699437494745, 0.30901699437494745, 0.30901699437494745, 0.30901699437494745, 0.30901699437494745 };
static const __m512d _ZW0_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m512d _ZW1_c = { 0.80901699437494745, 0.80901699437494745, 0.80901699437494745, 0.80901699437494745, 0.80901699437494745, 0.80901699437494745, 0.80901699437494745, 0.80901699437494745 };
static const __m512d _ZW1_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m128d _ZW10_c = { 1.9021130325903071, 1.9021130325903071 };
static const __m128d _ZW10_s = { -0, 0 };
static const __m128d _ZW11_c = { 1.1755705045849465, 1.1755705045849465 };
static const __m128d _ZW11_s = { -0, 0 };
static const __m512d _ZW2_c = { 1.9021130325903071, 1.9021130325903071, 1.9021130325903071, 1.9021130325903071, 1.9021130325903071, 1.9021130325903071, 1.9021130325903071, 1.9021130325903071 };
static const __m512d _ZW2_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m512d _ZW3_c = { 1.1755705045849465, 1.1755705045849465, 1.1755705045849465, 1.1755705045849465, 1.1755705045849465, 1.1755705045849465, 1.1755705045849465, 1.1755705045849465 };
static const __m512d _ZW3_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m256d _ZW4_c = { 0.30901699437494745, 0.30901699437494745, 0.30901699437494745, 0.30901699437494745 };
static const __m256d _ZW4_s = { -0, 0, -0, 0 };
static const __m256d _ZW5_c = { 0.80901699437494745, 0.80901699437494745, 0.80901699437494745, 0.80901699437494745 };
static const __m256d _ZW5_s = { -0, 0, -0, 0 };
static const __m256d _ZW6_c = { 1.9021130325903071, 1.9021130325903071, 1.9021130325903071, 1.9021130325903071 };
static const __m256d _ZW6_s = { -0, 0, -0, 0 };
static const __m256d _ZW7_c = { 1.1755705045849465, 1.1755705045849465, 1.1755705045849465, 1.1755705045849465 };
static const __m256d _ZW7_s = { -0, 0, -0, 0 };
static const __m128d _ZW8_c = { 0.30901699437494745, 0.30901699437494745 };
static const __m128d _ZW8_s = { -0, 0 };
static const __m128d _ZW9_c = { 0.80901699437494745, 0.80901699437494745 };
static const __m128d _ZW9_s = { -0, 0 };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix10_z_r2z_bwd_avx512(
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
        const __m512d z2 = _mm512_shuffle_f64x2(z0, z1, 0x88);
        const __m512d z3 = _mm512_shuffle_f64x2(z0, z1, 0xDD);
        const __m512d z4 = _mm512_unpackhi_pd(z2, z3);
        const __m512d z5 = _mm512_unpacklo_pd(z2, z3);
        const __m512d z30 = _mm512_add_pd(z5, z4);
        const __m512d z31 = _mm512_sub_pd(z5, z4);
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
        const __m512d z42 = _mm512_sub_pd(z17, z23);
        const __m512d z43 = _mm512_add_pd(z16, z22);
        const __m512d z44 = _mm512_mul_pd(_ZW0_c, z43);
        const __m512d z46 = _mm512_mul_pd(_ZW0_c, z42);
        const __m512d z40 = _mm512_add_pd(z17, z23);
        const __m512d z41 = _mm512_sub_pd(z16, z22);
        const __m512d z45 = _mm512_fmadd_pd(_mm512_set1_pd(0.95105651629515353), z42, z44);
        const __m512d z47 = _mm512_fmadd_pd(_mm512_set1_pd(-0.95105651629515353), z43, z46);
        const __m512d z26 = _mm512_shuffle_f64x2(z24, z25, 0x88);
        const __m512d z27 = _mm512_shuffle_f64x2(z24, z25, 0xDD);
        const __m512d z28 = _mm512_unpackhi_pd(z26, z27);
        const __m512d z29 = _mm512_unpacklo_pd(z26, z27);
        const __m512d z34 = _mm512_sub_pd(z11, z29);
        const __m512d z35 = _mm512_add_pd(z10, z28);
        const __m512d z36 = _mm512_mul_pd(_ZW1_c, z35);
        const __m512d z38 = _mm512_mul_pd(_ZW1_c, z34);
        const __m512d z32 = _mm512_add_pd(z11, z29);
        const __m512d z33 = _mm512_sub_pd(z10, z28);
        const __m512d z37 = _mm512_fmadd_pd(_mm512_set1_pd(0.58778525229247314), z34, z36);
        const __m512d z39 = _mm512_fmadd_pd(_mm512_set1_pd(-0.58778525229247314), z35, z38);
        const __m512d z51 = _mm512_mul_pd(_ZW2_c, z33);
        const __m512d z57 = _mm512_mul_pd(_ZW3_c, z33);
        const __m512d z50 = _mm512_fmadd_pd(_mm512_set1_pd(0.6180339887498949), z32, z30);
        const __m512d z56 = _mm512_fmadd_pd(_mm512_set1_pd(-1.6180339887498947), z32, z30);
        const __m512d z64 = _mm512_fmadd_pd(_mm512_set1_pd(0.6180339887498949), z39, z31);
        const __m512d z65 = _mm512_mul_pd(_ZW2_c, z37);
        const __m512d z70 = _mm512_fmadd_pd(_mm512_set1_pd(-1.6180339887498947), z39, z31);
        const __m512d z71 = _mm512_mul_pd(_ZW3_c, z37);
        const __m512d z48 = _mm512_fmadd_pd(_mm512_set1_pd(2), z32, z30);
        const __m512d z49 = _mm512_fmadd_pd(_mm512_set1_pd(2), z40, z48);
        const __m512d z52 = _mm512_fmadd_pd(_mm512_set1_pd(-1.6180339887498947), z40, z50);
        const __m512d z53 = _mm512_fmadd_pd(_mm512_set1_pd(1.1755705045849465), z41, z51);
        const __m512d z54 = _mm512_sub_pd(z52, z53);
        const __m512d z55 = _mm512_add_pd(z52, z53);
        const __m512d z58 = _mm512_fmadd_pd(_mm512_set1_pd(0.61803398874989446), z40, z56);
        const __m512d z59 = _mm512_fmadd_pd(_mm512_set1_pd(-1.9021130325903073), z41, z57);
        const __m512d z60 = _mm512_sub_pd(z58, z59);
        const __m512d z61 = _mm512_add_pd(z58, z59);
        const __m512d z62 = _mm512_fmadd_pd(_mm512_set1_pd(2), z39, z31);
        const __m512d z63 = _mm512_fmadd_pd(_mm512_set1_pd(2), z47, z62);
        const __m512d z66 = _mm512_fmadd_pd(_mm512_set1_pd(-1.6180339887498947), z47, z64);
        const __m512d z67 = _mm512_fmadd_pd(_mm512_set1_pd(1.1755705045849465), z45, z65);
        const __m512d z68 = _mm512_sub_pd(z66, z67);
        const __m512d z69 = _mm512_add_pd(z66, z67);
        const __m512d z72 = _mm512_fmadd_pd(_mm512_set1_pd(0.61803398874989446), z47, z70);
        const __m512d z73 = _mm512_fmadd_pd(_mm512_set1_pd(-1.9021130325903073), z45, z71);
        const __m512d z74 = _mm512_sub_pd(z72, z73);
        const __m512d z75 = _mm512_add_pd(z72, z73);
        _mm512_storeu_pd(&zout[(size_t)0*OLs + k], z49);
        _mm512_storeu_pd(&zout[(size_t)1*OLs + k], z63);
        _mm512_storeu_pd(&zout[(size_t)2*OLs + k], z54);
        _mm512_storeu_pd(&zout[(size_t)3*OLs + k], z68);
        _mm512_storeu_pd(&zout[(size_t)4*OLs + k], z60);
        _mm512_storeu_pd(&zout[(size_t)5*OLs + k], z74);
        _mm512_storeu_pd(&zout[(size_t)6*OLs + k], z61);
        _mm512_storeu_pd(&zout[(size_t)7*OLs + k], z75);
        _mm512_storeu_pd(&zout[(size_t)8*OLs + k], z55);
        _mm512_storeu_pd(&zout[(size_t)9*OLs + k], z69);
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
        const __m256d z2 = _mm256_permute2f128_pd(z0, z1, 0x20);
        const __m256d z3 = _mm256_permute2f128_pd(z0, z1, 0x31);
        const __m256d z4 = _mm256_unpackhi_pd(z2, z3);
        const __m256d z5 = _mm256_unpacklo_pd(z2, z3);
        const __m256d z30 = _mm256_add_pd(z5, z4);
        const __m256d z31 = _mm256_sub_pd(z5, z4);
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
        const __m256d z42 = _mm256_sub_pd(z17, z23);
        const __m256d z43 = _mm256_add_pd(z16, z22);
        const __m256d z44 = _mm256_mul_pd(_ZW4_c, z43);
        const __m256d z46 = _mm256_mul_pd(_ZW4_c, z42);
        const __m256d z40 = _mm256_add_pd(z17, z23);
        const __m256d z41 = _mm256_sub_pd(z16, z22);
        const __m256d z45 = _mm256_fmadd_pd(_mm256_set1_pd(0.95105651629515353), z42, z44);
        const __m256d z47 = _mm256_fmadd_pd(_mm256_set1_pd(-0.95105651629515353), z43, z46);
        const __m256d z26 = _mm256_permute2f128_pd(z24, z25, 0x20);
        const __m256d z27 = _mm256_permute2f128_pd(z24, z25, 0x31);
        const __m256d z28 = _mm256_unpackhi_pd(z26, z27);
        const __m256d z29 = _mm256_unpacklo_pd(z26, z27);
        const __m256d z34 = _mm256_sub_pd(z11, z29);
        const __m256d z35 = _mm256_add_pd(z10, z28);
        const __m256d z36 = _mm256_mul_pd(_ZW5_c, z35);
        const __m256d z38 = _mm256_mul_pd(_ZW5_c, z34);
        const __m256d z32 = _mm256_add_pd(z11, z29);
        const __m256d z33 = _mm256_sub_pd(z10, z28);
        const __m256d z37 = _mm256_fmadd_pd(_mm256_set1_pd(0.58778525229247314), z34, z36);
        const __m256d z39 = _mm256_fmadd_pd(_mm256_set1_pd(-0.58778525229247314), z35, z38);
        const __m256d z51 = _mm256_mul_pd(_ZW6_c, z33);
        const __m256d z57 = _mm256_mul_pd(_ZW7_c, z33);
        const __m256d z50 = _mm256_fmadd_pd(_mm256_set1_pd(0.6180339887498949), z32, z30);
        const __m256d z56 = _mm256_fmadd_pd(_mm256_set1_pd(-1.6180339887498947), z32, z30);
        const __m256d z64 = _mm256_fmadd_pd(_mm256_set1_pd(0.6180339887498949), z39, z31);
        const __m256d z65 = _mm256_mul_pd(_ZW6_c, z37);
        const __m256d z70 = _mm256_fmadd_pd(_mm256_set1_pd(-1.6180339887498947), z39, z31);
        const __m256d z71 = _mm256_mul_pd(_ZW7_c, z37);
        const __m256d z48 = _mm256_fmadd_pd(_mm256_set1_pd(2), z32, z30);
        const __m256d z49 = _mm256_fmadd_pd(_mm256_set1_pd(2), z40, z48);
        const __m256d z52 = _mm256_fmadd_pd(_mm256_set1_pd(-1.6180339887498947), z40, z50);
        const __m256d z53 = _mm256_fmadd_pd(_mm256_set1_pd(1.1755705045849465), z41, z51);
        const __m256d z54 = _mm256_sub_pd(z52, z53);
        const __m256d z55 = _mm256_add_pd(z52, z53);
        const __m256d z58 = _mm256_fmadd_pd(_mm256_set1_pd(0.61803398874989446), z40, z56);
        const __m256d z59 = _mm256_fmadd_pd(_mm256_set1_pd(-1.9021130325903073), z41, z57);
        const __m256d z60 = _mm256_sub_pd(z58, z59);
        const __m256d z61 = _mm256_add_pd(z58, z59);
        const __m256d z62 = _mm256_fmadd_pd(_mm256_set1_pd(2), z39, z31);
        const __m256d z63 = _mm256_fmadd_pd(_mm256_set1_pd(2), z47, z62);
        const __m256d z66 = _mm256_fmadd_pd(_mm256_set1_pd(-1.6180339887498947), z47, z64);
        const __m256d z67 = _mm256_fmadd_pd(_mm256_set1_pd(1.1755705045849465), z45, z65);
        const __m256d z68 = _mm256_sub_pd(z66, z67);
        const __m256d z69 = _mm256_add_pd(z66, z67);
        const __m256d z72 = _mm256_fmadd_pd(_mm256_set1_pd(0.61803398874989446), z47, z70);
        const __m256d z73 = _mm256_fmadd_pd(_mm256_set1_pd(-1.9021130325903073), z45, z71);
        const __m256d z74 = _mm256_sub_pd(z72, z73);
        const __m256d z75 = _mm256_add_pd(z72, z73);
        _mm256_storeu_pd(&zout[(size_t)0*OLs + k], z49);
        _mm256_storeu_pd(&zout[(size_t)1*OLs + k], z63);
        _mm256_storeu_pd(&zout[(size_t)2*OLs + k], z54);
        _mm256_storeu_pd(&zout[(size_t)3*OLs + k], z68);
        _mm256_storeu_pd(&zout[(size_t)4*OLs + k], z60);
        _mm256_storeu_pd(&zout[(size_t)5*OLs + k], z74);
        _mm256_storeu_pd(&zout[(size_t)6*OLs + k], z61);
        _mm256_storeu_pd(&zout[(size_t)7*OLs + k], z75);
        _mm256_storeu_pd(&zout[(size_t)8*OLs + k], z55);
        _mm256_storeu_pd(&zout[(size_t)9*OLs + k], z69);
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
        const __m128d z2 = _mm_unpackhi_pd(z0, z1);
        const __m128d z3 = _mm_unpacklo_pd(z0, z1);
        const __m128d z20 = _mm_add_pd(z3, z2);
        const __m128d z21 = _mm_sub_pd(z3, z2);
        const __m128d z6 = _mm_unpackhi_pd(z4, z5);
        const __m128d z7 = _mm_unpacklo_pd(z4, z5);
        const __m128d z10 = _mm_unpackhi_pd(z8, z9);
        const __m128d z11 = _mm_unpacklo_pd(z8, z9);
        const __m128d z14 = _mm_unpackhi_pd(z12, z13);
        const __m128d z15 = _mm_unpacklo_pd(z12, z13);
        const __m128d z32 = _mm_sub_pd(z11, z15);
        const __m128d z33 = _mm_add_pd(z10, z14);
        const __m128d z34 = _mm_mul_pd(_ZW8_c, z33);
        const __m128d z36 = _mm_mul_pd(_ZW8_c, z32);
        const __m128d z30 = _mm_add_pd(z11, z15);
        const __m128d z31 = _mm_sub_pd(z10, z14);
        const __m128d z35 = _mm_fmadd_pd(_mm_set1_pd(0.95105651629515353), z32, z34);
        const __m128d z37 = _mm_fmadd_pd(_mm_set1_pd(-0.95105651629515353), z33, z36);
        const __m128d z18 = _mm_unpackhi_pd(z16, z17);
        const __m128d z19 = _mm_unpacklo_pd(z16, z17);
        const __m128d z24 = _mm_sub_pd(z7, z19);
        const __m128d z25 = _mm_add_pd(z6, z18);
        const __m128d z26 = _mm_mul_pd(_ZW9_c, z25);
        const __m128d z28 = _mm_mul_pd(_ZW9_c, z24);
        const __m128d z22 = _mm_add_pd(z7, z19);
        const __m128d z23 = _mm_sub_pd(z6, z18);
        const __m128d z27 = _mm_fmadd_pd(_mm_set1_pd(0.58778525229247314), z24, z26);
        const __m128d z29 = _mm_fmadd_pd(_mm_set1_pd(-0.58778525229247314), z25, z28);
        const __m128d z41 = _mm_mul_pd(_ZW10_c, z23);
        const __m128d z47 = _mm_mul_pd(_ZW11_c, z23);
        const __m128d z40 = _mm_fmadd_pd(_mm_set1_pd(0.6180339887498949), z22, z20);
        const __m128d z46 = _mm_fmadd_pd(_mm_set1_pd(-1.6180339887498947), z22, z20);
        const __m128d z54 = _mm_fmadd_pd(_mm_set1_pd(0.6180339887498949), z29, z21);
        const __m128d z55 = _mm_mul_pd(_ZW10_c, z27);
        const __m128d z60 = _mm_fmadd_pd(_mm_set1_pd(-1.6180339887498947), z29, z21);
        const __m128d z61 = _mm_mul_pd(_ZW11_c, z27);
        const __m128d z38 = _mm_fmadd_pd(_mm_set1_pd(2), z22, z20);
        const __m128d z39 = _mm_fmadd_pd(_mm_set1_pd(2), z30, z38);
        const __m128d z42 = _mm_fmadd_pd(_mm_set1_pd(-1.6180339887498947), z30, z40);
        const __m128d z43 = _mm_fmadd_pd(_mm_set1_pd(1.1755705045849465), z31, z41);
        const __m128d z44 = _mm_sub_pd(z42, z43);
        const __m128d z45 = _mm_add_pd(z42, z43);
        const __m128d z48 = _mm_fmadd_pd(_mm_set1_pd(0.61803398874989446), z30, z46);
        const __m128d z49 = _mm_fmadd_pd(_mm_set1_pd(-1.9021130325903073), z31, z47);
        const __m128d z50 = _mm_sub_pd(z48, z49);
        const __m128d z51 = _mm_add_pd(z48, z49);
        const __m128d z52 = _mm_fmadd_pd(_mm_set1_pd(2), z29, z21);
        const __m128d z53 = _mm_fmadd_pd(_mm_set1_pd(2), z37, z52);
        const __m128d z56 = _mm_fmadd_pd(_mm_set1_pd(-1.6180339887498947), z37, z54);
        const __m128d z57 = _mm_fmadd_pd(_mm_set1_pd(1.1755705045849465), z35, z55);
        const __m128d z58 = _mm_sub_pd(z56, z57);
        const __m128d z59 = _mm_add_pd(z56, z57);
        const __m128d z62 = _mm_fmadd_pd(_mm_set1_pd(0.61803398874989446), z37, z60);
        const __m128d z63 = _mm_fmadd_pd(_mm_set1_pd(-1.9021130325903073), z35, z61);
        const __m128d z64 = _mm_sub_pd(z62, z63);
        const __m128d z65 = _mm_add_pd(z62, z63);
        _mm_storeu_pd(&zout[(size_t)0*OLs + k], z39);
        _mm_storeu_pd(&zout[(size_t)1*OLs + k], z53);
        _mm_storeu_pd(&zout[(size_t)2*OLs + k], z44);
        _mm_storeu_pd(&zout[(size_t)3*OLs + k], z58);
        _mm_storeu_pd(&zout[(size_t)4*OLs + k], z50);
        _mm_storeu_pd(&zout[(size_t)5*OLs + k], z64);
        _mm_storeu_pd(&zout[(size_t)6*OLs + k], z51);
        _mm_storeu_pd(&zout[(size_t)7*OLs + k], z65);
        _mm_storeu_pd(&zout[(size_t)8*OLs + k], z45);
        _mm_storeu_pd(&zout[(size_t)9*OLs + k], z59);
        }
    }
}
