/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix10_z_r2z_fwd_avx512 - the forward DFT of 10 real points down each column, stored as a
 * packed half spectrum.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` real columns k: the forward DFT of the 10 real values zin[l*Ls + k], l =
 *   0..9 (real numbers, so no factor 2 in the address), in real arithmetic throughout. Only the
 *   half of the spectrum that a real input does not repeat is stored, at zout[2*(k*OLs + p)]:
 *   slot 0 holds the two real bins X[0] and X[5] as one pair, and slot p, for p = 1..4, holds
 *   X[p].
 *   No twiddle table: tw_re, tw_im, Gs and OGs are not used.
 *   `count` is a multiple of 2. The main loop takes 8 columns for each iteration, then four at
 *   256 bits; two columns that are left run in 128-bit vectors.
 *
 * Figures, one iteration of the main loop: 8 real columns
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             46: 22 add/sub, 8 mul, 16 fused multiply-add, 0 sign flips
 *   shuffles               32
 *   loads / stores         10 / 16
 *   values alive at once   16 at most, in the order written
 *   stack, GCC 16.2 -O3    1 store, 1 read (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 10 --cil-r2z --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m512d _ZW0_c = { -0.95105651629515353, -0.95105651629515353, -0.95105651629515353, -0.95105651629515353, -0.95105651629515353, -0.95105651629515353, -0.95105651629515353, -0.95105651629515353 };
static const __m512d _ZW0_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m512d _ZW1_c = { -0.58778525229247325, -0.58778525229247325, -0.58778525229247325, -0.58778525229247325, -0.58778525229247325, -0.58778525229247325, -0.58778525229247325, -0.58778525229247325 };
static const __m512d _ZW1_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m256d _ZW10_c = { 0.95105651629515353, 0.95105651629515353, 0.95105651629515353, 0.95105651629515353 };
static const __m256d _ZW10_s = { -0, 0, -0, 0 };
static const __m256d _ZW11_c = { 0.30901699437494745, 0.30901699437494745, 0.30901699437494745, 0.30901699437494745 };
static const __m256d _ZW11_s = { -0, 0, -0, 0 };
static const __m128d _ZW12_c = { -0.95105651629515353, -0.95105651629515353 };
static const __m128d _ZW12_s = { -0, 0 };
static const __m128d _ZW13_c = { -0.58778525229247325, -0.58778525229247325 };
static const __m128d _ZW13_s = { -0, 0 };
static const __m128d _ZW14_c = { 0.58778525229247314, 0.58778525229247314 };
static const __m128d _ZW14_s = { -0, 0 };
static const __m128d _ZW15_c = { 0.80901699437494745, 0.80901699437494745 };
static const __m128d _ZW15_s = { -0, 0 };
static const __m128d _ZW16_c = { 0.95105651629515353, 0.95105651629515353 };
static const __m128d _ZW16_s = { -0, 0 };
static const __m128d _ZW17_c = { 0.30901699437494745, 0.30901699437494745 };
static const __m128d _ZW17_s = { -0, 0 };
static const __m512d _ZW2_c = { 0.58778525229247314, 0.58778525229247314, 0.58778525229247314, 0.58778525229247314, 0.58778525229247314, 0.58778525229247314, 0.58778525229247314, 0.58778525229247314 };
static const __m512d _ZW2_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m512d _ZW3_c = { 0.80901699437494745, 0.80901699437494745, 0.80901699437494745, 0.80901699437494745, 0.80901699437494745, 0.80901699437494745, 0.80901699437494745, 0.80901699437494745 };
static const __m512d _ZW3_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m512d _ZW4_c = { 0.95105651629515353, 0.95105651629515353, 0.95105651629515353, 0.95105651629515353, 0.95105651629515353, 0.95105651629515353, 0.95105651629515353, 0.95105651629515353 };
static const __m512d _ZW4_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m512d _ZW5_c = { 0.30901699437494745, 0.30901699437494745, 0.30901699437494745, 0.30901699437494745, 0.30901699437494745, 0.30901699437494745, 0.30901699437494745, 0.30901699437494745 };
static const __m512d _ZW5_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m256d _ZW6_c = { -0.95105651629515353, -0.95105651629515353, -0.95105651629515353, -0.95105651629515353 };
static const __m256d _ZW6_s = { -0, 0, -0, 0 };
static const __m256d _ZW7_c = { -0.58778525229247325, -0.58778525229247325, -0.58778525229247325, -0.58778525229247325 };
static const __m256d _ZW7_s = { -0, 0, -0, 0 };
static const __m256d _ZW8_c = { 0.58778525229247314, 0.58778525229247314, 0.58778525229247314, 0.58778525229247314 };
static const __m256d _ZW8_s = { -0, 0, -0, 0 };
static const __m256d _ZW9_c = { 0.80901699437494745, 0.80901699437494745, 0.80901699437494745, 0.80901699437494745 };
static const __m256d _ZW9_s = { -0, 0, -0, 0 };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix10_z_r2z_fwd_avx512(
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
        const __m512d z0 = _mm512_loadu_pd(&zin[(size_t)0*Ls + k]);
        const __m512d z1 = _mm512_loadu_pd(&zin[(size_t)1*Ls + k]);
        const __m512d z2 = _mm512_loadu_pd(&zin[(size_t)2*Ls + k]);
        const __m512d z3 = _mm512_loadu_pd(&zin[(size_t)3*Ls + k]);
        const __m512d z4 = _mm512_loadu_pd(&zin[(size_t)4*Ls + k]);
        const __m512d z5 = _mm512_loadu_pd(&zin[(size_t)5*Ls + k]);
        const __m512d z6 = _mm512_loadu_pd(&zin[(size_t)6*Ls + k]);
        const __m512d z7 = _mm512_loadu_pd(&zin[(size_t)7*Ls + k]);
        const __m512d z8 = _mm512_loadu_pd(&zin[(size_t)8*Ls + k]);
        const __m512d z9 = _mm512_loadu_pd(&zin[(size_t)9*Ls + k]);
        const __m512d z11 = _mm512_add_pd(z4, z6);
        const __m512d z13 = _mm512_sub_pd(z4, z6);
        const __m512d z27 = _mm512_sub_pd(z5, z7);
        const __m512d z25 = _mm512_add_pd(z5, z7);
        const __m512d z10 = _mm512_add_pd(z2, z8);
        const __m512d z12 = _mm512_sub_pd(z2, z8);
        const __m512d z14 = _mm512_add_pd(z0, z10);
        const __m512d z16 = _mm512_fmadd_pd(_mm512_set1_pd(0.30901699437494745), z10, z0);
        const __m512d z17 = _mm512_mul_pd(_ZW0_c, z12);
        const __m512d z20 = _mm512_fmadd_pd(_mm512_set1_pd(-0.80901699437494734), z10, z0);
        const __m512d z21 = _mm512_mul_pd(_ZW1_c, z12);
        const __m512d z15 = _mm512_add_pd(z14, z11);
        const __m512d z18 = _mm512_fmadd_pd(_mm512_set1_pd(-0.80901699437494734), z11, z16);
        const __m512d z19 = _mm512_fmadd_pd(_mm512_set1_pd(-0.58778525229247325), z13, z17);
        const __m512d z22 = _mm512_fmadd_pd(_mm512_set1_pd(0.30901699437494723), z11, z20);
        const __m512d z23 = _mm512_fmadd_pd(_mm512_set1_pd(0.95105651629515364), z13, z21);
        const __m512d z26 = _mm512_sub_pd(z3, z9);
        const __m512d z24 = _mm512_add_pd(z3, z9);
        const __m512d z31 = _mm512_mul_pd(_ZW0_c, z26);
        const __m512d z35 = _mm512_mul_pd(_ZW1_c, z26);
        const __m512d z30 = _mm512_fmadd_pd(_mm512_set1_pd(0.30901699437494745), z24, z1);
        const __m512d z34 = _mm512_fmadd_pd(_mm512_set1_pd(-0.80901699437494734), z24, z1);
        const __m512d z33 = _mm512_fmadd_pd(_mm512_set1_pd(-0.58778525229247325), z27, z31);
        const __m512d z37 = _mm512_fmadd_pd(_mm512_set1_pd(0.95105651629515364), z27, z35);
        const __m512d z28 = _mm512_add_pd(z1, z24);
        const __m512d z32 = _mm512_fmadd_pd(_mm512_set1_pd(-0.80901699437494734), z25, z30);
        const __m512d z36 = _mm512_fmadd_pd(_mm512_set1_pd(0.30901699437494723), z25, z34);
        const __m512d z40 = _mm512_mul_pd(_ZW2_c, z33);
        const __m512d z42 = _mm512_mul_pd(_ZW3_c, z33);
        const __m512d z48 = _mm512_mul_pd(_ZW4_c, z37);
        const __m512d z50 = _mm512_mul_pd(_ZW5_c, z37);
        const __m512d z29 = _mm512_add_pd(z28, z25);
        const __m512d z41 = _mm512_fmadd_pd(_mm512_set1_pd(0.80901699437494745), z32, z40);
        const __m512d z43 = _mm512_fmadd_pd(_mm512_set1_pd(-0.58778525229247314), z32, z42);
        const __m512d z49 = _mm512_fmadd_pd(_mm512_set1_pd(0.30901699437494745), z36, z48);
        const __m512d z51 = _mm512_fmadd_pd(_mm512_set1_pd(-0.95105651629515353), z36, z50);
        const __m512d z38 = _mm512_add_pd(z15, z29);
        const __m512d z39 = _mm512_sub_pd(z15, z29);
        const __m512d z44 = _mm512_add_pd(z19, z43);
        const __m512d z45 = _mm512_add_pd(z18, z41);
        const __m512d z52 = _mm512_add_pd(z23, z51);
        const __m512d z53 = _mm512_add_pd(z22, z49);
        const __m512d z54 = _mm512_sub_pd(z51, z23);
        const __m512d z55 = _mm512_sub_pd(z22, z49);
        const __m512d z56 = _mm512_unpacklo_pd(z38, z39);
        const __m512d z57 = _mm512_unpacklo_pd(z45, z44);
        const __m512d z58 = _mm512_unpacklo_pd(z53, z52);
        const __m512d z59 = _mm512_unpacklo_pd(z55, z54);
        const __m512d z60 = _mm512_unpackhi_pd(z38, z39);
        const __m512d z61 = _mm512_unpackhi_pd(z45, z44);
        const __m512d z62 = _mm512_unpackhi_pd(z53, z52);
        const __m512d z63 = _mm512_unpackhi_pd(z55, z54);
        const __m512d z46 = _mm512_sub_pd(z43, z19);
        const __m512d z47 = _mm512_sub_pd(z18, z41);
        const __m512d z80 = _mm512_unpacklo_pd(z47, z46);
        const __m512d z81 = _mm512_unpackhi_pd(z47, z46);
        const __m512d z64 = _mm512_shuffle_f64x2(z56, z57, 0x88);
        const __m512d z65 = _mm512_shuffle_f64x2(z56, z57, 0xDD);
        const __m512d z66 = _mm512_shuffle_f64x2(z58, z59, 0x88);
        const __m512d z68 = _mm512_shuffle_f64x2(z64, z66, 0x88);
        const __m512d z69 = _mm512_shuffle_f64x2(z64, z66, 0xDD);
        const __m512d z67 = _mm512_shuffle_f64x2(z58, z59, 0xDD);
        const __m512d z70 = _mm512_shuffle_f64x2(z65, z67, 0x88);
        const __m512d z71 = _mm512_shuffle_f64x2(z65, z67, 0xDD);
        const __m512d z72 = _mm512_shuffle_f64x2(z60, z61, 0x88);
        const __m512d z73 = _mm512_shuffle_f64x2(z60, z61, 0xDD);
        const __m512d z74 = _mm512_shuffle_f64x2(z62, z63, 0x88);
        const __m512d z76 = _mm512_shuffle_f64x2(z72, z74, 0x88);
        const __m512d z77 = _mm512_shuffle_f64x2(z72, z74, 0xDD);
        const __m512d z75 = _mm512_shuffle_f64x2(z62, z63, 0xDD);
        const __m512d z78 = _mm512_shuffle_f64x2(z73, z75, 0x88);
        const __m512d z79 = _mm512_shuffle_f64x2(z73, z75, 0xDD);
        _mm512_storeu_pd(&zout[2*((size_t)k*OLs + 0)], z68);
        _mm512_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 0)], z76);
        _mm512_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 0)], z70);
        _mm512_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 0)], z78);
        _mm512_storeu_pd(&zout[2*(((size_t)k + 4)*OLs + 0)], z69);
        _mm512_storeu_pd(&zout[2*(((size_t)k + 5)*OLs + 0)], z77);
        _mm512_storeu_pd(&zout[2*(((size_t)k + 6)*OLs + 0)], z71);
        _mm512_storeu_pd(&zout[2*(((size_t)k + 7)*OLs + 0)], z79);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 4)], _mm512_castpd512_pd128(z80));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 4)], _mm512_castpd512_pd128(z81));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 4)], _mm512_extractf64x2_pd(z80, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 4)], _mm512_extractf64x2_pd(z81, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 4)*OLs + 4)], _mm512_extractf64x2_pd(z80, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 5)*OLs + 4)], _mm512_extractf64x2_pd(z81, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 6)*OLs + 4)], _mm512_extractf64x2_pd(z80, 3));
        _mm_storeu_pd(&zout[2*(((size_t)k + 7)*OLs + 4)], _mm512_extractf64x2_pd(z81, 3));
        }
    }
    if (k + 4 <= count) {  /* four columns at 256 bits */
        { /* four real columns at 256 bits */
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
        const __m256d z11 = _mm256_add_pd(z4, z6);
        const __m256d z13 = _mm256_sub_pd(z4, z6);
        const __m256d z27 = _mm256_sub_pd(z5, z7);
        const __m256d z25 = _mm256_add_pd(z5, z7);
        const __m256d z10 = _mm256_add_pd(z2, z8);
        const __m256d z12 = _mm256_sub_pd(z2, z8);
        const __m256d z14 = _mm256_add_pd(z0, z10);
        const __m256d z16 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494745), z10, z0);
        const __m256d z17 = _mm256_mul_pd(_ZW6_c, z12);
        const __m256d z20 = _mm256_fmadd_pd(_mm256_set1_pd(-0.80901699437494734), z10, z0);
        const __m256d z21 = _mm256_mul_pd(_ZW7_c, z12);
        const __m256d z15 = _mm256_add_pd(z14, z11);
        const __m256d z18 = _mm256_fmadd_pd(_mm256_set1_pd(-0.80901699437494734), z11, z16);
        const __m256d z19 = _mm256_fmadd_pd(_mm256_set1_pd(-0.58778525229247325), z13, z17);
        const __m256d z22 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494723), z11, z20);
        const __m256d z23 = _mm256_fmadd_pd(_mm256_set1_pd(0.95105651629515364), z13, z21);
        const __m256d z26 = _mm256_sub_pd(z3, z9);
        const __m256d z24 = _mm256_add_pd(z3, z9);
        const __m256d z31 = _mm256_mul_pd(_ZW6_c, z26);
        const __m256d z35 = _mm256_mul_pd(_ZW7_c, z26);
        const __m256d z30 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494745), z24, z1);
        const __m256d z34 = _mm256_fmadd_pd(_mm256_set1_pd(-0.80901699437494734), z24, z1);
        const __m256d z33 = _mm256_fmadd_pd(_mm256_set1_pd(-0.58778525229247325), z27, z31);
        const __m256d z37 = _mm256_fmadd_pd(_mm256_set1_pd(0.95105651629515364), z27, z35);
        const __m256d z28 = _mm256_add_pd(z1, z24);
        const __m256d z32 = _mm256_fmadd_pd(_mm256_set1_pd(-0.80901699437494734), z25, z30);
        const __m256d z36 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494723), z25, z34);
        const __m256d z40 = _mm256_mul_pd(_ZW8_c, z33);
        const __m256d z42 = _mm256_mul_pd(_ZW9_c, z33);
        const __m256d z48 = _mm256_mul_pd(_ZW10_c, z37);
        const __m256d z50 = _mm256_mul_pd(_ZW11_c, z37);
        const __m256d z29 = _mm256_add_pd(z28, z25);
        const __m256d z41 = _mm256_fmadd_pd(_mm256_set1_pd(0.80901699437494745), z32, z40);
        const __m256d z43 = _mm256_fmadd_pd(_mm256_set1_pd(-0.58778525229247314), z32, z42);
        const __m256d z49 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494745), z36, z48);
        const __m256d z51 = _mm256_fmadd_pd(_mm256_set1_pd(-0.95105651629515353), z36, z50);
        const __m256d z38 = _mm256_add_pd(z15, z29);
        const __m256d z39 = _mm256_sub_pd(z15, z29);
        const __m256d z44 = _mm256_add_pd(z19, z43);
        const __m256d z45 = _mm256_add_pd(z18, z41);
        const __m256d z52 = _mm256_add_pd(z23, z51);
        const __m256d z53 = _mm256_add_pd(z22, z49);
        const __m256d z54 = _mm256_sub_pd(z51, z23);
        const __m256d z55 = _mm256_sub_pd(z22, z49);
        const __m256d z46 = _mm256_sub_pd(z43, z19);
        const __m256d z47 = _mm256_sub_pd(z18, z41);
        const __m256d z72 = _mm256_unpacklo_pd(z47, z46);
        const __m256d z73 = _mm256_unpackhi_pd(z47, z46);
        const __m256d z56 = _mm256_unpacklo_pd(z38, z39);
        const __m256d z57 = _mm256_unpackhi_pd(z38, z39);
        const __m256d z58 = _mm256_unpacklo_pd(z45, z44);
        const __m256d z60 = _mm256_permute2f128_pd(z56, z58, 0x20);
        const __m256d z61 = _mm256_permute2f128_pd(z56, z58, 0x31);
        const __m256d z59 = _mm256_unpackhi_pd(z45, z44);
        const __m256d z62 = _mm256_permute2f128_pd(z57, z59, 0x20);
        const __m256d z63 = _mm256_permute2f128_pd(z57, z59, 0x31);
        const __m256d z64 = _mm256_unpacklo_pd(z53, z52);
        const __m256d z65 = _mm256_unpackhi_pd(z53, z52);
        const __m256d z66 = _mm256_unpacklo_pd(z55, z54);
        const __m256d z68 = _mm256_permute2f128_pd(z64, z66, 0x20);
        const __m256d z69 = _mm256_permute2f128_pd(z64, z66, 0x31);
        const __m256d z67 = _mm256_unpackhi_pd(z55, z54);
        const __m256d z70 = _mm256_permute2f128_pd(z65, z67, 0x20);
        const __m256d z71 = _mm256_permute2f128_pd(z65, z67, 0x31);
        _mm256_storeu_pd(&zout[2*((size_t)k*OLs + 0)], z60);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 0)], z62);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 0)], z61);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 0)], z63);
        _mm256_storeu_pd(&zout[2*((size_t)k*OLs + 2)], z68);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 2)], z70);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 2)], z69);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 2)], z71);
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 4)], _mm256_extractf128_pd(z73, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 4)], _mm256_castpd256_pd128(z73));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 4)], _mm256_extractf128_pd(z72, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 4)], _mm256_castpd256_pd128(z72));
        }
        k += 4;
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
        const __m128d z11 = _mm_add_pd(z4, z6);
        const __m128d z13 = _mm_sub_pd(z4, z6);
        const __m128d z27 = _mm_sub_pd(z5, z7);
        const __m128d z25 = _mm_add_pd(z5, z7);
        const __m128d z10 = _mm_add_pd(z2, z8);
        const __m128d z12 = _mm_sub_pd(z2, z8);
        const __m128d z14 = _mm_add_pd(z0, z10);
        const __m128d z16 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494745), z10, z0);
        const __m128d z17 = _mm_mul_pd(_ZW12_c, z12);
        const __m128d z20 = _mm_fmadd_pd(_mm_set1_pd(-0.80901699437494734), z10, z0);
        const __m128d z21 = _mm_mul_pd(_ZW13_c, z12);
        const __m128d z15 = _mm_add_pd(z14, z11);
        const __m128d z18 = _mm_fmadd_pd(_mm_set1_pd(-0.80901699437494734), z11, z16);
        const __m128d z19 = _mm_fmadd_pd(_mm_set1_pd(-0.58778525229247325), z13, z17);
        const __m128d z22 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494723), z11, z20);
        const __m128d z23 = _mm_fmadd_pd(_mm_set1_pd(0.95105651629515364), z13, z21);
        const __m128d z26 = _mm_sub_pd(z3, z9);
        const __m128d z24 = _mm_add_pd(z3, z9);
        const __m128d z31 = _mm_mul_pd(_ZW12_c, z26);
        const __m128d z35 = _mm_mul_pd(_ZW13_c, z26);
        const __m128d z30 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494745), z24, z1);
        const __m128d z34 = _mm_fmadd_pd(_mm_set1_pd(-0.80901699437494734), z24, z1);
        const __m128d z33 = _mm_fmadd_pd(_mm_set1_pd(-0.58778525229247325), z27, z31);
        const __m128d z37 = _mm_fmadd_pd(_mm_set1_pd(0.95105651629515364), z27, z35);
        const __m128d z28 = _mm_add_pd(z1, z24);
        const __m128d z32 = _mm_fmadd_pd(_mm_set1_pd(-0.80901699437494734), z25, z30);
        const __m128d z36 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494723), z25, z34);
        const __m128d z40 = _mm_mul_pd(_ZW14_c, z33);
        const __m128d z42 = _mm_mul_pd(_ZW15_c, z33);
        const __m128d z48 = _mm_mul_pd(_ZW16_c, z37);
        const __m128d z50 = _mm_mul_pd(_ZW17_c, z37);
        const __m128d z29 = _mm_add_pd(z28, z25);
        const __m128d z41 = _mm_fmadd_pd(_mm_set1_pd(0.80901699437494745), z32, z40);
        const __m128d z43 = _mm_fmadd_pd(_mm_set1_pd(-0.58778525229247314), z32, z42);
        const __m128d z49 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494745), z36, z48);
        const __m128d z51 = _mm_fmadd_pd(_mm_set1_pd(-0.95105651629515353), z36, z50);
        const __m128d z38 = _mm_add_pd(z15, z29);
        const __m128d z39 = _mm_sub_pd(z15, z29);
        const __m128d z56 = _mm_unpacklo_pd(z38, z39);
        const __m128d z57 = _mm_unpackhi_pd(z38, z39);
        const __m128d z44 = _mm_add_pd(z19, z43);
        const __m128d z45 = _mm_add_pd(z18, z41);
        const __m128d z58 = _mm_unpacklo_pd(z45, z44);
        const __m128d z59 = _mm_unpackhi_pd(z45, z44);
        const __m128d z46 = _mm_sub_pd(z43, z19);
        const __m128d z47 = _mm_sub_pd(z18, z41);
        const __m128d z64 = _mm_unpacklo_pd(z47, z46);
        const __m128d z65 = _mm_unpackhi_pd(z47, z46);
        const __m128d z52 = _mm_add_pd(z23, z51);
        const __m128d z53 = _mm_add_pd(z22, z49);
        const __m128d z60 = _mm_unpacklo_pd(z53, z52);
        const __m128d z61 = _mm_unpackhi_pd(z53, z52);
        const __m128d z54 = _mm_sub_pd(z51, z23);
        const __m128d z55 = _mm_sub_pd(z22, z49);
        const __m128d z62 = _mm_unpacklo_pd(z55, z54);
        const __m128d z63 = _mm_unpackhi_pd(z55, z54);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 0)], z56);
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 0)], z57);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 1)], z58);
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 1)], z59);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 2)], z60);
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 2)], z61);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 3)], z62);
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 3)], z63);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 4)], z64);
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 4)], z65);
        }
    }
}
