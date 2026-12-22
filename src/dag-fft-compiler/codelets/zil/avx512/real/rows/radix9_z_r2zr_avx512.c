/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix9_z_r2zr_fwd_avx512 - the forward DFT of 9 real points of each row of a batch.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   Each of `count` rows is one whole real transform. The 9 real values of row k are
 *   zin[k*Ls + j], j = 0..8, and its bins 0..4, the half of the spectrum that a real input does
 *   not repeat, go to zout[2*(k*OLs + p)]. The arithmetic is real throughout, and the bin 0 is
 *   stored with an imaginary part of zero. A lane is a row. In place is legal, with zout = zin
 *   and Ls = 2*OLs.
 *   No twiddle table: tw_re, tw_im, Gs and OGs are not used.
 *   Any count of at least 1. The main loop takes 8 rows for each iteration, then four at 256
 *   bits; the rows that are left run two at a time in 128-bit vectors, and a single last row runs
 *   in both lanes.
 *
 * Figures, one iteration of the main loop: 8 rows
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             43: 13 add/sub, 4 mul, 26 fused multiply-add, 0 sign flips
 *   shuffles               63
 *   loads / stores         24 / 16
 *   values alive at once   17 at most, in the order written
 *   stack, GCC 16.2 -O3    14 stores, 9 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 9 --cil-r2zr --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m512d _ZW0_c = { -0.64278760968653925, -0.64278760968653925, -0.64278760968653925, -0.64278760968653925, -0.64278760968653925, -0.64278760968653925, -0.64278760968653925, -0.64278760968653925 };
static const __m512d _ZW0_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m512d _ZW1_c = { -0.98480775301220802, -0.98480775301220802, -0.98480775301220802, -0.98480775301220802, -0.98480775301220802, -0.98480775301220802, -0.98480775301220802, -0.98480775301220802 };
static const __m512d _ZW1_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m128d _ZW10_c = { -0.34202014332566888, -0.34202014332566888 };
static const __m128d _ZW10_s = { -0, 0 };
static const __m128d _ZW11_c = { -0.86602540378443871, -0.86602540378443871 };
static const __m128d _ZW11_s = { -0, 0 };
static const __m512d _ZW2_c = { -0.86602540378443871, -0.86602540378443871, -0.86602540378443871, -0.86602540378443871, -0.86602540378443871, -0.86602540378443871, -0.86602540378443871, -0.86602540378443871 };
static const __m512d _ZW2_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m512d _ZW3_c = { -0.34202014332566888, -0.34202014332566888, -0.34202014332566888, -0.34202014332566888, -0.34202014332566888, -0.34202014332566888, -0.34202014332566888, -0.34202014332566888 };
static const __m512d _ZW3_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m256d _ZW4_c = { -0.64278760968653925, -0.64278760968653925, -0.64278760968653925, -0.64278760968653925 };
static const __m256d _ZW4_s = { -0, 0, -0, 0 };
static const __m256d _ZW5_c = { -0.98480775301220802, -0.98480775301220802, -0.98480775301220802, -0.98480775301220802 };
static const __m256d _ZW5_s = { -0, 0, -0, 0 };
static const __m256d _ZW6_c = { -0.86602540378443871, -0.86602540378443871, -0.86602540378443871, -0.86602540378443871 };
static const __m256d _ZW6_s = { -0, 0, -0, 0 };
static const __m256d _ZW7_c = { -0.34202014332566888, -0.34202014332566888, -0.34202014332566888, -0.34202014332566888 };
static const __m256d _ZW7_s = { -0, 0, -0, 0 };
static const __m128d _ZW8_c = { -0.64278760968653925, -0.64278760968653925 };
static const __m128d _ZW8_s = { -0, 0 };
static const __m128d _ZW9_c = { -0.98480775301220802, -0.98480775301220802 };
static const __m128d _ZW9_s = { -0, 0 };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix9_z_r2zr_fwd_avx512(
    const double *            zin,
    const double *            zin_unused,
    double       *            zout,
    double       *            zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_re; (void)tw_im; (void)Gs; (void)OGs;
    size_t k = 0;
    for (; k + 8 <= count; k += 8) {
        { /* eight rows */
        const __m512d z0 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu_pd(&zin[(size_t)k*Ls + 0])), _mm256_loadu_pd(&zin[((size_t)k + 2)*Ls + 0]), 1);
        const __m512d z1 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu_pd(&zin[((size_t)k + 1)*Ls + 0])), _mm256_loadu_pd(&zin[((size_t)k + 3)*Ls + 0]), 1);
        const __m512d z2 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu_pd(&zin[((size_t)k + 4)*Ls + 0])), _mm256_loadu_pd(&zin[((size_t)k + 6)*Ls + 0]), 1);
        const __m512d z3 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu_pd(&zin[((size_t)k + 5)*Ls + 0])), _mm256_loadu_pd(&zin[((size_t)k + 7)*Ls + 0]), 1);
        const __m512d z12 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu_pd(&zin[(size_t)k*Ls + 4])), _mm256_loadu_pd(&zin[((size_t)k + 2)*Ls + 4]), 1);
        const __m512d z13 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu_pd(&zin[((size_t)k + 1)*Ls + 4])), _mm256_loadu_pd(&zin[((size_t)k + 3)*Ls + 4]), 1);
        const __m512d z14 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu_pd(&zin[((size_t)k + 4)*Ls + 4])), _mm256_loadu_pd(&zin[((size_t)k + 6)*Ls + 4]), 1);
        const __m512d z15 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu_pd(&zin[((size_t)k + 5)*Ls + 4])), _mm256_loadu_pd(&zin[((size_t)k + 7)*Ls + 4]), 1);
        const __m512d z24 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu_pd(&zin[(size_t)k*Ls + 5])), _mm256_loadu_pd(&zin[((size_t)k + 2)*Ls + 5]), 1);
        const __m512d z25 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu_pd(&zin[((size_t)k + 1)*Ls + 5])), _mm256_loadu_pd(&zin[((size_t)k + 3)*Ls + 5]), 1);
        const __m512d z26 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu_pd(&zin[((size_t)k + 4)*Ls + 5])), _mm256_loadu_pd(&zin[((size_t)k + 6)*Ls + 5]), 1);
        const __m512d z27 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu_pd(&zin[((size_t)k + 5)*Ls + 5])), _mm256_loadu_pd(&zin[((size_t)k + 7)*Ls + 5]), 1);
        const __m512d z79 = _mm512_setzero_pd();
        const __m512d z5 = _mm512_unpackhi_pd(z0, z1);
        const __m512d z4 = _mm512_unpacklo_pd(z0, z1);
        const __m512d z7 = _mm512_unpackhi_pd(z2, z3);
        const __m512d z6 = _mm512_unpacklo_pd(z2, z3);
        const __m512d z10 = _mm512_shuffle_f64x2(z5, z7, 0x88);
        const __m512d z9 = _mm512_shuffle_f64x2(z4, z6, 0xDD);
        const __m512d z11 = _mm512_shuffle_f64x2(z4, z6, 0x88);
        const __m512d z8 = _mm512_shuffle_f64x2(z5, z7, 0xDD);
        const __m512d z17 = _mm512_unpackhi_pd(z12, z13);
        const __m512d z16 = _mm512_unpacklo_pd(z12, z13);
        const __m512d z19 = _mm512_unpackhi_pd(z14, z15);
        const __m512d z18 = _mm512_unpacklo_pd(z14, z15);
        const __m512d z20 = _mm512_shuffle_f64x2(z17, z19, 0xDD);
        const __m512d z21 = _mm512_shuffle_f64x2(z16, z18, 0xDD);
        const __m512d z37 = _mm512_add_pd(z9, z20);
        const __m512d z41 = _mm512_sub_pd(z9, z20);
        const __m512d z22 = _mm512_shuffle_f64x2(z17, z19, 0x88);
        const __m512d z23 = _mm512_shuffle_f64x2(z16, z18, 0x88);
        const __m512d z38 = _mm512_add_pd(z8, z21);
        const __m512d z42 = _mm512_sub_pd(z8, z21);
        const __m512d z39 = _mm512_add_pd(z23, z22);
        const __m512d z43 = _mm512_sub_pd(z23, z22);
        const __m512d z29 = _mm512_unpackhi_pd(z24, z25);
        const __m512d z31 = _mm512_unpackhi_pd(z26, z27);
        const __m512d z32 = _mm512_shuffle_f64x2(z29, z31, 0xDD);
        const __m512d z36 = _mm512_add_pd(z10, z32);
        const __m512d z40 = _mm512_sub_pd(z10, z32);
        const __m512d z44 = _mm512_add_pd(z11, z36);
        const __m512d z48 = _mm512_fmadd_pd(_mm512_set1_pd(0.76604444311897801), z36, z11);
        const __m512d z49 = _mm512_mul_pd(_ZW0_c, z40);
        const __m512d z56 = _mm512_fmadd_pd(_mm512_set1_pd(0.17364817766693041), z36, z11);
        const __m512d z57 = _mm512_mul_pd(_ZW1_c, z40);
        const __m512d z64 = _mm512_fmadd_pd(_mm512_set1_pd(-0.49999999999999978), z36, z11);
        const __m512d z65 = _mm512_mul_pd(_ZW2_c, z40);
        const __m512d z45 = _mm512_add_pd(z44, z37);
        const __m512d z50 = _mm512_fmadd_pd(_mm512_set1_pd(0.17364817766693041), z37, z48);
        const __m512d z51 = _mm512_fmadd_pd(_mm512_set1_pd(-0.98480775301220802), z41, z49);
        const __m512d z58 = _mm512_fmadd_pd(_mm512_set1_pd(-0.93969262078590832), z37, z56);
        const __m512d z59 = _mm512_fmadd_pd(_mm512_set1_pd(-0.34202014332566888), z41, z57);
        const __m512d z66 = _mm512_fmadd_pd(_mm512_set1_pd(-0.50000000000000044), z37, z64);
        const __m512d z71 = _mm512_fmadd_pd(_mm512_set1_pd(-0.93969262078590832), z36, z11);
        const __m512d z72 = _mm512_mul_pd(_ZW3_c, z40);
        const __m512d z46 = _mm512_add_pd(z45, z38);
        const __m512d z52 = _mm512_fmadd_pd(_mm512_set1_pd(-0.49999999999999978), z38, z50);
        const __m512d z53 = _mm512_fmadd_pd(_mm512_set1_pd(-0.86602540378443871), z42, z51);
        const __m512d z60 = _mm512_fmadd_pd(_mm512_set1_pd(-0.50000000000000044), z38, z58);
        const __m512d z61 = _mm512_fmadd_pd(_mm512_set1_pd(0.86602540378443837), z42, z59);
        const __m512d z67 = _mm512_fmadd_pd(_mm512_set1_pd(0.86602540378443837), z41, z65);
        const __m512d z68 = _mm512_add_pd(z66, z38);
        const __m512d z47 = _mm512_add_pd(z46, z39);
        const __m512d z54 = _mm512_fmadd_pd(_mm512_set1_pd(-0.93969262078590832), z39, z52);
        const __m512d z55 = _mm512_fmadd_pd(_mm512_set1_pd(-0.34202014332566888), z43, z53);
        const __m512d z62 = _mm512_fmadd_pd(_mm512_set1_pd(0.76604444311897779), z39, z60);
        const __m512d z63 = _mm512_fmadd_pd(_mm512_set1_pd(0.64278760968653958), z43, z61);
        const __m512d z69 = _mm512_fmadd_pd(_mm512_set1_pd(-0.49999999999999978), z39, z68);
        const __m512d z70 = _mm512_fmadd_pd(_mm512_set1_pd(-0.86602540378443871), z43, z67);
        const __m512d z73 = _mm512_fmadd_pd(_mm512_set1_pd(0.76604444311897779), z37, z71);
        const __m512d z74 = _mm512_fmadd_pd(_mm512_set1_pd(0.64278760968653958), z41, z72);
        const __m512d z75 = _mm512_fmadd_pd(_mm512_set1_pd(-0.49999999999999978), z38, z73);
        const __m512d z76 = _mm512_fmadd_pd(_mm512_set1_pd(-0.86602540378443871), z42, z74);
        const __m512d z81 = _mm512_unpacklo_pd(z54, z55);
        const __m512d z82 = _mm512_unpacklo_pd(z62, z63);
        const __m512d z83 = _mm512_unpacklo_pd(z69, z70);
        const __m512d z85 = _mm512_unpackhi_pd(z54, z55);
        const __m512d z86 = _mm512_unpackhi_pd(z62, z63);
        const __m512d z87 = _mm512_unpackhi_pd(z69, z70);
        const __m512d z77 = _mm512_fmadd_pd(_mm512_set1_pd(0.17364817766692997), z39, z75);
        const __m512d z78 = _mm512_fmadd_pd(_mm512_set1_pd(0.98480775301220813), z43, z76);
        const __m512d z104 = _mm512_unpacklo_pd(z77, z78);
        const __m512d z105 = _mm512_unpackhi_pd(z77, z78);
        const __m512d z90 = _mm512_shuffle_f64x2(z82, z83, 0x88);
        const __m512d z91 = _mm512_shuffle_f64x2(z82, z83, 0xDD);
        const __m512d z98 = _mm512_shuffle_f64x2(z86, z87, 0x88);
        const __m512d z99 = _mm512_shuffle_f64x2(z86, z87, 0xDD);
        const __m512d z80 = _mm512_unpacklo_pd(z47, z79);
        const __m512d z84 = _mm512_unpackhi_pd(z47, z79);
        const __m512d z88 = _mm512_shuffle_f64x2(z80, z81, 0x88);
        const __m512d z92 = _mm512_shuffle_f64x2(z88, z90, 0x88);
        const __m512d z93 = _mm512_shuffle_f64x2(z88, z90, 0xDD);
        const __m512d z89 = _mm512_shuffle_f64x2(z80, z81, 0xDD);
        const __m512d z94 = _mm512_shuffle_f64x2(z89, z91, 0x88);
        const __m512d z95 = _mm512_shuffle_f64x2(z89, z91, 0xDD);
        const __m512d z96 = _mm512_shuffle_f64x2(z84, z85, 0x88);
        const __m512d z100 = _mm512_shuffle_f64x2(z96, z98, 0x88);
        const __m512d z101 = _mm512_shuffle_f64x2(z96, z98, 0xDD);
        const __m512d z97 = _mm512_shuffle_f64x2(z84, z85, 0xDD);
        const __m512d z102 = _mm512_shuffle_f64x2(z97, z99, 0x88);
        const __m512d z103 = _mm512_shuffle_f64x2(z97, z99, 0xDD);
        _mm512_storeu_pd(&zout[2*((size_t)k*OLs + 0)], z92);
        _mm512_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 0)], z100);
        _mm512_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 0)], z94);
        _mm512_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 0)], z102);
        _mm512_storeu_pd(&zout[2*(((size_t)k + 4)*OLs + 0)], z93);
        _mm512_storeu_pd(&zout[2*(((size_t)k + 5)*OLs + 0)], z101);
        _mm512_storeu_pd(&zout[2*(((size_t)k + 6)*OLs + 0)], z95);
        _mm512_storeu_pd(&zout[2*(((size_t)k + 7)*OLs + 0)], z103);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 4)], _mm512_castpd512_pd128(z104));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 4)], _mm512_castpd512_pd128(z105));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 4)], _mm512_extractf64x2_pd(z104, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 4)], _mm512_extractf64x2_pd(z105, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 4)*OLs + 4)], _mm512_extractf64x2_pd(z104, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 5)*OLs + 4)], _mm512_extractf64x2_pd(z105, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 6)*OLs + 4)], _mm512_extractf64x2_pd(z104, 3));
        _mm_storeu_pd(&zout[2*(((size_t)k + 7)*OLs + 4)], _mm512_extractf64x2_pd(z105, 3));
        }
    }
    if (k + 4 <= count) {  /* four rows at 256 bits */
        { /* four rows at 256 bits */
        const __m256d z0 = _mm256_loadu_pd(&zin[(size_t)k*Ls + 0]);
        const __m256d z1 = _mm256_loadu_pd(&zin[((size_t)k + 1)*Ls + 0]);
        const __m256d z2 = _mm256_loadu_pd(&zin[((size_t)k + 2)*Ls + 0]);
        const __m256d z3 = _mm256_loadu_pd(&zin[((size_t)k + 3)*Ls + 0]);
        const __m256d z12 = _mm256_loadu_pd(&zin[(size_t)k*Ls + 4]);
        const __m256d z13 = _mm256_loadu_pd(&zin[((size_t)k + 1)*Ls + 4]);
        const __m256d z14 = _mm256_loadu_pd(&zin[((size_t)k + 2)*Ls + 4]);
        const __m256d z15 = _mm256_loadu_pd(&zin[((size_t)k + 3)*Ls + 4]);
        const __m256d z24 = _mm256_loadu_pd(&zin[(size_t)k*Ls + 5]);
        const __m256d z25 = _mm256_loadu_pd(&zin[((size_t)k + 1)*Ls + 5]);
        const __m256d z26 = _mm256_loadu_pd(&zin[((size_t)k + 2)*Ls + 5]);
        const __m256d z27 = _mm256_loadu_pd(&zin[((size_t)k + 3)*Ls + 5]);
        const __m256d z79 = _mm256_setzero_pd();
        const __m256d z5 = _mm256_unpackhi_pd(z0, z1);
        const __m256d z4 = _mm256_unpacklo_pd(z0, z1);
        const __m256d z7 = _mm256_unpackhi_pd(z2, z3);
        const __m256d z6 = _mm256_unpacklo_pd(z2, z3);
        const __m256d z10 = _mm256_permute2f128_pd(z5, z7, 0x20);
        const __m256d z9 = _mm256_permute2f128_pd(z4, z6, 0x31);
        const __m256d z11 = _mm256_permute2f128_pd(z4, z6, 0x20);
        const __m256d z8 = _mm256_permute2f128_pd(z5, z7, 0x31);
        const __m256d z17 = _mm256_unpackhi_pd(z12, z13);
        const __m256d z16 = _mm256_unpacklo_pd(z12, z13);
        const __m256d z19 = _mm256_unpackhi_pd(z14, z15);
        const __m256d z18 = _mm256_unpacklo_pd(z14, z15);
        const __m256d z20 = _mm256_permute2f128_pd(z17, z19, 0x31);
        const __m256d z21 = _mm256_permute2f128_pd(z16, z18, 0x31);
        const __m256d z37 = _mm256_add_pd(z9, z20);
        const __m256d z41 = _mm256_sub_pd(z9, z20);
        const __m256d z22 = _mm256_permute2f128_pd(z17, z19, 0x20);
        const __m256d z23 = _mm256_permute2f128_pd(z16, z18, 0x20);
        const __m256d z38 = _mm256_add_pd(z8, z21);
        const __m256d z42 = _mm256_sub_pd(z8, z21);
        const __m256d z39 = _mm256_add_pd(z23, z22);
        const __m256d z43 = _mm256_sub_pd(z23, z22);
        const __m256d z29 = _mm256_unpackhi_pd(z24, z25);
        const __m256d z31 = _mm256_unpackhi_pd(z26, z27);
        const __m256d z32 = _mm256_permute2f128_pd(z29, z31, 0x31);
        const __m256d z36 = _mm256_add_pd(z10, z32);
        const __m256d z40 = _mm256_sub_pd(z10, z32);
        const __m256d z44 = _mm256_add_pd(z11, z36);
        const __m256d z48 = _mm256_fmadd_pd(_mm256_set1_pd(0.76604444311897801), z36, z11);
        const __m256d z49 = _mm256_mul_pd(_ZW4_c, z40);
        const __m256d z56 = _mm256_fmadd_pd(_mm256_set1_pd(0.17364817766693041), z36, z11);
        const __m256d z57 = _mm256_mul_pd(_ZW5_c, z40);
        const __m256d z64 = _mm256_fmadd_pd(_mm256_set1_pd(-0.49999999999999978), z36, z11);
        const __m256d z65 = _mm256_mul_pd(_ZW6_c, z40);
        const __m256d z71 = _mm256_fmadd_pd(_mm256_set1_pd(-0.93969262078590832), z36, z11);
        const __m256d z72 = _mm256_mul_pd(_ZW7_c, z40);
        const __m256d z45 = _mm256_add_pd(z44, z37);
        const __m256d z50 = _mm256_fmadd_pd(_mm256_set1_pd(0.17364817766693041), z37, z48);
        const __m256d z51 = _mm256_fmadd_pd(_mm256_set1_pd(-0.98480775301220802), z41, z49);
        const __m256d z58 = _mm256_fmadd_pd(_mm256_set1_pd(-0.93969262078590832), z37, z56);
        const __m256d z59 = _mm256_fmadd_pd(_mm256_set1_pd(-0.34202014332566888), z41, z57);
        const __m256d z66 = _mm256_fmadd_pd(_mm256_set1_pd(-0.50000000000000044), z37, z64);
        const __m256d z46 = _mm256_add_pd(z45, z38);
        const __m256d z52 = _mm256_fmadd_pd(_mm256_set1_pd(-0.49999999999999978), z38, z50);
        const __m256d z53 = _mm256_fmadd_pd(_mm256_set1_pd(-0.86602540378443871), z42, z51);
        const __m256d z60 = _mm256_fmadd_pd(_mm256_set1_pd(-0.50000000000000044), z38, z58);
        const __m256d z61 = _mm256_fmadd_pd(_mm256_set1_pd(0.86602540378443837), z42, z59);
        const __m256d z67 = _mm256_fmadd_pd(_mm256_set1_pd(0.86602540378443837), z41, z65);
        const __m256d z68 = _mm256_add_pd(z66, z38);
        const __m256d z73 = _mm256_fmadd_pd(_mm256_set1_pd(0.76604444311897779), z37, z71);
        const __m256d z74 = _mm256_fmadd_pd(_mm256_set1_pd(0.64278760968653958), z41, z72);
        const __m256d z47 = _mm256_add_pd(z46, z39);
        const __m256d z54 = _mm256_fmadd_pd(_mm256_set1_pd(-0.93969262078590832), z39, z52);
        const __m256d z55 = _mm256_fmadd_pd(_mm256_set1_pd(-0.34202014332566888), z43, z53);
        const __m256d z62 = _mm256_fmadd_pd(_mm256_set1_pd(0.76604444311897779), z39, z60);
        const __m256d z63 = _mm256_fmadd_pd(_mm256_set1_pd(0.64278760968653958), z43, z61);
        const __m256d z69 = _mm256_fmadd_pd(_mm256_set1_pd(-0.49999999999999978), z39, z68);
        const __m256d z70 = _mm256_fmadd_pd(_mm256_set1_pd(-0.86602540378443871), z43, z67);
        const __m256d z75 = _mm256_fmadd_pd(_mm256_set1_pd(-0.49999999999999978), z38, z73);
        const __m256d z76 = _mm256_fmadd_pd(_mm256_set1_pd(-0.86602540378443871), z42, z74);
        const __m256d z77 = _mm256_fmadd_pd(_mm256_set1_pd(0.17364817766692997), z39, z75);
        const __m256d z78 = _mm256_fmadd_pd(_mm256_set1_pd(0.98480775301220813), z43, z76);
        const __m256d z96 = _mm256_unpacklo_pd(z77, z78);
        const __m256d z97 = _mm256_unpackhi_pd(z77, z78);
        const __m256d z82 = _mm256_unpacklo_pd(z54, z55);
        const __m256d z83 = _mm256_unpackhi_pd(z54, z55);
        const __m256d z88 = _mm256_unpacklo_pd(z62, z63);
        const __m256d z89 = _mm256_unpackhi_pd(z62, z63);
        const __m256d z90 = _mm256_unpacklo_pd(z69, z70);
        const __m256d z92 = _mm256_permute2f128_pd(z88, z90, 0x20);
        const __m256d z93 = _mm256_permute2f128_pd(z88, z90, 0x31);
        const __m256d z91 = _mm256_unpackhi_pd(z69, z70);
        const __m256d z94 = _mm256_permute2f128_pd(z89, z91, 0x20);
        const __m256d z95 = _mm256_permute2f128_pd(z89, z91, 0x31);
        const __m256d z80 = _mm256_unpacklo_pd(z47, z79);
        const __m256d z84 = _mm256_permute2f128_pd(z80, z82, 0x20);
        const __m256d z85 = _mm256_permute2f128_pd(z80, z82, 0x31);
        const __m256d z81 = _mm256_unpackhi_pd(z47, z79);
        const __m256d z86 = _mm256_permute2f128_pd(z81, z83, 0x20);
        const __m256d z87 = _mm256_permute2f128_pd(z81, z83, 0x31);
        _mm256_storeu_pd(&zout[2*((size_t)k*OLs + 0)], z84);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 0)], z86);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 0)], z85);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 0)], z87);
        _mm256_storeu_pd(&zout[2*((size_t)k*OLs + 2)], z92);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 2)], z94);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 2)], z93);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 2)], z95);
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 4)], _mm256_extractf128_pd(z97, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 4)], _mm256_castpd256_pd128(z97));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 4)], _mm256_extractf128_pd(z96, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 4)], _mm256_castpd256_pd128(z96));
        }
        k += 4;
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
        const __m128d z16 = _mm_loadu_pd(&x0[7]);
        const __m128d z17 = _mm_loadu_pd(&x1[7]);
        const __m128d z63 = _mm_setzero_pd();
        const __m128d z2 = _mm_unpackhi_pd(z0, z1);
        const __m128d z3 = _mm_unpacklo_pd(z0, z1);
        const __m128d z7 = _mm_unpacklo_pd(z4, z5);
        const __m128d z6 = _mm_unpackhi_pd(z4, z5);
        const __m128d z10 = _mm_unpackhi_pd(z8, z9);
        const __m128d z11 = _mm_unpacklo_pd(z8, z9);
        const __m128d z23 = _mm_add_pd(z11, z10);
        const __m128d z27 = _mm_sub_pd(z11, z10);
        const __m128d z14 = _mm_unpackhi_pd(z12, z13);
        const __m128d z15 = _mm_unpacklo_pd(z12, z13);
        const __m128d z21 = _mm_add_pd(z7, z14);
        const __m128d z25 = _mm_sub_pd(z7, z14);
        const __m128d z22 = _mm_add_pd(z6, z15);
        const __m128d z26 = _mm_sub_pd(z6, z15);
        const __m128d z18 = _mm_unpackhi_pd(z16, z17);
        const __m128d z20 = _mm_add_pd(z2, z18);
        const __m128d z24 = _mm_sub_pd(z2, z18);
        const __m128d z28 = _mm_add_pd(z3, z20);
        const __m128d z32 = _mm_fmadd_pd(_mm_set1_pd(0.76604444311897801), z20, z3);
        const __m128d z33 = _mm_mul_pd(_ZW8_c, z24);
        const __m128d z40 = _mm_fmadd_pd(_mm_set1_pd(0.17364817766693041), z20, z3);
        const __m128d z41 = _mm_mul_pd(_ZW9_c, z24);
        const __m128d z48 = _mm_fmadd_pd(_mm_set1_pd(-0.49999999999999978), z20, z3);
        const __m128d z55 = _mm_fmadd_pd(_mm_set1_pd(-0.93969262078590832), z20, z3);
        const __m128d z56 = _mm_mul_pd(_ZW10_c, z24);
        const __m128d z49 = _mm_mul_pd(_ZW11_c, z24);
        const __m128d z29 = _mm_add_pd(z28, z21);
        const __m128d z34 = _mm_fmadd_pd(_mm_set1_pd(0.17364817766693041), z21, z32);
        const __m128d z35 = _mm_fmadd_pd(_mm_set1_pd(-0.98480775301220802), z25, z33);
        const __m128d z42 = _mm_fmadd_pd(_mm_set1_pd(-0.93969262078590832), z21, z40);
        const __m128d z43 = _mm_fmadd_pd(_mm_set1_pd(-0.34202014332566888), z25, z41);
        const __m128d z50 = _mm_fmadd_pd(_mm_set1_pd(-0.50000000000000044), z21, z48);
        const __m128d z57 = _mm_fmadd_pd(_mm_set1_pd(0.76604444311897779), z21, z55);
        const __m128d z58 = _mm_fmadd_pd(_mm_set1_pd(0.64278760968653958), z25, z56);
        const __m128d z30 = _mm_add_pd(z29, z22);
        const __m128d z36 = _mm_fmadd_pd(_mm_set1_pd(-0.49999999999999978), z22, z34);
        const __m128d z37 = _mm_fmadd_pd(_mm_set1_pd(-0.86602540378443871), z26, z35);
        const __m128d z44 = _mm_fmadd_pd(_mm_set1_pd(-0.50000000000000044), z22, z42);
        const __m128d z45 = _mm_fmadd_pd(_mm_set1_pd(0.86602540378443837), z26, z43);
        const __m128d z51 = _mm_fmadd_pd(_mm_set1_pd(0.86602540378443837), z25, z49);
        const __m128d z52 = _mm_add_pd(z50, z22);
        const __m128d z59 = _mm_fmadd_pd(_mm_set1_pd(-0.49999999999999978), z22, z57);
        const __m128d z60 = _mm_fmadd_pd(_mm_set1_pd(-0.86602540378443871), z26, z58);
        const __m128d z31 = _mm_add_pd(z30, z23);
        const __m128d z38 = _mm_fmadd_pd(_mm_set1_pd(-0.93969262078590832), z23, z36);
        const __m128d z39 = _mm_fmadd_pd(_mm_set1_pd(-0.34202014332566888), z27, z37);
        const __m128d z66 = _mm_unpacklo_pd(z38, z39);
        const __m128d z67 = _mm_unpackhi_pd(z38, z39);
        const __m128d z46 = _mm_fmadd_pd(_mm_set1_pd(0.76604444311897779), z23, z44);
        const __m128d z47 = _mm_fmadd_pd(_mm_set1_pd(0.64278760968653958), z27, z45);
        const __m128d z68 = _mm_unpacklo_pd(z46, z47);
        const __m128d z69 = _mm_unpackhi_pd(z46, z47);
        const __m128d z53 = _mm_fmadd_pd(_mm_set1_pd(-0.49999999999999978), z23, z52);
        const __m128d z54 = _mm_fmadd_pd(_mm_set1_pd(-0.86602540378443871), z27, z51);
        const __m128d z70 = _mm_unpacklo_pd(z53, z54);
        const __m128d z71 = _mm_unpackhi_pd(z53, z54);
        const __m128d z61 = _mm_fmadd_pd(_mm_set1_pd(0.17364817766692997), z23, z59);
        const __m128d z62 = _mm_fmadd_pd(_mm_set1_pd(0.98480775301220813), z27, z60);
        const __m128d z72 = _mm_unpacklo_pd(z61, z62);
        const __m128d z73 = _mm_unpackhi_pd(z61, z62);
        const __m128d z64 = _mm_unpacklo_pd(z31, z63);
        const __m128d z65 = _mm_unpackhi_pd(z31, z63);
        _mm_storeu_pd(&y0[0], z64);
        _mm_storeu_pd(&y1[0], z65);
        _mm_storeu_pd(&y0[2], z66);
        _mm_storeu_pd(&y1[2], z67);
        _mm_storeu_pd(&y0[4], z68);
        _mm_storeu_pd(&y1[4], z69);
        _mm_storeu_pd(&y0[6], z70);
        _mm_storeu_pd(&y1[6], z71);
        _mm_storeu_pd(&y0[8], z72);
        _mm_storeu_pd(&y1[8], z73);
        }
        k += 2;
    }
}
