/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix11_z_r2zr_fwd_avx512 - the forward DFT of 11 real points of each row of a batch.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   Each of `count` rows is one whole real transform. The 11 real values of row k are
 *   zin[k*Ls + j], j = 0..10, and its bins 0..5, the half of the spectrum that a real input does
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
 *   arithmetic             65: 15 add/sub, 5 mul, 45 fused multiply-add, 0 sign flips
 *   shuffles               75
 *   loads / stores         24 / 24
 *   values alive at once   21 at most, in the order written
 *   stack, GCC 16.2 -O3    17 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 11 --cil-r2zr --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m512d _ZW0_c = { -0.54064081745559756, -0.54064081745559756, -0.54064081745559756, -0.54064081745559756, -0.54064081745559756, -0.54064081745559756, -0.54064081745559756, -0.54064081745559756 };
static const __m512d _ZW0_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m512d _ZW1_c = { -0.90963199535451833, -0.90963199535451833, -0.90963199535451833, -0.90963199535451833, -0.90963199535451833, -0.90963199535451833, -0.90963199535451833, -0.90963199535451833 };
static const __m512d _ZW1_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m128d _ZW10_c = { -0.54064081745559756, -0.54064081745559756 };
static const __m128d _ZW10_s = { -0, 0 };
static const __m128d _ZW11_c = { -0.90963199535451833, -0.90963199535451833 };
static const __m128d _ZW11_s = { -0, 0 };
static const __m128d _ZW12_c = { -0.9898214418809328, -0.9898214418809328 };
static const __m128d _ZW12_s = { -0, 0 };
static const __m128d _ZW13_c = { -0.75574957435425827, -0.75574957435425827 };
static const __m128d _ZW13_s = { -0, 0 };
static const __m128d _ZW14_c = { -0.28173255684142967, -0.28173255684142967 };
static const __m128d _ZW14_s = { -0, 0 };
static const __m512d _ZW2_c = { -0.9898214418809328, -0.9898214418809328, -0.9898214418809328, -0.9898214418809328, -0.9898214418809328, -0.9898214418809328, -0.9898214418809328, -0.9898214418809328 };
static const __m512d _ZW2_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m512d _ZW3_c = { -0.75574957435425827, -0.75574957435425827, -0.75574957435425827, -0.75574957435425827, -0.75574957435425827, -0.75574957435425827, -0.75574957435425827, -0.75574957435425827 };
static const __m512d _ZW3_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m512d _ZW4_c = { -0.28173255684142967, -0.28173255684142967, -0.28173255684142967, -0.28173255684142967, -0.28173255684142967, -0.28173255684142967, -0.28173255684142967, -0.28173255684142967 };
static const __m512d _ZW4_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m256d _ZW5_c = { -0.54064081745559756, -0.54064081745559756, -0.54064081745559756, -0.54064081745559756 };
static const __m256d _ZW5_s = { -0, 0, -0, 0 };
static const __m256d _ZW6_c = { -0.90963199535451833, -0.90963199535451833, -0.90963199535451833, -0.90963199535451833 };
static const __m256d _ZW6_s = { -0, 0, -0, 0 };
static const __m256d _ZW7_c = { -0.9898214418809328, -0.9898214418809328, -0.9898214418809328, -0.9898214418809328 };
static const __m256d _ZW7_s = { -0, 0, -0, 0 };
static const __m256d _ZW8_c = { -0.75574957435425827, -0.75574957435425827, -0.75574957435425827, -0.75574957435425827 };
static const __m256d _ZW8_s = { -0, 0, -0, 0 };
static const __m256d _ZW9_c = { -0.28173255684142967, -0.28173255684142967, -0.28173255684142967, -0.28173255684142967 };
static const __m256d _ZW9_s = { -0, 0, -0, 0 };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix11_z_r2zr_fwd_avx512(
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
        const __m512d z24 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu_pd(&zin[(size_t)k*Ls + 7])), _mm256_loadu_pd(&zin[((size_t)k + 2)*Ls + 7]), 1);
        const __m512d z25 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu_pd(&zin[((size_t)k + 1)*Ls + 7])), _mm256_loadu_pd(&zin[((size_t)k + 3)*Ls + 7]), 1);
        const __m512d z26 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu_pd(&zin[((size_t)k + 4)*Ls + 7])), _mm256_loadu_pd(&zin[((size_t)k + 6)*Ls + 7]), 1);
        const __m512d z27 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu_pd(&zin[((size_t)k + 5)*Ls + 7])), _mm256_loadu_pd(&zin[((size_t)k + 7)*Ls + 7]), 1);
        const __m512d z101 = _mm512_setzero_pd();
        const __m512d z5 = _mm512_unpackhi_pd(z0, z1);
        const __m512d z4 = _mm512_unpacklo_pd(z0, z1);
        const __m512d z7 = _mm512_unpackhi_pd(z2, z3);
        const __m512d z6 = _mm512_unpacklo_pd(z2, z3);
        const __m512d z10 = _mm512_shuffle_f64x2(z5, z7, 0x88);
        const __m512d z9 = _mm512_shuffle_f64x2(z4, z6, 0xDD);
        const __m512d z11 = _mm512_shuffle_f64x2(z4, z6, 0x88);
        const __m512d z8 = _mm512_shuffle_f64x2(z5, z7, 0xDD);
        const __m512d z16 = _mm512_unpacklo_pd(z12, z13);
        const __m512d z17 = _mm512_unpackhi_pd(z12, z13);
        const __m512d z18 = _mm512_unpacklo_pd(z14, z15);
        const __m512d z19 = _mm512_unpackhi_pd(z14, z15);
        const __m512d z20 = _mm512_shuffle_f64x2(z17, z19, 0xDD);
        const __m512d z23 = _mm512_shuffle_f64x2(z16, z18, 0x88);
        const __m512d z21 = _mm512_shuffle_f64x2(z16, z18, 0xDD);
        const __m512d z22 = _mm512_shuffle_f64x2(z17, z19, 0x88);
        const __m512d z39 = _mm512_add_pd(z23, z20);
        const __m512d z44 = _mm512_sub_pd(z23, z20);
        const __m512d z40 = _mm512_add_pd(z22, z21);
        const __m512d z45 = _mm512_sub_pd(z22, z21);
        const __m512d z29 = _mm512_unpackhi_pd(z24, z25);
        const __m512d z28 = _mm512_unpacklo_pd(z24, z25);
        const __m512d z31 = _mm512_unpackhi_pd(z26, z27);
        const __m512d z30 = _mm512_unpacklo_pd(z26, z27);
        const __m512d z32 = _mm512_shuffle_f64x2(z29, z31, 0xDD);
        const __m512d z33 = _mm512_shuffle_f64x2(z28, z30, 0xDD);
        const __m512d z36 = _mm512_add_pd(z10, z32);
        const __m512d z41 = _mm512_sub_pd(z10, z32);
        const __m512d z34 = _mm512_shuffle_f64x2(z29, z31, 0x88);
        const __m512d z37 = _mm512_add_pd(z9, z33);
        const __m512d z42 = _mm512_sub_pd(z9, z33);
        const __m512d z46 = _mm512_add_pd(z11, z36);
        const __m512d z51 = _mm512_fmadd_pd(_mm512_set1_pd(0.84125353283118121), z36, z11);
        const __m512d z52 = _mm512_mul_pd(_ZW0_c, z41);
        const __m512d z61 = _mm512_fmadd_pd(_mm512_set1_pd(0.41541501300188644), z36, z11);
        const __m512d z62 = _mm512_mul_pd(_ZW1_c, z41);
        const __m512d z71 = _mm512_fmadd_pd(_mm512_set1_pd(-0.142314838273285), z36, z11);
        const __m512d z72 = _mm512_mul_pd(_ZW2_c, z41);
        const __m512d z38 = _mm512_add_pd(z8, z34);
        const __m512d z43 = _mm512_sub_pd(z8, z34);
        const __m512d z47 = _mm512_add_pd(z46, z37);
        const __m512d z53 = _mm512_fmadd_pd(_mm512_set1_pd(0.41541501300188644), z37, z51);
        const __m512d z54 = _mm512_fmadd_pd(_mm512_set1_pd(-0.90963199535451833), z42, z52);
        const __m512d z63 = _mm512_fmadd_pd(_mm512_set1_pd(-0.65486073394528499), z37, z61);
        const __m512d z64 = _mm512_fmadd_pd(_mm512_set1_pd(-0.75574957435425827), z42, z62);
        const __m512d z73 = _mm512_fmadd_pd(_mm512_set1_pd(-0.95949297361449748), z37, z71);
        const __m512d z74 = _mm512_fmadd_pd(_mm512_set1_pd(0.28173255684142939), z42, z72);
        const __m512d z81 = _mm512_fmadd_pd(_mm512_set1_pd(-0.65486073394528499), z36, z11);
        const __m512d z82 = _mm512_mul_pd(_ZW3_c, z41);
        const __m512d z91 = _mm512_fmadd_pd(_mm512_set1_pd(-0.95949297361449737), z36, z11);
        const __m512d z92 = _mm512_mul_pd(_ZW4_c, z41);
        const __m512d z48 = _mm512_add_pd(z47, z38);
        const __m512d z55 = _mm512_fmadd_pd(_mm512_set1_pd(-0.142314838273285), z38, z53);
        const __m512d z56 = _mm512_fmadd_pd(_mm512_set1_pd(-0.9898214418809328), z43, z54);
        const __m512d z65 = _mm512_fmadd_pd(_mm512_set1_pd(-0.95949297361449748), z38, z63);
        const __m512d z66 = _mm512_fmadd_pd(_mm512_set1_pd(0.28173255684142939), z43, z64);
        const __m512d z75 = _mm512_fmadd_pd(_mm512_set1_pd(0.41541501300188605), z38, z73);
        const __m512d z76 = _mm512_fmadd_pd(_mm512_set1_pd(0.90963199535451855), z43, z74);
        const __m512d z49 = _mm512_add_pd(z48, z39);
        const __m512d z57 = _mm512_fmadd_pd(_mm512_set1_pd(-0.65486073394528499), z39, z55);
        const __m512d z58 = _mm512_fmadd_pd(_mm512_set1_pd(-0.75574957435425827), z44, z56);
        const __m512d z67 = _mm512_fmadd_pd(_mm512_set1_pd(-0.14231483827328523), z39, z65);
        const __m512d z68 = _mm512_fmadd_pd(_mm512_set1_pd(0.98982144188093268), z44, z66);
        const __m512d z77 = _mm512_fmadd_pd(_mm512_set1_pd(0.84125353283118121), z39, z75);
        const __m512d z78 = _mm512_fmadd_pd(_mm512_set1_pd(-0.54064081745559756), z44, z76);
        const __m512d z83 = _mm512_fmadd_pd(_mm512_set1_pd(-0.14231483827328523), z37, z81);
        const __m512d z84 = _mm512_fmadd_pd(_mm512_set1_pd(0.98982144188093268), z42, z82);
        const __m512d z93 = _mm512_fmadd_pd(_mm512_set1_pd(0.84125353283118121), z37, z91);
        const __m512d z94 = _mm512_fmadd_pd(_mm512_set1_pd(0.54064081745559744), z42, z92);
        const __m512d z50 = _mm512_add_pd(z49, z40);
        const __m512d z59 = _mm512_fmadd_pd(_mm512_set1_pd(-0.95949297361449737), z40, z57);
        const __m512d z60 = _mm512_fmadd_pd(_mm512_set1_pd(-0.28173255684142967), z45, z58);
        const __m512d z69 = _mm512_fmadd_pd(_mm512_set1_pd(0.84125353283118121), z40, z67);
        const __m512d z70 = _mm512_fmadd_pd(_mm512_set1_pd(0.54064081745559744), z45, z68);
        const __m512d z79 = _mm512_fmadd_pd(_mm512_set1_pd(-0.65486073394528499), z40, z77);
        const __m512d z80 = _mm512_fmadd_pd(_mm512_set1_pd(-0.75574957435425827), z45, z78);
        const __m512d z85 = _mm512_fmadd_pd(_mm512_set1_pd(0.84125353283118121), z38, z83);
        const __m512d z86 = _mm512_fmadd_pd(_mm512_set1_pd(-0.54064081745559756), z43, z84);
        const __m512d z95 = _mm512_fmadd_pd(_mm512_set1_pd(-0.65486073394528499), z38, z93);
        const __m512d z96 = _mm512_fmadd_pd(_mm512_set1_pd(-0.75574957435425827), z43, z94);
        const __m512d z87 = _mm512_fmadd_pd(_mm512_set1_pd(-0.95949297361449737), z39, z85);
        const __m512d z88 = _mm512_fmadd_pd(_mm512_set1_pd(-0.28173255684142967), z44, z86);
        const __m512d z97 = _mm512_fmadd_pd(_mm512_set1_pd(0.41541501300188605), z39, z95);
        const __m512d z98 = _mm512_fmadd_pd(_mm512_set1_pd(0.90963199535451855), z44, z96);
        const __m512d z103 = _mm512_unpacklo_pd(z59, z60);
        const __m512d z104 = _mm512_unpacklo_pd(z69, z70);
        const __m512d z105 = _mm512_unpacklo_pd(z79, z80);
        const __m512d z107 = _mm512_unpackhi_pd(z59, z60);
        const __m512d z108 = _mm512_unpackhi_pd(z69, z70);
        const __m512d z109 = _mm512_unpackhi_pd(z79, z80);
        const __m512d z89 = _mm512_fmadd_pd(_mm512_set1_pd(0.41541501300188605), z40, z87);
        const __m512d z90 = _mm512_fmadd_pd(_mm512_set1_pd(0.90963199535451855), z45, z88);
        const __m512d z126 = _mm512_unpacklo_pd(z89, z90);
        const __m512d z127 = _mm512_unpackhi_pd(z89, z90);
        const __m512d z99 = _mm512_fmadd_pd(_mm512_set1_pd(-0.142314838273285), z40, z97);
        const __m512d z100 = _mm512_fmadd_pd(_mm512_set1_pd(-0.9898214418809328), z45, z98);
        const __m512d z128 = _mm512_unpacklo_pd(z99, z100);
        const __m512d z129 = _mm512_unpackhi_pd(z99, z100);
        const __m512d z112 = _mm512_shuffle_f64x2(z104, z105, 0x88);
        const __m512d z113 = _mm512_shuffle_f64x2(z104, z105, 0xDD);
        const __m512d z120 = _mm512_shuffle_f64x2(z108, z109, 0x88);
        const __m512d z121 = _mm512_shuffle_f64x2(z108, z109, 0xDD);
        const __m512d z102 = _mm512_unpacklo_pd(z50, z101);
        const __m512d z106 = _mm512_unpackhi_pd(z50, z101);
        const __m512d z110 = _mm512_shuffle_f64x2(z102, z103, 0x88);
        const __m512d z114 = _mm512_shuffle_f64x2(z110, z112, 0x88);
        const __m512d z115 = _mm512_shuffle_f64x2(z110, z112, 0xDD);
        const __m512d z111 = _mm512_shuffle_f64x2(z102, z103, 0xDD);
        const __m512d z116 = _mm512_shuffle_f64x2(z111, z113, 0x88);
        const __m512d z117 = _mm512_shuffle_f64x2(z111, z113, 0xDD);
        const __m512d z118 = _mm512_shuffle_f64x2(z106, z107, 0x88);
        const __m512d z122 = _mm512_shuffle_f64x2(z118, z120, 0x88);
        const __m512d z123 = _mm512_shuffle_f64x2(z118, z120, 0xDD);
        const __m512d z119 = _mm512_shuffle_f64x2(z106, z107, 0xDD);
        const __m512d z124 = _mm512_shuffle_f64x2(z119, z121, 0x88);
        const __m512d z125 = _mm512_shuffle_f64x2(z119, z121, 0xDD);
        _mm512_storeu_pd(&zout[2*((size_t)k*OLs + 0)], z114);
        _mm512_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 0)], z122);
        _mm512_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 0)], z116);
        _mm512_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 0)], z124);
        _mm512_storeu_pd(&zout[2*(((size_t)k + 4)*OLs + 0)], z115);
        _mm512_storeu_pd(&zout[2*(((size_t)k + 5)*OLs + 0)], z123);
        _mm512_storeu_pd(&zout[2*(((size_t)k + 6)*OLs + 0)], z117);
        _mm512_storeu_pd(&zout[2*(((size_t)k + 7)*OLs + 0)], z125);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 4)], _mm512_castpd512_pd128(z126));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 4)], _mm512_castpd512_pd128(z127));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 4)], _mm512_extractf64x2_pd(z126, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 4)], _mm512_extractf64x2_pd(z127, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 4)*OLs + 4)], _mm512_extractf64x2_pd(z126, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 5)*OLs + 4)], _mm512_extractf64x2_pd(z127, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 6)*OLs + 4)], _mm512_extractf64x2_pd(z126, 3));
        _mm_storeu_pd(&zout[2*(((size_t)k + 7)*OLs + 4)], _mm512_extractf64x2_pd(z127, 3));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 5)], _mm512_castpd512_pd128(z128));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 5)], _mm512_castpd512_pd128(z129));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 5)], _mm512_extractf64x2_pd(z128, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 5)], _mm512_extractf64x2_pd(z129, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 4)*OLs + 5)], _mm512_extractf64x2_pd(z128, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 5)*OLs + 5)], _mm512_extractf64x2_pd(z129, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 6)*OLs + 5)], _mm512_extractf64x2_pd(z128, 3));
        _mm_storeu_pd(&zout[2*(((size_t)k + 7)*OLs + 5)], _mm512_extractf64x2_pd(z129, 3));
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
        const __m256d z24 = _mm256_loadu_pd(&zin[(size_t)k*Ls + 7]);
        const __m256d z25 = _mm256_loadu_pd(&zin[((size_t)k + 1)*Ls + 7]);
        const __m256d z26 = _mm256_loadu_pd(&zin[((size_t)k + 2)*Ls + 7]);
        const __m256d z27 = _mm256_loadu_pd(&zin[((size_t)k + 3)*Ls + 7]);
        const __m256d z101 = _mm256_setzero_pd();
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
        const __m256d z20 = _mm256_permute2f128_pd(z17, z19, 0x31);
        const __m256d z23 = _mm256_permute2f128_pd(z16, z18, 0x20);
        const __m256d z21 = _mm256_permute2f128_pd(z16, z18, 0x31);
        const __m256d z22 = _mm256_permute2f128_pd(z17, z19, 0x20);
        const __m256d z39 = _mm256_add_pd(z23, z20);
        const __m256d z44 = _mm256_sub_pd(z23, z20);
        const __m256d z40 = _mm256_add_pd(z22, z21);
        const __m256d z45 = _mm256_sub_pd(z22, z21);
        const __m256d z29 = _mm256_unpackhi_pd(z24, z25);
        const __m256d z28 = _mm256_unpacklo_pd(z24, z25);
        const __m256d z31 = _mm256_unpackhi_pd(z26, z27);
        const __m256d z30 = _mm256_unpacklo_pd(z26, z27);
        const __m256d z32 = _mm256_permute2f128_pd(z29, z31, 0x31);
        const __m256d z33 = _mm256_permute2f128_pd(z28, z30, 0x31);
        const __m256d z36 = _mm256_add_pd(z10, z32);
        const __m256d z41 = _mm256_sub_pd(z10, z32);
        const __m256d z34 = _mm256_permute2f128_pd(z29, z31, 0x20);
        const __m256d z37 = _mm256_add_pd(z9, z33);
        const __m256d z42 = _mm256_sub_pd(z9, z33);
        const __m256d z46 = _mm256_add_pd(z11, z36);
        const __m256d z51 = _mm256_fmadd_pd(_mm256_set1_pd(0.84125353283118121), z36, z11);
        const __m256d z52 = _mm256_mul_pd(_ZW5_c, z41);
        const __m256d z61 = _mm256_fmadd_pd(_mm256_set1_pd(0.41541501300188644), z36, z11);
        const __m256d z62 = _mm256_mul_pd(_ZW6_c, z41);
        const __m256d z71 = _mm256_fmadd_pd(_mm256_set1_pd(-0.142314838273285), z36, z11);
        const __m256d z72 = _mm256_mul_pd(_ZW7_c, z41);
        const __m256d z81 = _mm256_fmadd_pd(_mm256_set1_pd(-0.65486073394528499), z36, z11);
        const __m256d z82 = _mm256_mul_pd(_ZW8_c, z41);
        const __m256d z91 = _mm256_fmadd_pd(_mm256_set1_pd(-0.95949297361449737), z36, z11);
        const __m256d z92 = _mm256_mul_pd(_ZW9_c, z41);
        const __m256d z38 = _mm256_add_pd(z8, z34);
        const __m256d z43 = _mm256_sub_pd(z8, z34);
        const __m256d z47 = _mm256_add_pd(z46, z37);
        const __m256d z53 = _mm256_fmadd_pd(_mm256_set1_pd(0.41541501300188644), z37, z51);
        const __m256d z54 = _mm256_fmadd_pd(_mm256_set1_pd(-0.90963199535451833), z42, z52);
        const __m256d z63 = _mm256_fmadd_pd(_mm256_set1_pd(-0.65486073394528499), z37, z61);
        const __m256d z64 = _mm256_fmadd_pd(_mm256_set1_pd(-0.75574957435425827), z42, z62);
        const __m256d z73 = _mm256_fmadd_pd(_mm256_set1_pd(-0.95949297361449748), z37, z71);
        const __m256d z74 = _mm256_fmadd_pd(_mm256_set1_pd(0.28173255684142939), z42, z72);
        const __m256d z83 = _mm256_fmadd_pd(_mm256_set1_pd(-0.14231483827328523), z37, z81);
        const __m256d z84 = _mm256_fmadd_pd(_mm256_set1_pd(0.98982144188093268), z42, z82);
        const __m256d z93 = _mm256_fmadd_pd(_mm256_set1_pd(0.84125353283118121), z37, z91);
        const __m256d z94 = _mm256_fmadd_pd(_mm256_set1_pd(0.54064081745559744), z42, z92);
        const __m256d z48 = _mm256_add_pd(z47, z38);
        const __m256d z55 = _mm256_fmadd_pd(_mm256_set1_pd(-0.142314838273285), z38, z53);
        const __m256d z56 = _mm256_fmadd_pd(_mm256_set1_pd(-0.9898214418809328), z43, z54);
        const __m256d z65 = _mm256_fmadd_pd(_mm256_set1_pd(-0.95949297361449748), z38, z63);
        const __m256d z66 = _mm256_fmadd_pd(_mm256_set1_pd(0.28173255684142939), z43, z64);
        const __m256d z75 = _mm256_fmadd_pd(_mm256_set1_pd(0.41541501300188605), z38, z73);
        const __m256d z76 = _mm256_fmadd_pd(_mm256_set1_pd(0.90963199535451855), z43, z74);
        const __m256d z85 = _mm256_fmadd_pd(_mm256_set1_pd(0.84125353283118121), z38, z83);
        const __m256d z86 = _mm256_fmadd_pd(_mm256_set1_pd(-0.54064081745559756), z43, z84);
        const __m256d z95 = _mm256_fmadd_pd(_mm256_set1_pd(-0.65486073394528499), z38, z93);
        const __m256d z96 = _mm256_fmadd_pd(_mm256_set1_pd(-0.75574957435425827), z43, z94);
        const __m256d z49 = _mm256_add_pd(z48, z39);
        const __m256d z57 = _mm256_fmadd_pd(_mm256_set1_pd(-0.65486073394528499), z39, z55);
        const __m256d z58 = _mm256_fmadd_pd(_mm256_set1_pd(-0.75574957435425827), z44, z56);
        const __m256d z67 = _mm256_fmadd_pd(_mm256_set1_pd(-0.14231483827328523), z39, z65);
        const __m256d z68 = _mm256_fmadd_pd(_mm256_set1_pd(0.98982144188093268), z44, z66);
        const __m256d z77 = _mm256_fmadd_pd(_mm256_set1_pd(0.84125353283118121), z39, z75);
        const __m256d z78 = _mm256_fmadd_pd(_mm256_set1_pd(-0.54064081745559756), z44, z76);
        const __m256d z87 = _mm256_fmadd_pd(_mm256_set1_pd(-0.95949297361449737), z39, z85);
        const __m256d z88 = _mm256_fmadd_pd(_mm256_set1_pd(-0.28173255684142967), z44, z86);
        const __m256d z97 = _mm256_fmadd_pd(_mm256_set1_pd(0.41541501300188605), z39, z95);
        const __m256d z98 = _mm256_fmadd_pd(_mm256_set1_pd(0.90963199535451855), z44, z96);
        const __m256d z50 = _mm256_add_pd(z49, z40);
        const __m256d z59 = _mm256_fmadd_pd(_mm256_set1_pd(-0.95949297361449737), z40, z57);
        const __m256d z60 = _mm256_fmadd_pd(_mm256_set1_pd(-0.28173255684142967), z45, z58);
        const __m256d z69 = _mm256_fmadd_pd(_mm256_set1_pd(0.84125353283118121), z40, z67);
        const __m256d z70 = _mm256_fmadd_pd(_mm256_set1_pd(0.54064081745559744), z45, z68);
        const __m256d z79 = _mm256_fmadd_pd(_mm256_set1_pd(-0.65486073394528499), z40, z77);
        const __m256d z80 = _mm256_fmadd_pd(_mm256_set1_pd(-0.75574957435425827), z45, z78);
        const __m256d z89 = _mm256_fmadd_pd(_mm256_set1_pd(0.41541501300188605), z40, z87);
        const __m256d z90 = _mm256_fmadd_pd(_mm256_set1_pd(0.90963199535451855), z45, z88);
        const __m256d z99 = _mm256_fmadd_pd(_mm256_set1_pd(-0.142314838273285), z40, z97);
        const __m256d z100 = _mm256_fmadd_pd(_mm256_set1_pd(-0.9898214418809328), z45, z98);
        const __m256d z104 = _mm256_unpacklo_pd(z59, z60);
        const __m256d z105 = _mm256_unpackhi_pd(z59, z60);
        const __m256d z110 = _mm256_unpacklo_pd(z69, z70);
        const __m256d z111 = _mm256_unpackhi_pd(z69, z70);
        const __m256d z112 = _mm256_unpacklo_pd(z79, z80);
        const __m256d z114 = _mm256_permute2f128_pd(z110, z112, 0x20);
        const __m256d z115 = _mm256_permute2f128_pd(z110, z112, 0x31);
        const __m256d z113 = _mm256_unpackhi_pd(z79, z80);
        const __m256d z116 = _mm256_permute2f128_pd(z111, z113, 0x20);
        const __m256d z117 = _mm256_permute2f128_pd(z111, z113, 0x31);
        const __m256d z118 = _mm256_unpacklo_pd(z89, z90);
        const __m256d z119 = _mm256_unpackhi_pd(z89, z90);
        const __m256d z120 = _mm256_unpacklo_pd(z99, z100);
        const __m256d z122 = _mm256_permute2f128_pd(z118, z120, 0x20);
        const __m256d z123 = _mm256_permute2f128_pd(z118, z120, 0x31);
        const __m256d z121 = _mm256_unpackhi_pd(z99, z100);
        const __m256d z124 = _mm256_permute2f128_pd(z119, z121, 0x20);
        const __m256d z125 = _mm256_permute2f128_pd(z119, z121, 0x31);
        const __m256d z102 = _mm256_unpacklo_pd(z50, z101);
        const __m256d z106 = _mm256_permute2f128_pd(z102, z104, 0x20);
        const __m256d z107 = _mm256_permute2f128_pd(z102, z104, 0x31);
        const __m256d z103 = _mm256_unpackhi_pd(z50, z101);
        const __m256d z108 = _mm256_permute2f128_pd(z103, z105, 0x20);
        const __m256d z109 = _mm256_permute2f128_pd(z103, z105, 0x31);
        _mm256_storeu_pd(&zout[2*((size_t)k*OLs + 0)], z106);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 0)], z108);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 0)], z107);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 0)], z109);
        _mm256_storeu_pd(&zout[2*((size_t)k*OLs + 2)], z114);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 2)], z116);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 2)], z115);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 2)], z117);
        _mm256_storeu_pd(&zout[2*((size_t)k*OLs + 4)], z122);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 4)], z124);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 4)], z123);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 4)], z125);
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
        const __m128d z16 = _mm_loadu_pd(&x0[8]);
        const __m128d z17 = _mm_loadu_pd(&x1[8]);
        const __m128d z20 = _mm_loadu_pd(&x0[9]);
        const __m128d z21 = _mm_loadu_pd(&x1[9]);
        const __m128d z89 = _mm_setzero_pd();
        const __m128d z2 = _mm_unpackhi_pd(z0, z1);
        const __m128d z3 = _mm_unpacklo_pd(z0, z1);
        const __m128d z7 = _mm_unpacklo_pd(z4, z5);
        const __m128d z6 = _mm_unpackhi_pd(z4, z5);
        const __m128d z11 = _mm_unpacklo_pd(z8, z9);
        const __m128d z10 = _mm_unpackhi_pd(z8, z9);
        const __m128d z14 = _mm_unpackhi_pd(z12, z13);
        const __m128d z15 = _mm_unpacklo_pd(z12, z13);
        const __m128d z27 = _mm_add_pd(z11, z14);
        const __m128d z32 = _mm_sub_pd(z11, z14);
        const __m128d z28 = _mm_add_pd(z10, z15);
        const __m128d z33 = _mm_sub_pd(z10, z15);
        const __m128d z18 = _mm_unpackhi_pd(z16, z17);
        const __m128d z19 = _mm_unpacklo_pd(z16, z17);
        const __m128d z25 = _mm_add_pd(z7, z18);
        const __m128d z30 = _mm_sub_pd(z7, z18);
        const __m128d z26 = _mm_add_pd(z6, z19);
        const __m128d z31 = _mm_sub_pd(z6, z19);
        const __m128d z22 = _mm_unpackhi_pd(z20, z21);
        const __m128d z24 = _mm_add_pd(z2, z22);
        const __m128d z29 = _mm_sub_pd(z2, z22);
        const __m128d z34 = _mm_add_pd(z3, z24);
        const __m128d z39 = _mm_fmadd_pd(_mm_set1_pd(0.84125353283118121), z24, z3);
        const __m128d z40 = _mm_mul_pd(_ZW10_c, z29);
        const __m128d z49 = _mm_fmadd_pd(_mm_set1_pd(0.41541501300188644), z24, z3);
        const __m128d z50 = _mm_mul_pd(_ZW11_c, z29);
        const __m128d z59 = _mm_fmadd_pd(_mm_set1_pd(-0.142314838273285), z24, z3);
        const __m128d z60 = _mm_mul_pd(_ZW12_c, z29);
        const __m128d z69 = _mm_fmadd_pd(_mm_set1_pd(-0.65486073394528499), z24, z3);
        const __m128d z70 = _mm_mul_pd(_ZW13_c, z29);
        const __m128d z79 = _mm_fmadd_pd(_mm_set1_pd(-0.95949297361449737), z24, z3);
        const __m128d z80 = _mm_mul_pd(_ZW14_c, z29);
        const __m128d z35 = _mm_add_pd(z34, z25);
        const __m128d z41 = _mm_fmadd_pd(_mm_set1_pd(0.41541501300188644), z25, z39);
        const __m128d z42 = _mm_fmadd_pd(_mm_set1_pd(-0.90963199535451833), z30, z40);
        const __m128d z51 = _mm_fmadd_pd(_mm_set1_pd(-0.65486073394528499), z25, z49);
        const __m128d z52 = _mm_fmadd_pd(_mm_set1_pd(-0.75574957435425827), z30, z50);
        const __m128d z61 = _mm_fmadd_pd(_mm_set1_pd(-0.95949297361449748), z25, z59);
        const __m128d z62 = _mm_fmadd_pd(_mm_set1_pd(0.28173255684142939), z30, z60);
        const __m128d z71 = _mm_fmadd_pd(_mm_set1_pd(-0.14231483827328523), z25, z69);
        const __m128d z72 = _mm_fmadd_pd(_mm_set1_pd(0.98982144188093268), z30, z70);
        const __m128d z81 = _mm_fmadd_pd(_mm_set1_pd(0.84125353283118121), z25, z79);
        const __m128d z82 = _mm_fmadd_pd(_mm_set1_pd(0.54064081745559744), z30, z80);
        const __m128d z36 = _mm_add_pd(z35, z26);
        const __m128d z43 = _mm_fmadd_pd(_mm_set1_pd(-0.142314838273285), z26, z41);
        const __m128d z44 = _mm_fmadd_pd(_mm_set1_pd(-0.9898214418809328), z31, z42);
        const __m128d z53 = _mm_fmadd_pd(_mm_set1_pd(-0.95949297361449748), z26, z51);
        const __m128d z54 = _mm_fmadd_pd(_mm_set1_pd(0.28173255684142939), z31, z52);
        const __m128d z63 = _mm_fmadd_pd(_mm_set1_pd(0.41541501300188605), z26, z61);
        const __m128d z64 = _mm_fmadd_pd(_mm_set1_pd(0.90963199535451855), z31, z62);
        const __m128d z73 = _mm_fmadd_pd(_mm_set1_pd(0.84125353283118121), z26, z71);
        const __m128d z74 = _mm_fmadd_pd(_mm_set1_pd(-0.54064081745559756), z31, z72);
        const __m128d z83 = _mm_fmadd_pd(_mm_set1_pd(-0.65486073394528499), z26, z81);
        const __m128d z84 = _mm_fmadd_pd(_mm_set1_pd(-0.75574957435425827), z31, z82);
        const __m128d z37 = _mm_add_pd(z36, z27);
        const __m128d z45 = _mm_fmadd_pd(_mm_set1_pd(-0.65486073394528499), z27, z43);
        const __m128d z46 = _mm_fmadd_pd(_mm_set1_pd(-0.75574957435425827), z32, z44);
        const __m128d z55 = _mm_fmadd_pd(_mm_set1_pd(-0.14231483827328523), z27, z53);
        const __m128d z56 = _mm_fmadd_pd(_mm_set1_pd(0.98982144188093268), z32, z54);
        const __m128d z65 = _mm_fmadd_pd(_mm_set1_pd(0.84125353283118121), z27, z63);
        const __m128d z66 = _mm_fmadd_pd(_mm_set1_pd(-0.54064081745559756), z32, z64);
        const __m128d z75 = _mm_fmadd_pd(_mm_set1_pd(-0.95949297361449737), z27, z73);
        const __m128d z76 = _mm_fmadd_pd(_mm_set1_pd(-0.28173255684142967), z32, z74);
        const __m128d z85 = _mm_fmadd_pd(_mm_set1_pd(0.41541501300188605), z27, z83);
        const __m128d z86 = _mm_fmadd_pd(_mm_set1_pd(0.90963199535451855), z32, z84);
        const __m128d z38 = _mm_add_pd(z37, z28);
        const __m128d z47 = _mm_fmadd_pd(_mm_set1_pd(-0.95949297361449737), z28, z45);
        const __m128d z48 = _mm_fmadd_pd(_mm_set1_pd(-0.28173255684142967), z33, z46);
        const __m128d z92 = _mm_unpacklo_pd(z47, z48);
        const __m128d z93 = _mm_unpackhi_pd(z47, z48);
        const __m128d z57 = _mm_fmadd_pd(_mm_set1_pd(0.84125353283118121), z28, z55);
        const __m128d z58 = _mm_fmadd_pd(_mm_set1_pd(0.54064081745559744), z33, z56);
        const __m128d z94 = _mm_unpacklo_pd(z57, z58);
        const __m128d z95 = _mm_unpackhi_pd(z57, z58);
        const __m128d z67 = _mm_fmadd_pd(_mm_set1_pd(-0.65486073394528499), z28, z65);
        const __m128d z68 = _mm_fmadd_pd(_mm_set1_pd(-0.75574957435425827), z33, z66);
        const __m128d z96 = _mm_unpacklo_pd(z67, z68);
        const __m128d z97 = _mm_unpackhi_pd(z67, z68);
        const __m128d z77 = _mm_fmadd_pd(_mm_set1_pd(0.41541501300188605), z28, z75);
        const __m128d z78 = _mm_fmadd_pd(_mm_set1_pd(0.90963199535451855), z33, z76);
        const __m128d z98 = _mm_unpacklo_pd(z77, z78);
        const __m128d z99 = _mm_unpackhi_pd(z77, z78);
        const __m128d z87 = _mm_fmadd_pd(_mm_set1_pd(-0.142314838273285), z28, z85);
        const __m128d z88 = _mm_fmadd_pd(_mm_set1_pd(-0.9898214418809328), z33, z86);
        const __m128d z100 = _mm_unpacklo_pd(z87, z88);
        const __m128d z101 = _mm_unpackhi_pd(z87, z88);
        const __m128d z90 = _mm_unpacklo_pd(z38, z89);
        const __m128d z91 = _mm_unpackhi_pd(z38, z89);
        _mm_storeu_pd(&y0[0], z90);
        _mm_storeu_pd(&y1[0], z91);
        _mm_storeu_pd(&y0[2], z92);
        _mm_storeu_pd(&y1[2], z93);
        _mm_storeu_pd(&y0[4], z94);
        _mm_storeu_pd(&y1[4], z95);
        _mm_storeu_pd(&y0[6], z96);
        _mm_storeu_pd(&y1[6], z97);
        _mm_storeu_pd(&y0[8], z98);
        _mm_storeu_pd(&y1[8], z99);
        _mm_storeu_pd(&y0[10], z100);
        _mm_storeu_pd(&y1[10], z101);
        }
        k += 2;
    }
}
