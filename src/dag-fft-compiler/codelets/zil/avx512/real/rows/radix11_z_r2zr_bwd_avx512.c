/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix11_z_r2zr_bwd_avx512 - the backward DFT from a half spectrum to 11 real points, of each
 * row of a batch.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   Each of `count` rows is one whole real transform. The bins 0..5 of row k are
 *   zin[2*(k*Ls + p)], and its 11 real values go to zout[k*OLs + j], j = 0..10. The arithmetic is
 *   real throughout, and the imaginary part of the bin 0 is never read. Not normalized: forward
 *   and then backward gives 11 times the input. A lane is a row. In place is legal, with zout =
 *   zin and OLs = 2*Ls.
 *   No twiddle table: tw_re, tw_im, Gs and OGs are not used.
 *   Any count of at least 1. The main loop takes 8 rows for each iteration, then four at 256
 *   bits; the rows that are left run two at a time in 128-bit vectors, and a single last row runs
 *   in both lanes.
 *
 * Figures, one iteration of the main loop: 8 rows
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             65: 10 add/sub, 5 mul, 50 fused multiply-add, 0 sign flips
 *   shuffles               71
 *   loads / stores         16 / 24
 *   values alive at once   21 at most, in the order written
 *   stack, GCC 16.2 -O3    18 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 11 --cil-r2zr --cil-bwd --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m512d _ZW0_c = { 1.0812816349111951, 1.0812816349111951, 1.0812816349111951, 1.0812816349111951, 1.0812816349111951, 1.0812816349111951, 1.0812816349111951, 1.0812816349111951 };
static const __m512d _ZW0_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m512d _ZW1_c = { 1.8192639907090367, 1.8192639907090367, 1.8192639907090367, 1.8192639907090367, 1.8192639907090367, 1.8192639907090367, 1.8192639907090367, 1.8192639907090367 };
static const __m512d _ZW1_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m128d _ZW10_c = { 1.0812816349111951, 1.0812816349111951 };
static const __m128d _ZW10_s = { -0, 0 };
static const __m128d _ZW11_c = { 1.8192639907090367, 1.8192639907090367 };
static const __m128d _ZW11_s = { -0, 0 };
static const __m128d _ZW12_c = { 1.9796428837618656, 1.9796428837618656 };
static const __m128d _ZW12_s = { -0, 0 };
static const __m128d _ZW13_c = { 1.5114991487085165, 1.5114991487085165 };
static const __m128d _ZW13_s = { -0, 0 };
static const __m128d _ZW14_c = { 0.56346511368285934, 0.56346511368285934 };
static const __m128d _ZW14_s = { -0, 0 };
static const __m512d _ZW2_c = { 1.9796428837618656, 1.9796428837618656, 1.9796428837618656, 1.9796428837618656, 1.9796428837618656, 1.9796428837618656, 1.9796428837618656, 1.9796428837618656 };
static const __m512d _ZW2_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m512d _ZW3_c = { 1.5114991487085165, 1.5114991487085165, 1.5114991487085165, 1.5114991487085165, 1.5114991487085165, 1.5114991487085165, 1.5114991487085165, 1.5114991487085165 };
static const __m512d _ZW3_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m512d _ZW4_c = { 0.56346511368285934, 0.56346511368285934, 0.56346511368285934, 0.56346511368285934, 0.56346511368285934, 0.56346511368285934, 0.56346511368285934, 0.56346511368285934 };
static const __m512d _ZW4_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m256d _ZW5_c = { 1.0812816349111951, 1.0812816349111951, 1.0812816349111951, 1.0812816349111951 };
static const __m256d _ZW5_s = { -0, 0, -0, 0 };
static const __m256d _ZW6_c = { 1.8192639907090367, 1.8192639907090367, 1.8192639907090367, 1.8192639907090367 };
static const __m256d _ZW6_s = { -0, 0, -0, 0 };
static const __m256d _ZW7_c = { 1.9796428837618656, 1.9796428837618656, 1.9796428837618656, 1.9796428837618656 };
static const __m256d _ZW7_s = { -0, 0, -0, 0 };
static const __m256d _ZW8_c = { 1.5114991487085165, 1.5114991487085165, 1.5114991487085165, 1.5114991487085165 };
static const __m256d _ZW8_s = { -0, 0, -0, 0 };
static const __m256d _ZW9_c = { 0.56346511368285934, 0.56346511368285934, 0.56346511368285934, 0.56346511368285934 };
static const __m256d _ZW9_s = { -0, 0, -0, 0 };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix11_z_r2zr_bwd_avx512(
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
        const __m512d z0 = _mm512_loadu_pd(&zin[2*((size_t)k*Ls + 0)]);
        const __m512d z1 = _mm512_loadu_pd(&zin[2*(((size_t)k + 1)*Ls + 0)]);
        const __m512d z2 = _mm512_loadu_pd(&zin[2*(((size_t)k + 2)*Ls + 0)]);
        const __m512d z3 = _mm512_loadu_pd(&zin[2*(((size_t)k + 3)*Ls + 0)]);
        const __m512d z4 = _mm512_loadu_pd(&zin[2*(((size_t)k + 4)*Ls + 0)]);
        const __m512d z5 = _mm512_loadu_pd(&zin[2*(((size_t)k + 5)*Ls + 0)]);
        const __m512d z6 = _mm512_loadu_pd(&zin[2*(((size_t)k + 6)*Ls + 0)]);
        const __m512d z7 = _mm512_loadu_pd(&zin[2*(((size_t)k + 7)*Ls + 0)]);
        const __m512d z31 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(&zin[2*(((size_t)k + 2)*Ls + 4)], &zin[2*((size_t)k*Ls + 4)])), _mm256_loadu2_m128d(&zin[2*(((size_t)k + 6)*Ls + 4)], &zin[2*(((size_t)k + 4)*Ls + 4)]), 1);
        const __m512d z32 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(&zin[2*(((size_t)k + 3)*Ls + 4)], &zin[2*(((size_t)k + 1)*Ls + 4)])), _mm256_loadu2_m128d(&zin[2*(((size_t)k + 7)*Ls + 4)], &zin[2*(((size_t)k + 5)*Ls + 4)]), 1);
        const __m512d z35 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(&zin[2*(((size_t)k + 2)*Ls + 5)], &zin[2*((size_t)k*Ls + 5)])), _mm256_loadu2_m128d(&zin[2*(((size_t)k + 6)*Ls + 5)], &zin[2*(((size_t)k + 4)*Ls + 5)]), 1);
        const __m512d z36 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(&zin[2*(((size_t)k + 3)*Ls + 5)], &zin[2*(((size_t)k + 1)*Ls + 5)])), _mm256_loadu2_m128d(&zin[2*(((size_t)k + 7)*Ls + 5)], &zin[2*(((size_t)k + 5)*Ls + 5)]), 1);
        const __m512d z8 = _mm512_shuffle_f64x2(z0, z2, 0x88);
        const __m512d z9 = _mm512_shuffle_f64x2(z0, z2, 0xDD);
        const __m512d z16 = _mm512_shuffle_f64x2(z1, z3, 0x88);
        const __m512d z17 = _mm512_shuffle_f64x2(z1, z3, 0xDD);
        const __m512d z10 = _mm512_shuffle_f64x2(z4, z6, 0x88);
        const __m512d z11 = _mm512_shuffle_f64x2(z4, z6, 0xDD);
        const __m512d z12 = _mm512_shuffle_f64x2(z8, z10, 0x88);
        const __m512d z14 = _mm512_shuffle_f64x2(z9, z11, 0x88);
        const __m512d z13 = _mm512_shuffle_f64x2(z8, z10, 0xDD);
        const __m512d z15 = _mm512_shuffle_f64x2(z9, z11, 0xDD);
        const __m512d z18 = _mm512_shuffle_f64x2(z5, z7, 0x88);
        const __m512d z19 = _mm512_shuffle_f64x2(z5, z7, 0xDD);
        const __m512d z20 = _mm512_shuffle_f64x2(z16, z18, 0x88);
        const __m512d z22 = _mm512_shuffle_f64x2(z17, z19, 0x88);
        const __m512d z21 = _mm512_shuffle_f64x2(z16, z18, 0xDD);
        const __m512d z24 = _mm512_unpacklo_pd(z12, z20);
        const __m512d z25 = _mm512_unpacklo_pd(z14, z22);
        const __m512d z26 = _mm512_unpackhi_pd(z14, z22);
        const __m512d z23 = _mm512_shuffle_f64x2(z17, z19, 0xDD);
        const __m512d z27 = _mm512_unpacklo_pd(z13, z21);
        const __m512d z28 = _mm512_unpackhi_pd(z13, z21);
        const __m512d z45 = _mm512_mul_pd(_ZW0_c, z26);
        const __m512d z57 = _mm512_mul_pd(_ZW1_c, z26);
        const __m512d z69 = _mm512_mul_pd(_ZW2_c, z26);
        const __m512d z81 = _mm512_mul_pd(_ZW3_c, z26);
        const __m512d z93 = _mm512_mul_pd(_ZW4_c, z26);
        const __m512d z44 = _mm512_fmadd_pd(_mm512_set1_pd(1.6825070656623624), z25, z24);
        const __m512d z56 = _mm512_fmadd_pd(_mm512_set1_pd(0.83083002600377287), z25, z24);
        const __m512d z68 = _mm512_fmadd_pd(_mm512_set1_pd(-0.28462967654657001), z25, z24);
        const __m512d z80 = _mm512_fmadd_pd(_mm512_set1_pd(-1.30972146789057), z25, z24);
        const __m512d z92 = _mm512_fmadd_pd(_mm512_set1_pd(-1.9189859472289947), z25, z24);
        const __m512d z29 = _mm512_unpacklo_pd(z15, z23);
        const __m512d z30 = _mm512_unpackhi_pd(z15, z23);
        const __m512d z39 = _mm512_fmadd_pd(_mm512_set1_pd(2), z25, z24);
        const __m512d z46 = _mm512_fmadd_pd(_mm512_set1_pd(0.83083002600377287), z27, z44);
        const __m512d z47 = _mm512_fmadd_pd(_mm512_set1_pd(1.8192639907090367), z28, z45);
        const __m512d z58 = _mm512_fmadd_pd(_mm512_set1_pd(-1.30972146789057), z27, z56);
        const __m512d z59 = _mm512_fmadd_pd(_mm512_set1_pd(1.5114991487085165), z28, z57);
        const __m512d z70 = _mm512_fmadd_pd(_mm512_set1_pd(-1.918985947228995), z27, z68);
        const __m512d z71 = _mm512_fmadd_pd(_mm512_set1_pd(-0.56346511368285879), z28, z69);
        const __m512d z82 = _mm512_fmadd_pd(_mm512_set1_pd(-0.28462967654657045), z27, z80);
        const __m512d z83 = _mm512_fmadd_pd(_mm512_set1_pd(-1.9796428837618654), z28, z81);
        const __m512d z94 = _mm512_fmadd_pd(_mm512_set1_pd(1.6825070656623624), z27, z92);
        const __m512d z95 = _mm512_fmadd_pd(_mm512_set1_pd(-1.0812816349111949), z28, z93);
        const __m512d z40 = _mm512_fmadd_pd(_mm512_set1_pd(2), z27, z39);
        const __m512d z48 = _mm512_fmadd_pd(_mm512_set1_pd(-0.28462967654657001), z29, z46);
        const __m512d z49 = _mm512_fmadd_pd(_mm512_set1_pd(1.9796428837618656), z30, z47);
        const __m512d z60 = _mm512_fmadd_pd(_mm512_set1_pd(-1.918985947228995), z29, z58);
        const __m512d z61 = _mm512_fmadd_pd(_mm512_set1_pd(-0.56346511368285879), z30, z59);
        const __m512d z72 = _mm512_fmadd_pd(_mm512_set1_pd(0.83083002600377209), z29, z70);
        const __m512d z73 = _mm512_fmadd_pd(_mm512_set1_pd(-1.8192639907090371), z30, z71);
        const __m512d z84 = _mm512_fmadd_pd(_mm512_set1_pd(1.6825070656623624), z29, z82);
        const __m512d z85 = _mm512_fmadd_pd(_mm512_set1_pd(1.0812816349111951), z30, z83);
        const __m512d z96 = _mm512_fmadd_pd(_mm512_set1_pd(-1.30972146789057), z29, z94);
        const __m512d z97 = _mm512_fmadd_pd(_mm512_set1_pd(1.5114991487085165), z30, z95);
        const __m512d z41 = _mm512_fmadd_pd(_mm512_set1_pd(2), z29, z40);
        const __m512d z33 = _mm512_unpacklo_pd(z31, z32);
        const __m512d z34 = _mm512_unpackhi_pd(z31, z32);
        const __m512d z50 = _mm512_fmadd_pd(_mm512_set1_pd(-1.30972146789057), z33, z48);
        const __m512d z51 = _mm512_fmadd_pd(_mm512_set1_pd(1.5114991487085165), z34, z49);
        const __m512d z62 = _mm512_fmadd_pd(_mm512_set1_pd(-0.28462967654657045), z33, z60);
        const __m512d z63 = _mm512_fmadd_pd(_mm512_set1_pd(-1.9796428837618654), z34, z61);
        const __m512d z74 = _mm512_fmadd_pd(_mm512_set1_pd(1.6825070656623624), z33, z72);
        const __m512d z75 = _mm512_fmadd_pd(_mm512_set1_pd(1.0812816349111951), z34, z73);
        const __m512d z86 = _mm512_fmadd_pd(_mm512_set1_pd(-1.9189859472289947), z33, z84);
        const __m512d z87 = _mm512_fmadd_pd(_mm512_set1_pd(0.56346511368285934), z34, z85);
        const __m512d z98 = _mm512_fmadd_pd(_mm512_set1_pd(0.83083002600377209), z33, z96);
        const __m512d z99 = _mm512_fmadd_pd(_mm512_set1_pd(-1.8192639907090371), z34, z97);
        const __m512d z42 = _mm512_fmadd_pd(_mm512_set1_pd(2), z33, z41);
        const __m512d z37 = _mm512_unpacklo_pd(z35, z36);
        const __m512d z38 = _mm512_unpackhi_pd(z35, z36);
        const __m512d z52 = _mm512_fmadd_pd(_mm512_set1_pd(-1.9189859472289947), z37, z50);
        const __m512d z53 = _mm512_fmadd_pd(_mm512_set1_pd(0.56346511368285934), z38, z51);
        const __m512d z64 = _mm512_fmadd_pd(_mm512_set1_pd(1.6825070656623624), z37, z62);
        const __m512d z65 = _mm512_fmadd_pd(_mm512_set1_pd(-1.0812816349111949), z38, z63);
        const __m512d z76 = _mm512_fmadd_pd(_mm512_set1_pd(-1.30972146789057), z37, z74);
        const __m512d z77 = _mm512_fmadd_pd(_mm512_set1_pd(1.5114991487085165), z38, z75);
        const __m512d z88 = _mm512_fmadd_pd(_mm512_set1_pd(0.83083002600377209), z37, z86);
        const __m512d z89 = _mm512_fmadd_pd(_mm512_set1_pd(-1.8192639907090371), z38, z87);
        const __m512d z100 = _mm512_fmadd_pd(_mm512_set1_pd(-0.28462967654657001), z37, z98);
        const __m512d z101 = _mm512_fmadd_pd(_mm512_set1_pd(1.9796428837618656), z38, z99);
        const __m512d z43 = _mm512_fmadd_pd(_mm512_set1_pd(2), z37, z42);
        const __m512d z54 = _mm512_sub_pd(z52, z53);
        const __m512d z66 = _mm512_sub_pd(z64, z65);
        const __m512d z78 = _mm512_sub_pd(z76, z77);
        const __m512d z90 = _mm512_sub_pd(z88, z89);
        const __m512d z91 = _mm512_add_pd(z88, z89);
        const __m512d z102 = _mm512_sub_pd(z100, z101);
        const __m512d z103 = _mm512_add_pd(z100, z101);
        const __m512d z104 = _mm512_unpacklo_pd(z43, z54);
        const __m512d z108 = _mm512_unpackhi_pd(z43, z54);
        const __m512d z105 = _mm512_unpacklo_pd(z66, z78);
        const __m512d z106 = _mm512_unpacklo_pd(z90, z102);
        const __m512d z107 = _mm512_unpacklo_pd(z103, z91);
        const __m512d z109 = _mm512_unpackhi_pd(z66, z78);
        const __m512d z110 = _mm512_unpackhi_pd(z90, z102);
        const __m512d z111 = _mm512_unpackhi_pd(z103, z91);
        const __m512d z55 = _mm512_add_pd(z52, z53);
        const __m512d z67 = _mm512_add_pd(z64, z65);
        const __m512d z130 = _mm512_unpacklo_pd(z67, z55);
        const __m512d z131 = _mm512_unpackhi_pd(z67, z55);
        const __m512d z79 = _mm512_add_pd(z76, z77);
        const __m512d z128 = _mm512_unpacklo_pd(z79, z67);
        const __m512d z129 = _mm512_unpackhi_pd(z79, z67);
        const __m512d z112 = _mm512_shuffle_f64x2(z104, z105, 0x88);
        const __m512d z113 = _mm512_shuffle_f64x2(z104, z105, 0xDD);
        const __m512d z120 = _mm512_shuffle_f64x2(z108, z109, 0x88);
        const __m512d z121 = _mm512_shuffle_f64x2(z108, z109, 0xDD);
        const __m512d z114 = _mm512_shuffle_f64x2(z106, z107, 0x88);
        const __m512d z116 = _mm512_shuffle_f64x2(z112, z114, 0x88);
        const __m512d z117 = _mm512_shuffle_f64x2(z112, z114, 0xDD);
        const __m512d z115 = _mm512_shuffle_f64x2(z106, z107, 0xDD);
        const __m512d z118 = _mm512_shuffle_f64x2(z113, z115, 0x88);
        const __m512d z119 = _mm512_shuffle_f64x2(z113, z115, 0xDD);
        const __m512d z122 = _mm512_shuffle_f64x2(z110, z111, 0x88);
        const __m512d z124 = _mm512_shuffle_f64x2(z120, z122, 0x88);
        const __m512d z125 = _mm512_shuffle_f64x2(z120, z122, 0xDD);
        const __m512d z123 = _mm512_shuffle_f64x2(z110, z111, 0xDD);
        const __m512d z126 = _mm512_shuffle_f64x2(z121, z123, 0x88);
        const __m512d z127 = _mm512_shuffle_f64x2(z121, z123, 0xDD);
        _mm512_storeu_pd(&zout[(size_t)k*OLs + 0], z116);
        _mm512_storeu_pd(&zout[((size_t)k + 1)*OLs + 0], z124);
        _mm512_storeu_pd(&zout[((size_t)k + 2)*OLs + 0], z118);
        _mm512_storeu_pd(&zout[((size_t)k + 3)*OLs + 0], z126);
        _mm512_storeu_pd(&zout[((size_t)k + 4)*OLs + 0], z117);
        _mm512_storeu_pd(&zout[((size_t)k + 5)*OLs + 0], z125);
        _mm512_storeu_pd(&zout[((size_t)k + 6)*OLs + 0], z119);
        _mm512_storeu_pd(&zout[((size_t)k + 7)*OLs + 0], z127);
        _mm_storeu_pd(&zout[(size_t)k*OLs + 8], _mm512_castpd512_pd128(z128));
        _mm_storeu_pd(&zout[((size_t)k + 1)*OLs + 8], _mm512_castpd512_pd128(z129));
        _mm_storeu_pd(&zout[((size_t)k + 2)*OLs + 8], _mm512_extractf64x2_pd(z128, 1));
        _mm_storeu_pd(&zout[((size_t)k + 3)*OLs + 8], _mm512_extractf64x2_pd(z129, 1));
        _mm_storeu_pd(&zout[((size_t)k + 4)*OLs + 8], _mm512_extractf64x2_pd(z128, 2));
        _mm_storeu_pd(&zout[((size_t)k + 5)*OLs + 8], _mm512_extractf64x2_pd(z129, 2));
        _mm_storeu_pd(&zout[((size_t)k + 6)*OLs + 8], _mm512_extractf64x2_pd(z128, 3));
        _mm_storeu_pd(&zout[((size_t)k + 7)*OLs + 8], _mm512_extractf64x2_pd(z129, 3));
        _mm_storeu_pd(&zout[(size_t)k*OLs + 9], _mm512_castpd512_pd128(z130));
        _mm_storeu_pd(&zout[((size_t)k + 1)*OLs + 9], _mm512_castpd512_pd128(z131));
        _mm_storeu_pd(&zout[((size_t)k + 2)*OLs + 9], _mm512_extractf64x2_pd(z130, 1));
        _mm_storeu_pd(&zout[((size_t)k + 3)*OLs + 9], _mm512_extractf64x2_pd(z131, 1));
        _mm_storeu_pd(&zout[((size_t)k + 4)*OLs + 9], _mm512_extractf64x2_pd(z130, 2));
        _mm_storeu_pd(&zout[((size_t)k + 5)*OLs + 9], _mm512_extractf64x2_pd(z131, 2));
        _mm_storeu_pd(&zout[((size_t)k + 6)*OLs + 9], _mm512_extractf64x2_pd(z130, 3));
        _mm_storeu_pd(&zout[((size_t)k + 7)*OLs + 9], _mm512_extractf64x2_pd(z131, 3));
        }
    }
    if (k + 4 <= count) {  /* four rows at 256 bits */
        { /* four rows at 256 bits */
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)k*Ls + 0)]);
        const __m256d z1 = _mm256_loadu_pd(&zin[2*(((size_t)k + 1)*Ls + 0)]);
        const __m256d z2 = _mm256_loadu_pd(&zin[2*(((size_t)k + 2)*Ls + 0)]);
        const __m256d z3 = _mm256_loadu_pd(&zin[2*(((size_t)k + 3)*Ls + 0)]);
        const __m256d z11 = _mm256_loadu_pd(&zin[2*((size_t)k*Ls + 2)]);
        const __m256d z12 = _mm256_loadu_pd(&zin[2*(((size_t)k + 1)*Ls + 2)]);
        const __m256d z13 = _mm256_loadu_pd(&zin[2*(((size_t)k + 2)*Ls + 2)]);
        const __m256d z14 = _mm256_loadu_pd(&zin[2*(((size_t)k + 3)*Ls + 2)]);
        const __m256d z23 = _mm256_loadu_pd(&zin[2*((size_t)k*Ls + 4)]);
        const __m256d z24 = _mm256_loadu_pd(&zin[2*(((size_t)k + 1)*Ls + 4)]);
        const __m256d z25 = _mm256_loadu_pd(&zin[2*(((size_t)k + 2)*Ls + 4)]);
        const __m256d z26 = _mm256_loadu_pd(&zin[2*(((size_t)k + 3)*Ls + 4)]);
        const __m256d z4 = _mm256_permute2f128_pd(z0, z2, 0x20);
        const __m256d z6 = _mm256_permute2f128_pd(z0, z2, 0x31);
        const __m256d z5 = _mm256_permute2f128_pd(z1, z3, 0x20);
        const __m256d z7 = _mm256_permute2f128_pd(z1, z3, 0x31);
        const __m256d z8 = _mm256_unpacklo_pd(z4, z5);
        const __m256d z9 = _mm256_unpacklo_pd(z6, z7);
        const __m256d z10 = _mm256_unpackhi_pd(z6, z7);
        const __m256d z41 = _mm256_mul_pd(_ZW5_c, z10);
        const __m256d z53 = _mm256_mul_pd(_ZW6_c, z10);
        const __m256d z65 = _mm256_mul_pd(_ZW7_c, z10);
        const __m256d z77 = _mm256_mul_pd(_ZW8_c, z10);
        const __m256d z89 = _mm256_mul_pd(_ZW9_c, z10);
        const __m256d z40 = _mm256_fmadd_pd(_mm256_set1_pd(1.6825070656623624), z9, z8);
        const __m256d z52 = _mm256_fmadd_pd(_mm256_set1_pd(0.83083002600377287), z9, z8);
        const __m256d z64 = _mm256_fmadd_pd(_mm256_set1_pd(-0.28462967654657001), z9, z8);
        const __m256d z76 = _mm256_fmadd_pd(_mm256_set1_pd(-1.30972146789057), z9, z8);
        const __m256d z88 = _mm256_fmadd_pd(_mm256_set1_pd(-1.9189859472289947), z9, z8);
        const __m256d z35 = _mm256_fmadd_pd(_mm256_set1_pd(2), z9, z8);
        const __m256d z15 = _mm256_permute2f128_pd(z11, z13, 0x20);
        const __m256d z17 = _mm256_permute2f128_pd(z11, z13, 0x31);
        const __m256d z16 = _mm256_permute2f128_pd(z12, z14, 0x20);
        const __m256d z18 = _mm256_permute2f128_pd(z12, z14, 0x31);
        const __m256d z19 = _mm256_unpacklo_pd(z15, z16);
        const __m256d z20 = _mm256_unpackhi_pd(z15, z16);
        const __m256d z21 = _mm256_unpacklo_pd(z17, z18);
        const __m256d z22 = _mm256_unpackhi_pd(z17, z18);
        const __m256d z42 = _mm256_fmadd_pd(_mm256_set1_pd(0.83083002600377287), z19, z40);
        const __m256d z43 = _mm256_fmadd_pd(_mm256_set1_pd(1.8192639907090367), z20, z41);
        const __m256d z54 = _mm256_fmadd_pd(_mm256_set1_pd(-1.30972146789057), z19, z52);
        const __m256d z55 = _mm256_fmadd_pd(_mm256_set1_pd(1.5114991487085165), z20, z53);
        const __m256d z66 = _mm256_fmadd_pd(_mm256_set1_pd(-1.918985947228995), z19, z64);
        const __m256d z67 = _mm256_fmadd_pd(_mm256_set1_pd(-0.56346511368285879), z20, z65);
        const __m256d z78 = _mm256_fmadd_pd(_mm256_set1_pd(-0.28462967654657045), z19, z76);
        const __m256d z79 = _mm256_fmadd_pd(_mm256_set1_pd(-1.9796428837618654), z20, z77);
        const __m256d z90 = _mm256_fmadd_pd(_mm256_set1_pd(1.6825070656623624), z19, z88);
        const __m256d z91 = _mm256_fmadd_pd(_mm256_set1_pd(-1.0812816349111949), z20, z89);
        const __m256d z36 = _mm256_fmadd_pd(_mm256_set1_pd(2), z19, z35);
        const __m256d z44 = _mm256_fmadd_pd(_mm256_set1_pd(-0.28462967654657001), z21, z42);
        const __m256d z45 = _mm256_fmadd_pd(_mm256_set1_pd(1.9796428837618656), z22, z43);
        const __m256d z56 = _mm256_fmadd_pd(_mm256_set1_pd(-1.918985947228995), z21, z54);
        const __m256d z57 = _mm256_fmadd_pd(_mm256_set1_pd(-0.56346511368285879), z22, z55);
        const __m256d z68 = _mm256_fmadd_pd(_mm256_set1_pd(0.83083002600377209), z21, z66);
        const __m256d z69 = _mm256_fmadd_pd(_mm256_set1_pd(-1.8192639907090371), z22, z67);
        const __m256d z80 = _mm256_fmadd_pd(_mm256_set1_pd(1.6825070656623624), z21, z78);
        const __m256d z81 = _mm256_fmadd_pd(_mm256_set1_pd(1.0812816349111951), z22, z79);
        const __m256d z92 = _mm256_fmadd_pd(_mm256_set1_pd(-1.30972146789057), z21, z90);
        const __m256d z93 = _mm256_fmadd_pd(_mm256_set1_pd(1.5114991487085165), z22, z91);
        const __m256d z37 = _mm256_fmadd_pd(_mm256_set1_pd(2), z21, z36);
        const __m256d z27 = _mm256_permute2f128_pd(z23, z25, 0x20);
        const __m256d z29 = _mm256_permute2f128_pd(z23, z25, 0x31);
        const __m256d z28 = _mm256_permute2f128_pd(z24, z26, 0x20);
        const __m256d z30 = _mm256_permute2f128_pd(z24, z26, 0x31);
        const __m256d z31 = _mm256_unpacklo_pd(z27, z28);
        const __m256d z32 = _mm256_unpackhi_pd(z27, z28);
        const __m256d z33 = _mm256_unpacklo_pd(z29, z30);
        const __m256d z34 = _mm256_unpackhi_pd(z29, z30);
        const __m256d z46 = _mm256_fmadd_pd(_mm256_set1_pd(-1.30972146789057), z31, z44);
        const __m256d z47 = _mm256_fmadd_pd(_mm256_set1_pd(1.5114991487085165), z32, z45);
        const __m256d z58 = _mm256_fmadd_pd(_mm256_set1_pd(-0.28462967654657045), z31, z56);
        const __m256d z59 = _mm256_fmadd_pd(_mm256_set1_pd(-1.9796428837618654), z32, z57);
        const __m256d z70 = _mm256_fmadd_pd(_mm256_set1_pd(1.6825070656623624), z31, z68);
        const __m256d z71 = _mm256_fmadd_pd(_mm256_set1_pd(1.0812816349111951), z32, z69);
        const __m256d z82 = _mm256_fmadd_pd(_mm256_set1_pd(-1.9189859472289947), z31, z80);
        const __m256d z83 = _mm256_fmadd_pd(_mm256_set1_pd(0.56346511368285934), z32, z81);
        const __m256d z94 = _mm256_fmadd_pd(_mm256_set1_pd(0.83083002600377209), z31, z92);
        const __m256d z95 = _mm256_fmadd_pd(_mm256_set1_pd(-1.8192639907090371), z32, z93);
        const __m256d z38 = _mm256_fmadd_pd(_mm256_set1_pd(2), z31, z37);
        const __m256d z48 = _mm256_fmadd_pd(_mm256_set1_pd(-1.9189859472289947), z33, z46);
        const __m256d z49 = _mm256_fmadd_pd(_mm256_set1_pd(0.56346511368285934), z34, z47);
        const __m256d z60 = _mm256_fmadd_pd(_mm256_set1_pd(1.6825070656623624), z33, z58);
        const __m256d z61 = _mm256_fmadd_pd(_mm256_set1_pd(-1.0812816349111949), z34, z59);
        const __m256d z72 = _mm256_fmadd_pd(_mm256_set1_pd(-1.30972146789057), z33, z70);
        const __m256d z73 = _mm256_fmadd_pd(_mm256_set1_pd(1.5114991487085165), z34, z71);
        const __m256d z84 = _mm256_fmadd_pd(_mm256_set1_pd(0.83083002600377209), z33, z82);
        const __m256d z85 = _mm256_fmadd_pd(_mm256_set1_pd(-1.8192639907090371), z34, z83);
        const __m256d z96 = _mm256_fmadd_pd(_mm256_set1_pd(-0.28462967654657001), z33, z94);
        const __m256d z97 = _mm256_fmadd_pd(_mm256_set1_pd(1.9796428837618656), z34, z95);
        const __m256d z39 = _mm256_fmadd_pd(_mm256_set1_pd(2), z33, z38);
        const __m256d z50 = _mm256_sub_pd(z48, z49);
        const __m256d z51 = _mm256_add_pd(z48, z49);
        const __m256d z62 = _mm256_sub_pd(z60, z61);
        const __m256d z63 = _mm256_add_pd(z60, z61);
        const __m256d z74 = _mm256_sub_pd(z72, z73);
        const __m256d z75 = _mm256_add_pd(z72, z73);
        const __m256d z86 = _mm256_sub_pd(z84, z85);
        const __m256d z87 = _mm256_add_pd(z84, z85);
        const __m256d z98 = _mm256_sub_pd(z96, z97);
        const __m256d z99 = _mm256_add_pd(z96, z97);
        const __m256d z100 = _mm256_unpacklo_pd(z39, z50);
        const __m256d z101 = _mm256_unpackhi_pd(z39, z50);
        const __m256d z102 = _mm256_unpacklo_pd(z62, z74);
        const __m256d z105 = _mm256_permute2f128_pd(z100, z102, 0x31);
        const __m256d z107 = _mm256_permute2f128_pd(z100, z102, 0x20);
        const __m256d z103 = _mm256_unpackhi_pd(z62, z74);
        const __m256d z104 = _mm256_permute2f128_pd(z101, z103, 0x31);
        const __m256d z106 = _mm256_permute2f128_pd(z101, z103, 0x20);
        const __m256d z108 = _mm256_unpacklo_pd(z86, z98);
        const __m256d z109 = _mm256_unpackhi_pd(z86, z98);
        const __m256d z110 = _mm256_unpacklo_pd(z99, z87);
        const __m256d z113 = _mm256_permute2f128_pd(z108, z110, 0x31);
        const __m256d z115 = _mm256_permute2f128_pd(z108, z110, 0x20);
        const __m256d z111 = _mm256_unpackhi_pd(z99, z87);
        const __m256d z112 = _mm256_permute2f128_pd(z109, z111, 0x31);
        const __m256d z114 = _mm256_permute2f128_pd(z109, z111, 0x20);
        const __m256d z116 = _mm256_unpacklo_pd(z87, z75);
        const __m256d z117 = _mm256_unpackhi_pd(z87, z75);
        const __m256d z118 = _mm256_unpacklo_pd(z63, z51);
        const __m256d z121 = _mm256_permute2f128_pd(z116, z118, 0x31);
        const __m256d z123 = _mm256_permute2f128_pd(z116, z118, 0x20);
        const __m256d z119 = _mm256_unpackhi_pd(z63, z51);
        const __m256d z120 = _mm256_permute2f128_pd(z117, z119, 0x31);
        const __m256d z122 = _mm256_permute2f128_pd(z117, z119, 0x20);
        _mm256_storeu_pd(&zout[(size_t)k*OLs + 0], z107);
        _mm256_storeu_pd(&zout[((size_t)k + 1)*OLs + 0], z106);
        _mm256_storeu_pd(&zout[((size_t)k + 2)*OLs + 0], z105);
        _mm256_storeu_pd(&zout[((size_t)k + 3)*OLs + 0], z104);
        _mm256_storeu_pd(&zout[(size_t)k*OLs + 4], z115);
        _mm256_storeu_pd(&zout[((size_t)k + 1)*OLs + 4], z114);
        _mm256_storeu_pd(&zout[((size_t)k + 2)*OLs + 4], z113);
        _mm256_storeu_pd(&zout[((size_t)k + 3)*OLs + 4], z112);
        _mm256_storeu_pd(&zout[(size_t)k*OLs + 7], z123);
        _mm256_storeu_pd(&zout[((size_t)k + 1)*OLs + 7], z122);
        _mm256_storeu_pd(&zout[((size_t)k + 2)*OLs + 7], z121);
        _mm256_storeu_pd(&zout[((size_t)k + 3)*OLs + 7], z120);
        }
        k += 4;
    }
    while (k < count) {  /* two rows at VEX-128 */
        const size_t k1 = k + 1 < count ? k + 1 : k;  /* a lone last row: both lanes on it */
        const double *x0 = &zin[2*((size_t)k*Ls)], *x1 = &zin[2*((size_t)k1*Ls)];
        double *y0 = &zout[(size_t)k*OLs], *y1 = &zout[(size_t)k1*OLs];
        { /* two rows at VEX-128 */
        const __m128d z0 = _mm_loadu_pd(&x0[0]);
        const __m128d z1 = _mm_loadu_pd(&x1[0]);
        const __m128d z3 = _mm_loadu_pd(&x0[2]);
        const __m128d z4 = _mm_loadu_pd(&x1[2]);
        const __m128d z7 = _mm_loadu_pd(&x0[4]);
        const __m128d z8 = _mm_loadu_pd(&x1[4]);
        const __m128d z11 = _mm_loadu_pd(&x0[6]);
        const __m128d z12 = _mm_loadu_pd(&x1[6]);
        const __m128d z15 = _mm_loadu_pd(&x0[8]);
        const __m128d z16 = _mm_loadu_pd(&x1[8]);
        const __m128d z19 = _mm_loadu_pd(&x0[10]);
        const __m128d z20 = _mm_loadu_pd(&x1[10]);
        const __m128d z2 = _mm_unpacklo_pd(z0, z1);
        const __m128d z5 = _mm_unpacklo_pd(z3, z4);
        const __m128d z6 = _mm_unpackhi_pd(z3, z4);
        const __m128d z29 = _mm_mul_pd(_ZW10_c, z6);
        const __m128d z41 = _mm_mul_pd(_ZW11_c, z6);
        const __m128d z53 = _mm_mul_pd(_ZW12_c, z6);
        const __m128d z65 = _mm_mul_pd(_ZW13_c, z6);
        const __m128d z77 = _mm_mul_pd(_ZW14_c, z6);
        const __m128d z28 = _mm_fmadd_pd(_mm_set1_pd(1.6825070656623624), z5, z2);
        const __m128d z40 = _mm_fmadd_pd(_mm_set1_pd(0.83083002600377287), z5, z2);
        const __m128d z52 = _mm_fmadd_pd(_mm_set1_pd(-0.28462967654657001), z5, z2);
        const __m128d z64 = _mm_fmadd_pd(_mm_set1_pd(-1.30972146789057), z5, z2);
        const __m128d z76 = _mm_fmadd_pd(_mm_set1_pd(-1.9189859472289947), z5, z2);
        const __m128d z23 = _mm_fmadd_pd(_mm_set1_pd(2), z5, z2);
        const __m128d z9 = _mm_unpacklo_pd(z7, z8);
        const __m128d z10 = _mm_unpackhi_pd(z7, z8);
        const __m128d z30 = _mm_fmadd_pd(_mm_set1_pd(0.83083002600377287), z9, z28);
        const __m128d z31 = _mm_fmadd_pd(_mm_set1_pd(1.8192639907090367), z10, z29);
        const __m128d z42 = _mm_fmadd_pd(_mm_set1_pd(-1.30972146789057), z9, z40);
        const __m128d z43 = _mm_fmadd_pd(_mm_set1_pd(1.5114991487085165), z10, z41);
        const __m128d z54 = _mm_fmadd_pd(_mm_set1_pd(-1.918985947228995), z9, z52);
        const __m128d z55 = _mm_fmadd_pd(_mm_set1_pd(-0.56346511368285879), z10, z53);
        const __m128d z66 = _mm_fmadd_pd(_mm_set1_pd(-0.28462967654657045), z9, z64);
        const __m128d z67 = _mm_fmadd_pd(_mm_set1_pd(-1.9796428837618654), z10, z65);
        const __m128d z78 = _mm_fmadd_pd(_mm_set1_pd(1.6825070656623624), z9, z76);
        const __m128d z79 = _mm_fmadd_pd(_mm_set1_pd(-1.0812816349111949), z10, z77);
        const __m128d z24 = _mm_fmadd_pd(_mm_set1_pd(2), z9, z23);
        const __m128d z13 = _mm_unpacklo_pd(z11, z12);
        const __m128d z14 = _mm_unpackhi_pd(z11, z12);
        const __m128d z32 = _mm_fmadd_pd(_mm_set1_pd(-0.28462967654657001), z13, z30);
        const __m128d z33 = _mm_fmadd_pd(_mm_set1_pd(1.9796428837618656), z14, z31);
        const __m128d z44 = _mm_fmadd_pd(_mm_set1_pd(-1.918985947228995), z13, z42);
        const __m128d z45 = _mm_fmadd_pd(_mm_set1_pd(-0.56346511368285879), z14, z43);
        const __m128d z56 = _mm_fmadd_pd(_mm_set1_pd(0.83083002600377209), z13, z54);
        const __m128d z57 = _mm_fmadd_pd(_mm_set1_pd(-1.8192639907090371), z14, z55);
        const __m128d z68 = _mm_fmadd_pd(_mm_set1_pd(1.6825070656623624), z13, z66);
        const __m128d z69 = _mm_fmadd_pd(_mm_set1_pd(1.0812816349111951), z14, z67);
        const __m128d z80 = _mm_fmadd_pd(_mm_set1_pd(-1.30972146789057), z13, z78);
        const __m128d z81 = _mm_fmadd_pd(_mm_set1_pd(1.5114991487085165), z14, z79);
        const __m128d z25 = _mm_fmadd_pd(_mm_set1_pd(2), z13, z24);
        const __m128d z17 = _mm_unpacklo_pd(z15, z16);
        const __m128d z18 = _mm_unpackhi_pd(z15, z16);
        const __m128d z34 = _mm_fmadd_pd(_mm_set1_pd(-1.30972146789057), z17, z32);
        const __m128d z35 = _mm_fmadd_pd(_mm_set1_pd(1.5114991487085165), z18, z33);
        const __m128d z46 = _mm_fmadd_pd(_mm_set1_pd(-0.28462967654657045), z17, z44);
        const __m128d z47 = _mm_fmadd_pd(_mm_set1_pd(-1.9796428837618654), z18, z45);
        const __m128d z58 = _mm_fmadd_pd(_mm_set1_pd(1.6825070656623624), z17, z56);
        const __m128d z59 = _mm_fmadd_pd(_mm_set1_pd(1.0812816349111951), z18, z57);
        const __m128d z70 = _mm_fmadd_pd(_mm_set1_pd(-1.9189859472289947), z17, z68);
        const __m128d z71 = _mm_fmadd_pd(_mm_set1_pd(0.56346511368285934), z18, z69);
        const __m128d z82 = _mm_fmadd_pd(_mm_set1_pd(0.83083002600377209), z17, z80);
        const __m128d z83 = _mm_fmadd_pd(_mm_set1_pd(-1.8192639907090371), z18, z81);
        const __m128d z26 = _mm_fmadd_pd(_mm_set1_pd(2), z17, z25);
        const __m128d z21 = _mm_unpacklo_pd(z19, z20);
        const __m128d z22 = _mm_unpackhi_pd(z19, z20);
        const __m128d z36 = _mm_fmadd_pd(_mm_set1_pd(-1.9189859472289947), z21, z34);
        const __m128d z37 = _mm_fmadd_pd(_mm_set1_pd(0.56346511368285934), z22, z35);
        const __m128d z48 = _mm_fmadd_pd(_mm_set1_pd(1.6825070656623624), z21, z46);
        const __m128d z49 = _mm_fmadd_pd(_mm_set1_pd(-1.0812816349111949), z22, z47);
        const __m128d z60 = _mm_fmadd_pd(_mm_set1_pd(-1.30972146789057), z21, z58);
        const __m128d z61 = _mm_fmadd_pd(_mm_set1_pd(1.5114991487085165), z22, z59);
        const __m128d z72 = _mm_fmadd_pd(_mm_set1_pd(0.83083002600377209), z21, z70);
        const __m128d z73 = _mm_fmadd_pd(_mm_set1_pd(-1.8192639907090371), z22, z71);
        const __m128d z84 = _mm_fmadd_pd(_mm_set1_pd(-0.28462967654657001), z21, z82);
        const __m128d z85 = _mm_fmadd_pd(_mm_set1_pd(1.9796428837618656), z22, z83);
        const __m128d z27 = _mm_fmadd_pd(_mm_set1_pd(2), z21, z26);
        const __m128d z38 = _mm_sub_pd(z36, z37);
        const __m128d z88 = _mm_unpacklo_pd(z27, z38);
        const __m128d z89 = _mm_unpackhi_pd(z27, z38);
        const __m128d z39 = _mm_add_pd(z36, z37);
        const __m128d z50 = _mm_sub_pd(z48, z49);
        const __m128d z51 = _mm_add_pd(z48, z49);
        const __m128d z98 = _mm_unpacklo_pd(z51, z39);
        const __m128d z99 = _mm_unpackhi_pd(z51, z39);
        const __m128d z62 = _mm_sub_pd(z60, z61);
        const __m128d z90 = _mm_unpacklo_pd(z50, z62);
        const __m128d z91 = _mm_unpackhi_pd(z50, z62);
        const __m128d z63 = _mm_add_pd(z60, z61);
        const __m128d z96 = _mm_unpacklo_pd(z63, z51);
        const __m128d z97 = _mm_unpackhi_pd(z63, z51);
        const __m128d z74 = _mm_sub_pd(z72, z73);
        const __m128d z75 = _mm_add_pd(z72, z73);
        const __m128d z86 = _mm_sub_pd(z84, z85);
        const __m128d z92 = _mm_unpacklo_pd(z74, z86);
        const __m128d z93 = _mm_unpackhi_pd(z74, z86);
        const __m128d z87 = _mm_add_pd(z84, z85);
        const __m128d z94 = _mm_unpacklo_pd(z87, z75);
        const __m128d z95 = _mm_unpackhi_pd(z87, z75);
        _mm_storeu_pd(&y0[0], z88);
        _mm_storeu_pd(&y1[0], z89);
        _mm_storeu_pd(&y0[2], z90);
        _mm_storeu_pd(&y1[2], z91);
        _mm_storeu_pd(&y0[4], z92);
        _mm_storeu_pd(&y1[4], z93);
        _mm_storeu_pd(&y0[6], z94);
        _mm_storeu_pd(&y1[6], z95);
        _mm_storeu_pd(&y0[8], z96);
        _mm_storeu_pd(&y1[8], z97);
        _mm_storeu_pd(&y0[9], z98);
        _mm_storeu_pd(&y1[9], z99);
        }
        k += 2;
    }
}
