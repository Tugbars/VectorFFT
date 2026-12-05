/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix11_z_r1c_bwd_avx512 - the last backward stage, of radix 11, of a real flat chain: back to
 * 11 real points down each column.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` adjacent columns k: the input is output 0 of the forward stage, real, at
 *   zin[k], and its outputs p = 1..5, complex, at zin[2*p*Ls + 2*k]. The backward real DFT gives
 *   the 11 real values zout[l*OLs + k], l = 0..10. Not normalized: forward and then backward
 *   gives 11 times the input.
 *   Out of place only: the outputs of a block land on columns that the loop has not read yet. No
 *   twiddle table: tw_re, tw_im, Gs and OGs are not used.
 *   Any count. The main loop takes 8 columns for each iteration, then four at 256 bits; then two
 *   in 128-bit vectors, and then a single last column.
 *
 * Figures, one iteration of the main loop: 8 real columns
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             65: 10 add/sub, 5 mul, 50 fused multiply-add, 0 sign flips
 *   shuffles               20
 *   loads / stores         11 / 11
 *   values alive at once   20 at most, in the order written
 *   stack, GCC 16.2 -O3    18 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 11 --cil-r1c --cil-bwd --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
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
void radix11_z_r1c_bwd_avx512(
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
        const __m512d z1 = _mm512_loadu_pd(&zin[(size_t)2*Ls + 2*k + 0]);
        const __m512d z2 = _mm512_loadu_pd(&zin[(size_t)2*Ls + 2*k + 8]);
        const __m512d z7 = _mm512_loadu_pd(&zin[(size_t)4*Ls + 2*k + 0]);
        const __m512d z8 = _mm512_loadu_pd(&zin[(size_t)4*Ls + 2*k + 8]);
        const __m512d z13 = _mm512_loadu_pd(&zin[(size_t)6*Ls + 2*k + 0]);
        const __m512d z14 = _mm512_loadu_pd(&zin[(size_t)6*Ls + 2*k + 8]);
        const __m512d z19 = _mm512_loadu_pd(&zin[(size_t)8*Ls + 2*k + 0]);
        const __m512d z20 = _mm512_loadu_pd(&zin[(size_t)8*Ls + 2*k + 8]);
        const __m512d z25 = _mm512_loadu_pd(&zin[(size_t)10*Ls + 2*k + 0]);
        const __m512d z26 = _mm512_loadu_pd(&zin[(size_t)10*Ls + 2*k + 8]);
        const __m512d z3 = _mm512_shuffle_f64x2(z1, z2, 0x88);
        const __m512d z4 = _mm512_shuffle_f64x2(z1, z2, 0xDD);
        const __m512d z5 = _mm512_unpackhi_pd(z3, z4);
        const __m512d z6 = _mm512_unpacklo_pd(z3, z4);
        const __m512d z36 = _mm512_fmadd_pd(_mm512_set1_pd(1.6825070656623624), z6, z0);
        const __m512d z37 = _mm512_mul_pd(_ZW0_c, z5);
        const __m512d z48 = _mm512_fmadd_pd(_mm512_set1_pd(0.83083002600377287), z6, z0);
        const __m512d z49 = _mm512_mul_pd(_ZW1_c, z5);
        const __m512d z60 = _mm512_fmadd_pd(_mm512_set1_pd(-0.28462967654657001), z6, z0);
        const __m512d z61 = _mm512_mul_pd(_ZW2_c, z5);
        const __m512d z72 = _mm512_fmadd_pd(_mm512_set1_pd(-1.30972146789057), z6, z0);
        const __m512d z73 = _mm512_mul_pd(_ZW3_c, z5);
        const __m512d z84 = _mm512_fmadd_pd(_mm512_set1_pd(-1.9189859472289947), z6, z0);
        const __m512d z85 = _mm512_mul_pd(_ZW4_c, z5);
        const __m512d z31 = _mm512_fmadd_pd(_mm512_set1_pd(2), z6, z0);
        const __m512d z9 = _mm512_shuffle_f64x2(z7, z8, 0x88);
        const __m512d z10 = _mm512_shuffle_f64x2(z7, z8, 0xDD);
        const __m512d z11 = _mm512_unpackhi_pd(z9, z10);
        const __m512d z12 = _mm512_unpacklo_pd(z9, z10);
        const __m512d z38 = _mm512_fmadd_pd(_mm512_set1_pd(0.83083002600377287), z12, z36);
        const __m512d z39 = _mm512_fmadd_pd(_mm512_set1_pd(1.8192639907090367), z11, z37);
        const __m512d z50 = _mm512_fmadd_pd(_mm512_set1_pd(-1.30972146789057), z12, z48);
        const __m512d z51 = _mm512_fmadd_pd(_mm512_set1_pd(1.5114991487085165), z11, z49);
        const __m512d z62 = _mm512_fmadd_pd(_mm512_set1_pd(-1.918985947228995), z12, z60);
        const __m512d z63 = _mm512_fmadd_pd(_mm512_set1_pd(-0.56346511368285879), z11, z61);
        const __m512d z74 = _mm512_fmadd_pd(_mm512_set1_pd(-0.28462967654657045), z12, z72);
        const __m512d z75 = _mm512_fmadd_pd(_mm512_set1_pd(-1.9796428837618654), z11, z73);
        const __m512d z86 = _mm512_fmadd_pd(_mm512_set1_pd(1.6825070656623624), z12, z84);
        const __m512d z87 = _mm512_fmadd_pd(_mm512_set1_pd(-1.0812816349111949), z11, z85);
        const __m512d z32 = _mm512_fmadd_pd(_mm512_set1_pd(2), z12, z31);
        const __m512d z15 = _mm512_shuffle_f64x2(z13, z14, 0x88);
        const __m512d z16 = _mm512_shuffle_f64x2(z13, z14, 0xDD);
        const __m512d z17 = _mm512_unpackhi_pd(z15, z16);
        const __m512d z18 = _mm512_unpacklo_pd(z15, z16);
        const __m512d z40 = _mm512_fmadd_pd(_mm512_set1_pd(-0.28462967654657001), z18, z38);
        const __m512d z41 = _mm512_fmadd_pd(_mm512_set1_pd(1.9796428837618656), z17, z39);
        const __m512d z52 = _mm512_fmadd_pd(_mm512_set1_pd(-1.918985947228995), z18, z50);
        const __m512d z53 = _mm512_fmadd_pd(_mm512_set1_pd(-0.56346511368285879), z17, z51);
        const __m512d z64 = _mm512_fmadd_pd(_mm512_set1_pd(0.83083002600377209), z18, z62);
        const __m512d z65 = _mm512_fmadd_pd(_mm512_set1_pd(-1.8192639907090371), z17, z63);
        const __m512d z76 = _mm512_fmadd_pd(_mm512_set1_pd(1.6825070656623624), z18, z74);
        const __m512d z77 = _mm512_fmadd_pd(_mm512_set1_pd(1.0812816349111951), z17, z75);
        const __m512d z88 = _mm512_fmadd_pd(_mm512_set1_pd(-1.30972146789057), z18, z86);
        const __m512d z89 = _mm512_fmadd_pd(_mm512_set1_pd(1.5114991487085165), z17, z87);
        const __m512d z33 = _mm512_fmadd_pd(_mm512_set1_pd(2), z18, z32);
        const __m512d z21 = _mm512_shuffle_f64x2(z19, z20, 0x88);
        const __m512d z22 = _mm512_shuffle_f64x2(z19, z20, 0xDD);
        const __m512d z23 = _mm512_unpackhi_pd(z21, z22);
        const __m512d z24 = _mm512_unpacklo_pd(z21, z22);
        const __m512d z42 = _mm512_fmadd_pd(_mm512_set1_pd(-1.30972146789057), z24, z40);
        const __m512d z43 = _mm512_fmadd_pd(_mm512_set1_pd(1.5114991487085165), z23, z41);
        const __m512d z54 = _mm512_fmadd_pd(_mm512_set1_pd(-0.28462967654657045), z24, z52);
        const __m512d z55 = _mm512_fmadd_pd(_mm512_set1_pd(-1.9796428837618654), z23, z53);
        const __m512d z66 = _mm512_fmadd_pd(_mm512_set1_pd(1.6825070656623624), z24, z64);
        const __m512d z67 = _mm512_fmadd_pd(_mm512_set1_pd(1.0812816349111951), z23, z65);
        const __m512d z78 = _mm512_fmadd_pd(_mm512_set1_pd(-1.9189859472289947), z24, z76);
        const __m512d z79 = _mm512_fmadd_pd(_mm512_set1_pd(0.56346511368285934), z23, z77);
        const __m512d z90 = _mm512_fmadd_pd(_mm512_set1_pd(0.83083002600377209), z24, z88);
        const __m512d z91 = _mm512_fmadd_pd(_mm512_set1_pd(-1.8192639907090371), z23, z89);
        const __m512d z34 = _mm512_fmadd_pd(_mm512_set1_pd(2), z24, z33);
        const __m512d z27 = _mm512_shuffle_f64x2(z25, z26, 0x88);
        const __m512d z28 = _mm512_shuffle_f64x2(z25, z26, 0xDD);
        const __m512d z29 = _mm512_unpackhi_pd(z27, z28);
        const __m512d z30 = _mm512_unpacklo_pd(z27, z28);
        const __m512d z35 = _mm512_fmadd_pd(_mm512_set1_pd(2), z30, z34);
        const __m512d z44 = _mm512_fmadd_pd(_mm512_set1_pd(-1.9189859472289947), z30, z42);
        const __m512d z45 = _mm512_fmadd_pd(_mm512_set1_pd(0.56346511368285934), z29, z43);
        const __m512d z46 = _mm512_sub_pd(z44, z45);
        const __m512d z47 = _mm512_add_pd(z44, z45);
        const __m512d z56 = _mm512_fmadd_pd(_mm512_set1_pd(1.6825070656623624), z30, z54);
        const __m512d z57 = _mm512_fmadd_pd(_mm512_set1_pd(-1.0812816349111949), z29, z55);
        const __m512d z58 = _mm512_sub_pd(z56, z57);
        const __m512d z59 = _mm512_add_pd(z56, z57);
        const __m512d z68 = _mm512_fmadd_pd(_mm512_set1_pd(-1.30972146789057), z30, z66);
        const __m512d z69 = _mm512_fmadd_pd(_mm512_set1_pd(1.5114991487085165), z29, z67);
        const __m512d z70 = _mm512_sub_pd(z68, z69);
        const __m512d z71 = _mm512_add_pd(z68, z69);
        const __m512d z80 = _mm512_fmadd_pd(_mm512_set1_pd(0.83083002600377209), z30, z78);
        const __m512d z81 = _mm512_fmadd_pd(_mm512_set1_pd(-1.8192639907090371), z29, z79);
        const __m512d z82 = _mm512_sub_pd(z80, z81);
        const __m512d z83 = _mm512_add_pd(z80, z81);
        const __m512d z92 = _mm512_fmadd_pd(_mm512_set1_pd(-0.28462967654657001), z30, z90);
        const __m512d z93 = _mm512_fmadd_pd(_mm512_set1_pd(1.9796428837618656), z29, z91);
        const __m512d z94 = _mm512_sub_pd(z92, z93);
        const __m512d z95 = _mm512_add_pd(z92, z93);
        _mm512_storeu_pd(&zout[(size_t)0*OLs + k], z35);
        _mm512_storeu_pd(&zout[(size_t)1*OLs + k], z46);
        _mm512_storeu_pd(&zout[(size_t)2*OLs + k], z58);
        _mm512_storeu_pd(&zout[(size_t)3*OLs + k], z70);
        _mm512_storeu_pd(&zout[(size_t)4*OLs + k], z82);
        _mm512_storeu_pd(&zout[(size_t)5*OLs + k], z94);
        _mm512_storeu_pd(&zout[(size_t)6*OLs + k], z95);
        _mm512_storeu_pd(&zout[(size_t)7*OLs + k], z83);
        _mm512_storeu_pd(&zout[(size_t)8*OLs + k], z71);
        _mm512_storeu_pd(&zout[(size_t)9*OLs + k], z59);
        _mm512_storeu_pd(&zout[(size_t)10*OLs + k], z47);
        }
    }
    if (k + 4 <= count) {  /* four columns at 256 bits */
        { /* four columns at 256 bits */
        const __m256d z0 = _mm256_loadu_pd(&zin[(size_t)0*Ls + k]);
        const __m256d z1 = _mm256_loadu_pd(&zin[(size_t)2*Ls + 2*k + 0]);
        const __m256d z2 = _mm256_loadu_pd(&zin[(size_t)2*Ls + 2*k + 4]);
        const __m256d z7 = _mm256_loadu_pd(&zin[(size_t)4*Ls + 2*k + 0]);
        const __m256d z8 = _mm256_loadu_pd(&zin[(size_t)4*Ls + 2*k + 4]);
        const __m256d z13 = _mm256_loadu_pd(&zin[(size_t)6*Ls + 2*k + 0]);
        const __m256d z14 = _mm256_loadu_pd(&zin[(size_t)6*Ls + 2*k + 4]);
        const __m256d z19 = _mm256_loadu_pd(&zin[(size_t)8*Ls + 2*k + 0]);
        const __m256d z20 = _mm256_loadu_pd(&zin[(size_t)8*Ls + 2*k + 4]);
        const __m256d z25 = _mm256_loadu_pd(&zin[(size_t)10*Ls + 2*k + 0]);
        const __m256d z26 = _mm256_loadu_pd(&zin[(size_t)10*Ls + 2*k + 4]);
        const __m256d z3 = _mm256_permute2f128_pd(z1, z2, 0x20);
        const __m256d z4 = _mm256_permute2f128_pd(z1, z2, 0x31);
        const __m256d z5 = _mm256_unpackhi_pd(z3, z4);
        const __m256d z6 = _mm256_unpacklo_pd(z3, z4);
        const __m256d z36 = _mm256_fmadd_pd(_mm256_set1_pd(1.6825070656623624), z6, z0);
        const __m256d z37 = _mm256_mul_pd(_ZW5_c, z5);
        const __m256d z48 = _mm256_fmadd_pd(_mm256_set1_pd(0.83083002600377287), z6, z0);
        const __m256d z49 = _mm256_mul_pd(_ZW6_c, z5);
        const __m256d z60 = _mm256_fmadd_pd(_mm256_set1_pd(-0.28462967654657001), z6, z0);
        const __m256d z61 = _mm256_mul_pd(_ZW7_c, z5);
        const __m256d z72 = _mm256_fmadd_pd(_mm256_set1_pd(-1.30972146789057), z6, z0);
        const __m256d z73 = _mm256_mul_pd(_ZW8_c, z5);
        const __m256d z84 = _mm256_fmadd_pd(_mm256_set1_pd(-1.9189859472289947), z6, z0);
        const __m256d z85 = _mm256_mul_pd(_ZW9_c, z5);
        const __m256d z31 = _mm256_fmadd_pd(_mm256_set1_pd(2), z6, z0);
        const __m256d z9 = _mm256_permute2f128_pd(z7, z8, 0x20);
        const __m256d z10 = _mm256_permute2f128_pd(z7, z8, 0x31);
        const __m256d z11 = _mm256_unpackhi_pd(z9, z10);
        const __m256d z12 = _mm256_unpacklo_pd(z9, z10);
        const __m256d z38 = _mm256_fmadd_pd(_mm256_set1_pd(0.83083002600377287), z12, z36);
        const __m256d z39 = _mm256_fmadd_pd(_mm256_set1_pd(1.8192639907090367), z11, z37);
        const __m256d z50 = _mm256_fmadd_pd(_mm256_set1_pd(-1.30972146789057), z12, z48);
        const __m256d z51 = _mm256_fmadd_pd(_mm256_set1_pd(1.5114991487085165), z11, z49);
        const __m256d z62 = _mm256_fmadd_pd(_mm256_set1_pd(-1.918985947228995), z12, z60);
        const __m256d z63 = _mm256_fmadd_pd(_mm256_set1_pd(-0.56346511368285879), z11, z61);
        const __m256d z74 = _mm256_fmadd_pd(_mm256_set1_pd(-0.28462967654657045), z12, z72);
        const __m256d z75 = _mm256_fmadd_pd(_mm256_set1_pd(-1.9796428837618654), z11, z73);
        const __m256d z86 = _mm256_fmadd_pd(_mm256_set1_pd(1.6825070656623624), z12, z84);
        const __m256d z87 = _mm256_fmadd_pd(_mm256_set1_pd(-1.0812816349111949), z11, z85);
        const __m256d z32 = _mm256_fmadd_pd(_mm256_set1_pd(2), z12, z31);
        const __m256d z15 = _mm256_permute2f128_pd(z13, z14, 0x20);
        const __m256d z16 = _mm256_permute2f128_pd(z13, z14, 0x31);
        const __m256d z17 = _mm256_unpackhi_pd(z15, z16);
        const __m256d z18 = _mm256_unpacklo_pd(z15, z16);
        const __m256d z40 = _mm256_fmadd_pd(_mm256_set1_pd(-0.28462967654657001), z18, z38);
        const __m256d z41 = _mm256_fmadd_pd(_mm256_set1_pd(1.9796428837618656), z17, z39);
        const __m256d z52 = _mm256_fmadd_pd(_mm256_set1_pd(-1.918985947228995), z18, z50);
        const __m256d z53 = _mm256_fmadd_pd(_mm256_set1_pd(-0.56346511368285879), z17, z51);
        const __m256d z64 = _mm256_fmadd_pd(_mm256_set1_pd(0.83083002600377209), z18, z62);
        const __m256d z65 = _mm256_fmadd_pd(_mm256_set1_pd(-1.8192639907090371), z17, z63);
        const __m256d z76 = _mm256_fmadd_pd(_mm256_set1_pd(1.6825070656623624), z18, z74);
        const __m256d z77 = _mm256_fmadd_pd(_mm256_set1_pd(1.0812816349111951), z17, z75);
        const __m256d z88 = _mm256_fmadd_pd(_mm256_set1_pd(-1.30972146789057), z18, z86);
        const __m256d z89 = _mm256_fmadd_pd(_mm256_set1_pd(1.5114991487085165), z17, z87);
        const __m256d z33 = _mm256_fmadd_pd(_mm256_set1_pd(2), z18, z32);
        const __m256d z21 = _mm256_permute2f128_pd(z19, z20, 0x20);
        const __m256d z22 = _mm256_permute2f128_pd(z19, z20, 0x31);
        const __m256d z23 = _mm256_unpackhi_pd(z21, z22);
        const __m256d z24 = _mm256_unpacklo_pd(z21, z22);
        const __m256d z42 = _mm256_fmadd_pd(_mm256_set1_pd(-1.30972146789057), z24, z40);
        const __m256d z43 = _mm256_fmadd_pd(_mm256_set1_pd(1.5114991487085165), z23, z41);
        const __m256d z54 = _mm256_fmadd_pd(_mm256_set1_pd(-0.28462967654657045), z24, z52);
        const __m256d z55 = _mm256_fmadd_pd(_mm256_set1_pd(-1.9796428837618654), z23, z53);
        const __m256d z66 = _mm256_fmadd_pd(_mm256_set1_pd(1.6825070656623624), z24, z64);
        const __m256d z67 = _mm256_fmadd_pd(_mm256_set1_pd(1.0812816349111951), z23, z65);
        const __m256d z78 = _mm256_fmadd_pd(_mm256_set1_pd(-1.9189859472289947), z24, z76);
        const __m256d z79 = _mm256_fmadd_pd(_mm256_set1_pd(0.56346511368285934), z23, z77);
        const __m256d z90 = _mm256_fmadd_pd(_mm256_set1_pd(0.83083002600377209), z24, z88);
        const __m256d z91 = _mm256_fmadd_pd(_mm256_set1_pd(-1.8192639907090371), z23, z89);
        const __m256d z34 = _mm256_fmadd_pd(_mm256_set1_pd(2), z24, z33);
        const __m256d z27 = _mm256_permute2f128_pd(z25, z26, 0x20);
        const __m256d z28 = _mm256_permute2f128_pd(z25, z26, 0x31);
        const __m256d z29 = _mm256_unpackhi_pd(z27, z28);
        const __m256d z30 = _mm256_unpacklo_pd(z27, z28);
        const __m256d z35 = _mm256_fmadd_pd(_mm256_set1_pd(2), z30, z34);
        const __m256d z44 = _mm256_fmadd_pd(_mm256_set1_pd(-1.9189859472289947), z30, z42);
        const __m256d z45 = _mm256_fmadd_pd(_mm256_set1_pd(0.56346511368285934), z29, z43);
        const __m256d z46 = _mm256_sub_pd(z44, z45);
        const __m256d z47 = _mm256_add_pd(z44, z45);
        const __m256d z56 = _mm256_fmadd_pd(_mm256_set1_pd(1.6825070656623624), z30, z54);
        const __m256d z57 = _mm256_fmadd_pd(_mm256_set1_pd(-1.0812816349111949), z29, z55);
        const __m256d z58 = _mm256_sub_pd(z56, z57);
        const __m256d z59 = _mm256_add_pd(z56, z57);
        const __m256d z68 = _mm256_fmadd_pd(_mm256_set1_pd(-1.30972146789057), z30, z66);
        const __m256d z69 = _mm256_fmadd_pd(_mm256_set1_pd(1.5114991487085165), z29, z67);
        const __m256d z70 = _mm256_sub_pd(z68, z69);
        const __m256d z71 = _mm256_add_pd(z68, z69);
        const __m256d z80 = _mm256_fmadd_pd(_mm256_set1_pd(0.83083002600377209), z30, z78);
        const __m256d z81 = _mm256_fmadd_pd(_mm256_set1_pd(-1.8192639907090371), z29, z79);
        const __m256d z82 = _mm256_sub_pd(z80, z81);
        const __m256d z83 = _mm256_add_pd(z80, z81);
        const __m256d z92 = _mm256_fmadd_pd(_mm256_set1_pd(-0.28462967654657001), z30, z90);
        const __m256d z93 = _mm256_fmadd_pd(_mm256_set1_pd(1.9796428837618656), z29, z91);
        const __m256d z94 = _mm256_sub_pd(z92, z93);
        const __m256d z95 = _mm256_add_pd(z92, z93);
        _mm256_storeu_pd(&zout[(size_t)0*OLs + k], z35);
        _mm256_storeu_pd(&zout[(size_t)1*OLs + k], z46);
        _mm256_storeu_pd(&zout[(size_t)2*OLs + k], z58);
        _mm256_storeu_pd(&zout[(size_t)3*OLs + k], z70);
        _mm256_storeu_pd(&zout[(size_t)4*OLs + k], z82);
        _mm256_storeu_pd(&zout[(size_t)5*OLs + k], z94);
        _mm256_storeu_pd(&zout[(size_t)6*OLs + k], z95);
        _mm256_storeu_pd(&zout[(size_t)7*OLs + k], z83);
        _mm256_storeu_pd(&zout[(size_t)8*OLs + k], z71);
        _mm256_storeu_pd(&zout[(size_t)9*OLs + k], z59);
        _mm256_storeu_pd(&zout[(size_t)10*OLs + k], z47);
        }
        k += 4;
    }
    if (k + 2 <= count) {  /* two columns at VEX-128 */
        { /* two columns at VEX-128 */
        const __m128d z0 = _mm_loadu_pd(&zin[(size_t)0*Ls + k]);
        const __m128d z1 = _mm_loadu_pd(&zin[(size_t)2*Ls + 2*k + 0]);
        const __m128d z2 = _mm_loadu_pd(&zin[(size_t)2*Ls + 2*k + 2]);
        const __m128d z5 = _mm_loadu_pd(&zin[(size_t)4*Ls + 2*k + 0]);
        const __m128d z6 = _mm_loadu_pd(&zin[(size_t)4*Ls + 2*k + 2]);
        const __m128d z9 = _mm_loadu_pd(&zin[(size_t)6*Ls + 2*k + 0]);
        const __m128d z10 = _mm_loadu_pd(&zin[(size_t)6*Ls + 2*k + 2]);
        const __m128d z13 = _mm_loadu_pd(&zin[(size_t)8*Ls + 2*k + 0]);
        const __m128d z14 = _mm_loadu_pd(&zin[(size_t)8*Ls + 2*k + 2]);
        const __m128d z17 = _mm_loadu_pd(&zin[(size_t)10*Ls + 2*k + 0]);
        const __m128d z18 = _mm_loadu_pd(&zin[(size_t)10*Ls + 2*k + 2]);
        const __m128d z3 = _mm_unpackhi_pd(z1, z2);
        const __m128d z4 = _mm_unpacklo_pd(z1, z2);
        const __m128d z26 = _mm_fmadd_pd(_mm_set1_pd(1.6825070656623624), z4, z0);
        const __m128d z27 = _mm_mul_pd(_ZW10_c, z3);
        const __m128d z38 = _mm_fmadd_pd(_mm_set1_pd(0.83083002600377287), z4, z0);
        const __m128d z39 = _mm_mul_pd(_ZW11_c, z3);
        const __m128d z50 = _mm_fmadd_pd(_mm_set1_pd(-0.28462967654657001), z4, z0);
        const __m128d z51 = _mm_mul_pd(_ZW12_c, z3);
        const __m128d z62 = _mm_fmadd_pd(_mm_set1_pd(-1.30972146789057), z4, z0);
        const __m128d z63 = _mm_mul_pd(_ZW13_c, z3);
        const __m128d z74 = _mm_fmadd_pd(_mm_set1_pd(-1.9189859472289947), z4, z0);
        const __m128d z75 = _mm_mul_pd(_ZW14_c, z3);
        const __m128d z21 = _mm_fmadd_pd(_mm_set1_pd(2), z4, z0);
        const __m128d z7 = _mm_unpackhi_pd(z5, z6);
        const __m128d z8 = _mm_unpacklo_pd(z5, z6);
        const __m128d z28 = _mm_fmadd_pd(_mm_set1_pd(0.83083002600377287), z8, z26);
        const __m128d z29 = _mm_fmadd_pd(_mm_set1_pd(1.8192639907090367), z7, z27);
        const __m128d z40 = _mm_fmadd_pd(_mm_set1_pd(-1.30972146789057), z8, z38);
        const __m128d z41 = _mm_fmadd_pd(_mm_set1_pd(1.5114991487085165), z7, z39);
        const __m128d z52 = _mm_fmadd_pd(_mm_set1_pd(-1.918985947228995), z8, z50);
        const __m128d z53 = _mm_fmadd_pd(_mm_set1_pd(-0.56346511368285879), z7, z51);
        const __m128d z64 = _mm_fmadd_pd(_mm_set1_pd(-0.28462967654657045), z8, z62);
        const __m128d z65 = _mm_fmadd_pd(_mm_set1_pd(-1.9796428837618654), z7, z63);
        const __m128d z76 = _mm_fmadd_pd(_mm_set1_pd(1.6825070656623624), z8, z74);
        const __m128d z77 = _mm_fmadd_pd(_mm_set1_pd(-1.0812816349111949), z7, z75);
        const __m128d z22 = _mm_fmadd_pd(_mm_set1_pd(2), z8, z21);
        const __m128d z11 = _mm_unpackhi_pd(z9, z10);
        const __m128d z12 = _mm_unpacklo_pd(z9, z10);
        const __m128d z30 = _mm_fmadd_pd(_mm_set1_pd(-0.28462967654657001), z12, z28);
        const __m128d z31 = _mm_fmadd_pd(_mm_set1_pd(1.9796428837618656), z11, z29);
        const __m128d z42 = _mm_fmadd_pd(_mm_set1_pd(-1.918985947228995), z12, z40);
        const __m128d z43 = _mm_fmadd_pd(_mm_set1_pd(-0.56346511368285879), z11, z41);
        const __m128d z54 = _mm_fmadd_pd(_mm_set1_pd(0.83083002600377209), z12, z52);
        const __m128d z55 = _mm_fmadd_pd(_mm_set1_pd(-1.8192639907090371), z11, z53);
        const __m128d z66 = _mm_fmadd_pd(_mm_set1_pd(1.6825070656623624), z12, z64);
        const __m128d z67 = _mm_fmadd_pd(_mm_set1_pd(1.0812816349111951), z11, z65);
        const __m128d z78 = _mm_fmadd_pd(_mm_set1_pd(-1.30972146789057), z12, z76);
        const __m128d z79 = _mm_fmadd_pd(_mm_set1_pd(1.5114991487085165), z11, z77);
        const __m128d z23 = _mm_fmadd_pd(_mm_set1_pd(2), z12, z22);
        const __m128d z15 = _mm_unpackhi_pd(z13, z14);
        const __m128d z16 = _mm_unpacklo_pd(z13, z14);
        const __m128d z32 = _mm_fmadd_pd(_mm_set1_pd(-1.30972146789057), z16, z30);
        const __m128d z33 = _mm_fmadd_pd(_mm_set1_pd(1.5114991487085165), z15, z31);
        const __m128d z44 = _mm_fmadd_pd(_mm_set1_pd(-0.28462967654657045), z16, z42);
        const __m128d z45 = _mm_fmadd_pd(_mm_set1_pd(-1.9796428837618654), z15, z43);
        const __m128d z56 = _mm_fmadd_pd(_mm_set1_pd(1.6825070656623624), z16, z54);
        const __m128d z57 = _mm_fmadd_pd(_mm_set1_pd(1.0812816349111951), z15, z55);
        const __m128d z68 = _mm_fmadd_pd(_mm_set1_pd(-1.9189859472289947), z16, z66);
        const __m128d z69 = _mm_fmadd_pd(_mm_set1_pd(0.56346511368285934), z15, z67);
        const __m128d z80 = _mm_fmadd_pd(_mm_set1_pd(0.83083002600377209), z16, z78);
        const __m128d z81 = _mm_fmadd_pd(_mm_set1_pd(-1.8192639907090371), z15, z79);
        const __m128d z24 = _mm_fmadd_pd(_mm_set1_pd(2), z16, z23);
        const __m128d z19 = _mm_unpackhi_pd(z17, z18);
        const __m128d z20 = _mm_unpacklo_pd(z17, z18);
        const __m128d z25 = _mm_fmadd_pd(_mm_set1_pd(2), z20, z24);
        const __m128d z34 = _mm_fmadd_pd(_mm_set1_pd(-1.9189859472289947), z20, z32);
        const __m128d z35 = _mm_fmadd_pd(_mm_set1_pd(0.56346511368285934), z19, z33);
        const __m128d z36 = _mm_sub_pd(z34, z35);
        const __m128d z37 = _mm_add_pd(z34, z35);
        const __m128d z46 = _mm_fmadd_pd(_mm_set1_pd(1.6825070656623624), z20, z44);
        const __m128d z47 = _mm_fmadd_pd(_mm_set1_pd(-1.0812816349111949), z19, z45);
        const __m128d z48 = _mm_sub_pd(z46, z47);
        const __m128d z49 = _mm_add_pd(z46, z47);
        const __m128d z58 = _mm_fmadd_pd(_mm_set1_pd(-1.30972146789057), z20, z56);
        const __m128d z59 = _mm_fmadd_pd(_mm_set1_pd(1.5114991487085165), z19, z57);
        const __m128d z60 = _mm_sub_pd(z58, z59);
        const __m128d z61 = _mm_add_pd(z58, z59);
        const __m128d z70 = _mm_fmadd_pd(_mm_set1_pd(0.83083002600377209), z20, z68);
        const __m128d z71 = _mm_fmadd_pd(_mm_set1_pd(-1.8192639907090371), z19, z69);
        const __m128d z72 = _mm_sub_pd(z70, z71);
        const __m128d z73 = _mm_add_pd(z70, z71);
        const __m128d z82 = _mm_fmadd_pd(_mm_set1_pd(-0.28462967654657001), z20, z80);
        const __m128d z83 = _mm_fmadd_pd(_mm_set1_pd(1.9796428837618656), z19, z81);
        const __m128d z84 = _mm_sub_pd(z82, z83);
        const __m128d z85 = _mm_add_pd(z82, z83);
        _mm_storeu_pd(&zout[(size_t)0*OLs + k], z25);
        _mm_storeu_pd(&zout[(size_t)1*OLs + k], z36);
        _mm_storeu_pd(&zout[(size_t)2*OLs + k], z48);
        _mm_storeu_pd(&zout[(size_t)3*OLs + k], z60);
        _mm_storeu_pd(&zout[(size_t)4*OLs + k], z72);
        _mm_storeu_pd(&zout[(size_t)5*OLs + k], z84);
        _mm_storeu_pd(&zout[(size_t)6*OLs + k], z85);
        _mm_storeu_pd(&zout[(size_t)7*OLs + k], z73);
        _mm_storeu_pd(&zout[(size_t)8*OLs + k], z61);
        _mm_storeu_pd(&zout[(size_t)9*OLs + k], z49);
        _mm_storeu_pd(&zout[(size_t)10*OLs + k], z37);
        }
        k += 2;
    }
    if (k < count) {  /* the last lone column */
        { /* the last lone column */
        const __m128d z0 = _mm_load_sd(&zin[(size_t)0*Ls + k]);
        const __m128d z1 = _mm_loadu_pd(&zin[(size_t)2*Ls + 2*k + 0]);
        const __m128d z3 = _mm_loadu_pd(&zin[(size_t)4*Ls + 2*k + 0]);
        const __m128d z5 = _mm_loadu_pd(&zin[(size_t)6*Ls + 2*k + 0]);
        const __m128d z7 = _mm_loadu_pd(&zin[(size_t)8*Ls + 2*k + 0]);
        const __m128d z9 = _mm_loadu_pd(&zin[(size_t)10*Ls + 2*k + 0]);
        const __m128d z2 = _mm_unpackhi_pd(z1, z1);
        const __m128d z16 = _mm_fmadd_pd(_mm_set1_pd(1.6825070656623624), z1, z0);
        const __m128d z17 = _mm_mul_pd(_ZW10_c, z2);
        const __m128d z28 = _mm_fmadd_pd(_mm_set1_pd(0.83083002600377287), z1, z0);
        const __m128d z29 = _mm_mul_pd(_ZW11_c, z2);
        const __m128d z40 = _mm_fmadd_pd(_mm_set1_pd(-0.28462967654657001), z1, z0);
        const __m128d z41 = _mm_mul_pd(_ZW12_c, z2);
        const __m128d z52 = _mm_fmadd_pd(_mm_set1_pd(-1.30972146789057), z1, z0);
        const __m128d z53 = _mm_mul_pd(_ZW13_c, z2);
        const __m128d z64 = _mm_fmadd_pd(_mm_set1_pd(-1.9189859472289947), z1, z0);
        const __m128d z65 = _mm_mul_pd(_ZW14_c, z2);
        const __m128d z11 = _mm_fmadd_pd(_mm_set1_pd(2), z1, z0);
        const __m128d z4 = _mm_unpackhi_pd(z3, z3);
        const __m128d z18 = _mm_fmadd_pd(_mm_set1_pd(0.83083002600377287), z3, z16);
        const __m128d z30 = _mm_fmadd_pd(_mm_set1_pd(-1.30972146789057), z3, z28);
        const __m128d z42 = _mm_fmadd_pd(_mm_set1_pd(-1.918985947228995), z3, z40);
        const __m128d z54 = _mm_fmadd_pd(_mm_set1_pd(-0.28462967654657045), z3, z52);
        const __m128d z66 = _mm_fmadd_pd(_mm_set1_pd(1.6825070656623624), z3, z64);
        const __m128d z19 = _mm_fmadd_pd(_mm_set1_pd(1.8192639907090367), z4, z17);
        const __m128d z31 = _mm_fmadd_pd(_mm_set1_pd(1.5114991487085165), z4, z29);
        const __m128d z43 = _mm_fmadd_pd(_mm_set1_pd(-0.56346511368285879), z4, z41);
        const __m128d z55 = _mm_fmadd_pd(_mm_set1_pd(-1.9796428837618654), z4, z53);
        const __m128d z67 = _mm_fmadd_pd(_mm_set1_pd(-1.0812816349111949), z4, z65);
        const __m128d z12 = _mm_fmadd_pd(_mm_set1_pd(2), z3, z11);
        const __m128d z6 = _mm_unpackhi_pd(z5, z5);
        const __m128d z20 = _mm_fmadd_pd(_mm_set1_pd(-0.28462967654657001), z5, z18);
        const __m128d z32 = _mm_fmadd_pd(_mm_set1_pd(-1.918985947228995), z5, z30);
        const __m128d z44 = _mm_fmadd_pd(_mm_set1_pd(0.83083002600377209), z5, z42);
        const __m128d z56 = _mm_fmadd_pd(_mm_set1_pd(1.6825070656623624), z5, z54);
        const __m128d z68 = _mm_fmadd_pd(_mm_set1_pd(-1.30972146789057), z5, z66);
        const __m128d z21 = _mm_fmadd_pd(_mm_set1_pd(1.9796428837618656), z6, z19);
        const __m128d z33 = _mm_fmadd_pd(_mm_set1_pd(-0.56346511368285879), z6, z31);
        const __m128d z45 = _mm_fmadd_pd(_mm_set1_pd(-1.8192639907090371), z6, z43);
        const __m128d z57 = _mm_fmadd_pd(_mm_set1_pd(1.0812816349111951), z6, z55);
        const __m128d z69 = _mm_fmadd_pd(_mm_set1_pd(1.5114991487085165), z6, z67);
        const __m128d z13 = _mm_fmadd_pd(_mm_set1_pd(2), z5, z12);
        const __m128d z8 = _mm_unpackhi_pd(z7, z7);
        const __m128d z22 = _mm_fmadd_pd(_mm_set1_pd(-1.30972146789057), z7, z20);
        const __m128d z34 = _mm_fmadd_pd(_mm_set1_pd(-0.28462967654657045), z7, z32);
        const __m128d z46 = _mm_fmadd_pd(_mm_set1_pd(1.6825070656623624), z7, z44);
        const __m128d z58 = _mm_fmadd_pd(_mm_set1_pd(-1.9189859472289947), z7, z56);
        const __m128d z70 = _mm_fmadd_pd(_mm_set1_pd(0.83083002600377209), z7, z68);
        const __m128d z23 = _mm_fmadd_pd(_mm_set1_pd(1.5114991487085165), z8, z21);
        const __m128d z35 = _mm_fmadd_pd(_mm_set1_pd(-1.9796428837618654), z8, z33);
        const __m128d z47 = _mm_fmadd_pd(_mm_set1_pd(1.0812816349111951), z8, z45);
        const __m128d z59 = _mm_fmadd_pd(_mm_set1_pd(0.56346511368285934), z8, z57);
        const __m128d z71 = _mm_fmadd_pd(_mm_set1_pd(-1.8192639907090371), z8, z69);
        const __m128d z14 = _mm_fmadd_pd(_mm_set1_pd(2), z7, z13);
        const __m128d z15 = _mm_fmadd_pd(_mm_set1_pd(2), z9, z14);
        const __m128d z10 = _mm_unpackhi_pd(z9, z9);
        const __m128d z24 = _mm_fmadd_pd(_mm_set1_pd(-1.9189859472289947), z9, z22);
        const __m128d z36 = _mm_fmadd_pd(_mm_set1_pd(1.6825070656623624), z9, z34);
        const __m128d z48 = _mm_fmadd_pd(_mm_set1_pd(-1.30972146789057), z9, z46);
        const __m128d z60 = _mm_fmadd_pd(_mm_set1_pd(0.83083002600377209), z9, z58);
        const __m128d z72 = _mm_fmadd_pd(_mm_set1_pd(-0.28462967654657001), z9, z70);
        const __m128d z25 = _mm_fmadd_pd(_mm_set1_pd(0.56346511368285934), z10, z23);
        const __m128d z26 = _mm_sub_pd(z24, z25);
        const __m128d z27 = _mm_add_pd(z24, z25);
        const __m128d z37 = _mm_fmadd_pd(_mm_set1_pd(-1.0812816349111949), z10, z35);
        const __m128d z38 = _mm_sub_pd(z36, z37);
        const __m128d z39 = _mm_add_pd(z36, z37);
        const __m128d z49 = _mm_fmadd_pd(_mm_set1_pd(1.5114991487085165), z10, z47);
        const __m128d z50 = _mm_sub_pd(z48, z49);
        const __m128d z51 = _mm_add_pd(z48, z49);
        const __m128d z61 = _mm_fmadd_pd(_mm_set1_pd(-1.8192639907090371), z10, z59);
        const __m128d z62 = _mm_sub_pd(z60, z61);
        const __m128d z63 = _mm_add_pd(z60, z61);
        const __m128d z73 = _mm_fmadd_pd(_mm_set1_pd(1.9796428837618656), z10, z71);
        const __m128d z74 = _mm_sub_pd(z72, z73);
        const __m128d z75 = _mm_add_pd(z72, z73);
        _mm_store_sd(&zout[(size_t)0*OLs + k], z15);
        _mm_store_sd(&zout[(size_t)1*OLs + k], z26);
        _mm_store_sd(&zout[(size_t)2*OLs + k], z38);
        _mm_store_sd(&zout[(size_t)3*OLs + k], z50);
        _mm_store_sd(&zout[(size_t)4*OLs + k], z62);
        _mm_store_sd(&zout[(size_t)5*OLs + k], z74);
        _mm_store_sd(&zout[(size_t)6*OLs + k], z75);
        _mm_store_sd(&zout[(size_t)7*OLs + k], z63);
        _mm_store_sd(&zout[(size_t)8*OLs + k], z51);
        _mm_store_sd(&zout[(size_t)9*OLs + k], z39);
        _mm_store_sd(&zout[(size_t)10*OLs + k], z27);
        }
    }
}
