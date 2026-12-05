/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix11_z_r1c_fwd_avx512 - the first stage, of radix 11, of a real flat chain: the forward DFT
 * of 11 real points down each column.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` adjacent columns k: the forward DFT of the 11 real values zin[l*Ls + k],
 *   l = 0..10, in real arithmetic. The output of a real input repeats itself, so only the outputs
 *   0..5 exist. Output 0 is real, and goes to zout[k]. Output p, for p = 1..5, is complex, and
 *   goes to zout[2*p*OLs + 2*k]: block p of the plane of the complex flat chain, whose stages
 *   then run on these blocks as they stand. The second half of block 0 is not used.
 *   Out of place only: the outputs of a block land on columns that the loop has not read yet. No
 *   twiddle table: tw_re, tw_im, Gs and OGs are not used.
 *   Any count. The main loop takes 8 columns for each iteration, then four at 256 bits; then two
 *   in 128-bit vectors, and then a single last column.
 *
 * Figures, one iteration of the main loop: 8 real columns
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             65: 15 add/sub, 5 mul, 45 fused multiply-add, 0 sign flips
 *   shuffles               30
 *   loads / stores         11 / 11
 *   values alive at once   20 at most, in the order written
 *   stack, GCC 16.2 -O3    17 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 11 --cil-r1c --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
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
void radix11_z_r1c_fwd_avx512(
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
        const __m512d z10 = _mm512_loadu_pd(&zin[(size_t)10*Ls + k]);
        const __m512d z15 = _mm512_add_pd(z5, z6);
        const __m512d z20 = _mm512_sub_pd(z5, z6);
        const __m512d z14 = _mm512_add_pd(z4, z7);
        const __m512d z19 = _mm512_sub_pd(z4, z7);
        const __m512d z13 = _mm512_add_pd(z3, z8);
        const __m512d z18 = _mm512_sub_pd(z3, z8);
        const __m512d z12 = _mm512_add_pd(z2, z9);
        const __m512d z17 = _mm512_sub_pd(z2, z9);
        const __m512d z11 = _mm512_add_pd(z1, z10);
        const __m512d z16 = _mm512_sub_pd(z1, z10);
        const __m512d z26 = _mm512_fmadd_pd(_mm512_set1_pd(0.84125353283118121), z11, z0);
        const __m512d z27 = _mm512_mul_pd(_ZW0_c, z16);
        const __m512d z36 = _mm512_fmadd_pd(_mm512_set1_pd(0.41541501300188644), z11, z0);
        const __m512d z37 = _mm512_mul_pd(_ZW1_c, z16);
        const __m512d z46 = _mm512_fmadd_pd(_mm512_set1_pd(-0.142314838273285), z11, z0);
        const __m512d z47 = _mm512_mul_pd(_ZW2_c, z16);
        const __m512d z56 = _mm512_fmadd_pd(_mm512_set1_pd(-0.65486073394528499), z11, z0);
        const __m512d z57 = _mm512_mul_pd(_ZW3_c, z16);
        const __m512d z66 = _mm512_fmadd_pd(_mm512_set1_pd(-0.95949297361449737), z11, z0);
        const __m512d z67 = _mm512_mul_pd(_ZW4_c, z16);
        const __m512d z28 = _mm512_fmadd_pd(_mm512_set1_pd(0.41541501300188644), z12, z26);
        const __m512d z29 = _mm512_fmadd_pd(_mm512_set1_pd(-0.90963199535451833), z17, z27);
        const __m512d z38 = _mm512_fmadd_pd(_mm512_set1_pd(-0.65486073394528499), z12, z36);
        const __m512d z39 = _mm512_fmadd_pd(_mm512_set1_pd(-0.75574957435425827), z17, z37);
        const __m512d z48 = _mm512_fmadd_pd(_mm512_set1_pd(-0.95949297361449748), z12, z46);
        const __m512d z49 = _mm512_fmadd_pd(_mm512_set1_pd(0.28173255684142939), z17, z47);
        const __m512d z58 = _mm512_fmadd_pd(_mm512_set1_pd(-0.14231483827328523), z12, z56);
        const __m512d z59 = _mm512_fmadd_pd(_mm512_set1_pd(0.98982144188093268), z17, z57);
        const __m512d z68 = _mm512_fmadd_pd(_mm512_set1_pd(0.84125353283118121), z12, z66);
        const __m512d z69 = _mm512_fmadd_pd(_mm512_set1_pd(0.54064081745559744), z17, z67);
        const __m512d z30 = _mm512_fmadd_pd(_mm512_set1_pd(-0.142314838273285), z13, z28);
        const __m512d z31 = _mm512_fmadd_pd(_mm512_set1_pd(-0.9898214418809328), z18, z29);
        const __m512d z40 = _mm512_fmadd_pd(_mm512_set1_pd(-0.95949297361449748), z13, z38);
        const __m512d z41 = _mm512_fmadd_pd(_mm512_set1_pd(0.28173255684142939), z18, z39);
        const __m512d z50 = _mm512_fmadd_pd(_mm512_set1_pd(0.41541501300188605), z13, z48);
        const __m512d z51 = _mm512_fmadd_pd(_mm512_set1_pd(0.90963199535451855), z18, z49);
        const __m512d z60 = _mm512_fmadd_pd(_mm512_set1_pd(0.84125353283118121), z13, z58);
        const __m512d z61 = _mm512_fmadd_pd(_mm512_set1_pd(-0.54064081745559756), z18, z59);
        const __m512d z70 = _mm512_fmadd_pd(_mm512_set1_pd(-0.65486073394528499), z13, z68);
        const __m512d z71 = _mm512_fmadd_pd(_mm512_set1_pd(-0.75574957435425827), z18, z69);
        const __m512d z21 = _mm512_add_pd(z0, z11);
        const __m512d z32 = _mm512_fmadd_pd(_mm512_set1_pd(-0.65486073394528499), z14, z30);
        const __m512d z33 = _mm512_fmadd_pd(_mm512_set1_pd(-0.75574957435425827), z19, z31);
        const __m512d z42 = _mm512_fmadd_pd(_mm512_set1_pd(-0.14231483827328523), z14, z40);
        const __m512d z43 = _mm512_fmadd_pd(_mm512_set1_pd(0.98982144188093268), z19, z41);
        const __m512d z52 = _mm512_fmadd_pd(_mm512_set1_pd(0.84125353283118121), z14, z50);
        const __m512d z53 = _mm512_fmadd_pd(_mm512_set1_pd(-0.54064081745559756), z19, z51);
        const __m512d z62 = _mm512_fmadd_pd(_mm512_set1_pd(-0.95949297361449737), z14, z60);
        const __m512d z63 = _mm512_fmadd_pd(_mm512_set1_pd(-0.28173255684142967), z19, z61);
        const __m512d z72 = _mm512_fmadd_pd(_mm512_set1_pd(0.41541501300188605), z14, z70);
        const __m512d z73 = _mm512_fmadd_pd(_mm512_set1_pd(0.90963199535451855), z19, z71);
        const __m512d z22 = _mm512_add_pd(z21, z12);
        const __m512d z34 = _mm512_fmadd_pd(_mm512_set1_pd(-0.95949297361449737), z15, z32);
        const __m512d z35 = _mm512_fmadd_pd(_mm512_set1_pd(-0.28173255684142967), z20, z33);
        const __m512d z44 = _mm512_fmadd_pd(_mm512_set1_pd(0.84125353283118121), z15, z42);
        const __m512d z45 = _mm512_fmadd_pd(_mm512_set1_pd(0.54064081745559744), z20, z43);
        const __m512d z54 = _mm512_fmadd_pd(_mm512_set1_pd(-0.65486073394528499), z15, z52);
        const __m512d z55 = _mm512_fmadd_pd(_mm512_set1_pd(-0.75574957435425827), z20, z53);
        const __m512d z64 = _mm512_fmadd_pd(_mm512_set1_pd(0.41541501300188605), z15, z62);
        const __m512d z65 = _mm512_fmadd_pd(_mm512_set1_pd(0.90963199535451855), z20, z63);
        const __m512d z74 = _mm512_fmadd_pd(_mm512_set1_pd(-0.142314838273285), z15, z72);
        const __m512d z75 = _mm512_fmadd_pd(_mm512_set1_pd(-0.9898214418809328), z20, z73);
        const __m512d z23 = _mm512_add_pd(z22, z13);
        const __m512d z76 = _mm512_unpacklo_pd(z34, z35);
        const __m512d z77 = _mm512_unpackhi_pd(z34, z35);
        const __m512d z82 = _mm512_unpacklo_pd(z44, z45);
        const __m512d z83 = _mm512_unpackhi_pd(z44, z45);
        const __m512d z88 = _mm512_unpacklo_pd(z54, z55);
        const __m512d z89 = _mm512_unpackhi_pd(z54, z55);
        const __m512d z94 = _mm512_unpacklo_pd(z64, z65);
        const __m512d z95 = _mm512_unpackhi_pd(z64, z65);
        const __m512d z100 = _mm512_unpacklo_pd(z74, z75);
        const __m512d z101 = _mm512_unpackhi_pd(z74, z75);
        const __m512d z24 = _mm512_add_pd(z23, z14);
        const __m512d z25 = _mm512_add_pd(z24, z15);
        const __m512d z78 = _mm512_shuffle_f64x2(z76, z77, 0x88);
        const __m512d z79 = _mm512_shuffle_f64x2(z76, z77, 0xDD);
        const __m512d z80 = _mm512_shuffle_f64x2(z78, z79, 0x88);
        const __m512d z81 = _mm512_shuffle_f64x2(z78, z79, 0xDD);
        const __m512d z84 = _mm512_shuffle_f64x2(z82, z83, 0x88);
        const __m512d z85 = _mm512_shuffle_f64x2(z82, z83, 0xDD);
        const __m512d z86 = _mm512_shuffle_f64x2(z84, z85, 0x88);
        const __m512d z87 = _mm512_shuffle_f64x2(z84, z85, 0xDD);
        const __m512d z90 = _mm512_shuffle_f64x2(z88, z89, 0x88);
        const __m512d z91 = _mm512_shuffle_f64x2(z88, z89, 0xDD);
        const __m512d z92 = _mm512_shuffle_f64x2(z90, z91, 0x88);
        const __m512d z93 = _mm512_shuffle_f64x2(z90, z91, 0xDD);
        const __m512d z96 = _mm512_shuffle_f64x2(z94, z95, 0x88);
        const __m512d z97 = _mm512_shuffle_f64x2(z94, z95, 0xDD);
        const __m512d z98 = _mm512_shuffle_f64x2(z96, z97, 0x88);
        const __m512d z99 = _mm512_shuffle_f64x2(z96, z97, 0xDD);
        const __m512d z102 = _mm512_shuffle_f64x2(z100, z101, 0x88);
        const __m512d z103 = _mm512_shuffle_f64x2(z100, z101, 0xDD);
        const __m512d z104 = _mm512_shuffle_f64x2(z102, z103, 0x88);
        const __m512d z105 = _mm512_shuffle_f64x2(z102, z103, 0xDD);
        _mm512_storeu_pd(&zout[(size_t)0*OLs + k], z25);
        _mm512_storeu_pd(&zout[(size_t)2*OLs + 2*k + 0], z80);
        _mm512_storeu_pd(&zout[(size_t)2*OLs + 2*k + 8], z81);
        _mm512_storeu_pd(&zout[(size_t)4*OLs + 2*k + 0], z86);
        _mm512_storeu_pd(&zout[(size_t)4*OLs + 2*k + 8], z87);
        _mm512_storeu_pd(&zout[(size_t)6*OLs + 2*k + 0], z92);
        _mm512_storeu_pd(&zout[(size_t)6*OLs + 2*k + 8], z93);
        _mm512_storeu_pd(&zout[(size_t)8*OLs + 2*k + 0], z98);
        _mm512_storeu_pd(&zout[(size_t)8*OLs + 2*k + 8], z99);
        _mm512_storeu_pd(&zout[(size_t)10*OLs + 2*k + 0], z104);
        _mm512_storeu_pd(&zout[(size_t)10*OLs + 2*k + 8], z105);
        }
    }
    if (k + 4 <= count) {  /* four columns at 256 bits */
        { /* four columns at 256 bits */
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
        const __m256d z15 = _mm256_add_pd(z5, z6);
        const __m256d z20 = _mm256_sub_pd(z5, z6);
        const __m256d z14 = _mm256_add_pd(z4, z7);
        const __m256d z19 = _mm256_sub_pd(z4, z7);
        const __m256d z13 = _mm256_add_pd(z3, z8);
        const __m256d z18 = _mm256_sub_pd(z3, z8);
        const __m256d z12 = _mm256_add_pd(z2, z9);
        const __m256d z17 = _mm256_sub_pd(z2, z9);
        const __m256d z11 = _mm256_add_pd(z1, z10);
        const __m256d z16 = _mm256_sub_pd(z1, z10);
        const __m256d z26 = _mm256_fmadd_pd(_mm256_set1_pd(0.84125353283118121), z11, z0);
        const __m256d z27 = _mm256_mul_pd(_ZW5_c, z16);
        const __m256d z36 = _mm256_fmadd_pd(_mm256_set1_pd(0.41541501300188644), z11, z0);
        const __m256d z37 = _mm256_mul_pd(_ZW6_c, z16);
        const __m256d z46 = _mm256_fmadd_pd(_mm256_set1_pd(-0.142314838273285), z11, z0);
        const __m256d z47 = _mm256_mul_pd(_ZW7_c, z16);
        const __m256d z56 = _mm256_fmadd_pd(_mm256_set1_pd(-0.65486073394528499), z11, z0);
        const __m256d z57 = _mm256_mul_pd(_ZW8_c, z16);
        const __m256d z66 = _mm256_fmadd_pd(_mm256_set1_pd(-0.95949297361449737), z11, z0);
        const __m256d z67 = _mm256_mul_pd(_ZW9_c, z16);
        const __m256d z28 = _mm256_fmadd_pd(_mm256_set1_pd(0.41541501300188644), z12, z26);
        const __m256d z29 = _mm256_fmadd_pd(_mm256_set1_pd(-0.90963199535451833), z17, z27);
        const __m256d z38 = _mm256_fmadd_pd(_mm256_set1_pd(-0.65486073394528499), z12, z36);
        const __m256d z39 = _mm256_fmadd_pd(_mm256_set1_pd(-0.75574957435425827), z17, z37);
        const __m256d z48 = _mm256_fmadd_pd(_mm256_set1_pd(-0.95949297361449748), z12, z46);
        const __m256d z49 = _mm256_fmadd_pd(_mm256_set1_pd(0.28173255684142939), z17, z47);
        const __m256d z58 = _mm256_fmadd_pd(_mm256_set1_pd(-0.14231483827328523), z12, z56);
        const __m256d z59 = _mm256_fmadd_pd(_mm256_set1_pd(0.98982144188093268), z17, z57);
        const __m256d z68 = _mm256_fmadd_pd(_mm256_set1_pd(0.84125353283118121), z12, z66);
        const __m256d z69 = _mm256_fmadd_pd(_mm256_set1_pd(0.54064081745559744), z17, z67);
        const __m256d z21 = _mm256_add_pd(z0, z11);
        const __m256d z30 = _mm256_fmadd_pd(_mm256_set1_pd(-0.142314838273285), z13, z28);
        const __m256d z31 = _mm256_fmadd_pd(_mm256_set1_pd(-0.9898214418809328), z18, z29);
        const __m256d z40 = _mm256_fmadd_pd(_mm256_set1_pd(-0.95949297361449748), z13, z38);
        const __m256d z41 = _mm256_fmadd_pd(_mm256_set1_pd(0.28173255684142939), z18, z39);
        const __m256d z50 = _mm256_fmadd_pd(_mm256_set1_pd(0.41541501300188605), z13, z48);
        const __m256d z51 = _mm256_fmadd_pd(_mm256_set1_pd(0.90963199535451855), z18, z49);
        const __m256d z60 = _mm256_fmadd_pd(_mm256_set1_pd(0.84125353283118121), z13, z58);
        const __m256d z61 = _mm256_fmadd_pd(_mm256_set1_pd(-0.54064081745559756), z18, z59);
        const __m256d z70 = _mm256_fmadd_pd(_mm256_set1_pd(-0.65486073394528499), z13, z68);
        const __m256d z71 = _mm256_fmadd_pd(_mm256_set1_pd(-0.75574957435425827), z18, z69);
        const __m256d z22 = _mm256_add_pd(z21, z12);
        const __m256d z32 = _mm256_fmadd_pd(_mm256_set1_pd(-0.65486073394528499), z14, z30);
        const __m256d z33 = _mm256_fmadd_pd(_mm256_set1_pd(-0.75574957435425827), z19, z31);
        const __m256d z42 = _mm256_fmadd_pd(_mm256_set1_pd(-0.14231483827328523), z14, z40);
        const __m256d z43 = _mm256_fmadd_pd(_mm256_set1_pd(0.98982144188093268), z19, z41);
        const __m256d z52 = _mm256_fmadd_pd(_mm256_set1_pd(0.84125353283118121), z14, z50);
        const __m256d z53 = _mm256_fmadd_pd(_mm256_set1_pd(-0.54064081745559756), z19, z51);
        const __m256d z62 = _mm256_fmadd_pd(_mm256_set1_pd(-0.95949297361449737), z14, z60);
        const __m256d z63 = _mm256_fmadd_pd(_mm256_set1_pd(-0.28173255684142967), z19, z61);
        const __m256d z72 = _mm256_fmadd_pd(_mm256_set1_pd(0.41541501300188605), z14, z70);
        const __m256d z73 = _mm256_fmadd_pd(_mm256_set1_pd(0.90963199535451855), z19, z71);
        const __m256d z23 = _mm256_add_pd(z22, z13);
        const __m256d z34 = _mm256_fmadd_pd(_mm256_set1_pd(-0.95949297361449737), z15, z32);
        const __m256d z35 = _mm256_fmadd_pd(_mm256_set1_pd(-0.28173255684142967), z20, z33);
        const __m256d z44 = _mm256_fmadd_pd(_mm256_set1_pd(0.84125353283118121), z15, z42);
        const __m256d z45 = _mm256_fmadd_pd(_mm256_set1_pd(0.54064081745559744), z20, z43);
        const __m256d z54 = _mm256_fmadd_pd(_mm256_set1_pd(-0.65486073394528499), z15, z52);
        const __m256d z55 = _mm256_fmadd_pd(_mm256_set1_pd(-0.75574957435425827), z20, z53);
        const __m256d z64 = _mm256_fmadd_pd(_mm256_set1_pd(0.41541501300188605), z15, z62);
        const __m256d z65 = _mm256_fmadd_pd(_mm256_set1_pd(0.90963199535451855), z20, z63);
        const __m256d z74 = _mm256_fmadd_pd(_mm256_set1_pd(-0.142314838273285), z15, z72);
        const __m256d z75 = _mm256_fmadd_pd(_mm256_set1_pd(-0.9898214418809328), z20, z73);
        const __m256d z24 = _mm256_add_pd(z23, z14);
        const __m256d z25 = _mm256_add_pd(z24, z15);
        const __m256d z76 = _mm256_unpacklo_pd(z34, z35);
        const __m256d z77 = _mm256_unpackhi_pd(z34, z35);
        const __m256d z78 = _mm256_permute2f128_pd(z76, z77, 0x20);
        const __m256d z79 = _mm256_permute2f128_pd(z76, z77, 0x31);
        const __m256d z80 = _mm256_unpacklo_pd(z44, z45);
        const __m256d z81 = _mm256_unpackhi_pd(z44, z45);
        const __m256d z82 = _mm256_permute2f128_pd(z80, z81, 0x20);
        const __m256d z83 = _mm256_permute2f128_pd(z80, z81, 0x31);
        const __m256d z84 = _mm256_unpacklo_pd(z54, z55);
        const __m256d z85 = _mm256_unpackhi_pd(z54, z55);
        const __m256d z86 = _mm256_permute2f128_pd(z84, z85, 0x20);
        const __m256d z87 = _mm256_permute2f128_pd(z84, z85, 0x31);
        const __m256d z88 = _mm256_unpacklo_pd(z64, z65);
        const __m256d z89 = _mm256_unpackhi_pd(z64, z65);
        const __m256d z90 = _mm256_permute2f128_pd(z88, z89, 0x20);
        const __m256d z91 = _mm256_permute2f128_pd(z88, z89, 0x31);
        const __m256d z92 = _mm256_unpacklo_pd(z74, z75);
        const __m256d z93 = _mm256_unpackhi_pd(z74, z75);
        const __m256d z94 = _mm256_permute2f128_pd(z92, z93, 0x20);
        const __m256d z95 = _mm256_permute2f128_pd(z92, z93, 0x31);
        _mm256_storeu_pd(&zout[(size_t)0*OLs + k], z25);
        _mm256_storeu_pd(&zout[(size_t)2*OLs + 2*k + 0], z78);
        _mm256_storeu_pd(&zout[(size_t)2*OLs + 2*k + 4], z79);
        _mm256_storeu_pd(&zout[(size_t)4*OLs + 2*k + 0], z82);
        _mm256_storeu_pd(&zout[(size_t)4*OLs + 2*k + 4], z83);
        _mm256_storeu_pd(&zout[(size_t)6*OLs + 2*k + 0], z86);
        _mm256_storeu_pd(&zout[(size_t)6*OLs + 2*k + 4], z87);
        _mm256_storeu_pd(&zout[(size_t)8*OLs + 2*k + 0], z90);
        _mm256_storeu_pd(&zout[(size_t)8*OLs + 2*k + 4], z91);
        _mm256_storeu_pd(&zout[(size_t)10*OLs + 2*k + 0], z94);
        _mm256_storeu_pd(&zout[(size_t)10*OLs + 2*k + 4], z95);
        }
        k += 4;
    }
    if (k + 2 <= count) {  /* two columns at VEX-128 */
        { /* two columns at VEX-128 */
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
        const __m128d z15 = _mm_add_pd(z5, z6);
        const __m128d z20 = _mm_sub_pd(z5, z6);
        const __m128d z14 = _mm_add_pd(z4, z7);
        const __m128d z19 = _mm_sub_pd(z4, z7);
        const __m128d z13 = _mm_add_pd(z3, z8);
        const __m128d z18 = _mm_sub_pd(z3, z8);
        const __m128d z12 = _mm_add_pd(z2, z9);
        const __m128d z17 = _mm_sub_pd(z2, z9);
        const __m128d z11 = _mm_add_pd(z1, z10);
        const __m128d z16 = _mm_sub_pd(z1, z10);
        const __m128d z26 = _mm_fmadd_pd(_mm_set1_pd(0.84125353283118121), z11, z0);
        const __m128d z27 = _mm_mul_pd(_ZW10_c, z16);
        const __m128d z36 = _mm_fmadd_pd(_mm_set1_pd(0.41541501300188644), z11, z0);
        const __m128d z37 = _mm_mul_pd(_ZW11_c, z16);
        const __m128d z46 = _mm_fmadd_pd(_mm_set1_pd(-0.142314838273285), z11, z0);
        const __m128d z47 = _mm_mul_pd(_ZW12_c, z16);
        const __m128d z56 = _mm_fmadd_pd(_mm_set1_pd(-0.65486073394528499), z11, z0);
        const __m128d z57 = _mm_mul_pd(_ZW13_c, z16);
        const __m128d z66 = _mm_fmadd_pd(_mm_set1_pd(-0.95949297361449737), z11, z0);
        const __m128d z67 = _mm_mul_pd(_ZW14_c, z16);
        const __m128d z21 = _mm_add_pd(z0, z11);
        const __m128d z28 = _mm_fmadd_pd(_mm_set1_pd(0.41541501300188644), z12, z26);
        const __m128d z29 = _mm_fmadd_pd(_mm_set1_pd(-0.90963199535451833), z17, z27);
        const __m128d z38 = _mm_fmadd_pd(_mm_set1_pd(-0.65486073394528499), z12, z36);
        const __m128d z39 = _mm_fmadd_pd(_mm_set1_pd(-0.75574957435425827), z17, z37);
        const __m128d z48 = _mm_fmadd_pd(_mm_set1_pd(-0.95949297361449748), z12, z46);
        const __m128d z49 = _mm_fmadd_pd(_mm_set1_pd(0.28173255684142939), z17, z47);
        const __m128d z58 = _mm_fmadd_pd(_mm_set1_pd(-0.14231483827328523), z12, z56);
        const __m128d z59 = _mm_fmadd_pd(_mm_set1_pd(0.98982144188093268), z17, z57);
        const __m128d z68 = _mm_fmadd_pd(_mm_set1_pd(0.84125353283118121), z12, z66);
        const __m128d z69 = _mm_fmadd_pd(_mm_set1_pd(0.54064081745559744), z17, z67);
        const __m128d z22 = _mm_add_pd(z21, z12);
        const __m128d z30 = _mm_fmadd_pd(_mm_set1_pd(-0.142314838273285), z13, z28);
        const __m128d z31 = _mm_fmadd_pd(_mm_set1_pd(-0.9898214418809328), z18, z29);
        const __m128d z40 = _mm_fmadd_pd(_mm_set1_pd(-0.95949297361449748), z13, z38);
        const __m128d z41 = _mm_fmadd_pd(_mm_set1_pd(0.28173255684142939), z18, z39);
        const __m128d z50 = _mm_fmadd_pd(_mm_set1_pd(0.41541501300188605), z13, z48);
        const __m128d z51 = _mm_fmadd_pd(_mm_set1_pd(0.90963199535451855), z18, z49);
        const __m128d z60 = _mm_fmadd_pd(_mm_set1_pd(0.84125353283118121), z13, z58);
        const __m128d z61 = _mm_fmadd_pd(_mm_set1_pd(-0.54064081745559756), z18, z59);
        const __m128d z70 = _mm_fmadd_pd(_mm_set1_pd(-0.65486073394528499), z13, z68);
        const __m128d z71 = _mm_fmadd_pd(_mm_set1_pd(-0.75574957435425827), z18, z69);
        const __m128d z23 = _mm_add_pd(z22, z13);
        const __m128d z32 = _mm_fmadd_pd(_mm_set1_pd(-0.65486073394528499), z14, z30);
        const __m128d z33 = _mm_fmadd_pd(_mm_set1_pd(-0.75574957435425827), z19, z31);
        const __m128d z42 = _mm_fmadd_pd(_mm_set1_pd(-0.14231483827328523), z14, z40);
        const __m128d z43 = _mm_fmadd_pd(_mm_set1_pd(0.98982144188093268), z19, z41);
        const __m128d z52 = _mm_fmadd_pd(_mm_set1_pd(0.84125353283118121), z14, z50);
        const __m128d z53 = _mm_fmadd_pd(_mm_set1_pd(-0.54064081745559756), z19, z51);
        const __m128d z62 = _mm_fmadd_pd(_mm_set1_pd(-0.95949297361449737), z14, z60);
        const __m128d z63 = _mm_fmadd_pd(_mm_set1_pd(-0.28173255684142967), z19, z61);
        const __m128d z72 = _mm_fmadd_pd(_mm_set1_pd(0.41541501300188605), z14, z70);
        const __m128d z73 = _mm_fmadd_pd(_mm_set1_pd(0.90963199535451855), z19, z71);
        const __m128d z24 = _mm_add_pd(z23, z14);
        const __m128d z25 = _mm_add_pd(z24, z15);
        const __m128d z34 = _mm_fmadd_pd(_mm_set1_pd(-0.95949297361449737), z15, z32);
        const __m128d z35 = _mm_fmadd_pd(_mm_set1_pd(-0.28173255684142967), z20, z33);
        const __m128d z76 = _mm_unpacklo_pd(z34, z35);
        const __m128d z77 = _mm_unpackhi_pd(z34, z35);
        const __m128d z44 = _mm_fmadd_pd(_mm_set1_pd(0.84125353283118121), z15, z42);
        const __m128d z45 = _mm_fmadd_pd(_mm_set1_pd(0.54064081745559744), z20, z43);
        const __m128d z78 = _mm_unpacklo_pd(z44, z45);
        const __m128d z79 = _mm_unpackhi_pd(z44, z45);
        const __m128d z54 = _mm_fmadd_pd(_mm_set1_pd(-0.65486073394528499), z15, z52);
        const __m128d z55 = _mm_fmadd_pd(_mm_set1_pd(-0.75574957435425827), z20, z53);
        const __m128d z80 = _mm_unpacklo_pd(z54, z55);
        const __m128d z81 = _mm_unpackhi_pd(z54, z55);
        const __m128d z64 = _mm_fmadd_pd(_mm_set1_pd(0.41541501300188605), z15, z62);
        const __m128d z65 = _mm_fmadd_pd(_mm_set1_pd(0.90963199535451855), z20, z63);
        const __m128d z82 = _mm_unpacklo_pd(z64, z65);
        const __m128d z83 = _mm_unpackhi_pd(z64, z65);
        const __m128d z74 = _mm_fmadd_pd(_mm_set1_pd(-0.142314838273285), z15, z72);
        const __m128d z75 = _mm_fmadd_pd(_mm_set1_pd(-0.9898214418809328), z20, z73);
        const __m128d z84 = _mm_unpacklo_pd(z74, z75);
        const __m128d z85 = _mm_unpackhi_pd(z74, z75);
        _mm_storeu_pd(&zout[(size_t)0*OLs + k], z25);
        _mm_storeu_pd(&zout[(size_t)2*OLs + 2*k + 0], z76);
        _mm_storeu_pd(&zout[(size_t)2*OLs + 2*k + 2], z77);
        _mm_storeu_pd(&zout[(size_t)4*OLs + 2*k + 0], z78);
        _mm_storeu_pd(&zout[(size_t)4*OLs + 2*k + 2], z79);
        _mm_storeu_pd(&zout[(size_t)6*OLs + 2*k + 0], z80);
        _mm_storeu_pd(&zout[(size_t)6*OLs + 2*k + 2], z81);
        _mm_storeu_pd(&zout[(size_t)8*OLs + 2*k + 0], z82);
        _mm_storeu_pd(&zout[(size_t)8*OLs + 2*k + 2], z83);
        _mm_storeu_pd(&zout[(size_t)10*OLs + 2*k + 0], z84);
        _mm_storeu_pd(&zout[(size_t)10*OLs + 2*k + 2], z85);
        }
        k += 2;
    }
    if (k < count) {  /* the last lone column */
        { /* the last lone column */
        const __m128d z0 = _mm_load_sd(&zin[(size_t)0*Ls + k]);
        const __m128d z1 = _mm_load_sd(&zin[(size_t)1*Ls + k]);
        const __m128d z2 = _mm_load_sd(&zin[(size_t)2*Ls + k]);
        const __m128d z3 = _mm_load_sd(&zin[(size_t)3*Ls + k]);
        const __m128d z4 = _mm_load_sd(&zin[(size_t)4*Ls + k]);
        const __m128d z5 = _mm_load_sd(&zin[(size_t)5*Ls + k]);
        const __m128d z6 = _mm_load_sd(&zin[(size_t)6*Ls + k]);
        const __m128d z7 = _mm_load_sd(&zin[(size_t)7*Ls + k]);
        const __m128d z8 = _mm_load_sd(&zin[(size_t)8*Ls + k]);
        const __m128d z9 = _mm_load_sd(&zin[(size_t)9*Ls + k]);
        const __m128d z10 = _mm_load_sd(&zin[(size_t)10*Ls + k]);
        const __m128d z15 = _mm_add_pd(z5, z6);
        const __m128d z20 = _mm_sub_pd(z5, z6);
        const __m128d z14 = _mm_add_pd(z4, z7);
        const __m128d z19 = _mm_sub_pd(z4, z7);
        const __m128d z13 = _mm_add_pd(z3, z8);
        const __m128d z18 = _mm_sub_pd(z3, z8);
        const __m128d z12 = _mm_add_pd(z2, z9);
        const __m128d z17 = _mm_sub_pd(z2, z9);
        const __m128d z11 = _mm_add_pd(z1, z10);
        const __m128d z16 = _mm_sub_pd(z1, z10);
        const __m128d z26 = _mm_fmadd_pd(_mm_set1_pd(0.84125353283118121), z11, z0);
        const __m128d z27 = _mm_mul_pd(_ZW10_c, z16);
        const __m128d z36 = _mm_fmadd_pd(_mm_set1_pd(0.41541501300188644), z11, z0);
        const __m128d z37 = _mm_mul_pd(_ZW11_c, z16);
        const __m128d z46 = _mm_fmadd_pd(_mm_set1_pd(-0.142314838273285), z11, z0);
        const __m128d z47 = _mm_mul_pd(_ZW12_c, z16);
        const __m128d z56 = _mm_fmadd_pd(_mm_set1_pd(-0.65486073394528499), z11, z0);
        const __m128d z57 = _mm_mul_pd(_ZW13_c, z16);
        const __m128d z66 = _mm_fmadd_pd(_mm_set1_pd(-0.95949297361449737), z11, z0);
        const __m128d z67 = _mm_mul_pd(_ZW14_c, z16);
        const __m128d z21 = _mm_add_pd(z0, z11);
        const __m128d z28 = _mm_fmadd_pd(_mm_set1_pd(0.41541501300188644), z12, z26);
        const __m128d z29 = _mm_fmadd_pd(_mm_set1_pd(-0.90963199535451833), z17, z27);
        const __m128d z38 = _mm_fmadd_pd(_mm_set1_pd(-0.65486073394528499), z12, z36);
        const __m128d z39 = _mm_fmadd_pd(_mm_set1_pd(-0.75574957435425827), z17, z37);
        const __m128d z48 = _mm_fmadd_pd(_mm_set1_pd(-0.95949297361449748), z12, z46);
        const __m128d z49 = _mm_fmadd_pd(_mm_set1_pd(0.28173255684142939), z17, z47);
        const __m128d z58 = _mm_fmadd_pd(_mm_set1_pd(-0.14231483827328523), z12, z56);
        const __m128d z59 = _mm_fmadd_pd(_mm_set1_pd(0.98982144188093268), z17, z57);
        const __m128d z68 = _mm_fmadd_pd(_mm_set1_pd(0.84125353283118121), z12, z66);
        const __m128d z69 = _mm_fmadd_pd(_mm_set1_pd(0.54064081745559744), z17, z67);
        const __m128d z22 = _mm_add_pd(z21, z12);
        const __m128d z30 = _mm_fmadd_pd(_mm_set1_pd(-0.142314838273285), z13, z28);
        const __m128d z31 = _mm_fmadd_pd(_mm_set1_pd(-0.9898214418809328), z18, z29);
        const __m128d z40 = _mm_fmadd_pd(_mm_set1_pd(-0.95949297361449748), z13, z38);
        const __m128d z41 = _mm_fmadd_pd(_mm_set1_pd(0.28173255684142939), z18, z39);
        const __m128d z50 = _mm_fmadd_pd(_mm_set1_pd(0.41541501300188605), z13, z48);
        const __m128d z51 = _mm_fmadd_pd(_mm_set1_pd(0.90963199535451855), z18, z49);
        const __m128d z60 = _mm_fmadd_pd(_mm_set1_pd(0.84125353283118121), z13, z58);
        const __m128d z61 = _mm_fmadd_pd(_mm_set1_pd(-0.54064081745559756), z18, z59);
        const __m128d z70 = _mm_fmadd_pd(_mm_set1_pd(-0.65486073394528499), z13, z68);
        const __m128d z71 = _mm_fmadd_pd(_mm_set1_pd(-0.75574957435425827), z18, z69);
        const __m128d z23 = _mm_add_pd(z22, z13);
        const __m128d z32 = _mm_fmadd_pd(_mm_set1_pd(-0.65486073394528499), z14, z30);
        const __m128d z33 = _mm_fmadd_pd(_mm_set1_pd(-0.75574957435425827), z19, z31);
        const __m128d z42 = _mm_fmadd_pd(_mm_set1_pd(-0.14231483827328523), z14, z40);
        const __m128d z43 = _mm_fmadd_pd(_mm_set1_pd(0.98982144188093268), z19, z41);
        const __m128d z52 = _mm_fmadd_pd(_mm_set1_pd(0.84125353283118121), z14, z50);
        const __m128d z53 = _mm_fmadd_pd(_mm_set1_pd(-0.54064081745559756), z19, z51);
        const __m128d z62 = _mm_fmadd_pd(_mm_set1_pd(-0.95949297361449737), z14, z60);
        const __m128d z63 = _mm_fmadd_pd(_mm_set1_pd(-0.28173255684142967), z19, z61);
        const __m128d z72 = _mm_fmadd_pd(_mm_set1_pd(0.41541501300188605), z14, z70);
        const __m128d z73 = _mm_fmadd_pd(_mm_set1_pd(0.90963199535451855), z19, z71);
        const __m128d z24 = _mm_add_pd(z23, z14);
        const __m128d z25 = _mm_add_pd(z24, z15);
        const __m128d z34 = _mm_fmadd_pd(_mm_set1_pd(-0.95949297361449737), z15, z32);
        const __m128d z35 = _mm_fmadd_pd(_mm_set1_pd(-0.28173255684142967), z20, z33);
        const __m128d z76 = _mm_unpacklo_pd(z34, z35);
        const __m128d z44 = _mm_fmadd_pd(_mm_set1_pd(0.84125353283118121), z15, z42);
        const __m128d z45 = _mm_fmadd_pd(_mm_set1_pd(0.54064081745559744), z20, z43);
        const __m128d z77 = _mm_unpacklo_pd(z44, z45);
        const __m128d z54 = _mm_fmadd_pd(_mm_set1_pd(-0.65486073394528499), z15, z52);
        const __m128d z55 = _mm_fmadd_pd(_mm_set1_pd(-0.75574957435425827), z20, z53);
        const __m128d z78 = _mm_unpacklo_pd(z54, z55);
        const __m128d z64 = _mm_fmadd_pd(_mm_set1_pd(0.41541501300188605), z15, z62);
        const __m128d z65 = _mm_fmadd_pd(_mm_set1_pd(0.90963199535451855), z20, z63);
        const __m128d z79 = _mm_unpacklo_pd(z64, z65);
        const __m128d z74 = _mm_fmadd_pd(_mm_set1_pd(-0.142314838273285), z15, z72);
        const __m128d z75 = _mm_fmadd_pd(_mm_set1_pd(-0.9898214418809328), z20, z73);
        const __m128d z80 = _mm_unpacklo_pd(z74, z75);
        _mm_store_sd(&zout[(size_t)0*OLs + k], z25);
        _mm_storeu_pd(&zout[(size_t)2*OLs + 2*k + 0], z76);
        _mm_storeu_pd(&zout[(size_t)4*OLs + 2*k + 0], z77);
        _mm_storeu_pd(&zout[(size_t)6*OLs + 2*k + 0], z78);
        _mm_storeu_pd(&zout[(size_t)8*OLs + 2*k + 0], z79);
        _mm_storeu_pd(&zout[(size_t)10*OLs + 2*k + 0], z80);
        }
    }
}
