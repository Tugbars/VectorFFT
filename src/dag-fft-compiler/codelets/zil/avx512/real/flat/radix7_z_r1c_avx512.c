/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix7_z_r1c_fwd_avx512 - the first stage, of radix 7, of a real flat chain: the forward DFT of
 * 7 real points down each column.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` adjacent columns k: the forward DFT of the 7 real values zin[l*Ls + k], l
 *   = 0..6, in real arithmetic. The output of a real input repeats itself, so only the outputs
 *   0..3 exist. Output 0 is real, and goes to zout[k]. Output p, for p = 1..3, is complex, and
 *   goes to zout[2*p*OLs + 2*k]: block p of the plane of the complex flat chain, whose stages
 *   then run on these blocks as they stand. The second half of block 0 is not used.
 *   Out of place only: the outputs of a block land on columns that the loop has not read yet. No
 *   twiddle table: tw_re, tw_im, Gs and OGs are not used.
 *   Any count. The main loop takes 8 columns for each iteration, then four at 256 bits; then two
 *   in 128-bit vectors, and then a single last column.
 *
 * Figures, one iteration of the main loop: 8 real columns
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             27: 9 add/sub, 3 mul, 15 fused multiply-add, 0 sign flips
 *   shuffles               18
 *   loads / stores         7 / 7
 *   values alive at once   12 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 7 --cil-r1c --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m512d _ZW0_c = { -0.7818314824680298, -0.7818314824680298, -0.7818314824680298, -0.7818314824680298, -0.7818314824680298, -0.7818314824680298, -0.7818314824680298, -0.7818314824680298 };
static const __m512d _ZW0_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m512d _ZW1_c = { -0.97492791218182362, -0.97492791218182362, -0.97492791218182362, -0.97492791218182362, -0.97492791218182362, -0.97492791218182362, -0.97492791218182362, -0.97492791218182362 };
static const __m512d _ZW1_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m512d _ZW2_c = { -0.43388373911755823, -0.43388373911755823, -0.43388373911755823, -0.43388373911755823, -0.43388373911755823, -0.43388373911755823, -0.43388373911755823, -0.43388373911755823 };
static const __m512d _ZW2_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m256d _ZW3_c = { -0.7818314824680298, -0.7818314824680298, -0.7818314824680298, -0.7818314824680298 };
static const __m256d _ZW3_s = { -0, 0, -0, 0 };
static const __m256d _ZW4_c = { -0.97492791218182362, -0.97492791218182362, -0.97492791218182362, -0.97492791218182362 };
static const __m256d _ZW4_s = { -0, 0, -0, 0 };
static const __m256d _ZW5_c = { -0.43388373911755823, -0.43388373911755823, -0.43388373911755823, -0.43388373911755823 };
static const __m256d _ZW5_s = { -0, 0, -0, 0 };
static const __m128d _ZW6_c = { -0.7818314824680298, -0.7818314824680298 };
static const __m128d _ZW6_s = { -0, 0 };
static const __m128d _ZW7_c = { -0.97492791218182362, -0.97492791218182362 };
static const __m128d _ZW7_s = { -0, 0 };
static const __m128d _ZW8_c = { -0.43388373911755823, -0.43388373911755823 };
static const __m128d _ZW8_s = { -0, 0 };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix7_z_r1c_fwd_avx512(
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
        const __m512d z9 = _mm512_add_pd(z3, z4);
        const __m512d z12 = _mm512_sub_pd(z3, z4);
        const __m512d z8 = _mm512_add_pd(z2, z5);
        const __m512d z11 = _mm512_sub_pd(z2, z5);
        const __m512d z7 = _mm512_add_pd(z1, z6);
        const __m512d z10 = _mm512_sub_pd(z1, z6);
        const __m512d z16 = _mm512_fmadd_pd(_mm512_set1_pd(0.62348980185873359), z7, z0);
        const __m512d z17 = _mm512_mul_pd(_ZW0_c, z10);
        const __m512d z22 = _mm512_fmadd_pd(_mm512_set1_pd(-0.22252093395631434), z7, z0);
        const __m512d z23 = _mm512_mul_pd(_ZW1_c, z10);
        const __m512d z28 = _mm512_fmadd_pd(_mm512_set1_pd(-0.90096886790241903), z7, z0);
        const __m512d z29 = _mm512_mul_pd(_ZW2_c, z10);
        const __m512d z18 = _mm512_fmadd_pd(_mm512_set1_pd(-0.22252093395631434), z8, z16);
        const __m512d z19 = _mm512_fmadd_pd(_mm512_set1_pd(-0.97492791218182362), z11, z17);
        const __m512d z24 = _mm512_fmadd_pd(_mm512_set1_pd(-0.90096886790241915), z8, z22);
        const __m512d z25 = _mm512_fmadd_pd(_mm512_set1_pd(0.43388373911755801), z11, z23);
        const __m512d z30 = _mm512_fmadd_pd(_mm512_set1_pd(0.62348980185873337), z8, z28);
        const __m512d z31 = _mm512_fmadd_pd(_mm512_set1_pd(0.78183148246802991), z11, z29);
        const __m512d z20 = _mm512_fmadd_pd(_mm512_set1_pd(-0.90096886790241903), z9, z18);
        const __m512d z21 = _mm512_fmadd_pd(_mm512_set1_pd(-0.43388373911755823), z12, z19);
        const __m512d z26 = _mm512_fmadd_pd(_mm512_set1_pd(0.62348980185873337), z9, z24);
        const __m512d z27 = _mm512_fmadd_pd(_mm512_set1_pd(0.78183148246802991), z12, z25);
        const __m512d z32 = _mm512_fmadd_pd(_mm512_set1_pd(-0.22252093395631434), z9, z30);
        const __m512d z33 = _mm512_fmadd_pd(_mm512_set1_pd(-0.97492791218182362), z12, z31);
        const __m512d z13 = _mm512_add_pd(z0, z7);
        const __m512d z34 = _mm512_unpacklo_pd(z20, z21);
        const __m512d z35 = _mm512_unpackhi_pd(z20, z21);
        const __m512d z40 = _mm512_unpacklo_pd(z26, z27);
        const __m512d z41 = _mm512_unpackhi_pd(z26, z27);
        const __m512d z46 = _mm512_unpacklo_pd(z32, z33);
        const __m512d z47 = _mm512_unpackhi_pd(z32, z33);
        const __m512d z14 = _mm512_add_pd(z13, z8);
        const __m512d z15 = _mm512_add_pd(z14, z9);
        const __m512d z36 = _mm512_shuffle_f64x2(z34, z35, 0x88);
        const __m512d z37 = _mm512_shuffle_f64x2(z34, z35, 0xDD);
        const __m512d z38 = _mm512_shuffle_f64x2(z36, z37, 0x88);
        const __m512d z39 = _mm512_shuffle_f64x2(z36, z37, 0xDD);
        const __m512d z42 = _mm512_shuffle_f64x2(z40, z41, 0x88);
        const __m512d z43 = _mm512_shuffle_f64x2(z40, z41, 0xDD);
        const __m512d z44 = _mm512_shuffle_f64x2(z42, z43, 0x88);
        const __m512d z45 = _mm512_shuffle_f64x2(z42, z43, 0xDD);
        const __m512d z48 = _mm512_shuffle_f64x2(z46, z47, 0x88);
        const __m512d z49 = _mm512_shuffle_f64x2(z46, z47, 0xDD);
        const __m512d z50 = _mm512_shuffle_f64x2(z48, z49, 0x88);
        const __m512d z51 = _mm512_shuffle_f64x2(z48, z49, 0xDD);
        _mm512_storeu_pd(&zout[(size_t)0*OLs + k], z15);
        _mm512_storeu_pd(&zout[(size_t)2*OLs + 2*k + 0], z38);
        _mm512_storeu_pd(&zout[(size_t)2*OLs + 2*k + 8], z39);
        _mm512_storeu_pd(&zout[(size_t)4*OLs + 2*k + 0], z44);
        _mm512_storeu_pd(&zout[(size_t)4*OLs + 2*k + 8], z45);
        _mm512_storeu_pd(&zout[(size_t)6*OLs + 2*k + 0], z50);
        _mm512_storeu_pd(&zout[(size_t)6*OLs + 2*k + 8], z51);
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
        const __m256d z9 = _mm256_add_pd(z3, z4);
        const __m256d z12 = _mm256_sub_pd(z3, z4);
        const __m256d z8 = _mm256_add_pd(z2, z5);
        const __m256d z11 = _mm256_sub_pd(z2, z5);
        const __m256d z7 = _mm256_add_pd(z1, z6);
        const __m256d z10 = _mm256_sub_pd(z1, z6);
        const __m256d z16 = _mm256_fmadd_pd(_mm256_set1_pd(0.62348980185873359), z7, z0);
        const __m256d z17 = _mm256_mul_pd(_ZW3_c, z10);
        const __m256d z22 = _mm256_fmadd_pd(_mm256_set1_pd(-0.22252093395631434), z7, z0);
        const __m256d z23 = _mm256_mul_pd(_ZW4_c, z10);
        const __m256d z28 = _mm256_fmadd_pd(_mm256_set1_pd(-0.90096886790241903), z7, z0);
        const __m256d z29 = _mm256_mul_pd(_ZW5_c, z10);
        const __m256d z18 = _mm256_fmadd_pd(_mm256_set1_pd(-0.22252093395631434), z8, z16);
        const __m256d z19 = _mm256_fmadd_pd(_mm256_set1_pd(-0.97492791218182362), z11, z17);
        const __m256d z24 = _mm256_fmadd_pd(_mm256_set1_pd(-0.90096886790241915), z8, z22);
        const __m256d z25 = _mm256_fmadd_pd(_mm256_set1_pd(0.43388373911755801), z11, z23);
        const __m256d z30 = _mm256_fmadd_pd(_mm256_set1_pd(0.62348980185873337), z8, z28);
        const __m256d z31 = _mm256_fmadd_pd(_mm256_set1_pd(0.78183148246802991), z11, z29);
        const __m256d z13 = _mm256_add_pd(z0, z7);
        const __m256d z20 = _mm256_fmadd_pd(_mm256_set1_pd(-0.90096886790241903), z9, z18);
        const __m256d z21 = _mm256_fmadd_pd(_mm256_set1_pd(-0.43388373911755823), z12, z19);
        const __m256d z26 = _mm256_fmadd_pd(_mm256_set1_pd(0.62348980185873337), z9, z24);
        const __m256d z27 = _mm256_fmadd_pd(_mm256_set1_pd(0.78183148246802991), z12, z25);
        const __m256d z32 = _mm256_fmadd_pd(_mm256_set1_pd(-0.22252093395631434), z9, z30);
        const __m256d z33 = _mm256_fmadd_pd(_mm256_set1_pd(-0.97492791218182362), z12, z31);
        const __m256d z14 = _mm256_add_pd(z13, z8);
        const __m256d z15 = _mm256_add_pd(z14, z9);
        const __m256d z34 = _mm256_unpacklo_pd(z20, z21);
        const __m256d z35 = _mm256_unpackhi_pd(z20, z21);
        const __m256d z36 = _mm256_permute2f128_pd(z34, z35, 0x20);
        const __m256d z37 = _mm256_permute2f128_pd(z34, z35, 0x31);
        const __m256d z38 = _mm256_unpacklo_pd(z26, z27);
        const __m256d z39 = _mm256_unpackhi_pd(z26, z27);
        const __m256d z40 = _mm256_permute2f128_pd(z38, z39, 0x20);
        const __m256d z41 = _mm256_permute2f128_pd(z38, z39, 0x31);
        const __m256d z42 = _mm256_unpacklo_pd(z32, z33);
        const __m256d z43 = _mm256_unpackhi_pd(z32, z33);
        const __m256d z44 = _mm256_permute2f128_pd(z42, z43, 0x20);
        const __m256d z45 = _mm256_permute2f128_pd(z42, z43, 0x31);
        _mm256_storeu_pd(&zout[(size_t)0*OLs + k], z15);
        _mm256_storeu_pd(&zout[(size_t)2*OLs + 2*k + 0], z36);
        _mm256_storeu_pd(&zout[(size_t)2*OLs + 2*k + 4], z37);
        _mm256_storeu_pd(&zout[(size_t)4*OLs + 2*k + 0], z40);
        _mm256_storeu_pd(&zout[(size_t)4*OLs + 2*k + 4], z41);
        _mm256_storeu_pd(&zout[(size_t)6*OLs + 2*k + 0], z44);
        _mm256_storeu_pd(&zout[(size_t)6*OLs + 2*k + 4], z45);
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
        const __m128d z9 = _mm_add_pd(z3, z4);
        const __m128d z12 = _mm_sub_pd(z3, z4);
        const __m128d z8 = _mm_add_pd(z2, z5);
        const __m128d z11 = _mm_sub_pd(z2, z5);
        const __m128d z7 = _mm_add_pd(z1, z6);
        const __m128d z10 = _mm_sub_pd(z1, z6);
        const __m128d z16 = _mm_fmadd_pd(_mm_set1_pd(0.62348980185873359), z7, z0);
        const __m128d z17 = _mm_mul_pd(_ZW6_c, z10);
        const __m128d z22 = _mm_fmadd_pd(_mm_set1_pd(-0.22252093395631434), z7, z0);
        const __m128d z23 = _mm_mul_pd(_ZW7_c, z10);
        const __m128d z28 = _mm_fmadd_pd(_mm_set1_pd(-0.90096886790241903), z7, z0);
        const __m128d z29 = _mm_mul_pd(_ZW8_c, z10);
        const __m128d z13 = _mm_add_pd(z0, z7);
        const __m128d z18 = _mm_fmadd_pd(_mm_set1_pd(-0.22252093395631434), z8, z16);
        const __m128d z19 = _mm_fmadd_pd(_mm_set1_pd(-0.97492791218182362), z11, z17);
        const __m128d z24 = _mm_fmadd_pd(_mm_set1_pd(-0.90096886790241915), z8, z22);
        const __m128d z25 = _mm_fmadd_pd(_mm_set1_pd(0.43388373911755801), z11, z23);
        const __m128d z30 = _mm_fmadd_pd(_mm_set1_pd(0.62348980185873337), z8, z28);
        const __m128d z31 = _mm_fmadd_pd(_mm_set1_pd(0.78183148246802991), z11, z29);
        const __m128d z14 = _mm_add_pd(z13, z8);
        const __m128d z15 = _mm_add_pd(z14, z9);
        const __m128d z20 = _mm_fmadd_pd(_mm_set1_pd(-0.90096886790241903), z9, z18);
        const __m128d z21 = _mm_fmadd_pd(_mm_set1_pd(-0.43388373911755823), z12, z19);
        const __m128d z34 = _mm_unpacklo_pd(z20, z21);
        const __m128d z35 = _mm_unpackhi_pd(z20, z21);
        const __m128d z26 = _mm_fmadd_pd(_mm_set1_pd(0.62348980185873337), z9, z24);
        const __m128d z27 = _mm_fmadd_pd(_mm_set1_pd(0.78183148246802991), z12, z25);
        const __m128d z36 = _mm_unpacklo_pd(z26, z27);
        const __m128d z37 = _mm_unpackhi_pd(z26, z27);
        const __m128d z32 = _mm_fmadd_pd(_mm_set1_pd(-0.22252093395631434), z9, z30);
        const __m128d z33 = _mm_fmadd_pd(_mm_set1_pd(-0.97492791218182362), z12, z31);
        const __m128d z38 = _mm_unpacklo_pd(z32, z33);
        const __m128d z39 = _mm_unpackhi_pd(z32, z33);
        _mm_storeu_pd(&zout[(size_t)0*OLs + k], z15);
        _mm_storeu_pd(&zout[(size_t)2*OLs + 2*k + 0], z34);
        _mm_storeu_pd(&zout[(size_t)2*OLs + 2*k + 2], z35);
        _mm_storeu_pd(&zout[(size_t)4*OLs + 2*k + 0], z36);
        _mm_storeu_pd(&zout[(size_t)4*OLs + 2*k + 2], z37);
        _mm_storeu_pd(&zout[(size_t)6*OLs + 2*k + 0], z38);
        _mm_storeu_pd(&zout[(size_t)6*OLs + 2*k + 2], z39);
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
        const __m128d z9 = _mm_add_pd(z3, z4);
        const __m128d z12 = _mm_sub_pd(z3, z4);
        const __m128d z8 = _mm_add_pd(z2, z5);
        const __m128d z11 = _mm_sub_pd(z2, z5);
        const __m128d z7 = _mm_add_pd(z1, z6);
        const __m128d z10 = _mm_sub_pd(z1, z6);
        const __m128d z16 = _mm_fmadd_pd(_mm_set1_pd(0.62348980185873359), z7, z0);
        const __m128d z17 = _mm_mul_pd(_ZW6_c, z10);
        const __m128d z22 = _mm_fmadd_pd(_mm_set1_pd(-0.22252093395631434), z7, z0);
        const __m128d z23 = _mm_mul_pd(_ZW7_c, z10);
        const __m128d z28 = _mm_fmadd_pd(_mm_set1_pd(-0.90096886790241903), z7, z0);
        const __m128d z29 = _mm_mul_pd(_ZW8_c, z10);
        const __m128d z13 = _mm_add_pd(z0, z7);
        const __m128d z18 = _mm_fmadd_pd(_mm_set1_pd(-0.22252093395631434), z8, z16);
        const __m128d z19 = _mm_fmadd_pd(_mm_set1_pd(-0.97492791218182362), z11, z17);
        const __m128d z24 = _mm_fmadd_pd(_mm_set1_pd(-0.90096886790241915), z8, z22);
        const __m128d z25 = _mm_fmadd_pd(_mm_set1_pd(0.43388373911755801), z11, z23);
        const __m128d z30 = _mm_fmadd_pd(_mm_set1_pd(0.62348980185873337), z8, z28);
        const __m128d z31 = _mm_fmadd_pd(_mm_set1_pd(0.78183148246802991), z11, z29);
        const __m128d z14 = _mm_add_pd(z13, z8);
        const __m128d z15 = _mm_add_pd(z14, z9);
        const __m128d z20 = _mm_fmadd_pd(_mm_set1_pd(-0.90096886790241903), z9, z18);
        const __m128d z21 = _mm_fmadd_pd(_mm_set1_pd(-0.43388373911755823), z12, z19);
        const __m128d z34 = _mm_unpacklo_pd(z20, z21);
        const __m128d z26 = _mm_fmadd_pd(_mm_set1_pd(0.62348980185873337), z9, z24);
        const __m128d z27 = _mm_fmadd_pd(_mm_set1_pd(0.78183148246802991), z12, z25);
        const __m128d z35 = _mm_unpacklo_pd(z26, z27);
        const __m128d z32 = _mm_fmadd_pd(_mm_set1_pd(-0.22252093395631434), z9, z30);
        const __m128d z33 = _mm_fmadd_pd(_mm_set1_pd(-0.97492791218182362), z12, z31);
        const __m128d z36 = _mm_unpacklo_pd(z32, z33);
        _mm_store_sd(&zout[(size_t)0*OLs + k], z15);
        _mm_storeu_pd(&zout[(size_t)2*OLs + 2*k + 0], z34);
        _mm_storeu_pd(&zout[(size_t)4*OLs + 2*k + 0], z35);
        _mm_storeu_pd(&zout[(size_t)6*OLs + 2*k + 0], z36);
        }
    }
}
