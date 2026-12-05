/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix7_z_r1c_bwd_avx512 - the last backward stage, of radix 7, of a real flat chain: back to 7
 * real points down each column.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` adjacent columns k: the input is output 0 of the forward stage, real, at
 *   zin[k], and its outputs p = 1..3, complex, at zin[2*p*Ls + 2*k]. The backward real DFT gives
 *   the 7 real values zout[l*OLs + k], l = 0..6. Not normalized: forward and then backward gives
 *   7 times the input.
 *   Out of place only: the outputs of a block land on columns that the loop has not read yet. No
 *   twiddle table: tw_re, tw_im, Gs and OGs are not used.
 *   Any count. The main loop takes 8 columns for each iteration, then four at 256 bits; then two
 *   in 128-bit vectors, and then a single last column.
 *
 * Figures, one iteration of the main loop: 8 real columns
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             27: 6 add/sub, 3 mul, 18 fused multiply-add, 0 sign flips
 *   shuffles               12
 *   loads / stores         7 / 7
 *   values alive at once   12 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 7 --cil-r1c --cil-bwd --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m512d _ZW0_c = { 1.5636629649360596, 1.5636629649360596, 1.5636629649360596, 1.5636629649360596, 1.5636629649360596, 1.5636629649360596, 1.5636629649360596, 1.5636629649360596 };
static const __m512d _ZW0_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m512d _ZW1_c = { 1.9498558243636472, 1.9498558243636472, 1.9498558243636472, 1.9498558243636472, 1.9498558243636472, 1.9498558243636472, 1.9498558243636472, 1.9498558243636472 };
static const __m512d _ZW1_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m512d _ZW2_c = { 0.86776747823511646, 0.86776747823511646, 0.86776747823511646, 0.86776747823511646, 0.86776747823511646, 0.86776747823511646, 0.86776747823511646, 0.86776747823511646 };
static const __m512d _ZW2_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m256d _ZW3_c = { 1.5636629649360596, 1.5636629649360596, 1.5636629649360596, 1.5636629649360596 };
static const __m256d _ZW3_s = { -0, 0, -0, 0 };
static const __m256d _ZW4_c = { 1.9498558243636472, 1.9498558243636472, 1.9498558243636472, 1.9498558243636472 };
static const __m256d _ZW4_s = { -0, 0, -0, 0 };
static const __m256d _ZW5_c = { 0.86776747823511646, 0.86776747823511646, 0.86776747823511646, 0.86776747823511646 };
static const __m256d _ZW5_s = { -0, 0, -0, 0 };
static const __m128d _ZW6_c = { 1.5636629649360596, 1.5636629649360596 };
static const __m128d _ZW6_s = { -0, 0 };
static const __m128d _ZW7_c = { 1.9498558243636472, 1.9498558243636472 };
static const __m128d _ZW7_s = { -0, 0 };
static const __m128d _ZW8_c = { 0.86776747823511646, 0.86776747823511646 };
static const __m128d _ZW8_s = { -0, 0 };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix7_z_r1c_bwd_avx512(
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
        const __m512d z3 = _mm512_shuffle_f64x2(z1, z2, 0x88);
        const __m512d z4 = _mm512_shuffle_f64x2(z1, z2, 0xDD);
        const __m512d z5 = _mm512_unpackhi_pd(z3, z4);
        const __m512d z6 = _mm512_unpacklo_pd(z3, z4);
        const __m512d z22 = _mm512_fmadd_pd(_mm512_set1_pd(1.2469796037174672), z6, z0);
        const __m512d z23 = _mm512_mul_pd(_ZW0_c, z5);
        const __m512d z30 = _mm512_fmadd_pd(_mm512_set1_pd(-0.44504186791262867), z6, z0);
        const __m512d z31 = _mm512_mul_pd(_ZW1_c, z5);
        const __m512d z38 = _mm512_fmadd_pd(_mm512_set1_pd(-1.8019377358048381), z6, z0);
        const __m512d z39 = _mm512_mul_pd(_ZW2_c, z5);
        const __m512d z19 = _mm512_fmadd_pd(_mm512_set1_pd(2), z6, z0);
        const __m512d z9 = _mm512_shuffle_f64x2(z7, z8, 0x88);
        const __m512d z10 = _mm512_shuffle_f64x2(z7, z8, 0xDD);
        const __m512d z11 = _mm512_unpackhi_pd(z9, z10);
        const __m512d z12 = _mm512_unpacklo_pd(z9, z10);
        const __m512d z24 = _mm512_fmadd_pd(_mm512_set1_pd(-0.44504186791262867), z12, z22);
        const __m512d z25 = _mm512_fmadd_pd(_mm512_set1_pd(1.9498558243636472), z11, z23);
        const __m512d z32 = _mm512_fmadd_pd(_mm512_set1_pd(-1.8019377358048383), z12, z30);
        const __m512d z33 = _mm512_fmadd_pd(_mm512_set1_pd(-0.86776747823511602), z11, z31);
        const __m512d z40 = _mm512_fmadd_pd(_mm512_set1_pd(1.2469796037174667), z12, z38);
        const __m512d z41 = _mm512_fmadd_pd(_mm512_set1_pd(-1.5636629649360598), z11, z39);
        const __m512d z20 = _mm512_fmadd_pd(_mm512_set1_pd(2), z12, z19);
        const __m512d z15 = _mm512_shuffle_f64x2(z13, z14, 0x88);
        const __m512d z16 = _mm512_shuffle_f64x2(z13, z14, 0xDD);
        const __m512d z17 = _mm512_unpackhi_pd(z15, z16);
        const __m512d z18 = _mm512_unpacklo_pd(z15, z16);
        const __m512d z21 = _mm512_fmadd_pd(_mm512_set1_pd(2), z18, z20);
        const __m512d z26 = _mm512_fmadd_pd(_mm512_set1_pd(-1.8019377358048381), z18, z24);
        const __m512d z27 = _mm512_fmadd_pd(_mm512_set1_pd(0.86776747823511646), z17, z25);
        const __m512d z28 = _mm512_sub_pd(z26, z27);
        const __m512d z29 = _mm512_add_pd(z26, z27);
        const __m512d z34 = _mm512_fmadd_pd(_mm512_set1_pd(1.2469796037174667), z18, z32);
        const __m512d z35 = _mm512_fmadd_pd(_mm512_set1_pd(-1.5636629649360598), z17, z33);
        const __m512d z36 = _mm512_sub_pd(z34, z35);
        const __m512d z37 = _mm512_add_pd(z34, z35);
        const __m512d z42 = _mm512_fmadd_pd(_mm512_set1_pd(-0.44504186791262867), z18, z40);
        const __m512d z43 = _mm512_fmadd_pd(_mm512_set1_pd(1.9498558243636472), z17, z41);
        const __m512d z44 = _mm512_sub_pd(z42, z43);
        const __m512d z45 = _mm512_add_pd(z42, z43);
        _mm512_storeu_pd(&zout[(size_t)0*OLs + k], z21);
        _mm512_storeu_pd(&zout[(size_t)1*OLs + k], z28);
        _mm512_storeu_pd(&zout[(size_t)2*OLs + k], z36);
        _mm512_storeu_pd(&zout[(size_t)3*OLs + k], z44);
        _mm512_storeu_pd(&zout[(size_t)4*OLs + k], z45);
        _mm512_storeu_pd(&zout[(size_t)5*OLs + k], z37);
        _mm512_storeu_pd(&zout[(size_t)6*OLs + k], z29);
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
        const __m256d z3 = _mm256_permute2f128_pd(z1, z2, 0x20);
        const __m256d z4 = _mm256_permute2f128_pd(z1, z2, 0x31);
        const __m256d z5 = _mm256_unpackhi_pd(z3, z4);
        const __m256d z6 = _mm256_unpacklo_pd(z3, z4);
        const __m256d z22 = _mm256_fmadd_pd(_mm256_set1_pd(1.2469796037174672), z6, z0);
        const __m256d z23 = _mm256_mul_pd(_ZW3_c, z5);
        const __m256d z30 = _mm256_fmadd_pd(_mm256_set1_pd(-0.44504186791262867), z6, z0);
        const __m256d z31 = _mm256_mul_pd(_ZW4_c, z5);
        const __m256d z38 = _mm256_fmadd_pd(_mm256_set1_pd(-1.8019377358048381), z6, z0);
        const __m256d z39 = _mm256_mul_pd(_ZW5_c, z5);
        const __m256d z19 = _mm256_fmadd_pd(_mm256_set1_pd(2), z6, z0);
        const __m256d z9 = _mm256_permute2f128_pd(z7, z8, 0x20);
        const __m256d z10 = _mm256_permute2f128_pd(z7, z8, 0x31);
        const __m256d z11 = _mm256_unpackhi_pd(z9, z10);
        const __m256d z12 = _mm256_unpacklo_pd(z9, z10);
        const __m256d z24 = _mm256_fmadd_pd(_mm256_set1_pd(-0.44504186791262867), z12, z22);
        const __m256d z25 = _mm256_fmadd_pd(_mm256_set1_pd(1.9498558243636472), z11, z23);
        const __m256d z32 = _mm256_fmadd_pd(_mm256_set1_pd(-1.8019377358048383), z12, z30);
        const __m256d z33 = _mm256_fmadd_pd(_mm256_set1_pd(-0.86776747823511602), z11, z31);
        const __m256d z40 = _mm256_fmadd_pd(_mm256_set1_pd(1.2469796037174667), z12, z38);
        const __m256d z41 = _mm256_fmadd_pd(_mm256_set1_pd(-1.5636629649360598), z11, z39);
        const __m256d z20 = _mm256_fmadd_pd(_mm256_set1_pd(2), z12, z19);
        const __m256d z15 = _mm256_permute2f128_pd(z13, z14, 0x20);
        const __m256d z16 = _mm256_permute2f128_pd(z13, z14, 0x31);
        const __m256d z17 = _mm256_unpackhi_pd(z15, z16);
        const __m256d z18 = _mm256_unpacklo_pd(z15, z16);
        const __m256d z21 = _mm256_fmadd_pd(_mm256_set1_pd(2), z18, z20);
        const __m256d z26 = _mm256_fmadd_pd(_mm256_set1_pd(-1.8019377358048381), z18, z24);
        const __m256d z27 = _mm256_fmadd_pd(_mm256_set1_pd(0.86776747823511646), z17, z25);
        const __m256d z28 = _mm256_sub_pd(z26, z27);
        const __m256d z29 = _mm256_add_pd(z26, z27);
        const __m256d z34 = _mm256_fmadd_pd(_mm256_set1_pd(1.2469796037174667), z18, z32);
        const __m256d z35 = _mm256_fmadd_pd(_mm256_set1_pd(-1.5636629649360598), z17, z33);
        const __m256d z36 = _mm256_sub_pd(z34, z35);
        const __m256d z37 = _mm256_add_pd(z34, z35);
        const __m256d z42 = _mm256_fmadd_pd(_mm256_set1_pd(-0.44504186791262867), z18, z40);
        const __m256d z43 = _mm256_fmadd_pd(_mm256_set1_pd(1.9498558243636472), z17, z41);
        const __m256d z44 = _mm256_sub_pd(z42, z43);
        const __m256d z45 = _mm256_add_pd(z42, z43);
        _mm256_storeu_pd(&zout[(size_t)0*OLs + k], z21);
        _mm256_storeu_pd(&zout[(size_t)1*OLs + k], z28);
        _mm256_storeu_pd(&zout[(size_t)2*OLs + k], z36);
        _mm256_storeu_pd(&zout[(size_t)3*OLs + k], z44);
        _mm256_storeu_pd(&zout[(size_t)4*OLs + k], z45);
        _mm256_storeu_pd(&zout[(size_t)5*OLs + k], z37);
        _mm256_storeu_pd(&zout[(size_t)6*OLs + k], z29);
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
        const __m128d z3 = _mm_unpackhi_pd(z1, z2);
        const __m128d z4 = _mm_unpacklo_pd(z1, z2);
        const __m128d z16 = _mm_fmadd_pd(_mm_set1_pd(1.2469796037174672), z4, z0);
        const __m128d z17 = _mm_mul_pd(_ZW6_c, z3);
        const __m128d z24 = _mm_fmadd_pd(_mm_set1_pd(-0.44504186791262867), z4, z0);
        const __m128d z25 = _mm_mul_pd(_ZW7_c, z3);
        const __m128d z32 = _mm_fmadd_pd(_mm_set1_pd(-1.8019377358048381), z4, z0);
        const __m128d z33 = _mm_mul_pd(_ZW8_c, z3);
        const __m128d z13 = _mm_fmadd_pd(_mm_set1_pd(2), z4, z0);
        const __m128d z7 = _mm_unpackhi_pd(z5, z6);
        const __m128d z8 = _mm_unpacklo_pd(z5, z6);
        const __m128d z18 = _mm_fmadd_pd(_mm_set1_pd(-0.44504186791262867), z8, z16);
        const __m128d z19 = _mm_fmadd_pd(_mm_set1_pd(1.9498558243636472), z7, z17);
        const __m128d z26 = _mm_fmadd_pd(_mm_set1_pd(-1.8019377358048383), z8, z24);
        const __m128d z27 = _mm_fmadd_pd(_mm_set1_pd(-0.86776747823511602), z7, z25);
        const __m128d z34 = _mm_fmadd_pd(_mm_set1_pd(1.2469796037174667), z8, z32);
        const __m128d z35 = _mm_fmadd_pd(_mm_set1_pd(-1.5636629649360598), z7, z33);
        const __m128d z14 = _mm_fmadd_pd(_mm_set1_pd(2), z8, z13);
        const __m128d z11 = _mm_unpackhi_pd(z9, z10);
        const __m128d z12 = _mm_unpacklo_pd(z9, z10);
        const __m128d z15 = _mm_fmadd_pd(_mm_set1_pd(2), z12, z14);
        const __m128d z20 = _mm_fmadd_pd(_mm_set1_pd(-1.8019377358048381), z12, z18);
        const __m128d z21 = _mm_fmadd_pd(_mm_set1_pd(0.86776747823511646), z11, z19);
        const __m128d z22 = _mm_sub_pd(z20, z21);
        const __m128d z23 = _mm_add_pd(z20, z21);
        const __m128d z28 = _mm_fmadd_pd(_mm_set1_pd(1.2469796037174667), z12, z26);
        const __m128d z29 = _mm_fmadd_pd(_mm_set1_pd(-1.5636629649360598), z11, z27);
        const __m128d z30 = _mm_sub_pd(z28, z29);
        const __m128d z31 = _mm_add_pd(z28, z29);
        const __m128d z36 = _mm_fmadd_pd(_mm_set1_pd(-0.44504186791262867), z12, z34);
        const __m128d z37 = _mm_fmadd_pd(_mm_set1_pd(1.9498558243636472), z11, z35);
        const __m128d z38 = _mm_sub_pd(z36, z37);
        const __m128d z39 = _mm_add_pd(z36, z37);
        _mm_storeu_pd(&zout[(size_t)0*OLs + k], z15);
        _mm_storeu_pd(&zout[(size_t)1*OLs + k], z22);
        _mm_storeu_pd(&zout[(size_t)2*OLs + k], z30);
        _mm_storeu_pd(&zout[(size_t)3*OLs + k], z38);
        _mm_storeu_pd(&zout[(size_t)4*OLs + k], z39);
        _mm_storeu_pd(&zout[(size_t)5*OLs + k], z31);
        _mm_storeu_pd(&zout[(size_t)6*OLs + k], z23);
        }
        k += 2;
    }
    if (k < count) {  /* the last lone column */
        { /* the last lone column */
        const __m128d z0 = _mm_load_sd(&zin[(size_t)0*Ls + k]);
        const __m128d z1 = _mm_loadu_pd(&zin[(size_t)2*Ls + 2*k + 0]);
        const __m128d z3 = _mm_loadu_pd(&zin[(size_t)4*Ls + 2*k + 0]);
        const __m128d z5 = _mm_loadu_pd(&zin[(size_t)6*Ls + 2*k + 0]);
        const __m128d z2 = _mm_unpackhi_pd(z1, z1);
        const __m128d z10 = _mm_fmadd_pd(_mm_set1_pd(1.2469796037174672), z1, z0);
        const __m128d z11 = _mm_mul_pd(_ZW6_c, z2);
        const __m128d z18 = _mm_fmadd_pd(_mm_set1_pd(-0.44504186791262867), z1, z0);
        const __m128d z19 = _mm_mul_pd(_ZW7_c, z2);
        const __m128d z26 = _mm_fmadd_pd(_mm_set1_pd(-1.8019377358048381), z1, z0);
        const __m128d z27 = _mm_mul_pd(_ZW8_c, z2);
        const __m128d z7 = _mm_fmadd_pd(_mm_set1_pd(2), z1, z0);
        const __m128d z4 = _mm_unpackhi_pd(z3, z3);
        const __m128d z12 = _mm_fmadd_pd(_mm_set1_pd(-0.44504186791262867), z3, z10);
        const __m128d z20 = _mm_fmadd_pd(_mm_set1_pd(-1.8019377358048383), z3, z18);
        const __m128d z28 = _mm_fmadd_pd(_mm_set1_pd(1.2469796037174667), z3, z26);
        const __m128d z13 = _mm_fmadd_pd(_mm_set1_pd(1.9498558243636472), z4, z11);
        const __m128d z21 = _mm_fmadd_pd(_mm_set1_pd(-0.86776747823511602), z4, z19);
        const __m128d z29 = _mm_fmadd_pd(_mm_set1_pd(-1.5636629649360598), z4, z27);
        const __m128d z8 = _mm_fmadd_pd(_mm_set1_pd(2), z3, z7);
        const __m128d z9 = _mm_fmadd_pd(_mm_set1_pd(2), z5, z8);
        const __m128d z6 = _mm_unpackhi_pd(z5, z5);
        const __m128d z14 = _mm_fmadd_pd(_mm_set1_pd(-1.8019377358048381), z5, z12);
        const __m128d z22 = _mm_fmadd_pd(_mm_set1_pd(1.2469796037174667), z5, z20);
        const __m128d z30 = _mm_fmadd_pd(_mm_set1_pd(-0.44504186791262867), z5, z28);
        const __m128d z15 = _mm_fmadd_pd(_mm_set1_pd(0.86776747823511646), z6, z13);
        const __m128d z16 = _mm_sub_pd(z14, z15);
        const __m128d z17 = _mm_add_pd(z14, z15);
        const __m128d z23 = _mm_fmadd_pd(_mm_set1_pd(-1.5636629649360598), z6, z21);
        const __m128d z24 = _mm_sub_pd(z22, z23);
        const __m128d z25 = _mm_add_pd(z22, z23);
        const __m128d z31 = _mm_fmadd_pd(_mm_set1_pd(1.9498558243636472), z6, z29);
        const __m128d z32 = _mm_sub_pd(z30, z31);
        const __m128d z33 = _mm_add_pd(z30, z31);
        _mm_store_sd(&zout[(size_t)0*OLs + k], z9);
        _mm_store_sd(&zout[(size_t)1*OLs + k], z16);
        _mm_store_sd(&zout[(size_t)2*OLs + k], z24);
        _mm_store_sd(&zout[(size_t)3*OLs + k], z32);
        _mm_store_sd(&zout[(size_t)4*OLs + k], z33);
        _mm_store_sd(&zout[(size_t)5*OLs + k], z25);
        _mm_store_sd(&zout[(size_t)6*OLs + k], z17);
        }
    }
}
