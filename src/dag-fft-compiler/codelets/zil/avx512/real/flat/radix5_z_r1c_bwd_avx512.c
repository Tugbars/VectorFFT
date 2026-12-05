/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix5_z_r1c_bwd_avx512 - the last backward stage, of radix 5, of a real flat chain: back to 5
 * real points down each column.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` adjacent columns k: the input is output 0 of the forward stage, real, at
 *   zin[k], and its outputs p = 1..2, complex, at zin[2*p*Ls + 2*k]. The backward real DFT gives
 *   the 5 real values zout[l*OLs + k], l = 0..4. Not normalized: forward and then backward gives
 *   5 times the input.
 *   Out of place only: the outputs of a block land on columns that the loop has not read yet. No
 *   twiddle table: tw_re, tw_im, Gs and OGs are not used.
 *   Any count. The main loop takes 8 columns for each iteration, then four at 256 bits; then two
 *   in 128-bit vectors, and then a single last column.
 *
 * Figures, one iteration of the main loop: 8 real columns
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             14: 4 add/sub, 2 mul, 8 fused multiply-add, 0 sign flips
 *   shuffles               8
 *   loads / stores         5 / 5
 *   values alive at once   8 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 5 --cil-r1c --cil-bwd --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m512d _ZW0_c = { 1.9021130325903071, 1.9021130325903071, 1.9021130325903071, 1.9021130325903071, 1.9021130325903071, 1.9021130325903071, 1.9021130325903071, 1.9021130325903071 };
static const __m512d _ZW0_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m512d _ZW1_c = { 1.1755705045849465, 1.1755705045849465, 1.1755705045849465, 1.1755705045849465, 1.1755705045849465, 1.1755705045849465, 1.1755705045849465, 1.1755705045849465 };
static const __m512d _ZW1_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m256d _ZW2_c = { 1.9021130325903071, 1.9021130325903071, 1.9021130325903071, 1.9021130325903071 };
static const __m256d _ZW2_s = { -0, 0, -0, 0 };
static const __m256d _ZW3_c = { 1.1755705045849465, 1.1755705045849465, 1.1755705045849465, 1.1755705045849465 };
static const __m256d _ZW3_s = { -0, 0, -0, 0 };
static const __m128d _ZW4_c = { 1.9021130325903071, 1.9021130325903071 };
static const __m128d _ZW4_s = { -0, 0 };
static const __m128d _ZW5_c = { 1.1755705045849465, 1.1755705045849465 };
static const __m128d _ZW5_s = { -0, 0 };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix5_z_r1c_bwd_avx512(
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
        const __m512d z3 = _mm512_shuffle_f64x2(z1, z2, 0x88);
        const __m512d z4 = _mm512_shuffle_f64x2(z1, z2, 0xDD);
        const __m512d z5 = _mm512_unpackhi_pd(z3, z4);
        const __m512d z6 = _mm512_unpacklo_pd(z3, z4);
        const __m512d z15 = _mm512_fmadd_pd(_mm512_set1_pd(0.6180339887498949), z6, z0);
        const __m512d z16 = _mm512_mul_pd(_ZW0_c, z5);
        const __m512d z21 = _mm512_fmadd_pd(_mm512_set1_pd(-1.6180339887498947), z6, z0);
        const __m512d z22 = _mm512_mul_pd(_ZW1_c, z5);
        const __m512d z13 = _mm512_fmadd_pd(_mm512_set1_pd(2), z6, z0);
        const __m512d z9 = _mm512_shuffle_f64x2(z7, z8, 0x88);
        const __m512d z10 = _mm512_shuffle_f64x2(z7, z8, 0xDD);
        const __m512d z11 = _mm512_unpackhi_pd(z9, z10);
        const __m512d z12 = _mm512_unpacklo_pd(z9, z10);
        const __m512d z14 = _mm512_fmadd_pd(_mm512_set1_pd(2), z12, z13);
        const __m512d z17 = _mm512_fmadd_pd(_mm512_set1_pd(-1.6180339887498947), z12, z15);
        const __m512d z18 = _mm512_fmadd_pd(_mm512_set1_pd(1.1755705045849465), z11, z16);
        const __m512d z19 = _mm512_sub_pd(z17, z18);
        const __m512d z20 = _mm512_add_pd(z17, z18);
        const __m512d z23 = _mm512_fmadd_pd(_mm512_set1_pd(0.61803398874989446), z12, z21);
        const __m512d z24 = _mm512_fmadd_pd(_mm512_set1_pd(-1.9021130325903073), z11, z22);
        const __m512d z25 = _mm512_sub_pd(z23, z24);
        const __m512d z26 = _mm512_add_pd(z23, z24);
        _mm512_storeu_pd(&zout[(size_t)0*OLs + k], z14);
        _mm512_storeu_pd(&zout[(size_t)1*OLs + k], z19);
        _mm512_storeu_pd(&zout[(size_t)2*OLs + k], z25);
        _mm512_storeu_pd(&zout[(size_t)3*OLs + k], z26);
        _mm512_storeu_pd(&zout[(size_t)4*OLs + k], z20);
        }
    }
    if (k + 4 <= count) {  /* four columns at 256 bits */
        { /* four columns at 256 bits */
        const __m256d z0 = _mm256_loadu_pd(&zin[(size_t)0*Ls + k]);
        const __m256d z1 = _mm256_loadu_pd(&zin[(size_t)2*Ls + 2*k + 0]);
        const __m256d z2 = _mm256_loadu_pd(&zin[(size_t)2*Ls + 2*k + 4]);
        const __m256d z7 = _mm256_loadu_pd(&zin[(size_t)4*Ls + 2*k + 0]);
        const __m256d z8 = _mm256_loadu_pd(&zin[(size_t)4*Ls + 2*k + 4]);
        const __m256d z3 = _mm256_permute2f128_pd(z1, z2, 0x20);
        const __m256d z4 = _mm256_permute2f128_pd(z1, z2, 0x31);
        const __m256d z5 = _mm256_unpackhi_pd(z3, z4);
        const __m256d z6 = _mm256_unpacklo_pd(z3, z4);
        const __m256d z15 = _mm256_fmadd_pd(_mm256_set1_pd(0.6180339887498949), z6, z0);
        const __m256d z16 = _mm256_mul_pd(_ZW2_c, z5);
        const __m256d z21 = _mm256_fmadd_pd(_mm256_set1_pd(-1.6180339887498947), z6, z0);
        const __m256d z22 = _mm256_mul_pd(_ZW3_c, z5);
        const __m256d z13 = _mm256_fmadd_pd(_mm256_set1_pd(2), z6, z0);
        const __m256d z9 = _mm256_permute2f128_pd(z7, z8, 0x20);
        const __m256d z10 = _mm256_permute2f128_pd(z7, z8, 0x31);
        const __m256d z11 = _mm256_unpackhi_pd(z9, z10);
        const __m256d z12 = _mm256_unpacklo_pd(z9, z10);
        const __m256d z14 = _mm256_fmadd_pd(_mm256_set1_pd(2), z12, z13);
        const __m256d z17 = _mm256_fmadd_pd(_mm256_set1_pd(-1.6180339887498947), z12, z15);
        const __m256d z18 = _mm256_fmadd_pd(_mm256_set1_pd(1.1755705045849465), z11, z16);
        const __m256d z19 = _mm256_sub_pd(z17, z18);
        const __m256d z20 = _mm256_add_pd(z17, z18);
        const __m256d z23 = _mm256_fmadd_pd(_mm256_set1_pd(0.61803398874989446), z12, z21);
        const __m256d z24 = _mm256_fmadd_pd(_mm256_set1_pd(-1.9021130325903073), z11, z22);
        const __m256d z25 = _mm256_sub_pd(z23, z24);
        const __m256d z26 = _mm256_add_pd(z23, z24);
        _mm256_storeu_pd(&zout[(size_t)0*OLs + k], z14);
        _mm256_storeu_pd(&zout[(size_t)1*OLs + k], z19);
        _mm256_storeu_pd(&zout[(size_t)2*OLs + k], z25);
        _mm256_storeu_pd(&zout[(size_t)3*OLs + k], z26);
        _mm256_storeu_pd(&zout[(size_t)4*OLs + k], z20);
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
        const __m128d z3 = _mm_unpackhi_pd(z1, z2);
        const __m128d z4 = _mm_unpacklo_pd(z1, z2);
        const __m128d z11 = _mm_fmadd_pd(_mm_set1_pd(0.6180339887498949), z4, z0);
        const __m128d z12 = _mm_mul_pd(_ZW4_c, z3);
        const __m128d z17 = _mm_fmadd_pd(_mm_set1_pd(-1.6180339887498947), z4, z0);
        const __m128d z18 = _mm_mul_pd(_ZW5_c, z3);
        const __m128d z9 = _mm_fmadd_pd(_mm_set1_pd(2), z4, z0);
        const __m128d z7 = _mm_unpackhi_pd(z5, z6);
        const __m128d z8 = _mm_unpacklo_pd(z5, z6);
        const __m128d z10 = _mm_fmadd_pd(_mm_set1_pd(2), z8, z9);
        const __m128d z13 = _mm_fmadd_pd(_mm_set1_pd(-1.6180339887498947), z8, z11);
        const __m128d z14 = _mm_fmadd_pd(_mm_set1_pd(1.1755705045849465), z7, z12);
        const __m128d z15 = _mm_sub_pd(z13, z14);
        const __m128d z16 = _mm_add_pd(z13, z14);
        const __m128d z19 = _mm_fmadd_pd(_mm_set1_pd(0.61803398874989446), z8, z17);
        const __m128d z20 = _mm_fmadd_pd(_mm_set1_pd(-1.9021130325903073), z7, z18);
        const __m128d z21 = _mm_sub_pd(z19, z20);
        const __m128d z22 = _mm_add_pd(z19, z20);
        _mm_storeu_pd(&zout[(size_t)0*OLs + k], z10);
        _mm_storeu_pd(&zout[(size_t)1*OLs + k], z15);
        _mm_storeu_pd(&zout[(size_t)2*OLs + k], z21);
        _mm_storeu_pd(&zout[(size_t)3*OLs + k], z22);
        _mm_storeu_pd(&zout[(size_t)4*OLs + k], z16);
        }
        k += 2;
    }
    if (k < count) {  /* the last lone column */
        { /* the last lone column */
        const __m128d z0 = _mm_load_sd(&zin[(size_t)0*Ls + k]);
        const __m128d z1 = _mm_loadu_pd(&zin[(size_t)2*Ls + 2*k + 0]);
        const __m128d z3 = _mm_loadu_pd(&zin[(size_t)4*Ls + 2*k + 0]);
        const __m128d z2 = _mm_unpackhi_pd(z1, z1);
        const __m128d z7 = _mm_fmadd_pd(_mm_set1_pd(0.6180339887498949), z1, z0);
        const __m128d z8 = _mm_mul_pd(_ZW4_c, z2);
        const __m128d z13 = _mm_fmadd_pd(_mm_set1_pd(-1.6180339887498947), z1, z0);
        const __m128d z14 = _mm_mul_pd(_ZW5_c, z2);
        const __m128d z5 = _mm_fmadd_pd(_mm_set1_pd(2), z1, z0);
        const __m128d z6 = _mm_fmadd_pd(_mm_set1_pd(2), z3, z5);
        const __m128d z4 = _mm_unpackhi_pd(z3, z3);
        const __m128d z9 = _mm_fmadd_pd(_mm_set1_pd(-1.6180339887498947), z3, z7);
        const __m128d z15 = _mm_fmadd_pd(_mm_set1_pd(0.61803398874989446), z3, z13);
        const __m128d z10 = _mm_fmadd_pd(_mm_set1_pd(1.1755705045849465), z4, z8);
        const __m128d z11 = _mm_sub_pd(z9, z10);
        const __m128d z12 = _mm_add_pd(z9, z10);
        const __m128d z16 = _mm_fmadd_pd(_mm_set1_pd(-1.9021130325903073), z4, z14);
        const __m128d z17 = _mm_sub_pd(z15, z16);
        const __m128d z18 = _mm_add_pd(z15, z16);
        _mm_store_sd(&zout[(size_t)0*OLs + k], z6);
        _mm_store_sd(&zout[(size_t)1*OLs + k], z11);
        _mm_store_sd(&zout[(size_t)2*OLs + k], z17);
        _mm_store_sd(&zout[(size_t)3*OLs + k], z18);
        _mm_store_sd(&zout[(size_t)4*OLs + k], z12);
        }
    }
}
