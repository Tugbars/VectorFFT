/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix16_z_n1tb44_fwd_avx2 - a 16-point forward DFT on interleaved complex data, stored
 * transposed.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns k: the forward DFT of the 16 values zin[2*(l*Ls + k)], l = 0..15.
 *   Output p of column k goes to zout[2*(k*OLs + p)]. The outputs of one column are adjacent, so
 *   the next pass reads whole columns and no pass transposes. No twiddle table: tw_re and tw_im
 *   are not used.
 *   Any count of at least 1. The main loop takes 2 columns for each iteration; what it leaves:
 *   one column at a time in 128-bit vectors.
 *   Blocked, 4 x 4: the kernel takes its transform in two passes inside itself. Pass 1 runs 4
 *   transforms of 4 points, each on the legs of one residue modulo 4, and parks their results in
 *   the array S[] on its stack; pass 2 runs the 4 transforms of 4 points across them, and stores.
 *   A pass holds at most 4 values, where a body of one pass holds 16 and the compiler moves the
 *   excess to and from the stack.
 *
 * Figures, one iteration of the main loop: 2 columns
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             80: 46 add/sub, 8 mul, 26 fused multiply-add, 0 sign flips
 *   shuffles               42
 *   loads / stores         32 / 32
 *   values alive at once   9 at most, in the order written
 *   stack, GCC 16.2 -O3    7 stores, 4 reads (whole function, widest registers, S[] included)
 *
 * Made by
 *   gen_radix.exe 16 --cil-n1t --cil-blocked --cil-split 4.4 --isa avx2 --uarch raptor_lake_avx2 --emit-c --cil-form-tag
 */
#include <immintrin.h>
#include <stddef.h>

static const __m256d _M_IM = { 0.0, -0.0, 0.0, -0.0 };  /* negate im lanes: x*(-i) */
static const __m128d _M_IM_n = { 0.0, -0.0 };  /* tail twin */
static const __m256d _ZW0_c = { 1, 1, 1, 1 };
static const __m256d _ZW0_s = { -1, 1, -1, 1 };
static const __m256d _ZW1_c = { 0.92387953251128674, 0.92387953251128674, 0.92387953251128674, 0.92387953251128674 };
static const __m256d _ZW1_s = { 0.38268343236508978, -0.38268343236508978, 0.38268343236508978, -0.38268343236508978 };
static const __m128d _ZW10_c = { -0.92387953251128674, -0.92387953251128674 };
static const __m128d _ZW10_s = { 0.38268343236508989, -0.38268343236508989 };
static const __m256d _ZW2_c = { 0.70710678118654757, 0.70710678118654757, 0.70710678118654757, 0.70710678118654757 };
static const __m256d _ZW2_s = { 0.70710678118654746, -0.70710678118654746, 0.70710678118654746, -0.70710678118654746 };
static const __m256d _ZW3_c = { 0.38268343236508984, 0.38268343236508984, 0.38268343236508984, 0.38268343236508984 };
static const __m256d _ZW3_s = { 0.92387953251128674, -0.92387953251128674, 0.92387953251128674, -0.92387953251128674 };
static const __m256d _ZW4_c = { -0.70710678118654746, -0.70710678118654746, -0.70710678118654746, -0.70710678118654746 };
static const __m256d _ZW4_s = { 0.70710678118654757, -0.70710678118654757, 0.70710678118654757, -0.70710678118654757 };
static const __m256d _ZW5_c = { -0.92387953251128685, -0.92387953251128685, -0.92387953251128685, -0.92387953251128685 };
static const __m256d _ZW5_s = { -0.38268343236508967, 0.38268343236508967, -0.38268343236508967, 0.38268343236508967 };
static const __m128d _ZW6_c = { 1, 1 };
static const __m128d _ZW6_s = { -1, 1 };
static const __m128d _ZW7_c = { 0.92387953251128674, 0.92387953251128674 };
static const __m128d _ZW7_s = { 0.38268343236508978, -0.38268343236508978 };
static const __m128d _ZW8_c = { 0.38268343236508984, 0.38268343236508984 };
static const __m128d _ZW8_s = { 0.92387953251128674, -0.92387953251128674 };
static const __m128d _ZW9_c = { -0.38268343236508973, -0.38268343236508973 };
static const __m128d _ZW9_s = { 0.92387953251128674, -0.92387953251128674 };

__attribute__((target("avx2,fma")))
void radix16_z_n1tb44_fwd_avx2(
    const double * __restrict__ zin,
    const double * __restrict__ zin_unused,
    double       * __restrict__ zout,
    double       * __restrict__ zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im; (void)Gs; (void)OGs; (void)tw_re;
    double S[64];  /* half-DFT spill: function-scope, L1-hot across iterations */
    size_t k = 0;
    for (; k + 2 <= count; k += 2) {
        { /* PASS 1.0: legs {a*4+0} -> S[0..3] */
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m256d z2 = _mm256_loadu_pd(&zin[2*((size_t)8*Ls + k)]);
        const __m256d z3 = _mm256_loadu_pd(&zin[2*((size_t)12*Ls + k)]);
        const __m256d z4 = _mm256_sub_pd(z0, z2);
        const __m256d z5 = _mm256_add_pd(z0, z2);
        const __m256d z6 = _mm256_sub_pd(z1, z3);
        const __m256d z7 = _mm256_add_pd(z1, z3);
        const __m256d z8 = _mm256_sub_pd(z5, z7);
        const __m256d z9 = _mm256_add_pd(z5, z7);
        const __m256d z11 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z6, 0x5), z4);
        const __m256d z12 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z6, 0x5), z4);
        _mm256_storeu_pd(&S[0], z9);
        _mm256_storeu_pd(&S[4], z12);
        _mm256_storeu_pd(&S[8], z8);
        _mm256_storeu_pd(&S[12], z11);
        }
        { /* PASS 1.1: legs {a*4+1} -> S[4..7] */
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m256d z2 = _mm256_loadu_pd(&zin[2*((size_t)9*Ls + k)]);
        const __m256d z3 = _mm256_loadu_pd(&zin[2*((size_t)13*Ls + k)]);
        const __m256d z4 = _mm256_sub_pd(z0, z2);
        const __m256d z5 = _mm256_add_pd(z0, z2);
        const __m256d z6 = _mm256_sub_pd(z1, z3);
        const __m256d z7 = _mm256_add_pd(z1, z3);
        const __m256d z8 = _mm256_sub_pd(z5, z7);
        const __m256d z9 = _mm256_add_pd(z5, z7);
        const __m256d z11 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z6, 0x5), z4);
        const __m256d z12 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z6, 0x5), z4);
        _mm256_storeu_pd(&S[16], z9);
        _mm256_storeu_pd(&S[20], z12);
        _mm256_storeu_pd(&S[24], z8);
        _mm256_storeu_pd(&S[28], z11);
        }
        { /* PASS 1.2: legs {a*4+2} -> S[8..11] */
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m256d z2 = _mm256_loadu_pd(&zin[2*((size_t)10*Ls + k)]);
        const __m256d z3 = _mm256_loadu_pd(&zin[2*((size_t)14*Ls + k)]);
        const __m256d z4 = _mm256_sub_pd(z0, z2);
        const __m256d z5 = _mm256_add_pd(z0, z2);
        const __m256d z6 = _mm256_sub_pd(z1, z3);
        const __m256d z7 = _mm256_add_pd(z1, z3);
        const __m256d z8 = _mm256_sub_pd(z5, z7);
        const __m256d z9 = _mm256_add_pd(z5, z7);
        const __m256d z11 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z6, 0x5), z4);
        const __m256d z12 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z6, 0x5), z4);
        _mm256_storeu_pd(&S[32], z9);
        _mm256_storeu_pd(&S[36], z12);
        _mm256_storeu_pd(&S[40], z8);
        _mm256_storeu_pd(&S[44], z11);
        }
        { /* PASS 1.3: legs {a*4+3} -> S[12..15] */
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)7*Ls + k)]);
        const __m256d z2 = _mm256_loadu_pd(&zin[2*((size_t)11*Ls + k)]);
        const __m256d z3 = _mm256_loadu_pd(&zin[2*((size_t)15*Ls + k)]);
        const __m256d z4 = _mm256_sub_pd(z0, z2);
        const __m256d z5 = _mm256_add_pd(z0, z2);
        const __m256d z6 = _mm256_sub_pd(z1, z3);
        const __m256d z7 = _mm256_add_pd(z1, z3);
        const __m256d z8 = _mm256_sub_pd(z5, z7);
        const __m256d z9 = _mm256_add_pd(z5, z7);
        const __m256d z11 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z6, 0x5), z4);
        const __m256d z12 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z6, 0x5), z4);
        _mm256_storeu_pd(&S[48], z9);
        _mm256_storeu_pd(&S[52], z12);
        _mm256_storeu_pd(&S[56], z8);
        _mm256_storeu_pd(&S[60], z11);
        }
        { /* PASS 2.0+1 TURNED: S[i*4+{0,1}] -> columns k,k+1 */
        const __m256d z0 = _mm256_loadu_pd(&S[0]);
        const __m256d z1 = _mm256_loadu_pd(&S[16]);
        const __m256d z2 = _mm256_loadu_pd(&S[32]);
        const __m256d z3 = _mm256_loadu_pd(&S[48]);
        const __m256d z4 = _mm256_loadu_pd(&S[4]);
        const __m256d z5 = _mm256_loadu_pd(&S[20]);
        const __m256d z6 = _mm256_loadu_pd(&S[36]);
        const __m256d z7 = _mm256_loadu_pd(&S[52]);
        const __m256d z20 = _mm256_sub_pd(z0, z2);
        const __m256d z21 = _mm256_add_pd(z0, z2);
        const __m256d z22 = _mm256_sub_pd(z1, z3);
        const __m256d z23 = _mm256_add_pd(z1, z3);
        const __m256d z24 = _mm256_sub_pd(z21, z23);
        const __m256d z25 = _mm256_add_pd(z21, z23);
        const __m256d z27 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z22, 0x5), z20);
        const __m256d z28 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z22, 0x5), z20);
        const __m256d z8 = _mm256_fmadd_pd(_ZW1_c, z5, _mm256_mul_pd(_ZW1_s, _mm256_permute_pd(z5, 0x5)));
        const __m256d z9 = _mm256_fmadd_pd(_ZW2_c, z6, _mm256_mul_pd(_ZW2_s, _mm256_permute_pd(z6, 0x5)));
        const __m256d z11 = _mm256_sub_pd(z4, z9);
        const __m256d z12 = _mm256_add_pd(z4, z9);
        const __m256d z10 = _mm256_fmadd_pd(_ZW3_c, z7, _mm256_mul_pd(_ZW3_s, _mm256_permute_pd(z7, 0x5)));
        const __m256d z13 = _mm256_sub_pd(z8, z10);
        const __m256d z14 = _mm256_add_pd(z8, z10);
        const __m256d z15 = _mm256_sub_pd(z12, z14);
        const __m256d z16 = _mm256_add_pd(z12, z14);
        const __m256d z18 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z13, 0x5), z11);
        const __m256d z19 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z13, 0x5), z11);
        _mm256_storeu_pd(&zout[2*((size_t)k*OLs + 0)], _mm256_permute2f128_pd(z25, z16, 0x20));
        _mm256_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 0)], _mm256_permute2f128_pd(z25, z16, 0x31));
        _mm256_storeu_pd(&zout[2*((size_t)k*OLs + 4)], _mm256_permute2f128_pd(z28, z19, 0x20));
        _mm256_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 4)], _mm256_permute2f128_pd(z28, z19, 0x31));
        _mm256_storeu_pd(&zout[2*((size_t)k*OLs + 8)], _mm256_permute2f128_pd(z24, z15, 0x20));
        _mm256_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 8)], _mm256_permute2f128_pd(z24, z15, 0x31));
        _mm256_storeu_pd(&zout[2*((size_t)k*OLs + 12)], _mm256_permute2f128_pd(z27, z18, 0x20));
        _mm256_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 12)], _mm256_permute2f128_pd(z27, z18, 0x31));
        }
        { /* PASS 2.2+3 TURNED: S[i*4+{2,3}] -> columns k,k+1 */
        const __m256d z0 = _mm256_loadu_pd(&S[8]);
        const __m256d z1 = _mm256_loadu_pd(&S[24]);
        const __m256d z2 = _mm256_loadu_pd(&S[40]);
        const __m256d z3 = _mm256_loadu_pd(&S[56]);
        const __m256d z4 = _mm256_loadu_pd(&S[12]);
        const __m256d z5 = _mm256_loadu_pd(&S[28]);
        const __m256d z6 = _mm256_loadu_pd(&S[44]);
        const __m256d z7 = _mm256_loadu_pd(&S[60]);
        const __m256d z20 = _mm256_fmadd_pd(_ZW2_c, z1, _mm256_mul_pd(_ZW2_s, _mm256_permute_pd(z1, 0x5)));
        const __m256d z23 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z2, 0x5), z0);
        const __m256d z24 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z2, 0x5), z0);
        const __m256d z22 = _mm256_fmadd_pd(_ZW4_c, z3, _mm256_mul_pd(_ZW4_s, _mm256_permute_pd(z3, 0x5)));
        const __m256d z25 = _mm256_sub_pd(z20, z22);
        const __m256d z26 = _mm256_add_pd(z20, z22);
        const __m256d z27 = _mm256_sub_pd(z24, z26);
        const __m256d z28 = _mm256_add_pd(z24, z26);
        const __m256d z30 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z25, 0x5), z23);
        const __m256d z31 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z25, 0x5), z23);
        const __m256d z8 = _mm256_fmadd_pd(_ZW3_c, z5, _mm256_mul_pd(_ZW3_s, _mm256_permute_pd(z5, 0x5)));
        const __m256d z9 = _mm256_fmadd_pd(_ZW4_c, z6, _mm256_mul_pd(_ZW4_s, _mm256_permute_pd(z6, 0x5)));
        const __m256d z11 = _mm256_sub_pd(z4, z9);
        const __m256d z12 = _mm256_add_pd(z4, z9);
        const __m256d z10 = _mm256_fmadd_pd(_ZW5_c, z7, _mm256_mul_pd(_ZW5_s, _mm256_permute_pd(z7, 0x5)));
        const __m256d z13 = _mm256_sub_pd(z8, z10);
        const __m256d z14 = _mm256_add_pd(z8, z10);
        const __m256d z15 = _mm256_sub_pd(z12, z14);
        const __m256d z16 = _mm256_add_pd(z12, z14);
        const __m256d z18 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z13, 0x5), z11);
        const __m256d z19 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z13, 0x5), z11);
        _mm256_storeu_pd(&zout[2*((size_t)k*OLs + 2)], _mm256_permute2f128_pd(z28, z16, 0x20));
        _mm256_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 2)], _mm256_permute2f128_pd(z28, z16, 0x31));
        _mm256_storeu_pd(&zout[2*((size_t)k*OLs + 6)], _mm256_permute2f128_pd(z31, z19, 0x20));
        _mm256_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 6)], _mm256_permute2f128_pd(z31, z19, 0x31));
        _mm256_storeu_pd(&zout[2*((size_t)k*OLs + 10)], _mm256_permute2f128_pd(z27, z15, 0x20));
        _mm256_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 10)], _mm256_permute2f128_pd(z27, z15, 0x31));
        _mm256_storeu_pd(&zout[2*((size_t)k*OLs + 14)], _mm256_permute2f128_pd(z30, z18, 0x20));
        _mm256_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 14)], _mm256_permute2f128_pd(z30, z18, 0x31));
        }
    }
    /* odd-count tail: same DAG at VEX-128, one complex per iteration */
    for (; k < count; ++k) {
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m128d z1 = _mm_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m128d z2 = _mm_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m128d z3 = _mm_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m128d z4 = _mm_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m128d z5 = _mm_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m128d z6 = _mm_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m128d z7 = _mm_loadu_pd(&zin[2*((size_t)7*Ls + k)]);
        const __m128d z8 = _mm_loadu_pd(&zin[2*((size_t)8*Ls + k)]);
        const __m128d z9 = _mm_loadu_pd(&zin[2*((size_t)9*Ls + k)]);
        const __m128d z10 = _mm_loadu_pd(&zin[2*((size_t)10*Ls + k)]);
        const __m128d z11 = _mm_loadu_pd(&zin[2*((size_t)11*Ls + k)]);
        const __m128d z12 = _mm_loadu_pd(&zin[2*((size_t)12*Ls + k)]);
        const __m128d z13 = _mm_loadu_pd(&zin[2*((size_t)13*Ls + k)]);
        const __m128d z14 = _mm_loadu_pd(&zin[2*((size_t)14*Ls + k)]);
        const __m128d z15 = _mm_loadu_pd(&zin[2*((size_t)15*Ls + k)]);
        const __m128d z16 = _mm_sub_pd(z0, z8);
        const __m128d z17 = _mm_add_pd(z0, z8);
        const __m128d z48 = _mm_add_pd(z1, z9);
        const __m128d z47 = _mm_sub_pd(z1, z9);
        const __m128d z25 = _mm_sub_pd(z2, z10);
        const __m128d z26 = _mm_add_pd(z2, z10);
        const __m128d z56 = _mm_sub_pd(z3, z11);
        const __m128d z57 = _mm_add_pd(z3, z11);
        const __m128d z18 = _mm_sub_pd(z4, z12);
        const __m128d z19 = _mm_add_pd(z4, z12);
        const __m128d z20 = _mm_sub_pd(z17, z19);
        const __m128d z21 = _mm_add_pd(z17, z19);
        const __m128d z23 = _mm_fmadd_pd(_ZW6_s, _mm_permute_pd(z18, 0x1), z16);
        const __m128d z24 = _mm_fnmadd_pd(_ZW6_s, _mm_permute_pd(z18, 0x1), z16);
        const __m128d z49 = _mm_sub_pd(z5, z13);
        const __m128d z50 = _mm_add_pd(z5, z13);
        const __m128d z51 = _mm_sub_pd(z48, z50);
        const __m128d z52 = _mm_add_pd(z48, z50);
        const __m128d z54 = _mm_fmadd_pd(_ZW6_s, _mm_permute_pd(z49, 0x1), z47);
        const __m128d z55 = _mm_fnmadd_pd(_ZW6_s, _mm_permute_pd(z49, 0x1), z47);
        const __m128d z27 = _mm_sub_pd(z6, z14);
        const __m128d z28 = _mm_add_pd(z6, z14);
        const __m128d z32 = _mm_fmadd_pd(_ZW6_s, _mm_permute_pd(z27, 0x1), z25);
        const __m128d z33 = _mm_fnmadd_pd(_ZW6_s, _mm_permute_pd(z27, 0x1), z25);
        const __m128d z29 = _mm_sub_pd(z26, z28);
        const __m128d z43 = _mm_xor_pd(_mm_permute_pd(z32, 0x1), _M_IM_n);
        const __m128d z30 = _mm_add_pd(z26, z28);
        const __m128d z37 = _mm_fnmadd_pd(_ZW6_s, _mm_permute_pd(z33, 0x1), z33);
        const __m128d z44 = _mm_sub_pd(z43, z32);
        const __m128d z34 = _mm_sub_pd(z21, z30);
        const __m128d z35 = _mm_add_pd(z21, z30);
        const __m128d z38 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z37, z24);
        const __m128d z39 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z37, z24);
        const __m128d z41 = _mm_fmadd_pd(_ZW6_s, _mm_permute_pd(z29, 0x1), z20);
        const __m128d z42 = _mm_fnmadd_pd(_ZW6_s, _mm_permute_pd(z29, 0x1), z20);
        const __m128d z45 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z44, z23);
        const __m128d z46 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z44, z23);
        const __m128d z58 = _mm_sub_pd(z7, z15);
        const __m128d z59 = _mm_add_pd(z7, z15);
        const __m128d z60 = _mm_sub_pd(z57, z59);
        const __m128d z63 = _mm_fmadd_pd(_ZW6_s, _mm_permute_pd(z58, 0x1), z56);
        const __m128d z64 = _mm_fnmadd_pd(_ZW6_s, _mm_permute_pd(z58, 0x1), z56);
        const __m128d z74 = _mm_xor_pd(_mm_permute_pd(z63, 0x1), _M_IM_n);
        const __m128d z61 = _mm_add_pd(z57, z59);
        const __m128d z68 = _mm_fnmadd_pd(_ZW6_s, _mm_permute_pd(z64, 0x1), z64);
        const __m128d z72 = _mm_fmadd_pd(_ZW6_s, _mm_permute_pd(z60, 0x1), z51);
        const __m128d z73 = _mm_fnmadd_pd(_ZW6_s, _mm_permute_pd(z60, 0x1), z51);
        const __m128d z75 = _mm_sub_pd(z74, z63);
        const __m128d z65 = _mm_sub_pd(z52, z61);
        const __m128d z69 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z68, z55);
        const __m128d z70 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z68, z55);
        const __m128d z76 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z75, z54);
        const __m128d z77 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z75, z54);
        const __m128d z96 = _mm_xor_pd(_mm_permute_pd(z72, 0x1), _M_IM_n);
        const __m128d z66 = _mm_add_pd(z52, z61);
        const __m128d z78 = _mm_sub_pd(z35, z66);
        const __m128d z79 = _mm_add_pd(z35, z66);
        const __m128d z80 = _mm_fmadd_pd(_ZW7_c, z70, _mm_mul_pd(_ZW7_s, _mm_permute_pd(z70, 0x1)));
        const __m128d z81 = _mm_sub_pd(z39, z80);
        const __m128d z82 = _mm_add_pd(z39, z80);
        const __m128d z87 = _mm_fmadd_pd(_ZW8_c, z77, _mm_mul_pd(_ZW8_s, _mm_permute_pd(z77, 0x1)));
        const __m128d z88 = _mm_sub_pd(z46, z87);
        const __m128d z89 = _mm_add_pd(z46, z87);
        const __m128d z91 = _mm_fmadd_pd(_ZW6_s, _mm_permute_pd(z65, 0x1), z34);
        const __m128d z92 = _mm_fnmadd_pd(_ZW6_s, _mm_permute_pd(z65, 0x1), z34);
        const __m128d z93 = _mm_fmadd_pd(_ZW9_c, z69, _mm_mul_pd(_ZW9_s, _mm_permute_pd(z69, 0x1)));
        const __m128d z94 = _mm_sub_pd(z38, z93);
        const __m128d z95 = _mm_add_pd(z38, z93);
        const __m128d z100 = _mm_fmadd_pd(_ZW10_c, z76, _mm_mul_pd(_ZW10_s, _mm_permute_pd(z76, 0x1)));
        const __m128d z101 = _mm_sub_pd(z45, z100);
        const __m128d z102 = _mm_add_pd(z45, z100);
        const __m128d z84 = _mm_fnmadd_pd(_ZW6_s, _mm_permute_pd(z73, 0x1), z73);
        const __m128d z85 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z84, z42);
        const __m128d z86 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z84, z42);
        const __m128d z97 = _mm_sub_pd(z96, z72);
        const __m128d z98 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z97, z41);
        const __m128d z99 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z97, z41);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 0)], z79);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 1)], z82);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 2)], z86);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 3)], z89);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 4)], z92);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 5)], z95);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 6)], z99);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 7)], z102);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 8)], z78);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 9)], z81);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 10)], z85);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 11)], z88);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 12)], z91);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 13)], z94);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 14)], z98);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 15)], z101);
    }
}
