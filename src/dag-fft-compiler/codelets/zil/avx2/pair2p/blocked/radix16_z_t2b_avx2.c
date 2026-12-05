/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix16_z_t2b_fwd_avx2 - a 16-point forward DFT with twiddles.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns k: leg l, for l = 1..15, is multiplied by its twiddle, and then
 *   the forward DFT of the 16 legs zin[2*(l*Ls + k)] is taken. Output p of column k goes to
 *   zout[2*(p*OLs + k)]. zout may be zin: an iteration loads all its inputs before it stores.
 *   tw_re is a stream of twiddle records, one set for each group of 2 columns: for each leg 1..15
 *   one record of 8 values, the cosines of the columns, each twice, and then their sines with
 *   alternating sign, [c c ..][-s +s ..]. A set is 120 values, and the kernel reads the set of
 *   its group of columns. A twiddle costs one fused multiply-add and one swap of the real and the
 *   imaginary parts. tw_im is not used.
 *   Any count of at least 1. The main loop takes 2 columns for each iteration; what it leaves:
 *   one column at a time in 128-bit vectors.
 *   Blocked: the kernel takes its transform in two passes inside itself, with the values between
 *   the passes in the array S[] on its stack, so that a pass holds half of the values of a body
 *   of one pass.
 *
 * Figures, one iteration of the main loop: 2 columns
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             111: 41 add/sub, 19 mul, 48 fused multiply-add, 3 sign flips
 *   shuffles               39
 *   loads / stores         62 / 32
 *   values alive at once   10 at most, in the order written
 *   stack, GCC 16.2 -O3    10 stores, 5 reads (whole function, widest registers, S[] included)
 *
 * Made by
 *   gen_radix.exe 16 --cil-t2 --cil-blocked --isa avx2 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m256d _M_IM = { 0.0, -0.0, 0.0, -0.0 };  /* negate im lanes: x*(-i) */
static const __m128d _M_IM_n = { 0.0, -0.0 };  /* tail twin */
static const __m256d _ZW0_c = { 1, 1, 1, 1 };
static const __m256d _ZW0_s = { -1, 1, -1, 1 };
static const __m256d _ZW1_c = { 0.92387953251128674, 0.92387953251128674, 0.92387953251128674, 0.92387953251128674 };
static const __m256d _ZW1_s = { 0.38268343236508978, -0.38268343236508978, 0.38268343236508978, -0.38268343236508978 };
static const __m256d _ZW2_c = { 0.38268343236508984, 0.38268343236508984, 0.38268343236508984, 0.38268343236508984 };
static const __m256d _ZW2_s = { 0.92387953251128674, -0.92387953251128674, 0.92387953251128674, -0.92387953251128674 };
static const __m256d _ZW3_c = { -0.38268343236508973, -0.38268343236508973, -0.38268343236508973, -0.38268343236508973 };
static const __m256d _ZW3_s = { 0.92387953251128674, -0.92387953251128674, 0.92387953251128674, -0.92387953251128674 };
static const __m256d _ZW4_c = { -0.92387953251128674, -0.92387953251128674, -0.92387953251128674, -0.92387953251128674 };
static const __m256d _ZW4_s = { 0.38268343236508989, -0.38268343236508989, 0.38268343236508989, -0.38268343236508989 };
static const __m128d _ZW5_c = { 1, 1 };
static const __m128d _ZW5_s = { -1, 1 };
static const __m128d _ZW6_c = { 0.92387953251128674, 0.92387953251128674 };
static const __m128d _ZW6_s = { 0.38268343236508978, -0.38268343236508978 };
static const __m128d _ZW7_c = { 0.38268343236508984, 0.38268343236508984 };
static const __m128d _ZW7_s = { 0.92387953251128674, -0.92387953251128674 };
static const __m128d _ZW8_c = { -0.38268343236508973, -0.38268343236508973 };
static const __m128d _ZW8_s = { 0.92387953251128674, -0.92387953251128674 };
static const __m128d _ZW9_c = { -0.92387953251128674, -0.92387953251128674 };
static const __m128d _ZW9_s = { 0.38268343236508989, -0.38268343236508989 };

__attribute__((target("avx2,fma")))
void radix16_z_t2b_fwd_avx2(
    const double *            zin,
    const double *            zin_unused,
    double       *            zout,
    double       *            zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im; (void)Gs; (void)OGs;
    double S[64];  /* half-DFT spill: function-scope, L1-hot across iterations */
    size_t k = 0;
    for (; k + 2 <= count; k += 2) {
        const double *twp = tw_re + (k / 2) * (size_t)120;
        { /* PASS 1.0: legs {a*2+0} -> S[0..7] */
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m256d z2 = _mm256_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m256d z3 = _mm256_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m256d z4 = _mm256_loadu_pd(&zin[2*((size_t)8*Ls + k)]);
        const __m256d z5 = _mm256_loadu_pd(&zin[2*((size_t)10*Ls + k)]);
        const __m256d z6 = _mm256_loadu_pd(&zin[2*((size_t)12*Ls + k)]);
        const __m256d z7 = _mm256_loadu_pd(&zin[2*((size_t)14*Ls + k)]);
        const __m256d z8 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[8]), z1, _mm256_mul_pd(_mm256_loadu_pd(&twp[12]), _mm256_permute_pd(z1, 0x5)));
        const __m256d z9 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[24]), z2, _mm256_mul_pd(_mm256_loadu_pd(&twp[28]), _mm256_permute_pd(z2, 0x5)));
        const __m256d z10 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[40]), z3, _mm256_mul_pd(_mm256_loadu_pd(&twp[44]), _mm256_permute_pd(z3, 0x5)));
        const __m256d z11 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[56]), z4, _mm256_mul_pd(_mm256_loadu_pd(&twp[60]), _mm256_permute_pd(z4, 0x5)));
        const __m256d z15 = _mm256_sub_pd(z0, z11);
        const __m256d z16 = _mm256_add_pd(z0, z11);
        const __m256d z12 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[72]), z5, _mm256_mul_pd(_mm256_loadu_pd(&twp[76]), _mm256_permute_pd(z5, 0x5)));
        const __m256d z24 = _mm256_sub_pd(z8, z12);
        const __m256d z25 = _mm256_add_pd(z8, z12);
        const __m256d z13 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[88]), z6, _mm256_mul_pd(_mm256_loadu_pd(&twp[92]), _mm256_permute_pd(z6, 0x5)));
        const __m256d z17 = _mm256_sub_pd(z9, z13);
        const __m256d z18 = _mm256_add_pd(z9, z13);
        const __m256d z19 = _mm256_sub_pd(z16, z18);
        const __m256d z20 = _mm256_add_pd(z16, z18);
        const __m256d z22 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z17, 0x5), z15);
        const __m256d z23 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z17, 0x5), z15);
        const __m256d z14 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[104]), z7, _mm256_mul_pd(_mm256_loadu_pd(&twp[108]), _mm256_permute_pd(z7, 0x5)));
        const __m256d z26 = _mm256_sub_pd(z10, z14);
        const __m256d z27 = _mm256_add_pd(z10, z14);
        const __m256d z31 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z26, 0x5), z24);
        const __m256d z32 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z26, 0x5), z24);
        const __m256d z28 = _mm256_sub_pd(z25, z27);
        const __m256d z42 = _mm256_xor_pd(_mm256_permute_pd(z31, 0x5), _M_IM);
        const __m256d z29 = _mm256_add_pd(z25, z27);
        const __m256d z33 = _mm256_sub_pd(z20, z29);
        const __m256d z34 = _mm256_add_pd(z20, z29);
        const __m256d z40 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z28, 0x5), z19);
        const __m256d z41 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z28, 0x5), z19);
        const __m256d z36 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z32, 0x5), z32);
        const __m256d z37 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z36, z23);
        const __m256d z38 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z36, z23);
        const __m256d z43 = _mm256_sub_pd(z42, z31);
        const __m256d z44 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z43, z22);
        const __m256d z45 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z43, z22);
        _mm256_storeu_pd(&S[0], z34);
        _mm256_storeu_pd(&S[4], z38);
        _mm256_storeu_pd(&S[8], z41);
        _mm256_storeu_pd(&S[12], z45);
        _mm256_storeu_pd(&S[16], z33);
        _mm256_storeu_pd(&S[20], z37);
        _mm256_storeu_pd(&S[24], z40);
        _mm256_storeu_pd(&S[28], z44);
        }
        { /* PASS 1.1: legs {a*2+1} -> S[8..15] */
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m256d z2 = _mm256_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m256d z3 = _mm256_loadu_pd(&zin[2*((size_t)7*Ls + k)]);
        const __m256d z4 = _mm256_loadu_pd(&zin[2*((size_t)9*Ls + k)]);
        const __m256d z5 = _mm256_loadu_pd(&zin[2*((size_t)11*Ls + k)]);
        const __m256d z6 = _mm256_loadu_pd(&zin[2*((size_t)13*Ls + k)]);
        const __m256d z7 = _mm256_loadu_pd(&zin[2*((size_t)15*Ls + k)]);
        const __m256d z8 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[0]), z0, _mm256_mul_pd(_mm256_loadu_pd(&twp[4]), _mm256_permute_pd(z0, 0x5)));
        const __m256d z9 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[16]), z1, _mm256_mul_pd(_mm256_loadu_pd(&twp[20]), _mm256_permute_pd(z1, 0x5)));
        const __m256d z10 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[32]), z2, _mm256_mul_pd(_mm256_loadu_pd(&twp[36]), _mm256_permute_pd(z2, 0x5)));
        const __m256d z11 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[48]), z3, _mm256_mul_pd(_mm256_loadu_pd(&twp[52]), _mm256_permute_pd(z3, 0x5)));
        const __m256d z12 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[64]), z4, _mm256_mul_pd(_mm256_loadu_pd(&twp[68]), _mm256_permute_pd(z4, 0x5)));
        const __m256d z16 = _mm256_sub_pd(z8, z12);
        const __m256d z17 = _mm256_add_pd(z8, z12);
        const __m256d z13 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[80]), z5, _mm256_mul_pd(_mm256_loadu_pd(&twp[84]), _mm256_permute_pd(z5, 0x5)));
        const __m256d z25 = _mm256_sub_pd(z9, z13);
        const __m256d z26 = _mm256_add_pd(z9, z13);
        const __m256d z14 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[96]), z6, _mm256_mul_pd(_mm256_loadu_pd(&twp[100]), _mm256_permute_pd(z6, 0x5)));
        const __m256d z18 = _mm256_sub_pd(z10, z14);
        const __m256d z19 = _mm256_add_pd(z10, z14);
        const __m256d z20 = _mm256_sub_pd(z17, z19);
        const __m256d z21 = _mm256_add_pd(z17, z19);
        const __m256d z23 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z18, 0x5), z16);
        const __m256d z24 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z18, 0x5), z16);
        const __m256d z15 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[112]), z7, _mm256_mul_pd(_mm256_loadu_pd(&twp[116]), _mm256_permute_pd(z7, 0x5)));
        const __m256d z27 = _mm256_sub_pd(z11, z15);
        const __m256d z28 = _mm256_add_pd(z11, z15);
        const __m256d z32 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z27, 0x5), z25);
        const __m256d z33 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z27, 0x5), z25);
        const __m256d z29 = _mm256_sub_pd(z26, z28);
        const __m256d z43 = _mm256_xor_pd(_mm256_permute_pd(z32, 0x5), _M_IM);
        const __m256d z30 = _mm256_add_pd(z26, z28);
        const __m256d z34 = _mm256_sub_pd(z21, z30);
        const __m256d z35 = _mm256_add_pd(z21, z30);
        const __m256d z41 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z29, 0x5), z20);
        const __m256d z42 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z29, 0x5), z20);
        const __m256d z37 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z33, 0x5), z33);
        const __m256d z38 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z37, z24);
        const __m256d z39 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z37, z24);
        const __m256d z44 = _mm256_sub_pd(z43, z32);
        const __m256d z45 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z44, z23);
        const __m256d z46 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z44, z23);
        _mm256_storeu_pd(&S[32], z35);
        _mm256_storeu_pd(&S[36], z39);
        _mm256_storeu_pd(&S[40], z42);
        _mm256_storeu_pd(&S[44], z46);
        _mm256_storeu_pd(&S[48], z34);
        _mm256_storeu_pd(&S[52], z38);
        _mm256_storeu_pd(&S[56], z41);
        _mm256_storeu_pd(&S[60], z45);
        }
        { /* PASS 2.0: S[i*8+0] -> X[0 + 8*k2] */
        const __m256d z0 = _mm256_loadu_pd(&S[0]);
        const __m256d z1 = _mm256_loadu_pd(&S[32]);
        const __m256d z2 = _mm256_sub_pd(z0, z1);
        const __m256d z3 = _mm256_add_pd(z0, z1);
        _mm256_storeu_pd(&zout[2*((size_t)0*OLs + k)], z3);
        _mm256_storeu_pd(&zout[2*((size_t)8*OLs + k)], z2);
        }
        { /* PASS 2.1: S[i*8+1] -> X[1 + 8*k2] */
        const __m256d z0 = _mm256_loadu_pd(&S[4]);
        const __m256d z1 = _mm256_loadu_pd(&S[36]);
        const __m256d z2 = _mm256_fmadd_pd(_ZW1_c, z1, _mm256_mul_pd(_ZW1_s, _mm256_permute_pd(z1, 0x5)));
        const __m256d z3 = _mm256_sub_pd(z0, z2);
        const __m256d z4 = _mm256_add_pd(z0, z2);
        _mm256_storeu_pd(&zout[2*((size_t)1*OLs + k)], z4);
        _mm256_storeu_pd(&zout[2*((size_t)9*OLs + k)], z3);
        }
        { /* PASS 2.2: S[i*8+2] -> X[2 + 8*k2] */
        const __m256d z0 = _mm256_loadu_pd(&S[8]);
        const __m256d z1 = _mm256_loadu_pd(&S[40]);
        const __m256d z3 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z1, 0x5), z1);
        const __m256d z4 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z3, z0);
        const __m256d z5 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z3, z0);
        _mm256_storeu_pd(&zout[2*((size_t)2*OLs + k)], z5);
        _mm256_storeu_pd(&zout[2*((size_t)10*OLs + k)], z4);
        }
        { /* PASS 2.3: S[i*8+3] -> X[3 + 8*k2] */
        const __m256d z0 = _mm256_loadu_pd(&S[12]);
        const __m256d z1 = _mm256_loadu_pd(&S[44]);
        const __m256d z2 = _mm256_fmadd_pd(_ZW2_c, z1, _mm256_mul_pd(_ZW2_s, _mm256_permute_pd(z1, 0x5)));
        const __m256d z3 = _mm256_sub_pd(z0, z2);
        const __m256d z4 = _mm256_add_pd(z0, z2);
        _mm256_storeu_pd(&zout[2*((size_t)3*OLs + k)], z4);
        _mm256_storeu_pd(&zout[2*((size_t)11*OLs + k)], z3);
        }
        { /* PASS 2.4: S[i*8+4] -> X[4 + 8*k2] */
        const __m256d z0 = _mm256_loadu_pd(&S[16]);
        const __m256d z1 = _mm256_loadu_pd(&S[48]);
        const __m256d z3 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z1, 0x5), z0);
        const __m256d z4 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z1, 0x5), z0);
        _mm256_storeu_pd(&zout[2*((size_t)4*OLs + k)], z4);
        _mm256_storeu_pd(&zout[2*((size_t)12*OLs + k)], z3);
        }
        { /* PASS 2.5: S[i*8+5] -> X[5 + 8*k2] */
        const __m256d z0 = _mm256_loadu_pd(&S[20]);
        const __m256d z1 = _mm256_loadu_pd(&S[52]);
        const __m256d z2 = _mm256_fmadd_pd(_ZW3_c, z1, _mm256_mul_pd(_ZW3_s, _mm256_permute_pd(z1, 0x5)));
        const __m256d z3 = _mm256_sub_pd(z0, z2);
        const __m256d z4 = _mm256_add_pd(z0, z2);
        _mm256_storeu_pd(&zout[2*((size_t)5*OLs + k)], z4);
        _mm256_storeu_pd(&zout[2*((size_t)13*OLs + k)], z3);
        }
        { /* PASS 2.6: S[i*8+6] -> X[6 + 8*k2] */
        const __m256d z0 = _mm256_loadu_pd(&S[24]);
        const __m256d z1 = _mm256_loadu_pd(&S[56]);
        const __m256d z2 = _mm256_xor_pd(_mm256_permute_pd(z1, 0x5), _M_IM);
        const __m256d z3 = _mm256_sub_pd(z2, z1);
        const __m256d z4 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z3, z0);
        const __m256d z5 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z3, z0);
        _mm256_storeu_pd(&zout[2*((size_t)6*OLs + k)], z5);
        _mm256_storeu_pd(&zout[2*((size_t)14*OLs + k)], z4);
        }
        { /* PASS 2.7: S[i*8+7] -> X[7 + 8*k2] */
        const __m256d z0 = _mm256_loadu_pd(&S[28]);
        const __m256d z1 = _mm256_loadu_pd(&S[60]);
        const __m256d z2 = _mm256_fmadd_pd(_ZW4_c, z1, _mm256_mul_pd(_ZW4_s, _mm256_permute_pd(z1, 0x5)));
        const __m256d z3 = _mm256_sub_pd(z0, z2);
        const __m256d z4 = _mm256_add_pd(z0, z2);
        _mm256_storeu_pd(&zout[2*((size_t)7*OLs + k)], z4);
        _mm256_storeu_pd(&zout[2*((size_t)15*OLs + k)], z3);
        }
    }
    /* odd-count tail: same DAG at VEX-128, one complex per iteration */
    for (; k < count; ++k) {
        const double *twp = tw_re + (k / 2) * (size_t)120;
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m128d z1 = _mm_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m128d z3 = _mm_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m128d z5 = _mm_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m128d z7 = _mm_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m128d z9 = _mm_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m128d z11 = _mm_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m128d z13 = _mm_loadu_pd(&zin[2*((size_t)7*Ls + k)]);
        const __m128d z15 = _mm_loadu_pd(&zin[2*((size_t)8*Ls + k)]);
        const __m128d z17 = _mm_loadu_pd(&zin[2*((size_t)9*Ls + k)]);
        const __m128d z19 = _mm_loadu_pd(&zin[2*((size_t)10*Ls + k)]);
        const __m128d z21 = _mm_loadu_pd(&zin[2*((size_t)11*Ls + k)]);
        const __m128d z23 = _mm_loadu_pd(&zin[2*((size_t)12*Ls + k)]);
        const __m128d z25 = _mm_loadu_pd(&zin[2*((size_t)13*Ls + k)]);
        const __m128d z27 = _mm_loadu_pd(&zin[2*((size_t)14*Ls + k)]);
        const __m128d z29 = _mm_loadu_pd(&zin[2*((size_t)15*Ls + k)]);
        const __m128d z2 = _mm_fmadd_pd(_mm_loadu_pd(&twp[0]), z1, _mm_mul_pd(_mm_loadu_pd(&twp[4]), _mm_permute_pd(z1, 0x1)));
        const __m128d z4 = _mm_fmadd_pd(_mm_loadu_pd(&twp[8]), z3, _mm_mul_pd(_mm_loadu_pd(&twp[12]), _mm_permute_pd(z3, 0x1)));
        const __m128d z6 = _mm_fmadd_pd(_mm_loadu_pd(&twp[16]), z5, _mm_mul_pd(_mm_loadu_pd(&twp[20]), _mm_permute_pd(z5, 0x1)));
        const __m128d z8 = _mm_fmadd_pd(_mm_loadu_pd(&twp[24]), z7, _mm_mul_pd(_mm_loadu_pd(&twp[28]), _mm_permute_pd(z7, 0x1)));
        const __m128d z10 = _mm_fmadd_pd(_mm_loadu_pd(&twp[32]), z9, _mm_mul_pd(_mm_loadu_pd(&twp[36]), _mm_permute_pd(z9, 0x1)));
        const __m128d z12 = _mm_fmadd_pd(_mm_loadu_pd(&twp[40]), z11, _mm_mul_pd(_mm_loadu_pd(&twp[44]), _mm_permute_pd(z11, 0x1)));
        const __m128d z14 = _mm_fmadd_pd(_mm_loadu_pd(&twp[48]), z13, _mm_mul_pd(_mm_loadu_pd(&twp[52]), _mm_permute_pd(z13, 0x1)));
        const __m128d z16 = _mm_fmadd_pd(_mm_loadu_pd(&twp[56]), z15, _mm_mul_pd(_mm_loadu_pd(&twp[60]), _mm_permute_pd(z15, 0x1)));
        const __m128d z31 = _mm_sub_pd(z0, z16);
        const __m128d z32 = _mm_add_pd(z0, z16);
        const __m128d z18 = _mm_fmadd_pd(_mm_loadu_pd(&twp[64]), z17, _mm_mul_pd(_mm_loadu_pd(&twp[68]), _mm_permute_pd(z17, 0x1)));
        const __m128d z63 = _mm_add_pd(z2, z18);
        const __m128d z62 = _mm_sub_pd(z2, z18);
        const __m128d z20 = _mm_fmadd_pd(_mm_loadu_pd(&twp[72]), z19, _mm_mul_pd(_mm_loadu_pd(&twp[76]), _mm_permute_pd(z19, 0x1)));
        const __m128d z40 = _mm_sub_pd(z4, z20);
        const __m128d z41 = _mm_add_pd(z4, z20);
        const __m128d z22 = _mm_fmadd_pd(_mm_loadu_pd(&twp[80]), z21, _mm_mul_pd(_mm_loadu_pd(&twp[84]), _mm_permute_pd(z21, 0x1)));
        const __m128d z71 = _mm_sub_pd(z6, z22);
        const __m128d z72 = _mm_add_pd(z6, z22);
        const __m128d z24 = _mm_fmadd_pd(_mm_loadu_pd(&twp[88]), z23, _mm_mul_pd(_mm_loadu_pd(&twp[92]), _mm_permute_pd(z23, 0x1)));
        const __m128d z33 = _mm_sub_pd(z8, z24);
        const __m128d z34 = _mm_add_pd(z8, z24);
        const __m128d z35 = _mm_sub_pd(z32, z34);
        const __m128d z36 = _mm_add_pd(z32, z34);
        const __m128d z38 = _mm_fmadd_pd(_ZW5_s, _mm_permute_pd(z33, 0x1), z31);
        const __m128d z39 = _mm_fnmadd_pd(_ZW5_s, _mm_permute_pd(z33, 0x1), z31);
        const __m128d z26 = _mm_fmadd_pd(_mm_loadu_pd(&twp[96]), z25, _mm_mul_pd(_mm_loadu_pd(&twp[100]), _mm_permute_pd(z25, 0x1)));
        const __m128d z64 = _mm_sub_pd(z10, z26);
        const __m128d z65 = _mm_add_pd(z10, z26);
        const __m128d z66 = _mm_sub_pd(z63, z65);
        const __m128d z67 = _mm_add_pd(z63, z65);
        const __m128d z69 = _mm_fmadd_pd(_ZW5_s, _mm_permute_pd(z64, 0x1), z62);
        const __m128d z70 = _mm_fnmadd_pd(_ZW5_s, _mm_permute_pd(z64, 0x1), z62);
        const __m128d z28 = _mm_fmadd_pd(_mm_loadu_pd(&twp[104]), z27, _mm_mul_pd(_mm_loadu_pd(&twp[108]), _mm_permute_pd(z27, 0x1)));
        const __m128d z42 = _mm_sub_pd(z12, z28);
        const __m128d z43 = _mm_add_pd(z12, z28);
        const __m128d z47 = _mm_fmadd_pd(_ZW5_s, _mm_permute_pd(z42, 0x1), z40);
        const __m128d z48 = _mm_fnmadd_pd(_ZW5_s, _mm_permute_pd(z42, 0x1), z40);
        const __m128d z44 = _mm_sub_pd(z41, z43);
        const __m128d z58 = _mm_xor_pd(_mm_permute_pd(z47, 0x1), _M_IM_n);
        const __m128d z45 = _mm_add_pd(z41, z43);
        const __m128d z52 = _mm_fnmadd_pd(_ZW5_s, _mm_permute_pd(z48, 0x1), z48);
        const __m128d z59 = _mm_sub_pd(z58, z47);
        const __m128d z49 = _mm_sub_pd(z36, z45);
        const __m128d z50 = _mm_add_pd(z36, z45);
        const __m128d z53 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z52, z39);
        const __m128d z54 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z52, z39);
        const __m128d z56 = _mm_fmadd_pd(_ZW5_s, _mm_permute_pd(z44, 0x1), z35);
        const __m128d z57 = _mm_fnmadd_pd(_ZW5_s, _mm_permute_pd(z44, 0x1), z35);
        const __m128d z60 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z59, z38);
        const __m128d z61 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z59, z38);
        const __m128d z30 = _mm_fmadd_pd(_mm_loadu_pd(&twp[112]), z29, _mm_mul_pd(_mm_loadu_pd(&twp[116]), _mm_permute_pd(z29, 0x1)));
        const __m128d z73 = _mm_sub_pd(z14, z30);
        const __m128d z74 = _mm_add_pd(z14, z30);
        const __m128d z75 = _mm_sub_pd(z72, z74);
        const __m128d z78 = _mm_fmadd_pd(_ZW5_s, _mm_permute_pd(z73, 0x1), z71);
        const __m128d z79 = _mm_fnmadd_pd(_ZW5_s, _mm_permute_pd(z73, 0x1), z71);
        const __m128d z89 = _mm_xor_pd(_mm_permute_pd(z78, 0x1), _M_IM_n);
        const __m128d z76 = _mm_add_pd(z72, z74);
        const __m128d z83 = _mm_fnmadd_pd(_ZW5_s, _mm_permute_pd(z79, 0x1), z79);
        const __m128d z87 = _mm_fmadd_pd(_ZW5_s, _mm_permute_pd(z75, 0x1), z66);
        const __m128d z88 = _mm_fnmadd_pd(_ZW5_s, _mm_permute_pd(z75, 0x1), z66);
        const __m128d z90 = _mm_sub_pd(z89, z78);
        const __m128d z80 = _mm_sub_pd(z67, z76);
        const __m128d z84 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z83, z70);
        const __m128d z85 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z83, z70);
        const __m128d z91 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z90, z69);
        const __m128d z92 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z90, z69);
        const __m128d z111 = _mm_xor_pd(_mm_permute_pd(z87, 0x1), _M_IM_n);
        const __m128d z81 = _mm_add_pd(z67, z76);
        const __m128d z93 = _mm_sub_pd(z50, z81);
        const __m128d z94 = _mm_add_pd(z50, z81);
        const __m128d z95 = _mm_fmadd_pd(_ZW6_c, z85, _mm_mul_pd(_ZW6_s, _mm_permute_pd(z85, 0x1)));
        const __m128d z96 = _mm_sub_pd(z54, z95);
        const __m128d z97 = _mm_add_pd(z54, z95);
        const __m128d z102 = _mm_fmadd_pd(_ZW7_c, z92, _mm_mul_pd(_ZW7_s, _mm_permute_pd(z92, 0x1)));
        const __m128d z103 = _mm_sub_pd(z61, z102);
        const __m128d z104 = _mm_add_pd(z61, z102);
        const __m128d z106 = _mm_fmadd_pd(_ZW5_s, _mm_permute_pd(z80, 0x1), z49);
        const __m128d z107 = _mm_fnmadd_pd(_ZW5_s, _mm_permute_pd(z80, 0x1), z49);
        const __m128d z108 = _mm_fmadd_pd(_ZW8_c, z84, _mm_mul_pd(_ZW8_s, _mm_permute_pd(z84, 0x1)));
        const __m128d z109 = _mm_sub_pd(z53, z108);
        const __m128d z110 = _mm_add_pd(z53, z108);
        const __m128d z115 = _mm_fmadd_pd(_ZW9_c, z91, _mm_mul_pd(_ZW9_s, _mm_permute_pd(z91, 0x1)));
        const __m128d z116 = _mm_sub_pd(z60, z115);
        const __m128d z117 = _mm_add_pd(z60, z115);
        const __m128d z99 = _mm_fnmadd_pd(_ZW5_s, _mm_permute_pd(z88, 0x1), z88);
        const __m128d z100 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z99, z57);
        const __m128d z101 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z99, z57);
        const __m128d z112 = _mm_sub_pd(z111, z87);
        const __m128d z113 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z112, z56);
        const __m128d z114 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z112, z56);
        _mm_storeu_pd(&zout[2*((size_t)0*OLs + k)], z94);
        _mm_storeu_pd(&zout[2*((size_t)1*OLs + k)], z97);
        _mm_storeu_pd(&zout[2*((size_t)2*OLs + k)], z101);
        _mm_storeu_pd(&zout[2*((size_t)3*OLs + k)], z104);
        _mm_storeu_pd(&zout[2*((size_t)4*OLs + k)], z107);
        _mm_storeu_pd(&zout[2*((size_t)5*OLs + k)], z110);
        _mm_storeu_pd(&zout[2*((size_t)6*OLs + k)], z114);
        _mm_storeu_pd(&zout[2*((size_t)7*OLs + k)], z117);
        _mm_storeu_pd(&zout[2*((size_t)8*OLs + k)], z93);
        _mm_storeu_pd(&zout[2*((size_t)9*OLs + k)], z96);
        _mm_storeu_pd(&zout[2*((size_t)10*OLs + k)], z100);
        _mm_storeu_pd(&zout[2*((size_t)11*OLs + k)], z103);
        _mm_storeu_pd(&zout[2*((size_t)12*OLs + k)], z106);
        _mm_storeu_pd(&zout[2*((size_t)13*OLs + k)], z109);
        _mm_storeu_pd(&zout[2*((size_t)14*OLs + k)], z113);
        _mm_storeu_pd(&zout[2*((size_t)15*OLs + k)], z116);
    }
}
