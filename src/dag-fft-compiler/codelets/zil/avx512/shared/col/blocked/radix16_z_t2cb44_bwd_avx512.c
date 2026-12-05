/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix16_z_t2cb44_bwd_avx512 - one backward stage of radix 16, in place, with one twiddle for
 * each leg and group.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   One call is one stage, in place, over OGs groups that stand Gs apart. For group d the 16 legs
 *   start at zin + 2*(l*Ls + d*Gs), l = 0..15, and `count` is the number of adjacent columns of a
 *   group. Leg l, for l = 1..15, is multiplied by its twiddle, and then the backward DFT of the
 *   legs is taken. Output p goes to the place of leg p. The backward DFT is not normalized. A
 *   column chain of a 2D plan passes the digits of its stage as the groups, with Gs the distance
 *   between two rows; the flat chain passes its blocks.
 *   tw_re holds, for each group d and each leg 1..15, one record [c, s] of two doubles: the
 *   twiddle c + i s, which the kernel broadcasts to all the columns. The caller builds the table,
 *   conjugated, and runs the stages of a chain in reverse. tw_im is not used.
 *   Any count of at least 1, for each group. The main loop takes 4 columns for each iteration;
 *   what it leaves: three columns in one masked 512-bit pass; otherwise two in one 256-bit pass,
 *   and then one in a 128-bit pass.
 *   Blocked, 4 x 4: the kernel takes its transform in two passes inside itself. Pass 1 runs 4
 *   transforms of 4 points, each on the legs of one residue modulo 4, and parks their results in
 *   the array S[] on its stack; pass 2 runs the 4 transforms of 4 points across them, and stores.
 *   A pass holds at most 4 values, where a body of one pass holds 16 and the compiler moves the
 *   excess to and from the stack.
 *
 * Figures, one iteration of the main loop: 4 columns
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             110: 46 add/sub, 23 mul, 41 fused multiply-add, 0 sign flips
 *   shuffles               41
 *   loads / stores         32 / 32, and 30 broadcasts of a scalar
 *   values alive at once   5 at most, in the order written
 *   stack, GCC 16.2 -O3    1 store, 1 read (whole function, widest registers, S[] included)
 *
 * Made by
 *   gen_radix.exe 16 --cil-t2c --cil-blocked --cil-split 4.4 --cil-form-tag --cil-bwd --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m512d _M_RE = { -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0 };  /* negate re lanes: x*(+i) */
static const __m128d _M_RE_n = { -0.0, 0.0 };  /* tail twin */
static const __m256d _M_RE_y = { -0.0, 0.0, -0.0, 0.0 };  /* ymm tail twin */
static const __m512d _ZW0_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW0_s = { -1, 1, -1, 1, -1, 1, -1, 1 };
static const __m512d _ZW1_c = { 0.92387953251128674, 0.92387953251128674, 0.92387953251128674, 0.92387953251128674, 0.92387953251128674, 0.92387953251128674, 0.92387953251128674, 0.92387953251128674 };
static const __m512d _ZW1_s = { -0.38268343236508978, 0.38268343236508978, -0.38268343236508978, 0.38268343236508978, -0.38268343236508978, 0.38268343236508978, -0.38268343236508978, 0.38268343236508978 };
static const __m256d _ZW10_c = { -0.92387953251128674, -0.92387953251128674, -0.92387953251128674, -0.92387953251128674 };
static const __m256d _ZW10_s = { -0.38268343236508989, 0.38268343236508989, -0.38268343236508989, 0.38268343236508989 };
static const __m128d _ZW11_c = { 1, 1 };
static const __m128d _ZW11_s = { -1, 1 };
static const __m128d _ZW12_c = { 0.92387953251128674, 0.92387953251128674 };
static const __m128d _ZW12_s = { -0.38268343236508978, 0.38268343236508978 };
static const __m128d _ZW13_c = { 0.38268343236508984, 0.38268343236508984 };
static const __m128d _ZW13_s = { -0.92387953251128674, 0.92387953251128674 };
static const __m128d _ZW14_c = { -0.38268343236508973, -0.38268343236508973 };
static const __m128d _ZW14_s = { -0.92387953251128674, 0.92387953251128674 };
static const __m128d _ZW15_c = { -0.92387953251128674, -0.92387953251128674 };
static const __m128d _ZW15_s = { -0.38268343236508989, 0.38268343236508989 };
static const __m512d _ZW16_c = { -0.38268343236508973, -0.38268343236508973, -0.38268343236508973, -0.38268343236508973, -0.38268343236508973, -0.38268343236508973, -0.38268343236508973, -0.38268343236508973 };
static const __m512d _ZW16_s = { -0.92387953251128674, 0.92387953251128674, -0.92387953251128674, 0.92387953251128674, -0.92387953251128674, 0.92387953251128674, -0.92387953251128674, 0.92387953251128674 };
static const __m512d _ZW17_c = { -0.92387953251128674, -0.92387953251128674, -0.92387953251128674, -0.92387953251128674, -0.92387953251128674, -0.92387953251128674, -0.92387953251128674, -0.92387953251128674 };
static const __m512d _ZW17_s = { -0.38268343236508989, 0.38268343236508989, -0.38268343236508989, 0.38268343236508989, -0.38268343236508989, 0.38268343236508989, -0.38268343236508989, 0.38268343236508989 };
static const __m512d _ZW2_c = { 0.70710678118654757, 0.70710678118654757, 0.70710678118654757, 0.70710678118654757, 0.70710678118654757, 0.70710678118654757, 0.70710678118654757, 0.70710678118654757 };
static const __m512d _ZW2_s = { -0.70710678118654746, 0.70710678118654746, -0.70710678118654746, 0.70710678118654746, -0.70710678118654746, 0.70710678118654746, -0.70710678118654746, 0.70710678118654746 };
static const __m512d _ZW3_c = { 0.38268343236508984, 0.38268343236508984, 0.38268343236508984, 0.38268343236508984, 0.38268343236508984, 0.38268343236508984, 0.38268343236508984, 0.38268343236508984 };
static const __m512d _ZW3_s = { -0.92387953251128674, 0.92387953251128674, -0.92387953251128674, 0.92387953251128674, -0.92387953251128674, 0.92387953251128674, -0.92387953251128674, 0.92387953251128674 };
static const __m512d _ZW4_c = { -0.70710678118654746, -0.70710678118654746, -0.70710678118654746, -0.70710678118654746, -0.70710678118654746, -0.70710678118654746, -0.70710678118654746, -0.70710678118654746 };
static const __m512d _ZW4_s = { -0.70710678118654757, 0.70710678118654757, -0.70710678118654757, 0.70710678118654757, -0.70710678118654757, 0.70710678118654757, -0.70710678118654757, 0.70710678118654757 };
static const __m512d _ZW5_c = { -0.92387953251128685, -0.92387953251128685, -0.92387953251128685, -0.92387953251128685, -0.92387953251128685, -0.92387953251128685, -0.92387953251128685, -0.92387953251128685 };
static const __m512d _ZW5_s = { 0.38268343236508967, -0.38268343236508967, 0.38268343236508967, -0.38268343236508967, 0.38268343236508967, -0.38268343236508967, 0.38268343236508967, -0.38268343236508967 };
static const __m256d _ZW6_c = { 1, 1, 1, 1 };
static const __m256d _ZW6_s = { -1, 1, -1, 1 };
static const __m256d _ZW7_c = { 0.92387953251128674, 0.92387953251128674, 0.92387953251128674, 0.92387953251128674 };
static const __m256d _ZW7_s = { -0.38268343236508978, 0.38268343236508978, -0.38268343236508978, 0.38268343236508978 };
static const __m256d _ZW8_c = { 0.38268343236508984, 0.38268343236508984, 0.38268343236508984, 0.38268343236508984 };
static const __m256d _ZW8_s = { -0.92387953251128674, 0.92387953251128674, -0.92387953251128674, 0.92387953251128674 };
static const __m256d _ZW9_c = { -0.38268343236508973, -0.38268343236508973, -0.38268343236508973, -0.38268343236508973 };
static const __m256d _ZW9_s = { -0.92387953251128674, 0.92387953251128674, -0.92387953251128674, 0.92387953251128674 };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix16_z_t2cb44_bwd_avx512(
    const double *            zin,
    const double *            zin_unused,
    double       *            zout,
    double       *            zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im;
    double S[128];  /* half-DFT spill: function-scope, L1-hot across iterations */
    const double *twp = tw_re;
    for (size_t d = 0; d < OGs; d++) {
    size_t k = 0;
    for (; k + 4 <= count; k += 4) {
        { /* PASS 1.0: legs {a*4+0} -> S[0..3] */
        const __m512d z0 = _mm512_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m512d z1 = _mm512_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m512d z2 = _mm512_loadu_pd(&zin[2*((size_t)8*Ls + k)]);
        const __m512d z3 = _mm512_loadu_pd(&zin[2*((size_t)12*Ls + k)]);
        const __m512d z4 = _mm512_fmaddsub_pd(z1, _mm512_set1_pd(twp[6]), _mm512_mul_pd(_mm512_set1_pd(twp[7]), _mm512_permute_pd(z1, 0x55)));
        const __m512d z5 = _mm512_fmaddsub_pd(z2, _mm512_set1_pd(twp[14]), _mm512_mul_pd(_mm512_set1_pd(twp[15]), _mm512_permute_pd(z2, 0x55)));
        const __m512d z7 = _mm512_sub_pd(z0, z5);
        const __m512d z8 = _mm512_add_pd(z0, z5);
        const __m512d z6 = _mm512_fmaddsub_pd(z3, _mm512_set1_pd(twp[22]), _mm512_mul_pd(_mm512_set1_pd(twp[23]), _mm512_permute_pd(z3, 0x55)));
        const __m512d z9 = _mm512_sub_pd(z4, z6);
        const __m512d z10 = _mm512_add_pd(z4, z6);
        const __m512d z11 = _mm512_sub_pd(z8, z10);
        const __m512d z12 = _mm512_add_pd(z8, z10);
        const __m512d z14 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z9, 0x55), z7);
        const __m512d z15 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z9, 0x55), z7);
        _mm512_storeu_pd(&S[0], z12);
        _mm512_storeu_pd(&S[8], z15);
        _mm512_storeu_pd(&S[16], z11);
        _mm512_storeu_pd(&S[24], z14);
        }
        { /* PASS 1.1: legs {a*4+1} -> S[4..7] */
        const __m512d z0 = _mm512_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m512d z1 = _mm512_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m512d z2 = _mm512_loadu_pd(&zin[2*((size_t)9*Ls + k)]);
        const __m512d z3 = _mm512_loadu_pd(&zin[2*((size_t)13*Ls + k)]);
        const __m512d z4 = _mm512_fmaddsub_pd(z0, _mm512_set1_pd(twp[0]), _mm512_mul_pd(_mm512_set1_pd(twp[1]), _mm512_permute_pd(z0, 0x55)));
        const __m512d z5 = _mm512_fmaddsub_pd(z1, _mm512_set1_pd(twp[8]), _mm512_mul_pd(_mm512_set1_pd(twp[9]), _mm512_permute_pd(z1, 0x55)));
        const __m512d z6 = _mm512_fmaddsub_pd(z2, _mm512_set1_pd(twp[16]), _mm512_mul_pd(_mm512_set1_pd(twp[17]), _mm512_permute_pd(z2, 0x55)));
        const __m512d z8 = _mm512_sub_pd(z4, z6);
        const __m512d z9 = _mm512_add_pd(z4, z6);
        const __m512d z7 = _mm512_fmaddsub_pd(z3, _mm512_set1_pd(twp[24]), _mm512_mul_pd(_mm512_set1_pd(twp[25]), _mm512_permute_pd(z3, 0x55)));
        const __m512d z10 = _mm512_sub_pd(z5, z7);
        const __m512d z11 = _mm512_add_pd(z5, z7);
        const __m512d z12 = _mm512_sub_pd(z9, z11);
        const __m512d z13 = _mm512_add_pd(z9, z11);
        const __m512d z15 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z10, 0x55), z8);
        const __m512d z16 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z10, 0x55), z8);
        _mm512_storeu_pd(&S[32], z13);
        _mm512_storeu_pd(&S[40], z16);
        _mm512_storeu_pd(&S[48], z12);
        _mm512_storeu_pd(&S[56], z15);
        }
        { /* PASS 1.2: legs {a*4+2} -> S[8..11] */
        const __m512d z0 = _mm512_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m512d z1 = _mm512_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m512d z2 = _mm512_loadu_pd(&zin[2*((size_t)10*Ls + k)]);
        const __m512d z3 = _mm512_loadu_pd(&zin[2*((size_t)14*Ls + k)]);
        const __m512d z4 = _mm512_fmaddsub_pd(z0, _mm512_set1_pd(twp[2]), _mm512_mul_pd(_mm512_set1_pd(twp[3]), _mm512_permute_pd(z0, 0x55)));
        const __m512d z5 = _mm512_fmaddsub_pd(z1, _mm512_set1_pd(twp[10]), _mm512_mul_pd(_mm512_set1_pd(twp[11]), _mm512_permute_pd(z1, 0x55)));
        const __m512d z6 = _mm512_fmaddsub_pd(z2, _mm512_set1_pd(twp[18]), _mm512_mul_pd(_mm512_set1_pd(twp[19]), _mm512_permute_pd(z2, 0x55)));
        const __m512d z8 = _mm512_sub_pd(z4, z6);
        const __m512d z9 = _mm512_add_pd(z4, z6);
        const __m512d z7 = _mm512_fmaddsub_pd(z3, _mm512_set1_pd(twp[26]), _mm512_mul_pd(_mm512_set1_pd(twp[27]), _mm512_permute_pd(z3, 0x55)));
        const __m512d z10 = _mm512_sub_pd(z5, z7);
        const __m512d z11 = _mm512_add_pd(z5, z7);
        const __m512d z12 = _mm512_sub_pd(z9, z11);
        const __m512d z13 = _mm512_add_pd(z9, z11);
        const __m512d z15 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z10, 0x55), z8);
        const __m512d z16 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z10, 0x55), z8);
        _mm512_storeu_pd(&S[64], z13);
        _mm512_storeu_pd(&S[72], z16);
        _mm512_storeu_pd(&S[80], z12);
        _mm512_storeu_pd(&S[88], z15);
        }
        { /* PASS 1.3: legs {a*4+3} -> S[12..15] */
        const __m512d z0 = _mm512_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m512d z1 = _mm512_loadu_pd(&zin[2*((size_t)7*Ls + k)]);
        const __m512d z2 = _mm512_loadu_pd(&zin[2*((size_t)11*Ls + k)]);
        const __m512d z3 = _mm512_loadu_pd(&zin[2*((size_t)15*Ls + k)]);
        const __m512d z4 = _mm512_fmaddsub_pd(z0, _mm512_set1_pd(twp[4]), _mm512_mul_pd(_mm512_set1_pd(twp[5]), _mm512_permute_pd(z0, 0x55)));
        const __m512d z5 = _mm512_fmaddsub_pd(z1, _mm512_set1_pd(twp[12]), _mm512_mul_pd(_mm512_set1_pd(twp[13]), _mm512_permute_pd(z1, 0x55)));
        const __m512d z6 = _mm512_fmaddsub_pd(z2, _mm512_set1_pd(twp[20]), _mm512_mul_pd(_mm512_set1_pd(twp[21]), _mm512_permute_pd(z2, 0x55)));
        const __m512d z8 = _mm512_sub_pd(z4, z6);
        const __m512d z9 = _mm512_add_pd(z4, z6);
        const __m512d z7 = _mm512_fmaddsub_pd(z3, _mm512_set1_pd(twp[28]), _mm512_mul_pd(_mm512_set1_pd(twp[29]), _mm512_permute_pd(z3, 0x55)));
        const __m512d z10 = _mm512_sub_pd(z5, z7);
        const __m512d z11 = _mm512_add_pd(z5, z7);
        const __m512d z12 = _mm512_sub_pd(z9, z11);
        const __m512d z13 = _mm512_add_pd(z9, z11);
        const __m512d z15 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z10, 0x55), z8);
        const __m512d z16 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z10, 0x55), z8);
        _mm512_storeu_pd(&S[96], z13);
        _mm512_storeu_pd(&S[104], z16);
        _mm512_storeu_pd(&S[112], z12);
        _mm512_storeu_pd(&S[120], z15);
        }
        { /* PASS 2.0: S[i*4+0] -> X[0 + 4*k2] */
        const __m512d z0 = _mm512_loadu_pd(&S[0]);
        const __m512d z1 = _mm512_loadu_pd(&S[32]);
        const __m512d z2 = _mm512_loadu_pd(&S[64]);
        const __m512d z3 = _mm512_loadu_pd(&S[96]);
        const __m512d z4 = _mm512_sub_pd(z0, z2);
        const __m512d z5 = _mm512_add_pd(z0, z2);
        const __m512d z6 = _mm512_sub_pd(z1, z3);
        const __m512d z7 = _mm512_add_pd(z1, z3);
        const __m512d z8 = _mm512_sub_pd(z5, z7);
        const __m512d z9 = _mm512_add_pd(z5, z7);
        const __m512d z11 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z6, 0x55), z4);
        const __m512d z12 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z6, 0x55), z4);
        _mm512_storeu_pd(&zout[2*((size_t)0*OLs + k)], z9);
        _mm512_storeu_pd(&zout[2*((size_t)4*OLs + k)], z12);
        _mm512_storeu_pd(&zout[2*((size_t)8*OLs + k)], z8);
        _mm512_storeu_pd(&zout[2*((size_t)12*OLs + k)], z11);
        }
        { /* PASS 2.1: S[i*4+1] -> X[1 + 4*k2] */
        const __m512d z0 = _mm512_loadu_pd(&S[8]);
        const __m512d z1 = _mm512_loadu_pd(&S[40]);
        const __m512d z2 = _mm512_loadu_pd(&S[72]);
        const __m512d z3 = _mm512_loadu_pd(&S[104]);
        const __m512d z4 = _mm512_fmadd_pd(_ZW1_c, z1, _mm512_mul_pd(_ZW1_s, _mm512_permute_pd(z1, 0x55)));
        const __m512d z5 = _mm512_fmadd_pd(_ZW2_c, z2, _mm512_mul_pd(_ZW2_s, _mm512_permute_pd(z2, 0x55)));
        const __m512d z7 = _mm512_sub_pd(z0, z5);
        const __m512d z8 = _mm512_add_pd(z0, z5);
        const __m512d z6 = _mm512_fmadd_pd(_ZW3_c, z3, _mm512_mul_pd(_ZW3_s, _mm512_permute_pd(z3, 0x55)));
        const __m512d z9 = _mm512_sub_pd(z4, z6);
        const __m512d z10 = _mm512_add_pd(z4, z6);
        const __m512d z11 = _mm512_sub_pd(z8, z10);
        const __m512d z12 = _mm512_add_pd(z8, z10);
        const __m512d z14 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z9, 0x55), z7);
        const __m512d z15 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z9, 0x55), z7);
        _mm512_storeu_pd(&zout[2*((size_t)1*OLs + k)], z12);
        _mm512_storeu_pd(&zout[2*((size_t)5*OLs + k)], z15);
        _mm512_storeu_pd(&zout[2*((size_t)9*OLs + k)], z11);
        _mm512_storeu_pd(&zout[2*((size_t)13*OLs + k)], z14);
        }
        { /* PASS 2.2: S[i*4+2] -> X[2 + 4*k2] */
        const __m512d z0 = _mm512_loadu_pd(&S[16]);
        const __m512d z1 = _mm512_loadu_pd(&S[48]);
        const __m512d z2 = _mm512_loadu_pd(&S[80]);
        const __m512d z3 = _mm512_loadu_pd(&S[112]);
        const __m512d z4 = _mm512_fmadd_pd(_ZW2_c, z1, _mm512_mul_pd(_ZW2_s, _mm512_permute_pd(z1, 0x55)));
        const __m512d z7 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z2, 0x55), z0);
        const __m512d z8 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z2, 0x55), z0);
        const __m512d z6 = _mm512_fmadd_pd(_ZW4_c, z3, _mm512_mul_pd(_ZW4_s, _mm512_permute_pd(z3, 0x55)));
        const __m512d z9 = _mm512_sub_pd(z4, z6);
        const __m512d z10 = _mm512_add_pd(z4, z6);
        const __m512d z11 = _mm512_sub_pd(z8, z10);
        const __m512d z12 = _mm512_add_pd(z8, z10);
        const __m512d z14 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z9, 0x55), z7);
        const __m512d z15 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z9, 0x55), z7);
        _mm512_storeu_pd(&zout[2*((size_t)2*OLs + k)], z12);
        _mm512_storeu_pd(&zout[2*((size_t)6*OLs + k)], z15);
        _mm512_storeu_pd(&zout[2*((size_t)10*OLs + k)], z11);
        _mm512_storeu_pd(&zout[2*((size_t)14*OLs + k)], z14);
        }
        { /* PASS 2.3: S[i*4+3] -> X[3 + 4*k2] */
        const __m512d z0 = _mm512_loadu_pd(&S[24]);
        const __m512d z1 = _mm512_loadu_pd(&S[56]);
        const __m512d z2 = _mm512_loadu_pd(&S[88]);
        const __m512d z3 = _mm512_loadu_pd(&S[120]);
        const __m512d z4 = _mm512_fmadd_pd(_ZW3_c, z1, _mm512_mul_pd(_ZW3_s, _mm512_permute_pd(z1, 0x55)));
        const __m512d z5 = _mm512_fmadd_pd(_ZW4_c, z2, _mm512_mul_pd(_ZW4_s, _mm512_permute_pd(z2, 0x55)));
        const __m512d z7 = _mm512_sub_pd(z0, z5);
        const __m512d z8 = _mm512_add_pd(z0, z5);
        const __m512d z6 = _mm512_fmadd_pd(_ZW5_c, z3, _mm512_mul_pd(_ZW5_s, _mm512_permute_pd(z3, 0x55)));
        const __m512d z9 = _mm512_sub_pd(z4, z6);
        const __m512d z10 = _mm512_add_pd(z4, z6);
        const __m512d z11 = _mm512_sub_pd(z8, z10);
        const __m512d z12 = _mm512_add_pd(z8, z10);
        const __m512d z14 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z9, 0x55), z7);
        const __m512d z15 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z9, 0x55), z7);
        _mm512_storeu_pd(&zout[2*((size_t)3*OLs + k)], z12);
        _mm512_storeu_pd(&zout[2*((size_t)7*OLs + k)], z15);
        _mm512_storeu_pd(&zout[2*((size_t)11*OLs + k)], z11);
        _mm512_storeu_pd(&zout[2*((size_t)15*OLs + k)], z14);
        }
    }
    if (count - k == 3) {  /* 3 leftover complex: ONE k-masked zmm pass (policy.h L10) */
        const __mmask8 _tm = (__mmask8)((1u << (2u * (unsigned)(count - k))) - 1u);
        const __m512d z0 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)0*Ls + k)]);
        const __m512d z1 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)1*Ls + k)]);
        const __m512d z3 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)2*Ls + k)]);
        const __m512d z5 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)3*Ls + k)]);
        const __m512d z7 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)4*Ls + k)]);
        const __m512d z9 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)5*Ls + k)]);
        const __m512d z11 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)6*Ls + k)]);
        const __m512d z13 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)7*Ls + k)]);
        const __m512d z15 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)8*Ls + k)]);
        const __m512d z17 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)9*Ls + k)]);
        const __m512d z19 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)10*Ls + k)]);
        const __m512d z21 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)11*Ls + k)]);
        const __m512d z23 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)12*Ls + k)]);
        const __m512d z25 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)13*Ls + k)]);
        const __m512d z27 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)14*Ls + k)]);
        const __m512d z29 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)15*Ls + k)]);
        const __m512d z2 = _mm512_fmaddsub_pd(z1, _mm512_set1_pd(twp[0]), _mm512_mul_pd(_mm512_set1_pd(twp[1]), _mm512_permute_pd(z1, 0x55)));
        const __m512d z4 = _mm512_fmaddsub_pd(z3, _mm512_set1_pd(twp[2]), _mm512_mul_pd(_mm512_set1_pd(twp[3]), _mm512_permute_pd(z3, 0x55)));
        const __m512d z6 = _mm512_fmaddsub_pd(z5, _mm512_set1_pd(twp[4]), _mm512_mul_pd(_mm512_set1_pd(twp[5]), _mm512_permute_pd(z5, 0x55)));
        const __m512d z8 = _mm512_fmaddsub_pd(z7, _mm512_set1_pd(twp[6]), _mm512_mul_pd(_mm512_set1_pd(twp[7]), _mm512_permute_pd(z7, 0x55)));
        const __m512d z10 = _mm512_fmaddsub_pd(z9, _mm512_set1_pd(twp[8]), _mm512_mul_pd(_mm512_set1_pd(twp[9]), _mm512_permute_pd(z9, 0x55)));
        const __m512d z12 = _mm512_fmaddsub_pd(z11, _mm512_set1_pd(twp[10]), _mm512_mul_pd(_mm512_set1_pd(twp[11]), _mm512_permute_pd(z11, 0x55)));
        const __m512d z14 = _mm512_fmaddsub_pd(z13, _mm512_set1_pd(twp[12]), _mm512_mul_pd(_mm512_set1_pd(twp[13]), _mm512_permute_pd(z13, 0x55)));
        const __m512d z16 = _mm512_fmaddsub_pd(z15, _mm512_set1_pd(twp[14]), _mm512_mul_pd(_mm512_set1_pd(twp[15]), _mm512_permute_pd(z15, 0x55)));
        const __m512d z31 = _mm512_sub_pd(z0, z16);
        const __m512d z32 = _mm512_add_pd(z0, z16);
        const __m512d z18 = _mm512_fmaddsub_pd(z17, _mm512_set1_pd(twp[16]), _mm512_mul_pd(_mm512_set1_pd(twp[17]), _mm512_permute_pd(z17, 0x55)));
        const __m512d z63 = _mm512_add_pd(z2, z18);
        const __m512d z62 = _mm512_sub_pd(z2, z18);
        const __m512d z20 = _mm512_fmaddsub_pd(z19, _mm512_set1_pd(twp[18]), _mm512_mul_pd(_mm512_set1_pd(twp[19]), _mm512_permute_pd(z19, 0x55)));
        const __m512d z40 = _mm512_sub_pd(z4, z20);
        const __m512d z41 = _mm512_add_pd(z4, z20);
        const __m512d z22 = _mm512_fmaddsub_pd(z21, _mm512_set1_pd(twp[20]), _mm512_mul_pd(_mm512_set1_pd(twp[21]), _mm512_permute_pd(z21, 0x55)));
        const __m512d z71 = _mm512_sub_pd(z6, z22);
        const __m512d z72 = _mm512_add_pd(z6, z22);
        const __m512d z24 = _mm512_fmaddsub_pd(z23, _mm512_set1_pd(twp[22]), _mm512_mul_pd(_mm512_set1_pd(twp[23]), _mm512_permute_pd(z23, 0x55)));
        const __m512d z33 = _mm512_sub_pd(z8, z24);
        const __m512d z34 = _mm512_add_pd(z8, z24);
        const __m512d z35 = _mm512_sub_pd(z32, z34);
        const __m512d z36 = _mm512_add_pd(z32, z34);
        const __m512d z38 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z33, 0x55), z31);
        const __m512d z39 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z33, 0x55), z31);
        const __m512d z26 = _mm512_fmaddsub_pd(z25, _mm512_set1_pd(twp[24]), _mm512_mul_pd(_mm512_set1_pd(twp[25]), _mm512_permute_pd(z25, 0x55)));
        const __m512d z64 = _mm512_sub_pd(z10, z26);
        const __m512d z65 = _mm512_add_pd(z10, z26);
        const __m512d z66 = _mm512_sub_pd(z63, z65);
        const __m512d z67 = _mm512_add_pd(z63, z65);
        const __m512d z69 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z64, 0x55), z62);
        const __m512d z70 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z64, 0x55), z62);
        const __m512d z28 = _mm512_fmaddsub_pd(z27, _mm512_set1_pd(twp[26]), _mm512_mul_pd(_mm512_set1_pd(twp[27]), _mm512_permute_pd(z27, 0x55)));
        const __m512d z42 = _mm512_sub_pd(z12, z28);
        const __m512d z43 = _mm512_add_pd(z12, z28);
        const __m512d z47 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z42, 0x55), z40);
        const __m512d z48 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z42, 0x55), z40);
        const __m512d z44 = _mm512_sub_pd(z41, z43);
        const __m512d z58 = _mm512_xor_pd(_mm512_permute_pd(z47, 0x55), _M_RE);
        const __m512d z45 = _mm512_add_pd(z41, z43);
        const __m512d z52 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z48, 0x55), z48);
        const __m512d z59 = _mm512_sub_pd(z58, z47);
        const __m512d z49 = _mm512_sub_pd(z36, z45);
        const __m512d z50 = _mm512_add_pd(z36, z45);
        const __m512d z53 = _mm512_fnmadd_pd(_mm512_set1_pd(0.70710678118654757), z52, z39);
        const __m512d z54 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654757), z52, z39);
        const __m512d z56 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z44, 0x55), z35);
        const __m512d z57 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z44, 0x55), z35);
        const __m512d z60 = _mm512_fnmadd_pd(_mm512_set1_pd(0.70710678118654757), z59, z38);
        const __m512d z61 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654757), z59, z38);
        const __m512d z30 = _mm512_fmaddsub_pd(z29, _mm512_set1_pd(twp[28]), _mm512_mul_pd(_mm512_set1_pd(twp[29]), _mm512_permute_pd(z29, 0x55)));
        const __m512d z73 = _mm512_sub_pd(z14, z30);
        const __m512d z74 = _mm512_add_pd(z14, z30);
        const __m512d z75 = _mm512_sub_pd(z72, z74);
        const __m512d z78 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z73, 0x55), z71);
        const __m512d z79 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z73, 0x55), z71);
        const __m512d z89 = _mm512_xor_pd(_mm512_permute_pd(z78, 0x55), _M_RE);
        const __m512d z76 = _mm512_add_pd(z72, z74);
        const __m512d z83 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z79, 0x55), z79);
        const __m512d z87 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z75, 0x55), z66);
        const __m512d z88 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z75, 0x55), z66);
        const __m512d z90 = _mm512_sub_pd(z89, z78);
        const __m512d z80 = _mm512_sub_pd(z67, z76);
        const __m512d z84 = _mm512_fnmadd_pd(_mm512_set1_pd(0.70710678118654757), z83, z70);
        const __m512d z85 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654757), z83, z70);
        const __m512d z91 = _mm512_fnmadd_pd(_mm512_set1_pd(0.70710678118654757), z90, z69);
        const __m512d z92 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654757), z90, z69);
        const __m512d z111 = _mm512_xor_pd(_mm512_permute_pd(z87, 0x55), _M_RE);
        const __m512d z81 = _mm512_add_pd(z67, z76);
        const __m512d z93 = _mm512_sub_pd(z50, z81);
        const __m512d z94 = _mm512_add_pd(z50, z81);
        const __m512d z95 = _mm512_fmadd_pd(_ZW1_c, z85, _mm512_mul_pd(_ZW1_s, _mm512_permute_pd(z85, 0x55)));
        const __m512d z96 = _mm512_sub_pd(z54, z95);
        const __m512d z97 = _mm512_add_pd(z54, z95);
        const __m512d z102 = _mm512_fmadd_pd(_ZW3_c, z92, _mm512_mul_pd(_ZW3_s, _mm512_permute_pd(z92, 0x55)));
        const __m512d z103 = _mm512_sub_pd(z61, z102);
        const __m512d z104 = _mm512_add_pd(z61, z102);
        const __m512d z106 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z80, 0x55), z49);
        const __m512d z107 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z80, 0x55), z49);
        const __m512d z108 = _mm512_fmadd_pd(_ZW16_c, z84, _mm512_mul_pd(_ZW16_s, _mm512_permute_pd(z84, 0x55)));
        const __m512d z109 = _mm512_sub_pd(z53, z108);
        const __m512d z110 = _mm512_add_pd(z53, z108);
        const __m512d z115 = _mm512_fmadd_pd(_ZW17_c, z91, _mm512_mul_pd(_ZW17_s, _mm512_permute_pd(z91, 0x55)));
        const __m512d z116 = _mm512_sub_pd(z60, z115);
        const __m512d z117 = _mm512_add_pd(z60, z115);
        const __m512d z99 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z88, 0x55), z88);
        const __m512d z100 = _mm512_fnmadd_pd(_mm512_set1_pd(0.70710678118654757), z99, z57);
        const __m512d z101 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654757), z99, z57);
        const __m512d z112 = _mm512_sub_pd(z111, z87);
        const __m512d z113 = _mm512_fnmadd_pd(_mm512_set1_pd(0.70710678118654757), z112, z56);
        const __m512d z114 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654757), z112, z56);
        _mm512_mask_storeu_pd(&zout[2*((size_t)0*OLs + k)], _tm, z94);
        _mm512_mask_storeu_pd(&zout[2*((size_t)1*OLs + k)], _tm, z97);
        _mm512_mask_storeu_pd(&zout[2*((size_t)2*OLs + k)], _tm, z101);
        _mm512_mask_storeu_pd(&zout[2*((size_t)3*OLs + k)], _tm, z104);
        _mm512_mask_storeu_pd(&zout[2*((size_t)4*OLs + k)], _tm, z107);
        _mm512_mask_storeu_pd(&zout[2*((size_t)5*OLs + k)], _tm, z110);
        _mm512_mask_storeu_pd(&zout[2*((size_t)6*OLs + k)], _tm, z114);
        _mm512_mask_storeu_pd(&zout[2*((size_t)7*OLs + k)], _tm, z117);
        _mm512_mask_storeu_pd(&zout[2*((size_t)8*OLs + k)], _tm, z93);
        _mm512_mask_storeu_pd(&zout[2*((size_t)9*OLs + k)], _tm, z96);
        _mm512_mask_storeu_pd(&zout[2*((size_t)10*OLs + k)], _tm, z100);
        _mm512_mask_storeu_pd(&zout[2*((size_t)11*OLs + k)], _tm, z103);
        _mm512_mask_storeu_pd(&zout[2*((size_t)12*OLs + k)], _tm, z106);
        _mm512_mask_storeu_pd(&zout[2*((size_t)13*OLs + k)], _tm, z109);
        _mm512_mask_storeu_pd(&zout[2*((size_t)14*OLs + k)], _tm, z113);
        _mm512_mask_storeu_pd(&zout[2*((size_t)15*OLs + k)], _tm, z116);
        k = count;
    }
    if (k + 2 <= count) {  /* ladder: ymm pass, 2 complex */
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m256d z3 = _mm256_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m256d z5 = _mm256_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m256d z7 = _mm256_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m256d z9 = _mm256_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m256d z11 = _mm256_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m256d z13 = _mm256_loadu_pd(&zin[2*((size_t)7*Ls + k)]);
        const __m256d z15 = _mm256_loadu_pd(&zin[2*((size_t)8*Ls + k)]);
        const __m256d z17 = _mm256_loadu_pd(&zin[2*((size_t)9*Ls + k)]);
        const __m256d z19 = _mm256_loadu_pd(&zin[2*((size_t)10*Ls + k)]);
        const __m256d z21 = _mm256_loadu_pd(&zin[2*((size_t)11*Ls + k)]);
        const __m256d z23 = _mm256_loadu_pd(&zin[2*((size_t)12*Ls + k)]);
        const __m256d z25 = _mm256_loadu_pd(&zin[2*((size_t)13*Ls + k)]);
        const __m256d z27 = _mm256_loadu_pd(&zin[2*((size_t)14*Ls + k)]);
        const __m256d z29 = _mm256_loadu_pd(&zin[2*((size_t)15*Ls + k)]);
        const __m256d z2 = _mm256_fmaddsub_pd(z1, _mm256_set1_pd(twp[0]), _mm256_mul_pd(_mm256_set1_pd(twp[1]), _mm256_permute_pd(z1, 0x5)));
        const __m256d z4 = _mm256_fmaddsub_pd(z3, _mm256_set1_pd(twp[2]), _mm256_mul_pd(_mm256_set1_pd(twp[3]), _mm256_permute_pd(z3, 0x5)));
        const __m256d z6 = _mm256_fmaddsub_pd(z5, _mm256_set1_pd(twp[4]), _mm256_mul_pd(_mm256_set1_pd(twp[5]), _mm256_permute_pd(z5, 0x5)));
        const __m256d z8 = _mm256_fmaddsub_pd(z7, _mm256_set1_pd(twp[6]), _mm256_mul_pd(_mm256_set1_pd(twp[7]), _mm256_permute_pd(z7, 0x5)));
        const __m256d z10 = _mm256_fmaddsub_pd(z9, _mm256_set1_pd(twp[8]), _mm256_mul_pd(_mm256_set1_pd(twp[9]), _mm256_permute_pd(z9, 0x5)));
        const __m256d z12 = _mm256_fmaddsub_pd(z11, _mm256_set1_pd(twp[10]), _mm256_mul_pd(_mm256_set1_pd(twp[11]), _mm256_permute_pd(z11, 0x5)));
        const __m256d z14 = _mm256_fmaddsub_pd(z13, _mm256_set1_pd(twp[12]), _mm256_mul_pd(_mm256_set1_pd(twp[13]), _mm256_permute_pd(z13, 0x5)));
        const __m256d z16 = _mm256_fmaddsub_pd(z15, _mm256_set1_pd(twp[14]), _mm256_mul_pd(_mm256_set1_pd(twp[15]), _mm256_permute_pd(z15, 0x5)));
        const __m256d z31 = _mm256_sub_pd(z0, z16);
        const __m256d z32 = _mm256_add_pd(z0, z16);
        const __m256d z18 = _mm256_fmaddsub_pd(z17, _mm256_set1_pd(twp[16]), _mm256_mul_pd(_mm256_set1_pd(twp[17]), _mm256_permute_pd(z17, 0x5)));
        const __m256d z63 = _mm256_add_pd(z2, z18);
        const __m256d z62 = _mm256_sub_pd(z2, z18);
        const __m256d z20 = _mm256_fmaddsub_pd(z19, _mm256_set1_pd(twp[18]), _mm256_mul_pd(_mm256_set1_pd(twp[19]), _mm256_permute_pd(z19, 0x5)));
        const __m256d z40 = _mm256_sub_pd(z4, z20);
        const __m256d z41 = _mm256_add_pd(z4, z20);
        const __m256d z22 = _mm256_fmaddsub_pd(z21, _mm256_set1_pd(twp[20]), _mm256_mul_pd(_mm256_set1_pd(twp[21]), _mm256_permute_pd(z21, 0x5)));
        const __m256d z71 = _mm256_sub_pd(z6, z22);
        const __m256d z72 = _mm256_add_pd(z6, z22);
        const __m256d z24 = _mm256_fmaddsub_pd(z23, _mm256_set1_pd(twp[22]), _mm256_mul_pd(_mm256_set1_pd(twp[23]), _mm256_permute_pd(z23, 0x5)));
        const __m256d z33 = _mm256_sub_pd(z8, z24);
        const __m256d z34 = _mm256_add_pd(z8, z24);
        const __m256d z35 = _mm256_sub_pd(z32, z34);
        const __m256d z36 = _mm256_add_pd(z32, z34);
        const __m256d z38 = _mm256_fnmadd_pd(_ZW6_s, _mm256_permute_pd(z33, 0x5), z31);
        const __m256d z39 = _mm256_fmadd_pd(_ZW6_s, _mm256_permute_pd(z33, 0x5), z31);
        const __m256d z26 = _mm256_fmaddsub_pd(z25, _mm256_set1_pd(twp[24]), _mm256_mul_pd(_mm256_set1_pd(twp[25]), _mm256_permute_pd(z25, 0x5)));
        const __m256d z64 = _mm256_sub_pd(z10, z26);
        const __m256d z65 = _mm256_add_pd(z10, z26);
        const __m256d z66 = _mm256_sub_pd(z63, z65);
        const __m256d z67 = _mm256_add_pd(z63, z65);
        const __m256d z69 = _mm256_fnmadd_pd(_ZW6_s, _mm256_permute_pd(z64, 0x5), z62);
        const __m256d z70 = _mm256_fmadd_pd(_ZW6_s, _mm256_permute_pd(z64, 0x5), z62);
        const __m256d z28 = _mm256_fmaddsub_pd(z27, _mm256_set1_pd(twp[26]), _mm256_mul_pd(_mm256_set1_pd(twp[27]), _mm256_permute_pd(z27, 0x5)));
        const __m256d z42 = _mm256_sub_pd(z12, z28);
        const __m256d z43 = _mm256_add_pd(z12, z28);
        const __m256d z47 = _mm256_fnmadd_pd(_ZW6_s, _mm256_permute_pd(z42, 0x5), z40);
        const __m256d z48 = _mm256_fmadd_pd(_ZW6_s, _mm256_permute_pd(z42, 0x5), z40);
        const __m256d z44 = _mm256_sub_pd(z41, z43);
        const __m256d z58 = _mm256_xor_pd(_mm256_permute_pd(z47, 0x5), _M_RE_y);
        const __m256d z45 = _mm256_add_pd(z41, z43);
        const __m256d z52 = _mm256_fmadd_pd(_ZW6_s, _mm256_permute_pd(z48, 0x5), z48);
        const __m256d z59 = _mm256_sub_pd(z58, z47);
        const __m256d z49 = _mm256_sub_pd(z36, z45);
        const __m256d z50 = _mm256_add_pd(z36, z45);
        const __m256d z53 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z52, z39);
        const __m256d z54 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z52, z39);
        const __m256d z56 = _mm256_fnmadd_pd(_ZW6_s, _mm256_permute_pd(z44, 0x5), z35);
        const __m256d z57 = _mm256_fmadd_pd(_ZW6_s, _mm256_permute_pd(z44, 0x5), z35);
        const __m256d z60 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z59, z38);
        const __m256d z61 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z59, z38);
        const __m256d z30 = _mm256_fmaddsub_pd(z29, _mm256_set1_pd(twp[28]), _mm256_mul_pd(_mm256_set1_pd(twp[29]), _mm256_permute_pd(z29, 0x5)));
        const __m256d z73 = _mm256_sub_pd(z14, z30);
        const __m256d z74 = _mm256_add_pd(z14, z30);
        const __m256d z75 = _mm256_sub_pd(z72, z74);
        const __m256d z78 = _mm256_fnmadd_pd(_ZW6_s, _mm256_permute_pd(z73, 0x5), z71);
        const __m256d z79 = _mm256_fmadd_pd(_ZW6_s, _mm256_permute_pd(z73, 0x5), z71);
        const __m256d z89 = _mm256_xor_pd(_mm256_permute_pd(z78, 0x5), _M_RE_y);
        const __m256d z76 = _mm256_add_pd(z72, z74);
        const __m256d z83 = _mm256_fmadd_pd(_ZW6_s, _mm256_permute_pd(z79, 0x5), z79);
        const __m256d z87 = _mm256_fnmadd_pd(_ZW6_s, _mm256_permute_pd(z75, 0x5), z66);
        const __m256d z88 = _mm256_fmadd_pd(_ZW6_s, _mm256_permute_pd(z75, 0x5), z66);
        const __m256d z90 = _mm256_sub_pd(z89, z78);
        const __m256d z80 = _mm256_sub_pd(z67, z76);
        const __m256d z84 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z83, z70);
        const __m256d z85 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z83, z70);
        const __m256d z91 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z90, z69);
        const __m256d z92 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z90, z69);
        const __m256d z111 = _mm256_xor_pd(_mm256_permute_pd(z87, 0x5), _M_RE_y);
        const __m256d z81 = _mm256_add_pd(z67, z76);
        const __m256d z93 = _mm256_sub_pd(z50, z81);
        const __m256d z94 = _mm256_add_pd(z50, z81);
        const __m256d z95 = _mm256_fmadd_pd(_ZW7_c, z85, _mm256_mul_pd(_ZW7_s, _mm256_permute_pd(z85, 0x5)));
        const __m256d z96 = _mm256_sub_pd(z54, z95);
        const __m256d z97 = _mm256_add_pd(z54, z95);
        const __m256d z102 = _mm256_fmadd_pd(_ZW8_c, z92, _mm256_mul_pd(_ZW8_s, _mm256_permute_pd(z92, 0x5)));
        const __m256d z103 = _mm256_sub_pd(z61, z102);
        const __m256d z104 = _mm256_add_pd(z61, z102);
        const __m256d z106 = _mm256_fnmadd_pd(_ZW6_s, _mm256_permute_pd(z80, 0x5), z49);
        const __m256d z107 = _mm256_fmadd_pd(_ZW6_s, _mm256_permute_pd(z80, 0x5), z49);
        const __m256d z108 = _mm256_fmadd_pd(_ZW9_c, z84, _mm256_mul_pd(_ZW9_s, _mm256_permute_pd(z84, 0x5)));
        const __m256d z109 = _mm256_sub_pd(z53, z108);
        const __m256d z110 = _mm256_add_pd(z53, z108);
        const __m256d z115 = _mm256_fmadd_pd(_ZW10_c, z91, _mm256_mul_pd(_ZW10_s, _mm256_permute_pd(z91, 0x5)));
        const __m256d z116 = _mm256_sub_pd(z60, z115);
        const __m256d z117 = _mm256_add_pd(z60, z115);
        const __m256d z99 = _mm256_fmadd_pd(_ZW6_s, _mm256_permute_pd(z88, 0x5), z88);
        const __m256d z100 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z99, z57);
        const __m256d z101 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z99, z57);
        const __m256d z112 = _mm256_sub_pd(z111, z87);
        const __m256d z113 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z112, z56);
        const __m256d z114 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z112, z56);
        _mm256_storeu_pd(&zout[2*((size_t)0*OLs + k)], z94);
        _mm256_storeu_pd(&zout[2*((size_t)1*OLs + k)], z97);
        _mm256_storeu_pd(&zout[2*((size_t)2*OLs + k)], z101);
        _mm256_storeu_pd(&zout[2*((size_t)3*OLs + k)], z104);
        _mm256_storeu_pd(&zout[2*((size_t)4*OLs + k)], z107);
        _mm256_storeu_pd(&zout[2*((size_t)5*OLs + k)], z110);
        _mm256_storeu_pd(&zout[2*((size_t)6*OLs + k)], z114);
        _mm256_storeu_pd(&zout[2*((size_t)7*OLs + k)], z117);
        _mm256_storeu_pd(&zout[2*((size_t)8*OLs + k)], z93);
        _mm256_storeu_pd(&zout[2*((size_t)9*OLs + k)], z96);
        _mm256_storeu_pd(&zout[2*((size_t)10*OLs + k)], z100);
        _mm256_storeu_pd(&zout[2*((size_t)11*OLs + k)], z103);
        _mm256_storeu_pd(&zout[2*((size_t)12*OLs + k)], z106);
        _mm256_storeu_pd(&zout[2*((size_t)13*OLs + k)], z109);
        _mm256_storeu_pd(&zout[2*((size_t)14*OLs + k)], z113);
        _mm256_storeu_pd(&zout[2*((size_t)15*OLs + k)], z116);
        k += 2;
    }
    if (k < count) {  /* ladder: xmm pass, 1 complex */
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
        const __m128d z2 = _mm_fmaddsub_pd(z1, _mm_set1_pd(twp[0]), _mm_mul_pd(_mm_set1_pd(twp[1]), _mm_permute_pd(z1, 0x1)));
        const __m128d z4 = _mm_fmaddsub_pd(z3, _mm_set1_pd(twp[2]), _mm_mul_pd(_mm_set1_pd(twp[3]), _mm_permute_pd(z3, 0x1)));
        const __m128d z6 = _mm_fmaddsub_pd(z5, _mm_set1_pd(twp[4]), _mm_mul_pd(_mm_set1_pd(twp[5]), _mm_permute_pd(z5, 0x1)));
        const __m128d z8 = _mm_fmaddsub_pd(z7, _mm_set1_pd(twp[6]), _mm_mul_pd(_mm_set1_pd(twp[7]), _mm_permute_pd(z7, 0x1)));
        const __m128d z10 = _mm_fmaddsub_pd(z9, _mm_set1_pd(twp[8]), _mm_mul_pd(_mm_set1_pd(twp[9]), _mm_permute_pd(z9, 0x1)));
        const __m128d z12 = _mm_fmaddsub_pd(z11, _mm_set1_pd(twp[10]), _mm_mul_pd(_mm_set1_pd(twp[11]), _mm_permute_pd(z11, 0x1)));
        const __m128d z14 = _mm_fmaddsub_pd(z13, _mm_set1_pd(twp[12]), _mm_mul_pd(_mm_set1_pd(twp[13]), _mm_permute_pd(z13, 0x1)));
        const __m128d z16 = _mm_fmaddsub_pd(z15, _mm_set1_pd(twp[14]), _mm_mul_pd(_mm_set1_pd(twp[15]), _mm_permute_pd(z15, 0x1)));
        const __m128d z31 = _mm_sub_pd(z0, z16);
        const __m128d z32 = _mm_add_pd(z0, z16);
        const __m128d z18 = _mm_fmaddsub_pd(z17, _mm_set1_pd(twp[16]), _mm_mul_pd(_mm_set1_pd(twp[17]), _mm_permute_pd(z17, 0x1)));
        const __m128d z63 = _mm_add_pd(z2, z18);
        const __m128d z62 = _mm_sub_pd(z2, z18);
        const __m128d z20 = _mm_fmaddsub_pd(z19, _mm_set1_pd(twp[18]), _mm_mul_pd(_mm_set1_pd(twp[19]), _mm_permute_pd(z19, 0x1)));
        const __m128d z40 = _mm_sub_pd(z4, z20);
        const __m128d z41 = _mm_add_pd(z4, z20);
        const __m128d z22 = _mm_fmaddsub_pd(z21, _mm_set1_pd(twp[20]), _mm_mul_pd(_mm_set1_pd(twp[21]), _mm_permute_pd(z21, 0x1)));
        const __m128d z71 = _mm_sub_pd(z6, z22);
        const __m128d z72 = _mm_add_pd(z6, z22);
        const __m128d z24 = _mm_fmaddsub_pd(z23, _mm_set1_pd(twp[22]), _mm_mul_pd(_mm_set1_pd(twp[23]), _mm_permute_pd(z23, 0x1)));
        const __m128d z33 = _mm_sub_pd(z8, z24);
        const __m128d z34 = _mm_add_pd(z8, z24);
        const __m128d z35 = _mm_sub_pd(z32, z34);
        const __m128d z36 = _mm_add_pd(z32, z34);
        const __m128d z38 = _mm_fnmadd_pd(_ZW11_s, _mm_permute_pd(z33, 0x1), z31);
        const __m128d z39 = _mm_fmadd_pd(_ZW11_s, _mm_permute_pd(z33, 0x1), z31);
        const __m128d z26 = _mm_fmaddsub_pd(z25, _mm_set1_pd(twp[24]), _mm_mul_pd(_mm_set1_pd(twp[25]), _mm_permute_pd(z25, 0x1)));
        const __m128d z64 = _mm_sub_pd(z10, z26);
        const __m128d z65 = _mm_add_pd(z10, z26);
        const __m128d z66 = _mm_sub_pd(z63, z65);
        const __m128d z67 = _mm_add_pd(z63, z65);
        const __m128d z69 = _mm_fnmadd_pd(_ZW11_s, _mm_permute_pd(z64, 0x1), z62);
        const __m128d z70 = _mm_fmadd_pd(_ZW11_s, _mm_permute_pd(z64, 0x1), z62);
        const __m128d z28 = _mm_fmaddsub_pd(z27, _mm_set1_pd(twp[26]), _mm_mul_pd(_mm_set1_pd(twp[27]), _mm_permute_pd(z27, 0x1)));
        const __m128d z42 = _mm_sub_pd(z12, z28);
        const __m128d z43 = _mm_add_pd(z12, z28);
        const __m128d z47 = _mm_fnmadd_pd(_ZW11_s, _mm_permute_pd(z42, 0x1), z40);
        const __m128d z48 = _mm_fmadd_pd(_ZW11_s, _mm_permute_pd(z42, 0x1), z40);
        const __m128d z44 = _mm_sub_pd(z41, z43);
        const __m128d z58 = _mm_xor_pd(_mm_permute_pd(z47, 0x1), _M_RE_n);
        const __m128d z45 = _mm_add_pd(z41, z43);
        const __m128d z52 = _mm_fmadd_pd(_ZW11_s, _mm_permute_pd(z48, 0x1), z48);
        const __m128d z59 = _mm_sub_pd(z58, z47);
        const __m128d z49 = _mm_sub_pd(z36, z45);
        const __m128d z50 = _mm_add_pd(z36, z45);
        const __m128d z53 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z52, z39);
        const __m128d z54 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z52, z39);
        const __m128d z56 = _mm_fnmadd_pd(_ZW11_s, _mm_permute_pd(z44, 0x1), z35);
        const __m128d z57 = _mm_fmadd_pd(_ZW11_s, _mm_permute_pd(z44, 0x1), z35);
        const __m128d z60 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z59, z38);
        const __m128d z61 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z59, z38);
        const __m128d z30 = _mm_fmaddsub_pd(z29, _mm_set1_pd(twp[28]), _mm_mul_pd(_mm_set1_pd(twp[29]), _mm_permute_pd(z29, 0x1)));
        const __m128d z73 = _mm_sub_pd(z14, z30);
        const __m128d z74 = _mm_add_pd(z14, z30);
        const __m128d z75 = _mm_sub_pd(z72, z74);
        const __m128d z78 = _mm_fnmadd_pd(_ZW11_s, _mm_permute_pd(z73, 0x1), z71);
        const __m128d z79 = _mm_fmadd_pd(_ZW11_s, _mm_permute_pd(z73, 0x1), z71);
        const __m128d z89 = _mm_xor_pd(_mm_permute_pd(z78, 0x1), _M_RE_n);
        const __m128d z76 = _mm_add_pd(z72, z74);
        const __m128d z83 = _mm_fmadd_pd(_ZW11_s, _mm_permute_pd(z79, 0x1), z79);
        const __m128d z87 = _mm_fnmadd_pd(_ZW11_s, _mm_permute_pd(z75, 0x1), z66);
        const __m128d z88 = _mm_fmadd_pd(_ZW11_s, _mm_permute_pd(z75, 0x1), z66);
        const __m128d z90 = _mm_sub_pd(z89, z78);
        const __m128d z80 = _mm_sub_pd(z67, z76);
        const __m128d z84 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z83, z70);
        const __m128d z85 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z83, z70);
        const __m128d z91 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z90, z69);
        const __m128d z92 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z90, z69);
        const __m128d z111 = _mm_xor_pd(_mm_permute_pd(z87, 0x1), _M_RE_n);
        const __m128d z81 = _mm_add_pd(z67, z76);
        const __m128d z93 = _mm_sub_pd(z50, z81);
        const __m128d z94 = _mm_add_pd(z50, z81);
        const __m128d z95 = _mm_fmadd_pd(_ZW12_c, z85, _mm_mul_pd(_ZW12_s, _mm_permute_pd(z85, 0x1)));
        const __m128d z96 = _mm_sub_pd(z54, z95);
        const __m128d z97 = _mm_add_pd(z54, z95);
        const __m128d z102 = _mm_fmadd_pd(_ZW13_c, z92, _mm_mul_pd(_ZW13_s, _mm_permute_pd(z92, 0x1)));
        const __m128d z103 = _mm_sub_pd(z61, z102);
        const __m128d z104 = _mm_add_pd(z61, z102);
        const __m128d z106 = _mm_fnmadd_pd(_ZW11_s, _mm_permute_pd(z80, 0x1), z49);
        const __m128d z107 = _mm_fmadd_pd(_ZW11_s, _mm_permute_pd(z80, 0x1), z49);
        const __m128d z108 = _mm_fmadd_pd(_ZW14_c, z84, _mm_mul_pd(_ZW14_s, _mm_permute_pd(z84, 0x1)));
        const __m128d z109 = _mm_sub_pd(z53, z108);
        const __m128d z110 = _mm_add_pd(z53, z108);
        const __m128d z115 = _mm_fmadd_pd(_ZW15_c, z91, _mm_mul_pd(_ZW15_s, _mm_permute_pd(z91, 0x1)));
        const __m128d z116 = _mm_sub_pd(z60, z115);
        const __m128d z117 = _mm_add_pd(z60, z115);
        const __m128d z99 = _mm_fmadd_pd(_ZW11_s, _mm_permute_pd(z88, 0x1), z88);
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
    twp += 30;
    zin += 2 * Gs;
    zout += 2 * Gs;
    }
}
