/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix16_z_t2cb44_bwd_avx2_f32 - one backward stage of radix 16, in place, with one twiddle for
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
 *   tw_re holds, for each group d and each leg 1..15, one record [c, s] of two floats: the
 *   twiddle c + i s, which the kernel broadcasts to all the columns. The caller builds the table,
 *   conjugated, and runs the stages of a chain in reverse. tw_im is not used.
 *   Any count of at least 1, for each group. The main loop takes 4 columns for each iteration;
 *   what it leaves: two columns in one 128-bit pass, and then one in a 64-bit pass.
 *   Blocked, 4 x 4: the kernel takes its transform in two passes inside itself. Pass 1 runs 4
 *   transforms of 4 points, each on the legs of one residue modulo 4, and parks their results in
 *   the array S[] on its stack; pass 2 runs the 4 transforms of 4 points across them, and stores.
 *   A pass holds at most 4 values, where a body of one pass holds 16 and the compiler moves the
 *   excess to and from the stack.
 *
 * Figures, one iteration of the main loop: 4 columns
 *   register width         256 bits (ymm): 8 floats in a register, 16 registers
 *   arithmetic             110: 46 add/sub, 23 mul, 41 fused multiply-add, 0 sign flips
 *   shuffles               41
 *   loads / stores         32 / 32, and 30 broadcasts of a scalar
 *   values alive at once   5 at most, in the order written
 *   stack, GCC 16.2 -O3    9 stores, 5 reads (whole function, widest registers, S[] included)
 *
 * Made by
 *   gen_radix.exe 16 --cil-t2c --cil-blocked --cil-split 4.4 --cil-form-tag --cil-bwd --isa avx2_f32 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m256 _M_RE = { -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f };  /* negate re lanes: x*(+i) */
static const __m128 _M_RE_n = { -0.0f, 0.0f, -0.0f, 0.0f };  /* 128-bit tail twin (both narrow arms) */
static const __m256 _ZW0_c = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m256 _ZW0_s = { -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f };
static const __m256 _ZW1_c = { 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f };
static const __m256 _ZW1_s = { -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f };
static const __m128 _ZW10_c = { -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f };
static const __m128 _ZW10_s = { -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f };
static const __m128 _ZW11_c = { 1.0f, 1.0f };
static const __m128 _ZW11_s = { -1.0f, 1.0f };
static const __m128 _ZW12_c = { 0.923879504f, 0.923879504f };
static const __m128 _ZW12_s = { -0.382683426f, 0.382683426f };
static const __m128 _ZW13_c = { 0.382683426f, 0.382683426f };
static const __m128 _ZW13_s = { -0.923879504f, 0.923879504f };
static const __m128 _ZW14_c = { -0.382683426f, -0.382683426f };
static const __m128 _ZW14_s = { -0.923879504f, 0.923879504f };
static const __m128 _ZW15_c = { -0.923879504f, -0.923879504f };
static const __m128 _ZW15_s = { -0.382683426f, 0.382683426f };
static const __m256 _ZW2_c = { 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f };
static const __m256 _ZW2_s = { -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f };
static const __m256 _ZW3_c = { 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f };
static const __m256 _ZW3_s = { -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f };
static const __m256 _ZW4_c = { -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f };
static const __m256 _ZW4_s = { -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f };
static const __m256 _ZW5_c = { -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f };
static const __m256 _ZW5_s = { 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f };
static const __m128 _ZW6_c = { 1.0f, 1.0f, 1.0f, 1.0f };
static const __m128 _ZW6_s = { -1.0f, 1.0f, -1.0f, 1.0f };
static const __m128 _ZW7_c = { 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f };
static const __m128 _ZW7_s = { -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f };
static const __m128 _ZW8_c = { 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f };
static const __m128 _ZW8_s = { -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f };
static const __m128 _ZW9_c = { -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f };
static const __m128 _ZW9_s = { -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f };

__attribute__((target("avx2,fma")))
void radix16_z_t2cb44_bwd_avx2_f32(
    const float *            zin,
    const float *            zin_unused,
    float       *            zout,
    float       *            zout_unused,
    const float * tw_re, const float * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im;
    float S[128];  /* half-DFT spill: function-scope, L1-hot across iterations */
    const float *twp = tw_re;
    for (size_t d = 0; d < OGs; d++) {
    size_t k = 0;
    for (; k + 4 <= count; k += 4) {
        { /* PASS 1.0: legs {a*4+0} -> S[0..3] */
        const __m256 z0 = _mm256_loadu_ps(&zin[2*((size_t)0*Ls + k)]);
        const __m256 z1 = _mm256_loadu_ps(&zin[2*((size_t)4*Ls + k)]);
        const __m256 z2 = _mm256_loadu_ps(&zin[2*((size_t)8*Ls + k)]);
        const __m256 z3 = _mm256_loadu_ps(&zin[2*((size_t)12*Ls + k)]);
        const __m256 z4 = _mm256_fmaddsub_ps(z1, _mm256_set1_ps(twp[6]), _mm256_mul_ps(_mm256_set1_ps(twp[7]), _mm256_permute_ps(z1, 0xB1)));
        const __m256 z5 = _mm256_fmaddsub_ps(z2, _mm256_set1_ps(twp[14]), _mm256_mul_ps(_mm256_set1_ps(twp[15]), _mm256_permute_ps(z2, 0xB1)));
        const __m256 z7 = _mm256_sub_ps(z0, z5);
        const __m256 z8 = _mm256_add_ps(z0, z5);
        const __m256 z6 = _mm256_fmaddsub_ps(z3, _mm256_set1_ps(twp[22]), _mm256_mul_ps(_mm256_set1_ps(twp[23]), _mm256_permute_ps(z3, 0xB1)));
        const __m256 z9 = _mm256_sub_ps(z4, z6);
        const __m256 z10 = _mm256_add_ps(z4, z6);
        const __m256 z11 = _mm256_sub_ps(z8, z10);
        const __m256 z12 = _mm256_add_ps(z8, z10);
        const __m256 z14 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z9, 0xB1), z7);
        const __m256 z15 = _mm256_fmadd_ps(_ZW0_s, _mm256_permute_ps(z9, 0xB1), z7);
        _mm256_storeu_ps(&S[0], z12);
        _mm256_storeu_ps(&S[8], z15);
        _mm256_storeu_ps(&S[16], z11);
        _mm256_storeu_ps(&S[24], z14);
        }
        { /* PASS 1.1: legs {a*4+1} -> S[4..7] */
        const __m256 z0 = _mm256_loadu_ps(&zin[2*((size_t)1*Ls + k)]);
        const __m256 z1 = _mm256_loadu_ps(&zin[2*((size_t)5*Ls + k)]);
        const __m256 z2 = _mm256_loadu_ps(&zin[2*((size_t)9*Ls + k)]);
        const __m256 z3 = _mm256_loadu_ps(&zin[2*((size_t)13*Ls + k)]);
        const __m256 z4 = _mm256_fmaddsub_ps(z0, _mm256_set1_ps(twp[0]), _mm256_mul_ps(_mm256_set1_ps(twp[1]), _mm256_permute_ps(z0, 0xB1)));
        const __m256 z5 = _mm256_fmaddsub_ps(z1, _mm256_set1_ps(twp[8]), _mm256_mul_ps(_mm256_set1_ps(twp[9]), _mm256_permute_ps(z1, 0xB1)));
        const __m256 z6 = _mm256_fmaddsub_ps(z2, _mm256_set1_ps(twp[16]), _mm256_mul_ps(_mm256_set1_ps(twp[17]), _mm256_permute_ps(z2, 0xB1)));
        const __m256 z8 = _mm256_sub_ps(z4, z6);
        const __m256 z9 = _mm256_add_ps(z4, z6);
        const __m256 z7 = _mm256_fmaddsub_ps(z3, _mm256_set1_ps(twp[24]), _mm256_mul_ps(_mm256_set1_ps(twp[25]), _mm256_permute_ps(z3, 0xB1)));
        const __m256 z10 = _mm256_sub_ps(z5, z7);
        const __m256 z11 = _mm256_add_ps(z5, z7);
        const __m256 z12 = _mm256_sub_ps(z9, z11);
        const __m256 z13 = _mm256_add_ps(z9, z11);
        const __m256 z15 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z10, 0xB1), z8);
        const __m256 z16 = _mm256_fmadd_ps(_ZW0_s, _mm256_permute_ps(z10, 0xB1), z8);
        _mm256_storeu_ps(&S[32], z13);
        _mm256_storeu_ps(&S[40], z16);
        _mm256_storeu_ps(&S[48], z12);
        _mm256_storeu_ps(&S[56], z15);
        }
        { /* PASS 1.2: legs {a*4+2} -> S[8..11] */
        const __m256 z0 = _mm256_loadu_ps(&zin[2*((size_t)2*Ls + k)]);
        const __m256 z1 = _mm256_loadu_ps(&zin[2*((size_t)6*Ls + k)]);
        const __m256 z2 = _mm256_loadu_ps(&zin[2*((size_t)10*Ls + k)]);
        const __m256 z3 = _mm256_loadu_ps(&zin[2*((size_t)14*Ls + k)]);
        const __m256 z4 = _mm256_fmaddsub_ps(z0, _mm256_set1_ps(twp[2]), _mm256_mul_ps(_mm256_set1_ps(twp[3]), _mm256_permute_ps(z0, 0xB1)));
        const __m256 z5 = _mm256_fmaddsub_ps(z1, _mm256_set1_ps(twp[10]), _mm256_mul_ps(_mm256_set1_ps(twp[11]), _mm256_permute_ps(z1, 0xB1)));
        const __m256 z6 = _mm256_fmaddsub_ps(z2, _mm256_set1_ps(twp[18]), _mm256_mul_ps(_mm256_set1_ps(twp[19]), _mm256_permute_ps(z2, 0xB1)));
        const __m256 z8 = _mm256_sub_ps(z4, z6);
        const __m256 z9 = _mm256_add_ps(z4, z6);
        const __m256 z7 = _mm256_fmaddsub_ps(z3, _mm256_set1_ps(twp[26]), _mm256_mul_ps(_mm256_set1_ps(twp[27]), _mm256_permute_ps(z3, 0xB1)));
        const __m256 z10 = _mm256_sub_ps(z5, z7);
        const __m256 z11 = _mm256_add_ps(z5, z7);
        const __m256 z12 = _mm256_sub_ps(z9, z11);
        const __m256 z13 = _mm256_add_ps(z9, z11);
        const __m256 z15 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z10, 0xB1), z8);
        const __m256 z16 = _mm256_fmadd_ps(_ZW0_s, _mm256_permute_ps(z10, 0xB1), z8);
        _mm256_storeu_ps(&S[64], z13);
        _mm256_storeu_ps(&S[72], z16);
        _mm256_storeu_ps(&S[80], z12);
        _mm256_storeu_ps(&S[88], z15);
        }
        { /* PASS 1.3: legs {a*4+3} -> S[12..15] */
        const __m256 z0 = _mm256_loadu_ps(&zin[2*((size_t)3*Ls + k)]);
        const __m256 z1 = _mm256_loadu_ps(&zin[2*((size_t)7*Ls + k)]);
        const __m256 z2 = _mm256_loadu_ps(&zin[2*((size_t)11*Ls + k)]);
        const __m256 z3 = _mm256_loadu_ps(&zin[2*((size_t)15*Ls + k)]);
        const __m256 z4 = _mm256_fmaddsub_ps(z0, _mm256_set1_ps(twp[4]), _mm256_mul_ps(_mm256_set1_ps(twp[5]), _mm256_permute_ps(z0, 0xB1)));
        const __m256 z5 = _mm256_fmaddsub_ps(z1, _mm256_set1_ps(twp[12]), _mm256_mul_ps(_mm256_set1_ps(twp[13]), _mm256_permute_ps(z1, 0xB1)));
        const __m256 z6 = _mm256_fmaddsub_ps(z2, _mm256_set1_ps(twp[20]), _mm256_mul_ps(_mm256_set1_ps(twp[21]), _mm256_permute_ps(z2, 0xB1)));
        const __m256 z8 = _mm256_sub_ps(z4, z6);
        const __m256 z9 = _mm256_add_ps(z4, z6);
        const __m256 z7 = _mm256_fmaddsub_ps(z3, _mm256_set1_ps(twp[28]), _mm256_mul_ps(_mm256_set1_ps(twp[29]), _mm256_permute_ps(z3, 0xB1)));
        const __m256 z10 = _mm256_sub_ps(z5, z7);
        const __m256 z11 = _mm256_add_ps(z5, z7);
        const __m256 z12 = _mm256_sub_ps(z9, z11);
        const __m256 z13 = _mm256_add_ps(z9, z11);
        const __m256 z15 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z10, 0xB1), z8);
        const __m256 z16 = _mm256_fmadd_ps(_ZW0_s, _mm256_permute_ps(z10, 0xB1), z8);
        _mm256_storeu_ps(&S[96], z13);
        _mm256_storeu_ps(&S[104], z16);
        _mm256_storeu_ps(&S[112], z12);
        _mm256_storeu_ps(&S[120], z15);
        }
        { /* PASS 2.0: S[i*4+0] -> X[0 + 4*k2] */
        const __m256 z0 = _mm256_loadu_ps(&S[0]);
        const __m256 z1 = _mm256_loadu_ps(&S[32]);
        const __m256 z2 = _mm256_loadu_ps(&S[64]);
        const __m256 z3 = _mm256_loadu_ps(&S[96]);
        const __m256 z4 = _mm256_sub_ps(z0, z2);
        const __m256 z5 = _mm256_add_ps(z0, z2);
        const __m256 z6 = _mm256_sub_ps(z1, z3);
        const __m256 z7 = _mm256_add_ps(z1, z3);
        const __m256 z8 = _mm256_sub_ps(z5, z7);
        const __m256 z9 = _mm256_add_ps(z5, z7);
        const __m256 z11 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z6, 0xB1), z4);
        const __m256 z12 = _mm256_fmadd_ps(_ZW0_s, _mm256_permute_ps(z6, 0xB1), z4);
        _mm256_storeu_ps(&zout[2*((size_t)0*OLs + k)], z9);
        _mm256_storeu_ps(&zout[2*((size_t)4*OLs + k)], z12);
        _mm256_storeu_ps(&zout[2*((size_t)8*OLs + k)], z8);
        _mm256_storeu_ps(&zout[2*((size_t)12*OLs + k)], z11);
        }
        { /* PASS 2.1: S[i*4+1] -> X[1 + 4*k2] */
        const __m256 z0 = _mm256_loadu_ps(&S[8]);
        const __m256 z1 = _mm256_loadu_ps(&S[40]);
        const __m256 z2 = _mm256_loadu_ps(&S[72]);
        const __m256 z3 = _mm256_loadu_ps(&S[104]);
        const __m256 z4 = _mm256_fmadd_ps(_ZW1_c, z1, _mm256_mul_ps(_ZW1_s, _mm256_permute_ps(z1, 0xB1)));
        const __m256 z5 = _mm256_fmadd_ps(_ZW2_c, z2, _mm256_mul_ps(_ZW2_s, _mm256_permute_ps(z2, 0xB1)));
        const __m256 z7 = _mm256_sub_ps(z0, z5);
        const __m256 z8 = _mm256_add_ps(z0, z5);
        const __m256 z6 = _mm256_fmadd_ps(_ZW3_c, z3, _mm256_mul_ps(_ZW3_s, _mm256_permute_ps(z3, 0xB1)));
        const __m256 z9 = _mm256_sub_ps(z4, z6);
        const __m256 z10 = _mm256_add_ps(z4, z6);
        const __m256 z11 = _mm256_sub_ps(z8, z10);
        const __m256 z12 = _mm256_add_ps(z8, z10);
        const __m256 z14 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z9, 0xB1), z7);
        const __m256 z15 = _mm256_fmadd_ps(_ZW0_s, _mm256_permute_ps(z9, 0xB1), z7);
        _mm256_storeu_ps(&zout[2*((size_t)1*OLs + k)], z12);
        _mm256_storeu_ps(&zout[2*((size_t)5*OLs + k)], z15);
        _mm256_storeu_ps(&zout[2*((size_t)9*OLs + k)], z11);
        _mm256_storeu_ps(&zout[2*((size_t)13*OLs + k)], z14);
        }
        { /* PASS 2.2: S[i*4+2] -> X[2 + 4*k2] */
        const __m256 z0 = _mm256_loadu_ps(&S[16]);
        const __m256 z1 = _mm256_loadu_ps(&S[48]);
        const __m256 z2 = _mm256_loadu_ps(&S[80]);
        const __m256 z3 = _mm256_loadu_ps(&S[112]);
        const __m256 z4 = _mm256_fmadd_ps(_ZW2_c, z1, _mm256_mul_ps(_ZW2_s, _mm256_permute_ps(z1, 0xB1)));
        const __m256 z7 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z2, 0xB1), z0);
        const __m256 z8 = _mm256_fmadd_ps(_ZW0_s, _mm256_permute_ps(z2, 0xB1), z0);
        const __m256 z6 = _mm256_fmadd_ps(_ZW4_c, z3, _mm256_mul_ps(_ZW4_s, _mm256_permute_ps(z3, 0xB1)));
        const __m256 z9 = _mm256_sub_ps(z4, z6);
        const __m256 z10 = _mm256_add_ps(z4, z6);
        const __m256 z11 = _mm256_sub_ps(z8, z10);
        const __m256 z12 = _mm256_add_ps(z8, z10);
        const __m256 z14 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z9, 0xB1), z7);
        const __m256 z15 = _mm256_fmadd_ps(_ZW0_s, _mm256_permute_ps(z9, 0xB1), z7);
        _mm256_storeu_ps(&zout[2*((size_t)2*OLs + k)], z12);
        _mm256_storeu_ps(&zout[2*((size_t)6*OLs + k)], z15);
        _mm256_storeu_ps(&zout[2*((size_t)10*OLs + k)], z11);
        _mm256_storeu_ps(&zout[2*((size_t)14*OLs + k)], z14);
        }
        { /* PASS 2.3: S[i*4+3] -> X[3 + 4*k2] */
        const __m256 z0 = _mm256_loadu_ps(&S[24]);
        const __m256 z1 = _mm256_loadu_ps(&S[56]);
        const __m256 z2 = _mm256_loadu_ps(&S[88]);
        const __m256 z3 = _mm256_loadu_ps(&S[120]);
        const __m256 z4 = _mm256_fmadd_ps(_ZW3_c, z1, _mm256_mul_ps(_ZW3_s, _mm256_permute_ps(z1, 0xB1)));
        const __m256 z5 = _mm256_fmadd_ps(_ZW4_c, z2, _mm256_mul_ps(_ZW4_s, _mm256_permute_ps(z2, 0xB1)));
        const __m256 z7 = _mm256_sub_ps(z0, z5);
        const __m256 z8 = _mm256_add_ps(z0, z5);
        const __m256 z6 = _mm256_fmadd_ps(_ZW5_c, z3, _mm256_mul_ps(_ZW5_s, _mm256_permute_ps(z3, 0xB1)));
        const __m256 z9 = _mm256_sub_ps(z4, z6);
        const __m256 z10 = _mm256_add_ps(z4, z6);
        const __m256 z11 = _mm256_sub_ps(z8, z10);
        const __m256 z12 = _mm256_add_ps(z8, z10);
        const __m256 z14 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z9, 0xB1), z7);
        const __m256 z15 = _mm256_fmadd_ps(_ZW0_s, _mm256_permute_ps(z9, 0xB1), z7);
        _mm256_storeu_ps(&zout[2*((size_t)3*OLs + k)], z12);
        _mm256_storeu_ps(&zout[2*((size_t)7*OLs + k)], z15);
        _mm256_storeu_ps(&zout[2*((size_t)11*OLs + k)], z11);
        _mm256_storeu_ps(&zout[2*((size_t)15*OLs + k)], z14);
        }
    }
    if (k + 2 <= count) {  /* FP32 tail: one 128-bit pass, 2 complex */
        const __m128 z0 = _mm_loadu_ps(&zin[2*((size_t)0*Ls + k)]);
        const __m128 z1 = _mm_loadu_ps(&zin[2*((size_t)1*Ls + k)]);
        const __m128 z3 = _mm_loadu_ps(&zin[2*((size_t)2*Ls + k)]);
        const __m128 z5 = _mm_loadu_ps(&zin[2*((size_t)3*Ls + k)]);
        const __m128 z7 = _mm_loadu_ps(&zin[2*((size_t)4*Ls + k)]);
        const __m128 z9 = _mm_loadu_ps(&zin[2*((size_t)5*Ls + k)]);
        const __m128 z11 = _mm_loadu_ps(&zin[2*((size_t)6*Ls + k)]);
        const __m128 z13 = _mm_loadu_ps(&zin[2*((size_t)7*Ls + k)]);
        const __m128 z15 = _mm_loadu_ps(&zin[2*((size_t)8*Ls + k)]);
        const __m128 z17 = _mm_loadu_ps(&zin[2*((size_t)9*Ls + k)]);
        const __m128 z19 = _mm_loadu_ps(&zin[2*((size_t)10*Ls + k)]);
        const __m128 z21 = _mm_loadu_ps(&zin[2*((size_t)11*Ls + k)]);
        const __m128 z23 = _mm_loadu_ps(&zin[2*((size_t)12*Ls + k)]);
        const __m128 z25 = _mm_loadu_ps(&zin[2*((size_t)13*Ls + k)]);
        const __m128 z27 = _mm_loadu_ps(&zin[2*((size_t)14*Ls + k)]);
        const __m128 z29 = _mm_loadu_ps(&zin[2*((size_t)15*Ls + k)]);
        const __m128 z2 = _mm_fmaddsub_ps(z1, _mm_set1_ps(twp[0]), _mm_mul_ps(_mm_set1_ps(twp[1]), _mm_permute_ps(z1, 0xB1)));
        const __m128 z4 = _mm_fmaddsub_ps(z3, _mm_set1_ps(twp[2]), _mm_mul_ps(_mm_set1_ps(twp[3]), _mm_permute_ps(z3, 0xB1)));
        const __m128 z6 = _mm_fmaddsub_ps(z5, _mm_set1_ps(twp[4]), _mm_mul_ps(_mm_set1_ps(twp[5]), _mm_permute_ps(z5, 0xB1)));
        const __m128 z8 = _mm_fmaddsub_ps(z7, _mm_set1_ps(twp[6]), _mm_mul_ps(_mm_set1_ps(twp[7]), _mm_permute_ps(z7, 0xB1)));
        const __m128 z10 = _mm_fmaddsub_ps(z9, _mm_set1_ps(twp[8]), _mm_mul_ps(_mm_set1_ps(twp[9]), _mm_permute_ps(z9, 0xB1)));
        const __m128 z12 = _mm_fmaddsub_ps(z11, _mm_set1_ps(twp[10]), _mm_mul_ps(_mm_set1_ps(twp[11]), _mm_permute_ps(z11, 0xB1)));
        const __m128 z14 = _mm_fmaddsub_ps(z13, _mm_set1_ps(twp[12]), _mm_mul_ps(_mm_set1_ps(twp[13]), _mm_permute_ps(z13, 0xB1)));
        const __m128 z16 = _mm_fmaddsub_ps(z15, _mm_set1_ps(twp[14]), _mm_mul_ps(_mm_set1_ps(twp[15]), _mm_permute_ps(z15, 0xB1)));
        const __m128 z31 = _mm_sub_ps(z0, z16);
        const __m128 z32 = _mm_add_ps(z0, z16);
        const __m128 z18 = _mm_fmaddsub_ps(z17, _mm_set1_ps(twp[16]), _mm_mul_ps(_mm_set1_ps(twp[17]), _mm_permute_ps(z17, 0xB1)));
        const __m128 z63 = _mm_add_ps(z2, z18);
        const __m128 z62 = _mm_sub_ps(z2, z18);
        const __m128 z20 = _mm_fmaddsub_ps(z19, _mm_set1_ps(twp[18]), _mm_mul_ps(_mm_set1_ps(twp[19]), _mm_permute_ps(z19, 0xB1)));
        const __m128 z40 = _mm_sub_ps(z4, z20);
        const __m128 z41 = _mm_add_ps(z4, z20);
        const __m128 z22 = _mm_fmaddsub_ps(z21, _mm_set1_ps(twp[20]), _mm_mul_ps(_mm_set1_ps(twp[21]), _mm_permute_ps(z21, 0xB1)));
        const __m128 z71 = _mm_sub_ps(z6, z22);
        const __m128 z72 = _mm_add_ps(z6, z22);
        const __m128 z24 = _mm_fmaddsub_ps(z23, _mm_set1_ps(twp[22]), _mm_mul_ps(_mm_set1_ps(twp[23]), _mm_permute_ps(z23, 0xB1)));
        const __m128 z33 = _mm_sub_ps(z8, z24);
        const __m128 z34 = _mm_add_ps(z8, z24);
        const __m128 z35 = _mm_sub_ps(z32, z34);
        const __m128 z36 = _mm_add_ps(z32, z34);
        const __m128 z38 = _mm_fnmadd_ps(_ZW6_s, _mm_permute_ps(z33, 0xB1), z31);
        const __m128 z39 = _mm_fmadd_ps(_ZW6_s, _mm_permute_ps(z33, 0xB1), z31);
        const __m128 z26 = _mm_fmaddsub_ps(z25, _mm_set1_ps(twp[24]), _mm_mul_ps(_mm_set1_ps(twp[25]), _mm_permute_ps(z25, 0xB1)));
        const __m128 z64 = _mm_sub_ps(z10, z26);
        const __m128 z65 = _mm_add_ps(z10, z26);
        const __m128 z66 = _mm_sub_ps(z63, z65);
        const __m128 z67 = _mm_add_ps(z63, z65);
        const __m128 z69 = _mm_fnmadd_ps(_ZW6_s, _mm_permute_ps(z64, 0xB1), z62);
        const __m128 z70 = _mm_fmadd_ps(_ZW6_s, _mm_permute_ps(z64, 0xB1), z62);
        const __m128 z28 = _mm_fmaddsub_ps(z27, _mm_set1_ps(twp[26]), _mm_mul_ps(_mm_set1_ps(twp[27]), _mm_permute_ps(z27, 0xB1)));
        const __m128 z42 = _mm_sub_ps(z12, z28);
        const __m128 z43 = _mm_add_ps(z12, z28);
        const __m128 z47 = _mm_fnmadd_ps(_ZW6_s, _mm_permute_ps(z42, 0xB1), z40);
        const __m128 z48 = _mm_fmadd_ps(_ZW6_s, _mm_permute_ps(z42, 0xB1), z40);
        const __m128 z44 = _mm_sub_ps(z41, z43);
        const __m128 z58 = _mm_xor_ps(_mm_permute_ps(z47, 0xB1), _M_RE_n);
        const __m128 z45 = _mm_add_ps(z41, z43);
        const __m128 z52 = _mm_fmadd_ps(_ZW6_s, _mm_permute_ps(z48, 0xB1), z48);
        const __m128 z59 = _mm_sub_ps(z58, z47);
        const __m128 z49 = _mm_sub_ps(z36, z45);
        const __m128 z50 = _mm_add_ps(z36, z45);
        const __m128 z53 = _mm_fnmadd_ps(_mm_set1_ps(0.707106769f), z52, z39);
        const __m128 z54 = _mm_fmadd_ps(_mm_set1_ps(0.707106769f), z52, z39);
        const __m128 z56 = _mm_fnmadd_ps(_ZW6_s, _mm_permute_ps(z44, 0xB1), z35);
        const __m128 z57 = _mm_fmadd_ps(_ZW6_s, _mm_permute_ps(z44, 0xB1), z35);
        const __m128 z60 = _mm_fnmadd_ps(_mm_set1_ps(0.707106769f), z59, z38);
        const __m128 z61 = _mm_fmadd_ps(_mm_set1_ps(0.707106769f), z59, z38);
        const __m128 z30 = _mm_fmaddsub_ps(z29, _mm_set1_ps(twp[28]), _mm_mul_ps(_mm_set1_ps(twp[29]), _mm_permute_ps(z29, 0xB1)));
        const __m128 z73 = _mm_sub_ps(z14, z30);
        const __m128 z74 = _mm_add_ps(z14, z30);
        const __m128 z75 = _mm_sub_ps(z72, z74);
        const __m128 z78 = _mm_fnmadd_ps(_ZW6_s, _mm_permute_ps(z73, 0xB1), z71);
        const __m128 z79 = _mm_fmadd_ps(_ZW6_s, _mm_permute_ps(z73, 0xB1), z71);
        const __m128 z89 = _mm_xor_ps(_mm_permute_ps(z78, 0xB1), _M_RE_n);
        const __m128 z76 = _mm_add_ps(z72, z74);
        const __m128 z83 = _mm_fmadd_ps(_ZW6_s, _mm_permute_ps(z79, 0xB1), z79);
        const __m128 z87 = _mm_fnmadd_ps(_ZW6_s, _mm_permute_ps(z75, 0xB1), z66);
        const __m128 z88 = _mm_fmadd_ps(_ZW6_s, _mm_permute_ps(z75, 0xB1), z66);
        const __m128 z90 = _mm_sub_ps(z89, z78);
        const __m128 z80 = _mm_sub_ps(z67, z76);
        const __m128 z84 = _mm_fnmadd_ps(_mm_set1_ps(0.707106769f), z83, z70);
        const __m128 z85 = _mm_fmadd_ps(_mm_set1_ps(0.707106769f), z83, z70);
        const __m128 z91 = _mm_fnmadd_ps(_mm_set1_ps(0.707106769f), z90, z69);
        const __m128 z92 = _mm_fmadd_ps(_mm_set1_ps(0.707106769f), z90, z69);
        const __m128 z111 = _mm_xor_ps(_mm_permute_ps(z87, 0xB1), _M_RE_n);
        const __m128 z81 = _mm_add_ps(z67, z76);
        const __m128 z93 = _mm_sub_ps(z50, z81);
        const __m128 z94 = _mm_add_ps(z50, z81);
        const __m128 z95 = _mm_fmadd_ps(_ZW7_c, z85, _mm_mul_ps(_ZW7_s, _mm_permute_ps(z85, 0xB1)));
        const __m128 z96 = _mm_sub_ps(z54, z95);
        const __m128 z97 = _mm_add_ps(z54, z95);
        const __m128 z102 = _mm_fmadd_ps(_ZW8_c, z92, _mm_mul_ps(_ZW8_s, _mm_permute_ps(z92, 0xB1)));
        const __m128 z103 = _mm_sub_ps(z61, z102);
        const __m128 z104 = _mm_add_ps(z61, z102);
        const __m128 z106 = _mm_fnmadd_ps(_ZW6_s, _mm_permute_ps(z80, 0xB1), z49);
        const __m128 z107 = _mm_fmadd_ps(_ZW6_s, _mm_permute_ps(z80, 0xB1), z49);
        const __m128 z108 = _mm_fmadd_ps(_ZW9_c, z84, _mm_mul_ps(_ZW9_s, _mm_permute_ps(z84, 0xB1)));
        const __m128 z109 = _mm_sub_ps(z53, z108);
        const __m128 z110 = _mm_add_ps(z53, z108);
        const __m128 z115 = _mm_fmadd_ps(_ZW10_c, z91, _mm_mul_ps(_ZW10_s, _mm_permute_ps(z91, 0xB1)));
        const __m128 z116 = _mm_sub_ps(z60, z115);
        const __m128 z117 = _mm_add_ps(z60, z115);
        const __m128 z99 = _mm_fmadd_ps(_ZW6_s, _mm_permute_ps(z88, 0xB1), z88);
        const __m128 z100 = _mm_fnmadd_ps(_mm_set1_ps(0.707106769f), z99, z57);
        const __m128 z101 = _mm_fmadd_ps(_mm_set1_ps(0.707106769f), z99, z57);
        const __m128 z112 = _mm_sub_ps(z111, z87);
        const __m128 z113 = _mm_fnmadd_ps(_mm_set1_ps(0.707106769f), z112, z56);
        const __m128 z114 = _mm_fmadd_ps(_mm_set1_ps(0.707106769f), z112, z56);
        _mm_storeu_ps(&zout[2*((size_t)0*OLs + k)], z94);
        _mm_storeu_ps(&zout[2*((size_t)1*OLs + k)], z97);
        _mm_storeu_ps(&zout[2*((size_t)2*OLs + k)], z101);
        _mm_storeu_ps(&zout[2*((size_t)3*OLs + k)], z104);
        _mm_storeu_ps(&zout[2*((size_t)4*OLs + k)], z107);
        _mm_storeu_ps(&zout[2*((size_t)5*OLs + k)], z110);
        _mm_storeu_ps(&zout[2*((size_t)6*OLs + k)], z114);
        _mm_storeu_ps(&zout[2*((size_t)7*OLs + k)], z117);
        _mm_storeu_ps(&zout[2*((size_t)8*OLs + k)], z93);
        _mm_storeu_ps(&zout[2*((size_t)9*OLs + k)], z96);
        _mm_storeu_ps(&zout[2*((size_t)10*OLs + k)], z100);
        _mm_storeu_ps(&zout[2*((size_t)11*OLs + k)], z103);
        _mm_storeu_ps(&zout[2*((size_t)12*OLs + k)], z106);
        _mm_storeu_ps(&zout[2*((size_t)13*OLs + k)], z109);
        _mm_storeu_ps(&zout[2*((size_t)14*OLs + k)], z113);
        _mm_storeu_ps(&zout[2*((size_t)15*OLs + k)], z116);
        k += 2;
    }
    if (k < count) {  /* FP32 tail: one 64-bit pass, the last complex */
        const __m128 z0 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)0*Ls + k)]));
        const __m128 z1 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)1*Ls + k)]));
        const __m128 z3 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)2*Ls + k)]));
        const __m128 z5 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)3*Ls + k)]));
        const __m128 z7 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)4*Ls + k)]));
        const __m128 z9 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)5*Ls + k)]));
        const __m128 z11 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)6*Ls + k)]));
        const __m128 z13 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)7*Ls + k)]));
        const __m128 z15 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)8*Ls + k)]));
        const __m128 z17 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)9*Ls + k)]));
        const __m128 z19 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)10*Ls + k)]));
        const __m128 z21 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)11*Ls + k)]));
        const __m128 z23 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)12*Ls + k)]));
        const __m128 z25 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)13*Ls + k)]));
        const __m128 z27 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)14*Ls + k)]));
        const __m128 z29 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)15*Ls + k)]));
        const __m128 z2 = _mm_fmaddsub_ps(z1, _mm_set1_ps(twp[0]), _mm_mul_ps(_mm_set1_ps(twp[1]), _mm_permute_ps(z1, 0xB1)));
        const __m128 z4 = _mm_fmaddsub_ps(z3, _mm_set1_ps(twp[2]), _mm_mul_ps(_mm_set1_ps(twp[3]), _mm_permute_ps(z3, 0xB1)));
        const __m128 z6 = _mm_fmaddsub_ps(z5, _mm_set1_ps(twp[4]), _mm_mul_ps(_mm_set1_ps(twp[5]), _mm_permute_ps(z5, 0xB1)));
        const __m128 z8 = _mm_fmaddsub_ps(z7, _mm_set1_ps(twp[6]), _mm_mul_ps(_mm_set1_ps(twp[7]), _mm_permute_ps(z7, 0xB1)));
        const __m128 z10 = _mm_fmaddsub_ps(z9, _mm_set1_ps(twp[8]), _mm_mul_ps(_mm_set1_ps(twp[9]), _mm_permute_ps(z9, 0xB1)));
        const __m128 z12 = _mm_fmaddsub_ps(z11, _mm_set1_ps(twp[10]), _mm_mul_ps(_mm_set1_ps(twp[11]), _mm_permute_ps(z11, 0xB1)));
        const __m128 z14 = _mm_fmaddsub_ps(z13, _mm_set1_ps(twp[12]), _mm_mul_ps(_mm_set1_ps(twp[13]), _mm_permute_ps(z13, 0xB1)));
        const __m128 z16 = _mm_fmaddsub_ps(z15, _mm_set1_ps(twp[14]), _mm_mul_ps(_mm_set1_ps(twp[15]), _mm_permute_ps(z15, 0xB1)));
        const __m128 z31 = _mm_sub_ps(z0, z16);
        const __m128 z32 = _mm_add_ps(z0, z16);
        const __m128 z18 = _mm_fmaddsub_ps(z17, _mm_set1_ps(twp[16]), _mm_mul_ps(_mm_set1_ps(twp[17]), _mm_permute_ps(z17, 0xB1)));
        const __m128 z63 = _mm_add_ps(z2, z18);
        const __m128 z62 = _mm_sub_ps(z2, z18);
        const __m128 z20 = _mm_fmaddsub_ps(z19, _mm_set1_ps(twp[18]), _mm_mul_ps(_mm_set1_ps(twp[19]), _mm_permute_ps(z19, 0xB1)));
        const __m128 z40 = _mm_sub_ps(z4, z20);
        const __m128 z41 = _mm_add_ps(z4, z20);
        const __m128 z22 = _mm_fmaddsub_ps(z21, _mm_set1_ps(twp[20]), _mm_mul_ps(_mm_set1_ps(twp[21]), _mm_permute_ps(z21, 0xB1)));
        const __m128 z71 = _mm_sub_ps(z6, z22);
        const __m128 z72 = _mm_add_ps(z6, z22);
        const __m128 z24 = _mm_fmaddsub_ps(z23, _mm_set1_ps(twp[22]), _mm_mul_ps(_mm_set1_ps(twp[23]), _mm_permute_ps(z23, 0xB1)));
        const __m128 z33 = _mm_sub_ps(z8, z24);
        const __m128 z34 = _mm_add_ps(z8, z24);
        const __m128 z35 = _mm_sub_ps(z32, z34);
        const __m128 z36 = _mm_add_ps(z32, z34);
        const __m128 z38 = _mm_fnmadd_ps(_ZW11_s, _mm_permute_ps(z33, 0xB1), z31);
        const __m128 z39 = _mm_fmadd_ps(_ZW11_s, _mm_permute_ps(z33, 0xB1), z31);
        const __m128 z26 = _mm_fmaddsub_ps(z25, _mm_set1_ps(twp[24]), _mm_mul_ps(_mm_set1_ps(twp[25]), _mm_permute_ps(z25, 0xB1)));
        const __m128 z64 = _mm_sub_ps(z10, z26);
        const __m128 z65 = _mm_add_ps(z10, z26);
        const __m128 z66 = _mm_sub_ps(z63, z65);
        const __m128 z67 = _mm_add_ps(z63, z65);
        const __m128 z69 = _mm_fnmadd_ps(_ZW11_s, _mm_permute_ps(z64, 0xB1), z62);
        const __m128 z70 = _mm_fmadd_ps(_ZW11_s, _mm_permute_ps(z64, 0xB1), z62);
        const __m128 z28 = _mm_fmaddsub_ps(z27, _mm_set1_ps(twp[26]), _mm_mul_ps(_mm_set1_ps(twp[27]), _mm_permute_ps(z27, 0xB1)));
        const __m128 z42 = _mm_sub_ps(z12, z28);
        const __m128 z43 = _mm_add_ps(z12, z28);
        const __m128 z47 = _mm_fnmadd_ps(_ZW11_s, _mm_permute_ps(z42, 0xB1), z40);
        const __m128 z48 = _mm_fmadd_ps(_ZW11_s, _mm_permute_ps(z42, 0xB1), z40);
        const __m128 z44 = _mm_sub_ps(z41, z43);
        const __m128 z58 = _mm_xor_ps(_mm_permute_ps(z47, 0xB1), _M_RE_n);
        const __m128 z45 = _mm_add_ps(z41, z43);
        const __m128 z52 = _mm_fmadd_ps(_ZW11_s, _mm_permute_ps(z48, 0xB1), z48);
        const __m128 z59 = _mm_sub_ps(z58, z47);
        const __m128 z49 = _mm_sub_ps(z36, z45);
        const __m128 z50 = _mm_add_ps(z36, z45);
        const __m128 z53 = _mm_fnmadd_ps(_mm_set1_ps(0.707106769f), z52, z39);
        const __m128 z54 = _mm_fmadd_ps(_mm_set1_ps(0.707106769f), z52, z39);
        const __m128 z56 = _mm_fnmadd_ps(_ZW11_s, _mm_permute_ps(z44, 0xB1), z35);
        const __m128 z57 = _mm_fmadd_ps(_ZW11_s, _mm_permute_ps(z44, 0xB1), z35);
        const __m128 z60 = _mm_fnmadd_ps(_mm_set1_ps(0.707106769f), z59, z38);
        const __m128 z61 = _mm_fmadd_ps(_mm_set1_ps(0.707106769f), z59, z38);
        const __m128 z30 = _mm_fmaddsub_ps(z29, _mm_set1_ps(twp[28]), _mm_mul_ps(_mm_set1_ps(twp[29]), _mm_permute_ps(z29, 0xB1)));
        const __m128 z73 = _mm_sub_ps(z14, z30);
        const __m128 z74 = _mm_add_ps(z14, z30);
        const __m128 z75 = _mm_sub_ps(z72, z74);
        const __m128 z78 = _mm_fnmadd_ps(_ZW11_s, _mm_permute_ps(z73, 0xB1), z71);
        const __m128 z79 = _mm_fmadd_ps(_ZW11_s, _mm_permute_ps(z73, 0xB1), z71);
        const __m128 z89 = _mm_xor_ps(_mm_permute_ps(z78, 0xB1), _M_RE_n);
        const __m128 z76 = _mm_add_ps(z72, z74);
        const __m128 z83 = _mm_fmadd_ps(_ZW11_s, _mm_permute_ps(z79, 0xB1), z79);
        const __m128 z87 = _mm_fnmadd_ps(_ZW11_s, _mm_permute_ps(z75, 0xB1), z66);
        const __m128 z88 = _mm_fmadd_ps(_ZW11_s, _mm_permute_ps(z75, 0xB1), z66);
        const __m128 z90 = _mm_sub_ps(z89, z78);
        const __m128 z80 = _mm_sub_ps(z67, z76);
        const __m128 z84 = _mm_fnmadd_ps(_mm_set1_ps(0.707106769f), z83, z70);
        const __m128 z85 = _mm_fmadd_ps(_mm_set1_ps(0.707106769f), z83, z70);
        const __m128 z91 = _mm_fnmadd_ps(_mm_set1_ps(0.707106769f), z90, z69);
        const __m128 z92 = _mm_fmadd_ps(_mm_set1_ps(0.707106769f), z90, z69);
        const __m128 z111 = _mm_xor_ps(_mm_permute_ps(z87, 0xB1), _M_RE_n);
        const __m128 z81 = _mm_add_ps(z67, z76);
        const __m128 z93 = _mm_sub_ps(z50, z81);
        const __m128 z94 = _mm_add_ps(z50, z81);
        const __m128 z95 = _mm_fmadd_ps(_ZW12_c, z85, _mm_mul_ps(_ZW12_s, _mm_permute_ps(z85, 0xB1)));
        const __m128 z96 = _mm_sub_ps(z54, z95);
        const __m128 z97 = _mm_add_ps(z54, z95);
        const __m128 z102 = _mm_fmadd_ps(_ZW13_c, z92, _mm_mul_ps(_ZW13_s, _mm_permute_ps(z92, 0xB1)));
        const __m128 z103 = _mm_sub_ps(z61, z102);
        const __m128 z104 = _mm_add_ps(z61, z102);
        const __m128 z106 = _mm_fnmadd_ps(_ZW11_s, _mm_permute_ps(z80, 0xB1), z49);
        const __m128 z107 = _mm_fmadd_ps(_ZW11_s, _mm_permute_ps(z80, 0xB1), z49);
        const __m128 z108 = _mm_fmadd_ps(_ZW14_c, z84, _mm_mul_ps(_ZW14_s, _mm_permute_ps(z84, 0xB1)));
        const __m128 z109 = _mm_sub_ps(z53, z108);
        const __m128 z110 = _mm_add_ps(z53, z108);
        const __m128 z115 = _mm_fmadd_ps(_ZW15_c, z91, _mm_mul_ps(_ZW15_s, _mm_permute_ps(z91, 0xB1)));
        const __m128 z116 = _mm_sub_ps(z60, z115);
        const __m128 z117 = _mm_add_ps(z60, z115);
        const __m128 z99 = _mm_fmadd_ps(_ZW11_s, _mm_permute_ps(z88, 0xB1), z88);
        const __m128 z100 = _mm_fnmadd_ps(_mm_set1_ps(0.707106769f), z99, z57);
        const __m128 z101 = _mm_fmadd_ps(_mm_set1_ps(0.707106769f), z99, z57);
        const __m128 z112 = _mm_sub_ps(z111, z87);
        const __m128 z113 = _mm_fnmadd_ps(_mm_set1_ps(0.707106769f), z112, z56);
        const __m128 z114 = _mm_fmadd_ps(_mm_set1_ps(0.707106769f), z112, z56);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)0*OLs + k)], z94);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)1*OLs + k)], z97);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)2*OLs + k)], z101);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)3*OLs + k)], z104);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)4*OLs + k)], z107);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)5*OLs + k)], z110);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)6*OLs + k)], z114);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)7*OLs + k)], z117);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)8*OLs + k)], z93);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)9*OLs + k)], z96);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)10*OLs + k)], z100);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)11*OLs + k)], z103);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)12*OLs + k)], z106);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)13*OLs + k)], z109);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)14*OLs + k)], z113);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)15*OLs + k)], z116);
    }
    twp += 30;
    zin += 2 * Gs;
    zout += 2 * Gs;
    }
}
