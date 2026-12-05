/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix16_z_t2cb44_bwd_avx512_f32 - one backward stage of radix 16, in place, with one twiddle
 * for each leg and group.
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
 *   Any count of at least 1, for each group. The main loop takes 8 columns for each iteration;
 *   what it leaves: 1 to 7 columns in one masked 512-bit pass.
 *   Blocked, 4 x 4: the kernel takes its transform in two passes inside itself. Pass 1 runs 4
 *   transforms of 4 points, each on the legs of one residue modulo 4, and parks their results in
 *   the array S[] on its stack; pass 2 runs the 4 transforms of 4 points across them, and stores.
 *   A pass holds at most 4 values, where a body of one pass holds 16 and the compiler moves the
 *   excess to and from the stack.
 *
 * Figures, one iteration of the main loop: 8 columns
 *   register width         512 bits (zmm): 16 floats in a register, 32 registers
 *   arithmetic             110: 46 add/sub, 23 mul, 41 fused multiply-add, 0 sign flips
 *   shuffles               41
 *   loads / stores         32 / 32, and 30 broadcasts of a scalar
 *   values alive at once   5 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers, S[] included)
 *
 * Made by
 *   gen_radix.exe 16 --cil-t2c --cil-blocked --cil-split 4.4 --cil-form-tag --cil-bwd --isa avx512_f32 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m512 _M_RE = { -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f };  /* negate re lanes: x*(+i) */
static const __m512 _ZW0_c = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW0_s = { -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f };
static const __m512 _ZW1_c = { 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f };
static const __m512 _ZW1_s = { -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f };
static const __m512 _ZW2_c = { 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f };
static const __m512 _ZW2_s = { -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f };
static const __m512 _ZW3_c = { 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f };
static const __m512 _ZW3_s = { -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f };
static const __m512 _ZW4_c = { -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f };
static const __m512 _ZW4_s = { -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f };
static const __m512 _ZW5_c = { -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f };
static const __m512 _ZW5_s = { 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f };
static const __m512 _ZW6_c = { -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f };
static const __m512 _ZW6_s = { -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f };
static const __m512 _ZW7_c = { -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f };
static const __m512 _ZW7_s = { -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix16_z_t2cb44_bwd_avx512_f32(
    const float *            zin,
    const float *            zin_unused,
    float       *            zout,
    float       *            zout_unused,
    const float * tw_re, const float * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im;
    float S[256];  /* half-DFT spill: function-scope, L1-hot across iterations */
    const float *twp = tw_re;
    for (size_t d = 0; d < OGs; d++) {
    size_t k = 0;
    for (; k + 8 <= count; k += 8) {
        { /* PASS 1.0: legs {a*4+0} -> S[0..3] */
        const __m512 z0 = _mm512_loadu_ps(&zin[2*((size_t)0*Ls + k)]);
        const __m512 z1 = _mm512_loadu_ps(&zin[2*((size_t)4*Ls + k)]);
        const __m512 z2 = _mm512_loadu_ps(&zin[2*((size_t)8*Ls + k)]);
        const __m512 z3 = _mm512_loadu_ps(&zin[2*((size_t)12*Ls + k)]);
        const __m512 z4 = _mm512_fmaddsub_ps(z1, _mm512_set1_ps(twp[6]), _mm512_mul_ps(_mm512_set1_ps(twp[7]), _mm512_permute_ps(z1, 0xB1)));
        const __m512 z5 = _mm512_fmaddsub_ps(z2, _mm512_set1_ps(twp[14]), _mm512_mul_ps(_mm512_set1_ps(twp[15]), _mm512_permute_ps(z2, 0xB1)));
        const __m512 z7 = _mm512_sub_ps(z0, z5);
        const __m512 z8 = _mm512_add_ps(z0, z5);
        const __m512 z6 = _mm512_fmaddsub_ps(z3, _mm512_set1_ps(twp[22]), _mm512_mul_ps(_mm512_set1_ps(twp[23]), _mm512_permute_ps(z3, 0xB1)));
        const __m512 z9 = _mm512_sub_ps(z4, z6);
        const __m512 z10 = _mm512_add_ps(z4, z6);
        const __m512 z11 = _mm512_sub_ps(z8, z10);
        const __m512 z12 = _mm512_add_ps(z8, z10);
        const __m512 z14 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z9, 0xB1), z7);
        const __m512 z15 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z9, 0xB1), z7);
        _mm512_storeu_ps(&S[0], z12);
        _mm512_storeu_ps(&S[16], z15);
        _mm512_storeu_ps(&S[32], z11);
        _mm512_storeu_ps(&S[48], z14);
        }
        { /* PASS 1.1: legs {a*4+1} -> S[4..7] */
        const __m512 z0 = _mm512_loadu_ps(&zin[2*((size_t)1*Ls + k)]);
        const __m512 z1 = _mm512_loadu_ps(&zin[2*((size_t)5*Ls + k)]);
        const __m512 z2 = _mm512_loadu_ps(&zin[2*((size_t)9*Ls + k)]);
        const __m512 z3 = _mm512_loadu_ps(&zin[2*((size_t)13*Ls + k)]);
        const __m512 z4 = _mm512_fmaddsub_ps(z0, _mm512_set1_ps(twp[0]), _mm512_mul_ps(_mm512_set1_ps(twp[1]), _mm512_permute_ps(z0, 0xB1)));
        const __m512 z5 = _mm512_fmaddsub_ps(z1, _mm512_set1_ps(twp[8]), _mm512_mul_ps(_mm512_set1_ps(twp[9]), _mm512_permute_ps(z1, 0xB1)));
        const __m512 z6 = _mm512_fmaddsub_ps(z2, _mm512_set1_ps(twp[16]), _mm512_mul_ps(_mm512_set1_ps(twp[17]), _mm512_permute_ps(z2, 0xB1)));
        const __m512 z8 = _mm512_sub_ps(z4, z6);
        const __m512 z9 = _mm512_add_ps(z4, z6);
        const __m512 z7 = _mm512_fmaddsub_ps(z3, _mm512_set1_ps(twp[24]), _mm512_mul_ps(_mm512_set1_ps(twp[25]), _mm512_permute_ps(z3, 0xB1)));
        const __m512 z10 = _mm512_sub_ps(z5, z7);
        const __m512 z11 = _mm512_add_ps(z5, z7);
        const __m512 z12 = _mm512_sub_ps(z9, z11);
        const __m512 z13 = _mm512_add_ps(z9, z11);
        const __m512 z15 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z10, 0xB1), z8);
        const __m512 z16 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z10, 0xB1), z8);
        _mm512_storeu_ps(&S[64], z13);
        _mm512_storeu_ps(&S[80], z16);
        _mm512_storeu_ps(&S[96], z12);
        _mm512_storeu_ps(&S[112], z15);
        }
        { /* PASS 1.2: legs {a*4+2} -> S[8..11] */
        const __m512 z0 = _mm512_loadu_ps(&zin[2*((size_t)2*Ls + k)]);
        const __m512 z1 = _mm512_loadu_ps(&zin[2*((size_t)6*Ls + k)]);
        const __m512 z2 = _mm512_loadu_ps(&zin[2*((size_t)10*Ls + k)]);
        const __m512 z3 = _mm512_loadu_ps(&zin[2*((size_t)14*Ls + k)]);
        const __m512 z4 = _mm512_fmaddsub_ps(z0, _mm512_set1_ps(twp[2]), _mm512_mul_ps(_mm512_set1_ps(twp[3]), _mm512_permute_ps(z0, 0xB1)));
        const __m512 z5 = _mm512_fmaddsub_ps(z1, _mm512_set1_ps(twp[10]), _mm512_mul_ps(_mm512_set1_ps(twp[11]), _mm512_permute_ps(z1, 0xB1)));
        const __m512 z6 = _mm512_fmaddsub_ps(z2, _mm512_set1_ps(twp[18]), _mm512_mul_ps(_mm512_set1_ps(twp[19]), _mm512_permute_ps(z2, 0xB1)));
        const __m512 z8 = _mm512_sub_ps(z4, z6);
        const __m512 z9 = _mm512_add_ps(z4, z6);
        const __m512 z7 = _mm512_fmaddsub_ps(z3, _mm512_set1_ps(twp[26]), _mm512_mul_ps(_mm512_set1_ps(twp[27]), _mm512_permute_ps(z3, 0xB1)));
        const __m512 z10 = _mm512_sub_ps(z5, z7);
        const __m512 z11 = _mm512_add_ps(z5, z7);
        const __m512 z12 = _mm512_sub_ps(z9, z11);
        const __m512 z13 = _mm512_add_ps(z9, z11);
        const __m512 z15 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z10, 0xB1), z8);
        const __m512 z16 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z10, 0xB1), z8);
        _mm512_storeu_ps(&S[128], z13);
        _mm512_storeu_ps(&S[144], z16);
        _mm512_storeu_ps(&S[160], z12);
        _mm512_storeu_ps(&S[176], z15);
        }
        { /* PASS 1.3: legs {a*4+3} -> S[12..15] */
        const __m512 z0 = _mm512_loadu_ps(&zin[2*((size_t)3*Ls + k)]);
        const __m512 z1 = _mm512_loadu_ps(&zin[2*((size_t)7*Ls + k)]);
        const __m512 z2 = _mm512_loadu_ps(&zin[2*((size_t)11*Ls + k)]);
        const __m512 z3 = _mm512_loadu_ps(&zin[2*((size_t)15*Ls + k)]);
        const __m512 z4 = _mm512_fmaddsub_ps(z0, _mm512_set1_ps(twp[4]), _mm512_mul_ps(_mm512_set1_ps(twp[5]), _mm512_permute_ps(z0, 0xB1)));
        const __m512 z5 = _mm512_fmaddsub_ps(z1, _mm512_set1_ps(twp[12]), _mm512_mul_ps(_mm512_set1_ps(twp[13]), _mm512_permute_ps(z1, 0xB1)));
        const __m512 z6 = _mm512_fmaddsub_ps(z2, _mm512_set1_ps(twp[20]), _mm512_mul_ps(_mm512_set1_ps(twp[21]), _mm512_permute_ps(z2, 0xB1)));
        const __m512 z8 = _mm512_sub_ps(z4, z6);
        const __m512 z9 = _mm512_add_ps(z4, z6);
        const __m512 z7 = _mm512_fmaddsub_ps(z3, _mm512_set1_ps(twp[28]), _mm512_mul_ps(_mm512_set1_ps(twp[29]), _mm512_permute_ps(z3, 0xB1)));
        const __m512 z10 = _mm512_sub_ps(z5, z7);
        const __m512 z11 = _mm512_add_ps(z5, z7);
        const __m512 z12 = _mm512_sub_ps(z9, z11);
        const __m512 z13 = _mm512_add_ps(z9, z11);
        const __m512 z15 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z10, 0xB1), z8);
        const __m512 z16 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z10, 0xB1), z8);
        _mm512_storeu_ps(&S[192], z13);
        _mm512_storeu_ps(&S[208], z16);
        _mm512_storeu_ps(&S[224], z12);
        _mm512_storeu_ps(&S[240], z15);
        }
        { /* PASS 2.0: S[i*4+0] -> X[0 + 4*k2] */
        const __m512 z0 = _mm512_loadu_ps(&S[0]);
        const __m512 z1 = _mm512_loadu_ps(&S[64]);
        const __m512 z2 = _mm512_loadu_ps(&S[128]);
        const __m512 z3 = _mm512_loadu_ps(&S[192]);
        const __m512 z4 = _mm512_sub_ps(z0, z2);
        const __m512 z5 = _mm512_add_ps(z0, z2);
        const __m512 z6 = _mm512_sub_ps(z1, z3);
        const __m512 z7 = _mm512_add_ps(z1, z3);
        const __m512 z8 = _mm512_sub_ps(z5, z7);
        const __m512 z9 = _mm512_add_ps(z5, z7);
        const __m512 z11 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z6, 0xB1), z4);
        const __m512 z12 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z6, 0xB1), z4);
        _mm512_storeu_ps(&zout[2*((size_t)0*OLs + k)], z9);
        _mm512_storeu_ps(&zout[2*((size_t)4*OLs + k)], z12);
        _mm512_storeu_ps(&zout[2*((size_t)8*OLs + k)], z8);
        _mm512_storeu_ps(&zout[2*((size_t)12*OLs + k)], z11);
        }
        { /* PASS 2.1: S[i*4+1] -> X[1 + 4*k2] */
        const __m512 z0 = _mm512_loadu_ps(&S[16]);
        const __m512 z1 = _mm512_loadu_ps(&S[80]);
        const __m512 z2 = _mm512_loadu_ps(&S[144]);
        const __m512 z3 = _mm512_loadu_ps(&S[208]);
        const __m512 z4 = _mm512_fmadd_ps(_ZW1_c, z1, _mm512_mul_ps(_ZW1_s, _mm512_permute_ps(z1, 0xB1)));
        const __m512 z5 = _mm512_fmadd_ps(_ZW2_c, z2, _mm512_mul_ps(_ZW2_s, _mm512_permute_ps(z2, 0xB1)));
        const __m512 z7 = _mm512_sub_ps(z0, z5);
        const __m512 z8 = _mm512_add_ps(z0, z5);
        const __m512 z6 = _mm512_fmadd_ps(_ZW3_c, z3, _mm512_mul_ps(_ZW3_s, _mm512_permute_ps(z3, 0xB1)));
        const __m512 z9 = _mm512_sub_ps(z4, z6);
        const __m512 z10 = _mm512_add_ps(z4, z6);
        const __m512 z11 = _mm512_sub_ps(z8, z10);
        const __m512 z12 = _mm512_add_ps(z8, z10);
        const __m512 z14 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z9, 0xB1), z7);
        const __m512 z15 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z9, 0xB1), z7);
        _mm512_storeu_ps(&zout[2*((size_t)1*OLs + k)], z12);
        _mm512_storeu_ps(&zout[2*((size_t)5*OLs + k)], z15);
        _mm512_storeu_ps(&zout[2*((size_t)9*OLs + k)], z11);
        _mm512_storeu_ps(&zout[2*((size_t)13*OLs + k)], z14);
        }
        { /* PASS 2.2: S[i*4+2] -> X[2 + 4*k2] */
        const __m512 z0 = _mm512_loadu_ps(&S[32]);
        const __m512 z1 = _mm512_loadu_ps(&S[96]);
        const __m512 z2 = _mm512_loadu_ps(&S[160]);
        const __m512 z3 = _mm512_loadu_ps(&S[224]);
        const __m512 z4 = _mm512_fmadd_ps(_ZW2_c, z1, _mm512_mul_ps(_ZW2_s, _mm512_permute_ps(z1, 0xB1)));
        const __m512 z7 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z2, 0xB1), z0);
        const __m512 z8 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z2, 0xB1), z0);
        const __m512 z6 = _mm512_fmadd_ps(_ZW4_c, z3, _mm512_mul_ps(_ZW4_s, _mm512_permute_ps(z3, 0xB1)));
        const __m512 z9 = _mm512_sub_ps(z4, z6);
        const __m512 z10 = _mm512_add_ps(z4, z6);
        const __m512 z11 = _mm512_sub_ps(z8, z10);
        const __m512 z12 = _mm512_add_ps(z8, z10);
        const __m512 z14 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z9, 0xB1), z7);
        const __m512 z15 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z9, 0xB1), z7);
        _mm512_storeu_ps(&zout[2*((size_t)2*OLs + k)], z12);
        _mm512_storeu_ps(&zout[2*((size_t)6*OLs + k)], z15);
        _mm512_storeu_ps(&zout[2*((size_t)10*OLs + k)], z11);
        _mm512_storeu_ps(&zout[2*((size_t)14*OLs + k)], z14);
        }
        { /* PASS 2.3: S[i*4+3] -> X[3 + 4*k2] */
        const __m512 z0 = _mm512_loadu_ps(&S[48]);
        const __m512 z1 = _mm512_loadu_ps(&S[112]);
        const __m512 z2 = _mm512_loadu_ps(&S[176]);
        const __m512 z3 = _mm512_loadu_ps(&S[240]);
        const __m512 z4 = _mm512_fmadd_ps(_ZW3_c, z1, _mm512_mul_ps(_ZW3_s, _mm512_permute_ps(z1, 0xB1)));
        const __m512 z5 = _mm512_fmadd_ps(_ZW4_c, z2, _mm512_mul_ps(_ZW4_s, _mm512_permute_ps(z2, 0xB1)));
        const __m512 z7 = _mm512_sub_ps(z0, z5);
        const __m512 z8 = _mm512_add_ps(z0, z5);
        const __m512 z6 = _mm512_fmadd_ps(_ZW5_c, z3, _mm512_mul_ps(_ZW5_s, _mm512_permute_ps(z3, 0xB1)));
        const __m512 z9 = _mm512_sub_ps(z4, z6);
        const __m512 z10 = _mm512_add_ps(z4, z6);
        const __m512 z11 = _mm512_sub_ps(z8, z10);
        const __m512 z12 = _mm512_add_ps(z8, z10);
        const __m512 z14 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z9, 0xB1), z7);
        const __m512 z15 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z9, 0xB1), z7);
        _mm512_storeu_ps(&zout[2*((size_t)3*OLs + k)], z12);
        _mm512_storeu_ps(&zout[2*((size_t)7*OLs + k)], z15);
        _mm512_storeu_ps(&zout[2*((size_t)11*OLs + k)], z11);
        _mm512_storeu_ps(&zout[2*((size_t)15*OLs + k)], z14);
        }
    }
    if (k < count) {  /* FP32 tail: 1..7 leftover complex in ONE k-masked zmm pass */
        const __mmask16 _tm = (__mmask16)((1u << (2u * (unsigned)(count - k))) - 1u);
        const __m512 z0 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)0*Ls + k)]);
        const __m512 z1 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)1*Ls + k)]);
        const __m512 z3 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)2*Ls + k)]);
        const __m512 z5 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)3*Ls + k)]);
        const __m512 z7 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)4*Ls + k)]);
        const __m512 z9 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)5*Ls + k)]);
        const __m512 z11 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)6*Ls + k)]);
        const __m512 z13 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)7*Ls + k)]);
        const __m512 z15 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)8*Ls + k)]);
        const __m512 z17 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)9*Ls + k)]);
        const __m512 z19 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)10*Ls + k)]);
        const __m512 z21 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)11*Ls + k)]);
        const __m512 z23 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)12*Ls + k)]);
        const __m512 z25 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)13*Ls + k)]);
        const __m512 z27 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)14*Ls + k)]);
        const __m512 z29 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)15*Ls + k)]);
        const __m512 z2 = _mm512_fmaddsub_ps(z1, _mm512_set1_ps(twp[0]), _mm512_mul_ps(_mm512_set1_ps(twp[1]), _mm512_permute_ps(z1, 0xB1)));
        const __m512 z4 = _mm512_fmaddsub_ps(z3, _mm512_set1_ps(twp[2]), _mm512_mul_ps(_mm512_set1_ps(twp[3]), _mm512_permute_ps(z3, 0xB1)));
        const __m512 z6 = _mm512_fmaddsub_ps(z5, _mm512_set1_ps(twp[4]), _mm512_mul_ps(_mm512_set1_ps(twp[5]), _mm512_permute_ps(z5, 0xB1)));
        const __m512 z8 = _mm512_fmaddsub_ps(z7, _mm512_set1_ps(twp[6]), _mm512_mul_ps(_mm512_set1_ps(twp[7]), _mm512_permute_ps(z7, 0xB1)));
        const __m512 z10 = _mm512_fmaddsub_ps(z9, _mm512_set1_ps(twp[8]), _mm512_mul_ps(_mm512_set1_ps(twp[9]), _mm512_permute_ps(z9, 0xB1)));
        const __m512 z12 = _mm512_fmaddsub_ps(z11, _mm512_set1_ps(twp[10]), _mm512_mul_ps(_mm512_set1_ps(twp[11]), _mm512_permute_ps(z11, 0xB1)));
        const __m512 z14 = _mm512_fmaddsub_ps(z13, _mm512_set1_ps(twp[12]), _mm512_mul_ps(_mm512_set1_ps(twp[13]), _mm512_permute_ps(z13, 0xB1)));
        const __m512 z16 = _mm512_fmaddsub_ps(z15, _mm512_set1_ps(twp[14]), _mm512_mul_ps(_mm512_set1_ps(twp[15]), _mm512_permute_ps(z15, 0xB1)));
        const __m512 z31 = _mm512_sub_ps(z0, z16);
        const __m512 z32 = _mm512_add_ps(z0, z16);
        const __m512 z18 = _mm512_fmaddsub_ps(z17, _mm512_set1_ps(twp[16]), _mm512_mul_ps(_mm512_set1_ps(twp[17]), _mm512_permute_ps(z17, 0xB1)));
        const __m512 z63 = _mm512_add_ps(z2, z18);
        const __m512 z62 = _mm512_sub_ps(z2, z18);
        const __m512 z20 = _mm512_fmaddsub_ps(z19, _mm512_set1_ps(twp[18]), _mm512_mul_ps(_mm512_set1_ps(twp[19]), _mm512_permute_ps(z19, 0xB1)));
        const __m512 z40 = _mm512_sub_ps(z4, z20);
        const __m512 z41 = _mm512_add_ps(z4, z20);
        const __m512 z22 = _mm512_fmaddsub_ps(z21, _mm512_set1_ps(twp[20]), _mm512_mul_ps(_mm512_set1_ps(twp[21]), _mm512_permute_ps(z21, 0xB1)));
        const __m512 z71 = _mm512_sub_ps(z6, z22);
        const __m512 z72 = _mm512_add_ps(z6, z22);
        const __m512 z24 = _mm512_fmaddsub_ps(z23, _mm512_set1_ps(twp[22]), _mm512_mul_ps(_mm512_set1_ps(twp[23]), _mm512_permute_ps(z23, 0xB1)));
        const __m512 z33 = _mm512_sub_ps(z8, z24);
        const __m512 z34 = _mm512_add_ps(z8, z24);
        const __m512 z35 = _mm512_sub_ps(z32, z34);
        const __m512 z36 = _mm512_add_ps(z32, z34);
        const __m512 z38 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z33, 0xB1), z31);
        const __m512 z39 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z33, 0xB1), z31);
        const __m512 z26 = _mm512_fmaddsub_ps(z25, _mm512_set1_ps(twp[24]), _mm512_mul_ps(_mm512_set1_ps(twp[25]), _mm512_permute_ps(z25, 0xB1)));
        const __m512 z64 = _mm512_sub_ps(z10, z26);
        const __m512 z65 = _mm512_add_ps(z10, z26);
        const __m512 z66 = _mm512_sub_ps(z63, z65);
        const __m512 z67 = _mm512_add_ps(z63, z65);
        const __m512 z69 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z64, 0xB1), z62);
        const __m512 z70 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z64, 0xB1), z62);
        const __m512 z28 = _mm512_fmaddsub_ps(z27, _mm512_set1_ps(twp[26]), _mm512_mul_ps(_mm512_set1_ps(twp[27]), _mm512_permute_ps(z27, 0xB1)));
        const __m512 z42 = _mm512_sub_ps(z12, z28);
        const __m512 z43 = _mm512_add_ps(z12, z28);
        const __m512 z47 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z42, 0xB1), z40);
        const __m512 z48 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z42, 0xB1), z40);
        const __m512 z44 = _mm512_sub_ps(z41, z43);
        const __m512 z58 = _mm512_xor_ps(_mm512_permute_ps(z47, 0xB1), _M_RE);
        const __m512 z45 = _mm512_add_ps(z41, z43);
        const __m512 z52 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z48, 0xB1), z48);
        const __m512 z59 = _mm512_sub_ps(z58, z47);
        const __m512 z49 = _mm512_sub_ps(z36, z45);
        const __m512 z50 = _mm512_add_ps(z36, z45);
        const __m512 z53 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z52, z39);
        const __m512 z54 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z52, z39);
        const __m512 z56 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z44, 0xB1), z35);
        const __m512 z57 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z44, 0xB1), z35);
        const __m512 z60 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z59, z38);
        const __m512 z61 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z59, z38);
        const __m512 z30 = _mm512_fmaddsub_ps(z29, _mm512_set1_ps(twp[28]), _mm512_mul_ps(_mm512_set1_ps(twp[29]), _mm512_permute_ps(z29, 0xB1)));
        const __m512 z73 = _mm512_sub_ps(z14, z30);
        const __m512 z74 = _mm512_add_ps(z14, z30);
        const __m512 z75 = _mm512_sub_ps(z72, z74);
        const __m512 z78 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z73, 0xB1), z71);
        const __m512 z79 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z73, 0xB1), z71);
        const __m512 z89 = _mm512_xor_ps(_mm512_permute_ps(z78, 0xB1), _M_RE);
        const __m512 z76 = _mm512_add_ps(z72, z74);
        const __m512 z83 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z79, 0xB1), z79);
        const __m512 z87 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z75, 0xB1), z66);
        const __m512 z88 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z75, 0xB1), z66);
        const __m512 z90 = _mm512_sub_ps(z89, z78);
        const __m512 z80 = _mm512_sub_ps(z67, z76);
        const __m512 z84 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z83, z70);
        const __m512 z85 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z83, z70);
        const __m512 z91 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z90, z69);
        const __m512 z92 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z90, z69);
        const __m512 z111 = _mm512_xor_ps(_mm512_permute_ps(z87, 0xB1), _M_RE);
        const __m512 z81 = _mm512_add_ps(z67, z76);
        const __m512 z93 = _mm512_sub_ps(z50, z81);
        const __m512 z94 = _mm512_add_ps(z50, z81);
        const __m512 z95 = _mm512_fmadd_ps(_ZW1_c, z85, _mm512_mul_ps(_ZW1_s, _mm512_permute_ps(z85, 0xB1)));
        const __m512 z96 = _mm512_sub_ps(z54, z95);
        const __m512 z97 = _mm512_add_ps(z54, z95);
        const __m512 z102 = _mm512_fmadd_ps(_ZW3_c, z92, _mm512_mul_ps(_ZW3_s, _mm512_permute_ps(z92, 0xB1)));
        const __m512 z103 = _mm512_sub_ps(z61, z102);
        const __m512 z104 = _mm512_add_ps(z61, z102);
        const __m512 z106 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z80, 0xB1), z49);
        const __m512 z107 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z80, 0xB1), z49);
        const __m512 z108 = _mm512_fmadd_ps(_ZW6_c, z84, _mm512_mul_ps(_ZW6_s, _mm512_permute_ps(z84, 0xB1)));
        const __m512 z109 = _mm512_sub_ps(z53, z108);
        const __m512 z110 = _mm512_add_ps(z53, z108);
        const __m512 z115 = _mm512_fmadd_ps(_ZW7_c, z91, _mm512_mul_ps(_ZW7_s, _mm512_permute_ps(z91, 0xB1)));
        const __m512 z116 = _mm512_sub_ps(z60, z115);
        const __m512 z117 = _mm512_add_ps(z60, z115);
        const __m512 z99 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z88, 0xB1), z88);
        const __m512 z100 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z99, z57);
        const __m512 z101 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z99, z57);
        const __m512 z112 = _mm512_sub_ps(z111, z87);
        const __m512 z113 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z112, z56);
        const __m512 z114 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z112, z56);
        _mm512_mask_storeu_ps(&zout[2*((size_t)0*OLs + k)], _tm, z94);
        _mm512_mask_storeu_ps(&zout[2*((size_t)1*OLs + k)], _tm, z97);
        _mm512_mask_storeu_ps(&zout[2*((size_t)2*OLs + k)], _tm, z101);
        _mm512_mask_storeu_ps(&zout[2*((size_t)3*OLs + k)], _tm, z104);
        _mm512_mask_storeu_ps(&zout[2*((size_t)4*OLs + k)], _tm, z107);
        _mm512_mask_storeu_ps(&zout[2*((size_t)5*OLs + k)], _tm, z110);
        _mm512_mask_storeu_ps(&zout[2*((size_t)6*OLs + k)], _tm, z114);
        _mm512_mask_storeu_ps(&zout[2*((size_t)7*OLs + k)], _tm, z117);
        _mm512_mask_storeu_ps(&zout[2*((size_t)8*OLs + k)], _tm, z93);
        _mm512_mask_storeu_ps(&zout[2*((size_t)9*OLs + k)], _tm, z96);
        _mm512_mask_storeu_ps(&zout[2*((size_t)10*OLs + k)], _tm, z100);
        _mm512_mask_storeu_ps(&zout[2*((size_t)11*OLs + k)], _tm, z103);
        _mm512_mask_storeu_ps(&zout[2*((size_t)12*OLs + k)], _tm, z106);
        _mm512_mask_storeu_ps(&zout[2*((size_t)13*OLs + k)], _tm, z109);
        _mm512_mask_storeu_ps(&zout[2*((size_t)14*OLs + k)], _tm, z113);
        _mm512_mask_storeu_ps(&zout[2*((size_t)15*OLs + k)], _tm, z116);
    }
    twp += 30;
    zin += 2 * Gs;
    zout += 2 * Gs;
    }
}
