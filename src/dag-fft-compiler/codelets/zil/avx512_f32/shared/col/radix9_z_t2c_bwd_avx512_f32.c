/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix9_z_t2c_bwd_avx512_f32 - one backward stage of radix 9, in place, with one twiddle for
 * each leg and group.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   One call is one stage, in place, over OGs groups that stand Gs apart. For group d the 9 legs
 *   start at zin + 2*(l*Ls + d*Gs), l = 0..8, and `count` is the number of adjacent columns of a
 *   group. Leg l, for l = 1..8, is multiplied by its twiddle, and then the backward DFT of the
 *   legs is taken. Output p goes to the place of leg p. The backward DFT is not normalized. A
 *   column chain of a 2D plan passes the digits of its stage as the groups, with Gs the distance
 *   between two rows; the flat chain passes its blocks.
 *   tw_re holds, for each group d and each leg 1..8, one record [c, s] of two floats: the twiddle
 *   c + i s, which the kernel broadcasts to all the columns. The caller builds the table,
 *   conjugated, and runs the stages of a chain in reverse. tw_im is not used.
 *   Any count of at least 1, for each group. The main loop takes 8 columns for each iteration;
 *   what it leaves: 1 to 7 columns in one masked 512-bit pass.
 *   The odd transform is taken in passes. Pass 1 forms the sums and the differences of the pairs
 *   of legs l and 9 - l, stores output 0, and parks the pairs in the array S[] on the stack. The
 *   later passes each take a block of 6 pairs of outputs p and 9 - p and read the parked values
 *   back. So the kernel holds about 12 values at once, where a body of one pass opens the sums of
 *   all 9 outputs together.
 *
 * Figures, one iteration of the main loop: 8 columns
 *   register width         512 bits (zmm): 16 floats in a register, 32 registers
 *   arithmetic             48: 20 add/sub, 8 mul, 16 fused multiply-add, 4 sign flips
 *   shuffles               12
 *   loads / stores         12 / 18, and 24 broadcasts of a scalar
 *   values alive at once   10 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   gen_radix.exe 9 --cil-t2c --cil-bwd --isa avx512_f32 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m512 _M_RE = { -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f };  /* negate re lanes: x*(+i) */
static const __m512 _ZW0_c = { 0.642787635f, 0.642787635f, 0.642787635f, 0.642787635f, 0.642787635f, 0.642787635f, 0.642787635f, 0.642787635f, 0.642787635f, 0.642787635f, 0.642787635f, 0.642787635f, 0.642787635f, 0.642787635f, 0.642787635f, 0.642787635f };
static const __m512 _ZW0_s = { -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f };
static const __m512 _ZW1_c = { 0.98480773f, 0.98480773f, 0.98480773f, 0.98480773f, 0.98480773f, 0.98480773f, 0.98480773f, 0.98480773f, 0.98480773f, 0.98480773f, 0.98480773f, 0.98480773f, 0.98480773f, 0.98480773f, 0.98480773f, 0.98480773f };
static const __m512 _ZW1_s = { -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f };
static const __m512 _ZW2_c = { 0.342020154f, 0.342020154f, 0.342020154f, 0.342020154f, 0.342020154f, 0.342020154f, 0.342020154f, 0.342020154f, 0.342020154f, 0.342020154f, 0.342020154f, 0.342020154f, 0.342020154f, 0.342020154f, 0.342020154f, 0.342020154f };
static const __m512 _ZW2_s = { -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f };
static const __m512 _ZW3_c = { 0.866025388f, 0.866025388f, 0.866025388f, 0.866025388f, 0.866025388f, 0.866025388f, 0.866025388f, 0.866025388f, 0.866025388f, 0.866025388f, 0.866025388f, 0.866025388f, 0.866025388f, 0.866025388f, 0.866025388f, 0.866025388f };
static const __m512 _ZW3_s = { -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f };
static const __m512 _ZW4_c = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW4_s = { -0.98480773f, 0.98480773f, -0.98480773f, 0.98480773f, -0.98480773f, 0.98480773f, -0.98480773f, 0.98480773f, -0.98480773f, 0.98480773f, -0.98480773f, 0.98480773f, -0.98480773f, 0.98480773f, -0.98480773f, 0.98480773f };
static const __m512 _ZW5_c = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW5_s = { -0.342020154f, 0.342020154f, -0.342020154f, 0.342020154f, -0.342020154f, 0.342020154f, -0.342020154f, 0.342020154f, -0.342020154f, 0.342020154f, -0.342020154f, 0.342020154f, -0.342020154f, 0.342020154f, -0.342020154f, 0.342020154f };
static const __m512 _ZW6_c = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW6_s = { -0.642787635f, 0.642787635f, -0.642787635f, 0.642787635f, -0.642787635f, 0.642787635f, -0.642787635f, 0.642787635f, -0.642787635f, 0.642787635f, -0.642787635f, 0.642787635f, -0.642787635f, 0.642787635f, -0.642787635f, 0.642787635f };
static const __m512 _ZW7_c = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW7_s = { -0.866025388f, 0.866025388f, -0.866025388f, 0.866025388f, -0.866025388f, 0.866025388f, -0.866025388f, 0.866025388f, -0.866025388f, 0.866025388f, -0.866025388f, 0.866025388f, -0.866025388f, 0.866025388f, -0.866025388f, 0.866025388f };
static const __m512 _ZW8_c = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW8_s = { -0.866025388f, 0.866025388f, -0.866025388f, 0.866025388f, -0.866025388f, 0.866025388f, -0.866025388f, 0.866025388f, -0.866025388f, 0.866025388f, -0.866025388f, 0.866025388f, -0.866025388f, 0.866025388f, -0.866025388f, 0.866025388f };
static const __m512 _ZW9_c = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW9_s = { -0.98480773f, 0.98480773f, -0.98480773f, 0.98480773f, -0.98480773f, 0.98480773f, -0.98480773f, 0.98480773f, -0.98480773f, 0.98480773f, -0.98480773f, 0.98480773f, -0.98480773f, 0.98480773f, -0.98480773f, 0.98480773f };
/* odd blocked: the weights of output m (row m-1) at term i (column i), cos / sin of 2*pi*((i+1)*m mod 9)/9 */
static const double _ODDC_9[4][4] = {
  { 0.76604444311897801, 0.17364817766693041, -0.49999999999999978, -0.93969262078590832 },
  { 0.17364817766693041, -0.93969262078590832, -0.50000000000000044, 0.76604444311897779 },
  { -0.49999999999999978, -0.50000000000000044, 1, -0.49999999999999978 },
  { -0.93969262078590832, 0.76604444311897779, -0.49999999999999978, 0.17364817766692997 }
};
static const double _ODDS_9[4][4] = {
  { 0.64278760968653925, 0.98480775301220802, 0.86602540378443871, 0.34202014332566888 },
  { 0.98480775301220802, 0.34202014332566888, -0.86602540378443837, -0.64278760968653958 },
  { 0.86602540378443871, -0.86602540378443837, 0, 0.86602540378443871 },
  { 0.34202014332566888, -0.64278760968653958, 0.86602540378443871, -0.98480775301220813 }
};

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix9_z_t2c_bwd_avx512_f32(
    const float *            zin,
    const float *            zin_unused,
    float       *            zout,
    float       *            zout_unused,
    const float * tw_re, const float * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im;
    float S[144];  /* half-DFT spill: function-scope, L1-hot across iterations */
    const float *twp = tw_re;
    for (size_t d = 0; d < OGs; d++) {
    size_t k = 0;
    for (; k + 8 <= count; k += 8) {
        { /* ODD PASS 1: legs -> X[0], pairs -> S[0..8] */
        const __m512 z0 = _mm512_loadu_ps(&zin[2*((size_t)0*Ls + k)]);
        const __m512 z1 = _mm512_loadu_ps(&zin[2*((size_t)1*Ls + k)]);
        const __m512 z2 = _mm512_loadu_ps(&zin[2*((size_t)2*Ls + k)]);
        const __m512 z3 = _mm512_loadu_ps(&zin[2*((size_t)3*Ls + k)]);
        const __m512 z4 = _mm512_loadu_ps(&zin[2*((size_t)4*Ls + k)]);
        const __m512 z5 = _mm512_loadu_ps(&zin[2*((size_t)5*Ls + k)]);
        const __m512 z6 = _mm512_loadu_ps(&zin[2*((size_t)6*Ls + k)]);
        const __m512 z7 = _mm512_loadu_ps(&zin[2*((size_t)7*Ls + k)]);
        const __m512 z8 = _mm512_loadu_ps(&zin[2*((size_t)8*Ls + k)]);
        const __m512 z9 = _mm512_fmaddsub_ps(z1, _mm512_set1_ps(twp[0]), _mm512_mul_ps(_mm512_set1_ps(twp[1]), _mm512_permute_ps(z1, 0xB1)));
        const __m512 z10 = _mm512_fmaddsub_ps(z2, _mm512_set1_ps(twp[2]), _mm512_mul_ps(_mm512_set1_ps(twp[3]), _mm512_permute_ps(z2, 0xB1)));
        const __m512 z11 = _mm512_fmaddsub_ps(z3, _mm512_set1_ps(twp[4]), _mm512_mul_ps(_mm512_set1_ps(twp[5]), _mm512_permute_ps(z3, 0xB1)));
        const __m512 z12 = _mm512_fmaddsub_ps(z4, _mm512_set1_ps(twp[6]), _mm512_mul_ps(_mm512_set1_ps(twp[7]), _mm512_permute_ps(z4, 0xB1)));
        const __m512 z13 = _mm512_fmaddsub_ps(z5, _mm512_set1_ps(twp[8]), _mm512_mul_ps(_mm512_set1_ps(twp[9]), _mm512_permute_ps(z5, 0xB1)));
        const __m512 z27 = _mm512_sub_ps(z12, z13);
        const __m512 z28 = _mm512_xor_ps(_mm512_permute_ps(z27, 0xB1), _M_RE);
        const __m512 z20 = _mm512_add_ps(z12, z13);
        const __m512 z14 = _mm512_fmaddsub_ps(z6, _mm512_set1_ps(twp[10]), _mm512_mul_ps(_mm512_set1_ps(twp[11]), _mm512_permute_ps(z6, 0xB1)));
        const __m512 z25 = _mm512_sub_ps(z11, z14);
        const __m512 z26 = _mm512_xor_ps(_mm512_permute_ps(z25, 0xB1), _M_RE);
        const __m512 z19 = _mm512_add_ps(z11, z14);
        const __m512 z15 = _mm512_fmaddsub_ps(z7, _mm512_set1_ps(twp[12]), _mm512_mul_ps(_mm512_set1_ps(twp[13]), _mm512_permute_ps(z7, 0xB1)));
        const __m512 z23 = _mm512_sub_ps(z10, z15);
        const __m512 z24 = _mm512_xor_ps(_mm512_permute_ps(z23, 0xB1), _M_RE);
        const __m512 z18 = _mm512_add_ps(z10, z15);
        const __m512 z16 = _mm512_fmaddsub_ps(z8, _mm512_set1_ps(twp[14]), _mm512_mul_ps(_mm512_set1_ps(twp[15]), _mm512_permute_ps(z8, 0xB1)));
        const __m512 z21 = _mm512_sub_ps(z9, z16);
        const __m512 z22 = _mm512_xor_ps(_mm512_permute_ps(z21, 0xB1), _M_RE);
        const __m512 z17 = _mm512_add_ps(z9, z16);
        const __m512 z29 = _mm512_add_ps(z0, z17);
        const __m512 z30 = _mm512_add_ps(z29, z18);
        const __m512 z31 = _mm512_add_ps(z30, z19);
        const __m512 z32 = _mm512_add_ps(z31, z20);
        _mm512_storeu_ps(&zout[2*((size_t)0*OLs + k)], z32);
        _mm512_storeu_ps(&S[0], z0);
        _mm512_storeu_ps(&S[16], z17);
        _mm512_storeu_ps(&S[32], z18);
        _mm512_storeu_ps(&S[48], z19);
        _mm512_storeu_ps(&S[64], z20);
        _mm512_storeu_ps(&S[80], z22);
        _mm512_storeu_ps(&S[96], z24);
        _mm512_storeu_ps(&S[112], z26);
        _mm512_storeu_ps(&S[128], z28);
        }
        { /* ODD PASS 2: output pairs m = 1..4, term loop over S[] */
        const __m512 x0 = _mm512_loadu_ps(&S[0]);
        __m512 p0 = x0;
        __m512 q0 = _mm512_set1_ps(0.0);
        __m512 p1 = x0;
        __m512 q1 = _mm512_set1_ps(0.0);
        __m512 p2 = x0;
        __m512 q2 = _mm512_set1_ps(0.0);
        __m512 p3 = x0;
        __m512 q3 = _mm512_set1_ps(0.0);
        for (int i = 0; i < 4; i++) {
            const __m512 sv = _mm512_loadu_ps(&S[16 * (1 + i)]);
            const __m512 rv = _mm512_loadu_ps(&S[16 * (5 + i)]);
            p0 = _mm512_fmadd_ps(_mm512_set1_ps(_ODDC_9[0][i]), sv, p0);
            q0 = _mm512_fmadd_ps(_mm512_set1_ps(_ODDS_9[0][i]), rv, q0);
            p1 = _mm512_fmadd_ps(_mm512_set1_ps(_ODDC_9[1][i]), sv, p1);
            q1 = _mm512_fmadd_ps(_mm512_set1_ps(_ODDS_9[1][i]), rv, q1);
            p2 = _mm512_fmadd_ps(_mm512_set1_ps(_ODDC_9[2][i]), sv, p2);
            q2 = _mm512_fmadd_ps(_mm512_set1_ps(_ODDS_9[2][i]), rv, q2);
            p3 = _mm512_fmadd_ps(_mm512_set1_ps(_ODDC_9[3][i]), sv, p3);
            q3 = _mm512_fmadd_ps(_mm512_set1_ps(_ODDS_9[3][i]), rv, q3);
        }
        const __m512 a0 = _mm512_add_ps(p0, q0);
        const __m512 b0 = _mm512_sub_ps(p0, q0);
        const __m512 oa0 = a0;
        _mm512_storeu_ps(&zout[2*((size_t)1*OLs + k)], oa0);
        const __m512 ob0 = b0;
        _mm512_storeu_ps(&zout[2*((size_t)8*OLs + k)], ob0);
        const __m512 a1 = _mm512_add_ps(p1, q1);
        const __m512 b1 = _mm512_sub_ps(p1, q1);
        const __m512 oa1 = a1;
        _mm512_storeu_ps(&zout[2*((size_t)2*OLs + k)], oa1);
        const __m512 ob1 = b1;
        _mm512_storeu_ps(&zout[2*((size_t)7*OLs + k)], ob1);
        const __m512 a2 = _mm512_add_ps(p2, q2);
        const __m512 b2 = _mm512_sub_ps(p2, q2);
        const __m512 oa2 = a2;
        _mm512_storeu_ps(&zout[2*((size_t)3*OLs + k)], oa2);
        const __m512 ob2 = b2;
        _mm512_storeu_ps(&zout[2*((size_t)6*OLs + k)], ob2);
        const __m512 a3 = _mm512_add_ps(p3, q3);
        const __m512 b3 = _mm512_sub_ps(p3, q3);
        const __m512 oa3 = a3;
        _mm512_storeu_ps(&zout[2*((size_t)4*OLs + k)], oa3);
        const __m512 ob3 = b3;
        _mm512_storeu_ps(&zout[2*((size_t)5*OLs + k)], ob3);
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
        const __m512 z2 = _mm512_fmaddsub_ps(z1, _mm512_set1_ps(twp[0]), _mm512_mul_ps(_mm512_set1_ps(twp[1]), _mm512_permute_ps(z1, 0xB1)));
        const __m512 z4 = _mm512_fmaddsub_ps(z3, _mm512_set1_ps(twp[2]), _mm512_mul_ps(_mm512_set1_ps(twp[3]), _mm512_permute_ps(z3, 0xB1)));
        const __m512 z6 = _mm512_fmaddsub_ps(z5, _mm512_set1_ps(twp[4]), _mm512_mul_ps(_mm512_set1_ps(twp[5]), _mm512_permute_ps(z5, 0xB1)));
        const __m512 z8 = _mm512_fmaddsub_ps(z7, _mm512_set1_ps(twp[6]), _mm512_mul_ps(_mm512_set1_ps(twp[7]), _mm512_permute_ps(z7, 0xB1)));
        const __m512 z10 = _mm512_fmaddsub_ps(z9, _mm512_set1_ps(twp[8]), _mm512_mul_ps(_mm512_set1_ps(twp[9]), _mm512_permute_ps(z9, 0xB1)));
        const __m512 z27 = _mm512_sub_ps(z8, z10);
        const __m512 z20 = _mm512_add_ps(z8, z10);
        const __m512 z12 = _mm512_fmaddsub_ps(z11, _mm512_set1_ps(twp[10]), _mm512_mul_ps(_mm512_set1_ps(twp[11]), _mm512_permute_ps(z11, 0xB1)));
        const __m512 z25 = _mm512_sub_ps(z6, z12);
        const __m512 z19 = _mm512_add_ps(z6, z12);
        const __m512 z14 = _mm512_fmaddsub_ps(z13, _mm512_set1_ps(twp[12]), _mm512_mul_ps(_mm512_set1_ps(twp[13]), _mm512_permute_ps(z13, 0xB1)));
        const __m512 z23 = _mm512_sub_ps(z4, z14);
        const __m512 z18 = _mm512_add_ps(z4, z14);
        const __m512 z16 = _mm512_fmaddsub_ps(z15, _mm512_set1_ps(twp[14]), _mm512_mul_ps(_mm512_set1_ps(twp[15]), _mm512_permute_ps(z15, 0xB1)));
        const __m512 z21 = _mm512_sub_ps(z2, z16);
        const __m512 z17 = _mm512_add_ps(z2, z16);
        const __m512 z22 = _mm512_xor_ps(_mm512_permute_ps(z21, 0xB1), _M_RE);
        const __m512 z33 = _mm512_fmadd_ps(_mm512_set1_ps(0.766044438f), z17, z0);
        const __m512 z34 = _mm512_mul_ps(_ZW0_c, z22);
        const __m512 z43 = _mm512_fmadd_ps(_mm512_set1_ps(0.173648179f), z17, z0);
        const __m512 z44 = _mm512_mul_ps(_ZW1_c, z22);
        const __m512 z53 = _mm512_fnmadd_ps(_mm512_set1_ps(0.5f), z17, z0);
        const __m512 z62 = _mm512_fnmadd_ps(_mm512_set1_ps(0.939692616f), z17, z0);
        const __m512 z63 = _mm512_mul_ps(_ZW2_c, z22);
        const __m512 z29 = _mm512_add_ps(z0, z17);
        const __m512 z54 = _mm512_mul_ps(_ZW3_c, z22);
        const __m512 z35 = _mm512_fmadd_ps(_mm512_set1_ps(0.173648179f), z18, z33);
        const __m512 z36 = _mm512_fmadd_ps(_ZW4_s, _mm512_permute_ps(z23, 0xB1), z34);
        const __m512 z45 = _mm512_fnmadd_ps(_mm512_set1_ps(0.939692616f), z18, z43);
        const __m512 z46 = _mm512_fmadd_ps(_ZW5_s, _mm512_permute_ps(z23, 0xB1), z44);
        const __m512 z55 = _mm512_fnmadd_ps(_mm512_set1_ps(0.5f), z18, z53);
        const __m512 z64 = _mm512_fmadd_ps(_mm512_set1_ps(0.766044438f), z18, z62);
        const __m512 z65 = _mm512_fnmadd_ps(_ZW6_s, _mm512_permute_ps(z23, 0xB1), z63);
        const __m512 z30 = _mm512_add_ps(z29, z18);
        const __m512 z37 = _mm512_fnmadd_ps(_mm512_set1_ps(0.5f), z19, z35);
        const __m512 z38 = _mm512_fmadd_ps(_ZW7_s, _mm512_permute_ps(z25, 0xB1), z36);
        const __m512 z47 = _mm512_fnmadd_ps(_mm512_set1_ps(0.5f), z19, z45);
        const __m512 z48 = _mm512_fnmadd_ps(_ZW8_s, _mm512_permute_ps(z25, 0xB1), z46);
        const __m512 z56 = _mm512_fnmadd_ps(_ZW8_s, _mm512_permute_ps(z23, 0xB1), z54);
        const __m512 z57 = _mm512_add_ps(z55, z19);
        const __m512 z66 = _mm512_fnmadd_ps(_mm512_set1_ps(0.5f), z19, z64);
        const __m512 z67 = _mm512_fmadd_ps(_ZW7_s, _mm512_permute_ps(z25, 0xB1), z65);
        const __m512 z31 = _mm512_add_ps(z30, z19);
        const __m512 z32 = _mm512_add_ps(z31, z20);
        const __m512 z39 = _mm512_fnmadd_ps(_mm512_set1_ps(0.939692616f), z20, z37);
        const __m512 z40 = _mm512_fmadd_ps(_ZW5_s, _mm512_permute_ps(z27, 0xB1), z38);
        const __m512 z41 = _mm512_sub_ps(z39, z40);
        const __m512 z42 = _mm512_add_ps(z39, z40);
        const __m512 z49 = _mm512_fmadd_ps(_mm512_set1_ps(0.766044438f), z20, z47);
        const __m512 z50 = _mm512_fnmadd_ps(_ZW6_s, _mm512_permute_ps(z27, 0xB1), z48);
        const __m512 z51 = _mm512_sub_ps(z49, z50);
        const __m512 z52 = _mm512_add_ps(z49, z50);
        const __m512 z58 = _mm512_fnmadd_ps(_mm512_set1_ps(0.5f), z20, z57);
        const __m512 z59 = _mm512_fmadd_ps(_ZW7_s, _mm512_permute_ps(z27, 0xB1), z56);
        const __m512 z60 = _mm512_sub_ps(z58, z59);
        const __m512 z61 = _mm512_add_ps(z58, z59);
        const __m512 z68 = _mm512_fmadd_ps(_mm512_set1_ps(0.173648179f), z20, z66);
        const __m512 z69 = _mm512_fnmadd_ps(_ZW9_s, _mm512_permute_ps(z27, 0xB1), z67);
        const __m512 z70 = _mm512_sub_ps(z68, z69);
        const __m512 z71 = _mm512_add_ps(z68, z69);
        _mm512_mask_storeu_ps(&zout[2*((size_t)0*OLs + k)], _tm, z32);
        _mm512_mask_storeu_ps(&zout[2*((size_t)1*OLs + k)], _tm, z42);
        _mm512_mask_storeu_ps(&zout[2*((size_t)2*OLs + k)], _tm, z52);
        _mm512_mask_storeu_ps(&zout[2*((size_t)3*OLs + k)], _tm, z61);
        _mm512_mask_storeu_ps(&zout[2*((size_t)4*OLs + k)], _tm, z71);
        _mm512_mask_storeu_ps(&zout[2*((size_t)5*OLs + k)], _tm, z70);
        _mm512_mask_storeu_ps(&zout[2*((size_t)6*OLs + k)], _tm, z60);
        _mm512_mask_storeu_ps(&zout[2*((size_t)7*OLs + k)], _tm, z51);
        _mm512_mask_storeu_ps(&zout[2*((size_t)8*OLs + k)], _tm, z41);
    }
    twp += 16;
    zin += 2 * Gs;
    zout += 2 * Gs;
    }
}
