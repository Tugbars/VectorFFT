/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix9_z_t2c_fwd_avx2_f32 - one forward stage of radix 9, in place, with one twiddle for each
 * leg and group.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   One call is one stage, in place, over OGs groups that stand Gs apart. For group d the 9 legs
 *   start at zin + 2*(l*Ls + d*Gs), l = 0..8, and `count` is the number of adjacent columns of a
 *   group. The forward DFT of the legs is taken, and then output p, for p = 1..8, is multiplied
 *   by its twiddle. Output p goes to the place of leg p. A column chain of a 2D plan passes the
 *   digits of its stage as the groups, with Gs the distance between two rows; the flat chain
 *   passes its blocks.
 *   tw_re holds, for each group d and each leg 1..8, one record [c, s] of two floats: the twiddle
 *   c + i s, which the kernel broadcasts to all the columns. The caller builds the table. tw_im
 *   is not used.
 *   Any count of at least 1, for each group. The main loop takes 4 columns for each iteration;
 *   what it leaves: two columns in one 128-bit pass, and then one in a 64-bit pass.
 *   The odd transform is taken in passes. Pass 1 forms the sums and the differences of the pairs
 *   of legs l and 9 - l, stores output 0, and parks the pairs in the array S[] on the stack. The
 *   later passes each take a block of 6 pairs of outputs p and 9 - p and read the parked values
 *   back. So the kernel holds about 12 values at once, where a body of one pass opens the sums of
 *   all 9 outputs together.
 *
 * Figures, one iteration of the main loop: 4 columns
 *   register width         256 bits (ymm): 8 floats in a register, 16 registers
 *   arithmetic             48: 20 add/sub, 8 mul, 16 fused multiply-add, 4 sign flips
 *   shuffles               12
 *   loads / stores         12 / 18, and 24 broadcasts of a scalar
 *   values alive at once   10 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   gen_radix.exe 9 --cil-t2c --isa avx2_f32 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m256 _M_IM = { 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f };  /* negate im lanes: x*(-i) */
static const __m128 _M_IM_n = { 0.0f, -0.0f, 0.0f, -0.0f };  /* 128-bit tail twin (both narrow arms) */
static const __m128 _ZW0_c = { 0.642787635f, 0.642787635f, 0.642787635f, 0.642787635f };
static const __m128 _ZW0_s = { -0.0f, 0.0f, -0.0f, 0.0f };
static const __m128 _ZW1_c = { 0.98480773f, 0.98480773f, 0.98480773f, 0.98480773f };
static const __m128 _ZW1_s = { -0.0f, 0.0f, -0.0f, 0.0f };
static const __m128 _ZW10_c = { 0.642787635f, 0.642787635f };
static const __m128 _ZW10_s = { -0.0f, 0.0f };
static const __m128 _ZW11_c = { 0.98480773f, 0.98480773f };
static const __m128 _ZW11_s = { -0.0f, 0.0f };
static const __m128 _ZW12_c = { 0.342020154f, 0.342020154f };
static const __m128 _ZW12_s = { -0.0f, 0.0f };
static const __m128 _ZW13_c = { 0.866025388f, 0.866025388f };
static const __m128 _ZW13_s = { -0.0f, 0.0f };
static const __m128 _ZW14_c = { 1.0f, 1.0f };
static const __m128 _ZW14_s = { -0.98480773f, 0.98480773f };
static const __m128 _ZW15_c = { 1.0f, 1.0f };
static const __m128 _ZW15_s = { -0.342020154f, 0.342020154f };
static const __m128 _ZW16_c = { 1.0f, 1.0f };
static const __m128 _ZW16_s = { -0.642787635f, 0.642787635f };
static const __m128 _ZW17_c = { 1.0f, 1.0f };
static const __m128 _ZW17_s = { -0.866025388f, 0.866025388f };
static const __m128 _ZW18_c = { 1.0f, 1.0f };
static const __m128 _ZW18_s = { -0.866025388f, 0.866025388f };
static const __m128 _ZW19_c = { 1.0f, 1.0f };
static const __m128 _ZW19_s = { -0.98480773f, 0.98480773f };
static const __m128 _ZW2_c = { 0.342020154f, 0.342020154f, 0.342020154f, 0.342020154f };
static const __m128 _ZW2_s = { -0.0f, 0.0f, -0.0f, 0.0f };
static const __m128 _ZW3_c = { 0.866025388f, 0.866025388f, 0.866025388f, 0.866025388f };
static const __m128 _ZW3_s = { -0.0f, 0.0f, -0.0f, 0.0f };
static const __m128 _ZW4_c = { 1.0f, 1.0f, 1.0f, 1.0f };
static const __m128 _ZW4_s = { -0.98480773f, 0.98480773f, -0.98480773f, 0.98480773f };
static const __m128 _ZW5_c = { 1.0f, 1.0f, 1.0f, 1.0f };
static const __m128 _ZW5_s = { -0.342020154f, 0.342020154f, -0.342020154f, 0.342020154f };
static const __m128 _ZW6_c = { 1.0f, 1.0f, 1.0f, 1.0f };
static const __m128 _ZW6_s = { -0.642787635f, 0.642787635f, -0.642787635f, 0.642787635f };
static const __m128 _ZW7_c = { 1.0f, 1.0f, 1.0f, 1.0f };
static const __m128 _ZW7_s = { -0.866025388f, 0.866025388f, -0.866025388f, 0.866025388f };
static const __m128 _ZW8_c = { 1.0f, 1.0f, 1.0f, 1.0f };
static const __m128 _ZW8_s = { -0.866025388f, 0.866025388f, -0.866025388f, 0.866025388f };
static const __m128 _ZW9_c = { 1.0f, 1.0f, 1.0f, 1.0f };
static const __m128 _ZW9_s = { -0.98480773f, 0.98480773f, -0.98480773f, 0.98480773f };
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

__attribute__((target("avx2,fma")))
void radix9_z_t2c_fwd_avx2_f32(
    const float *            zin,
    const float *            zin_unused,
    float       *            zout,
    float       *            zout_unused,
    const float * tw_re, const float * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im;
    float S[72];  /* half-DFT spill: function-scope, L1-hot across iterations */
    const float *twp = tw_re;
    for (size_t d = 0; d < OGs; d++) {
    size_t k = 0;
    for (; k + 4 <= count; k += 4) {
        { /* ODD PASS 1: legs -> X[0], pairs -> S[0..8] */
        const __m256 z0 = _mm256_loadu_ps(&zin[2*((size_t)0*Ls + k)]);
        const __m256 z1 = _mm256_loadu_ps(&zin[2*((size_t)1*Ls + k)]);
        const __m256 z2 = _mm256_loadu_ps(&zin[2*((size_t)2*Ls + k)]);
        const __m256 z3 = _mm256_loadu_ps(&zin[2*((size_t)3*Ls + k)]);
        const __m256 z4 = _mm256_loadu_ps(&zin[2*((size_t)4*Ls + k)]);
        const __m256 z5 = _mm256_loadu_ps(&zin[2*((size_t)5*Ls + k)]);
        const __m256 z6 = _mm256_loadu_ps(&zin[2*((size_t)6*Ls + k)]);
        const __m256 z7 = _mm256_loadu_ps(&zin[2*((size_t)7*Ls + k)]);
        const __m256 z8 = _mm256_loadu_ps(&zin[2*((size_t)8*Ls + k)]);
        const __m256 z19 = _mm256_sub_ps(z4, z5);
        const __m256 z20 = _mm256_xor_ps(_mm256_permute_ps(z19, 0xB1), _M_IM);
        const __m256 z12 = _mm256_add_ps(z4, z5);
        const __m256 z17 = _mm256_sub_ps(z3, z6);
        const __m256 z18 = _mm256_xor_ps(_mm256_permute_ps(z17, 0xB1), _M_IM);
        const __m256 z11 = _mm256_add_ps(z3, z6);
        const __m256 z15 = _mm256_sub_ps(z2, z7);
        const __m256 z16 = _mm256_xor_ps(_mm256_permute_ps(z15, 0xB1), _M_IM);
        const __m256 z10 = _mm256_add_ps(z2, z7);
        const __m256 z13 = _mm256_sub_ps(z1, z8);
        const __m256 z14 = _mm256_xor_ps(_mm256_permute_ps(z13, 0xB1), _M_IM);
        const __m256 z9 = _mm256_add_ps(z1, z8);
        const __m256 z21 = _mm256_add_ps(z0, z9);
        const __m256 z22 = _mm256_add_ps(z21, z10);
        const __m256 z23 = _mm256_add_ps(z22, z11);
        const __m256 z24 = _mm256_add_ps(z23, z12);
        _mm256_storeu_ps(&zout[2*((size_t)0*OLs + k)], z24);
        _mm256_storeu_ps(&S[0], z0);
        _mm256_storeu_ps(&S[8], z9);
        _mm256_storeu_ps(&S[16], z10);
        _mm256_storeu_ps(&S[24], z11);
        _mm256_storeu_ps(&S[32], z12);
        _mm256_storeu_ps(&S[40], z14);
        _mm256_storeu_ps(&S[48], z16);
        _mm256_storeu_ps(&S[56], z18);
        _mm256_storeu_ps(&S[64], z20);
        }
        { /* ODD PASS 2: output pairs m = 1..4, term loop over S[] */
        const __m256 x0 = _mm256_loadu_ps(&S[0]);
        __m256 p0 = x0;
        __m256 q0 = _mm256_set1_ps(0.0);
        __m256 p1 = x0;
        __m256 q1 = _mm256_set1_ps(0.0);
        __m256 p2 = x0;
        __m256 q2 = _mm256_set1_ps(0.0);
        __m256 p3 = x0;
        __m256 q3 = _mm256_set1_ps(0.0);
        for (int i = 0; i < 4; i++) {
            const __m256 sv = _mm256_loadu_ps(&S[8 * (1 + i)]);
            const __m256 rv = _mm256_loadu_ps(&S[8 * (5 + i)]);
            p0 = _mm256_fmadd_ps(_mm256_set1_ps(_ODDC_9[0][i]), sv, p0);
            q0 = _mm256_fmadd_ps(_mm256_set1_ps(_ODDS_9[0][i]), rv, q0);
            p1 = _mm256_fmadd_ps(_mm256_set1_ps(_ODDC_9[1][i]), sv, p1);
            q1 = _mm256_fmadd_ps(_mm256_set1_ps(_ODDS_9[1][i]), rv, q1);
            p2 = _mm256_fmadd_ps(_mm256_set1_ps(_ODDC_9[2][i]), sv, p2);
            q2 = _mm256_fmadd_ps(_mm256_set1_ps(_ODDS_9[2][i]), rv, q2);
            p3 = _mm256_fmadd_ps(_mm256_set1_ps(_ODDC_9[3][i]), sv, p3);
            q3 = _mm256_fmadd_ps(_mm256_set1_ps(_ODDS_9[3][i]), rv, q3);
        }
        const __m256 a0 = _mm256_add_ps(p0, q0);
        const __m256 b0 = _mm256_sub_ps(p0, q0);
        const __m256 oa0 = _mm256_fmaddsub_ps(a0, _mm256_set1_ps(twp[0]), _mm256_mul_ps(_mm256_set1_ps(twp[1]), _mm256_permute_ps(a0, 0xB1)));
        _mm256_storeu_ps(&zout[2*((size_t)1*OLs + k)], oa0);
        const __m256 ob0 = _mm256_fmaddsub_ps(b0, _mm256_set1_ps(twp[14]), _mm256_mul_ps(_mm256_set1_ps(twp[15]), _mm256_permute_ps(b0, 0xB1)));
        _mm256_storeu_ps(&zout[2*((size_t)8*OLs + k)], ob0);
        const __m256 a1 = _mm256_add_ps(p1, q1);
        const __m256 b1 = _mm256_sub_ps(p1, q1);
        const __m256 oa1 = _mm256_fmaddsub_ps(a1, _mm256_set1_ps(twp[2]), _mm256_mul_ps(_mm256_set1_ps(twp[3]), _mm256_permute_ps(a1, 0xB1)));
        _mm256_storeu_ps(&zout[2*((size_t)2*OLs + k)], oa1);
        const __m256 ob1 = _mm256_fmaddsub_ps(b1, _mm256_set1_ps(twp[12]), _mm256_mul_ps(_mm256_set1_ps(twp[13]), _mm256_permute_ps(b1, 0xB1)));
        _mm256_storeu_ps(&zout[2*((size_t)7*OLs + k)], ob1);
        const __m256 a2 = _mm256_add_ps(p2, q2);
        const __m256 b2 = _mm256_sub_ps(p2, q2);
        const __m256 oa2 = _mm256_fmaddsub_ps(a2, _mm256_set1_ps(twp[4]), _mm256_mul_ps(_mm256_set1_ps(twp[5]), _mm256_permute_ps(a2, 0xB1)));
        _mm256_storeu_ps(&zout[2*((size_t)3*OLs + k)], oa2);
        const __m256 ob2 = _mm256_fmaddsub_ps(b2, _mm256_set1_ps(twp[10]), _mm256_mul_ps(_mm256_set1_ps(twp[11]), _mm256_permute_ps(b2, 0xB1)));
        _mm256_storeu_ps(&zout[2*((size_t)6*OLs + k)], ob2);
        const __m256 a3 = _mm256_add_ps(p3, q3);
        const __m256 b3 = _mm256_sub_ps(p3, q3);
        const __m256 oa3 = _mm256_fmaddsub_ps(a3, _mm256_set1_ps(twp[6]), _mm256_mul_ps(_mm256_set1_ps(twp[7]), _mm256_permute_ps(a3, 0xB1)));
        _mm256_storeu_ps(&zout[2*((size_t)4*OLs + k)], oa3);
        const __m256 ob3 = _mm256_fmaddsub_ps(b3, _mm256_set1_ps(twp[8]), _mm256_mul_ps(_mm256_set1_ps(twp[9]), _mm256_permute_ps(b3, 0xB1)));
        _mm256_storeu_ps(&zout[2*((size_t)5*OLs + k)], ob3);
        }
    }
    if (k + 2 <= count) {  /* FP32 tail: one 128-bit pass, 2 complex */
        const __m128 z0 = _mm_loadu_ps(&zin[2*((size_t)0*Ls + k)]);
        const __m128 z1 = _mm_loadu_ps(&zin[2*((size_t)1*Ls + k)]);
        const __m128 z2 = _mm_loadu_ps(&zin[2*((size_t)2*Ls + k)]);
        const __m128 z3 = _mm_loadu_ps(&zin[2*((size_t)3*Ls + k)]);
        const __m128 z4 = _mm_loadu_ps(&zin[2*((size_t)4*Ls + k)]);
        const __m128 z5 = _mm_loadu_ps(&zin[2*((size_t)5*Ls + k)]);
        const __m128 z6 = _mm_loadu_ps(&zin[2*((size_t)6*Ls + k)]);
        const __m128 z7 = _mm_loadu_ps(&zin[2*((size_t)7*Ls + k)]);
        const __m128 z8 = _mm_loadu_ps(&zin[2*((size_t)8*Ls + k)]);
        const __m128 z19 = _mm_sub_ps(z4, z5);
        const __m128 z12 = _mm_add_ps(z4, z5);
        const __m128 z17 = _mm_sub_ps(z3, z6);
        const __m128 z11 = _mm_add_ps(z3, z6);
        const __m128 z15 = _mm_sub_ps(z2, z7);
        const __m128 z10 = _mm_add_ps(z2, z7);
        const __m128 z13 = _mm_sub_ps(z1, z8);
        const __m128 z9 = _mm_add_ps(z1, z8);
        const __m128 z14 = _mm_xor_ps(_mm_permute_ps(z13, 0xB1), _M_IM_n);
        const __m128 z25 = _mm_fmadd_ps(_mm_set1_ps(0.766044438f), z9, z0);
        const __m128 z26 = _mm_mul_ps(_ZW0_c, z14);
        const __m128 z35 = _mm_fmadd_ps(_mm_set1_ps(0.173648179f), z9, z0);
        const __m128 z36 = _mm_mul_ps(_ZW1_c, z14);
        const __m128 z45 = _mm_fnmadd_ps(_mm_set1_ps(0.5f), z9, z0);
        const __m128 z54 = _mm_fnmadd_ps(_mm_set1_ps(0.939692616f), z9, z0);
        const __m128 z55 = _mm_mul_ps(_ZW2_c, z14);
        const __m128 z46 = _mm_mul_ps(_ZW3_c, z14);
        const __m128 z27 = _mm_fmadd_ps(_mm_set1_ps(0.173648179f), z10, z25);
        const __m128 z28 = _mm_fnmadd_ps(_ZW4_s, _mm_permute_ps(z15, 0xB1), z26);
        const __m128 z37 = _mm_fnmadd_ps(_mm_set1_ps(0.939692616f), z10, z35);
        const __m128 z38 = _mm_fnmadd_ps(_ZW5_s, _mm_permute_ps(z15, 0xB1), z36);
        const __m128 z47 = _mm_fnmadd_ps(_mm_set1_ps(0.5f), z10, z45);
        const __m128 z56 = _mm_fmadd_ps(_mm_set1_ps(0.766044438f), z10, z54);
        const __m128 z57 = _mm_fmadd_ps(_ZW6_s, _mm_permute_ps(z15, 0xB1), z55);
        const __m128 z21 = _mm_add_ps(z0, z9);
        const __m128 z29 = _mm_fnmadd_ps(_mm_set1_ps(0.5f), z11, z27);
        const __m128 z30 = _mm_fnmadd_ps(_ZW7_s, _mm_permute_ps(z17, 0xB1), z28);
        const __m128 z39 = _mm_fnmadd_ps(_mm_set1_ps(0.5f), z11, z37);
        const __m128 z40 = _mm_fmadd_ps(_ZW8_s, _mm_permute_ps(z17, 0xB1), z38);
        const __m128 z48 = _mm_fmadd_ps(_ZW8_s, _mm_permute_ps(z15, 0xB1), z46);
        const __m128 z49 = _mm_add_ps(z47, z11);
        const __m128 z58 = _mm_fnmadd_ps(_mm_set1_ps(0.5f), z11, z56);
        const __m128 z59 = _mm_fnmadd_ps(_ZW7_s, _mm_permute_ps(z17, 0xB1), z57);
        const __m128 z22 = _mm_add_ps(z21, z10);
        const __m128 z31 = _mm_fnmadd_ps(_mm_set1_ps(0.939692616f), z12, z29);
        const __m128 z32 = _mm_fnmadd_ps(_ZW5_s, _mm_permute_ps(z19, 0xB1), z30);
        const __m128 z41 = _mm_fmadd_ps(_mm_set1_ps(0.766044438f), z12, z39);
        const __m128 z42 = _mm_fmadd_ps(_ZW6_s, _mm_permute_ps(z19, 0xB1), z40);
        const __m128 z50 = _mm_fnmadd_ps(_mm_set1_ps(0.5f), z12, z49);
        const __m128 z51 = _mm_fnmadd_ps(_ZW7_s, _mm_permute_ps(z19, 0xB1), z48);
        const __m128 z60 = _mm_fmadd_ps(_mm_set1_ps(0.173648179f), z12, z58);
        const __m128 z61 = _mm_fmadd_ps(_ZW9_s, _mm_permute_ps(z19, 0xB1), z59);
        const __m128 z23 = _mm_add_ps(z22, z11);
        const __m128 z24 = _mm_add_ps(z23, z12);
        const __m128 z33 = _mm_sub_ps(z31, z32);
        const __m128 z71 = _mm_fmaddsub_ps(z33, _mm_set1_ps(twp[14]), _mm_mul_ps(_mm_set1_ps(twp[15]), _mm_permute_ps(z33, 0xB1)));
        const __m128 z34 = _mm_add_ps(z31, z32);
        const __m128 z64 = _mm_fmaddsub_ps(z34, _mm_set1_ps(twp[0]), _mm_mul_ps(_mm_set1_ps(twp[1]), _mm_permute_ps(z34, 0xB1)));
        const __m128 z43 = _mm_sub_ps(z41, z42);
        const __m128 z70 = _mm_fmaddsub_ps(z43, _mm_set1_ps(twp[12]), _mm_mul_ps(_mm_set1_ps(twp[13]), _mm_permute_ps(z43, 0xB1)));
        const __m128 z44 = _mm_add_ps(z41, z42);
        const __m128 z65 = _mm_fmaddsub_ps(z44, _mm_set1_ps(twp[2]), _mm_mul_ps(_mm_set1_ps(twp[3]), _mm_permute_ps(z44, 0xB1)));
        const __m128 z52 = _mm_sub_ps(z50, z51);
        const __m128 z69 = _mm_fmaddsub_ps(z52, _mm_set1_ps(twp[10]), _mm_mul_ps(_mm_set1_ps(twp[11]), _mm_permute_ps(z52, 0xB1)));
        const __m128 z53 = _mm_add_ps(z50, z51);
        const __m128 z66 = _mm_fmaddsub_ps(z53, _mm_set1_ps(twp[4]), _mm_mul_ps(_mm_set1_ps(twp[5]), _mm_permute_ps(z53, 0xB1)));
        const __m128 z62 = _mm_sub_ps(z60, z61);
        const __m128 z68 = _mm_fmaddsub_ps(z62, _mm_set1_ps(twp[8]), _mm_mul_ps(_mm_set1_ps(twp[9]), _mm_permute_ps(z62, 0xB1)));
        const __m128 z63 = _mm_add_ps(z60, z61);
        const __m128 z67 = _mm_fmaddsub_ps(z63, _mm_set1_ps(twp[6]), _mm_mul_ps(_mm_set1_ps(twp[7]), _mm_permute_ps(z63, 0xB1)));
        _mm_storeu_ps(&zout[2*((size_t)0*OLs + k)], z24);
        _mm_storeu_ps(&zout[2*((size_t)1*OLs + k)], z64);
        _mm_storeu_ps(&zout[2*((size_t)2*OLs + k)], z65);
        _mm_storeu_ps(&zout[2*((size_t)3*OLs + k)], z66);
        _mm_storeu_ps(&zout[2*((size_t)4*OLs + k)], z67);
        _mm_storeu_ps(&zout[2*((size_t)5*OLs + k)], z68);
        _mm_storeu_ps(&zout[2*((size_t)6*OLs + k)], z69);
        _mm_storeu_ps(&zout[2*((size_t)7*OLs + k)], z70);
        _mm_storeu_ps(&zout[2*((size_t)8*OLs + k)], z71);
        k += 2;
    }
    if (k < count) {  /* FP32 tail: one 64-bit pass, the last complex */
        const __m128 z0 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)0*Ls + k)]));
        const __m128 z1 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)1*Ls + k)]));
        const __m128 z2 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)2*Ls + k)]));
        const __m128 z3 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)3*Ls + k)]));
        const __m128 z4 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)4*Ls + k)]));
        const __m128 z5 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)5*Ls + k)]));
        const __m128 z6 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)6*Ls + k)]));
        const __m128 z7 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)7*Ls + k)]));
        const __m128 z8 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)8*Ls + k)]));
        const __m128 z19 = _mm_sub_ps(z4, z5);
        const __m128 z12 = _mm_add_ps(z4, z5);
        const __m128 z17 = _mm_sub_ps(z3, z6);
        const __m128 z11 = _mm_add_ps(z3, z6);
        const __m128 z15 = _mm_sub_ps(z2, z7);
        const __m128 z10 = _mm_add_ps(z2, z7);
        const __m128 z13 = _mm_sub_ps(z1, z8);
        const __m128 z9 = _mm_add_ps(z1, z8);
        const __m128 z14 = _mm_xor_ps(_mm_permute_ps(z13, 0xB1), _M_IM_n);
        const __m128 z25 = _mm_fmadd_ps(_mm_set1_ps(0.766044438f), z9, z0);
        const __m128 z26 = _mm_mul_ps(_ZW10_c, z14);
        const __m128 z35 = _mm_fmadd_ps(_mm_set1_ps(0.173648179f), z9, z0);
        const __m128 z36 = _mm_mul_ps(_ZW11_c, z14);
        const __m128 z45 = _mm_fnmadd_ps(_mm_set1_ps(0.5f), z9, z0);
        const __m128 z54 = _mm_fnmadd_ps(_mm_set1_ps(0.939692616f), z9, z0);
        const __m128 z55 = _mm_mul_ps(_ZW12_c, z14);
        const __m128 z46 = _mm_mul_ps(_ZW13_c, z14);
        const __m128 z27 = _mm_fmadd_ps(_mm_set1_ps(0.173648179f), z10, z25);
        const __m128 z28 = _mm_fnmadd_ps(_ZW14_s, _mm_permute_ps(z15, 0xB1), z26);
        const __m128 z37 = _mm_fnmadd_ps(_mm_set1_ps(0.939692616f), z10, z35);
        const __m128 z38 = _mm_fnmadd_ps(_ZW15_s, _mm_permute_ps(z15, 0xB1), z36);
        const __m128 z47 = _mm_fnmadd_ps(_mm_set1_ps(0.5f), z10, z45);
        const __m128 z56 = _mm_fmadd_ps(_mm_set1_ps(0.766044438f), z10, z54);
        const __m128 z57 = _mm_fmadd_ps(_ZW16_s, _mm_permute_ps(z15, 0xB1), z55);
        const __m128 z21 = _mm_add_ps(z0, z9);
        const __m128 z29 = _mm_fnmadd_ps(_mm_set1_ps(0.5f), z11, z27);
        const __m128 z30 = _mm_fnmadd_ps(_ZW17_s, _mm_permute_ps(z17, 0xB1), z28);
        const __m128 z39 = _mm_fnmadd_ps(_mm_set1_ps(0.5f), z11, z37);
        const __m128 z40 = _mm_fmadd_ps(_ZW18_s, _mm_permute_ps(z17, 0xB1), z38);
        const __m128 z48 = _mm_fmadd_ps(_ZW18_s, _mm_permute_ps(z15, 0xB1), z46);
        const __m128 z49 = _mm_add_ps(z47, z11);
        const __m128 z58 = _mm_fnmadd_ps(_mm_set1_ps(0.5f), z11, z56);
        const __m128 z59 = _mm_fnmadd_ps(_ZW17_s, _mm_permute_ps(z17, 0xB1), z57);
        const __m128 z22 = _mm_add_ps(z21, z10);
        const __m128 z31 = _mm_fnmadd_ps(_mm_set1_ps(0.939692616f), z12, z29);
        const __m128 z32 = _mm_fnmadd_ps(_ZW15_s, _mm_permute_ps(z19, 0xB1), z30);
        const __m128 z41 = _mm_fmadd_ps(_mm_set1_ps(0.766044438f), z12, z39);
        const __m128 z42 = _mm_fmadd_ps(_ZW16_s, _mm_permute_ps(z19, 0xB1), z40);
        const __m128 z50 = _mm_fnmadd_ps(_mm_set1_ps(0.5f), z12, z49);
        const __m128 z51 = _mm_fnmadd_ps(_ZW17_s, _mm_permute_ps(z19, 0xB1), z48);
        const __m128 z60 = _mm_fmadd_ps(_mm_set1_ps(0.173648179f), z12, z58);
        const __m128 z61 = _mm_fmadd_ps(_ZW19_s, _mm_permute_ps(z19, 0xB1), z59);
        const __m128 z23 = _mm_add_ps(z22, z11);
        const __m128 z24 = _mm_add_ps(z23, z12);
        const __m128 z33 = _mm_sub_ps(z31, z32);
        const __m128 z71 = _mm_fmaddsub_ps(z33, _mm_set1_ps(twp[14]), _mm_mul_ps(_mm_set1_ps(twp[15]), _mm_permute_ps(z33, 0xB1)));
        const __m128 z34 = _mm_add_ps(z31, z32);
        const __m128 z64 = _mm_fmaddsub_ps(z34, _mm_set1_ps(twp[0]), _mm_mul_ps(_mm_set1_ps(twp[1]), _mm_permute_ps(z34, 0xB1)));
        const __m128 z43 = _mm_sub_ps(z41, z42);
        const __m128 z70 = _mm_fmaddsub_ps(z43, _mm_set1_ps(twp[12]), _mm_mul_ps(_mm_set1_ps(twp[13]), _mm_permute_ps(z43, 0xB1)));
        const __m128 z44 = _mm_add_ps(z41, z42);
        const __m128 z65 = _mm_fmaddsub_ps(z44, _mm_set1_ps(twp[2]), _mm_mul_ps(_mm_set1_ps(twp[3]), _mm_permute_ps(z44, 0xB1)));
        const __m128 z52 = _mm_sub_ps(z50, z51);
        const __m128 z69 = _mm_fmaddsub_ps(z52, _mm_set1_ps(twp[10]), _mm_mul_ps(_mm_set1_ps(twp[11]), _mm_permute_ps(z52, 0xB1)));
        const __m128 z53 = _mm_add_ps(z50, z51);
        const __m128 z66 = _mm_fmaddsub_ps(z53, _mm_set1_ps(twp[4]), _mm_mul_ps(_mm_set1_ps(twp[5]), _mm_permute_ps(z53, 0xB1)));
        const __m128 z62 = _mm_sub_ps(z60, z61);
        const __m128 z68 = _mm_fmaddsub_ps(z62, _mm_set1_ps(twp[8]), _mm_mul_ps(_mm_set1_ps(twp[9]), _mm_permute_ps(z62, 0xB1)));
        const __m128 z63 = _mm_add_ps(z60, z61);
        const __m128 z67 = _mm_fmaddsub_ps(z63, _mm_set1_ps(twp[6]), _mm_mul_ps(_mm_set1_ps(twp[7]), _mm_permute_ps(z63, 0xB1)));
        _mm_storel_pi((__m64 *)&zout[2*((size_t)0*OLs + k)], z24);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)1*OLs + k)], z64);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)2*OLs + k)], z65);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)3*OLs + k)], z66);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)4*OLs + k)], z67);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)5*OLs + k)], z68);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)6*OLs + k)], z69);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)7*OLs + k)], z70);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)8*OLs + k)], z71);
    }
    twp += 16;
    zin += 2 * Gs;
    zout += 2 * Gs;
    }
}
