/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix11_z_t2c_bwd_avx2_f32 - one backward stage of radix 11, in place, with one twiddle for
 * each leg and group.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   One call is one stage, in place, over OGs groups that stand Gs apart. For group d the 11 legs
 *   start at zin + 2*(l*Ls + d*Gs), l = 0..10, and `count` is the number of adjacent columns of a
 *   group. Leg l, for l = 1..10, is multiplied by its twiddle, and then the backward DFT of the
 *   legs is taken. Output p goes to the place of leg p. The backward DFT is not normalized. A
 *   column chain of a 2D plan passes the digits of its stage as the groups, with Gs the distance
 *   between two rows; the flat chain passes its blocks.
 *   tw_re holds, for each group d and each leg 1..10, one record [c, s] of two floats: the
 *   twiddle c + i s, which the kernel broadcasts to all the columns. The caller builds the table,
 *   conjugated, and runs the stages of a chain in reverse. tw_im is not used.
 *   Any count of at least 1, for each group. The main loop takes 4 columns for each iteration;
 *   what it leaves: two columns in one 128-bit pass, and then one in a 64-bit pass.
 *   The odd transform is taken in passes. Pass 1 forms the sums and the differences of the pairs
 *   of legs l and 11 - l, stores output 0, and parks the pairs in the array S[] on the stack. The
 *   later passes each take a block of 6 pairs of outputs p and 11 - p and read the parked values
 *   back. So the kernel holds about 12 values at once, where a body of one pass opens the sums of
 *   all 11 outputs together.
 *
 * Figures, one iteration of the main loop: 4 columns
 *   register width         256 bits (ymm): 8 floats in a register, 16 registers
 *   arithmetic             60: 25 add/sub, 10 mul, 20 fused multiply-add, 5 sign flips
 *   shuffles               15
 *   loads / stores         14 / 22, and 30 broadcasts of a scalar
 *   values alive at once   12 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   gen_radix.exe 11 --cil-t2c --cil-bwd --isa avx2_f32 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m256 _M_RE = { -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f };  /* negate re lanes: x*(+i) */
static const __m128 _M_RE_n = { -0.0f, 0.0f, -0.0f, 0.0f };  /* 128-bit tail twin (both narrow arms) */
static const __m128 _ZW0_c = { 0.540640831f, 0.540640831f, 0.540640831f, 0.540640831f };
static const __m128 _ZW0_s = { -0.0f, 0.0f, -0.0f, 0.0f };
static const __m128 _ZW1_c = { 0.909631968f, 0.909631968f, 0.909631968f, 0.909631968f };
static const __m128 _ZW1_s = { -0.0f, 0.0f, -0.0f, 0.0f };
static const __m128 _ZW10_c = { 1.0f, 1.0f, 1.0f, 1.0f };
static const __m128 _ZW10_s = { -0.989821434f, 0.989821434f, -0.989821434f, 0.989821434f };
static const __m128 _ZW11_c = { 1.0f, 1.0f, 1.0f, 1.0f };
static const __m128 _ZW11_s = { -0.909631968f, 0.909631968f, -0.909631968f, 0.909631968f };
static const __m128 _ZW12_c = { 1.0f, 1.0f, 1.0f, 1.0f };
static const __m128 _ZW12_s = { -0.540640831f, 0.540640831f, -0.540640831f, 0.540640831f };
static const __m128 _ZW13_c = { 1.0f, 1.0f, 1.0f, 1.0f };
static const __m128 _ZW13_s = { -0.281732559f, 0.281732559f, -0.281732559f, 0.281732559f };
static const __m128 _ZW14_c = { 0.540640831f, 0.540640831f };
static const __m128 _ZW14_s = { -0.0f, 0.0f };
static const __m128 _ZW15_c = { 0.909631968f, 0.909631968f };
static const __m128 _ZW15_s = { -0.0f, 0.0f };
static const __m128 _ZW16_c = { 0.989821434f, 0.989821434f };
static const __m128 _ZW16_s = { -0.0f, 0.0f };
static const __m128 _ZW17_c = { 0.755749583f, 0.755749583f };
static const __m128 _ZW17_s = { -0.0f, 0.0f };
static const __m128 _ZW18_c = { 0.281732559f, 0.281732559f };
static const __m128 _ZW18_s = { -0.0f, 0.0f };
static const __m128 _ZW19_c = { 1.0f, 1.0f };
static const __m128 _ZW19_s = { -0.909631968f, 0.909631968f };
static const __m128 _ZW2_c = { 0.989821434f, 0.989821434f, 0.989821434f, 0.989821434f };
static const __m128 _ZW2_s = { -0.0f, 0.0f, -0.0f, 0.0f };
static const __m128 _ZW20_c = { 1.0f, 1.0f };
static const __m128 _ZW20_s = { -0.755749583f, 0.755749583f };
static const __m128 _ZW21_c = { 1.0f, 1.0f };
static const __m128 _ZW21_s = { -0.281732559f, 0.281732559f };
static const __m128 _ZW22_c = { 1.0f, 1.0f };
static const __m128 _ZW22_s = { -0.989821434f, 0.989821434f };
static const __m128 _ZW23_c = { 1.0f, 1.0f };
static const __m128 _ZW23_s = { -0.540640831f, 0.540640831f };
static const __m128 _ZW24_c = { 1.0f, 1.0f };
static const __m128 _ZW24_s = { -0.989821434f, 0.989821434f };
static const __m128 _ZW25_c = { 1.0f, 1.0f };
static const __m128 _ZW25_s = { -0.909631968f, 0.909631968f };
static const __m128 _ZW26_c = { 1.0f, 1.0f };
static const __m128 _ZW26_s = { -0.540640831f, 0.540640831f };
static const __m128 _ZW27_c = { 1.0f, 1.0f };
static const __m128 _ZW27_s = { -0.281732559f, 0.281732559f };
static const __m128 _ZW3_c = { 0.755749583f, 0.755749583f, 0.755749583f, 0.755749583f };
static const __m128 _ZW3_s = { -0.0f, 0.0f, -0.0f, 0.0f };
static const __m128 _ZW4_c = { 0.281732559f, 0.281732559f, 0.281732559f, 0.281732559f };
static const __m128 _ZW4_s = { -0.0f, 0.0f, -0.0f, 0.0f };
static const __m128 _ZW5_c = { 1.0f, 1.0f, 1.0f, 1.0f };
static const __m128 _ZW5_s = { -0.909631968f, 0.909631968f, -0.909631968f, 0.909631968f };
static const __m128 _ZW6_c = { 1.0f, 1.0f, 1.0f, 1.0f };
static const __m128 _ZW6_s = { -0.755749583f, 0.755749583f, -0.755749583f, 0.755749583f };
static const __m128 _ZW7_c = { 1.0f, 1.0f, 1.0f, 1.0f };
static const __m128 _ZW7_s = { -0.281732559f, 0.281732559f, -0.281732559f, 0.281732559f };
static const __m128 _ZW8_c = { 1.0f, 1.0f, 1.0f, 1.0f };
static const __m128 _ZW8_s = { -0.989821434f, 0.989821434f, -0.989821434f, 0.989821434f };
static const __m128 _ZW9_c = { 1.0f, 1.0f, 1.0f, 1.0f };
static const __m128 _ZW9_s = { -0.540640831f, 0.540640831f, -0.540640831f, 0.540640831f };
/* odd blocked: the weights of output m (row m-1) at term i (column i), cos / sin of 2*pi*((i+1)*m mod 11)/11 */
static const double _ODDC_11[5][5] = {
  { 0.84125353283118121, 0.41541501300188644, -0.142314838273285, -0.65486073394528499, -0.95949297361449737 },
  { 0.41541501300188644, -0.65486073394528499, -0.95949297361449748, -0.14231483827328523, 0.84125353283118121 },
  { -0.142314838273285, -0.95949297361449748, 0.41541501300188605, 0.84125353283118121, -0.65486073394528499 },
  { -0.65486073394528499, -0.14231483827328523, 0.84125353283118121, -0.95949297361449737, 0.41541501300188605 },
  { -0.95949297361449737, 0.84125353283118121, -0.65486073394528499, 0.41541501300188605, -0.142314838273285 }
};
static const double _ODDS_11[5][5] = {
  { 0.54064081745559756, 0.90963199535451833, 0.9898214418809328, 0.75574957435425827, 0.28173255684142967 },
  { 0.90963199535451833, 0.75574957435425827, -0.28173255684142939, -0.98982144188093268, -0.54064081745559744 },
  { 0.9898214418809328, -0.28173255684142939, -0.90963199535451855, 0.54064081745559756, 0.75574957435425827 },
  { 0.75574957435425827, -0.98982144188093268, 0.54064081745559756, 0.28173255684142967, -0.90963199535451855 },
  { 0.28173255684142967, -0.54064081745559744, 0.75574957435425827, -0.90963199535451855, 0.9898214418809328 }
};

__attribute__((target("avx2,fma")))
void radix11_z_t2c_bwd_avx2_f32(
    const float *            zin,
    const float *            zin_unused,
    float       *            zout,
    float       *            zout_unused,
    const float * tw_re, const float * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im;
    float S[88];  /* half-DFT spill: function-scope, L1-hot across iterations */
    const float *twp = tw_re;
    for (size_t d = 0; d < OGs; d++) {
    size_t k = 0;
    for (; k + 4 <= count; k += 4) {
        { /* ODD PASS 1: legs -> X[0], pairs -> S[0..10] */
        const __m256 z0 = _mm256_loadu_ps(&zin[2*((size_t)0*Ls + k)]);
        const __m256 z1 = _mm256_loadu_ps(&zin[2*((size_t)1*Ls + k)]);
        const __m256 z2 = _mm256_loadu_ps(&zin[2*((size_t)2*Ls + k)]);
        const __m256 z3 = _mm256_loadu_ps(&zin[2*((size_t)3*Ls + k)]);
        const __m256 z4 = _mm256_loadu_ps(&zin[2*((size_t)4*Ls + k)]);
        const __m256 z5 = _mm256_loadu_ps(&zin[2*((size_t)5*Ls + k)]);
        const __m256 z6 = _mm256_loadu_ps(&zin[2*((size_t)6*Ls + k)]);
        const __m256 z7 = _mm256_loadu_ps(&zin[2*((size_t)7*Ls + k)]);
        const __m256 z8 = _mm256_loadu_ps(&zin[2*((size_t)8*Ls + k)]);
        const __m256 z9 = _mm256_loadu_ps(&zin[2*((size_t)9*Ls + k)]);
        const __m256 z10 = _mm256_loadu_ps(&zin[2*((size_t)10*Ls + k)]);
        const __m256 z11 = _mm256_fmaddsub_ps(z1, _mm256_set1_ps(twp[0]), _mm256_mul_ps(_mm256_set1_ps(twp[1]), _mm256_permute_ps(z1, 0xB1)));
        const __m256 z12 = _mm256_fmaddsub_ps(z2, _mm256_set1_ps(twp[2]), _mm256_mul_ps(_mm256_set1_ps(twp[3]), _mm256_permute_ps(z2, 0xB1)));
        const __m256 z13 = _mm256_fmaddsub_ps(z3, _mm256_set1_ps(twp[4]), _mm256_mul_ps(_mm256_set1_ps(twp[5]), _mm256_permute_ps(z3, 0xB1)));
        const __m256 z14 = _mm256_fmaddsub_ps(z4, _mm256_set1_ps(twp[6]), _mm256_mul_ps(_mm256_set1_ps(twp[7]), _mm256_permute_ps(z4, 0xB1)));
        const __m256 z15 = _mm256_fmaddsub_ps(z5, _mm256_set1_ps(twp[8]), _mm256_mul_ps(_mm256_set1_ps(twp[9]), _mm256_permute_ps(z5, 0xB1)));
        const __m256 z16 = _mm256_fmaddsub_ps(z6, _mm256_set1_ps(twp[10]), _mm256_mul_ps(_mm256_set1_ps(twp[11]), _mm256_permute_ps(z6, 0xB1)));
        const __m256 z34 = _mm256_sub_ps(z15, z16);
        const __m256 z35 = _mm256_xor_ps(_mm256_permute_ps(z34, 0xB1), _M_RE);
        const __m256 z25 = _mm256_add_ps(z15, z16);
        const __m256 z17 = _mm256_fmaddsub_ps(z7, _mm256_set1_ps(twp[12]), _mm256_mul_ps(_mm256_set1_ps(twp[13]), _mm256_permute_ps(z7, 0xB1)));
        const __m256 z32 = _mm256_sub_ps(z14, z17);
        const __m256 z33 = _mm256_xor_ps(_mm256_permute_ps(z32, 0xB1), _M_RE);
        const __m256 z24 = _mm256_add_ps(z14, z17);
        const __m256 z18 = _mm256_fmaddsub_ps(z8, _mm256_set1_ps(twp[14]), _mm256_mul_ps(_mm256_set1_ps(twp[15]), _mm256_permute_ps(z8, 0xB1)));
        const __m256 z30 = _mm256_sub_ps(z13, z18);
        const __m256 z31 = _mm256_xor_ps(_mm256_permute_ps(z30, 0xB1), _M_RE);
        const __m256 z23 = _mm256_add_ps(z13, z18);
        const __m256 z19 = _mm256_fmaddsub_ps(z9, _mm256_set1_ps(twp[16]), _mm256_mul_ps(_mm256_set1_ps(twp[17]), _mm256_permute_ps(z9, 0xB1)));
        const __m256 z28 = _mm256_sub_ps(z12, z19);
        const __m256 z29 = _mm256_xor_ps(_mm256_permute_ps(z28, 0xB1), _M_RE);
        const __m256 z22 = _mm256_add_ps(z12, z19);
        const __m256 z20 = _mm256_fmaddsub_ps(z10, _mm256_set1_ps(twp[18]), _mm256_mul_ps(_mm256_set1_ps(twp[19]), _mm256_permute_ps(z10, 0xB1)));
        const __m256 z26 = _mm256_sub_ps(z11, z20);
        const __m256 z27 = _mm256_xor_ps(_mm256_permute_ps(z26, 0xB1), _M_RE);
        const __m256 z21 = _mm256_add_ps(z11, z20);
        const __m256 z36 = _mm256_add_ps(z0, z21);
        const __m256 z37 = _mm256_add_ps(z36, z22);
        const __m256 z38 = _mm256_add_ps(z37, z23);
        const __m256 z39 = _mm256_add_ps(z38, z24);
        const __m256 z40 = _mm256_add_ps(z39, z25);
        _mm256_storeu_ps(&zout[2*((size_t)0*OLs + k)], z40);
        _mm256_storeu_ps(&S[0], z0);
        _mm256_storeu_ps(&S[8], z21);
        _mm256_storeu_ps(&S[16], z22);
        _mm256_storeu_ps(&S[24], z23);
        _mm256_storeu_ps(&S[32], z24);
        _mm256_storeu_ps(&S[40], z25);
        _mm256_storeu_ps(&S[48], z27);
        _mm256_storeu_ps(&S[56], z29);
        _mm256_storeu_ps(&S[64], z31);
        _mm256_storeu_ps(&S[72], z33);
        _mm256_storeu_ps(&S[80], z35);
        }
        { /* ODD PASS 2: output pairs m = 1..5, term loop over S[] */
        const __m256 x0 = _mm256_loadu_ps(&S[0]);
        __m256 p0 = x0;
        __m256 q0 = _mm256_set1_ps(0.0);
        __m256 p1 = x0;
        __m256 q1 = _mm256_set1_ps(0.0);
        __m256 p2 = x0;
        __m256 q2 = _mm256_set1_ps(0.0);
        __m256 p3 = x0;
        __m256 q3 = _mm256_set1_ps(0.0);
        __m256 p4 = x0;
        __m256 q4 = _mm256_set1_ps(0.0);
        for (int i = 0; i < 5; i++) {
            const __m256 sv = _mm256_loadu_ps(&S[8 * (1 + i)]);
            const __m256 rv = _mm256_loadu_ps(&S[8 * (6 + i)]);
            p0 = _mm256_fmadd_ps(_mm256_set1_ps(_ODDC_11[0][i]), sv, p0);
            q0 = _mm256_fmadd_ps(_mm256_set1_ps(_ODDS_11[0][i]), rv, q0);
            p1 = _mm256_fmadd_ps(_mm256_set1_ps(_ODDC_11[1][i]), sv, p1);
            q1 = _mm256_fmadd_ps(_mm256_set1_ps(_ODDS_11[1][i]), rv, q1);
            p2 = _mm256_fmadd_ps(_mm256_set1_ps(_ODDC_11[2][i]), sv, p2);
            q2 = _mm256_fmadd_ps(_mm256_set1_ps(_ODDS_11[2][i]), rv, q2);
            p3 = _mm256_fmadd_ps(_mm256_set1_ps(_ODDC_11[3][i]), sv, p3);
            q3 = _mm256_fmadd_ps(_mm256_set1_ps(_ODDS_11[3][i]), rv, q3);
            p4 = _mm256_fmadd_ps(_mm256_set1_ps(_ODDC_11[4][i]), sv, p4);
            q4 = _mm256_fmadd_ps(_mm256_set1_ps(_ODDS_11[4][i]), rv, q4);
        }
        const __m256 a0 = _mm256_add_ps(p0, q0);
        const __m256 b0 = _mm256_sub_ps(p0, q0);
        const __m256 oa0 = a0;
        _mm256_storeu_ps(&zout[2*((size_t)1*OLs + k)], oa0);
        const __m256 ob0 = b0;
        _mm256_storeu_ps(&zout[2*((size_t)10*OLs + k)], ob0);
        const __m256 a1 = _mm256_add_ps(p1, q1);
        const __m256 b1 = _mm256_sub_ps(p1, q1);
        const __m256 oa1 = a1;
        _mm256_storeu_ps(&zout[2*((size_t)2*OLs + k)], oa1);
        const __m256 ob1 = b1;
        _mm256_storeu_ps(&zout[2*((size_t)9*OLs + k)], ob1);
        const __m256 a2 = _mm256_add_ps(p2, q2);
        const __m256 b2 = _mm256_sub_ps(p2, q2);
        const __m256 oa2 = a2;
        _mm256_storeu_ps(&zout[2*((size_t)3*OLs + k)], oa2);
        const __m256 ob2 = b2;
        _mm256_storeu_ps(&zout[2*((size_t)8*OLs + k)], ob2);
        const __m256 a3 = _mm256_add_ps(p3, q3);
        const __m256 b3 = _mm256_sub_ps(p3, q3);
        const __m256 oa3 = a3;
        _mm256_storeu_ps(&zout[2*((size_t)4*OLs + k)], oa3);
        const __m256 ob3 = b3;
        _mm256_storeu_ps(&zout[2*((size_t)7*OLs + k)], ob3);
        const __m256 a4 = _mm256_add_ps(p4, q4);
        const __m256 b4 = _mm256_sub_ps(p4, q4);
        const __m256 oa4 = a4;
        _mm256_storeu_ps(&zout[2*((size_t)5*OLs + k)], oa4);
        const __m256 ob4 = b4;
        _mm256_storeu_ps(&zout[2*((size_t)6*OLs + k)], ob4);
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
        const __m128 z2 = _mm_fmaddsub_ps(z1, _mm_set1_ps(twp[0]), _mm_mul_ps(_mm_set1_ps(twp[1]), _mm_permute_ps(z1, 0xB1)));
        const __m128 z4 = _mm_fmaddsub_ps(z3, _mm_set1_ps(twp[2]), _mm_mul_ps(_mm_set1_ps(twp[3]), _mm_permute_ps(z3, 0xB1)));
        const __m128 z6 = _mm_fmaddsub_ps(z5, _mm_set1_ps(twp[4]), _mm_mul_ps(_mm_set1_ps(twp[5]), _mm_permute_ps(z5, 0xB1)));
        const __m128 z8 = _mm_fmaddsub_ps(z7, _mm_set1_ps(twp[6]), _mm_mul_ps(_mm_set1_ps(twp[7]), _mm_permute_ps(z7, 0xB1)));
        const __m128 z10 = _mm_fmaddsub_ps(z9, _mm_set1_ps(twp[8]), _mm_mul_ps(_mm_set1_ps(twp[9]), _mm_permute_ps(z9, 0xB1)));
        const __m128 z12 = _mm_fmaddsub_ps(z11, _mm_set1_ps(twp[10]), _mm_mul_ps(_mm_set1_ps(twp[11]), _mm_permute_ps(z11, 0xB1)));
        const __m128 z34 = _mm_sub_ps(z10, z12);
        const __m128 z25 = _mm_add_ps(z10, z12);
        const __m128 z14 = _mm_fmaddsub_ps(z13, _mm_set1_ps(twp[12]), _mm_mul_ps(_mm_set1_ps(twp[13]), _mm_permute_ps(z13, 0xB1)));
        const __m128 z32 = _mm_sub_ps(z8, z14);
        const __m128 z24 = _mm_add_ps(z8, z14);
        const __m128 z16 = _mm_fmaddsub_ps(z15, _mm_set1_ps(twp[14]), _mm_mul_ps(_mm_set1_ps(twp[15]), _mm_permute_ps(z15, 0xB1)));
        const __m128 z30 = _mm_sub_ps(z6, z16);
        const __m128 z23 = _mm_add_ps(z6, z16);
        const __m128 z18 = _mm_fmaddsub_ps(z17, _mm_set1_ps(twp[16]), _mm_mul_ps(_mm_set1_ps(twp[17]), _mm_permute_ps(z17, 0xB1)));
        const __m128 z28 = _mm_sub_ps(z4, z18);
        const __m128 z22 = _mm_add_ps(z4, z18);
        const __m128 z20 = _mm_fmaddsub_ps(z19, _mm_set1_ps(twp[18]), _mm_mul_ps(_mm_set1_ps(twp[19]), _mm_permute_ps(z19, 0xB1)));
        const __m128 z26 = _mm_sub_ps(z2, z20);
        const __m128 z21 = _mm_add_ps(z2, z20);
        const __m128 z27 = _mm_xor_ps(_mm_permute_ps(z26, 0xB1), _M_RE_n);
        const __m128 z41 = _mm_fmadd_ps(_mm_set1_ps(0.841253519f), z21, z0);
        const __m128 z42 = _mm_mul_ps(_ZW0_c, z27);
        const __m128 z53 = _mm_fmadd_ps(_mm_set1_ps(0.415415019f), z21, z0);
        const __m128 z54 = _mm_mul_ps(_ZW1_c, z27);
        const __m128 z65 = _mm_fnmadd_ps(_mm_set1_ps(0.142314836f), z21, z0);
        const __m128 z66 = _mm_mul_ps(_ZW2_c, z27);
        const __m128 z77 = _mm_fnmadd_ps(_mm_set1_ps(0.654860735f), z21, z0);
        const __m128 z78 = _mm_mul_ps(_ZW3_c, z27);
        const __m128 z89 = _mm_fnmadd_ps(_mm_set1_ps(0.959492981f), z21, z0);
        const __m128 z90 = _mm_mul_ps(_ZW4_c, z27);
        const __m128 z36 = _mm_add_ps(z0, z21);
        const __m128 z43 = _mm_fmadd_ps(_mm_set1_ps(0.415415019f), z22, z41);
        const __m128 z44 = _mm_fmadd_ps(_ZW5_s, _mm_permute_ps(z28, 0xB1), z42);
        const __m128 z55 = _mm_fnmadd_ps(_mm_set1_ps(0.654860735f), z22, z53);
        const __m128 z56 = _mm_fmadd_ps(_ZW6_s, _mm_permute_ps(z28, 0xB1), z54);
        const __m128 z67 = _mm_fnmadd_ps(_mm_set1_ps(0.959492981f), z22, z65);
        const __m128 z68 = _mm_fnmadd_ps(_ZW7_s, _mm_permute_ps(z28, 0xB1), z66);
        const __m128 z79 = _mm_fnmadd_ps(_mm_set1_ps(0.142314836f), z22, z77);
        const __m128 z80 = _mm_fnmadd_ps(_ZW8_s, _mm_permute_ps(z28, 0xB1), z78);
        const __m128 z91 = _mm_fmadd_ps(_mm_set1_ps(0.841253519f), z22, z89);
        const __m128 z92 = _mm_fnmadd_ps(_ZW9_s, _mm_permute_ps(z28, 0xB1), z90);
        const __m128 z37 = _mm_add_ps(z36, z22);
        const __m128 z45 = _mm_fnmadd_ps(_mm_set1_ps(0.142314836f), z23, z43);
        const __m128 z46 = _mm_fmadd_ps(_ZW10_s, _mm_permute_ps(z30, 0xB1), z44);
        const __m128 z57 = _mm_fnmadd_ps(_mm_set1_ps(0.959492981f), z23, z55);
        const __m128 z58 = _mm_fnmadd_ps(_ZW7_s, _mm_permute_ps(z30, 0xB1), z56);
        const __m128 z69 = _mm_fmadd_ps(_mm_set1_ps(0.415415019f), z23, z67);
        const __m128 z70 = _mm_fnmadd_ps(_ZW11_s, _mm_permute_ps(z30, 0xB1), z68);
        const __m128 z81 = _mm_fmadd_ps(_mm_set1_ps(0.841253519f), z23, z79);
        const __m128 z82 = _mm_fmadd_ps(_ZW12_s, _mm_permute_ps(z30, 0xB1), z80);
        const __m128 z93 = _mm_fnmadd_ps(_mm_set1_ps(0.654860735f), z23, z91);
        const __m128 z94 = _mm_fmadd_ps(_ZW6_s, _mm_permute_ps(z30, 0xB1), z92);
        const __m128 z38 = _mm_add_ps(z37, z23);
        const __m128 z47 = _mm_fnmadd_ps(_mm_set1_ps(0.654860735f), z24, z45);
        const __m128 z48 = _mm_fmadd_ps(_ZW6_s, _mm_permute_ps(z32, 0xB1), z46);
        const __m128 z59 = _mm_fnmadd_ps(_mm_set1_ps(0.142314836f), z24, z57);
        const __m128 z60 = _mm_fnmadd_ps(_ZW8_s, _mm_permute_ps(z32, 0xB1), z58);
        const __m128 z71 = _mm_fmadd_ps(_mm_set1_ps(0.841253519f), z24, z69);
        const __m128 z72 = _mm_fmadd_ps(_ZW12_s, _mm_permute_ps(z32, 0xB1), z70);
        const __m128 z83 = _mm_fnmadd_ps(_mm_set1_ps(0.959492981f), z24, z81);
        const __m128 z84 = _mm_fmadd_ps(_ZW13_s, _mm_permute_ps(z32, 0xB1), z82);
        const __m128 z95 = _mm_fmadd_ps(_mm_set1_ps(0.415415019f), z24, z93);
        const __m128 z96 = _mm_fnmadd_ps(_ZW11_s, _mm_permute_ps(z32, 0xB1), z94);
        const __m128 z39 = _mm_add_ps(z38, z24);
        const __m128 z40 = _mm_add_ps(z39, z25);
        const __m128 z49 = _mm_fnmadd_ps(_mm_set1_ps(0.959492981f), z25, z47);
        const __m128 z50 = _mm_fmadd_ps(_ZW13_s, _mm_permute_ps(z34, 0xB1), z48);
        const __m128 z51 = _mm_sub_ps(z49, z50);
        const __m128 z52 = _mm_add_ps(z49, z50);
        const __m128 z61 = _mm_fmadd_ps(_mm_set1_ps(0.841253519f), z25, z59);
        const __m128 z62 = _mm_fnmadd_ps(_ZW9_s, _mm_permute_ps(z34, 0xB1), z60);
        const __m128 z63 = _mm_sub_ps(z61, z62);
        const __m128 z64 = _mm_add_ps(z61, z62);
        const __m128 z73 = _mm_fnmadd_ps(_mm_set1_ps(0.654860735f), z25, z71);
        const __m128 z74 = _mm_fmadd_ps(_ZW6_s, _mm_permute_ps(z34, 0xB1), z72);
        const __m128 z75 = _mm_sub_ps(z73, z74);
        const __m128 z76 = _mm_add_ps(z73, z74);
        const __m128 z85 = _mm_fmadd_ps(_mm_set1_ps(0.415415019f), z25, z83);
        const __m128 z86 = _mm_fnmadd_ps(_ZW11_s, _mm_permute_ps(z34, 0xB1), z84);
        const __m128 z87 = _mm_sub_ps(z85, z86);
        const __m128 z88 = _mm_add_ps(z85, z86);
        const __m128 z97 = _mm_fnmadd_ps(_mm_set1_ps(0.142314836f), z25, z95);
        const __m128 z98 = _mm_fmadd_ps(_ZW10_s, _mm_permute_ps(z34, 0xB1), z96);
        const __m128 z99 = _mm_sub_ps(z97, z98);
        const __m128 z100 = _mm_add_ps(z97, z98);
        _mm_storeu_ps(&zout[2*((size_t)0*OLs + k)], z40);
        _mm_storeu_ps(&zout[2*((size_t)1*OLs + k)], z52);
        _mm_storeu_ps(&zout[2*((size_t)2*OLs + k)], z64);
        _mm_storeu_ps(&zout[2*((size_t)3*OLs + k)], z76);
        _mm_storeu_ps(&zout[2*((size_t)4*OLs + k)], z88);
        _mm_storeu_ps(&zout[2*((size_t)5*OLs + k)], z100);
        _mm_storeu_ps(&zout[2*((size_t)6*OLs + k)], z99);
        _mm_storeu_ps(&zout[2*((size_t)7*OLs + k)], z87);
        _mm_storeu_ps(&zout[2*((size_t)8*OLs + k)], z75);
        _mm_storeu_ps(&zout[2*((size_t)9*OLs + k)], z63);
        _mm_storeu_ps(&zout[2*((size_t)10*OLs + k)], z51);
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
        const __m128 z2 = _mm_fmaddsub_ps(z1, _mm_set1_ps(twp[0]), _mm_mul_ps(_mm_set1_ps(twp[1]), _mm_permute_ps(z1, 0xB1)));
        const __m128 z4 = _mm_fmaddsub_ps(z3, _mm_set1_ps(twp[2]), _mm_mul_ps(_mm_set1_ps(twp[3]), _mm_permute_ps(z3, 0xB1)));
        const __m128 z6 = _mm_fmaddsub_ps(z5, _mm_set1_ps(twp[4]), _mm_mul_ps(_mm_set1_ps(twp[5]), _mm_permute_ps(z5, 0xB1)));
        const __m128 z8 = _mm_fmaddsub_ps(z7, _mm_set1_ps(twp[6]), _mm_mul_ps(_mm_set1_ps(twp[7]), _mm_permute_ps(z7, 0xB1)));
        const __m128 z10 = _mm_fmaddsub_ps(z9, _mm_set1_ps(twp[8]), _mm_mul_ps(_mm_set1_ps(twp[9]), _mm_permute_ps(z9, 0xB1)));
        const __m128 z12 = _mm_fmaddsub_ps(z11, _mm_set1_ps(twp[10]), _mm_mul_ps(_mm_set1_ps(twp[11]), _mm_permute_ps(z11, 0xB1)));
        const __m128 z34 = _mm_sub_ps(z10, z12);
        const __m128 z25 = _mm_add_ps(z10, z12);
        const __m128 z14 = _mm_fmaddsub_ps(z13, _mm_set1_ps(twp[12]), _mm_mul_ps(_mm_set1_ps(twp[13]), _mm_permute_ps(z13, 0xB1)));
        const __m128 z32 = _mm_sub_ps(z8, z14);
        const __m128 z24 = _mm_add_ps(z8, z14);
        const __m128 z16 = _mm_fmaddsub_ps(z15, _mm_set1_ps(twp[14]), _mm_mul_ps(_mm_set1_ps(twp[15]), _mm_permute_ps(z15, 0xB1)));
        const __m128 z30 = _mm_sub_ps(z6, z16);
        const __m128 z23 = _mm_add_ps(z6, z16);
        const __m128 z18 = _mm_fmaddsub_ps(z17, _mm_set1_ps(twp[16]), _mm_mul_ps(_mm_set1_ps(twp[17]), _mm_permute_ps(z17, 0xB1)));
        const __m128 z28 = _mm_sub_ps(z4, z18);
        const __m128 z22 = _mm_add_ps(z4, z18);
        const __m128 z20 = _mm_fmaddsub_ps(z19, _mm_set1_ps(twp[18]), _mm_mul_ps(_mm_set1_ps(twp[19]), _mm_permute_ps(z19, 0xB1)));
        const __m128 z26 = _mm_sub_ps(z2, z20);
        const __m128 z21 = _mm_add_ps(z2, z20);
        const __m128 z27 = _mm_xor_ps(_mm_permute_ps(z26, 0xB1), _M_RE_n);
        const __m128 z41 = _mm_fmadd_ps(_mm_set1_ps(0.841253519f), z21, z0);
        const __m128 z42 = _mm_mul_ps(_ZW14_c, z27);
        const __m128 z53 = _mm_fmadd_ps(_mm_set1_ps(0.415415019f), z21, z0);
        const __m128 z54 = _mm_mul_ps(_ZW15_c, z27);
        const __m128 z65 = _mm_fnmadd_ps(_mm_set1_ps(0.142314836f), z21, z0);
        const __m128 z66 = _mm_mul_ps(_ZW16_c, z27);
        const __m128 z77 = _mm_fnmadd_ps(_mm_set1_ps(0.654860735f), z21, z0);
        const __m128 z78 = _mm_mul_ps(_ZW17_c, z27);
        const __m128 z89 = _mm_fnmadd_ps(_mm_set1_ps(0.959492981f), z21, z0);
        const __m128 z90 = _mm_mul_ps(_ZW18_c, z27);
        const __m128 z36 = _mm_add_ps(z0, z21);
        const __m128 z43 = _mm_fmadd_ps(_mm_set1_ps(0.415415019f), z22, z41);
        const __m128 z44 = _mm_fmadd_ps(_ZW19_s, _mm_permute_ps(z28, 0xB1), z42);
        const __m128 z55 = _mm_fnmadd_ps(_mm_set1_ps(0.654860735f), z22, z53);
        const __m128 z56 = _mm_fmadd_ps(_ZW20_s, _mm_permute_ps(z28, 0xB1), z54);
        const __m128 z67 = _mm_fnmadd_ps(_mm_set1_ps(0.959492981f), z22, z65);
        const __m128 z68 = _mm_fnmadd_ps(_ZW21_s, _mm_permute_ps(z28, 0xB1), z66);
        const __m128 z79 = _mm_fnmadd_ps(_mm_set1_ps(0.142314836f), z22, z77);
        const __m128 z80 = _mm_fnmadd_ps(_ZW22_s, _mm_permute_ps(z28, 0xB1), z78);
        const __m128 z91 = _mm_fmadd_ps(_mm_set1_ps(0.841253519f), z22, z89);
        const __m128 z92 = _mm_fnmadd_ps(_ZW23_s, _mm_permute_ps(z28, 0xB1), z90);
        const __m128 z37 = _mm_add_ps(z36, z22);
        const __m128 z45 = _mm_fnmadd_ps(_mm_set1_ps(0.142314836f), z23, z43);
        const __m128 z46 = _mm_fmadd_ps(_ZW24_s, _mm_permute_ps(z30, 0xB1), z44);
        const __m128 z57 = _mm_fnmadd_ps(_mm_set1_ps(0.959492981f), z23, z55);
        const __m128 z58 = _mm_fnmadd_ps(_ZW21_s, _mm_permute_ps(z30, 0xB1), z56);
        const __m128 z69 = _mm_fmadd_ps(_mm_set1_ps(0.415415019f), z23, z67);
        const __m128 z70 = _mm_fnmadd_ps(_ZW25_s, _mm_permute_ps(z30, 0xB1), z68);
        const __m128 z81 = _mm_fmadd_ps(_mm_set1_ps(0.841253519f), z23, z79);
        const __m128 z82 = _mm_fmadd_ps(_ZW26_s, _mm_permute_ps(z30, 0xB1), z80);
        const __m128 z93 = _mm_fnmadd_ps(_mm_set1_ps(0.654860735f), z23, z91);
        const __m128 z94 = _mm_fmadd_ps(_ZW20_s, _mm_permute_ps(z30, 0xB1), z92);
        const __m128 z38 = _mm_add_ps(z37, z23);
        const __m128 z47 = _mm_fnmadd_ps(_mm_set1_ps(0.654860735f), z24, z45);
        const __m128 z48 = _mm_fmadd_ps(_ZW20_s, _mm_permute_ps(z32, 0xB1), z46);
        const __m128 z59 = _mm_fnmadd_ps(_mm_set1_ps(0.142314836f), z24, z57);
        const __m128 z60 = _mm_fnmadd_ps(_ZW22_s, _mm_permute_ps(z32, 0xB1), z58);
        const __m128 z71 = _mm_fmadd_ps(_mm_set1_ps(0.841253519f), z24, z69);
        const __m128 z72 = _mm_fmadd_ps(_ZW26_s, _mm_permute_ps(z32, 0xB1), z70);
        const __m128 z83 = _mm_fnmadd_ps(_mm_set1_ps(0.959492981f), z24, z81);
        const __m128 z84 = _mm_fmadd_ps(_ZW27_s, _mm_permute_ps(z32, 0xB1), z82);
        const __m128 z95 = _mm_fmadd_ps(_mm_set1_ps(0.415415019f), z24, z93);
        const __m128 z96 = _mm_fnmadd_ps(_ZW25_s, _mm_permute_ps(z32, 0xB1), z94);
        const __m128 z39 = _mm_add_ps(z38, z24);
        const __m128 z40 = _mm_add_ps(z39, z25);
        const __m128 z49 = _mm_fnmadd_ps(_mm_set1_ps(0.959492981f), z25, z47);
        const __m128 z50 = _mm_fmadd_ps(_ZW27_s, _mm_permute_ps(z34, 0xB1), z48);
        const __m128 z51 = _mm_sub_ps(z49, z50);
        const __m128 z52 = _mm_add_ps(z49, z50);
        const __m128 z61 = _mm_fmadd_ps(_mm_set1_ps(0.841253519f), z25, z59);
        const __m128 z62 = _mm_fnmadd_ps(_ZW23_s, _mm_permute_ps(z34, 0xB1), z60);
        const __m128 z63 = _mm_sub_ps(z61, z62);
        const __m128 z64 = _mm_add_ps(z61, z62);
        const __m128 z73 = _mm_fnmadd_ps(_mm_set1_ps(0.654860735f), z25, z71);
        const __m128 z74 = _mm_fmadd_ps(_ZW20_s, _mm_permute_ps(z34, 0xB1), z72);
        const __m128 z75 = _mm_sub_ps(z73, z74);
        const __m128 z76 = _mm_add_ps(z73, z74);
        const __m128 z85 = _mm_fmadd_ps(_mm_set1_ps(0.415415019f), z25, z83);
        const __m128 z86 = _mm_fnmadd_ps(_ZW25_s, _mm_permute_ps(z34, 0xB1), z84);
        const __m128 z87 = _mm_sub_ps(z85, z86);
        const __m128 z88 = _mm_add_ps(z85, z86);
        const __m128 z97 = _mm_fnmadd_ps(_mm_set1_ps(0.142314836f), z25, z95);
        const __m128 z98 = _mm_fmadd_ps(_ZW24_s, _mm_permute_ps(z34, 0xB1), z96);
        const __m128 z99 = _mm_sub_ps(z97, z98);
        const __m128 z100 = _mm_add_ps(z97, z98);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)0*OLs + k)], z40);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)1*OLs + k)], z52);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)2*OLs + k)], z64);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)3*OLs + k)], z76);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)4*OLs + k)], z88);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)5*OLs + k)], z100);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)6*OLs + k)], z99);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)7*OLs + k)], z87);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)8*OLs + k)], z75);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)9*OLs + k)], z63);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)10*OLs + k)], z51);
    }
    twp += 20;
    zin += 2 * Gs;
    zout += 2 * Gs;
    }
}
