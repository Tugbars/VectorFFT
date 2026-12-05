/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix11_z_t2c_bwd_avx2 - one backward stage of radix 11, in place, with one twiddle for each
 * leg and group.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   One call is one stage, in place, over OGs groups that stand Gs apart. For group d the 11 legs
 *   start at zin + 2*(l*Ls + d*Gs), l = 0..10, and `count` is the number of adjacent columns of a
 *   group. Leg l, for l = 1..10, is multiplied by its twiddle, and then the backward DFT of the
 *   legs is taken. Output p goes to the place of leg p. The backward DFT is not normalized. A
 *   column chain of a 2D plan passes the digits of its stage as the groups, with Gs the distance
 *   between two rows; the flat chain passes its blocks.
 *   tw_re holds, for each group d and each leg 1..10, one record [c, s] of two doubles: the
 *   twiddle c + i s, which the kernel broadcasts to all the columns. The caller builds the table,
 *   conjugated, and runs the stages of a chain in reverse. tw_im is not used.
 *   Any count of at least 1, for each group. The main loop takes 2 columns for each iteration;
 *   what it leaves: the last column in 128-bit vectors, with the same passes.
 *   The odd transform is taken in passes. Pass 1 forms the sums and the differences of the pairs
 *   of legs l and 11 - l, stores output 0, and parks the pairs in the array S[] on the stack. The
 *   later passes each take a block of 6 pairs of outputs p and 11 - p and read the parked values
 *   back. So the kernel holds about 12 values at once, where a body of one pass opens the sums of
 *   all 11 outputs together. Pass 1 loads the legs pair by pair.
 *
 * Figures, one iteration of the main loop: 2 columns
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             60: 25 add/sub, 10 mul, 20 fused multiply-add, 5 sign flips
 *   shuffles               15
 *   loads / stores         14 / 22, and 30 broadcasts of a scalar
 *   values alive at once   12 at most, in the order written
 *   stack, GCC 16.2 -O3    21 stores, 19 reads (whole function, widest registers, S[] included)
 *
 * Made by
 *   gen_radix.exe 11 --cil-t2c --cil-bwd --isa avx2 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m256d _M_RE = { -0.0, 0.0, -0.0, 0.0 };  /* negate re lanes: x*(+i) */
static const __m128d _M_RE_n = { -0.0, 0.0 };  /* tail twin */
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
void radix11_z_t2c_bwd_avx2(
    const double *            zin,
    const double *            zin_unused,
    double       *            zout,
    double       *            zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im;
    double S[44];  /* half-DFT spill: function-scope, L1-hot across iterations */
    const double *twp = tw_re;
    for (size_t d = 0; d < OGs; d++) {
    size_t k = 0;
    for (; k + 2 <= count; k += 2) {
        { /* ODD PASS 1 (pair order): legs -> X[0], pairs -> S[0..10] */
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        _mm256_storeu_pd(&S[0], z0);
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m256d z11 = _mm256_fmaddsub_pd(z1, _mm256_set1_pd(twp[0]), _mm256_mul_pd(_mm256_set1_pd(twp[1]), _mm256_permute_pd(z1, 0x5)));
        const __m256d z10 = _mm256_loadu_pd(&zin[2*((size_t)10*Ls + k)]);
        const __m256d z20 = _mm256_fmaddsub_pd(z10, _mm256_set1_pd(twp[18]), _mm256_mul_pd(_mm256_set1_pd(twp[19]), _mm256_permute_pd(z10, 0x5)));
        const __m256d z21 = _mm256_add_pd(z11, z20);
        _mm256_storeu_pd(&S[4], z21);
        const __m256d z26 = _mm256_sub_pd(z11, z20);
        const __m256d z27 = _mm256_xor_pd(_mm256_permute_pd(z26, 0x5), _M_RE);
        _mm256_storeu_pd(&S[24], z27);
        const __m256d z39 = _mm256_add_pd(z0, z21);
        const __m256d z2 = _mm256_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m256d z12 = _mm256_fmaddsub_pd(z2, _mm256_set1_pd(twp[2]), _mm256_mul_pd(_mm256_set1_pd(twp[3]), _mm256_permute_pd(z2, 0x5)));
        const __m256d z9 = _mm256_loadu_pd(&zin[2*((size_t)9*Ls + k)]);
        const __m256d z19 = _mm256_fmaddsub_pd(z9, _mm256_set1_pd(twp[16]), _mm256_mul_pd(_mm256_set1_pd(twp[17]), _mm256_permute_pd(z9, 0x5)));
        const __m256d z22 = _mm256_add_pd(z12, z19);
        _mm256_storeu_pd(&S[8], z22);
        const __m256d z28 = _mm256_sub_pd(z12, z19);
        const __m256d z29 = _mm256_xor_pd(_mm256_permute_pd(z28, 0x5), _M_RE);
        _mm256_storeu_pd(&S[28], z29);
        const __m256d z42 = _mm256_add_pd(z39, z22);
        const __m256d z3 = _mm256_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m256d z13 = _mm256_fmaddsub_pd(z3, _mm256_set1_pd(twp[4]), _mm256_mul_pd(_mm256_set1_pd(twp[5]), _mm256_permute_pd(z3, 0x5)));
        const __m256d z8 = _mm256_loadu_pd(&zin[2*((size_t)8*Ls + k)]);
        const __m256d z18 = _mm256_fmaddsub_pd(z8, _mm256_set1_pd(twp[14]), _mm256_mul_pd(_mm256_set1_pd(twp[15]), _mm256_permute_pd(z8, 0x5)));
        const __m256d z23 = _mm256_add_pd(z13, z18);
        _mm256_storeu_pd(&S[12], z23);
        const __m256d z30 = _mm256_sub_pd(z13, z18);
        const __m256d z31 = _mm256_xor_pd(_mm256_permute_pd(z30, 0x5), _M_RE);
        _mm256_storeu_pd(&S[32], z31);
        const __m256d z45 = _mm256_add_pd(z42, z23);
        const __m256d z4 = _mm256_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m256d z14 = _mm256_fmaddsub_pd(z4, _mm256_set1_pd(twp[6]), _mm256_mul_pd(_mm256_set1_pd(twp[7]), _mm256_permute_pd(z4, 0x5)));
        const __m256d z7 = _mm256_loadu_pd(&zin[2*((size_t)7*Ls + k)]);
        const __m256d z17 = _mm256_fmaddsub_pd(z7, _mm256_set1_pd(twp[12]), _mm256_mul_pd(_mm256_set1_pd(twp[13]), _mm256_permute_pd(z7, 0x5)));
        const __m256d z24 = _mm256_add_pd(z14, z17);
        _mm256_storeu_pd(&S[16], z24);
        const __m256d z32 = _mm256_sub_pd(z14, z17);
        const __m256d z33 = _mm256_xor_pd(_mm256_permute_pd(z32, 0x5), _M_RE);
        _mm256_storeu_pd(&S[36], z33);
        const __m256d z48 = _mm256_add_pd(z45, z24);
        const __m256d z5 = _mm256_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m256d z15 = _mm256_fmaddsub_pd(z5, _mm256_set1_pd(twp[8]), _mm256_mul_pd(_mm256_set1_pd(twp[9]), _mm256_permute_pd(z5, 0x5)));
        const __m256d z6 = _mm256_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m256d z16 = _mm256_fmaddsub_pd(z6, _mm256_set1_pd(twp[10]), _mm256_mul_pd(_mm256_set1_pd(twp[11]), _mm256_permute_pd(z6, 0x5)));
        const __m256d z25 = _mm256_add_pd(z15, z16);
        _mm256_storeu_pd(&S[20], z25);
        const __m256d z34 = _mm256_sub_pd(z15, z16);
        const __m256d z35 = _mm256_xor_pd(_mm256_permute_pd(z34, 0x5), _M_RE);
        _mm256_storeu_pd(&S[40], z35);
        const __m256d z51 = _mm256_add_pd(z48, z25);
        _mm256_storeu_pd(&zout[2*((size_t)0*OLs + k)], z51);
        }
        { /* ODD PASS 2: output pairs m = 1..5, term loop over S[] */
        const __m256d x0 = _mm256_loadu_pd(&S[0]);
        __m256d p0 = x0;
        __m256d q0 = _mm256_set1_pd(0.0);
        __m256d p1 = x0;
        __m256d q1 = _mm256_set1_pd(0.0);
        __m256d p2 = x0;
        __m256d q2 = _mm256_set1_pd(0.0);
        __m256d p3 = x0;
        __m256d q3 = _mm256_set1_pd(0.0);
        __m256d p4 = x0;
        __m256d q4 = _mm256_set1_pd(0.0);
        for (int i = 0; i < 5; i++) {
            const __m256d sv = _mm256_loadu_pd(&S[4 * (1 + i)]);
            const __m256d rv = _mm256_loadu_pd(&S[4 * (6 + i)]);
            p0 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDC_11[0][i]), sv, p0);
            q0 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDS_11[0][i]), rv, q0);
            p1 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDC_11[1][i]), sv, p1);
            q1 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDS_11[1][i]), rv, q1);
            p2 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDC_11[2][i]), sv, p2);
            q2 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDS_11[2][i]), rv, q2);
            p3 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDC_11[3][i]), sv, p3);
            q3 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDS_11[3][i]), rv, q3);
            p4 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDC_11[4][i]), sv, p4);
            q4 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDS_11[4][i]), rv, q4);
        }
        const __m256d a0 = _mm256_add_pd(p0, q0);
        const __m256d b0 = _mm256_sub_pd(p0, q0);
        const __m256d oa0 = a0;
        _mm256_storeu_pd(&zout[2*((size_t)1*OLs + k)], oa0);
        const __m256d ob0 = b0;
        _mm256_storeu_pd(&zout[2*((size_t)10*OLs + k)], ob0);
        const __m256d a1 = _mm256_add_pd(p1, q1);
        const __m256d b1 = _mm256_sub_pd(p1, q1);
        const __m256d oa1 = a1;
        _mm256_storeu_pd(&zout[2*((size_t)2*OLs + k)], oa1);
        const __m256d ob1 = b1;
        _mm256_storeu_pd(&zout[2*((size_t)9*OLs + k)], ob1);
        const __m256d a2 = _mm256_add_pd(p2, q2);
        const __m256d b2 = _mm256_sub_pd(p2, q2);
        const __m256d oa2 = a2;
        _mm256_storeu_pd(&zout[2*((size_t)3*OLs + k)], oa2);
        const __m256d ob2 = b2;
        _mm256_storeu_pd(&zout[2*((size_t)8*OLs + k)], ob2);
        const __m256d a3 = _mm256_add_pd(p3, q3);
        const __m256d b3 = _mm256_sub_pd(p3, q3);
        const __m256d oa3 = a3;
        _mm256_storeu_pd(&zout[2*((size_t)4*OLs + k)], oa3);
        const __m256d ob3 = b3;
        _mm256_storeu_pd(&zout[2*((size_t)7*OLs + k)], ob3);
        const __m256d a4 = _mm256_add_pd(p4, q4);
        const __m256d b4 = _mm256_sub_pd(p4, q4);
        const __m256d oa4 = a4;
        _mm256_storeu_pd(&zout[2*((size_t)5*OLs + k)], oa4);
        const __m256d ob4 = b4;
        _mm256_storeu_pd(&zout[2*((size_t)6*OLs + k)], ob4);
        }
    }
    if (k < count) {  /* the odd blocked passes at VEX-128, one complex */
        { /* ODD PASS 1 (pair order): legs -> X[0], pairs -> S[0..10] */
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        _mm_storeu_pd(&S[0], z0);
        const __m128d z1 = _mm_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m128d z11 = _mm_fmaddsub_pd(z1, _mm_set1_pd(twp[0]), _mm_mul_pd(_mm_set1_pd(twp[1]), _mm_permute_pd(z1, 0x1)));
        const __m128d z10 = _mm_loadu_pd(&zin[2*((size_t)10*Ls + k)]);
        const __m128d z20 = _mm_fmaddsub_pd(z10, _mm_set1_pd(twp[18]), _mm_mul_pd(_mm_set1_pd(twp[19]), _mm_permute_pd(z10, 0x1)));
        const __m128d z21 = _mm_add_pd(z11, z20);
        _mm_storeu_pd(&S[4], z21);
        const __m128d z26 = _mm_sub_pd(z11, z20);
        const __m128d z27 = _mm_xor_pd(_mm_permute_pd(z26, 0x1), _M_RE_n);
        _mm_storeu_pd(&S[24], z27);
        const __m128d z39 = _mm_add_pd(z0, z21);
        const __m128d z2 = _mm_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m128d z12 = _mm_fmaddsub_pd(z2, _mm_set1_pd(twp[2]), _mm_mul_pd(_mm_set1_pd(twp[3]), _mm_permute_pd(z2, 0x1)));
        const __m128d z9 = _mm_loadu_pd(&zin[2*((size_t)9*Ls + k)]);
        const __m128d z19 = _mm_fmaddsub_pd(z9, _mm_set1_pd(twp[16]), _mm_mul_pd(_mm_set1_pd(twp[17]), _mm_permute_pd(z9, 0x1)));
        const __m128d z22 = _mm_add_pd(z12, z19);
        _mm_storeu_pd(&S[8], z22);
        const __m128d z28 = _mm_sub_pd(z12, z19);
        const __m128d z29 = _mm_xor_pd(_mm_permute_pd(z28, 0x1), _M_RE_n);
        _mm_storeu_pd(&S[28], z29);
        const __m128d z42 = _mm_add_pd(z39, z22);
        const __m128d z3 = _mm_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m128d z13 = _mm_fmaddsub_pd(z3, _mm_set1_pd(twp[4]), _mm_mul_pd(_mm_set1_pd(twp[5]), _mm_permute_pd(z3, 0x1)));
        const __m128d z8 = _mm_loadu_pd(&zin[2*((size_t)8*Ls + k)]);
        const __m128d z18 = _mm_fmaddsub_pd(z8, _mm_set1_pd(twp[14]), _mm_mul_pd(_mm_set1_pd(twp[15]), _mm_permute_pd(z8, 0x1)));
        const __m128d z23 = _mm_add_pd(z13, z18);
        _mm_storeu_pd(&S[12], z23);
        const __m128d z30 = _mm_sub_pd(z13, z18);
        const __m128d z31 = _mm_xor_pd(_mm_permute_pd(z30, 0x1), _M_RE_n);
        _mm_storeu_pd(&S[32], z31);
        const __m128d z45 = _mm_add_pd(z42, z23);
        const __m128d z4 = _mm_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m128d z14 = _mm_fmaddsub_pd(z4, _mm_set1_pd(twp[6]), _mm_mul_pd(_mm_set1_pd(twp[7]), _mm_permute_pd(z4, 0x1)));
        const __m128d z7 = _mm_loadu_pd(&zin[2*((size_t)7*Ls + k)]);
        const __m128d z17 = _mm_fmaddsub_pd(z7, _mm_set1_pd(twp[12]), _mm_mul_pd(_mm_set1_pd(twp[13]), _mm_permute_pd(z7, 0x1)));
        const __m128d z24 = _mm_add_pd(z14, z17);
        _mm_storeu_pd(&S[16], z24);
        const __m128d z32 = _mm_sub_pd(z14, z17);
        const __m128d z33 = _mm_xor_pd(_mm_permute_pd(z32, 0x1), _M_RE_n);
        _mm_storeu_pd(&S[36], z33);
        const __m128d z48 = _mm_add_pd(z45, z24);
        const __m128d z5 = _mm_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m128d z15 = _mm_fmaddsub_pd(z5, _mm_set1_pd(twp[8]), _mm_mul_pd(_mm_set1_pd(twp[9]), _mm_permute_pd(z5, 0x1)));
        const __m128d z6 = _mm_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m128d z16 = _mm_fmaddsub_pd(z6, _mm_set1_pd(twp[10]), _mm_mul_pd(_mm_set1_pd(twp[11]), _mm_permute_pd(z6, 0x1)));
        const __m128d z25 = _mm_add_pd(z15, z16);
        _mm_storeu_pd(&S[20], z25);
        const __m128d z34 = _mm_sub_pd(z15, z16);
        const __m128d z35 = _mm_xor_pd(_mm_permute_pd(z34, 0x1), _M_RE_n);
        _mm_storeu_pd(&S[40], z35);
        const __m128d z51 = _mm_add_pd(z48, z25);
        _mm_storeu_pd(&zout[2*((size_t)0*OLs + k)], z51);
        }
        { /* ODD PASS 2: output pairs m = 1..5, term loop over S[] */
        const __m128d x0 = _mm_loadu_pd(&S[0]);
        __m128d p0 = x0;
        __m128d q0 = _mm_set1_pd(0.0);
        __m128d p1 = x0;
        __m128d q1 = _mm_set1_pd(0.0);
        __m128d p2 = x0;
        __m128d q2 = _mm_set1_pd(0.0);
        __m128d p3 = x0;
        __m128d q3 = _mm_set1_pd(0.0);
        __m128d p4 = x0;
        __m128d q4 = _mm_set1_pd(0.0);
        for (int i = 0; i < 5; i++) {
            const __m128d sv = _mm_loadu_pd(&S[4 * (1 + i)]);
            const __m128d rv = _mm_loadu_pd(&S[4 * (6 + i)]);
            p0 = _mm_fmadd_pd(_mm_set1_pd(_ODDC_11[0][i]), sv, p0);
            q0 = _mm_fmadd_pd(_mm_set1_pd(_ODDS_11[0][i]), rv, q0);
            p1 = _mm_fmadd_pd(_mm_set1_pd(_ODDC_11[1][i]), sv, p1);
            q1 = _mm_fmadd_pd(_mm_set1_pd(_ODDS_11[1][i]), rv, q1);
            p2 = _mm_fmadd_pd(_mm_set1_pd(_ODDC_11[2][i]), sv, p2);
            q2 = _mm_fmadd_pd(_mm_set1_pd(_ODDS_11[2][i]), rv, q2);
            p3 = _mm_fmadd_pd(_mm_set1_pd(_ODDC_11[3][i]), sv, p3);
            q3 = _mm_fmadd_pd(_mm_set1_pd(_ODDS_11[3][i]), rv, q3);
            p4 = _mm_fmadd_pd(_mm_set1_pd(_ODDC_11[4][i]), sv, p4);
            q4 = _mm_fmadd_pd(_mm_set1_pd(_ODDS_11[4][i]), rv, q4);
        }
        const __m128d a0 = _mm_add_pd(p0, q0);
        const __m128d b0 = _mm_sub_pd(p0, q0);
        const __m128d oa0 = a0;
        _mm_storeu_pd(&zout[2*((size_t)1*OLs + k)], oa0);
        const __m128d ob0 = b0;
        _mm_storeu_pd(&zout[2*((size_t)10*OLs + k)], ob0);
        const __m128d a1 = _mm_add_pd(p1, q1);
        const __m128d b1 = _mm_sub_pd(p1, q1);
        const __m128d oa1 = a1;
        _mm_storeu_pd(&zout[2*((size_t)2*OLs + k)], oa1);
        const __m128d ob1 = b1;
        _mm_storeu_pd(&zout[2*((size_t)9*OLs + k)], ob1);
        const __m128d a2 = _mm_add_pd(p2, q2);
        const __m128d b2 = _mm_sub_pd(p2, q2);
        const __m128d oa2 = a2;
        _mm_storeu_pd(&zout[2*((size_t)3*OLs + k)], oa2);
        const __m128d ob2 = b2;
        _mm_storeu_pd(&zout[2*((size_t)8*OLs + k)], ob2);
        const __m128d a3 = _mm_add_pd(p3, q3);
        const __m128d b3 = _mm_sub_pd(p3, q3);
        const __m128d oa3 = a3;
        _mm_storeu_pd(&zout[2*((size_t)4*OLs + k)], oa3);
        const __m128d ob3 = b3;
        _mm_storeu_pd(&zout[2*((size_t)7*OLs + k)], ob3);
        const __m128d a4 = _mm_add_pd(p4, q4);
        const __m128d b4 = _mm_sub_pd(p4, q4);
        const __m128d oa4 = a4;
        _mm_storeu_pd(&zout[2*((size_t)5*OLs + k)], oa4);
        const __m128d ob4 = b4;
        _mm_storeu_pd(&zout[2*((size_t)6*OLs + k)], ob4);
        }
    }
    twp += 20;
    zin += 2 * Gs;
    zout += 2 * Gs;
    }
}
