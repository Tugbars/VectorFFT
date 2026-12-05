/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix13_z_t2cs_fwd_avx2 - a 13-point forward DFT with twiddles, on columns that stand a stride
 * apart.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns k: leg l, for l = 1..12, is multiplied by its twiddle, and then
 *   the forward DFT of the 13 legs zin[2*(l*Ls + k*Gs)] is taken. Output p of column k goes to
 *   zout[2*(p*OLs + k*OGs)]. A column is one block of a stage of the flat chain: the columns
 *   stand Gs apart in the input and OGs apart in the output. zout may be zin: an iteration loads
 *   all its inputs before it stores.
 *   tw_re is a stream of twiddle records, one set for each group of 2 columns: for each leg 1..12
 *   one record of 8 values, the cosines of the columns, each twice, and then their sines with
 *   alternating sign, [c c ..][-s +s ..]. A set is 96 values, and the kernel reads the set of its
 *   group of columns. A twiddle costs one fused multiply-add and one swap of the real and the
 *   imaginary parts. tw_im is not used.
 *   Any count of at least 1. The main loop takes 2 columns for each iteration; what it leaves:
 *   the last column in 128-bit vectors, with the same passes.
 *   The odd transform is taken in passes. Pass 1 forms the sums and the differences of the pairs
 *   of legs l and 13 - l, stores output 0, and parks the pairs in the array S[] on the stack. The
 *   later passes each take a block of 6 pairs of outputs p and 13 - p and read the parked values
 *   back. So the kernel holds about 12 values at once, where a body of one pass opens the sums of
 *   all 13 outputs together. Pass 1 loads the legs pair by pair.
 *
 * Figures, one iteration of the main loop: 2 columns
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             72: 30 add/sub, 12 mul, 24 fused multiply-add, 6 sign flips
 *   shuffles               18
 *   loads / stores         40 / 26, and 12 broadcasts of a scalar
 *   values alive at once   14 at most, in the order written
 *   stack, GCC 16.2 -O3    37 stores, 19 reads (whole function, widest registers, S[] included)
 *
 * Made by
 *   gen_radix.exe 13 --cil-t2cs --isa avx2 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m256d _M_IM = { 0.0, -0.0, 0.0, -0.0 };  /* negate im lanes: x*(-i) */
static const __m128d _M_IM_n = { 0.0, -0.0 };  /* tail twin */
/* odd blocked: the weights of output m (row m-1) at term i (column i), cos / sin of 2*pi*((i+1)*m mod 13)/13 */
static const double _ODDC_13[6][6] = {
  { 0.88545602565320991, 0.56806474673115592, 0.12053668025532301, -0.35460488704253545, -0.74851074817110119, -0.97094181742605201 },
  { 0.56806474673115592, -0.35460488704253545, -0.97094181742605201, -0.7485107481711013, 0.1205366802553232, 0.88545602565321002 },
  { 0.12053668025532301, -0.97094181742605201, -0.3546048870425359, 0.88545602565321002, 0.56806474673115592, -0.74851074817110119 },
  { -0.35460488704253545, -0.7485107481711013, 0.88545602565321002, 0.12053668025532301, -0.97094181742605212, 0.56806474673115481 },
  { -0.74851074817110119, 0.1205366802553232, 0.56806474673115592, -0.97094181742605212, 0.88545602565321002, -0.35460488704253545 },
  { -0.97094181742605201, 0.88545602565321002, -0.74851074817110119, 0.56806474673115481, -0.35460488704253545, 0.1205366802553232 }
};
static const double _ODDS_13[6][6] = {
  { 0.46472317204376851, 0.82298386589365635, 0.99270887409805397, 0.93501624268541483, 0.66312265824079519, 0.23931566428755768 },
  { 0.82298386589365635, 0.93501624268541483, 0.23931566428755768, -0.66312265824079497, -0.99270887409805397, -0.4647231720437684 },
  { 0.99270887409805397, 0.23931566428755768, -0.93501624268541472, -0.4647231720437684, 0.82298386589365635, 0.66312265824079519 },
  { 0.93501624268541483, -0.66312265824079497, -0.4647231720437684, 0.99270887409805397, -0.23931566428755743, -0.82298386589365702 },
  { 0.66312265824079519, -0.99270887409805397, 0.82298386589365635, -0.23931566428755743, -0.4647231720437684, 0.93501624268541483 },
  { 0.23931566428755768, -0.4647231720437684, 0.66312265824079519, -0.82298386589365702, 0.93501624268541483, -0.99270887409805397 }
};

__attribute__((target("avx2,fma")))
void radix13_z_t2cs_fwd_avx2(
    const double *            zin,
    const double *            zin_unused,
    double       *            zout,
    double       *            zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im; (void)Gs; (void)OGs;
    double S[52];  /* half-DFT spill: function-scope, L1-hot across iterations */
    size_t k = 0;
    for (; k + 2 <= count; k += 2) {
        const double *twp = tw_re + (k / 2) * (size_t)96;
        { /* ODD PASS 1 (pair order): legs -> X[0], pairs -> S[0..12] */
        const __m256d z0 = _mm256_loadu2_m128d(&zin[2*((size_t)0*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)0*Ls + (size_t)k*Gs)]);
        _mm256_storeu_pd(&S[0], z0);
        const __m256d z1 = _mm256_loadu2_m128d(&zin[2*((size_t)1*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)1*Ls + (size_t)k*Gs)]);
        const __m256d z13 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[0]), z1, _mm256_mul_pd(_mm256_loadu_pd(&twp[4]), _mm256_permute_pd(z1, 0x5)));
        const __m256d z12 = _mm256_loadu2_m128d(&zin[2*((size_t)12*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)12*Ls + (size_t)k*Gs)]);
        const __m256d z24 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[88]), z12, _mm256_mul_pd(_mm256_loadu_pd(&twp[92]), _mm256_permute_pd(z12, 0x5)));
        const __m256d z25 = _mm256_add_pd(z13, z24);
        _mm256_storeu_pd(&S[4], z25);
        const __m256d z31 = _mm256_sub_pd(z13, z24);
        const __m256d z32 = _mm256_xor_pd(_mm256_permute_pd(z31, 0x5), _M_IM);
        _mm256_storeu_pd(&S[28], z32);
        const __m256d z46 = _mm256_add_pd(z0, z25);
        const __m256d z2 = _mm256_loadu2_m128d(&zin[2*((size_t)2*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)2*Ls + (size_t)k*Gs)]);
        const __m256d z14 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[8]), z2, _mm256_mul_pd(_mm256_loadu_pd(&twp[12]), _mm256_permute_pd(z2, 0x5)));
        const __m256d z11 = _mm256_loadu2_m128d(&zin[2*((size_t)11*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)11*Ls + (size_t)k*Gs)]);
        const __m256d z23 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[80]), z11, _mm256_mul_pd(_mm256_loadu_pd(&twp[84]), _mm256_permute_pd(z11, 0x5)));
        const __m256d z26 = _mm256_add_pd(z14, z23);
        _mm256_storeu_pd(&S[8], z26);
        const __m256d z33 = _mm256_sub_pd(z14, z23);
        const __m256d z34 = _mm256_xor_pd(_mm256_permute_pd(z33, 0x5), _M_IM);
        _mm256_storeu_pd(&S[32], z34);
        const __m256d z49 = _mm256_add_pd(z46, z26);
        const __m256d z3 = _mm256_loadu2_m128d(&zin[2*((size_t)3*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)3*Ls + (size_t)k*Gs)]);
        const __m256d z15 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[16]), z3, _mm256_mul_pd(_mm256_loadu_pd(&twp[20]), _mm256_permute_pd(z3, 0x5)));
        const __m256d z10 = _mm256_loadu2_m128d(&zin[2*((size_t)10*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)10*Ls + (size_t)k*Gs)]);
        const __m256d z22 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[72]), z10, _mm256_mul_pd(_mm256_loadu_pd(&twp[76]), _mm256_permute_pd(z10, 0x5)));
        const __m256d z27 = _mm256_add_pd(z15, z22);
        _mm256_storeu_pd(&S[12], z27);
        const __m256d z35 = _mm256_sub_pd(z15, z22);
        const __m256d z36 = _mm256_xor_pd(_mm256_permute_pd(z35, 0x5), _M_IM);
        _mm256_storeu_pd(&S[36], z36);
        const __m256d z52 = _mm256_add_pd(z49, z27);
        const __m256d z4 = _mm256_loadu2_m128d(&zin[2*((size_t)4*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)4*Ls + (size_t)k*Gs)]);
        const __m256d z16 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[24]), z4, _mm256_mul_pd(_mm256_loadu_pd(&twp[28]), _mm256_permute_pd(z4, 0x5)));
        const __m256d z9 = _mm256_loadu2_m128d(&zin[2*((size_t)9*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)9*Ls + (size_t)k*Gs)]);
        const __m256d z21 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[64]), z9, _mm256_mul_pd(_mm256_loadu_pd(&twp[68]), _mm256_permute_pd(z9, 0x5)));
        const __m256d z28 = _mm256_add_pd(z16, z21);
        _mm256_storeu_pd(&S[16], z28);
        const __m256d z37 = _mm256_sub_pd(z16, z21);
        const __m256d z38 = _mm256_xor_pd(_mm256_permute_pd(z37, 0x5), _M_IM);
        _mm256_storeu_pd(&S[40], z38);
        const __m256d z55 = _mm256_add_pd(z52, z28);
        const __m256d z5 = _mm256_loadu2_m128d(&zin[2*((size_t)5*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)5*Ls + (size_t)k*Gs)]);
        const __m256d z17 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[32]), z5, _mm256_mul_pd(_mm256_loadu_pd(&twp[36]), _mm256_permute_pd(z5, 0x5)));
        const __m256d z8 = _mm256_loadu2_m128d(&zin[2*((size_t)8*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)8*Ls + (size_t)k*Gs)]);
        const __m256d z20 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[56]), z8, _mm256_mul_pd(_mm256_loadu_pd(&twp[60]), _mm256_permute_pd(z8, 0x5)));
        const __m256d z29 = _mm256_add_pd(z17, z20);
        _mm256_storeu_pd(&S[20], z29);
        const __m256d z39 = _mm256_sub_pd(z17, z20);
        const __m256d z40 = _mm256_xor_pd(_mm256_permute_pd(z39, 0x5), _M_IM);
        _mm256_storeu_pd(&S[44], z40);
        const __m256d z58 = _mm256_add_pd(z55, z29);
        const __m256d z6 = _mm256_loadu2_m128d(&zin[2*((size_t)6*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)6*Ls + (size_t)k*Gs)]);
        const __m256d z18 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[40]), z6, _mm256_mul_pd(_mm256_loadu_pd(&twp[44]), _mm256_permute_pd(z6, 0x5)));
        const __m256d z7 = _mm256_loadu2_m128d(&zin[2*((size_t)7*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)7*Ls + (size_t)k*Gs)]);
        const __m256d z19 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[48]), z7, _mm256_mul_pd(_mm256_loadu_pd(&twp[52]), _mm256_permute_pd(z7, 0x5)));
        const __m256d z30 = _mm256_add_pd(z18, z19);
        _mm256_storeu_pd(&S[24], z30);
        const __m256d z41 = _mm256_sub_pd(z18, z19);
        const __m256d z42 = _mm256_xor_pd(_mm256_permute_pd(z41, 0x5), _M_IM);
        _mm256_storeu_pd(&S[48], z42);
        const __m256d z61 = _mm256_add_pd(z58, z30);
        _mm256_storeu2_m128d(&zout[2*((size_t)0*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)0*OLs + (size_t)k*OGs)], z61);
        }
        { /* ODD PASS 2: output pairs m = 1..6, term loop over S[] */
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
        __m256d p5 = x0;
        __m256d q5 = _mm256_set1_pd(0.0);
        for (int i = 0; i < 6; i++) {
            const __m256d sv = _mm256_loadu_pd(&S[4 * (1 + i)]);
            const __m256d rv = _mm256_loadu_pd(&S[4 * (7 + i)]);
            p0 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDC_13[0][i]), sv, p0);
            q0 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDS_13[0][i]), rv, q0);
            p1 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDC_13[1][i]), sv, p1);
            q1 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDS_13[1][i]), rv, q1);
            p2 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDC_13[2][i]), sv, p2);
            q2 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDS_13[2][i]), rv, q2);
            p3 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDC_13[3][i]), sv, p3);
            q3 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDS_13[3][i]), rv, q3);
            p4 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDC_13[4][i]), sv, p4);
            q4 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDS_13[4][i]), rv, q4);
            p5 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDC_13[5][i]), sv, p5);
            q5 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDS_13[5][i]), rv, q5);
        }
        const __m256d a0 = _mm256_add_pd(p0, q0);
        const __m256d b0 = _mm256_sub_pd(p0, q0);
        const __m256d oa0 = a0;
        _mm256_storeu2_m128d(&zout[2*((size_t)1*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)1*OLs + (size_t)k*OGs)], oa0);
        const __m256d ob0 = b0;
        _mm256_storeu2_m128d(&zout[2*((size_t)12*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)12*OLs + (size_t)k*OGs)], ob0);
        const __m256d a1 = _mm256_add_pd(p1, q1);
        const __m256d b1 = _mm256_sub_pd(p1, q1);
        const __m256d oa1 = a1;
        _mm256_storeu2_m128d(&zout[2*((size_t)2*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)2*OLs + (size_t)k*OGs)], oa1);
        const __m256d ob1 = b1;
        _mm256_storeu2_m128d(&zout[2*((size_t)11*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)11*OLs + (size_t)k*OGs)], ob1);
        const __m256d a2 = _mm256_add_pd(p2, q2);
        const __m256d b2 = _mm256_sub_pd(p2, q2);
        const __m256d oa2 = a2;
        _mm256_storeu2_m128d(&zout[2*((size_t)3*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)3*OLs + (size_t)k*OGs)], oa2);
        const __m256d ob2 = b2;
        _mm256_storeu2_m128d(&zout[2*((size_t)10*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)10*OLs + (size_t)k*OGs)], ob2);
        const __m256d a3 = _mm256_add_pd(p3, q3);
        const __m256d b3 = _mm256_sub_pd(p3, q3);
        const __m256d oa3 = a3;
        _mm256_storeu2_m128d(&zout[2*((size_t)4*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)4*OLs + (size_t)k*OGs)], oa3);
        const __m256d ob3 = b3;
        _mm256_storeu2_m128d(&zout[2*((size_t)9*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)9*OLs + (size_t)k*OGs)], ob3);
        const __m256d a4 = _mm256_add_pd(p4, q4);
        const __m256d b4 = _mm256_sub_pd(p4, q4);
        const __m256d oa4 = a4;
        _mm256_storeu2_m128d(&zout[2*((size_t)5*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)5*OLs + (size_t)k*OGs)], oa4);
        const __m256d ob4 = b4;
        _mm256_storeu2_m128d(&zout[2*((size_t)8*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)8*OLs + (size_t)k*OGs)], ob4);
        const __m256d a5 = _mm256_add_pd(p5, q5);
        const __m256d b5 = _mm256_sub_pd(p5, q5);
        const __m256d oa5 = a5;
        _mm256_storeu2_m128d(&zout[2*((size_t)6*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)6*OLs + (size_t)k*OGs)], oa5);
        const __m256d ob5 = b5;
        _mm256_storeu2_m128d(&zout[2*((size_t)7*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)7*OLs + (size_t)k*OGs)], ob5);
        }
    }
    if (k < count) {  /* the odd blocked passes at VEX-128, one complex */
        const double *twp = tw_re + (k / 2) * (size_t)96;
        { /* ODD PASS 1 (pair order): legs -> X[0], pairs -> S[0..12] */
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)0*Ls + (size_t)k*Gs)]);
        _mm_storeu_pd(&S[0], z0);
        const __m128d z1 = _mm_loadu_pd(&zin[2*((size_t)1*Ls + (size_t)k*Gs)]);
        const __m128d z13 = _mm_fmadd_pd(_mm_loadu_pd(&twp[0]), z1, _mm_mul_pd(_mm_loadu_pd(&twp[4]), _mm_permute_pd(z1, 0x1)));
        const __m128d z12 = _mm_loadu_pd(&zin[2*((size_t)12*Ls + (size_t)k*Gs)]);
        const __m128d z24 = _mm_fmadd_pd(_mm_loadu_pd(&twp[88]), z12, _mm_mul_pd(_mm_loadu_pd(&twp[92]), _mm_permute_pd(z12, 0x1)));
        const __m128d z25 = _mm_add_pd(z13, z24);
        _mm_storeu_pd(&S[4], z25);
        const __m128d z31 = _mm_sub_pd(z13, z24);
        const __m128d z32 = _mm_xor_pd(_mm_permute_pd(z31, 0x1), _M_IM_n);
        _mm_storeu_pd(&S[28], z32);
        const __m128d z46 = _mm_add_pd(z0, z25);
        const __m128d z2 = _mm_loadu_pd(&zin[2*((size_t)2*Ls + (size_t)k*Gs)]);
        const __m128d z14 = _mm_fmadd_pd(_mm_loadu_pd(&twp[8]), z2, _mm_mul_pd(_mm_loadu_pd(&twp[12]), _mm_permute_pd(z2, 0x1)));
        const __m128d z11 = _mm_loadu_pd(&zin[2*((size_t)11*Ls + (size_t)k*Gs)]);
        const __m128d z23 = _mm_fmadd_pd(_mm_loadu_pd(&twp[80]), z11, _mm_mul_pd(_mm_loadu_pd(&twp[84]), _mm_permute_pd(z11, 0x1)));
        const __m128d z26 = _mm_add_pd(z14, z23);
        _mm_storeu_pd(&S[8], z26);
        const __m128d z33 = _mm_sub_pd(z14, z23);
        const __m128d z34 = _mm_xor_pd(_mm_permute_pd(z33, 0x1), _M_IM_n);
        _mm_storeu_pd(&S[32], z34);
        const __m128d z49 = _mm_add_pd(z46, z26);
        const __m128d z3 = _mm_loadu_pd(&zin[2*((size_t)3*Ls + (size_t)k*Gs)]);
        const __m128d z15 = _mm_fmadd_pd(_mm_loadu_pd(&twp[16]), z3, _mm_mul_pd(_mm_loadu_pd(&twp[20]), _mm_permute_pd(z3, 0x1)));
        const __m128d z10 = _mm_loadu_pd(&zin[2*((size_t)10*Ls + (size_t)k*Gs)]);
        const __m128d z22 = _mm_fmadd_pd(_mm_loadu_pd(&twp[72]), z10, _mm_mul_pd(_mm_loadu_pd(&twp[76]), _mm_permute_pd(z10, 0x1)));
        const __m128d z27 = _mm_add_pd(z15, z22);
        _mm_storeu_pd(&S[12], z27);
        const __m128d z35 = _mm_sub_pd(z15, z22);
        const __m128d z36 = _mm_xor_pd(_mm_permute_pd(z35, 0x1), _M_IM_n);
        _mm_storeu_pd(&S[36], z36);
        const __m128d z52 = _mm_add_pd(z49, z27);
        const __m128d z4 = _mm_loadu_pd(&zin[2*((size_t)4*Ls + (size_t)k*Gs)]);
        const __m128d z16 = _mm_fmadd_pd(_mm_loadu_pd(&twp[24]), z4, _mm_mul_pd(_mm_loadu_pd(&twp[28]), _mm_permute_pd(z4, 0x1)));
        const __m128d z9 = _mm_loadu_pd(&zin[2*((size_t)9*Ls + (size_t)k*Gs)]);
        const __m128d z21 = _mm_fmadd_pd(_mm_loadu_pd(&twp[64]), z9, _mm_mul_pd(_mm_loadu_pd(&twp[68]), _mm_permute_pd(z9, 0x1)));
        const __m128d z28 = _mm_add_pd(z16, z21);
        _mm_storeu_pd(&S[16], z28);
        const __m128d z37 = _mm_sub_pd(z16, z21);
        const __m128d z38 = _mm_xor_pd(_mm_permute_pd(z37, 0x1), _M_IM_n);
        _mm_storeu_pd(&S[40], z38);
        const __m128d z55 = _mm_add_pd(z52, z28);
        const __m128d z5 = _mm_loadu_pd(&zin[2*((size_t)5*Ls + (size_t)k*Gs)]);
        const __m128d z17 = _mm_fmadd_pd(_mm_loadu_pd(&twp[32]), z5, _mm_mul_pd(_mm_loadu_pd(&twp[36]), _mm_permute_pd(z5, 0x1)));
        const __m128d z8 = _mm_loadu_pd(&zin[2*((size_t)8*Ls + (size_t)k*Gs)]);
        const __m128d z20 = _mm_fmadd_pd(_mm_loadu_pd(&twp[56]), z8, _mm_mul_pd(_mm_loadu_pd(&twp[60]), _mm_permute_pd(z8, 0x1)));
        const __m128d z29 = _mm_add_pd(z17, z20);
        _mm_storeu_pd(&S[20], z29);
        const __m128d z39 = _mm_sub_pd(z17, z20);
        const __m128d z40 = _mm_xor_pd(_mm_permute_pd(z39, 0x1), _M_IM_n);
        _mm_storeu_pd(&S[44], z40);
        const __m128d z58 = _mm_add_pd(z55, z29);
        const __m128d z6 = _mm_loadu_pd(&zin[2*((size_t)6*Ls + (size_t)k*Gs)]);
        const __m128d z18 = _mm_fmadd_pd(_mm_loadu_pd(&twp[40]), z6, _mm_mul_pd(_mm_loadu_pd(&twp[44]), _mm_permute_pd(z6, 0x1)));
        const __m128d z7 = _mm_loadu_pd(&zin[2*((size_t)7*Ls + (size_t)k*Gs)]);
        const __m128d z19 = _mm_fmadd_pd(_mm_loadu_pd(&twp[48]), z7, _mm_mul_pd(_mm_loadu_pd(&twp[52]), _mm_permute_pd(z7, 0x1)));
        const __m128d z30 = _mm_add_pd(z18, z19);
        _mm_storeu_pd(&S[24], z30);
        const __m128d z41 = _mm_sub_pd(z18, z19);
        const __m128d z42 = _mm_xor_pd(_mm_permute_pd(z41, 0x1), _M_IM_n);
        _mm_storeu_pd(&S[48], z42);
        const __m128d z61 = _mm_add_pd(z58, z30);
        _mm_storeu_pd(&zout[2*((size_t)0*OLs + (size_t)k*OGs)], z61);
        }
        { /* ODD PASS 2: output pairs m = 1..6, term loop over S[] */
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
        __m128d p5 = x0;
        __m128d q5 = _mm_set1_pd(0.0);
        for (int i = 0; i < 6; i++) {
            const __m128d sv = _mm_loadu_pd(&S[4 * (1 + i)]);
            const __m128d rv = _mm_loadu_pd(&S[4 * (7 + i)]);
            p0 = _mm_fmadd_pd(_mm_set1_pd(_ODDC_13[0][i]), sv, p0);
            q0 = _mm_fmadd_pd(_mm_set1_pd(_ODDS_13[0][i]), rv, q0);
            p1 = _mm_fmadd_pd(_mm_set1_pd(_ODDC_13[1][i]), sv, p1);
            q1 = _mm_fmadd_pd(_mm_set1_pd(_ODDS_13[1][i]), rv, q1);
            p2 = _mm_fmadd_pd(_mm_set1_pd(_ODDC_13[2][i]), sv, p2);
            q2 = _mm_fmadd_pd(_mm_set1_pd(_ODDS_13[2][i]), rv, q2);
            p3 = _mm_fmadd_pd(_mm_set1_pd(_ODDC_13[3][i]), sv, p3);
            q3 = _mm_fmadd_pd(_mm_set1_pd(_ODDS_13[3][i]), rv, q3);
            p4 = _mm_fmadd_pd(_mm_set1_pd(_ODDC_13[4][i]), sv, p4);
            q4 = _mm_fmadd_pd(_mm_set1_pd(_ODDS_13[4][i]), rv, q4);
            p5 = _mm_fmadd_pd(_mm_set1_pd(_ODDC_13[5][i]), sv, p5);
            q5 = _mm_fmadd_pd(_mm_set1_pd(_ODDS_13[5][i]), rv, q5);
        }
        const __m128d a0 = _mm_add_pd(p0, q0);
        const __m128d b0 = _mm_sub_pd(p0, q0);
        const __m128d oa0 = a0;
        _mm_storeu_pd(&zout[2*((size_t)1*OLs + (size_t)k*OGs)], oa0);
        const __m128d ob0 = b0;
        _mm_storeu_pd(&zout[2*((size_t)12*OLs + (size_t)k*OGs)], ob0);
        const __m128d a1 = _mm_add_pd(p1, q1);
        const __m128d b1 = _mm_sub_pd(p1, q1);
        const __m128d oa1 = a1;
        _mm_storeu_pd(&zout[2*((size_t)2*OLs + (size_t)k*OGs)], oa1);
        const __m128d ob1 = b1;
        _mm_storeu_pd(&zout[2*((size_t)11*OLs + (size_t)k*OGs)], ob1);
        const __m128d a2 = _mm_add_pd(p2, q2);
        const __m128d b2 = _mm_sub_pd(p2, q2);
        const __m128d oa2 = a2;
        _mm_storeu_pd(&zout[2*((size_t)3*OLs + (size_t)k*OGs)], oa2);
        const __m128d ob2 = b2;
        _mm_storeu_pd(&zout[2*((size_t)10*OLs + (size_t)k*OGs)], ob2);
        const __m128d a3 = _mm_add_pd(p3, q3);
        const __m128d b3 = _mm_sub_pd(p3, q3);
        const __m128d oa3 = a3;
        _mm_storeu_pd(&zout[2*((size_t)4*OLs + (size_t)k*OGs)], oa3);
        const __m128d ob3 = b3;
        _mm_storeu_pd(&zout[2*((size_t)9*OLs + (size_t)k*OGs)], ob3);
        const __m128d a4 = _mm_add_pd(p4, q4);
        const __m128d b4 = _mm_sub_pd(p4, q4);
        const __m128d oa4 = a4;
        _mm_storeu_pd(&zout[2*((size_t)5*OLs + (size_t)k*OGs)], oa4);
        const __m128d ob4 = b4;
        _mm_storeu_pd(&zout[2*((size_t)8*OLs + (size_t)k*OGs)], ob4);
        const __m128d a5 = _mm_add_pd(p5, q5);
        const __m128d b5 = _mm_sub_pd(p5, q5);
        const __m128d oa5 = a5;
        _mm_storeu_pd(&zout[2*((size_t)6*OLs + (size_t)k*OGs)], oa5);
        const __m128d ob5 = b5;
        _mm_storeu_pd(&zout[2*((size_t)7*OLs + (size_t)k*OGs)], ob5);
        }
    }
}
