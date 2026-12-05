/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix9_z_n1ch_fwd_avx2 - a 9-point forward DFT down the columns of a plane, without twiddles.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` adjacent columns k of a plane whose rows are Ls apart: the forward DFT of
 *   the 9 values zin[2*(l*Ls + k)], l = 0..8. Output p of column k goes to zout[2*(p*OLs + k)].
 *   No twiddle table: tw_re and tw_im are not used. The stage works in place: zout may be zin.
 *   Any count of at least 1. The main loop takes 2 columns for each iteration; what it leaves:
 *   one column at a time in 128-bit vectors.
 *   The odd transform is taken in passes. Pass 1 forms the sums and the differences of the pairs
 *   of legs l and 9 - l, stores output 0, and parks the pairs in the array S[] on the stack. The
 *   later passes each take a block of 6 pairs of outputs p and 9 - p and read the parked values
 *   back. So the kernel holds about 12 values at once, where a body of one pass opens the sums of
 *   all 9 outputs together.
 *   The stores to the plane leave as two 128-bit halves. On a plane with an odd number of columns
 *   in a row, a 256-bit store of two columns crosses a cache line on every other row; a 128-bit
 *   store of one complex value never does.
 *
 * Figures, one iteration of the main loop: 2 columns
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             32: 20 add/sub, 0 mul, 8 fused multiply-add, 4 sign flips
 *   shuffles               13
 *   loads / stores         12 / 27, and 8 broadcasts of a scalar
 *   values alive at once   10 at most, in the order written
 *   stack, GCC 16.2 -O3    8 stores, 5 reads (whole function, widest registers, S[] included)
 *
 * Made by
 *   gen_radix.exe 9 --cil-n1c --cil-st128 --isa avx2 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m256d _M_IM = { 0.0, -0.0, 0.0, -0.0 };  /* negate im lanes: x*(-i) */
static const __m128d _M_IM_n = { 0.0, -0.0 };  /* tail twin */
static const __m128d _ZW0_c = { 0.64278760968653925, 0.64278760968653925 };
static const __m128d _ZW0_s = { -0, 0 };
static const __m128d _ZW1_c = { 0.98480775301220802, 0.98480775301220802 };
static const __m128d _ZW1_s = { -0, 0 };
static const __m128d _ZW2_c = { 0.34202014332566888, 0.34202014332566888 };
static const __m128d _ZW2_s = { -0, 0 };
static const __m128d _ZW3_c = { 0.86602540378443871, 0.86602540378443871 };
static const __m128d _ZW3_s = { -0, 0 };
static const __m128d _ZW4_c = { 1, 1 };
static const __m128d _ZW4_s = { -0.98480775301220802, 0.98480775301220802 };
static const __m128d _ZW5_c = { 1, 1 };
static const __m128d _ZW5_s = { -0.34202014332566888, 0.34202014332566888 };
static const __m128d _ZW6_c = { 1, 1 };
static const __m128d _ZW6_s = { -0.64278760968653958, 0.64278760968653958 };
static const __m128d _ZW7_c = { 1, 1 };
static const __m128d _ZW7_s = { -0.86602540378443871, 0.86602540378443871 };
static const __m128d _ZW8_c = { 1, 1 };
static const __m128d _ZW8_s = { -0.86602540378443837, 0.86602540378443837 };
static const __m128d _ZW9_c = { 1, 1 };
static const __m128d _ZW9_s = { -0.98480775301220813, 0.98480775301220813 };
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
void radix9_z_n1ch_fwd_avx2(
    const double *            zin,
    const double *            zin_unused,
    double       *            zout,
    double       *            zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im; (void)Gs; (void)OGs; (void)tw_re;
    double S[36];  /* half-DFT spill: function-scope, L1-hot across iterations */
    size_t k = 0;
    for (; k + 2 <= count; k += 2) {
        { /* ODD PASS 1: legs -> X[0], pairs -> S[0..8] */
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m256d z2 = _mm256_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m256d z3 = _mm256_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m256d z4 = _mm256_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m256d z5 = _mm256_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m256d z6 = _mm256_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m256d z7 = _mm256_loadu_pd(&zin[2*((size_t)7*Ls + k)]);
        const __m256d z8 = _mm256_loadu_pd(&zin[2*((size_t)8*Ls + k)]);
        const __m256d z19 = _mm256_sub_pd(z4, z5);
        const __m256d z20 = _mm256_xor_pd(_mm256_permute_pd(z19, 0x5), _M_IM);
        const __m256d z12 = _mm256_add_pd(z4, z5);
        const __m256d z17 = _mm256_sub_pd(z3, z6);
        const __m256d z18 = _mm256_xor_pd(_mm256_permute_pd(z17, 0x5), _M_IM);
        const __m256d z11 = _mm256_add_pd(z3, z6);
        const __m256d z15 = _mm256_sub_pd(z2, z7);
        const __m256d z16 = _mm256_xor_pd(_mm256_permute_pd(z15, 0x5), _M_IM);
        const __m256d z10 = _mm256_add_pd(z2, z7);
        const __m256d z13 = _mm256_sub_pd(z1, z8);
        const __m256d z14 = _mm256_xor_pd(_mm256_permute_pd(z13, 0x5), _M_IM);
        const __m256d z9 = _mm256_add_pd(z1, z8);
        const __m256d z21 = _mm256_add_pd(z0, z9);
        const __m256d z22 = _mm256_add_pd(z21, z10);
        const __m256d z23 = _mm256_add_pd(z22, z11);
        const __m256d z24 = _mm256_add_pd(z23, z12);
        _mm_storeu_pd(&zout[2*((size_t)0*OLs + k)], _mm256_castpd256_pd128(z24)); _mm_storeu_pd(&zout[2*((size_t)0*OLs + k)] + 2, _mm256_extractf128_pd(z24, 1));
        _mm256_storeu_pd(&S[0], z0);
        _mm256_storeu_pd(&S[4], z9);
        _mm256_storeu_pd(&S[8], z10);
        _mm256_storeu_pd(&S[12], z11);
        _mm256_storeu_pd(&S[16], z12);
        _mm256_storeu_pd(&S[20], z14);
        _mm256_storeu_pd(&S[24], z16);
        _mm256_storeu_pd(&S[28], z18);
        _mm256_storeu_pd(&S[32], z20);
        }
        { /* ODD PASS 2: output pairs m = 1..4, term loop over S[] */
        const __m256d x0 = _mm256_loadu_pd(&S[0]);
        __m256d p0 = x0;
        __m256d q0 = _mm256_set1_pd(0.0);
        __m256d p1 = x0;
        __m256d q1 = _mm256_set1_pd(0.0);
        __m256d p2 = x0;
        __m256d q2 = _mm256_set1_pd(0.0);
        __m256d p3 = x0;
        __m256d q3 = _mm256_set1_pd(0.0);
        for (int i = 0; i < 4; i++) {
            const __m256d sv = _mm256_loadu_pd(&S[4 * (1 + i)]);
            const __m256d rv = _mm256_loadu_pd(&S[4 * (5 + i)]);
            p0 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDC_9[0][i]), sv, p0);
            q0 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDS_9[0][i]), rv, q0);
            p1 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDC_9[1][i]), sv, p1);
            q1 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDS_9[1][i]), rv, q1);
            p2 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDC_9[2][i]), sv, p2);
            q2 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDS_9[2][i]), rv, q2);
            p3 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDC_9[3][i]), sv, p3);
            q3 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDS_9[3][i]), rv, q3);
        }
        const __m256d a0 = _mm256_add_pd(p0, q0);
        const __m256d b0 = _mm256_sub_pd(p0, q0);
        const __m256d oa0 = a0;
        _mm_storeu_pd(&zout[2*((size_t)1*OLs + k)], _mm256_castpd256_pd128(oa0)); _mm_storeu_pd(&zout[2*((size_t)1*OLs + k)] + 2, _mm256_extractf128_pd(oa0, 1));
        const __m256d ob0 = b0;
        _mm_storeu_pd(&zout[2*((size_t)8*OLs + k)], _mm256_castpd256_pd128(ob0)); _mm_storeu_pd(&zout[2*((size_t)8*OLs + k)] + 2, _mm256_extractf128_pd(ob0, 1));
        const __m256d a1 = _mm256_add_pd(p1, q1);
        const __m256d b1 = _mm256_sub_pd(p1, q1);
        const __m256d oa1 = a1;
        _mm_storeu_pd(&zout[2*((size_t)2*OLs + k)], _mm256_castpd256_pd128(oa1)); _mm_storeu_pd(&zout[2*((size_t)2*OLs + k)] + 2, _mm256_extractf128_pd(oa1, 1));
        const __m256d ob1 = b1;
        _mm_storeu_pd(&zout[2*((size_t)7*OLs + k)], _mm256_castpd256_pd128(ob1)); _mm_storeu_pd(&zout[2*((size_t)7*OLs + k)] + 2, _mm256_extractf128_pd(ob1, 1));
        const __m256d a2 = _mm256_add_pd(p2, q2);
        const __m256d b2 = _mm256_sub_pd(p2, q2);
        const __m256d oa2 = a2;
        _mm_storeu_pd(&zout[2*((size_t)3*OLs + k)], _mm256_castpd256_pd128(oa2)); _mm_storeu_pd(&zout[2*((size_t)3*OLs + k)] + 2, _mm256_extractf128_pd(oa2, 1));
        const __m256d ob2 = b2;
        _mm_storeu_pd(&zout[2*((size_t)6*OLs + k)], _mm256_castpd256_pd128(ob2)); _mm_storeu_pd(&zout[2*((size_t)6*OLs + k)] + 2, _mm256_extractf128_pd(ob2, 1));
        const __m256d a3 = _mm256_add_pd(p3, q3);
        const __m256d b3 = _mm256_sub_pd(p3, q3);
        const __m256d oa3 = a3;
        _mm_storeu_pd(&zout[2*((size_t)4*OLs + k)], _mm256_castpd256_pd128(oa3)); _mm_storeu_pd(&zout[2*((size_t)4*OLs + k)] + 2, _mm256_extractf128_pd(oa3, 1));
        const __m256d ob3 = b3;
        _mm_storeu_pd(&zout[2*((size_t)5*OLs + k)], _mm256_castpd256_pd128(ob3)); _mm_storeu_pd(&zout[2*((size_t)5*OLs + k)] + 2, _mm256_extractf128_pd(ob3, 1));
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
        const __m128d z19 = _mm_sub_pd(z4, z5);
        const __m128d z12 = _mm_add_pd(z4, z5);
        const __m128d z17 = _mm_sub_pd(z3, z6);
        const __m128d z11 = _mm_add_pd(z3, z6);
        const __m128d z15 = _mm_sub_pd(z2, z7);
        const __m128d z10 = _mm_add_pd(z2, z7);
        const __m128d z13 = _mm_sub_pd(z1, z8);
        const __m128d z9 = _mm_add_pd(z1, z8);
        const __m128d z14 = _mm_xor_pd(_mm_permute_pd(z13, 0x1), _M_IM_n);
        const __m128d z25 = _mm_fmadd_pd(_mm_set1_pd(0.76604444311897801), z9, z0);
        const __m128d z26 = _mm_mul_pd(_ZW0_c, z14);
        const __m128d z35 = _mm_fmadd_pd(_mm_set1_pd(0.17364817766693041), z9, z0);
        const __m128d z36 = _mm_mul_pd(_ZW1_c, z14);
        const __m128d z45 = _mm_fnmadd_pd(_mm_set1_pd(0.49999999999999978), z9, z0);
        const __m128d z54 = _mm_fnmadd_pd(_mm_set1_pd(0.93969262078590832), z9, z0);
        const __m128d z55 = _mm_mul_pd(_ZW2_c, z14);
        const __m128d z21 = _mm_add_pd(z0, z9);
        const __m128d z46 = _mm_mul_pd(_ZW3_c, z14);
        const __m128d z27 = _mm_fmadd_pd(_mm_set1_pd(0.17364817766693041), z10, z25);
        const __m128d z28 = _mm_fnmadd_pd(_ZW4_s, _mm_permute_pd(z15, 0x1), z26);
        const __m128d z37 = _mm_fnmadd_pd(_mm_set1_pd(0.93969262078590832), z10, z35);
        const __m128d z38 = _mm_fnmadd_pd(_ZW5_s, _mm_permute_pd(z15, 0x1), z36);
        const __m128d z47 = _mm_fnmadd_pd(_mm_set1_pd(0.50000000000000044), z10, z45);
        const __m128d z56 = _mm_fmadd_pd(_mm_set1_pd(0.76604444311897779), z10, z54);
        const __m128d z57 = _mm_fmadd_pd(_ZW6_s, _mm_permute_pd(z15, 0x1), z55);
        const __m128d z22 = _mm_add_pd(z21, z10);
        const __m128d z29 = _mm_fnmadd_pd(_mm_set1_pd(0.49999999999999978), z11, z27);
        const __m128d z30 = _mm_fnmadd_pd(_ZW7_s, _mm_permute_pd(z17, 0x1), z28);
        const __m128d z39 = _mm_fnmadd_pd(_mm_set1_pd(0.50000000000000044), z11, z37);
        const __m128d z40 = _mm_fmadd_pd(_ZW8_s, _mm_permute_pd(z17, 0x1), z38);
        const __m128d z48 = _mm_fmadd_pd(_ZW8_s, _mm_permute_pd(z15, 0x1), z46);
        const __m128d z49 = _mm_add_pd(z47, z11);
        const __m128d z58 = _mm_fnmadd_pd(_mm_set1_pd(0.49999999999999978), z11, z56);
        const __m128d z59 = _mm_fnmadd_pd(_ZW7_s, _mm_permute_pd(z17, 0x1), z57);
        const __m128d z23 = _mm_add_pd(z22, z11);
        const __m128d z24 = _mm_add_pd(z23, z12);
        const __m128d z31 = _mm_fnmadd_pd(_mm_set1_pd(0.93969262078590832), z12, z29);
        const __m128d z32 = _mm_fnmadd_pd(_ZW5_s, _mm_permute_pd(z19, 0x1), z30);
        const __m128d z33 = _mm_sub_pd(z31, z32);
        const __m128d z34 = _mm_add_pd(z31, z32);
        const __m128d z41 = _mm_fmadd_pd(_mm_set1_pd(0.76604444311897779), z12, z39);
        const __m128d z42 = _mm_fmadd_pd(_ZW6_s, _mm_permute_pd(z19, 0x1), z40);
        const __m128d z43 = _mm_sub_pd(z41, z42);
        const __m128d z44 = _mm_add_pd(z41, z42);
        const __m128d z50 = _mm_fnmadd_pd(_mm_set1_pd(0.49999999999999978), z12, z49);
        const __m128d z51 = _mm_fnmadd_pd(_ZW7_s, _mm_permute_pd(z19, 0x1), z48);
        const __m128d z52 = _mm_sub_pd(z50, z51);
        const __m128d z53 = _mm_add_pd(z50, z51);
        const __m128d z60 = _mm_fmadd_pd(_mm_set1_pd(0.17364817766692997), z12, z58);
        const __m128d z61 = _mm_fmadd_pd(_ZW9_s, _mm_permute_pd(z19, 0x1), z59);
        const __m128d z62 = _mm_sub_pd(z60, z61);
        const __m128d z63 = _mm_add_pd(z60, z61);
        _mm_storeu_pd(&zout[2*((size_t)0*OLs + k)], z24);
        _mm_storeu_pd(&zout[2*((size_t)1*OLs + k)], z34);
        _mm_storeu_pd(&zout[2*((size_t)2*OLs + k)], z44);
        _mm_storeu_pd(&zout[2*((size_t)3*OLs + k)], z53);
        _mm_storeu_pd(&zout[2*((size_t)4*OLs + k)], z63);
        _mm_storeu_pd(&zout[2*((size_t)5*OLs + k)], z62);
        _mm_storeu_pd(&zout[2*((size_t)6*OLs + k)], z52);
        _mm_storeu_pd(&zout[2*((size_t)7*OLs + k)], z43);
        _mm_storeu_pd(&zout[2*((size_t)8*OLs + k)], z33);
    }
}
