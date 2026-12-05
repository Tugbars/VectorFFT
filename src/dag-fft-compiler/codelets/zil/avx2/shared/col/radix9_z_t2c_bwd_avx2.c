/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix9_z_t2c_bwd_avx2 - one backward stage of radix 9, in place, with one twiddle for each leg
 * and group.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   One call is one stage, in place, over OGs groups that stand Gs apart. For group d the 9 legs
 *   start at zin + 2*(l*Ls + d*Gs), l = 0..8, and `count` is the number of adjacent columns of a
 *   group. Leg l, for l = 1..8, is multiplied by its twiddle, and then the backward DFT of the
 *   legs is taken. Output p goes to the place of leg p. The backward DFT is not normalized. A
 *   column chain of a 2D plan passes the digits of its stage as the groups, with Gs the distance
 *   between two rows; the flat chain passes its blocks.
 *   tw_re holds, for each group d and each leg 1..8, one record [c, s] of two doubles: the
 *   twiddle c + i s, which the kernel broadcasts to all the columns. The caller builds the table,
 *   conjugated, and runs the stages of a chain in reverse. tw_im is not used.
 *   Any count of at least 1, for each group. The main loop takes 2 columns for each iteration;
 *   what it leaves: one column at a time in 128-bit vectors.
 *   The odd transform is taken in passes. Pass 1 forms the sums and the differences of the pairs
 *   of legs l and 9 - l, stores output 0, and parks the pairs in the array S[] on the stack. The
 *   later passes each take a block of 6 pairs of outputs p and 9 - p and read the parked values
 *   back. So the kernel holds about 12 values at once, where a body of one pass opens the sums of
 *   all 9 outputs together. Pass 1 loads the legs pair by pair.
 *
 * Figures, one iteration of the main loop: 2 columns
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             48: 20 add/sub, 8 mul, 16 fused multiply-add, 4 sign flips
 *   shuffles               12
 *   loads / stores         12 / 18, and 24 broadcasts of a scalar
 *   values alive at once   10 at most, in the order written
 *   stack, GCC 16.2 -O3    9 stores, 3 reads (whole function, widest registers, S[] included)
 *
 * Made by
 *   gen_radix.exe 9 --cil-t2c --cil-bwd --isa avx2 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m256d _M_RE = { -0.0, 0.0, -0.0, 0.0 };  /* negate re lanes: x*(+i) */
static const __m128d _M_RE_n = { -0.0, 0.0 };  /* tail twin */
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
void radix9_z_t2c_bwd_avx2(
    const double *            zin,
    const double *            zin_unused,
    double       *            zout,
    double       *            zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im;
    double S[36];  /* half-DFT spill: function-scope, L1-hot across iterations */
    const double *twp = tw_re;
    for (size_t d = 0; d < OGs; d++) {
    size_t k = 0;
    for (; k + 2 <= count; k += 2) {
        { /* ODD PASS 1 (pair order): legs -> X[0], pairs -> S[0..8] */
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        _mm256_storeu_pd(&S[0], z0);
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m256d z9 = _mm256_fmaddsub_pd(z1, _mm256_set1_pd(twp[0]), _mm256_mul_pd(_mm256_set1_pd(twp[1]), _mm256_permute_pd(z1, 0x5)));
        const __m256d z8 = _mm256_loadu_pd(&zin[2*((size_t)8*Ls + k)]);
        const __m256d z16 = _mm256_fmaddsub_pd(z8, _mm256_set1_pd(twp[14]), _mm256_mul_pd(_mm256_set1_pd(twp[15]), _mm256_permute_pd(z8, 0x5)));
        const __m256d z17 = _mm256_add_pd(z9, z16);
        _mm256_storeu_pd(&S[4], z17);
        const __m256d z21 = _mm256_sub_pd(z9, z16);
        const __m256d z22 = _mm256_xor_pd(_mm256_permute_pd(z21, 0x5), _M_RE);
        _mm256_storeu_pd(&S[20], z22);
        const __m256d z32 = _mm256_add_pd(z0, z17);
        const __m256d z2 = _mm256_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m256d z10 = _mm256_fmaddsub_pd(z2, _mm256_set1_pd(twp[2]), _mm256_mul_pd(_mm256_set1_pd(twp[3]), _mm256_permute_pd(z2, 0x5)));
        const __m256d z7 = _mm256_loadu_pd(&zin[2*((size_t)7*Ls + k)]);
        const __m256d z15 = _mm256_fmaddsub_pd(z7, _mm256_set1_pd(twp[12]), _mm256_mul_pd(_mm256_set1_pd(twp[13]), _mm256_permute_pd(z7, 0x5)));
        const __m256d z18 = _mm256_add_pd(z10, z15);
        _mm256_storeu_pd(&S[8], z18);
        const __m256d z23 = _mm256_sub_pd(z10, z15);
        const __m256d z24 = _mm256_xor_pd(_mm256_permute_pd(z23, 0x5), _M_RE);
        _mm256_storeu_pd(&S[24], z24);
        const __m256d z35 = _mm256_add_pd(z32, z18);
        const __m256d z3 = _mm256_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m256d z11 = _mm256_fmaddsub_pd(z3, _mm256_set1_pd(twp[4]), _mm256_mul_pd(_mm256_set1_pd(twp[5]), _mm256_permute_pd(z3, 0x5)));
        const __m256d z6 = _mm256_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m256d z14 = _mm256_fmaddsub_pd(z6, _mm256_set1_pd(twp[10]), _mm256_mul_pd(_mm256_set1_pd(twp[11]), _mm256_permute_pd(z6, 0x5)));
        const __m256d z19 = _mm256_add_pd(z11, z14);
        _mm256_storeu_pd(&S[12], z19);
        const __m256d z25 = _mm256_sub_pd(z11, z14);
        const __m256d z26 = _mm256_xor_pd(_mm256_permute_pd(z25, 0x5), _M_RE);
        _mm256_storeu_pd(&S[28], z26);
        const __m256d z38 = _mm256_add_pd(z35, z19);
        const __m256d z4 = _mm256_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m256d z12 = _mm256_fmaddsub_pd(z4, _mm256_set1_pd(twp[6]), _mm256_mul_pd(_mm256_set1_pd(twp[7]), _mm256_permute_pd(z4, 0x5)));
        const __m256d z5 = _mm256_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m256d z13 = _mm256_fmaddsub_pd(z5, _mm256_set1_pd(twp[8]), _mm256_mul_pd(_mm256_set1_pd(twp[9]), _mm256_permute_pd(z5, 0x5)));
        const __m256d z20 = _mm256_add_pd(z12, z13);
        _mm256_storeu_pd(&S[16], z20);
        const __m256d z27 = _mm256_sub_pd(z12, z13);
        const __m256d z28 = _mm256_xor_pd(_mm256_permute_pd(z27, 0x5), _M_RE);
        _mm256_storeu_pd(&S[32], z28);
        const __m256d z41 = _mm256_add_pd(z38, z20);
        _mm256_storeu_pd(&zout[2*((size_t)0*OLs + k)], z41);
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
        _mm256_storeu_pd(&zout[2*((size_t)1*OLs + k)], oa0);
        const __m256d ob0 = b0;
        _mm256_storeu_pd(&zout[2*((size_t)8*OLs + k)], ob0);
        const __m256d a1 = _mm256_add_pd(p1, q1);
        const __m256d b1 = _mm256_sub_pd(p1, q1);
        const __m256d oa1 = a1;
        _mm256_storeu_pd(&zout[2*((size_t)2*OLs + k)], oa1);
        const __m256d ob1 = b1;
        _mm256_storeu_pd(&zout[2*((size_t)7*OLs + k)], ob1);
        const __m256d a2 = _mm256_add_pd(p2, q2);
        const __m256d b2 = _mm256_sub_pd(p2, q2);
        const __m256d oa2 = a2;
        _mm256_storeu_pd(&zout[2*((size_t)3*OLs + k)], oa2);
        const __m256d ob2 = b2;
        _mm256_storeu_pd(&zout[2*((size_t)6*OLs + k)], ob2);
        const __m256d a3 = _mm256_add_pd(p3, q3);
        const __m256d b3 = _mm256_sub_pd(p3, q3);
        const __m256d oa3 = a3;
        _mm256_storeu_pd(&zout[2*((size_t)4*OLs + k)], oa3);
        const __m256d ob3 = b3;
        _mm256_storeu_pd(&zout[2*((size_t)5*OLs + k)], ob3);
        }
    }
    /* odd-count tail: same DAG at VEX-128, one complex per iteration */
    for (; k < count; ++k) {
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m128d z1 = _mm_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m128d z3 = _mm_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m128d z5 = _mm_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m128d z7 = _mm_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m128d z9 = _mm_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m128d z11 = _mm_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m128d z13 = _mm_loadu_pd(&zin[2*((size_t)7*Ls + k)]);
        const __m128d z15 = _mm_loadu_pd(&zin[2*((size_t)8*Ls + k)]);
        const __m128d z2 = _mm_fmaddsub_pd(z1, _mm_set1_pd(twp[0]), _mm_mul_pd(_mm_set1_pd(twp[1]), _mm_permute_pd(z1, 0x1)));
        const __m128d z4 = _mm_fmaddsub_pd(z3, _mm_set1_pd(twp[2]), _mm_mul_pd(_mm_set1_pd(twp[3]), _mm_permute_pd(z3, 0x1)));
        const __m128d z6 = _mm_fmaddsub_pd(z5, _mm_set1_pd(twp[4]), _mm_mul_pd(_mm_set1_pd(twp[5]), _mm_permute_pd(z5, 0x1)));
        const __m128d z8 = _mm_fmaddsub_pd(z7, _mm_set1_pd(twp[6]), _mm_mul_pd(_mm_set1_pd(twp[7]), _mm_permute_pd(z7, 0x1)));
        const __m128d z10 = _mm_fmaddsub_pd(z9, _mm_set1_pd(twp[8]), _mm_mul_pd(_mm_set1_pd(twp[9]), _mm_permute_pd(z9, 0x1)));
        const __m128d z27 = _mm_sub_pd(z8, z10);
        const __m128d z20 = _mm_add_pd(z8, z10);
        const __m128d z12 = _mm_fmaddsub_pd(z11, _mm_set1_pd(twp[10]), _mm_mul_pd(_mm_set1_pd(twp[11]), _mm_permute_pd(z11, 0x1)));
        const __m128d z25 = _mm_sub_pd(z6, z12);
        const __m128d z19 = _mm_add_pd(z6, z12);
        const __m128d z14 = _mm_fmaddsub_pd(z13, _mm_set1_pd(twp[12]), _mm_mul_pd(_mm_set1_pd(twp[13]), _mm_permute_pd(z13, 0x1)));
        const __m128d z23 = _mm_sub_pd(z4, z14);
        const __m128d z18 = _mm_add_pd(z4, z14);
        const __m128d z16 = _mm_fmaddsub_pd(z15, _mm_set1_pd(twp[14]), _mm_mul_pd(_mm_set1_pd(twp[15]), _mm_permute_pd(z15, 0x1)));
        const __m128d z21 = _mm_sub_pd(z2, z16);
        const __m128d z17 = _mm_add_pd(z2, z16);
        const __m128d z22 = _mm_xor_pd(_mm_permute_pd(z21, 0x1), _M_RE_n);
        const __m128d z33 = _mm_fmadd_pd(_mm_set1_pd(0.76604444311897801), z17, z0);
        const __m128d z34 = _mm_mul_pd(_ZW0_c, z22);
        const __m128d z43 = _mm_fmadd_pd(_mm_set1_pd(0.17364817766693041), z17, z0);
        const __m128d z44 = _mm_mul_pd(_ZW1_c, z22);
        const __m128d z53 = _mm_fnmadd_pd(_mm_set1_pd(0.49999999999999978), z17, z0);
        const __m128d z62 = _mm_fnmadd_pd(_mm_set1_pd(0.93969262078590832), z17, z0);
        const __m128d z63 = _mm_mul_pd(_ZW2_c, z22);
        const __m128d z29 = _mm_add_pd(z0, z17);
        const __m128d z54 = _mm_mul_pd(_ZW3_c, z22);
        const __m128d z35 = _mm_fmadd_pd(_mm_set1_pd(0.17364817766693041), z18, z33);
        const __m128d z36 = _mm_fmadd_pd(_ZW4_s, _mm_permute_pd(z23, 0x1), z34);
        const __m128d z45 = _mm_fnmadd_pd(_mm_set1_pd(0.93969262078590832), z18, z43);
        const __m128d z46 = _mm_fmadd_pd(_ZW5_s, _mm_permute_pd(z23, 0x1), z44);
        const __m128d z55 = _mm_fnmadd_pd(_mm_set1_pd(0.50000000000000044), z18, z53);
        const __m128d z64 = _mm_fmadd_pd(_mm_set1_pd(0.76604444311897779), z18, z62);
        const __m128d z65 = _mm_fnmadd_pd(_ZW6_s, _mm_permute_pd(z23, 0x1), z63);
        const __m128d z30 = _mm_add_pd(z29, z18);
        const __m128d z37 = _mm_fnmadd_pd(_mm_set1_pd(0.49999999999999978), z19, z35);
        const __m128d z38 = _mm_fmadd_pd(_ZW7_s, _mm_permute_pd(z25, 0x1), z36);
        const __m128d z47 = _mm_fnmadd_pd(_mm_set1_pd(0.50000000000000044), z19, z45);
        const __m128d z48 = _mm_fnmadd_pd(_ZW8_s, _mm_permute_pd(z25, 0x1), z46);
        const __m128d z56 = _mm_fnmadd_pd(_ZW8_s, _mm_permute_pd(z23, 0x1), z54);
        const __m128d z57 = _mm_add_pd(z55, z19);
        const __m128d z66 = _mm_fnmadd_pd(_mm_set1_pd(0.49999999999999978), z19, z64);
        const __m128d z67 = _mm_fmadd_pd(_ZW7_s, _mm_permute_pd(z25, 0x1), z65);
        const __m128d z31 = _mm_add_pd(z30, z19);
        const __m128d z32 = _mm_add_pd(z31, z20);
        const __m128d z39 = _mm_fnmadd_pd(_mm_set1_pd(0.93969262078590832), z20, z37);
        const __m128d z40 = _mm_fmadd_pd(_ZW5_s, _mm_permute_pd(z27, 0x1), z38);
        const __m128d z41 = _mm_sub_pd(z39, z40);
        const __m128d z42 = _mm_add_pd(z39, z40);
        const __m128d z49 = _mm_fmadd_pd(_mm_set1_pd(0.76604444311897779), z20, z47);
        const __m128d z50 = _mm_fnmadd_pd(_ZW6_s, _mm_permute_pd(z27, 0x1), z48);
        const __m128d z51 = _mm_sub_pd(z49, z50);
        const __m128d z52 = _mm_add_pd(z49, z50);
        const __m128d z58 = _mm_fnmadd_pd(_mm_set1_pd(0.49999999999999978), z20, z57);
        const __m128d z59 = _mm_fmadd_pd(_ZW7_s, _mm_permute_pd(z27, 0x1), z56);
        const __m128d z60 = _mm_sub_pd(z58, z59);
        const __m128d z61 = _mm_add_pd(z58, z59);
        const __m128d z68 = _mm_fmadd_pd(_mm_set1_pd(0.17364817766692997), z20, z66);
        const __m128d z69 = _mm_fnmadd_pd(_ZW9_s, _mm_permute_pd(z27, 0x1), z67);
        const __m128d z70 = _mm_sub_pd(z68, z69);
        const __m128d z71 = _mm_add_pd(z68, z69);
        _mm_storeu_pd(&zout[2*((size_t)0*OLs + k)], z32);
        _mm_storeu_pd(&zout[2*((size_t)1*OLs + k)], z42);
        _mm_storeu_pd(&zout[2*((size_t)2*OLs + k)], z52);
        _mm_storeu_pd(&zout[2*((size_t)3*OLs + k)], z61);
        _mm_storeu_pd(&zout[2*((size_t)4*OLs + k)], z71);
        _mm_storeu_pd(&zout[2*((size_t)5*OLs + k)], z70);
        _mm_storeu_pd(&zout[2*((size_t)6*OLs + k)], z60);
        _mm_storeu_pd(&zout[2*((size_t)7*OLs + k)], z51);
        _mm_storeu_pd(&zout[2*((size_t)8*OLs + k)], z41);
    }
    twp += 16;
    zin += 2 * Gs;
    zout += 2 * Gs;
    }
}
