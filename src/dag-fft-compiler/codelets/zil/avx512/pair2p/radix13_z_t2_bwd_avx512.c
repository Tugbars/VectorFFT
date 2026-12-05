/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix13_z_t2_bwd_avx512 - a 13-point backward DFT with twiddles.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns k: the backward DFT of the 13 legs zin[2*(l*Ls + k)] is taken,
 *   and then output p, for p = 1..12, is multiplied by its twiddle. Output p of column k goes to
 *   zout[2*(p*OLs + k)]. The backward DFT is not normalized.
 *   tw_re is a stream of twiddle records, one set for each group of 4 columns: for each leg 1..12
 *   one record of 16 values, the cosines of the columns, each twice, and then their sines with
 *   alternating sign, [c c ..][-s +s ..]. A set is 192 values, and the kernel reads the set of
 *   its group of columns. A twiddle costs one fused multiply-add and one swap of the real and the
 *   imaginary parts. The caller passes the conjugated table: the conjugation is in the table, not
 *   in the kernel. tw_im is not used.
 *   Any count of at least 1. The main loop takes 4 columns for each iteration; what it leaves:
 *   three columns in one masked 512-bit pass; otherwise two in one 256-bit pass, and then one in
 *   a 128-bit pass.
 *   The odd transform is taken in passes. Pass 1 forms the sums and the differences of the pairs
 *   of legs l and 13 - l, stores output 0, and parks the pairs in the array S[] on the stack. The
 *   later passes each take a block of 6 pairs of outputs p and 13 - p and read the parked values
 *   back. So the kernel holds about 12 values at once, where a body of one pass opens the sums of
 *   all 13 outputs together.
 *
 * Figures, one iteration of the main loop: 4 columns
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             72: 30 add/sub, 12 mul, 24 fused multiply-add, 6 sign flips
 *   shuffles               18
 *   loads / stores         40 / 26, and 12 broadcasts of a scalar
 *   values alive at once   14 at most, in the order written
 *   stack, GCC 16.2 -O3    11 stores, 12 reads (whole function, widest registers, S[] included)
 *
 * Made by
 *   gen_radix.exe 13 --cil-t2 --cil-bwd --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m512d _M_RE = { -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0 };  /* negate re lanes: x*(+i) */
static const __m128d _M_RE_n = { -0.0, 0.0 };  /* tail twin */
static const __m256d _M_RE_y = { -0.0, 0.0, -0.0, 0.0 };  /* ymm tail twin */
static const __m256d _ZW0_c = { 0.46472317204376851, 0.46472317204376851, 0.46472317204376851, 0.46472317204376851 };
static const __m256d _ZW0_s = { -0, 0, -0, 0 };
static const __m256d _ZW1_c = { 0.82298386589365635, 0.82298386589365635, 0.82298386589365635, 0.82298386589365635 };
static const __m256d _ZW1_s = { -0, 0, -0, 0 };
static const __m256d _ZW10_c = { 1, 1, 1, 1 };
static const __m256d _ZW10_s = { -0.99270887409805397, 0.99270887409805397, -0.99270887409805397, 0.99270887409805397 };
static const __m256d _ZW11_c = { 1, 1, 1, 1 };
static const __m256d _ZW11_s = { -0.4647231720437684, 0.4647231720437684, -0.4647231720437684, 0.4647231720437684 };
static const __m256d _ZW12_c = { 1, 1, 1, 1 };
static const __m256d _ZW12_s = { -0.93501624268541472, 0.93501624268541472, -0.93501624268541472, 0.93501624268541472 };
static const __m256d _ZW13_c = { 1, 1, 1, 1 };
static const __m256d _ZW13_s = { -0.66312265824079519, 0.66312265824079519, -0.66312265824079519, 0.66312265824079519 };
static const __m256d _ZW14_c = { 1, 1, 1, 1 };
static const __m256d _ZW14_s = { -0.23931566428755743, 0.23931566428755743, -0.23931566428755743, 0.23931566428755743 };
static const __m256d _ZW15_c = { 1, 1, 1, 1 };
static const __m256d _ZW15_s = { -0.82298386589365702, 0.82298386589365702, -0.82298386589365702, 0.82298386589365702 };
static const __m128d _ZW16_c = { 0.46472317204376851, 0.46472317204376851 };
static const __m128d _ZW16_s = { -0, 0 };
static const __m128d _ZW17_c = { 0.82298386589365635, 0.82298386589365635 };
static const __m128d _ZW17_s = { -0, 0 };
static const __m128d _ZW18_c = { 0.99270887409805397, 0.99270887409805397 };
static const __m128d _ZW18_s = { -0, 0 };
static const __m128d _ZW19_c = { 0.93501624268541483, 0.93501624268541483 };
static const __m128d _ZW19_s = { -0, 0 };
static const __m256d _ZW2_c = { 0.99270887409805397, 0.99270887409805397, 0.99270887409805397, 0.99270887409805397 };
static const __m256d _ZW2_s = { -0, 0, -0, 0 };
static const __m128d _ZW20_c = { 0.66312265824079519, 0.66312265824079519 };
static const __m128d _ZW20_s = { -0, 0 };
static const __m128d _ZW21_c = { 0.23931566428755768, 0.23931566428755768 };
static const __m128d _ZW21_s = { -0, 0 };
static const __m128d _ZW22_c = { 1, 1 };
static const __m128d _ZW22_s = { -0.82298386589365635, 0.82298386589365635 };
static const __m128d _ZW23_c = { 1, 1 };
static const __m128d _ZW23_s = { -0.93501624268541483, 0.93501624268541483 };
static const __m128d _ZW24_c = { 1, 1 };
static const __m128d _ZW24_s = { -0.23931566428755768, 0.23931566428755768 };
static const __m128d _ZW25_c = { 1, 1 };
static const __m128d _ZW25_s = { -0.66312265824079497, 0.66312265824079497 };
static const __m128d _ZW26_c = { 1, 1 };
static const __m128d _ZW26_s = { -0.99270887409805397, 0.99270887409805397 };
static const __m128d _ZW27_c = { 1, 1 };
static const __m128d _ZW27_s = { -0.4647231720437684, 0.4647231720437684 };
static const __m128d _ZW28_c = { 1, 1 };
static const __m128d _ZW28_s = { -0.93501624268541472, 0.93501624268541472 };
static const __m128d _ZW29_c = { 1, 1 };
static const __m128d _ZW29_s = { -0.66312265824079519, 0.66312265824079519 };
static const __m256d _ZW3_c = { 0.93501624268541483, 0.93501624268541483, 0.93501624268541483, 0.93501624268541483 };
static const __m256d _ZW3_s = { -0, 0, -0, 0 };
static const __m128d _ZW30_c = { 1, 1 };
static const __m128d _ZW30_s = { -0.23931566428755743, 0.23931566428755743 };
static const __m128d _ZW31_c = { 1, 1 };
static const __m128d _ZW31_s = { -0.82298386589365702, 0.82298386589365702 };
static const __m512d _ZW32_c = { 0.46472317204376851, 0.46472317204376851, 0.46472317204376851, 0.46472317204376851, 0.46472317204376851, 0.46472317204376851, 0.46472317204376851, 0.46472317204376851 };
static const __m512d _ZW32_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m512d _ZW33_c = { 0.82298386589365635, 0.82298386589365635, 0.82298386589365635, 0.82298386589365635, 0.82298386589365635, 0.82298386589365635, 0.82298386589365635, 0.82298386589365635 };
static const __m512d _ZW33_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m512d _ZW34_c = { 0.99270887409805397, 0.99270887409805397, 0.99270887409805397, 0.99270887409805397, 0.99270887409805397, 0.99270887409805397, 0.99270887409805397, 0.99270887409805397 };
static const __m512d _ZW34_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m512d _ZW35_c = { 0.93501624268541483, 0.93501624268541483, 0.93501624268541483, 0.93501624268541483, 0.93501624268541483, 0.93501624268541483, 0.93501624268541483, 0.93501624268541483 };
static const __m512d _ZW35_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m512d _ZW36_c = { 0.66312265824079519, 0.66312265824079519, 0.66312265824079519, 0.66312265824079519, 0.66312265824079519, 0.66312265824079519, 0.66312265824079519, 0.66312265824079519 };
static const __m512d _ZW36_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m512d _ZW37_c = { 0.23931566428755768, 0.23931566428755768, 0.23931566428755768, 0.23931566428755768, 0.23931566428755768, 0.23931566428755768, 0.23931566428755768, 0.23931566428755768 };
static const __m512d _ZW37_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m512d _ZW38_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW38_s = { -0.82298386589365635, 0.82298386589365635, -0.82298386589365635, 0.82298386589365635, -0.82298386589365635, 0.82298386589365635, -0.82298386589365635, 0.82298386589365635 };
static const __m512d _ZW39_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW39_s = { -0.93501624268541483, 0.93501624268541483, -0.93501624268541483, 0.93501624268541483, -0.93501624268541483, 0.93501624268541483, -0.93501624268541483, 0.93501624268541483 };
static const __m256d _ZW4_c = { 0.66312265824079519, 0.66312265824079519, 0.66312265824079519, 0.66312265824079519 };
static const __m256d _ZW4_s = { -0, 0, -0, 0 };
static const __m512d _ZW40_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW40_s = { -0.23931566428755768, 0.23931566428755768, -0.23931566428755768, 0.23931566428755768, -0.23931566428755768, 0.23931566428755768, -0.23931566428755768, 0.23931566428755768 };
static const __m512d _ZW41_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW41_s = { -0.66312265824079497, 0.66312265824079497, -0.66312265824079497, 0.66312265824079497, -0.66312265824079497, 0.66312265824079497, -0.66312265824079497, 0.66312265824079497 };
static const __m512d _ZW42_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW42_s = { -0.99270887409805397, 0.99270887409805397, -0.99270887409805397, 0.99270887409805397, -0.99270887409805397, 0.99270887409805397, -0.99270887409805397, 0.99270887409805397 };
static const __m512d _ZW43_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW43_s = { -0.4647231720437684, 0.4647231720437684, -0.4647231720437684, 0.4647231720437684, -0.4647231720437684, 0.4647231720437684, -0.4647231720437684, 0.4647231720437684 };
static const __m512d _ZW44_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW44_s = { -0.93501624268541472, 0.93501624268541472, -0.93501624268541472, 0.93501624268541472, -0.93501624268541472, 0.93501624268541472, -0.93501624268541472, 0.93501624268541472 };
static const __m512d _ZW45_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW45_s = { -0.66312265824079519, 0.66312265824079519, -0.66312265824079519, 0.66312265824079519, -0.66312265824079519, 0.66312265824079519, -0.66312265824079519, 0.66312265824079519 };
static const __m512d _ZW46_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW46_s = { -0.23931566428755743, 0.23931566428755743, -0.23931566428755743, 0.23931566428755743, -0.23931566428755743, 0.23931566428755743, -0.23931566428755743, 0.23931566428755743 };
static const __m512d _ZW47_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW47_s = { -0.82298386589365702, 0.82298386589365702, -0.82298386589365702, 0.82298386589365702, -0.82298386589365702, 0.82298386589365702, -0.82298386589365702, 0.82298386589365702 };
static const __m256d _ZW5_c = { 0.23931566428755768, 0.23931566428755768, 0.23931566428755768, 0.23931566428755768 };
static const __m256d _ZW5_s = { -0, 0, -0, 0 };
static const __m256d _ZW6_c = { 1, 1, 1, 1 };
static const __m256d _ZW6_s = { -0.82298386589365635, 0.82298386589365635, -0.82298386589365635, 0.82298386589365635 };
static const __m256d _ZW7_c = { 1, 1, 1, 1 };
static const __m256d _ZW7_s = { -0.93501624268541483, 0.93501624268541483, -0.93501624268541483, 0.93501624268541483 };
static const __m256d _ZW8_c = { 1, 1, 1, 1 };
static const __m256d _ZW8_s = { -0.23931566428755768, 0.23931566428755768, -0.23931566428755768, 0.23931566428755768 };
static const __m256d _ZW9_c = { 1, 1, 1, 1 };
static const __m256d _ZW9_s = { -0.66312265824079497, 0.66312265824079497, -0.66312265824079497, 0.66312265824079497 };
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

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix13_z_t2_bwd_avx512(
    const double * __restrict__ zin,
    const double * __restrict__ zin_unused,
    double       * __restrict__ zout,
    double       * __restrict__ zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im; (void)Gs; (void)OGs;
    double S[104];  /* half-DFT spill: function-scope, L1-hot across iterations */
    size_t k = 0;
    for (; k + 4 <= count; k += 4) {
        const double *twp = tw_re + (k / 4) * (size_t)192;
        { /* ODD PASS 1: legs -> X[0], pairs -> S[0..12] */
        const __m512d z0 = _mm512_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m512d z1 = _mm512_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m512d z2 = _mm512_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m512d z3 = _mm512_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m512d z4 = _mm512_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m512d z5 = _mm512_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m512d z6 = _mm512_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m512d z7 = _mm512_loadu_pd(&zin[2*((size_t)7*Ls + k)]);
        const __m512d z8 = _mm512_loadu_pd(&zin[2*((size_t)8*Ls + k)]);
        const __m512d z9 = _mm512_loadu_pd(&zin[2*((size_t)9*Ls + k)]);
        const __m512d z10 = _mm512_loadu_pd(&zin[2*((size_t)10*Ls + k)]);
        const __m512d z11 = _mm512_loadu_pd(&zin[2*((size_t)11*Ls + k)]);
        const __m512d z12 = _mm512_loadu_pd(&zin[2*((size_t)12*Ls + k)]);
        const __m512d z29 = _mm512_sub_pd(z6, z7);
        const __m512d z30 = _mm512_xor_pd(_mm512_permute_pd(z29, 0x55), _M_RE);
        const __m512d z18 = _mm512_add_pd(z6, z7);
        const __m512d z27 = _mm512_sub_pd(z5, z8);
        const __m512d z28 = _mm512_xor_pd(_mm512_permute_pd(z27, 0x55), _M_RE);
        const __m512d z17 = _mm512_add_pd(z5, z8);
        const __m512d z25 = _mm512_sub_pd(z4, z9);
        const __m512d z26 = _mm512_xor_pd(_mm512_permute_pd(z25, 0x55), _M_RE);
        const __m512d z16 = _mm512_add_pd(z4, z9);
        const __m512d z23 = _mm512_sub_pd(z3, z10);
        const __m512d z24 = _mm512_xor_pd(_mm512_permute_pd(z23, 0x55), _M_RE);
        const __m512d z15 = _mm512_add_pd(z3, z10);
        const __m512d z21 = _mm512_sub_pd(z2, z11);
        const __m512d z22 = _mm512_xor_pd(_mm512_permute_pd(z21, 0x55), _M_RE);
        const __m512d z14 = _mm512_add_pd(z2, z11);
        const __m512d z19 = _mm512_sub_pd(z1, z12);
        const __m512d z20 = _mm512_xor_pd(_mm512_permute_pd(z19, 0x55), _M_RE);
        const __m512d z13 = _mm512_add_pd(z1, z12);
        const __m512d z31 = _mm512_add_pd(z0, z13);
        const __m512d z32 = _mm512_add_pd(z31, z14);
        const __m512d z33 = _mm512_add_pd(z32, z15);
        const __m512d z34 = _mm512_add_pd(z33, z16);
        const __m512d z35 = _mm512_add_pd(z34, z17);
        const __m512d z36 = _mm512_add_pd(z35, z18);
        _mm512_storeu_pd(&zout[2*((size_t)0*OLs + k)], z36);
        _mm512_storeu_pd(&S[0], z0);
        _mm512_storeu_pd(&S[8], z13);
        _mm512_storeu_pd(&S[16], z14);
        _mm512_storeu_pd(&S[24], z15);
        _mm512_storeu_pd(&S[32], z16);
        _mm512_storeu_pd(&S[40], z17);
        _mm512_storeu_pd(&S[48], z18);
        _mm512_storeu_pd(&S[56], z20);
        _mm512_storeu_pd(&S[64], z22);
        _mm512_storeu_pd(&S[72], z24);
        _mm512_storeu_pd(&S[80], z26);
        _mm512_storeu_pd(&S[88], z28);
        _mm512_storeu_pd(&S[96], z30);
        }
        { /* ODD PASS 2: output pairs m = 1..6, term loop over S[] */
        const __m512d x0 = _mm512_loadu_pd(&S[0]);
        __m512d p0 = x0;
        __m512d q0 = _mm512_set1_pd(0.0);
        __m512d p1 = x0;
        __m512d q1 = _mm512_set1_pd(0.0);
        __m512d p2 = x0;
        __m512d q2 = _mm512_set1_pd(0.0);
        __m512d p3 = x0;
        __m512d q3 = _mm512_set1_pd(0.0);
        __m512d p4 = x0;
        __m512d q4 = _mm512_set1_pd(0.0);
        __m512d p5 = x0;
        __m512d q5 = _mm512_set1_pd(0.0);
        for (int i = 0; i < 6; i++) {
            const __m512d sv = _mm512_loadu_pd(&S[8 * (1 + i)]);
            const __m512d rv = _mm512_loadu_pd(&S[8 * (7 + i)]);
            p0 = _mm512_fmadd_pd(_mm512_set1_pd(_ODDC_13[0][i]), sv, p0);
            q0 = _mm512_fmadd_pd(_mm512_set1_pd(_ODDS_13[0][i]), rv, q0);
            p1 = _mm512_fmadd_pd(_mm512_set1_pd(_ODDC_13[1][i]), sv, p1);
            q1 = _mm512_fmadd_pd(_mm512_set1_pd(_ODDS_13[1][i]), rv, q1);
            p2 = _mm512_fmadd_pd(_mm512_set1_pd(_ODDC_13[2][i]), sv, p2);
            q2 = _mm512_fmadd_pd(_mm512_set1_pd(_ODDS_13[2][i]), rv, q2);
            p3 = _mm512_fmadd_pd(_mm512_set1_pd(_ODDC_13[3][i]), sv, p3);
            q3 = _mm512_fmadd_pd(_mm512_set1_pd(_ODDS_13[3][i]), rv, q3);
            p4 = _mm512_fmadd_pd(_mm512_set1_pd(_ODDC_13[4][i]), sv, p4);
            q4 = _mm512_fmadd_pd(_mm512_set1_pd(_ODDS_13[4][i]), rv, q4);
            p5 = _mm512_fmadd_pd(_mm512_set1_pd(_ODDC_13[5][i]), sv, p5);
            q5 = _mm512_fmadd_pd(_mm512_set1_pd(_ODDS_13[5][i]), rv, q5);
        }
        const __m512d a0 = _mm512_add_pd(p0, q0);
        const __m512d b0 = _mm512_sub_pd(p0, q0);
        const __m512d oa0 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[0]), a0, _mm512_mul_pd(_mm512_loadu_pd(&twp[8]), _mm512_permute_pd(a0, 0x55)));
        _mm512_storeu_pd(&zout[2*((size_t)1*OLs + k)], oa0);
        const __m512d ob0 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[176]), b0, _mm512_mul_pd(_mm512_loadu_pd(&twp[184]), _mm512_permute_pd(b0, 0x55)));
        _mm512_storeu_pd(&zout[2*((size_t)12*OLs + k)], ob0);
        const __m512d a1 = _mm512_add_pd(p1, q1);
        const __m512d b1 = _mm512_sub_pd(p1, q1);
        const __m512d oa1 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[16]), a1, _mm512_mul_pd(_mm512_loadu_pd(&twp[24]), _mm512_permute_pd(a1, 0x55)));
        _mm512_storeu_pd(&zout[2*((size_t)2*OLs + k)], oa1);
        const __m512d ob1 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[160]), b1, _mm512_mul_pd(_mm512_loadu_pd(&twp[168]), _mm512_permute_pd(b1, 0x55)));
        _mm512_storeu_pd(&zout[2*((size_t)11*OLs + k)], ob1);
        const __m512d a2 = _mm512_add_pd(p2, q2);
        const __m512d b2 = _mm512_sub_pd(p2, q2);
        const __m512d oa2 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[32]), a2, _mm512_mul_pd(_mm512_loadu_pd(&twp[40]), _mm512_permute_pd(a2, 0x55)));
        _mm512_storeu_pd(&zout[2*((size_t)3*OLs + k)], oa2);
        const __m512d ob2 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[144]), b2, _mm512_mul_pd(_mm512_loadu_pd(&twp[152]), _mm512_permute_pd(b2, 0x55)));
        _mm512_storeu_pd(&zout[2*((size_t)10*OLs + k)], ob2);
        const __m512d a3 = _mm512_add_pd(p3, q3);
        const __m512d b3 = _mm512_sub_pd(p3, q3);
        const __m512d oa3 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[48]), a3, _mm512_mul_pd(_mm512_loadu_pd(&twp[56]), _mm512_permute_pd(a3, 0x55)));
        _mm512_storeu_pd(&zout[2*((size_t)4*OLs + k)], oa3);
        const __m512d ob3 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[128]), b3, _mm512_mul_pd(_mm512_loadu_pd(&twp[136]), _mm512_permute_pd(b3, 0x55)));
        _mm512_storeu_pd(&zout[2*((size_t)9*OLs + k)], ob3);
        const __m512d a4 = _mm512_add_pd(p4, q4);
        const __m512d b4 = _mm512_sub_pd(p4, q4);
        const __m512d oa4 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[64]), a4, _mm512_mul_pd(_mm512_loadu_pd(&twp[72]), _mm512_permute_pd(a4, 0x55)));
        _mm512_storeu_pd(&zout[2*((size_t)5*OLs + k)], oa4);
        const __m512d ob4 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[112]), b4, _mm512_mul_pd(_mm512_loadu_pd(&twp[120]), _mm512_permute_pd(b4, 0x55)));
        _mm512_storeu_pd(&zout[2*((size_t)8*OLs + k)], ob4);
        const __m512d a5 = _mm512_add_pd(p5, q5);
        const __m512d b5 = _mm512_sub_pd(p5, q5);
        const __m512d oa5 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[80]), a5, _mm512_mul_pd(_mm512_loadu_pd(&twp[88]), _mm512_permute_pd(a5, 0x55)));
        _mm512_storeu_pd(&zout[2*((size_t)6*OLs + k)], oa5);
        const __m512d ob5 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[96]), b5, _mm512_mul_pd(_mm512_loadu_pd(&twp[104]), _mm512_permute_pd(b5, 0x55)));
        _mm512_storeu_pd(&zout[2*((size_t)7*OLs + k)], ob5);
        }
    }
    if (count - k == 3) {  /* 3 leftover complex: ONE k-masked zmm pass (policy.h L10) */
        const __mmask8 _tm = (__mmask8)((1u << (2u * (unsigned)(count - k))) - 1u);
        const double *twp = tw_re + (k / 4) * (size_t)192;
        const __m512d z0 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)0*Ls + k)]);
        const __m512d z1 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)1*Ls + k)]);
        const __m512d z2 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)2*Ls + k)]);
        const __m512d z3 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)3*Ls + k)]);
        const __m512d z4 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)4*Ls + k)]);
        const __m512d z5 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)5*Ls + k)]);
        const __m512d z6 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)6*Ls + k)]);
        const __m512d z7 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)7*Ls + k)]);
        const __m512d z8 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)8*Ls + k)]);
        const __m512d z9 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)9*Ls + k)]);
        const __m512d z10 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)10*Ls + k)]);
        const __m512d z11 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)11*Ls + k)]);
        const __m512d z12 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)12*Ls + k)]);
        const __m512d z29 = _mm512_sub_pd(z6, z7);
        const __m512d z18 = _mm512_add_pd(z6, z7);
        const __m512d z27 = _mm512_sub_pd(z5, z8);
        const __m512d z17 = _mm512_add_pd(z5, z8);
        const __m512d z25 = _mm512_sub_pd(z4, z9);
        const __m512d z16 = _mm512_add_pd(z4, z9);
        const __m512d z23 = _mm512_sub_pd(z3, z10);
        const __m512d z15 = _mm512_add_pd(z3, z10);
        const __m512d z21 = _mm512_sub_pd(z2, z11);
        const __m512d z14 = _mm512_add_pd(z2, z11);
        const __m512d z19 = _mm512_sub_pd(z1, z12);
        const __m512d z13 = _mm512_add_pd(z1, z12);
        const __m512d z20 = _mm512_xor_pd(_mm512_permute_pd(z19, 0x55), _M_RE);
        const __m512d z37 = _mm512_fmadd_pd(_mm512_set1_pd(0.88545602565320991), z13, z0);
        const __m512d z38 = _mm512_mul_pd(_ZW32_c, z20);
        const __m512d z51 = _mm512_fmadd_pd(_mm512_set1_pd(0.56806474673115592), z13, z0);
        const __m512d z52 = _mm512_mul_pd(_ZW33_c, z20);
        const __m512d z65 = _mm512_fmadd_pd(_mm512_set1_pd(0.12053668025532301), z13, z0);
        const __m512d z66 = _mm512_mul_pd(_ZW34_c, z20);
        const __m512d z79 = _mm512_fnmadd_pd(_mm512_set1_pd(0.35460488704253545), z13, z0);
        const __m512d z80 = _mm512_mul_pd(_ZW35_c, z20);
        const __m512d z93 = _mm512_fnmadd_pd(_mm512_set1_pd(0.74851074817110119), z13, z0);
        const __m512d z94 = _mm512_mul_pd(_ZW36_c, z20);
        const __m512d z107 = _mm512_fnmadd_pd(_mm512_set1_pd(0.97094181742605201), z13, z0);
        const __m512d z108 = _mm512_mul_pd(_ZW37_c, z20);
        const __m512d z39 = _mm512_fmadd_pd(_mm512_set1_pd(0.56806474673115592), z14, z37);
        const __m512d z40 = _mm512_fmadd_pd(_ZW38_s, _mm512_permute_pd(z21, 0x55), z38);
        const __m512d z53 = _mm512_fnmadd_pd(_mm512_set1_pd(0.35460488704253545), z14, z51);
        const __m512d z54 = _mm512_fmadd_pd(_ZW39_s, _mm512_permute_pd(z21, 0x55), z52);
        const __m512d z67 = _mm512_fnmadd_pd(_mm512_set1_pd(0.97094181742605201), z14, z65);
        const __m512d z68 = _mm512_fmadd_pd(_ZW40_s, _mm512_permute_pd(z21, 0x55), z66);
        const __m512d z81 = _mm512_fnmadd_pd(_mm512_set1_pd(0.7485107481711013), z14, z79);
        const __m512d z82 = _mm512_fnmadd_pd(_ZW41_s, _mm512_permute_pd(z21, 0x55), z80);
        const __m512d z95 = _mm512_fmadd_pd(_mm512_set1_pd(0.1205366802553232), z14, z93);
        const __m512d z96 = _mm512_fnmadd_pd(_ZW42_s, _mm512_permute_pd(z21, 0x55), z94);
        const __m512d z109 = _mm512_fmadd_pd(_mm512_set1_pd(0.88545602565321002), z14, z107);
        const __m512d z110 = _mm512_fnmadd_pd(_ZW43_s, _mm512_permute_pd(z21, 0x55), z108);
        const __m512d z31 = _mm512_add_pd(z0, z13);
        const __m512d z41 = _mm512_fmadd_pd(_mm512_set1_pd(0.12053668025532301), z15, z39);
        const __m512d z42 = _mm512_fmadd_pd(_ZW42_s, _mm512_permute_pd(z23, 0x55), z40);
        const __m512d z55 = _mm512_fnmadd_pd(_mm512_set1_pd(0.97094181742605201), z15, z53);
        const __m512d z56 = _mm512_fmadd_pd(_ZW40_s, _mm512_permute_pd(z23, 0x55), z54);
        const __m512d z69 = _mm512_fnmadd_pd(_mm512_set1_pd(0.3546048870425359), z15, z67);
        const __m512d z70 = _mm512_fnmadd_pd(_ZW44_s, _mm512_permute_pd(z23, 0x55), z68);
        const __m512d z83 = _mm512_fmadd_pd(_mm512_set1_pd(0.88545602565321002), z15, z81);
        const __m512d z84 = _mm512_fnmadd_pd(_ZW43_s, _mm512_permute_pd(z23, 0x55), z82);
        const __m512d z97 = _mm512_fmadd_pd(_mm512_set1_pd(0.56806474673115592), z15, z95);
        const __m512d z98 = _mm512_fmadd_pd(_ZW38_s, _mm512_permute_pd(z23, 0x55), z96);
        const __m512d z111 = _mm512_fnmadd_pd(_mm512_set1_pd(0.74851074817110119), z15, z109);
        const __m512d z112 = _mm512_fmadd_pd(_ZW45_s, _mm512_permute_pd(z23, 0x55), z110);
        const __m512d z32 = _mm512_add_pd(z31, z14);
        const __m512d z43 = _mm512_fnmadd_pd(_mm512_set1_pd(0.35460488704253545), z16, z41);
        const __m512d z44 = _mm512_fmadd_pd(_ZW39_s, _mm512_permute_pd(z25, 0x55), z42);
        const __m512d z57 = _mm512_fnmadd_pd(_mm512_set1_pd(0.7485107481711013), z16, z55);
        const __m512d z58 = _mm512_fnmadd_pd(_ZW41_s, _mm512_permute_pd(z25, 0x55), z56);
        const __m512d z71 = _mm512_fmadd_pd(_mm512_set1_pd(0.88545602565321002), z16, z69);
        const __m512d z72 = _mm512_fnmadd_pd(_ZW43_s, _mm512_permute_pd(z25, 0x55), z70);
        const __m512d z85 = _mm512_fmadd_pd(_mm512_set1_pd(0.12053668025532301), z16, z83);
        const __m512d z86 = _mm512_fmadd_pd(_ZW42_s, _mm512_permute_pd(z25, 0x55), z84);
        const __m512d z99 = _mm512_fnmadd_pd(_mm512_set1_pd(0.97094181742605212), z16, z97);
        const __m512d z100 = _mm512_fnmadd_pd(_ZW46_s, _mm512_permute_pd(z25, 0x55), z98);
        const __m512d z113 = _mm512_fmadd_pd(_mm512_set1_pd(0.56806474673115481), z16, z111);
        const __m512d z114 = _mm512_fnmadd_pd(_ZW47_s, _mm512_permute_pd(z25, 0x55), z112);
        const __m512d z33 = _mm512_add_pd(z32, z15);
        const __m512d z45 = _mm512_fnmadd_pd(_mm512_set1_pd(0.74851074817110119), z17, z43);
        const __m512d z46 = _mm512_fmadd_pd(_ZW45_s, _mm512_permute_pd(z27, 0x55), z44);
        const __m512d z59 = _mm512_fmadd_pd(_mm512_set1_pd(0.1205366802553232), z17, z57);
        const __m512d z60 = _mm512_fnmadd_pd(_ZW42_s, _mm512_permute_pd(z27, 0x55), z58);
        const __m512d z73 = _mm512_fmadd_pd(_mm512_set1_pd(0.56806474673115592), z17, z71);
        const __m512d z74 = _mm512_fmadd_pd(_ZW38_s, _mm512_permute_pd(z27, 0x55), z72);
        const __m512d z87 = _mm512_fnmadd_pd(_mm512_set1_pd(0.97094181742605212), z17, z85);
        const __m512d z88 = _mm512_fnmadd_pd(_ZW46_s, _mm512_permute_pd(z27, 0x55), z86);
        const __m512d z101 = _mm512_fmadd_pd(_mm512_set1_pd(0.88545602565321002), z17, z99);
        const __m512d z102 = _mm512_fnmadd_pd(_ZW43_s, _mm512_permute_pd(z27, 0x55), z100);
        const __m512d z115 = _mm512_fnmadd_pd(_mm512_set1_pd(0.35460488704253545), z17, z113);
        const __m512d z116 = _mm512_fmadd_pd(_ZW39_s, _mm512_permute_pd(z27, 0x55), z114);
        const __m512d z34 = _mm512_add_pd(z33, z16);
        const __m512d z47 = _mm512_fnmadd_pd(_mm512_set1_pd(0.97094181742605201), z18, z45);
        const __m512d z48 = _mm512_fmadd_pd(_ZW40_s, _mm512_permute_pd(z29, 0x55), z46);
        const __m512d z61 = _mm512_fmadd_pd(_mm512_set1_pd(0.88545602565321002), z18, z59);
        const __m512d z62 = _mm512_fnmadd_pd(_ZW43_s, _mm512_permute_pd(z29, 0x55), z60);
        const __m512d z75 = _mm512_fnmadd_pd(_mm512_set1_pd(0.74851074817110119), z18, z73);
        const __m512d z76 = _mm512_fmadd_pd(_ZW45_s, _mm512_permute_pd(z29, 0x55), z74);
        const __m512d z89 = _mm512_fmadd_pd(_mm512_set1_pd(0.56806474673115481), z18, z87);
        const __m512d z90 = _mm512_fnmadd_pd(_ZW47_s, _mm512_permute_pd(z29, 0x55), z88);
        const __m512d z103 = _mm512_fnmadd_pd(_mm512_set1_pd(0.35460488704253545), z18, z101);
        const __m512d z104 = _mm512_fmadd_pd(_ZW39_s, _mm512_permute_pd(z29, 0x55), z102);
        const __m512d z117 = _mm512_fmadd_pd(_mm512_set1_pd(0.1205366802553232), z18, z115);
        const __m512d z118 = _mm512_fnmadd_pd(_ZW42_s, _mm512_permute_pd(z29, 0x55), z116);
        const __m512d z35 = _mm512_add_pd(z34, z17);
        const __m512d z36 = _mm512_add_pd(z35, z18);
        const __m512d z49 = _mm512_sub_pd(z47, z48);
        const __m512d z132 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(_tm, &twp[176]), z49, _mm512_mul_pd(_mm512_maskz_loadu_pd(_tm, &twp[184]), _mm512_permute_pd(z49, 0x55)));
        const __m512d z50 = _mm512_add_pd(z47, z48);
        const __m512d z121 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(_tm, &twp[0]), z50, _mm512_mul_pd(_mm512_maskz_loadu_pd(_tm, &twp[8]), _mm512_permute_pd(z50, 0x55)));
        const __m512d z63 = _mm512_sub_pd(z61, z62);
        const __m512d z131 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(_tm, &twp[160]), z63, _mm512_mul_pd(_mm512_maskz_loadu_pd(_tm, &twp[168]), _mm512_permute_pd(z63, 0x55)));
        const __m512d z64 = _mm512_add_pd(z61, z62);
        const __m512d z122 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(_tm, &twp[16]), z64, _mm512_mul_pd(_mm512_maskz_loadu_pd(_tm, &twp[24]), _mm512_permute_pd(z64, 0x55)));
        const __m512d z77 = _mm512_sub_pd(z75, z76);
        const __m512d z130 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(_tm, &twp[144]), z77, _mm512_mul_pd(_mm512_maskz_loadu_pd(_tm, &twp[152]), _mm512_permute_pd(z77, 0x55)));
        const __m512d z78 = _mm512_add_pd(z75, z76);
        const __m512d z123 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(_tm, &twp[32]), z78, _mm512_mul_pd(_mm512_maskz_loadu_pd(_tm, &twp[40]), _mm512_permute_pd(z78, 0x55)));
        const __m512d z91 = _mm512_sub_pd(z89, z90);
        const __m512d z129 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(_tm, &twp[128]), z91, _mm512_mul_pd(_mm512_maskz_loadu_pd(_tm, &twp[136]), _mm512_permute_pd(z91, 0x55)));
        const __m512d z92 = _mm512_add_pd(z89, z90);
        const __m512d z124 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(_tm, &twp[48]), z92, _mm512_mul_pd(_mm512_maskz_loadu_pd(_tm, &twp[56]), _mm512_permute_pd(z92, 0x55)));
        const __m512d z105 = _mm512_sub_pd(z103, z104);
        const __m512d z128 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(_tm, &twp[112]), z105, _mm512_mul_pd(_mm512_maskz_loadu_pd(_tm, &twp[120]), _mm512_permute_pd(z105, 0x55)));
        const __m512d z106 = _mm512_add_pd(z103, z104);
        const __m512d z125 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(_tm, &twp[64]), z106, _mm512_mul_pd(_mm512_maskz_loadu_pd(_tm, &twp[72]), _mm512_permute_pd(z106, 0x55)));
        const __m512d z119 = _mm512_sub_pd(z117, z118);
        const __m512d z127 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(_tm, &twp[96]), z119, _mm512_mul_pd(_mm512_maskz_loadu_pd(_tm, &twp[104]), _mm512_permute_pd(z119, 0x55)));
        const __m512d z120 = _mm512_add_pd(z117, z118);
        const __m512d z126 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(_tm, &twp[80]), z120, _mm512_mul_pd(_mm512_maskz_loadu_pd(_tm, &twp[88]), _mm512_permute_pd(z120, 0x55)));
        _mm512_mask_storeu_pd(&zout[2*((size_t)0*OLs + k)], _tm, z36);
        _mm512_mask_storeu_pd(&zout[2*((size_t)1*OLs + k)], _tm, z121);
        _mm512_mask_storeu_pd(&zout[2*((size_t)2*OLs + k)], _tm, z122);
        _mm512_mask_storeu_pd(&zout[2*((size_t)3*OLs + k)], _tm, z123);
        _mm512_mask_storeu_pd(&zout[2*((size_t)4*OLs + k)], _tm, z124);
        _mm512_mask_storeu_pd(&zout[2*((size_t)5*OLs + k)], _tm, z125);
        _mm512_mask_storeu_pd(&zout[2*((size_t)6*OLs + k)], _tm, z126);
        _mm512_mask_storeu_pd(&zout[2*((size_t)7*OLs + k)], _tm, z127);
        _mm512_mask_storeu_pd(&zout[2*((size_t)8*OLs + k)], _tm, z128);
        _mm512_mask_storeu_pd(&zout[2*((size_t)9*OLs + k)], _tm, z129);
        _mm512_mask_storeu_pd(&zout[2*((size_t)10*OLs + k)], _tm, z130);
        _mm512_mask_storeu_pd(&zout[2*((size_t)11*OLs + k)], _tm, z131);
        _mm512_mask_storeu_pd(&zout[2*((size_t)12*OLs + k)], _tm, z132);
        k = count;
    }
    if (k + 2 <= count) {  /* ladder: ymm pass, 2 complex */
        const double *twp = tw_re + (k / 4) * (size_t)192 + 2 * (k % 4);
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m256d z2 = _mm256_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m256d z3 = _mm256_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m256d z4 = _mm256_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m256d z5 = _mm256_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m256d z6 = _mm256_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m256d z7 = _mm256_loadu_pd(&zin[2*((size_t)7*Ls + k)]);
        const __m256d z8 = _mm256_loadu_pd(&zin[2*((size_t)8*Ls + k)]);
        const __m256d z9 = _mm256_loadu_pd(&zin[2*((size_t)9*Ls + k)]);
        const __m256d z10 = _mm256_loadu_pd(&zin[2*((size_t)10*Ls + k)]);
        const __m256d z11 = _mm256_loadu_pd(&zin[2*((size_t)11*Ls + k)]);
        const __m256d z12 = _mm256_loadu_pd(&zin[2*((size_t)12*Ls + k)]);
        const __m256d z29 = _mm256_sub_pd(z6, z7);
        const __m256d z18 = _mm256_add_pd(z6, z7);
        const __m256d z27 = _mm256_sub_pd(z5, z8);
        const __m256d z17 = _mm256_add_pd(z5, z8);
        const __m256d z25 = _mm256_sub_pd(z4, z9);
        const __m256d z16 = _mm256_add_pd(z4, z9);
        const __m256d z23 = _mm256_sub_pd(z3, z10);
        const __m256d z15 = _mm256_add_pd(z3, z10);
        const __m256d z21 = _mm256_sub_pd(z2, z11);
        const __m256d z14 = _mm256_add_pd(z2, z11);
        const __m256d z19 = _mm256_sub_pd(z1, z12);
        const __m256d z13 = _mm256_add_pd(z1, z12);
        const __m256d z20 = _mm256_xor_pd(_mm256_permute_pd(z19, 0x5), _M_RE_y);
        const __m256d z37 = _mm256_fmadd_pd(_mm256_set1_pd(0.88545602565320991), z13, z0);
        const __m256d z38 = _mm256_mul_pd(_ZW0_c, z20);
        const __m256d z51 = _mm256_fmadd_pd(_mm256_set1_pd(0.56806474673115592), z13, z0);
        const __m256d z52 = _mm256_mul_pd(_ZW1_c, z20);
        const __m256d z65 = _mm256_fmadd_pd(_mm256_set1_pd(0.12053668025532301), z13, z0);
        const __m256d z66 = _mm256_mul_pd(_ZW2_c, z20);
        const __m256d z79 = _mm256_fnmadd_pd(_mm256_set1_pd(0.35460488704253545), z13, z0);
        const __m256d z80 = _mm256_mul_pd(_ZW3_c, z20);
        const __m256d z93 = _mm256_fnmadd_pd(_mm256_set1_pd(0.74851074817110119), z13, z0);
        const __m256d z94 = _mm256_mul_pd(_ZW4_c, z20);
        const __m256d z107 = _mm256_fnmadd_pd(_mm256_set1_pd(0.97094181742605201), z13, z0);
        const __m256d z108 = _mm256_mul_pd(_ZW5_c, z20);
        const __m256d z39 = _mm256_fmadd_pd(_mm256_set1_pd(0.56806474673115592), z14, z37);
        const __m256d z40 = _mm256_fmadd_pd(_ZW6_s, _mm256_permute_pd(z21, 0x5), z38);
        const __m256d z53 = _mm256_fnmadd_pd(_mm256_set1_pd(0.35460488704253545), z14, z51);
        const __m256d z54 = _mm256_fmadd_pd(_ZW7_s, _mm256_permute_pd(z21, 0x5), z52);
        const __m256d z67 = _mm256_fnmadd_pd(_mm256_set1_pd(0.97094181742605201), z14, z65);
        const __m256d z68 = _mm256_fmadd_pd(_ZW8_s, _mm256_permute_pd(z21, 0x5), z66);
        const __m256d z81 = _mm256_fnmadd_pd(_mm256_set1_pd(0.7485107481711013), z14, z79);
        const __m256d z82 = _mm256_fnmadd_pd(_ZW9_s, _mm256_permute_pd(z21, 0x5), z80);
        const __m256d z95 = _mm256_fmadd_pd(_mm256_set1_pd(0.1205366802553232), z14, z93);
        const __m256d z96 = _mm256_fnmadd_pd(_ZW10_s, _mm256_permute_pd(z21, 0x5), z94);
        const __m256d z109 = _mm256_fmadd_pd(_mm256_set1_pd(0.88545602565321002), z14, z107);
        const __m256d z110 = _mm256_fnmadd_pd(_ZW11_s, _mm256_permute_pd(z21, 0x5), z108);
        const __m256d z31 = _mm256_add_pd(z0, z13);
        const __m256d z41 = _mm256_fmadd_pd(_mm256_set1_pd(0.12053668025532301), z15, z39);
        const __m256d z42 = _mm256_fmadd_pd(_ZW10_s, _mm256_permute_pd(z23, 0x5), z40);
        const __m256d z55 = _mm256_fnmadd_pd(_mm256_set1_pd(0.97094181742605201), z15, z53);
        const __m256d z56 = _mm256_fmadd_pd(_ZW8_s, _mm256_permute_pd(z23, 0x5), z54);
        const __m256d z69 = _mm256_fnmadd_pd(_mm256_set1_pd(0.3546048870425359), z15, z67);
        const __m256d z70 = _mm256_fnmadd_pd(_ZW12_s, _mm256_permute_pd(z23, 0x5), z68);
        const __m256d z83 = _mm256_fmadd_pd(_mm256_set1_pd(0.88545602565321002), z15, z81);
        const __m256d z84 = _mm256_fnmadd_pd(_ZW11_s, _mm256_permute_pd(z23, 0x5), z82);
        const __m256d z97 = _mm256_fmadd_pd(_mm256_set1_pd(0.56806474673115592), z15, z95);
        const __m256d z98 = _mm256_fmadd_pd(_ZW6_s, _mm256_permute_pd(z23, 0x5), z96);
        const __m256d z111 = _mm256_fnmadd_pd(_mm256_set1_pd(0.74851074817110119), z15, z109);
        const __m256d z112 = _mm256_fmadd_pd(_ZW13_s, _mm256_permute_pd(z23, 0x5), z110);
        const __m256d z32 = _mm256_add_pd(z31, z14);
        const __m256d z43 = _mm256_fnmadd_pd(_mm256_set1_pd(0.35460488704253545), z16, z41);
        const __m256d z44 = _mm256_fmadd_pd(_ZW7_s, _mm256_permute_pd(z25, 0x5), z42);
        const __m256d z57 = _mm256_fnmadd_pd(_mm256_set1_pd(0.7485107481711013), z16, z55);
        const __m256d z58 = _mm256_fnmadd_pd(_ZW9_s, _mm256_permute_pd(z25, 0x5), z56);
        const __m256d z71 = _mm256_fmadd_pd(_mm256_set1_pd(0.88545602565321002), z16, z69);
        const __m256d z72 = _mm256_fnmadd_pd(_ZW11_s, _mm256_permute_pd(z25, 0x5), z70);
        const __m256d z85 = _mm256_fmadd_pd(_mm256_set1_pd(0.12053668025532301), z16, z83);
        const __m256d z86 = _mm256_fmadd_pd(_ZW10_s, _mm256_permute_pd(z25, 0x5), z84);
        const __m256d z99 = _mm256_fnmadd_pd(_mm256_set1_pd(0.97094181742605212), z16, z97);
        const __m256d z100 = _mm256_fnmadd_pd(_ZW14_s, _mm256_permute_pd(z25, 0x5), z98);
        const __m256d z113 = _mm256_fmadd_pd(_mm256_set1_pd(0.56806474673115481), z16, z111);
        const __m256d z114 = _mm256_fnmadd_pd(_ZW15_s, _mm256_permute_pd(z25, 0x5), z112);
        const __m256d z33 = _mm256_add_pd(z32, z15);
        const __m256d z45 = _mm256_fnmadd_pd(_mm256_set1_pd(0.74851074817110119), z17, z43);
        const __m256d z46 = _mm256_fmadd_pd(_ZW13_s, _mm256_permute_pd(z27, 0x5), z44);
        const __m256d z59 = _mm256_fmadd_pd(_mm256_set1_pd(0.1205366802553232), z17, z57);
        const __m256d z60 = _mm256_fnmadd_pd(_ZW10_s, _mm256_permute_pd(z27, 0x5), z58);
        const __m256d z73 = _mm256_fmadd_pd(_mm256_set1_pd(0.56806474673115592), z17, z71);
        const __m256d z74 = _mm256_fmadd_pd(_ZW6_s, _mm256_permute_pd(z27, 0x5), z72);
        const __m256d z87 = _mm256_fnmadd_pd(_mm256_set1_pd(0.97094181742605212), z17, z85);
        const __m256d z88 = _mm256_fnmadd_pd(_ZW14_s, _mm256_permute_pd(z27, 0x5), z86);
        const __m256d z101 = _mm256_fmadd_pd(_mm256_set1_pd(0.88545602565321002), z17, z99);
        const __m256d z102 = _mm256_fnmadd_pd(_ZW11_s, _mm256_permute_pd(z27, 0x5), z100);
        const __m256d z115 = _mm256_fnmadd_pd(_mm256_set1_pd(0.35460488704253545), z17, z113);
        const __m256d z116 = _mm256_fmadd_pd(_ZW7_s, _mm256_permute_pd(z27, 0x5), z114);
        const __m256d z34 = _mm256_add_pd(z33, z16);
        const __m256d z47 = _mm256_fnmadd_pd(_mm256_set1_pd(0.97094181742605201), z18, z45);
        const __m256d z48 = _mm256_fmadd_pd(_ZW8_s, _mm256_permute_pd(z29, 0x5), z46);
        const __m256d z61 = _mm256_fmadd_pd(_mm256_set1_pd(0.88545602565321002), z18, z59);
        const __m256d z62 = _mm256_fnmadd_pd(_ZW11_s, _mm256_permute_pd(z29, 0x5), z60);
        const __m256d z75 = _mm256_fnmadd_pd(_mm256_set1_pd(0.74851074817110119), z18, z73);
        const __m256d z76 = _mm256_fmadd_pd(_ZW13_s, _mm256_permute_pd(z29, 0x5), z74);
        const __m256d z89 = _mm256_fmadd_pd(_mm256_set1_pd(0.56806474673115481), z18, z87);
        const __m256d z90 = _mm256_fnmadd_pd(_ZW15_s, _mm256_permute_pd(z29, 0x5), z88);
        const __m256d z103 = _mm256_fnmadd_pd(_mm256_set1_pd(0.35460488704253545), z18, z101);
        const __m256d z104 = _mm256_fmadd_pd(_ZW7_s, _mm256_permute_pd(z29, 0x5), z102);
        const __m256d z117 = _mm256_fmadd_pd(_mm256_set1_pd(0.1205366802553232), z18, z115);
        const __m256d z118 = _mm256_fnmadd_pd(_ZW10_s, _mm256_permute_pd(z29, 0x5), z116);
        const __m256d z35 = _mm256_add_pd(z34, z17);
        const __m256d z36 = _mm256_add_pd(z35, z18);
        const __m256d z49 = _mm256_sub_pd(z47, z48);
        const __m256d z132 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[176]), z49, _mm256_mul_pd(_mm256_loadu_pd(&twp[184]), _mm256_permute_pd(z49, 0x5)));
        const __m256d z50 = _mm256_add_pd(z47, z48);
        const __m256d z121 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[0]), z50, _mm256_mul_pd(_mm256_loadu_pd(&twp[8]), _mm256_permute_pd(z50, 0x5)));
        const __m256d z63 = _mm256_sub_pd(z61, z62);
        const __m256d z131 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[160]), z63, _mm256_mul_pd(_mm256_loadu_pd(&twp[168]), _mm256_permute_pd(z63, 0x5)));
        const __m256d z64 = _mm256_add_pd(z61, z62);
        const __m256d z122 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[16]), z64, _mm256_mul_pd(_mm256_loadu_pd(&twp[24]), _mm256_permute_pd(z64, 0x5)));
        const __m256d z77 = _mm256_sub_pd(z75, z76);
        const __m256d z130 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[144]), z77, _mm256_mul_pd(_mm256_loadu_pd(&twp[152]), _mm256_permute_pd(z77, 0x5)));
        const __m256d z78 = _mm256_add_pd(z75, z76);
        const __m256d z123 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[32]), z78, _mm256_mul_pd(_mm256_loadu_pd(&twp[40]), _mm256_permute_pd(z78, 0x5)));
        const __m256d z91 = _mm256_sub_pd(z89, z90);
        const __m256d z129 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[128]), z91, _mm256_mul_pd(_mm256_loadu_pd(&twp[136]), _mm256_permute_pd(z91, 0x5)));
        const __m256d z92 = _mm256_add_pd(z89, z90);
        const __m256d z124 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[48]), z92, _mm256_mul_pd(_mm256_loadu_pd(&twp[56]), _mm256_permute_pd(z92, 0x5)));
        const __m256d z105 = _mm256_sub_pd(z103, z104);
        const __m256d z128 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[112]), z105, _mm256_mul_pd(_mm256_loadu_pd(&twp[120]), _mm256_permute_pd(z105, 0x5)));
        const __m256d z106 = _mm256_add_pd(z103, z104);
        const __m256d z125 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[64]), z106, _mm256_mul_pd(_mm256_loadu_pd(&twp[72]), _mm256_permute_pd(z106, 0x5)));
        const __m256d z119 = _mm256_sub_pd(z117, z118);
        const __m256d z127 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[96]), z119, _mm256_mul_pd(_mm256_loadu_pd(&twp[104]), _mm256_permute_pd(z119, 0x5)));
        const __m256d z120 = _mm256_add_pd(z117, z118);
        const __m256d z126 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[80]), z120, _mm256_mul_pd(_mm256_loadu_pd(&twp[88]), _mm256_permute_pd(z120, 0x5)));
        _mm256_storeu_pd(&zout[2*((size_t)0*OLs + k)], z36);
        _mm256_storeu_pd(&zout[2*((size_t)1*OLs + k)], z121);
        _mm256_storeu_pd(&zout[2*((size_t)2*OLs + k)], z122);
        _mm256_storeu_pd(&zout[2*((size_t)3*OLs + k)], z123);
        _mm256_storeu_pd(&zout[2*((size_t)4*OLs + k)], z124);
        _mm256_storeu_pd(&zout[2*((size_t)5*OLs + k)], z125);
        _mm256_storeu_pd(&zout[2*((size_t)6*OLs + k)], z126);
        _mm256_storeu_pd(&zout[2*((size_t)7*OLs + k)], z127);
        _mm256_storeu_pd(&zout[2*((size_t)8*OLs + k)], z128);
        _mm256_storeu_pd(&zout[2*((size_t)9*OLs + k)], z129);
        _mm256_storeu_pd(&zout[2*((size_t)10*OLs + k)], z130);
        _mm256_storeu_pd(&zout[2*((size_t)11*OLs + k)], z131);
        _mm256_storeu_pd(&zout[2*((size_t)12*OLs + k)], z132);
        k += 2;
    }
    if (k < count) {  /* ladder: xmm pass, 1 complex */
        const double *twp = tw_re + (k / 4) * (size_t)192 + 2 * (k % 4);
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m128d z1 = _mm_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m128d z2 = _mm_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m128d z3 = _mm_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m128d z4 = _mm_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m128d z5 = _mm_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m128d z6 = _mm_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m128d z7 = _mm_loadu_pd(&zin[2*((size_t)7*Ls + k)]);
        const __m128d z8 = _mm_loadu_pd(&zin[2*((size_t)8*Ls + k)]);
        const __m128d z9 = _mm_loadu_pd(&zin[2*((size_t)9*Ls + k)]);
        const __m128d z10 = _mm_loadu_pd(&zin[2*((size_t)10*Ls + k)]);
        const __m128d z11 = _mm_loadu_pd(&zin[2*((size_t)11*Ls + k)]);
        const __m128d z12 = _mm_loadu_pd(&zin[2*((size_t)12*Ls + k)]);
        const __m128d z29 = _mm_sub_pd(z6, z7);
        const __m128d z18 = _mm_add_pd(z6, z7);
        const __m128d z27 = _mm_sub_pd(z5, z8);
        const __m128d z17 = _mm_add_pd(z5, z8);
        const __m128d z25 = _mm_sub_pd(z4, z9);
        const __m128d z16 = _mm_add_pd(z4, z9);
        const __m128d z23 = _mm_sub_pd(z3, z10);
        const __m128d z15 = _mm_add_pd(z3, z10);
        const __m128d z21 = _mm_sub_pd(z2, z11);
        const __m128d z14 = _mm_add_pd(z2, z11);
        const __m128d z19 = _mm_sub_pd(z1, z12);
        const __m128d z13 = _mm_add_pd(z1, z12);
        const __m128d z20 = _mm_xor_pd(_mm_permute_pd(z19, 0x1), _M_RE_n);
        const __m128d z37 = _mm_fmadd_pd(_mm_set1_pd(0.88545602565320991), z13, z0);
        const __m128d z38 = _mm_mul_pd(_ZW16_c, z20);
        const __m128d z51 = _mm_fmadd_pd(_mm_set1_pd(0.56806474673115592), z13, z0);
        const __m128d z52 = _mm_mul_pd(_ZW17_c, z20);
        const __m128d z65 = _mm_fmadd_pd(_mm_set1_pd(0.12053668025532301), z13, z0);
        const __m128d z66 = _mm_mul_pd(_ZW18_c, z20);
        const __m128d z79 = _mm_fnmadd_pd(_mm_set1_pd(0.35460488704253545), z13, z0);
        const __m128d z80 = _mm_mul_pd(_ZW19_c, z20);
        const __m128d z93 = _mm_fnmadd_pd(_mm_set1_pd(0.74851074817110119), z13, z0);
        const __m128d z94 = _mm_mul_pd(_ZW20_c, z20);
        const __m128d z107 = _mm_fnmadd_pd(_mm_set1_pd(0.97094181742605201), z13, z0);
        const __m128d z108 = _mm_mul_pd(_ZW21_c, z20);
        const __m128d z39 = _mm_fmadd_pd(_mm_set1_pd(0.56806474673115592), z14, z37);
        const __m128d z40 = _mm_fmadd_pd(_ZW22_s, _mm_permute_pd(z21, 0x1), z38);
        const __m128d z53 = _mm_fnmadd_pd(_mm_set1_pd(0.35460488704253545), z14, z51);
        const __m128d z54 = _mm_fmadd_pd(_ZW23_s, _mm_permute_pd(z21, 0x1), z52);
        const __m128d z67 = _mm_fnmadd_pd(_mm_set1_pd(0.97094181742605201), z14, z65);
        const __m128d z68 = _mm_fmadd_pd(_ZW24_s, _mm_permute_pd(z21, 0x1), z66);
        const __m128d z81 = _mm_fnmadd_pd(_mm_set1_pd(0.7485107481711013), z14, z79);
        const __m128d z82 = _mm_fnmadd_pd(_ZW25_s, _mm_permute_pd(z21, 0x1), z80);
        const __m128d z95 = _mm_fmadd_pd(_mm_set1_pd(0.1205366802553232), z14, z93);
        const __m128d z96 = _mm_fnmadd_pd(_ZW26_s, _mm_permute_pd(z21, 0x1), z94);
        const __m128d z109 = _mm_fmadd_pd(_mm_set1_pd(0.88545602565321002), z14, z107);
        const __m128d z110 = _mm_fnmadd_pd(_ZW27_s, _mm_permute_pd(z21, 0x1), z108);
        const __m128d z31 = _mm_add_pd(z0, z13);
        const __m128d z41 = _mm_fmadd_pd(_mm_set1_pd(0.12053668025532301), z15, z39);
        const __m128d z42 = _mm_fmadd_pd(_ZW26_s, _mm_permute_pd(z23, 0x1), z40);
        const __m128d z55 = _mm_fnmadd_pd(_mm_set1_pd(0.97094181742605201), z15, z53);
        const __m128d z56 = _mm_fmadd_pd(_ZW24_s, _mm_permute_pd(z23, 0x1), z54);
        const __m128d z69 = _mm_fnmadd_pd(_mm_set1_pd(0.3546048870425359), z15, z67);
        const __m128d z70 = _mm_fnmadd_pd(_ZW28_s, _mm_permute_pd(z23, 0x1), z68);
        const __m128d z83 = _mm_fmadd_pd(_mm_set1_pd(0.88545602565321002), z15, z81);
        const __m128d z84 = _mm_fnmadd_pd(_ZW27_s, _mm_permute_pd(z23, 0x1), z82);
        const __m128d z97 = _mm_fmadd_pd(_mm_set1_pd(0.56806474673115592), z15, z95);
        const __m128d z98 = _mm_fmadd_pd(_ZW22_s, _mm_permute_pd(z23, 0x1), z96);
        const __m128d z111 = _mm_fnmadd_pd(_mm_set1_pd(0.74851074817110119), z15, z109);
        const __m128d z112 = _mm_fmadd_pd(_ZW29_s, _mm_permute_pd(z23, 0x1), z110);
        const __m128d z32 = _mm_add_pd(z31, z14);
        const __m128d z43 = _mm_fnmadd_pd(_mm_set1_pd(0.35460488704253545), z16, z41);
        const __m128d z44 = _mm_fmadd_pd(_ZW23_s, _mm_permute_pd(z25, 0x1), z42);
        const __m128d z57 = _mm_fnmadd_pd(_mm_set1_pd(0.7485107481711013), z16, z55);
        const __m128d z58 = _mm_fnmadd_pd(_ZW25_s, _mm_permute_pd(z25, 0x1), z56);
        const __m128d z71 = _mm_fmadd_pd(_mm_set1_pd(0.88545602565321002), z16, z69);
        const __m128d z72 = _mm_fnmadd_pd(_ZW27_s, _mm_permute_pd(z25, 0x1), z70);
        const __m128d z85 = _mm_fmadd_pd(_mm_set1_pd(0.12053668025532301), z16, z83);
        const __m128d z86 = _mm_fmadd_pd(_ZW26_s, _mm_permute_pd(z25, 0x1), z84);
        const __m128d z99 = _mm_fnmadd_pd(_mm_set1_pd(0.97094181742605212), z16, z97);
        const __m128d z100 = _mm_fnmadd_pd(_ZW30_s, _mm_permute_pd(z25, 0x1), z98);
        const __m128d z113 = _mm_fmadd_pd(_mm_set1_pd(0.56806474673115481), z16, z111);
        const __m128d z114 = _mm_fnmadd_pd(_ZW31_s, _mm_permute_pd(z25, 0x1), z112);
        const __m128d z33 = _mm_add_pd(z32, z15);
        const __m128d z45 = _mm_fnmadd_pd(_mm_set1_pd(0.74851074817110119), z17, z43);
        const __m128d z46 = _mm_fmadd_pd(_ZW29_s, _mm_permute_pd(z27, 0x1), z44);
        const __m128d z59 = _mm_fmadd_pd(_mm_set1_pd(0.1205366802553232), z17, z57);
        const __m128d z60 = _mm_fnmadd_pd(_ZW26_s, _mm_permute_pd(z27, 0x1), z58);
        const __m128d z73 = _mm_fmadd_pd(_mm_set1_pd(0.56806474673115592), z17, z71);
        const __m128d z74 = _mm_fmadd_pd(_ZW22_s, _mm_permute_pd(z27, 0x1), z72);
        const __m128d z87 = _mm_fnmadd_pd(_mm_set1_pd(0.97094181742605212), z17, z85);
        const __m128d z88 = _mm_fnmadd_pd(_ZW30_s, _mm_permute_pd(z27, 0x1), z86);
        const __m128d z101 = _mm_fmadd_pd(_mm_set1_pd(0.88545602565321002), z17, z99);
        const __m128d z102 = _mm_fnmadd_pd(_ZW27_s, _mm_permute_pd(z27, 0x1), z100);
        const __m128d z115 = _mm_fnmadd_pd(_mm_set1_pd(0.35460488704253545), z17, z113);
        const __m128d z116 = _mm_fmadd_pd(_ZW23_s, _mm_permute_pd(z27, 0x1), z114);
        const __m128d z34 = _mm_add_pd(z33, z16);
        const __m128d z47 = _mm_fnmadd_pd(_mm_set1_pd(0.97094181742605201), z18, z45);
        const __m128d z48 = _mm_fmadd_pd(_ZW24_s, _mm_permute_pd(z29, 0x1), z46);
        const __m128d z61 = _mm_fmadd_pd(_mm_set1_pd(0.88545602565321002), z18, z59);
        const __m128d z62 = _mm_fnmadd_pd(_ZW27_s, _mm_permute_pd(z29, 0x1), z60);
        const __m128d z75 = _mm_fnmadd_pd(_mm_set1_pd(0.74851074817110119), z18, z73);
        const __m128d z76 = _mm_fmadd_pd(_ZW29_s, _mm_permute_pd(z29, 0x1), z74);
        const __m128d z89 = _mm_fmadd_pd(_mm_set1_pd(0.56806474673115481), z18, z87);
        const __m128d z90 = _mm_fnmadd_pd(_ZW31_s, _mm_permute_pd(z29, 0x1), z88);
        const __m128d z103 = _mm_fnmadd_pd(_mm_set1_pd(0.35460488704253545), z18, z101);
        const __m128d z104 = _mm_fmadd_pd(_ZW23_s, _mm_permute_pd(z29, 0x1), z102);
        const __m128d z117 = _mm_fmadd_pd(_mm_set1_pd(0.1205366802553232), z18, z115);
        const __m128d z118 = _mm_fnmadd_pd(_ZW26_s, _mm_permute_pd(z29, 0x1), z116);
        const __m128d z35 = _mm_add_pd(z34, z17);
        const __m128d z36 = _mm_add_pd(z35, z18);
        const __m128d z49 = _mm_sub_pd(z47, z48);
        const __m128d z132 = _mm_fmadd_pd(_mm_loadu_pd(&twp[176]), z49, _mm_mul_pd(_mm_loadu_pd(&twp[184]), _mm_permute_pd(z49, 0x1)));
        const __m128d z50 = _mm_add_pd(z47, z48);
        const __m128d z121 = _mm_fmadd_pd(_mm_loadu_pd(&twp[0]), z50, _mm_mul_pd(_mm_loadu_pd(&twp[8]), _mm_permute_pd(z50, 0x1)));
        const __m128d z63 = _mm_sub_pd(z61, z62);
        const __m128d z131 = _mm_fmadd_pd(_mm_loadu_pd(&twp[160]), z63, _mm_mul_pd(_mm_loadu_pd(&twp[168]), _mm_permute_pd(z63, 0x1)));
        const __m128d z64 = _mm_add_pd(z61, z62);
        const __m128d z122 = _mm_fmadd_pd(_mm_loadu_pd(&twp[16]), z64, _mm_mul_pd(_mm_loadu_pd(&twp[24]), _mm_permute_pd(z64, 0x1)));
        const __m128d z77 = _mm_sub_pd(z75, z76);
        const __m128d z130 = _mm_fmadd_pd(_mm_loadu_pd(&twp[144]), z77, _mm_mul_pd(_mm_loadu_pd(&twp[152]), _mm_permute_pd(z77, 0x1)));
        const __m128d z78 = _mm_add_pd(z75, z76);
        const __m128d z123 = _mm_fmadd_pd(_mm_loadu_pd(&twp[32]), z78, _mm_mul_pd(_mm_loadu_pd(&twp[40]), _mm_permute_pd(z78, 0x1)));
        const __m128d z91 = _mm_sub_pd(z89, z90);
        const __m128d z129 = _mm_fmadd_pd(_mm_loadu_pd(&twp[128]), z91, _mm_mul_pd(_mm_loadu_pd(&twp[136]), _mm_permute_pd(z91, 0x1)));
        const __m128d z92 = _mm_add_pd(z89, z90);
        const __m128d z124 = _mm_fmadd_pd(_mm_loadu_pd(&twp[48]), z92, _mm_mul_pd(_mm_loadu_pd(&twp[56]), _mm_permute_pd(z92, 0x1)));
        const __m128d z105 = _mm_sub_pd(z103, z104);
        const __m128d z128 = _mm_fmadd_pd(_mm_loadu_pd(&twp[112]), z105, _mm_mul_pd(_mm_loadu_pd(&twp[120]), _mm_permute_pd(z105, 0x1)));
        const __m128d z106 = _mm_add_pd(z103, z104);
        const __m128d z125 = _mm_fmadd_pd(_mm_loadu_pd(&twp[64]), z106, _mm_mul_pd(_mm_loadu_pd(&twp[72]), _mm_permute_pd(z106, 0x1)));
        const __m128d z119 = _mm_sub_pd(z117, z118);
        const __m128d z127 = _mm_fmadd_pd(_mm_loadu_pd(&twp[96]), z119, _mm_mul_pd(_mm_loadu_pd(&twp[104]), _mm_permute_pd(z119, 0x1)));
        const __m128d z120 = _mm_add_pd(z117, z118);
        const __m128d z126 = _mm_fmadd_pd(_mm_loadu_pd(&twp[80]), z120, _mm_mul_pd(_mm_loadu_pd(&twp[88]), _mm_permute_pd(z120, 0x1)));
        _mm_storeu_pd(&zout[2*((size_t)0*OLs + k)], z36);
        _mm_storeu_pd(&zout[2*((size_t)1*OLs + k)], z121);
        _mm_storeu_pd(&zout[2*((size_t)2*OLs + k)], z122);
        _mm_storeu_pd(&zout[2*((size_t)3*OLs + k)], z123);
        _mm_storeu_pd(&zout[2*((size_t)4*OLs + k)], z124);
        _mm_storeu_pd(&zout[2*((size_t)5*OLs + k)], z125);
        _mm_storeu_pd(&zout[2*((size_t)6*OLs + k)], z126);
        _mm_storeu_pd(&zout[2*((size_t)7*OLs + k)], z127);
        _mm_storeu_pd(&zout[2*((size_t)8*OLs + k)], z128);
        _mm_storeu_pd(&zout[2*((size_t)9*OLs + k)], z129);
        _mm_storeu_pd(&zout[2*((size_t)10*OLs + k)], z130);
        _mm_storeu_pd(&zout[2*((size_t)11*OLs + k)], z131);
        _mm_storeu_pd(&zout[2*((size_t)12*OLs + k)], z132);
    }
}
