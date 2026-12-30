/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix13_z_t2c_bwd_avx512_f32 - one backward stage of radix 13, in place, with one twiddle for
 * each leg and group.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   One call is one stage, in place, over OGs groups that stand Gs apart. For group d the 13 legs
 *   start at zin + 2*(l*Ls + d*Gs), l = 0..12, and `count` is the number of adjacent columns of a
 *   group. Leg l, for l = 1..12, is multiplied by its twiddle, and then the backward DFT of the
 *   legs is taken. Output p goes to the place of leg p. The backward DFT is not normalized. A
 *   column chain of a 2D plan passes the digits of its stage as the groups, with Gs the distance
 *   between two rows; the flat chain passes its blocks.
 *   tw_re holds, for each group d and each leg 1..12, one record [c, s] of two floats: the
 *   twiddle c + i s, which the kernel broadcasts to all the columns. The caller builds the table,
 *   conjugated, and runs the stages of a chain in reverse. tw_im is not used.
 *   Any count of at least 1, for each group. The main loop takes 8 columns for each iteration;
 *   what it leaves: 1 to 7 columns in one masked 512-bit pass.
 *   The odd transform is taken in passes. Pass 1 forms the sums and the differences of the pairs
 *   of legs l and 13 - l, stores output 0, and parks the pairs in the array S[] on the stack. The
 *   later passes each take a block of 6 pairs of outputs p and 13 - p and read the parked values
 *   back. So the kernel holds about 12 values at once, where a body of one pass opens the sums of
 *   all 13 outputs together.
 *
 * Figures, one iteration of the main loop: 8 columns
 *   register width         512 bits (zmm): 16 floats in a register, 32 registers
 *   arithmetic             72: 30 add/sub, 12 mul, 24 fused multiply-add, 6 sign flips
 *   shuffles               18
 *   loads / stores         16 / 26, and 36 broadcasts of a scalar
 *   values alive at once   14 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   gen_radix.exe 13 --cil-t2c --cil-bwd --isa avx512_f32 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m512 _M_RE = { -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f };  /* negate re lanes: x*(+i) */
static const __m512 _ZW0_c = { 0.46472317f, 0.46472317f, 0.46472317f, 0.46472317f, 0.46472317f, 0.46472317f, 0.46472317f, 0.46472317f, 0.46472317f, 0.46472317f, 0.46472317f, 0.46472317f, 0.46472317f, 0.46472317f, 0.46472317f, 0.46472317f };
static const __m512 _ZW0_s = { -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f };
static const __m512 _ZW1_c = { 0.822983861f, 0.822983861f, 0.822983861f, 0.822983861f, 0.822983861f, 0.822983861f, 0.822983861f, 0.822983861f, 0.822983861f, 0.822983861f, 0.822983861f, 0.822983861f, 0.822983861f, 0.822983861f, 0.822983861f, 0.822983861f };
static const __m512 _ZW1_s = { -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f };
static const __m512 _ZW10_c = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW10_s = { -0.992708862f, 0.992708862f, -0.992708862f, 0.992708862f, -0.992708862f, 0.992708862f, -0.992708862f, 0.992708862f, -0.992708862f, 0.992708862f, -0.992708862f, 0.992708862f, -0.992708862f, 0.992708862f, -0.992708862f, 0.992708862f };
static const __m512 _ZW11_c = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW11_s = { -0.46472317f, 0.46472317f, -0.46472317f, 0.46472317f, -0.46472317f, 0.46472317f, -0.46472317f, 0.46472317f, -0.46472317f, 0.46472317f, -0.46472317f, 0.46472317f, -0.46472317f, 0.46472317f, -0.46472317f, 0.46472317f };
static const __m512 _ZW12_c = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW12_s = { -0.935016215f, 0.935016215f, -0.935016215f, 0.935016215f, -0.935016215f, 0.935016215f, -0.935016215f, 0.935016215f, -0.935016215f, 0.935016215f, -0.935016215f, 0.935016215f, -0.935016215f, 0.935016215f, -0.935016215f, 0.935016215f };
static const __m512 _ZW13_c = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW13_s = { -0.663122654f, 0.663122654f, -0.663122654f, 0.663122654f, -0.663122654f, 0.663122654f, -0.663122654f, 0.663122654f, -0.663122654f, 0.663122654f, -0.663122654f, 0.663122654f, -0.663122654f, 0.663122654f, -0.663122654f, 0.663122654f };
static const __m512 _ZW14_c = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW14_s = { -0.239315659f, 0.239315659f, -0.239315659f, 0.239315659f, -0.239315659f, 0.239315659f, -0.239315659f, 0.239315659f, -0.239315659f, 0.239315659f, -0.239315659f, 0.239315659f, -0.239315659f, 0.239315659f, -0.239315659f, 0.239315659f };
static const __m512 _ZW15_c = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW15_s = { -0.822983861f, 0.822983861f, -0.822983861f, 0.822983861f, -0.822983861f, 0.822983861f, -0.822983861f, 0.822983861f, -0.822983861f, 0.822983861f, -0.822983861f, 0.822983861f, -0.822983861f, 0.822983861f, -0.822983861f, 0.822983861f };
static const __m512 _ZW2_c = { 0.992708862f, 0.992708862f, 0.992708862f, 0.992708862f, 0.992708862f, 0.992708862f, 0.992708862f, 0.992708862f, 0.992708862f, 0.992708862f, 0.992708862f, 0.992708862f, 0.992708862f, 0.992708862f, 0.992708862f, 0.992708862f };
static const __m512 _ZW2_s = { -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f };
static const __m512 _ZW3_c = { 0.935016215f, 0.935016215f, 0.935016215f, 0.935016215f, 0.935016215f, 0.935016215f, 0.935016215f, 0.935016215f, 0.935016215f, 0.935016215f, 0.935016215f, 0.935016215f, 0.935016215f, 0.935016215f, 0.935016215f, 0.935016215f };
static const __m512 _ZW3_s = { -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f };
static const __m512 _ZW4_c = { 0.663122654f, 0.663122654f, 0.663122654f, 0.663122654f, 0.663122654f, 0.663122654f, 0.663122654f, 0.663122654f, 0.663122654f, 0.663122654f, 0.663122654f, 0.663122654f, 0.663122654f, 0.663122654f, 0.663122654f, 0.663122654f };
static const __m512 _ZW4_s = { -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f };
static const __m512 _ZW5_c = { 0.239315659f, 0.239315659f, 0.239315659f, 0.239315659f, 0.239315659f, 0.239315659f, 0.239315659f, 0.239315659f, 0.239315659f, 0.239315659f, 0.239315659f, 0.239315659f, 0.239315659f, 0.239315659f, 0.239315659f, 0.239315659f };
static const __m512 _ZW5_s = { -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f };
static const __m512 _ZW6_c = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW6_s = { -0.822983861f, 0.822983861f, -0.822983861f, 0.822983861f, -0.822983861f, 0.822983861f, -0.822983861f, 0.822983861f, -0.822983861f, 0.822983861f, -0.822983861f, 0.822983861f, -0.822983861f, 0.822983861f, -0.822983861f, 0.822983861f };
static const __m512 _ZW7_c = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW7_s = { -0.935016215f, 0.935016215f, -0.935016215f, 0.935016215f, -0.935016215f, 0.935016215f, -0.935016215f, 0.935016215f, -0.935016215f, 0.935016215f, -0.935016215f, 0.935016215f, -0.935016215f, 0.935016215f, -0.935016215f, 0.935016215f };
static const __m512 _ZW8_c = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW8_s = { -0.239315659f, 0.239315659f, -0.239315659f, 0.239315659f, -0.239315659f, 0.239315659f, -0.239315659f, 0.239315659f, -0.239315659f, 0.239315659f, -0.239315659f, 0.239315659f, -0.239315659f, 0.239315659f, -0.239315659f, 0.239315659f };
static const __m512 _ZW9_c = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW9_s = { -0.663122654f, 0.663122654f, -0.663122654f, 0.663122654f, -0.663122654f, 0.663122654f, -0.663122654f, 0.663122654f, -0.663122654f, 0.663122654f, -0.663122654f, 0.663122654f, -0.663122654f, 0.663122654f, -0.663122654f, 0.663122654f };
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
void radix13_z_t2c_bwd_avx512_f32(
    const float *            zin,
    const float *            zin_unused,
    float       *            zout,
    float       *            zout_unused,
    const float * tw_re, const float * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im;
    float S[208];  /* half-DFT spill: function-scope, L1-hot across iterations */
    const float *twp = tw_re;
    for (size_t d = 0; d < OGs; d++) {
    size_t k = 0;
    for (; k + 8 <= count; k += 8) {
        { /* ODD PASS 1: legs -> X[0], pairs -> S[0..12] */
        const __m512 z0 = _mm512_loadu_ps(&zin[2*((size_t)0*Ls + k)]);
        const __m512 z1 = _mm512_loadu_ps(&zin[2*((size_t)1*Ls + k)]);
        const __m512 z2 = _mm512_loadu_ps(&zin[2*((size_t)2*Ls + k)]);
        const __m512 z3 = _mm512_loadu_ps(&zin[2*((size_t)3*Ls + k)]);
        const __m512 z4 = _mm512_loadu_ps(&zin[2*((size_t)4*Ls + k)]);
        const __m512 z5 = _mm512_loadu_ps(&zin[2*((size_t)5*Ls + k)]);
        const __m512 z6 = _mm512_loadu_ps(&zin[2*((size_t)6*Ls + k)]);
        const __m512 z7 = _mm512_loadu_ps(&zin[2*((size_t)7*Ls + k)]);
        const __m512 z8 = _mm512_loadu_ps(&zin[2*((size_t)8*Ls + k)]);
        const __m512 z9 = _mm512_loadu_ps(&zin[2*((size_t)9*Ls + k)]);
        const __m512 z10 = _mm512_loadu_ps(&zin[2*((size_t)10*Ls + k)]);
        const __m512 z11 = _mm512_loadu_ps(&zin[2*((size_t)11*Ls + k)]);
        const __m512 z12 = _mm512_loadu_ps(&zin[2*((size_t)12*Ls + k)]);
        const __m512 z13 = _mm512_fmaddsub_ps(z1, _mm512_set1_ps(twp[0]), _mm512_mul_ps(_mm512_set1_ps(twp[1]), _mm512_permute_ps(z1, 0xB1)));
        const __m512 z14 = _mm512_fmaddsub_ps(z2, _mm512_set1_ps(twp[2]), _mm512_mul_ps(_mm512_set1_ps(twp[3]), _mm512_permute_ps(z2, 0xB1)));
        const __m512 z15 = _mm512_fmaddsub_ps(z3, _mm512_set1_ps(twp[4]), _mm512_mul_ps(_mm512_set1_ps(twp[5]), _mm512_permute_ps(z3, 0xB1)));
        const __m512 z16 = _mm512_fmaddsub_ps(z4, _mm512_set1_ps(twp[6]), _mm512_mul_ps(_mm512_set1_ps(twp[7]), _mm512_permute_ps(z4, 0xB1)));
        const __m512 z17 = _mm512_fmaddsub_ps(z5, _mm512_set1_ps(twp[8]), _mm512_mul_ps(_mm512_set1_ps(twp[9]), _mm512_permute_ps(z5, 0xB1)));
        const __m512 z18 = _mm512_fmaddsub_ps(z6, _mm512_set1_ps(twp[10]), _mm512_mul_ps(_mm512_set1_ps(twp[11]), _mm512_permute_ps(z6, 0xB1)));
        const __m512 z19 = _mm512_fmaddsub_ps(z7, _mm512_set1_ps(twp[12]), _mm512_mul_ps(_mm512_set1_ps(twp[13]), _mm512_permute_ps(z7, 0xB1)));
        const __m512 z41 = _mm512_sub_ps(z18, z19);
        const __m512 z42 = _mm512_xor_ps(_mm512_permute_ps(z41, 0xB1), _M_RE);
        const __m512 z30 = _mm512_add_ps(z18, z19);
        const __m512 z20 = _mm512_fmaddsub_ps(z8, _mm512_set1_ps(twp[14]), _mm512_mul_ps(_mm512_set1_ps(twp[15]), _mm512_permute_ps(z8, 0xB1)));
        const __m512 z39 = _mm512_sub_ps(z17, z20);
        const __m512 z40 = _mm512_xor_ps(_mm512_permute_ps(z39, 0xB1), _M_RE);
        const __m512 z29 = _mm512_add_ps(z17, z20);
        const __m512 z21 = _mm512_fmaddsub_ps(z9, _mm512_set1_ps(twp[16]), _mm512_mul_ps(_mm512_set1_ps(twp[17]), _mm512_permute_ps(z9, 0xB1)));
        const __m512 z37 = _mm512_sub_ps(z16, z21);
        const __m512 z38 = _mm512_xor_ps(_mm512_permute_ps(z37, 0xB1), _M_RE);
        const __m512 z28 = _mm512_add_ps(z16, z21);
        const __m512 z22 = _mm512_fmaddsub_ps(z10, _mm512_set1_ps(twp[18]), _mm512_mul_ps(_mm512_set1_ps(twp[19]), _mm512_permute_ps(z10, 0xB1)));
        const __m512 z35 = _mm512_sub_ps(z15, z22);
        const __m512 z36 = _mm512_xor_ps(_mm512_permute_ps(z35, 0xB1), _M_RE);
        const __m512 z27 = _mm512_add_ps(z15, z22);
        const __m512 z23 = _mm512_fmaddsub_ps(z11, _mm512_set1_ps(twp[20]), _mm512_mul_ps(_mm512_set1_ps(twp[21]), _mm512_permute_ps(z11, 0xB1)));
        const __m512 z33 = _mm512_sub_ps(z14, z23);
        const __m512 z34 = _mm512_xor_ps(_mm512_permute_ps(z33, 0xB1), _M_RE);
        const __m512 z26 = _mm512_add_ps(z14, z23);
        const __m512 z24 = _mm512_fmaddsub_ps(z12, _mm512_set1_ps(twp[22]), _mm512_mul_ps(_mm512_set1_ps(twp[23]), _mm512_permute_ps(z12, 0xB1)));
        const __m512 z31 = _mm512_sub_ps(z13, z24);
        const __m512 z32 = _mm512_xor_ps(_mm512_permute_ps(z31, 0xB1), _M_RE);
        const __m512 z25 = _mm512_add_ps(z13, z24);
        const __m512 z43 = _mm512_add_ps(z0, z25);
        const __m512 z44 = _mm512_add_ps(z43, z26);
        const __m512 z45 = _mm512_add_ps(z44, z27);
        const __m512 z46 = _mm512_add_ps(z45, z28);
        const __m512 z47 = _mm512_add_ps(z46, z29);
        const __m512 z48 = _mm512_add_ps(z47, z30);
        _mm512_storeu_ps(&zout[2*((size_t)0*OLs + k)], z48);
        _mm512_storeu_ps(&S[0], z0);
        _mm512_storeu_ps(&S[16], z25);
        _mm512_storeu_ps(&S[32], z26);
        _mm512_storeu_ps(&S[48], z27);
        _mm512_storeu_ps(&S[64], z28);
        _mm512_storeu_ps(&S[80], z29);
        _mm512_storeu_ps(&S[96], z30);
        _mm512_storeu_ps(&S[112], z32);
        _mm512_storeu_ps(&S[128], z34);
        _mm512_storeu_ps(&S[144], z36);
        _mm512_storeu_ps(&S[160], z38);
        _mm512_storeu_ps(&S[176], z40);
        _mm512_storeu_ps(&S[192], z42);
        }
        { /* ODD PASS 2: output pairs m = 1..6, term loop over S[] */
        const __m512 x0 = _mm512_loadu_ps(&S[0]);
        __m512 p0 = x0;
        __m512 q0 = _mm512_set1_ps(0.0);
        __m512 p1 = x0;
        __m512 q1 = _mm512_set1_ps(0.0);
        __m512 p2 = x0;
        __m512 q2 = _mm512_set1_ps(0.0);
        __m512 p3 = x0;
        __m512 q3 = _mm512_set1_ps(0.0);
        __m512 p4 = x0;
        __m512 q4 = _mm512_set1_ps(0.0);
        __m512 p5 = x0;
        __m512 q5 = _mm512_set1_ps(0.0);
        for (int i = 0; i < 6; i++) {
            const __m512 sv = _mm512_loadu_ps(&S[16 * (1 + i)]);
            const __m512 rv = _mm512_loadu_ps(&S[16 * (7 + i)]);
            p0 = _mm512_fmadd_ps(_mm512_set1_ps(_ODDC_13[0][i]), sv, p0);
            q0 = _mm512_fmadd_ps(_mm512_set1_ps(_ODDS_13[0][i]), rv, q0);
            p1 = _mm512_fmadd_ps(_mm512_set1_ps(_ODDC_13[1][i]), sv, p1);
            q1 = _mm512_fmadd_ps(_mm512_set1_ps(_ODDS_13[1][i]), rv, q1);
            p2 = _mm512_fmadd_ps(_mm512_set1_ps(_ODDC_13[2][i]), sv, p2);
            q2 = _mm512_fmadd_ps(_mm512_set1_ps(_ODDS_13[2][i]), rv, q2);
            p3 = _mm512_fmadd_ps(_mm512_set1_ps(_ODDC_13[3][i]), sv, p3);
            q3 = _mm512_fmadd_ps(_mm512_set1_ps(_ODDS_13[3][i]), rv, q3);
            p4 = _mm512_fmadd_ps(_mm512_set1_ps(_ODDC_13[4][i]), sv, p4);
            q4 = _mm512_fmadd_ps(_mm512_set1_ps(_ODDS_13[4][i]), rv, q4);
            p5 = _mm512_fmadd_ps(_mm512_set1_ps(_ODDC_13[5][i]), sv, p5);
            q5 = _mm512_fmadd_ps(_mm512_set1_ps(_ODDS_13[5][i]), rv, q5);
        }
        const __m512 a0 = _mm512_add_ps(p0, q0);
        const __m512 b0 = _mm512_sub_ps(p0, q0);
        const __m512 oa0 = a0;
        _mm512_storeu_ps(&zout[2*((size_t)1*OLs + k)], oa0);
        const __m512 ob0 = b0;
        _mm512_storeu_ps(&zout[2*((size_t)12*OLs + k)], ob0);
        const __m512 a1 = _mm512_add_ps(p1, q1);
        const __m512 b1 = _mm512_sub_ps(p1, q1);
        const __m512 oa1 = a1;
        _mm512_storeu_ps(&zout[2*((size_t)2*OLs + k)], oa1);
        const __m512 ob1 = b1;
        _mm512_storeu_ps(&zout[2*((size_t)11*OLs + k)], ob1);
        const __m512 a2 = _mm512_add_ps(p2, q2);
        const __m512 b2 = _mm512_sub_ps(p2, q2);
        const __m512 oa2 = a2;
        _mm512_storeu_ps(&zout[2*((size_t)3*OLs + k)], oa2);
        const __m512 ob2 = b2;
        _mm512_storeu_ps(&zout[2*((size_t)10*OLs + k)], ob2);
        const __m512 a3 = _mm512_add_ps(p3, q3);
        const __m512 b3 = _mm512_sub_ps(p3, q3);
        const __m512 oa3 = a3;
        _mm512_storeu_ps(&zout[2*((size_t)4*OLs + k)], oa3);
        const __m512 ob3 = b3;
        _mm512_storeu_ps(&zout[2*((size_t)9*OLs + k)], ob3);
        const __m512 a4 = _mm512_add_ps(p4, q4);
        const __m512 b4 = _mm512_sub_ps(p4, q4);
        const __m512 oa4 = a4;
        _mm512_storeu_ps(&zout[2*((size_t)5*OLs + k)], oa4);
        const __m512 ob4 = b4;
        _mm512_storeu_ps(&zout[2*((size_t)8*OLs + k)], ob4);
        const __m512 a5 = _mm512_add_ps(p5, q5);
        const __m512 b5 = _mm512_sub_ps(p5, q5);
        const __m512 oa5 = a5;
        _mm512_storeu_ps(&zout[2*((size_t)6*OLs + k)], oa5);
        const __m512 ob5 = b5;
        _mm512_storeu_ps(&zout[2*((size_t)7*OLs + k)], ob5);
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
        const __m512 z2 = _mm512_fmaddsub_ps(z1, _mm512_set1_ps(twp[0]), _mm512_mul_ps(_mm512_set1_ps(twp[1]), _mm512_permute_ps(z1, 0xB1)));
        const __m512 z4 = _mm512_fmaddsub_ps(z3, _mm512_set1_ps(twp[2]), _mm512_mul_ps(_mm512_set1_ps(twp[3]), _mm512_permute_ps(z3, 0xB1)));
        const __m512 z6 = _mm512_fmaddsub_ps(z5, _mm512_set1_ps(twp[4]), _mm512_mul_ps(_mm512_set1_ps(twp[5]), _mm512_permute_ps(z5, 0xB1)));
        const __m512 z8 = _mm512_fmaddsub_ps(z7, _mm512_set1_ps(twp[6]), _mm512_mul_ps(_mm512_set1_ps(twp[7]), _mm512_permute_ps(z7, 0xB1)));
        const __m512 z10 = _mm512_fmaddsub_ps(z9, _mm512_set1_ps(twp[8]), _mm512_mul_ps(_mm512_set1_ps(twp[9]), _mm512_permute_ps(z9, 0xB1)));
        const __m512 z12 = _mm512_fmaddsub_ps(z11, _mm512_set1_ps(twp[10]), _mm512_mul_ps(_mm512_set1_ps(twp[11]), _mm512_permute_ps(z11, 0xB1)));
        const __m512 z14 = _mm512_fmaddsub_ps(z13, _mm512_set1_ps(twp[12]), _mm512_mul_ps(_mm512_set1_ps(twp[13]), _mm512_permute_ps(z13, 0xB1)));
        const __m512 z41 = _mm512_sub_ps(z12, z14);
        const __m512 z30 = _mm512_add_ps(z12, z14);
        const __m512 z16 = _mm512_fmaddsub_ps(z15, _mm512_set1_ps(twp[14]), _mm512_mul_ps(_mm512_set1_ps(twp[15]), _mm512_permute_ps(z15, 0xB1)));
        const __m512 z39 = _mm512_sub_ps(z10, z16);
        const __m512 z29 = _mm512_add_ps(z10, z16);
        const __m512 z18 = _mm512_fmaddsub_ps(z17, _mm512_set1_ps(twp[16]), _mm512_mul_ps(_mm512_set1_ps(twp[17]), _mm512_permute_ps(z17, 0xB1)));
        const __m512 z37 = _mm512_sub_ps(z8, z18);
        const __m512 z28 = _mm512_add_ps(z8, z18);
        const __m512 z20 = _mm512_fmaddsub_ps(z19, _mm512_set1_ps(twp[18]), _mm512_mul_ps(_mm512_set1_ps(twp[19]), _mm512_permute_ps(z19, 0xB1)));
        const __m512 z35 = _mm512_sub_ps(z6, z20);
        const __m512 z27 = _mm512_add_ps(z6, z20);
        const __m512 z22 = _mm512_fmaddsub_ps(z21, _mm512_set1_ps(twp[20]), _mm512_mul_ps(_mm512_set1_ps(twp[21]), _mm512_permute_ps(z21, 0xB1)));
        const __m512 z33 = _mm512_sub_ps(z4, z22);
        const __m512 z26 = _mm512_add_ps(z4, z22);
        const __m512 z24 = _mm512_fmaddsub_ps(z23, _mm512_set1_ps(twp[22]), _mm512_mul_ps(_mm512_set1_ps(twp[23]), _mm512_permute_ps(z23, 0xB1)));
        const __m512 z31 = _mm512_sub_ps(z2, z24);
        const __m512 z25 = _mm512_add_ps(z2, z24);
        const __m512 z32 = _mm512_xor_ps(_mm512_permute_ps(z31, 0xB1), _M_RE);
        const __m512 z49 = _mm512_fmadd_ps(_mm512_set1_ps(0.885456026f), z25, z0);
        const __m512 z50 = _mm512_mul_ps(_ZW0_c, z32);
        const __m512 z63 = _mm512_fmadd_ps(_mm512_set1_ps(0.568064749f), z25, z0);
        const __m512 z64 = _mm512_mul_ps(_ZW1_c, z32);
        const __m512 z77 = _mm512_fmadd_ps(_mm512_set1_ps(0.120536678f), z25, z0);
        const __m512 z78 = _mm512_mul_ps(_ZW2_c, z32);
        const __m512 z91 = _mm512_fnmadd_ps(_mm512_set1_ps(0.3546049f), z25, z0);
        const __m512 z92 = _mm512_mul_ps(_ZW3_c, z32);
        const __m512 z105 = _mm512_fnmadd_ps(_mm512_set1_ps(0.748510778f), z25, z0);
        const __m512 z106 = _mm512_mul_ps(_ZW4_c, z32);
        const __m512 z119 = _mm512_fnmadd_ps(_mm512_set1_ps(0.970941842f), z25, z0);
        const __m512 z120 = _mm512_mul_ps(_ZW5_c, z32);
        const __m512 z43 = _mm512_add_ps(z0, z25);
        const __m512 z51 = _mm512_fmadd_ps(_mm512_set1_ps(0.568064749f), z26, z49);
        const __m512 z52 = _mm512_fmadd_ps(_ZW6_s, _mm512_permute_ps(z33, 0xB1), z50);
        const __m512 z65 = _mm512_fnmadd_ps(_mm512_set1_ps(0.3546049f), z26, z63);
        const __m512 z66 = _mm512_fmadd_ps(_ZW7_s, _mm512_permute_ps(z33, 0xB1), z64);
        const __m512 z79 = _mm512_fnmadd_ps(_mm512_set1_ps(0.970941842f), z26, z77);
        const __m512 z80 = _mm512_fmadd_ps(_ZW8_s, _mm512_permute_ps(z33, 0xB1), z78);
        const __m512 z93 = _mm512_fnmadd_ps(_mm512_set1_ps(0.748510778f), z26, z91);
        const __m512 z94 = _mm512_fnmadd_ps(_ZW9_s, _mm512_permute_ps(z33, 0xB1), z92);
        const __m512 z107 = _mm512_fmadd_ps(_mm512_set1_ps(0.120536678f), z26, z105);
        const __m512 z108 = _mm512_fnmadd_ps(_ZW10_s, _mm512_permute_ps(z33, 0xB1), z106);
        const __m512 z121 = _mm512_fmadd_ps(_mm512_set1_ps(0.885456026f), z26, z119);
        const __m512 z122 = _mm512_fnmadd_ps(_ZW11_s, _mm512_permute_ps(z33, 0xB1), z120);
        const __m512 z44 = _mm512_add_ps(z43, z26);
        const __m512 z53 = _mm512_fmadd_ps(_mm512_set1_ps(0.120536678f), z27, z51);
        const __m512 z54 = _mm512_fmadd_ps(_ZW10_s, _mm512_permute_ps(z35, 0xB1), z52);
        const __m512 z67 = _mm512_fnmadd_ps(_mm512_set1_ps(0.970941842f), z27, z65);
        const __m512 z68 = _mm512_fmadd_ps(_ZW8_s, _mm512_permute_ps(z35, 0xB1), z66);
        const __m512 z81 = _mm512_fnmadd_ps(_mm512_set1_ps(0.3546049f), z27, z79);
        const __m512 z82 = _mm512_fnmadd_ps(_ZW12_s, _mm512_permute_ps(z35, 0xB1), z80);
        const __m512 z95 = _mm512_fmadd_ps(_mm512_set1_ps(0.885456026f), z27, z93);
        const __m512 z96 = _mm512_fnmadd_ps(_ZW11_s, _mm512_permute_ps(z35, 0xB1), z94);
        const __m512 z109 = _mm512_fmadd_ps(_mm512_set1_ps(0.568064749f), z27, z107);
        const __m512 z110 = _mm512_fmadd_ps(_ZW6_s, _mm512_permute_ps(z35, 0xB1), z108);
        const __m512 z123 = _mm512_fnmadd_ps(_mm512_set1_ps(0.748510778f), z27, z121);
        const __m512 z124 = _mm512_fmadd_ps(_ZW13_s, _mm512_permute_ps(z35, 0xB1), z122);
        const __m512 z45 = _mm512_add_ps(z44, z27);
        const __m512 z55 = _mm512_fnmadd_ps(_mm512_set1_ps(0.3546049f), z28, z53);
        const __m512 z56 = _mm512_fmadd_ps(_ZW7_s, _mm512_permute_ps(z37, 0xB1), z54);
        const __m512 z69 = _mm512_fnmadd_ps(_mm512_set1_ps(0.748510778f), z28, z67);
        const __m512 z70 = _mm512_fnmadd_ps(_ZW9_s, _mm512_permute_ps(z37, 0xB1), z68);
        const __m512 z83 = _mm512_fmadd_ps(_mm512_set1_ps(0.885456026f), z28, z81);
        const __m512 z84 = _mm512_fnmadd_ps(_ZW11_s, _mm512_permute_ps(z37, 0xB1), z82);
        const __m512 z97 = _mm512_fmadd_ps(_mm512_set1_ps(0.120536678f), z28, z95);
        const __m512 z98 = _mm512_fmadd_ps(_ZW10_s, _mm512_permute_ps(z37, 0xB1), z96);
        const __m512 z111 = _mm512_fnmadd_ps(_mm512_set1_ps(0.970941842f), z28, z109);
        const __m512 z112 = _mm512_fnmadd_ps(_ZW14_s, _mm512_permute_ps(z37, 0xB1), z110);
        const __m512 z125 = _mm512_fmadd_ps(_mm512_set1_ps(0.568064749f), z28, z123);
        const __m512 z126 = _mm512_fnmadd_ps(_ZW15_s, _mm512_permute_ps(z37, 0xB1), z124);
        const __m512 z46 = _mm512_add_ps(z45, z28);
        const __m512 z57 = _mm512_fnmadd_ps(_mm512_set1_ps(0.748510778f), z29, z55);
        const __m512 z58 = _mm512_fmadd_ps(_ZW13_s, _mm512_permute_ps(z39, 0xB1), z56);
        const __m512 z71 = _mm512_fmadd_ps(_mm512_set1_ps(0.120536678f), z29, z69);
        const __m512 z72 = _mm512_fnmadd_ps(_ZW10_s, _mm512_permute_ps(z39, 0xB1), z70);
        const __m512 z85 = _mm512_fmadd_ps(_mm512_set1_ps(0.568064749f), z29, z83);
        const __m512 z86 = _mm512_fmadd_ps(_ZW6_s, _mm512_permute_ps(z39, 0xB1), z84);
        const __m512 z99 = _mm512_fnmadd_ps(_mm512_set1_ps(0.970941842f), z29, z97);
        const __m512 z100 = _mm512_fnmadd_ps(_ZW14_s, _mm512_permute_ps(z39, 0xB1), z98);
        const __m512 z113 = _mm512_fmadd_ps(_mm512_set1_ps(0.885456026f), z29, z111);
        const __m512 z114 = _mm512_fnmadd_ps(_ZW11_s, _mm512_permute_ps(z39, 0xB1), z112);
        const __m512 z127 = _mm512_fnmadd_ps(_mm512_set1_ps(0.3546049f), z29, z125);
        const __m512 z128 = _mm512_fmadd_ps(_ZW7_s, _mm512_permute_ps(z39, 0xB1), z126);
        const __m512 z47 = _mm512_add_ps(z46, z29);
        const __m512 z48 = _mm512_add_ps(z47, z30);
        const __m512 z59 = _mm512_fnmadd_ps(_mm512_set1_ps(0.970941842f), z30, z57);
        const __m512 z60 = _mm512_fmadd_ps(_ZW8_s, _mm512_permute_ps(z41, 0xB1), z58);
        const __m512 z61 = _mm512_sub_ps(z59, z60);
        const __m512 z62 = _mm512_add_ps(z59, z60);
        const __m512 z73 = _mm512_fmadd_ps(_mm512_set1_ps(0.885456026f), z30, z71);
        const __m512 z74 = _mm512_fnmadd_ps(_ZW11_s, _mm512_permute_ps(z41, 0xB1), z72);
        const __m512 z75 = _mm512_sub_ps(z73, z74);
        const __m512 z76 = _mm512_add_ps(z73, z74);
        const __m512 z87 = _mm512_fnmadd_ps(_mm512_set1_ps(0.748510778f), z30, z85);
        const __m512 z88 = _mm512_fmadd_ps(_ZW13_s, _mm512_permute_ps(z41, 0xB1), z86);
        const __m512 z89 = _mm512_sub_ps(z87, z88);
        const __m512 z90 = _mm512_add_ps(z87, z88);
        const __m512 z101 = _mm512_fmadd_ps(_mm512_set1_ps(0.568064749f), z30, z99);
        const __m512 z102 = _mm512_fnmadd_ps(_ZW15_s, _mm512_permute_ps(z41, 0xB1), z100);
        const __m512 z103 = _mm512_sub_ps(z101, z102);
        const __m512 z104 = _mm512_add_ps(z101, z102);
        const __m512 z115 = _mm512_fnmadd_ps(_mm512_set1_ps(0.3546049f), z30, z113);
        const __m512 z116 = _mm512_fmadd_ps(_ZW7_s, _mm512_permute_ps(z41, 0xB1), z114);
        const __m512 z117 = _mm512_sub_ps(z115, z116);
        const __m512 z118 = _mm512_add_ps(z115, z116);
        const __m512 z129 = _mm512_fmadd_ps(_mm512_set1_ps(0.120536678f), z30, z127);
        const __m512 z130 = _mm512_fnmadd_ps(_ZW10_s, _mm512_permute_ps(z41, 0xB1), z128);
        const __m512 z131 = _mm512_sub_ps(z129, z130);
        const __m512 z132 = _mm512_add_ps(z129, z130);
        _mm512_mask_storeu_ps(&zout[2*((size_t)0*OLs + k)], _tm, z48);
        _mm512_mask_storeu_ps(&zout[2*((size_t)1*OLs + k)], _tm, z62);
        _mm512_mask_storeu_ps(&zout[2*((size_t)2*OLs + k)], _tm, z76);
        _mm512_mask_storeu_ps(&zout[2*((size_t)3*OLs + k)], _tm, z90);
        _mm512_mask_storeu_ps(&zout[2*((size_t)4*OLs + k)], _tm, z104);
        _mm512_mask_storeu_ps(&zout[2*((size_t)5*OLs + k)], _tm, z118);
        _mm512_mask_storeu_ps(&zout[2*((size_t)6*OLs + k)], _tm, z132);
        _mm512_mask_storeu_ps(&zout[2*((size_t)7*OLs + k)], _tm, z131);
        _mm512_mask_storeu_ps(&zout[2*((size_t)8*OLs + k)], _tm, z117);
        _mm512_mask_storeu_ps(&zout[2*((size_t)9*OLs + k)], _tm, z103);
        _mm512_mask_storeu_ps(&zout[2*((size_t)10*OLs + k)], _tm, z89);
        _mm512_mask_storeu_ps(&zout[2*((size_t)11*OLs + k)], _tm, z75);
        _mm512_mask_storeu_ps(&zout[2*((size_t)12*OLs + k)], _tm, z61);
    }
    twp += 24;
    zin += 2 * Gs;
    zout += 2 * Gs;
    }
}
