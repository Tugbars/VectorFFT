/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix15_z_t2cp_fwd_avx512 - one forward stage of radix 15, in place, with one twiddle for each
 * leg and group.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   One call is one stage, in place, over OGs groups that stand Gs apart. For group d the 15 legs
 *   start at zin + 2*(l*Ls + d*Gs), l = 0..14, and `count` is the number of adjacent columns of a
 *   group. Leg l, for l = 1..14, is multiplied by its twiddle, and then the forward DFT of the
 *   legs is taken. Output p goes to the place of leg p. A column chain of a 2D plan passes the
 *   digits of its stage as the groups, with Gs the distance between two rows; the flat chain
 *   passes its blocks.
 *   tw_re holds, for each group d and each leg 1..14, one record [c, s] of two doubles: the
 *   twiddle c + i s, which the kernel broadcasts to all the columns. The caller builds the table.
 *   tw_im is not used.
 *   Any count of at least 1, for each group. The main loop takes 4 columns for each iteration;
 *   what it leaves: three columns in one masked 512-bit pass; otherwise two in one 256-bit pass,
 *   and then one in a 128-bit pass.
 *   The odd transform is taken in passes. Pass 1 forms the sums and the differences of the pairs
 *   of legs l and 15 - l, stores output 0, and parks the pairs in the array S[] on the stack. The
 *   later passes each take a block of 6 pairs of outputs p and 15 - p and read the parked values
 *   back. So the kernel holds about 12 values at once, where a body of one pass opens the sums of
 *   all 15 outputs together.
 *
 * Figures, one iteration of the main loop: 4 columns
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             84: 35 add/sub, 14 mul, 28 fused multiply-add, 7 sign flips
 *   shuffles               21
 *   loads / stores         21 / 30, and 42 broadcasts of a scalar
 *   values alive at once   16 at most, in the order written
 *   stack, GCC 16.2 -O3    25 stores, 33 reads (whole function, widest registers, S[] included)
 *
 * Made by
 *   gen_radix.exe 15 --cil-t2cp --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m512d _M_IM = { 0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0 };  /* negate im lanes: x*(-i) */
static const __m128d _M_IM_n = { 0.0, -0.0 };  /* tail twin */
static const __m256d _M_IM_y = { 0.0, -0.0, 0.0, -0.0 };  /* ymm tail twin */
static const __m256d _ZW0_c = { 0.40673664307580015, 0.40673664307580015, 0.40673664307580015, 0.40673664307580015 };
static const __m256d _ZW0_s = { -0, 0, -0, 0 };
static const __m256d _ZW1_c = { 0.74314482547739413, 0.74314482547739413, 0.74314482547739413, 0.74314482547739413 };
static const __m256d _ZW1_s = { -0, 0, -0, 0 };
static const __m256d _ZW10_c = { 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871 };
static const __m256d _ZW10_s = { -0, 0, -0, 0 };
static const __m256d _ZW11_c = { 1, 1, 1, 1 };
static const __m256d _ZW11_s = { -0.95105651629515353, 0.95105651629515353, -0.95105651629515353, 0.95105651629515353 };
static const __m256d _ZW12_c = { 1, 1, 1, 1 };
static const __m256d _ZW12_s = { -0.58778525229247325, 0.58778525229247325, -0.58778525229247325, 0.58778525229247325 };
static const __m256d _ZW13_c = { 1, 1, 1, 1 };
static const __m256d _ZW13_s = { -0.95105651629515364, 0.95105651629515364, -0.95105651629515364, 0.95105651629515364 };
static const __m256d _ZW14_c = { 1, 1, 1, 1 };
static const __m256d _ZW14_s = { -0.58778525229247303, 0.58778525229247303, -0.58778525229247303, 0.58778525229247303 };
static const __m256d _ZW15_c = { 1, 1, 1, 1 };
static const __m256d _ZW15_s = { -0.86602540378443837, 0.86602540378443837, -0.86602540378443837, 0.86602540378443837 };
static const __m256d _ZW16_c = { 1, 1, 1, 1 };
static const __m256d _ZW16_s = { -0.74314482547739402, 0.74314482547739402, -0.74314482547739402, 0.74314482547739402 };
static const __m256d _ZW17_c = { 1, 1, 1, 1 };
static const __m256d _ZW17_s = { -0.86602540378443871, 0.86602540378443871, -0.86602540378443871, 0.86602540378443871 };
static const __m256d _ZW18_c = { 1, 1, 1, 1 };
static const __m256d _ZW18_s = { -0.20791169081775931, 0.20791169081775931, -0.20791169081775931, 0.20791169081775931 };
static const __m128d _ZW19_c = { 0.40673664307580015, 0.40673664307580015 };
static const __m128d _ZW19_s = { -0, 0 };
static const __m256d _ZW2_c = { 0.9945218953682734, 0.9945218953682734, 0.9945218953682734, 0.9945218953682734 };
static const __m256d _ZW2_s = { -0, 0, -0, 0 };
static const __m128d _ZW20_c = { 0.74314482547739413, 0.74314482547739413 };
static const __m128d _ZW20_s = { -0, 0 };
static const __m128d _ZW21_c = { 0.9945218953682734, 0.9945218953682734 };
static const __m128d _ZW21_s = { -0, 0 };
static const __m128d _ZW22_c = { 0.20791169081775931, 0.20791169081775931 };
static const __m128d _ZW22_s = { -0, 0 };
static const __m128d _ZW23_c = { 0.95105651629515353, 0.95105651629515353 };
static const __m128d _ZW23_s = { -0, 0 };
static const __m128d _ZW24_c = { 0.58778525229247325, 0.58778525229247325 };
static const __m128d _ZW24_s = { -0, 0 };
static const __m128d _ZW25_c = { 1, 1 };
static const __m128d _ZW25_s = { -0.74314482547739413, 0.74314482547739413 };
static const __m128d _ZW26_c = { 1, 1 };
static const __m128d _ZW26_s = { -0.9945218953682734, 0.9945218953682734 };
static const __m128d _ZW27_c = { 1, 1 };
static const __m128d _ZW27_s = { -0.20791169081775907, 0.20791169081775907 };
static const __m128d _ZW28_c = { 1, 1 };
static const __m128d _ZW28_s = { -0.40673664307580015, 0.40673664307580015 };
static const __m128d _ZW29_c = { 0.86602540378443871, 0.86602540378443871 };
static const __m128d _ZW29_s = { -0, 0 };
static const __m256d _ZW3_c = { 0.20791169081775931, 0.20791169081775931, 0.20791169081775931, 0.20791169081775931 };
static const __m256d _ZW3_s = { -0, 0, -0, 0 };
static const __m128d _ZW30_c = { 1, 1 };
static const __m128d _ZW30_s = { -0.95105651629515353, 0.95105651629515353 };
static const __m128d _ZW31_c = { 1, 1 };
static const __m128d _ZW31_s = { -0.58778525229247325, 0.58778525229247325 };
static const __m128d _ZW32_c = { 1, 1 };
static const __m128d _ZW32_s = { -0.95105651629515364, 0.95105651629515364 };
static const __m128d _ZW33_c = { 1, 1 };
static const __m128d _ZW33_s = { -0.58778525229247303, 0.58778525229247303 };
static const __m128d _ZW34_c = { 1, 1 };
static const __m128d _ZW34_s = { -0.86602540378443837, 0.86602540378443837 };
static const __m128d _ZW35_c = { 1, 1 };
static const __m128d _ZW35_s = { -0.74314482547739402, 0.74314482547739402 };
static const __m128d _ZW36_c = { 1, 1 };
static const __m128d _ZW36_s = { -0.86602540378443871, 0.86602540378443871 };
static const __m128d _ZW37_c = { 1, 1 };
static const __m128d _ZW37_s = { -0.20791169081775931, 0.20791169081775931 };
static const __m512d _ZW38_c = { 0.40673664307580015, 0.40673664307580015, 0.40673664307580015, 0.40673664307580015, 0.40673664307580015, 0.40673664307580015, 0.40673664307580015, 0.40673664307580015 };
static const __m512d _ZW38_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m512d _ZW39_c = { 0.74314482547739413, 0.74314482547739413, 0.74314482547739413, 0.74314482547739413, 0.74314482547739413, 0.74314482547739413, 0.74314482547739413, 0.74314482547739413 };
static const __m512d _ZW39_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m256d _ZW4_c = { 0.95105651629515353, 0.95105651629515353, 0.95105651629515353, 0.95105651629515353 };
static const __m256d _ZW4_s = { -0, 0, -0, 0 };
static const __m512d _ZW40_c = { 0.9945218953682734, 0.9945218953682734, 0.9945218953682734, 0.9945218953682734, 0.9945218953682734, 0.9945218953682734, 0.9945218953682734, 0.9945218953682734 };
static const __m512d _ZW40_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m512d _ZW41_c = { 0.20791169081775931, 0.20791169081775931, 0.20791169081775931, 0.20791169081775931, 0.20791169081775931, 0.20791169081775931, 0.20791169081775931, 0.20791169081775931 };
static const __m512d _ZW41_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m512d _ZW42_c = { 0.95105651629515353, 0.95105651629515353, 0.95105651629515353, 0.95105651629515353, 0.95105651629515353, 0.95105651629515353, 0.95105651629515353, 0.95105651629515353 };
static const __m512d _ZW42_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m512d _ZW43_c = { 0.58778525229247325, 0.58778525229247325, 0.58778525229247325, 0.58778525229247325, 0.58778525229247325, 0.58778525229247325, 0.58778525229247325, 0.58778525229247325 };
static const __m512d _ZW43_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m512d _ZW44_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW44_s = { -0.74314482547739413, 0.74314482547739413, -0.74314482547739413, 0.74314482547739413, -0.74314482547739413, 0.74314482547739413, -0.74314482547739413, 0.74314482547739413 };
static const __m512d _ZW45_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW45_s = { -0.9945218953682734, 0.9945218953682734, -0.9945218953682734, 0.9945218953682734, -0.9945218953682734, 0.9945218953682734, -0.9945218953682734, 0.9945218953682734 };
static const __m512d _ZW46_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW46_s = { -0.20791169081775907, 0.20791169081775907, -0.20791169081775907, 0.20791169081775907, -0.20791169081775907, 0.20791169081775907, -0.20791169081775907, 0.20791169081775907 };
static const __m512d _ZW47_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW47_s = { -0.40673664307580015, 0.40673664307580015, -0.40673664307580015, 0.40673664307580015, -0.40673664307580015, 0.40673664307580015, -0.40673664307580015, 0.40673664307580015 };
static const __m512d _ZW48_c = { 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871 };
static const __m512d _ZW48_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m512d _ZW49_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW49_s = { -0.95105651629515353, 0.95105651629515353, -0.95105651629515353, 0.95105651629515353, -0.95105651629515353, 0.95105651629515353, -0.95105651629515353, 0.95105651629515353 };
static const __m256d _ZW5_c = { 0.58778525229247325, 0.58778525229247325, 0.58778525229247325, 0.58778525229247325 };
static const __m256d _ZW5_s = { -0, 0, -0, 0 };
static const __m512d _ZW50_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW50_s = { -0.58778525229247325, 0.58778525229247325, -0.58778525229247325, 0.58778525229247325, -0.58778525229247325, 0.58778525229247325, -0.58778525229247325, 0.58778525229247325 };
static const __m512d _ZW51_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW51_s = { -0.95105651629515364, 0.95105651629515364, -0.95105651629515364, 0.95105651629515364, -0.95105651629515364, 0.95105651629515364, -0.95105651629515364, 0.95105651629515364 };
static const __m512d _ZW52_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW52_s = { -0.58778525229247303, 0.58778525229247303, -0.58778525229247303, 0.58778525229247303, -0.58778525229247303, 0.58778525229247303, -0.58778525229247303, 0.58778525229247303 };
static const __m512d _ZW53_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW53_s = { -0.86602540378443837, 0.86602540378443837, -0.86602540378443837, 0.86602540378443837, -0.86602540378443837, 0.86602540378443837, -0.86602540378443837, 0.86602540378443837 };
static const __m512d _ZW54_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW54_s = { -0.74314482547739402, 0.74314482547739402, -0.74314482547739402, 0.74314482547739402, -0.74314482547739402, 0.74314482547739402, -0.74314482547739402, 0.74314482547739402 };
static const __m512d _ZW55_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW55_s = { -0.86602540378443871, 0.86602540378443871, -0.86602540378443871, 0.86602540378443871, -0.86602540378443871, 0.86602540378443871, -0.86602540378443871, 0.86602540378443871 };
static const __m512d _ZW56_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW56_s = { -0.20791169081775931, 0.20791169081775931, -0.20791169081775931, 0.20791169081775931, -0.20791169081775931, 0.20791169081775931, -0.20791169081775931, 0.20791169081775931 };
static const __m256d _ZW6_c = { 1, 1, 1, 1 };
static const __m256d _ZW6_s = { -0.74314482547739413, 0.74314482547739413, -0.74314482547739413, 0.74314482547739413 };
static const __m256d _ZW7_c = { 1, 1, 1, 1 };
static const __m256d _ZW7_s = { -0.9945218953682734, 0.9945218953682734, -0.9945218953682734, 0.9945218953682734 };
static const __m256d _ZW8_c = { 1, 1, 1, 1 };
static const __m256d _ZW8_s = { -0.20791169081775907, 0.20791169081775907, -0.20791169081775907, 0.20791169081775907 };
static const __m256d _ZW9_c = { 1, 1, 1, 1 };
static const __m256d _ZW9_s = { -0.40673664307580015, 0.40673664307580015, -0.40673664307580015, 0.40673664307580015 };
/* odd blocked: the weights of output m (row m-1) at term i (column i), cos / sin of 2*pi*((i+1)*m mod 15)/15 */
static const double _ODDC_15[7][7] = {
  { 0.91354545764260087, 0.66913060635885824, 0.30901699437494745, -0.10452846326765333, -0.49999999999999978, -0.80901699437494734, -0.97814760073380569 },
  { 0.66913060635885824, -0.10452846326765333, -0.80901699437494734, -0.97814760073380569, -0.50000000000000044, 0.30901699437494723, 0.91354545764260098 },
  { 0.30901699437494745, -0.80901699437494734, -0.80901699437494756, 0.30901699437494723, 1, 0.30901699437494745, -0.80901699437494734 },
  { -0.10452846326765333, -0.97814760073380569, 0.30901699437494723, 0.91354545764260087, -0.49999999999999978, -0.80901699437494756, 0.66913060635885846 },
  { -0.49999999999999978, -0.50000000000000044, 1, -0.49999999999999978, -0.50000000000000044, 1, -0.49999999999999978 },
  { -0.80901699437494734, 0.30901699437494723, 0.30901699437494745, -0.80901699437494756, 1, -0.80901699437494734, 0.30901699437494723 },
  { -0.97814760073380569, 0.91354545764260098, -0.80901699437494734, 0.66913060635885846, -0.49999999999999978, 0.30901699437494723, -0.10452846326765333 }
};
static const double _ODDS_15[7][7] = {
  { 0.40673664307580015, 0.74314482547739413, 0.95105651629515353, 0.9945218953682734, 0.86602540378443871, 0.58778525229247325, 0.20791169081775931 },
  { 0.74314482547739413, 0.9945218953682734, 0.58778525229247325, -0.20791169081775907, -0.86602540378443837, -0.95105651629515364, -0.40673664307580015 },
  { 0.95105651629515353, 0.58778525229247325, -0.58778525229247303, -0.95105651629515364, 0, 0.95105651629515353, 0.58778525229247325 },
  { 0.9945218953682734, -0.20791169081775907, -0.95105651629515364, 0.40673664307580015, 0.86602540378443871, -0.58778525229247303, -0.74314482547739402 },
  { 0.86602540378443871, -0.86602540378443837, 0, 0.86602540378443871, -0.86602540378443837, 0, 0.86602540378443871 },
  { 0.58778525229247325, -0.95105651629515364, 0.95105651629515353, -0.58778525229247303, 0, 0.58778525229247325, -0.95105651629515364 },
  { 0.20791169081775931, -0.40673664307580015, 0.58778525229247325, -0.74314482547739402, 0.86602540378443871, -0.95105651629515364, 0.9945218953682734 }
};

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix15_z_t2cp_fwd_avx512(
    const double *            zin,
    const double *            zin_unused,
    double       *            zout,
    double       *            zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im;
    double S[120];  /* half-DFT spill: function-scope, L1-hot across iterations */
    const double *twp = tw_re;
    for (size_t d = 0; d < OGs; d++) {
    size_t k = 0;
    for (; k + 4 <= count; k += 4) {
        { /* ODD PASS 1: legs -> X[0], pairs -> S[0..14] */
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
        const __m512d z13 = _mm512_loadu_pd(&zin[2*((size_t)13*Ls + k)]);
        const __m512d z14 = _mm512_loadu_pd(&zin[2*((size_t)14*Ls + k)]);
        const __m512d z15 = _mm512_fmaddsub_pd(z1, _mm512_set1_pd(twp[0]), _mm512_mul_pd(_mm512_set1_pd(twp[1]), _mm512_permute_pd(z1, 0x55)));
        const __m512d z16 = _mm512_fmaddsub_pd(z2, _mm512_set1_pd(twp[2]), _mm512_mul_pd(_mm512_set1_pd(twp[3]), _mm512_permute_pd(z2, 0x55)));
        const __m512d z17 = _mm512_fmaddsub_pd(z3, _mm512_set1_pd(twp[4]), _mm512_mul_pd(_mm512_set1_pd(twp[5]), _mm512_permute_pd(z3, 0x55)));
        const __m512d z18 = _mm512_fmaddsub_pd(z4, _mm512_set1_pd(twp[6]), _mm512_mul_pd(_mm512_set1_pd(twp[7]), _mm512_permute_pd(z4, 0x55)));
        const __m512d z19 = _mm512_fmaddsub_pd(z5, _mm512_set1_pd(twp[8]), _mm512_mul_pd(_mm512_set1_pd(twp[9]), _mm512_permute_pd(z5, 0x55)));
        const __m512d z20 = _mm512_fmaddsub_pd(z6, _mm512_set1_pd(twp[10]), _mm512_mul_pd(_mm512_set1_pd(twp[11]), _mm512_permute_pd(z6, 0x55)));
        const __m512d z21 = _mm512_fmaddsub_pd(z7, _mm512_set1_pd(twp[12]), _mm512_mul_pd(_mm512_set1_pd(twp[13]), _mm512_permute_pd(z7, 0x55)));
        const __m512d z22 = _mm512_fmaddsub_pd(z8, _mm512_set1_pd(twp[14]), _mm512_mul_pd(_mm512_set1_pd(twp[15]), _mm512_permute_pd(z8, 0x55)));
        const __m512d z48 = _mm512_sub_pd(z21, z22);
        const __m512d z49 = _mm512_xor_pd(_mm512_permute_pd(z48, 0x55), _M_IM);
        const __m512d z35 = _mm512_add_pd(z21, z22);
        const __m512d z23 = _mm512_fmaddsub_pd(z9, _mm512_set1_pd(twp[16]), _mm512_mul_pd(_mm512_set1_pd(twp[17]), _mm512_permute_pd(z9, 0x55)));
        const __m512d z46 = _mm512_sub_pd(z20, z23);
        const __m512d z47 = _mm512_xor_pd(_mm512_permute_pd(z46, 0x55), _M_IM);
        const __m512d z34 = _mm512_add_pd(z20, z23);
        const __m512d z24 = _mm512_fmaddsub_pd(z10, _mm512_set1_pd(twp[18]), _mm512_mul_pd(_mm512_set1_pd(twp[19]), _mm512_permute_pd(z10, 0x55)));
        const __m512d z44 = _mm512_sub_pd(z19, z24);
        const __m512d z45 = _mm512_xor_pd(_mm512_permute_pd(z44, 0x55), _M_IM);
        const __m512d z33 = _mm512_add_pd(z19, z24);
        const __m512d z25 = _mm512_fmaddsub_pd(z11, _mm512_set1_pd(twp[20]), _mm512_mul_pd(_mm512_set1_pd(twp[21]), _mm512_permute_pd(z11, 0x55)));
        const __m512d z42 = _mm512_sub_pd(z18, z25);
        const __m512d z43 = _mm512_xor_pd(_mm512_permute_pd(z42, 0x55), _M_IM);
        const __m512d z32 = _mm512_add_pd(z18, z25);
        const __m512d z26 = _mm512_fmaddsub_pd(z12, _mm512_set1_pd(twp[22]), _mm512_mul_pd(_mm512_set1_pd(twp[23]), _mm512_permute_pd(z12, 0x55)));
        const __m512d z40 = _mm512_sub_pd(z17, z26);
        const __m512d z41 = _mm512_xor_pd(_mm512_permute_pd(z40, 0x55), _M_IM);
        const __m512d z31 = _mm512_add_pd(z17, z26);
        const __m512d z27 = _mm512_fmaddsub_pd(z13, _mm512_set1_pd(twp[24]), _mm512_mul_pd(_mm512_set1_pd(twp[25]), _mm512_permute_pd(z13, 0x55)));
        const __m512d z38 = _mm512_sub_pd(z16, z27);
        const __m512d z39 = _mm512_xor_pd(_mm512_permute_pd(z38, 0x55), _M_IM);
        const __m512d z30 = _mm512_add_pd(z16, z27);
        const __m512d z28 = _mm512_fmaddsub_pd(z14, _mm512_set1_pd(twp[26]), _mm512_mul_pd(_mm512_set1_pd(twp[27]), _mm512_permute_pd(z14, 0x55)));
        const __m512d z36 = _mm512_sub_pd(z15, z28);
        const __m512d z37 = _mm512_xor_pd(_mm512_permute_pd(z36, 0x55), _M_IM);
        const __m512d z29 = _mm512_add_pd(z15, z28);
        const __m512d z50 = _mm512_add_pd(z0, z29);
        const __m512d z51 = _mm512_add_pd(z50, z30);
        const __m512d z52 = _mm512_add_pd(z51, z31);
        const __m512d z53 = _mm512_add_pd(z52, z32);
        const __m512d z54 = _mm512_add_pd(z53, z33);
        const __m512d z55 = _mm512_add_pd(z54, z34);
        const __m512d z56 = _mm512_add_pd(z55, z35);
        _mm512_storeu_pd(&zout[2*((size_t)0*OLs + k)], z56);
        _mm512_storeu_pd(&S[0], z0);
        _mm512_storeu_pd(&S[8], z29);
        _mm512_storeu_pd(&S[16], z30);
        _mm512_storeu_pd(&S[24], z31);
        _mm512_storeu_pd(&S[32], z32);
        _mm512_storeu_pd(&S[40], z33);
        _mm512_storeu_pd(&S[48], z34);
        _mm512_storeu_pd(&S[56], z35);
        _mm512_storeu_pd(&S[64], z37);
        _mm512_storeu_pd(&S[72], z39);
        _mm512_storeu_pd(&S[80], z41);
        _mm512_storeu_pd(&S[88], z43);
        _mm512_storeu_pd(&S[96], z45);
        _mm512_storeu_pd(&S[104], z47);
        _mm512_storeu_pd(&S[112], z49);
        }
        { /* ODD PASS 2: output pairs m = 1..4, term loop over S[] */
        const __m512d x0 = _mm512_loadu_pd(&S[0]);
        __m512d p0 = x0;
        __m512d q0 = _mm512_set1_pd(0.0);
        __m512d p1 = x0;
        __m512d q1 = _mm512_set1_pd(0.0);
        __m512d p2 = x0;
        __m512d q2 = _mm512_set1_pd(0.0);
        __m512d p3 = x0;
        __m512d q3 = _mm512_set1_pd(0.0);
        for (int i = 0; i < 7; i++) {
            const __m512d sv = _mm512_loadu_pd(&S[8 * (1 + i)]);
            const __m512d rv = _mm512_loadu_pd(&S[8 * (8 + i)]);
            p0 = _mm512_fmadd_pd(_mm512_set1_pd(_ODDC_15[0][i]), sv, p0);
            q0 = _mm512_fmadd_pd(_mm512_set1_pd(_ODDS_15[0][i]), rv, q0);
            p1 = _mm512_fmadd_pd(_mm512_set1_pd(_ODDC_15[1][i]), sv, p1);
            q1 = _mm512_fmadd_pd(_mm512_set1_pd(_ODDS_15[1][i]), rv, q1);
            p2 = _mm512_fmadd_pd(_mm512_set1_pd(_ODDC_15[2][i]), sv, p2);
            q2 = _mm512_fmadd_pd(_mm512_set1_pd(_ODDS_15[2][i]), rv, q2);
            p3 = _mm512_fmadd_pd(_mm512_set1_pd(_ODDC_15[3][i]), sv, p3);
            q3 = _mm512_fmadd_pd(_mm512_set1_pd(_ODDS_15[3][i]), rv, q3);
        }
        const __m512d a0 = _mm512_add_pd(p0, q0);
        const __m512d b0 = _mm512_sub_pd(p0, q0);
        const __m512d oa0 = a0;
        _mm512_storeu_pd(&zout[2*((size_t)1*OLs + k)], oa0);
        const __m512d ob0 = b0;
        _mm512_storeu_pd(&zout[2*((size_t)14*OLs + k)], ob0);
        const __m512d a1 = _mm512_add_pd(p1, q1);
        const __m512d b1 = _mm512_sub_pd(p1, q1);
        const __m512d oa1 = a1;
        _mm512_storeu_pd(&zout[2*((size_t)2*OLs + k)], oa1);
        const __m512d ob1 = b1;
        _mm512_storeu_pd(&zout[2*((size_t)13*OLs + k)], ob1);
        const __m512d a2 = _mm512_add_pd(p2, q2);
        const __m512d b2 = _mm512_sub_pd(p2, q2);
        const __m512d oa2 = a2;
        _mm512_storeu_pd(&zout[2*((size_t)3*OLs + k)], oa2);
        const __m512d ob2 = b2;
        _mm512_storeu_pd(&zout[2*((size_t)12*OLs + k)], ob2);
        const __m512d a3 = _mm512_add_pd(p3, q3);
        const __m512d b3 = _mm512_sub_pd(p3, q3);
        const __m512d oa3 = a3;
        _mm512_storeu_pd(&zout[2*((size_t)4*OLs + k)], oa3);
        const __m512d ob3 = b3;
        _mm512_storeu_pd(&zout[2*((size_t)11*OLs + k)], ob3);
        }
        { /* ODD PASS 2: output pairs m = 5..7, term loop over S[] */
        const __m512d x0 = _mm512_loadu_pd(&S[0]);
        __m512d p0 = x0;
        __m512d q0 = _mm512_set1_pd(0.0);
        __m512d p1 = x0;
        __m512d q1 = _mm512_set1_pd(0.0);
        __m512d p2 = x0;
        __m512d q2 = _mm512_set1_pd(0.0);
        for (int i = 0; i < 7; i++) {
            const __m512d sv = _mm512_loadu_pd(&S[8 * (1 + i)]);
            const __m512d rv = _mm512_loadu_pd(&S[8 * (8 + i)]);
            p0 = _mm512_fmadd_pd(_mm512_set1_pd(_ODDC_15[4][i]), sv, p0);
            q0 = _mm512_fmadd_pd(_mm512_set1_pd(_ODDS_15[4][i]), rv, q0);
            p1 = _mm512_fmadd_pd(_mm512_set1_pd(_ODDC_15[5][i]), sv, p1);
            q1 = _mm512_fmadd_pd(_mm512_set1_pd(_ODDS_15[5][i]), rv, q1);
            p2 = _mm512_fmadd_pd(_mm512_set1_pd(_ODDC_15[6][i]), sv, p2);
            q2 = _mm512_fmadd_pd(_mm512_set1_pd(_ODDS_15[6][i]), rv, q2);
        }
        const __m512d a0 = _mm512_add_pd(p0, q0);
        const __m512d b0 = _mm512_sub_pd(p0, q0);
        const __m512d oa0 = a0;
        _mm512_storeu_pd(&zout[2*((size_t)5*OLs + k)], oa0);
        const __m512d ob0 = b0;
        _mm512_storeu_pd(&zout[2*((size_t)10*OLs + k)], ob0);
        const __m512d a1 = _mm512_add_pd(p1, q1);
        const __m512d b1 = _mm512_sub_pd(p1, q1);
        const __m512d oa1 = a1;
        _mm512_storeu_pd(&zout[2*((size_t)6*OLs + k)], oa1);
        const __m512d ob1 = b1;
        _mm512_storeu_pd(&zout[2*((size_t)9*OLs + k)], ob1);
        const __m512d a2 = _mm512_add_pd(p2, q2);
        const __m512d b2 = _mm512_sub_pd(p2, q2);
        const __m512d oa2 = a2;
        _mm512_storeu_pd(&zout[2*((size_t)7*OLs + k)], oa2);
        const __m512d ob2 = b2;
        _mm512_storeu_pd(&zout[2*((size_t)8*OLs + k)], ob2);
        }
    }
    if (count - k == 3) {  /* 3 leftover complex: ONE k-masked zmm pass (policy.h L10) */
        const __mmask8 _tm = (__mmask8)((1u << (2u * (unsigned)(count - k))) - 1u);
        const __m512d z0 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)0*Ls + k)]);
        const __m512d z1 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)1*Ls + k)]);
        const __m512d z3 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)2*Ls + k)]);
        const __m512d z5 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)3*Ls + k)]);
        const __m512d z7 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)4*Ls + k)]);
        const __m512d z9 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)5*Ls + k)]);
        const __m512d z11 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)6*Ls + k)]);
        const __m512d z13 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)7*Ls + k)]);
        const __m512d z15 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)8*Ls + k)]);
        const __m512d z17 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)9*Ls + k)]);
        const __m512d z19 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)10*Ls + k)]);
        const __m512d z21 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)11*Ls + k)]);
        const __m512d z23 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)12*Ls + k)]);
        const __m512d z25 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)13*Ls + k)]);
        const __m512d z27 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)14*Ls + k)]);
        const __m512d z2 = _mm512_fmaddsub_pd(z1, _mm512_set1_pd(twp[0]), _mm512_mul_pd(_mm512_set1_pd(twp[1]), _mm512_permute_pd(z1, 0x55)));
        const __m512d z4 = _mm512_fmaddsub_pd(z3, _mm512_set1_pd(twp[2]), _mm512_mul_pd(_mm512_set1_pd(twp[3]), _mm512_permute_pd(z3, 0x55)));
        const __m512d z6 = _mm512_fmaddsub_pd(z5, _mm512_set1_pd(twp[4]), _mm512_mul_pd(_mm512_set1_pd(twp[5]), _mm512_permute_pd(z5, 0x55)));
        const __m512d z8 = _mm512_fmaddsub_pd(z7, _mm512_set1_pd(twp[6]), _mm512_mul_pd(_mm512_set1_pd(twp[7]), _mm512_permute_pd(z7, 0x55)));
        const __m512d z10 = _mm512_fmaddsub_pd(z9, _mm512_set1_pd(twp[8]), _mm512_mul_pd(_mm512_set1_pd(twp[9]), _mm512_permute_pd(z9, 0x55)));
        const __m512d z12 = _mm512_fmaddsub_pd(z11, _mm512_set1_pd(twp[10]), _mm512_mul_pd(_mm512_set1_pd(twp[11]), _mm512_permute_pd(z11, 0x55)));
        const __m512d z14 = _mm512_fmaddsub_pd(z13, _mm512_set1_pd(twp[12]), _mm512_mul_pd(_mm512_set1_pd(twp[13]), _mm512_permute_pd(z13, 0x55)));
        const __m512d z16 = _mm512_fmaddsub_pd(z15, _mm512_set1_pd(twp[14]), _mm512_mul_pd(_mm512_set1_pd(twp[15]), _mm512_permute_pd(z15, 0x55)));
        const __m512d z48 = _mm512_sub_pd(z14, z16);
        const __m512d z35 = _mm512_add_pd(z14, z16);
        const __m512d z18 = _mm512_fmaddsub_pd(z17, _mm512_set1_pd(twp[16]), _mm512_mul_pd(_mm512_set1_pd(twp[17]), _mm512_permute_pd(z17, 0x55)));
        const __m512d z46 = _mm512_sub_pd(z12, z18);
        const __m512d z34 = _mm512_add_pd(z12, z18);
        const __m512d z20 = _mm512_fmaddsub_pd(z19, _mm512_set1_pd(twp[18]), _mm512_mul_pd(_mm512_set1_pd(twp[19]), _mm512_permute_pd(z19, 0x55)));
        const __m512d z44 = _mm512_sub_pd(z10, z20);
        const __m512d z33 = _mm512_add_pd(z10, z20);
        const __m512d z22 = _mm512_fmaddsub_pd(z21, _mm512_set1_pd(twp[20]), _mm512_mul_pd(_mm512_set1_pd(twp[21]), _mm512_permute_pd(z21, 0x55)));
        const __m512d z42 = _mm512_sub_pd(z8, z22);
        const __m512d z32 = _mm512_add_pd(z8, z22);
        const __m512d z24 = _mm512_fmaddsub_pd(z23, _mm512_set1_pd(twp[22]), _mm512_mul_pd(_mm512_set1_pd(twp[23]), _mm512_permute_pd(z23, 0x55)));
        const __m512d z40 = _mm512_sub_pd(z6, z24);
        const __m512d z31 = _mm512_add_pd(z6, z24);
        const __m512d z26 = _mm512_fmaddsub_pd(z25, _mm512_set1_pd(twp[24]), _mm512_mul_pd(_mm512_set1_pd(twp[25]), _mm512_permute_pd(z25, 0x55)));
        const __m512d z38 = _mm512_sub_pd(z4, z26);
        const __m512d z30 = _mm512_add_pd(z4, z26);
        const __m512d z28 = _mm512_fmaddsub_pd(z27, _mm512_set1_pd(twp[26]), _mm512_mul_pd(_mm512_set1_pd(twp[27]), _mm512_permute_pd(z27, 0x55)));
        const __m512d z36 = _mm512_sub_pd(z2, z28);
        const __m512d z29 = _mm512_add_pd(z2, z28);
        const __m512d z37 = _mm512_xor_pd(_mm512_permute_pd(z36, 0x55), _M_IM);
        const __m512d z57 = _mm512_fmadd_pd(_mm512_set1_pd(0.91354545764260087), z29, z0);
        const __m512d z58 = _mm512_mul_pd(_ZW38_c, z37);
        const __m512d z73 = _mm512_fmadd_pd(_mm512_set1_pd(0.66913060635885824), z29, z0);
        const __m512d z74 = _mm512_mul_pd(_ZW39_c, z37);
        const __m512d z89 = _mm512_fmadd_pd(_mm512_set1_pd(0.30901699437494745), z29, z0);
        const __m512d z104 = _mm512_fnmadd_pd(_mm512_set1_pd(0.10452846326765333), z29, z0);
        const __m512d z105 = _mm512_mul_pd(_ZW40_c, z37);
        const __m512d z120 = _mm512_fnmadd_pd(_mm512_set1_pd(0.49999999999999978), z29, z0);
        const __m512d z134 = _mm512_fnmadd_pd(_mm512_set1_pd(0.80901699437494734), z29, z0);
        const __m512d z149 = _mm512_fnmadd_pd(_mm512_set1_pd(0.97814760073380569), z29, z0);
        const __m512d z150 = _mm512_mul_pd(_ZW41_c, z37);
        const __m512d z50 = _mm512_add_pd(z0, z29);
        const __m512d z90 = _mm512_mul_pd(_ZW42_c, z37);
        const __m512d z135 = _mm512_mul_pd(_ZW43_c, z37);
        const __m512d z59 = _mm512_fmadd_pd(_mm512_set1_pd(0.66913060635885824), z30, z57);
        const __m512d z60 = _mm512_fnmadd_pd(_ZW44_s, _mm512_permute_pd(z38, 0x55), z58);
        const __m512d z75 = _mm512_fnmadd_pd(_mm512_set1_pd(0.10452846326765333), z30, z73);
        const __m512d z76 = _mm512_fnmadd_pd(_ZW45_s, _mm512_permute_pd(z38, 0x55), z74);
        const __m512d z91 = _mm512_fnmadd_pd(_mm512_set1_pd(0.80901699437494734), z30, z89);
        const __m512d z106 = _mm512_fnmadd_pd(_mm512_set1_pd(0.97814760073380569), z30, z104);
        const __m512d z107 = _mm512_fmadd_pd(_ZW46_s, _mm512_permute_pd(z38, 0x55), z105);
        const __m512d z122 = _mm512_fnmadd_pd(_mm512_set1_pd(0.50000000000000044), z30, z120);
        const __m512d z136 = _mm512_fmadd_pd(_mm512_set1_pd(0.30901699437494723), z30, z134);
        const __m512d z151 = _mm512_fmadd_pd(_mm512_set1_pd(0.91354545764260098), z30, z149);
        const __m512d z152 = _mm512_fmadd_pd(_ZW47_s, _mm512_permute_pd(z38, 0x55), z150);
        const __m512d z121 = _mm512_mul_pd(_ZW48_c, z37);
        const __m512d z51 = _mm512_add_pd(z50, z30);
        const __m512d z61 = _mm512_fmadd_pd(_mm512_set1_pd(0.30901699437494745), z31, z59);
        const __m512d z62 = _mm512_fnmadd_pd(_ZW49_s, _mm512_permute_pd(z40, 0x55), z60);
        const __m512d z77 = _mm512_fnmadd_pd(_mm512_set1_pd(0.80901699437494734), z31, z75);
        const __m512d z78 = _mm512_fnmadd_pd(_ZW50_s, _mm512_permute_pd(z40, 0x55), z76);
        const __m512d z92 = _mm512_fnmadd_pd(_ZW50_s, _mm512_permute_pd(z38, 0x55), z90);
        const __m512d z93 = _mm512_fnmadd_pd(_mm512_set1_pd(0.80901699437494756), z31, z91);
        const __m512d z108 = _mm512_fmadd_pd(_mm512_set1_pd(0.30901699437494723), z31, z106);
        const __m512d z109 = _mm512_fmadd_pd(_ZW51_s, _mm512_permute_pd(z40, 0x55), z107);
        const __m512d z124 = _mm512_add_pd(z122, z31);
        const __m512d z137 = _mm512_fmadd_pd(_ZW51_s, _mm512_permute_pd(z38, 0x55), z135);
        const __m512d z138 = _mm512_fmadd_pd(_mm512_set1_pd(0.30901699437494745), z31, z136);
        const __m512d z153 = _mm512_fnmadd_pd(_mm512_set1_pd(0.80901699437494734), z31, z151);
        const __m512d z154 = _mm512_fnmadd_pd(_ZW50_s, _mm512_permute_pd(z40, 0x55), z152);
        const __m512d z52 = _mm512_add_pd(z51, z31);
        const __m512d z63 = _mm512_fnmadd_pd(_mm512_set1_pd(0.10452846326765333), z32, z61);
        const __m512d z64 = _mm512_fnmadd_pd(_ZW45_s, _mm512_permute_pd(z42, 0x55), z62);
        const __m512d z79 = _mm512_fnmadd_pd(_mm512_set1_pd(0.97814760073380569), z32, z77);
        const __m512d z80 = _mm512_fmadd_pd(_ZW46_s, _mm512_permute_pd(z42, 0x55), z78);
        const __m512d z94 = _mm512_fmadd_pd(_ZW52_s, _mm512_permute_pd(z40, 0x55), z92);
        const __m512d z95 = _mm512_fmadd_pd(_mm512_set1_pd(0.30901699437494723), z32, z93);
        const __m512d z110 = _mm512_fmadd_pd(_mm512_set1_pd(0.91354545764260087), z32, z108);
        const __m512d z111 = _mm512_fnmadd_pd(_ZW47_s, _mm512_permute_pd(z42, 0x55), z109);
        const __m512d z123 = _mm512_fmadd_pd(_ZW53_s, _mm512_permute_pd(z38, 0x55), z121);
        const __m512d z125 = _mm512_fnmadd_pd(_mm512_set1_pd(0.49999999999999978), z32, z124);
        const __m512d z139 = _mm512_fnmadd_pd(_ZW49_s, _mm512_permute_pd(z40, 0x55), z137);
        const __m512d z140 = _mm512_fnmadd_pd(_mm512_set1_pd(0.80901699437494756), z32, z138);
        const __m512d z155 = _mm512_fmadd_pd(_mm512_set1_pd(0.66913060635885846), z32, z153);
        const __m512d z156 = _mm512_fmadd_pd(_ZW54_s, _mm512_permute_pd(z42, 0x55), z154);
        const __m512d z53 = _mm512_add_pd(z52, z32);
        const __m512d z65 = _mm512_fnmadd_pd(_mm512_set1_pd(0.49999999999999978), z33, z63);
        const __m512d z66 = _mm512_fnmadd_pd(_ZW55_s, _mm512_permute_pd(z44, 0x55), z64);
        const __m512d z81 = _mm512_fnmadd_pd(_mm512_set1_pd(0.50000000000000044), z33, z79);
        const __m512d z82 = _mm512_fmadd_pd(_ZW53_s, _mm512_permute_pd(z44, 0x55), z80);
        const __m512d z96 = _mm512_fmadd_pd(_ZW51_s, _mm512_permute_pd(z42, 0x55), z94);
        const __m512d z97 = _mm512_add_pd(z95, z33);
        const __m512d z112 = _mm512_fnmadd_pd(_mm512_set1_pd(0.49999999999999978), z33, z110);
        const __m512d z113 = _mm512_fnmadd_pd(_ZW55_s, _mm512_permute_pd(z44, 0x55), z111);
        const __m512d z126 = _mm512_fnmadd_pd(_ZW55_s, _mm512_permute_pd(z42, 0x55), z123);
        const __m512d z127 = _mm512_fnmadd_pd(_mm512_set1_pd(0.50000000000000044), z33, z125);
        const __m512d z141 = _mm512_fmadd_pd(_ZW52_s, _mm512_permute_pd(z42, 0x55), z139);
        const __m512d z142 = _mm512_add_pd(z140, z33);
        const __m512d z157 = _mm512_fnmadd_pd(_mm512_set1_pd(0.49999999999999978), z33, z155);
        const __m512d z158 = _mm512_fnmadd_pd(_ZW55_s, _mm512_permute_pd(z44, 0x55), z156);
        const __m512d z54 = _mm512_add_pd(z53, z33);
        const __m512d z67 = _mm512_fnmadd_pd(_mm512_set1_pd(0.80901699437494734), z34, z65);
        const __m512d z68 = _mm512_fnmadd_pd(_ZW50_s, _mm512_permute_pd(z46, 0x55), z66);
        const __m512d z83 = _mm512_fmadd_pd(_mm512_set1_pd(0.30901699437494723), z34, z81);
        const __m512d z84 = _mm512_fmadd_pd(_ZW51_s, _mm512_permute_pd(z46, 0x55), z82);
        const __m512d z98 = _mm512_fmadd_pd(_mm512_set1_pd(0.30901699437494745), z34, z97);
        const __m512d z99 = _mm512_fnmadd_pd(_ZW49_s, _mm512_permute_pd(z46, 0x55), z96);
        const __m512d z114 = _mm512_fnmadd_pd(_mm512_set1_pd(0.80901699437494756), z34, z112);
        const __m512d z115 = _mm512_fmadd_pd(_ZW52_s, _mm512_permute_pd(z46, 0x55), z113);
        const __m512d z128 = _mm512_fmadd_pd(_ZW53_s, _mm512_permute_pd(z44, 0x55), z126);
        const __m512d z129 = _mm512_add_pd(z127, z34);
        const __m512d z143 = _mm512_fnmadd_pd(_mm512_set1_pd(0.80901699437494734), z34, z142);
        const __m512d z144 = _mm512_fnmadd_pd(_ZW50_s, _mm512_permute_pd(z46, 0x55), z141);
        const __m512d z159 = _mm512_fmadd_pd(_mm512_set1_pd(0.30901699437494723), z34, z157);
        const __m512d z160 = _mm512_fmadd_pd(_ZW51_s, _mm512_permute_pd(z46, 0x55), z158);
        const __m512d z55 = _mm512_add_pd(z54, z34);
        const __m512d z56 = _mm512_add_pd(z55, z35);
        const __m512d z69 = _mm512_fnmadd_pd(_mm512_set1_pd(0.97814760073380569), z35, z67);
        const __m512d z70 = _mm512_fnmadd_pd(_ZW56_s, _mm512_permute_pd(z48, 0x55), z68);
        const __m512d z71 = _mm512_sub_pd(z69, z70);
        const __m512d z72 = _mm512_add_pd(z69, z70);
        const __m512d z85 = _mm512_fmadd_pd(_mm512_set1_pd(0.91354545764260098), z35, z83);
        const __m512d z86 = _mm512_fmadd_pd(_ZW47_s, _mm512_permute_pd(z48, 0x55), z84);
        const __m512d z87 = _mm512_sub_pd(z85, z86);
        const __m512d z88 = _mm512_add_pd(z85, z86);
        const __m512d z100 = _mm512_fnmadd_pd(_mm512_set1_pd(0.80901699437494734), z35, z98);
        const __m512d z101 = _mm512_fnmadd_pd(_ZW50_s, _mm512_permute_pd(z48, 0x55), z99);
        const __m512d z102 = _mm512_sub_pd(z100, z101);
        const __m512d z103 = _mm512_add_pd(z100, z101);
        const __m512d z116 = _mm512_fmadd_pd(_mm512_set1_pd(0.66913060635885846), z35, z114);
        const __m512d z117 = _mm512_fmadd_pd(_ZW54_s, _mm512_permute_pd(z48, 0x55), z115);
        const __m512d z118 = _mm512_sub_pd(z116, z117);
        const __m512d z119 = _mm512_add_pd(z116, z117);
        const __m512d z130 = _mm512_fnmadd_pd(_mm512_set1_pd(0.49999999999999978), z35, z129);
        const __m512d z131 = _mm512_fnmadd_pd(_ZW55_s, _mm512_permute_pd(z48, 0x55), z128);
        const __m512d z132 = _mm512_sub_pd(z130, z131);
        const __m512d z133 = _mm512_add_pd(z130, z131);
        const __m512d z145 = _mm512_fmadd_pd(_mm512_set1_pd(0.30901699437494723), z35, z143);
        const __m512d z146 = _mm512_fmadd_pd(_ZW51_s, _mm512_permute_pd(z48, 0x55), z144);
        const __m512d z147 = _mm512_sub_pd(z145, z146);
        const __m512d z148 = _mm512_add_pd(z145, z146);
        const __m512d z161 = _mm512_fnmadd_pd(_mm512_set1_pd(0.10452846326765333), z35, z159);
        const __m512d z162 = _mm512_fnmadd_pd(_ZW45_s, _mm512_permute_pd(z48, 0x55), z160);
        const __m512d z163 = _mm512_sub_pd(z161, z162);
        const __m512d z164 = _mm512_add_pd(z161, z162);
        _mm512_mask_storeu_pd(&zout[2*((size_t)0*OLs + k)], _tm, z56);
        _mm512_mask_storeu_pd(&zout[2*((size_t)1*OLs + k)], _tm, z72);
        _mm512_mask_storeu_pd(&zout[2*((size_t)2*OLs + k)], _tm, z88);
        _mm512_mask_storeu_pd(&zout[2*((size_t)3*OLs + k)], _tm, z103);
        _mm512_mask_storeu_pd(&zout[2*((size_t)4*OLs + k)], _tm, z119);
        _mm512_mask_storeu_pd(&zout[2*((size_t)5*OLs + k)], _tm, z133);
        _mm512_mask_storeu_pd(&zout[2*((size_t)6*OLs + k)], _tm, z148);
        _mm512_mask_storeu_pd(&zout[2*((size_t)7*OLs + k)], _tm, z164);
        _mm512_mask_storeu_pd(&zout[2*((size_t)8*OLs + k)], _tm, z163);
        _mm512_mask_storeu_pd(&zout[2*((size_t)9*OLs + k)], _tm, z147);
        _mm512_mask_storeu_pd(&zout[2*((size_t)10*OLs + k)], _tm, z132);
        _mm512_mask_storeu_pd(&zout[2*((size_t)11*OLs + k)], _tm, z118);
        _mm512_mask_storeu_pd(&zout[2*((size_t)12*OLs + k)], _tm, z102);
        _mm512_mask_storeu_pd(&zout[2*((size_t)13*OLs + k)], _tm, z87);
        _mm512_mask_storeu_pd(&zout[2*((size_t)14*OLs + k)], _tm, z71);
        k = count;
    }
    if (k + 2 <= count) {  /* ladder: ymm pass, 2 complex */
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m256d z3 = _mm256_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m256d z5 = _mm256_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m256d z7 = _mm256_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m256d z9 = _mm256_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m256d z11 = _mm256_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m256d z13 = _mm256_loadu_pd(&zin[2*((size_t)7*Ls + k)]);
        const __m256d z15 = _mm256_loadu_pd(&zin[2*((size_t)8*Ls + k)]);
        const __m256d z17 = _mm256_loadu_pd(&zin[2*((size_t)9*Ls + k)]);
        const __m256d z19 = _mm256_loadu_pd(&zin[2*((size_t)10*Ls + k)]);
        const __m256d z21 = _mm256_loadu_pd(&zin[2*((size_t)11*Ls + k)]);
        const __m256d z23 = _mm256_loadu_pd(&zin[2*((size_t)12*Ls + k)]);
        const __m256d z25 = _mm256_loadu_pd(&zin[2*((size_t)13*Ls + k)]);
        const __m256d z27 = _mm256_loadu_pd(&zin[2*((size_t)14*Ls + k)]);
        const __m256d z2 = _mm256_fmaddsub_pd(z1, _mm256_set1_pd(twp[0]), _mm256_mul_pd(_mm256_set1_pd(twp[1]), _mm256_permute_pd(z1, 0x5)));
        const __m256d z4 = _mm256_fmaddsub_pd(z3, _mm256_set1_pd(twp[2]), _mm256_mul_pd(_mm256_set1_pd(twp[3]), _mm256_permute_pd(z3, 0x5)));
        const __m256d z6 = _mm256_fmaddsub_pd(z5, _mm256_set1_pd(twp[4]), _mm256_mul_pd(_mm256_set1_pd(twp[5]), _mm256_permute_pd(z5, 0x5)));
        const __m256d z8 = _mm256_fmaddsub_pd(z7, _mm256_set1_pd(twp[6]), _mm256_mul_pd(_mm256_set1_pd(twp[7]), _mm256_permute_pd(z7, 0x5)));
        const __m256d z10 = _mm256_fmaddsub_pd(z9, _mm256_set1_pd(twp[8]), _mm256_mul_pd(_mm256_set1_pd(twp[9]), _mm256_permute_pd(z9, 0x5)));
        const __m256d z12 = _mm256_fmaddsub_pd(z11, _mm256_set1_pd(twp[10]), _mm256_mul_pd(_mm256_set1_pd(twp[11]), _mm256_permute_pd(z11, 0x5)));
        const __m256d z14 = _mm256_fmaddsub_pd(z13, _mm256_set1_pd(twp[12]), _mm256_mul_pd(_mm256_set1_pd(twp[13]), _mm256_permute_pd(z13, 0x5)));
        const __m256d z16 = _mm256_fmaddsub_pd(z15, _mm256_set1_pd(twp[14]), _mm256_mul_pd(_mm256_set1_pd(twp[15]), _mm256_permute_pd(z15, 0x5)));
        const __m256d z48 = _mm256_sub_pd(z14, z16);
        const __m256d z35 = _mm256_add_pd(z14, z16);
        const __m256d z18 = _mm256_fmaddsub_pd(z17, _mm256_set1_pd(twp[16]), _mm256_mul_pd(_mm256_set1_pd(twp[17]), _mm256_permute_pd(z17, 0x5)));
        const __m256d z46 = _mm256_sub_pd(z12, z18);
        const __m256d z34 = _mm256_add_pd(z12, z18);
        const __m256d z20 = _mm256_fmaddsub_pd(z19, _mm256_set1_pd(twp[18]), _mm256_mul_pd(_mm256_set1_pd(twp[19]), _mm256_permute_pd(z19, 0x5)));
        const __m256d z44 = _mm256_sub_pd(z10, z20);
        const __m256d z33 = _mm256_add_pd(z10, z20);
        const __m256d z22 = _mm256_fmaddsub_pd(z21, _mm256_set1_pd(twp[20]), _mm256_mul_pd(_mm256_set1_pd(twp[21]), _mm256_permute_pd(z21, 0x5)));
        const __m256d z42 = _mm256_sub_pd(z8, z22);
        const __m256d z32 = _mm256_add_pd(z8, z22);
        const __m256d z24 = _mm256_fmaddsub_pd(z23, _mm256_set1_pd(twp[22]), _mm256_mul_pd(_mm256_set1_pd(twp[23]), _mm256_permute_pd(z23, 0x5)));
        const __m256d z40 = _mm256_sub_pd(z6, z24);
        const __m256d z31 = _mm256_add_pd(z6, z24);
        const __m256d z26 = _mm256_fmaddsub_pd(z25, _mm256_set1_pd(twp[24]), _mm256_mul_pd(_mm256_set1_pd(twp[25]), _mm256_permute_pd(z25, 0x5)));
        const __m256d z38 = _mm256_sub_pd(z4, z26);
        const __m256d z30 = _mm256_add_pd(z4, z26);
        const __m256d z28 = _mm256_fmaddsub_pd(z27, _mm256_set1_pd(twp[26]), _mm256_mul_pd(_mm256_set1_pd(twp[27]), _mm256_permute_pd(z27, 0x5)));
        const __m256d z36 = _mm256_sub_pd(z2, z28);
        const __m256d z29 = _mm256_add_pd(z2, z28);
        const __m256d z37 = _mm256_xor_pd(_mm256_permute_pd(z36, 0x5), _M_IM_y);
        const __m256d z57 = _mm256_fmadd_pd(_mm256_set1_pd(0.91354545764260087), z29, z0);
        const __m256d z58 = _mm256_mul_pd(_ZW0_c, z37);
        const __m256d z73 = _mm256_fmadd_pd(_mm256_set1_pd(0.66913060635885824), z29, z0);
        const __m256d z74 = _mm256_mul_pd(_ZW1_c, z37);
        const __m256d z89 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494745), z29, z0);
        const __m256d z104 = _mm256_fnmadd_pd(_mm256_set1_pd(0.10452846326765333), z29, z0);
        const __m256d z105 = _mm256_mul_pd(_ZW2_c, z37);
        const __m256d z120 = _mm256_fnmadd_pd(_mm256_set1_pd(0.49999999999999978), z29, z0);
        const __m256d z134 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494734), z29, z0);
        const __m256d z149 = _mm256_fnmadd_pd(_mm256_set1_pd(0.97814760073380569), z29, z0);
        const __m256d z150 = _mm256_mul_pd(_ZW3_c, z37);
        const __m256d z50 = _mm256_add_pd(z0, z29);
        const __m256d z90 = _mm256_mul_pd(_ZW4_c, z37);
        const __m256d z135 = _mm256_mul_pd(_ZW5_c, z37);
        const __m256d z59 = _mm256_fmadd_pd(_mm256_set1_pd(0.66913060635885824), z30, z57);
        const __m256d z60 = _mm256_fnmadd_pd(_ZW6_s, _mm256_permute_pd(z38, 0x5), z58);
        const __m256d z75 = _mm256_fnmadd_pd(_mm256_set1_pd(0.10452846326765333), z30, z73);
        const __m256d z76 = _mm256_fnmadd_pd(_ZW7_s, _mm256_permute_pd(z38, 0x5), z74);
        const __m256d z91 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494734), z30, z89);
        const __m256d z106 = _mm256_fnmadd_pd(_mm256_set1_pd(0.97814760073380569), z30, z104);
        const __m256d z107 = _mm256_fmadd_pd(_ZW8_s, _mm256_permute_pd(z38, 0x5), z105);
        const __m256d z122 = _mm256_fnmadd_pd(_mm256_set1_pd(0.50000000000000044), z30, z120);
        const __m256d z136 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494723), z30, z134);
        const __m256d z151 = _mm256_fmadd_pd(_mm256_set1_pd(0.91354545764260098), z30, z149);
        const __m256d z152 = _mm256_fmadd_pd(_ZW9_s, _mm256_permute_pd(z38, 0x5), z150);
        const __m256d z121 = _mm256_mul_pd(_ZW10_c, z37);
        const __m256d z51 = _mm256_add_pd(z50, z30);
        const __m256d z61 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494745), z31, z59);
        const __m256d z62 = _mm256_fnmadd_pd(_ZW11_s, _mm256_permute_pd(z40, 0x5), z60);
        const __m256d z77 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494734), z31, z75);
        const __m256d z78 = _mm256_fnmadd_pd(_ZW12_s, _mm256_permute_pd(z40, 0x5), z76);
        const __m256d z92 = _mm256_fnmadd_pd(_ZW12_s, _mm256_permute_pd(z38, 0x5), z90);
        const __m256d z93 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494756), z31, z91);
        const __m256d z108 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494723), z31, z106);
        const __m256d z109 = _mm256_fmadd_pd(_ZW13_s, _mm256_permute_pd(z40, 0x5), z107);
        const __m256d z124 = _mm256_add_pd(z122, z31);
        const __m256d z137 = _mm256_fmadd_pd(_ZW13_s, _mm256_permute_pd(z38, 0x5), z135);
        const __m256d z138 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494745), z31, z136);
        const __m256d z153 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494734), z31, z151);
        const __m256d z154 = _mm256_fnmadd_pd(_ZW12_s, _mm256_permute_pd(z40, 0x5), z152);
        const __m256d z52 = _mm256_add_pd(z51, z31);
        const __m256d z63 = _mm256_fnmadd_pd(_mm256_set1_pd(0.10452846326765333), z32, z61);
        const __m256d z64 = _mm256_fnmadd_pd(_ZW7_s, _mm256_permute_pd(z42, 0x5), z62);
        const __m256d z79 = _mm256_fnmadd_pd(_mm256_set1_pd(0.97814760073380569), z32, z77);
        const __m256d z80 = _mm256_fmadd_pd(_ZW8_s, _mm256_permute_pd(z42, 0x5), z78);
        const __m256d z94 = _mm256_fmadd_pd(_ZW14_s, _mm256_permute_pd(z40, 0x5), z92);
        const __m256d z95 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494723), z32, z93);
        const __m256d z110 = _mm256_fmadd_pd(_mm256_set1_pd(0.91354545764260087), z32, z108);
        const __m256d z111 = _mm256_fnmadd_pd(_ZW9_s, _mm256_permute_pd(z42, 0x5), z109);
        const __m256d z123 = _mm256_fmadd_pd(_ZW15_s, _mm256_permute_pd(z38, 0x5), z121);
        const __m256d z125 = _mm256_fnmadd_pd(_mm256_set1_pd(0.49999999999999978), z32, z124);
        const __m256d z139 = _mm256_fnmadd_pd(_ZW11_s, _mm256_permute_pd(z40, 0x5), z137);
        const __m256d z140 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494756), z32, z138);
        const __m256d z155 = _mm256_fmadd_pd(_mm256_set1_pd(0.66913060635885846), z32, z153);
        const __m256d z156 = _mm256_fmadd_pd(_ZW16_s, _mm256_permute_pd(z42, 0x5), z154);
        const __m256d z53 = _mm256_add_pd(z52, z32);
        const __m256d z65 = _mm256_fnmadd_pd(_mm256_set1_pd(0.49999999999999978), z33, z63);
        const __m256d z66 = _mm256_fnmadd_pd(_ZW17_s, _mm256_permute_pd(z44, 0x5), z64);
        const __m256d z81 = _mm256_fnmadd_pd(_mm256_set1_pd(0.50000000000000044), z33, z79);
        const __m256d z82 = _mm256_fmadd_pd(_ZW15_s, _mm256_permute_pd(z44, 0x5), z80);
        const __m256d z96 = _mm256_fmadd_pd(_ZW13_s, _mm256_permute_pd(z42, 0x5), z94);
        const __m256d z97 = _mm256_add_pd(z95, z33);
        const __m256d z112 = _mm256_fnmadd_pd(_mm256_set1_pd(0.49999999999999978), z33, z110);
        const __m256d z113 = _mm256_fnmadd_pd(_ZW17_s, _mm256_permute_pd(z44, 0x5), z111);
        const __m256d z126 = _mm256_fnmadd_pd(_ZW17_s, _mm256_permute_pd(z42, 0x5), z123);
        const __m256d z127 = _mm256_fnmadd_pd(_mm256_set1_pd(0.50000000000000044), z33, z125);
        const __m256d z141 = _mm256_fmadd_pd(_ZW14_s, _mm256_permute_pd(z42, 0x5), z139);
        const __m256d z142 = _mm256_add_pd(z140, z33);
        const __m256d z157 = _mm256_fnmadd_pd(_mm256_set1_pd(0.49999999999999978), z33, z155);
        const __m256d z158 = _mm256_fnmadd_pd(_ZW17_s, _mm256_permute_pd(z44, 0x5), z156);
        const __m256d z54 = _mm256_add_pd(z53, z33);
        const __m256d z67 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494734), z34, z65);
        const __m256d z68 = _mm256_fnmadd_pd(_ZW12_s, _mm256_permute_pd(z46, 0x5), z66);
        const __m256d z83 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494723), z34, z81);
        const __m256d z84 = _mm256_fmadd_pd(_ZW13_s, _mm256_permute_pd(z46, 0x5), z82);
        const __m256d z98 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494745), z34, z97);
        const __m256d z99 = _mm256_fnmadd_pd(_ZW11_s, _mm256_permute_pd(z46, 0x5), z96);
        const __m256d z114 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494756), z34, z112);
        const __m256d z115 = _mm256_fmadd_pd(_ZW14_s, _mm256_permute_pd(z46, 0x5), z113);
        const __m256d z128 = _mm256_fmadd_pd(_ZW15_s, _mm256_permute_pd(z44, 0x5), z126);
        const __m256d z129 = _mm256_add_pd(z127, z34);
        const __m256d z143 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494734), z34, z142);
        const __m256d z144 = _mm256_fnmadd_pd(_ZW12_s, _mm256_permute_pd(z46, 0x5), z141);
        const __m256d z159 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494723), z34, z157);
        const __m256d z160 = _mm256_fmadd_pd(_ZW13_s, _mm256_permute_pd(z46, 0x5), z158);
        const __m256d z55 = _mm256_add_pd(z54, z34);
        const __m256d z56 = _mm256_add_pd(z55, z35);
        const __m256d z69 = _mm256_fnmadd_pd(_mm256_set1_pd(0.97814760073380569), z35, z67);
        const __m256d z70 = _mm256_fnmadd_pd(_ZW18_s, _mm256_permute_pd(z48, 0x5), z68);
        const __m256d z71 = _mm256_sub_pd(z69, z70);
        const __m256d z72 = _mm256_add_pd(z69, z70);
        const __m256d z85 = _mm256_fmadd_pd(_mm256_set1_pd(0.91354545764260098), z35, z83);
        const __m256d z86 = _mm256_fmadd_pd(_ZW9_s, _mm256_permute_pd(z48, 0x5), z84);
        const __m256d z87 = _mm256_sub_pd(z85, z86);
        const __m256d z88 = _mm256_add_pd(z85, z86);
        const __m256d z100 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494734), z35, z98);
        const __m256d z101 = _mm256_fnmadd_pd(_ZW12_s, _mm256_permute_pd(z48, 0x5), z99);
        const __m256d z102 = _mm256_sub_pd(z100, z101);
        const __m256d z103 = _mm256_add_pd(z100, z101);
        const __m256d z116 = _mm256_fmadd_pd(_mm256_set1_pd(0.66913060635885846), z35, z114);
        const __m256d z117 = _mm256_fmadd_pd(_ZW16_s, _mm256_permute_pd(z48, 0x5), z115);
        const __m256d z118 = _mm256_sub_pd(z116, z117);
        const __m256d z119 = _mm256_add_pd(z116, z117);
        const __m256d z130 = _mm256_fnmadd_pd(_mm256_set1_pd(0.49999999999999978), z35, z129);
        const __m256d z131 = _mm256_fnmadd_pd(_ZW17_s, _mm256_permute_pd(z48, 0x5), z128);
        const __m256d z132 = _mm256_sub_pd(z130, z131);
        const __m256d z133 = _mm256_add_pd(z130, z131);
        const __m256d z145 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494723), z35, z143);
        const __m256d z146 = _mm256_fmadd_pd(_ZW13_s, _mm256_permute_pd(z48, 0x5), z144);
        const __m256d z147 = _mm256_sub_pd(z145, z146);
        const __m256d z148 = _mm256_add_pd(z145, z146);
        const __m256d z161 = _mm256_fnmadd_pd(_mm256_set1_pd(0.10452846326765333), z35, z159);
        const __m256d z162 = _mm256_fnmadd_pd(_ZW7_s, _mm256_permute_pd(z48, 0x5), z160);
        const __m256d z163 = _mm256_sub_pd(z161, z162);
        const __m256d z164 = _mm256_add_pd(z161, z162);
        _mm256_storeu_pd(&zout[2*((size_t)0*OLs + k)], z56);
        _mm256_storeu_pd(&zout[2*((size_t)1*OLs + k)], z72);
        _mm256_storeu_pd(&zout[2*((size_t)2*OLs + k)], z88);
        _mm256_storeu_pd(&zout[2*((size_t)3*OLs + k)], z103);
        _mm256_storeu_pd(&zout[2*((size_t)4*OLs + k)], z119);
        _mm256_storeu_pd(&zout[2*((size_t)5*OLs + k)], z133);
        _mm256_storeu_pd(&zout[2*((size_t)6*OLs + k)], z148);
        _mm256_storeu_pd(&zout[2*((size_t)7*OLs + k)], z164);
        _mm256_storeu_pd(&zout[2*((size_t)8*OLs + k)], z163);
        _mm256_storeu_pd(&zout[2*((size_t)9*OLs + k)], z147);
        _mm256_storeu_pd(&zout[2*((size_t)10*OLs + k)], z132);
        _mm256_storeu_pd(&zout[2*((size_t)11*OLs + k)], z118);
        _mm256_storeu_pd(&zout[2*((size_t)12*OLs + k)], z102);
        _mm256_storeu_pd(&zout[2*((size_t)13*OLs + k)], z87);
        _mm256_storeu_pd(&zout[2*((size_t)14*OLs + k)], z71);
        k += 2;
    }
    if (k < count) {  /* ladder: xmm pass, 1 complex */
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m128d z1 = _mm_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m128d z3 = _mm_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m128d z5 = _mm_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m128d z7 = _mm_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m128d z9 = _mm_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m128d z11 = _mm_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m128d z13 = _mm_loadu_pd(&zin[2*((size_t)7*Ls + k)]);
        const __m128d z15 = _mm_loadu_pd(&zin[2*((size_t)8*Ls + k)]);
        const __m128d z17 = _mm_loadu_pd(&zin[2*((size_t)9*Ls + k)]);
        const __m128d z19 = _mm_loadu_pd(&zin[2*((size_t)10*Ls + k)]);
        const __m128d z21 = _mm_loadu_pd(&zin[2*((size_t)11*Ls + k)]);
        const __m128d z23 = _mm_loadu_pd(&zin[2*((size_t)12*Ls + k)]);
        const __m128d z25 = _mm_loadu_pd(&zin[2*((size_t)13*Ls + k)]);
        const __m128d z27 = _mm_loadu_pd(&zin[2*((size_t)14*Ls + k)]);
        const __m128d z2 = _mm_fmaddsub_pd(z1, _mm_set1_pd(twp[0]), _mm_mul_pd(_mm_set1_pd(twp[1]), _mm_permute_pd(z1, 0x1)));
        const __m128d z4 = _mm_fmaddsub_pd(z3, _mm_set1_pd(twp[2]), _mm_mul_pd(_mm_set1_pd(twp[3]), _mm_permute_pd(z3, 0x1)));
        const __m128d z6 = _mm_fmaddsub_pd(z5, _mm_set1_pd(twp[4]), _mm_mul_pd(_mm_set1_pd(twp[5]), _mm_permute_pd(z5, 0x1)));
        const __m128d z8 = _mm_fmaddsub_pd(z7, _mm_set1_pd(twp[6]), _mm_mul_pd(_mm_set1_pd(twp[7]), _mm_permute_pd(z7, 0x1)));
        const __m128d z10 = _mm_fmaddsub_pd(z9, _mm_set1_pd(twp[8]), _mm_mul_pd(_mm_set1_pd(twp[9]), _mm_permute_pd(z9, 0x1)));
        const __m128d z12 = _mm_fmaddsub_pd(z11, _mm_set1_pd(twp[10]), _mm_mul_pd(_mm_set1_pd(twp[11]), _mm_permute_pd(z11, 0x1)));
        const __m128d z14 = _mm_fmaddsub_pd(z13, _mm_set1_pd(twp[12]), _mm_mul_pd(_mm_set1_pd(twp[13]), _mm_permute_pd(z13, 0x1)));
        const __m128d z16 = _mm_fmaddsub_pd(z15, _mm_set1_pd(twp[14]), _mm_mul_pd(_mm_set1_pd(twp[15]), _mm_permute_pd(z15, 0x1)));
        const __m128d z48 = _mm_sub_pd(z14, z16);
        const __m128d z35 = _mm_add_pd(z14, z16);
        const __m128d z18 = _mm_fmaddsub_pd(z17, _mm_set1_pd(twp[16]), _mm_mul_pd(_mm_set1_pd(twp[17]), _mm_permute_pd(z17, 0x1)));
        const __m128d z46 = _mm_sub_pd(z12, z18);
        const __m128d z34 = _mm_add_pd(z12, z18);
        const __m128d z20 = _mm_fmaddsub_pd(z19, _mm_set1_pd(twp[18]), _mm_mul_pd(_mm_set1_pd(twp[19]), _mm_permute_pd(z19, 0x1)));
        const __m128d z44 = _mm_sub_pd(z10, z20);
        const __m128d z33 = _mm_add_pd(z10, z20);
        const __m128d z22 = _mm_fmaddsub_pd(z21, _mm_set1_pd(twp[20]), _mm_mul_pd(_mm_set1_pd(twp[21]), _mm_permute_pd(z21, 0x1)));
        const __m128d z42 = _mm_sub_pd(z8, z22);
        const __m128d z32 = _mm_add_pd(z8, z22);
        const __m128d z24 = _mm_fmaddsub_pd(z23, _mm_set1_pd(twp[22]), _mm_mul_pd(_mm_set1_pd(twp[23]), _mm_permute_pd(z23, 0x1)));
        const __m128d z40 = _mm_sub_pd(z6, z24);
        const __m128d z31 = _mm_add_pd(z6, z24);
        const __m128d z26 = _mm_fmaddsub_pd(z25, _mm_set1_pd(twp[24]), _mm_mul_pd(_mm_set1_pd(twp[25]), _mm_permute_pd(z25, 0x1)));
        const __m128d z38 = _mm_sub_pd(z4, z26);
        const __m128d z30 = _mm_add_pd(z4, z26);
        const __m128d z28 = _mm_fmaddsub_pd(z27, _mm_set1_pd(twp[26]), _mm_mul_pd(_mm_set1_pd(twp[27]), _mm_permute_pd(z27, 0x1)));
        const __m128d z36 = _mm_sub_pd(z2, z28);
        const __m128d z29 = _mm_add_pd(z2, z28);
        const __m128d z37 = _mm_xor_pd(_mm_permute_pd(z36, 0x1), _M_IM_n);
        const __m128d z57 = _mm_fmadd_pd(_mm_set1_pd(0.91354545764260087), z29, z0);
        const __m128d z58 = _mm_mul_pd(_ZW19_c, z37);
        const __m128d z73 = _mm_fmadd_pd(_mm_set1_pd(0.66913060635885824), z29, z0);
        const __m128d z74 = _mm_mul_pd(_ZW20_c, z37);
        const __m128d z89 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494745), z29, z0);
        const __m128d z104 = _mm_fnmadd_pd(_mm_set1_pd(0.10452846326765333), z29, z0);
        const __m128d z105 = _mm_mul_pd(_ZW21_c, z37);
        const __m128d z120 = _mm_fnmadd_pd(_mm_set1_pd(0.49999999999999978), z29, z0);
        const __m128d z134 = _mm_fnmadd_pd(_mm_set1_pd(0.80901699437494734), z29, z0);
        const __m128d z149 = _mm_fnmadd_pd(_mm_set1_pd(0.97814760073380569), z29, z0);
        const __m128d z150 = _mm_mul_pd(_ZW22_c, z37);
        const __m128d z50 = _mm_add_pd(z0, z29);
        const __m128d z90 = _mm_mul_pd(_ZW23_c, z37);
        const __m128d z135 = _mm_mul_pd(_ZW24_c, z37);
        const __m128d z59 = _mm_fmadd_pd(_mm_set1_pd(0.66913060635885824), z30, z57);
        const __m128d z60 = _mm_fnmadd_pd(_ZW25_s, _mm_permute_pd(z38, 0x1), z58);
        const __m128d z75 = _mm_fnmadd_pd(_mm_set1_pd(0.10452846326765333), z30, z73);
        const __m128d z76 = _mm_fnmadd_pd(_ZW26_s, _mm_permute_pd(z38, 0x1), z74);
        const __m128d z91 = _mm_fnmadd_pd(_mm_set1_pd(0.80901699437494734), z30, z89);
        const __m128d z106 = _mm_fnmadd_pd(_mm_set1_pd(0.97814760073380569), z30, z104);
        const __m128d z107 = _mm_fmadd_pd(_ZW27_s, _mm_permute_pd(z38, 0x1), z105);
        const __m128d z122 = _mm_fnmadd_pd(_mm_set1_pd(0.50000000000000044), z30, z120);
        const __m128d z136 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494723), z30, z134);
        const __m128d z151 = _mm_fmadd_pd(_mm_set1_pd(0.91354545764260098), z30, z149);
        const __m128d z152 = _mm_fmadd_pd(_ZW28_s, _mm_permute_pd(z38, 0x1), z150);
        const __m128d z121 = _mm_mul_pd(_ZW29_c, z37);
        const __m128d z51 = _mm_add_pd(z50, z30);
        const __m128d z61 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494745), z31, z59);
        const __m128d z62 = _mm_fnmadd_pd(_ZW30_s, _mm_permute_pd(z40, 0x1), z60);
        const __m128d z77 = _mm_fnmadd_pd(_mm_set1_pd(0.80901699437494734), z31, z75);
        const __m128d z78 = _mm_fnmadd_pd(_ZW31_s, _mm_permute_pd(z40, 0x1), z76);
        const __m128d z92 = _mm_fnmadd_pd(_ZW31_s, _mm_permute_pd(z38, 0x1), z90);
        const __m128d z93 = _mm_fnmadd_pd(_mm_set1_pd(0.80901699437494756), z31, z91);
        const __m128d z108 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494723), z31, z106);
        const __m128d z109 = _mm_fmadd_pd(_ZW32_s, _mm_permute_pd(z40, 0x1), z107);
        const __m128d z124 = _mm_add_pd(z122, z31);
        const __m128d z137 = _mm_fmadd_pd(_ZW32_s, _mm_permute_pd(z38, 0x1), z135);
        const __m128d z138 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494745), z31, z136);
        const __m128d z153 = _mm_fnmadd_pd(_mm_set1_pd(0.80901699437494734), z31, z151);
        const __m128d z154 = _mm_fnmadd_pd(_ZW31_s, _mm_permute_pd(z40, 0x1), z152);
        const __m128d z52 = _mm_add_pd(z51, z31);
        const __m128d z63 = _mm_fnmadd_pd(_mm_set1_pd(0.10452846326765333), z32, z61);
        const __m128d z64 = _mm_fnmadd_pd(_ZW26_s, _mm_permute_pd(z42, 0x1), z62);
        const __m128d z79 = _mm_fnmadd_pd(_mm_set1_pd(0.97814760073380569), z32, z77);
        const __m128d z80 = _mm_fmadd_pd(_ZW27_s, _mm_permute_pd(z42, 0x1), z78);
        const __m128d z94 = _mm_fmadd_pd(_ZW33_s, _mm_permute_pd(z40, 0x1), z92);
        const __m128d z95 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494723), z32, z93);
        const __m128d z110 = _mm_fmadd_pd(_mm_set1_pd(0.91354545764260087), z32, z108);
        const __m128d z111 = _mm_fnmadd_pd(_ZW28_s, _mm_permute_pd(z42, 0x1), z109);
        const __m128d z123 = _mm_fmadd_pd(_ZW34_s, _mm_permute_pd(z38, 0x1), z121);
        const __m128d z125 = _mm_fnmadd_pd(_mm_set1_pd(0.49999999999999978), z32, z124);
        const __m128d z139 = _mm_fnmadd_pd(_ZW30_s, _mm_permute_pd(z40, 0x1), z137);
        const __m128d z140 = _mm_fnmadd_pd(_mm_set1_pd(0.80901699437494756), z32, z138);
        const __m128d z155 = _mm_fmadd_pd(_mm_set1_pd(0.66913060635885846), z32, z153);
        const __m128d z156 = _mm_fmadd_pd(_ZW35_s, _mm_permute_pd(z42, 0x1), z154);
        const __m128d z53 = _mm_add_pd(z52, z32);
        const __m128d z65 = _mm_fnmadd_pd(_mm_set1_pd(0.49999999999999978), z33, z63);
        const __m128d z66 = _mm_fnmadd_pd(_ZW36_s, _mm_permute_pd(z44, 0x1), z64);
        const __m128d z81 = _mm_fnmadd_pd(_mm_set1_pd(0.50000000000000044), z33, z79);
        const __m128d z82 = _mm_fmadd_pd(_ZW34_s, _mm_permute_pd(z44, 0x1), z80);
        const __m128d z96 = _mm_fmadd_pd(_ZW32_s, _mm_permute_pd(z42, 0x1), z94);
        const __m128d z97 = _mm_add_pd(z95, z33);
        const __m128d z112 = _mm_fnmadd_pd(_mm_set1_pd(0.49999999999999978), z33, z110);
        const __m128d z113 = _mm_fnmadd_pd(_ZW36_s, _mm_permute_pd(z44, 0x1), z111);
        const __m128d z126 = _mm_fnmadd_pd(_ZW36_s, _mm_permute_pd(z42, 0x1), z123);
        const __m128d z127 = _mm_fnmadd_pd(_mm_set1_pd(0.50000000000000044), z33, z125);
        const __m128d z141 = _mm_fmadd_pd(_ZW33_s, _mm_permute_pd(z42, 0x1), z139);
        const __m128d z142 = _mm_add_pd(z140, z33);
        const __m128d z157 = _mm_fnmadd_pd(_mm_set1_pd(0.49999999999999978), z33, z155);
        const __m128d z158 = _mm_fnmadd_pd(_ZW36_s, _mm_permute_pd(z44, 0x1), z156);
        const __m128d z54 = _mm_add_pd(z53, z33);
        const __m128d z67 = _mm_fnmadd_pd(_mm_set1_pd(0.80901699437494734), z34, z65);
        const __m128d z68 = _mm_fnmadd_pd(_ZW31_s, _mm_permute_pd(z46, 0x1), z66);
        const __m128d z83 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494723), z34, z81);
        const __m128d z84 = _mm_fmadd_pd(_ZW32_s, _mm_permute_pd(z46, 0x1), z82);
        const __m128d z98 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494745), z34, z97);
        const __m128d z99 = _mm_fnmadd_pd(_ZW30_s, _mm_permute_pd(z46, 0x1), z96);
        const __m128d z114 = _mm_fnmadd_pd(_mm_set1_pd(0.80901699437494756), z34, z112);
        const __m128d z115 = _mm_fmadd_pd(_ZW33_s, _mm_permute_pd(z46, 0x1), z113);
        const __m128d z128 = _mm_fmadd_pd(_ZW34_s, _mm_permute_pd(z44, 0x1), z126);
        const __m128d z129 = _mm_add_pd(z127, z34);
        const __m128d z143 = _mm_fnmadd_pd(_mm_set1_pd(0.80901699437494734), z34, z142);
        const __m128d z144 = _mm_fnmadd_pd(_ZW31_s, _mm_permute_pd(z46, 0x1), z141);
        const __m128d z159 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494723), z34, z157);
        const __m128d z160 = _mm_fmadd_pd(_ZW32_s, _mm_permute_pd(z46, 0x1), z158);
        const __m128d z55 = _mm_add_pd(z54, z34);
        const __m128d z56 = _mm_add_pd(z55, z35);
        const __m128d z69 = _mm_fnmadd_pd(_mm_set1_pd(0.97814760073380569), z35, z67);
        const __m128d z70 = _mm_fnmadd_pd(_ZW37_s, _mm_permute_pd(z48, 0x1), z68);
        const __m128d z71 = _mm_sub_pd(z69, z70);
        const __m128d z72 = _mm_add_pd(z69, z70);
        const __m128d z85 = _mm_fmadd_pd(_mm_set1_pd(0.91354545764260098), z35, z83);
        const __m128d z86 = _mm_fmadd_pd(_ZW28_s, _mm_permute_pd(z48, 0x1), z84);
        const __m128d z87 = _mm_sub_pd(z85, z86);
        const __m128d z88 = _mm_add_pd(z85, z86);
        const __m128d z100 = _mm_fnmadd_pd(_mm_set1_pd(0.80901699437494734), z35, z98);
        const __m128d z101 = _mm_fnmadd_pd(_ZW31_s, _mm_permute_pd(z48, 0x1), z99);
        const __m128d z102 = _mm_sub_pd(z100, z101);
        const __m128d z103 = _mm_add_pd(z100, z101);
        const __m128d z116 = _mm_fmadd_pd(_mm_set1_pd(0.66913060635885846), z35, z114);
        const __m128d z117 = _mm_fmadd_pd(_ZW35_s, _mm_permute_pd(z48, 0x1), z115);
        const __m128d z118 = _mm_sub_pd(z116, z117);
        const __m128d z119 = _mm_add_pd(z116, z117);
        const __m128d z130 = _mm_fnmadd_pd(_mm_set1_pd(0.49999999999999978), z35, z129);
        const __m128d z131 = _mm_fnmadd_pd(_ZW36_s, _mm_permute_pd(z48, 0x1), z128);
        const __m128d z132 = _mm_sub_pd(z130, z131);
        const __m128d z133 = _mm_add_pd(z130, z131);
        const __m128d z145 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494723), z35, z143);
        const __m128d z146 = _mm_fmadd_pd(_ZW32_s, _mm_permute_pd(z48, 0x1), z144);
        const __m128d z147 = _mm_sub_pd(z145, z146);
        const __m128d z148 = _mm_add_pd(z145, z146);
        const __m128d z161 = _mm_fnmadd_pd(_mm_set1_pd(0.10452846326765333), z35, z159);
        const __m128d z162 = _mm_fnmadd_pd(_ZW26_s, _mm_permute_pd(z48, 0x1), z160);
        const __m128d z163 = _mm_sub_pd(z161, z162);
        const __m128d z164 = _mm_add_pd(z161, z162);
        _mm_storeu_pd(&zout[2*((size_t)0*OLs + k)], z56);
        _mm_storeu_pd(&zout[2*((size_t)1*OLs + k)], z72);
        _mm_storeu_pd(&zout[2*((size_t)2*OLs + k)], z88);
        _mm_storeu_pd(&zout[2*((size_t)3*OLs + k)], z103);
        _mm_storeu_pd(&zout[2*((size_t)4*OLs + k)], z119);
        _mm_storeu_pd(&zout[2*((size_t)5*OLs + k)], z133);
        _mm_storeu_pd(&zout[2*((size_t)6*OLs + k)], z148);
        _mm_storeu_pd(&zout[2*((size_t)7*OLs + k)], z164);
        _mm_storeu_pd(&zout[2*((size_t)8*OLs + k)], z163);
        _mm_storeu_pd(&zout[2*((size_t)9*OLs + k)], z147);
        _mm_storeu_pd(&zout[2*((size_t)10*OLs + k)], z132);
        _mm_storeu_pd(&zout[2*((size_t)11*OLs + k)], z118);
        _mm_storeu_pd(&zout[2*((size_t)12*OLs + k)], z102);
        _mm_storeu_pd(&zout[2*((size_t)13*OLs + k)], z87);
        _mm_storeu_pd(&zout[2*((size_t)14*OLs + k)], z71);
    }
    twp += 28;
    zin += 2 * Gs;
    zout += 2 * Gs;
    }
}
