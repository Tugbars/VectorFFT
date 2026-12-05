/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix15_z_t2_bwd_avx512 - a 15-point backward DFT with twiddles.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns k: the backward DFT of the 15 legs zin[2*(l*Ls + k)] is taken,
 *   and then output p, for p = 1..14, is multiplied by its twiddle. Output p of column k goes to
 *   zout[2*(p*OLs + k)]. The backward DFT is not normalized.
 *   tw_re is a stream of twiddle records, one set for each group of 4 columns: for each leg 1..14
 *   one record of 16 values, the cosines of the columns, each twice, and then their sines with
 *   alternating sign, [c c ..][-s +s ..]. A set is 224 values, and the kernel reads the set of
 *   its group of columns. A twiddle costs one fused multiply-add and one swap of the real and the
 *   imaginary parts. The caller passes the conjugated table: the conjugation is in the table, not
 *   in the kernel. tw_im is not used.
 *   Any count of at least 1. The main loop takes 4 columns for each iteration; what it leaves:
 *   three columns in one masked 512-bit pass; otherwise two in one 256-bit pass, and then one in
 *   a 128-bit pass.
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
 *   loads / stores         49 / 30, and 14 broadcasts of a scalar
 *   values alive at once   16 at most, in the order written
 *   stack, GCC 16.2 -O3    24 stores, 25 reads (whole function, widest registers, S[] included)
 *
 * Made by
 *   gen_radix.exe 15 --cil-t2 --cil-bwd --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m512d _M_RE = { -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0 };  /* negate re lanes: x*(+i) */
static const __m128d _M_RE_n = { -0.0, 0.0 };  /* tail twin */
static const __m256d _M_RE_y = { -0.0, 0.0, -0.0, 0.0 };  /* ymm tail twin */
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
void radix15_z_t2_bwd_avx512(
    const double * __restrict__ zin,
    const double * __restrict__ zin_unused,
    double       * __restrict__ zout,
    double       * __restrict__ zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im; (void)Gs; (void)OGs;
    double S[120];  /* half-DFT spill: function-scope, L1-hot across iterations */
    size_t k = 0;
    for (; k + 4 <= count; k += 4) {
        const double *twp = tw_re + (k / 4) * (size_t)224;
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
        const __m512d z34 = _mm512_sub_pd(z7, z8);
        const __m512d z35 = _mm512_xor_pd(_mm512_permute_pd(z34, 0x55), _M_RE);
        const __m512d z21 = _mm512_add_pd(z7, z8);
        const __m512d z32 = _mm512_sub_pd(z6, z9);
        const __m512d z33 = _mm512_xor_pd(_mm512_permute_pd(z32, 0x55), _M_RE);
        const __m512d z20 = _mm512_add_pd(z6, z9);
        const __m512d z30 = _mm512_sub_pd(z5, z10);
        const __m512d z31 = _mm512_xor_pd(_mm512_permute_pd(z30, 0x55), _M_RE);
        const __m512d z19 = _mm512_add_pd(z5, z10);
        const __m512d z28 = _mm512_sub_pd(z4, z11);
        const __m512d z29 = _mm512_xor_pd(_mm512_permute_pd(z28, 0x55), _M_RE);
        const __m512d z18 = _mm512_add_pd(z4, z11);
        const __m512d z26 = _mm512_sub_pd(z3, z12);
        const __m512d z27 = _mm512_xor_pd(_mm512_permute_pd(z26, 0x55), _M_RE);
        const __m512d z17 = _mm512_add_pd(z3, z12);
        const __m512d z24 = _mm512_sub_pd(z2, z13);
        const __m512d z25 = _mm512_xor_pd(_mm512_permute_pd(z24, 0x55), _M_RE);
        const __m512d z16 = _mm512_add_pd(z2, z13);
        const __m512d z22 = _mm512_sub_pd(z1, z14);
        const __m512d z23 = _mm512_xor_pd(_mm512_permute_pd(z22, 0x55), _M_RE);
        const __m512d z15 = _mm512_add_pd(z1, z14);
        const __m512d z36 = _mm512_add_pd(z0, z15);
        const __m512d z37 = _mm512_add_pd(z36, z16);
        const __m512d z38 = _mm512_add_pd(z37, z17);
        const __m512d z39 = _mm512_add_pd(z38, z18);
        const __m512d z40 = _mm512_add_pd(z39, z19);
        const __m512d z41 = _mm512_add_pd(z40, z20);
        const __m512d z42 = _mm512_add_pd(z41, z21);
        _mm512_storeu_pd(&zout[2*((size_t)0*OLs + k)], z42);
        _mm512_storeu_pd(&S[0], z0);
        _mm512_storeu_pd(&S[8], z15);
        _mm512_storeu_pd(&S[16], z16);
        _mm512_storeu_pd(&S[24], z17);
        _mm512_storeu_pd(&S[32], z18);
        _mm512_storeu_pd(&S[40], z19);
        _mm512_storeu_pd(&S[48], z20);
        _mm512_storeu_pd(&S[56], z21);
        _mm512_storeu_pd(&S[64], z23);
        _mm512_storeu_pd(&S[72], z25);
        _mm512_storeu_pd(&S[80], z27);
        _mm512_storeu_pd(&S[88], z29);
        _mm512_storeu_pd(&S[96], z31);
        _mm512_storeu_pd(&S[104], z33);
        _mm512_storeu_pd(&S[112], z35);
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
        const __m512d oa0 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[0]), a0, _mm512_mul_pd(_mm512_loadu_pd(&twp[8]), _mm512_permute_pd(a0, 0x55)));
        _mm512_storeu_pd(&zout[2*((size_t)1*OLs + k)], oa0);
        const __m512d ob0 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[208]), b0, _mm512_mul_pd(_mm512_loadu_pd(&twp[216]), _mm512_permute_pd(b0, 0x55)));
        _mm512_storeu_pd(&zout[2*((size_t)14*OLs + k)], ob0);
        const __m512d a1 = _mm512_add_pd(p1, q1);
        const __m512d b1 = _mm512_sub_pd(p1, q1);
        const __m512d oa1 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[16]), a1, _mm512_mul_pd(_mm512_loadu_pd(&twp[24]), _mm512_permute_pd(a1, 0x55)));
        _mm512_storeu_pd(&zout[2*((size_t)2*OLs + k)], oa1);
        const __m512d ob1 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[192]), b1, _mm512_mul_pd(_mm512_loadu_pd(&twp[200]), _mm512_permute_pd(b1, 0x55)));
        _mm512_storeu_pd(&zout[2*((size_t)13*OLs + k)], ob1);
        const __m512d a2 = _mm512_add_pd(p2, q2);
        const __m512d b2 = _mm512_sub_pd(p2, q2);
        const __m512d oa2 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[32]), a2, _mm512_mul_pd(_mm512_loadu_pd(&twp[40]), _mm512_permute_pd(a2, 0x55)));
        _mm512_storeu_pd(&zout[2*((size_t)3*OLs + k)], oa2);
        const __m512d ob2 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[176]), b2, _mm512_mul_pd(_mm512_loadu_pd(&twp[184]), _mm512_permute_pd(b2, 0x55)));
        _mm512_storeu_pd(&zout[2*((size_t)12*OLs + k)], ob2);
        const __m512d a3 = _mm512_add_pd(p3, q3);
        const __m512d b3 = _mm512_sub_pd(p3, q3);
        const __m512d oa3 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[48]), a3, _mm512_mul_pd(_mm512_loadu_pd(&twp[56]), _mm512_permute_pd(a3, 0x55)));
        _mm512_storeu_pd(&zout[2*((size_t)4*OLs + k)], oa3);
        const __m512d ob3 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[160]), b3, _mm512_mul_pd(_mm512_loadu_pd(&twp[168]), _mm512_permute_pd(b3, 0x55)));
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
        const __m512d oa0 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[64]), a0, _mm512_mul_pd(_mm512_loadu_pd(&twp[72]), _mm512_permute_pd(a0, 0x55)));
        _mm512_storeu_pd(&zout[2*((size_t)5*OLs + k)], oa0);
        const __m512d ob0 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[144]), b0, _mm512_mul_pd(_mm512_loadu_pd(&twp[152]), _mm512_permute_pd(b0, 0x55)));
        _mm512_storeu_pd(&zout[2*((size_t)10*OLs + k)], ob0);
        const __m512d a1 = _mm512_add_pd(p1, q1);
        const __m512d b1 = _mm512_sub_pd(p1, q1);
        const __m512d oa1 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[80]), a1, _mm512_mul_pd(_mm512_loadu_pd(&twp[88]), _mm512_permute_pd(a1, 0x55)));
        _mm512_storeu_pd(&zout[2*((size_t)6*OLs + k)], oa1);
        const __m512d ob1 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[128]), b1, _mm512_mul_pd(_mm512_loadu_pd(&twp[136]), _mm512_permute_pd(b1, 0x55)));
        _mm512_storeu_pd(&zout[2*((size_t)9*OLs + k)], ob1);
        const __m512d a2 = _mm512_add_pd(p2, q2);
        const __m512d b2 = _mm512_sub_pd(p2, q2);
        const __m512d oa2 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[96]), a2, _mm512_mul_pd(_mm512_loadu_pd(&twp[104]), _mm512_permute_pd(a2, 0x55)));
        _mm512_storeu_pd(&zout[2*((size_t)7*OLs + k)], oa2);
        const __m512d ob2 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[112]), b2, _mm512_mul_pd(_mm512_loadu_pd(&twp[120]), _mm512_permute_pd(b2, 0x55)));
        _mm512_storeu_pd(&zout[2*((size_t)8*OLs + k)], ob2);
        }
    }
    if (count - k == 3) {  /* 3 leftover complex: ONE k-masked zmm pass (policy.h L10) */
        const __mmask8 _tm = (__mmask8)((1u << (2u * (unsigned)(count - k))) - 1u);
        const double *twp = tw_re + (k / 4) * (size_t)224;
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
        const __m512d z13 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)13*Ls + k)]);
        const __m512d z14 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)14*Ls + k)]);
        const __m512d z34 = _mm512_sub_pd(z7, z8);
        const __m512d z21 = _mm512_add_pd(z7, z8);
        const __m512d z32 = _mm512_sub_pd(z6, z9);
        const __m512d z20 = _mm512_add_pd(z6, z9);
        const __m512d z30 = _mm512_sub_pd(z5, z10);
        const __m512d z19 = _mm512_add_pd(z5, z10);
        const __m512d z28 = _mm512_sub_pd(z4, z11);
        const __m512d z18 = _mm512_add_pd(z4, z11);
        const __m512d z26 = _mm512_sub_pd(z3, z12);
        const __m512d z17 = _mm512_add_pd(z3, z12);
        const __m512d z24 = _mm512_sub_pd(z2, z13);
        const __m512d z16 = _mm512_add_pd(z2, z13);
        const __m512d z22 = _mm512_sub_pd(z1, z14);
        const __m512d z15 = _mm512_add_pd(z1, z14);
        const __m512d z23 = _mm512_xor_pd(_mm512_permute_pd(z22, 0x55), _M_RE);
        const __m512d z43 = _mm512_fmadd_pd(_mm512_set1_pd(0.91354545764260087), z15, z0);
        const __m512d z44 = _mm512_mul_pd(_ZW38_c, z23);
        const __m512d z59 = _mm512_fmadd_pd(_mm512_set1_pd(0.66913060635885824), z15, z0);
        const __m512d z60 = _mm512_mul_pd(_ZW39_c, z23);
        const __m512d z75 = _mm512_fmadd_pd(_mm512_set1_pd(0.30901699437494745), z15, z0);
        const __m512d z90 = _mm512_fnmadd_pd(_mm512_set1_pd(0.10452846326765333), z15, z0);
        const __m512d z91 = _mm512_mul_pd(_ZW40_c, z23);
        const __m512d z106 = _mm512_fnmadd_pd(_mm512_set1_pd(0.49999999999999978), z15, z0);
        const __m512d z120 = _mm512_fnmadd_pd(_mm512_set1_pd(0.80901699437494734), z15, z0);
        const __m512d z135 = _mm512_fnmadd_pd(_mm512_set1_pd(0.97814760073380569), z15, z0);
        const __m512d z136 = _mm512_mul_pd(_ZW41_c, z23);
        const __m512d z76 = _mm512_mul_pd(_ZW42_c, z23);
        const __m512d z121 = _mm512_mul_pd(_ZW43_c, z23);
        const __m512d z45 = _mm512_fmadd_pd(_mm512_set1_pd(0.66913060635885824), z16, z43);
        const __m512d z46 = _mm512_fmadd_pd(_ZW44_s, _mm512_permute_pd(z24, 0x55), z44);
        const __m512d z61 = _mm512_fnmadd_pd(_mm512_set1_pd(0.10452846326765333), z16, z59);
        const __m512d z62 = _mm512_fmadd_pd(_ZW45_s, _mm512_permute_pd(z24, 0x55), z60);
        const __m512d z77 = _mm512_fnmadd_pd(_mm512_set1_pd(0.80901699437494734), z16, z75);
        const __m512d z92 = _mm512_fnmadd_pd(_mm512_set1_pd(0.97814760073380569), z16, z90);
        const __m512d z93 = _mm512_fnmadd_pd(_ZW46_s, _mm512_permute_pd(z24, 0x55), z91);
        const __m512d z108 = _mm512_fnmadd_pd(_mm512_set1_pd(0.50000000000000044), z16, z106);
        const __m512d z122 = _mm512_fmadd_pd(_mm512_set1_pd(0.30901699437494723), z16, z120);
        const __m512d z137 = _mm512_fmadd_pd(_mm512_set1_pd(0.91354545764260098), z16, z135);
        const __m512d z138 = _mm512_fnmadd_pd(_ZW47_s, _mm512_permute_pd(z24, 0x55), z136);
        const __m512d z36 = _mm512_add_pd(z0, z15);
        const __m512d z107 = _mm512_mul_pd(_ZW48_c, z23);
        const __m512d z47 = _mm512_fmadd_pd(_mm512_set1_pd(0.30901699437494745), z17, z45);
        const __m512d z48 = _mm512_fmadd_pd(_ZW49_s, _mm512_permute_pd(z26, 0x55), z46);
        const __m512d z63 = _mm512_fnmadd_pd(_mm512_set1_pd(0.80901699437494734), z17, z61);
        const __m512d z64 = _mm512_fmadd_pd(_ZW50_s, _mm512_permute_pd(z26, 0x55), z62);
        const __m512d z78 = _mm512_fmadd_pd(_ZW50_s, _mm512_permute_pd(z24, 0x55), z76);
        const __m512d z79 = _mm512_fnmadd_pd(_mm512_set1_pd(0.80901699437494756), z17, z77);
        const __m512d z94 = _mm512_fmadd_pd(_mm512_set1_pd(0.30901699437494723), z17, z92);
        const __m512d z95 = _mm512_fnmadd_pd(_ZW51_s, _mm512_permute_pd(z26, 0x55), z93);
        const __m512d z110 = _mm512_add_pd(z108, z17);
        const __m512d z123 = _mm512_fnmadd_pd(_ZW51_s, _mm512_permute_pd(z24, 0x55), z121);
        const __m512d z124 = _mm512_fmadd_pd(_mm512_set1_pd(0.30901699437494745), z17, z122);
        const __m512d z139 = _mm512_fnmadd_pd(_mm512_set1_pd(0.80901699437494734), z17, z137);
        const __m512d z140 = _mm512_fmadd_pd(_ZW50_s, _mm512_permute_pd(z26, 0x55), z138);
        const __m512d z37 = _mm512_add_pd(z36, z16);
        const __m512d z49 = _mm512_fnmadd_pd(_mm512_set1_pd(0.10452846326765333), z18, z47);
        const __m512d z50 = _mm512_fmadd_pd(_ZW45_s, _mm512_permute_pd(z28, 0x55), z48);
        const __m512d z65 = _mm512_fnmadd_pd(_mm512_set1_pd(0.97814760073380569), z18, z63);
        const __m512d z66 = _mm512_fnmadd_pd(_ZW46_s, _mm512_permute_pd(z28, 0x55), z64);
        const __m512d z80 = _mm512_fnmadd_pd(_ZW52_s, _mm512_permute_pd(z26, 0x55), z78);
        const __m512d z81 = _mm512_fmadd_pd(_mm512_set1_pd(0.30901699437494723), z18, z79);
        const __m512d z96 = _mm512_fmadd_pd(_mm512_set1_pd(0.91354545764260087), z18, z94);
        const __m512d z97 = _mm512_fmadd_pd(_ZW47_s, _mm512_permute_pd(z28, 0x55), z95);
        const __m512d z109 = _mm512_fnmadd_pd(_ZW53_s, _mm512_permute_pd(z24, 0x55), z107);
        const __m512d z111 = _mm512_fnmadd_pd(_mm512_set1_pd(0.49999999999999978), z18, z110);
        const __m512d z125 = _mm512_fmadd_pd(_ZW49_s, _mm512_permute_pd(z26, 0x55), z123);
        const __m512d z126 = _mm512_fnmadd_pd(_mm512_set1_pd(0.80901699437494756), z18, z124);
        const __m512d z141 = _mm512_fmadd_pd(_mm512_set1_pd(0.66913060635885846), z18, z139);
        const __m512d z142 = _mm512_fnmadd_pd(_ZW54_s, _mm512_permute_pd(z28, 0x55), z140);
        const __m512d z38 = _mm512_add_pd(z37, z17);
        const __m512d z51 = _mm512_fnmadd_pd(_mm512_set1_pd(0.49999999999999978), z19, z49);
        const __m512d z52 = _mm512_fmadd_pd(_ZW55_s, _mm512_permute_pd(z30, 0x55), z50);
        const __m512d z67 = _mm512_fnmadd_pd(_mm512_set1_pd(0.50000000000000044), z19, z65);
        const __m512d z68 = _mm512_fnmadd_pd(_ZW53_s, _mm512_permute_pd(z30, 0x55), z66);
        const __m512d z82 = _mm512_fnmadd_pd(_ZW51_s, _mm512_permute_pd(z28, 0x55), z80);
        const __m512d z83 = _mm512_add_pd(z81, z19);
        const __m512d z98 = _mm512_fnmadd_pd(_mm512_set1_pd(0.49999999999999978), z19, z96);
        const __m512d z99 = _mm512_fmadd_pd(_ZW55_s, _mm512_permute_pd(z30, 0x55), z97);
        const __m512d z112 = _mm512_fmadd_pd(_ZW55_s, _mm512_permute_pd(z28, 0x55), z109);
        const __m512d z113 = _mm512_fnmadd_pd(_mm512_set1_pd(0.50000000000000044), z19, z111);
        const __m512d z127 = _mm512_fnmadd_pd(_ZW52_s, _mm512_permute_pd(z28, 0x55), z125);
        const __m512d z128 = _mm512_add_pd(z126, z19);
        const __m512d z143 = _mm512_fnmadd_pd(_mm512_set1_pd(0.49999999999999978), z19, z141);
        const __m512d z144 = _mm512_fmadd_pd(_ZW55_s, _mm512_permute_pd(z30, 0x55), z142);
        const __m512d z39 = _mm512_add_pd(z38, z18);
        const __m512d z53 = _mm512_fnmadd_pd(_mm512_set1_pd(0.80901699437494734), z20, z51);
        const __m512d z54 = _mm512_fmadd_pd(_ZW50_s, _mm512_permute_pd(z32, 0x55), z52);
        const __m512d z69 = _mm512_fmadd_pd(_mm512_set1_pd(0.30901699437494723), z20, z67);
        const __m512d z70 = _mm512_fnmadd_pd(_ZW51_s, _mm512_permute_pd(z32, 0x55), z68);
        const __m512d z84 = _mm512_fmadd_pd(_mm512_set1_pd(0.30901699437494745), z20, z83);
        const __m512d z85 = _mm512_fmadd_pd(_ZW49_s, _mm512_permute_pd(z32, 0x55), z82);
        const __m512d z100 = _mm512_fnmadd_pd(_mm512_set1_pd(0.80901699437494756), z20, z98);
        const __m512d z101 = _mm512_fnmadd_pd(_ZW52_s, _mm512_permute_pd(z32, 0x55), z99);
        const __m512d z114 = _mm512_fnmadd_pd(_ZW53_s, _mm512_permute_pd(z30, 0x55), z112);
        const __m512d z115 = _mm512_add_pd(z113, z20);
        const __m512d z129 = _mm512_fnmadd_pd(_mm512_set1_pd(0.80901699437494734), z20, z128);
        const __m512d z130 = _mm512_fmadd_pd(_ZW50_s, _mm512_permute_pd(z32, 0x55), z127);
        const __m512d z145 = _mm512_fmadd_pd(_mm512_set1_pd(0.30901699437494723), z20, z143);
        const __m512d z146 = _mm512_fnmadd_pd(_ZW51_s, _mm512_permute_pd(z32, 0x55), z144);
        const __m512d z40 = _mm512_add_pd(z39, z19);
        const __m512d z55 = _mm512_fnmadd_pd(_mm512_set1_pd(0.97814760073380569), z21, z53);
        const __m512d z56 = _mm512_fmadd_pd(_ZW56_s, _mm512_permute_pd(z34, 0x55), z54);
        const __m512d z71 = _mm512_fmadd_pd(_mm512_set1_pd(0.91354545764260098), z21, z69);
        const __m512d z72 = _mm512_fnmadd_pd(_ZW47_s, _mm512_permute_pd(z34, 0x55), z70);
        const __m512d z86 = _mm512_fnmadd_pd(_mm512_set1_pd(0.80901699437494734), z21, z84);
        const __m512d z87 = _mm512_fmadd_pd(_ZW50_s, _mm512_permute_pd(z34, 0x55), z85);
        const __m512d z102 = _mm512_fmadd_pd(_mm512_set1_pd(0.66913060635885846), z21, z100);
        const __m512d z103 = _mm512_fnmadd_pd(_ZW54_s, _mm512_permute_pd(z34, 0x55), z101);
        const __m512d z116 = _mm512_fnmadd_pd(_mm512_set1_pd(0.49999999999999978), z21, z115);
        const __m512d z117 = _mm512_fmadd_pd(_ZW55_s, _mm512_permute_pd(z34, 0x55), z114);
        const __m512d z131 = _mm512_fmadd_pd(_mm512_set1_pd(0.30901699437494723), z21, z129);
        const __m512d z132 = _mm512_fnmadd_pd(_ZW51_s, _mm512_permute_pd(z34, 0x55), z130);
        const __m512d z147 = _mm512_fnmadd_pd(_mm512_set1_pd(0.10452846326765333), z21, z145);
        const __m512d z148 = _mm512_fmadd_pd(_ZW45_s, _mm512_permute_pd(z34, 0x55), z146);
        const __m512d z41 = _mm512_add_pd(z40, z20);
        const __m512d z42 = _mm512_add_pd(z41, z21);
        const __m512d z57 = _mm512_sub_pd(z55, z56);
        const __m512d z164 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(_tm, &twp[208]), z57, _mm512_mul_pd(_mm512_maskz_loadu_pd(_tm, &twp[216]), _mm512_permute_pd(z57, 0x55)));
        const __m512d z58 = _mm512_add_pd(z55, z56);
        const __m512d z151 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(_tm, &twp[0]), z58, _mm512_mul_pd(_mm512_maskz_loadu_pd(_tm, &twp[8]), _mm512_permute_pd(z58, 0x55)));
        const __m512d z73 = _mm512_sub_pd(z71, z72);
        const __m512d z163 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(_tm, &twp[192]), z73, _mm512_mul_pd(_mm512_maskz_loadu_pd(_tm, &twp[200]), _mm512_permute_pd(z73, 0x55)));
        const __m512d z74 = _mm512_add_pd(z71, z72);
        const __m512d z152 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(_tm, &twp[16]), z74, _mm512_mul_pd(_mm512_maskz_loadu_pd(_tm, &twp[24]), _mm512_permute_pd(z74, 0x55)));
        const __m512d z88 = _mm512_sub_pd(z86, z87);
        const __m512d z162 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(_tm, &twp[176]), z88, _mm512_mul_pd(_mm512_maskz_loadu_pd(_tm, &twp[184]), _mm512_permute_pd(z88, 0x55)));
        const __m512d z89 = _mm512_add_pd(z86, z87);
        const __m512d z153 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(_tm, &twp[32]), z89, _mm512_mul_pd(_mm512_maskz_loadu_pd(_tm, &twp[40]), _mm512_permute_pd(z89, 0x55)));
        const __m512d z104 = _mm512_sub_pd(z102, z103);
        const __m512d z161 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(_tm, &twp[160]), z104, _mm512_mul_pd(_mm512_maskz_loadu_pd(_tm, &twp[168]), _mm512_permute_pd(z104, 0x55)));
        const __m512d z105 = _mm512_add_pd(z102, z103);
        const __m512d z154 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(_tm, &twp[48]), z105, _mm512_mul_pd(_mm512_maskz_loadu_pd(_tm, &twp[56]), _mm512_permute_pd(z105, 0x55)));
        const __m512d z118 = _mm512_sub_pd(z116, z117);
        const __m512d z160 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(_tm, &twp[144]), z118, _mm512_mul_pd(_mm512_maskz_loadu_pd(_tm, &twp[152]), _mm512_permute_pd(z118, 0x55)));
        const __m512d z119 = _mm512_add_pd(z116, z117);
        const __m512d z155 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(_tm, &twp[64]), z119, _mm512_mul_pd(_mm512_maskz_loadu_pd(_tm, &twp[72]), _mm512_permute_pd(z119, 0x55)));
        const __m512d z133 = _mm512_sub_pd(z131, z132);
        const __m512d z159 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(_tm, &twp[128]), z133, _mm512_mul_pd(_mm512_maskz_loadu_pd(_tm, &twp[136]), _mm512_permute_pd(z133, 0x55)));
        const __m512d z134 = _mm512_add_pd(z131, z132);
        const __m512d z156 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(_tm, &twp[80]), z134, _mm512_mul_pd(_mm512_maskz_loadu_pd(_tm, &twp[88]), _mm512_permute_pd(z134, 0x55)));
        const __m512d z149 = _mm512_sub_pd(z147, z148);
        const __m512d z158 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(_tm, &twp[112]), z149, _mm512_mul_pd(_mm512_maskz_loadu_pd(_tm, &twp[120]), _mm512_permute_pd(z149, 0x55)));
        const __m512d z150 = _mm512_add_pd(z147, z148);
        const __m512d z157 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(_tm, &twp[96]), z150, _mm512_mul_pd(_mm512_maskz_loadu_pd(_tm, &twp[104]), _mm512_permute_pd(z150, 0x55)));
        _mm512_mask_storeu_pd(&zout[2*((size_t)0*OLs + k)], _tm, z42);
        _mm512_mask_storeu_pd(&zout[2*((size_t)1*OLs + k)], _tm, z151);
        _mm512_mask_storeu_pd(&zout[2*((size_t)2*OLs + k)], _tm, z152);
        _mm512_mask_storeu_pd(&zout[2*((size_t)3*OLs + k)], _tm, z153);
        _mm512_mask_storeu_pd(&zout[2*((size_t)4*OLs + k)], _tm, z154);
        _mm512_mask_storeu_pd(&zout[2*((size_t)5*OLs + k)], _tm, z155);
        _mm512_mask_storeu_pd(&zout[2*((size_t)6*OLs + k)], _tm, z156);
        _mm512_mask_storeu_pd(&zout[2*((size_t)7*OLs + k)], _tm, z157);
        _mm512_mask_storeu_pd(&zout[2*((size_t)8*OLs + k)], _tm, z158);
        _mm512_mask_storeu_pd(&zout[2*((size_t)9*OLs + k)], _tm, z159);
        _mm512_mask_storeu_pd(&zout[2*((size_t)10*OLs + k)], _tm, z160);
        _mm512_mask_storeu_pd(&zout[2*((size_t)11*OLs + k)], _tm, z161);
        _mm512_mask_storeu_pd(&zout[2*((size_t)12*OLs + k)], _tm, z162);
        _mm512_mask_storeu_pd(&zout[2*((size_t)13*OLs + k)], _tm, z163);
        _mm512_mask_storeu_pd(&zout[2*((size_t)14*OLs + k)], _tm, z164);
        k = count;
    }
    if (k + 2 <= count) {  /* ladder: ymm pass, 2 complex */
        const double *twp = tw_re + (k / 4) * (size_t)224 + 2 * (k % 4);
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
        const __m256d z13 = _mm256_loadu_pd(&zin[2*((size_t)13*Ls + k)]);
        const __m256d z14 = _mm256_loadu_pd(&zin[2*((size_t)14*Ls + k)]);
        const __m256d z34 = _mm256_sub_pd(z7, z8);
        const __m256d z21 = _mm256_add_pd(z7, z8);
        const __m256d z32 = _mm256_sub_pd(z6, z9);
        const __m256d z20 = _mm256_add_pd(z6, z9);
        const __m256d z30 = _mm256_sub_pd(z5, z10);
        const __m256d z19 = _mm256_add_pd(z5, z10);
        const __m256d z28 = _mm256_sub_pd(z4, z11);
        const __m256d z18 = _mm256_add_pd(z4, z11);
        const __m256d z26 = _mm256_sub_pd(z3, z12);
        const __m256d z17 = _mm256_add_pd(z3, z12);
        const __m256d z24 = _mm256_sub_pd(z2, z13);
        const __m256d z16 = _mm256_add_pd(z2, z13);
        const __m256d z22 = _mm256_sub_pd(z1, z14);
        const __m256d z15 = _mm256_add_pd(z1, z14);
        const __m256d z23 = _mm256_xor_pd(_mm256_permute_pd(z22, 0x5), _M_RE_y);
        const __m256d z43 = _mm256_fmadd_pd(_mm256_set1_pd(0.91354545764260087), z15, z0);
        const __m256d z44 = _mm256_mul_pd(_ZW0_c, z23);
        const __m256d z59 = _mm256_fmadd_pd(_mm256_set1_pd(0.66913060635885824), z15, z0);
        const __m256d z60 = _mm256_mul_pd(_ZW1_c, z23);
        const __m256d z75 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494745), z15, z0);
        const __m256d z90 = _mm256_fnmadd_pd(_mm256_set1_pd(0.10452846326765333), z15, z0);
        const __m256d z91 = _mm256_mul_pd(_ZW2_c, z23);
        const __m256d z106 = _mm256_fnmadd_pd(_mm256_set1_pd(0.49999999999999978), z15, z0);
        const __m256d z120 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494734), z15, z0);
        const __m256d z135 = _mm256_fnmadd_pd(_mm256_set1_pd(0.97814760073380569), z15, z0);
        const __m256d z136 = _mm256_mul_pd(_ZW3_c, z23);
        const __m256d z76 = _mm256_mul_pd(_ZW4_c, z23);
        const __m256d z121 = _mm256_mul_pd(_ZW5_c, z23);
        const __m256d z45 = _mm256_fmadd_pd(_mm256_set1_pd(0.66913060635885824), z16, z43);
        const __m256d z46 = _mm256_fmadd_pd(_ZW6_s, _mm256_permute_pd(z24, 0x5), z44);
        const __m256d z61 = _mm256_fnmadd_pd(_mm256_set1_pd(0.10452846326765333), z16, z59);
        const __m256d z62 = _mm256_fmadd_pd(_ZW7_s, _mm256_permute_pd(z24, 0x5), z60);
        const __m256d z77 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494734), z16, z75);
        const __m256d z92 = _mm256_fnmadd_pd(_mm256_set1_pd(0.97814760073380569), z16, z90);
        const __m256d z93 = _mm256_fnmadd_pd(_ZW8_s, _mm256_permute_pd(z24, 0x5), z91);
        const __m256d z108 = _mm256_fnmadd_pd(_mm256_set1_pd(0.50000000000000044), z16, z106);
        const __m256d z122 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494723), z16, z120);
        const __m256d z137 = _mm256_fmadd_pd(_mm256_set1_pd(0.91354545764260098), z16, z135);
        const __m256d z138 = _mm256_fnmadd_pd(_ZW9_s, _mm256_permute_pd(z24, 0x5), z136);
        const __m256d z36 = _mm256_add_pd(z0, z15);
        const __m256d z107 = _mm256_mul_pd(_ZW10_c, z23);
        const __m256d z47 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494745), z17, z45);
        const __m256d z48 = _mm256_fmadd_pd(_ZW11_s, _mm256_permute_pd(z26, 0x5), z46);
        const __m256d z63 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494734), z17, z61);
        const __m256d z64 = _mm256_fmadd_pd(_ZW12_s, _mm256_permute_pd(z26, 0x5), z62);
        const __m256d z78 = _mm256_fmadd_pd(_ZW12_s, _mm256_permute_pd(z24, 0x5), z76);
        const __m256d z79 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494756), z17, z77);
        const __m256d z94 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494723), z17, z92);
        const __m256d z95 = _mm256_fnmadd_pd(_ZW13_s, _mm256_permute_pd(z26, 0x5), z93);
        const __m256d z110 = _mm256_add_pd(z108, z17);
        const __m256d z123 = _mm256_fnmadd_pd(_ZW13_s, _mm256_permute_pd(z24, 0x5), z121);
        const __m256d z124 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494745), z17, z122);
        const __m256d z139 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494734), z17, z137);
        const __m256d z140 = _mm256_fmadd_pd(_ZW12_s, _mm256_permute_pd(z26, 0x5), z138);
        const __m256d z37 = _mm256_add_pd(z36, z16);
        const __m256d z49 = _mm256_fnmadd_pd(_mm256_set1_pd(0.10452846326765333), z18, z47);
        const __m256d z50 = _mm256_fmadd_pd(_ZW7_s, _mm256_permute_pd(z28, 0x5), z48);
        const __m256d z65 = _mm256_fnmadd_pd(_mm256_set1_pd(0.97814760073380569), z18, z63);
        const __m256d z66 = _mm256_fnmadd_pd(_ZW8_s, _mm256_permute_pd(z28, 0x5), z64);
        const __m256d z80 = _mm256_fnmadd_pd(_ZW14_s, _mm256_permute_pd(z26, 0x5), z78);
        const __m256d z81 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494723), z18, z79);
        const __m256d z96 = _mm256_fmadd_pd(_mm256_set1_pd(0.91354545764260087), z18, z94);
        const __m256d z97 = _mm256_fmadd_pd(_ZW9_s, _mm256_permute_pd(z28, 0x5), z95);
        const __m256d z109 = _mm256_fnmadd_pd(_ZW15_s, _mm256_permute_pd(z24, 0x5), z107);
        const __m256d z111 = _mm256_fnmadd_pd(_mm256_set1_pd(0.49999999999999978), z18, z110);
        const __m256d z125 = _mm256_fmadd_pd(_ZW11_s, _mm256_permute_pd(z26, 0x5), z123);
        const __m256d z126 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494756), z18, z124);
        const __m256d z141 = _mm256_fmadd_pd(_mm256_set1_pd(0.66913060635885846), z18, z139);
        const __m256d z142 = _mm256_fnmadd_pd(_ZW16_s, _mm256_permute_pd(z28, 0x5), z140);
        const __m256d z38 = _mm256_add_pd(z37, z17);
        const __m256d z51 = _mm256_fnmadd_pd(_mm256_set1_pd(0.49999999999999978), z19, z49);
        const __m256d z52 = _mm256_fmadd_pd(_ZW17_s, _mm256_permute_pd(z30, 0x5), z50);
        const __m256d z67 = _mm256_fnmadd_pd(_mm256_set1_pd(0.50000000000000044), z19, z65);
        const __m256d z68 = _mm256_fnmadd_pd(_ZW15_s, _mm256_permute_pd(z30, 0x5), z66);
        const __m256d z82 = _mm256_fnmadd_pd(_ZW13_s, _mm256_permute_pd(z28, 0x5), z80);
        const __m256d z83 = _mm256_add_pd(z81, z19);
        const __m256d z98 = _mm256_fnmadd_pd(_mm256_set1_pd(0.49999999999999978), z19, z96);
        const __m256d z99 = _mm256_fmadd_pd(_ZW17_s, _mm256_permute_pd(z30, 0x5), z97);
        const __m256d z112 = _mm256_fmadd_pd(_ZW17_s, _mm256_permute_pd(z28, 0x5), z109);
        const __m256d z113 = _mm256_fnmadd_pd(_mm256_set1_pd(0.50000000000000044), z19, z111);
        const __m256d z127 = _mm256_fnmadd_pd(_ZW14_s, _mm256_permute_pd(z28, 0x5), z125);
        const __m256d z128 = _mm256_add_pd(z126, z19);
        const __m256d z143 = _mm256_fnmadd_pd(_mm256_set1_pd(0.49999999999999978), z19, z141);
        const __m256d z144 = _mm256_fmadd_pd(_ZW17_s, _mm256_permute_pd(z30, 0x5), z142);
        const __m256d z39 = _mm256_add_pd(z38, z18);
        const __m256d z53 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494734), z20, z51);
        const __m256d z54 = _mm256_fmadd_pd(_ZW12_s, _mm256_permute_pd(z32, 0x5), z52);
        const __m256d z69 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494723), z20, z67);
        const __m256d z70 = _mm256_fnmadd_pd(_ZW13_s, _mm256_permute_pd(z32, 0x5), z68);
        const __m256d z84 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494745), z20, z83);
        const __m256d z85 = _mm256_fmadd_pd(_ZW11_s, _mm256_permute_pd(z32, 0x5), z82);
        const __m256d z100 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494756), z20, z98);
        const __m256d z101 = _mm256_fnmadd_pd(_ZW14_s, _mm256_permute_pd(z32, 0x5), z99);
        const __m256d z114 = _mm256_fnmadd_pd(_ZW15_s, _mm256_permute_pd(z30, 0x5), z112);
        const __m256d z115 = _mm256_add_pd(z113, z20);
        const __m256d z129 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494734), z20, z128);
        const __m256d z130 = _mm256_fmadd_pd(_ZW12_s, _mm256_permute_pd(z32, 0x5), z127);
        const __m256d z145 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494723), z20, z143);
        const __m256d z146 = _mm256_fnmadd_pd(_ZW13_s, _mm256_permute_pd(z32, 0x5), z144);
        const __m256d z40 = _mm256_add_pd(z39, z19);
        const __m256d z55 = _mm256_fnmadd_pd(_mm256_set1_pd(0.97814760073380569), z21, z53);
        const __m256d z56 = _mm256_fmadd_pd(_ZW18_s, _mm256_permute_pd(z34, 0x5), z54);
        const __m256d z71 = _mm256_fmadd_pd(_mm256_set1_pd(0.91354545764260098), z21, z69);
        const __m256d z72 = _mm256_fnmadd_pd(_ZW9_s, _mm256_permute_pd(z34, 0x5), z70);
        const __m256d z86 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494734), z21, z84);
        const __m256d z87 = _mm256_fmadd_pd(_ZW12_s, _mm256_permute_pd(z34, 0x5), z85);
        const __m256d z102 = _mm256_fmadd_pd(_mm256_set1_pd(0.66913060635885846), z21, z100);
        const __m256d z103 = _mm256_fnmadd_pd(_ZW16_s, _mm256_permute_pd(z34, 0x5), z101);
        const __m256d z116 = _mm256_fnmadd_pd(_mm256_set1_pd(0.49999999999999978), z21, z115);
        const __m256d z117 = _mm256_fmadd_pd(_ZW17_s, _mm256_permute_pd(z34, 0x5), z114);
        const __m256d z131 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494723), z21, z129);
        const __m256d z132 = _mm256_fnmadd_pd(_ZW13_s, _mm256_permute_pd(z34, 0x5), z130);
        const __m256d z147 = _mm256_fnmadd_pd(_mm256_set1_pd(0.10452846326765333), z21, z145);
        const __m256d z148 = _mm256_fmadd_pd(_ZW7_s, _mm256_permute_pd(z34, 0x5), z146);
        const __m256d z41 = _mm256_add_pd(z40, z20);
        const __m256d z42 = _mm256_add_pd(z41, z21);
        const __m256d z57 = _mm256_sub_pd(z55, z56);
        const __m256d z164 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[208]), z57, _mm256_mul_pd(_mm256_loadu_pd(&twp[216]), _mm256_permute_pd(z57, 0x5)));
        const __m256d z58 = _mm256_add_pd(z55, z56);
        const __m256d z151 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[0]), z58, _mm256_mul_pd(_mm256_loadu_pd(&twp[8]), _mm256_permute_pd(z58, 0x5)));
        const __m256d z73 = _mm256_sub_pd(z71, z72);
        const __m256d z163 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[192]), z73, _mm256_mul_pd(_mm256_loadu_pd(&twp[200]), _mm256_permute_pd(z73, 0x5)));
        const __m256d z74 = _mm256_add_pd(z71, z72);
        const __m256d z152 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[16]), z74, _mm256_mul_pd(_mm256_loadu_pd(&twp[24]), _mm256_permute_pd(z74, 0x5)));
        const __m256d z88 = _mm256_sub_pd(z86, z87);
        const __m256d z162 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[176]), z88, _mm256_mul_pd(_mm256_loadu_pd(&twp[184]), _mm256_permute_pd(z88, 0x5)));
        const __m256d z89 = _mm256_add_pd(z86, z87);
        const __m256d z153 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[32]), z89, _mm256_mul_pd(_mm256_loadu_pd(&twp[40]), _mm256_permute_pd(z89, 0x5)));
        const __m256d z104 = _mm256_sub_pd(z102, z103);
        const __m256d z161 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[160]), z104, _mm256_mul_pd(_mm256_loadu_pd(&twp[168]), _mm256_permute_pd(z104, 0x5)));
        const __m256d z105 = _mm256_add_pd(z102, z103);
        const __m256d z154 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[48]), z105, _mm256_mul_pd(_mm256_loadu_pd(&twp[56]), _mm256_permute_pd(z105, 0x5)));
        const __m256d z118 = _mm256_sub_pd(z116, z117);
        const __m256d z160 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[144]), z118, _mm256_mul_pd(_mm256_loadu_pd(&twp[152]), _mm256_permute_pd(z118, 0x5)));
        const __m256d z119 = _mm256_add_pd(z116, z117);
        const __m256d z155 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[64]), z119, _mm256_mul_pd(_mm256_loadu_pd(&twp[72]), _mm256_permute_pd(z119, 0x5)));
        const __m256d z133 = _mm256_sub_pd(z131, z132);
        const __m256d z159 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[128]), z133, _mm256_mul_pd(_mm256_loadu_pd(&twp[136]), _mm256_permute_pd(z133, 0x5)));
        const __m256d z134 = _mm256_add_pd(z131, z132);
        const __m256d z156 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[80]), z134, _mm256_mul_pd(_mm256_loadu_pd(&twp[88]), _mm256_permute_pd(z134, 0x5)));
        const __m256d z149 = _mm256_sub_pd(z147, z148);
        const __m256d z158 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[112]), z149, _mm256_mul_pd(_mm256_loadu_pd(&twp[120]), _mm256_permute_pd(z149, 0x5)));
        const __m256d z150 = _mm256_add_pd(z147, z148);
        const __m256d z157 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[96]), z150, _mm256_mul_pd(_mm256_loadu_pd(&twp[104]), _mm256_permute_pd(z150, 0x5)));
        _mm256_storeu_pd(&zout[2*((size_t)0*OLs + k)], z42);
        _mm256_storeu_pd(&zout[2*((size_t)1*OLs + k)], z151);
        _mm256_storeu_pd(&zout[2*((size_t)2*OLs + k)], z152);
        _mm256_storeu_pd(&zout[2*((size_t)3*OLs + k)], z153);
        _mm256_storeu_pd(&zout[2*((size_t)4*OLs + k)], z154);
        _mm256_storeu_pd(&zout[2*((size_t)5*OLs + k)], z155);
        _mm256_storeu_pd(&zout[2*((size_t)6*OLs + k)], z156);
        _mm256_storeu_pd(&zout[2*((size_t)7*OLs + k)], z157);
        _mm256_storeu_pd(&zout[2*((size_t)8*OLs + k)], z158);
        _mm256_storeu_pd(&zout[2*((size_t)9*OLs + k)], z159);
        _mm256_storeu_pd(&zout[2*((size_t)10*OLs + k)], z160);
        _mm256_storeu_pd(&zout[2*((size_t)11*OLs + k)], z161);
        _mm256_storeu_pd(&zout[2*((size_t)12*OLs + k)], z162);
        _mm256_storeu_pd(&zout[2*((size_t)13*OLs + k)], z163);
        _mm256_storeu_pd(&zout[2*((size_t)14*OLs + k)], z164);
        k += 2;
    }
    if (k < count) {  /* ladder: xmm pass, 1 complex */
        const double *twp = tw_re + (k / 4) * (size_t)224 + 2 * (k % 4);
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
        const __m128d z13 = _mm_loadu_pd(&zin[2*((size_t)13*Ls + k)]);
        const __m128d z14 = _mm_loadu_pd(&zin[2*((size_t)14*Ls + k)]);
        const __m128d z34 = _mm_sub_pd(z7, z8);
        const __m128d z21 = _mm_add_pd(z7, z8);
        const __m128d z32 = _mm_sub_pd(z6, z9);
        const __m128d z20 = _mm_add_pd(z6, z9);
        const __m128d z30 = _mm_sub_pd(z5, z10);
        const __m128d z19 = _mm_add_pd(z5, z10);
        const __m128d z28 = _mm_sub_pd(z4, z11);
        const __m128d z18 = _mm_add_pd(z4, z11);
        const __m128d z26 = _mm_sub_pd(z3, z12);
        const __m128d z17 = _mm_add_pd(z3, z12);
        const __m128d z24 = _mm_sub_pd(z2, z13);
        const __m128d z16 = _mm_add_pd(z2, z13);
        const __m128d z22 = _mm_sub_pd(z1, z14);
        const __m128d z15 = _mm_add_pd(z1, z14);
        const __m128d z23 = _mm_xor_pd(_mm_permute_pd(z22, 0x1), _M_RE_n);
        const __m128d z43 = _mm_fmadd_pd(_mm_set1_pd(0.91354545764260087), z15, z0);
        const __m128d z44 = _mm_mul_pd(_ZW19_c, z23);
        const __m128d z59 = _mm_fmadd_pd(_mm_set1_pd(0.66913060635885824), z15, z0);
        const __m128d z60 = _mm_mul_pd(_ZW20_c, z23);
        const __m128d z75 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494745), z15, z0);
        const __m128d z90 = _mm_fnmadd_pd(_mm_set1_pd(0.10452846326765333), z15, z0);
        const __m128d z91 = _mm_mul_pd(_ZW21_c, z23);
        const __m128d z106 = _mm_fnmadd_pd(_mm_set1_pd(0.49999999999999978), z15, z0);
        const __m128d z120 = _mm_fnmadd_pd(_mm_set1_pd(0.80901699437494734), z15, z0);
        const __m128d z135 = _mm_fnmadd_pd(_mm_set1_pd(0.97814760073380569), z15, z0);
        const __m128d z136 = _mm_mul_pd(_ZW22_c, z23);
        const __m128d z76 = _mm_mul_pd(_ZW23_c, z23);
        const __m128d z121 = _mm_mul_pd(_ZW24_c, z23);
        const __m128d z45 = _mm_fmadd_pd(_mm_set1_pd(0.66913060635885824), z16, z43);
        const __m128d z46 = _mm_fmadd_pd(_ZW25_s, _mm_permute_pd(z24, 0x1), z44);
        const __m128d z61 = _mm_fnmadd_pd(_mm_set1_pd(0.10452846326765333), z16, z59);
        const __m128d z62 = _mm_fmadd_pd(_ZW26_s, _mm_permute_pd(z24, 0x1), z60);
        const __m128d z77 = _mm_fnmadd_pd(_mm_set1_pd(0.80901699437494734), z16, z75);
        const __m128d z92 = _mm_fnmadd_pd(_mm_set1_pd(0.97814760073380569), z16, z90);
        const __m128d z93 = _mm_fnmadd_pd(_ZW27_s, _mm_permute_pd(z24, 0x1), z91);
        const __m128d z108 = _mm_fnmadd_pd(_mm_set1_pd(0.50000000000000044), z16, z106);
        const __m128d z122 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494723), z16, z120);
        const __m128d z137 = _mm_fmadd_pd(_mm_set1_pd(0.91354545764260098), z16, z135);
        const __m128d z138 = _mm_fnmadd_pd(_ZW28_s, _mm_permute_pd(z24, 0x1), z136);
        const __m128d z36 = _mm_add_pd(z0, z15);
        const __m128d z107 = _mm_mul_pd(_ZW29_c, z23);
        const __m128d z47 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494745), z17, z45);
        const __m128d z48 = _mm_fmadd_pd(_ZW30_s, _mm_permute_pd(z26, 0x1), z46);
        const __m128d z63 = _mm_fnmadd_pd(_mm_set1_pd(0.80901699437494734), z17, z61);
        const __m128d z64 = _mm_fmadd_pd(_ZW31_s, _mm_permute_pd(z26, 0x1), z62);
        const __m128d z78 = _mm_fmadd_pd(_ZW31_s, _mm_permute_pd(z24, 0x1), z76);
        const __m128d z79 = _mm_fnmadd_pd(_mm_set1_pd(0.80901699437494756), z17, z77);
        const __m128d z94 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494723), z17, z92);
        const __m128d z95 = _mm_fnmadd_pd(_ZW32_s, _mm_permute_pd(z26, 0x1), z93);
        const __m128d z110 = _mm_add_pd(z108, z17);
        const __m128d z123 = _mm_fnmadd_pd(_ZW32_s, _mm_permute_pd(z24, 0x1), z121);
        const __m128d z124 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494745), z17, z122);
        const __m128d z139 = _mm_fnmadd_pd(_mm_set1_pd(0.80901699437494734), z17, z137);
        const __m128d z140 = _mm_fmadd_pd(_ZW31_s, _mm_permute_pd(z26, 0x1), z138);
        const __m128d z37 = _mm_add_pd(z36, z16);
        const __m128d z49 = _mm_fnmadd_pd(_mm_set1_pd(0.10452846326765333), z18, z47);
        const __m128d z50 = _mm_fmadd_pd(_ZW26_s, _mm_permute_pd(z28, 0x1), z48);
        const __m128d z65 = _mm_fnmadd_pd(_mm_set1_pd(0.97814760073380569), z18, z63);
        const __m128d z66 = _mm_fnmadd_pd(_ZW27_s, _mm_permute_pd(z28, 0x1), z64);
        const __m128d z80 = _mm_fnmadd_pd(_ZW33_s, _mm_permute_pd(z26, 0x1), z78);
        const __m128d z81 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494723), z18, z79);
        const __m128d z96 = _mm_fmadd_pd(_mm_set1_pd(0.91354545764260087), z18, z94);
        const __m128d z97 = _mm_fmadd_pd(_ZW28_s, _mm_permute_pd(z28, 0x1), z95);
        const __m128d z109 = _mm_fnmadd_pd(_ZW34_s, _mm_permute_pd(z24, 0x1), z107);
        const __m128d z111 = _mm_fnmadd_pd(_mm_set1_pd(0.49999999999999978), z18, z110);
        const __m128d z125 = _mm_fmadd_pd(_ZW30_s, _mm_permute_pd(z26, 0x1), z123);
        const __m128d z126 = _mm_fnmadd_pd(_mm_set1_pd(0.80901699437494756), z18, z124);
        const __m128d z141 = _mm_fmadd_pd(_mm_set1_pd(0.66913060635885846), z18, z139);
        const __m128d z142 = _mm_fnmadd_pd(_ZW35_s, _mm_permute_pd(z28, 0x1), z140);
        const __m128d z38 = _mm_add_pd(z37, z17);
        const __m128d z51 = _mm_fnmadd_pd(_mm_set1_pd(0.49999999999999978), z19, z49);
        const __m128d z52 = _mm_fmadd_pd(_ZW36_s, _mm_permute_pd(z30, 0x1), z50);
        const __m128d z67 = _mm_fnmadd_pd(_mm_set1_pd(0.50000000000000044), z19, z65);
        const __m128d z68 = _mm_fnmadd_pd(_ZW34_s, _mm_permute_pd(z30, 0x1), z66);
        const __m128d z82 = _mm_fnmadd_pd(_ZW32_s, _mm_permute_pd(z28, 0x1), z80);
        const __m128d z83 = _mm_add_pd(z81, z19);
        const __m128d z98 = _mm_fnmadd_pd(_mm_set1_pd(0.49999999999999978), z19, z96);
        const __m128d z99 = _mm_fmadd_pd(_ZW36_s, _mm_permute_pd(z30, 0x1), z97);
        const __m128d z112 = _mm_fmadd_pd(_ZW36_s, _mm_permute_pd(z28, 0x1), z109);
        const __m128d z113 = _mm_fnmadd_pd(_mm_set1_pd(0.50000000000000044), z19, z111);
        const __m128d z127 = _mm_fnmadd_pd(_ZW33_s, _mm_permute_pd(z28, 0x1), z125);
        const __m128d z128 = _mm_add_pd(z126, z19);
        const __m128d z143 = _mm_fnmadd_pd(_mm_set1_pd(0.49999999999999978), z19, z141);
        const __m128d z144 = _mm_fmadd_pd(_ZW36_s, _mm_permute_pd(z30, 0x1), z142);
        const __m128d z39 = _mm_add_pd(z38, z18);
        const __m128d z53 = _mm_fnmadd_pd(_mm_set1_pd(0.80901699437494734), z20, z51);
        const __m128d z54 = _mm_fmadd_pd(_ZW31_s, _mm_permute_pd(z32, 0x1), z52);
        const __m128d z69 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494723), z20, z67);
        const __m128d z70 = _mm_fnmadd_pd(_ZW32_s, _mm_permute_pd(z32, 0x1), z68);
        const __m128d z84 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494745), z20, z83);
        const __m128d z85 = _mm_fmadd_pd(_ZW30_s, _mm_permute_pd(z32, 0x1), z82);
        const __m128d z100 = _mm_fnmadd_pd(_mm_set1_pd(0.80901699437494756), z20, z98);
        const __m128d z101 = _mm_fnmadd_pd(_ZW33_s, _mm_permute_pd(z32, 0x1), z99);
        const __m128d z114 = _mm_fnmadd_pd(_ZW34_s, _mm_permute_pd(z30, 0x1), z112);
        const __m128d z115 = _mm_add_pd(z113, z20);
        const __m128d z129 = _mm_fnmadd_pd(_mm_set1_pd(0.80901699437494734), z20, z128);
        const __m128d z130 = _mm_fmadd_pd(_ZW31_s, _mm_permute_pd(z32, 0x1), z127);
        const __m128d z145 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494723), z20, z143);
        const __m128d z146 = _mm_fnmadd_pd(_ZW32_s, _mm_permute_pd(z32, 0x1), z144);
        const __m128d z40 = _mm_add_pd(z39, z19);
        const __m128d z55 = _mm_fnmadd_pd(_mm_set1_pd(0.97814760073380569), z21, z53);
        const __m128d z56 = _mm_fmadd_pd(_ZW37_s, _mm_permute_pd(z34, 0x1), z54);
        const __m128d z71 = _mm_fmadd_pd(_mm_set1_pd(0.91354545764260098), z21, z69);
        const __m128d z72 = _mm_fnmadd_pd(_ZW28_s, _mm_permute_pd(z34, 0x1), z70);
        const __m128d z86 = _mm_fnmadd_pd(_mm_set1_pd(0.80901699437494734), z21, z84);
        const __m128d z87 = _mm_fmadd_pd(_ZW31_s, _mm_permute_pd(z34, 0x1), z85);
        const __m128d z102 = _mm_fmadd_pd(_mm_set1_pd(0.66913060635885846), z21, z100);
        const __m128d z103 = _mm_fnmadd_pd(_ZW35_s, _mm_permute_pd(z34, 0x1), z101);
        const __m128d z116 = _mm_fnmadd_pd(_mm_set1_pd(0.49999999999999978), z21, z115);
        const __m128d z117 = _mm_fmadd_pd(_ZW36_s, _mm_permute_pd(z34, 0x1), z114);
        const __m128d z131 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494723), z21, z129);
        const __m128d z132 = _mm_fnmadd_pd(_ZW32_s, _mm_permute_pd(z34, 0x1), z130);
        const __m128d z147 = _mm_fnmadd_pd(_mm_set1_pd(0.10452846326765333), z21, z145);
        const __m128d z148 = _mm_fmadd_pd(_ZW26_s, _mm_permute_pd(z34, 0x1), z146);
        const __m128d z41 = _mm_add_pd(z40, z20);
        const __m128d z42 = _mm_add_pd(z41, z21);
        const __m128d z57 = _mm_sub_pd(z55, z56);
        const __m128d z164 = _mm_fmadd_pd(_mm_loadu_pd(&twp[208]), z57, _mm_mul_pd(_mm_loadu_pd(&twp[216]), _mm_permute_pd(z57, 0x1)));
        const __m128d z58 = _mm_add_pd(z55, z56);
        const __m128d z151 = _mm_fmadd_pd(_mm_loadu_pd(&twp[0]), z58, _mm_mul_pd(_mm_loadu_pd(&twp[8]), _mm_permute_pd(z58, 0x1)));
        const __m128d z73 = _mm_sub_pd(z71, z72);
        const __m128d z163 = _mm_fmadd_pd(_mm_loadu_pd(&twp[192]), z73, _mm_mul_pd(_mm_loadu_pd(&twp[200]), _mm_permute_pd(z73, 0x1)));
        const __m128d z74 = _mm_add_pd(z71, z72);
        const __m128d z152 = _mm_fmadd_pd(_mm_loadu_pd(&twp[16]), z74, _mm_mul_pd(_mm_loadu_pd(&twp[24]), _mm_permute_pd(z74, 0x1)));
        const __m128d z88 = _mm_sub_pd(z86, z87);
        const __m128d z162 = _mm_fmadd_pd(_mm_loadu_pd(&twp[176]), z88, _mm_mul_pd(_mm_loadu_pd(&twp[184]), _mm_permute_pd(z88, 0x1)));
        const __m128d z89 = _mm_add_pd(z86, z87);
        const __m128d z153 = _mm_fmadd_pd(_mm_loadu_pd(&twp[32]), z89, _mm_mul_pd(_mm_loadu_pd(&twp[40]), _mm_permute_pd(z89, 0x1)));
        const __m128d z104 = _mm_sub_pd(z102, z103);
        const __m128d z161 = _mm_fmadd_pd(_mm_loadu_pd(&twp[160]), z104, _mm_mul_pd(_mm_loadu_pd(&twp[168]), _mm_permute_pd(z104, 0x1)));
        const __m128d z105 = _mm_add_pd(z102, z103);
        const __m128d z154 = _mm_fmadd_pd(_mm_loadu_pd(&twp[48]), z105, _mm_mul_pd(_mm_loadu_pd(&twp[56]), _mm_permute_pd(z105, 0x1)));
        const __m128d z118 = _mm_sub_pd(z116, z117);
        const __m128d z160 = _mm_fmadd_pd(_mm_loadu_pd(&twp[144]), z118, _mm_mul_pd(_mm_loadu_pd(&twp[152]), _mm_permute_pd(z118, 0x1)));
        const __m128d z119 = _mm_add_pd(z116, z117);
        const __m128d z155 = _mm_fmadd_pd(_mm_loadu_pd(&twp[64]), z119, _mm_mul_pd(_mm_loadu_pd(&twp[72]), _mm_permute_pd(z119, 0x1)));
        const __m128d z133 = _mm_sub_pd(z131, z132);
        const __m128d z159 = _mm_fmadd_pd(_mm_loadu_pd(&twp[128]), z133, _mm_mul_pd(_mm_loadu_pd(&twp[136]), _mm_permute_pd(z133, 0x1)));
        const __m128d z134 = _mm_add_pd(z131, z132);
        const __m128d z156 = _mm_fmadd_pd(_mm_loadu_pd(&twp[80]), z134, _mm_mul_pd(_mm_loadu_pd(&twp[88]), _mm_permute_pd(z134, 0x1)));
        const __m128d z149 = _mm_sub_pd(z147, z148);
        const __m128d z158 = _mm_fmadd_pd(_mm_loadu_pd(&twp[112]), z149, _mm_mul_pd(_mm_loadu_pd(&twp[120]), _mm_permute_pd(z149, 0x1)));
        const __m128d z150 = _mm_add_pd(z147, z148);
        const __m128d z157 = _mm_fmadd_pd(_mm_loadu_pd(&twp[96]), z150, _mm_mul_pd(_mm_loadu_pd(&twp[104]), _mm_permute_pd(z150, 0x1)));
        _mm_storeu_pd(&zout[2*((size_t)0*OLs + k)], z42);
        _mm_storeu_pd(&zout[2*((size_t)1*OLs + k)], z151);
        _mm_storeu_pd(&zout[2*((size_t)2*OLs + k)], z152);
        _mm_storeu_pd(&zout[2*((size_t)3*OLs + k)], z153);
        _mm_storeu_pd(&zout[2*((size_t)4*OLs + k)], z154);
        _mm_storeu_pd(&zout[2*((size_t)5*OLs + k)], z155);
        _mm_storeu_pd(&zout[2*((size_t)6*OLs + k)], z156);
        _mm_storeu_pd(&zout[2*((size_t)7*OLs + k)], z157);
        _mm_storeu_pd(&zout[2*((size_t)8*OLs + k)], z158);
        _mm_storeu_pd(&zout[2*((size_t)9*OLs + k)], z159);
        _mm_storeu_pd(&zout[2*((size_t)10*OLs + k)], z160);
        _mm_storeu_pd(&zout[2*((size_t)11*OLs + k)], z161);
        _mm_storeu_pd(&zout[2*((size_t)12*OLs + k)], z162);
        _mm_storeu_pd(&zout[2*((size_t)13*OLs + k)], z163);
        _mm_storeu_pd(&zout[2*((size_t)14*OLs + k)], z164);
    }
}
