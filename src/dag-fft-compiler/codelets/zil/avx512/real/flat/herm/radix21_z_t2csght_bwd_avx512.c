/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix21_z_t2csght_bwd_avx512 - a 21-point backward DFT with twiddles that the kernel generates,
 * on columns that stand a stride apart, for all the groups of a stage in one call, at the edge of
 * a half spectrum.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns k: the backward DFT of the 21 legs zin[2*(l*Ls + k*Gs)] is taken,
 *   and then output p, for p = 1..20, is multiplied by its twiddle. Output p of column k goes to
 *   zout[2*(p*OLs + k*OGs)]. A column is one block of a stage of the flat chain: the columns
 *   stand Gs apart in the input and OGs apart in the output. The backward DFT is not normalized.
 *   The twiddles are generated from two tables. tw_re, for the stage: for each group of 4
 *   columns, one record for each base twiddle of the radix (4 of them), with the step of the
 *   twiddle from column to column raised to the base. tw_im, for the call: the twiddle of the
 *   first column raised to each base. The kernel forms a base twiddle as the product of the two,
 *   and the twiddles of the other legs from the bases. A record is 16 values: the cosines of the
 *   columns, each twice, then their sines with alternating sign.
 *   The exported function runs a whole stage in one call: Gs groups of `count` columns. Group g
 *   reads its columns from zin + 2*g*count*21*Ls and writes them at zout + 2*obase[g*count],
 *   where obase is a table of positions that is passed as the second argument; its part of tw_im
 *   starts 64*g values in. All this is repeated for the Ls positions inside a block. This is the
 *   first backward stage of a real transform: the loads read the half spectrum, and an input of
 *   the other half is the conjugate of its mirror, which the fourth argument locates.
 *   Any count of at least 1. The main loop takes 4 columns for each iteration; what it leaves:
 *   two columns in one 256-bit pass, and then one in a 128-bit pass.
 *   The odd transform is taken in passes. Pass 1 forms the sums and the differences of the pairs
 *   of legs l and 21 - l, stores output 0, and parks the pairs in the array S[] on the stack. The
 *   later passes each take a block of 6 pairs of outputs p and 21 - p and read the parked values
 *   back. So the kernel holds about 12 values at once, where a body of one pass opens the sums of
 *   all 21 outputs together.
 *
 * Figures, one iteration of the main loop: 4 columns
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             214: 50 add/sub, 60 mul, 80 fused multiply-add, 24 sign flips
 *   shuffles               74
 *   loads / stores         62 / 63, and 20 broadcasts of a scalar
 *   values alive at once   62 at most, in the order written
 *   stack, GCC 16.2 -O3    151 stores, 187 reads (whole function, widest registers, S[] included)
 *
 * Made by
 *   gen_radix.exe 21 --cil-t2csght --cil-bwd --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m512d _M_IM = { 0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0 };  /* conj at the mirror */
static const __m128d _M_IM_n = { 0.0, -0.0 };  /* tail twin */
static const __m256d _M_IM_y = { 0.0, -0.0, 0.0, -0.0 };  /* conj at the mirror, ymm tail twin */
static const __m512d _M_RE = { -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0 };  /* negate re lanes: x*(+i) */
static const __m128d _M_RE_n = { -0.0, 0.0 };  /* tail twin */
static const __m256d _M_RE_y = { -0.0, 0.0, -0.0, 0.0 };  /* ymm tail twin */
static const __m256d _ZW0_c = { 0.29475517441090421, 0.29475517441090421, 0.29475517441090421, 0.29475517441090421 };
static const __m256d _ZW0_s = { -0, 0, -0, 0 };
static const __m256d _ZW1_c = { 0.56332005806362206, 0.56332005806362206, 0.56332005806362206, 0.56332005806362206 };
static const __m256d _ZW1_s = { -0, 0, -0, 0 };
static const __m256d _ZW10_c = { 1, 1, 1, 1 };
static const __m256d _ZW10_s = { -0.93087374864420425, 0.93087374864420425, -0.93087374864420425, 0.93087374864420425 };
static const __m256d _ZW11_c = { 1, 1, 1, 1 };
static const __m256d _ZW11_s = { -0.68017273777091936, 0.68017273777091936, -0.68017273777091936, 0.68017273777091936 };
static const __m256d _ZW12_c = { 1, 1, 1, 1 };
static const __m256d _ZW12_s = { -0.14904226617617472, 0.14904226617617472, -0.14904226617617472, 0.14904226617617472 };
static const __m256d _ZW13_c = { 1, 1, 1, 1 };
static const __m256d _ZW13_s = { -0.99720379718118013, 0.99720379718118013, -0.99720379718118013, 0.99720379718118013 };
static const __m256d _ZW14_c = { 1, 1, 1, 1 };
static const __m256d _ZW14_s = { -0.29475517441090471, 0.29475517441090471, -0.29475517441090471, 0.29475517441090471 };
static const __m256d _ZW15_c = { 1, 1, 1, 1 };
static const __m256d _ZW15_s = { -0.7818314824680298, 0.7818314824680298, -0.7818314824680298, 0.7818314824680298 };
static const __m256d _ZW16_c = { 1, 1, 1, 1 };
static const __m256d _ZW16_s = { -0.97492791218182362, 0.97492791218182362, -0.97492791218182362, 0.97492791218182362 };
static const __m256d _ZW17_c = { 1, 1, 1, 1 };
static const __m256d _ZW17_s = { -0.43388373911755801, 0.43388373911755801, -0.43388373911755801, 0.43388373911755801 };
static const __m256d _ZW18_c = { 1, 1, 1, 1 };
static const __m256d _ZW18_s = { -0.78183148246802991, 0.78183148246802991, -0.78183148246802991, 0.78183148246802991 };
static const __m256d _ZW19_c = { 1, 1, 1, 1 };
static const __m256d _ZW19_s = { -0.43388373911755823, 0.43388373911755823, -0.43388373911755823, 0.43388373911755823 };
static const __m256d _ZW2_c = { 0.93087374864420425, 0.93087374864420425, 0.93087374864420425, 0.93087374864420425 };
static const __m256d _ZW2_s = { -0, 0, -0, 0 };
static const __m256d _ZW20_c = { 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871 };
static const __m256d _ZW20_s = { -0, 0, -0, 0 };
static const __m256d _ZW21_c = { 1, 1, 1, 1 };
static const __m256d _ZW21_s = { -0.14904226617617403, 0.14904226617617403, -0.14904226617617403, 0.14904226617617403 };
static const __m256d _ZW22_c = { 1, 1, 1, 1 };
static const __m256d _ZW22_s = { -0.56332005806362273, 0.56332005806362273, -0.56332005806362273, 0.56332005806362273 };
static const __m256d _ZW23_c = { 1, 1, 1, 1 };
static const __m256d _ZW23_s = { -0.86602540378443837, 0.86602540378443837, -0.86602540378443837, 0.86602540378443837 };
static const __m256d _ZW24_c = { 1, 1, 1, 1 };
static const __m256d _ZW24_s = { -0.86602540378443871, 0.86602540378443871, -0.86602540378443871, 0.86602540378443871 };
static const __m256d _ZW25_c = { 1, 1, 1, 1 };
static const __m256d _ZW25_s = { -0.29475517441090421, 0.29475517441090421, -0.29475517441090421, 0.29475517441090421 };
static const __m256d _ZW26_c = { 1, 1, 1, 1 };
static const __m256d _ZW26_s = { -0.93087374864420414, 0.93087374864420414, -0.93087374864420414, 0.93087374864420414 };
static const __m128d _ZW27_c = { 0.29475517441090421, 0.29475517441090421 };
static const __m128d _ZW27_s = { -0, 0 };
static const __m128d _ZW28_c = { 0.56332005806362206, 0.56332005806362206 };
static const __m128d _ZW28_s = { -0, 0 };
static const __m128d _ZW29_c = { 0.93087374864420425, 0.93087374864420425 };
static const __m128d _ZW29_s = { -0, 0 };
static const __m256d _ZW3_c = { 0.99720379718118013, 0.99720379718118013, 0.99720379718118013, 0.99720379718118013 };
static const __m256d _ZW3_s = { -0, 0, -0, 0 };
static const __m128d _ZW30_c = { 0.99720379718118013, 0.99720379718118013 };
static const __m128d _ZW30_s = { -0, 0 };
static const __m128d _ZW31_c = { 0.68017273777091936, 0.68017273777091936 };
static const __m128d _ZW31_s = { -0, 0 };
static const __m128d _ZW32_c = { 0.14904226617617472, 0.14904226617617472 };
static const __m128d _ZW32_s = { -0, 0 };
static const __m128d _ZW33_c = { 0.7818314824680298, 0.7818314824680298 };
static const __m128d _ZW33_s = { -0, 0 };
static const __m128d _ZW34_c = { 0.97492791218182362, 0.97492791218182362 };
static const __m128d _ZW34_s = { -0, 0 };
static const __m128d _ZW35_c = { 0.43388373911755823, 0.43388373911755823 };
static const __m128d _ZW35_s = { -0, 0 };
static const __m128d _ZW36_c = { 1, 1 };
static const __m128d _ZW36_s = { -0.56332005806362206, 0.56332005806362206 };
static const __m128d _ZW37_c = { 1, 1 };
static const __m128d _ZW37_s = { -0.93087374864420425, 0.93087374864420425 };
static const __m128d _ZW38_c = { 1, 1 };
static const __m128d _ZW38_s = { -0.68017273777091936, 0.68017273777091936 };
static const __m128d _ZW39_c = { 1, 1 };
static const __m128d _ZW39_s = { -0.14904226617617472, 0.14904226617617472 };
static const __m256d _ZW4_c = { 0.68017273777091936, 0.68017273777091936, 0.68017273777091936, 0.68017273777091936 };
static const __m256d _ZW4_s = { -0, 0, -0, 0 };
static const __m128d _ZW40_c = { 1, 1 };
static const __m128d _ZW40_s = { -0.99720379718118013, 0.99720379718118013 };
static const __m128d _ZW41_c = { 1, 1 };
static const __m128d _ZW41_s = { -0.29475517441090471, 0.29475517441090471 };
static const __m128d _ZW42_c = { 1, 1 };
static const __m128d _ZW42_s = { -0.7818314824680298, 0.7818314824680298 };
static const __m128d _ZW43_c = { 1, 1 };
static const __m128d _ZW43_s = { -0.97492791218182362, 0.97492791218182362 };
static const __m128d _ZW44_c = { 1, 1 };
static const __m128d _ZW44_s = { -0.43388373911755801, 0.43388373911755801 };
static const __m128d _ZW45_c = { 1, 1 };
static const __m128d _ZW45_s = { -0.78183148246802991, 0.78183148246802991 };
static const __m128d _ZW46_c = { 1, 1 };
static const __m128d _ZW46_s = { -0.43388373911755823, 0.43388373911755823 };
static const __m128d _ZW47_c = { 0.86602540378443871, 0.86602540378443871 };
static const __m128d _ZW47_s = { -0, 0 };
static const __m128d _ZW48_c = { 1, 1 };
static const __m128d _ZW48_s = { -0.14904226617617403, 0.14904226617617403 };
static const __m128d _ZW49_c = { 1, 1 };
static const __m128d _ZW49_s = { -0.56332005806362273, 0.56332005806362273 };
static const __m256d _ZW5_c = { 0.14904226617617472, 0.14904226617617472, 0.14904226617617472, 0.14904226617617472 };
static const __m256d _ZW5_s = { -0, 0, -0, 0 };
static const __m128d _ZW50_c = { 1, 1 };
static const __m128d _ZW50_s = { -0.86602540378443837, 0.86602540378443837 };
static const __m128d _ZW51_c = { 1, 1 };
static const __m128d _ZW51_s = { -0.86602540378443871, 0.86602540378443871 };
static const __m128d _ZW52_c = { 1, 1 };
static const __m128d _ZW52_s = { -0.29475517441090421, 0.29475517441090421 };
static const __m128d _ZW53_c = { 1, 1 };
static const __m128d _ZW53_s = { -0.93087374864420414, 0.93087374864420414 };
static const __m256d _ZW6_c = { 0.7818314824680298, 0.7818314824680298, 0.7818314824680298, 0.7818314824680298 };
static const __m256d _ZW6_s = { -0, 0, -0, 0 };
static const __m256d _ZW7_c = { 0.97492791218182362, 0.97492791218182362, 0.97492791218182362, 0.97492791218182362 };
static const __m256d _ZW7_s = { -0, 0, -0, 0 };
static const __m256d _ZW8_c = { 0.43388373911755823, 0.43388373911755823, 0.43388373911755823, 0.43388373911755823 };
static const __m256d _ZW8_s = { -0, 0, -0, 0 };
static const __m256d _ZW9_c = { 1, 1, 1, 1 };
static const __m256d _ZW9_s = { -0.56332005806362206, 0.56332005806362206, -0.56332005806362206, 0.56332005806362206 };
/* odd blocked: the weights of output m (row m-1) at term i (column i), cos / sin of 2*pi*((i+1)*m mod 21)/21 */
static const double _ODDC_21[10][10] = {
  { 0.95557280578614068, 0.82623877431599491, 0.62348980185873359, 0.36534102436639498, 0.074730093586424393, -0.22252093395631434, -0.49999999999999978, -0.73305187182982634, -0.90096886790241903, -0.98883082622512852 },
  { 0.82623877431599491, 0.36534102436639498, -0.22252093395631434, -0.73305187182982634, -0.98883082622512852, -0.90096886790241915, -0.50000000000000044, 0.074730093586424365, 0.62348980185873337, 0.95557280578614057 },
  { 0.62348980185873359, -0.22252093395631434, -0.90096886790241903, -0.90096886790241915, -0.22252093395631459, 0.62348980185873337, 1, 0.62348980185873359, -0.22252093395631434, -0.90096886790241903 },
  { 0.36534102436639498, -0.73305187182982634, -0.90096886790241915, 0.074730093586424365, 0.95557280578614057, 0.62348980185873359, -0.49999999999999978, -0.98883082622512863, -0.22252093395631459, 0.82623877431599446 },
  { 0.074730093586424393, -0.98883082622512852, -0.22252093395631459, 0.95557280578614057, 0.36534102436639498, -0.90096886790241903, -0.50000000000000044, 0.82623877431599446, 0.62348980185873359, -0.73305187182982634 },
  { -0.22252093395631434, -0.90096886790241915, 0.62348980185873337, 0.62348980185873359, -0.90096886790241903, -0.22252093395631459, 1, -0.22252093395631434, -0.90096886790241915, 0.62348980185873337 },
  { -0.49999999999999978, -0.50000000000000044, 1, -0.49999999999999978, -0.50000000000000044, 1, -0.49999999999999978, -0.50000000000000044, 1, -0.49999999999999978 },
  { -0.73305187182982634, 0.074730093586424365, 0.62348980185873359, -0.98883082622512863, 0.82623877431599446, -0.22252093395631434, -0.50000000000000044, 0.95557280578614068, -0.90096886790241903, 0.36534102436639537 },
  { -0.90096886790241903, 0.62348980185873337, -0.22252093395631434, -0.22252093395631459, 0.62348980185873359, -0.90096886790241915, 1, -0.90096886790241903, 0.62348980185873337, -0.22252093395631434 },
  { -0.98883082622512852, 0.95557280578614057, -0.90096886790241903, 0.82623877431599446, -0.73305187182982634, 0.62348980185873337, -0.49999999999999978, 0.36534102436639537, -0.22252093395631434, 0.074730093586424365 }
};
static const double _ODDS_21[10][10] = {
  { 0.29475517441090421, 0.56332005806362206, 0.7818314824680298, 0.93087374864420425, 0.99720379718118013, 0.97492791218182362, 0.86602540378443871, 0.68017273777091936, 0.43388373911755823, 0.14904226617617472 },
  { 0.56332005806362206, 0.93087374864420425, 0.97492791218182362, 0.68017273777091936, 0.14904226617617472, -0.43388373911755801, -0.86602540378443837, -0.99720379718118013, -0.78183148246802991, -0.29475517441090471 },
  { 0.7818314824680298, 0.97492791218182362, 0.43388373911755823, -0.43388373911755801, -0.97492791218182362, -0.78183148246802991, 0, 0.7818314824680298, 0.97492791218182362, 0.43388373911755823 },
  { 0.93087374864420425, 0.68017273777091936, -0.43388373911755801, -0.99720379718118013, -0.29475517441090471, 0.7818314824680298, 0.86602540378443871, -0.14904226617617403, -0.97492791218182362, -0.56332005806362273 },
  { 0.99720379718118013, 0.14904226617617472, -0.97492791218182362, -0.29475517441090471, 0.93087374864420425, 0.43388373911755823, -0.86602540378443837, -0.56332005806362273, 0.7818314824680298, 0.68017273777091936 },
  { 0.97492791218182362, -0.43388373911755801, -0.78183148246802991, 0.7818314824680298, 0.43388373911755823, -0.97492791218182362, 0, 0.97492791218182362, -0.43388373911755801, -0.78183148246802991 },
  { 0.86602540378443871, -0.86602540378443837, 0, 0.86602540378443871, -0.86602540378443837, 0, 0.86602540378443871, -0.86602540378443837, 0, 0.86602540378443871 },
  { 0.68017273777091936, -0.99720379718118013, 0.7818314824680298, -0.14904226617617403, -0.56332005806362273, 0.97492791218182362, -0.86602540378443837, 0.29475517441090421, 0.43388373911755823, -0.93087374864420414 },
  { 0.43388373911755823, -0.78183148246802991, 0.97492791218182362, -0.97492791218182362, 0.7818314824680298, -0.43388373911755801, 0, 0.43388373911755823, -0.78183148246802991, 0.97492791218182362 },
  { 0.14904226617617472, -0.29475517441090471, 0.43388373911755823, -0.56332005806362273, 0.68017273777091936, -0.78183148246802991, 0.86602540378443871, -0.93087374864420414, 0.97492791218182362, -0.99720379718118013 }
};

static __attribute__((always_inline)) inline void _t2csght21_body(
    const double * __restrict__ zin,
    const double * __restrict__ zin_unused,
    double       * __restrict__ zout,
    double       * __restrict__ zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im; (void)Gs; (void)OGs;
    const size_t _d0 = (size_t)(zin - zout_unused) / 2;   /* this column's place in the half spectrum */
    double S[168];  /* half-DFT spill: function-scope, L1-hot across iterations */
    const __m512d _wgc0 = _mm512_loadu_pd(&tw_im[0]);
    const __m512d _wgs0 = _mm512_loadu_pd(&tw_im[8]);
    const __m512d _wgc1 = _mm512_loadu_pd(&tw_im[16]);
    const __m512d _wgs1 = _mm512_loadu_pd(&tw_im[24]);
    const __m512d _wgc2 = _mm512_loadu_pd(&tw_im[32]);
    const __m512d _wgs2 = _mm512_loadu_pd(&tw_im[40]);
    const __m512d _wgc3 = _mm512_loadu_pd(&tw_im[48]);
    const __m512d _wgs3 = _mm512_loadu_pd(&tw_im[56]);
    size_t k = 0;
    for (; k + 4 <= count; k += 4) {
        const double *twp = tw_re + (k / 4) * (size_t)64;
        const __m512d _t1c0 = _mm512_loadu_pd(&twp[0]);
        const __m512d _t1s0 = _mm512_loadu_pd(&twp[8]);
        const __m512d _wc1 = _mm512_fnmadd_pd(_t1s0, _wgs0, _mm512_mul_pd(_t1c0, _wgc0));
        const __m512d _ws1 = _mm512_fmadd_pd(_t1c0, _wgs0, _mm512_mul_pd(_t1s0, _wgc0));
        const __m512d _t1c1 = _mm512_loadu_pd(&twp[16]);
        const __m512d _t1s1 = _mm512_loadu_pd(&twp[24]);
        const __m512d _wc3 = _mm512_fnmadd_pd(_t1s1, _wgs1, _mm512_mul_pd(_t1c1, _wgc1));
        const __m512d _ws3 = _mm512_fmadd_pd(_t1c1, _wgs1, _mm512_mul_pd(_t1s1, _wgc1));
        const __m512d _t1c2 = _mm512_loadu_pd(&twp[32]);
        const __m512d _t1s2 = _mm512_loadu_pd(&twp[40]);
        const __m512d _wc9 = _mm512_fnmadd_pd(_t1s2, _wgs2, _mm512_mul_pd(_t1c2, _wgc2));
        const __m512d _ws9 = _mm512_fmadd_pd(_t1c2, _wgs2, _mm512_mul_pd(_t1s2, _wgc2));
        const __m512d _t1c3 = _mm512_loadu_pd(&twp[48]);
        const __m512d _t1s3 = _mm512_loadu_pd(&twp[56]);
        const __m512d _wc20 = _mm512_fnmadd_pd(_t1s3, _wgs3, _mm512_mul_pd(_t1c3, _wgc3));
        const __m512d _ws20 = _mm512_fmadd_pd(_t1c3, _wgs3, _mm512_mul_pd(_t1s3, _wgc3));
        const __m512d _wc2 = _mm512_fmadd_pd(_ws1, _ws3, _mm512_mul_pd(_wc1, _wc3));
        const __m512d _ws2 = _mm512_fnmadd_pd(_ws1, _wc3, _mm512_mul_pd(_wc1, _ws3));
        const __m512d _wc4 = _mm512_fnmadd_pd(_ws1, _ws3, _mm512_mul_pd(_wc1, _wc3));
        const __m512d _ws4 = _mm512_fmadd_pd(_wc1, _ws3, _mm512_mul_pd(_ws1, _wc3));
        const __m512d _wc5 = _mm512_fmadd_pd(_ws4, _ws9, _mm512_mul_pd(_wc4, _wc9));
        const __m512d _ws5 = _mm512_fnmadd_pd(_ws4, _wc9, _mm512_mul_pd(_wc4, _ws9));
        const __m512d _wc6 = _mm512_fmadd_pd(_ws3, _ws9, _mm512_mul_pd(_wc3, _wc9));
        const __m512d _ws6 = _mm512_fnmadd_pd(_ws3, _wc9, _mm512_mul_pd(_wc3, _ws9));
        const __m512d _wc7 = _mm512_fmadd_pd(_ws2, _ws9, _mm512_mul_pd(_wc2, _wc9));
        const __m512d _ws7 = _mm512_fnmadd_pd(_ws2, _wc9, _mm512_mul_pd(_wc2, _ws9));
        const __m512d _wc8 = _mm512_fmadd_pd(_ws1, _ws9, _mm512_mul_pd(_wc1, _wc9));
        const __m512d _ws8 = _mm512_fnmadd_pd(_ws1, _wc9, _mm512_mul_pd(_wc1, _ws9));
        const __m512d _wc10 = _mm512_fnmadd_pd(_ws1, _ws9, _mm512_mul_pd(_wc1, _wc9));
        const __m512d _ws10 = _mm512_fmadd_pd(_wc1, _ws9, _mm512_mul_pd(_ws1, _wc9));
        const __m512d _wc11 = _mm512_fnmadd_pd(_ws2, _ws9, _mm512_mul_pd(_wc2, _wc9));
        const __m512d _ws11 = _mm512_fmadd_pd(_wc2, _ws9, _mm512_mul_pd(_ws2, _wc9));
        const __m512d _wc12 = _mm512_fnmadd_pd(_ws3, _ws9, _mm512_mul_pd(_wc3, _wc9));
        const __m512d _ws12 = _mm512_fmadd_pd(_wc3, _ws9, _mm512_mul_pd(_ws3, _wc9));
        const __m512d _wc13 = _mm512_fnmadd_pd(_ws4, _ws9, _mm512_mul_pd(_wc4, _wc9));
        const __m512d _ws13 = _mm512_fmadd_pd(_wc4, _ws9, _mm512_mul_pd(_ws4, _wc9));
        const __m512d _wc14 = _mm512_fmadd_pd(_ws6, _ws20, _mm512_mul_pd(_wc6, _wc20));
        const __m512d _ws14 = _mm512_fnmadd_pd(_ws6, _wc20, _mm512_mul_pd(_wc6, _ws20));
        const __m512d _wc15 = _mm512_fmadd_pd(_ws5, _ws20, _mm512_mul_pd(_wc5, _wc20));
        const __m512d _ws15 = _mm512_fnmadd_pd(_ws5, _wc20, _mm512_mul_pd(_wc5, _ws20));
        const __m512d _wc16 = _mm512_fmadd_pd(_ws4, _ws20, _mm512_mul_pd(_wc4, _wc20));
        const __m512d _ws16 = _mm512_fnmadd_pd(_ws4, _wc20, _mm512_mul_pd(_wc4, _ws20));
        const __m512d _wc17 = _mm512_fmadd_pd(_ws3, _ws20, _mm512_mul_pd(_wc3, _wc20));
        const __m512d _ws17 = _mm512_fnmadd_pd(_ws3, _wc20, _mm512_mul_pd(_wc3, _ws20));
        const __m512d _wc18 = _mm512_fmadd_pd(_ws2, _ws20, _mm512_mul_pd(_wc2, _wc20));
        const __m512d _ws18 = _mm512_fnmadd_pd(_ws2, _wc20, _mm512_mul_pd(_wc2, _ws20));
        const __m512d _wc19 = _mm512_fmadd_pd(_ws1, _ws20, _mm512_mul_pd(_wc1, _wc20));
        const __m512d _ws19 = _mm512_fnmadd_pd(_ws1, _wc20, _mm512_mul_pd(_wc1, _ws20));
        /* gen2/log3: 4 bases = T1[pair] x T2, 16 legs derived */
        { /* ODD PASS 1: legs -> X[0], pairs -> S[0..20] */
        const __m512d z0 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(&zin[2*((size_t)0*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)0*Ls + (size_t)k*Gs)])), _mm256_loadu2_m128d(&zin[2*((size_t)0*Ls + ((size_t)k + 3)*Gs)], &zin[2*((size_t)0*Ls + ((size_t)k + 2)*Gs)]), 1);
        const __m512d z1 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(&zin[2*((size_t)1*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)1*Ls + (size_t)k*Gs)])), _mm256_loadu2_m128d(&zin[2*((size_t)1*Ls + ((size_t)k + 3)*Gs)], &zin[2*((size_t)1*Ls + ((size_t)k + 2)*Gs)]), 1);
        const __m512d z2 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(&zin[2*((size_t)2*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)2*Ls + (size_t)k*Gs)])), _mm256_loadu2_m128d(&zin[2*((size_t)2*Ls + ((size_t)k + 3)*Gs)], &zin[2*((size_t)2*Ls + ((size_t)k + 2)*Gs)]), 1);
        const __m512d z3 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(&zin[2*((size_t)3*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)3*Ls + (size_t)k*Gs)])), _mm256_loadu2_m128d(&zin[2*((size_t)3*Ls + ((size_t)k + 3)*Gs)], &zin[2*((size_t)3*Ls + ((size_t)k + 2)*Gs)]), 1);
        const __m512d z4 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(&zin[2*((size_t)4*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)4*Ls + (size_t)k*Gs)])), _mm256_loadu2_m128d(&zin[2*((size_t)4*Ls + ((size_t)k + 3)*Gs)], &zin[2*((size_t)4*Ls + ((size_t)k + 2)*Gs)]), 1);
        const __m512d z5 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(&zin[2*((size_t)5*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)5*Ls + (size_t)k*Gs)])), _mm256_loadu2_m128d(&zin[2*((size_t)5*Ls + ((size_t)k + 3)*Gs)], &zin[2*((size_t)5*Ls + ((size_t)k + 2)*Gs)]), 1);
        const __m512d z6 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(&zin[2*((size_t)6*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)6*Ls + (size_t)k*Gs)])), _mm256_loadu2_m128d(&zin[2*((size_t)6*Ls + ((size_t)k + 3)*Gs)], &zin[2*((size_t)6*Ls + ((size_t)k + 2)*Gs)]), 1);
        const __m512d z7 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(&zin[2*((size_t)7*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)7*Ls + (size_t)k*Gs)])), _mm256_loadu2_m128d(&zin[2*((size_t)7*Ls + ((size_t)k + 3)*Gs)], &zin[2*((size_t)7*Ls + ((size_t)k + 2)*Gs)]), 1);
        const __m512d z8 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(&zin[2*((size_t)8*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)8*Ls + (size_t)k*Gs)])), _mm256_loadu2_m128d(&zin[2*((size_t)8*Ls + ((size_t)k + 3)*Gs)], &zin[2*((size_t)8*Ls + ((size_t)k + 2)*Gs)]), 1);
        const __m512d z9 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(&zin[2*((size_t)9*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)9*Ls + (size_t)k*Gs)])), _mm256_loadu2_m128d(&zin[2*((size_t)9*Ls + ((size_t)k + 3)*Gs)], &zin[2*((size_t)9*Ls + ((size_t)k + 2)*Gs)]), 1);
        const __m512d z10 = ({ const size_t _dk0 = _d0 + ((size_t)k + 0)*Gs; const __m128d _c0 = (2*_dk0 < Ls) ? _mm_loadu_pd(&zin[2*((size_t)10*Ls + ((size_t)k + 0)*Gs)]) : _mm_xor_pd(_mm_loadu_pd(zin_unused - 2*(_dk0 + (size_t)10*Ls)), _M_IM_n); const size_t _dk1 = _d0 + ((size_t)k + 1)*Gs; const __m128d _c1 = (2*_dk1 < Ls) ? _mm_loadu_pd(&zin[2*((size_t)10*Ls + ((size_t)k + 1)*Gs)]) : _mm_xor_pd(_mm_loadu_pd(zin_unused - 2*(_dk1 + (size_t)10*Ls)), _M_IM_n); const size_t _dk2 = _d0 + ((size_t)k + 2)*Gs; const __m128d _c2 = (2*_dk2 < Ls) ? _mm_loadu_pd(&zin[2*((size_t)10*Ls + ((size_t)k + 2)*Gs)]) : _mm_xor_pd(_mm_loadu_pd(zin_unused - 2*(_dk2 + (size_t)10*Ls)), _M_IM_n); const size_t _dk3 = _d0 + ((size_t)k + 3)*Gs; const __m128d _c3 = (2*_dk3 < Ls) ? _mm_loadu_pd(&zin[2*((size_t)10*Ls + ((size_t)k + 3)*Gs)]) : _mm_xor_pd(_mm_loadu_pd(zin_unused - 2*(_dk3 + (size_t)10*Ls)), _M_IM_n); _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_insertf128_pd(_mm256_castpd128_pd256(_c0), _c1, 1)), _mm256_insertf128_pd(_mm256_castpd128_pd256(_c2), _c3, 1), 1); });
        const __m512d z11 = _mm512_xor_pd(_mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(zin_unused - 2*(_d0 + ((size_t)k + 1)*Gs + (size_t)11*Ls), zin_unused - 2*(_d0 + ((size_t)k + 0)*Gs + (size_t)11*Ls))), _mm256_loadu2_m128d(zin_unused - 2*(_d0 + ((size_t)k + 3)*Gs + (size_t)11*Ls), zin_unused - 2*(_d0 + ((size_t)k + 2)*Gs + (size_t)11*Ls)), 1), _M_IM);
        const __m512d z12 = _mm512_xor_pd(_mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(zin_unused - 2*(_d0 + ((size_t)k + 1)*Gs + (size_t)12*Ls), zin_unused - 2*(_d0 + ((size_t)k + 0)*Gs + (size_t)12*Ls))), _mm256_loadu2_m128d(zin_unused - 2*(_d0 + ((size_t)k + 3)*Gs + (size_t)12*Ls), zin_unused - 2*(_d0 + ((size_t)k + 2)*Gs + (size_t)12*Ls)), 1), _M_IM);
        const __m512d z13 = _mm512_xor_pd(_mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(zin_unused - 2*(_d0 + ((size_t)k + 1)*Gs + (size_t)13*Ls), zin_unused - 2*(_d0 + ((size_t)k + 0)*Gs + (size_t)13*Ls))), _mm256_loadu2_m128d(zin_unused - 2*(_d0 + ((size_t)k + 3)*Gs + (size_t)13*Ls), zin_unused - 2*(_d0 + ((size_t)k + 2)*Gs + (size_t)13*Ls)), 1), _M_IM);
        const __m512d z14 = _mm512_xor_pd(_mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(zin_unused - 2*(_d0 + ((size_t)k + 1)*Gs + (size_t)14*Ls), zin_unused - 2*(_d0 + ((size_t)k + 0)*Gs + (size_t)14*Ls))), _mm256_loadu2_m128d(zin_unused - 2*(_d0 + ((size_t)k + 3)*Gs + (size_t)14*Ls), zin_unused - 2*(_d0 + ((size_t)k + 2)*Gs + (size_t)14*Ls)), 1), _M_IM);
        const __m512d z15 = _mm512_xor_pd(_mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(zin_unused - 2*(_d0 + ((size_t)k + 1)*Gs + (size_t)15*Ls), zin_unused - 2*(_d0 + ((size_t)k + 0)*Gs + (size_t)15*Ls))), _mm256_loadu2_m128d(zin_unused - 2*(_d0 + ((size_t)k + 3)*Gs + (size_t)15*Ls), zin_unused - 2*(_d0 + ((size_t)k + 2)*Gs + (size_t)15*Ls)), 1), _M_IM);
        const __m512d z16 = _mm512_xor_pd(_mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(zin_unused - 2*(_d0 + ((size_t)k + 1)*Gs + (size_t)16*Ls), zin_unused - 2*(_d0 + ((size_t)k + 0)*Gs + (size_t)16*Ls))), _mm256_loadu2_m128d(zin_unused - 2*(_d0 + ((size_t)k + 3)*Gs + (size_t)16*Ls), zin_unused - 2*(_d0 + ((size_t)k + 2)*Gs + (size_t)16*Ls)), 1), _M_IM);
        const __m512d z17 = _mm512_xor_pd(_mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(zin_unused - 2*(_d0 + ((size_t)k + 1)*Gs + (size_t)17*Ls), zin_unused - 2*(_d0 + ((size_t)k + 0)*Gs + (size_t)17*Ls))), _mm256_loadu2_m128d(zin_unused - 2*(_d0 + ((size_t)k + 3)*Gs + (size_t)17*Ls), zin_unused - 2*(_d0 + ((size_t)k + 2)*Gs + (size_t)17*Ls)), 1), _M_IM);
        const __m512d z18 = _mm512_xor_pd(_mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(zin_unused - 2*(_d0 + ((size_t)k + 1)*Gs + (size_t)18*Ls), zin_unused - 2*(_d0 + ((size_t)k + 0)*Gs + (size_t)18*Ls))), _mm256_loadu2_m128d(zin_unused - 2*(_d0 + ((size_t)k + 3)*Gs + (size_t)18*Ls), zin_unused - 2*(_d0 + ((size_t)k + 2)*Gs + (size_t)18*Ls)), 1), _M_IM);
        const __m512d z19 = _mm512_xor_pd(_mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(zin_unused - 2*(_d0 + ((size_t)k + 1)*Gs + (size_t)19*Ls), zin_unused - 2*(_d0 + ((size_t)k + 0)*Gs + (size_t)19*Ls))), _mm256_loadu2_m128d(zin_unused - 2*(_d0 + ((size_t)k + 3)*Gs + (size_t)19*Ls), zin_unused - 2*(_d0 + ((size_t)k + 2)*Gs + (size_t)19*Ls)), 1), _M_IM);
        const __m512d z20 = _mm512_xor_pd(_mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(zin_unused - 2*(_d0 + ((size_t)k + 1)*Gs + (size_t)20*Ls), zin_unused - 2*(_d0 + ((size_t)k + 0)*Gs + (size_t)20*Ls))), _mm256_loadu2_m128d(zin_unused - 2*(_d0 + ((size_t)k + 3)*Gs + (size_t)20*Ls), zin_unused - 2*(_d0 + ((size_t)k + 2)*Gs + (size_t)20*Ls)), 1), _M_IM);
        const __m512d z49 = _mm512_sub_pd(z10, z11);
        const __m512d z50 = _mm512_xor_pd(_mm512_permute_pd(z49, 0x55), _M_RE);
        const __m512d z30 = _mm512_add_pd(z10, z11);
        const __m512d z47 = _mm512_sub_pd(z9, z12);
        const __m512d z48 = _mm512_xor_pd(_mm512_permute_pd(z47, 0x55), _M_RE);
        const __m512d z29 = _mm512_add_pd(z9, z12);
        const __m512d z45 = _mm512_sub_pd(z8, z13);
        const __m512d z46 = _mm512_xor_pd(_mm512_permute_pd(z45, 0x55), _M_RE);
        const __m512d z28 = _mm512_add_pd(z8, z13);
        const __m512d z43 = _mm512_sub_pd(z7, z14);
        const __m512d z44 = _mm512_xor_pd(_mm512_permute_pd(z43, 0x55), _M_RE);
        const __m512d z27 = _mm512_add_pd(z7, z14);
        const __m512d z41 = _mm512_sub_pd(z6, z15);
        const __m512d z42 = _mm512_xor_pd(_mm512_permute_pd(z41, 0x55), _M_RE);
        const __m512d z26 = _mm512_add_pd(z6, z15);
        const __m512d z39 = _mm512_sub_pd(z5, z16);
        const __m512d z40 = _mm512_xor_pd(_mm512_permute_pd(z39, 0x55), _M_RE);
        const __m512d z25 = _mm512_add_pd(z5, z16);
        const __m512d z37 = _mm512_sub_pd(z4, z17);
        const __m512d z38 = _mm512_xor_pd(_mm512_permute_pd(z37, 0x55), _M_RE);
        const __m512d z24 = _mm512_add_pd(z4, z17);
        const __m512d z35 = _mm512_sub_pd(z3, z18);
        const __m512d z36 = _mm512_xor_pd(_mm512_permute_pd(z35, 0x55), _M_RE);
        const __m512d z23 = _mm512_add_pd(z3, z18);
        const __m512d z33 = _mm512_sub_pd(z2, z19);
        const __m512d z34 = _mm512_xor_pd(_mm512_permute_pd(z33, 0x55), _M_RE);
        const __m512d z22 = _mm512_add_pd(z2, z19);
        const __m512d z31 = _mm512_sub_pd(z1, z20);
        const __m512d z32 = _mm512_xor_pd(_mm512_permute_pd(z31, 0x55), _M_RE);
        const __m512d z21 = _mm512_add_pd(z1, z20);
        const __m512d z51 = _mm512_add_pd(z0, z21);
        const __m512d z52 = _mm512_add_pd(z51, z22);
        const __m512d z53 = _mm512_add_pd(z52, z23);
        const __m512d z54 = _mm512_add_pd(z53, z24);
        const __m512d z55 = _mm512_add_pd(z54, z25);
        const __m512d z56 = _mm512_add_pd(z55, z26);
        const __m512d z57 = _mm512_add_pd(z56, z27);
        const __m512d z58 = _mm512_add_pd(z57, z28);
        const __m512d z59 = _mm512_add_pd(z58, z29);
        const __m512d z60 = _mm512_add_pd(z59, z30);
        { const __m512d _cv = z60; _mm256_storeu2_m128d(&zout[2*((size_t)0*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)0*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)0*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)0*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        _mm512_storeu_pd(&S[0], z0);
        _mm512_storeu_pd(&S[8], z21);
        _mm512_storeu_pd(&S[16], z22);
        _mm512_storeu_pd(&S[24], z23);
        _mm512_storeu_pd(&S[32], z24);
        _mm512_storeu_pd(&S[40], z25);
        _mm512_storeu_pd(&S[48], z26);
        _mm512_storeu_pd(&S[56], z27);
        _mm512_storeu_pd(&S[64], z28);
        _mm512_storeu_pd(&S[72], z29);
        _mm512_storeu_pd(&S[80], z30);
        _mm512_storeu_pd(&S[88], z32);
        _mm512_storeu_pd(&S[96], z34);
        _mm512_storeu_pd(&S[104], z36);
        _mm512_storeu_pd(&S[112], z38);
        _mm512_storeu_pd(&S[120], z40);
        _mm512_storeu_pd(&S[128], z42);
        _mm512_storeu_pd(&S[136], z44);
        _mm512_storeu_pd(&S[144], z46);
        _mm512_storeu_pd(&S[152], z48);
        _mm512_storeu_pd(&S[160], z50);
        }
        { /* ODD PASS 2: output pairs m = 1..5, term loop over S[] */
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
        for (int i = 0; i < 10; i++) {
            const __m512d sv = _mm512_loadu_pd(&S[8 * (1 + i)]);
            const __m512d rv = _mm512_loadu_pd(&S[8 * (11 + i)]);
            p0 = _mm512_fmadd_pd(_mm512_set1_pd(_ODDC_21[0][i]), sv, p0);
            q0 = _mm512_fmadd_pd(_mm512_set1_pd(_ODDS_21[0][i]), rv, q0);
            p1 = _mm512_fmadd_pd(_mm512_set1_pd(_ODDC_21[1][i]), sv, p1);
            q1 = _mm512_fmadd_pd(_mm512_set1_pd(_ODDS_21[1][i]), rv, q1);
            p2 = _mm512_fmadd_pd(_mm512_set1_pd(_ODDC_21[2][i]), sv, p2);
            q2 = _mm512_fmadd_pd(_mm512_set1_pd(_ODDS_21[2][i]), rv, q2);
            p3 = _mm512_fmadd_pd(_mm512_set1_pd(_ODDC_21[3][i]), sv, p3);
            q3 = _mm512_fmadd_pd(_mm512_set1_pd(_ODDS_21[3][i]), rv, q3);
            p4 = _mm512_fmadd_pd(_mm512_set1_pd(_ODDC_21[4][i]), sv, p4);
            q4 = _mm512_fmadd_pd(_mm512_set1_pd(_ODDS_21[4][i]), rv, q4);
        }
        const __m512d a0 = _mm512_add_pd(p0, q0);
        const __m512d b0 = _mm512_sub_pd(p0, q0);
        const __m512d oa0 = _mm512_fmadd_pd(_wc1, a0, _mm512_mul_pd(_ws1, _mm512_permute_pd(a0, 0x55)));
        { const __m512d _cv = oa0; _mm256_storeu2_m128d(&zout[2*((size_t)1*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)1*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)1*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)1*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        const __m512d ob0 = _mm512_fmadd_pd(_wc20, b0, _mm512_mul_pd(_ws20, _mm512_permute_pd(b0, 0x55)));
        { const __m512d _cv = ob0; _mm256_storeu2_m128d(&zout[2*((size_t)20*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)20*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)20*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)20*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        const __m512d a1 = _mm512_add_pd(p1, q1);
        const __m512d b1 = _mm512_sub_pd(p1, q1);
        const __m512d oa1 = _mm512_fmadd_pd(_wc2, a1, _mm512_mul_pd(_ws2, _mm512_permute_pd(a1, 0x55)));
        { const __m512d _cv = oa1; _mm256_storeu2_m128d(&zout[2*((size_t)2*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)2*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)2*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)2*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        const __m512d ob1 = _mm512_fmadd_pd(_wc19, b1, _mm512_mul_pd(_ws19, _mm512_permute_pd(b1, 0x55)));
        { const __m512d _cv = ob1; _mm256_storeu2_m128d(&zout[2*((size_t)19*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)19*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)19*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)19*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        const __m512d a2 = _mm512_add_pd(p2, q2);
        const __m512d b2 = _mm512_sub_pd(p2, q2);
        const __m512d oa2 = _mm512_fmadd_pd(_wc3, a2, _mm512_mul_pd(_ws3, _mm512_permute_pd(a2, 0x55)));
        { const __m512d _cv = oa2; _mm256_storeu2_m128d(&zout[2*((size_t)3*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)3*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)3*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)3*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        const __m512d ob2 = _mm512_fmadd_pd(_wc18, b2, _mm512_mul_pd(_ws18, _mm512_permute_pd(b2, 0x55)));
        { const __m512d _cv = ob2; _mm256_storeu2_m128d(&zout[2*((size_t)18*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)18*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)18*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)18*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        const __m512d a3 = _mm512_add_pd(p3, q3);
        const __m512d b3 = _mm512_sub_pd(p3, q3);
        const __m512d oa3 = _mm512_fmadd_pd(_wc4, a3, _mm512_mul_pd(_ws4, _mm512_permute_pd(a3, 0x55)));
        { const __m512d _cv = oa3; _mm256_storeu2_m128d(&zout[2*((size_t)4*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)4*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)4*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)4*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        const __m512d ob3 = _mm512_fmadd_pd(_wc17, b3, _mm512_mul_pd(_ws17, _mm512_permute_pd(b3, 0x55)));
        { const __m512d _cv = ob3; _mm256_storeu2_m128d(&zout[2*((size_t)17*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)17*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)17*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)17*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        const __m512d a4 = _mm512_add_pd(p4, q4);
        const __m512d b4 = _mm512_sub_pd(p4, q4);
        const __m512d oa4 = _mm512_fmadd_pd(_wc5, a4, _mm512_mul_pd(_ws5, _mm512_permute_pd(a4, 0x55)));
        { const __m512d _cv = oa4; _mm256_storeu2_m128d(&zout[2*((size_t)5*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)5*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)5*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)5*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        const __m512d ob4 = _mm512_fmadd_pd(_wc16, b4, _mm512_mul_pd(_ws16, _mm512_permute_pd(b4, 0x55)));
        { const __m512d _cv = ob4; _mm256_storeu2_m128d(&zout[2*((size_t)16*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)16*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)16*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)16*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        }
        { /* ODD PASS 2: output pairs m = 6..10, term loop over S[] */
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
        for (int i = 0; i < 10; i++) {
            const __m512d sv = _mm512_loadu_pd(&S[8 * (1 + i)]);
            const __m512d rv = _mm512_loadu_pd(&S[8 * (11 + i)]);
            p0 = _mm512_fmadd_pd(_mm512_set1_pd(_ODDC_21[5][i]), sv, p0);
            q0 = _mm512_fmadd_pd(_mm512_set1_pd(_ODDS_21[5][i]), rv, q0);
            p1 = _mm512_fmadd_pd(_mm512_set1_pd(_ODDC_21[6][i]), sv, p1);
            q1 = _mm512_fmadd_pd(_mm512_set1_pd(_ODDS_21[6][i]), rv, q1);
            p2 = _mm512_fmadd_pd(_mm512_set1_pd(_ODDC_21[7][i]), sv, p2);
            q2 = _mm512_fmadd_pd(_mm512_set1_pd(_ODDS_21[7][i]), rv, q2);
            p3 = _mm512_fmadd_pd(_mm512_set1_pd(_ODDC_21[8][i]), sv, p3);
            q3 = _mm512_fmadd_pd(_mm512_set1_pd(_ODDS_21[8][i]), rv, q3);
            p4 = _mm512_fmadd_pd(_mm512_set1_pd(_ODDC_21[9][i]), sv, p4);
            q4 = _mm512_fmadd_pd(_mm512_set1_pd(_ODDS_21[9][i]), rv, q4);
        }
        const __m512d a0 = _mm512_add_pd(p0, q0);
        const __m512d b0 = _mm512_sub_pd(p0, q0);
        const __m512d oa0 = _mm512_fmadd_pd(_wc6, a0, _mm512_mul_pd(_ws6, _mm512_permute_pd(a0, 0x55)));
        { const __m512d _cv = oa0; _mm256_storeu2_m128d(&zout[2*((size_t)6*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)6*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)6*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)6*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        const __m512d ob0 = _mm512_fmadd_pd(_wc15, b0, _mm512_mul_pd(_ws15, _mm512_permute_pd(b0, 0x55)));
        { const __m512d _cv = ob0; _mm256_storeu2_m128d(&zout[2*((size_t)15*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)15*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)15*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)15*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        const __m512d a1 = _mm512_add_pd(p1, q1);
        const __m512d b1 = _mm512_sub_pd(p1, q1);
        const __m512d oa1 = _mm512_fmadd_pd(_wc7, a1, _mm512_mul_pd(_ws7, _mm512_permute_pd(a1, 0x55)));
        { const __m512d _cv = oa1; _mm256_storeu2_m128d(&zout[2*((size_t)7*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)7*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)7*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)7*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        const __m512d ob1 = _mm512_fmadd_pd(_wc14, b1, _mm512_mul_pd(_ws14, _mm512_permute_pd(b1, 0x55)));
        { const __m512d _cv = ob1; _mm256_storeu2_m128d(&zout[2*((size_t)14*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)14*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)14*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)14*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        const __m512d a2 = _mm512_add_pd(p2, q2);
        const __m512d b2 = _mm512_sub_pd(p2, q2);
        const __m512d oa2 = _mm512_fmadd_pd(_wc8, a2, _mm512_mul_pd(_ws8, _mm512_permute_pd(a2, 0x55)));
        { const __m512d _cv = oa2; _mm256_storeu2_m128d(&zout[2*((size_t)8*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)8*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)8*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)8*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        const __m512d ob2 = _mm512_fmadd_pd(_wc13, b2, _mm512_mul_pd(_ws13, _mm512_permute_pd(b2, 0x55)));
        { const __m512d _cv = ob2; _mm256_storeu2_m128d(&zout[2*((size_t)13*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)13*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)13*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)13*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        const __m512d a3 = _mm512_add_pd(p3, q3);
        const __m512d b3 = _mm512_sub_pd(p3, q3);
        const __m512d oa3 = _mm512_fmadd_pd(_wc9, a3, _mm512_mul_pd(_ws9, _mm512_permute_pd(a3, 0x55)));
        { const __m512d _cv = oa3; _mm256_storeu2_m128d(&zout[2*((size_t)9*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)9*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)9*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)9*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        const __m512d ob3 = _mm512_fmadd_pd(_wc12, b3, _mm512_mul_pd(_ws12, _mm512_permute_pd(b3, 0x55)));
        { const __m512d _cv = ob3; _mm256_storeu2_m128d(&zout[2*((size_t)12*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)12*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)12*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)12*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        const __m512d a4 = _mm512_add_pd(p4, q4);
        const __m512d b4 = _mm512_sub_pd(p4, q4);
        const __m512d oa4 = _mm512_fmadd_pd(_wc10, a4, _mm512_mul_pd(_ws10, _mm512_permute_pd(a4, 0x55)));
        { const __m512d _cv = oa4; _mm256_storeu2_m128d(&zout[2*((size_t)10*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)10*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)10*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)10*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        const __m512d ob4 = _mm512_fmadd_pd(_wc11, b4, _mm512_mul_pd(_ws11, _mm512_permute_pd(b4, 0x55)));
        { const __m512d _cv = ob4; _mm256_storeu2_m128d(&zout[2*((size_t)11*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)11*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)11*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)11*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        }
    }
    const __m256d _wgc0_y = _mm256_loadu_pd(&tw_im[0]);
    const __m256d _wgs0_y = _mm256_loadu_pd(&tw_im[8]);
    const __m256d _wgc1_y = _mm256_loadu_pd(&tw_im[16]);
    const __m256d _wgs1_y = _mm256_loadu_pd(&tw_im[24]);
    const __m256d _wgc2_y = _mm256_loadu_pd(&tw_im[32]);
    const __m256d _wgs2_y = _mm256_loadu_pd(&tw_im[40]);
    const __m256d _wgc3_y = _mm256_loadu_pd(&tw_im[48]);
    const __m256d _wgs3_y = _mm256_loadu_pd(&tw_im[56]);
    const __m128d _wgc0_n = _mm_loadu_pd(&tw_im[0]);
    const __m128d _wgs0_n = _mm_loadu_pd(&tw_im[8]);
    const __m128d _wgc1_n = _mm_loadu_pd(&tw_im[16]);
    const __m128d _wgs1_n = _mm_loadu_pd(&tw_im[24]);
    const __m128d _wgc2_n = _mm_loadu_pd(&tw_im[32]);
    const __m128d _wgs2_n = _mm_loadu_pd(&tw_im[40]);
    const __m128d _wgc3_n = _mm_loadu_pd(&tw_im[48]);
    const __m128d _wgs3_n = _mm_loadu_pd(&tw_im[56]);
    if (k + 2 <= count) {  /* ladder: ymm pass, 2 complex */
        const double *twp = tw_re + (k / 4) * (size_t)64 + 2 * (k % 4);
        const __m256d _t1c0_y = _mm256_loadu_pd(&twp[0]);
        const __m256d _t1s0_y = _mm256_loadu_pd(&twp[8]);
        const __m256d _wc1_y = _mm256_fnmadd_pd(_t1s0_y, _wgs0_y, _mm256_mul_pd(_t1c0_y, _wgc0_y));
        const __m256d _ws1_y = _mm256_fmadd_pd(_t1c0_y, _wgs0_y, _mm256_mul_pd(_t1s0_y, _wgc0_y));
        const __m256d _t1c1_y = _mm256_loadu_pd(&twp[16]);
        const __m256d _t1s1_y = _mm256_loadu_pd(&twp[24]);
        const __m256d _wc3_y = _mm256_fnmadd_pd(_t1s1_y, _wgs1_y, _mm256_mul_pd(_t1c1_y, _wgc1_y));
        const __m256d _ws3_y = _mm256_fmadd_pd(_t1c1_y, _wgs1_y, _mm256_mul_pd(_t1s1_y, _wgc1_y));
        const __m256d _t1c2_y = _mm256_loadu_pd(&twp[32]);
        const __m256d _t1s2_y = _mm256_loadu_pd(&twp[40]);
        const __m256d _wc9_y = _mm256_fnmadd_pd(_t1s2_y, _wgs2_y, _mm256_mul_pd(_t1c2_y, _wgc2_y));
        const __m256d _ws9_y = _mm256_fmadd_pd(_t1c2_y, _wgs2_y, _mm256_mul_pd(_t1s2_y, _wgc2_y));
        const __m256d _t1c3_y = _mm256_loadu_pd(&twp[48]);
        const __m256d _t1s3_y = _mm256_loadu_pd(&twp[56]);
        const __m256d _wc20_y = _mm256_fnmadd_pd(_t1s3_y, _wgs3_y, _mm256_mul_pd(_t1c3_y, _wgc3_y));
        const __m256d _ws20_y = _mm256_fmadd_pd(_t1c3_y, _wgs3_y, _mm256_mul_pd(_t1s3_y, _wgc3_y));
        const __m256d _wc2_y = _mm256_fmadd_pd(_ws1_y, _ws3_y, _mm256_mul_pd(_wc1_y, _wc3_y));
        const __m256d _ws2_y = _mm256_fnmadd_pd(_ws1_y, _wc3_y, _mm256_mul_pd(_wc1_y, _ws3_y));
        const __m256d _wc4_y = _mm256_fnmadd_pd(_ws1_y, _ws3_y, _mm256_mul_pd(_wc1_y, _wc3_y));
        const __m256d _ws4_y = _mm256_fmadd_pd(_wc1_y, _ws3_y, _mm256_mul_pd(_ws1_y, _wc3_y));
        const __m256d _wc5_y = _mm256_fmadd_pd(_ws4_y, _ws9_y, _mm256_mul_pd(_wc4_y, _wc9_y));
        const __m256d _ws5_y = _mm256_fnmadd_pd(_ws4_y, _wc9_y, _mm256_mul_pd(_wc4_y, _ws9_y));
        const __m256d _wc6_y = _mm256_fmadd_pd(_ws3_y, _ws9_y, _mm256_mul_pd(_wc3_y, _wc9_y));
        const __m256d _ws6_y = _mm256_fnmadd_pd(_ws3_y, _wc9_y, _mm256_mul_pd(_wc3_y, _ws9_y));
        const __m256d _wc7_y = _mm256_fmadd_pd(_ws2_y, _ws9_y, _mm256_mul_pd(_wc2_y, _wc9_y));
        const __m256d _ws7_y = _mm256_fnmadd_pd(_ws2_y, _wc9_y, _mm256_mul_pd(_wc2_y, _ws9_y));
        const __m256d _wc8_y = _mm256_fmadd_pd(_ws1_y, _ws9_y, _mm256_mul_pd(_wc1_y, _wc9_y));
        const __m256d _ws8_y = _mm256_fnmadd_pd(_ws1_y, _wc9_y, _mm256_mul_pd(_wc1_y, _ws9_y));
        const __m256d _wc10_y = _mm256_fnmadd_pd(_ws1_y, _ws9_y, _mm256_mul_pd(_wc1_y, _wc9_y));
        const __m256d _ws10_y = _mm256_fmadd_pd(_wc1_y, _ws9_y, _mm256_mul_pd(_ws1_y, _wc9_y));
        const __m256d _wc11_y = _mm256_fnmadd_pd(_ws2_y, _ws9_y, _mm256_mul_pd(_wc2_y, _wc9_y));
        const __m256d _ws11_y = _mm256_fmadd_pd(_wc2_y, _ws9_y, _mm256_mul_pd(_ws2_y, _wc9_y));
        const __m256d _wc12_y = _mm256_fnmadd_pd(_ws3_y, _ws9_y, _mm256_mul_pd(_wc3_y, _wc9_y));
        const __m256d _ws12_y = _mm256_fmadd_pd(_wc3_y, _ws9_y, _mm256_mul_pd(_ws3_y, _wc9_y));
        const __m256d _wc13_y = _mm256_fnmadd_pd(_ws4_y, _ws9_y, _mm256_mul_pd(_wc4_y, _wc9_y));
        const __m256d _ws13_y = _mm256_fmadd_pd(_wc4_y, _ws9_y, _mm256_mul_pd(_ws4_y, _wc9_y));
        const __m256d _wc14_y = _mm256_fmadd_pd(_ws6_y, _ws20_y, _mm256_mul_pd(_wc6_y, _wc20_y));
        const __m256d _ws14_y = _mm256_fnmadd_pd(_ws6_y, _wc20_y, _mm256_mul_pd(_wc6_y, _ws20_y));
        const __m256d _wc15_y = _mm256_fmadd_pd(_ws5_y, _ws20_y, _mm256_mul_pd(_wc5_y, _wc20_y));
        const __m256d _ws15_y = _mm256_fnmadd_pd(_ws5_y, _wc20_y, _mm256_mul_pd(_wc5_y, _ws20_y));
        const __m256d _wc16_y = _mm256_fmadd_pd(_ws4_y, _ws20_y, _mm256_mul_pd(_wc4_y, _wc20_y));
        const __m256d _ws16_y = _mm256_fnmadd_pd(_ws4_y, _wc20_y, _mm256_mul_pd(_wc4_y, _ws20_y));
        const __m256d _wc17_y = _mm256_fmadd_pd(_ws3_y, _ws20_y, _mm256_mul_pd(_wc3_y, _wc20_y));
        const __m256d _ws17_y = _mm256_fnmadd_pd(_ws3_y, _wc20_y, _mm256_mul_pd(_wc3_y, _ws20_y));
        const __m256d _wc18_y = _mm256_fmadd_pd(_ws2_y, _ws20_y, _mm256_mul_pd(_wc2_y, _wc20_y));
        const __m256d _ws18_y = _mm256_fnmadd_pd(_ws2_y, _wc20_y, _mm256_mul_pd(_wc2_y, _ws20_y));
        const __m256d _wc19_y = _mm256_fmadd_pd(_ws1_y, _ws20_y, _mm256_mul_pd(_wc1_y, _wc20_y));
        const __m256d _ws19_y = _mm256_fnmadd_pd(_ws1_y, _wc20_y, _mm256_mul_pd(_wc1_y, _ws20_y));
        /* gen2/log3: 4 bases = T1[pair] x T2, 16 legs derived */
        const __m256d z0 = _mm256_loadu2_m128d(&zin[2*((size_t)0*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)0*Ls + (size_t)k*Gs)]);
        const __m256d z1 = _mm256_loadu2_m128d(&zin[2*((size_t)1*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)1*Ls + (size_t)k*Gs)]);
        const __m256d z2 = _mm256_loadu2_m128d(&zin[2*((size_t)2*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)2*Ls + (size_t)k*Gs)]);
        const __m256d z3 = _mm256_loadu2_m128d(&zin[2*((size_t)3*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)3*Ls + (size_t)k*Gs)]);
        const __m256d z4 = _mm256_loadu2_m128d(&zin[2*((size_t)4*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)4*Ls + (size_t)k*Gs)]);
        const __m256d z5 = _mm256_loadu2_m128d(&zin[2*((size_t)5*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)5*Ls + (size_t)k*Gs)]);
        const __m256d z6 = _mm256_loadu2_m128d(&zin[2*((size_t)6*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)6*Ls + (size_t)k*Gs)]);
        const __m256d z7 = _mm256_loadu2_m128d(&zin[2*((size_t)7*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)7*Ls + (size_t)k*Gs)]);
        const __m256d z8 = _mm256_loadu2_m128d(&zin[2*((size_t)8*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)8*Ls + (size_t)k*Gs)]);
        const __m256d z9 = _mm256_loadu2_m128d(&zin[2*((size_t)9*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)9*Ls + (size_t)k*Gs)]);
        const __m256d z10 = ({ const size_t _dk = _d0 + (size_t)k*Gs, _dk1 = _d0 + ((size_t)k + 1)*Gs; const __m128d _c0 = (2*_dk < Ls) ? _mm_loadu_pd(&zin[2*((size_t)10*Ls + (size_t)k*Gs)]) : _mm_xor_pd(_mm_loadu_pd(zin_unused - 2*(_dk + (size_t)10*Ls)), _M_IM_n); const __m128d _c1 = (2*_dk1 < Ls) ? _mm_loadu_pd(&zin[2*((size_t)10*Ls + ((size_t)k + 1)*Gs)]) : _mm_xor_pd(_mm_loadu_pd(zin_unused - 2*(_dk1 + (size_t)10*Ls)), _M_IM_n); _mm256_insertf128_pd(_mm256_castpd128_pd256(_c0), _c1, 1); });
        const __m256d z11 = _mm256_xor_pd(_mm256_loadu2_m128d(zin_unused - 2*(_d0 + ((size_t)k + 1)*Gs + (size_t)11*Ls), zin_unused - 2*(_d0 + (size_t)k*Gs + (size_t)11*Ls)), _M_IM_y);
        const __m256d z12 = _mm256_xor_pd(_mm256_loadu2_m128d(zin_unused - 2*(_d0 + ((size_t)k + 1)*Gs + (size_t)12*Ls), zin_unused - 2*(_d0 + (size_t)k*Gs + (size_t)12*Ls)), _M_IM_y);
        const __m256d z13 = _mm256_xor_pd(_mm256_loadu2_m128d(zin_unused - 2*(_d0 + ((size_t)k + 1)*Gs + (size_t)13*Ls), zin_unused - 2*(_d0 + (size_t)k*Gs + (size_t)13*Ls)), _M_IM_y);
        const __m256d z14 = _mm256_xor_pd(_mm256_loadu2_m128d(zin_unused - 2*(_d0 + ((size_t)k + 1)*Gs + (size_t)14*Ls), zin_unused - 2*(_d0 + (size_t)k*Gs + (size_t)14*Ls)), _M_IM_y);
        const __m256d z15 = _mm256_xor_pd(_mm256_loadu2_m128d(zin_unused - 2*(_d0 + ((size_t)k + 1)*Gs + (size_t)15*Ls), zin_unused - 2*(_d0 + (size_t)k*Gs + (size_t)15*Ls)), _M_IM_y);
        const __m256d z16 = _mm256_xor_pd(_mm256_loadu2_m128d(zin_unused - 2*(_d0 + ((size_t)k + 1)*Gs + (size_t)16*Ls), zin_unused - 2*(_d0 + (size_t)k*Gs + (size_t)16*Ls)), _M_IM_y);
        const __m256d z17 = _mm256_xor_pd(_mm256_loadu2_m128d(zin_unused - 2*(_d0 + ((size_t)k + 1)*Gs + (size_t)17*Ls), zin_unused - 2*(_d0 + (size_t)k*Gs + (size_t)17*Ls)), _M_IM_y);
        const __m256d z18 = _mm256_xor_pd(_mm256_loadu2_m128d(zin_unused - 2*(_d0 + ((size_t)k + 1)*Gs + (size_t)18*Ls), zin_unused - 2*(_d0 + (size_t)k*Gs + (size_t)18*Ls)), _M_IM_y);
        const __m256d z19 = _mm256_xor_pd(_mm256_loadu2_m128d(zin_unused - 2*(_d0 + ((size_t)k + 1)*Gs + (size_t)19*Ls), zin_unused - 2*(_d0 + (size_t)k*Gs + (size_t)19*Ls)), _M_IM_y);
        const __m256d z20 = _mm256_xor_pd(_mm256_loadu2_m128d(zin_unused - 2*(_d0 + ((size_t)k + 1)*Gs + (size_t)20*Ls), zin_unused - 2*(_d0 + (size_t)k*Gs + (size_t)20*Ls)), _M_IM_y);
        const __m256d z49 = _mm256_sub_pd(z10, z11);
        const __m256d z30 = _mm256_add_pd(z10, z11);
        const __m256d z47 = _mm256_sub_pd(z9, z12);
        const __m256d z29 = _mm256_add_pd(z9, z12);
        const __m256d z45 = _mm256_sub_pd(z8, z13);
        const __m256d z28 = _mm256_add_pd(z8, z13);
        const __m256d z43 = _mm256_sub_pd(z7, z14);
        const __m256d z27 = _mm256_add_pd(z7, z14);
        const __m256d z41 = _mm256_sub_pd(z6, z15);
        const __m256d z26 = _mm256_add_pd(z6, z15);
        const __m256d z39 = _mm256_sub_pd(z5, z16);
        const __m256d z25 = _mm256_add_pd(z5, z16);
        const __m256d z37 = _mm256_sub_pd(z4, z17);
        const __m256d z24 = _mm256_add_pd(z4, z17);
        const __m256d z35 = _mm256_sub_pd(z3, z18);
        const __m256d z23 = _mm256_add_pd(z3, z18);
        const __m256d z33 = _mm256_sub_pd(z2, z19);
        const __m256d z22 = _mm256_add_pd(z2, z19);
        const __m256d z31 = _mm256_sub_pd(z1, z20);
        const __m256d z21 = _mm256_add_pd(z1, z20);
        const __m256d z32 = _mm256_xor_pd(_mm256_permute_pd(z31, 0x5), _M_RE_y);
        const __m256d z61 = _mm256_fmadd_pd(_mm256_set1_pd(0.95557280578614068), z21, z0);
        const __m256d z62 = _mm256_mul_pd(_ZW0_c, z32);
        const __m256d z83 = _mm256_fmadd_pd(_mm256_set1_pd(0.82623877431599491), z21, z0);
        const __m256d z84 = _mm256_mul_pd(_ZW1_c, z32);
        const __m256d z105 = _mm256_fmadd_pd(_mm256_set1_pd(0.62348980185873359), z21, z0);
        const __m256d z126 = _mm256_fmadd_pd(_mm256_set1_pd(0.36534102436639498), z21, z0);
        const __m256d z127 = _mm256_mul_pd(_ZW2_c, z32);
        const __m256d z148 = _mm256_fmadd_pd(_mm256_set1_pd(0.074730093586424393), z21, z0);
        const __m256d z149 = _mm256_mul_pd(_ZW3_c, z32);
        const __m256d z170 = _mm256_fnmadd_pd(_mm256_set1_pd(0.22252093395631434), z21, z0);
        const __m256d z191 = _mm256_fnmadd_pd(_mm256_set1_pd(0.49999999999999978), z21, z0);
        const __m256d z210 = _mm256_fnmadd_pd(_mm256_set1_pd(0.73305187182982634), z21, z0);
        const __m256d z211 = _mm256_mul_pd(_ZW4_c, z32);
        const __m256d z232 = _mm256_fnmadd_pd(_mm256_set1_pd(0.90096886790241903), z21, z0);
        const __m256d z253 = _mm256_fnmadd_pd(_mm256_set1_pd(0.98883082622512852), z21, z0);
        const __m256d z254 = _mm256_mul_pd(_ZW5_c, z32);
        const __m256d z106 = _mm256_mul_pd(_ZW6_c, z32);
        const __m256d z171 = _mm256_mul_pd(_ZW7_c, z32);
        const __m256d z233 = _mm256_mul_pd(_ZW8_c, z32);
        const __m256d z63 = _mm256_fmadd_pd(_mm256_set1_pd(0.82623877431599491), z22, z61);
        const __m256d z64 = _mm256_fmadd_pd(_ZW9_s, _mm256_permute_pd(z33, 0x5), z62);
        const __m256d z85 = _mm256_fmadd_pd(_mm256_set1_pd(0.36534102436639498), z22, z83);
        const __m256d z86 = _mm256_fmadd_pd(_ZW10_s, _mm256_permute_pd(z33, 0x5), z84);
        const __m256d z107 = _mm256_fnmadd_pd(_mm256_set1_pd(0.22252093395631434), z22, z105);
        const __m256d z128 = _mm256_fnmadd_pd(_mm256_set1_pd(0.73305187182982634), z22, z126);
        const __m256d z129 = _mm256_fmadd_pd(_ZW11_s, _mm256_permute_pd(z33, 0x5), z127);
        const __m256d z150 = _mm256_fnmadd_pd(_mm256_set1_pd(0.98883082622512852), z22, z148);
        const __m256d z151 = _mm256_fmadd_pd(_ZW12_s, _mm256_permute_pd(z33, 0x5), z149);
        const __m256d z172 = _mm256_fnmadd_pd(_mm256_set1_pd(0.90096886790241915), z22, z170);
        const __m256d z193 = _mm256_fnmadd_pd(_mm256_set1_pd(0.50000000000000044), z22, z191);
        const __m256d z212 = _mm256_fmadd_pd(_mm256_set1_pd(0.074730093586424365), z22, z210);
        const __m256d z213 = _mm256_fnmadd_pd(_ZW13_s, _mm256_permute_pd(z33, 0x5), z211);
        const __m256d z234 = _mm256_fmadd_pd(_mm256_set1_pd(0.62348980185873337), z22, z232);
        const __m256d z255 = _mm256_fmadd_pd(_mm256_set1_pd(0.95557280578614057), z22, z253);
        const __m256d z256 = _mm256_fnmadd_pd(_ZW14_s, _mm256_permute_pd(z33, 0x5), z254);
        const __m256d z51 = _mm256_add_pd(z0, z21);
        const __m256d z65 = _mm256_fmadd_pd(_mm256_set1_pd(0.62348980185873359), z23, z63);
        const __m256d z66 = _mm256_fmadd_pd(_ZW15_s, _mm256_permute_pd(z35, 0x5), z64);
        const __m256d z87 = _mm256_fnmadd_pd(_mm256_set1_pd(0.22252093395631434), z23, z85);
        const __m256d z88 = _mm256_fmadd_pd(_ZW16_s, _mm256_permute_pd(z35, 0x5), z86);
        const __m256d z108 = _mm256_fmadd_pd(_ZW16_s, _mm256_permute_pd(z33, 0x5), z106);
        const __m256d z109 = _mm256_fnmadd_pd(_mm256_set1_pd(0.90096886790241903), z23, z107);
        const __m256d z130 = _mm256_fnmadd_pd(_mm256_set1_pd(0.90096886790241915), z23, z128);
        const __m256d z131 = _mm256_fnmadd_pd(_ZW17_s, _mm256_permute_pd(z35, 0x5), z129);
        const __m256d z152 = _mm256_fnmadd_pd(_mm256_set1_pd(0.22252093395631459), z23, z150);
        const __m256d z153 = _mm256_fnmadd_pd(_ZW16_s, _mm256_permute_pd(z35, 0x5), z151);
        const __m256d z173 = _mm256_fnmadd_pd(_ZW17_s, _mm256_permute_pd(z33, 0x5), z171);
        const __m256d z174 = _mm256_fmadd_pd(_mm256_set1_pd(0.62348980185873337), z23, z172);
        const __m256d z195 = _mm256_add_pd(z193, z23);
        const __m256d z214 = _mm256_fmadd_pd(_mm256_set1_pd(0.62348980185873359), z23, z212);
        const __m256d z215 = _mm256_fmadd_pd(_ZW15_s, _mm256_permute_pd(z35, 0x5), z213);
        const __m256d z235 = _mm256_fnmadd_pd(_ZW18_s, _mm256_permute_pd(z33, 0x5), z233);
        const __m256d z236 = _mm256_fnmadd_pd(_mm256_set1_pd(0.22252093395631434), z23, z234);
        const __m256d z257 = _mm256_fnmadd_pd(_mm256_set1_pd(0.90096886790241903), z23, z255);
        const __m256d z258 = _mm256_fmadd_pd(_ZW19_s, _mm256_permute_pd(z35, 0x5), z256);
        const __m256d z192 = _mm256_mul_pd(_ZW20_c, z32);
        const __m256d z52 = _mm256_add_pd(z51, z22);
        const __m256d z67 = _mm256_fmadd_pd(_mm256_set1_pd(0.36534102436639498), z24, z65);
        const __m256d z68 = _mm256_fmadd_pd(_ZW10_s, _mm256_permute_pd(z37, 0x5), z66);
        const __m256d z89 = _mm256_fnmadd_pd(_mm256_set1_pd(0.73305187182982634), z24, z87);
        const __m256d z90 = _mm256_fmadd_pd(_ZW11_s, _mm256_permute_pd(z37, 0x5), z88);
        const __m256d z110 = _mm256_fmadd_pd(_ZW19_s, _mm256_permute_pd(z35, 0x5), z108);
        const __m256d z111 = _mm256_fnmadd_pd(_mm256_set1_pd(0.90096886790241915), z24, z109);
        const __m256d z132 = _mm256_fmadd_pd(_mm256_set1_pd(0.074730093586424365), z24, z130);
        const __m256d z133 = _mm256_fnmadd_pd(_ZW13_s, _mm256_permute_pd(z37, 0x5), z131);
        const __m256d z154 = _mm256_fmadd_pd(_mm256_set1_pd(0.95557280578614057), z24, z152);
        const __m256d z155 = _mm256_fnmadd_pd(_ZW14_s, _mm256_permute_pd(z37, 0x5), z153);
        const __m256d z175 = _mm256_fnmadd_pd(_ZW18_s, _mm256_permute_pd(z35, 0x5), z173);
        const __m256d z176 = _mm256_fmadd_pd(_mm256_set1_pd(0.62348980185873359), z24, z174);
        const __m256d z196 = _mm256_fnmadd_pd(_mm256_set1_pd(0.49999999999999978), z24, z195);
        const __m256d z216 = _mm256_fnmadd_pd(_mm256_set1_pd(0.98883082622512863), z24, z214);
        const __m256d z217 = _mm256_fnmadd_pd(_ZW21_s, _mm256_permute_pd(z37, 0x5), z215);
        const __m256d z237 = _mm256_fmadd_pd(_ZW16_s, _mm256_permute_pd(z35, 0x5), z235);
        const __m256d z238 = _mm256_fnmadd_pd(_mm256_set1_pd(0.22252093395631459), z24, z236);
        const __m256d z259 = _mm256_fmadd_pd(_mm256_set1_pd(0.82623877431599446), z24, z257);
        const __m256d z260 = _mm256_fnmadd_pd(_ZW22_s, _mm256_permute_pd(z37, 0x5), z258);
        const __m256d z53 = _mm256_add_pd(z52, z23);
        const __m256d z69 = _mm256_fmadd_pd(_mm256_set1_pd(0.074730093586424393), z25, z67);
        const __m256d z70 = _mm256_fmadd_pd(_ZW13_s, _mm256_permute_pd(z39, 0x5), z68);
        const __m256d z91 = _mm256_fnmadd_pd(_mm256_set1_pd(0.98883082622512852), z25, z89);
        const __m256d z92 = _mm256_fmadd_pd(_ZW12_s, _mm256_permute_pd(z39, 0x5), z90);
        const __m256d z112 = _mm256_fnmadd_pd(_ZW17_s, _mm256_permute_pd(z37, 0x5), z110);
        const __m256d z113 = _mm256_fnmadd_pd(_mm256_set1_pd(0.22252093395631459), z25, z111);
        const __m256d z134 = _mm256_fmadd_pd(_mm256_set1_pd(0.95557280578614057), z25, z132);
        const __m256d z135 = _mm256_fnmadd_pd(_ZW14_s, _mm256_permute_pd(z39, 0x5), z133);
        const __m256d z156 = _mm256_fmadd_pd(_mm256_set1_pd(0.36534102436639498), z25, z154);
        const __m256d z157 = _mm256_fmadd_pd(_ZW10_s, _mm256_permute_pd(z39, 0x5), z155);
        const __m256d z177 = _mm256_fmadd_pd(_ZW15_s, _mm256_permute_pd(z37, 0x5), z175);
        const __m256d z178 = _mm256_fnmadd_pd(_mm256_set1_pd(0.90096886790241903), z25, z176);
        const __m256d z194 = _mm256_fnmadd_pd(_ZW23_s, _mm256_permute_pd(z33, 0x5), z192);
        const __m256d z198 = _mm256_fnmadd_pd(_mm256_set1_pd(0.50000000000000044), z25, z196);
        const __m256d z218 = _mm256_fmadd_pd(_mm256_set1_pd(0.82623877431599446), z25, z216);
        const __m256d z219 = _mm256_fnmadd_pd(_ZW22_s, _mm256_permute_pd(z39, 0x5), z217);
        const __m256d z239 = _mm256_fnmadd_pd(_ZW16_s, _mm256_permute_pd(z37, 0x5), z237);
        const __m256d z240 = _mm256_fmadd_pd(_mm256_set1_pd(0.62348980185873359), z25, z238);
        const __m256d z261 = _mm256_fnmadd_pd(_mm256_set1_pd(0.73305187182982634), z25, z259);
        const __m256d z262 = _mm256_fmadd_pd(_ZW11_s, _mm256_permute_pd(z39, 0x5), z260);
        const __m256d z54 = _mm256_add_pd(z53, z24);
        const __m256d z71 = _mm256_fnmadd_pd(_mm256_set1_pd(0.22252093395631434), z26, z69);
        const __m256d z72 = _mm256_fmadd_pd(_ZW16_s, _mm256_permute_pd(z41, 0x5), z70);
        const __m256d z93 = _mm256_fnmadd_pd(_mm256_set1_pd(0.90096886790241915), z26, z91);
        const __m256d z94 = _mm256_fnmadd_pd(_ZW17_s, _mm256_permute_pd(z41, 0x5), z92);
        const __m256d z114 = _mm256_fnmadd_pd(_ZW16_s, _mm256_permute_pd(z39, 0x5), z112);
        const __m256d z115 = _mm256_fmadd_pd(_mm256_set1_pd(0.62348980185873337), z26, z113);
        const __m256d z136 = _mm256_fmadd_pd(_mm256_set1_pd(0.62348980185873359), z26, z134);
        const __m256d z137 = _mm256_fmadd_pd(_ZW15_s, _mm256_permute_pd(z41, 0x5), z135);
        const __m256d z158 = _mm256_fnmadd_pd(_mm256_set1_pd(0.90096886790241903), z26, z156);
        const __m256d z159 = _mm256_fmadd_pd(_ZW19_s, _mm256_permute_pd(z41, 0x5), z157);
        const __m256d z179 = _mm256_fmadd_pd(_ZW19_s, _mm256_permute_pd(z39, 0x5), z177);
        const __m256d z180 = _mm256_fnmadd_pd(_mm256_set1_pd(0.22252093395631459), z26, z178);
        const __m256d z197 = _mm256_fmadd_pd(_ZW24_s, _mm256_permute_pd(z37, 0x5), z194);
        const __m256d z200 = _mm256_add_pd(z198, z26);
        const __m256d z220 = _mm256_fnmadd_pd(_mm256_set1_pd(0.22252093395631434), z26, z218);
        const __m256d z221 = _mm256_fmadd_pd(_ZW16_s, _mm256_permute_pd(z41, 0x5), z219);
        const __m256d z241 = _mm256_fmadd_pd(_ZW15_s, _mm256_permute_pd(z39, 0x5), z239);
        const __m256d z242 = _mm256_fnmadd_pd(_mm256_set1_pd(0.90096886790241915), z26, z240);
        const __m256d z263 = _mm256_fmadd_pd(_mm256_set1_pd(0.62348980185873337), z26, z261);
        const __m256d z264 = _mm256_fnmadd_pd(_ZW18_s, _mm256_permute_pd(z41, 0x5), z262);
        const __m256d z55 = _mm256_add_pd(z54, z25);
        const __m256d z73 = _mm256_fnmadd_pd(_mm256_set1_pd(0.49999999999999978), z27, z71);
        const __m256d z74 = _mm256_fmadd_pd(_ZW24_s, _mm256_permute_pd(z43, 0x5), z72);
        const __m256d z95 = _mm256_fnmadd_pd(_mm256_set1_pd(0.50000000000000044), z27, z93);
        const __m256d z96 = _mm256_fnmadd_pd(_ZW23_s, _mm256_permute_pd(z43, 0x5), z94);
        const __m256d z116 = _mm256_fnmadd_pd(_ZW18_s, _mm256_permute_pd(z41, 0x5), z114);
        const __m256d z117 = _mm256_add_pd(z115, z27);
        const __m256d z138 = _mm256_fnmadd_pd(_mm256_set1_pd(0.49999999999999978), z27, z136);
        const __m256d z139 = _mm256_fmadd_pd(_ZW24_s, _mm256_permute_pd(z43, 0x5), z137);
        const __m256d z160 = _mm256_fnmadd_pd(_mm256_set1_pd(0.50000000000000044), z27, z158);
        const __m256d z161 = _mm256_fnmadd_pd(_ZW23_s, _mm256_permute_pd(z43, 0x5), z159);
        const __m256d z181 = _mm256_fnmadd_pd(_ZW16_s, _mm256_permute_pd(z41, 0x5), z179);
        const __m256d z182 = _mm256_add_pd(z180, z27);
        const __m256d z199 = _mm256_fnmadd_pd(_ZW23_s, _mm256_permute_pd(z39, 0x5), z197);
        const __m256d z201 = _mm256_fnmadd_pd(_mm256_set1_pd(0.49999999999999978), z27, z200);
        const __m256d z222 = _mm256_fnmadd_pd(_mm256_set1_pd(0.50000000000000044), z27, z220);
        const __m256d z223 = _mm256_fnmadd_pd(_ZW23_s, _mm256_permute_pd(z43, 0x5), z221);
        const __m256d z243 = _mm256_fnmadd_pd(_ZW17_s, _mm256_permute_pd(z41, 0x5), z241);
        const __m256d z244 = _mm256_add_pd(z242, z27);
        const __m256d z265 = _mm256_fnmadd_pd(_mm256_set1_pd(0.49999999999999978), z27, z263);
        const __m256d z266 = _mm256_fmadd_pd(_ZW24_s, _mm256_permute_pd(z43, 0x5), z264);
        const __m256d z56 = _mm256_add_pd(z55, z26);
        const __m256d z75 = _mm256_fnmadd_pd(_mm256_set1_pd(0.73305187182982634), z28, z73);
        const __m256d z76 = _mm256_fmadd_pd(_ZW11_s, _mm256_permute_pd(z45, 0x5), z74);
        const __m256d z97 = _mm256_fmadd_pd(_mm256_set1_pd(0.074730093586424365), z28, z95);
        const __m256d z98 = _mm256_fnmadd_pd(_ZW13_s, _mm256_permute_pd(z45, 0x5), z96);
        const __m256d z118 = _mm256_fmadd_pd(_mm256_set1_pd(0.62348980185873359), z28, z117);
        const __m256d z119 = _mm256_fmadd_pd(_ZW15_s, _mm256_permute_pd(z45, 0x5), z116);
        const __m256d z140 = _mm256_fnmadd_pd(_mm256_set1_pd(0.98883082622512863), z28, z138);
        const __m256d z141 = _mm256_fnmadd_pd(_ZW21_s, _mm256_permute_pd(z45, 0x5), z139);
        const __m256d z162 = _mm256_fmadd_pd(_mm256_set1_pd(0.82623877431599446), z28, z160);
        const __m256d z163 = _mm256_fnmadd_pd(_ZW22_s, _mm256_permute_pd(z45, 0x5), z161);
        const __m256d z183 = _mm256_fnmadd_pd(_mm256_set1_pd(0.22252093395631434), z28, z182);
        const __m256d z184 = _mm256_fmadd_pd(_ZW16_s, _mm256_permute_pd(z45, 0x5), z181);
        const __m256d z202 = _mm256_fmadd_pd(_ZW24_s, _mm256_permute_pd(z43, 0x5), z199);
        const __m256d z203 = _mm256_fnmadd_pd(_mm256_set1_pd(0.50000000000000044), z28, z201);
        const __m256d z224 = _mm256_fmadd_pd(_mm256_set1_pd(0.95557280578614068), z28, z222);
        const __m256d z225 = _mm256_fmadd_pd(_ZW25_s, _mm256_permute_pd(z45, 0x5), z223);
        const __m256d z245 = _mm256_fnmadd_pd(_mm256_set1_pd(0.90096886790241903), z28, z244);
        const __m256d z246 = _mm256_fmadd_pd(_ZW19_s, _mm256_permute_pd(z45, 0x5), z243);
        const __m256d z267 = _mm256_fmadd_pd(_mm256_set1_pd(0.36534102436639537), z28, z265);
        const __m256d z268 = _mm256_fnmadd_pd(_ZW26_s, _mm256_permute_pd(z45, 0x5), z266);
        const __m256d z57 = _mm256_add_pd(z56, z27);
        const __m256d z77 = _mm256_fnmadd_pd(_mm256_set1_pd(0.90096886790241903), z29, z75);
        const __m256d z78 = _mm256_fmadd_pd(_ZW19_s, _mm256_permute_pd(z47, 0x5), z76);
        const __m256d z99 = _mm256_fmadd_pd(_mm256_set1_pd(0.62348980185873337), z29, z97);
        const __m256d z100 = _mm256_fnmadd_pd(_ZW18_s, _mm256_permute_pd(z47, 0x5), z98);
        const __m256d z120 = _mm256_fnmadd_pd(_mm256_set1_pd(0.22252093395631434), z29, z118);
        const __m256d z121 = _mm256_fmadd_pd(_ZW16_s, _mm256_permute_pd(z47, 0x5), z119);
        const __m256d z142 = _mm256_fnmadd_pd(_mm256_set1_pd(0.22252093395631459), z29, z140);
        const __m256d z143 = _mm256_fnmadd_pd(_ZW16_s, _mm256_permute_pd(z47, 0x5), z141);
        const __m256d z164 = _mm256_fmadd_pd(_mm256_set1_pd(0.62348980185873359), z29, z162);
        const __m256d z165 = _mm256_fmadd_pd(_ZW15_s, _mm256_permute_pd(z47, 0x5), z163);
        const __m256d z185 = _mm256_fnmadd_pd(_mm256_set1_pd(0.90096886790241915), z29, z183);
        const __m256d z186 = _mm256_fnmadd_pd(_ZW17_s, _mm256_permute_pd(z47, 0x5), z184);
        const __m256d z204 = _mm256_fnmadd_pd(_ZW23_s, _mm256_permute_pd(z45, 0x5), z202);
        const __m256d z205 = _mm256_add_pd(z203, z29);
        const __m256d z226 = _mm256_fnmadd_pd(_mm256_set1_pd(0.90096886790241903), z29, z224);
        const __m256d z227 = _mm256_fmadd_pd(_ZW19_s, _mm256_permute_pd(z47, 0x5), z225);
        const __m256d z247 = _mm256_fmadd_pd(_mm256_set1_pd(0.62348980185873337), z29, z245);
        const __m256d z248 = _mm256_fnmadd_pd(_ZW18_s, _mm256_permute_pd(z47, 0x5), z246);
        const __m256d z269 = _mm256_fnmadd_pd(_mm256_set1_pd(0.22252093395631434), z29, z267);
        const __m256d z270 = _mm256_fmadd_pd(_ZW16_s, _mm256_permute_pd(z47, 0x5), z268);
        const __m256d z58 = _mm256_add_pd(z57, z28);
        const __m256d z79 = _mm256_fnmadd_pd(_mm256_set1_pd(0.98883082622512852), z30, z77);
        const __m256d z80 = _mm256_fmadd_pd(_ZW12_s, _mm256_permute_pd(z49, 0x5), z78);
        const __m256d z101 = _mm256_fmadd_pd(_mm256_set1_pd(0.95557280578614057), z30, z99);
        const __m256d z102 = _mm256_fnmadd_pd(_ZW14_s, _mm256_permute_pd(z49, 0x5), z100);
        const __m256d z122 = _mm256_fnmadd_pd(_mm256_set1_pd(0.90096886790241903), z30, z120);
        const __m256d z123 = _mm256_fmadd_pd(_ZW19_s, _mm256_permute_pd(z49, 0x5), z121);
        const __m256d z144 = _mm256_fmadd_pd(_mm256_set1_pd(0.82623877431599446), z30, z142);
        const __m256d z145 = _mm256_fnmadd_pd(_ZW22_s, _mm256_permute_pd(z49, 0x5), z143);
        const __m256d z166 = _mm256_fnmadd_pd(_mm256_set1_pd(0.73305187182982634), z30, z164);
        const __m256d z167 = _mm256_fmadd_pd(_ZW11_s, _mm256_permute_pd(z49, 0x5), z165);
        const __m256d z187 = _mm256_fmadd_pd(_mm256_set1_pd(0.62348980185873337), z30, z185);
        const __m256d z188 = _mm256_fnmadd_pd(_ZW18_s, _mm256_permute_pd(z49, 0x5), z186);
        const __m256d z206 = _mm256_fnmadd_pd(_mm256_set1_pd(0.49999999999999978), z30, z205);
        const __m256d z207 = _mm256_fmadd_pd(_ZW24_s, _mm256_permute_pd(z49, 0x5), z204);
        const __m256d z228 = _mm256_fmadd_pd(_mm256_set1_pd(0.36534102436639537), z30, z226);
        const __m256d z229 = _mm256_fnmadd_pd(_ZW26_s, _mm256_permute_pd(z49, 0x5), z227);
        const __m256d z249 = _mm256_fnmadd_pd(_mm256_set1_pd(0.22252093395631434), z30, z247);
        const __m256d z250 = _mm256_fmadd_pd(_ZW16_s, _mm256_permute_pd(z49, 0x5), z248);
        const __m256d z271 = _mm256_fmadd_pd(_mm256_set1_pd(0.074730093586424365), z30, z269);
        const __m256d z272 = _mm256_fnmadd_pd(_ZW13_s, _mm256_permute_pd(z49, 0x5), z270);
        const __m256d z59 = _mm256_add_pd(z58, z29);
        const __m256d z60 = _mm256_add_pd(z59, z30);
        const __m256d z81 = _mm256_sub_pd(z79, z80);
        const __m256d z294 = _mm256_fmadd_pd(_wc20_y, z81, _mm256_mul_pd(_ws20_y, _mm256_permute_pd(z81, 0x5)));
        const __m256d z82 = _mm256_add_pd(z79, z80);
        const __m256d z275 = _mm256_fmadd_pd(_wc1_y, z82, _mm256_mul_pd(_ws1_y, _mm256_permute_pd(z82, 0x5)));
        const __m256d z103 = _mm256_sub_pd(z101, z102);
        const __m256d z293 = _mm256_fmadd_pd(_wc19_y, z103, _mm256_mul_pd(_ws19_y, _mm256_permute_pd(z103, 0x5)));
        const __m256d z104 = _mm256_add_pd(z101, z102);
        const __m256d z276 = _mm256_fmadd_pd(_wc2_y, z104, _mm256_mul_pd(_ws2_y, _mm256_permute_pd(z104, 0x5)));
        const __m256d z124 = _mm256_sub_pd(z122, z123);
        const __m256d z292 = _mm256_fmadd_pd(_wc18_y, z124, _mm256_mul_pd(_ws18_y, _mm256_permute_pd(z124, 0x5)));
        const __m256d z125 = _mm256_add_pd(z122, z123);
        const __m256d z277 = _mm256_fmadd_pd(_wc3_y, z125, _mm256_mul_pd(_ws3_y, _mm256_permute_pd(z125, 0x5)));
        const __m256d z146 = _mm256_sub_pd(z144, z145);
        const __m256d z291 = _mm256_fmadd_pd(_wc17_y, z146, _mm256_mul_pd(_ws17_y, _mm256_permute_pd(z146, 0x5)));
        const __m256d z147 = _mm256_add_pd(z144, z145);
        const __m256d z278 = _mm256_fmadd_pd(_wc4_y, z147, _mm256_mul_pd(_ws4_y, _mm256_permute_pd(z147, 0x5)));
        const __m256d z168 = _mm256_sub_pd(z166, z167);
        const __m256d z290 = _mm256_fmadd_pd(_wc16_y, z168, _mm256_mul_pd(_ws16_y, _mm256_permute_pd(z168, 0x5)));
        const __m256d z169 = _mm256_add_pd(z166, z167);
        const __m256d z279 = _mm256_fmadd_pd(_wc5_y, z169, _mm256_mul_pd(_ws5_y, _mm256_permute_pd(z169, 0x5)));
        const __m256d z189 = _mm256_sub_pd(z187, z188);
        const __m256d z289 = _mm256_fmadd_pd(_wc15_y, z189, _mm256_mul_pd(_ws15_y, _mm256_permute_pd(z189, 0x5)));
        const __m256d z190 = _mm256_add_pd(z187, z188);
        const __m256d z280 = _mm256_fmadd_pd(_wc6_y, z190, _mm256_mul_pd(_ws6_y, _mm256_permute_pd(z190, 0x5)));
        const __m256d z208 = _mm256_sub_pd(z206, z207);
        const __m256d z288 = _mm256_fmadd_pd(_wc14_y, z208, _mm256_mul_pd(_ws14_y, _mm256_permute_pd(z208, 0x5)));
        const __m256d z209 = _mm256_add_pd(z206, z207);
        const __m256d z281 = _mm256_fmadd_pd(_wc7_y, z209, _mm256_mul_pd(_ws7_y, _mm256_permute_pd(z209, 0x5)));
        const __m256d z230 = _mm256_sub_pd(z228, z229);
        const __m256d z287 = _mm256_fmadd_pd(_wc13_y, z230, _mm256_mul_pd(_ws13_y, _mm256_permute_pd(z230, 0x5)));
        const __m256d z231 = _mm256_add_pd(z228, z229);
        const __m256d z282 = _mm256_fmadd_pd(_wc8_y, z231, _mm256_mul_pd(_ws8_y, _mm256_permute_pd(z231, 0x5)));
        const __m256d z251 = _mm256_sub_pd(z249, z250);
        const __m256d z286 = _mm256_fmadd_pd(_wc12_y, z251, _mm256_mul_pd(_ws12_y, _mm256_permute_pd(z251, 0x5)));
        const __m256d z252 = _mm256_add_pd(z249, z250);
        const __m256d z283 = _mm256_fmadd_pd(_wc9_y, z252, _mm256_mul_pd(_ws9_y, _mm256_permute_pd(z252, 0x5)));
        const __m256d z273 = _mm256_sub_pd(z271, z272);
        const __m256d z285 = _mm256_fmadd_pd(_wc11_y, z273, _mm256_mul_pd(_ws11_y, _mm256_permute_pd(z273, 0x5)));
        const __m256d z274 = _mm256_add_pd(z271, z272);
        const __m256d z284 = _mm256_fmadd_pd(_wc10_y, z274, _mm256_mul_pd(_ws10_y, _mm256_permute_pd(z274, 0x5)));
        _mm256_storeu2_m128d(&zout[2*((size_t)0*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)0*OLs + (size_t)k*OGs)], z60);
        _mm256_storeu2_m128d(&zout[2*((size_t)1*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)1*OLs + (size_t)k*OGs)], z275);
        _mm256_storeu2_m128d(&zout[2*((size_t)2*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)2*OLs + (size_t)k*OGs)], z276);
        _mm256_storeu2_m128d(&zout[2*((size_t)3*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)3*OLs + (size_t)k*OGs)], z277);
        _mm256_storeu2_m128d(&zout[2*((size_t)4*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)4*OLs + (size_t)k*OGs)], z278);
        _mm256_storeu2_m128d(&zout[2*((size_t)5*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)5*OLs + (size_t)k*OGs)], z279);
        _mm256_storeu2_m128d(&zout[2*((size_t)6*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)6*OLs + (size_t)k*OGs)], z280);
        _mm256_storeu2_m128d(&zout[2*((size_t)7*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)7*OLs + (size_t)k*OGs)], z281);
        _mm256_storeu2_m128d(&zout[2*((size_t)8*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)8*OLs + (size_t)k*OGs)], z282);
        _mm256_storeu2_m128d(&zout[2*((size_t)9*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)9*OLs + (size_t)k*OGs)], z283);
        _mm256_storeu2_m128d(&zout[2*((size_t)10*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)10*OLs + (size_t)k*OGs)], z284);
        _mm256_storeu2_m128d(&zout[2*((size_t)11*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)11*OLs + (size_t)k*OGs)], z285);
        _mm256_storeu2_m128d(&zout[2*((size_t)12*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)12*OLs + (size_t)k*OGs)], z286);
        _mm256_storeu2_m128d(&zout[2*((size_t)13*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)13*OLs + (size_t)k*OGs)], z287);
        _mm256_storeu2_m128d(&zout[2*((size_t)14*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)14*OLs + (size_t)k*OGs)], z288);
        _mm256_storeu2_m128d(&zout[2*((size_t)15*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)15*OLs + (size_t)k*OGs)], z289);
        _mm256_storeu2_m128d(&zout[2*((size_t)16*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)16*OLs + (size_t)k*OGs)], z290);
        _mm256_storeu2_m128d(&zout[2*((size_t)17*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)17*OLs + (size_t)k*OGs)], z291);
        _mm256_storeu2_m128d(&zout[2*((size_t)18*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)18*OLs + (size_t)k*OGs)], z292);
        _mm256_storeu2_m128d(&zout[2*((size_t)19*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)19*OLs + (size_t)k*OGs)], z293);
        _mm256_storeu2_m128d(&zout[2*((size_t)20*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)20*OLs + (size_t)k*OGs)], z294);
        k += 2;
    }
    if (k < count) {  /* ladder: xmm pass, 1 complex */
        const double *twp = tw_re + (k / 4) * (size_t)64 + 2 * (k % 4);
        const __m128d _t1c0_n = _mm_loadu_pd(&twp[0]);
        const __m128d _t1s0_n = _mm_loadu_pd(&twp[8]);
        const __m128d _wc1_n = _mm_fnmadd_pd(_t1s0_n, _wgs0_n, _mm_mul_pd(_t1c0_n, _wgc0_n));
        const __m128d _ws1_n = _mm_fmadd_pd(_t1c0_n, _wgs0_n, _mm_mul_pd(_t1s0_n, _wgc0_n));
        const __m128d _t1c1_n = _mm_loadu_pd(&twp[16]);
        const __m128d _t1s1_n = _mm_loadu_pd(&twp[24]);
        const __m128d _wc3_n = _mm_fnmadd_pd(_t1s1_n, _wgs1_n, _mm_mul_pd(_t1c1_n, _wgc1_n));
        const __m128d _ws3_n = _mm_fmadd_pd(_t1c1_n, _wgs1_n, _mm_mul_pd(_t1s1_n, _wgc1_n));
        const __m128d _t1c2_n = _mm_loadu_pd(&twp[32]);
        const __m128d _t1s2_n = _mm_loadu_pd(&twp[40]);
        const __m128d _wc9_n = _mm_fnmadd_pd(_t1s2_n, _wgs2_n, _mm_mul_pd(_t1c2_n, _wgc2_n));
        const __m128d _ws9_n = _mm_fmadd_pd(_t1c2_n, _wgs2_n, _mm_mul_pd(_t1s2_n, _wgc2_n));
        const __m128d _t1c3_n = _mm_loadu_pd(&twp[48]);
        const __m128d _t1s3_n = _mm_loadu_pd(&twp[56]);
        const __m128d _wc20_n = _mm_fnmadd_pd(_t1s3_n, _wgs3_n, _mm_mul_pd(_t1c3_n, _wgc3_n));
        const __m128d _ws20_n = _mm_fmadd_pd(_t1c3_n, _wgs3_n, _mm_mul_pd(_t1s3_n, _wgc3_n));
        const __m128d _wc2_n = _mm_fmadd_pd(_ws1_n, _ws3_n, _mm_mul_pd(_wc1_n, _wc3_n));
        const __m128d _ws2_n = _mm_fnmadd_pd(_ws1_n, _wc3_n, _mm_mul_pd(_wc1_n, _ws3_n));
        const __m128d _wc4_n = _mm_fnmadd_pd(_ws1_n, _ws3_n, _mm_mul_pd(_wc1_n, _wc3_n));
        const __m128d _ws4_n = _mm_fmadd_pd(_wc1_n, _ws3_n, _mm_mul_pd(_ws1_n, _wc3_n));
        const __m128d _wc5_n = _mm_fmadd_pd(_ws4_n, _ws9_n, _mm_mul_pd(_wc4_n, _wc9_n));
        const __m128d _ws5_n = _mm_fnmadd_pd(_ws4_n, _wc9_n, _mm_mul_pd(_wc4_n, _ws9_n));
        const __m128d _wc6_n = _mm_fmadd_pd(_ws3_n, _ws9_n, _mm_mul_pd(_wc3_n, _wc9_n));
        const __m128d _ws6_n = _mm_fnmadd_pd(_ws3_n, _wc9_n, _mm_mul_pd(_wc3_n, _ws9_n));
        const __m128d _wc7_n = _mm_fmadd_pd(_ws2_n, _ws9_n, _mm_mul_pd(_wc2_n, _wc9_n));
        const __m128d _ws7_n = _mm_fnmadd_pd(_ws2_n, _wc9_n, _mm_mul_pd(_wc2_n, _ws9_n));
        const __m128d _wc8_n = _mm_fmadd_pd(_ws1_n, _ws9_n, _mm_mul_pd(_wc1_n, _wc9_n));
        const __m128d _ws8_n = _mm_fnmadd_pd(_ws1_n, _wc9_n, _mm_mul_pd(_wc1_n, _ws9_n));
        const __m128d _wc10_n = _mm_fnmadd_pd(_ws1_n, _ws9_n, _mm_mul_pd(_wc1_n, _wc9_n));
        const __m128d _ws10_n = _mm_fmadd_pd(_wc1_n, _ws9_n, _mm_mul_pd(_ws1_n, _wc9_n));
        const __m128d _wc11_n = _mm_fnmadd_pd(_ws2_n, _ws9_n, _mm_mul_pd(_wc2_n, _wc9_n));
        const __m128d _ws11_n = _mm_fmadd_pd(_wc2_n, _ws9_n, _mm_mul_pd(_ws2_n, _wc9_n));
        const __m128d _wc12_n = _mm_fnmadd_pd(_ws3_n, _ws9_n, _mm_mul_pd(_wc3_n, _wc9_n));
        const __m128d _ws12_n = _mm_fmadd_pd(_wc3_n, _ws9_n, _mm_mul_pd(_ws3_n, _wc9_n));
        const __m128d _wc13_n = _mm_fnmadd_pd(_ws4_n, _ws9_n, _mm_mul_pd(_wc4_n, _wc9_n));
        const __m128d _ws13_n = _mm_fmadd_pd(_wc4_n, _ws9_n, _mm_mul_pd(_ws4_n, _wc9_n));
        const __m128d _wc14_n = _mm_fmadd_pd(_ws6_n, _ws20_n, _mm_mul_pd(_wc6_n, _wc20_n));
        const __m128d _ws14_n = _mm_fnmadd_pd(_ws6_n, _wc20_n, _mm_mul_pd(_wc6_n, _ws20_n));
        const __m128d _wc15_n = _mm_fmadd_pd(_ws5_n, _ws20_n, _mm_mul_pd(_wc5_n, _wc20_n));
        const __m128d _ws15_n = _mm_fnmadd_pd(_ws5_n, _wc20_n, _mm_mul_pd(_wc5_n, _ws20_n));
        const __m128d _wc16_n = _mm_fmadd_pd(_ws4_n, _ws20_n, _mm_mul_pd(_wc4_n, _wc20_n));
        const __m128d _ws16_n = _mm_fnmadd_pd(_ws4_n, _wc20_n, _mm_mul_pd(_wc4_n, _ws20_n));
        const __m128d _wc17_n = _mm_fmadd_pd(_ws3_n, _ws20_n, _mm_mul_pd(_wc3_n, _wc20_n));
        const __m128d _ws17_n = _mm_fnmadd_pd(_ws3_n, _wc20_n, _mm_mul_pd(_wc3_n, _ws20_n));
        const __m128d _wc18_n = _mm_fmadd_pd(_ws2_n, _ws20_n, _mm_mul_pd(_wc2_n, _wc20_n));
        const __m128d _ws18_n = _mm_fnmadd_pd(_ws2_n, _wc20_n, _mm_mul_pd(_wc2_n, _ws20_n));
        const __m128d _wc19_n = _mm_fmadd_pd(_ws1_n, _ws20_n, _mm_mul_pd(_wc1_n, _wc20_n));
        const __m128d _ws19_n = _mm_fnmadd_pd(_ws1_n, _wc20_n, _mm_mul_pd(_wc1_n, _ws20_n));
        /* gen2/log3: 4 bases = T1[pair] x T2, 16 legs derived */
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)0*Ls + (size_t)k*Gs)]);
        const __m128d z1 = _mm_loadu_pd(&zin[2*((size_t)1*Ls + (size_t)k*Gs)]);
        const __m128d z2 = _mm_loadu_pd(&zin[2*((size_t)2*Ls + (size_t)k*Gs)]);
        const __m128d z3 = _mm_loadu_pd(&zin[2*((size_t)3*Ls + (size_t)k*Gs)]);
        const __m128d z4 = _mm_loadu_pd(&zin[2*((size_t)4*Ls + (size_t)k*Gs)]);
        const __m128d z5 = _mm_loadu_pd(&zin[2*((size_t)5*Ls + (size_t)k*Gs)]);
        const __m128d z6 = _mm_loadu_pd(&zin[2*((size_t)6*Ls + (size_t)k*Gs)]);
        const __m128d z7 = _mm_loadu_pd(&zin[2*((size_t)7*Ls + (size_t)k*Gs)]);
        const __m128d z8 = _mm_loadu_pd(&zin[2*((size_t)8*Ls + (size_t)k*Gs)]);
        const __m128d z9 = _mm_loadu_pd(&zin[2*((size_t)9*Ls + (size_t)k*Gs)]);
        const __m128d z10 = ((2*(_d0 + (size_t)k*Gs) < Ls) ? _mm_loadu_pd(&zin[2*((size_t)10*Ls + (size_t)k*Gs)]) : _mm_xor_pd(_mm_loadu_pd(zin_unused - 2*(_d0 + (size_t)k*Gs + (size_t)10*Ls)), _M_IM_n));
        const __m128d z11 = _mm_xor_pd(_mm_loadu_pd(zin_unused - 2*(_d0 + (size_t)k*Gs + (size_t)11*Ls)), _M_IM_n);
        const __m128d z12 = _mm_xor_pd(_mm_loadu_pd(zin_unused - 2*(_d0 + (size_t)k*Gs + (size_t)12*Ls)), _M_IM_n);
        const __m128d z13 = _mm_xor_pd(_mm_loadu_pd(zin_unused - 2*(_d0 + (size_t)k*Gs + (size_t)13*Ls)), _M_IM_n);
        const __m128d z14 = _mm_xor_pd(_mm_loadu_pd(zin_unused - 2*(_d0 + (size_t)k*Gs + (size_t)14*Ls)), _M_IM_n);
        const __m128d z15 = _mm_xor_pd(_mm_loadu_pd(zin_unused - 2*(_d0 + (size_t)k*Gs + (size_t)15*Ls)), _M_IM_n);
        const __m128d z16 = _mm_xor_pd(_mm_loadu_pd(zin_unused - 2*(_d0 + (size_t)k*Gs + (size_t)16*Ls)), _M_IM_n);
        const __m128d z17 = _mm_xor_pd(_mm_loadu_pd(zin_unused - 2*(_d0 + (size_t)k*Gs + (size_t)17*Ls)), _M_IM_n);
        const __m128d z18 = _mm_xor_pd(_mm_loadu_pd(zin_unused - 2*(_d0 + (size_t)k*Gs + (size_t)18*Ls)), _M_IM_n);
        const __m128d z19 = _mm_xor_pd(_mm_loadu_pd(zin_unused - 2*(_d0 + (size_t)k*Gs + (size_t)19*Ls)), _M_IM_n);
        const __m128d z20 = _mm_xor_pd(_mm_loadu_pd(zin_unused - 2*(_d0 + (size_t)k*Gs + (size_t)20*Ls)), _M_IM_n);
        const __m128d z49 = _mm_sub_pd(z10, z11);
        const __m128d z30 = _mm_add_pd(z10, z11);
        const __m128d z47 = _mm_sub_pd(z9, z12);
        const __m128d z29 = _mm_add_pd(z9, z12);
        const __m128d z45 = _mm_sub_pd(z8, z13);
        const __m128d z28 = _mm_add_pd(z8, z13);
        const __m128d z43 = _mm_sub_pd(z7, z14);
        const __m128d z27 = _mm_add_pd(z7, z14);
        const __m128d z41 = _mm_sub_pd(z6, z15);
        const __m128d z26 = _mm_add_pd(z6, z15);
        const __m128d z39 = _mm_sub_pd(z5, z16);
        const __m128d z25 = _mm_add_pd(z5, z16);
        const __m128d z37 = _mm_sub_pd(z4, z17);
        const __m128d z24 = _mm_add_pd(z4, z17);
        const __m128d z35 = _mm_sub_pd(z3, z18);
        const __m128d z23 = _mm_add_pd(z3, z18);
        const __m128d z33 = _mm_sub_pd(z2, z19);
        const __m128d z22 = _mm_add_pd(z2, z19);
        const __m128d z31 = _mm_sub_pd(z1, z20);
        const __m128d z21 = _mm_add_pd(z1, z20);
        const __m128d z32 = _mm_xor_pd(_mm_permute_pd(z31, 0x1), _M_RE_n);
        const __m128d z61 = _mm_fmadd_pd(_mm_set1_pd(0.95557280578614068), z21, z0);
        const __m128d z62 = _mm_mul_pd(_ZW27_c, z32);
        const __m128d z83 = _mm_fmadd_pd(_mm_set1_pd(0.82623877431599491), z21, z0);
        const __m128d z84 = _mm_mul_pd(_ZW28_c, z32);
        const __m128d z105 = _mm_fmadd_pd(_mm_set1_pd(0.62348980185873359), z21, z0);
        const __m128d z126 = _mm_fmadd_pd(_mm_set1_pd(0.36534102436639498), z21, z0);
        const __m128d z127 = _mm_mul_pd(_ZW29_c, z32);
        const __m128d z148 = _mm_fmadd_pd(_mm_set1_pd(0.074730093586424393), z21, z0);
        const __m128d z149 = _mm_mul_pd(_ZW30_c, z32);
        const __m128d z170 = _mm_fnmadd_pd(_mm_set1_pd(0.22252093395631434), z21, z0);
        const __m128d z191 = _mm_fnmadd_pd(_mm_set1_pd(0.49999999999999978), z21, z0);
        const __m128d z210 = _mm_fnmadd_pd(_mm_set1_pd(0.73305187182982634), z21, z0);
        const __m128d z211 = _mm_mul_pd(_ZW31_c, z32);
        const __m128d z232 = _mm_fnmadd_pd(_mm_set1_pd(0.90096886790241903), z21, z0);
        const __m128d z253 = _mm_fnmadd_pd(_mm_set1_pd(0.98883082622512852), z21, z0);
        const __m128d z254 = _mm_mul_pd(_ZW32_c, z32);
        const __m128d z106 = _mm_mul_pd(_ZW33_c, z32);
        const __m128d z171 = _mm_mul_pd(_ZW34_c, z32);
        const __m128d z233 = _mm_mul_pd(_ZW35_c, z32);
        const __m128d z63 = _mm_fmadd_pd(_mm_set1_pd(0.82623877431599491), z22, z61);
        const __m128d z64 = _mm_fmadd_pd(_ZW36_s, _mm_permute_pd(z33, 0x1), z62);
        const __m128d z85 = _mm_fmadd_pd(_mm_set1_pd(0.36534102436639498), z22, z83);
        const __m128d z86 = _mm_fmadd_pd(_ZW37_s, _mm_permute_pd(z33, 0x1), z84);
        const __m128d z107 = _mm_fnmadd_pd(_mm_set1_pd(0.22252093395631434), z22, z105);
        const __m128d z128 = _mm_fnmadd_pd(_mm_set1_pd(0.73305187182982634), z22, z126);
        const __m128d z129 = _mm_fmadd_pd(_ZW38_s, _mm_permute_pd(z33, 0x1), z127);
        const __m128d z150 = _mm_fnmadd_pd(_mm_set1_pd(0.98883082622512852), z22, z148);
        const __m128d z151 = _mm_fmadd_pd(_ZW39_s, _mm_permute_pd(z33, 0x1), z149);
        const __m128d z172 = _mm_fnmadd_pd(_mm_set1_pd(0.90096886790241915), z22, z170);
        const __m128d z193 = _mm_fnmadd_pd(_mm_set1_pd(0.50000000000000044), z22, z191);
        const __m128d z212 = _mm_fmadd_pd(_mm_set1_pd(0.074730093586424365), z22, z210);
        const __m128d z213 = _mm_fnmadd_pd(_ZW40_s, _mm_permute_pd(z33, 0x1), z211);
        const __m128d z234 = _mm_fmadd_pd(_mm_set1_pd(0.62348980185873337), z22, z232);
        const __m128d z255 = _mm_fmadd_pd(_mm_set1_pd(0.95557280578614057), z22, z253);
        const __m128d z256 = _mm_fnmadd_pd(_ZW41_s, _mm_permute_pd(z33, 0x1), z254);
        const __m128d z51 = _mm_add_pd(z0, z21);
        const __m128d z65 = _mm_fmadd_pd(_mm_set1_pd(0.62348980185873359), z23, z63);
        const __m128d z66 = _mm_fmadd_pd(_ZW42_s, _mm_permute_pd(z35, 0x1), z64);
        const __m128d z87 = _mm_fnmadd_pd(_mm_set1_pd(0.22252093395631434), z23, z85);
        const __m128d z88 = _mm_fmadd_pd(_ZW43_s, _mm_permute_pd(z35, 0x1), z86);
        const __m128d z108 = _mm_fmadd_pd(_ZW43_s, _mm_permute_pd(z33, 0x1), z106);
        const __m128d z109 = _mm_fnmadd_pd(_mm_set1_pd(0.90096886790241903), z23, z107);
        const __m128d z130 = _mm_fnmadd_pd(_mm_set1_pd(0.90096886790241915), z23, z128);
        const __m128d z131 = _mm_fnmadd_pd(_ZW44_s, _mm_permute_pd(z35, 0x1), z129);
        const __m128d z152 = _mm_fnmadd_pd(_mm_set1_pd(0.22252093395631459), z23, z150);
        const __m128d z153 = _mm_fnmadd_pd(_ZW43_s, _mm_permute_pd(z35, 0x1), z151);
        const __m128d z173 = _mm_fnmadd_pd(_ZW44_s, _mm_permute_pd(z33, 0x1), z171);
        const __m128d z174 = _mm_fmadd_pd(_mm_set1_pd(0.62348980185873337), z23, z172);
        const __m128d z195 = _mm_add_pd(z193, z23);
        const __m128d z214 = _mm_fmadd_pd(_mm_set1_pd(0.62348980185873359), z23, z212);
        const __m128d z215 = _mm_fmadd_pd(_ZW42_s, _mm_permute_pd(z35, 0x1), z213);
        const __m128d z235 = _mm_fnmadd_pd(_ZW45_s, _mm_permute_pd(z33, 0x1), z233);
        const __m128d z236 = _mm_fnmadd_pd(_mm_set1_pd(0.22252093395631434), z23, z234);
        const __m128d z257 = _mm_fnmadd_pd(_mm_set1_pd(0.90096886790241903), z23, z255);
        const __m128d z258 = _mm_fmadd_pd(_ZW46_s, _mm_permute_pd(z35, 0x1), z256);
        const __m128d z192 = _mm_mul_pd(_ZW47_c, z32);
        const __m128d z52 = _mm_add_pd(z51, z22);
        const __m128d z67 = _mm_fmadd_pd(_mm_set1_pd(0.36534102436639498), z24, z65);
        const __m128d z68 = _mm_fmadd_pd(_ZW37_s, _mm_permute_pd(z37, 0x1), z66);
        const __m128d z89 = _mm_fnmadd_pd(_mm_set1_pd(0.73305187182982634), z24, z87);
        const __m128d z90 = _mm_fmadd_pd(_ZW38_s, _mm_permute_pd(z37, 0x1), z88);
        const __m128d z110 = _mm_fmadd_pd(_ZW46_s, _mm_permute_pd(z35, 0x1), z108);
        const __m128d z111 = _mm_fnmadd_pd(_mm_set1_pd(0.90096886790241915), z24, z109);
        const __m128d z132 = _mm_fmadd_pd(_mm_set1_pd(0.074730093586424365), z24, z130);
        const __m128d z133 = _mm_fnmadd_pd(_ZW40_s, _mm_permute_pd(z37, 0x1), z131);
        const __m128d z154 = _mm_fmadd_pd(_mm_set1_pd(0.95557280578614057), z24, z152);
        const __m128d z155 = _mm_fnmadd_pd(_ZW41_s, _mm_permute_pd(z37, 0x1), z153);
        const __m128d z175 = _mm_fnmadd_pd(_ZW45_s, _mm_permute_pd(z35, 0x1), z173);
        const __m128d z176 = _mm_fmadd_pd(_mm_set1_pd(0.62348980185873359), z24, z174);
        const __m128d z196 = _mm_fnmadd_pd(_mm_set1_pd(0.49999999999999978), z24, z195);
        const __m128d z216 = _mm_fnmadd_pd(_mm_set1_pd(0.98883082622512863), z24, z214);
        const __m128d z217 = _mm_fnmadd_pd(_ZW48_s, _mm_permute_pd(z37, 0x1), z215);
        const __m128d z237 = _mm_fmadd_pd(_ZW43_s, _mm_permute_pd(z35, 0x1), z235);
        const __m128d z238 = _mm_fnmadd_pd(_mm_set1_pd(0.22252093395631459), z24, z236);
        const __m128d z259 = _mm_fmadd_pd(_mm_set1_pd(0.82623877431599446), z24, z257);
        const __m128d z260 = _mm_fnmadd_pd(_ZW49_s, _mm_permute_pd(z37, 0x1), z258);
        const __m128d z53 = _mm_add_pd(z52, z23);
        const __m128d z69 = _mm_fmadd_pd(_mm_set1_pd(0.074730093586424393), z25, z67);
        const __m128d z70 = _mm_fmadd_pd(_ZW40_s, _mm_permute_pd(z39, 0x1), z68);
        const __m128d z91 = _mm_fnmadd_pd(_mm_set1_pd(0.98883082622512852), z25, z89);
        const __m128d z92 = _mm_fmadd_pd(_ZW39_s, _mm_permute_pd(z39, 0x1), z90);
        const __m128d z112 = _mm_fnmadd_pd(_ZW44_s, _mm_permute_pd(z37, 0x1), z110);
        const __m128d z113 = _mm_fnmadd_pd(_mm_set1_pd(0.22252093395631459), z25, z111);
        const __m128d z134 = _mm_fmadd_pd(_mm_set1_pd(0.95557280578614057), z25, z132);
        const __m128d z135 = _mm_fnmadd_pd(_ZW41_s, _mm_permute_pd(z39, 0x1), z133);
        const __m128d z156 = _mm_fmadd_pd(_mm_set1_pd(0.36534102436639498), z25, z154);
        const __m128d z157 = _mm_fmadd_pd(_ZW37_s, _mm_permute_pd(z39, 0x1), z155);
        const __m128d z177 = _mm_fmadd_pd(_ZW42_s, _mm_permute_pd(z37, 0x1), z175);
        const __m128d z178 = _mm_fnmadd_pd(_mm_set1_pd(0.90096886790241903), z25, z176);
        const __m128d z194 = _mm_fnmadd_pd(_ZW50_s, _mm_permute_pd(z33, 0x1), z192);
        const __m128d z198 = _mm_fnmadd_pd(_mm_set1_pd(0.50000000000000044), z25, z196);
        const __m128d z218 = _mm_fmadd_pd(_mm_set1_pd(0.82623877431599446), z25, z216);
        const __m128d z219 = _mm_fnmadd_pd(_ZW49_s, _mm_permute_pd(z39, 0x1), z217);
        const __m128d z239 = _mm_fnmadd_pd(_ZW43_s, _mm_permute_pd(z37, 0x1), z237);
        const __m128d z240 = _mm_fmadd_pd(_mm_set1_pd(0.62348980185873359), z25, z238);
        const __m128d z261 = _mm_fnmadd_pd(_mm_set1_pd(0.73305187182982634), z25, z259);
        const __m128d z262 = _mm_fmadd_pd(_ZW38_s, _mm_permute_pd(z39, 0x1), z260);
        const __m128d z54 = _mm_add_pd(z53, z24);
        const __m128d z71 = _mm_fnmadd_pd(_mm_set1_pd(0.22252093395631434), z26, z69);
        const __m128d z72 = _mm_fmadd_pd(_ZW43_s, _mm_permute_pd(z41, 0x1), z70);
        const __m128d z93 = _mm_fnmadd_pd(_mm_set1_pd(0.90096886790241915), z26, z91);
        const __m128d z94 = _mm_fnmadd_pd(_ZW44_s, _mm_permute_pd(z41, 0x1), z92);
        const __m128d z114 = _mm_fnmadd_pd(_ZW43_s, _mm_permute_pd(z39, 0x1), z112);
        const __m128d z115 = _mm_fmadd_pd(_mm_set1_pd(0.62348980185873337), z26, z113);
        const __m128d z136 = _mm_fmadd_pd(_mm_set1_pd(0.62348980185873359), z26, z134);
        const __m128d z137 = _mm_fmadd_pd(_ZW42_s, _mm_permute_pd(z41, 0x1), z135);
        const __m128d z158 = _mm_fnmadd_pd(_mm_set1_pd(0.90096886790241903), z26, z156);
        const __m128d z159 = _mm_fmadd_pd(_ZW46_s, _mm_permute_pd(z41, 0x1), z157);
        const __m128d z179 = _mm_fmadd_pd(_ZW46_s, _mm_permute_pd(z39, 0x1), z177);
        const __m128d z180 = _mm_fnmadd_pd(_mm_set1_pd(0.22252093395631459), z26, z178);
        const __m128d z197 = _mm_fmadd_pd(_ZW51_s, _mm_permute_pd(z37, 0x1), z194);
        const __m128d z200 = _mm_add_pd(z198, z26);
        const __m128d z220 = _mm_fnmadd_pd(_mm_set1_pd(0.22252093395631434), z26, z218);
        const __m128d z221 = _mm_fmadd_pd(_ZW43_s, _mm_permute_pd(z41, 0x1), z219);
        const __m128d z241 = _mm_fmadd_pd(_ZW42_s, _mm_permute_pd(z39, 0x1), z239);
        const __m128d z242 = _mm_fnmadd_pd(_mm_set1_pd(0.90096886790241915), z26, z240);
        const __m128d z263 = _mm_fmadd_pd(_mm_set1_pd(0.62348980185873337), z26, z261);
        const __m128d z264 = _mm_fnmadd_pd(_ZW45_s, _mm_permute_pd(z41, 0x1), z262);
        const __m128d z55 = _mm_add_pd(z54, z25);
        const __m128d z73 = _mm_fnmadd_pd(_mm_set1_pd(0.49999999999999978), z27, z71);
        const __m128d z74 = _mm_fmadd_pd(_ZW51_s, _mm_permute_pd(z43, 0x1), z72);
        const __m128d z95 = _mm_fnmadd_pd(_mm_set1_pd(0.50000000000000044), z27, z93);
        const __m128d z96 = _mm_fnmadd_pd(_ZW50_s, _mm_permute_pd(z43, 0x1), z94);
        const __m128d z116 = _mm_fnmadd_pd(_ZW45_s, _mm_permute_pd(z41, 0x1), z114);
        const __m128d z117 = _mm_add_pd(z115, z27);
        const __m128d z138 = _mm_fnmadd_pd(_mm_set1_pd(0.49999999999999978), z27, z136);
        const __m128d z139 = _mm_fmadd_pd(_ZW51_s, _mm_permute_pd(z43, 0x1), z137);
        const __m128d z160 = _mm_fnmadd_pd(_mm_set1_pd(0.50000000000000044), z27, z158);
        const __m128d z161 = _mm_fnmadd_pd(_ZW50_s, _mm_permute_pd(z43, 0x1), z159);
        const __m128d z181 = _mm_fnmadd_pd(_ZW43_s, _mm_permute_pd(z41, 0x1), z179);
        const __m128d z182 = _mm_add_pd(z180, z27);
        const __m128d z199 = _mm_fnmadd_pd(_ZW50_s, _mm_permute_pd(z39, 0x1), z197);
        const __m128d z201 = _mm_fnmadd_pd(_mm_set1_pd(0.49999999999999978), z27, z200);
        const __m128d z222 = _mm_fnmadd_pd(_mm_set1_pd(0.50000000000000044), z27, z220);
        const __m128d z223 = _mm_fnmadd_pd(_ZW50_s, _mm_permute_pd(z43, 0x1), z221);
        const __m128d z243 = _mm_fnmadd_pd(_ZW44_s, _mm_permute_pd(z41, 0x1), z241);
        const __m128d z244 = _mm_add_pd(z242, z27);
        const __m128d z265 = _mm_fnmadd_pd(_mm_set1_pd(0.49999999999999978), z27, z263);
        const __m128d z266 = _mm_fmadd_pd(_ZW51_s, _mm_permute_pd(z43, 0x1), z264);
        const __m128d z56 = _mm_add_pd(z55, z26);
        const __m128d z75 = _mm_fnmadd_pd(_mm_set1_pd(0.73305187182982634), z28, z73);
        const __m128d z76 = _mm_fmadd_pd(_ZW38_s, _mm_permute_pd(z45, 0x1), z74);
        const __m128d z97 = _mm_fmadd_pd(_mm_set1_pd(0.074730093586424365), z28, z95);
        const __m128d z98 = _mm_fnmadd_pd(_ZW40_s, _mm_permute_pd(z45, 0x1), z96);
        const __m128d z118 = _mm_fmadd_pd(_mm_set1_pd(0.62348980185873359), z28, z117);
        const __m128d z119 = _mm_fmadd_pd(_ZW42_s, _mm_permute_pd(z45, 0x1), z116);
        const __m128d z140 = _mm_fnmadd_pd(_mm_set1_pd(0.98883082622512863), z28, z138);
        const __m128d z141 = _mm_fnmadd_pd(_ZW48_s, _mm_permute_pd(z45, 0x1), z139);
        const __m128d z162 = _mm_fmadd_pd(_mm_set1_pd(0.82623877431599446), z28, z160);
        const __m128d z163 = _mm_fnmadd_pd(_ZW49_s, _mm_permute_pd(z45, 0x1), z161);
        const __m128d z183 = _mm_fnmadd_pd(_mm_set1_pd(0.22252093395631434), z28, z182);
        const __m128d z184 = _mm_fmadd_pd(_ZW43_s, _mm_permute_pd(z45, 0x1), z181);
        const __m128d z202 = _mm_fmadd_pd(_ZW51_s, _mm_permute_pd(z43, 0x1), z199);
        const __m128d z203 = _mm_fnmadd_pd(_mm_set1_pd(0.50000000000000044), z28, z201);
        const __m128d z224 = _mm_fmadd_pd(_mm_set1_pd(0.95557280578614068), z28, z222);
        const __m128d z225 = _mm_fmadd_pd(_ZW52_s, _mm_permute_pd(z45, 0x1), z223);
        const __m128d z245 = _mm_fnmadd_pd(_mm_set1_pd(0.90096886790241903), z28, z244);
        const __m128d z246 = _mm_fmadd_pd(_ZW46_s, _mm_permute_pd(z45, 0x1), z243);
        const __m128d z267 = _mm_fmadd_pd(_mm_set1_pd(0.36534102436639537), z28, z265);
        const __m128d z268 = _mm_fnmadd_pd(_ZW53_s, _mm_permute_pd(z45, 0x1), z266);
        const __m128d z57 = _mm_add_pd(z56, z27);
        const __m128d z77 = _mm_fnmadd_pd(_mm_set1_pd(0.90096886790241903), z29, z75);
        const __m128d z78 = _mm_fmadd_pd(_ZW46_s, _mm_permute_pd(z47, 0x1), z76);
        const __m128d z99 = _mm_fmadd_pd(_mm_set1_pd(0.62348980185873337), z29, z97);
        const __m128d z100 = _mm_fnmadd_pd(_ZW45_s, _mm_permute_pd(z47, 0x1), z98);
        const __m128d z120 = _mm_fnmadd_pd(_mm_set1_pd(0.22252093395631434), z29, z118);
        const __m128d z121 = _mm_fmadd_pd(_ZW43_s, _mm_permute_pd(z47, 0x1), z119);
        const __m128d z142 = _mm_fnmadd_pd(_mm_set1_pd(0.22252093395631459), z29, z140);
        const __m128d z143 = _mm_fnmadd_pd(_ZW43_s, _mm_permute_pd(z47, 0x1), z141);
        const __m128d z164 = _mm_fmadd_pd(_mm_set1_pd(0.62348980185873359), z29, z162);
        const __m128d z165 = _mm_fmadd_pd(_ZW42_s, _mm_permute_pd(z47, 0x1), z163);
        const __m128d z185 = _mm_fnmadd_pd(_mm_set1_pd(0.90096886790241915), z29, z183);
        const __m128d z186 = _mm_fnmadd_pd(_ZW44_s, _mm_permute_pd(z47, 0x1), z184);
        const __m128d z204 = _mm_fnmadd_pd(_ZW50_s, _mm_permute_pd(z45, 0x1), z202);
        const __m128d z205 = _mm_add_pd(z203, z29);
        const __m128d z226 = _mm_fnmadd_pd(_mm_set1_pd(0.90096886790241903), z29, z224);
        const __m128d z227 = _mm_fmadd_pd(_ZW46_s, _mm_permute_pd(z47, 0x1), z225);
        const __m128d z247 = _mm_fmadd_pd(_mm_set1_pd(0.62348980185873337), z29, z245);
        const __m128d z248 = _mm_fnmadd_pd(_ZW45_s, _mm_permute_pd(z47, 0x1), z246);
        const __m128d z269 = _mm_fnmadd_pd(_mm_set1_pd(0.22252093395631434), z29, z267);
        const __m128d z270 = _mm_fmadd_pd(_ZW43_s, _mm_permute_pd(z47, 0x1), z268);
        const __m128d z58 = _mm_add_pd(z57, z28);
        const __m128d z79 = _mm_fnmadd_pd(_mm_set1_pd(0.98883082622512852), z30, z77);
        const __m128d z80 = _mm_fmadd_pd(_ZW39_s, _mm_permute_pd(z49, 0x1), z78);
        const __m128d z101 = _mm_fmadd_pd(_mm_set1_pd(0.95557280578614057), z30, z99);
        const __m128d z102 = _mm_fnmadd_pd(_ZW41_s, _mm_permute_pd(z49, 0x1), z100);
        const __m128d z122 = _mm_fnmadd_pd(_mm_set1_pd(0.90096886790241903), z30, z120);
        const __m128d z123 = _mm_fmadd_pd(_ZW46_s, _mm_permute_pd(z49, 0x1), z121);
        const __m128d z144 = _mm_fmadd_pd(_mm_set1_pd(0.82623877431599446), z30, z142);
        const __m128d z145 = _mm_fnmadd_pd(_ZW49_s, _mm_permute_pd(z49, 0x1), z143);
        const __m128d z166 = _mm_fnmadd_pd(_mm_set1_pd(0.73305187182982634), z30, z164);
        const __m128d z167 = _mm_fmadd_pd(_ZW38_s, _mm_permute_pd(z49, 0x1), z165);
        const __m128d z187 = _mm_fmadd_pd(_mm_set1_pd(0.62348980185873337), z30, z185);
        const __m128d z188 = _mm_fnmadd_pd(_ZW45_s, _mm_permute_pd(z49, 0x1), z186);
        const __m128d z206 = _mm_fnmadd_pd(_mm_set1_pd(0.49999999999999978), z30, z205);
        const __m128d z207 = _mm_fmadd_pd(_ZW51_s, _mm_permute_pd(z49, 0x1), z204);
        const __m128d z228 = _mm_fmadd_pd(_mm_set1_pd(0.36534102436639537), z30, z226);
        const __m128d z229 = _mm_fnmadd_pd(_ZW53_s, _mm_permute_pd(z49, 0x1), z227);
        const __m128d z249 = _mm_fnmadd_pd(_mm_set1_pd(0.22252093395631434), z30, z247);
        const __m128d z250 = _mm_fmadd_pd(_ZW43_s, _mm_permute_pd(z49, 0x1), z248);
        const __m128d z271 = _mm_fmadd_pd(_mm_set1_pd(0.074730093586424365), z30, z269);
        const __m128d z272 = _mm_fnmadd_pd(_ZW40_s, _mm_permute_pd(z49, 0x1), z270);
        const __m128d z59 = _mm_add_pd(z58, z29);
        const __m128d z60 = _mm_add_pd(z59, z30);
        const __m128d z81 = _mm_sub_pd(z79, z80);
        const __m128d z294 = _mm_fmadd_pd(_wc20_n, z81, _mm_mul_pd(_ws20_n, _mm_permute_pd(z81, 0x1)));
        const __m128d z82 = _mm_add_pd(z79, z80);
        const __m128d z275 = _mm_fmadd_pd(_wc1_n, z82, _mm_mul_pd(_ws1_n, _mm_permute_pd(z82, 0x1)));
        const __m128d z103 = _mm_sub_pd(z101, z102);
        const __m128d z293 = _mm_fmadd_pd(_wc19_n, z103, _mm_mul_pd(_ws19_n, _mm_permute_pd(z103, 0x1)));
        const __m128d z104 = _mm_add_pd(z101, z102);
        const __m128d z276 = _mm_fmadd_pd(_wc2_n, z104, _mm_mul_pd(_ws2_n, _mm_permute_pd(z104, 0x1)));
        const __m128d z124 = _mm_sub_pd(z122, z123);
        const __m128d z292 = _mm_fmadd_pd(_wc18_n, z124, _mm_mul_pd(_ws18_n, _mm_permute_pd(z124, 0x1)));
        const __m128d z125 = _mm_add_pd(z122, z123);
        const __m128d z277 = _mm_fmadd_pd(_wc3_n, z125, _mm_mul_pd(_ws3_n, _mm_permute_pd(z125, 0x1)));
        const __m128d z146 = _mm_sub_pd(z144, z145);
        const __m128d z291 = _mm_fmadd_pd(_wc17_n, z146, _mm_mul_pd(_ws17_n, _mm_permute_pd(z146, 0x1)));
        const __m128d z147 = _mm_add_pd(z144, z145);
        const __m128d z278 = _mm_fmadd_pd(_wc4_n, z147, _mm_mul_pd(_ws4_n, _mm_permute_pd(z147, 0x1)));
        const __m128d z168 = _mm_sub_pd(z166, z167);
        const __m128d z290 = _mm_fmadd_pd(_wc16_n, z168, _mm_mul_pd(_ws16_n, _mm_permute_pd(z168, 0x1)));
        const __m128d z169 = _mm_add_pd(z166, z167);
        const __m128d z279 = _mm_fmadd_pd(_wc5_n, z169, _mm_mul_pd(_ws5_n, _mm_permute_pd(z169, 0x1)));
        const __m128d z189 = _mm_sub_pd(z187, z188);
        const __m128d z289 = _mm_fmadd_pd(_wc15_n, z189, _mm_mul_pd(_ws15_n, _mm_permute_pd(z189, 0x1)));
        const __m128d z190 = _mm_add_pd(z187, z188);
        const __m128d z280 = _mm_fmadd_pd(_wc6_n, z190, _mm_mul_pd(_ws6_n, _mm_permute_pd(z190, 0x1)));
        const __m128d z208 = _mm_sub_pd(z206, z207);
        const __m128d z288 = _mm_fmadd_pd(_wc14_n, z208, _mm_mul_pd(_ws14_n, _mm_permute_pd(z208, 0x1)));
        const __m128d z209 = _mm_add_pd(z206, z207);
        const __m128d z281 = _mm_fmadd_pd(_wc7_n, z209, _mm_mul_pd(_ws7_n, _mm_permute_pd(z209, 0x1)));
        const __m128d z230 = _mm_sub_pd(z228, z229);
        const __m128d z287 = _mm_fmadd_pd(_wc13_n, z230, _mm_mul_pd(_ws13_n, _mm_permute_pd(z230, 0x1)));
        const __m128d z231 = _mm_add_pd(z228, z229);
        const __m128d z282 = _mm_fmadd_pd(_wc8_n, z231, _mm_mul_pd(_ws8_n, _mm_permute_pd(z231, 0x1)));
        const __m128d z251 = _mm_sub_pd(z249, z250);
        const __m128d z286 = _mm_fmadd_pd(_wc12_n, z251, _mm_mul_pd(_ws12_n, _mm_permute_pd(z251, 0x1)));
        const __m128d z252 = _mm_add_pd(z249, z250);
        const __m128d z283 = _mm_fmadd_pd(_wc9_n, z252, _mm_mul_pd(_ws9_n, _mm_permute_pd(z252, 0x1)));
        const __m128d z273 = _mm_sub_pd(z271, z272);
        const __m128d z285 = _mm_fmadd_pd(_wc11_n, z273, _mm_mul_pd(_ws11_n, _mm_permute_pd(z273, 0x1)));
        const __m128d z274 = _mm_add_pd(z271, z272);
        const __m128d z284 = _mm_fmadd_pd(_wc10_n, z274, _mm_mul_pd(_ws10_n, _mm_permute_pd(z274, 0x1)));
        _mm_storeu_pd(&zout[2*((size_t)0*OLs + (size_t)k*OGs)], z60);
        _mm_storeu_pd(&zout[2*((size_t)1*OLs + (size_t)k*OGs)], z275);
        _mm_storeu_pd(&zout[2*((size_t)2*OLs + (size_t)k*OGs)], z276);
        _mm_storeu_pd(&zout[2*((size_t)3*OLs + (size_t)k*OGs)], z277);
        _mm_storeu_pd(&zout[2*((size_t)4*OLs + (size_t)k*OGs)], z278);
        _mm_storeu_pd(&zout[2*((size_t)5*OLs + (size_t)k*OGs)], z279);
        _mm_storeu_pd(&zout[2*((size_t)6*OLs + (size_t)k*OGs)], z280);
        _mm_storeu_pd(&zout[2*((size_t)7*OLs + (size_t)k*OGs)], z281);
        _mm_storeu_pd(&zout[2*((size_t)8*OLs + (size_t)k*OGs)], z282);
        _mm_storeu_pd(&zout[2*((size_t)9*OLs + (size_t)k*OGs)], z283);
        _mm_storeu_pd(&zout[2*((size_t)10*OLs + (size_t)k*OGs)], z284);
        _mm_storeu_pd(&zout[2*((size_t)11*OLs + (size_t)k*OGs)], z285);
        _mm_storeu_pd(&zout[2*((size_t)12*OLs + (size_t)k*OGs)], z286);
        _mm_storeu_pd(&zout[2*((size_t)13*OLs + (size_t)k*OGs)], z287);
        _mm_storeu_pd(&zout[2*((size_t)14*OLs + (size_t)k*OGs)], z288);
        _mm_storeu_pd(&zout[2*((size_t)15*OLs + (size_t)k*OGs)], z289);
        _mm_storeu_pd(&zout[2*((size_t)16*OLs + (size_t)k*OGs)], z290);
        _mm_storeu_pd(&zout[2*((size_t)17*OLs + (size_t)k*OGs)], z291);
        _mm_storeu_pd(&zout[2*((size_t)18*OLs + (size_t)k*OGs)], z292);
        _mm_storeu_pd(&zout[2*((size_t)19*OLs + (size_t)k*OGs)], z293);
        _mm_storeu_pd(&zout[2*((size_t)20*OLs + (size_t)k*OGs)], z294);
    }
}

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix21_z_t2csght_bwd_avx512(
    const double *            zin,
    const double *            zin_unused,
    double       *            zout,
    double       *            zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    /* t2csght: the transposed group loop reading the HALF SPECTRUM: zin = the caller's spectrum, zin_unused = obase (its natural bases, scaled, stride count), zout_unused = its mirror base (in + 2N); Ls / OLs = the leg stride and column pitch there; the blocks go out in block order (a last stage: one column per block, leg stride 1, column pitch R). Gs = groups; one call per stage. */
    const size_t *obase = (const size_t *)zin_unused;
    for (size_t g = 0; g < Gs; g++)   /* a last stage: one column per block */
        _t2csght21_body(zin + 2 * obase[g * count], zout_unused,
                        zout + 2 * (g * count * 21), zin,
                        tw_re, tw_im + 64 * g, Ls, OLs, 1, 21, count);
}
