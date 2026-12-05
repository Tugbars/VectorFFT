/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix19_z_t2csgh_fwd_avx512 - a 19-point forward DFT with twiddles that the kernel generates,
 * on columns that stand a stride apart, for all the groups of a stage in one call, at the edge of
 * a half spectrum.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns k: leg l, for l = 1..18, is multiplied by its twiddle, and then
 *   the forward DFT of the 19 legs zin[2*(l*Ls + k*Gs)] is taken. Output p of column k goes to
 *   zout[2*(p*OLs + k*OGs)]. A column is one block of a stage of the flat chain: the columns
 *   stand Gs apart in the input and OGs apart in the output. zout may be zin: an iteration loads
 *   all its inputs before it stores.
 *   The twiddles are generated from two tables. tw_re, for the stage: for each group of 4
 *   columns, one record for each base twiddle of the radix (5 of them), with the step of the
 *   twiddle from column to column raised to the base. tw_im, for the call: the twiddle of the
 *   first column raised to each base. The kernel forms a base twiddle as the product of the two,
 *   and the twiddles of the other legs from the bases. A record is 16 values: the cosines of the
 *   columns, each twice, then their sines with alternating sign.
 *   The exported function runs a whole stage in one call: Gs groups of `count` columns. Group g
 *   reads its columns from zin + 2*g*count*19*Ls and writes them at zout + 2*obase[g*count],
 *   where obase is a table of positions that is passed as the second argument; its part of tw_im
 *   starts 80*g values in. All this is repeated for the Ls positions inside a block. This is the
 *   last stage of a real transform: the stores write the half spectrum, and an output of the
 *   other half is stored as its conjugate at the mirror position, which the fourth argument
 *   locates.
 *   Any count of at least 1. The main loop takes 4 columns for each iteration; what it leaves:
 *   two columns in one 256-bit pass, and then one in a 128-bit pass.
 *   The odd transform is taken in passes. Pass 1 forms the sums and the differences of the pairs
 *   of legs l and 19 - l, stores output 0, and parks the pairs in the array S[] on the stack. The
 *   later passes each take a block of 6 pairs of outputs p and 19 - p and read the parked values
 *   back. So the kernel holds about 12 values at once, where a body of one pass opens the sums of
 *   all 19 outputs together.
 *
 * Figures, one iteration of the main loop: 4 columns
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             193: 45 add/sub, 54 mul, 72 fused multiply-add, 22 sign flips
 *   shuffles               70
 *   loads / stores         54 / 63, and 18 broadcasts of a scalar
 *   values alive at once   55 at most, in the order written
 *   stack, GCC 16.2 -O3    108 stores, 111 reads (whole function, widest registers, S[] included)
 *
 * Made by
 *   gen_radix.exe 19 --cil-t2csgh --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m512d _M_IM = { 0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0 };  /* negate im lanes: x*(-i) */
static const __m128d _M_IM_n = { 0.0, -0.0 };  /* tail twin */
static const __m256d _M_IM_y = { 0.0, -0.0, 0.0, -0.0 };  /* ymm tail twin */
static const __m256d _ZW0_c = { 0.32469946920468346, 0.32469946920468346, 0.32469946920468346, 0.32469946920468346 };
static const __m256d _ZW0_s = { -0, 0, -0, 0 };
static const __m256d _ZW1_c = { 0.61421271268966782, 0.61421271268966782, 0.61421271268966782, 0.61421271268966782 };
static const __m256d _ZW1_s = { -0, 0, -0, 0 };
static const __m256d _ZW10_c = { 1, 1, 1, 1 };
static const __m256d _ZW10_s = { -0.96940026593933037, 0.96940026593933037, -0.96940026593933037, 0.96940026593933037 };
static const __m256d _ZW11_c = { 1, 1, 1, 1 };
static const __m256d _ZW11_s = { -0.9157733266550574, 0.9157733266550574, -0.9157733266550574, 0.9157733266550574 };
static const __m256d _ZW12_c = { 1, 1, 1, 1 };
static const __m256d _ZW12_s = { -0.47594739303707367, 0.47594739303707367, -0.47594739303707367, 0.47594739303707367 };
static const __m256d _ZW13_c = { 1, 1, 1, 1 };
static const __m256d _ZW13_s = { -0.16459459028073378, 0.16459459028073378, -0.16459459028073378, 0.16459459028073378 };
static const __m256d _ZW14_c = { 1, 1, 1, 1 };
static const __m256d _ZW14_s = { -0.73572391067313159, 0.73572391067313159, -0.73572391067313159, 0.73572391067313159 };
static const __m256d _ZW15_c = { 1, 1, 1, 1 };
static const __m256d _ZW15_s = { -0.99658449300666985, 0.99658449300666985, -0.99658449300666985, 0.99658449300666985 };
static const __m256d _ZW16_c = { 1, 1, 1, 1 };
static const __m256d _ZW16_s = { -0.83716647826252877, 0.83716647826252877, -0.83716647826252877, 0.83716647826252877 };
static const __m256d _ZW17_c = { 1, 1, 1, 1 };
static const __m256d _ZW17_s = { -0.32469946920468373, 0.32469946920468373, -0.32469946920468373, 0.32469946920468373 };
static const __m256d _ZW18_c = { 1, 1, 1, 1 };
static const __m256d _ZW18_s = { -0.83716647826252855, 0.83716647826252855, -0.83716647826252855, 0.83716647826252855 };
static const __m256d _ZW19_c = { 1, 1, 1, 1 };
static const __m256d _ZW19_s = { -0.16459459028073403, 0.16459459028073403, -0.16459459028073403, 0.16459459028073403 };
static const __m256d _ZW2_c = { 0.83716647826252855, 0.83716647826252855, 0.83716647826252855, 0.83716647826252855 };
static const __m256d _ZW2_s = { -0, 0, -0, 0 };
static const __m256d _ZW20_c = { 1, 1, 1, 1 };
static const __m256d _ZW20_s = { -0.96940026593933049, 0.96940026593933049, -0.96940026593933049, 0.96940026593933049 };
static const __m256d _ZW21_c = { 1, 1, 1, 1 };
static const __m256d _ZW21_s = { -0.32469946920468346, 0.32469946920468346, -0.32469946920468346, 0.32469946920468346 };
static const __m256d _ZW22_c = { 1, 1, 1, 1 };
static const __m256d _ZW22_s = { -0.91577332665505762, 0.91577332665505762, -0.91577332665505762, 0.91577332665505762 };
static const __m256d _ZW23_c = { 1, 1, 1, 1 };
static const __m256d _ZW23_s = { -0.61421271268966737, 0.61421271268966737, -0.61421271268966737, 0.61421271268966737 };
static const __m256d _ZW24_c = { 1, 1, 1, 1 };
static const __m256d _ZW24_s = { -0.47594739303707312, 0.47594739303707312, -0.47594739303707312, 0.47594739303707312 };
static const __m256d _ZW25_c = { 1, 1, 1, 1 };
static const __m256d _ZW25_s = { -0.73572391067313181, 0.73572391067313181, -0.73572391067313181, 0.73572391067313181 };
static const __m128d _ZW26_c = { 0.32469946920468346, 0.32469946920468346 };
static const __m128d _ZW26_s = { -0, 0 };
static const __m128d _ZW27_c = { 0.61421271268966782, 0.61421271268966782 };
static const __m128d _ZW27_s = { -0, 0 };
static const __m128d _ZW28_c = { 0.83716647826252855, 0.83716647826252855 };
static const __m128d _ZW28_s = { -0, 0 };
static const __m128d _ZW29_c = { 0.96940026593933037, 0.96940026593933037 };
static const __m128d _ZW29_s = { -0, 0 };
static const __m256d _ZW3_c = { 0.96940026593933037, 0.96940026593933037, 0.96940026593933037, 0.96940026593933037 };
static const __m256d _ZW3_s = { -0, 0, -0, 0 };
static const __m128d _ZW30_c = { 0.99658449300666985, 0.99658449300666985 };
static const __m128d _ZW30_s = { -0, 0 };
static const __m128d _ZW31_c = { 0.9157733266550574, 0.9157733266550574 };
static const __m128d _ZW31_s = { -0, 0 };
static const __m128d _ZW32_c = { 0.73572391067313181, 0.73572391067313181 };
static const __m128d _ZW32_s = { -0, 0 };
static const __m128d _ZW33_c = { 0.47594739303707367, 0.47594739303707367 };
static const __m128d _ZW33_s = { -0, 0 };
static const __m128d _ZW34_c = { 0.16459459028073403, 0.16459459028073403 };
static const __m128d _ZW34_s = { -0, 0 };
static const __m128d _ZW35_c = { 1, 1 };
static const __m128d _ZW35_s = { -0.61421271268966782, 0.61421271268966782 };
static const __m128d _ZW36_c = { 1, 1 };
static const __m128d _ZW36_s = { -0.96940026593933037, 0.96940026593933037 };
static const __m128d _ZW37_c = { 1, 1 };
static const __m128d _ZW37_s = { -0.9157733266550574, 0.9157733266550574 };
static const __m128d _ZW38_c = { 1, 1 };
static const __m128d _ZW38_s = { -0.47594739303707367, 0.47594739303707367 };
static const __m128d _ZW39_c = { 1, 1 };
static const __m128d _ZW39_s = { -0.16459459028073378, 0.16459459028073378 };
static const __m256d _ZW4_c = { 0.99658449300666985, 0.99658449300666985, 0.99658449300666985, 0.99658449300666985 };
static const __m256d _ZW4_s = { -0, 0, -0, 0 };
static const __m128d _ZW40_c = { 1, 1 };
static const __m128d _ZW40_s = { -0.73572391067313159, 0.73572391067313159 };
static const __m128d _ZW41_c = { 1, 1 };
static const __m128d _ZW41_s = { -0.99658449300666985, 0.99658449300666985 };
static const __m128d _ZW42_c = { 1, 1 };
static const __m128d _ZW42_s = { -0.83716647826252877, 0.83716647826252877 };
static const __m128d _ZW43_c = { 1, 1 };
static const __m128d _ZW43_s = { -0.32469946920468373, 0.32469946920468373 };
static const __m128d _ZW44_c = { 1, 1 };
static const __m128d _ZW44_s = { -0.83716647826252855, 0.83716647826252855 };
static const __m128d _ZW45_c = { 1, 1 };
static const __m128d _ZW45_s = { -0.16459459028073403, 0.16459459028073403 };
static const __m128d _ZW46_c = { 1, 1 };
static const __m128d _ZW46_s = { -0.96940026593933049, 0.96940026593933049 };
static const __m128d _ZW47_c = { 1, 1 };
static const __m128d _ZW47_s = { -0.32469946920468346, 0.32469946920468346 };
static const __m128d _ZW48_c = { 1, 1 };
static const __m128d _ZW48_s = { -0.91577332665505762, 0.91577332665505762 };
static const __m128d _ZW49_c = { 1, 1 };
static const __m128d _ZW49_s = { -0.61421271268966737, 0.61421271268966737 };
static const __m256d _ZW5_c = { 0.9157733266550574, 0.9157733266550574, 0.9157733266550574, 0.9157733266550574 };
static const __m256d _ZW5_s = { -0, 0, -0, 0 };
static const __m128d _ZW50_c = { 1, 1 };
static const __m128d _ZW50_s = { -0.47594739303707312, 0.47594739303707312 };
static const __m128d _ZW51_c = { 1, 1 };
static const __m128d _ZW51_s = { -0.73572391067313181, 0.73572391067313181 };
static const __m256d _ZW6_c = { 0.73572391067313181, 0.73572391067313181, 0.73572391067313181, 0.73572391067313181 };
static const __m256d _ZW6_s = { -0, 0, -0, 0 };
static const __m256d _ZW7_c = { 0.47594739303707367, 0.47594739303707367, 0.47594739303707367, 0.47594739303707367 };
static const __m256d _ZW7_s = { -0, 0, -0, 0 };
static const __m256d _ZW8_c = { 0.16459459028073403, 0.16459459028073403, 0.16459459028073403, 0.16459459028073403 };
static const __m256d _ZW8_s = { -0, 0, -0, 0 };
static const __m256d _ZW9_c = { 1, 1, 1, 1 };
static const __m256d _ZW9_s = { -0.61421271268966782, 0.61421271268966782, -0.61421271268966782, 0.61421271268966782 };
/* odd blocked: the weights of output m (row m-1) at term i (column i), cos / sin of 2*pi*((i+1)*m mod 19)/19 */
static const double _ODDC_19[9][9] = {
  { 0.94581724170063464, 0.78914050939639357, 0.54694815812242692, 0.24548548714079924, -0.082579345472332269, -0.40169542465296942, -0.67728157162574087, -0.87947375120648896, -0.98636130340272232 },
  { 0.78914050939639357, 0.24548548714079924, -0.40169542465296942, -0.87947375120648896, -0.98636130340272243, -0.6772815716257411, -0.082579345472332741, 0.54694815812242659, 0.94581724170063464 },
  { 0.54694815812242692, -0.40169542465296942, -0.98636130340272232, -0.6772815716257411, 0.24548548714079879, 0.94581724170063464, 0.78914050939639357, -0.082579345472332269, -0.87947375120648896 },
  { 0.24548548714079924, -0.87947375120648896, -0.6772815716257411, 0.54694815812242659, 0.94581724170063464, -0.082579345472332269, -0.98636130340272232, -0.40169542465296904, 0.78914050939639391 },
  { -0.082579345472332269, -0.98636130340272243, 0.24548548714079879, 0.94581724170063464, -0.40169542465296942, -0.8794737512064893, 0.54694815812242659, 0.78914050939639357, -0.67728157162574087 },
  { -0.40169542465296942, -0.6772815716257411, 0.94581724170063464, -0.082579345472332269, -0.8794737512064893, 0.78914050939639391, 0.24548548714079924, -0.98636130340272243, 0.54694815812242659 },
  { -0.67728157162574087, -0.082579345472332741, 0.78914050939639357, -0.98636130340272232, 0.54694815812242659, 0.24548548714079924, -0.8794737512064893, 0.94581724170063464, -0.40169542465296942 },
  { -0.87947375120648896, 0.54694815812242659, -0.082579345472332269, -0.40169542465296904, 0.78914050939639357, -0.98636130340272243, 0.94581724170063464, -0.67728157162574087, 0.24548548714079879 },
  { -0.98636130340272232, 0.94581724170063464, -0.87947375120648896, 0.78914050939639391, -0.67728157162574087, 0.54694815812242659, -0.40169542465296942, 0.24548548714079879, -0.082579345472332269 }
};
static const double _ODDS_19[9][9] = {
  { 0.32469946920468346, 0.61421271268966782, 0.83716647826252855, 0.96940026593933037, 0.99658449300666985, 0.9157733266550574, 0.73572391067313181, 0.47594739303707367, 0.16459459028073403 },
  { 0.61421271268966782, 0.96940026593933037, 0.9157733266550574, 0.47594739303707367, -0.16459459028073378, -0.73572391067313159, -0.99658449300666985, -0.83716647826252877, -0.32469946920468373 },
  { 0.83716647826252855, 0.9157733266550574, 0.16459459028073403, -0.73572391067313159, -0.96940026593933049, -0.32469946920468373, 0.61421271268966782, 0.99658449300666985, 0.47594739303707367 },
  { 0.96940026593933037, 0.47594739303707367, -0.73572391067313159, -0.83716647826252877, 0.32469946920468346, 0.99658449300666985, 0.16459459028073403, -0.91577332665505762, -0.61421271268966737 },
  { 0.99658449300666985, -0.16459459028073378, -0.96940026593933049, 0.32469946920468346, 0.9157733266550574, -0.47594739303707312, -0.83716647826252877, 0.61421271268966782, 0.73572391067313181 },
  { 0.9157733266550574, -0.73572391067313159, -0.32469946920468373, 0.99658449300666985, -0.47594739303707312, -0.61421271268966737, 0.96940026593933037, -0.16459459028073378, -0.83716647826252877 },
  { 0.73572391067313181, -0.99658449300666985, 0.61421271268966782, 0.16459459028073403, -0.83716647826252877, 0.96940026593933037, -0.47594739303707312, -0.32469946920468373, 0.9157733266550574 },
  { 0.47594739303707367, -0.83716647826252877, 0.99658449300666985, -0.91577332665505762, 0.61421271268966782, -0.16459459028073378, -0.32469946920468373, 0.73572391067313181, -0.96940026593933049 },
  { 0.16459459028073403, -0.32469946920468373, 0.47594739303707367, -0.61421271268966737, 0.73572391067313181, -0.83716647826252877, 0.9157733266550574, -0.96940026593933049, 0.99658449300666985 }
};

static __attribute__((always_inline)) inline void _t2csgh19_body(
    const double *            zin,
    const double *            zin_unused,
    double       *            zout,
    double       *            zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im; (void)Gs; (void)OGs;
    const size_t _d0 = (size_t)(zout - zin_unused) / 2;   /* this column's place in the half spectrum */
    double S[152];  /* half-DFT spill: function-scope, L1-hot across iterations */
    const __m512d _wgc0 = _mm512_loadu_pd(&tw_im[0]);
    const __m512d _wgs0 = _mm512_loadu_pd(&tw_im[8]);
    const __m512d _wgc1 = _mm512_loadu_pd(&tw_im[16]);
    const __m512d _wgs1 = _mm512_loadu_pd(&tw_im[24]);
    const __m512d _wgc2 = _mm512_loadu_pd(&tw_im[32]);
    const __m512d _wgs2 = _mm512_loadu_pd(&tw_im[40]);
    const __m512d _wgc3 = _mm512_loadu_pd(&tw_im[48]);
    const __m512d _wgs3 = _mm512_loadu_pd(&tw_im[56]);
    const __m512d _wgc4 = _mm512_loadu_pd(&tw_im[64]);
    const __m512d _wgs4 = _mm512_loadu_pd(&tw_im[72]);
    size_t k = 0;
    for (; k + 4 <= count; k += 4) {
        const double *twp = tw_re + (k / 4) * (size_t)80;
        const __m512d _t1c0 = _mm512_loadu_pd(&twp[0]);
        const __m512d _t1s0 = _mm512_loadu_pd(&twp[8]);
        const __m512d _wc1 = _mm512_fnmadd_pd(_t1s0, _wgs0, _mm512_mul_pd(_t1c0, _wgc0));
        const __m512d _ws1 = _mm512_fmadd_pd(_t1c0, _wgs0, _mm512_mul_pd(_t1s0, _wgc0));
        const __m512d _t1c1 = _mm512_loadu_pd(&twp[16]);
        const __m512d _t1s1 = _mm512_loadu_pd(&twp[24]);
        const __m512d _wc2 = _mm512_fnmadd_pd(_t1s1, _wgs1, _mm512_mul_pd(_t1c1, _wgc1));
        const __m512d _ws2 = _mm512_fmadd_pd(_t1c1, _wgs1, _mm512_mul_pd(_t1s1, _wgc1));
        const __m512d _t1c2 = _mm512_loadu_pd(&twp[32]);
        const __m512d _t1s2 = _mm512_loadu_pd(&twp[40]);
        const __m512d _wc4 = _mm512_fnmadd_pd(_t1s2, _wgs2, _mm512_mul_pd(_t1c2, _wgc2));
        const __m512d _ws4 = _mm512_fmadd_pd(_t1c2, _wgs2, _mm512_mul_pd(_t1s2, _wgc2));
        const __m512d _t1c3 = _mm512_loadu_pd(&twp[48]);
        const __m512d _t1s3 = _mm512_loadu_pd(&twp[56]);
        const __m512d _wc8 = _mm512_fnmadd_pd(_t1s3, _wgs3, _mm512_mul_pd(_t1c3, _wgc3));
        const __m512d _ws8 = _mm512_fmadd_pd(_t1c3, _wgs3, _mm512_mul_pd(_t1s3, _wgc3));
        const __m512d _t1c4 = _mm512_loadu_pd(&twp[64]);
        const __m512d _t1s4 = _mm512_loadu_pd(&twp[72]);
        const __m512d _wc16 = _mm512_fnmadd_pd(_t1s4, _wgs4, _mm512_mul_pd(_t1c4, _wgc4));
        const __m512d _ws16 = _mm512_fmadd_pd(_t1c4, _wgs4, _mm512_mul_pd(_t1s4, _wgc4));
        const __m512d _wc3 = _mm512_fnmadd_pd(_ws2, _ws1, _mm512_mul_pd(_wc2, _wc1));
        const __m512d _ws3 = _mm512_fmadd_pd(_wc2, _ws1, _mm512_mul_pd(_ws2, _wc1));
        const __m512d _wc5 = _mm512_fnmadd_pd(_ws4, _ws1, _mm512_mul_pd(_wc4, _wc1));
        const __m512d _ws5 = _mm512_fmadd_pd(_wc4, _ws1, _mm512_mul_pd(_ws4, _wc1));
        const __m512d _wc6 = _mm512_fnmadd_pd(_ws4, _ws2, _mm512_mul_pd(_wc4, _wc2));
        const __m512d _ws6 = _mm512_fmadd_pd(_wc4, _ws2, _mm512_mul_pd(_ws4, _wc2));
        const __m512d _wc7 = _mm512_fnmadd_pd(_ws4, _ws3, _mm512_mul_pd(_wc4, _wc3));
        const __m512d _ws7 = _mm512_fmadd_pd(_wc4, _ws3, _mm512_mul_pd(_ws4, _wc3));
        const __m512d _wc9 = _mm512_fnmadd_pd(_ws8, _ws1, _mm512_mul_pd(_wc8, _wc1));
        const __m512d _ws9 = _mm512_fmadd_pd(_wc8, _ws1, _mm512_mul_pd(_ws8, _wc1));
        const __m512d _wc10 = _mm512_fnmadd_pd(_ws8, _ws2, _mm512_mul_pd(_wc8, _wc2));
        const __m512d _ws10 = _mm512_fmadd_pd(_wc8, _ws2, _mm512_mul_pd(_ws8, _wc2));
        const __m512d _wc11 = _mm512_fnmadd_pd(_ws8, _ws3, _mm512_mul_pd(_wc8, _wc3));
        const __m512d _ws11 = _mm512_fmadd_pd(_wc8, _ws3, _mm512_mul_pd(_ws8, _wc3));
        const __m512d _wc12 = _mm512_fnmadd_pd(_ws8, _ws4, _mm512_mul_pd(_wc8, _wc4));
        const __m512d _ws12 = _mm512_fmadd_pd(_wc8, _ws4, _mm512_mul_pd(_ws8, _wc4));
        const __m512d _wc13 = _mm512_fnmadd_pd(_ws8, _ws5, _mm512_mul_pd(_wc8, _wc5));
        const __m512d _ws13 = _mm512_fmadd_pd(_wc8, _ws5, _mm512_mul_pd(_ws8, _wc5));
        const __m512d _wc14 = _mm512_fnmadd_pd(_ws8, _ws6, _mm512_mul_pd(_wc8, _wc6));
        const __m512d _ws14 = _mm512_fmadd_pd(_wc8, _ws6, _mm512_mul_pd(_ws8, _wc6));
        const __m512d _wc15 = _mm512_fnmadd_pd(_ws8, _ws7, _mm512_mul_pd(_wc8, _wc7));
        const __m512d _ws15 = _mm512_fmadd_pd(_wc8, _ws7, _mm512_mul_pd(_ws8, _wc7));
        const __m512d _wc17 = _mm512_fnmadd_pd(_ws16, _ws1, _mm512_mul_pd(_wc16, _wc1));
        const __m512d _ws17 = _mm512_fmadd_pd(_wc16, _ws1, _mm512_mul_pd(_ws16, _wc1));
        const __m512d _wc18 = _mm512_fnmadd_pd(_ws16, _ws2, _mm512_mul_pd(_wc16, _wc2));
        const __m512d _ws18 = _mm512_fmadd_pd(_wc16, _ws2, _mm512_mul_pd(_ws16, _wc2));
        /* gen2/log2: 5 bases = T1[pair] x T2, 13 legs derived */
        { /* ODD PASS 1: legs -> X[0], pairs -> S[0..18] */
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
        const __m512d z10 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(&zin[2*((size_t)10*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)10*Ls + (size_t)k*Gs)])), _mm256_loadu2_m128d(&zin[2*((size_t)10*Ls + ((size_t)k + 3)*Gs)], &zin[2*((size_t)10*Ls + ((size_t)k + 2)*Gs)]), 1);
        const __m512d z11 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(&zin[2*((size_t)11*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)11*Ls + (size_t)k*Gs)])), _mm256_loadu2_m128d(&zin[2*((size_t)11*Ls + ((size_t)k + 3)*Gs)], &zin[2*((size_t)11*Ls + ((size_t)k + 2)*Gs)]), 1);
        const __m512d z12 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(&zin[2*((size_t)12*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)12*Ls + (size_t)k*Gs)])), _mm256_loadu2_m128d(&zin[2*((size_t)12*Ls + ((size_t)k + 3)*Gs)], &zin[2*((size_t)12*Ls + ((size_t)k + 2)*Gs)]), 1);
        const __m512d z13 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(&zin[2*((size_t)13*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)13*Ls + (size_t)k*Gs)])), _mm256_loadu2_m128d(&zin[2*((size_t)13*Ls + ((size_t)k + 3)*Gs)], &zin[2*((size_t)13*Ls + ((size_t)k + 2)*Gs)]), 1);
        const __m512d z14 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(&zin[2*((size_t)14*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)14*Ls + (size_t)k*Gs)])), _mm256_loadu2_m128d(&zin[2*((size_t)14*Ls + ((size_t)k + 3)*Gs)], &zin[2*((size_t)14*Ls + ((size_t)k + 2)*Gs)]), 1);
        const __m512d z15 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(&zin[2*((size_t)15*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)15*Ls + (size_t)k*Gs)])), _mm256_loadu2_m128d(&zin[2*((size_t)15*Ls + ((size_t)k + 3)*Gs)], &zin[2*((size_t)15*Ls + ((size_t)k + 2)*Gs)]), 1);
        const __m512d z16 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(&zin[2*((size_t)16*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)16*Ls + (size_t)k*Gs)])), _mm256_loadu2_m128d(&zin[2*((size_t)16*Ls + ((size_t)k + 3)*Gs)], &zin[2*((size_t)16*Ls + ((size_t)k + 2)*Gs)]), 1);
        const __m512d z17 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(&zin[2*((size_t)17*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)17*Ls + (size_t)k*Gs)])), _mm256_loadu2_m128d(&zin[2*((size_t)17*Ls + ((size_t)k + 3)*Gs)], &zin[2*((size_t)17*Ls + ((size_t)k + 2)*Gs)]), 1);
        const __m512d z18 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(&zin[2*((size_t)18*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)18*Ls + (size_t)k*Gs)])), _mm256_loadu2_m128d(&zin[2*((size_t)18*Ls + ((size_t)k + 3)*Gs)], &zin[2*((size_t)18*Ls + ((size_t)k + 2)*Gs)]), 1);
        const __m512d z19 = _mm512_fmadd_pd(_wc1, z1, _mm512_mul_pd(_ws1, _mm512_permute_pd(z1, 0x55)));
        const __m512d z20 = _mm512_fmadd_pd(_wc2, z2, _mm512_mul_pd(_ws2, _mm512_permute_pd(z2, 0x55)));
        const __m512d z21 = _mm512_fmadd_pd(_wc3, z3, _mm512_mul_pd(_ws3, _mm512_permute_pd(z3, 0x55)));
        const __m512d z22 = _mm512_fmadd_pd(_wc4, z4, _mm512_mul_pd(_ws4, _mm512_permute_pd(z4, 0x55)));
        const __m512d z23 = _mm512_fmadd_pd(_wc5, z5, _mm512_mul_pd(_ws5, _mm512_permute_pd(z5, 0x55)));
        const __m512d z24 = _mm512_fmadd_pd(_wc6, z6, _mm512_mul_pd(_ws6, _mm512_permute_pd(z6, 0x55)));
        const __m512d z25 = _mm512_fmadd_pd(_wc7, z7, _mm512_mul_pd(_ws7, _mm512_permute_pd(z7, 0x55)));
        const __m512d z26 = _mm512_fmadd_pd(_wc8, z8, _mm512_mul_pd(_ws8, _mm512_permute_pd(z8, 0x55)));
        const __m512d z27 = _mm512_fmadd_pd(_wc9, z9, _mm512_mul_pd(_ws9, _mm512_permute_pd(z9, 0x55)));
        const __m512d z28 = _mm512_fmadd_pd(_wc10, z10, _mm512_mul_pd(_ws10, _mm512_permute_pd(z10, 0x55)));
        const __m512d z62 = _mm512_sub_pd(z27, z28);
        const __m512d z63 = _mm512_xor_pd(_mm512_permute_pd(z62, 0x55), _M_IM);
        const __m512d z45 = _mm512_add_pd(z27, z28);
        const __m512d z29 = _mm512_fmadd_pd(_wc11, z11, _mm512_mul_pd(_ws11, _mm512_permute_pd(z11, 0x55)));
        const __m512d z60 = _mm512_sub_pd(z26, z29);
        const __m512d z61 = _mm512_xor_pd(_mm512_permute_pd(z60, 0x55), _M_IM);
        const __m512d z44 = _mm512_add_pd(z26, z29);
        const __m512d z30 = _mm512_fmadd_pd(_wc12, z12, _mm512_mul_pd(_ws12, _mm512_permute_pd(z12, 0x55)));
        const __m512d z58 = _mm512_sub_pd(z25, z30);
        const __m512d z59 = _mm512_xor_pd(_mm512_permute_pd(z58, 0x55), _M_IM);
        const __m512d z43 = _mm512_add_pd(z25, z30);
        const __m512d z31 = _mm512_fmadd_pd(_wc13, z13, _mm512_mul_pd(_ws13, _mm512_permute_pd(z13, 0x55)));
        const __m512d z56 = _mm512_sub_pd(z24, z31);
        const __m512d z57 = _mm512_xor_pd(_mm512_permute_pd(z56, 0x55), _M_IM);
        const __m512d z42 = _mm512_add_pd(z24, z31);
        const __m512d z32 = _mm512_fmadd_pd(_wc14, z14, _mm512_mul_pd(_ws14, _mm512_permute_pd(z14, 0x55)));
        const __m512d z54 = _mm512_sub_pd(z23, z32);
        const __m512d z55 = _mm512_xor_pd(_mm512_permute_pd(z54, 0x55), _M_IM);
        const __m512d z41 = _mm512_add_pd(z23, z32);
        const __m512d z33 = _mm512_fmadd_pd(_wc15, z15, _mm512_mul_pd(_ws15, _mm512_permute_pd(z15, 0x55)));
        const __m512d z52 = _mm512_sub_pd(z22, z33);
        const __m512d z53 = _mm512_xor_pd(_mm512_permute_pd(z52, 0x55), _M_IM);
        const __m512d z40 = _mm512_add_pd(z22, z33);
        const __m512d z34 = _mm512_fmadd_pd(_wc16, z16, _mm512_mul_pd(_ws16, _mm512_permute_pd(z16, 0x55)));
        const __m512d z50 = _mm512_sub_pd(z21, z34);
        const __m512d z51 = _mm512_xor_pd(_mm512_permute_pd(z50, 0x55), _M_IM);
        const __m512d z39 = _mm512_add_pd(z21, z34);
        const __m512d z35 = _mm512_fmadd_pd(_wc17, z17, _mm512_mul_pd(_ws17, _mm512_permute_pd(z17, 0x55)));
        const __m512d z48 = _mm512_sub_pd(z20, z35);
        const __m512d z49 = _mm512_xor_pd(_mm512_permute_pd(z48, 0x55), _M_IM);
        const __m512d z38 = _mm512_add_pd(z20, z35);
        const __m512d z36 = _mm512_fmadd_pd(_wc18, z18, _mm512_mul_pd(_ws18, _mm512_permute_pd(z18, 0x55)));
        const __m512d z46 = _mm512_sub_pd(z19, z36);
        const __m512d z47 = _mm512_xor_pd(_mm512_permute_pd(z46, 0x55), _M_IM);
        const __m512d z37 = _mm512_add_pd(z19, z36);
        const __m512d z64 = _mm512_add_pd(z0, z37);
        const __m512d z65 = _mm512_add_pd(z64, z38);
        const __m512d z66 = _mm512_add_pd(z65, z39);
        const __m512d z67 = _mm512_add_pd(z66, z40);
        const __m512d z68 = _mm512_add_pd(z67, z41);
        const __m512d z69 = _mm512_add_pd(z68, z42);
        const __m512d z70 = _mm512_add_pd(z69, z43);
        const __m512d z71 = _mm512_add_pd(z70, z44);
        const __m512d z72 = _mm512_add_pd(z71, z45);
        { const __m512d _cv = z72; _mm256_storeu2_m128d(&zout[2*((size_t)0*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)0*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)0*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)0*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        _mm512_storeu_pd(&S[0], z0);
        _mm512_storeu_pd(&S[8], z37);
        _mm512_storeu_pd(&S[16], z38);
        _mm512_storeu_pd(&S[24], z39);
        _mm512_storeu_pd(&S[32], z40);
        _mm512_storeu_pd(&S[40], z41);
        _mm512_storeu_pd(&S[48], z42);
        _mm512_storeu_pd(&S[56], z43);
        _mm512_storeu_pd(&S[64], z44);
        _mm512_storeu_pd(&S[72], z45);
        _mm512_storeu_pd(&S[80], z47);
        _mm512_storeu_pd(&S[88], z49);
        _mm512_storeu_pd(&S[96], z51);
        _mm512_storeu_pd(&S[104], z53);
        _mm512_storeu_pd(&S[112], z55);
        _mm512_storeu_pd(&S[120], z57);
        _mm512_storeu_pd(&S[128], z59);
        _mm512_storeu_pd(&S[136], z61);
        _mm512_storeu_pd(&S[144], z63);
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
        for (int i = 0; i < 9; i++) {
            const __m512d sv = _mm512_loadu_pd(&S[8 * (1 + i)]);
            const __m512d rv = _mm512_loadu_pd(&S[8 * (10 + i)]);
            p0 = _mm512_fmadd_pd(_mm512_set1_pd(_ODDC_19[0][i]), sv, p0);
            q0 = _mm512_fmadd_pd(_mm512_set1_pd(_ODDS_19[0][i]), rv, q0);
            p1 = _mm512_fmadd_pd(_mm512_set1_pd(_ODDC_19[1][i]), sv, p1);
            q1 = _mm512_fmadd_pd(_mm512_set1_pd(_ODDS_19[1][i]), rv, q1);
            p2 = _mm512_fmadd_pd(_mm512_set1_pd(_ODDC_19[2][i]), sv, p2);
            q2 = _mm512_fmadd_pd(_mm512_set1_pd(_ODDS_19[2][i]), rv, q2);
            p3 = _mm512_fmadd_pd(_mm512_set1_pd(_ODDC_19[3][i]), sv, p3);
            q3 = _mm512_fmadd_pd(_mm512_set1_pd(_ODDS_19[3][i]), rv, q3);
            p4 = _mm512_fmadd_pd(_mm512_set1_pd(_ODDC_19[4][i]), sv, p4);
            q4 = _mm512_fmadd_pd(_mm512_set1_pd(_ODDS_19[4][i]), rv, q4);
        }
        const __m512d a0 = _mm512_add_pd(p0, q0);
        const __m512d b0 = _mm512_sub_pd(p0, q0);
        const __m512d oa0 = a0;
        { const __m512d _cv = oa0; _mm256_storeu2_m128d(&zout[2*((size_t)1*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)1*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)1*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)1*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        const __m512d ob0 = b0;
        { const __m512d _hv = _mm512_xor_pd(ob0, _M_IM); _mm256_storeu2_m128d(zout_unused - 2*(_d0 + ((size_t)k + 1)*OGs + (size_t)18*OLs), zout_unused - 2*(_d0 + ((size_t)k + 0)*OGs + (size_t)18*OLs), _mm512_castpd512_pd256(_hv)); _mm256_storeu2_m128d(zout_unused - 2*(_d0 + ((size_t)k + 3)*OGs + (size_t)18*OLs), zout_unused - 2*(_d0 + ((size_t)k + 2)*OGs + (size_t)18*OLs), _mm512_extractf64x4_pd(_hv, 1)); };
        const __m512d a1 = _mm512_add_pd(p1, q1);
        const __m512d b1 = _mm512_sub_pd(p1, q1);
        const __m512d oa1 = a1;
        { const __m512d _cv = oa1; _mm256_storeu2_m128d(&zout[2*((size_t)2*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)2*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)2*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)2*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        const __m512d ob1 = b1;
        { const __m512d _hv = _mm512_xor_pd(ob1, _M_IM); _mm256_storeu2_m128d(zout_unused - 2*(_d0 + ((size_t)k + 1)*OGs + (size_t)17*OLs), zout_unused - 2*(_d0 + ((size_t)k + 0)*OGs + (size_t)17*OLs), _mm512_castpd512_pd256(_hv)); _mm256_storeu2_m128d(zout_unused - 2*(_d0 + ((size_t)k + 3)*OGs + (size_t)17*OLs), zout_unused - 2*(_d0 + ((size_t)k + 2)*OGs + (size_t)17*OLs), _mm512_extractf64x4_pd(_hv, 1)); };
        const __m512d a2 = _mm512_add_pd(p2, q2);
        const __m512d b2 = _mm512_sub_pd(p2, q2);
        const __m512d oa2 = a2;
        { const __m512d _cv = oa2; _mm256_storeu2_m128d(&zout[2*((size_t)3*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)3*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)3*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)3*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        const __m512d ob2 = b2;
        { const __m512d _hv = _mm512_xor_pd(ob2, _M_IM); _mm256_storeu2_m128d(zout_unused - 2*(_d0 + ((size_t)k + 1)*OGs + (size_t)16*OLs), zout_unused - 2*(_d0 + ((size_t)k + 0)*OGs + (size_t)16*OLs), _mm512_castpd512_pd256(_hv)); _mm256_storeu2_m128d(zout_unused - 2*(_d0 + ((size_t)k + 3)*OGs + (size_t)16*OLs), zout_unused - 2*(_d0 + ((size_t)k + 2)*OGs + (size_t)16*OLs), _mm512_extractf64x4_pd(_hv, 1)); };
        const __m512d a3 = _mm512_add_pd(p3, q3);
        const __m512d b3 = _mm512_sub_pd(p3, q3);
        const __m512d oa3 = a3;
        { const __m512d _cv = oa3; _mm256_storeu2_m128d(&zout[2*((size_t)4*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)4*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)4*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)4*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        const __m512d ob3 = b3;
        { const __m512d _hv = _mm512_xor_pd(ob3, _M_IM); _mm256_storeu2_m128d(zout_unused - 2*(_d0 + ((size_t)k + 1)*OGs + (size_t)15*OLs), zout_unused - 2*(_d0 + ((size_t)k + 0)*OGs + (size_t)15*OLs), _mm512_castpd512_pd256(_hv)); _mm256_storeu2_m128d(zout_unused - 2*(_d0 + ((size_t)k + 3)*OGs + (size_t)15*OLs), zout_unused - 2*(_d0 + ((size_t)k + 2)*OGs + (size_t)15*OLs), _mm512_extractf64x4_pd(_hv, 1)); };
        const __m512d a4 = _mm512_add_pd(p4, q4);
        const __m512d b4 = _mm512_sub_pd(p4, q4);
        const __m512d oa4 = a4;
        { const __m512d _cv = oa4; _mm256_storeu2_m128d(&zout[2*((size_t)5*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)5*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)5*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)5*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        const __m512d ob4 = b4;
        { const __m512d _hv = _mm512_xor_pd(ob4, _M_IM); _mm256_storeu2_m128d(zout_unused - 2*(_d0 + ((size_t)k + 1)*OGs + (size_t)14*OLs), zout_unused - 2*(_d0 + ((size_t)k + 0)*OGs + (size_t)14*OLs), _mm512_castpd512_pd256(_hv)); _mm256_storeu2_m128d(zout_unused - 2*(_d0 + ((size_t)k + 3)*OGs + (size_t)14*OLs), zout_unused - 2*(_d0 + ((size_t)k + 2)*OGs + (size_t)14*OLs), _mm512_extractf64x4_pd(_hv, 1)); };
        }
        { /* ODD PASS 2: output pairs m = 6..9, term loop over S[] */
        const __m512d x0 = _mm512_loadu_pd(&S[0]);
        __m512d p0 = x0;
        __m512d q0 = _mm512_set1_pd(0.0);
        __m512d p1 = x0;
        __m512d q1 = _mm512_set1_pd(0.0);
        __m512d p2 = x0;
        __m512d q2 = _mm512_set1_pd(0.0);
        __m512d p3 = x0;
        __m512d q3 = _mm512_set1_pd(0.0);
        for (int i = 0; i < 9; i++) {
            const __m512d sv = _mm512_loadu_pd(&S[8 * (1 + i)]);
            const __m512d rv = _mm512_loadu_pd(&S[8 * (10 + i)]);
            p0 = _mm512_fmadd_pd(_mm512_set1_pd(_ODDC_19[5][i]), sv, p0);
            q0 = _mm512_fmadd_pd(_mm512_set1_pd(_ODDS_19[5][i]), rv, q0);
            p1 = _mm512_fmadd_pd(_mm512_set1_pd(_ODDC_19[6][i]), sv, p1);
            q1 = _mm512_fmadd_pd(_mm512_set1_pd(_ODDS_19[6][i]), rv, q1);
            p2 = _mm512_fmadd_pd(_mm512_set1_pd(_ODDC_19[7][i]), sv, p2);
            q2 = _mm512_fmadd_pd(_mm512_set1_pd(_ODDS_19[7][i]), rv, q2);
            p3 = _mm512_fmadd_pd(_mm512_set1_pd(_ODDC_19[8][i]), sv, p3);
            q3 = _mm512_fmadd_pd(_mm512_set1_pd(_ODDS_19[8][i]), rv, q3);
        }
        const __m512d a0 = _mm512_add_pd(p0, q0);
        const __m512d b0 = _mm512_sub_pd(p0, q0);
        const __m512d oa0 = a0;
        { const __m512d _cv = oa0; _mm256_storeu2_m128d(&zout[2*((size_t)6*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)6*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)6*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)6*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        const __m512d ob0 = b0;
        { const __m512d _hv = _mm512_xor_pd(ob0, _M_IM); _mm256_storeu2_m128d(zout_unused - 2*(_d0 + ((size_t)k + 1)*OGs + (size_t)13*OLs), zout_unused - 2*(_d0 + ((size_t)k + 0)*OGs + (size_t)13*OLs), _mm512_castpd512_pd256(_hv)); _mm256_storeu2_m128d(zout_unused - 2*(_d0 + ((size_t)k + 3)*OGs + (size_t)13*OLs), zout_unused - 2*(_d0 + ((size_t)k + 2)*OGs + (size_t)13*OLs), _mm512_extractf64x4_pd(_hv, 1)); };
        const __m512d a1 = _mm512_add_pd(p1, q1);
        const __m512d b1 = _mm512_sub_pd(p1, q1);
        const __m512d oa1 = a1;
        { const __m512d _cv = oa1; _mm256_storeu2_m128d(&zout[2*((size_t)7*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)7*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)7*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)7*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        const __m512d ob1 = b1;
        { const __m512d _hv = _mm512_xor_pd(ob1, _M_IM); _mm256_storeu2_m128d(zout_unused - 2*(_d0 + ((size_t)k + 1)*OGs + (size_t)12*OLs), zout_unused - 2*(_d0 + ((size_t)k + 0)*OGs + (size_t)12*OLs), _mm512_castpd512_pd256(_hv)); _mm256_storeu2_m128d(zout_unused - 2*(_d0 + ((size_t)k + 3)*OGs + (size_t)12*OLs), zout_unused - 2*(_d0 + ((size_t)k + 2)*OGs + (size_t)12*OLs), _mm512_extractf64x4_pd(_hv, 1)); };
        const __m512d a2 = _mm512_add_pd(p2, q2);
        const __m512d b2 = _mm512_sub_pd(p2, q2);
        const __m512d oa2 = a2;
        { const __m512d _cv = oa2; _mm256_storeu2_m128d(&zout[2*((size_t)8*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)8*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)8*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)8*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        const __m512d ob2 = b2;
        { const __m512d _hv = _mm512_xor_pd(ob2, _M_IM); _mm256_storeu2_m128d(zout_unused - 2*(_d0 + ((size_t)k + 1)*OGs + (size_t)11*OLs), zout_unused - 2*(_d0 + ((size_t)k + 0)*OGs + (size_t)11*OLs), _mm512_castpd512_pd256(_hv)); _mm256_storeu2_m128d(zout_unused - 2*(_d0 + ((size_t)k + 3)*OGs + (size_t)11*OLs), zout_unused - 2*(_d0 + ((size_t)k + 2)*OGs + (size_t)11*OLs), _mm512_extractf64x4_pd(_hv, 1)); };
        const __m512d a3 = _mm512_add_pd(p3, q3);
        const __m512d b3 = _mm512_sub_pd(p3, q3);
        const __m512d oa3 = a3;
        { const __m512d _hv = oa3; { const size_t _dk0 = _d0 + ((size_t)k + 0)*OGs; if (2*_dk0 < OLs) _mm_storeu_pd(&zout[2*((size_t)9*OLs + ((size_t)k + 0)*OGs)], _mm512_castpd512_pd128(_hv)); else _mm_storeu_pd(zout_unused - 2*(_dk0 + (size_t)9*OLs), _mm_xor_pd(_mm512_castpd512_pd128(_hv), _M_IM_n)); } { const size_t _dk1 = _d0 + ((size_t)k + 1)*OGs; if (2*_dk1 < OLs) _mm_storeu_pd(&zout[2*((size_t)9*OLs + ((size_t)k + 1)*OGs)], _mm512_extractf64x2_pd(_hv, 1)); else _mm_storeu_pd(zout_unused - 2*(_dk1 + (size_t)9*OLs), _mm_xor_pd(_mm512_extractf64x2_pd(_hv, 1), _M_IM_n)); } { const size_t _dk2 = _d0 + ((size_t)k + 2)*OGs; if (2*_dk2 < OLs) _mm_storeu_pd(&zout[2*((size_t)9*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x2_pd(_hv, 2)); else _mm_storeu_pd(zout_unused - 2*(_dk2 + (size_t)9*OLs), _mm_xor_pd(_mm512_extractf64x2_pd(_hv, 2), _M_IM_n)); } { const size_t _dk3 = _d0 + ((size_t)k + 3)*OGs; if (2*_dk3 < OLs) _mm_storeu_pd(&zout[2*((size_t)9*OLs + ((size_t)k + 3)*OGs)], _mm512_extractf64x2_pd(_hv, 3)); else _mm_storeu_pd(zout_unused - 2*(_dk3 + (size_t)9*OLs), _mm_xor_pd(_mm512_extractf64x2_pd(_hv, 3), _M_IM_n)); } };
        const __m512d ob3 = b3;
        { const __m512d _hv = _mm512_xor_pd(ob3, _M_IM); _mm256_storeu2_m128d(zout_unused - 2*(_d0 + ((size_t)k + 1)*OGs + (size_t)10*OLs), zout_unused - 2*(_d0 + ((size_t)k + 0)*OGs + (size_t)10*OLs), _mm512_castpd512_pd256(_hv)); _mm256_storeu2_m128d(zout_unused - 2*(_d0 + ((size_t)k + 3)*OGs + (size_t)10*OLs), zout_unused - 2*(_d0 + ((size_t)k + 2)*OGs + (size_t)10*OLs), _mm512_extractf64x4_pd(_hv, 1)); };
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
    const __m256d _wgc4_y = _mm256_loadu_pd(&tw_im[64]);
    const __m256d _wgs4_y = _mm256_loadu_pd(&tw_im[72]);
    const __m128d _wgc0_n = _mm_loadu_pd(&tw_im[0]);
    const __m128d _wgs0_n = _mm_loadu_pd(&tw_im[8]);
    const __m128d _wgc1_n = _mm_loadu_pd(&tw_im[16]);
    const __m128d _wgs1_n = _mm_loadu_pd(&tw_im[24]);
    const __m128d _wgc2_n = _mm_loadu_pd(&tw_im[32]);
    const __m128d _wgs2_n = _mm_loadu_pd(&tw_im[40]);
    const __m128d _wgc3_n = _mm_loadu_pd(&tw_im[48]);
    const __m128d _wgs3_n = _mm_loadu_pd(&tw_im[56]);
    const __m128d _wgc4_n = _mm_loadu_pd(&tw_im[64]);
    const __m128d _wgs4_n = _mm_loadu_pd(&tw_im[72]);
    if (k + 2 <= count) {  /* ladder: ymm pass, 2 complex */
        const double *twp = tw_re + (k / 4) * (size_t)80 + 2 * (k % 4);
        const __m256d _t1c0_y = _mm256_loadu_pd(&twp[0]);
        const __m256d _t1s0_y = _mm256_loadu_pd(&twp[8]);
        const __m256d _wc1_y = _mm256_fnmadd_pd(_t1s0_y, _wgs0_y, _mm256_mul_pd(_t1c0_y, _wgc0_y));
        const __m256d _ws1_y = _mm256_fmadd_pd(_t1c0_y, _wgs0_y, _mm256_mul_pd(_t1s0_y, _wgc0_y));
        const __m256d _t1c1_y = _mm256_loadu_pd(&twp[16]);
        const __m256d _t1s1_y = _mm256_loadu_pd(&twp[24]);
        const __m256d _wc2_y = _mm256_fnmadd_pd(_t1s1_y, _wgs1_y, _mm256_mul_pd(_t1c1_y, _wgc1_y));
        const __m256d _ws2_y = _mm256_fmadd_pd(_t1c1_y, _wgs1_y, _mm256_mul_pd(_t1s1_y, _wgc1_y));
        const __m256d _t1c2_y = _mm256_loadu_pd(&twp[32]);
        const __m256d _t1s2_y = _mm256_loadu_pd(&twp[40]);
        const __m256d _wc4_y = _mm256_fnmadd_pd(_t1s2_y, _wgs2_y, _mm256_mul_pd(_t1c2_y, _wgc2_y));
        const __m256d _ws4_y = _mm256_fmadd_pd(_t1c2_y, _wgs2_y, _mm256_mul_pd(_t1s2_y, _wgc2_y));
        const __m256d _t1c3_y = _mm256_loadu_pd(&twp[48]);
        const __m256d _t1s3_y = _mm256_loadu_pd(&twp[56]);
        const __m256d _wc8_y = _mm256_fnmadd_pd(_t1s3_y, _wgs3_y, _mm256_mul_pd(_t1c3_y, _wgc3_y));
        const __m256d _ws8_y = _mm256_fmadd_pd(_t1c3_y, _wgs3_y, _mm256_mul_pd(_t1s3_y, _wgc3_y));
        const __m256d _t1c4_y = _mm256_loadu_pd(&twp[64]);
        const __m256d _t1s4_y = _mm256_loadu_pd(&twp[72]);
        const __m256d _wc16_y = _mm256_fnmadd_pd(_t1s4_y, _wgs4_y, _mm256_mul_pd(_t1c4_y, _wgc4_y));
        const __m256d _ws16_y = _mm256_fmadd_pd(_t1c4_y, _wgs4_y, _mm256_mul_pd(_t1s4_y, _wgc4_y));
        const __m256d _wc3_y = _mm256_fnmadd_pd(_ws2_y, _ws1_y, _mm256_mul_pd(_wc2_y, _wc1_y));
        const __m256d _ws3_y = _mm256_fmadd_pd(_wc2_y, _ws1_y, _mm256_mul_pd(_ws2_y, _wc1_y));
        const __m256d _wc5_y = _mm256_fnmadd_pd(_ws4_y, _ws1_y, _mm256_mul_pd(_wc4_y, _wc1_y));
        const __m256d _ws5_y = _mm256_fmadd_pd(_wc4_y, _ws1_y, _mm256_mul_pd(_ws4_y, _wc1_y));
        const __m256d _wc6_y = _mm256_fnmadd_pd(_ws4_y, _ws2_y, _mm256_mul_pd(_wc4_y, _wc2_y));
        const __m256d _ws6_y = _mm256_fmadd_pd(_wc4_y, _ws2_y, _mm256_mul_pd(_ws4_y, _wc2_y));
        const __m256d _wc7_y = _mm256_fnmadd_pd(_ws4_y, _ws3_y, _mm256_mul_pd(_wc4_y, _wc3_y));
        const __m256d _ws7_y = _mm256_fmadd_pd(_wc4_y, _ws3_y, _mm256_mul_pd(_ws4_y, _wc3_y));
        const __m256d _wc9_y = _mm256_fnmadd_pd(_ws8_y, _ws1_y, _mm256_mul_pd(_wc8_y, _wc1_y));
        const __m256d _ws9_y = _mm256_fmadd_pd(_wc8_y, _ws1_y, _mm256_mul_pd(_ws8_y, _wc1_y));
        const __m256d _wc10_y = _mm256_fnmadd_pd(_ws8_y, _ws2_y, _mm256_mul_pd(_wc8_y, _wc2_y));
        const __m256d _ws10_y = _mm256_fmadd_pd(_wc8_y, _ws2_y, _mm256_mul_pd(_ws8_y, _wc2_y));
        const __m256d _wc11_y = _mm256_fnmadd_pd(_ws8_y, _ws3_y, _mm256_mul_pd(_wc8_y, _wc3_y));
        const __m256d _ws11_y = _mm256_fmadd_pd(_wc8_y, _ws3_y, _mm256_mul_pd(_ws8_y, _wc3_y));
        const __m256d _wc12_y = _mm256_fnmadd_pd(_ws8_y, _ws4_y, _mm256_mul_pd(_wc8_y, _wc4_y));
        const __m256d _ws12_y = _mm256_fmadd_pd(_wc8_y, _ws4_y, _mm256_mul_pd(_ws8_y, _wc4_y));
        const __m256d _wc13_y = _mm256_fnmadd_pd(_ws8_y, _ws5_y, _mm256_mul_pd(_wc8_y, _wc5_y));
        const __m256d _ws13_y = _mm256_fmadd_pd(_wc8_y, _ws5_y, _mm256_mul_pd(_ws8_y, _wc5_y));
        const __m256d _wc14_y = _mm256_fnmadd_pd(_ws8_y, _ws6_y, _mm256_mul_pd(_wc8_y, _wc6_y));
        const __m256d _ws14_y = _mm256_fmadd_pd(_wc8_y, _ws6_y, _mm256_mul_pd(_ws8_y, _wc6_y));
        const __m256d _wc15_y = _mm256_fnmadd_pd(_ws8_y, _ws7_y, _mm256_mul_pd(_wc8_y, _wc7_y));
        const __m256d _ws15_y = _mm256_fmadd_pd(_wc8_y, _ws7_y, _mm256_mul_pd(_ws8_y, _wc7_y));
        const __m256d _wc17_y = _mm256_fnmadd_pd(_ws16_y, _ws1_y, _mm256_mul_pd(_wc16_y, _wc1_y));
        const __m256d _ws17_y = _mm256_fmadd_pd(_wc16_y, _ws1_y, _mm256_mul_pd(_ws16_y, _wc1_y));
        const __m256d _wc18_y = _mm256_fnmadd_pd(_ws16_y, _ws2_y, _mm256_mul_pd(_wc16_y, _wc2_y));
        const __m256d _ws18_y = _mm256_fmadd_pd(_wc16_y, _ws2_y, _mm256_mul_pd(_ws16_y, _wc2_y));
        /* gen2/log2: 5 bases = T1[pair] x T2, 13 legs derived */
        const __m256d z0 = _mm256_loadu2_m128d(&zin[2*((size_t)0*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)0*Ls + (size_t)k*Gs)]);
        const __m256d z1 = _mm256_loadu2_m128d(&zin[2*((size_t)1*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)1*Ls + (size_t)k*Gs)]);
        const __m256d z3 = _mm256_loadu2_m128d(&zin[2*((size_t)2*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)2*Ls + (size_t)k*Gs)]);
        const __m256d z5 = _mm256_loadu2_m128d(&zin[2*((size_t)3*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)3*Ls + (size_t)k*Gs)]);
        const __m256d z7 = _mm256_loadu2_m128d(&zin[2*((size_t)4*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)4*Ls + (size_t)k*Gs)]);
        const __m256d z9 = _mm256_loadu2_m128d(&zin[2*((size_t)5*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)5*Ls + (size_t)k*Gs)]);
        const __m256d z11 = _mm256_loadu2_m128d(&zin[2*((size_t)6*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)6*Ls + (size_t)k*Gs)]);
        const __m256d z13 = _mm256_loadu2_m128d(&zin[2*((size_t)7*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)7*Ls + (size_t)k*Gs)]);
        const __m256d z15 = _mm256_loadu2_m128d(&zin[2*((size_t)8*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)8*Ls + (size_t)k*Gs)]);
        const __m256d z17 = _mm256_loadu2_m128d(&zin[2*((size_t)9*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)9*Ls + (size_t)k*Gs)]);
        const __m256d z19 = _mm256_loadu2_m128d(&zin[2*((size_t)10*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)10*Ls + (size_t)k*Gs)]);
        const __m256d z21 = _mm256_loadu2_m128d(&zin[2*((size_t)11*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)11*Ls + (size_t)k*Gs)]);
        const __m256d z23 = _mm256_loadu2_m128d(&zin[2*((size_t)12*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)12*Ls + (size_t)k*Gs)]);
        const __m256d z25 = _mm256_loadu2_m128d(&zin[2*((size_t)13*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)13*Ls + (size_t)k*Gs)]);
        const __m256d z27 = _mm256_loadu2_m128d(&zin[2*((size_t)14*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)14*Ls + (size_t)k*Gs)]);
        const __m256d z29 = _mm256_loadu2_m128d(&zin[2*((size_t)15*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)15*Ls + (size_t)k*Gs)]);
        const __m256d z31 = _mm256_loadu2_m128d(&zin[2*((size_t)16*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)16*Ls + (size_t)k*Gs)]);
        const __m256d z33 = _mm256_loadu2_m128d(&zin[2*((size_t)17*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)17*Ls + (size_t)k*Gs)]);
        const __m256d z35 = _mm256_loadu2_m128d(&zin[2*((size_t)18*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)18*Ls + (size_t)k*Gs)]);
        const __m256d z2 = _mm256_fmadd_pd(_wc1_y, z1, _mm256_mul_pd(_ws1_y, _mm256_permute_pd(z1, 0x5)));
        const __m256d z4 = _mm256_fmadd_pd(_wc2_y, z3, _mm256_mul_pd(_ws2_y, _mm256_permute_pd(z3, 0x5)));
        const __m256d z6 = _mm256_fmadd_pd(_wc3_y, z5, _mm256_mul_pd(_ws3_y, _mm256_permute_pd(z5, 0x5)));
        const __m256d z8 = _mm256_fmadd_pd(_wc4_y, z7, _mm256_mul_pd(_ws4_y, _mm256_permute_pd(z7, 0x5)));
        const __m256d z10 = _mm256_fmadd_pd(_wc5_y, z9, _mm256_mul_pd(_ws5_y, _mm256_permute_pd(z9, 0x5)));
        const __m256d z12 = _mm256_fmadd_pd(_wc6_y, z11, _mm256_mul_pd(_ws6_y, _mm256_permute_pd(z11, 0x5)));
        const __m256d z14 = _mm256_fmadd_pd(_wc7_y, z13, _mm256_mul_pd(_ws7_y, _mm256_permute_pd(z13, 0x5)));
        const __m256d z16 = _mm256_fmadd_pd(_wc8_y, z15, _mm256_mul_pd(_ws8_y, _mm256_permute_pd(z15, 0x5)));
        const __m256d z18 = _mm256_fmadd_pd(_wc9_y, z17, _mm256_mul_pd(_ws9_y, _mm256_permute_pd(z17, 0x5)));
        const __m256d z20 = _mm256_fmadd_pd(_wc10_y, z19, _mm256_mul_pd(_ws10_y, _mm256_permute_pd(z19, 0x5)));
        const __m256d z62 = _mm256_sub_pd(z18, z20);
        const __m256d z45 = _mm256_add_pd(z18, z20);
        const __m256d z22 = _mm256_fmadd_pd(_wc11_y, z21, _mm256_mul_pd(_ws11_y, _mm256_permute_pd(z21, 0x5)));
        const __m256d z60 = _mm256_sub_pd(z16, z22);
        const __m256d z44 = _mm256_add_pd(z16, z22);
        const __m256d z24 = _mm256_fmadd_pd(_wc12_y, z23, _mm256_mul_pd(_ws12_y, _mm256_permute_pd(z23, 0x5)));
        const __m256d z58 = _mm256_sub_pd(z14, z24);
        const __m256d z43 = _mm256_add_pd(z14, z24);
        const __m256d z26 = _mm256_fmadd_pd(_wc13_y, z25, _mm256_mul_pd(_ws13_y, _mm256_permute_pd(z25, 0x5)));
        const __m256d z56 = _mm256_sub_pd(z12, z26);
        const __m256d z42 = _mm256_add_pd(z12, z26);
        const __m256d z28 = _mm256_fmadd_pd(_wc14_y, z27, _mm256_mul_pd(_ws14_y, _mm256_permute_pd(z27, 0x5)));
        const __m256d z54 = _mm256_sub_pd(z10, z28);
        const __m256d z41 = _mm256_add_pd(z10, z28);
        const __m256d z30 = _mm256_fmadd_pd(_wc15_y, z29, _mm256_mul_pd(_ws15_y, _mm256_permute_pd(z29, 0x5)));
        const __m256d z52 = _mm256_sub_pd(z8, z30);
        const __m256d z40 = _mm256_add_pd(z8, z30);
        const __m256d z32 = _mm256_fmadd_pd(_wc16_y, z31, _mm256_mul_pd(_ws16_y, _mm256_permute_pd(z31, 0x5)));
        const __m256d z50 = _mm256_sub_pd(z6, z32);
        const __m256d z39 = _mm256_add_pd(z6, z32);
        const __m256d z34 = _mm256_fmadd_pd(_wc17_y, z33, _mm256_mul_pd(_ws17_y, _mm256_permute_pd(z33, 0x5)));
        const __m256d z48 = _mm256_sub_pd(z4, z34);
        const __m256d z38 = _mm256_add_pd(z4, z34);
        const __m256d z36 = _mm256_fmadd_pd(_wc18_y, z35, _mm256_mul_pd(_ws18_y, _mm256_permute_pd(z35, 0x5)));
        const __m256d z46 = _mm256_sub_pd(z2, z36);
        const __m256d z37 = _mm256_add_pd(z2, z36);
        const __m256d z47 = _mm256_xor_pd(_mm256_permute_pd(z46, 0x5), _M_IM_y);
        const __m256d z73 = _mm256_fmadd_pd(_mm256_set1_pd(0.94581724170063464), z37, z0);
        const __m256d z74 = _mm256_mul_pd(_ZW0_c, z47);
        const __m256d z93 = _mm256_fmadd_pd(_mm256_set1_pd(0.78914050939639357), z37, z0);
        const __m256d z94 = _mm256_mul_pd(_ZW1_c, z47);
        const __m256d z113 = _mm256_fmadd_pd(_mm256_set1_pd(0.54694815812242692), z37, z0);
        const __m256d z114 = _mm256_mul_pd(_ZW2_c, z47);
        const __m256d z133 = _mm256_fmadd_pd(_mm256_set1_pd(0.24548548714079924), z37, z0);
        const __m256d z134 = _mm256_mul_pd(_ZW3_c, z47);
        const __m256d z153 = _mm256_fnmadd_pd(_mm256_set1_pd(0.082579345472332269), z37, z0);
        const __m256d z154 = _mm256_mul_pd(_ZW4_c, z47);
        const __m256d z173 = _mm256_fnmadd_pd(_mm256_set1_pd(0.40169542465296942), z37, z0);
        const __m256d z174 = _mm256_mul_pd(_ZW5_c, z47);
        const __m256d z193 = _mm256_fnmadd_pd(_mm256_set1_pd(0.67728157162574087), z37, z0);
        const __m256d z194 = _mm256_mul_pd(_ZW6_c, z47);
        const __m256d z213 = _mm256_fnmadd_pd(_mm256_set1_pd(0.87947375120648896), z37, z0);
        const __m256d z214 = _mm256_mul_pd(_ZW7_c, z47);
        const __m256d z233 = _mm256_fnmadd_pd(_mm256_set1_pd(0.98636130340272232), z37, z0);
        const __m256d z234 = _mm256_mul_pd(_ZW8_c, z47);
        const __m256d z64 = _mm256_add_pd(z0, z37);
        const __m256d z75 = _mm256_fmadd_pd(_mm256_set1_pd(0.78914050939639357), z38, z73);
        const __m256d z76 = _mm256_fnmadd_pd(_ZW9_s, _mm256_permute_pd(z48, 0x5), z74);
        const __m256d z95 = _mm256_fmadd_pd(_mm256_set1_pd(0.24548548714079924), z38, z93);
        const __m256d z96 = _mm256_fnmadd_pd(_ZW10_s, _mm256_permute_pd(z48, 0x5), z94);
        const __m256d z115 = _mm256_fnmadd_pd(_mm256_set1_pd(0.40169542465296942), z38, z113);
        const __m256d z116 = _mm256_fnmadd_pd(_ZW11_s, _mm256_permute_pd(z48, 0x5), z114);
        const __m256d z135 = _mm256_fnmadd_pd(_mm256_set1_pd(0.87947375120648896), z38, z133);
        const __m256d z136 = _mm256_fnmadd_pd(_ZW12_s, _mm256_permute_pd(z48, 0x5), z134);
        const __m256d z155 = _mm256_fnmadd_pd(_mm256_set1_pd(0.98636130340272243), z38, z153);
        const __m256d z156 = _mm256_fmadd_pd(_ZW13_s, _mm256_permute_pd(z48, 0x5), z154);
        const __m256d z175 = _mm256_fnmadd_pd(_mm256_set1_pd(0.6772815716257411), z38, z173);
        const __m256d z176 = _mm256_fmadd_pd(_ZW14_s, _mm256_permute_pd(z48, 0x5), z174);
        const __m256d z195 = _mm256_fnmadd_pd(_mm256_set1_pd(0.082579345472332741), z38, z193);
        const __m256d z196 = _mm256_fmadd_pd(_ZW15_s, _mm256_permute_pd(z48, 0x5), z194);
        const __m256d z215 = _mm256_fmadd_pd(_mm256_set1_pd(0.54694815812242659), z38, z213);
        const __m256d z216 = _mm256_fmadd_pd(_ZW16_s, _mm256_permute_pd(z48, 0x5), z214);
        const __m256d z235 = _mm256_fmadd_pd(_mm256_set1_pd(0.94581724170063464), z38, z233);
        const __m256d z236 = _mm256_fmadd_pd(_ZW17_s, _mm256_permute_pd(z48, 0x5), z234);
        const __m256d z65 = _mm256_add_pd(z64, z38);
        const __m256d z77 = _mm256_fmadd_pd(_mm256_set1_pd(0.54694815812242692), z39, z75);
        const __m256d z78 = _mm256_fnmadd_pd(_ZW18_s, _mm256_permute_pd(z50, 0x5), z76);
        const __m256d z97 = _mm256_fnmadd_pd(_mm256_set1_pd(0.40169542465296942), z39, z95);
        const __m256d z98 = _mm256_fnmadd_pd(_ZW11_s, _mm256_permute_pd(z50, 0x5), z96);
        const __m256d z117 = _mm256_fnmadd_pd(_mm256_set1_pd(0.98636130340272232), z39, z115);
        const __m256d z118 = _mm256_fnmadd_pd(_ZW19_s, _mm256_permute_pd(z50, 0x5), z116);
        const __m256d z137 = _mm256_fnmadd_pd(_mm256_set1_pd(0.6772815716257411), z39, z135);
        const __m256d z138 = _mm256_fmadd_pd(_ZW14_s, _mm256_permute_pd(z50, 0x5), z136);
        const __m256d z157 = _mm256_fmadd_pd(_mm256_set1_pd(0.24548548714079879), z39, z155);
        const __m256d z158 = _mm256_fmadd_pd(_ZW20_s, _mm256_permute_pd(z50, 0x5), z156);
        const __m256d z177 = _mm256_fmadd_pd(_mm256_set1_pd(0.94581724170063464), z39, z175);
        const __m256d z178 = _mm256_fmadd_pd(_ZW17_s, _mm256_permute_pd(z50, 0x5), z176);
        const __m256d z197 = _mm256_fmadd_pd(_mm256_set1_pd(0.78914050939639357), z39, z195);
        const __m256d z198 = _mm256_fnmadd_pd(_ZW9_s, _mm256_permute_pd(z50, 0x5), z196);
        const __m256d z217 = _mm256_fnmadd_pd(_mm256_set1_pd(0.082579345472332269), z39, z215);
        const __m256d z218 = _mm256_fnmadd_pd(_ZW15_s, _mm256_permute_pd(z50, 0x5), z216);
        const __m256d z237 = _mm256_fnmadd_pd(_mm256_set1_pd(0.87947375120648896), z39, z235);
        const __m256d z238 = _mm256_fnmadd_pd(_ZW12_s, _mm256_permute_pd(z50, 0x5), z236);
        const __m256d z66 = _mm256_add_pd(z65, z39);
        const __m256d z79 = _mm256_fmadd_pd(_mm256_set1_pd(0.24548548714079924), z40, z77);
        const __m256d z80 = _mm256_fnmadd_pd(_ZW10_s, _mm256_permute_pd(z52, 0x5), z78);
        const __m256d z99 = _mm256_fnmadd_pd(_mm256_set1_pd(0.87947375120648896), z40, z97);
        const __m256d z100 = _mm256_fnmadd_pd(_ZW12_s, _mm256_permute_pd(z52, 0x5), z98);
        const __m256d z119 = _mm256_fnmadd_pd(_mm256_set1_pd(0.6772815716257411), z40, z117);
        const __m256d z120 = _mm256_fmadd_pd(_ZW14_s, _mm256_permute_pd(z52, 0x5), z118);
        const __m256d z139 = _mm256_fmadd_pd(_mm256_set1_pd(0.54694815812242659), z40, z137);
        const __m256d z140 = _mm256_fmadd_pd(_ZW16_s, _mm256_permute_pd(z52, 0x5), z138);
        const __m256d z159 = _mm256_fmadd_pd(_mm256_set1_pd(0.94581724170063464), z40, z157);
        const __m256d z160 = _mm256_fnmadd_pd(_ZW21_s, _mm256_permute_pd(z52, 0x5), z158);
        const __m256d z179 = _mm256_fnmadd_pd(_mm256_set1_pd(0.082579345472332269), z40, z177);
        const __m256d z180 = _mm256_fnmadd_pd(_ZW15_s, _mm256_permute_pd(z52, 0x5), z178);
        const __m256d z199 = _mm256_fnmadd_pd(_mm256_set1_pd(0.98636130340272232), z40, z197);
        const __m256d z200 = _mm256_fnmadd_pd(_ZW19_s, _mm256_permute_pd(z52, 0x5), z198);
        const __m256d z219 = _mm256_fnmadd_pd(_mm256_set1_pd(0.40169542465296904), z40, z217);
        const __m256d z220 = _mm256_fmadd_pd(_ZW22_s, _mm256_permute_pd(z52, 0x5), z218);
        const __m256d z239 = _mm256_fmadd_pd(_mm256_set1_pd(0.78914050939639391), z40, z237);
        const __m256d z240 = _mm256_fmadd_pd(_ZW23_s, _mm256_permute_pd(z52, 0x5), z238);
        const __m256d z67 = _mm256_add_pd(z66, z40);
        const __m256d z81 = _mm256_fnmadd_pd(_mm256_set1_pd(0.082579345472332269), z41, z79);
        const __m256d z82 = _mm256_fnmadd_pd(_ZW15_s, _mm256_permute_pd(z54, 0x5), z80);
        const __m256d z101 = _mm256_fnmadd_pd(_mm256_set1_pd(0.98636130340272243), z41, z99);
        const __m256d z102 = _mm256_fmadd_pd(_ZW13_s, _mm256_permute_pd(z54, 0x5), z100);
        const __m256d z121 = _mm256_fmadd_pd(_mm256_set1_pd(0.24548548714079879), z41, z119);
        const __m256d z122 = _mm256_fmadd_pd(_ZW20_s, _mm256_permute_pd(z54, 0x5), z120);
        const __m256d z141 = _mm256_fmadd_pd(_mm256_set1_pd(0.94581724170063464), z41, z139);
        const __m256d z142 = _mm256_fnmadd_pd(_ZW21_s, _mm256_permute_pd(z54, 0x5), z140);
        const __m256d z161 = _mm256_fnmadd_pd(_mm256_set1_pd(0.40169542465296942), z41, z159);
        const __m256d z162 = _mm256_fnmadd_pd(_ZW11_s, _mm256_permute_pd(z54, 0x5), z160);
        const __m256d z181 = _mm256_fnmadd_pd(_mm256_set1_pd(0.8794737512064893), z41, z179);
        const __m256d z182 = _mm256_fmadd_pd(_ZW24_s, _mm256_permute_pd(z54, 0x5), z180);
        const __m256d z201 = _mm256_fmadd_pd(_mm256_set1_pd(0.54694815812242659), z41, z199);
        const __m256d z202 = _mm256_fmadd_pd(_ZW16_s, _mm256_permute_pd(z54, 0x5), z200);
        const __m256d z221 = _mm256_fmadd_pd(_mm256_set1_pd(0.78914050939639357), z41, z219);
        const __m256d z222 = _mm256_fnmadd_pd(_ZW9_s, _mm256_permute_pd(z54, 0x5), z220);
        const __m256d z241 = _mm256_fnmadd_pd(_mm256_set1_pd(0.67728157162574087), z41, z239);
        const __m256d z242 = _mm256_fnmadd_pd(_ZW25_s, _mm256_permute_pd(z54, 0x5), z240);
        const __m256d z68 = _mm256_add_pd(z67, z41);
        const __m256d z83 = _mm256_fnmadd_pd(_mm256_set1_pd(0.40169542465296942), z42, z81);
        const __m256d z84 = _mm256_fnmadd_pd(_ZW11_s, _mm256_permute_pd(z56, 0x5), z82);
        const __m256d z103 = _mm256_fnmadd_pd(_mm256_set1_pd(0.6772815716257411), z42, z101);
        const __m256d z104 = _mm256_fmadd_pd(_ZW14_s, _mm256_permute_pd(z56, 0x5), z102);
        const __m256d z123 = _mm256_fmadd_pd(_mm256_set1_pd(0.94581724170063464), z42, z121);
        const __m256d z124 = _mm256_fmadd_pd(_ZW17_s, _mm256_permute_pd(z56, 0x5), z122);
        const __m256d z143 = _mm256_fnmadd_pd(_mm256_set1_pd(0.082579345472332269), z42, z141);
        const __m256d z144 = _mm256_fnmadd_pd(_ZW15_s, _mm256_permute_pd(z56, 0x5), z142);
        const __m256d z163 = _mm256_fnmadd_pd(_mm256_set1_pd(0.8794737512064893), z42, z161);
        const __m256d z164 = _mm256_fmadd_pd(_ZW24_s, _mm256_permute_pd(z56, 0x5), z162);
        const __m256d z183 = _mm256_fmadd_pd(_mm256_set1_pd(0.78914050939639391), z42, z181);
        const __m256d z184 = _mm256_fmadd_pd(_ZW23_s, _mm256_permute_pd(z56, 0x5), z182);
        const __m256d z203 = _mm256_fmadd_pd(_mm256_set1_pd(0.24548548714079924), z42, z201);
        const __m256d z204 = _mm256_fnmadd_pd(_ZW10_s, _mm256_permute_pd(z56, 0x5), z202);
        const __m256d z223 = _mm256_fnmadd_pd(_mm256_set1_pd(0.98636130340272243), z42, z221);
        const __m256d z224 = _mm256_fmadd_pd(_ZW13_s, _mm256_permute_pd(z56, 0x5), z222);
        const __m256d z243 = _mm256_fmadd_pd(_mm256_set1_pd(0.54694815812242659), z42, z241);
        const __m256d z244 = _mm256_fmadd_pd(_ZW16_s, _mm256_permute_pd(z56, 0x5), z242);
        const __m256d z69 = _mm256_add_pd(z68, z42);
        const __m256d z85 = _mm256_fnmadd_pd(_mm256_set1_pd(0.67728157162574087), z43, z83);
        const __m256d z86 = _mm256_fnmadd_pd(_ZW25_s, _mm256_permute_pd(z58, 0x5), z84);
        const __m256d z105 = _mm256_fnmadd_pd(_mm256_set1_pd(0.082579345472332741), z43, z103);
        const __m256d z106 = _mm256_fmadd_pd(_ZW15_s, _mm256_permute_pd(z58, 0x5), z104);
        const __m256d z125 = _mm256_fmadd_pd(_mm256_set1_pd(0.78914050939639357), z43, z123);
        const __m256d z126 = _mm256_fnmadd_pd(_ZW9_s, _mm256_permute_pd(z58, 0x5), z124);
        const __m256d z145 = _mm256_fnmadd_pd(_mm256_set1_pd(0.98636130340272232), z43, z143);
        const __m256d z146 = _mm256_fnmadd_pd(_ZW19_s, _mm256_permute_pd(z58, 0x5), z144);
        const __m256d z165 = _mm256_fmadd_pd(_mm256_set1_pd(0.54694815812242659), z43, z163);
        const __m256d z166 = _mm256_fmadd_pd(_ZW16_s, _mm256_permute_pd(z58, 0x5), z164);
        const __m256d z185 = _mm256_fmadd_pd(_mm256_set1_pd(0.24548548714079924), z43, z183);
        const __m256d z186 = _mm256_fnmadd_pd(_ZW10_s, _mm256_permute_pd(z58, 0x5), z184);
        const __m256d z205 = _mm256_fnmadd_pd(_mm256_set1_pd(0.8794737512064893), z43, z203);
        const __m256d z206 = _mm256_fmadd_pd(_ZW24_s, _mm256_permute_pd(z58, 0x5), z204);
        const __m256d z225 = _mm256_fmadd_pd(_mm256_set1_pd(0.94581724170063464), z43, z223);
        const __m256d z226 = _mm256_fmadd_pd(_ZW17_s, _mm256_permute_pd(z58, 0x5), z224);
        const __m256d z245 = _mm256_fnmadd_pd(_mm256_set1_pd(0.40169542465296942), z43, z243);
        const __m256d z246 = _mm256_fnmadd_pd(_ZW11_s, _mm256_permute_pd(z58, 0x5), z244);
        const __m256d z70 = _mm256_add_pd(z69, z43);
        const __m256d z87 = _mm256_fnmadd_pd(_mm256_set1_pd(0.87947375120648896), z44, z85);
        const __m256d z88 = _mm256_fnmadd_pd(_ZW12_s, _mm256_permute_pd(z60, 0x5), z86);
        const __m256d z107 = _mm256_fmadd_pd(_mm256_set1_pd(0.54694815812242659), z44, z105);
        const __m256d z108 = _mm256_fmadd_pd(_ZW16_s, _mm256_permute_pd(z60, 0x5), z106);
        const __m256d z127 = _mm256_fnmadd_pd(_mm256_set1_pd(0.082579345472332269), z44, z125);
        const __m256d z128 = _mm256_fnmadd_pd(_ZW15_s, _mm256_permute_pd(z60, 0x5), z126);
        const __m256d z147 = _mm256_fnmadd_pd(_mm256_set1_pd(0.40169542465296904), z44, z145);
        const __m256d z148 = _mm256_fmadd_pd(_ZW22_s, _mm256_permute_pd(z60, 0x5), z146);
        const __m256d z167 = _mm256_fmadd_pd(_mm256_set1_pd(0.78914050939639357), z44, z165);
        const __m256d z168 = _mm256_fnmadd_pd(_ZW9_s, _mm256_permute_pd(z60, 0x5), z166);
        const __m256d z187 = _mm256_fnmadd_pd(_mm256_set1_pd(0.98636130340272243), z44, z185);
        const __m256d z188 = _mm256_fmadd_pd(_ZW13_s, _mm256_permute_pd(z60, 0x5), z186);
        const __m256d z207 = _mm256_fmadd_pd(_mm256_set1_pd(0.94581724170063464), z44, z205);
        const __m256d z208 = _mm256_fmadd_pd(_ZW17_s, _mm256_permute_pd(z60, 0x5), z206);
        const __m256d z227 = _mm256_fnmadd_pd(_mm256_set1_pd(0.67728157162574087), z44, z225);
        const __m256d z228 = _mm256_fnmadd_pd(_ZW25_s, _mm256_permute_pd(z60, 0x5), z226);
        const __m256d z247 = _mm256_fmadd_pd(_mm256_set1_pd(0.24548548714079879), z44, z245);
        const __m256d z248 = _mm256_fmadd_pd(_ZW20_s, _mm256_permute_pd(z60, 0x5), z246);
        const __m256d z71 = _mm256_add_pd(z70, z44);
        const __m256d z72 = _mm256_add_pd(z71, z45);
        const __m256d z89 = _mm256_fnmadd_pd(_mm256_set1_pd(0.98636130340272232), z45, z87);
        const __m256d z90 = _mm256_fnmadd_pd(_ZW19_s, _mm256_permute_pd(z62, 0x5), z88);
        const __m256d z91 = _mm256_sub_pd(z89, z90);
        const __m256d z92 = _mm256_add_pd(z89, z90);
        const __m256d z109 = _mm256_fmadd_pd(_mm256_set1_pd(0.94581724170063464), z45, z107);
        const __m256d z110 = _mm256_fmadd_pd(_ZW17_s, _mm256_permute_pd(z62, 0x5), z108);
        const __m256d z111 = _mm256_sub_pd(z109, z110);
        const __m256d z112 = _mm256_add_pd(z109, z110);
        const __m256d z129 = _mm256_fnmadd_pd(_mm256_set1_pd(0.87947375120648896), z45, z127);
        const __m256d z130 = _mm256_fnmadd_pd(_ZW12_s, _mm256_permute_pd(z62, 0x5), z128);
        const __m256d z131 = _mm256_sub_pd(z129, z130);
        const __m256d z132 = _mm256_add_pd(z129, z130);
        const __m256d z149 = _mm256_fmadd_pd(_mm256_set1_pd(0.78914050939639391), z45, z147);
        const __m256d z150 = _mm256_fmadd_pd(_ZW23_s, _mm256_permute_pd(z62, 0x5), z148);
        const __m256d z151 = _mm256_sub_pd(z149, z150);
        const __m256d z152 = _mm256_add_pd(z149, z150);
        const __m256d z169 = _mm256_fnmadd_pd(_mm256_set1_pd(0.67728157162574087), z45, z167);
        const __m256d z170 = _mm256_fnmadd_pd(_ZW25_s, _mm256_permute_pd(z62, 0x5), z168);
        const __m256d z171 = _mm256_sub_pd(z169, z170);
        const __m256d z172 = _mm256_add_pd(z169, z170);
        const __m256d z189 = _mm256_fmadd_pd(_mm256_set1_pd(0.54694815812242659), z45, z187);
        const __m256d z190 = _mm256_fmadd_pd(_ZW16_s, _mm256_permute_pd(z62, 0x5), z188);
        const __m256d z191 = _mm256_sub_pd(z189, z190);
        const __m256d z192 = _mm256_add_pd(z189, z190);
        const __m256d z209 = _mm256_fnmadd_pd(_mm256_set1_pd(0.40169542465296942), z45, z207);
        const __m256d z210 = _mm256_fnmadd_pd(_ZW11_s, _mm256_permute_pd(z62, 0x5), z208);
        const __m256d z211 = _mm256_sub_pd(z209, z210);
        const __m256d z212 = _mm256_add_pd(z209, z210);
        const __m256d z229 = _mm256_fmadd_pd(_mm256_set1_pd(0.24548548714079879), z45, z227);
        const __m256d z230 = _mm256_fmadd_pd(_ZW20_s, _mm256_permute_pd(z62, 0x5), z228);
        const __m256d z231 = _mm256_sub_pd(z229, z230);
        const __m256d z232 = _mm256_add_pd(z229, z230);
        const __m256d z249 = _mm256_fnmadd_pd(_mm256_set1_pd(0.082579345472332269), z45, z247);
        const __m256d z250 = _mm256_fnmadd_pd(_ZW15_s, _mm256_permute_pd(z62, 0x5), z248);
        const __m256d z251 = _mm256_sub_pd(z249, z250);
        const __m256d z252 = _mm256_add_pd(z249, z250);
        _mm256_storeu2_m128d(&zout[2*((size_t)0*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)0*OLs + (size_t)k*OGs)], z72);
        _mm256_storeu2_m128d(&zout[2*((size_t)1*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)1*OLs + (size_t)k*OGs)], z92);
        _mm256_storeu2_m128d(&zout[2*((size_t)2*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)2*OLs + (size_t)k*OGs)], z112);
        _mm256_storeu2_m128d(&zout[2*((size_t)3*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)3*OLs + (size_t)k*OGs)], z132);
        _mm256_storeu2_m128d(&zout[2*((size_t)4*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)4*OLs + (size_t)k*OGs)], z152);
        _mm256_storeu2_m128d(&zout[2*((size_t)5*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)5*OLs + (size_t)k*OGs)], z172);
        _mm256_storeu2_m128d(&zout[2*((size_t)6*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)6*OLs + (size_t)k*OGs)], z192);
        _mm256_storeu2_m128d(&zout[2*((size_t)7*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)7*OLs + (size_t)k*OGs)], z212);
        _mm256_storeu2_m128d(&zout[2*((size_t)8*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)8*OLs + (size_t)k*OGs)], z232);
        { const __m256d _hv = z252; const size_t _dk = _d0 + (size_t)k*OGs, _dk1 = _d0 + ((size_t)k + 1)*OGs; if (2*_dk < OLs) _mm_storeu_pd(&zout[2*((size_t)9*OLs + (size_t)k*OGs)], _mm256_castpd256_pd128(_hv)); else _mm_storeu_pd(zout_unused - 2*(_dk + (size_t)9*OLs), _mm_xor_pd(_mm256_castpd256_pd128(_hv), _M_IM_n)); if (2*_dk1 < OLs) _mm_storeu_pd(&zout[2*((size_t)9*OLs + ((size_t)k + 1)*OGs)], _mm256_extractf128_pd(_hv, 1)); else _mm_storeu_pd(zout_unused - 2*(_dk1 + (size_t)9*OLs), _mm_xor_pd(_mm256_extractf128_pd(_hv, 1), _M_IM_n)); };
        _mm256_storeu2_m128d(zout_unused - 2*(_d0 + ((size_t)k + 1)*OGs + (size_t)10*OLs), zout_unused - 2*(_d0 + (size_t)k*OGs + (size_t)10*OLs), _mm256_xor_pd(z251, _M_IM_y));
        _mm256_storeu2_m128d(zout_unused - 2*(_d0 + ((size_t)k + 1)*OGs + (size_t)11*OLs), zout_unused - 2*(_d0 + (size_t)k*OGs + (size_t)11*OLs), _mm256_xor_pd(z231, _M_IM_y));
        _mm256_storeu2_m128d(zout_unused - 2*(_d0 + ((size_t)k + 1)*OGs + (size_t)12*OLs), zout_unused - 2*(_d0 + (size_t)k*OGs + (size_t)12*OLs), _mm256_xor_pd(z211, _M_IM_y));
        _mm256_storeu2_m128d(zout_unused - 2*(_d0 + ((size_t)k + 1)*OGs + (size_t)13*OLs), zout_unused - 2*(_d0 + (size_t)k*OGs + (size_t)13*OLs), _mm256_xor_pd(z191, _M_IM_y));
        _mm256_storeu2_m128d(zout_unused - 2*(_d0 + ((size_t)k + 1)*OGs + (size_t)14*OLs), zout_unused - 2*(_d0 + (size_t)k*OGs + (size_t)14*OLs), _mm256_xor_pd(z171, _M_IM_y));
        _mm256_storeu2_m128d(zout_unused - 2*(_d0 + ((size_t)k + 1)*OGs + (size_t)15*OLs), zout_unused - 2*(_d0 + (size_t)k*OGs + (size_t)15*OLs), _mm256_xor_pd(z151, _M_IM_y));
        _mm256_storeu2_m128d(zout_unused - 2*(_d0 + ((size_t)k + 1)*OGs + (size_t)16*OLs), zout_unused - 2*(_d0 + (size_t)k*OGs + (size_t)16*OLs), _mm256_xor_pd(z131, _M_IM_y));
        _mm256_storeu2_m128d(zout_unused - 2*(_d0 + ((size_t)k + 1)*OGs + (size_t)17*OLs), zout_unused - 2*(_d0 + (size_t)k*OGs + (size_t)17*OLs), _mm256_xor_pd(z111, _M_IM_y));
        _mm256_storeu2_m128d(zout_unused - 2*(_d0 + ((size_t)k + 1)*OGs + (size_t)18*OLs), zout_unused - 2*(_d0 + (size_t)k*OGs + (size_t)18*OLs), _mm256_xor_pd(z91, _M_IM_y));
        k += 2;
    }
    if (k < count) {  /* ladder: xmm pass, 1 complex */
        const double *twp = tw_re + (k / 4) * (size_t)80 + 2 * (k % 4);
        const __m128d _t1c0_n = _mm_loadu_pd(&twp[0]);
        const __m128d _t1s0_n = _mm_loadu_pd(&twp[8]);
        const __m128d _wc1_n = _mm_fnmadd_pd(_t1s0_n, _wgs0_n, _mm_mul_pd(_t1c0_n, _wgc0_n));
        const __m128d _ws1_n = _mm_fmadd_pd(_t1c0_n, _wgs0_n, _mm_mul_pd(_t1s0_n, _wgc0_n));
        const __m128d _t1c1_n = _mm_loadu_pd(&twp[16]);
        const __m128d _t1s1_n = _mm_loadu_pd(&twp[24]);
        const __m128d _wc2_n = _mm_fnmadd_pd(_t1s1_n, _wgs1_n, _mm_mul_pd(_t1c1_n, _wgc1_n));
        const __m128d _ws2_n = _mm_fmadd_pd(_t1c1_n, _wgs1_n, _mm_mul_pd(_t1s1_n, _wgc1_n));
        const __m128d _t1c2_n = _mm_loadu_pd(&twp[32]);
        const __m128d _t1s2_n = _mm_loadu_pd(&twp[40]);
        const __m128d _wc4_n = _mm_fnmadd_pd(_t1s2_n, _wgs2_n, _mm_mul_pd(_t1c2_n, _wgc2_n));
        const __m128d _ws4_n = _mm_fmadd_pd(_t1c2_n, _wgs2_n, _mm_mul_pd(_t1s2_n, _wgc2_n));
        const __m128d _t1c3_n = _mm_loadu_pd(&twp[48]);
        const __m128d _t1s3_n = _mm_loadu_pd(&twp[56]);
        const __m128d _wc8_n = _mm_fnmadd_pd(_t1s3_n, _wgs3_n, _mm_mul_pd(_t1c3_n, _wgc3_n));
        const __m128d _ws8_n = _mm_fmadd_pd(_t1c3_n, _wgs3_n, _mm_mul_pd(_t1s3_n, _wgc3_n));
        const __m128d _t1c4_n = _mm_loadu_pd(&twp[64]);
        const __m128d _t1s4_n = _mm_loadu_pd(&twp[72]);
        const __m128d _wc16_n = _mm_fnmadd_pd(_t1s4_n, _wgs4_n, _mm_mul_pd(_t1c4_n, _wgc4_n));
        const __m128d _ws16_n = _mm_fmadd_pd(_t1c4_n, _wgs4_n, _mm_mul_pd(_t1s4_n, _wgc4_n));
        const __m128d _wc3_n = _mm_fnmadd_pd(_ws2_n, _ws1_n, _mm_mul_pd(_wc2_n, _wc1_n));
        const __m128d _ws3_n = _mm_fmadd_pd(_wc2_n, _ws1_n, _mm_mul_pd(_ws2_n, _wc1_n));
        const __m128d _wc5_n = _mm_fnmadd_pd(_ws4_n, _ws1_n, _mm_mul_pd(_wc4_n, _wc1_n));
        const __m128d _ws5_n = _mm_fmadd_pd(_wc4_n, _ws1_n, _mm_mul_pd(_ws4_n, _wc1_n));
        const __m128d _wc6_n = _mm_fnmadd_pd(_ws4_n, _ws2_n, _mm_mul_pd(_wc4_n, _wc2_n));
        const __m128d _ws6_n = _mm_fmadd_pd(_wc4_n, _ws2_n, _mm_mul_pd(_ws4_n, _wc2_n));
        const __m128d _wc7_n = _mm_fnmadd_pd(_ws4_n, _ws3_n, _mm_mul_pd(_wc4_n, _wc3_n));
        const __m128d _ws7_n = _mm_fmadd_pd(_wc4_n, _ws3_n, _mm_mul_pd(_ws4_n, _wc3_n));
        const __m128d _wc9_n = _mm_fnmadd_pd(_ws8_n, _ws1_n, _mm_mul_pd(_wc8_n, _wc1_n));
        const __m128d _ws9_n = _mm_fmadd_pd(_wc8_n, _ws1_n, _mm_mul_pd(_ws8_n, _wc1_n));
        const __m128d _wc10_n = _mm_fnmadd_pd(_ws8_n, _ws2_n, _mm_mul_pd(_wc8_n, _wc2_n));
        const __m128d _ws10_n = _mm_fmadd_pd(_wc8_n, _ws2_n, _mm_mul_pd(_ws8_n, _wc2_n));
        const __m128d _wc11_n = _mm_fnmadd_pd(_ws8_n, _ws3_n, _mm_mul_pd(_wc8_n, _wc3_n));
        const __m128d _ws11_n = _mm_fmadd_pd(_wc8_n, _ws3_n, _mm_mul_pd(_ws8_n, _wc3_n));
        const __m128d _wc12_n = _mm_fnmadd_pd(_ws8_n, _ws4_n, _mm_mul_pd(_wc8_n, _wc4_n));
        const __m128d _ws12_n = _mm_fmadd_pd(_wc8_n, _ws4_n, _mm_mul_pd(_ws8_n, _wc4_n));
        const __m128d _wc13_n = _mm_fnmadd_pd(_ws8_n, _ws5_n, _mm_mul_pd(_wc8_n, _wc5_n));
        const __m128d _ws13_n = _mm_fmadd_pd(_wc8_n, _ws5_n, _mm_mul_pd(_ws8_n, _wc5_n));
        const __m128d _wc14_n = _mm_fnmadd_pd(_ws8_n, _ws6_n, _mm_mul_pd(_wc8_n, _wc6_n));
        const __m128d _ws14_n = _mm_fmadd_pd(_wc8_n, _ws6_n, _mm_mul_pd(_ws8_n, _wc6_n));
        const __m128d _wc15_n = _mm_fnmadd_pd(_ws8_n, _ws7_n, _mm_mul_pd(_wc8_n, _wc7_n));
        const __m128d _ws15_n = _mm_fmadd_pd(_wc8_n, _ws7_n, _mm_mul_pd(_ws8_n, _wc7_n));
        const __m128d _wc17_n = _mm_fnmadd_pd(_ws16_n, _ws1_n, _mm_mul_pd(_wc16_n, _wc1_n));
        const __m128d _ws17_n = _mm_fmadd_pd(_wc16_n, _ws1_n, _mm_mul_pd(_ws16_n, _wc1_n));
        const __m128d _wc18_n = _mm_fnmadd_pd(_ws16_n, _ws2_n, _mm_mul_pd(_wc16_n, _wc2_n));
        const __m128d _ws18_n = _mm_fmadd_pd(_wc16_n, _ws2_n, _mm_mul_pd(_ws16_n, _wc2_n));
        /* gen2/log2: 5 bases = T1[pair] x T2, 13 legs derived */
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)0*Ls + (size_t)k*Gs)]);
        const __m128d z1 = _mm_loadu_pd(&zin[2*((size_t)1*Ls + (size_t)k*Gs)]);
        const __m128d z3 = _mm_loadu_pd(&zin[2*((size_t)2*Ls + (size_t)k*Gs)]);
        const __m128d z5 = _mm_loadu_pd(&zin[2*((size_t)3*Ls + (size_t)k*Gs)]);
        const __m128d z7 = _mm_loadu_pd(&zin[2*((size_t)4*Ls + (size_t)k*Gs)]);
        const __m128d z9 = _mm_loadu_pd(&zin[2*((size_t)5*Ls + (size_t)k*Gs)]);
        const __m128d z11 = _mm_loadu_pd(&zin[2*((size_t)6*Ls + (size_t)k*Gs)]);
        const __m128d z13 = _mm_loadu_pd(&zin[2*((size_t)7*Ls + (size_t)k*Gs)]);
        const __m128d z15 = _mm_loadu_pd(&zin[2*((size_t)8*Ls + (size_t)k*Gs)]);
        const __m128d z17 = _mm_loadu_pd(&zin[2*((size_t)9*Ls + (size_t)k*Gs)]);
        const __m128d z19 = _mm_loadu_pd(&zin[2*((size_t)10*Ls + (size_t)k*Gs)]);
        const __m128d z21 = _mm_loadu_pd(&zin[2*((size_t)11*Ls + (size_t)k*Gs)]);
        const __m128d z23 = _mm_loadu_pd(&zin[2*((size_t)12*Ls + (size_t)k*Gs)]);
        const __m128d z25 = _mm_loadu_pd(&zin[2*((size_t)13*Ls + (size_t)k*Gs)]);
        const __m128d z27 = _mm_loadu_pd(&zin[2*((size_t)14*Ls + (size_t)k*Gs)]);
        const __m128d z29 = _mm_loadu_pd(&zin[2*((size_t)15*Ls + (size_t)k*Gs)]);
        const __m128d z31 = _mm_loadu_pd(&zin[2*((size_t)16*Ls + (size_t)k*Gs)]);
        const __m128d z33 = _mm_loadu_pd(&zin[2*((size_t)17*Ls + (size_t)k*Gs)]);
        const __m128d z35 = _mm_loadu_pd(&zin[2*((size_t)18*Ls + (size_t)k*Gs)]);
        const __m128d z2 = _mm_fmadd_pd(_wc1_n, z1, _mm_mul_pd(_ws1_n, _mm_permute_pd(z1, 0x1)));
        const __m128d z4 = _mm_fmadd_pd(_wc2_n, z3, _mm_mul_pd(_ws2_n, _mm_permute_pd(z3, 0x1)));
        const __m128d z6 = _mm_fmadd_pd(_wc3_n, z5, _mm_mul_pd(_ws3_n, _mm_permute_pd(z5, 0x1)));
        const __m128d z8 = _mm_fmadd_pd(_wc4_n, z7, _mm_mul_pd(_ws4_n, _mm_permute_pd(z7, 0x1)));
        const __m128d z10 = _mm_fmadd_pd(_wc5_n, z9, _mm_mul_pd(_ws5_n, _mm_permute_pd(z9, 0x1)));
        const __m128d z12 = _mm_fmadd_pd(_wc6_n, z11, _mm_mul_pd(_ws6_n, _mm_permute_pd(z11, 0x1)));
        const __m128d z14 = _mm_fmadd_pd(_wc7_n, z13, _mm_mul_pd(_ws7_n, _mm_permute_pd(z13, 0x1)));
        const __m128d z16 = _mm_fmadd_pd(_wc8_n, z15, _mm_mul_pd(_ws8_n, _mm_permute_pd(z15, 0x1)));
        const __m128d z18 = _mm_fmadd_pd(_wc9_n, z17, _mm_mul_pd(_ws9_n, _mm_permute_pd(z17, 0x1)));
        const __m128d z20 = _mm_fmadd_pd(_wc10_n, z19, _mm_mul_pd(_ws10_n, _mm_permute_pd(z19, 0x1)));
        const __m128d z62 = _mm_sub_pd(z18, z20);
        const __m128d z45 = _mm_add_pd(z18, z20);
        const __m128d z22 = _mm_fmadd_pd(_wc11_n, z21, _mm_mul_pd(_ws11_n, _mm_permute_pd(z21, 0x1)));
        const __m128d z60 = _mm_sub_pd(z16, z22);
        const __m128d z44 = _mm_add_pd(z16, z22);
        const __m128d z24 = _mm_fmadd_pd(_wc12_n, z23, _mm_mul_pd(_ws12_n, _mm_permute_pd(z23, 0x1)));
        const __m128d z58 = _mm_sub_pd(z14, z24);
        const __m128d z43 = _mm_add_pd(z14, z24);
        const __m128d z26 = _mm_fmadd_pd(_wc13_n, z25, _mm_mul_pd(_ws13_n, _mm_permute_pd(z25, 0x1)));
        const __m128d z56 = _mm_sub_pd(z12, z26);
        const __m128d z42 = _mm_add_pd(z12, z26);
        const __m128d z28 = _mm_fmadd_pd(_wc14_n, z27, _mm_mul_pd(_ws14_n, _mm_permute_pd(z27, 0x1)));
        const __m128d z54 = _mm_sub_pd(z10, z28);
        const __m128d z41 = _mm_add_pd(z10, z28);
        const __m128d z30 = _mm_fmadd_pd(_wc15_n, z29, _mm_mul_pd(_ws15_n, _mm_permute_pd(z29, 0x1)));
        const __m128d z52 = _mm_sub_pd(z8, z30);
        const __m128d z40 = _mm_add_pd(z8, z30);
        const __m128d z32 = _mm_fmadd_pd(_wc16_n, z31, _mm_mul_pd(_ws16_n, _mm_permute_pd(z31, 0x1)));
        const __m128d z50 = _mm_sub_pd(z6, z32);
        const __m128d z39 = _mm_add_pd(z6, z32);
        const __m128d z34 = _mm_fmadd_pd(_wc17_n, z33, _mm_mul_pd(_ws17_n, _mm_permute_pd(z33, 0x1)));
        const __m128d z48 = _mm_sub_pd(z4, z34);
        const __m128d z38 = _mm_add_pd(z4, z34);
        const __m128d z36 = _mm_fmadd_pd(_wc18_n, z35, _mm_mul_pd(_ws18_n, _mm_permute_pd(z35, 0x1)));
        const __m128d z46 = _mm_sub_pd(z2, z36);
        const __m128d z37 = _mm_add_pd(z2, z36);
        const __m128d z47 = _mm_xor_pd(_mm_permute_pd(z46, 0x1), _M_IM_n);
        const __m128d z73 = _mm_fmadd_pd(_mm_set1_pd(0.94581724170063464), z37, z0);
        const __m128d z74 = _mm_mul_pd(_ZW26_c, z47);
        const __m128d z93 = _mm_fmadd_pd(_mm_set1_pd(0.78914050939639357), z37, z0);
        const __m128d z94 = _mm_mul_pd(_ZW27_c, z47);
        const __m128d z113 = _mm_fmadd_pd(_mm_set1_pd(0.54694815812242692), z37, z0);
        const __m128d z114 = _mm_mul_pd(_ZW28_c, z47);
        const __m128d z133 = _mm_fmadd_pd(_mm_set1_pd(0.24548548714079924), z37, z0);
        const __m128d z134 = _mm_mul_pd(_ZW29_c, z47);
        const __m128d z153 = _mm_fnmadd_pd(_mm_set1_pd(0.082579345472332269), z37, z0);
        const __m128d z154 = _mm_mul_pd(_ZW30_c, z47);
        const __m128d z173 = _mm_fnmadd_pd(_mm_set1_pd(0.40169542465296942), z37, z0);
        const __m128d z174 = _mm_mul_pd(_ZW31_c, z47);
        const __m128d z193 = _mm_fnmadd_pd(_mm_set1_pd(0.67728157162574087), z37, z0);
        const __m128d z194 = _mm_mul_pd(_ZW32_c, z47);
        const __m128d z213 = _mm_fnmadd_pd(_mm_set1_pd(0.87947375120648896), z37, z0);
        const __m128d z214 = _mm_mul_pd(_ZW33_c, z47);
        const __m128d z233 = _mm_fnmadd_pd(_mm_set1_pd(0.98636130340272232), z37, z0);
        const __m128d z234 = _mm_mul_pd(_ZW34_c, z47);
        const __m128d z64 = _mm_add_pd(z0, z37);
        const __m128d z75 = _mm_fmadd_pd(_mm_set1_pd(0.78914050939639357), z38, z73);
        const __m128d z76 = _mm_fnmadd_pd(_ZW35_s, _mm_permute_pd(z48, 0x1), z74);
        const __m128d z95 = _mm_fmadd_pd(_mm_set1_pd(0.24548548714079924), z38, z93);
        const __m128d z96 = _mm_fnmadd_pd(_ZW36_s, _mm_permute_pd(z48, 0x1), z94);
        const __m128d z115 = _mm_fnmadd_pd(_mm_set1_pd(0.40169542465296942), z38, z113);
        const __m128d z116 = _mm_fnmadd_pd(_ZW37_s, _mm_permute_pd(z48, 0x1), z114);
        const __m128d z135 = _mm_fnmadd_pd(_mm_set1_pd(0.87947375120648896), z38, z133);
        const __m128d z136 = _mm_fnmadd_pd(_ZW38_s, _mm_permute_pd(z48, 0x1), z134);
        const __m128d z155 = _mm_fnmadd_pd(_mm_set1_pd(0.98636130340272243), z38, z153);
        const __m128d z156 = _mm_fmadd_pd(_ZW39_s, _mm_permute_pd(z48, 0x1), z154);
        const __m128d z175 = _mm_fnmadd_pd(_mm_set1_pd(0.6772815716257411), z38, z173);
        const __m128d z176 = _mm_fmadd_pd(_ZW40_s, _mm_permute_pd(z48, 0x1), z174);
        const __m128d z195 = _mm_fnmadd_pd(_mm_set1_pd(0.082579345472332741), z38, z193);
        const __m128d z196 = _mm_fmadd_pd(_ZW41_s, _mm_permute_pd(z48, 0x1), z194);
        const __m128d z215 = _mm_fmadd_pd(_mm_set1_pd(0.54694815812242659), z38, z213);
        const __m128d z216 = _mm_fmadd_pd(_ZW42_s, _mm_permute_pd(z48, 0x1), z214);
        const __m128d z235 = _mm_fmadd_pd(_mm_set1_pd(0.94581724170063464), z38, z233);
        const __m128d z236 = _mm_fmadd_pd(_ZW43_s, _mm_permute_pd(z48, 0x1), z234);
        const __m128d z65 = _mm_add_pd(z64, z38);
        const __m128d z77 = _mm_fmadd_pd(_mm_set1_pd(0.54694815812242692), z39, z75);
        const __m128d z78 = _mm_fnmadd_pd(_ZW44_s, _mm_permute_pd(z50, 0x1), z76);
        const __m128d z97 = _mm_fnmadd_pd(_mm_set1_pd(0.40169542465296942), z39, z95);
        const __m128d z98 = _mm_fnmadd_pd(_ZW37_s, _mm_permute_pd(z50, 0x1), z96);
        const __m128d z117 = _mm_fnmadd_pd(_mm_set1_pd(0.98636130340272232), z39, z115);
        const __m128d z118 = _mm_fnmadd_pd(_ZW45_s, _mm_permute_pd(z50, 0x1), z116);
        const __m128d z137 = _mm_fnmadd_pd(_mm_set1_pd(0.6772815716257411), z39, z135);
        const __m128d z138 = _mm_fmadd_pd(_ZW40_s, _mm_permute_pd(z50, 0x1), z136);
        const __m128d z157 = _mm_fmadd_pd(_mm_set1_pd(0.24548548714079879), z39, z155);
        const __m128d z158 = _mm_fmadd_pd(_ZW46_s, _mm_permute_pd(z50, 0x1), z156);
        const __m128d z177 = _mm_fmadd_pd(_mm_set1_pd(0.94581724170063464), z39, z175);
        const __m128d z178 = _mm_fmadd_pd(_ZW43_s, _mm_permute_pd(z50, 0x1), z176);
        const __m128d z197 = _mm_fmadd_pd(_mm_set1_pd(0.78914050939639357), z39, z195);
        const __m128d z198 = _mm_fnmadd_pd(_ZW35_s, _mm_permute_pd(z50, 0x1), z196);
        const __m128d z217 = _mm_fnmadd_pd(_mm_set1_pd(0.082579345472332269), z39, z215);
        const __m128d z218 = _mm_fnmadd_pd(_ZW41_s, _mm_permute_pd(z50, 0x1), z216);
        const __m128d z237 = _mm_fnmadd_pd(_mm_set1_pd(0.87947375120648896), z39, z235);
        const __m128d z238 = _mm_fnmadd_pd(_ZW38_s, _mm_permute_pd(z50, 0x1), z236);
        const __m128d z66 = _mm_add_pd(z65, z39);
        const __m128d z79 = _mm_fmadd_pd(_mm_set1_pd(0.24548548714079924), z40, z77);
        const __m128d z80 = _mm_fnmadd_pd(_ZW36_s, _mm_permute_pd(z52, 0x1), z78);
        const __m128d z99 = _mm_fnmadd_pd(_mm_set1_pd(0.87947375120648896), z40, z97);
        const __m128d z100 = _mm_fnmadd_pd(_ZW38_s, _mm_permute_pd(z52, 0x1), z98);
        const __m128d z119 = _mm_fnmadd_pd(_mm_set1_pd(0.6772815716257411), z40, z117);
        const __m128d z120 = _mm_fmadd_pd(_ZW40_s, _mm_permute_pd(z52, 0x1), z118);
        const __m128d z139 = _mm_fmadd_pd(_mm_set1_pd(0.54694815812242659), z40, z137);
        const __m128d z140 = _mm_fmadd_pd(_ZW42_s, _mm_permute_pd(z52, 0x1), z138);
        const __m128d z159 = _mm_fmadd_pd(_mm_set1_pd(0.94581724170063464), z40, z157);
        const __m128d z160 = _mm_fnmadd_pd(_ZW47_s, _mm_permute_pd(z52, 0x1), z158);
        const __m128d z179 = _mm_fnmadd_pd(_mm_set1_pd(0.082579345472332269), z40, z177);
        const __m128d z180 = _mm_fnmadd_pd(_ZW41_s, _mm_permute_pd(z52, 0x1), z178);
        const __m128d z199 = _mm_fnmadd_pd(_mm_set1_pd(0.98636130340272232), z40, z197);
        const __m128d z200 = _mm_fnmadd_pd(_ZW45_s, _mm_permute_pd(z52, 0x1), z198);
        const __m128d z219 = _mm_fnmadd_pd(_mm_set1_pd(0.40169542465296904), z40, z217);
        const __m128d z220 = _mm_fmadd_pd(_ZW48_s, _mm_permute_pd(z52, 0x1), z218);
        const __m128d z239 = _mm_fmadd_pd(_mm_set1_pd(0.78914050939639391), z40, z237);
        const __m128d z240 = _mm_fmadd_pd(_ZW49_s, _mm_permute_pd(z52, 0x1), z238);
        const __m128d z67 = _mm_add_pd(z66, z40);
        const __m128d z81 = _mm_fnmadd_pd(_mm_set1_pd(0.082579345472332269), z41, z79);
        const __m128d z82 = _mm_fnmadd_pd(_ZW41_s, _mm_permute_pd(z54, 0x1), z80);
        const __m128d z101 = _mm_fnmadd_pd(_mm_set1_pd(0.98636130340272243), z41, z99);
        const __m128d z102 = _mm_fmadd_pd(_ZW39_s, _mm_permute_pd(z54, 0x1), z100);
        const __m128d z121 = _mm_fmadd_pd(_mm_set1_pd(0.24548548714079879), z41, z119);
        const __m128d z122 = _mm_fmadd_pd(_ZW46_s, _mm_permute_pd(z54, 0x1), z120);
        const __m128d z141 = _mm_fmadd_pd(_mm_set1_pd(0.94581724170063464), z41, z139);
        const __m128d z142 = _mm_fnmadd_pd(_ZW47_s, _mm_permute_pd(z54, 0x1), z140);
        const __m128d z161 = _mm_fnmadd_pd(_mm_set1_pd(0.40169542465296942), z41, z159);
        const __m128d z162 = _mm_fnmadd_pd(_ZW37_s, _mm_permute_pd(z54, 0x1), z160);
        const __m128d z181 = _mm_fnmadd_pd(_mm_set1_pd(0.8794737512064893), z41, z179);
        const __m128d z182 = _mm_fmadd_pd(_ZW50_s, _mm_permute_pd(z54, 0x1), z180);
        const __m128d z201 = _mm_fmadd_pd(_mm_set1_pd(0.54694815812242659), z41, z199);
        const __m128d z202 = _mm_fmadd_pd(_ZW42_s, _mm_permute_pd(z54, 0x1), z200);
        const __m128d z221 = _mm_fmadd_pd(_mm_set1_pd(0.78914050939639357), z41, z219);
        const __m128d z222 = _mm_fnmadd_pd(_ZW35_s, _mm_permute_pd(z54, 0x1), z220);
        const __m128d z241 = _mm_fnmadd_pd(_mm_set1_pd(0.67728157162574087), z41, z239);
        const __m128d z242 = _mm_fnmadd_pd(_ZW51_s, _mm_permute_pd(z54, 0x1), z240);
        const __m128d z68 = _mm_add_pd(z67, z41);
        const __m128d z83 = _mm_fnmadd_pd(_mm_set1_pd(0.40169542465296942), z42, z81);
        const __m128d z84 = _mm_fnmadd_pd(_ZW37_s, _mm_permute_pd(z56, 0x1), z82);
        const __m128d z103 = _mm_fnmadd_pd(_mm_set1_pd(0.6772815716257411), z42, z101);
        const __m128d z104 = _mm_fmadd_pd(_ZW40_s, _mm_permute_pd(z56, 0x1), z102);
        const __m128d z123 = _mm_fmadd_pd(_mm_set1_pd(0.94581724170063464), z42, z121);
        const __m128d z124 = _mm_fmadd_pd(_ZW43_s, _mm_permute_pd(z56, 0x1), z122);
        const __m128d z143 = _mm_fnmadd_pd(_mm_set1_pd(0.082579345472332269), z42, z141);
        const __m128d z144 = _mm_fnmadd_pd(_ZW41_s, _mm_permute_pd(z56, 0x1), z142);
        const __m128d z163 = _mm_fnmadd_pd(_mm_set1_pd(0.8794737512064893), z42, z161);
        const __m128d z164 = _mm_fmadd_pd(_ZW50_s, _mm_permute_pd(z56, 0x1), z162);
        const __m128d z183 = _mm_fmadd_pd(_mm_set1_pd(0.78914050939639391), z42, z181);
        const __m128d z184 = _mm_fmadd_pd(_ZW49_s, _mm_permute_pd(z56, 0x1), z182);
        const __m128d z203 = _mm_fmadd_pd(_mm_set1_pd(0.24548548714079924), z42, z201);
        const __m128d z204 = _mm_fnmadd_pd(_ZW36_s, _mm_permute_pd(z56, 0x1), z202);
        const __m128d z223 = _mm_fnmadd_pd(_mm_set1_pd(0.98636130340272243), z42, z221);
        const __m128d z224 = _mm_fmadd_pd(_ZW39_s, _mm_permute_pd(z56, 0x1), z222);
        const __m128d z243 = _mm_fmadd_pd(_mm_set1_pd(0.54694815812242659), z42, z241);
        const __m128d z244 = _mm_fmadd_pd(_ZW42_s, _mm_permute_pd(z56, 0x1), z242);
        const __m128d z69 = _mm_add_pd(z68, z42);
        const __m128d z85 = _mm_fnmadd_pd(_mm_set1_pd(0.67728157162574087), z43, z83);
        const __m128d z86 = _mm_fnmadd_pd(_ZW51_s, _mm_permute_pd(z58, 0x1), z84);
        const __m128d z105 = _mm_fnmadd_pd(_mm_set1_pd(0.082579345472332741), z43, z103);
        const __m128d z106 = _mm_fmadd_pd(_ZW41_s, _mm_permute_pd(z58, 0x1), z104);
        const __m128d z125 = _mm_fmadd_pd(_mm_set1_pd(0.78914050939639357), z43, z123);
        const __m128d z126 = _mm_fnmadd_pd(_ZW35_s, _mm_permute_pd(z58, 0x1), z124);
        const __m128d z145 = _mm_fnmadd_pd(_mm_set1_pd(0.98636130340272232), z43, z143);
        const __m128d z146 = _mm_fnmadd_pd(_ZW45_s, _mm_permute_pd(z58, 0x1), z144);
        const __m128d z165 = _mm_fmadd_pd(_mm_set1_pd(0.54694815812242659), z43, z163);
        const __m128d z166 = _mm_fmadd_pd(_ZW42_s, _mm_permute_pd(z58, 0x1), z164);
        const __m128d z185 = _mm_fmadd_pd(_mm_set1_pd(0.24548548714079924), z43, z183);
        const __m128d z186 = _mm_fnmadd_pd(_ZW36_s, _mm_permute_pd(z58, 0x1), z184);
        const __m128d z205 = _mm_fnmadd_pd(_mm_set1_pd(0.8794737512064893), z43, z203);
        const __m128d z206 = _mm_fmadd_pd(_ZW50_s, _mm_permute_pd(z58, 0x1), z204);
        const __m128d z225 = _mm_fmadd_pd(_mm_set1_pd(0.94581724170063464), z43, z223);
        const __m128d z226 = _mm_fmadd_pd(_ZW43_s, _mm_permute_pd(z58, 0x1), z224);
        const __m128d z245 = _mm_fnmadd_pd(_mm_set1_pd(0.40169542465296942), z43, z243);
        const __m128d z246 = _mm_fnmadd_pd(_ZW37_s, _mm_permute_pd(z58, 0x1), z244);
        const __m128d z70 = _mm_add_pd(z69, z43);
        const __m128d z87 = _mm_fnmadd_pd(_mm_set1_pd(0.87947375120648896), z44, z85);
        const __m128d z88 = _mm_fnmadd_pd(_ZW38_s, _mm_permute_pd(z60, 0x1), z86);
        const __m128d z107 = _mm_fmadd_pd(_mm_set1_pd(0.54694815812242659), z44, z105);
        const __m128d z108 = _mm_fmadd_pd(_ZW42_s, _mm_permute_pd(z60, 0x1), z106);
        const __m128d z127 = _mm_fnmadd_pd(_mm_set1_pd(0.082579345472332269), z44, z125);
        const __m128d z128 = _mm_fnmadd_pd(_ZW41_s, _mm_permute_pd(z60, 0x1), z126);
        const __m128d z147 = _mm_fnmadd_pd(_mm_set1_pd(0.40169542465296904), z44, z145);
        const __m128d z148 = _mm_fmadd_pd(_ZW48_s, _mm_permute_pd(z60, 0x1), z146);
        const __m128d z167 = _mm_fmadd_pd(_mm_set1_pd(0.78914050939639357), z44, z165);
        const __m128d z168 = _mm_fnmadd_pd(_ZW35_s, _mm_permute_pd(z60, 0x1), z166);
        const __m128d z187 = _mm_fnmadd_pd(_mm_set1_pd(0.98636130340272243), z44, z185);
        const __m128d z188 = _mm_fmadd_pd(_ZW39_s, _mm_permute_pd(z60, 0x1), z186);
        const __m128d z207 = _mm_fmadd_pd(_mm_set1_pd(0.94581724170063464), z44, z205);
        const __m128d z208 = _mm_fmadd_pd(_ZW43_s, _mm_permute_pd(z60, 0x1), z206);
        const __m128d z227 = _mm_fnmadd_pd(_mm_set1_pd(0.67728157162574087), z44, z225);
        const __m128d z228 = _mm_fnmadd_pd(_ZW51_s, _mm_permute_pd(z60, 0x1), z226);
        const __m128d z247 = _mm_fmadd_pd(_mm_set1_pd(0.24548548714079879), z44, z245);
        const __m128d z248 = _mm_fmadd_pd(_ZW46_s, _mm_permute_pd(z60, 0x1), z246);
        const __m128d z71 = _mm_add_pd(z70, z44);
        const __m128d z72 = _mm_add_pd(z71, z45);
        const __m128d z89 = _mm_fnmadd_pd(_mm_set1_pd(0.98636130340272232), z45, z87);
        const __m128d z90 = _mm_fnmadd_pd(_ZW45_s, _mm_permute_pd(z62, 0x1), z88);
        const __m128d z91 = _mm_sub_pd(z89, z90);
        const __m128d z92 = _mm_add_pd(z89, z90);
        const __m128d z109 = _mm_fmadd_pd(_mm_set1_pd(0.94581724170063464), z45, z107);
        const __m128d z110 = _mm_fmadd_pd(_ZW43_s, _mm_permute_pd(z62, 0x1), z108);
        const __m128d z111 = _mm_sub_pd(z109, z110);
        const __m128d z112 = _mm_add_pd(z109, z110);
        const __m128d z129 = _mm_fnmadd_pd(_mm_set1_pd(0.87947375120648896), z45, z127);
        const __m128d z130 = _mm_fnmadd_pd(_ZW38_s, _mm_permute_pd(z62, 0x1), z128);
        const __m128d z131 = _mm_sub_pd(z129, z130);
        const __m128d z132 = _mm_add_pd(z129, z130);
        const __m128d z149 = _mm_fmadd_pd(_mm_set1_pd(0.78914050939639391), z45, z147);
        const __m128d z150 = _mm_fmadd_pd(_ZW49_s, _mm_permute_pd(z62, 0x1), z148);
        const __m128d z151 = _mm_sub_pd(z149, z150);
        const __m128d z152 = _mm_add_pd(z149, z150);
        const __m128d z169 = _mm_fnmadd_pd(_mm_set1_pd(0.67728157162574087), z45, z167);
        const __m128d z170 = _mm_fnmadd_pd(_ZW51_s, _mm_permute_pd(z62, 0x1), z168);
        const __m128d z171 = _mm_sub_pd(z169, z170);
        const __m128d z172 = _mm_add_pd(z169, z170);
        const __m128d z189 = _mm_fmadd_pd(_mm_set1_pd(0.54694815812242659), z45, z187);
        const __m128d z190 = _mm_fmadd_pd(_ZW42_s, _mm_permute_pd(z62, 0x1), z188);
        const __m128d z191 = _mm_sub_pd(z189, z190);
        const __m128d z192 = _mm_add_pd(z189, z190);
        const __m128d z209 = _mm_fnmadd_pd(_mm_set1_pd(0.40169542465296942), z45, z207);
        const __m128d z210 = _mm_fnmadd_pd(_ZW37_s, _mm_permute_pd(z62, 0x1), z208);
        const __m128d z211 = _mm_sub_pd(z209, z210);
        const __m128d z212 = _mm_add_pd(z209, z210);
        const __m128d z229 = _mm_fmadd_pd(_mm_set1_pd(0.24548548714079879), z45, z227);
        const __m128d z230 = _mm_fmadd_pd(_ZW46_s, _mm_permute_pd(z62, 0x1), z228);
        const __m128d z231 = _mm_sub_pd(z229, z230);
        const __m128d z232 = _mm_add_pd(z229, z230);
        const __m128d z249 = _mm_fnmadd_pd(_mm_set1_pd(0.082579345472332269), z45, z247);
        const __m128d z250 = _mm_fnmadd_pd(_ZW41_s, _mm_permute_pd(z62, 0x1), z248);
        const __m128d z251 = _mm_sub_pd(z249, z250);
        const __m128d z252 = _mm_add_pd(z249, z250);
        _mm_storeu_pd(&zout[2*((size_t)0*OLs + (size_t)k*OGs)], z72);
        _mm_storeu_pd(&zout[2*((size_t)1*OLs + (size_t)k*OGs)], z92);
        _mm_storeu_pd(&zout[2*((size_t)2*OLs + (size_t)k*OGs)], z112);
        _mm_storeu_pd(&zout[2*((size_t)3*OLs + (size_t)k*OGs)], z132);
        _mm_storeu_pd(&zout[2*((size_t)4*OLs + (size_t)k*OGs)], z152);
        _mm_storeu_pd(&zout[2*((size_t)5*OLs + (size_t)k*OGs)], z172);
        _mm_storeu_pd(&zout[2*((size_t)6*OLs + (size_t)k*OGs)], z192);
        _mm_storeu_pd(&zout[2*((size_t)7*OLs + (size_t)k*OGs)], z212);
        _mm_storeu_pd(&zout[2*((size_t)8*OLs + (size_t)k*OGs)], z232);
        { const __m128d _hv = z252; if (2*(_d0 + (size_t)k*OGs) < OLs) _mm_storeu_pd(&zout[2*((size_t)9*OLs + (size_t)k*OGs)], _hv); else _mm_storeu_pd(zout_unused - 2*(_d0 + (size_t)k*OGs + (size_t)9*OLs), _mm_xor_pd(_hv, _M_IM_n)); };
        _mm_storeu_pd(zout_unused - 2*(_d0 + (size_t)k*OGs + (size_t)10*OLs), _mm_xor_pd(z251, _M_IM_n));
        _mm_storeu_pd(zout_unused - 2*(_d0 + (size_t)k*OGs + (size_t)11*OLs), _mm_xor_pd(z231, _M_IM_n));
        _mm_storeu_pd(zout_unused - 2*(_d0 + (size_t)k*OGs + (size_t)12*OLs), _mm_xor_pd(z211, _M_IM_n));
        _mm_storeu_pd(zout_unused - 2*(_d0 + (size_t)k*OGs + (size_t)13*OLs), _mm_xor_pd(z191, _M_IM_n));
        _mm_storeu_pd(zout_unused - 2*(_d0 + (size_t)k*OGs + (size_t)14*OLs), _mm_xor_pd(z171, _M_IM_n));
        _mm_storeu_pd(zout_unused - 2*(_d0 + (size_t)k*OGs + (size_t)15*OLs), _mm_xor_pd(z151, _M_IM_n));
        _mm_storeu_pd(zout_unused - 2*(_d0 + (size_t)k*OGs + (size_t)16*OLs), _mm_xor_pd(z131, _M_IM_n));
        _mm_storeu_pd(zout_unused - 2*(_d0 + (size_t)k*OGs + (size_t)17*OLs), _mm_xor_pd(z111, _M_IM_n));
        _mm_storeu_pd(zout_unused - 2*(_d0 + (size_t)k*OGs + (size_t)18*OLs), _mm_xor_pd(z91, _M_IM_n));
    }
}

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix19_z_t2csgh_fwd_avx512(
    const double *            zin,
    const double *            zin_unused,
    double       *            zout,
    double       *            zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    /* t2csgh: the group loop of t2csgn, the stores into the HALF SPECTRUM: zin_unused = obase (the natural bases scaled to the caller's bins, stride count), zout = the caller's spectrum, zout_unused = its mirror base (out + 2N); OLs / OGs = the leg stride and column pitch there. Gs = groups; one call per stage. */
    const size_t *obase = (const size_t *)zin_unused;
    for (size_t g = 0; g < Gs; g++) {
        for (size_t c = 0; c < Ls; c++)
            _t2csgh19_body(zin + 2 * (g * count * 19 * Ls + c), zout,
                           zout + 2 * (obase[g * count] + c), zout_unused,
                           tw_re, tw_im + 80 * g, Ls, 19 * Ls, OLs, OGs, count);
    }
}
