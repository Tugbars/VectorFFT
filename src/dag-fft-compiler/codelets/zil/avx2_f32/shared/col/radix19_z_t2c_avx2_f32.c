/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix19_z_t2c_fwd_avx2_f32 - one forward stage of radix 19, in place, with one twiddle for each
 * leg and group.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   One call is one stage, in place, over OGs groups that stand Gs apart. For group d the 19 legs
 *   start at zin + 2*(l*Ls + d*Gs), l = 0..18, and `count` is the number of adjacent columns of a
 *   group. The forward DFT of the legs is taken, and then output p, for p = 1..18, is multiplied
 *   by its twiddle. Output p goes to the place of leg p. A column chain of a 2D plan passes the
 *   digits of its stage as the groups, with Gs the distance between two rows; the flat chain
 *   passes its blocks.
 *   tw_re holds, for each group d and each leg 1..18, one record [c, s] of two floats: the
 *   twiddle c + i s, which the kernel broadcasts to all the columns. The caller builds the table.
 *   tw_im is not used.
 *   Any count of at least 1, for each group. The main loop takes 4 columns for each iteration;
 *   what it leaves: two columns in one 128-bit pass, and then one in a 64-bit pass.
 *   The odd transform is taken in passes. Pass 1 forms the sums and the differences of the pairs
 *   of legs l and 19 - l, stores output 0, and parks the pairs in the array S[] on the stack. The
 *   later passes each take a block of 6 pairs of outputs p and 19 - p and read the parked values
 *   back. So the kernel holds about 12 values at once, where a body of one pass opens the sums of
 *   all 19 outputs together.
 *
 * Figures, one iteration of the main loop: 4 columns
 *   register width         256 bits (ymm): 8 floats in a register, 16 registers
 *   arithmetic             108: 45 add/sub, 18 mul, 36 fused multiply-add, 9 sign flips
 *   shuffles               27
 *   loads / stores         25 / 38, and 54 broadcasts of a scalar
 *   values alive at once   20 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   gen_radix.exe 19 --cil-t2c --isa avx2_f32 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m256 _M_IM = { 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f };  /* negate im lanes: x*(-i) */
static const __m128 _M_IM_n = { 0.0f, -0.0f, 0.0f, -0.0f };  /* 128-bit tail twin (both narrow arms) */
static const __m128 _ZW0_c = { 0.324699461f, 0.324699461f, 0.324699461f, 0.324699461f };
static const __m128 _ZW0_s = { -0.0f, 0.0f, -0.0f, 0.0f };
static const __m128 _ZW1_c = { 0.614212692f, 0.614212692f, 0.614212692f, 0.614212692f };
static const __m128 _ZW1_s = { -0.0f, 0.0f, -0.0f, 0.0f };
static const __m128 _ZW10_c = { 1.0f, 1.0f, 1.0f, 1.0f };
static const __m128 _ZW10_s = { -0.969400287f, 0.969400287f, -0.969400287f, 0.969400287f };
static const __m128 _ZW11_c = { 1.0f, 1.0f, 1.0f, 1.0f };
static const __m128 _ZW11_s = { -0.915773332f, 0.915773332f, -0.915773332f, 0.915773332f };
static const __m128 _ZW12_c = { 1.0f, 1.0f, 1.0f, 1.0f };
static const __m128 _ZW12_s = { -0.47594738f, 0.47594738f, -0.47594738f, 0.47594738f };
static const __m128 _ZW13_c = { 1.0f, 1.0f, 1.0f, 1.0f };
static const __m128 _ZW13_s = { -0.164594591f, 0.164594591f, -0.164594591f, 0.164594591f };
static const __m128 _ZW14_c = { 1.0f, 1.0f, 1.0f, 1.0f };
static const __m128 _ZW14_s = { -0.735723913f, 0.735723913f, -0.735723913f, 0.735723913f };
static const __m128 _ZW15_c = { 1.0f, 1.0f, 1.0f, 1.0f };
static const __m128 _ZW15_s = { -0.996584475f, 0.996584475f, -0.996584475f, 0.996584475f };
static const __m128 _ZW16_c = { 1.0f, 1.0f, 1.0f, 1.0f };
static const __m128 _ZW16_s = { -0.837166488f, 0.837166488f, -0.837166488f, 0.837166488f };
static const __m128 _ZW17_c = { 1.0f, 1.0f, 1.0f, 1.0f };
static const __m128 _ZW17_s = { -0.324699461f, 0.324699461f, -0.324699461f, 0.324699461f };
static const __m128 _ZW18_c = { 1.0f, 1.0f, 1.0f, 1.0f };
static const __m128 _ZW18_s = { -0.837166488f, 0.837166488f, -0.837166488f, 0.837166488f };
static const __m128 _ZW19_c = { 1.0f, 1.0f, 1.0f, 1.0f };
static const __m128 _ZW19_s = { -0.164594591f, 0.164594591f, -0.164594591f, 0.164594591f };
static const __m128 _ZW2_c = { 0.837166488f, 0.837166488f, 0.837166488f, 0.837166488f };
static const __m128 _ZW2_s = { -0.0f, 0.0f, -0.0f, 0.0f };
static const __m128 _ZW20_c = { 1.0f, 1.0f, 1.0f, 1.0f };
static const __m128 _ZW20_s = { -0.969400287f, 0.969400287f, -0.969400287f, 0.969400287f };
static const __m128 _ZW21_c = { 1.0f, 1.0f, 1.0f, 1.0f };
static const __m128 _ZW21_s = { -0.324699461f, 0.324699461f, -0.324699461f, 0.324699461f };
static const __m128 _ZW22_c = { 1.0f, 1.0f, 1.0f, 1.0f };
static const __m128 _ZW22_s = { -0.915773332f, 0.915773332f, -0.915773332f, 0.915773332f };
static const __m128 _ZW23_c = { 1.0f, 1.0f, 1.0f, 1.0f };
static const __m128 _ZW23_s = { -0.614212692f, 0.614212692f, -0.614212692f, 0.614212692f };
static const __m128 _ZW24_c = { 1.0f, 1.0f, 1.0f, 1.0f };
static const __m128 _ZW24_s = { -0.47594738f, 0.47594738f, -0.47594738f, 0.47594738f };
static const __m128 _ZW25_c = { 1.0f, 1.0f, 1.0f, 1.0f };
static const __m128 _ZW25_s = { -0.735723913f, 0.735723913f, -0.735723913f, 0.735723913f };
static const __m128 _ZW26_c = { 0.324699461f, 0.324699461f };
static const __m128 _ZW26_s = { -0.0f, 0.0f };
static const __m128 _ZW27_c = { 0.614212692f, 0.614212692f };
static const __m128 _ZW27_s = { -0.0f, 0.0f };
static const __m128 _ZW28_c = { 0.837166488f, 0.837166488f };
static const __m128 _ZW28_s = { -0.0f, 0.0f };
static const __m128 _ZW29_c = { 0.969400287f, 0.969400287f };
static const __m128 _ZW29_s = { -0.0f, 0.0f };
static const __m128 _ZW3_c = { 0.969400287f, 0.969400287f, 0.969400287f, 0.969400287f };
static const __m128 _ZW3_s = { -0.0f, 0.0f, -0.0f, 0.0f };
static const __m128 _ZW30_c = { 0.996584475f, 0.996584475f };
static const __m128 _ZW30_s = { -0.0f, 0.0f };
static const __m128 _ZW31_c = { 0.915773332f, 0.915773332f };
static const __m128 _ZW31_s = { -0.0f, 0.0f };
static const __m128 _ZW32_c = { 0.735723913f, 0.735723913f };
static const __m128 _ZW32_s = { -0.0f, 0.0f };
static const __m128 _ZW33_c = { 0.47594738f, 0.47594738f };
static const __m128 _ZW33_s = { -0.0f, 0.0f };
static const __m128 _ZW34_c = { 0.164594591f, 0.164594591f };
static const __m128 _ZW34_s = { -0.0f, 0.0f };
static const __m128 _ZW35_c = { 1.0f, 1.0f };
static const __m128 _ZW35_s = { -0.614212692f, 0.614212692f };
static const __m128 _ZW36_c = { 1.0f, 1.0f };
static const __m128 _ZW36_s = { -0.969400287f, 0.969400287f };
static const __m128 _ZW37_c = { 1.0f, 1.0f };
static const __m128 _ZW37_s = { -0.915773332f, 0.915773332f };
static const __m128 _ZW38_c = { 1.0f, 1.0f };
static const __m128 _ZW38_s = { -0.47594738f, 0.47594738f };
static const __m128 _ZW39_c = { 1.0f, 1.0f };
static const __m128 _ZW39_s = { -0.164594591f, 0.164594591f };
static const __m128 _ZW4_c = { 0.996584475f, 0.996584475f, 0.996584475f, 0.996584475f };
static const __m128 _ZW4_s = { -0.0f, 0.0f, -0.0f, 0.0f };
static const __m128 _ZW40_c = { 1.0f, 1.0f };
static const __m128 _ZW40_s = { -0.735723913f, 0.735723913f };
static const __m128 _ZW41_c = { 1.0f, 1.0f };
static const __m128 _ZW41_s = { -0.996584475f, 0.996584475f };
static const __m128 _ZW42_c = { 1.0f, 1.0f };
static const __m128 _ZW42_s = { -0.837166488f, 0.837166488f };
static const __m128 _ZW43_c = { 1.0f, 1.0f };
static const __m128 _ZW43_s = { -0.324699461f, 0.324699461f };
static const __m128 _ZW44_c = { 1.0f, 1.0f };
static const __m128 _ZW44_s = { -0.837166488f, 0.837166488f };
static const __m128 _ZW45_c = { 1.0f, 1.0f };
static const __m128 _ZW45_s = { -0.164594591f, 0.164594591f };
static const __m128 _ZW46_c = { 1.0f, 1.0f };
static const __m128 _ZW46_s = { -0.969400287f, 0.969400287f };
static const __m128 _ZW47_c = { 1.0f, 1.0f };
static const __m128 _ZW47_s = { -0.324699461f, 0.324699461f };
static const __m128 _ZW48_c = { 1.0f, 1.0f };
static const __m128 _ZW48_s = { -0.915773332f, 0.915773332f };
static const __m128 _ZW49_c = { 1.0f, 1.0f };
static const __m128 _ZW49_s = { -0.614212692f, 0.614212692f };
static const __m128 _ZW5_c = { 0.915773332f, 0.915773332f, 0.915773332f, 0.915773332f };
static const __m128 _ZW5_s = { -0.0f, 0.0f, -0.0f, 0.0f };
static const __m128 _ZW50_c = { 1.0f, 1.0f };
static const __m128 _ZW50_s = { -0.47594738f, 0.47594738f };
static const __m128 _ZW51_c = { 1.0f, 1.0f };
static const __m128 _ZW51_s = { -0.735723913f, 0.735723913f };
static const __m128 _ZW6_c = { 0.735723913f, 0.735723913f, 0.735723913f, 0.735723913f };
static const __m128 _ZW6_s = { -0.0f, 0.0f, -0.0f, 0.0f };
static const __m128 _ZW7_c = { 0.47594738f, 0.47594738f, 0.47594738f, 0.47594738f };
static const __m128 _ZW7_s = { -0.0f, 0.0f, -0.0f, 0.0f };
static const __m128 _ZW8_c = { 0.164594591f, 0.164594591f, 0.164594591f, 0.164594591f };
static const __m128 _ZW8_s = { -0.0f, 0.0f, -0.0f, 0.0f };
static const __m128 _ZW9_c = { 1.0f, 1.0f, 1.0f, 1.0f };
static const __m128 _ZW9_s = { -0.614212692f, 0.614212692f, -0.614212692f, 0.614212692f };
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

__attribute__((target("avx2,fma")))
void radix19_z_t2c_fwd_avx2_f32(
    const float *            zin,
    const float *            zin_unused,
    float       *            zout,
    float       *            zout_unused,
    const float * tw_re, const float * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im;
    float S[152];  /* half-DFT spill: function-scope, L1-hot across iterations */
    const float *twp = tw_re;
    for (size_t d = 0; d < OGs; d++) {
    size_t k = 0;
    for (; k + 4 <= count; k += 4) {
        { /* ODD PASS 1: legs -> X[0], pairs -> S[0..18] */
        const __m256 z0 = _mm256_loadu_ps(&zin[2*((size_t)0*Ls + k)]);
        const __m256 z1 = _mm256_loadu_ps(&zin[2*((size_t)1*Ls + k)]);
        const __m256 z2 = _mm256_loadu_ps(&zin[2*((size_t)2*Ls + k)]);
        const __m256 z3 = _mm256_loadu_ps(&zin[2*((size_t)3*Ls + k)]);
        const __m256 z4 = _mm256_loadu_ps(&zin[2*((size_t)4*Ls + k)]);
        const __m256 z5 = _mm256_loadu_ps(&zin[2*((size_t)5*Ls + k)]);
        const __m256 z6 = _mm256_loadu_ps(&zin[2*((size_t)6*Ls + k)]);
        const __m256 z7 = _mm256_loadu_ps(&zin[2*((size_t)7*Ls + k)]);
        const __m256 z8 = _mm256_loadu_ps(&zin[2*((size_t)8*Ls + k)]);
        const __m256 z9 = _mm256_loadu_ps(&zin[2*((size_t)9*Ls + k)]);
        const __m256 z10 = _mm256_loadu_ps(&zin[2*((size_t)10*Ls + k)]);
        const __m256 z11 = _mm256_loadu_ps(&zin[2*((size_t)11*Ls + k)]);
        const __m256 z12 = _mm256_loadu_ps(&zin[2*((size_t)12*Ls + k)]);
        const __m256 z13 = _mm256_loadu_ps(&zin[2*((size_t)13*Ls + k)]);
        const __m256 z14 = _mm256_loadu_ps(&zin[2*((size_t)14*Ls + k)]);
        const __m256 z15 = _mm256_loadu_ps(&zin[2*((size_t)15*Ls + k)]);
        const __m256 z16 = _mm256_loadu_ps(&zin[2*((size_t)16*Ls + k)]);
        const __m256 z17 = _mm256_loadu_ps(&zin[2*((size_t)17*Ls + k)]);
        const __m256 z18 = _mm256_loadu_ps(&zin[2*((size_t)18*Ls + k)]);
        const __m256 z44 = _mm256_sub_ps(z9, z10);
        const __m256 z45 = _mm256_xor_ps(_mm256_permute_ps(z44, 0xB1), _M_IM);
        const __m256 z27 = _mm256_add_ps(z9, z10);
        const __m256 z42 = _mm256_sub_ps(z8, z11);
        const __m256 z43 = _mm256_xor_ps(_mm256_permute_ps(z42, 0xB1), _M_IM);
        const __m256 z26 = _mm256_add_ps(z8, z11);
        const __m256 z40 = _mm256_sub_ps(z7, z12);
        const __m256 z41 = _mm256_xor_ps(_mm256_permute_ps(z40, 0xB1), _M_IM);
        const __m256 z25 = _mm256_add_ps(z7, z12);
        const __m256 z38 = _mm256_sub_ps(z6, z13);
        const __m256 z39 = _mm256_xor_ps(_mm256_permute_ps(z38, 0xB1), _M_IM);
        const __m256 z24 = _mm256_add_ps(z6, z13);
        const __m256 z36 = _mm256_sub_ps(z5, z14);
        const __m256 z37 = _mm256_xor_ps(_mm256_permute_ps(z36, 0xB1), _M_IM);
        const __m256 z23 = _mm256_add_ps(z5, z14);
        const __m256 z34 = _mm256_sub_ps(z4, z15);
        const __m256 z35 = _mm256_xor_ps(_mm256_permute_ps(z34, 0xB1), _M_IM);
        const __m256 z22 = _mm256_add_ps(z4, z15);
        const __m256 z32 = _mm256_sub_ps(z3, z16);
        const __m256 z33 = _mm256_xor_ps(_mm256_permute_ps(z32, 0xB1), _M_IM);
        const __m256 z21 = _mm256_add_ps(z3, z16);
        const __m256 z30 = _mm256_sub_ps(z2, z17);
        const __m256 z31 = _mm256_xor_ps(_mm256_permute_ps(z30, 0xB1), _M_IM);
        const __m256 z20 = _mm256_add_ps(z2, z17);
        const __m256 z28 = _mm256_sub_ps(z1, z18);
        const __m256 z29 = _mm256_xor_ps(_mm256_permute_ps(z28, 0xB1), _M_IM);
        const __m256 z19 = _mm256_add_ps(z1, z18);
        const __m256 z46 = _mm256_add_ps(z0, z19);
        const __m256 z47 = _mm256_add_ps(z46, z20);
        const __m256 z48 = _mm256_add_ps(z47, z21);
        const __m256 z49 = _mm256_add_ps(z48, z22);
        const __m256 z50 = _mm256_add_ps(z49, z23);
        const __m256 z51 = _mm256_add_ps(z50, z24);
        const __m256 z52 = _mm256_add_ps(z51, z25);
        const __m256 z53 = _mm256_add_ps(z52, z26);
        const __m256 z54 = _mm256_add_ps(z53, z27);
        _mm256_storeu_ps(&zout[2*((size_t)0*OLs + k)], z54);
        _mm256_storeu_ps(&S[0], z0);
        _mm256_storeu_ps(&S[8], z19);
        _mm256_storeu_ps(&S[16], z20);
        _mm256_storeu_ps(&S[24], z21);
        _mm256_storeu_ps(&S[32], z22);
        _mm256_storeu_ps(&S[40], z23);
        _mm256_storeu_ps(&S[48], z24);
        _mm256_storeu_ps(&S[56], z25);
        _mm256_storeu_ps(&S[64], z26);
        _mm256_storeu_ps(&S[72], z27);
        _mm256_storeu_ps(&S[80], z29);
        _mm256_storeu_ps(&S[88], z31);
        _mm256_storeu_ps(&S[96], z33);
        _mm256_storeu_ps(&S[104], z35);
        _mm256_storeu_ps(&S[112], z37);
        _mm256_storeu_ps(&S[120], z39);
        _mm256_storeu_ps(&S[128], z41);
        _mm256_storeu_ps(&S[136], z43);
        _mm256_storeu_ps(&S[144], z45);
        }
        { /* ODD PASS 2: output pairs m = 1..5, term loop over S[] */
        const __m256 x0 = _mm256_loadu_ps(&S[0]);
        __m256 p0 = x0;
        __m256 q0 = _mm256_set1_ps(0.0);
        __m256 p1 = x0;
        __m256 q1 = _mm256_set1_ps(0.0);
        __m256 p2 = x0;
        __m256 q2 = _mm256_set1_ps(0.0);
        __m256 p3 = x0;
        __m256 q3 = _mm256_set1_ps(0.0);
        __m256 p4 = x0;
        __m256 q4 = _mm256_set1_ps(0.0);
        for (int i = 0; i < 9; i++) {
            const __m256 sv = _mm256_loadu_ps(&S[8 * (1 + i)]);
            const __m256 rv = _mm256_loadu_ps(&S[8 * (10 + i)]);
            p0 = _mm256_fmadd_ps(_mm256_set1_ps(_ODDC_19[0][i]), sv, p0);
            q0 = _mm256_fmadd_ps(_mm256_set1_ps(_ODDS_19[0][i]), rv, q0);
            p1 = _mm256_fmadd_ps(_mm256_set1_ps(_ODDC_19[1][i]), sv, p1);
            q1 = _mm256_fmadd_ps(_mm256_set1_ps(_ODDS_19[1][i]), rv, q1);
            p2 = _mm256_fmadd_ps(_mm256_set1_ps(_ODDC_19[2][i]), sv, p2);
            q2 = _mm256_fmadd_ps(_mm256_set1_ps(_ODDS_19[2][i]), rv, q2);
            p3 = _mm256_fmadd_ps(_mm256_set1_ps(_ODDC_19[3][i]), sv, p3);
            q3 = _mm256_fmadd_ps(_mm256_set1_ps(_ODDS_19[3][i]), rv, q3);
            p4 = _mm256_fmadd_ps(_mm256_set1_ps(_ODDC_19[4][i]), sv, p4);
            q4 = _mm256_fmadd_ps(_mm256_set1_ps(_ODDS_19[4][i]), rv, q4);
        }
        const __m256 a0 = _mm256_add_ps(p0, q0);
        const __m256 b0 = _mm256_sub_ps(p0, q0);
        const __m256 oa0 = _mm256_fmaddsub_ps(a0, _mm256_set1_ps(twp[0]), _mm256_mul_ps(_mm256_set1_ps(twp[1]), _mm256_permute_ps(a0, 0xB1)));
        _mm256_storeu_ps(&zout[2*((size_t)1*OLs + k)], oa0);
        const __m256 ob0 = _mm256_fmaddsub_ps(b0, _mm256_set1_ps(twp[34]), _mm256_mul_ps(_mm256_set1_ps(twp[35]), _mm256_permute_ps(b0, 0xB1)));
        _mm256_storeu_ps(&zout[2*((size_t)18*OLs + k)], ob0);
        const __m256 a1 = _mm256_add_ps(p1, q1);
        const __m256 b1 = _mm256_sub_ps(p1, q1);
        const __m256 oa1 = _mm256_fmaddsub_ps(a1, _mm256_set1_ps(twp[2]), _mm256_mul_ps(_mm256_set1_ps(twp[3]), _mm256_permute_ps(a1, 0xB1)));
        _mm256_storeu_ps(&zout[2*((size_t)2*OLs + k)], oa1);
        const __m256 ob1 = _mm256_fmaddsub_ps(b1, _mm256_set1_ps(twp[32]), _mm256_mul_ps(_mm256_set1_ps(twp[33]), _mm256_permute_ps(b1, 0xB1)));
        _mm256_storeu_ps(&zout[2*((size_t)17*OLs + k)], ob1);
        const __m256 a2 = _mm256_add_ps(p2, q2);
        const __m256 b2 = _mm256_sub_ps(p2, q2);
        const __m256 oa2 = _mm256_fmaddsub_ps(a2, _mm256_set1_ps(twp[4]), _mm256_mul_ps(_mm256_set1_ps(twp[5]), _mm256_permute_ps(a2, 0xB1)));
        _mm256_storeu_ps(&zout[2*((size_t)3*OLs + k)], oa2);
        const __m256 ob2 = _mm256_fmaddsub_ps(b2, _mm256_set1_ps(twp[30]), _mm256_mul_ps(_mm256_set1_ps(twp[31]), _mm256_permute_ps(b2, 0xB1)));
        _mm256_storeu_ps(&zout[2*((size_t)16*OLs + k)], ob2);
        const __m256 a3 = _mm256_add_ps(p3, q3);
        const __m256 b3 = _mm256_sub_ps(p3, q3);
        const __m256 oa3 = _mm256_fmaddsub_ps(a3, _mm256_set1_ps(twp[6]), _mm256_mul_ps(_mm256_set1_ps(twp[7]), _mm256_permute_ps(a3, 0xB1)));
        _mm256_storeu_ps(&zout[2*((size_t)4*OLs + k)], oa3);
        const __m256 ob3 = _mm256_fmaddsub_ps(b3, _mm256_set1_ps(twp[28]), _mm256_mul_ps(_mm256_set1_ps(twp[29]), _mm256_permute_ps(b3, 0xB1)));
        _mm256_storeu_ps(&zout[2*((size_t)15*OLs + k)], ob3);
        const __m256 a4 = _mm256_add_ps(p4, q4);
        const __m256 b4 = _mm256_sub_ps(p4, q4);
        const __m256 oa4 = _mm256_fmaddsub_ps(a4, _mm256_set1_ps(twp[8]), _mm256_mul_ps(_mm256_set1_ps(twp[9]), _mm256_permute_ps(a4, 0xB1)));
        _mm256_storeu_ps(&zout[2*((size_t)5*OLs + k)], oa4);
        const __m256 ob4 = _mm256_fmaddsub_ps(b4, _mm256_set1_ps(twp[26]), _mm256_mul_ps(_mm256_set1_ps(twp[27]), _mm256_permute_ps(b4, 0xB1)));
        _mm256_storeu_ps(&zout[2*((size_t)14*OLs + k)], ob4);
        }
        { /* ODD PASS 2: output pairs m = 6..9, term loop over S[] */
        const __m256 x0 = _mm256_loadu_ps(&S[0]);
        __m256 p0 = x0;
        __m256 q0 = _mm256_set1_ps(0.0);
        __m256 p1 = x0;
        __m256 q1 = _mm256_set1_ps(0.0);
        __m256 p2 = x0;
        __m256 q2 = _mm256_set1_ps(0.0);
        __m256 p3 = x0;
        __m256 q3 = _mm256_set1_ps(0.0);
        for (int i = 0; i < 9; i++) {
            const __m256 sv = _mm256_loadu_ps(&S[8 * (1 + i)]);
            const __m256 rv = _mm256_loadu_ps(&S[8 * (10 + i)]);
            p0 = _mm256_fmadd_ps(_mm256_set1_ps(_ODDC_19[5][i]), sv, p0);
            q0 = _mm256_fmadd_ps(_mm256_set1_ps(_ODDS_19[5][i]), rv, q0);
            p1 = _mm256_fmadd_ps(_mm256_set1_ps(_ODDC_19[6][i]), sv, p1);
            q1 = _mm256_fmadd_ps(_mm256_set1_ps(_ODDS_19[6][i]), rv, q1);
            p2 = _mm256_fmadd_ps(_mm256_set1_ps(_ODDC_19[7][i]), sv, p2);
            q2 = _mm256_fmadd_ps(_mm256_set1_ps(_ODDS_19[7][i]), rv, q2);
            p3 = _mm256_fmadd_ps(_mm256_set1_ps(_ODDC_19[8][i]), sv, p3);
            q3 = _mm256_fmadd_ps(_mm256_set1_ps(_ODDS_19[8][i]), rv, q3);
        }
        const __m256 a0 = _mm256_add_ps(p0, q0);
        const __m256 b0 = _mm256_sub_ps(p0, q0);
        const __m256 oa0 = _mm256_fmaddsub_ps(a0, _mm256_set1_ps(twp[10]), _mm256_mul_ps(_mm256_set1_ps(twp[11]), _mm256_permute_ps(a0, 0xB1)));
        _mm256_storeu_ps(&zout[2*((size_t)6*OLs + k)], oa0);
        const __m256 ob0 = _mm256_fmaddsub_ps(b0, _mm256_set1_ps(twp[24]), _mm256_mul_ps(_mm256_set1_ps(twp[25]), _mm256_permute_ps(b0, 0xB1)));
        _mm256_storeu_ps(&zout[2*((size_t)13*OLs + k)], ob0);
        const __m256 a1 = _mm256_add_ps(p1, q1);
        const __m256 b1 = _mm256_sub_ps(p1, q1);
        const __m256 oa1 = _mm256_fmaddsub_ps(a1, _mm256_set1_ps(twp[12]), _mm256_mul_ps(_mm256_set1_ps(twp[13]), _mm256_permute_ps(a1, 0xB1)));
        _mm256_storeu_ps(&zout[2*((size_t)7*OLs + k)], oa1);
        const __m256 ob1 = _mm256_fmaddsub_ps(b1, _mm256_set1_ps(twp[22]), _mm256_mul_ps(_mm256_set1_ps(twp[23]), _mm256_permute_ps(b1, 0xB1)));
        _mm256_storeu_ps(&zout[2*((size_t)12*OLs + k)], ob1);
        const __m256 a2 = _mm256_add_ps(p2, q2);
        const __m256 b2 = _mm256_sub_ps(p2, q2);
        const __m256 oa2 = _mm256_fmaddsub_ps(a2, _mm256_set1_ps(twp[14]), _mm256_mul_ps(_mm256_set1_ps(twp[15]), _mm256_permute_ps(a2, 0xB1)));
        _mm256_storeu_ps(&zout[2*((size_t)8*OLs + k)], oa2);
        const __m256 ob2 = _mm256_fmaddsub_ps(b2, _mm256_set1_ps(twp[20]), _mm256_mul_ps(_mm256_set1_ps(twp[21]), _mm256_permute_ps(b2, 0xB1)));
        _mm256_storeu_ps(&zout[2*((size_t)11*OLs + k)], ob2);
        const __m256 a3 = _mm256_add_ps(p3, q3);
        const __m256 b3 = _mm256_sub_ps(p3, q3);
        const __m256 oa3 = _mm256_fmaddsub_ps(a3, _mm256_set1_ps(twp[16]), _mm256_mul_ps(_mm256_set1_ps(twp[17]), _mm256_permute_ps(a3, 0xB1)));
        _mm256_storeu_ps(&zout[2*((size_t)9*OLs + k)], oa3);
        const __m256 ob3 = _mm256_fmaddsub_ps(b3, _mm256_set1_ps(twp[18]), _mm256_mul_ps(_mm256_set1_ps(twp[19]), _mm256_permute_ps(b3, 0xB1)));
        _mm256_storeu_ps(&zout[2*((size_t)10*OLs + k)], ob3);
        }
    }
    if (k + 2 <= count) {  /* FP32 tail: one 128-bit pass, 2 complex */
        const __m128 z0 = _mm_loadu_ps(&zin[2*((size_t)0*Ls + k)]);
        const __m128 z1 = _mm_loadu_ps(&zin[2*((size_t)1*Ls + k)]);
        const __m128 z2 = _mm_loadu_ps(&zin[2*((size_t)2*Ls + k)]);
        const __m128 z3 = _mm_loadu_ps(&zin[2*((size_t)3*Ls + k)]);
        const __m128 z4 = _mm_loadu_ps(&zin[2*((size_t)4*Ls + k)]);
        const __m128 z5 = _mm_loadu_ps(&zin[2*((size_t)5*Ls + k)]);
        const __m128 z6 = _mm_loadu_ps(&zin[2*((size_t)6*Ls + k)]);
        const __m128 z7 = _mm_loadu_ps(&zin[2*((size_t)7*Ls + k)]);
        const __m128 z8 = _mm_loadu_ps(&zin[2*((size_t)8*Ls + k)]);
        const __m128 z9 = _mm_loadu_ps(&zin[2*((size_t)9*Ls + k)]);
        const __m128 z10 = _mm_loadu_ps(&zin[2*((size_t)10*Ls + k)]);
        const __m128 z11 = _mm_loadu_ps(&zin[2*((size_t)11*Ls + k)]);
        const __m128 z12 = _mm_loadu_ps(&zin[2*((size_t)12*Ls + k)]);
        const __m128 z13 = _mm_loadu_ps(&zin[2*((size_t)13*Ls + k)]);
        const __m128 z14 = _mm_loadu_ps(&zin[2*((size_t)14*Ls + k)]);
        const __m128 z15 = _mm_loadu_ps(&zin[2*((size_t)15*Ls + k)]);
        const __m128 z16 = _mm_loadu_ps(&zin[2*((size_t)16*Ls + k)]);
        const __m128 z17 = _mm_loadu_ps(&zin[2*((size_t)17*Ls + k)]);
        const __m128 z18 = _mm_loadu_ps(&zin[2*((size_t)18*Ls + k)]);
        const __m128 z44 = _mm_sub_ps(z9, z10);
        const __m128 z27 = _mm_add_ps(z9, z10);
        const __m128 z42 = _mm_sub_ps(z8, z11);
        const __m128 z26 = _mm_add_ps(z8, z11);
        const __m128 z40 = _mm_sub_ps(z7, z12);
        const __m128 z25 = _mm_add_ps(z7, z12);
        const __m128 z38 = _mm_sub_ps(z6, z13);
        const __m128 z24 = _mm_add_ps(z6, z13);
        const __m128 z36 = _mm_sub_ps(z5, z14);
        const __m128 z23 = _mm_add_ps(z5, z14);
        const __m128 z34 = _mm_sub_ps(z4, z15);
        const __m128 z22 = _mm_add_ps(z4, z15);
        const __m128 z32 = _mm_sub_ps(z3, z16);
        const __m128 z21 = _mm_add_ps(z3, z16);
        const __m128 z30 = _mm_sub_ps(z2, z17);
        const __m128 z20 = _mm_add_ps(z2, z17);
        const __m128 z28 = _mm_sub_ps(z1, z18);
        const __m128 z19 = _mm_add_ps(z1, z18);
        const __m128 z29 = _mm_xor_ps(_mm_permute_ps(z28, 0xB1), _M_IM_n);
        const __m128 z55 = _mm_fmadd_ps(_mm_set1_ps(0.945817232f), z19, z0);
        const __m128 z56 = _mm_mul_ps(_ZW0_c, z29);
        const __m128 z75 = _mm_fmadd_ps(_mm_set1_ps(0.789140522f), z19, z0);
        const __m128 z76 = _mm_mul_ps(_ZW1_c, z29);
        const __m128 z95 = _mm_fmadd_ps(_mm_set1_ps(0.546948135f), z19, z0);
        const __m128 z96 = _mm_mul_ps(_ZW2_c, z29);
        const __m128 z115 = _mm_fmadd_ps(_mm_set1_ps(0.245485485f), z19, z0);
        const __m128 z116 = _mm_mul_ps(_ZW3_c, z29);
        const __m128 z135 = _mm_fnmadd_ps(_mm_set1_ps(0.0825793445f), z19, z0);
        const __m128 z136 = _mm_mul_ps(_ZW4_c, z29);
        const __m128 z155 = _mm_fnmadd_ps(_mm_set1_ps(0.40169543f), z19, z0);
        const __m128 z156 = _mm_mul_ps(_ZW5_c, z29);
        const __m128 z175 = _mm_fnmadd_ps(_mm_set1_ps(0.677281559f), z19, z0);
        const __m128 z176 = _mm_mul_ps(_ZW6_c, z29);
        const __m128 z195 = _mm_fnmadd_ps(_mm_set1_ps(0.879473746f), z19, z0);
        const __m128 z196 = _mm_mul_ps(_ZW7_c, z29);
        const __m128 z215 = _mm_fnmadd_ps(_mm_set1_ps(0.986361325f), z19, z0);
        const __m128 z216 = _mm_mul_ps(_ZW8_c, z29);
        const __m128 z57 = _mm_fmadd_ps(_mm_set1_ps(0.789140522f), z20, z55);
        const __m128 z58 = _mm_fnmadd_ps(_ZW9_s, _mm_permute_ps(z30, 0xB1), z56);
        const __m128 z77 = _mm_fmadd_ps(_mm_set1_ps(0.245485485f), z20, z75);
        const __m128 z78 = _mm_fnmadd_ps(_ZW10_s, _mm_permute_ps(z30, 0xB1), z76);
        const __m128 z97 = _mm_fnmadd_ps(_mm_set1_ps(0.40169543f), z20, z95);
        const __m128 z98 = _mm_fnmadd_ps(_ZW11_s, _mm_permute_ps(z30, 0xB1), z96);
        const __m128 z117 = _mm_fnmadd_ps(_mm_set1_ps(0.879473746f), z20, z115);
        const __m128 z118 = _mm_fnmadd_ps(_ZW12_s, _mm_permute_ps(z30, 0xB1), z116);
        const __m128 z137 = _mm_fnmadd_ps(_mm_set1_ps(0.986361325f), z20, z135);
        const __m128 z138 = _mm_fmadd_ps(_ZW13_s, _mm_permute_ps(z30, 0xB1), z136);
        const __m128 z157 = _mm_fnmadd_ps(_mm_set1_ps(0.677281559f), z20, z155);
        const __m128 z158 = _mm_fmadd_ps(_ZW14_s, _mm_permute_ps(z30, 0xB1), z156);
        const __m128 z177 = _mm_fnmadd_ps(_mm_set1_ps(0.0825793445f), z20, z175);
        const __m128 z178 = _mm_fmadd_ps(_ZW15_s, _mm_permute_ps(z30, 0xB1), z176);
        const __m128 z197 = _mm_fmadd_ps(_mm_set1_ps(0.546948135f), z20, z195);
        const __m128 z198 = _mm_fmadd_ps(_ZW16_s, _mm_permute_ps(z30, 0xB1), z196);
        const __m128 z217 = _mm_fmadd_ps(_mm_set1_ps(0.945817232f), z20, z215);
        const __m128 z218 = _mm_fmadd_ps(_ZW17_s, _mm_permute_ps(z30, 0xB1), z216);
        const __m128 z46 = _mm_add_ps(z0, z19);
        const __m128 z59 = _mm_fmadd_ps(_mm_set1_ps(0.546948135f), z21, z57);
        const __m128 z60 = _mm_fnmadd_ps(_ZW18_s, _mm_permute_ps(z32, 0xB1), z58);
        const __m128 z79 = _mm_fnmadd_ps(_mm_set1_ps(0.40169543f), z21, z77);
        const __m128 z80 = _mm_fnmadd_ps(_ZW11_s, _mm_permute_ps(z32, 0xB1), z78);
        const __m128 z99 = _mm_fnmadd_ps(_mm_set1_ps(0.986361325f), z21, z97);
        const __m128 z100 = _mm_fnmadd_ps(_ZW19_s, _mm_permute_ps(z32, 0xB1), z98);
        const __m128 z119 = _mm_fnmadd_ps(_mm_set1_ps(0.677281559f), z21, z117);
        const __m128 z120 = _mm_fmadd_ps(_ZW14_s, _mm_permute_ps(z32, 0xB1), z118);
        const __m128 z139 = _mm_fmadd_ps(_mm_set1_ps(0.245485485f), z21, z137);
        const __m128 z140 = _mm_fmadd_ps(_ZW20_s, _mm_permute_ps(z32, 0xB1), z138);
        const __m128 z159 = _mm_fmadd_ps(_mm_set1_ps(0.945817232f), z21, z157);
        const __m128 z160 = _mm_fmadd_ps(_ZW17_s, _mm_permute_ps(z32, 0xB1), z158);
        const __m128 z179 = _mm_fmadd_ps(_mm_set1_ps(0.789140522f), z21, z177);
        const __m128 z180 = _mm_fnmadd_ps(_ZW9_s, _mm_permute_ps(z32, 0xB1), z178);
        const __m128 z199 = _mm_fnmadd_ps(_mm_set1_ps(0.0825793445f), z21, z197);
        const __m128 z200 = _mm_fnmadd_ps(_ZW15_s, _mm_permute_ps(z32, 0xB1), z198);
        const __m128 z219 = _mm_fnmadd_ps(_mm_set1_ps(0.879473746f), z21, z217);
        const __m128 z220 = _mm_fnmadd_ps(_ZW12_s, _mm_permute_ps(z32, 0xB1), z218);
        const __m128 z47 = _mm_add_ps(z46, z20);
        const __m128 z61 = _mm_fmadd_ps(_mm_set1_ps(0.245485485f), z22, z59);
        const __m128 z62 = _mm_fnmadd_ps(_ZW10_s, _mm_permute_ps(z34, 0xB1), z60);
        const __m128 z81 = _mm_fnmadd_ps(_mm_set1_ps(0.879473746f), z22, z79);
        const __m128 z82 = _mm_fnmadd_ps(_ZW12_s, _mm_permute_ps(z34, 0xB1), z80);
        const __m128 z101 = _mm_fnmadd_ps(_mm_set1_ps(0.677281559f), z22, z99);
        const __m128 z102 = _mm_fmadd_ps(_ZW14_s, _mm_permute_ps(z34, 0xB1), z100);
        const __m128 z121 = _mm_fmadd_ps(_mm_set1_ps(0.546948135f), z22, z119);
        const __m128 z122 = _mm_fmadd_ps(_ZW16_s, _mm_permute_ps(z34, 0xB1), z120);
        const __m128 z141 = _mm_fmadd_ps(_mm_set1_ps(0.945817232f), z22, z139);
        const __m128 z142 = _mm_fnmadd_ps(_ZW21_s, _mm_permute_ps(z34, 0xB1), z140);
        const __m128 z161 = _mm_fnmadd_ps(_mm_set1_ps(0.0825793445f), z22, z159);
        const __m128 z162 = _mm_fnmadd_ps(_ZW15_s, _mm_permute_ps(z34, 0xB1), z160);
        const __m128 z181 = _mm_fnmadd_ps(_mm_set1_ps(0.986361325f), z22, z179);
        const __m128 z182 = _mm_fnmadd_ps(_ZW19_s, _mm_permute_ps(z34, 0xB1), z180);
        const __m128 z201 = _mm_fnmadd_ps(_mm_set1_ps(0.40169543f), z22, z199);
        const __m128 z202 = _mm_fmadd_ps(_ZW22_s, _mm_permute_ps(z34, 0xB1), z200);
        const __m128 z221 = _mm_fmadd_ps(_mm_set1_ps(0.789140522f), z22, z219);
        const __m128 z222 = _mm_fmadd_ps(_ZW23_s, _mm_permute_ps(z34, 0xB1), z220);
        const __m128 z48 = _mm_add_ps(z47, z21);
        const __m128 z63 = _mm_fnmadd_ps(_mm_set1_ps(0.0825793445f), z23, z61);
        const __m128 z64 = _mm_fnmadd_ps(_ZW15_s, _mm_permute_ps(z36, 0xB1), z62);
        const __m128 z83 = _mm_fnmadd_ps(_mm_set1_ps(0.986361325f), z23, z81);
        const __m128 z84 = _mm_fmadd_ps(_ZW13_s, _mm_permute_ps(z36, 0xB1), z82);
        const __m128 z103 = _mm_fmadd_ps(_mm_set1_ps(0.245485485f), z23, z101);
        const __m128 z104 = _mm_fmadd_ps(_ZW20_s, _mm_permute_ps(z36, 0xB1), z102);
        const __m128 z123 = _mm_fmadd_ps(_mm_set1_ps(0.945817232f), z23, z121);
        const __m128 z124 = _mm_fnmadd_ps(_ZW21_s, _mm_permute_ps(z36, 0xB1), z122);
        const __m128 z143 = _mm_fnmadd_ps(_mm_set1_ps(0.40169543f), z23, z141);
        const __m128 z144 = _mm_fnmadd_ps(_ZW11_s, _mm_permute_ps(z36, 0xB1), z142);
        const __m128 z163 = _mm_fnmadd_ps(_mm_set1_ps(0.879473746f), z23, z161);
        const __m128 z164 = _mm_fmadd_ps(_ZW24_s, _mm_permute_ps(z36, 0xB1), z162);
        const __m128 z183 = _mm_fmadd_ps(_mm_set1_ps(0.546948135f), z23, z181);
        const __m128 z184 = _mm_fmadd_ps(_ZW16_s, _mm_permute_ps(z36, 0xB1), z182);
        const __m128 z203 = _mm_fmadd_ps(_mm_set1_ps(0.789140522f), z23, z201);
        const __m128 z204 = _mm_fnmadd_ps(_ZW9_s, _mm_permute_ps(z36, 0xB1), z202);
        const __m128 z223 = _mm_fnmadd_ps(_mm_set1_ps(0.677281559f), z23, z221);
        const __m128 z224 = _mm_fnmadd_ps(_ZW25_s, _mm_permute_ps(z36, 0xB1), z222);
        const __m128 z49 = _mm_add_ps(z48, z22);
        const __m128 z65 = _mm_fnmadd_ps(_mm_set1_ps(0.40169543f), z24, z63);
        const __m128 z66 = _mm_fnmadd_ps(_ZW11_s, _mm_permute_ps(z38, 0xB1), z64);
        const __m128 z85 = _mm_fnmadd_ps(_mm_set1_ps(0.677281559f), z24, z83);
        const __m128 z86 = _mm_fmadd_ps(_ZW14_s, _mm_permute_ps(z38, 0xB1), z84);
        const __m128 z105 = _mm_fmadd_ps(_mm_set1_ps(0.945817232f), z24, z103);
        const __m128 z106 = _mm_fmadd_ps(_ZW17_s, _mm_permute_ps(z38, 0xB1), z104);
        const __m128 z125 = _mm_fnmadd_ps(_mm_set1_ps(0.0825793445f), z24, z123);
        const __m128 z126 = _mm_fnmadd_ps(_ZW15_s, _mm_permute_ps(z38, 0xB1), z124);
        const __m128 z145 = _mm_fnmadd_ps(_mm_set1_ps(0.879473746f), z24, z143);
        const __m128 z146 = _mm_fmadd_ps(_ZW24_s, _mm_permute_ps(z38, 0xB1), z144);
        const __m128 z165 = _mm_fmadd_ps(_mm_set1_ps(0.789140522f), z24, z163);
        const __m128 z166 = _mm_fmadd_ps(_ZW23_s, _mm_permute_ps(z38, 0xB1), z164);
        const __m128 z185 = _mm_fmadd_ps(_mm_set1_ps(0.245485485f), z24, z183);
        const __m128 z186 = _mm_fnmadd_ps(_ZW10_s, _mm_permute_ps(z38, 0xB1), z184);
        const __m128 z205 = _mm_fnmadd_ps(_mm_set1_ps(0.986361325f), z24, z203);
        const __m128 z206 = _mm_fmadd_ps(_ZW13_s, _mm_permute_ps(z38, 0xB1), z204);
        const __m128 z225 = _mm_fmadd_ps(_mm_set1_ps(0.546948135f), z24, z223);
        const __m128 z226 = _mm_fmadd_ps(_ZW16_s, _mm_permute_ps(z38, 0xB1), z224);
        const __m128 z50 = _mm_add_ps(z49, z23);
        const __m128 z67 = _mm_fnmadd_ps(_mm_set1_ps(0.677281559f), z25, z65);
        const __m128 z68 = _mm_fnmadd_ps(_ZW25_s, _mm_permute_ps(z40, 0xB1), z66);
        const __m128 z87 = _mm_fnmadd_ps(_mm_set1_ps(0.0825793445f), z25, z85);
        const __m128 z88 = _mm_fmadd_ps(_ZW15_s, _mm_permute_ps(z40, 0xB1), z86);
        const __m128 z107 = _mm_fmadd_ps(_mm_set1_ps(0.789140522f), z25, z105);
        const __m128 z108 = _mm_fnmadd_ps(_ZW9_s, _mm_permute_ps(z40, 0xB1), z106);
        const __m128 z127 = _mm_fnmadd_ps(_mm_set1_ps(0.986361325f), z25, z125);
        const __m128 z128 = _mm_fnmadd_ps(_ZW19_s, _mm_permute_ps(z40, 0xB1), z126);
        const __m128 z147 = _mm_fmadd_ps(_mm_set1_ps(0.546948135f), z25, z145);
        const __m128 z148 = _mm_fmadd_ps(_ZW16_s, _mm_permute_ps(z40, 0xB1), z146);
        const __m128 z167 = _mm_fmadd_ps(_mm_set1_ps(0.245485485f), z25, z165);
        const __m128 z168 = _mm_fnmadd_ps(_ZW10_s, _mm_permute_ps(z40, 0xB1), z166);
        const __m128 z187 = _mm_fnmadd_ps(_mm_set1_ps(0.879473746f), z25, z185);
        const __m128 z188 = _mm_fmadd_ps(_ZW24_s, _mm_permute_ps(z40, 0xB1), z186);
        const __m128 z207 = _mm_fmadd_ps(_mm_set1_ps(0.945817232f), z25, z205);
        const __m128 z208 = _mm_fmadd_ps(_ZW17_s, _mm_permute_ps(z40, 0xB1), z206);
        const __m128 z227 = _mm_fnmadd_ps(_mm_set1_ps(0.40169543f), z25, z225);
        const __m128 z228 = _mm_fnmadd_ps(_ZW11_s, _mm_permute_ps(z40, 0xB1), z226);
        const __m128 z51 = _mm_add_ps(z50, z24);
        const __m128 z69 = _mm_fnmadd_ps(_mm_set1_ps(0.879473746f), z26, z67);
        const __m128 z70 = _mm_fnmadd_ps(_ZW12_s, _mm_permute_ps(z42, 0xB1), z68);
        const __m128 z89 = _mm_fmadd_ps(_mm_set1_ps(0.546948135f), z26, z87);
        const __m128 z90 = _mm_fmadd_ps(_ZW16_s, _mm_permute_ps(z42, 0xB1), z88);
        const __m128 z109 = _mm_fnmadd_ps(_mm_set1_ps(0.0825793445f), z26, z107);
        const __m128 z110 = _mm_fnmadd_ps(_ZW15_s, _mm_permute_ps(z42, 0xB1), z108);
        const __m128 z129 = _mm_fnmadd_ps(_mm_set1_ps(0.40169543f), z26, z127);
        const __m128 z130 = _mm_fmadd_ps(_ZW22_s, _mm_permute_ps(z42, 0xB1), z128);
        const __m128 z149 = _mm_fmadd_ps(_mm_set1_ps(0.789140522f), z26, z147);
        const __m128 z150 = _mm_fnmadd_ps(_ZW9_s, _mm_permute_ps(z42, 0xB1), z148);
        const __m128 z169 = _mm_fnmadd_ps(_mm_set1_ps(0.986361325f), z26, z167);
        const __m128 z170 = _mm_fmadd_ps(_ZW13_s, _mm_permute_ps(z42, 0xB1), z168);
        const __m128 z189 = _mm_fmadd_ps(_mm_set1_ps(0.945817232f), z26, z187);
        const __m128 z190 = _mm_fmadd_ps(_ZW17_s, _mm_permute_ps(z42, 0xB1), z188);
        const __m128 z209 = _mm_fnmadd_ps(_mm_set1_ps(0.677281559f), z26, z207);
        const __m128 z210 = _mm_fnmadd_ps(_ZW25_s, _mm_permute_ps(z42, 0xB1), z208);
        const __m128 z229 = _mm_fmadd_ps(_mm_set1_ps(0.245485485f), z26, z227);
        const __m128 z230 = _mm_fmadd_ps(_ZW20_s, _mm_permute_ps(z42, 0xB1), z228);
        const __m128 z52 = _mm_add_ps(z51, z25);
        const __m128 z71 = _mm_fnmadd_ps(_mm_set1_ps(0.986361325f), z27, z69);
        const __m128 z72 = _mm_fnmadd_ps(_ZW19_s, _mm_permute_ps(z44, 0xB1), z70);
        const __m128 z91 = _mm_fmadd_ps(_mm_set1_ps(0.945817232f), z27, z89);
        const __m128 z92 = _mm_fmadd_ps(_ZW17_s, _mm_permute_ps(z44, 0xB1), z90);
        const __m128 z111 = _mm_fnmadd_ps(_mm_set1_ps(0.879473746f), z27, z109);
        const __m128 z112 = _mm_fnmadd_ps(_ZW12_s, _mm_permute_ps(z44, 0xB1), z110);
        const __m128 z131 = _mm_fmadd_ps(_mm_set1_ps(0.789140522f), z27, z129);
        const __m128 z132 = _mm_fmadd_ps(_ZW23_s, _mm_permute_ps(z44, 0xB1), z130);
        const __m128 z151 = _mm_fnmadd_ps(_mm_set1_ps(0.677281559f), z27, z149);
        const __m128 z152 = _mm_fnmadd_ps(_ZW25_s, _mm_permute_ps(z44, 0xB1), z150);
        const __m128 z171 = _mm_fmadd_ps(_mm_set1_ps(0.546948135f), z27, z169);
        const __m128 z172 = _mm_fmadd_ps(_ZW16_s, _mm_permute_ps(z44, 0xB1), z170);
        const __m128 z191 = _mm_fnmadd_ps(_mm_set1_ps(0.40169543f), z27, z189);
        const __m128 z192 = _mm_fnmadd_ps(_ZW11_s, _mm_permute_ps(z44, 0xB1), z190);
        const __m128 z211 = _mm_fmadd_ps(_mm_set1_ps(0.245485485f), z27, z209);
        const __m128 z212 = _mm_fmadd_ps(_ZW20_s, _mm_permute_ps(z44, 0xB1), z210);
        const __m128 z231 = _mm_fnmadd_ps(_mm_set1_ps(0.0825793445f), z27, z229);
        const __m128 z232 = _mm_fnmadd_ps(_ZW15_s, _mm_permute_ps(z44, 0xB1), z230);
        const __m128 z53 = _mm_add_ps(z52, z26);
        const __m128 z54 = _mm_add_ps(z53, z27);
        const __m128 z73 = _mm_sub_ps(z71, z72);
        const __m128 z252 = _mm_fmaddsub_ps(z73, _mm_set1_ps(twp[34]), _mm_mul_ps(_mm_set1_ps(twp[35]), _mm_permute_ps(z73, 0xB1)));
        const __m128 z74 = _mm_add_ps(z71, z72);
        const __m128 z235 = _mm_fmaddsub_ps(z74, _mm_set1_ps(twp[0]), _mm_mul_ps(_mm_set1_ps(twp[1]), _mm_permute_ps(z74, 0xB1)));
        const __m128 z93 = _mm_sub_ps(z91, z92);
        const __m128 z251 = _mm_fmaddsub_ps(z93, _mm_set1_ps(twp[32]), _mm_mul_ps(_mm_set1_ps(twp[33]), _mm_permute_ps(z93, 0xB1)));
        const __m128 z94 = _mm_add_ps(z91, z92);
        const __m128 z236 = _mm_fmaddsub_ps(z94, _mm_set1_ps(twp[2]), _mm_mul_ps(_mm_set1_ps(twp[3]), _mm_permute_ps(z94, 0xB1)));
        const __m128 z113 = _mm_sub_ps(z111, z112);
        const __m128 z250 = _mm_fmaddsub_ps(z113, _mm_set1_ps(twp[30]), _mm_mul_ps(_mm_set1_ps(twp[31]), _mm_permute_ps(z113, 0xB1)));
        const __m128 z114 = _mm_add_ps(z111, z112);
        const __m128 z237 = _mm_fmaddsub_ps(z114, _mm_set1_ps(twp[4]), _mm_mul_ps(_mm_set1_ps(twp[5]), _mm_permute_ps(z114, 0xB1)));
        const __m128 z133 = _mm_sub_ps(z131, z132);
        const __m128 z249 = _mm_fmaddsub_ps(z133, _mm_set1_ps(twp[28]), _mm_mul_ps(_mm_set1_ps(twp[29]), _mm_permute_ps(z133, 0xB1)));
        const __m128 z134 = _mm_add_ps(z131, z132);
        const __m128 z238 = _mm_fmaddsub_ps(z134, _mm_set1_ps(twp[6]), _mm_mul_ps(_mm_set1_ps(twp[7]), _mm_permute_ps(z134, 0xB1)));
        const __m128 z153 = _mm_sub_ps(z151, z152);
        const __m128 z248 = _mm_fmaddsub_ps(z153, _mm_set1_ps(twp[26]), _mm_mul_ps(_mm_set1_ps(twp[27]), _mm_permute_ps(z153, 0xB1)));
        const __m128 z154 = _mm_add_ps(z151, z152);
        const __m128 z239 = _mm_fmaddsub_ps(z154, _mm_set1_ps(twp[8]), _mm_mul_ps(_mm_set1_ps(twp[9]), _mm_permute_ps(z154, 0xB1)));
        const __m128 z173 = _mm_sub_ps(z171, z172);
        const __m128 z247 = _mm_fmaddsub_ps(z173, _mm_set1_ps(twp[24]), _mm_mul_ps(_mm_set1_ps(twp[25]), _mm_permute_ps(z173, 0xB1)));
        const __m128 z174 = _mm_add_ps(z171, z172);
        const __m128 z240 = _mm_fmaddsub_ps(z174, _mm_set1_ps(twp[10]), _mm_mul_ps(_mm_set1_ps(twp[11]), _mm_permute_ps(z174, 0xB1)));
        const __m128 z193 = _mm_sub_ps(z191, z192);
        const __m128 z246 = _mm_fmaddsub_ps(z193, _mm_set1_ps(twp[22]), _mm_mul_ps(_mm_set1_ps(twp[23]), _mm_permute_ps(z193, 0xB1)));
        const __m128 z194 = _mm_add_ps(z191, z192);
        const __m128 z241 = _mm_fmaddsub_ps(z194, _mm_set1_ps(twp[12]), _mm_mul_ps(_mm_set1_ps(twp[13]), _mm_permute_ps(z194, 0xB1)));
        const __m128 z213 = _mm_sub_ps(z211, z212);
        const __m128 z245 = _mm_fmaddsub_ps(z213, _mm_set1_ps(twp[20]), _mm_mul_ps(_mm_set1_ps(twp[21]), _mm_permute_ps(z213, 0xB1)));
        const __m128 z214 = _mm_add_ps(z211, z212);
        const __m128 z242 = _mm_fmaddsub_ps(z214, _mm_set1_ps(twp[14]), _mm_mul_ps(_mm_set1_ps(twp[15]), _mm_permute_ps(z214, 0xB1)));
        const __m128 z233 = _mm_sub_ps(z231, z232);
        const __m128 z244 = _mm_fmaddsub_ps(z233, _mm_set1_ps(twp[18]), _mm_mul_ps(_mm_set1_ps(twp[19]), _mm_permute_ps(z233, 0xB1)));
        const __m128 z234 = _mm_add_ps(z231, z232);
        const __m128 z243 = _mm_fmaddsub_ps(z234, _mm_set1_ps(twp[16]), _mm_mul_ps(_mm_set1_ps(twp[17]), _mm_permute_ps(z234, 0xB1)));
        _mm_storeu_ps(&zout[2*((size_t)0*OLs + k)], z54);
        _mm_storeu_ps(&zout[2*((size_t)1*OLs + k)], z235);
        _mm_storeu_ps(&zout[2*((size_t)2*OLs + k)], z236);
        _mm_storeu_ps(&zout[2*((size_t)3*OLs + k)], z237);
        _mm_storeu_ps(&zout[2*((size_t)4*OLs + k)], z238);
        _mm_storeu_ps(&zout[2*((size_t)5*OLs + k)], z239);
        _mm_storeu_ps(&zout[2*((size_t)6*OLs + k)], z240);
        _mm_storeu_ps(&zout[2*((size_t)7*OLs + k)], z241);
        _mm_storeu_ps(&zout[2*((size_t)8*OLs + k)], z242);
        _mm_storeu_ps(&zout[2*((size_t)9*OLs + k)], z243);
        _mm_storeu_ps(&zout[2*((size_t)10*OLs + k)], z244);
        _mm_storeu_ps(&zout[2*((size_t)11*OLs + k)], z245);
        _mm_storeu_ps(&zout[2*((size_t)12*OLs + k)], z246);
        _mm_storeu_ps(&zout[2*((size_t)13*OLs + k)], z247);
        _mm_storeu_ps(&zout[2*((size_t)14*OLs + k)], z248);
        _mm_storeu_ps(&zout[2*((size_t)15*OLs + k)], z249);
        _mm_storeu_ps(&zout[2*((size_t)16*OLs + k)], z250);
        _mm_storeu_ps(&zout[2*((size_t)17*OLs + k)], z251);
        _mm_storeu_ps(&zout[2*((size_t)18*OLs + k)], z252);
        k += 2;
    }
    if (k < count) {  /* FP32 tail: one 64-bit pass, the last complex */
        const __m128 z0 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)0*Ls + k)]));
        const __m128 z1 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)1*Ls + k)]));
        const __m128 z2 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)2*Ls + k)]));
        const __m128 z3 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)3*Ls + k)]));
        const __m128 z4 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)4*Ls + k)]));
        const __m128 z5 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)5*Ls + k)]));
        const __m128 z6 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)6*Ls + k)]));
        const __m128 z7 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)7*Ls + k)]));
        const __m128 z8 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)8*Ls + k)]));
        const __m128 z9 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)9*Ls + k)]));
        const __m128 z10 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)10*Ls + k)]));
        const __m128 z11 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)11*Ls + k)]));
        const __m128 z12 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)12*Ls + k)]));
        const __m128 z13 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)13*Ls + k)]));
        const __m128 z14 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)14*Ls + k)]));
        const __m128 z15 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)15*Ls + k)]));
        const __m128 z16 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)16*Ls + k)]));
        const __m128 z17 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)17*Ls + k)]));
        const __m128 z18 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)18*Ls + k)]));
        const __m128 z44 = _mm_sub_ps(z9, z10);
        const __m128 z27 = _mm_add_ps(z9, z10);
        const __m128 z42 = _mm_sub_ps(z8, z11);
        const __m128 z26 = _mm_add_ps(z8, z11);
        const __m128 z40 = _mm_sub_ps(z7, z12);
        const __m128 z25 = _mm_add_ps(z7, z12);
        const __m128 z38 = _mm_sub_ps(z6, z13);
        const __m128 z24 = _mm_add_ps(z6, z13);
        const __m128 z36 = _mm_sub_ps(z5, z14);
        const __m128 z23 = _mm_add_ps(z5, z14);
        const __m128 z34 = _mm_sub_ps(z4, z15);
        const __m128 z22 = _mm_add_ps(z4, z15);
        const __m128 z32 = _mm_sub_ps(z3, z16);
        const __m128 z21 = _mm_add_ps(z3, z16);
        const __m128 z30 = _mm_sub_ps(z2, z17);
        const __m128 z20 = _mm_add_ps(z2, z17);
        const __m128 z28 = _mm_sub_ps(z1, z18);
        const __m128 z19 = _mm_add_ps(z1, z18);
        const __m128 z29 = _mm_xor_ps(_mm_permute_ps(z28, 0xB1), _M_IM_n);
        const __m128 z55 = _mm_fmadd_ps(_mm_set1_ps(0.945817232f), z19, z0);
        const __m128 z56 = _mm_mul_ps(_ZW26_c, z29);
        const __m128 z75 = _mm_fmadd_ps(_mm_set1_ps(0.789140522f), z19, z0);
        const __m128 z76 = _mm_mul_ps(_ZW27_c, z29);
        const __m128 z95 = _mm_fmadd_ps(_mm_set1_ps(0.546948135f), z19, z0);
        const __m128 z96 = _mm_mul_ps(_ZW28_c, z29);
        const __m128 z115 = _mm_fmadd_ps(_mm_set1_ps(0.245485485f), z19, z0);
        const __m128 z116 = _mm_mul_ps(_ZW29_c, z29);
        const __m128 z135 = _mm_fnmadd_ps(_mm_set1_ps(0.0825793445f), z19, z0);
        const __m128 z136 = _mm_mul_ps(_ZW30_c, z29);
        const __m128 z155 = _mm_fnmadd_ps(_mm_set1_ps(0.40169543f), z19, z0);
        const __m128 z156 = _mm_mul_ps(_ZW31_c, z29);
        const __m128 z175 = _mm_fnmadd_ps(_mm_set1_ps(0.677281559f), z19, z0);
        const __m128 z176 = _mm_mul_ps(_ZW32_c, z29);
        const __m128 z195 = _mm_fnmadd_ps(_mm_set1_ps(0.879473746f), z19, z0);
        const __m128 z196 = _mm_mul_ps(_ZW33_c, z29);
        const __m128 z215 = _mm_fnmadd_ps(_mm_set1_ps(0.986361325f), z19, z0);
        const __m128 z216 = _mm_mul_ps(_ZW34_c, z29);
        const __m128 z57 = _mm_fmadd_ps(_mm_set1_ps(0.789140522f), z20, z55);
        const __m128 z58 = _mm_fnmadd_ps(_ZW35_s, _mm_permute_ps(z30, 0xB1), z56);
        const __m128 z77 = _mm_fmadd_ps(_mm_set1_ps(0.245485485f), z20, z75);
        const __m128 z78 = _mm_fnmadd_ps(_ZW36_s, _mm_permute_ps(z30, 0xB1), z76);
        const __m128 z97 = _mm_fnmadd_ps(_mm_set1_ps(0.40169543f), z20, z95);
        const __m128 z98 = _mm_fnmadd_ps(_ZW37_s, _mm_permute_ps(z30, 0xB1), z96);
        const __m128 z117 = _mm_fnmadd_ps(_mm_set1_ps(0.879473746f), z20, z115);
        const __m128 z118 = _mm_fnmadd_ps(_ZW38_s, _mm_permute_ps(z30, 0xB1), z116);
        const __m128 z137 = _mm_fnmadd_ps(_mm_set1_ps(0.986361325f), z20, z135);
        const __m128 z138 = _mm_fmadd_ps(_ZW39_s, _mm_permute_ps(z30, 0xB1), z136);
        const __m128 z157 = _mm_fnmadd_ps(_mm_set1_ps(0.677281559f), z20, z155);
        const __m128 z158 = _mm_fmadd_ps(_ZW40_s, _mm_permute_ps(z30, 0xB1), z156);
        const __m128 z177 = _mm_fnmadd_ps(_mm_set1_ps(0.0825793445f), z20, z175);
        const __m128 z178 = _mm_fmadd_ps(_ZW41_s, _mm_permute_ps(z30, 0xB1), z176);
        const __m128 z197 = _mm_fmadd_ps(_mm_set1_ps(0.546948135f), z20, z195);
        const __m128 z198 = _mm_fmadd_ps(_ZW42_s, _mm_permute_ps(z30, 0xB1), z196);
        const __m128 z217 = _mm_fmadd_ps(_mm_set1_ps(0.945817232f), z20, z215);
        const __m128 z218 = _mm_fmadd_ps(_ZW43_s, _mm_permute_ps(z30, 0xB1), z216);
        const __m128 z46 = _mm_add_ps(z0, z19);
        const __m128 z59 = _mm_fmadd_ps(_mm_set1_ps(0.546948135f), z21, z57);
        const __m128 z60 = _mm_fnmadd_ps(_ZW44_s, _mm_permute_ps(z32, 0xB1), z58);
        const __m128 z79 = _mm_fnmadd_ps(_mm_set1_ps(0.40169543f), z21, z77);
        const __m128 z80 = _mm_fnmadd_ps(_ZW37_s, _mm_permute_ps(z32, 0xB1), z78);
        const __m128 z99 = _mm_fnmadd_ps(_mm_set1_ps(0.986361325f), z21, z97);
        const __m128 z100 = _mm_fnmadd_ps(_ZW45_s, _mm_permute_ps(z32, 0xB1), z98);
        const __m128 z119 = _mm_fnmadd_ps(_mm_set1_ps(0.677281559f), z21, z117);
        const __m128 z120 = _mm_fmadd_ps(_ZW40_s, _mm_permute_ps(z32, 0xB1), z118);
        const __m128 z139 = _mm_fmadd_ps(_mm_set1_ps(0.245485485f), z21, z137);
        const __m128 z140 = _mm_fmadd_ps(_ZW46_s, _mm_permute_ps(z32, 0xB1), z138);
        const __m128 z159 = _mm_fmadd_ps(_mm_set1_ps(0.945817232f), z21, z157);
        const __m128 z160 = _mm_fmadd_ps(_ZW43_s, _mm_permute_ps(z32, 0xB1), z158);
        const __m128 z179 = _mm_fmadd_ps(_mm_set1_ps(0.789140522f), z21, z177);
        const __m128 z180 = _mm_fnmadd_ps(_ZW35_s, _mm_permute_ps(z32, 0xB1), z178);
        const __m128 z199 = _mm_fnmadd_ps(_mm_set1_ps(0.0825793445f), z21, z197);
        const __m128 z200 = _mm_fnmadd_ps(_ZW41_s, _mm_permute_ps(z32, 0xB1), z198);
        const __m128 z219 = _mm_fnmadd_ps(_mm_set1_ps(0.879473746f), z21, z217);
        const __m128 z220 = _mm_fnmadd_ps(_ZW38_s, _mm_permute_ps(z32, 0xB1), z218);
        const __m128 z47 = _mm_add_ps(z46, z20);
        const __m128 z61 = _mm_fmadd_ps(_mm_set1_ps(0.245485485f), z22, z59);
        const __m128 z62 = _mm_fnmadd_ps(_ZW36_s, _mm_permute_ps(z34, 0xB1), z60);
        const __m128 z81 = _mm_fnmadd_ps(_mm_set1_ps(0.879473746f), z22, z79);
        const __m128 z82 = _mm_fnmadd_ps(_ZW38_s, _mm_permute_ps(z34, 0xB1), z80);
        const __m128 z101 = _mm_fnmadd_ps(_mm_set1_ps(0.677281559f), z22, z99);
        const __m128 z102 = _mm_fmadd_ps(_ZW40_s, _mm_permute_ps(z34, 0xB1), z100);
        const __m128 z121 = _mm_fmadd_ps(_mm_set1_ps(0.546948135f), z22, z119);
        const __m128 z122 = _mm_fmadd_ps(_ZW42_s, _mm_permute_ps(z34, 0xB1), z120);
        const __m128 z141 = _mm_fmadd_ps(_mm_set1_ps(0.945817232f), z22, z139);
        const __m128 z142 = _mm_fnmadd_ps(_ZW47_s, _mm_permute_ps(z34, 0xB1), z140);
        const __m128 z161 = _mm_fnmadd_ps(_mm_set1_ps(0.0825793445f), z22, z159);
        const __m128 z162 = _mm_fnmadd_ps(_ZW41_s, _mm_permute_ps(z34, 0xB1), z160);
        const __m128 z181 = _mm_fnmadd_ps(_mm_set1_ps(0.986361325f), z22, z179);
        const __m128 z182 = _mm_fnmadd_ps(_ZW45_s, _mm_permute_ps(z34, 0xB1), z180);
        const __m128 z201 = _mm_fnmadd_ps(_mm_set1_ps(0.40169543f), z22, z199);
        const __m128 z202 = _mm_fmadd_ps(_ZW48_s, _mm_permute_ps(z34, 0xB1), z200);
        const __m128 z221 = _mm_fmadd_ps(_mm_set1_ps(0.789140522f), z22, z219);
        const __m128 z222 = _mm_fmadd_ps(_ZW49_s, _mm_permute_ps(z34, 0xB1), z220);
        const __m128 z48 = _mm_add_ps(z47, z21);
        const __m128 z63 = _mm_fnmadd_ps(_mm_set1_ps(0.0825793445f), z23, z61);
        const __m128 z64 = _mm_fnmadd_ps(_ZW41_s, _mm_permute_ps(z36, 0xB1), z62);
        const __m128 z83 = _mm_fnmadd_ps(_mm_set1_ps(0.986361325f), z23, z81);
        const __m128 z84 = _mm_fmadd_ps(_ZW39_s, _mm_permute_ps(z36, 0xB1), z82);
        const __m128 z103 = _mm_fmadd_ps(_mm_set1_ps(0.245485485f), z23, z101);
        const __m128 z104 = _mm_fmadd_ps(_ZW46_s, _mm_permute_ps(z36, 0xB1), z102);
        const __m128 z123 = _mm_fmadd_ps(_mm_set1_ps(0.945817232f), z23, z121);
        const __m128 z124 = _mm_fnmadd_ps(_ZW47_s, _mm_permute_ps(z36, 0xB1), z122);
        const __m128 z143 = _mm_fnmadd_ps(_mm_set1_ps(0.40169543f), z23, z141);
        const __m128 z144 = _mm_fnmadd_ps(_ZW37_s, _mm_permute_ps(z36, 0xB1), z142);
        const __m128 z163 = _mm_fnmadd_ps(_mm_set1_ps(0.879473746f), z23, z161);
        const __m128 z164 = _mm_fmadd_ps(_ZW50_s, _mm_permute_ps(z36, 0xB1), z162);
        const __m128 z183 = _mm_fmadd_ps(_mm_set1_ps(0.546948135f), z23, z181);
        const __m128 z184 = _mm_fmadd_ps(_ZW42_s, _mm_permute_ps(z36, 0xB1), z182);
        const __m128 z203 = _mm_fmadd_ps(_mm_set1_ps(0.789140522f), z23, z201);
        const __m128 z204 = _mm_fnmadd_ps(_ZW35_s, _mm_permute_ps(z36, 0xB1), z202);
        const __m128 z223 = _mm_fnmadd_ps(_mm_set1_ps(0.677281559f), z23, z221);
        const __m128 z224 = _mm_fnmadd_ps(_ZW51_s, _mm_permute_ps(z36, 0xB1), z222);
        const __m128 z49 = _mm_add_ps(z48, z22);
        const __m128 z65 = _mm_fnmadd_ps(_mm_set1_ps(0.40169543f), z24, z63);
        const __m128 z66 = _mm_fnmadd_ps(_ZW37_s, _mm_permute_ps(z38, 0xB1), z64);
        const __m128 z85 = _mm_fnmadd_ps(_mm_set1_ps(0.677281559f), z24, z83);
        const __m128 z86 = _mm_fmadd_ps(_ZW40_s, _mm_permute_ps(z38, 0xB1), z84);
        const __m128 z105 = _mm_fmadd_ps(_mm_set1_ps(0.945817232f), z24, z103);
        const __m128 z106 = _mm_fmadd_ps(_ZW43_s, _mm_permute_ps(z38, 0xB1), z104);
        const __m128 z125 = _mm_fnmadd_ps(_mm_set1_ps(0.0825793445f), z24, z123);
        const __m128 z126 = _mm_fnmadd_ps(_ZW41_s, _mm_permute_ps(z38, 0xB1), z124);
        const __m128 z145 = _mm_fnmadd_ps(_mm_set1_ps(0.879473746f), z24, z143);
        const __m128 z146 = _mm_fmadd_ps(_ZW50_s, _mm_permute_ps(z38, 0xB1), z144);
        const __m128 z165 = _mm_fmadd_ps(_mm_set1_ps(0.789140522f), z24, z163);
        const __m128 z166 = _mm_fmadd_ps(_ZW49_s, _mm_permute_ps(z38, 0xB1), z164);
        const __m128 z185 = _mm_fmadd_ps(_mm_set1_ps(0.245485485f), z24, z183);
        const __m128 z186 = _mm_fnmadd_ps(_ZW36_s, _mm_permute_ps(z38, 0xB1), z184);
        const __m128 z205 = _mm_fnmadd_ps(_mm_set1_ps(0.986361325f), z24, z203);
        const __m128 z206 = _mm_fmadd_ps(_ZW39_s, _mm_permute_ps(z38, 0xB1), z204);
        const __m128 z225 = _mm_fmadd_ps(_mm_set1_ps(0.546948135f), z24, z223);
        const __m128 z226 = _mm_fmadd_ps(_ZW42_s, _mm_permute_ps(z38, 0xB1), z224);
        const __m128 z50 = _mm_add_ps(z49, z23);
        const __m128 z67 = _mm_fnmadd_ps(_mm_set1_ps(0.677281559f), z25, z65);
        const __m128 z68 = _mm_fnmadd_ps(_ZW51_s, _mm_permute_ps(z40, 0xB1), z66);
        const __m128 z87 = _mm_fnmadd_ps(_mm_set1_ps(0.0825793445f), z25, z85);
        const __m128 z88 = _mm_fmadd_ps(_ZW41_s, _mm_permute_ps(z40, 0xB1), z86);
        const __m128 z107 = _mm_fmadd_ps(_mm_set1_ps(0.789140522f), z25, z105);
        const __m128 z108 = _mm_fnmadd_ps(_ZW35_s, _mm_permute_ps(z40, 0xB1), z106);
        const __m128 z127 = _mm_fnmadd_ps(_mm_set1_ps(0.986361325f), z25, z125);
        const __m128 z128 = _mm_fnmadd_ps(_ZW45_s, _mm_permute_ps(z40, 0xB1), z126);
        const __m128 z147 = _mm_fmadd_ps(_mm_set1_ps(0.546948135f), z25, z145);
        const __m128 z148 = _mm_fmadd_ps(_ZW42_s, _mm_permute_ps(z40, 0xB1), z146);
        const __m128 z167 = _mm_fmadd_ps(_mm_set1_ps(0.245485485f), z25, z165);
        const __m128 z168 = _mm_fnmadd_ps(_ZW36_s, _mm_permute_ps(z40, 0xB1), z166);
        const __m128 z187 = _mm_fnmadd_ps(_mm_set1_ps(0.879473746f), z25, z185);
        const __m128 z188 = _mm_fmadd_ps(_ZW50_s, _mm_permute_ps(z40, 0xB1), z186);
        const __m128 z207 = _mm_fmadd_ps(_mm_set1_ps(0.945817232f), z25, z205);
        const __m128 z208 = _mm_fmadd_ps(_ZW43_s, _mm_permute_ps(z40, 0xB1), z206);
        const __m128 z227 = _mm_fnmadd_ps(_mm_set1_ps(0.40169543f), z25, z225);
        const __m128 z228 = _mm_fnmadd_ps(_ZW37_s, _mm_permute_ps(z40, 0xB1), z226);
        const __m128 z51 = _mm_add_ps(z50, z24);
        const __m128 z69 = _mm_fnmadd_ps(_mm_set1_ps(0.879473746f), z26, z67);
        const __m128 z70 = _mm_fnmadd_ps(_ZW38_s, _mm_permute_ps(z42, 0xB1), z68);
        const __m128 z89 = _mm_fmadd_ps(_mm_set1_ps(0.546948135f), z26, z87);
        const __m128 z90 = _mm_fmadd_ps(_ZW42_s, _mm_permute_ps(z42, 0xB1), z88);
        const __m128 z109 = _mm_fnmadd_ps(_mm_set1_ps(0.0825793445f), z26, z107);
        const __m128 z110 = _mm_fnmadd_ps(_ZW41_s, _mm_permute_ps(z42, 0xB1), z108);
        const __m128 z129 = _mm_fnmadd_ps(_mm_set1_ps(0.40169543f), z26, z127);
        const __m128 z130 = _mm_fmadd_ps(_ZW48_s, _mm_permute_ps(z42, 0xB1), z128);
        const __m128 z149 = _mm_fmadd_ps(_mm_set1_ps(0.789140522f), z26, z147);
        const __m128 z150 = _mm_fnmadd_ps(_ZW35_s, _mm_permute_ps(z42, 0xB1), z148);
        const __m128 z169 = _mm_fnmadd_ps(_mm_set1_ps(0.986361325f), z26, z167);
        const __m128 z170 = _mm_fmadd_ps(_ZW39_s, _mm_permute_ps(z42, 0xB1), z168);
        const __m128 z189 = _mm_fmadd_ps(_mm_set1_ps(0.945817232f), z26, z187);
        const __m128 z190 = _mm_fmadd_ps(_ZW43_s, _mm_permute_ps(z42, 0xB1), z188);
        const __m128 z209 = _mm_fnmadd_ps(_mm_set1_ps(0.677281559f), z26, z207);
        const __m128 z210 = _mm_fnmadd_ps(_ZW51_s, _mm_permute_ps(z42, 0xB1), z208);
        const __m128 z229 = _mm_fmadd_ps(_mm_set1_ps(0.245485485f), z26, z227);
        const __m128 z230 = _mm_fmadd_ps(_ZW46_s, _mm_permute_ps(z42, 0xB1), z228);
        const __m128 z52 = _mm_add_ps(z51, z25);
        const __m128 z71 = _mm_fnmadd_ps(_mm_set1_ps(0.986361325f), z27, z69);
        const __m128 z72 = _mm_fnmadd_ps(_ZW45_s, _mm_permute_ps(z44, 0xB1), z70);
        const __m128 z91 = _mm_fmadd_ps(_mm_set1_ps(0.945817232f), z27, z89);
        const __m128 z92 = _mm_fmadd_ps(_ZW43_s, _mm_permute_ps(z44, 0xB1), z90);
        const __m128 z111 = _mm_fnmadd_ps(_mm_set1_ps(0.879473746f), z27, z109);
        const __m128 z112 = _mm_fnmadd_ps(_ZW38_s, _mm_permute_ps(z44, 0xB1), z110);
        const __m128 z131 = _mm_fmadd_ps(_mm_set1_ps(0.789140522f), z27, z129);
        const __m128 z132 = _mm_fmadd_ps(_ZW49_s, _mm_permute_ps(z44, 0xB1), z130);
        const __m128 z151 = _mm_fnmadd_ps(_mm_set1_ps(0.677281559f), z27, z149);
        const __m128 z152 = _mm_fnmadd_ps(_ZW51_s, _mm_permute_ps(z44, 0xB1), z150);
        const __m128 z171 = _mm_fmadd_ps(_mm_set1_ps(0.546948135f), z27, z169);
        const __m128 z172 = _mm_fmadd_ps(_ZW42_s, _mm_permute_ps(z44, 0xB1), z170);
        const __m128 z191 = _mm_fnmadd_ps(_mm_set1_ps(0.40169543f), z27, z189);
        const __m128 z192 = _mm_fnmadd_ps(_ZW37_s, _mm_permute_ps(z44, 0xB1), z190);
        const __m128 z211 = _mm_fmadd_ps(_mm_set1_ps(0.245485485f), z27, z209);
        const __m128 z212 = _mm_fmadd_ps(_ZW46_s, _mm_permute_ps(z44, 0xB1), z210);
        const __m128 z231 = _mm_fnmadd_ps(_mm_set1_ps(0.0825793445f), z27, z229);
        const __m128 z232 = _mm_fnmadd_ps(_ZW41_s, _mm_permute_ps(z44, 0xB1), z230);
        const __m128 z53 = _mm_add_ps(z52, z26);
        const __m128 z54 = _mm_add_ps(z53, z27);
        const __m128 z73 = _mm_sub_ps(z71, z72);
        const __m128 z252 = _mm_fmaddsub_ps(z73, _mm_set1_ps(twp[34]), _mm_mul_ps(_mm_set1_ps(twp[35]), _mm_permute_ps(z73, 0xB1)));
        const __m128 z74 = _mm_add_ps(z71, z72);
        const __m128 z235 = _mm_fmaddsub_ps(z74, _mm_set1_ps(twp[0]), _mm_mul_ps(_mm_set1_ps(twp[1]), _mm_permute_ps(z74, 0xB1)));
        const __m128 z93 = _mm_sub_ps(z91, z92);
        const __m128 z251 = _mm_fmaddsub_ps(z93, _mm_set1_ps(twp[32]), _mm_mul_ps(_mm_set1_ps(twp[33]), _mm_permute_ps(z93, 0xB1)));
        const __m128 z94 = _mm_add_ps(z91, z92);
        const __m128 z236 = _mm_fmaddsub_ps(z94, _mm_set1_ps(twp[2]), _mm_mul_ps(_mm_set1_ps(twp[3]), _mm_permute_ps(z94, 0xB1)));
        const __m128 z113 = _mm_sub_ps(z111, z112);
        const __m128 z250 = _mm_fmaddsub_ps(z113, _mm_set1_ps(twp[30]), _mm_mul_ps(_mm_set1_ps(twp[31]), _mm_permute_ps(z113, 0xB1)));
        const __m128 z114 = _mm_add_ps(z111, z112);
        const __m128 z237 = _mm_fmaddsub_ps(z114, _mm_set1_ps(twp[4]), _mm_mul_ps(_mm_set1_ps(twp[5]), _mm_permute_ps(z114, 0xB1)));
        const __m128 z133 = _mm_sub_ps(z131, z132);
        const __m128 z249 = _mm_fmaddsub_ps(z133, _mm_set1_ps(twp[28]), _mm_mul_ps(_mm_set1_ps(twp[29]), _mm_permute_ps(z133, 0xB1)));
        const __m128 z134 = _mm_add_ps(z131, z132);
        const __m128 z238 = _mm_fmaddsub_ps(z134, _mm_set1_ps(twp[6]), _mm_mul_ps(_mm_set1_ps(twp[7]), _mm_permute_ps(z134, 0xB1)));
        const __m128 z153 = _mm_sub_ps(z151, z152);
        const __m128 z248 = _mm_fmaddsub_ps(z153, _mm_set1_ps(twp[26]), _mm_mul_ps(_mm_set1_ps(twp[27]), _mm_permute_ps(z153, 0xB1)));
        const __m128 z154 = _mm_add_ps(z151, z152);
        const __m128 z239 = _mm_fmaddsub_ps(z154, _mm_set1_ps(twp[8]), _mm_mul_ps(_mm_set1_ps(twp[9]), _mm_permute_ps(z154, 0xB1)));
        const __m128 z173 = _mm_sub_ps(z171, z172);
        const __m128 z247 = _mm_fmaddsub_ps(z173, _mm_set1_ps(twp[24]), _mm_mul_ps(_mm_set1_ps(twp[25]), _mm_permute_ps(z173, 0xB1)));
        const __m128 z174 = _mm_add_ps(z171, z172);
        const __m128 z240 = _mm_fmaddsub_ps(z174, _mm_set1_ps(twp[10]), _mm_mul_ps(_mm_set1_ps(twp[11]), _mm_permute_ps(z174, 0xB1)));
        const __m128 z193 = _mm_sub_ps(z191, z192);
        const __m128 z246 = _mm_fmaddsub_ps(z193, _mm_set1_ps(twp[22]), _mm_mul_ps(_mm_set1_ps(twp[23]), _mm_permute_ps(z193, 0xB1)));
        const __m128 z194 = _mm_add_ps(z191, z192);
        const __m128 z241 = _mm_fmaddsub_ps(z194, _mm_set1_ps(twp[12]), _mm_mul_ps(_mm_set1_ps(twp[13]), _mm_permute_ps(z194, 0xB1)));
        const __m128 z213 = _mm_sub_ps(z211, z212);
        const __m128 z245 = _mm_fmaddsub_ps(z213, _mm_set1_ps(twp[20]), _mm_mul_ps(_mm_set1_ps(twp[21]), _mm_permute_ps(z213, 0xB1)));
        const __m128 z214 = _mm_add_ps(z211, z212);
        const __m128 z242 = _mm_fmaddsub_ps(z214, _mm_set1_ps(twp[14]), _mm_mul_ps(_mm_set1_ps(twp[15]), _mm_permute_ps(z214, 0xB1)));
        const __m128 z233 = _mm_sub_ps(z231, z232);
        const __m128 z244 = _mm_fmaddsub_ps(z233, _mm_set1_ps(twp[18]), _mm_mul_ps(_mm_set1_ps(twp[19]), _mm_permute_ps(z233, 0xB1)));
        const __m128 z234 = _mm_add_ps(z231, z232);
        const __m128 z243 = _mm_fmaddsub_ps(z234, _mm_set1_ps(twp[16]), _mm_mul_ps(_mm_set1_ps(twp[17]), _mm_permute_ps(z234, 0xB1)));
        _mm_storel_pi((__m64 *)&zout[2*((size_t)0*OLs + k)], z54);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)1*OLs + k)], z235);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)2*OLs + k)], z236);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)3*OLs + k)], z237);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)4*OLs + k)], z238);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)5*OLs + k)], z239);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)6*OLs + k)], z240);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)7*OLs + k)], z241);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)8*OLs + k)], z242);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)9*OLs + k)], z243);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)10*OLs + k)], z244);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)11*OLs + k)], z245);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)12*OLs + k)], z246);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)13*OLs + k)], z247);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)14*OLs + k)], z248);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)15*OLs + k)], z249);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)16*OLs + k)], z250);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)17*OLs + k)], z251);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)18*OLs + k)], z252);
    }
    twp += 36;
    zin += 2 * Gs;
    zout += 2 * Gs;
    }
}
