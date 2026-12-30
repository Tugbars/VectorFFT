/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix19_z_t2c_bwd_avx512_f32 - one backward stage of radix 19, in place, with one twiddle for
 * each leg and group.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   One call is one stage, in place, over OGs groups that stand Gs apart. For group d the 19 legs
 *   start at zin + 2*(l*Ls + d*Gs), l = 0..18, and `count` is the number of adjacent columns of a
 *   group. Leg l, for l = 1..18, is multiplied by its twiddle, and then the backward DFT of the
 *   legs is taken. Output p goes to the place of leg p. The backward DFT is not normalized. A
 *   column chain of a 2D plan passes the digits of its stage as the groups, with Gs the distance
 *   between two rows; the flat chain passes its blocks.
 *   tw_re holds, for each group d and each leg 1..18, one record [c, s] of two floats: the
 *   twiddle c + i s, which the kernel broadcasts to all the columns. The caller builds the table,
 *   conjugated, and runs the stages of a chain in reverse. tw_im is not used.
 *   Any count of at least 1, for each group. The main loop takes 8 columns for each iteration;
 *   what it leaves: 1 to 7 columns in one masked 512-bit pass.
 *   The odd transform is taken in passes. Pass 1 forms the sums and the differences of the pairs
 *   of legs l and 19 - l, stores output 0, and parks the pairs in the array S[] on the stack. The
 *   later passes each take a block of 6 pairs of outputs p and 19 - p and read the parked values
 *   back. So the kernel holds about 12 values at once, where a body of one pass opens the sums of
 *   all 19 outputs together.
 *
 * Figures, one iteration of the main loop: 8 columns
 *   register width         512 bits (zmm): 16 floats in a register, 32 registers
 *   arithmetic             108: 45 add/sub, 18 mul, 36 fused multiply-add, 9 sign flips
 *   shuffles               27
 *   loads / stores         25 / 38, and 54 broadcasts of a scalar
 *   values alive at once   20 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   gen_radix.exe 19 --cil-t2c --cil-bwd --isa avx512_f32 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m512 _M_RE = { -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f };  /* negate re lanes: x*(+i) */
static const __m512 _ZW0_c = { 0.324699461f, 0.324699461f, 0.324699461f, 0.324699461f, 0.324699461f, 0.324699461f, 0.324699461f, 0.324699461f, 0.324699461f, 0.324699461f, 0.324699461f, 0.324699461f, 0.324699461f, 0.324699461f, 0.324699461f, 0.324699461f };
static const __m512 _ZW0_s = { -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f };
static const __m512 _ZW1_c = { 0.614212692f, 0.614212692f, 0.614212692f, 0.614212692f, 0.614212692f, 0.614212692f, 0.614212692f, 0.614212692f, 0.614212692f, 0.614212692f, 0.614212692f, 0.614212692f, 0.614212692f, 0.614212692f, 0.614212692f, 0.614212692f };
static const __m512 _ZW1_s = { -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f };
static const __m512 _ZW10_c = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW10_s = { -0.969400287f, 0.969400287f, -0.969400287f, 0.969400287f, -0.969400287f, 0.969400287f, -0.969400287f, 0.969400287f, -0.969400287f, 0.969400287f, -0.969400287f, 0.969400287f, -0.969400287f, 0.969400287f, -0.969400287f, 0.969400287f };
static const __m512 _ZW11_c = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW11_s = { -0.915773332f, 0.915773332f, -0.915773332f, 0.915773332f, -0.915773332f, 0.915773332f, -0.915773332f, 0.915773332f, -0.915773332f, 0.915773332f, -0.915773332f, 0.915773332f, -0.915773332f, 0.915773332f, -0.915773332f, 0.915773332f };
static const __m512 _ZW12_c = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW12_s = { -0.47594738f, 0.47594738f, -0.47594738f, 0.47594738f, -0.47594738f, 0.47594738f, -0.47594738f, 0.47594738f, -0.47594738f, 0.47594738f, -0.47594738f, 0.47594738f, -0.47594738f, 0.47594738f, -0.47594738f, 0.47594738f };
static const __m512 _ZW13_c = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW13_s = { -0.164594591f, 0.164594591f, -0.164594591f, 0.164594591f, -0.164594591f, 0.164594591f, -0.164594591f, 0.164594591f, -0.164594591f, 0.164594591f, -0.164594591f, 0.164594591f, -0.164594591f, 0.164594591f, -0.164594591f, 0.164594591f };
static const __m512 _ZW14_c = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW14_s = { -0.735723913f, 0.735723913f, -0.735723913f, 0.735723913f, -0.735723913f, 0.735723913f, -0.735723913f, 0.735723913f, -0.735723913f, 0.735723913f, -0.735723913f, 0.735723913f, -0.735723913f, 0.735723913f, -0.735723913f, 0.735723913f };
static const __m512 _ZW15_c = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW15_s = { -0.996584475f, 0.996584475f, -0.996584475f, 0.996584475f, -0.996584475f, 0.996584475f, -0.996584475f, 0.996584475f, -0.996584475f, 0.996584475f, -0.996584475f, 0.996584475f, -0.996584475f, 0.996584475f, -0.996584475f, 0.996584475f };
static const __m512 _ZW16_c = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW16_s = { -0.837166488f, 0.837166488f, -0.837166488f, 0.837166488f, -0.837166488f, 0.837166488f, -0.837166488f, 0.837166488f, -0.837166488f, 0.837166488f, -0.837166488f, 0.837166488f, -0.837166488f, 0.837166488f, -0.837166488f, 0.837166488f };
static const __m512 _ZW17_c = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW17_s = { -0.324699461f, 0.324699461f, -0.324699461f, 0.324699461f, -0.324699461f, 0.324699461f, -0.324699461f, 0.324699461f, -0.324699461f, 0.324699461f, -0.324699461f, 0.324699461f, -0.324699461f, 0.324699461f, -0.324699461f, 0.324699461f };
static const __m512 _ZW18_c = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW18_s = { -0.837166488f, 0.837166488f, -0.837166488f, 0.837166488f, -0.837166488f, 0.837166488f, -0.837166488f, 0.837166488f, -0.837166488f, 0.837166488f, -0.837166488f, 0.837166488f, -0.837166488f, 0.837166488f, -0.837166488f, 0.837166488f };
static const __m512 _ZW19_c = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW19_s = { -0.164594591f, 0.164594591f, -0.164594591f, 0.164594591f, -0.164594591f, 0.164594591f, -0.164594591f, 0.164594591f, -0.164594591f, 0.164594591f, -0.164594591f, 0.164594591f, -0.164594591f, 0.164594591f, -0.164594591f, 0.164594591f };
static const __m512 _ZW2_c = { 0.837166488f, 0.837166488f, 0.837166488f, 0.837166488f, 0.837166488f, 0.837166488f, 0.837166488f, 0.837166488f, 0.837166488f, 0.837166488f, 0.837166488f, 0.837166488f, 0.837166488f, 0.837166488f, 0.837166488f, 0.837166488f };
static const __m512 _ZW2_s = { -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f };
static const __m512 _ZW20_c = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW20_s = { -0.969400287f, 0.969400287f, -0.969400287f, 0.969400287f, -0.969400287f, 0.969400287f, -0.969400287f, 0.969400287f, -0.969400287f, 0.969400287f, -0.969400287f, 0.969400287f, -0.969400287f, 0.969400287f, -0.969400287f, 0.969400287f };
static const __m512 _ZW21_c = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW21_s = { -0.324699461f, 0.324699461f, -0.324699461f, 0.324699461f, -0.324699461f, 0.324699461f, -0.324699461f, 0.324699461f, -0.324699461f, 0.324699461f, -0.324699461f, 0.324699461f, -0.324699461f, 0.324699461f, -0.324699461f, 0.324699461f };
static const __m512 _ZW22_c = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW22_s = { -0.915773332f, 0.915773332f, -0.915773332f, 0.915773332f, -0.915773332f, 0.915773332f, -0.915773332f, 0.915773332f, -0.915773332f, 0.915773332f, -0.915773332f, 0.915773332f, -0.915773332f, 0.915773332f, -0.915773332f, 0.915773332f };
static const __m512 _ZW23_c = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW23_s = { -0.614212692f, 0.614212692f, -0.614212692f, 0.614212692f, -0.614212692f, 0.614212692f, -0.614212692f, 0.614212692f, -0.614212692f, 0.614212692f, -0.614212692f, 0.614212692f, -0.614212692f, 0.614212692f, -0.614212692f, 0.614212692f };
static const __m512 _ZW24_c = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW24_s = { -0.47594738f, 0.47594738f, -0.47594738f, 0.47594738f, -0.47594738f, 0.47594738f, -0.47594738f, 0.47594738f, -0.47594738f, 0.47594738f, -0.47594738f, 0.47594738f, -0.47594738f, 0.47594738f, -0.47594738f, 0.47594738f };
static const __m512 _ZW25_c = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW25_s = { -0.735723913f, 0.735723913f, -0.735723913f, 0.735723913f, -0.735723913f, 0.735723913f, -0.735723913f, 0.735723913f, -0.735723913f, 0.735723913f, -0.735723913f, 0.735723913f, -0.735723913f, 0.735723913f, -0.735723913f, 0.735723913f };
static const __m512 _ZW3_c = { 0.969400287f, 0.969400287f, 0.969400287f, 0.969400287f, 0.969400287f, 0.969400287f, 0.969400287f, 0.969400287f, 0.969400287f, 0.969400287f, 0.969400287f, 0.969400287f, 0.969400287f, 0.969400287f, 0.969400287f, 0.969400287f };
static const __m512 _ZW3_s = { -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f };
static const __m512 _ZW4_c = { 0.996584475f, 0.996584475f, 0.996584475f, 0.996584475f, 0.996584475f, 0.996584475f, 0.996584475f, 0.996584475f, 0.996584475f, 0.996584475f, 0.996584475f, 0.996584475f, 0.996584475f, 0.996584475f, 0.996584475f, 0.996584475f };
static const __m512 _ZW4_s = { -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f };
static const __m512 _ZW5_c = { 0.915773332f, 0.915773332f, 0.915773332f, 0.915773332f, 0.915773332f, 0.915773332f, 0.915773332f, 0.915773332f, 0.915773332f, 0.915773332f, 0.915773332f, 0.915773332f, 0.915773332f, 0.915773332f, 0.915773332f, 0.915773332f };
static const __m512 _ZW5_s = { -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f };
static const __m512 _ZW6_c = { 0.735723913f, 0.735723913f, 0.735723913f, 0.735723913f, 0.735723913f, 0.735723913f, 0.735723913f, 0.735723913f, 0.735723913f, 0.735723913f, 0.735723913f, 0.735723913f, 0.735723913f, 0.735723913f, 0.735723913f, 0.735723913f };
static const __m512 _ZW6_s = { -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f };
static const __m512 _ZW7_c = { 0.47594738f, 0.47594738f, 0.47594738f, 0.47594738f, 0.47594738f, 0.47594738f, 0.47594738f, 0.47594738f, 0.47594738f, 0.47594738f, 0.47594738f, 0.47594738f, 0.47594738f, 0.47594738f, 0.47594738f, 0.47594738f };
static const __m512 _ZW7_s = { -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f };
static const __m512 _ZW8_c = { 0.164594591f, 0.164594591f, 0.164594591f, 0.164594591f, 0.164594591f, 0.164594591f, 0.164594591f, 0.164594591f, 0.164594591f, 0.164594591f, 0.164594591f, 0.164594591f, 0.164594591f, 0.164594591f, 0.164594591f, 0.164594591f };
static const __m512 _ZW8_s = { -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f };
static const __m512 _ZW9_c = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW9_s = { -0.614212692f, 0.614212692f, -0.614212692f, 0.614212692f, -0.614212692f, 0.614212692f, -0.614212692f, 0.614212692f, -0.614212692f, 0.614212692f, -0.614212692f, 0.614212692f, -0.614212692f, 0.614212692f, -0.614212692f, 0.614212692f };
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

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix19_z_t2c_bwd_avx512_f32(
    const float *            zin,
    const float *            zin_unused,
    float       *            zout,
    float       *            zout_unused,
    const float * tw_re, const float * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im;
    float S[304];  /* half-DFT spill: function-scope, L1-hot across iterations */
    const float *twp = tw_re;
    for (size_t d = 0; d < OGs; d++) {
    size_t k = 0;
    for (; k + 8 <= count; k += 8) {
        { /* ODD PASS 1: legs -> X[0], pairs -> S[0..18] */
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
        const __m512 z13 = _mm512_loadu_ps(&zin[2*((size_t)13*Ls + k)]);
        const __m512 z14 = _mm512_loadu_ps(&zin[2*((size_t)14*Ls + k)]);
        const __m512 z15 = _mm512_loadu_ps(&zin[2*((size_t)15*Ls + k)]);
        const __m512 z16 = _mm512_loadu_ps(&zin[2*((size_t)16*Ls + k)]);
        const __m512 z17 = _mm512_loadu_ps(&zin[2*((size_t)17*Ls + k)]);
        const __m512 z18 = _mm512_loadu_ps(&zin[2*((size_t)18*Ls + k)]);
        const __m512 z19 = _mm512_fmaddsub_ps(z1, _mm512_set1_ps(twp[0]), _mm512_mul_ps(_mm512_set1_ps(twp[1]), _mm512_permute_ps(z1, 0xB1)));
        const __m512 z20 = _mm512_fmaddsub_ps(z2, _mm512_set1_ps(twp[2]), _mm512_mul_ps(_mm512_set1_ps(twp[3]), _mm512_permute_ps(z2, 0xB1)));
        const __m512 z21 = _mm512_fmaddsub_ps(z3, _mm512_set1_ps(twp[4]), _mm512_mul_ps(_mm512_set1_ps(twp[5]), _mm512_permute_ps(z3, 0xB1)));
        const __m512 z22 = _mm512_fmaddsub_ps(z4, _mm512_set1_ps(twp[6]), _mm512_mul_ps(_mm512_set1_ps(twp[7]), _mm512_permute_ps(z4, 0xB1)));
        const __m512 z23 = _mm512_fmaddsub_ps(z5, _mm512_set1_ps(twp[8]), _mm512_mul_ps(_mm512_set1_ps(twp[9]), _mm512_permute_ps(z5, 0xB1)));
        const __m512 z24 = _mm512_fmaddsub_ps(z6, _mm512_set1_ps(twp[10]), _mm512_mul_ps(_mm512_set1_ps(twp[11]), _mm512_permute_ps(z6, 0xB1)));
        const __m512 z25 = _mm512_fmaddsub_ps(z7, _mm512_set1_ps(twp[12]), _mm512_mul_ps(_mm512_set1_ps(twp[13]), _mm512_permute_ps(z7, 0xB1)));
        const __m512 z26 = _mm512_fmaddsub_ps(z8, _mm512_set1_ps(twp[14]), _mm512_mul_ps(_mm512_set1_ps(twp[15]), _mm512_permute_ps(z8, 0xB1)));
        const __m512 z27 = _mm512_fmaddsub_ps(z9, _mm512_set1_ps(twp[16]), _mm512_mul_ps(_mm512_set1_ps(twp[17]), _mm512_permute_ps(z9, 0xB1)));
        const __m512 z28 = _mm512_fmaddsub_ps(z10, _mm512_set1_ps(twp[18]), _mm512_mul_ps(_mm512_set1_ps(twp[19]), _mm512_permute_ps(z10, 0xB1)));
        const __m512 z62 = _mm512_sub_ps(z27, z28);
        const __m512 z63 = _mm512_xor_ps(_mm512_permute_ps(z62, 0xB1), _M_RE);
        const __m512 z45 = _mm512_add_ps(z27, z28);
        const __m512 z29 = _mm512_fmaddsub_ps(z11, _mm512_set1_ps(twp[20]), _mm512_mul_ps(_mm512_set1_ps(twp[21]), _mm512_permute_ps(z11, 0xB1)));
        const __m512 z60 = _mm512_sub_ps(z26, z29);
        const __m512 z61 = _mm512_xor_ps(_mm512_permute_ps(z60, 0xB1), _M_RE);
        const __m512 z44 = _mm512_add_ps(z26, z29);
        const __m512 z30 = _mm512_fmaddsub_ps(z12, _mm512_set1_ps(twp[22]), _mm512_mul_ps(_mm512_set1_ps(twp[23]), _mm512_permute_ps(z12, 0xB1)));
        const __m512 z58 = _mm512_sub_ps(z25, z30);
        const __m512 z59 = _mm512_xor_ps(_mm512_permute_ps(z58, 0xB1), _M_RE);
        const __m512 z43 = _mm512_add_ps(z25, z30);
        const __m512 z31 = _mm512_fmaddsub_ps(z13, _mm512_set1_ps(twp[24]), _mm512_mul_ps(_mm512_set1_ps(twp[25]), _mm512_permute_ps(z13, 0xB1)));
        const __m512 z56 = _mm512_sub_ps(z24, z31);
        const __m512 z57 = _mm512_xor_ps(_mm512_permute_ps(z56, 0xB1), _M_RE);
        const __m512 z42 = _mm512_add_ps(z24, z31);
        const __m512 z32 = _mm512_fmaddsub_ps(z14, _mm512_set1_ps(twp[26]), _mm512_mul_ps(_mm512_set1_ps(twp[27]), _mm512_permute_ps(z14, 0xB1)));
        const __m512 z54 = _mm512_sub_ps(z23, z32);
        const __m512 z55 = _mm512_xor_ps(_mm512_permute_ps(z54, 0xB1), _M_RE);
        const __m512 z41 = _mm512_add_ps(z23, z32);
        const __m512 z33 = _mm512_fmaddsub_ps(z15, _mm512_set1_ps(twp[28]), _mm512_mul_ps(_mm512_set1_ps(twp[29]), _mm512_permute_ps(z15, 0xB1)));
        const __m512 z52 = _mm512_sub_ps(z22, z33);
        const __m512 z53 = _mm512_xor_ps(_mm512_permute_ps(z52, 0xB1), _M_RE);
        const __m512 z40 = _mm512_add_ps(z22, z33);
        const __m512 z34 = _mm512_fmaddsub_ps(z16, _mm512_set1_ps(twp[30]), _mm512_mul_ps(_mm512_set1_ps(twp[31]), _mm512_permute_ps(z16, 0xB1)));
        const __m512 z50 = _mm512_sub_ps(z21, z34);
        const __m512 z51 = _mm512_xor_ps(_mm512_permute_ps(z50, 0xB1), _M_RE);
        const __m512 z39 = _mm512_add_ps(z21, z34);
        const __m512 z35 = _mm512_fmaddsub_ps(z17, _mm512_set1_ps(twp[32]), _mm512_mul_ps(_mm512_set1_ps(twp[33]), _mm512_permute_ps(z17, 0xB1)));
        const __m512 z48 = _mm512_sub_ps(z20, z35);
        const __m512 z49 = _mm512_xor_ps(_mm512_permute_ps(z48, 0xB1), _M_RE);
        const __m512 z38 = _mm512_add_ps(z20, z35);
        const __m512 z36 = _mm512_fmaddsub_ps(z18, _mm512_set1_ps(twp[34]), _mm512_mul_ps(_mm512_set1_ps(twp[35]), _mm512_permute_ps(z18, 0xB1)));
        const __m512 z46 = _mm512_sub_ps(z19, z36);
        const __m512 z47 = _mm512_xor_ps(_mm512_permute_ps(z46, 0xB1), _M_RE);
        const __m512 z37 = _mm512_add_ps(z19, z36);
        const __m512 z64 = _mm512_add_ps(z0, z37);
        const __m512 z65 = _mm512_add_ps(z64, z38);
        const __m512 z66 = _mm512_add_ps(z65, z39);
        const __m512 z67 = _mm512_add_ps(z66, z40);
        const __m512 z68 = _mm512_add_ps(z67, z41);
        const __m512 z69 = _mm512_add_ps(z68, z42);
        const __m512 z70 = _mm512_add_ps(z69, z43);
        const __m512 z71 = _mm512_add_ps(z70, z44);
        const __m512 z72 = _mm512_add_ps(z71, z45);
        _mm512_storeu_ps(&zout[2*((size_t)0*OLs + k)], z72);
        _mm512_storeu_ps(&S[0], z0);
        _mm512_storeu_ps(&S[16], z37);
        _mm512_storeu_ps(&S[32], z38);
        _mm512_storeu_ps(&S[48], z39);
        _mm512_storeu_ps(&S[64], z40);
        _mm512_storeu_ps(&S[80], z41);
        _mm512_storeu_ps(&S[96], z42);
        _mm512_storeu_ps(&S[112], z43);
        _mm512_storeu_ps(&S[128], z44);
        _mm512_storeu_ps(&S[144], z45);
        _mm512_storeu_ps(&S[160], z47);
        _mm512_storeu_ps(&S[176], z49);
        _mm512_storeu_ps(&S[192], z51);
        _mm512_storeu_ps(&S[208], z53);
        _mm512_storeu_ps(&S[224], z55);
        _mm512_storeu_ps(&S[240], z57);
        _mm512_storeu_ps(&S[256], z59);
        _mm512_storeu_ps(&S[272], z61);
        _mm512_storeu_ps(&S[288], z63);
        }
        { /* ODD PASS 2: output pairs m = 1..5, term loop over S[] */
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
        for (int i = 0; i < 9; i++) {
            const __m512 sv = _mm512_loadu_ps(&S[16 * (1 + i)]);
            const __m512 rv = _mm512_loadu_ps(&S[16 * (10 + i)]);
            p0 = _mm512_fmadd_ps(_mm512_set1_ps(_ODDC_19[0][i]), sv, p0);
            q0 = _mm512_fmadd_ps(_mm512_set1_ps(_ODDS_19[0][i]), rv, q0);
            p1 = _mm512_fmadd_ps(_mm512_set1_ps(_ODDC_19[1][i]), sv, p1);
            q1 = _mm512_fmadd_ps(_mm512_set1_ps(_ODDS_19[1][i]), rv, q1);
            p2 = _mm512_fmadd_ps(_mm512_set1_ps(_ODDC_19[2][i]), sv, p2);
            q2 = _mm512_fmadd_ps(_mm512_set1_ps(_ODDS_19[2][i]), rv, q2);
            p3 = _mm512_fmadd_ps(_mm512_set1_ps(_ODDC_19[3][i]), sv, p3);
            q3 = _mm512_fmadd_ps(_mm512_set1_ps(_ODDS_19[3][i]), rv, q3);
            p4 = _mm512_fmadd_ps(_mm512_set1_ps(_ODDC_19[4][i]), sv, p4);
            q4 = _mm512_fmadd_ps(_mm512_set1_ps(_ODDS_19[4][i]), rv, q4);
        }
        const __m512 a0 = _mm512_add_ps(p0, q0);
        const __m512 b0 = _mm512_sub_ps(p0, q0);
        const __m512 oa0 = a0;
        _mm512_storeu_ps(&zout[2*((size_t)1*OLs + k)], oa0);
        const __m512 ob0 = b0;
        _mm512_storeu_ps(&zout[2*((size_t)18*OLs + k)], ob0);
        const __m512 a1 = _mm512_add_ps(p1, q1);
        const __m512 b1 = _mm512_sub_ps(p1, q1);
        const __m512 oa1 = a1;
        _mm512_storeu_ps(&zout[2*((size_t)2*OLs + k)], oa1);
        const __m512 ob1 = b1;
        _mm512_storeu_ps(&zout[2*((size_t)17*OLs + k)], ob1);
        const __m512 a2 = _mm512_add_ps(p2, q2);
        const __m512 b2 = _mm512_sub_ps(p2, q2);
        const __m512 oa2 = a2;
        _mm512_storeu_ps(&zout[2*((size_t)3*OLs + k)], oa2);
        const __m512 ob2 = b2;
        _mm512_storeu_ps(&zout[2*((size_t)16*OLs + k)], ob2);
        const __m512 a3 = _mm512_add_ps(p3, q3);
        const __m512 b3 = _mm512_sub_ps(p3, q3);
        const __m512 oa3 = a3;
        _mm512_storeu_ps(&zout[2*((size_t)4*OLs + k)], oa3);
        const __m512 ob3 = b3;
        _mm512_storeu_ps(&zout[2*((size_t)15*OLs + k)], ob3);
        const __m512 a4 = _mm512_add_ps(p4, q4);
        const __m512 b4 = _mm512_sub_ps(p4, q4);
        const __m512 oa4 = a4;
        _mm512_storeu_ps(&zout[2*((size_t)5*OLs + k)], oa4);
        const __m512 ob4 = b4;
        _mm512_storeu_ps(&zout[2*((size_t)14*OLs + k)], ob4);
        }
        { /* ODD PASS 2: output pairs m = 6..9, term loop over S[] */
        const __m512 x0 = _mm512_loadu_ps(&S[0]);
        __m512 p0 = x0;
        __m512 q0 = _mm512_set1_ps(0.0);
        __m512 p1 = x0;
        __m512 q1 = _mm512_set1_ps(0.0);
        __m512 p2 = x0;
        __m512 q2 = _mm512_set1_ps(0.0);
        __m512 p3 = x0;
        __m512 q3 = _mm512_set1_ps(0.0);
        for (int i = 0; i < 9; i++) {
            const __m512 sv = _mm512_loadu_ps(&S[16 * (1 + i)]);
            const __m512 rv = _mm512_loadu_ps(&S[16 * (10 + i)]);
            p0 = _mm512_fmadd_ps(_mm512_set1_ps(_ODDC_19[5][i]), sv, p0);
            q0 = _mm512_fmadd_ps(_mm512_set1_ps(_ODDS_19[5][i]), rv, q0);
            p1 = _mm512_fmadd_ps(_mm512_set1_ps(_ODDC_19[6][i]), sv, p1);
            q1 = _mm512_fmadd_ps(_mm512_set1_ps(_ODDS_19[6][i]), rv, q1);
            p2 = _mm512_fmadd_ps(_mm512_set1_ps(_ODDC_19[7][i]), sv, p2);
            q2 = _mm512_fmadd_ps(_mm512_set1_ps(_ODDS_19[7][i]), rv, q2);
            p3 = _mm512_fmadd_ps(_mm512_set1_ps(_ODDC_19[8][i]), sv, p3);
            q3 = _mm512_fmadd_ps(_mm512_set1_ps(_ODDS_19[8][i]), rv, q3);
        }
        const __m512 a0 = _mm512_add_ps(p0, q0);
        const __m512 b0 = _mm512_sub_ps(p0, q0);
        const __m512 oa0 = a0;
        _mm512_storeu_ps(&zout[2*((size_t)6*OLs + k)], oa0);
        const __m512 ob0 = b0;
        _mm512_storeu_ps(&zout[2*((size_t)13*OLs + k)], ob0);
        const __m512 a1 = _mm512_add_ps(p1, q1);
        const __m512 b1 = _mm512_sub_ps(p1, q1);
        const __m512 oa1 = a1;
        _mm512_storeu_ps(&zout[2*((size_t)7*OLs + k)], oa1);
        const __m512 ob1 = b1;
        _mm512_storeu_ps(&zout[2*((size_t)12*OLs + k)], ob1);
        const __m512 a2 = _mm512_add_ps(p2, q2);
        const __m512 b2 = _mm512_sub_ps(p2, q2);
        const __m512 oa2 = a2;
        _mm512_storeu_ps(&zout[2*((size_t)8*OLs + k)], oa2);
        const __m512 ob2 = b2;
        _mm512_storeu_ps(&zout[2*((size_t)11*OLs + k)], ob2);
        const __m512 a3 = _mm512_add_ps(p3, q3);
        const __m512 b3 = _mm512_sub_ps(p3, q3);
        const __m512 oa3 = a3;
        _mm512_storeu_ps(&zout[2*((size_t)9*OLs + k)], oa3);
        const __m512 ob3 = b3;
        _mm512_storeu_ps(&zout[2*((size_t)10*OLs + k)], ob3);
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
        const __m512 z25 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)13*Ls + k)]);
        const __m512 z27 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)14*Ls + k)]);
        const __m512 z29 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)15*Ls + k)]);
        const __m512 z31 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)16*Ls + k)]);
        const __m512 z33 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)17*Ls + k)]);
        const __m512 z35 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)18*Ls + k)]);
        const __m512 z2 = _mm512_fmaddsub_ps(z1, _mm512_set1_ps(twp[0]), _mm512_mul_ps(_mm512_set1_ps(twp[1]), _mm512_permute_ps(z1, 0xB1)));
        const __m512 z4 = _mm512_fmaddsub_ps(z3, _mm512_set1_ps(twp[2]), _mm512_mul_ps(_mm512_set1_ps(twp[3]), _mm512_permute_ps(z3, 0xB1)));
        const __m512 z6 = _mm512_fmaddsub_ps(z5, _mm512_set1_ps(twp[4]), _mm512_mul_ps(_mm512_set1_ps(twp[5]), _mm512_permute_ps(z5, 0xB1)));
        const __m512 z8 = _mm512_fmaddsub_ps(z7, _mm512_set1_ps(twp[6]), _mm512_mul_ps(_mm512_set1_ps(twp[7]), _mm512_permute_ps(z7, 0xB1)));
        const __m512 z10 = _mm512_fmaddsub_ps(z9, _mm512_set1_ps(twp[8]), _mm512_mul_ps(_mm512_set1_ps(twp[9]), _mm512_permute_ps(z9, 0xB1)));
        const __m512 z12 = _mm512_fmaddsub_ps(z11, _mm512_set1_ps(twp[10]), _mm512_mul_ps(_mm512_set1_ps(twp[11]), _mm512_permute_ps(z11, 0xB1)));
        const __m512 z14 = _mm512_fmaddsub_ps(z13, _mm512_set1_ps(twp[12]), _mm512_mul_ps(_mm512_set1_ps(twp[13]), _mm512_permute_ps(z13, 0xB1)));
        const __m512 z16 = _mm512_fmaddsub_ps(z15, _mm512_set1_ps(twp[14]), _mm512_mul_ps(_mm512_set1_ps(twp[15]), _mm512_permute_ps(z15, 0xB1)));
        const __m512 z18 = _mm512_fmaddsub_ps(z17, _mm512_set1_ps(twp[16]), _mm512_mul_ps(_mm512_set1_ps(twp[17]), _mm512_permute_ps(z17, 0xB1)));
        const __m512 z20 = _mm512_fmaddsub_ps(z19, _mm512_set1_ps(twp[18]), _mm512_mul_ps(_mm512_set1_ps(twp[19]), _mm512_permute_ps(z19, 0xB1)));
        const __m512 z62 = _mm512_sub_ps(z18, z20);
        const __m512 z45 = _mm512_add_ps(z18, z20);
        const __m512 z22 = _mm512_fmaddsub_ps(z21, _mm512_set1_ps(twp[20]), _mm512_mul_ps(_mm512_set1_ps(twp[21]), _mm512_permute_ps(z21, 0xB1)));
        const __m512 z60 = _mm512_sub_ps(z16, z22);
        const __m512 z44 = _mm512_add_ps(z16, z22);
        const __m512 z24 = _mm512_fmaddsub_ps(z23, _mm512_set1_ps(twp[22]), _mm512_mul_ps(_mm512_set1_ps(twp[23]), _mm512_permute_ps(z23, 0xB1)));
        const __m512 z58 = _mm512_sub_ps(z14, z24);
        const __m512 z43 = _mm512_add_ps(z14, z24);
        const __m512 z26 = _mm512_fmaddsub_ps(z25, _mm512_set1_ps(twp[24]), _mm512_mul_ps(_mm512_set1_ps(twp[25]), _mm512_permute_ps(z25, 0xB1)));
        const __m512 z56 = _mm512_sub_ps(z12, z26);
        const __m512 z42 = _mm512_add_ps(z12, z26);
        const __m512 z28 = _mm512_fmaddsub_ps(z27, _mm512_set1_ps(twp[26]), _mm512_mul_ps(_mm512_set1_ps(twp[27]), _mm512_permute_ps(z27, 0xB1)));
        const __m512 z54 = _mm512_sub_ps(z10, z28);
        const __m512 z41 = _mm512_add_ps(z10, z28);
        const __m512 z30 = _mm512_fmaddsub_ps(z29, _mm512_set1_ps(twp[28]), _mm512_mul_ps(_mm512_set1_ps(twp[29]), _mm512_permute_ps(z29, 0xB1)));
        const __m512 z52 = _mm512_sub_ps(z8, z30);
        const __m512 z40 = _mm512_add_ps(z8, z30);
        const __m512 z32 = _mm512_fmaddsub_ps(z31, _mm512_set1_ps(twp[30]), _mm512_mul_ps(_mm512_set1_ps(twp[31]), _mm512_permute_ps(z31, 0xB1)));
        const __m512 z50 = _mm512_sub_ps(z6, z32);
        const __m512 z39 = _mm512_add_ps(z6, z32);
        const __m512 z34 = _mm512_fmaddsub_ps(z33, _mm512_set1_ps(twp[32]), _mm512_mul_ps(_mm512_set1_ps(twp[33]), _mm512_permute_ps(z33, 0xB1)));
        const __m512 z48 = _mm512_sub_ps(z4, z34);
        const __m512 z38 = _mm512_add_ps(z4, z34);
        const __m512 z36 = _mm512_fmaddsub_ps(z35, _mm512_set1_ps(twp[34]), _mm512_mul_ps(_mm512_set1_ps(twp[35]), _mm512_permute_ps(z35, 0xB1)));
        const __m512 z46 = _mm512_sub_ps(z2, z36);
        const __m512 z37 = _mm512_add_ps(z2, z36);
        const __m512 z47 = _mm512_xor_ps(_mm512_permute_ps(z46, 0xB1), _M_RE);
        const __m512 z73 = _mm512_fmadd_ps(_mm512_set1_ps(0.945817232f), z37, z0);
        const __m512 z74 = _mm512_mul_ps(_ZW0_c, z47);
        const __m512 z93 = _mm512_fmadd_ps(_mm512_set1_ps(0.789140522f), z37, z0);
        const __m512 z94 = _mm512_mul_ps(_ZW1_c, z47);
        const __m512 z113 = _mm512_fmadd_ps(_mm512_set1_ps(0.546948135f), z37, z0);
        const __m512 z114 = _mm512_mul_ps(_ZW2_c, z47);
        const __m512 z133 = _mm512_fmadd_ps(_mm512_set1_ps(0.245485485f), z37, z0);
        const __m512 z134 = _mm512_mul_ps(_ZW3_c, z47);
        const __m512 z153 = _mm512_fnmadd_ps(_mm512_set1_ps(0.0825793445f), z37, z0);
        const __m512 z154 = _mm512_mul_ps(_ZW4_c, z47);
        const __m512 z173 = _mm512_fnmadd_ps(_mm512_set1_ps(0.40169543f), z37, z0);
        const __m512 z174 = _mm512_mul_ps(_ZW5_c, z47);
        const __m512 z193 = _mm512_fnmadd_ps(_mm512_set1_ps(0.677281559f), z37, z0);
        const __m512 z194 = _mm512_mul_ps(_ZW6_c, z47);
        const __m512 z213 = _mm512_fnmadd_ps(_mm512_set1_ps(0.879473746f), z37, z0);
        const __m512 z214 = _mm512_mul_ps(_ZW7_c, z47);
        const __m512 z233 = _mm512_fnmadd_ps(_mm512_set1_ps(0.986361325f), z37, z0);
        const __m512 z234 = _mm512_mul_ps(_ZW8_c, z47);
        const __m512 z64 = _mm512_add_ps(z0, z37);
        const __m512 z75 = _mm512_fmadd_ps(_mm512_set1_ps(0.789140522f), z38, z73);
        const __m512 z76 = _mm512_fmadd_ps(_ZW9_s, _mm512_permute_ps(z48, 0xB1), z74);
        const __m512 z95 = _mm512_fmadd_ps(_mm512_set1_ps(0.245485485f), z38, z93);
        const __m512 z96 = _mm512_fmadd_ps(_ZW10_s, _mm512_permute_ps(z48, 0xB1), z94);
        const __m512 z115 = _mm512_fnmadd_ps(_mm512_set1_ps(0.40169543f), z38, z113);
        const __m512 z116 = _mm512_fmadd_ps(_ZW11_s, _mm512_permute_ps(z48, 0xB1), z114);
        const __m512 z135 = _mm512_fnmadd_ps(_mm512_set1_ps(0.879473746f), z38, z133);
        const __m512 z136 = _mm512_fmadd_ps(_ZW12_s, _mm512_permute_ps(z48, 0xB1), z134);
        const __m512 z155 = _mm512_fnmadd_ps(_mm512_set1_ps(0.986361325f), z38, z153);
        const __m512 z156 = _mm512_fnmadd_ps(_ZW13_s, _mm512_permute_ps(z48, 0xB1), z154);
        const __m512 z175 = _mm512_fnmadd_ps(_mm512_set1_ps(0.677281559f), z38, z173);
        const __m512 z176 = _mm512_fnmadd_ps(_ZW14_s, _mm512_permute_ps(z48, 0xB1), z174);
        const __m512 z195 = _mm512_fnmadd_ps(_mm512_set1_ps(0.0825793445f), z38, z193);
        const __m512 z196 = _mm512_fnmadd_ps(_ZW15_s, _mm512_permute_ps(z48, 0xB1), z194);
        const __m512 z215 = _mm512_fmadd_ps(_mm512_set1_ps(0.546948135f), z38, z213);
        const __m512 z216 = _mm512_fnmadd_ps(_ZW16_s, _mm512_permute_ps(z48, 0xB1), z214);
        const __m512 z235 = _mm512_fmadd_ps(_mm512_set1_ps(0.945817232f), z38, z233);
        const __m512 z236 = _mm512_fnmadd_ps(_ZW17_s, _mm512_permute_ps(z48, 0xB1), z234);
        const __m512 z65 = _mm512_add_ps(z64, z38);
        const __m512 z77 = _mm512_fmadd_ps(_mm512_set1_ps(0.546948135f), z39, z75);
        const __m512 z78 = _mm512_fmadd_ps(_ZW18_s, _mm512_permute_ps(z50, 0xB1), z76);
        const __m512 z97 = _mm512_fnmadd_ps(_mm512_set1_ps(0.40169543f), z39, z95);
        const __m512 z98 = _mm512_fmadd_ps(_ZW11_s, _mm512_permute_ps(z50, 0xB1), z96);
        const __m512 z117 = _mm512_fnmadd_ps(_mm512_set1_ps(0.986361325f), z39, z115);
        const __m512 z118 = _mm512_fmadd_ps(_ZW19_s, _mm512_permute_ps(z50, 0xB1), z116);
        const __m512 z137 = _mm512_fnmadd_ps(_mm512_set1_ps(0.677281559f), z39, z135);
        const __m512 z138 = _mm512_fnmadd_ps(_ZW14_s, _mm512_permute_ps(z50, 0xB1), z136);
        const __m512 z157 = _mm512_fmadd_ps(_mm512_set1_ps(0.245485485f), z39, z155);
        const __m512 z158 = _mm512_fnmadd_ps(_ZW20_s, _mm512_permute_ps(z50, 0xB1), z156);
        const __m512 z177 = _mm512_fmadd_ps(_mm512_set1_ps(0.945817232f), z39, z175);
        const __m512 z178 = _mm512_fnmadd_ps(_ZW17_s, _mm512_permute_ps(z50, 0xB1), z176);
        const __m512 z197 = _mm512_fmadd_ps(_mm512_set1_ps(0.789140522f), z39, z195);
        const __m512 z198 = _mm512_fmadd_ps(_ZW9_s, _mm512_permute_ps(z50, 0xB1), z196);
        const __m512 z217 = _mm512_fnmadd_ps(_mm512_set1_ps(0.0825793445f), z39, z215);
        const __m512 z218 = _mm512_fmadd_ps(_ZW15_s, _mm512_permute_ps(z50, 0xB1), z216);
        const __m512 z237 = _mm512_fnmadd_ps(_mm512_set1_ps(0.879473746f), z39, z235);
        const __m512 z238 = _mm512_fmadd_ps(_ZW12_s, _mm512_permute_ps(z50, 0xB1), z236);
        const __m512 z66 = _mm512_add_ps(z65, z39);
        const __m512 z79 = _mm512_fmadd_ps(_mm512_set1_ps(0.245485485f), z40, z77);
        const __m512 z80 = _mm512_fmadd_ps(_ZW10_s, _mm512_permute_ps(z52, 0xB1), z78);
        const __m512 z99 = _mm512_fnmadd_ps(_mm512_set1_ps(0.879473746f), z40, z97);
        const __m512 z100 = _mm512_fmadd_ps(_ZW12_s, _mm512_permute_ps(z52, 0xB1), z98);
        const __m512 z119 = _mm512_fnmadd_ps(_mm512_set1_ps(0.677281559f), z40, z117);
        const __m512 z120 = _mm512_fnmadd_ps(_ZW14_s, _mm512_permute_ps(z52, 0xB1), z118);
        const __m512 z139 = _mm512_fmadd_ps(_mm512_set1_ps(0.546948135f), z40, z137);
        const __m512 z140 = _mm512_fnmadd_ps(_ZW16_s, _mm512_permute_ps(z52, 0xB1), z138);
        const __m512 z159 = _mm512_fmadd_ps(_mm512_set1_ps(0.945817232f), z40, z157);
        const __m512 z160 = _mm512_fmadd_ps(_ZW21_s, _mm512_permute_ps(z52, 0xB1), z158);
        const __m512 z179 = _mm512_fnmadd_ps(_mm512_set1_ps(0.0825793445f), z40, z177);
        const __m512 z180 = _mm512_fmadd_ps(_ZW15_s, _mm512_permute_ps(z52, 0xB1), z178);
        const __m512 z199 = _mm512_fnmadd_ps(_mm512_set1_ps(0.986361325f), z40, z197);
        const __m512 z200 = _mm512_fmadd_ps(_ZW19_s, _mm512_permute_ps(z52, 0xB1), z198);
        const __m512 z219 = _mm512_fnmadd_ps(_mm512_set1_ps(0.40169543f), z40, z217);
        const __m512 z220 = _mm512_fnmadd_ps(_ZW22_s, _mm512_permute_ps(z52, 0xB1), z218);
        const __m512 z239 = _mm512_fmadd_ps(_mm512_set1_ps(0.789140522f), z40, z237);
        const __m512 z240 = _mm512_fnmadd_ps(_ZW23_s, _mm512_permute_ps(z52, 0xB1), z238);
        const __m512 z67 = _mm512_add_ps(z66, z40);
        const __m512 z81 = _mm512_fnmadd_ps(_mm512_set1_ps(0.0825793445f), z41, z79);
        const __m512 z82 = _mm512_fmadd_ps(_ZW15_s, _mm512_permute_ps(z54, 0xB1), z80);
        const __m512 z101 = _mm512_fnmadd_ps(_mm512_set1_ps(0.986361325f), z41, z99);
        const __m512 z102 = _mm512_fnmadd_ps(_ZW13_s, _mm512_permute_ps(z54, 0xB1), z100);
        const __m512 z121 = _mm512_fmadd_ps(_mm512_set1_ps(0.245485485f), z41, z119);
        const __m512 z122 = _mm512_fnmadd_ps(_ZW20_s, _mm512_permute_ps(z54, 0xB1), z120);
        const __m512 z141 = _mm512_fmadd_ps(_mm512_set1_ps(0.945817232f), z41, z139);
        const __m512 z142 = _mm512_fmadd_ps(_ZW21_s, _mm512_permute_ps(z54, 0xB1), z140);
        const __m512 z161 = _mm512_fnmadd_ps(_mm512_set1_ps(0.40169543f), z41, z159);
        const __m512 z162 = _mm512_fmadd_ps(_ZW11_s, _mm512_permute_ps(z54, 0xB1), z160);
        const __m512 z181 = _mm512_fnmadd_ps(_mm512_set1_ps(0.879473746f), z41, z179);
        const __m512 z182 = _mm512_fnmadd_ps(_ZW24_s, _mm512_permute_ps(z54, 0xB1), z180);
        const __m512 z201 = _mm512_fmadd_ps(_mm512_set1_ps(0.546948135f), z41, z199);
        const __m512 z202 = _mm512_fnmadd_ps(_ZW16_s, _mm512_permute_ps(z54, 0xB1), z200);
        const __m512 z221 = _mm512_fmadd_ps(_mm512_set1_ps(0.789140522f), z41, z219);
        const __m512 z222 = _mm512_fmadd_ps(_ZW9_s, _mm512_permute_ps(z54, 0xB1), z220);
        const __m512 z241 = _mm512_fnmadd_ps(_mm512_set1_ps(0.677281559f), z41, z239);
        const __m512 z242 = _mm512_fmadd_ps(_ZW25_s, _mm512_permute_ps(z54, 0xB1), z240);
        const __m512 z68 = _mm512_add_ps(z67, z41);
        const __m512 z83 = _mm512_fnmadd_ps(_mm512_set1_ps(0.40169543f), z42, z81);
        const __m512 z84 = _mm512_fmadd_ps(_ZW11_s, _mm512_permute_ps(z56, 0xB1), z82);
        const __m512 z103 = _mm512_fnmadd_ps(_mm512_set1_ps(0.677281559f), z42, z101);
        const __m512 z104 = _mm512_fnmadd_ps(_ZW14_s, _mm512_permute_ps(z56, 0xB1), z102);
        const __m512 z123 = _mm512_fmadd_ps(_mm512_set1_ps(0.945817232f), z42, z121);
        const __m512 z124 = _mm512_fnmadd_ps(_ZW17_s, _mm512_permute_ps(z56, 0xB1), z122);
        const __m512 z143 = _mm512_fnmadd_ps(_mm512_set1_ps(0.0825793445f), z42, z141);
        const __m512 z144 = _mm512_fmadd_ps(_ZW15_s, _mm512_permute_ps(z56, 0xB1), z142);
        const __m512 z163 = _mm512_fnmadd_ps(_mm512_set1_ps(0.879473746f), z42, z161);
        const __m512 z164 = _mm512_fnmadd_ps(_ZW24_s, _mm512_permute_ps(z56, 0xB1), z162);
        const __m512 z183 = _mm512_fmadd_ps(_mm512_set1_ps(0.789140522f), z42, z181);
        const __m512 z184 = _mm512_fnmadd_ps(_ZW23_s, _mm512_permute_ps(z56, 0xB1), z182);
        const __m512 z203 = _mm512_fmadd_ps(_mm512_set1_ps(0.245485485f), z42, z201);
        const __m512 z204 = _mm512_fmadd_ps(_ZW10_s, _mm512_permute_ps(z56, 0xB1), z202);
        const __m512 z223 = _mm512_fnmadd_ps(_mm512_set1_ps(0.986361325f), z42, z221);
        const __m512 z224 = _mm512_fnmadd_ps(_ZW13_s, _mm512_permute_ps(z56, 0xB1), z222);
        const __m512 z243 = _mm512_fmadd_ps(_mm512_set1_ps(0.546948135f), z42, z241);
        const __m512 z244 = _mm512_fnmadd_ps(_ZW16_s, _mm512_permute_ps(z56, 0xB1), z242);
        const __m512 z69 = _mm512_add_ps(z68, z42);
        const __m512 z85 = _mm512_fnmadd_ps(_mm512_set1_ps(0.677281559f), z43, z83);
        const __m512 z86 = _mm512_fmadd_ps(_ZW25_s, _mm512_permute_ps(z58, 0xB1), z84);
        const __m512 z105 = _mm512_fnmadd_ps(_mm512_set1_ps(0.0825793445f), z43, z103);
        const __m512 z106 = _mm512_fnmadd_ps(_ZW15_s, _mm512_permute_ps(z58, 0xB1), z104);
        const __m512 z125 = _mm512_fmadd_ps(_mm512_set1_ps(0.789140522f), z43, z123);
        const __m512 z126 = _mm512_fmadd_ps(_ZW9_s, _mm512_permute_ps(z58, 0xB1), z124);
        const __m512 z145 = _mm512_fnmadd_ps(_mm512_set1_ps(0.986361325f), z43, z143);
        const __m512 z146 = _mm512_fmadd_ps(_ZW19_s, _mm512_permute_ps(z58, 0xB1), z144);
        const __m512 z165 = _mm512_fmadd_ps(_mm512_set1_ps(0.546948135f), z43, z163);
        const __m512 z166 = _mm512_fnmadd_ps(_ZW16_s, _mm512_permute_ps(z58, 0xB1), z164);
        const __m512 z185 = _mm512_fmadd_ps(_mm512_set1_ps(0.245485485f), z43, z183);
        const __m512 z186 = _mm512_fmadd_ps(_ZW10_s, _mm512_permute_ps(z58, 0xB1), z184);
        const __m512 z205 = _mm512_fnmadd_ps(_mm512_set1_ps(0.879473746f), z43, z203);
        const __m512 z206 = _mm512_fnmadd_ps(_ZW24_s, _mm512_permute_ps(z58, 0xB1), z204);
        const __m512 z225 = _mm512_fmadd_ps(_mm512_set1_ps(0.945817232f), z43, z223);
        const __m512 z226 = _mm512_fnmadd_ps(_ZW17_s, _mm512_permute_ps(z58, 0xB1), z224);
        const __m512 z245 = _mm512_fnmadd_ps(_mm512_set1_ps(0.40169543f), z43, z243);
        const __m512 z246 = _mm512_fmadd_ps(_ZW11_s, _mm512_permute_ps(z58, 0xB1), z244);
        const __m512 z70 = _mm512_add_ps(z69, z43);
        const __m512 z87 = _mm512_fnmadd_ps(_mm512_set1_ps(0.879473746f), z44, z85);
        const __m512 z88 = _mm512_fmadd_ps(_ZW12_s, _mm512_permute_ps(z60, 0xB1), z86);
        const __m512 z107 = _mm512_fmadd_ps(_mm512_set1_ps(0.546948135f), z44, z105);
        const __m512 z108 = _mm512_fnmadd_ps(_ZW16_s, _mm512_permute_ps(z60, 0xB1), z106);
        const __m512 z127 = _mm512_fnmadd_ps(_mm512_set1_ps(0.0825793445f), z44, z125);
        const __m512 z128 = _mm512_fmadd_ps(_ZW15_s, _mm512_permute_ps(z60, 0xB1), z126);
        const __m512 z147 = _mm512_fnmadd_ps(_mm512_set1_ps(0.40169543f), z44, z145);
        const __m512 z148 = _mm512_fnmadd_ps(_ZW22_s, _mm512_permute_ps(z60, 0xB1), z146);
        const __m512 z167 = _mm512_fmadd_ps(_mm512_set1_ps(0.789140522f), z44, z165);
        const __m512 z168 = _mm512_fmadd_ps(_ZW9_s, _mm512_permute_ps(z60, 0xB1), z166);
        const __m512 z187 = _mm512_fnmadd_ps(_mm512_set1_ps(0.986361325f), z44, z185);
        const __m512 z188 = _mm512_fnmadd_ps(_ZW13_s, _mm512_permute_ps(z60, 0xB1), z186);
        const __m512 z207 = _mm512_fmadd_ps(_mm512_set1_ps(0.945817232f), z44, z205);
        const __m512 z208 = _mm512_fnmadd_ps(_ZW17_s, _mm512_permute_ps(z60, 0xB1), z206);
        const __m512 z227 = _mm512_fnmadd_ps(_mm512_set1_ps(0.677281559f), z44, z225);
        const __m512 z228 = _mm512_fmadd_ps(_ZW25_s, _mm512_permute_ps(z60, 0xB1), z226);
        const __m512 z247 = _mm512_fmadd_ps(_mm512_set1_ps(0.245485485f), z44, z245);
        const __m512 z248 = _mm512_fnmadd_ps(_ZW20_s, _mm512_permute_ps(z60, 0xB1), z246);
        const __m512 z71 = _mm512_add_ps(z70, z44);
        const __m512 z72 = _mm512_add_ps(z71, z45);
        const __m512 z89 = _mm512_fnmadd_ps(_mm512_set1_ps(0.986361325f), z45, z87);
        const __m512 z90 = _mm512_fmadd_ps(_ZW19_s, _mm512_permute_ps(z62, 0xB1), z88);
        const __m512 z91 = _mm512_sub_ps(z89, z90);
        const __m512 z92 = _mm512_add_ps(z89, z90);
        const __m512 z109 = _mm512_fmadd_ps(_mm512_set1_ps(0.945817232f), z45, z107);
        const __m512 z110 = _mm512_fnmadd_ps(_ZW17_s, _mm512_permute_ps(z62, 0xB1), z108);
        const __m512 z111 = _mm512_sub_ps(z109, z110);
        const __m512 z112 = _mm512_add_ps(z109, z110);
        const __m512 z129 = _mm512_fnmadd_ps(_mm512_set1_ps(0.879473746f), z45, z127);
        const __m512 z130 = _mm512_fmadd_ps(_ZW12_s, _mm512_permute_ps(z62, 0xB1), z128);
        const __m512 z131 = _mm512_sub_ps(z129, z130);
        const __m512 z132 = _mm512_add_ps(z129, z130);
        const __m512 z149 = _mm512_fmadd_ps(_mm512_set1_ps(0.789140522f), z45, z147);
        const __m512 z150 = _mm512_fnmadd_ps(_ZW23_s, _mm512_permute_ps(z62, 0xB1), z148);
        const __m512 z151 = _mm512_sub_ps(z149, z150);
        const __m512 z152 = _mm512_add_ps(z149, z150);
        const __m512 z169 = _mm512_fnmadd_ps(_mm512_set1_ps(0.677281559f), z45, z167);
        const __m512 z170 = _mm512_fmadd_ps(_ZW25_s, _mm512_permute_ps(z62, 0xB1), z168);
        const __m512 z171 = _mm512_sub_ps(z169, z170);
        const __m512 z172 = _mm512_add_ps(z169, z170);
        const __m512 z189 = _mm512_fmadd_ps(_mm512_set1_ps(0.546948135f), z45, z187);
        const __m512 z190 = _mm512_fnmadd_ps(_ZW16_s, _mm512_permute_ps(z62, 0xB1), z188);
        const __m512 z191 = _mm512_sub_ps(z189, z190);
        const __m512 z192 = _mm512_add_ps(z189, z190);
        const __m512 z209 = _mm512_fnmadd_ps(_mm512_set1_ps(0.40169543f), z45, z207);
        const __m512 z210 = _mm512_fmadd_ps(_ZW11_s, _mm512_permute_ps(z62, 0xB1), z208);
        const __m512 z211 = _mm512_sub_ps(z209, z210);
        const __m512 z212 = _mm512_add_ps(z209, z210);
        const __m512 z229 = _mm512_fmadd_ps(_mm512_set1_ps(0.245485485f), z45, z227);
        const __m512 z230 = _mm512_fnmadd_ps(_ZW20_s, _mm512_permute_ps(z62, 0xB1), z228);
        const __m512 z231 = _mm512_sub_ps(z229, z230);
        const __m512 z232 = _mm512_add_ps(z229, z230);
        const __m512 z249 = _mm512_fnmadd_ps(_mm512_set1_ps(0.0825793445f), z45, z247);
        const __m512 z250 = _mm512_fmadd_ps(_ZW15_s, _mm512_permute_ps(z62, 0xB1), z248);
        const __m512 z251 = _mm512_sub_ps(z249, z250);
        const __m512 z252 = _mm512_add_ps(z249, z250);
        _mm512_mask_storeu_ps(&zout[2*((size_t)0*OLs + k)], _tm, z72);
        _mm512_mask_storeu_ps(&zout[2*((size_t)1*OLs + k)], _tm, z92);
        _mm512_mask_storeu_ps(&zout[2*((size_t)2*OLs + k)], _tm, z112);
        _mm512_mask_storeu_ps(&zout[2*((size_t)3*OLs + k)], _tm, z132);
        _mm512_mask_storeu_ps(&zout[2*((size_t)4*OLs + k)], _tm, z152);
        _mm512_mask_storeu_ps(&zout[2*((size_t)5*OLs + k)], _tm, z172);
        _mm512_mask_storeu_ps(&zout[2*((size_t)6*OLs + k)], _tm, z192);
        _mm512_mask_storeu_ps(&zout[2*((size_t)7*OLs + k)], _tm, z212);
        _mm512_mask_storeu_ps(&zout[2*((size_t)8*OLs + k)], _tm, z232);
        _mm512_mask_storeu_ps(&zout[2*((size_t)9*OLs + k)], _tm, z252);
        _mm512_mask_storeu_ps(&zout[2*((size_t)10*OLs + k)], _tm, z251);
        _mm512_mask_storeu_ps(&zout[2*((size_t)11*OLs + k)], _tm, z231);
        _mm512_mask_storeu_ps(&zout[2*((size_t)12*OLs + k)], _tm, z211);
        _mm512_mask_storeu_ps(&zout[2*((size_t)13*OLs + k)], _tm, z191);
        _mm512_mask_storeu_ps(&zout[2*((size_t)14*OLs + k)], _tm, z171);
        _mm512_mask_storeu_ps(&zout[2*((size_t)15*OLs + k)], _tm, z151);
        _mm512_mask_storeu_ps(&zout[2*((size_t)16*OLs + k)], _tm, z131);
        _mm512_mask_storeu_ps(&zout[2*((size_t)17*OLs + k)], _tm, z111);
        _mm512_mask_storeu_ps(&zout[2*((size_t)18*OLs + k)], _tm, z91);
    }
    twp += 36;
    zin += 2 * Gs;
    zout += 2 * Gs;
    }
}
