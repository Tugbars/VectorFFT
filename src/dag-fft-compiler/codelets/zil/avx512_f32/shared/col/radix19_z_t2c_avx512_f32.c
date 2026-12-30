/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix19_z_t2c_fwd_avx512_f32 - one forward stage of radix 19, in place, with one twiddle for
 * each leg and group.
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
 *   gen_radix.exe 19 --cil-t2c --isa avx512_f32 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m512 _M_IM = { 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f };  /* negate im lanes: x*(-i) */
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
void radix19_z_t2c_fwd_avx512_f32(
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
        const __m512 z44 = _mm512_sub_ps(z9, z10);
        const __m512 z45 = _mm512_xor_ps(_mm512_permute_ps(z44, 0xB1), _M_IM);
        const __m512 z27 = _mm512_add_ps(z9, z10);
        const __m512 z42 = _mm512_sub_ps(z8, z11);
        const __m512 z43 = _mm512_xor_ps(_mm512_permute_ps(z42, 0xB1), _M_IM);
        const __m512 z26 = _mm512_add_ps(z8, z11);
        const __m512 z40 = _mm512_sub_ps(z7, z12);
        const __m512 z41 = _mm512_xor_ps(_mm512_permute_ps(z40, 0xB1), _M_IM);
        const __m512 z25 = _mm512_add_ps(z7, z12);
        const __m512 z38 = _mm512_sub_ps(z6, z13);
        const __m512 z39 = _mm512_xor_ps(_mm512_permute_ps(z38, 0xB1), _M_IM);
        const __m512 z24 = _mm512_add_ps(z6, z13);
        const __m512 z36 = _mm512_sub_ps(z5, z14);
        const __m512 z37 = _mm512_xor_ps(_mm512_permute_ps(z36, 0xB1), _M_IM);
        const __m512 z23 = _mm512_add_ps(z5, z14);
        const __m512 z34 = _mm512_sub_ps(z4, z15);
        const __m512 z35 = _mm512_xor_ps(_mm512_permute_ps(z34, 0xB1), _M_IM);
        const __m512 z22 = _mm512_add_ps(z4, z15);
        const __m512 z32 = _mm512_sub_ps(z3, z16);
        const __m512 z33 = _mm512_xor_ps(_mm512_permute_ps(z32, 0xB1), _M_IM);
        const __m512 z21 = _mm512_add_ps(z3, z16);
        const __m512 z30 = _mm512_sub_ps(z2, z17);
        const __m512 z31 = _mm512_xor_ps(_mm512_permute_ps(z30, 0xB1), _M_IM);
        const __m512 z20 = _mm512_add_ps(z2, z17);
        const __m512 z28 = _mm512_sub_ps(z1, z18);
        const __m512 z29 = _mm512_xor_ps(_mm512_permute_ps(z28, 0xB1), _M_IM);
        const __m512 z19 = _mm512_add_ps(z1, z18);
        const __m512 z46 = _mm512_add_ps(z0, z19);
        const __m512 z47 = _mm512_add_ps(z46, z20);
        const __m512 z48 = _mm512_add_ps(z47, z21);
        const __m512 z49 = _mm512_add_ps(z48, z22);
        const __m512 z50 = _mm512_add_ps(z49, z23);
        const __m512 z51 = _mm512_add_ps(z50, z24);
        const __m512 z52 = _mm512_add_ps(z51, z25);
        const __m512 z53 = _mm512_add_ps(z52, z26);
        const __m512 z54 = _mm512_add_ps(z53, z27);
        _mm512_storeu_ps(&zout[2*((size_t)0*OLs + k)], z54);
        _mm512_storeu_ps(&S[0], z0);
        _mm512_storeu_ps(&S[16], z19);
        _mm512_storeu_ps(&S[32], z20);
        _mm512_storeu_ps(&S[48], z21);
        _mm512_storeu_ps(&S[64], z22);
        _mm512_storeu_ps(&S[80], z23);
        _mm512_storeu_ps(&S[96], z24);
        _mm512_storeu_ps(&S[112], z25);
        _mm512_storeu_ps(&S[128], z26);
        _mm512_storeu_ps(&S[144], z27);
        _mm512_storeu_ps(&S[160], z29);
        _mm512_storeu_ps(&S[176], z31);
        _mm512_storeu_ps(&S[192], z33);
        _mm512_storeu_ps(&S[208], z35);
        _mm512_storeu_ps(&S[224], z37);
        _mm512_storeu_ps(&S[240], z39);
        _mm512_storeu_ps(&S[256], z41);
        _mm512_storeu_ps(&S[272], z43);
        _mm512_storeu_ps(&S[288], z45);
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
        const __m512 oa0 = _mm512_fmaddsub_ps(a0, _mm512_set1_ps(twp[0]), _mm512_mul_ps(_mm512_set1_ps(twp[1]), _mm512_permute_ps(a0, 0xB1)));
        _mm512_storeu_ps(&zout[2*((size_t)1*OLs + k)], oa0);
        const __m512 ob0 = _mm512_fmaddsub_ps(b0, _mm512_set1_ps(twp[34]), _mm512_mul_ps(_mm512_set1_ps(twp[35]), _mm512_permute_ps(b0, 0xB1)));
        _mm512_storeu_ps(&zout[2*((size_t)18*OLs + k)], ob0);
        const __m512 a1 = _mm512_add_ps(p1, q1);
        const __m512 b1 = _mm512_sub_ps(p1, q1);
        const __m512 oa1 = _mm512_fmaddsub_ps(a1, _mm512_set1_ps(twp[2]), _mm512_mul_ps(_mm512_set1_ps(twp[3]), _mm512_permute_ps(a1, 0xB1)));
        _mm512_storeu_ps(&zout[2*((size_t)2*OLs + k)], oa1);
        const __m512 ob1 = _mm512_fmaddsub_ps(b1, _mm512_set1_ps(twp[32]), _mm512_mul_ps(_mm512_set1_ps(twp[33]), _mm512_permute_ps(b1, 0xB1)));
        _mm512_storeu_ps(&zout[2*((size_t)17*OLs + k)], ob1);
        const __m512 a2 = _mm512_add_ps(p2, q2);
        const __m512 b2 = _mm512_sub_ps(p2, q2);
        const __m512 oa2 = _mm512_fmaddsub_ps(a2, _mm512_set1_ps(twp[4]), _mm512_mul_ps(_mm512_set1_ps(twp[5]), _mm512_permute_ps(a2, 0xB1)));
        _mm512_storeu_ps(&zout[2*((size_t)3*OLs + k)], oa2);
        const __m512 ob2 = _mm512_fmaddsub_ps(b2, _mm512_set1_ps(twp[30]), _mm512_mul_ps(_mm512_set1_ps(twp[31]), _mm512_permute_ps(b2, 0xB1)));
        _mm512_storeu_ps(&zout[2*((size_t)16*OLs + k)], ob2);
        const __m512 a3 = _mm512_add_ps(p3, q3);
        const __m512 b3 = _mm512_sub_ps(p3, q3);
        const __m512 oa3 = _mm512_fmaddsub_ps(a3, _mm512_set1_ps(twp[6]), _mm512_mul_ps(_mm512_set1_ps(twp[7]), _mm512_permute_ps(a3, 0xB1)));
        _mm512_storeu_ps(&zout[2*((size_t)4*OLs + k)], oa3);
        const __m512 ob3 = _mm512_fmaddsub_ps(b3, _mm512_set1_ps(twp[28]), _mm512_mul_ps(_mm512_set1_ps(twp[29]), _mm512_permute_ps(b3, 0xB1)));
        _mm512_storeu_ps(&zout[2*((size_t)15*OLs + k)], ob3);
        const __m512 a4 = _mm512_add_ps(p4, q4);
        const __m512 b4 = _mm512_sub_ps(p4, q4);
        const __m512 oa4 = _mm512_fmaddsub_ps(a4, _mm512_set1_ps(twp[8]), _mm512_mul_ps(_mm512_set1_ps(twp[9]), _mm512_permute_ps(a4, 0xB1)));
        _mm512_storeu_ps(&zout[2*((size_t)5*OLs + k)], oa4);
        const __m512 ob4 = _mm512_fmaddsub_ps(b4, _mm512_set1_ps(twp[26]), _mm512_mul_ps(_mm512_set1_ps(twp[27]), _mm512_permute_ps(b4, 0xB1)));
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
        const __m512 oa0 = _mm512_fmaddsub_ps(a0, _mm512_set1_ps(twp[10]), _mm512_mul_ps(_mm512_set1_ps(twp[11]), _mm512_permute_ps(a0, 0xB1)));
        _mm512_storeu_ps(&zout[2*((size_t)6*OLs + k)], oa0);
        const __m512 ob0 = _mm512_fmaddsub_ps(b0, _mm512_set1_ps(twp[24]), _mm512_mul_ps(_mm512_set1_ps(twp[25]), _mm512_permute_ps(b0, 0xB1)));
        _mm512_storeu_ps(&zout[2*((size_t)13*OLs + k)], ob0);
        const __m512 a1 = _mm512_add_ps(p1, q1);
        const __m512 b1 = _mm512_sub_ps(p1, q1);
        const __m512 oa1 = _mm512_fmaddsub_ps(a1, _mm512_set1_ps(twp[12]), _mm512_mul_ps(_mm512_set1_ps(twp[13]), _mm512_permute_ps(a1, 0xB1)));
        _mm512_storeu_ps(&zout[2*((size_t)7*OLs + k)], oa1);
        const __m512 ob1 = _mm512_fmaddsub_ps(b1, _mm512_set1_ps(twp[22]), _mm512_mul_ps(_mm512_set1_ps(twp[23]), _mm512_permute_ps(b1, 0xB1)));
        _mm512_storeu_ps(&zout[2*((size_t)12*OLs + k)], ob1);
        const __m512 a2 = _mm512_add_ps(p2, q2);
        const __m512 b2 = _mm512_sub_ps(p2, q2);
        const __m512 oa2 = _mm512_fmaddsub_ps(a2, _mm512_set1_ps(twp[14]), _mm512_mul_ps(_mm512_set1_ps(twp[15]), _mm512_permute_ps(a2, 0xB1)));
        _mm512_storeu_ps(&zout[2*((size_t)8*OLs + k)], oa2);
        const __m512 ob2 = _mm512_fmaddsub_ps(b2, _mm512_set1_ps(twp[20]), _mm512_mul_ps(_mm512_set1_ps(twp[21]), _mm512_permute_ps(b2, 0xB1)));
        _mm512_storeu_ps(&zout[2*((size_t)11*OLs + k)], ob2);
        const __m512 a3 = _mm512_add_ps(p3, q3);
        const __m512 b3 = _mm512_sub_ps(p3, q3);
        const __m512 oa3 = _mm512_fmaddsub_ps(a3, _mm512_set1_ps(twp[16]), _mm512_mul_ps(_mm512_set1_ps(twp[17]), _mm512_permute_ps(a3, 0xB1)));
        _mm512_storeu_ps(&zout[2*((size_t)9*OLs + k)], oa3);
        const __m512 ob3 = _mm512_fmaddsub_ps(b3, _mm512_set1_ps(twp[18]), _mm512_mul_ps(_mm512_set1_ps(twp[19]), _mm512_permute_ps(b3, 0xB1)));
        _mm512_storeu_ps(&zout[2*((size_t)10*OLs + k)], ob3);
        }
    }
    if (k < count) {  /* FP32 tail: 1..7 leftover complex in ONE k-masked zmm pass */
        const __mmask16 _tm = (__mmask16)((1u << (2u * (unsigned)(count - k))) - 1u);
        const __m512 z0 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)0*Ls + k)]);
        const __m512 z1 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)1*Ls + k)]);
        const __m512 z2 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)2*Ls + k)]);
        const __m512 z3 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)3*Ls + k)]);
        const __m512 z4 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)4*Ls + k)]);
        const __m512 z5 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)5*Ls + k)]);
        const __m512 z6 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)6*Ls + k)]);
        const __m512 z7 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)7*Ls + k)]);
        const __m512 z8 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)8*Ls + k)]);
        const __m512 z9 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)9*Ls + k)]);
        const __m512 z10 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)10*Ls + k)]);
        const __m512 z11 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)11*Ls + k)]);
        const __m512 z12 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)12*Ls + k)]);
        const __m512 z13 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)13*Ls + k)]);
        const __m512 z14 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)14*Ls + k)]);
        const __m512 z15 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)15*Ls + k)]);
        const __m512 z16 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)16*Ls + k)]);
        const __m512 z17 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)17*Ls + k)]);
        const __m512 z18 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)18*Ls + k)]);
        const __m512 z44 = _mm512_sub_ps(z9, z10);
        const __m512 z27 = _mm512_add_ps(z9, z10);
        const __m512 z42 = _mm512_sub_ps(z8, z11);
        const __m512 z26 = _mm512_add_ps(z8, z11);
        const __m512 z40 = _mm512_sub_ps(z7, z12);
        const __m512 z25 = _mm512_add_ps(z7, z12);
        const __m512 z38 = _mm512_sub_ps(z6, z13);
        const __m512 z24 = _mm512_add_ps(z6, z13);
        const __m512 z36 = _mm512_sub_ps(z5, z14);
        const __m512 z23 = _mm512_add_ps(z5, z14);
        const __m512 z34 = _mm512_sub_ps(z4, z15);
        const __m512 z22 = _mm512_add_ps(z4, z15);
        const __m512 z32 = _mm512_sub_ps(z3, z16);
        const __m512 z21 = _mm512_add_ps(z3, z16);
        const __m512 z30 = _mm512_sub_ps(z2, z17);
        const __m512 z20 = _mm512_add_ps(z2, z17);
        const __m512 z28 = _mm512_sub_ps(z1, z18);
        const __m512 z19 = _mm512_add_ps(z1, z18);
        const __m512 z29 = _mm512_xor_ps(_mm512_permute_ps(z28, 0xB1), _M_IM);
        const __m512 z55 = _mm512_fmadd_ps(_mm512_set1_ps(0.945817232f), z19, z0);
        const __m512 z56 = _mm512_mul_ps(_ZW0_c, z29);
        const __m512 z75 = _mm512_fmadd_ps(_mm512_set1_ps(0.789140522f), z19, z0);
        const __m512 z76 = _mm512_mul_ps(_ZW1_c, z29);
        const __m512 z95 = _mm512_fmadd_ps(_mm512_set1_ps(0.546948135f), z19, z0);
        const __m512 z96 = _mm512_mul_ps(_ZW2_c, z29);
        const __m512 z115 = _mm512_fmadd_ps(_mm512_set1_ps(0.245485485f), z19, z0);
        const __m512 z116 = _mm512_mul_ps(_ZW3_c, z29);
        const __m512 z135 = _mm512_fnmadd_ps(_mm512_set1_ps(0.0825793445f), z19, z0);
        const __m512 z136 = _mm512_mul_ps(_ZW4_c, z29);
        const __m512 z155 = _mm512_fnmadd_ps(_mm512_set1_ps(0.40169543f), z19, z0);
        const __m512 z156 = _mm512_mul_ps(_ZW5_c, z29);
        const __m512 z175 = _mm512_fnmadd_ps(_mm512_set1_ps(0.677281559f), z19, z0);
        const __m512 z176 = _mm512_mul_ps(_ZW6_c, z29);
        const __m512 z195 = _mm512_fnmadd_ps(_mm512_set1_ps(0.879473746f), z19, z0);
        const __m512 z196 = _mm512_mul_ps(_ZW7_c, z29);
        const __m512 z215 = _mm512_fnmadd_ps(_mm512_set1_ps(0.986361325f), z19, z0);
        const __m512 z216 = _mm512_mul_ps(_ZW8_c, z29);
        const __m512 z57 = _mm512_fmadd_ps(_mm512_set1_ps(0.789140522f), z20, z55);
        const __m512 z58 = _mm512_fnmadd_ps(_ZW9_s, _mm512_permute_ps(z30, 0xB1), z56);
        const __m512 z77 = _mm512_fmadd_ps(_mm512_set1_ps(0.245485485f), z20, z75);
        const __m512 z78 = _mm512_fnmadd_ps(_ZW10_s, _mm512_permute_ps(z30, 0xB1), z76);
        const __m512 z97 = _mm512_fnmadd_ps(_mm512_set1_ps(0.40169543f), z20, z95);
        const __m512 z98 = _mm512_fnmadd_ps(_ZW11_s, _mm512_permute_ps(z30, 0xB1), z96);
        const __m512 z117 = _mm512_fnmadd_ps(_mm512_set1_ps(0.879473746f), z20, z115);
        const __m512 z118 = _mm512_fnmadd_ps(_ZW12_s, _mm512_permute_ps(z30, 0xB1), z116);
        const __m512 z137 = _mm512_fnmadd_ps(_mm512_set1_ps(0.986361325f), z20, z135);
        const __m512 z138 = _mm512_fmadd_ps(_ZW13_s, _mm512_permute_ps(z30, 0xB1), z136);
        const __m512 z157 = _mm512_fnmadd_ps(_mm512_set1_ps(0.677281559f), z20, z155);
        const __m512 z158 = _mm512_fmadd_ps(_ZW14_s, _mm512_permute_ps(z30, 0xB1), z156);
        const __m512 z177 = _mm512_fnmadd_ps(_mm512_set1_ps(0.0825793445f), z20, z175);
        const __m512 z178 = _mm512_fmadd_ps(_ZW15_s, _mm512_permute_ps(z30, 0xB1), z176);
        const __m512 z197 = _mm512_fmadd_ps(_mm512_set1_ps(0.546948135f), z20, z195);
        const __m512 z198 = _mm512_fmadd_ps(_ZW16_s, _mm512_permute_ps(z30, 0xB1), z196);
        const __m512 z217 = _mm512_fmadd_ps(_mm512_set1_ps(0.945817232f), z20, z215);
        const __m512 z218 = _mm512_fmadd_ps(_ZW17_s, _mm512_permute_ps(z30, 0xB1), z216);
        const __m512 z46 = _mm512_add_ps(z0, z19);
        const __m512 z59 = _mm512_fmadd_ps(_mm512_set1_ps(0.546948135f), z21, z57);
        const __m512 z60 = _mm512_fnmadd_ps(_ZW18_s, _mm512_permute_ps(z32, 0xB1), z58);
        const __m512 z79 = _mm512_fnmadd_ps(_mm512_set1_ps(0.40169543f), z21, z77);
        const __m512 z80 = _mm512_fnmadd_ps(_ZW11_s, _mm512_permute_ps(z32, 0xB1), z78);
        const __m512 z99 = _mm512_fnmadd_ps(_mm512_set1_ps(0.986361325f), z21, z97);
        const __m512 z100 = _mm512_fnmadd_ps(_ZW19_s, _mm512_permute_ps(z32, 0xB1), z98);
        const __m512 z119 = _mm512_fnmadd_ps(_mm512_set1_ps(0.677281559f), z21, z117);
        const __m512 z120 = _mm512_fmadd_ps(_ZW14_s, _mm512_permute_ps(z32, 0xB1), z118);
        const __m512 z139 = _mm512_fmadd_ps(_mm512_set1_ps(0.245485485f), z21, z137);
        const __m512 z140 = _mm512_fmadd_ps(_ZW20_s, _mm512_permute_ps(z32, 0xB1), z138);
        const __m512 z159 = _mm512_fmadd_ps(_mm512_set1_ps(0.945817232f), z21, z157);
        const __m512 z160 = _mm512_fmadd_ps(_ZW17_s, _mm512_permute_ps(z32, 0xB1), z158);
        const __m512 z179 = _mm512_fmadd_ps(_mm512_set1_ps(0.789140522f), z21, z177);
        const __m512 z180 = _mm512_fnmadd_ps(_ZW9_s, _mm512_permute_ps(z32, 0xB1), z178);
        const __m512 z199 = _mm512_fnmadd_ps(_mm512_set1_ps(0.0825793445f), z21, z197);
        const __m512 z200 = _mm512_fnmadd_ps(_ZW15_s, _mm512_permute_ps(z32, 0xB1), z198);
        const __m512 z219 = _mm512_fnmadd_ps(_mm512_set1_ps(0.879473746f), z21, z217);
        const __m512 z220 = _mm512_fnmadd_ps(_ZW12_s, _mm512_permute_ps(z32, 0xB1), z218);
        const __m512 z47 = _mm512_add_ps(z46, z20);
        const __m512 z61 = _mm512_fmadd_ps(_mm512_set1_ps(0.245485485f), z22, z59);
        const __m512 z62 = _mm512_fnmadd_ps(_ZW10_s, _mm512_permute_ps(z34, 0xB1), z60);
        const __m512 z81 = _mm512_fnmadd_ps(_mm512_set1_ps(0.879473746f), z22, z79);
        const __m512 z82 = _mm512_fnmadd_ps(_ZW12_s, _mm512_permute_ps(z34, 0xB1), z80);
        const __m512 z101 = _mm512_fnmadd_ps(_mm512_set1_ps(0.677281559f), z22, z99);
        const __m512 z102 = _mm512_fmadd_ps(_ZW14_s, _mm512_permute_ps(z34, 0xB1), z100);
        const __m512 z121 = _mm512_fmadd_ps(_mm512_set1_ps(0.546948135f), z22, z119);
        const __m512 z122 = _mm512_fmadd_ps(_ZW16_s, _mm512_permute_ps(z34, 0xB1), z120);
        const __m512 z141 = _mm512_fmadd_ps(_mm512_set1_ps(0.945817232f), z22, z139);
        const __m512 z142 = _mm512_fnmadd_ps(_ZW21_s, _mm512_permute_ps(z34, 0xB1), z140);
        const __m512 z161 = _mm512_fnmadd_ps(_mm512_set1_ps(0.0825793445f), z22, z159);
        const __m512 z162 = _mm512_fnmadd_ps(_ZW15_s, _mm512_permute_ps(z34, 0xB1), z160);
        const __m512 z181 = _mm512_fnmadd_ps(_mm512_set1_ps(0.986361325f), z22, z179);
        const __m512 z182 = _mm512_fnmadd_ps(_ZW19_s, _mm512_permute_ps(z34, 0xB1), z180);
        const __m512 z201 = _mm512_fnmadd_ps(_mm512_set1_ps(0.40169543f), z22, z199);
        const __m512 z202 = _mm512_fmadd_ps(_ZW22_s, _mm512_permute_ps(z34, 0xB1), z200);
        const __m512 z221 = _mm512_fmadd_ps(_mm512_set1_ps(0.789140522f), z22, z219);
        const __m512 z222 = _mm512_fmadd_ps(_ZW23_s, _mm512_permute_ps(z34, 0xB1), z220);
        const __m512 z48 = _mm512_add_ps(z47, z21);
        const __m512 z63 = _mm512_fnmadd_ps(_mm512_set1_ps(0.0825793445f), z23, z61);
        const __m512 z64 = _mm512_fnmadd_ps(_ZW15_s, _mm512_permute_ps(z36, 0xB1), z62);
        const __m512 z83 = _mm512_fnmadd_ps(_mm512_set1_ps(0.986361325f), z23, z81);
        const __m512 z84 = _mm512_fmadd_ps(_ZW13_s, _mm512_permute_ps(z36, 0xB1), z82);
        const __m512 z103 = _mm512_fmadd_ps(_mm512_set1_ps(0.245485485f), z23, z101);
        const __m512 z104 = _mm512_fmadd_ps(_ZW20_s, _mm512_permute_ps(z36, 0xB1), z102);
        const __m512 z123 = _mm512_fmadd_ps(_mm512_set1_ps(0.945817232f), z23, z121);
        const __m512 z124 = _mm512_fnmadd_ps(_ZW21_s, _mm512_permute_ps(z36, 0xB1), z122);
        const __m512 z143 = _mm512_fnmadd_ps(_mm512_set1_ps(0.40169543f), z23, z141);
        const __m512 z144 = _mm512_fnmadd_ps(_ZW11_s, _mm512_permute_ps(z36, 0xB1), z142);
        const __m512 z163 = _mm512_fnmadd_ps(_mm512_set1_ps(0.879473746f), z23, z161);
        const __m512 z164 = _mm512_fmadd_ps(_ZW24_s, _mm512_permute_ps(z36, 0xB1), z162);
        const __m512 z183 = _mm512_fmadd_ps(_mm512_set1_ps(0.546948135f), z23, z181);
        const __m512 z184 = _mm512_fmadd_ps(_ZW16_s, _mm512_permute_ps(z36, 0xB1), z182);
        const __m512 z203 = _mm512_fmadd_ps(_mm512_set1_ps(0.789140522f), z23, z201);
        const __m512 z204 = _mm512_fnmadd_ps(_ZW9_s, _mm512_permute_ps(z36, 0xB1), z202);
        const __m512 z223 = _mm512_fnmadd_ps(_mm512_set1_ps(0.677281559f), z23, z221);
        const __m512 z224 = _mm512_fnmadd_ps(_ZW25_s, _mm512_permute_ps(z36, 0xB1), z222);
        const __m512 z49 = _mm512_add_ps(z48, z22);
        const __m512 z65 = _mm512_fnmadd_ps(_mm512_set1_ps(0.40169543f), z24, z63);
        const __m512 z66 = _mm512_fnmadd_ps(_ZW11_s, _mm512_permute_ps(z38, 0xB1), z64);
        const __m512 z85 = _mm512_fnmadd_ps(_mm512_set1_ps(0.677281559f), z24, z83);
        const __m512 z86 = _mm512_fmadd_ps(_ZW14_s, _mm512_permute_ps(z38, 0xB1), z84);
        const __m512 z105 = _mm512_fmadd_ps(_mm512_set1_ps(0.945817232f), z24, z103);
        const __m512 z106 = _mm512_fmadd_ps(_ZW17_s, _mm512_permute_ps(z38, 0xB1), z104);
        const __m512 z125 = _mm512_fnmadd_ps(_mm512_set1_ps(0.0825793445f), z24, z123);
        const __m512 z126 = _mm512_fnmadd_ps(_ZW15_s, _mm512_permute_ps(z38, 0xB1), z124);
        const __m512 z145 = _mm512_fnmadd_ps(_mm512_set1_ps(0.879473746f), z24, z143);
        const __m512 z146 = _mm512_fmadd_ps(_ZW24_s, _mm512_permute_ps(z38, 0xB1), z144);
        const __m512 z165 = _mm512_fmadd_ps(_mm512_set1_ps(0.789140522f), z24, z163);
        const __m512 z166 = _mm512_fmadd_ps(_ZW23_s, _mm512_permute_ps(z38, 0xB1), z164);
        const __m512 z185 = _mm512_fmadd_ps(_mm512_set1_ps(0.245485485f), z24, z183);
        const __m512 z186 = _mm512_fnmadd_ps(_ZW10_s, _mm512_permute_ps(z38, 0xB1), z184);
        const __m512 z205 = _mm512_fnmadd_ps(_mm512_set1_ps(0.986361325f), z24, z203);
        const __m512 z206 = _mm512_fmadd_ps(_ZW13_s, _mm512_permute_ps(z38, 0xB1), z204);
        const __m512 z225 = _mm512_fmadd_ps(_mm512_set1_ps(0.546948135f), z24, z223);
        const __m512 z226 = _mm512_fmadd_ps(_ZW16_s, _mm512_permute_ps(z38, 0xB1), z224);
        const __m512 z50 = _mm512_add_ps(z49, z23);
        const __m512 z67 = _mm512_fnmadd_ps(_mm512_set1_ps(0.677281559f), z25, z65);
        const __m512 z68 = _mm512_fnmadd_ps(_ZW25_s, _mm512_permute_ps(z40, 0xB1), z66);
        const __m512 z87 = _mm512_fnmadd_ps(_mm512_set1_ps(0.0825793445f), z25, z85);
        const __m512 z88 = _mm512_fmadd_ps(_ZW15_s, _mm512_permute_ps(z40, 0xB1), z86);
        const __m512 z107 = _mm512_fmadd_ps(_mm512_set1_ps(0.789140522f), z25, z105);
        const __m512 z108 = _mm512_fnmadd_ps(_ZW9_s, _mm512_permute_ps(z40, 0xB1), z106);
        const __m512 z127 = _mm512_fnmadd_ps(_mm512_set1_ps(0.986361325f), z25, z125);
        const __m512 z128 = _mm512_fnmadd_ps(_ZW19_s, _mm512_permute_ps(z40, 0xB1), z126);
        const __m512 z147 = _mm512_fmadd_ps(_mm512_set1_ps(0.546948135f), z25, z145);
        const __m512 z148 = _mm512_fmadd_ps(_ZW16_s, _mm512_permute_ps(z40, 0xB1), z146);
        const __m512 z167 = _mm512_fmadd_ps(_mm512_set1_ps(0.245485485f), z25, z165);
        const __m512 z168 = _mm512_fnmadd_ps(_ZW10_s, _mm512_permute_ps(z40, 0xB1), z166);
        const __m512 z187 = _mm512_fnmadd_ps(_mm512_set1_ps(0.879473746f), z25, z185);
        const __m512 z188 = _mm512_fmadd_ps(_ZW24_s, _mm512_permute_ps(z40, 0xB1), z186);
        const __m512 z207 = _mm512_fmadd_ps(_mm512_set1_ps(0.945817232f), z25, z205);
        const __m512 z208 = _mm512_fmadd_ps(_ZW17_s, _mm512_permute_ps(z40, 0xB1), z206);
        const __m512 z227 = _mm512_fnmadd_ps(_mm512_set1_ps(0.40169543f), z25, z225);
        const __m512 z228 = _mm512_fnmadd_ps(_ZW11_s, _mm512_permute_ps(z40, 0xB1), z226);
        const __m512 z51 = _mm512_add_ps(z50, z24);
        const __m512 z69 = _mm512_fnmadd_ps(_mm512_set1_ps(0.879473746f), z26, z67);
        const __m512 z70 = _mm512_fnmadd_ps(_ZW12_s, _mm512_permute_ps(z42, 0xB1), z68);
        const __m512 z89 = _mm512_fmadd_ps(_mm512_set1_ps(0.546948135f), z26, z87);
        const __m512 z90 = _mm512_fmadd_ps(_ZW16_s, _mm512_permute_ps(z42, 0xB1), z88);
        const __m512 z109 = _mm512_fnmadd_ps(_mm512_set1_ps(0.0825793445f), z26, z107);
        const __m512 z110 = _mm512_fnmadd_ps(_ZW15_s, _mm512_permute_ps(z42, 0xB1), z108);
        const __m512 z129 = _mm512_fnmadd_ps(_mm512_set1_ps(0.40169543f), z26, z127);
        const __m512 z130 = _mm512_fmadd_ps(_ZW22_s, _mm512_permute_ps(z42, 0xB1), z128);
        const __m512 z149 = _mm512_fmadd_ps(_mm512_set1_ps(0.789140522f), z26, z147);
        const __m512 z150 = _mm512_fnmadd_ps(_ZW9_s, _mm512_permute_ps(z42, 0xB1), z148);
        const __m512 z169 = _mm512_fnmadd_ps(_mm512_set1_ps(0.986361325f), z26, z167);
        const __m512 z170 = _mm512_fmadd_ps(_ZW13_s, _mm512_permute_ps(z42, 0xB1), z168);
        const __m512 z189 = _mm512_fmadd_ps(_mm512_set1_ps(0.945817232f), z26, z187);
        const __m512 z190 = _mm512_fmadd_ps(_ZW17_s, _mm512_permute_ps(z42, 0xB1), z188);
        const __m512 z209 = _mm512_fnmadd_ps(_mm512_set1_ps(0.677281559f), z26, z207);
        const __m512 z210 = _mm512_fnmadd_ps(_ZW25_s, _mm512_permute_ps(z42, 0xB1), z208);
        const __m512 z229 = _mm512_fmadd_ps(_mm512_set1_ps(0.245485485f), z26, z227);
        const __m512 z230 = _mm512_fmadd_ps(_ZW20_s, _mm512_permute_ps(z42, 0xB1), z228);
        const __m512 z52 = _mm512_add_ps(z51, z25);
        const __m512 z71 = _mm512_fnmadd_ps(_mm512_set1_ps(0.986361325f), z27, z69);
        const __m512 z72 = _mm512_fnmadd_ps(_ZW19_s, _mm512_permute_ps(z44, 0xB1), z70);
        const __m512 z91 = _mm512_fmadd_ps(_mm512_set1_ps(0.945817232f), z27, z89);
        const __m512 z92 = _mm512_fmadd_ps(_ZW17_s, _mm512_permute_ps(z44, 0xB1), z90);
        const __m512 z111 = _mm512_fnmadd_ps(_mm512_set1_ps(0.879473746f), z27, z109);
        const __m512 z112 = _mm512_fnmadd_ps(_ZW12_s, _mm512_permute_ps(z44, 0xB1), z110);
        const __m512 z131 = _mm512_fmadd_ps(_mm512_set1_ps(0.789140522f), z27, z129);
        const __m512 z132 = _mm512_fmadd_ps(_ZW23_s, _mm512_permute_ps(z44, 0xB1), z130);
        const __m512 z151 = _mm512_fnmadd_ps(_mm512_set1_ps(0.677281559f), z27, z149);
        const __m512 z152 = _mm512_fnmadd_ps(_ZW25_s, _mm512_permute_ps(z44, 0xB1), z150);
        const __m512 z171 = _mm512_fmadd_ps(_mm512_set1_ps(0.546948135f), z27, z169);
        const __m512 z172 = _mm512_fmadd_ps(_ZW16_s, _mm512_permute_ps(z44, 0xB1), z170);
        const __m512 z191 = _mm512_fnmadd_ps(_mm512_set1_ps(0.40169543f), z27, z189);
        const __m512 z192 = _mm512_fnmadd_ps(_ZW11_s, _mm512_permute_ps(z44, 0xB1), z190);
        const __m512 z211 = _mm512_fmadd_ps(_mm512_set1_ps(0.245485485f), z27, z209);
        const __m512 z212 = _mm512_fmadd_ps(_ZW20_s, _mm512_permute_ps(z44, 0xB1), z210);
        const __m512 z231 = _mm512_fnmadd_ps(_mm512_set1_ps(0.0825793445f), z27, z229);
        const __m512 z232 = _mm512_fnmadd_ps(_ZW15_s, _mm512_permute_ps(z44, 0xB1), z230);
        const __m512 z53 = _mm512_add_ps(z52, z26);
        const __m512 z54 = _mm512_add_ps(z53, z27);
        const __m512 z73 = _mm512_sub_ps(z71, z72);
        const __m512 z252 = _mm512_fmaddsub_ps(z73, _mm512_set1_ps(twp[34]), _mm512_mul_ps(_mm512_set1_ps(twp[35]), _mm512_permute_ps(z73, 0xB1)));
        const __m512 z74 = _mm512_add_ps(z71, z72);
        const __m512 z235 = _mm512_fmaddsub_ps(z74, _mm512_set1_ps(twp[0]), _mm512_mul_ps(_mm512_set1_ps(twp[1]), _mm512_permute_ps(z74, 0xB1)));
        const __m512 z93 = _mm512_sub_ps(z91, z92);
        const __m512 z251 = _mm512_fmaddsub_ps(z93, _mm512_set1_ps(twp[32]), _mm512_mul_ps(_mm512_set1_ps(twp[33]), _mm512_permute_ps(z93, 0xB1)));
        const __m512 z94 = _mm512_add_ps(z91, z92);
        const __m512 z236 = _mm512_fmaddsub_ps(z94, _mm512_set1_ps(twp[2]), _mm512_mul_ps(_mm512_set1_ps(twp[3]), _mm512_permute_ps(z94, 0xB1)));
        const __m512 z113 = _mm512_sub_ps(z111, z112);
        const __m512 z250 = _mm512_fmaddsub_ps(z113, _mm512_set1_ps(twp[30]), _mm512_mul_ps(_mm512_set1_ps(twp[31]), _mm512_permute_ps(z113, 0xB1)));
        const __m512 z114 = _mm512_add_ps(z111, z112);
        const __m512 z237 = _mm512_fmaddsub_ps(z114, _mm512_set1_ps(twp[4]), _mm512_mul_ps(_mm512_set1_ps(twp[5]), _mm512_permute_ps(z114, 0xB1)));
        const __m512 z133 = _mm512_sub_ps(z131, z132);
        const __m512 z249 = _mm512_fmaddsub_ps(z133, _mm512_set1_ps(twp[28]), _mm512_mul_ps(_mm512_set1_ps(twp[29]), _mm512_permute_ps(z133, 0xB1)));
        const __m512 z134 = _mm512_add_ps(z131, z132);
        const __m512 z238 = _mm512_fmaddsub_ps(z134, _mm512_set1_ps(twp[6]), _mm512_mul_ps(_mm512_set1_ps(twp[7]), _mm512_permute_ps(z134, 0xB1)));
        const __m512 z153 = _mm512_sub_ps(z151, z152);
        const __m512 z248 = _mm512_fmaddsub_ps(z153, _mm512_set1_ps(twp[26]), _mm512_mul_ps(_mm512_set1_ps(twp[27]), _mm512_permute_ps(z153, 0xB1)));
        const __m512 z154 = _mm512_add_ps(z151, z152);
        const __m512 z239 = _mm512_fmaddsub_ps(z154, _mm512_set1_ps(twp[8]), _mm512_mul_ps(_mm512_set1_ps(twp[9]), _mm512_permute_ps(z154, 0xB1)));
        const __m512 z173 = _mm512_sub_ps(z171, z172);
        const __m512 z247 = _mm512_fmaddsub_ps(z173, _mm512_set1_ps(twp[24]), _mm512_mul_ps(_mm512_set1_ps(twp[25]), _mm512_permute_ps(z173, 0xB1)));
        const __m512 z174 = _mm512_add_ps(z171, z172);
        const __m512 z240 = _mm512_fmaddsub_ps(z174, _mm512_set1_ps(twp[10]), _mm512_mul_ps(_mm512_set1_ps(twp[11]), _mm512_permute_ps(z174, 0xB1)));
        const __m512 z193 = _mm512_sub_ps(z191, z192);
        const __m512 z246 = _mm512_fmaddsub_ps(z193, _mm512_set1_ps(twp[22]), _mm512_mul_ps(_mm512_set1_ps(twp[23]), _mm512_permute_ps(z193, 0xB1)));
        const __m512 z194 = _mm512_add_ps(z191, z192);
        const __m512 z241 = _mm512_fmaddsub_ps(z194, _mm512_set1_ps(twp[12]), _mm512_mul_ps(_mm512_set1_ps(twp[13]), _mm512_permute_ps(z194, 0xB1)));
        const __m512 z213 = _mm512_sub_ps(z211, z212);
        const __m512 z245 = _mm512_fmaddsub_ps(z213, _mm512_set1_ps(twp[20]), _mm512_mul_ps(_mm512_set1_ps(twp[21]), _mm512_permute_ps(z213, 0xB1)));
        const __m512 z214 = _mm512_add_ps(z211, z212);
        const __m512 z242 = _mm512_fmaddsub_ps(z214, _mm512_set1_ps(twp[14]), _mm512_mul_ps(_mm512_set1_ps(twp[15]), _mm512_permute_ps(z214, 0xB1)));
        const __m512 z233 = _mm512_sub_ps(z231, z232);
        const __m512 z244 = _mm512_fmaddsub_ps(z233, _mm512_set1_ps(twp[18]), _mm512_mul_ps(_mm512_set1_ps(twp[19]), _mm512_permute_ps(z233, 0xB1)));
        const __m512 z234 = _mm512_add_ps(z231, z232);
        const __m512 z243 = _mm512_fmaddsub_ps(z234, _mm512_set1_ps(twp[16]), _mm512_mul_ps(_mm512_set1_ps(twp[17]), _mm512_permute_ps(z234, 0xB1)));
        _mm512_mask_storeu_ps(&zout[2*((size_t)0*OLs + k)], _tm, z54);
        _mm512_mask_storeu_ps(&zout[2*((size_t)1*OLs + k)], _tm, z235);
        _mm512_mask_storeu_ps(&zout[2*((size_t)2*OLs + k)], _tm, z236);
        _mm512_mask_storeu_ps(&zout[2*((size_t)3*OLs + k)], _tm, z237);
        _mm512_mask_storeu_ps(&zout[2*((size_t)4*OLs + k)], _tm, z238);
        _mm512_mask_storeu_ps(&zout[2*((size_t)5*OLs + k)], _tm, z239);
        _mm512_mask_storeu_ps(&zout[2*((size_t)6*OLs + k)], _tm, z240);
        _mm512_mask_storeu_ps(&zout[2*((size_t)7*OLs + k)], _tm, z241);
        _mm512_mask_storeu_ps(&zout[2*((size_t)8*OLs + k)], _tm, z242);
        _mm512_mask_storeu_ps(&zout[2*((size_t)9*OLs + k)], _tm, z243);
        _mm512_mask_storeu_ps(&zout[2*((size_t)10*OLs + k)], _tm, z244);
        _mm512_mask_storeu_ps(&zout[2*((size_t)11*OLs + k)], _tm, z245);
        _mm512_mask_storeu_ps(&zout[2*((size_t)12*OLs + k)], _tm, z246);
        _mm512_mask_storeu_ps(&zout[2*((size_t)13*OLs + k)], _tm, z247);
        _mm512_mask_storeu_ps(&zout[2*((size_t)14*OLs + k)], _tm, z248);
        _mm512_mask_storeu_ps(&zout[2*((size_t)15*OLs + k)], _tm, z249);
        _mm512_mask_storeu_ps(&zout[2*((size_t)16*OLs + k)], _tm, z250);
        _mm512_mask_storeu_ps(&zout[2*((size_t)17*OLs + k)], _tm, z251);
        _mm512_mask_storeu_ps(&zout[2*((size_t)18*OLs + k)], _tm, z252);
    }
    twp += 36;
    zin += 2 * Gs;
    zout += 2 * Gs;
    }
}
