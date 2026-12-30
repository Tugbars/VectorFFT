/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix17_z_t2c_bwd_avx512_f32 - one backward stage of radix 17, in place, with one twiddle for
 * each leg and group.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   One call is one stage, in place, over OGs groups that stand Gs apart. For group d the 17 legs
 *   start at zin + 2*(l*Ls + d*Gs), l = 0..16, and `count` is the number of adjacent columns of a
 *   group. Leg l, for l = 1..16, is multiplied by its twiddle, and then the backward DFT of the
 *   legs is taken. Output p goes to the place of leg p. The backward DFT is not normalized. A
 *   column chain of a 2D plan passes the digits of its stage as the groups, with Gs the distance
 *   between two rows; the flat chain passes its blocks.
 *   tw_re holds, for each group d and each leg 1..16, one record [c, s] of two floats: the
 *   twiddle c + i s, which the kernel broadcasts to all the columns. The caller builds the table,
 *   conjugated, and runs the stages of a chain in reverse. tw_im is not used.
 *   Any count of at least 1, for each group. The main loop takes 8 columns for each iteration;
 *   what it leaves: 1 to 7 columns in one masked 512-bit pass.
 *   The odd transform is taken in passes. Pass 1 forms the sums and the differences of the pairs
 *   of legs l and 17 - l, stores output 0, and parks the pairs in the array S[] on the stack. The
 *   later passes each take a block of 6 pairs of outputs p and 17 - p and read the parked values
 *   back. So the kernel holds about 12 values at once, where a body of one pass opens the sums of
 *   all 17 outputs together.
 *
 * Figures, one iteration of the main loop: 8 columns
 *   register width         512 bits (zmm): 16 floats in a register, 32 registers
 *   arithmetic             96: 40 add/sub, 16 mul, 32 fused multiply-add, 8 sign flips
 *   shuffles               24
 *   loads / stores         23 / 34, and 48 broadcasts of a scalar
 *   values alive at once   18 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   gen_radix.exe 17 --cil-t2c --cil-bwd --isa avx512_f32 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m512 _M_RE = { -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f };  /* negate re lanes: x*(+i) */
static const __m512 _ZW0_c = { 0.361241668f, 0.361241668f, 0.361241668f, 0.361241668f, 0.361241668f, 0.361241668f, 0.361241668f, 0.361241668f, 0.361241668f, 0.361241668f, 0.361241668f, 0.361241668f, 0.361241668f, 0.361241668f, 0.361241668f, 0.361241668f };
static const __m512 _ZW0_s = { -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f };
static const __m512 _ZW1_c = { 0.673695624f, 0.673695624f, 0.673695624f, 0.673695624f, 0.673695624f, 0.673695624f, 0.673695624f, 0.673695624f, 0.673695624f, 0.673695624f, 0.673695624f, 0.673695624f, 0.673695624f, 0.673695624f, 0.673695624f, 0.673695624f };
static const __m512 _ZW1_s = { -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f };
static const __m512 _ZW10_c = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW10_s = { -0.798017204f, 0.798017204f, -0.798017204f, 0.798017204f, -0.798017204f, 0.798017204f, -0.798017204f, 0.798017204f, -0.798017204f, 0.798017204f, -0.798017204f, 0.798017204f, -0.798017204f, 0.798017204f, -0.798017204f, 0.798017204f };
static const __m512 _ZW11_c = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW11_s = { -0.183749512f, 0.183749512f, -0.183749512f, 0.183749512f, -0.183749512f, 0.183749512f, -0.183749512f, 0.183749512f, -0.183749512f, 0.183749512f, -0.183749512f, 0.183749512f, -0.183749512f, 0.183749512f, -0.183749512f, 0.183749512f };
static const __m512 _ZW12_c = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW12_s = { -0.526432157f, 0.526432157f, -0.526432157f, 0.526432157f, -0.526432157f, 0.526432157f, -0.526432157f, 0.526432157f, -0.526432157f, 0.526432157f, -0.526432157f, 0.526432157f, -0.526432157f, 0.526432157f, -0.526432157f, 0.526432157f };
static const __m512 _ZW13_c = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW13_s = { -0.961825669f, 0.961825669f, -0.961825669f, 0.961825669f, -0.961825669f, 0.961825669f, -0.961825669f, 0.961825669f, -0.961825669f, 0.961825669f, -0.961825669f, 0.961825669f, -0.961825669f, 0.961825669f, -0.961825669f, 0.961825669f };
static const __m512 _ZW14_c = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW14_s = { -0.895163298f, 0.895163298f, -0.895163298f, 0.895163298f, -0.895163298f, 0.895163298f, -0.895163298f, 0.895163298f, -0.895163298f, 0.895163298f, -0.895163298f, 0.895163298f, -0.895163298f, 0.895163298f, -0.895163298f, 0.895163298f };
static const __m512 _ZW15_c = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW15_s = { -0.361241668f, 0.361241668f, -0.361241668f, 0.361241668f, -0.361241668f, 0.361241668f, -0.361241668f, 0.361241668f, -0.361241668f, 0.361241668f, -0.361241668f, 0.361241668f, -0.361241668f, 0.361241668f, -0.361241668f, 0.361241668f };
static const __m512 _ZW16_c = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW16_s = { -0.895163298f, 0.895163298f, -0.895163298f, 0.895163298f, -0.895163298f, 0.895163298f, -0.895163298f, 0.895163298f, -0.895163298f, 0.895163298f, -0.895163298f, 0.895163298f, -0.895163298f, 0.895163298f, -0.895163298f, 0.895163298f };
static const __m512 _ZW17_c = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW17_s = { -0.183749512f, 0.183749512f, -0.183749512f, 0.183749512f, -0.183749512f, 0.183749512f, -0.183749512f, 0.183749512f, -0.183749512f, 0.183749512f, -0.183749512f, 0.183749512f, -0.183749512f, 0.183749512f, -0.183749512f, 0.183749512f };
static const __m512 _ZW18_c = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW18_s = { -0.673695624f, 0.673695624f, -0.673695624f, 0.673695624f, -0.673695624f, 0.673695624f, -0.673695624f, 0.673695624f, -0.673695624f, 0.673695624f, -0.673695624f, 0.673695624f, -0.673695624f, 0.673695624f, -0.673695624f, 0.673695624f };
static const __m512 _ZW19_c = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW19_s = { -0.361241668f, 0.361241668f, -0.361241668f, 0.361241668f, -0.361241668f, 0.361241668f, -0.361241668f, 0.361241668f, -0.361241668f, 0.361241668f, -0.361241668f, 0.361241668f, -0.361241668f, 0.361241668f, -0.361241668f, 0.361241668f };
static const __m512 _ZW2_c = { 0.895163298f, 0.895163298f, 0.895163298f, 0.895163298f, 0.895163298f, 0.895163298f, 0.895163298f, 0.895163298f, 0.895163298f, 0.895163298f, 0.895163298f, 0.895163298f, 0.895163298f, 0.895163298f, 0.895163298f, 0.895163298f };
static const __m512 _ZW2_s = { -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f };
static const __m512 _ZW20_c = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW20_s = { -0.526432157f, 0.526432157f, -0.526432157f, 0.526432157f, -0.526432157f, 0.526432157f, -0.526432157f, 0.526432157f, -0.526432157f, 0.526432157f, -0.526432157f, 0.526432157f, -0.526432157f, 0.526432157f, -0.526432157f, 0.526432157f };
static const __m512 _ZW21_c = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW21_s = { -0.798017204f, 0.798017204f, -0.798017204f, 0.798017204f, -0.798017204f, 0.798017204f, -0.798017204f, 0.798017204f, -0.798017204f, 0.798017204f, -0.798017204f, 0.798017204f, -0.798017204f, 0.798017204f, -0.798017204f, 0.798017204f };
static const __m512 _ZW3_c = { 0.995734155f, 0.995734155f, 0.995734155f, 0.995734155f, 0.995734155f, 0.995734155f, 0.995734155f, 0.995734155f, 0.995734155f, 0.995734155f, 0.995734155f, 0.995734155f, 0.995734155f, 0.995734155f, 0.995734155f, 0.995734155f };
static const __m512 _ZW3_s = { -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f };
static const __m512 _ZW4_c = { 0.961825669f, 0.961825669f, 0.961825669f, 0.961825669f, 0.961825669f, 0.961825669f, 0.961825669f, 0.961825669f, 0.961825669f, 0.961825669f, 0.961825669f, 0.961825669f, 0.961825669f, 0.961825669f, 0.961825669f, 0.961825669f };
static const __m512 _ZW4_s = { -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f };
static const __m512 _ZW5_c = { 0.798017204f, 0.798017204f, 0.798017204f, 0.798017204f, 0.798017204f, 0.798017204f, 0.798017204f, 0.798017204f, 0.798017204f, 0.798017204f, 0.798017204f, 0.798017204f, 0.798017204f, 0.798017204f, 0.798017204f, 0.798017204f };
static const __m512 _ZW5_s = { -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f };
static const __m512 _ZW6_c = { 0.526432157f, 0.526432157f, 0.526432157f, 0.526432157f, 0.526432157f, 0.526432157f, 0.526432157f, 0.526432157f, 0.526432157f, 0.526432157f, 0.526432157f, 0.526432157f, 0.526432157f, 0.526432157f, 0.526432157f, 0.526432157f };
static const __m512 _ZW6_s = { -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f };
static const __m512 _ZW7_c = { 0.183749512f, 0.183749512f, 0.183749512f, 0.183749512f, 0.183749512f, 0.183749512f, 0.183749512f, 0.183749512f, 0.183749512f, 0.183749512f, 0.183749512f, 0.183749512f, 0.183749512f, 0.183749512f, 0.183749512f, 0.183749512f };
static const __m512 _ZW7_s = { -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f };
static const __m512 _ZW8_c = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW8_s = { -0.673695624f, 0.673695624f, -0.673695624f, 0.673695624f, -0.673695624f, 0.673695624f, -0.673695624f, 0.673695624f, -0.673695624f, 0.673695624f, -0.673695624f, 0.673695624f, -0.673695624f, 0.673695624f, -0.673695624f, 0.673695624f };
static const __m512 _ZW9_c = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW9_s = { -0.995734155f, 0.995734155f, -0.995734155f, 0.995734155f, -0.995734155f, 0.995734155f, -0.995734155f, 0.995734155f, -0.995734155f, 0.995734155f, -0.995734155f, 0.995734155f, -0.995734155f, 0.995734155f, -0.995734155f, 0.995734155f };
/* odd blocked: the weights of output m (row m-1) at term i (column i), cos / sin of 2*pi*((i+1)*m mod 17)/17 */
static const double _ODDC_17[8][8] = {
  { 0.93247222940435581, 0.73900891722065909, 0.44573835577653831, 0.092268359463302016, -0.27366299007208289, -0.60263463637925629, -0.85021713572961399, -0.98297309968390179 },
  { 0.73900891722065909, 0.092268359463302016, -0.60263463637925629, -0.98297309968390179, -0.8502171357296141, -0.27366299007208311, 0.4457383557765377, 0.93247222940435581 },
  { 0.44573835577653831, -0.60263463637925629, -0.98297309968390179, -0.27366299007208311, 0.73900891722065853, 0.93247222940435581, 0.092268359463302016, -0.85021713572961399 },
  { 0.092268359463302016, -0.98297309968390179, -0.27366299007208311, 0.93247222940435581, 0.44573835577653831, -0.85021713572961399, -0.60263463637925718, 0.73900891722065853 },
  { -0.27366299007208289, -0.8502171357296141, 0.73900891722065853, 0.44573835577653831, -0.98297309968390179, 0.092268359463302432, 0.93247222940435581, -0.60263463637925629 },
  { -0.60263463637925629, -0.27366299007208311, 0.93247222940435581, -0.85021713572961399, 0.092268359463302432, 0.73900891722065909, -0.98297309968390179, 0.4457383557765377 },
  { -0.85021713572961399, 0.4457383557765377, 0.092268359463302016, -0.60263463637925718, 0.93247222940435581, -0.98297309968390179, 0.73900891722065853, -0.27366299007208289 },
  { -0.98297309968390179, 0.93247222940435581, -0.85021713572961399, 0.73900891722065853, -0.60263463637925629, 0.4457383557765377, -0.27366299007208289, 0.092268359463302432 }
};
static const double _ODDS_17[8][8] = {
  { 0.36124166618715292, 0.67369564364655721, 0.89516329135506234, 0.99573417629503447, 0.96182564317281904, 0.7980172272802396, 0.52643216287735606, 0.18374951781657037 },
  { 0.67369564364655721, 0.99573417629503447, 0.7980172272802396, 0.18374951781657037, -0.52643216287735584, -0.96182564317281904, -0.89516329135506256, -0.36124166618715303 },
  { 0.89516329135506234, 0.7980172272802396, -0.18374951781657012, -0.96182564317281904, -0.67369564364655776, 0.36124166618715292, 0.99573417629503447, 0.52643216287735606 },
  { 0.99573417629503447, 0.18374951781657037, -0.96182564317281904, -0.36124166618715303, 0.89516329135506234, 0.52643216287735606, -0.79801722728023894, -0.67369564364655776 },
  { 0.96182564317281904, -0.52643216287735584, -0.67369564364655776, 0.89516329135506234, 0.18374951781657037, -0.99573417629503447, 0.36124166618715292, 0.7980172272802396 },
  { 0.7980172272802396, -0.96182564317281904, 0.36124166618715292, 0.52643216287735606, -0.99573417629503447, 0.67369564364655721, 0.18374951781657037, -0.89516329135506256 },
  { 0.52643216287735606, -0.89516329135506256, 0.99573417629503447, -0.79801722728023894, 0.36124166618715292, 0.18374951781657037, -0.67369564364655776, 0.96182564317281904 },
  { 0.18374951781657037, -0.36124166618715303, 0.52643216287735606, -0.67369564364655776, 0.7980172272802396, -0.89516329135506256, 0.96182564317281904, -0.99573417629503447 }
};

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix17_z_t2c_bwd_avx512_f32(
    const float *            zin,
    const float *            zin_unused,
    float       *            zout,
    float       *            zout_unused,
    const float * tw_re, const float * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im;
    float S[272];  /* half-DFT spill: function-scope, L1-hot across iterations */
    const float *twp = tw_re;
    for (size_t d = 0; d < OGs; d++) {
    size_t k = 0;
    for (; k + 8 <= count; k += 8) {
        { /* ODD PASS 1: legs -> X[0], pairs -> S[0..16] */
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
        const __m512 z17 = _mm512_fmaddsub_ps(z1, _mm512_set1_ps(twp[0]), _mm512_mul_ps(_mm512_set1_ps(twp[1]), _mm512_permute_ps(z1, 0xB1)));
        const __m512 z18 = _mm512_fmaddsub_ps(z2, _mm512_set1_ps(twp[2]), _mm512_mul_ps(_mm512_set1_ps(twp[3]), _mm512_permute_ps(z2, 0xB1)));
        const __m512 z19 = _mm512_fmaddsub_ps(z3, _mm512_set1_ps(twp[4]), _mm512_mul_ps(_mm512_set1_ps(twp[5]), _mm512_permute_ps(z3, 0xB1)));
        const __m512 z20 = _mm512_fmaddsub_ps(z4, _mm512_set1_ps(twp[6]), _mm512_mul_ps(_mm512_set1_ps(twp[7]), _mm512_permute_ps(z4, 0xB1)));
        const __m512 z21 = _mm512_fmaddsub_ps(z5, _mm512_set1_ps(twp[8]), _mm512_mul_ps(_mm512_set1_ps(twp[9]), _mm512_permute_ps(z5, 0xB1)));
        const __m512 z22 = _mm512_fmaddsub_ps(z6, _mm512_set1_ps(twp[10]), _mm512_mul_ps(_mm512_set1_ps(twp[11]), _mm512_permute_ps(z6, 0xB1)));
        const __m512 z23 = _mm512_fmaddsub_ps(z7, _mm512_set1_ps(twp[12]), _mm512_mul_ps(_mm512_set1_ps(twp[13]), _mm512_permute_ps(z7, 0xB1)));
        const __m512 z24 = _mm512_fmaddsub_ps(z8, _mm512_set1_ps(twp[14]), _mm512_mul_ps(_mm512_set1_ps(twp[15]), _mm512_permute_ps(z8, 0xB1)));
        const __m512 z25 = _mm512_fmaddsub_ps(z9, _mm512_set1_ps(twp[16]), _mm512_mul_ps(_mm512_set1_ps(twp[17]), _mm512_permute_ps(z9, 0xB1)));
        const __m512 z55 = _mm512_sub_ps(z24, z25);
        const __m512 z56 = _mm512_xor_ps(_mm512_permute_ps(z55, 0xB1), _M_RE);
        const __m512 z40 = _mm512_add_ps(z24, z25);
        const __m512 z26 = _mm512_fmaddsub_ps(z10, _mm512_set1_ps(twp[18]), _mm512_mul_ps(_mm512_set1_ps(twp[19]), _mm512_permute_ps(z10, 0xB1)));
        const __m512 z53 = _mm512_sub_ps(z23, z26);
        const __m512 z54 = _mm512_xor_ps(_mm512_permute_ps(z53, 0xB1), _M_RE);
        const __m512 z39 = _mm512_add_ps(z23, z26);
        const __m512 z27 = _mm512_fmaddsub_ps(z11, _mm512_set1_ps(twp[20]), _mm512_mul_ps(_mm512_set1_ps(twp[21]), _mm512_permute_ps(z11, 0xB1)));
        const __m512 z51 = _mm512_sub_ps(z22, z27);
        const __m512 z52 = _mm512_xor_ps(_mm512_permute_ps(z51, 0xB1), _M_RE);
        const __m512 z38 = _mm512_add_ps(z22, z27);
        const __m512 z28 = _mm512_fmaddsub_ps(z12, _mm512_set1_ps(twp[22]), _mm512_mul_ps(_mm512_set1_ps(twp[23]), _mm512_permute_ps(z12, 0xB1)));
        const __m512 z49 = _mm512_sub_ps(z21, z28);
        const __m512 z50 = _mm512_xor_ps(_mm512_permute_ps(z49, 0xB1), _M_RE);
        const __m512 z37 = _mm512_add_ps(z21, z28);
        const __m512 z29 = _mm512_fmaddsub_ps(z13, _mm512_set1_ps(twp[24]), _mm512_mul_ps(_mm512_set1_ps(twp[25]), _mm512_permute_ps(z13, 0xB1)));
        const __m512 z47 = _mm512_sub_ps(z20, z29);
        const __m512 z48 = _mm512_xor_ps(_mm512_permute_ps(z47, 0xB1), _M_RE);
        const __m512 z36 = _mm512_add_ps(z20, z29);
        const __m512 z30 = _mm512_fmaddsub_ps(z14, _mm512_set1_ps(twp[26]), _mm512_mul_ps(_mm512_set1_ps(twp[27]), _mm512_permute_ps(z14, 0xB1)));
        const __m512 z45 = _mm512_sub_ps(z19, z30);
        const __m512 z46 = _mm512_xor_ps(_mm512_permute_ps(z45, 0xB1), _M_RE);
        const __m512 z35 = _mm512_add_ps(z19, z30);
        const __m512 z31 = _mm512_fmaddsub_ps(z15, _mm512_set1_ps(twp[28]), _mm512_mul_ps(_mm512_set1_ps(twp[29]), _mm512_permute_ps(z15, 0xB1)));
        const __m512 z43 = _mm512_sub_ps(z18, z31);
        const __m512 z44 = _mm512_xor_ps(_mm512_permute_ps(z43, 0xB1), _M_RE);
        const __m512 z34 = _mm512_add_ps(z18, z31);
        const __m512 z32 = _mm512_fmaddsub_ps(z16, _mm512_set1_ps(twp[30]), _mm512_mul_ps(_mm512_set1_ps(twp[31]), _mm512_permute_ps(z16, 0xB1)));
        const __m512 z41 = _mm512_sub_ps(z17, z32);
        const __m512 z42 = _mm512_xor_ps(_mm512_permute_ps(z41, 0xB1), _M_RE);
        const __m512 z33 = _mm512_add_ps(z17, z32);
        const __m512 z57 = _mm512_add_ps(z0, z33);
        const __m512 z58 = _mm512_add_ps(z57, z34);
        const __m512 z59 = _mm512_add_ps(z58, z35);
        const __m512 z60 = _mm512_add_ps(z59, z36);
        const __m512 z61 = _mm512_add_ps(z60, z37);
        const __m512 z62 = _mm512_add_ps(z61, z38);
        const __m512 z63 = _mm512_add_ps(z62, z39);
        const __m512 z64 = _mm512_add_ps(z63, z40);
        _mm512_storeu_ps(&zout[2*((size_t)0*OLs + k)], z64);
        _mm512_storeu_ps(&S[0], z0);
        _mm512_storeu_ps(&S[16], z33);
        _mm512_storeu_ps(&S[32], z34);
        _mm512_storeu_ps(&S[48], z35);
        _mm512_storeu_ps(&S[64], z36);
        _mm512_storeu_ps(&S[80], z37);
        _mm512_storeu_ps(&S[96], z38);
        _mm512_storeu_ps(&S[112], z39);
        _mm512_storeu_ps(&S[128], z40);
        _mm512_storeu_ps(&S[144], z42);
        _mm512_storeu_ps(&S[160], z44);
        _mm512_storeu_ps(&S[176], z46);
        _mm512_storeu_ps(&S[192], z48);
        _mm512_storeu_ps(&S[208], z50);
        _mm512_storeu_ps(&S[224], z52);
        _mm512_storeu_ps(&S[240], z54);
        _mm512_storeu_ps(&S[256], z56);
        }
        { /* ODD PASS 2: output pairs m = 1..4, term loop over S[] */
        const __m512 x0 = _mm512_loadu_ps(&S[0]);
        __m512 p0 = x0;
        __m512 q0 = _mm512_set1_ps(0.0);
        __m512 p1 = x0;
        __m512 q1 = _mm512_set1_ps(0.0);
        __m512 p2 = x0;
        __m512 q2 = _mm512_set1_ps(0.0);
        __m512 p3 = x0;
        __m512 q3 = _mm512_set1_ps(0.0);
        for (int i = 0; i < 8; i++) {
            const __m512 sv = _mm512_loadu_ps(&S[16 * (1 + i)]);
            const __m512 rv = _mm512_loadu_ps(&S[16 * (9 + i)]);
            p0 = _mm512_fmadd_ps(_mm512_set1_ps(_ODDC_17[0][i]), sv, p0);
            q0 = _mm512_fmadd_ps(_mm512_set1_ps(_ODDS_17[0][i]), rv, q0);
            p1 = _mm512_fmadd_ps(_mm512_set1_ps(_ODDC_17[1][i]), sv, p1);
            q1 = _mm512_fmadd_ps(_mm512_set1_ps(_ODDS_17[1][i]), rv, q1);
            p2 = _mm512_fmadd_ps(_mm512_set1_ps(_ODDC_17[2][i]), sv, p2);
            q2 = _mm512_fmadd_ps(_mm512_set1_ps(_ODDS_17[2][i]), rv, q2);
            p3 = _mm512_fmadd_ps(_mm512_set1_ps(_ODDC_17[3][i]), sv, p3);
            q3 = _mm512_fmadd_ps(_mm512_set1_ps(_ODDS_17[3][i]), rv, q3);
        }
        const __m512 a0 = _mm512_add_ps(p0, q0);
        const __m512 b0 = _mm512_sub_ps(p0, q0);
        const __m512 oa0 = a0;
        _mm512_storeu_ps(&zout[2*((size_t)1*OLs + k)], oa0);
        const __m512 ob0 = b0;
        _mm512_storeu_ps(&zout[2*((size_t)16*OLs + k)], ob0);
        const __m512 a1 = _mm512_add_ps(p1, q1);
        const __m512 b1 = _mm512_sub_ps(p1, q1);
        const __m512 oa1 = a1;
        _mm512_storeu_ps(&zout[2*((size_t)2*OLs + k)], oa1);
        const __m512 ob1 = b1;
        _mm512_storeu_ps(&zout[2*((size_t)15*OLs + k)], ob1);
        const __m512 a2 = _mm512_add_ps(p2, q2);
        const __m512 b2 = _mm512_sub_ps(p2, q2);
        const __m512 oa2 = a2;
        _mm512_storeu_ps(&zout[2*((size_t)3*OLs + k)], oa2);
        const __m512 ob2 = b2;
        _mm512_storeu_ps(&zout[2*((size_t)14*OLs + k)], ob2);
        const __m512 a3 = _mm512_add_ps(p3, q3);
        const __m512 b3 = _mm512_sub_ps(p3, q3);
        const __m512 oa3 = a3;
        _mm512_storeu_ps(&zout[2*((size_t)4*OLs + k)], oa3);
        const __m512 ob3 = b3;
        _mm512_storeu_ps(&zout[2*((size_t)13*OLs + k)], ob3);
        }
        { /* ODD PASS 2: output pairs m = 5..8, term loop over S[] */
        const __m512 x0 = _mm512_loadu_ps(&S[0]);
        __m512 p0 = x0;
        __m512 q0 = _mm512_set1_ps(0.0);
        __m512 p1 = x0;
        __m512 q1 = _mm512_set1_ps(0.0);
        __m512 p2 = x0;
        __m512 q2 = _mm512_set1_ps(0.0);
        __m512 p3 = x0;
        __m512 q3 = _mm512_set1_ps(0.0);
        for (int i = 0; i < 8; i++) {
            const __m512 sv = _mm512_loadu_ps(&S[16 * (1 + i)]);
            const __m512 rv = _mm512_loadu_ps(&S[16 * (9 + i)]);
            p0 = _mm512_fmadd_ps(_mm512_set1_ps(_ODDC_17[4][i]), sv, p0);
            q0 = _mm512_fmadd_ps(_mm512_set1_ps(_ODDS_17[4][i]), rv, q0);
            p1 = _mm512_fmadd_ps(_mm512_set1_ps(_ODDC_17[5][i]), sv, p1);
            q1 = _mm512_fmadd_ps(_mm512_set1_ps(_ODDS_17[5][i]), rv, q1);
            p2 = _mm512_fmadd_ps(_mm512_set1_ps(_ODDC_17[6][i]), sv, p2);
            q2 = _mm512_fmadd_ps(_mm512_set1_ps(_ODDS_17[6][i]), rv, q2);
            p3 = _mm512_fmadd_ps(_mm512_set1_ps(_ODDC_17[7][i]), sv, p3);
            q3 = _mm512_fmadd_ps(_mm512_set1_ps(_ODDS_17[7][i]), rv, q3);
        }
        const __m512 a0 = _mm512_add_ps(p0, q0);
        const __m512 b0 = _mm512_sub_ps(p0, q0);
        const __m512 oa0 = a0;
        _mm512_storeu_ps(&zout[2*((size_t)5*OLs + k)], oa0);
        const __m512 ob0 = b0;
        _mm512_storeu_ps(&zout[2*((size_t)12*OLs + k)], ob0);
        const __m512 a1 = _mm512_add_ps(p1, q1);
        const __m512 b1 = _mm512_sub_ps(p1, q1);
        const __m512 oa1 = a1;
        _mm512_storeu_ps(&zout[2*((size_t)6*OLs + k)], oa1);
        const __m512 ob1 = b1;
        _mm512_storeu_ps(&zout[2*((size_t)11*OLs + k)], ob1);
        const __m512 a2 = _mm512_add_ps(p2, q2);
        const __m512 b2 = _mm512_sub_ps(p2, q2);
        const __m512 oa2 = a2;
        _mm512_storeu_ps(&zout[2*((size_t)7*OLs + k)], oa2);
        const __m512 ob2 = b2;
        _mm512_storeu_ps(&zout[2*((size_t)10*OLs + k)], ob2);
        const __m512 a3 = _mm512_add_ps(p3, q3);
        const __m512 b3 = _mm512_sub_ps(p3, q3);
        const __m512 oa3 = a3;
        _mm512_storeu_ps(&zout[2*((size_t)8*OLs + k)], oa3);
        const __m512 ob3 = b3;
        _mm512_storeu_ps(&zout[2*((size_t)9*OLs + k)], ob3);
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
        const __m512 z2 = _mm512_fmaddsub_ps(z1, _mm512_set1_ps(twp[0]), _mm512_mul_ps(_mm512_set1_ps(twp[1]), _mm512_permute_ps(z1, 0xB1)));
        const __m512 z4 = _mm512_fmaddsub_ps(z3, _mm512_set1_ps(twp[2]), _mm512_mul_ps(_mm512_set1_ps(twp[3]), _mm512_permute_ps(z3, 0xB1)));
        const __m512 z6 = _mm512_fmaddsub_ps(z5, _mm512_set1_ps(twp[4]), _mm512_mul_ps(_mm512_set1_ps(twp[5]), _mm512_permute_ps(z5, 0xB1)));
        const __m512 z8 = _mm512_fmaddsub_ps(z7, _mm512_set1_ps(twp[6]), _mm512_mul_ps(_mm512_set1_ps(twp[7]), _mm512_permute_ps(z7, 0xB1)));
        const __m512 z10 = _mm512_fmaddsub_ps(z9, _mm512_set1_ps(twp[8]), _mm512_mul_ps(_mm512_set1_ps(twp[9]), _mm512_permute_ps(z9, 0xB1)));
        const __m512 z12 = _mm512_fmaddsub_ps(z11, _mm512_set1_ps(twp[10]), _mm512_mul_ps(_mm512_set1_ps(twp[11]), _mm512_permute_ps(z11, 0xB1)));
        const __m512 z14 = _mm512_fmaddsub_ps(z13, _mm512_set1_ps(twp[12]), _mm512_mul_ps(_mm512_set1_ps(twp[13]), _mm512_permute_ps(z13, 0xB1)));
        const __m512 z16 = _mm512_fmaddsub_ps(z15, _mm512_set1_ps(twp[14]), _mm512_mul_ps(_mm512_set1_ps(twp[15]), _mm512_permute_ps(z15, 0xB1)));
        const __m512 z18 = _mm512_fmaddsub_ps(z17, _mm512_set1_ps(twp[16]), _mm512_mul_ps(_mm512_set1_ps(twp[17]), _mm512_permute_ps(z17, 0xB1)));
        const __m512 z55 = _mm512_sub_ps(z16, z18);
        const __m512 z40 = _mm512_add_ps(z16, z18);
        const __m512 z20 = _mm512_fmaddsub_ps(z19, _mm512_set1_ps(twp[18]), _mm512_mul_ps(_mm512_set1_ps(twp[19]), _mm512_permute_ps(z19, 0xB1)));
        const __m512 z53 = _mm512_sub_ps(z14, z20);
        const __m512 z39 = _mm512_add_ps(z14, z20);
        const __m512 z22 = _mm512_fmaddsub_ps(z21, _mm512_set1_ps(twp[20]), _mm512_mul_ps(_mm512_set1_ps(twp[21]), _mm512_permute_ps(z21, 0xB1)));
        const __m512 z51 = _mm512_sub_ps(z12, z22);
        const __m512 z38 = _mm512_add_ps(z12, z22);
        const __m512 z24 = _mm512_fmaddsub_ps(z23, _mm512_set1_ps(twp[22]), _mm512_mul_ps(_mm512_set1_ps(twp[23]), _mm512_permute_ps(z23, 0xB1)));
        const __m512 z49 = _mm512_sub_ps(z10, z24);
        const __m512 z37 = _mm512_add_ps(z10, z24);
        const __m512 z26 = _mm512_fmaddsub_ps(z25, _mm512_set1_ps(twp[24]), _mm512_mul_ps(_mm512_set1_ps(twp[25]), _mm512_permute_ps(z25, 0xB1)));
        const __m512 z47 = _mm512_sub_ps(z8, z26);
        const __m512 z36 = _mm512_add_ps(z8, z26);
        const __m512 z28 = _mm512_fmaddsub_ps(z27, _mm512_set1_ps(twp[26]), _mm512_mul_ps(_mm512_set1_ps(twp[27]), _mm512_permute_ps(z27, 0xB1)));
        const __m512 z45 = _mm512_sub_ps(z6, z28);
        const __m512 z35 = _mm512_add_ps(z6, z28);
        const __m512 z30 = _mm512_fmaddsub_ps(z29, _mm512_set1_ps(twp[28]), _mm512_mul_ps(_mm512_set1_ps(twp[29]), _mm512_permute_ps(z29, 0xB1)));
        const __m512 z43 = _mm512_sub_ps(z4, z30);
        const __m512 z34 = _mm512_add_ps(z4, z30);
        const __m512 z32 = _mm512_fmaddsub_ps(z31, _mm512_set1_ps(twp[30]), _mm512_mul_ps(_mm512_set1_ps(twp[31]), _mm512_permute_ps(z31, 0xB1)));
        const __m512 z41 = _mm512_sub_ps(z2, z32);
        const __m512 z33 = _mm512_add_ps(z2, z32);
        const __m512 z42 = _mm512_xor_ps(_mm512_permute_ps(z41, 0xB1), _M_RE);
        const __m512 z65 = _mm512_fmadd_ps(_mm512_set1_ps(0.932472229f), z33, z0);
        const __m512 z66 = _mm512_mul_ps(_ZW0_c, z42);
        const __m512 z83 = _mm512_fmadd_ps(_mm512_set1_ps(0.739008904f), z33, z0);
        const __m512 z84 = _mm512_mul_ps(_ZW1_c, z42);
        const __m512 z101 = _mm512_fmadd_ps(_mm512_set1_ps(0.445738345f), z33, z0);
        const __m512 z102 = _mm512_mul_ps(_ZW2_c, z42);
        const __m512 z119 = _mm512_fmadd_ps(_mm512_set1_ps(0.0922683626f), z33, z0);
        const __m512 z120 = _mm512_mul_ps(_ZW3_c, z42);
        const __m512 z137 = _mm512_fnmadd_ps(_mm512_set1_ps(0.273662984f), z33, z0);
        const __m512 z138 = _mm512_mul_ps(_ZW4_c, z42);
        const __m512 z155 = _mm512_fnmadd_ps(_mm512_set1_ps(0.602634609f), z33, z0);
        const __m512 z156 = _mm512_mul_ps(_ZW5_c, z42);
        const __m512 z173 = _mm512_fnmadd_ps(_mm512_set1_ps(0.850217164f), z33, z0);
        const __m512 z174 = _mm512_mul_ps(_ZW6_c, z42);
        const __m512 z191 = _mm512_fnmadd_ps(_mm512_set1_ps(0.982973099f), z33, z0);
        const __m512 z192 = _mm512_mul_ps(_ZW7_c, z42);
        const __m512 z57 = _mm512_add_ps(z0, z33);
        const __m512 z67 = _mm512_fmadd_ps(_mm512_set1_ps(0.739008904f), z34, z65);
        const __m512 z68 = _mm512_fmadd_ps(_ZW8_s, _mm512_permute_ps(z43, 0xB1), z66);
        const __m512 z85 = _mm512_fmadd_ps(_mm512_set1_ps(0.0922683626f), z34, z83);
        const __m512 z86 = _mm512_fmadd_ps(_ZW9_s, _mm512_permute_ps(z43, 0xB1), z84);
        const __m512 z103 = _mm512_fnmadd_ps(_mm512_set1_ps(0.602634609f), z34, z101);
        const __m512 z104 = _mm512_fmadd_ps(_ZW10_s, _mm512_permute_ps(z43, 0xB1), z102);
        const __m512 z121 = _mm512_fnmadd_ps(_mm512_set1_ps(0.982973099f), z34, z119);
        const __m512 z122 = _mm512_fmadd_ps(_ZW11_s, _mm512_permute_ps(z43, 0xB1), z120);
        const __m512 z139 = _mm512_fnmadd_ps(_mm512_set1_ps(0.850217164f), z34, z137);
        const __m512 z140 = _mm512_fnmadd_ps(_ZW12_s, _mm512_permute_ps(z43, 0xB1), z138);
        const __m512 z157 = _mm512_fnmadd_ps(_mm512_set1_ps(0.273662984f), z34, z155);
        const __m512 z158 = _mm512_fnmadd_ps(_ZW13_s, _mm512_permute_ps(z43, 0xB1), z156);
        const __m512 z175 = _mm512_fmadd_ps(_mm512_set1_ps(0.445738345f), z34, z173);
        const __m512 z176 = _mm512_fnmadd_ps(_ZW14_s, _mm512_permute_ps(z43, 0xB1), z174);
        const __m512 z193 = _mm512_fmadd_ps(_mm512_set1_ps(0.932472229f), z34, z191);
        const __m512 z194 = _mm512_fnmadd_ps(_ZW15_s, _mm512_permute_ps(z43, 0xB1), z192);
        const __m512 z58 = _mm512_add_ps(z57, z34);
        const __m512 z69 = _mm512_fmadd_ps(_mm512_set1_ps(0.445738345f), z35, z67);
        const __m512 z70 = _mm512_fmadd_ps(_ZW16_s, _mm512_permute_ps(z45, 0xB1), z68);
        const __m512 z87 = _mm512_fnmadd_ps(_mm512_set1_ps(0.602634609f), z35, z85);
        const __m512 z88 = _mm512_fmadd_ps(_ZW10_s, _mm512_permute_ps(z45, 0xB1), z86);
        const __m512 z105 = _mm512_fnmadd_ps(_mm512_set1_ps(0.982973099f), z35, z103);
        const __m512 z106 = _mm512_fnmadd_ps(_ZW17_s, _mm512_permute_ps(z45, 0xB1), z104);
        const __m512 z123 = _mm512_fnmadd_ps(_mm512_set1_ps(0.273662984f), z35, z121);
        const __m512 z124 = _mm512_fnmadd_ps(_ZW13_s, _mm512_permute_ps(z45, 0xB1), z122);
        const __m512 z141 = _mm512_fmadd_ps(_mm512_set1_ps(0.739008904f), z35, z139);
        const __m512 z142 = _mm512_fnmadd_ps(_ZW18_s, _mm512_permute_ps(z45, 0xB1), z140);
        const __m512 z159 = _mm512_fmadd_ps(_mm512_set1_ps(0.932472229f), z35, z157);
        const __m512 z160 = _mm512_fmadd_ps(_ZW19_s, _mm512_permute_ps(z45, 0xB1), z158);
        const __m512 z177 = _mm512_fmadd_ps(_mm512_set1_ps(0.0922683626f), z35, z175);
        const __m512 z178 = _mm512_fmadd_ps(_ZW9_s, _mm512_permute_ps(z45, 0xB1), z176);
        const __m512 z195 = _mm512_fnmadd_ps(_mm512_set1_ps(0.850217164f), z35, z193);
        const __m512 z196 = _mm512_fmadd_ps(_ZW20_s, _mm512_permute_ps(z45, 0xB1), z194);
        const __m512 z59 = _mm512_add_ps(z58, z35);
        const __m512 z71 = _mm512_fmadd_ps(_mm512_set1_ps(0.0922683626f), z36, z69);
        const __m512 z72 = _mm512_fmadd_ps(_ZW9_s, _mm512_permute_ps(z47, 0xB1), z70);
        const __m512 z89 = _mm512_fnmadd_ps(_mm512_set1_ps(0.982973099f), z36, z87);
        const __m512 z90 = _mm512_fmadd_ps(_ZW11_s, _mm512_permute_ps(z47, 0xB1), z88);
        const __m512 z107 = _mm512_fnmadd_ps(_mm512_set1_ps(0.273662984f), z36, z105);
        const __m512 z108 = _mm512_fnmadd_ps(_ZW13_s, _mm512_permute_ps(z47, 0xB1), z106);
        const __m512 z125 = _mm512_fmadd_ps(_mm512_set1_ps(0.932472229f), z36, z123);
        const __m512 z126 = _mm512_fnmadd_ps(_ZW15_s, _mm512_permute_ps(z47, 0xB1), z124);
        const __m512 z143 = _mm512_fmadd_ps(_mm512_set1_ps(0.445738345f), z36, z141);
        const __m512 z144 = _mm512_fmadd_ps(_ZW16_s, _mm512_permute_ps(z47, 0xB1), z142);
        const __m512 z161 = _mm512_fnmadd_ps(_mm512_set1_ps(0.850217164f), z36, z159);
        const __m512 z162 = _mm512_fmadd_ps(_ZW20_s, _mm512_permute_ps(z47, 0xB1), z160);
        const __m512 z179 = _mm512_fnmadd_ps(_mm512_set1_ps(0.602634609f), z36, z177);
        const __m512 z180 = _mm512_fnmadd_ps(_ZW21_s, _mm512_permute_ps(z47, 0xB1), z178);
        const __m512 z197 = _mm512_fmadd_ps(_mm512_set1_ps(0.739008904f), z36, z195);
        const __m512 z198 = _mm512_fnmadd_ps(_ZW18_s, _mm512_permute_ps(z47, 0xB1), z196);
        const __m512 z60 = _mm512_add_ps(z59, z36);
        const __m512 z73 = _mm512_fnmadd_ps(_mm512_set1_ps(0.273662984f), z37, z71);
        const __m512 z74 = _mm512_fmadd_ps(_ZW13_s, _mm512_permute_ps(z49, 0xB1), z72);
        const __m512 z91 = _mm512_fnmadd_ps(_mm512_set1_ps(0.850217164f), z37, z89);
        const __m512 z92 = _mm512_fnmadd_ps(_ZW12_s, _mm512_permute_ps(z49, 0xB1), z90);
        const __m512 z109 = _mm512_fmadd_ps(_mm512_set1_ps(0.739008904f), z37, z107);
        const __m512 z110 = _mm512_fnmadd_ps(_ZW18_s, _mm512_permute_ps(z49, 0xB1), z108);
        const __m512 z127 = _mm512_fmadd_ps(_mm512_set1_ps(0.445738345f), z37, z125);
        const __m512 z128 = _mm512_fmadd_ps(_ZW16_s, _mm512_permute_ps(z49, 0xB1), z126);
        const __m512 z145 = _mm512_fnmadd_ps(_mm512_set1_ps(0.982973099f), z37, z143);
        const __m512 z146 = _mm512_fmadd_ps(_ZW11_s, _mm512_permute_ps(z49, 0xB1), z144);
        const __m512 z163 = _mm512_fmadd_ps(_mm512_set1_ps(0.0922683626f), z37, z161);
        const __m512 z164 = _mm512_fnmadd_ps(_ZW9_s, _mm512_permute_ps(z49, 0xB1), z162);
        const __m512 z181 = _mm512_fmadd_ps(_mm512_set1_ps(0.932472229f), z37, z179);
        const __m512 z182 = _mm512_fmadd_ps(_ZW19_s, _mm512_permute_ps(z49, 0xB1), z180);
        const __m512 z199 = _mm512_fnmadd_ps(_mm512_set1_ps(0.602634609f), z37, z197);
        const __m512 z200 = _mm512_fmadd_ps(_ZW10_s, _mm512_permute_ps(z49, 0xB1), z198);
        const __m512 z61 = _mm512_add_ps(z60, z37);
        const __m512 z75 = _mm512_fnmadd_ps(_mm512_set1_ps(0.602634609f), z38, z73);
        const __m512 z76 = _mm512_fmadd_ps(_ZW10_s, _mm512_permute_ps(z51, 0xB1), z74);
        const __m512 z93 = _mm512_fnmadd_ps(_mm512_set1_ps(0.273662984f), z38, z91);
        const __m512 z94 = _mm512_fnmadd_ps(_ZW13_s, _mm512_permute_ps(z51, 0xB1), z92);
        const __m512 z111 = _mm512_fmadd_ps(_mm512_set1_ps(0.932472229f), z38, z109);
        const __m512 z112 = _mm512_fmadd_ps(_ZW19_s, _mm512_permute_ps(z51, 0xB1), z110);
        const __m512 z129 = _mm512_fnmadd_ps(_mm512_set1_ps(0.850217164f), z38, z127);
        const __m512 z130 = _mm512_fmadd_ps(_ZW20_s, _mm512_permute_ps(z51, 0xB1), z128);
        const __m512 z147 = _mm512_fmadd_ps(_mm512_set1_ps(0.0922683626f), z38, z145);
        const __m512 z148 = _mm512_fnmadd_ps(_ZW9_s, _mm512_permute_ps(z51, 0xB1), z146);
        const __m512 z165 = _mm512_fmadd_ps(_mm512_set1_ps(0.739008904f), z38, z163);
        const __m512 z166 = _mm512_fmadd_ps(_ZW8_s, _mm512_permute_ps(z51, 0xB1), z164);
        const __m512 z183 = _mm512_fnmadd_ps(_mm512_set1_ps(0.982973099f), z38, z181);
        const __m512 z184 = _mm512_fmadd_ps(_ZW11_s, _mm512_permute_ps(z51, 0xB1), z182);
        const __m512 z201 = _mm512_fmadd_ps(_mm512_set1_ps(0.445738345f), z38, z199);
        const __m512 z202 = _mm512_fnmadd_ps(_ZW14_s, _mm512_permute_ps(z51, 0xB1), z200);
        const __m512 z62 = _mm512_add_ps(z61, z38);
        const __m512 z77 = _mm512_fnmadd_ps(_mm512_set1_ps(0.850217164f), z39, z75);
        const __m512 z78 = _mm512_fmadd_ps(_ZW20_s, _mm512_permute_ps(z53, 0xB1), z76);
        const __m512 z95 = _mm512_fmadd_ps(_mm512_set1_ps(0.445738345f), z39, z93);
        const __m512 z96 = _mm512_fnmadd_ps(_ZW14_s, _mm512_permute_ps(z53, 0xB1), z94);
        const __m512 z113 = _mm512_fmadd_ps(_mm512_set1_ps(0.0922683626f), z39, z111);
        const __m512 z114 = _mm512_fmadd_ps(_ZW9_s, _mm512_permute_ps(z53, 0xB1), z112);
        const __m512 z131 = _mm512_fnmadd_ps(_mm512_set1_ps(0.602634609f), z39, z129);
        const __m512 z132 = _mm512_fnmadd_ps(_ZW21_s, _mm512_permute_ps(z53, 0xB1), z130);
        const __m512 z149 = _mm512_fmadd_ps(_mm512_set1_ps(0.932472229f), z39, z147);
        const __m512 z150 = _mm512_fmadd_ps(_ZW19_s, _mm512_permute_ps(z53, 0xB1), z148);
        const __m512 z167 = _mm512_fnmadd_ps(_mm512_set1_ps(0.982973099f), z39, z165);
        const __m512 z168 = _mm512_fmadd_ps(_ZW11_s, _mm512_permute_ps(z53, 0xB1), z166);
        const __m512 z185 = _mm512_fmadd_ps(_mm512_set1_ps(0.739008904f), z39, z183);
        const __m512 z186 = _mm512_fnmadd_ps(_ZW18_s, _mm512_permute_ps(z53, 0xB1), z184);
        const __m512 z203 = _mm512_fnmadd_ps(_mm512_set1_ps(0.273662984f), z39, z201);
        const __m512 z204 = _mm512_fmadd_ps(_ZW13_s, _mm512_permute_ps(z53, 0xB1), z202);
        const __m512 z63 = _mm512_add_ps(z62, z39);
        const __m512 z64 = _mm512_add_ps(z63, z40);
        const __m512 z79 = _mm512_fnmadd_ps(_mm512_set1_ps(0.982973099f), z40, z77);
        const __m512 z80 = _mm512_fmadd_ps(_ZW11_s, _mm512_permute_ps(z55, 0xB1), z78);
        const __m512 z81 = _mm512_sub_ps(z79, z80);
        const __m512 z82 = _mm512_add_ps(z79, z80);
        const __m512 z97 = _mm512_fmadd_ps(_mm512_set1_ps(0.932472229f), z40, z95);
        const __m512 z98 = _mm512_fnmadd_ps(_ZW15_s, _mm512_permute_ps(z55, 0xB1), z96);
        const __m512 z99 = _mm512_sub_ps(z97, z98);
        const __m512 z100 = _mm512_add_ps(z97, z98);
        const __m512 z115 = _mm512_fnmadd_ps(_mm512_set1_ps(0.850217164f), z40, z113);
        const __m512 z116 = _mm512_fmadd_ps(_ZW20_s, _mm512_permute_ps(z55, 0xB1), z114);
        const __m512 z117 = _mm512_sub_ps(z115, z116);
        const __m512 z118 = _mm512_add_ps(z115, z116);
        const __m512 z133 = _mm512_fmadd_ps(_mm512_set1_ps(0.739008904f), z40, z131);
        const __m512 z134 = _mm512_fnmadd_ps(_ZW18_s, _mm512_permute_ps(z55, 0xB1), z132);
        const __m512 z135 = _mm512_sub_ps(z133, z134);
        const __m512 z136 = _mm512_add_ps(z133, z134);
        const __m512 z151 = _mm512_fnmadd_ps(_mm512_set1_ps(0.602634609f), z40, z149);
        const __m512 z152 = _mm512_fmadd_ps(_ZW10_s, _mm512_permute_ps(z55, 0xB1), z150);
        const __m512 z153 = _mm512_sub_ps(z151, z152);
        const __m512 z154 = _mm512_add_ps(z151, z152);
        const __m512 z169 = _mm512_fmadd_ps(_mm512_set1_ps(0.445738345f), z40, z167);
        const __m512 z170 = _mm512_fnmadd_ps(_ZW14_s, _mm512_permute_ps(z55, 0xB1), z168);
        const __m512 z171 = _mm512_sub_ps(z169, z170);
        const __m512 z172 = _mm512_add_ps(z169, z170);
        const __m512 z187 = _mm512_fnmadd_ps(_mm512_set1_ps(0.273662984f), z40, z185);
        const __m512 z188 = _mm512_fmadd_ps(_ZW13_s, _mm512_permute_ps(z55, 0xB1), z186);
        const __m512 z189 = _mm512_sub_ps(z187, z188);
        const __m512 z190 = _mm512_add_ps(z187, z188);
        const __m512 z205 = _mm512_fmadd_ps(_mm512_set1_ps(0.0922683626f), z40, z203);
        const __m512 z206 = _mm512_fnmadd_ps(_ZW9_s, _mm512_permute_ps(z55, 0xB1), z204);
        const __m512 z207 = _mm512_sub_ps(z205, z206);
        const __m512 z208 = _mm512_add_ps(z205, z206);
        _mm512_mask_storeu_ps(&zout[2*((size_t)0*OLs + k)], _tm, z64);
        _mm512_mask_storeu_ps(&zout[2*((size_t)1*OLs + k)], _tm, z82);
        _mm512_mask_storeu_ps(&zout[2*((size_t)2*OLs + k)], _tm, z100);
        _mm512_mask_storeu_ps(&zout[2*((size_t)3*OLs + k)], _tm, z118);
        _mm512_mask_storeu_ps(&zout[2*((size_t)4*OLs + k)], _tm, z136);
        _mm512_mask_storeu_ps(&zout[2*((size_t)5*OLs + k)], _tm, z154);
        _mm512_mask_storeu_ps(&zout[2*((size_t)6*OLs + k)], _tm, z172);
        _mm512_mask_storeu_ps(&zout[2*((size_t)7*OLs + k)], _tm, z190);
        _mm512_mask_storeu_ps(&zout[2*((size_t)8*OLs + k)], _tm, z208);
        _mm512_mask_storeu_ps(&zout[2*((size_t)9*OLs + k)], _tm, z207);
        _mm512_mask_storeu_ps(&zout[2*((size_t)10*OLs + k)], _tm, z189);
        _mm512_mask_storeu_ps(&zout[2*((size_t)11*OLs + k)], _tm, z171);
        _mm512_mask_storeu_ps(&zout[2*((size_t)12*OLs + k)], _tm, z153);
        _mm512_mask_storeu_ps(&zout[2*((size_t)13*OLs + k)], _tm, z135);
        _mm512_mask_storeu_ps(&zout[2*((size_t)14*OLs + k)], _tm, z117);
        _mm512_mask_storeu_ps(&zout[2*((size_t)15*OLs + k)], _tm, z99);
        _mm512_mask_storeu_ps(&zout[2*((size_t)16*OLs + k)], _tm, z81);
    }
    twp += 32;
    zin += 2 * Gs;
    zout += 2 * Gs;
    }
}
