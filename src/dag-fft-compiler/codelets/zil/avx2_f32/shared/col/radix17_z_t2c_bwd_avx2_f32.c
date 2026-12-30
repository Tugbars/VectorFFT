/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix17_z_t2c_bwd_avx2_f32 - one backward stage of radix 17, in place, with one twiddle for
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
 *   Any count of at least 1, for each group. The main loop takes 4 columns for each iteration;
 *   what it leaves: two columns in one 128-bit pass, and then one in a 64-bit pass.
 *   The odd transform is taken in passes. Pass 1 forms the sums and the differences of the pairs
 *   of legs l and 17 - l, stores output 0, and parks the pairs in the array S[] on the stack. The
 *   later passes each take a block of 6 pairs of outputs p and 17 - p and read the parked values
 *   back. So the kernel holds about 12 values at once, where a body of one pass opens the sums of
 *   all 17 outputs together.
 *
 * Figures, one iteration of the main loop: 4 columns
 *   register width         256 bits (ymm): 8 floats in a register, 16 registers
 *   arithmetic             96: 40 add/sub, 16 mul, 32 fused multiply-add, 8 sign flips
 *   shuffles               24
 *   loads / stores         23 / 34, and 48 broadcasts of a scalar
 *   values alive at once   18 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   gen_radix.exe 17 --cil-t2c --cil-bwd --isa avx2_f32 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m256 _M_RE = { -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f };  /* negate re lanes: x*(+i) */
static const __m128 _M_RE_n = { -0.0f, 0.0f, -0.0f, 0.0f };  /* 128-bit tail twin (both narrow arms) */
static const __m128 _ZW0_c = { 0.361241668f, 0.361241668f, 0.361241668f, 0.361241668f };
static const __m128 _ZW0_s = { -0.0f, 0.0f, -0.0f, 0.0f };
static const __m128 _ZW1_c = { 0.673695624f, 0.673695624f, 0.673695624f, 0.673695624f };
static const __m128 _ZW1_s = { -0.0f, 0.0f, -0.0f, 0.0f };
static const __m128 _ZW10_c = { 1.0f, 1.0f, 1.0f, 1.0f };
static const __m128 _ZW10_s = { -0.798017204f, 0.798017204f, -0.798017204f, 0.798017204f };
static const __m128 _ZW11_c = { 1.0f, 1.0f, 1.0f, 1.0f };
static const __m128 _ZW11_s = { -0.183749512f, 0.183749512f, -0.183749512f, 0.183749512f };
static const __m128 _ZW12_c = { 1.0f, 1.0f, 1.0f, 1.0f };
static const __m128 _ZW12_s = { -0.526432157f, 0.526432157f, -0.526432157f, 0.526432157f };
static const __m128 _ZW13_c = { 1.0f, 1.0f, 1.0f, 1.0f };
static const __m128 _ZW13_s = { -0.961825669f, 0.961825669f, -0.961825669f, 0.961825669f };
static const __m128 _ZW14_c = { 1.0f, 1.0f, 1.0f, 1.0f };
static const __m128 _ZW14_s = { -0.895163298f, 0.895163298f, -0.895163298f, 0.895163298f };
static const __m128 _ZW15_c = { 1.0f, 1.0f, 1.0f, 1.0f };
static const __m128 _ZW15_s = { -0.361241668f, 0.361241668f, -0.361241668f, 0.361241668f };
static const __m128 _ZW16_c = { 1.0f, 1.0f, 1.0f, 1.0f };
static const __m128 _ZW16_s = { -0.895163298f, 0.895163298f, -0.895163298f, 0.895163298f };
static const __m128 _ZW17_c = { 1.0f, 1.0f, 1.0f, 1.0f };
static const __m128 _ZW17_s = { -0.183749512f, 0.183749512f, -0.183749512f, 0.183749512f };
static const __m128 _ZW18_c = { 1.0f, 1.0f, 1.0f, 1.0f };
static const __m128 _ZW18_s = { -0.673695624f, 0.673695624f, -0.673695624f, 0.673695624f };
static const __m128 _ZW19_c = { 1.0f, 1.0f, 1.0f, 1.0f };
static const __m128 _ZW19_s = { -0.361241668f, 0.361241668f, -0.361241668f, 0.361241668f };
static const __m128 _ZW2_c = { 0.895163298f, 0.895163298f, 0.895163298f, 0.895163298f };
static const __m128 _ZW2_s = { -0.0f, 0.0f, -0.0f, 0.0f };
static const __m128 _ZW20_c = { 1.0f, 1.0f, 1.0f, 1.0f };
static const __m128 _ZW20_s = { -0.526432157f, 0.526432157f, -0.526432157f, 0.526432157f };
static const __m128 _ZW21_c = { 1.0f, 1.0f, 1.0f, 1.0f };
static const __m128 _ZW21_s = { -0.798017204f, 0.798017204f, -0.798017204f, 0.798017204f };
static const __m128 _ZW22_c = { 0.361241668f, 0.361241668f };
static const __m128 _ZW22_s = { -0.0f, 0.0f };
static const __m128 _ZW23_c = { 0.673695624f, 0.673695624f };
static const __m128 _ZW23_s = { -0.0f, 0.0f };
static const __m128 _ZW24_c = { 0.895163298f, 0.895163298f };
static const __m128 _ZW24_s = { -0.0f, 0.0f };
static const __m128 _ZW25_c = { 0.995734155f, 0.995734155f };
static const __m128 _ZW25_s = { -0.0f, 0.0f };
static const __m128 _ZW26_c = { 0.961825669f, 0.961825669f };
static const __m128 _ZW26_s = { -0.0f, 0.0f };
static const __m128 _ZW27_c = { 0.798017204f, 0.798017204f };
static const __m128 _ZW27_s = { -0.0f, 0.0f };
static const __m128 _ZW28_c = { 0.526432157f, 0.526432157f };
static const __m128 _ZW28_s = { -0.0f, 0.0f };
static const __m128 _ZW29_c = { 0.183749512f, 0.183749512f };
static const __m128 _ZW29_s = { -0.0f, 0.0f };
static const __m128 _ZW3_c = { 0.995734155f, 0.995734155f, 0.995734155f, 0.995734155f };
static const __m128 _ZW3_s = { -0.0f, 0.0f, -0.0f, 0.0f };
static const __m128 _ZW30_c = { 1.0f, 1.0f };
static const __m128 _ZW30_s = { -0.673695624f, 0.673695624f };
static const __m128 _ZW31_c = { 1.0f, 1.0f };
static const __m128 _ZW31_s = { -0.995734155f, 0.995734155f };
static const __m128 _ZW32_c = { 1.0f, 1.0f };
static const __m128 _ZW32_s = { -0.798017204f, 0.798017204f };
static const __m128 _ZW33_c = { 1.0f, 1.0f };
static const __m128 _ZW33_s = { -0.183749512f, 0.183749512f };
static const __m128 _ZW34_c = { 1.0f, 1.0f };
static const __m128 _ZW34_s = { -0.526432157f, 0.526432157f };
static const __m128 _ZW35_c = { 1.0f, 1.0f };
static const __m128 _ZW35_s = { -0.961825669f, 0.961825669f };
static const __m128 _ZW36_c = { 1.0f, 1.0f };
static const __m128 _ZW36_s = { -0.895163298f, 0.895163298f };
static const __m128 _ZW37_c = { 1.0f, 1.0f };
static const __m128 _ZW37_s = { -0.361241668f, 0.361241668f };
static const __m128 _ZW38_c = { 1.0f, 1.0f };
static const __m128 _ZW38_s = { -0.895163298f, 0.895163298f };
static const __m128 _ZW39_c = { 1.0f, 1.0f };
static const __m128 _ZW39_s = { -0.183749512f, 0.183749512f };
static const __m128 _ZW4_c = { 0.961825669f, 0.961825669f, 0.961825669f, 0.961825669f };
static const __m128 _ZW4_s = { -0.0f, 0.0f, -0.0f, 0.0f };
static const __m128 _ZW40_c = { 1.0f, 1.0f };
static const __m128 _ZW40_s = { -0.673695624f, 0.673695624f };
static const __m128 _ZW41_c = { 1.0f, 1.0f };
static const __m128 _ZW41_s = { -0.361241668f, 0.361241668f };
static const __m128 _ZW42_c = { 1.0f, 1.0f };
static const __m128 _ZW42_s = { -0.526432157f, 0.526432157f };
static const __m128 _ZW43_c = { 1.0f, 1.0f };
static const __m128 _ZW43_s = { -0.798017204f, 0.798017204f };
static const __m128 _ZW5_c = { 0.798017204f, 0.798017204f, 0.798017204f, 0.798017204f };
static const __m128 _ZW5_s = { -0.0f, 0.0f, -0.0f, 0.0f };
static const __m128 _ZW6_c = { 0.526432157f, 0.526432157f, 0.526432157f, 0.526432157f };
static const __m128 _ZW6_s = { -0.0f, 0.0f, -0.0f, 0.0f };
static const __m128 _ZW7_c = { 0.183749512f, 0.183749512f, 0.183749512f, 0.183749512f };
static const __m128 _ZW7_s = { -0.0f, 0.0f, -0.0f, 0.0f };
static const __m128 _ZW8_c = { 1.0f, 1.0f, 1.0f, 1.0f };
static const __m128 _ZW8_s = { -0.673695624f, 0.673695624f, -0.673695624f, 0.673695624f };
static const __m128 _ZW9_c = { 1.0f, 1.0f, 1.0f, 1.0f };
static const __m128 _ZW9_s = { -0.995734155f, 0.995734155f, -0.995734155f, 0.995734155f };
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

__attribute__((target("avx2,fma")))
void radix17_z_t2c_bwd_avx2_f32(
    const float *            zin,
    const float *            zin_unused,
    float       *            zout,
    float       *            zout_unused,
    const float * tw_re, const float * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im;
    float S[136];  /* half-DFT spill: function-scope, L1-hot across iterations */
    const float *twp = tw_re;
    for (size_t d = 0; d < OGs; d++) {
    size_t k = 0;
    for (; k + 4 <= count; k += 4) {
        { /* ODD PASS 1: legs -> X[0], pairs -> S[0..16] */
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
        const __m256 z17 = _mm256_fmaddsub_ps(z1, _mm256_set1_ps(twp[0]), _mm256_mul_ps(_mm256_set1_ps(twp[1]), _mm256_permute_ps(z1, 0xB1)));
        const __m256 z18 = _mm256_fmaddsub_ps(z2, _mm256_set1_ps(twp[2]), _mm256_mul_ps(_mm256_set1_ps(twp[3]), _mm256_permute_ps(z2, 0xB1)));
        const __m256 z19 = _mm256_fmaddsub_ps(z3, _mm256_set1_ps(twp[4]), _mm256_mul_ps(_mm256_set1_ps(twp[5]), _mm256_permute_ps(z3, 0xB1)));
        const __m256 z20 = _mm256_fmaddsub_ps(z4, _mm256_set1_ps(twp[6]), _mm256_mul_ps(_mm256_set1_ps(twp[7]), _mm256_permute_ps(z4, 0xB1)));
        const __m256 z21 = _mm256_fmaddsub_ps(z5, _mm256_set1_ps(twp[8]), _mm256_mul_ps(_mm256_set1_ps(twp[9]), _mm256_permute_ps(z5, 0xB1)));
        const __m256 z22 = _mm256_fmaddsub_ps(z6, _mm256_set1_ps(twp[10]), _mm256_mul_ps(_mm256_set1_ps(twp[11]), _mm256_permute_ps(z6, 0xB1)));
        const __m256 z23 = _mm256_fmaddsub_ps(z7, _mm256_set1_ps(twp[12]), _mm256_mul_ps(_mm256_set1_ps(twp[13]), _mm256_permute_ps(z7, 0xB1)));
        const __m256 z24 = _mm256_fmaddsub_ps(z8, _mm256_set1_ps(twp[14]), _mm256_mul_ps(_mm256_set1_ps(twp[15]), _mm256_permute_ps(z8, 0xB1)));
        const __m256 z25 = _mm256_fmaddsub_ps(z9, _mm256_set1_ps(twp[16]), _mm256_mul_ps(_mm256_set1_ps(twp[17]), _mm256_permute_ps(z9, 0xB1)));
        const __m256 z55 = _mm256_sub_ps(z24, z25);
        const __m256 z56 = _mm256_xor_ps(_mm256_permute_ps(z55, 0xB1), _M_RE);
        const __m256 z40 = _mm256_add_ps(z24, z25);
        const __m256 z26 = _mm256_fmaddsub_ps(z10, _mm256_set1_ps(twp[18]), _mm256_mul_ps(_mm256_set1_ps(twp[19]), _mm256_permute_ps(z10, 0xB1)));
        const __m256 z53 = _mm256_sub_ps(z23, z26);
        const __m256 z54 = _mm256_xor_ps(_mm256_permute_ps(z53, 0xB1), _M_RE);
        const __m256 z39 = _mm256_add_ps(z23, z26);
        const __m256 z27 = _mm256_fmaddsub_ps(z11, _mm256_set1_ps(twp[20]), _mm256_mul_ps(_mm256_set1_ps(twp[21]), _mm256_permute_ps(z11, 0xB1)));
        const __m256 z51 = _mm256_sub_ps(z22, z27);
        const __m256 z52 = _mm256_xor_ps(_mm256_permute_ps(z51, 0xB1), _M_RE);
        const __m256 z38 = _mm256_add_ps(z22, z27);
        const __m256 z28 = _mm256_fmaddsub_ps(z12, _mm256_set1_ps(twp[22]), _mm256_mul_ps(_mm256_set1_ps(twp[23]), _mm256_permute_ps(z12, 0xB1)));
        const __m256 z49 = _mm256_sub_ps(z21, z28);
        const __m256 z50 = _mm256_xor_ps(_mm256_permute_ps(z49, 0xB1), _M_RE);
        const __m256 z37 = _mm256_add_ps(z21, z28);
        const __m256 z29 = _mm256_fmaddsub_ps(z13, _mm256_set1_ps(twp[24]), _mm256_mul_ps(_mm256_set1_ps(twp[25]), _mm256_permute_ps(z13, 0xB1)));
        const __m256 z47 = _mm256_sub_ps(z20, z29);
        const __m256 z48 = _mm256_xor_ps(_mm256_permute_ps(z47, 0xB1), _M_RE);
        const __m256 z36 = _mm256_add_ps(z20, z29);
        const __m256 z30 = _mm256_fmaddsub_ps(z14, _mm256_set1_ps(twp[26]), _mm256_mul_ps(_mm256_set1_ps(twp[27]), _mm256_permute_ps(z14, 0xB1)));
        const __m256 z45 = _mm256_sub_ps(z19, z30);
        const __m256 z46 = _mm256_xor_ps(_mm256_permute_ps(z45, 0xB1), _M_RE);
        const __m256 z35 = _mm256_add_ps(z19, z30);
        const __m256 z31 = _mm256_fmaddsub_ps(z15, _mm256_set1_ps(twp[28]), _mm256_mul_ps(_mm256_set1_ps(twp[29]), _mm256_permute_ps(z15, 0xB1)));
        const __m256 z43 = _mm256_sub_ps(z18, z31);
        const __m256 z44 = _mm256_xor_ps(_mm256_permute_ps(z43, 0xB1), _M_RE);
        const __m256 z34 = _mm256_add_ps(z18, z31);
        const __m256 z32 = _mm256_fmaddsub_ps(z16, _mm256_set1_ps(twp[30]), _mm256_mul_ps(_mm256_set1_ps(twp[31]), _mm256_permute_ps(z16, 0xB1)));
        const __m256 z41 = _mm256_sub_ps(z17, z32);
        const __m256 z42 = _mm256_xor_ps(_mm256_permute_ps(z41, 0xB1), _M_RE);
        const __m256 z33 = _mm256_add_ps(z17, z32);
        const __m256 z57 = _mm256_add_ps(z0, z33);
        const __m256 z58 = _mm256_add_ps(z57, z34);
        const __m256 z59 = _mm256_add_ps(z58, z35);
        const __m256 z60 = _mm256_add_ps(z59, z36);
        const __m256 z61 = _mm256_add_ps(z60, z37);
        const __m256 z62 = _mm256_add_ps(z61, z38);
        const __m256 z63 = _mm256_add_ps(z62, z39);
        const __m256 z64 = _mm256_add_ps(z63, z40);
        _mm256_storeu_ps(&zout[2*((size_t)0*OLs + k)], z64);
        _mm256_storeu_ps(&S[0], z0);
        _mm256_storeu_ps(&S[8], z33);
        _mm256_storeu_ps(&S[16], z34);
        _mm256_storeu_ps(&S[24], z35);
        _mm256_storeu_ps(&S[32], z36);
        _mm256_storeu_ps(&S[40], z37);
        _mm256_storeu_ps(&S[48], z38);
        _mm256_storeu_ps(&S[56], z39);
        _mm256_storeu_ps(&S[64], z40);
        _mm256_storeu_ps(&S[72], z42);
        _mm256_storeu_ps(&S[80], z44);
        _mm256_storeu_ps(&S[88], z46);
        _mm256_storeu_ps(&S[96], z48);
        _mm256_storeu_ps(&S[104], z50);
        _mm256_storeu_ps(&S[112], z52);
        _mm256_storeu_ps(&S[120], z54);
        _mm256_storeu_ps(&S[128], z56);
        }
        { /* ODD PASS 2: output pairs m = 1..4, term loop over S[] */
        const __m256 x0 = _mm256_loadu_ps(&S[0]);
        __m256 p0 = x0;
        __m256 q0 = _mm256_set1_ps(0.0);
        __m256 p1 = x0;
        __m256 q1 = _mm256_set1_ps(0.0);
        __m256 p2 = x0;
        __m256 q2 = _mm256_set1_ps(0.0);
        __m256 p3 = x0;
        __m256 q3 = _mm256_set1_ps(0.0);
        for (int i = 0; i < 8; i++) {
            const __m256 sv = _mm256_loadu_ps(&S[8 * (1 + i)]);
            const __m256 rv = _mm256_loadu_ps(&S[8 * (9 + i)]);
            p0 = _mm256_fmadd_ps(_mm256_set1_ps(_ODDC_17[0][i]), sv, p0);
            q0 = _mm256_fmadd_ps(_mm256_set1_ps(_ODDS_17[0][i]), rv, q0);
            p1 = _mm256_fmadd_ps(_mm256_set1_ps(_ODDC_17[1][i]), sv, p1);
            q1 = _mm256_fmadd_ps(_mm256_set1_ps(_ODDS_17[1][i]), rv, q1);
            p2 = _mm256_fmadd_ps(_mm256_set1_ps(_ODDC_17[2][i]), sv, p2);
            q2 = _mm256_fmadd_ps(_mm256_set1_ps(_ODDS_17[2][i]), rv, q2);
            p3 = _mm256_fmadd_ps(_mm256_set1_ps(_ODDC_17[3][i]), sv, p3);
            q3 = _mm256_fmadd_ps(_mm256_set1_ps(_ODDS_17[3][i]), rv, q3);
        }
        const __m256 a0 = _mm256_add_ps(p0, q0);
        const __m256 b0 = _mm256_sub_ps(p0, q0);
        const __m256 oa0 = a0;
        _mm256_storeu_ps(&zout[2*((size_t)1*OLs + k)], oa0);
        const __m256 ob0 = b0;
        _mm256_storeu_ps(&zout[2*((size_t)16*OLs + k)], ob0);
        const __m256 a1 = _mm256_add_ps(p1, q1);
        const __m256 b1 = _mm256_sub_ps(p1, q1);
        const __m256 oa1 = a1;
        _mm256_storeu_ps(&zout[2*((size_t)2*OLs + k)], oa1);
        const __m256 ob1 = b1;
        _mm256_storeu_ps(&zout[2*((size_t)15*OLs + k)], ob1);
        const __m256 a2 = _mm256_add_ps(p2, q2);
        const __m256 b2 = _mm256_sub_ps(p2, q2);
        const __m256 oa2 = a2;
        _mm256_storeu_ps(&zout[2*((size_t)3*OLs + k)], oa2);
        const __m256 ob2 = b2;
        _mm256_storeu_ps(&zout[2*((size_t)14*OLs + k)], ob2);
        const __m256 a3 = _mm256_add_ps(p3, q3);
        const __m256 b3 = _mm256_sub_ps(p3, q3);
        const __m256 oa3 = a3;
        _mm256_storeu_ps(&zout[2*((size_t)4*OLs + k)], oa3);
        const __m256 ob3 = b3;
        _mm256_storeu_ps(&zout[2*((size_t)13*OLs + k)], ob3);
        }
        { /* ODD PASS 2: output pairs m = 5..8, term loop over S[] */
        const __m256 x0 = _mm256_loadu_ps(&S[0]);
        __m256 p0 = x0;
        __m256 q0 = _mm256_set1_ps(0.0);
        __m256 p1 = x0;
        __m256 q1 = _mm256_set1_ps(0.0);
        __m256 p2 = x0;
        __m256 q2 = _mm256_set1_ps(0.0);
        __m256 p3 = x0;
        __m256 q3 = _mm256_set1_ps(0.0);
        for (int i = 0; i < 8; i++) {
            const __m256 sv = _mm256_loadu_ps(&S[8 * (1 + i)]);
            const __m256 rv = _mm256_loadu_ps(&S[8 * (9 + i)]);
            p0 = _mm256_fmadd_ps(_mm256_set1_ps(_ODDC_17[4][i]), sv, p0);
            q0 = _mm256_fmadd_ps(_mm256_set1_ps(_ODDS_17[4][i]), rv, q0);
            p1 = _mm256_fmadd_ps(_mm256_set1_ps(_ODDC_17[5][i]), sv, p1);
            q1 = _mm256_fmadd_ps(_mm256_set1_ps(_ODDS_17[5][i]), rv, q1);
            p2 = _mm256_fmadd_ps(_mm256_set1_ps(_ODDC_17[6][i]), sv, p2);
            q2 = _mm256_fmadd_ps(_mm256_set1_ps(_ODDS_17[6][i]), rv, q2);
            p3 = _mm256_fmadd_ps(_mm256_set1_ps(_ODDC_17[7][i]), sv, p3);
            q3 = _mm256_fmadd_ps(_mm256_set1_ps(_ODDS_17[7][i]), rv, q3);
        }
        const __m256 a0 = _mm256_add_ps(p0, q0);
        const __m256 b0 = _mm256_sub_ps(p0, q0);
        const __m256 oa0 = a0;
        _mm256_storeu_ps(&zout[2*((size_t)5*OLs + k)], oa0);
        const __m256 ob0 = b0;
        _mm256_storeu_ps(&zout[2*((size_t)12*OLs + k)], ob0);
        const __m256 a1 = _mm256_add_ps(p1, q1);
        const __m256 b1 = _mm256_sub_ps(p1, q1);
        const __m256 oa1 = a1;
        _mm256_storeu_ps(&zout[2*((size_t)6*OLs + k)], oa1);
        const __m256 ob1 = b1;
        _mm256_storeu_ps(&zout[2*((size_t)11*OLs + k)], ob1);
        const __m256 a2 = _mm256_add_ps(p2, q2);
        const __m256 b2 = _mm256_sub_ps(p2, q2);
        const __m256 oa2 = a2;
        _mm256_storeu_ps(&zout[2*((size_t)7*OLs + k)], oa2);
        const __m256 ob2 = b2;
        _mm256_storeu_ps(&zout[2*((size_t)10*OLs + k)], ob2);
        const __m256 a3 = _mm256_add_ps(p3, q3);
        const __m256 b3 = _mm256_sub_ps(p3, q3);
        const __m256 oa3 = a3;
        _mm256_storeu_ps(&zout[2*((size_t)8*OLs + k)], oa3);
        const __m256 ob3 = b3;
        _mm256_storeu_ps(&zout[2*((size_t)9*OLs + k)], ob3);
        }
    }
    if (k + 2 <= count) {  /* FP32 tail: one 128-bit pass, 2 complex */
        const __m128 z0 = _mm_loadu_ps(&zin[2*((size_t)0*Ls + k)]);
        const __m128 z1 = _mm_loadu_ps(&zin[2*((size_t)1*Ls + k)]);
        const __m128 z3 = _mm_loadu_ps(&zin[2*((size_t)2*Ls + k)]);
        const __m128 z5 = _mm_loadu_ps(&zin[2*((size_t)3*Ls + k)]);
        const __m128 z7 = _mm_loadu_ps(&zin[2*((size_t)4*Ls + k)]);
        const __m128 z9 = _mm_loadu_ps(&zin[2*((size_t)5*Ls + k)]);
        const __m128 z11 = _mm_loadu_ps(&zin[2*((size_t)6*Ls + k)]);
        const __m128 z13 = _mm_loadu_ps(&zin[2*((size_t)7*Ls + k)]);
        const __m128 z15 = _mm_loadu_ps(&zin[2*((size_t)8*Ls + k)]);
        const __m128 z17 = _mm_loadu_ps(&zin[2*((size_t)9*Ls + k)]);
        const __m128 z19 = _mm_loadu_ps(&zin[2*((size_t)10*Ls + k)]);
        const __m128 z21 = _mm_loadu_ps(&zin[2*((size_t)11*Ls + k)]);
        const __m128 z23 = _mm_loadu_ps(&zin[2*((size_t)12*Ls + k)]);
        const __m128 z25 = _mm_loadu_ps(&zin[2*((size_t)13*Ls + k)]);
        const __m128 z27 = _mm_loadu_ps(&zin[2*((size_t)14*Ls + k)]);
        const __m128 z29 = _mm_loadu_ps(&zin[2*((size_t)15*Ls + k)]);
        const __m128 z31 = _mm_loadu_ps(&zin[2*((size_t)16*Ls + k)]);
        const __m128 z2 = _mm_fmaddsub_ps(z1, _mm_set1_ps(twp[0]), _mm_mul_ps(_mm_set1_ps(twp[1]), _mm_permute_ps(z1, 0xB1)));
        const __m128 z4 = _mm_fmaddsub_ps(z3, _mm_set1_ps(twp[2]), _mm_mul_ps(_mm_set1_ps(twp[3]), _mm_permute_ps(z3, 0xB1)));
        const __m128 z6 = _mm_fmaddsub_ps(z5, _mm_set1_ps(twp[4]), _mm_mul_ps(_mm_set1_ps(twp[5]), _mm_permute_ps(z5, 0xB1)));
        const __m128 z8 = _mm_fmaddsub_ps(z7, _mm_set1_ps(twp[6]), _mm_mul_ps(_mm_set1_ps(twp[7]), _mm_permute_ps(z7, 0xB1)));
        const __m128 z10 = _mm_fmaddsub_ps(z9, _mm_set1_ps(twp[8]), _mm_mul_ps(_mm_set1_ps(twp[9]), _mm_permute_ps(z9, 0xB1)));
        const __m128 z12 = _mm_fmaddsub_ps(z11, _mm_set1_ps(twp[10]), _mm_mul_ps(_mm_set1_ps(twp[11]), _mm_permute_ps(z11, 0xB1)));
        const __m128 z14 = _mm_fmaddsub_ps(z13, _mm_set1_ps(twp[12]), _mm_mul_ps(_mm_set1_ps(twp[13]), _mm_permute_ps(z13, 0xB1)));
        const __m128 z16 = _mm_fmaddsub_ps(z15, _mm_set1_ps(twp[14]), _mm_mul_ps(_mm_set1_ps(twp[15]), _mm_permute_ps(z15, 0xB1)));
        const __m128 z18 = _mm_fmaddsub_ps(z17, _mm_set1_ps(twp[16]), _mm_mul_ps(_mm_set1_ps(twp[17]), _mm_permute_ps(z17, 0xB1)));
        const __m128 z55 = _mm_sub_ps(z16, z18);
        const __m128 z40 = _mm_add_ps(z16, z18);
        const __m128 z20 = _mm_fmaddsub_ps(z19, _mm_set1_ps(twp[18]), _mm_mul_ps(_mm_set1_ps(twp[19]), _mm_permute_ps(z19, 0xB1)));
        const __m128 z53 = _mm_sub_ps(z14, z20);
        const __m128 z39 = _mm_add_ps(z14, z20);
        const __m128 z22 = _mm_fmaddsub_ps(z21, _mm_set1_ps(twp[20]), _mm_mul_ps(_mm_set1_ps(twp[21]), _mm_permute_ps(z21, 0xB1)));
        const __m128 z51 = _mm_sub_ps(z12, z22);
        const __m128 z38 = _mm_add_ps(z12, z22);
        const __m128 z24 = _mm_fmaddsub_ps(z23, _mm_set1_ps(twp[22]), _mm_mul_ps(_mm_set1_ps(twp[23]), _mm_permute_ps(z23, 0xB1)));
        const __m128 z49 = _mm_sub_ps(z10, z24);
        const __m128 z37 = _mm_add_ps(z10, z24);
        const __m128 z26 = _mm_fmaddsub_ps(z25, _mm_set1_ps(twp[24]), _mm_mul_ps(_mm_set1_ps(twp[25]), _mm_permute_ps(z25, 0xB1)));
        const __m128 z47 = _mm_sub_ps(z8, z26);
        const __m128 z36 = _mm_add_ps(z8, z26);
        const __m128 z28 = _mm_fmaddsub_ps(z27, _mm_set1_ps(twp[26]), _mm_mul_ps(_mm_set1_ps(twp[27]), _mm_permute_ps(z27, 0xB1)));
        const __m128 z45 = _mm_sub_ps(z6, z28);
        const __m128 z35 = _mm_add_ps(z6, z28);
        const __m128 z30 = _mm_fmaddsub_ps(z29, _mm_set1_ps(twp[28]), _mm_mul_ps(_mm_set1_ps(twp[29]), _mm_permute_ps(z29, 0xB1)));
        const __m128 z43 = _mm_sub_ps(z4, z30);
        const __m128 z34 = _mm_add_ps(z4, z30);
        const __m128 z32 = _mm_fmaddsub_ps(z31, _mm_set1_ps(twp[30]), _mm_mul_ps(_mm_set1_ps(twp[31]), _mm_permute_ps(z31, 0xB1)));
        const __m128 z41 = _mm_sub_ps(z2, z32);
        const __m128 z33 = _mm_add_ps(z2, z32);
        const __m128 z42 = _mm_xor_ps(_mm_permute_ps(z41, 0xB1), _M_RE_n);
        const __m128 z65 = _mm_fmadd_ps(_mm_set1_ps(0.932472229f), z33, z0);
        const __m128 z66 = _mm_mul_ps(_ZW0_c, z42);
        const __m128 z83 = _mm_fmadd_ps(_mm_set1_ps(0.739008904f), z33, z0);
        const __m128 z84 = _mm_mul_ps(_ZW1_c, z42);
        const __m128 z101 = _mm_fmadd_ps(_mm_set1_ps(0.445738345f), z33, z0);
        const __m128 z102 = _mm_mul_ps(_ZW2_c, z42);
        const __m128 z119 = _mm_fmadd_ps(_mm_set1_ps(0.0922683626f), z33, z0);
        const __m128 z120 = _mm_mul_ps(_ZW3_c, z42);
        const __m128 z137 = _mm_fnmadd_ps(_mm_set1_ps(0.273662984f), z33, z0);
        const __m128 z138 = _mm_mul_ps(_ZW4_c, z42);
        const __m128 z155 = _mm_fnmadd_ps(_mm_set1_ps(0.602634609f), z33, z0);
        const __m128 z156 = _mm_mul_ps(_ZW5_c, z42);
        const __m128 z173 = _mm_fnmadd_ps(_mm_set1_ps(0.850217164f), z33, z0);
        const __m128 z174 = _mm_mul_ps(_ZW6_c, z42);
        const __m128 z191 = _mm_fnmadd_ps(_mm_set1_ps(0.982973099f), z33, z0);
        const __m128 z192 = _mm_mul_ps(_ZW7_c, z42);
        const __m128 z57 = _mm_add_ps(z0, z33);
        const __m128 z67 = _mm_fmadd_ps(_mm_set1_ps(0.739008904f), z34, z65);
        const __m128 z68 = _mm_fmadd_ps(_ZW8_s, _mm_permute_ps(z43, 0xB1), z66);
        const __m128 z85 = _mm_fmadd_ps(_mm_set1_ps(0.0922683626f), z34, z83);
        const __m128 z86 = _mm_fmadd_ps(_ZW9_s, _mm_permute_ps(z43, 0xB1), z84);
        const __m128 z103 = _mm_fnmadd_ps(_mm_set1_ps(0.602634609f), z34, z101);
        const __m128 z104 = _mm_fmadd_ps(_ZW10_s, _mm_permute_ps(z43, 0xB1), z102);
        const __m128 z121 = _mm_fnmadd_ps(_mm_set1_ps(0.982973099f), z34, z119);
        const __m128 z122 = _mm_fmadd_ps(_ZW11_s, _mm_permute_ps(z43, 0xB1), z120);
        const __m128 z139 = _mm_fnmadd_ps(_mm_set1_ps(0.850217164f), z34, z137);
        const __m128 z140 = _mm_fnmadd_ps(_ZW12_s, _mm_permute_ps(z43, 0xB1), z138);
        const __m128 z157 = _mm_fnmadd_ps(_mm_set1_ps(0.273662984f), z34, z155);
        const __m128 z158 = _mm_fnmadd_ps(_ZW13_s, _mm_permute_ps(z43, 0xB1), z156);
        const __m128 z175 = _mm_fmadd_ps(_mm_set1_ps(0.445738345f), z34, z173);
        const __m128 z176 = _mm_fnmadd_ps(_ZW14_s, _mm_permute_ps(z43, 0xB1), z174);
        const __m128 z193 = _mm_fmadd_ps(_mm_set1_ps(0.932472229f), z34, z191);
        const __m128 z194 = _mm_fnmadd_ps(_ZW15_s, _mm_permute_ps(z43, 0xB1), z192);
        const __m128 z58 = _mm_add_ps(z57, z34);
        const __m128 z69 = _mm_fmadd_ps(_mm_set1_ps(0.445738345f), z35, z67);
        const __m128 z70 = _mm_fmadd_ps(_ZW16_s, _mm_permute_ps(z45, 0xB1), z68);
        const __m128 z87 = _mm_fnmadd_ps(_mm_set1_ps(0.602634609f), z35, z85);
        const __m128 z88 = _mm_fmadd_ps(_ZW10_s, _mm_permute_ps(z45, 0xB1), z86);
        const __m128 z105 = _mm_fnmadd_ps(_mm_set1_ps(0.982973099f), z35, z103);
        const __m128 z106 = _mm_fnmadd_ps(_ZW17_s, _mm_permute_ps(z45, 0xB1), z104);
        const __m128 z123 = _mm_fnmadd_ps(_mm_set1_ps(0.273662984f), z35, z121);
        const __m128 z124 = _mm_fnmadd_ps(_ZW13_s, _mm_permute_ps(z45, 0xB1), z122);
        const __m128 z141 = _mm_fmadd_ps(_mm_set1_ps(0.739008904f), z35, z139);
        const __m128 z142 = _mm_fnmadd_ps(_ZW18_s, _mm_permute_ps(z45, 0xB1), z140);
        const __m128 z159 = _mm_fmadd_ps(_mm_set1_ps(0.932472229f), z35, z157);
        const __m128 z160 = _mm_fmadd_ps(_ZW19_s, _mm_permute_ps(z45, 0xB1), z158);
        const __m128 z177 = _mm_fmadd_ps(_mm_set1_ps(0.0922683626f), z35, z175);
        const __m128 z178 = _mm_fmadd_ps(_ZW9_s, _mm_permute_ps(z45, 0xB1), z176);
        const __m128 z195 = _mm_fnmadd_ps(_mm_set1_ps(0.850217164f), z35, z193);
        const __m128 z196 = _mm_fmadd_ps(_ZW20_s, _mm_permute_ps(z45, 0xB1), z194);
        const __m128 z59 = _mm_add_ps(z58, z35);
        const __m128 z71 = _mm_fmadd_ps(_mm_set1_ps(0.0922683626f), z36, z69);
        const __m128 z72 = _mm_fmadd_ps(_ZW9_s, _mm_permute_ps(z47, 0xB1), z70);
        const __m128 z89 = _mm_fnmadd_ps(_mm_set1_ps(0.982973099f), z36, z87);
        const __m128 z90 = _mm_fmadd_ps(_ZW11_s, _mm_permute_ps(z47, 0xB1), z88);
        const __m128 z107 = _mm_fnmadd_ps(_mm_set1_ps(0.273662984f), z36, z105);
        const __m128 z108 = _mm_fnmadd_ps(_ZW13_s, _mm_permute_ps(z47, 0xB1), z106);
        const __m128 z125 = _mm_fmadd_ps(_mm_set1_ps(0.932472229f), z36, z123);
        const __m128 z126 = _mm_fnmadd_ps(_ZW15_s, _mm_permute_ps(z47, 0xB1), z124);
        const __m128 z143 = _mm_fmadd_ps(_mm_set1_ps(0.445738345f), z36, z141);
        const __m128 z144 = _mm_fmadd_ps(_ZW16_s, _mm_permute_ps(z47, 0xB1), z142);
        const __m128 z161 = _mm_fnmadd_ps(_mm_set1_ps(0.850217164f), z36, z159);
        const __m128 z162 = _mm_fmadd_ps(_ZW20_s, _mm_permute_ps(z47, 0xB1), z160);
        const __m128 z179 = _mm_fnmadd_ps(_mm_set1_ps(0.602634609f), z36, z177);
        const __m128 z180 = _mm_fnmadd_ps(_ZW21_s, _mm_permute_ps(z47, 0xB1), z178);
        const __m128 z197 = _mm_fmadd_ps(_mm_set1_ps(0.739008904f), z36, z195);
        const __m128 z198 = _mm_fnmadd_ps(_ZW18_s, _mm_permute_ps(z47, 0xB1), z196);
        const __m128 z60 = _mm_add_ps(z59, z36);
        const __m128 z73 = _mm_fnmadd_ps(_mm_set1_ps(0.273662984f), z37, z71);
        const __m128 z74 = _mm_fmadd_ps(_ZW13_s, _mm_permute_ps(z49, 0xB1), z72);
        const __m128 z91 = _mm_fnmadd_ps(_mm_set1_ps(0.850217164f), z37, z89);
        const __m128 z92 = _mm_fnmadd_ps(_ZW12_s, _mm_permute_ps(z49, 0xB1), z90);
        const __m128 z109 = _mm_fmadd_ps(_mm_set1_ps(0.739008904f), z37, z107);
        const __m128 z110 = _mm_fnmadd_ps(_ZW18_s, _mm_permute_ps(z49, 0xB1), z108);
        const __m128 z127 = _mm_fmadd_ps(_mm_set1_ps(0.445738345f), z37, z125);
        const __m128 z128 = _mm_fmadd_ps(_ZW16_s, _mm_permute_ps(z49, 0xB1), z126);
        const __m128 z145 = _mm_fnmadd_ps(_mm_set1_ps(0.982973099f), z37, z143);
        const __m128 z146 = _mm_fmadd_ps(_ZW11_s, _mm_permute_ps(z49, 0xB1), z144);
        const __m128 z163 = _mm_fmadd_ps(_mm_set1_ps(0.0922683626f), z37, z161);
        const __m128 z164 = _mm_fnmadd_ps(_ZW9_s, _mm_permute_ps(z49, 0xB1), z162);
        const __m128 z181 = _mm_fmadd_ps(_mm_set1_ps(0.932472229f), z37, z179);
        const __m128 z182 = _mm_fmadd_ps(_ZW19_s, _mm_permute_ps(z49, 0xB1), z180);
        const __m128 z199 = _mm_fnmadd_ps(_mm_set1_ps(0.602634609f), z37, z197);
        const __m128 z200 = _mm_fmadd_ps(_ZW10_s, _mm_permute_ps(z49, 0xB1), z198);
        const __m128 z61 = _mm_add_ps(z60, z37);
        const __m128 z75 = _mm_fnmadd_ps(_mm_set1_ps(0.602634609f), z38, z73);
        const __m128 z76 = _mm_fmadd_ps(_ZW10_s, _mm_permute_ps(z51, 0xB1), z74);
        const __m128 z93 = _mm_fnmadd_ps(_mm_set1_ps(0.273662984f), z38, z91);
        const __m128 z94 = _mm_fnmadd_ps(_ZW13_s, _mm_permute_ps(z51, 0xB1), z92);
        const __m128 z111 = _mm_fmadd_ps(_mm_set1_ps(0.932472229f), z38, z109);
        const __m128 z112 = _mm_fmadd_ps(_ZW19_s, _mm_permute_ps(z51, 0xB1), z110);
        const __m128 z129 = _mm_fnmadd_ps(_mm_set1_ps(0.850217164f), z38, z127);
        const __m128 z130 = _mm_fmadd_ps(_ZW20_s, _mm_permute_ps(z51, 0xB1), z128);
        const __m128 z147 = _mm_fmadd_ps(_mm_set1_ps(0.0922683626f), z38, z145);
        const __m128 z148 = _mm_fnmadd_ps(_ZW9_s, _mm_permute_ps(z51, 0xB1), z146);
        const __m128 z165 = _mm_fmadd_ps(_mm_set1_ps(0.739008904f), z38, z163);
        const __m128 z166 = _mm_fmadd_ps(_ZW8_s, _mm_permute_ps(z51, 0xB1), z164);
        const __m128 z183 = _mm_fnmadd_ps(_mm_set1_ps(0.982973099f), z38, z181);
        const __m128 z184 = _mm_fmadd_ps(_ZW11_s, _mm_permute_ps(z51, 0xB1), z182);
        const __m128 z201 = _mm_fmadd_ps(_mm_set1_ps(0.445738345f), z38, z199);
        const __m128 z202 = _mm_fnmadd_ps(_ZW14_s, _mm_permute_ps(z51, 0xB1), z200);
        const __m128 z62 = _mm_add_ps(z61, z38);
        const __m128 z77 = _mm_fnmadd_ps(_mm_set1_ps(0.850217164f), z39, z75);
        const __m128 z78 = _mm_fmadd_ps(_ZW20_s, _mm_permute_ps(z53, 0xB1), z76);
        const __m128 z95 = _mm_fmadd_ps(_mm_set1_ps(0.445738345f), z39, z93);
        const __m128 z96 = _mm_fnmadd_ps(_ZW14_s, _mm_permute_ps(z53, 0xB1), z94);
        const __m128 z113 = _mm_fmadd_ps(_mm_set1_ps(0.0922683626f), z39, z111);
        const __m128 z114 = _mm_fmadd_ps(_ZW9_s, _mm_permute_ps(z53, 0xB1), z112);
        const __m128 z131 = _mm_fnmadd_ps(_mm_set1_ps(0.602634609f), z39, z129);
        const __m128 z132 = _mm_fnmadd_ps(_ZW21_s, _mm_permute_ps(z53, 0xB1), z130);
        const __m128 z149 = _mm_fmadd_ps(_mm_set1_ps(0.932472229f), z39, z147);
        const __m128 z150 = _mm_fmadd_ps(_ZW19_s, _mm_permute_ps(z53, 0xB1), z148);
        const __m128 z167 = _mm_fnmadd_ps(_mm_set1_ps(0.982973099f), z39, z165);
        const __m128 z168 = _mm_fmadd_ps(_ZW11_s, _mm_permute_ps(z53, 0xB1), z166);
        const __m128 z185 = _mm_fmadd_ps(_mm_set1_ps(0.739008904f), z39, z183);
        const __m128 z186 = _mm_fnmadd_ps(_ZW18_s, _mm_permute_ps(z53, 0xB1), z184);
        const __m128 z203 = _mm_fnmadd_ps(_mm_set1_ps(0.273662984f), z39, z201);
        const __m128 z204 = _mm_fmadd_ps(_ZW13_s, _mm_permute_ps(z53, 0xB1), z202);
        const __m128 z63 = _mm_add_ps(z62, z39);
        const __m128 z64 = _mm_add_ps(z63, z40);
        const __m128 z79 = _mm_fnmadd_ps(_mm_set1_ps(0.982973099f), z40, z77);
        const __m128 z80 = _mm_fmadd_ps(_ZW11_s, _mm_permute_ps(z55, 0xB1), z78);
        const __m128 z81 = _mm_sub_ps(z79, z80);
        const __m128 z82 = _mm_add_ps(z79, z80);
        const __m128 z97 = _mm_fmadd_ps(_mm_set1_ps(0.932472229f), z40, z95);
        const __m128 z98 = _mm_fnmadd_ps(_ZW15_s, _mm_permute_ps(z55, 0xB1), z96);
        const __m128 z99 = _mm_sub_ps(z97, z98);
        const __m128 z100 = _mm_add_ps(z97, z98);
        const __m128 z115 = _mm_fnmadd_ps(_mm_set1_ps(0.850217164f), z40, z113);
        const __m128 z116 = _mm_fmadd_ps(_ZW20_s, _mm_permute_ps(z55, 0xB1), z114);
        const __m128 z117 = _mm_sub_ps(z115, z116);
        const __m128 z118 = _mm_add_ps(z115, z116);
        const __m128 z133 = _mm_fmadd_ps(_mm_set1_ps(0.739008904f), z40, z131);
        const __m128 z134 = _mm_fnmadd_ps(_ZW18_s, _mm_permute_ps(z55, 0xB1), z132);
        const __m128 z135 = _mm_sub_ps(z133, z134);
        const __m128 z136 = _mm_add_ps(z133, z134);
        const __m128 z151 = _mm_fnmadd_ps(_mm_set1_ps(0.602634609f), z40, z149);
        const __m128 z152 = _mm_fmadd_ps(_ZW10_s, _mm_permute_ps(z55, 0xB1), z150);
        const __m128 z153 = _mm_sub_ps(z151, z152);
        const __m128 z154 = _mm_add_ps(z151, z152);
        const __m128 z169 = _mm_fmadd_ps(_mm_set1_ps(0.445738345f), z40, z167);
        const __m128 z170 = _mm_fnmadd_ps(_ZW14_s, _mm_permute_ps(z55, 0xB1), z168);
        const __m128 z171 = _mm_sub_ps(z169, z170);
        const __m128 z172 = _mm_add_ps(z169, z170);
        const __m128 z187 = _mm_fnmadd_ps(_mm_set1_ps(0.273662984f), z40, z185);
        const __m128 z188 = _mm_fmadd_ps(_ZW13_s, _mm_permute_ps(z55, 0xB1), z186);
        const __m128 z189 = _mm_sub_ps(z187, z188);
        const __m128 z190 = _mm_add_ps(z187, z188);
        const __m128 z205 = _mm_fmadd_ps(_mm_set1_ps(0.0922683626f), z40, z203);
        const __m128 z206 = _mm_fnmadd_ps(_ZW9_s, _mm_permute_ps(z55, 0xB1), z204);
        const __m128 z207 = _mm_sub_ps(z205, z206);
        const __m128 z208 = _mm_add_ps(z205, z206);
        _mm_storeu_ps(&zout[2*((size_t)0*OLs + k)], z64);
        _mm_storeu_ps(&zout[2*((size_t)1*OLs + k)], z82);
        _mm_storeu_ps(&zout[2*((size_t)2*OLs + k)], z100);
        _mm_storeu_ps(&zout[2*((size_t)3*OLs + k)], z118);
        _mm_storeu_ps(&zout[2*((size_t)4*OLs + k)], z136);
        _mm_storeu_ps(&zout[2*((size_t)5*OLs + k)], z154);
        _mm_storeu_ps(&zout[2*((size_t)6*OLs + k)], z172);
        _mm_storeu_ps(&zout[2*((size_t)7*OLs + k)], z190);
        _mm_storeu_ps(&zout[2*((size_t)8*OLs + k)], z208);
        _mm_storeu_ps(&zout[2*((size_t)9*OLs + k)], z207);
        _mm_storeu_ps(&zout[2*((size_t)10*OLs + k)], z189);
        _mm_storeu_ps(&zout[2*((size_t)11*OLs + k)], z171);
        _mm_storeu_ps(&zout[2*((size_t)12*OLs + k)], z153);
        _mm_storeu_ps(&zout[2*((size_t)13*OLs + k)], z135);
        _mm_storeu_ps(&zout[2*((size_t)14*OLs + k)], z117);
        _mm_storeu_ps(&zout[2*((size_t)15*OLs + k)], z99);
        _mm_storeu_ps(&zout[2*((size_t)16*OLs + k)], z81);
        k += 2;
    }
    if (k < count) {  /* FP32 tail: one 64-bit pass, the last complex */
        const __m128 z0 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)0*Ls + k)]));
        const __m128 z1 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)1*Ls + k)]));
        const __m128 z3 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)2*Ls + k)]));
        const __m128 z5 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)3*Ls + k)]));
        const __m128 z7 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)4*Ls + k)]));
        const __m128 z9 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)5*Ls + k)]));
        const __m128 z11 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)6*Ls + k)]));
        const __m128 z13 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)7*Ls + k)]));
        const __m128 z15 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)8*Ls + k)]));
        const __m128 z17 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)9*Ls + k)]));
        const __m128 z19 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)10*Ls + k)]));
        const __m128 z21 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)11*Ls + k)]));
        const __m128 z23 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)12*Ls + k)]));
        const __m128 z25 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)13*Ls + k)]));
        const __m128 z27 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)14*Ls + k)]));
        const __m128 z29 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)15*Ls + k)]));
        const __m128 z31 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)16*Ls + k)]));
        const __m128 z2 = _mm_fmaddsub_ps(z1, _mm_set1_ps(twp[0]), _mm_mul_ps(_mm_set1_ps(twp[1]), _mm_permute_ps(z1, 0xB1)));
        const __m128 z4 = _mm_fmaddsub_ps(z3, _mm_set1_ps(twp[2]), _mm_mul_ps(_mm_set1_ps(twp[3]), _mm_permute_ps(z3, 0xB1)));
        const __m128 z6 = _mm_fmaddsub_ps(z5, _mm_set1_ps(twp[4]), _mm_mul_ps(_mm_set1_ps(twp[5]), _mm_permute_ps(z5, 0xB1)));
        const __m128 z8 = _mm_fmaddsub_ps(z7, _mm_set1_ps(twp[6]), _mm_mul_ps(_mm_set1_ps(twp[7]), _mm_permute_ps(z7, 0xB1)));
        const __m128 z10 = _mm_fmaddsub_ps(z9, _mm_set1_ps(twp[8]), _mm_mul_ps(_mm_set1_ps(twp[9]), _mm_permute_ps(z9, 0xB1)));
        const __m128 z12 = _mm_fmaddsub_ps(z11, _mm_set1_ps(twp[10]), _mm_mul_ps(_mm_set1_ps(twp[11]), _mm_permute_ps(z11, 0xB1)));
        const __m128 z14 = _mm_fmaddsub_ps(z13, _mm_set1_ps(twp[12]), _mm_mul_ps(_mm_set1_ps(twp[13]), _mm_permute_ps(z13, 0xB1)));
        const __m128 z16 = _mm_fmaddsub_ps(z15, _mm_set1_ps(twp[14]), _mm_mul_ps(_mm_set1_ps(twp[15]), _mm_permute_ps(z15, 0xB1)));
        const __m128 z18 = _mm_fmaddsub_ps(z17, _mm_set1_ps(twp[16]), _mm_mul_ps(_mm_set1_ps(twp[17]), _mm_permute_ps(z17, 0xB1)));
        const __m128 z55 = _mm_sub_ps(z16, z18);
        const __m128 z40 = _mm_add_ps(z16, z18);
        const __m128 z20 = _mm_fmaddsub_ps(z19, _mm_set1_ps(twp[18]), _mm_mul_ps(_mm_set1_ps(twp[19]), _mm_permute_ps(z19, 0xB1)));
        const __m128 z53 = _mm_sub_ps(z14, z20);
        const __m128 z39 = _mm_add_ps(z14, z20);
        const __m128 z22 = _mm_fmaddsub_ps(z21, _mm_set1_ps(twp[20]), _mm_mul_ps(_mm_set1_ps(twp[21]), _mm_permute_ps(z21, 0xB1)));
        const __m128 z51 = _mm_sub_ps(z12, z22);
        const __m128 z38 = _mm_add_ps(z12, z22);
        const __m128 z24 = _mm_fmaddsub_ps(z23, _mm_set1_ps(twp[22]), _mm_mul_ps(_mm_set1_ps(twp[23]), _mm_permute_ps(z23, 0xB1)));
        const __m128 z49 = _mm_sub_ps(z10, z24);
        const __m128 z37 = _mm_add_ps(z10, z24);
        const __m128 z26 = _mm_fmaddsub_ps(z25, _mm_set1_ps(twp[24]), _mm_mul_ps(_mm_set1_ps(twp[25]), _mm_permute_ps(z25, 0xB1)));
        const __m128 z47 = _mm_sub_ps(z8, z26);
        const __m128 z36 = _mm_add_ps(z8, z26);
        const __m128 z28 = _mm_fmaddsub_ps(z27, _mm_set1_ps(twp[26]), _mm_mul_ps(_mm_set1_ps(twp[27]), _mm_permute_ps(z27, 0xB1)));
        const __m128 z45 = _mm_sub_ps(z6, z28);
        const __m128 z35 = _mm_add_ps(z6, z28);
        const __m128 z30 = _mm_fmaddsub_ps(z29, _mm_set1_ps(twp[28]), _mm_mul_ps(_mm_set1_ps(twp[29]), _mm_permute_ps(z29, 0xB1)));
        const __m128 z43 = _mm_sub_ps(z4, z30);
        const __m128 z34 = _mm_add_ps(z4, z30);
        const __m128 z32 = _mm_fmaddsub_ps(z31, _mm_set1_ps(twp[30]), _mm_mul_ps(_mm_set1_ps(twp[31]), _mm_permute_ps(z31, 0xB1)));
        const __m128 z41 = _mm_sub_ps(z2, z32);
        const __m128 z33 = _mm_add_ps(z2, z32);
        const __m128 z42 = _mm_xor_ps(_mm_permute_ps(z41, 0xB1), _M_RE_n);
        const __m128 z65 = _mm_fmadd_ps(_mm_set1_ps(0.932472229f), z33, z0);
        const __m128 z66 = _mm_mul_ps(_ZW22_c, z42);
        const __m128 z83 = _mm_fmadd_ps(_mm_set1_ps(0.739008904f), z33, z0);
        const __m128 z84 = _mm_mul_ps(_ZW23_c, z42);
        const __m128 z101 = _mm_fmadd_ps(_mm_set1_ps(0.445738345f), z33, z0);
        const __m128 z102 = _mm_mul_ps(_ZW24_c, z42);
        const __m128 z119 = _mm_fmadd_ps(_mm_set1_ps(0.0922683626f), z33, z0);
        const __m128 z120 = _mm_mul_ps(_ZW25_c, z42);
        const __m128 z137 = _mm_fnmadd_ps(_mm_set1_ps(0.273662984f), z33, z0);
        const __m128 z138 = _mm_mul_ps(_ZW26_c, z42);
        const __m128 z155 = _mm_fnmadd_ps(_mm_set1_ps(0.602634609f), z33, z0);
        const __m128 z156 = _mm_mul_ps(_ZW27_c, z42);
        const __m128 z173 = _mm_fnmadd_ps(_mm_set1_ps(0.850217164f), z33, z0);
        const __m128 z174 = _mm_mul_ps(_ZW28_c, z42);
        const __m128 z191 = _mm_fnmadd_ps(_mm_set1_ps(0.982973099f), z33, z0);
        const __m128 z192 = _mm_mul_ps(_ZW29_c, z42);
        const __m128 z57 = _mm_add_ps(z0, z33);
        const __m128 z67 = _mm_fmadd_ps(_mm_set1_ps(0.739008904f), z34, z65);
        const __m128 z68 = _mm_fmadd_ps(_ZW30_s, _mm_permute_ps(z43, 0xB1), z66);
        const __m128 z85 = _mm_fmadd_ps(_mm_set1_ps(0.0922683626f), z34, z83);
        const __m128 z86 = _mm_fmadd_ps(_ZW31_s, _mm_permute_ps(z43, 0xB1), z84);
        const __m128 z103 = _mm_fnmadd_ps(_mm_set1_ps(0.602634609f), z34, z101);
        const __m128 z104 = _mm_fmadd_ps(_ZW32_s, _mm_permute_ps(z43, 0xB1), z102);
        const __m128 z121 = _mm_fnmadd_ps(_mm_set1_ps(0.982973099f), z34, z119);
        const __m128 z122 = _mm_fmadd_ps(_ZW33_s, _mm_permute_ps(z43, 0xB1), z120);
        const __m128 z139 = _mm_fnmadd_ps(_mm_set1_ps(0.850217164f), z34, z137);
        const __m128 z140 = _mm_fnmadd_ps(_ZW34_s, _mm_permute_ps(z43, 0xB1), z138);
        const __m128 z157 = _mm_fnmadd_ps(_mm_set1_ps(0.273662984f), z34, z155);
        const __m128 z158 = _mm_fnmadd_ps(_ZW35_s, _mm_permute_ps(z43, 0xB1), z156);
        const __m128 z175 = _mm_fmadd_ps(_mm_set1_ps(0.445738345f), z34, z173);
        const __m128 z176 = _mm_fnmadd_ps(_ZW36_s, _mm_permute_ps(z43, 0xB1), z174);
        const __m128 z193 = _mm_fmadd_ps(_mm_set1_ps(0.932472229f), z34, z191);
        const __m128 z194 = _mm_fnmadd_ps(_ZW37_s, _mm_permute_ps(z43, 0xB1), z192);
        const __m128 z58 = _mm_add_ps(z57, z34);
        const __m128 z69 = _mm_fmadd_ps(_mm_set1_ps(0.445738345f), z35, z67);
        const __m128 z70 = _mm_fmadd_ps(_ZW38_s, _mm_permute_ps(z45, 0xB1), z68);
        const __m128 z87 = _mm_fnmadd_ps(_mm_set1_ps(0.602634609f), z35, z85);
        const __m128 z88 = _mm_fmadd_ps(_ZW32_s, _mm_permute_ps(z45, 0xB1), z86);
        const __m128 z105 = _mm_fnmadd_ps(_mm_set1_ps(0.982973099f), z35, z103);
        const __m128 z106 = _mm_fnmadd_ps(_ZW39_s, _mm_permute_ps(z45, 0xB1), z104);
        const __m128 z123 = _mm_fnmadd_ps(_mm_set1_ps(0.273662984f), z35, z121);
        const __m128 z124 = _mm_fnmadd_ps(_ZW35_s, _mm_permute_ps(z45, 0xB1), z122);
        const __m128 z141 = _mm_fmadd_ps(_mm_set1_ps(0.739008904f), z35, z139);
        const __m128 z142 = _mm_fnmadd_ps(_ZW40_s, _mm_permute_ps(z45, 0xB1), z140);
        const __m128 z159 = _mm_fmadd_ps(_mm_set1_ps(0.932472229f), z35, z157);
        const __m128 z160 = _mm_fmadd_ps(_ZW41_s, _mm_permute_ps(z45, 0xB1), z158);
        const __m128 z177 = _mm_fmadd_ps(_mm_set1_ps(0.0922683626f), z35, z175);
        const __m128 z178 = _mm_fmadd_ps(_ZW31_s, _mm_permute_ps(z45, 0xB1), z176);
        const __m128 z195 = _mm_fnmadd_ps(_mm_set1_ps(0.850217164f), z35, z193);
        const __m128 z196 = _mm_fmadd_ps(_ZW42_s, _mm_permute_ps(z45, 0xB1), z194);
        const __m128 z59 = _mm_add_ps(z58, z35);
        const __m128 z71 = _mm_fmadd_ps(_mm_set1_ps(0.0922683626f), z36, z69);
        const __m128 z72 = _mm_fmadd_ps(_ZW31_s, _mm_permute_ps(z47, 0xB1), z70);
        const __m128 z89 = _mm_fnmadd_ps(_mm_set1_ps(0.982973099f), z36, z87);
        const __m128 z90 = _mm_fmadd_ps(_ZW33_s, _mm_permute_ps(z47, 0xB1), z88);
        const __m128 z107 = _mm_fnmadd_ps(_mm_set1_ps(0.273662984f), z36, z105);
        const __m128 z108 = _mm_fnmadd_ps(_ZW35_s, _mm_permute_ps(z47, 0xB1), z106);
        const __m128 z125 = _mm_fmadd_ps(_mm_set1_ps(0.932472229f), z36, z123);
        const __m128 z126 = _mm_fnmadd_ps(_ZW37_s, _mm_permute_ps(z47, 0xB1), z124);
        const __m128 z143 = _mm_fmadd_ps(_mm_set1_ps(0.445738345f), z36, z141);
        const __m128 z144 = _mm_fmadd_ps(_ZW38_s, _mm_permute_ps(z47, 0xB1), z142);
        const __m128 z161 = _mm_fnmadd_ps(_mm_set1_ps(0.850217164f), z36, z159);
        const __m128 z162 = _mm_fmadd_ps(_ZW42_s, _mm_permute_ps(z47, 0xB1), z160);
        const __m128 z179 = _mm_fnmadd_ps(_mm_set1_ps(0.602634609f), z36, z177);
        const __m128 z180 = _mm_fnmadd_ps(_ZW43_s, _mm_permute_ps(z47, 0xB1), z178);
        const __m128 z197 = _mm_fmadd_ps(_mm_set1_ps(0.739008904f), z36, z195);
        const __m128 z198 = _mm_fnmadd_ps(_ZW40_s, _mm_permute_ps(z47, 0xB1), z196);
        const __m128 z60 = _mm_add_ps(z59, z36);
        const __m128 z73 = _mm_fnmadd_ps(_mm_set1_ps(0.273662984f), z37, z71);
        const __m128 z74 = _mm_fmadd_ps(_ZW35_s, _mm_permute_ps(z49, 0xB1), z72);
        const __m128 z91 = _mm_fnmadd_ps(_mm_set1_ps(0.850217164f), z37, z89);
        const __m128 z92 = _mm_fnmadd_ps(_ZW34_s, _mm_permute_ps(z49, 0xB1), z90);
        const __m128 z109 = _mm_fmadd_ps(_mm_set1_ps(0.739008904f), z37, z107);
        const __m128 z110 = _mm_fnmadd_ps(_ZW40_s, _mm_permute_ps(z49, 0xB1), z108);
        const __m128 z127 = _mm_fmadd_ps(_mm_set1_ps(0.445738345f), z37, z125);
        const __m128 z128 = _mm_fmadd_ps(_ZW38_s, _mm_permute_ps(z49, 0xB1), z126);
        const __m128 z145 = _mm_fnmadd_ps(_mm_set1_ps(0.982973099f), z37, z143);
        const __m128 z146 = _mm_fmadd_ps(_ZW33_s, _mm_permute_ps(z49, 0xB1), z144);
        const __m128 z163 = _mm_fmadd_ps(_mm_set1_ps(0.0922683626f), z37, z161);
        const __m128 z164 = _mm_fnmadd_ps(_ZW31_s, _mm_permute_ps(z49, 0xB1), z162);
        const __m128 z181 = _mm_fmadd_ps(_mm_set1_ps(0.932472229f), z37, z179);
        const __m128 z182 = _mm_fmadd_ps(_ZW41_s, _mm_permute_ps(z49, 0xB1), z180);
        const __m128 z199 = _mm_fnmadd_ps(_mm_set1_ps(0.602634609f), z37, z197);
        const __m128 z200 = _mm_fmadd_ps(_ZW32_s, _mm_permute_ps(z49, 0xB1), z198);
        const __m128 z61 = _mm_add_ps(z60, z37);
        const __m128 z75 = _mm_fnmadd_ps(_mm_set1_ps(0.602634609f), z38, z73);
        const __m128 z76 = _mm_fmadd_ps(_ZW32_s, _mm_permute_ps(z51, 0xB1), z74);
        const __m128 z93 = _mm_fnmadd_ps(_mm_set1_ps(0.273662984f), z38, z91);
        const __m128 z94 = _mm_fnmadd_ps(_ZW35_s, _mm_permute_ps(z51, 0xB1), z92);
        const __m128 z111 = _mm_fmadd_ps(_mm_set1_ps(0.932472229f), z38, z109);
        const __m128 z112 = _mm_fmadd_ps(_ZW41_s, _mm_permute_ps(z51, 0xB1), z110);
        const __m128 z129 = _mm_fnmadd_ps(_mm_set1_ps(0.850217164f), z38, z127);
        const __m128 z130 = _mm_fmadd_ps(_ZW42_s, _mm_permute_ps(z51, 0xB1), z128);
        const __m128 z147 = _mm_fmadd_ps(_mm_set1_ps(0.0922683626f), z38, z145);
        const __m128 z148 = _mm_fnmadd_ps(_ZW31_s, _mm_permute_ps(z51, 0xB1), z146);
        const __m128 z165 = _mm_fmadd_ps(_mm_set1_ps(0.739008904f), z38, z163);
        const __m128 z166 = _mm_fmadd_ps(_ZW30_s, _mm_permute_ps(z51, 0xB1), z164);
        const __m128 z183 = _mm_fnmadd_ps(_mm_set1_ps(0.982973099f), z38, z181);
        const __m128 z184 = _mm_fmadd_ps(_ZW33_s, _mm_permute_ps(z51, 0xB1), z182);
        const __m128 z201 = _mm_fmadd_ps(_mm_set1_ps(0.445738345f), z38, z199);
        const __m128 z202 = _mm_fnmadd_ps(_ZW36_s, _mm_permute_ps(z51, 0xB1), z200);
        const __m128 z62 = _mm_add_ps(z61, z38);
        const __m128 z77 = _mm_fnmadd_ps(_mm_set1_ps(0.850217164f), z39, z75);
        const __m128 z78 = _mm_fmadd_ps(_ZW42_s, _mm_permute_ps(z53, 0xB1), z76);
        const __m128 z95 = _mm_fmadd_ps(_mm_set1_ps(0.445738345f), z39, z93);
        const __m128 z96 = _mm_fnmadd_ps(_ZW36_s, _mm_permute_ps(z53, 0xB1), z94);
        const __m128 z113 = _mm_fmadd_ps(_mm_set1_ps(0.0922683626f), z39, z111);
        const __m128 z114 = _mm_fmadd_ps(_ZW31_s, _mm_permute_ps(z53, 0xB1), z112);
        const __m128 z131 = _mm_fnmadd_ps(_mm_set1_ps(0.602634609f), z39, z129);
        const __m128 z132 = _mm_fnmadd_ps(_ZW43_s, _mm_permute_ps(z53, 0xB1), z130);
        const __m128 z149 = _mm_fmadd_ps(_mm_set1_ps(0.932472229f), z39, z147);
        const __m128 z150 = _mm_fmadd_ps(_ZW41_s, _mm_permute_ps(z53, 0xB1), z148);
        const __m128 z167 = _mm_fnmadd_ps(_mm_set1_ps(0.982973099f), z39, z165);
        const __m128 z168 = _mm_fmadd_ps(_ZW33_s, _mm_permute_ps(z53, 0xB1), z166);
        const __m128 z185 = _mm_fmadd_ps(_mm_set1_ps(0.739008904f), z39, z183);
        const __m128 z186 = _mm_fnmadd_ps(_ZW40_s, _mm_permute_ps(z53, 0xB1), z184);
        const __m128 z203 = _mm_fnmadd_ps(_mm_set1_ps(0.273662984f), z39, z201);
        const __m128 z204 = _mm_fmadd_ps(_ZW35_s, _mm_permute_ps(z53, 0xB1), z202);
        const __m128 z63 = _mm_add_ps(z62, z39);
        const __m128 z64 = _mm_add_ps(z63, z40);
        const __m128 z79 = _mm_fnmadd_ps(_mm_set1_ps(0.982973099f), z40, z77);
        const __m128 z80 = _mm_fmadd_ps(_ZW33_s, _mm_permute_ps(z55, 0xB1), z78);
        const __m128 z81 = _mm_sub_ps(z79, z80);
        const __m128 z82 = _mm_add_ps(z79, z80);
        const __m128 z97 = _mm_fmadd_ps(_mm_set1_ps(0.932472229f), z40, z95);
        const __m128 z98 = _mm_fnmadd_ps(_ZW37_s, _mm_permute_ps(z55, 0xB1), z96);
        const __m128 z99 = _mm_sub_ps(z97, z98);
        const __m128 z100 = _mm_add_ps(z97, z98);
        const __m128 z115 = _mm_fnmadd_ps(_mm_set1_ps(0.850217164f), z40, z113);
        const __m128 z116 = _mm_fmadd_ps(_ZW42_s, _mm_permute_ps(z55, 0xB1), z114);
        const __m128 z117 = _mm_sub_ps(z115, z116);
        const __m128 z118 = _mm_add_ps(z115, z116);
        const __m128 z133 = _mm_fmadd_ps(_mm_set1_ps(0.739008904f), z40, z131);
        const __m128 z134 = _mm_fnmadd_ps(_ZW40_s, _mm_permute_ps(z55, 0xB1), z132);
        const __m128 z135 = _mm_sub_ps(z133, z134);
        const __m128 z136 = _mm_add_ps(z133, z134);
        const __m128 z151 = _mm_fnmadd_ps(_mm_set1_ps(0.602634609f), z40, z149);
        const __m128 z152 = _mm_fmadd_ps(_ZW32_s, _mm_permute_ps(z55, 0xB1), z150);
        const __m128 z153 = _mm_sub_ps(z151, z152);
        const __m128 z154 = _mm_add_ps(z151, z152);
        const __m128 z169 = _mm_fmadd_ps(_mm_set1_ps(0.445738345f), z40, z167);
        const __m128 z170 = _mm_fnmadd_ps(_ZW36_s, _mm_permute_ps(z55, 0xB1), z168);
        const __m128 z171 = _mm_sub_ps(z169, z170);
        const __m128 z172 = _mm_add_ps(z169, z170);
        const __m128 z187 = _mm_fnmadd_ps(_mm_set1_ps(0.273662984f), z40, z185);
        const __m128 z188 = _mm_fmadd_ps(_ZW35_s, _mm_permute_ps(z55, 0xB1), z186);
        const __m128 z189 = _mm_sub_ps(z187, z188);
        const __m128 z190 = _mm_add_ps(z187, z188);
        const __m128 z205 = _mm_fmadd_ps(_mm_set1_ps(0.0922683626f), z40, z203);
        const __m128 z206 = _mm_fnmadd_ps(_ZW31_s, _mm_permute_ps(z55, 0xB1), z204);
        const __m128 z207 = _mm_sub_ps(z205, z206);
        const __m128 z208 = _mm_add_ps(z205, z206);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)0*OLs + k)], z64);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)1*OLs + k)], z82);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)2*OLs + k)], z100);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)3*OLs + k)], z118);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)4*OLs + k)], z136);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)5*OLs + k)], z154);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)6*OLs + k)], z172);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)7*OLs + k)], z190);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)8*OLs + k)], z208);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)9*OLs + k)], z207);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)10*OLs + k)], z189);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)11*OLs + k)], z171);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)12*OLs + k)], z153);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)13*OLs + k)], z135);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)14*OLs + k)], z117);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)15*OLs + k)], z99);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)16*OLs + k)], z81);
    }
    twp += 32;
    zin += 2 * Gs;
    zout += 2 * Gs;
    }
}
