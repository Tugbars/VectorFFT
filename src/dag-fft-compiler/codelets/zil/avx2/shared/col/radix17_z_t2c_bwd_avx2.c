/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix17_z_t2c_bwd_avx2 - one backward stage of radix 17, in place, with one twiddle for each
 * leg and group.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   One call is one stage, in place, over OGs groups that stand Gs apart. For group d the 17 legs
 *   start at zin + 2*(l*Ls + d*Gs), l = 0..16, and `count` is the number of adjacent columns of a
 *   group. Leg l, for l = 1..16, is multiplied by its twiddle, and then the backward DFT of the
 *   legs is taken. Output p goes to the place of leg p. The backward DFT is not normalized. A
 *   column chain of a 2D plan passes the digits of its stage as the groups, with Gs the distance
 *   between two rows; the flat chain passes its blocks.
 *   tw_re holds, for each group d and each leg 1..16, one record [c, s] of two doubles: the
 *   twiddle c + i s, which the kernel broadcasts to all the columns. The caller builds the table,
 *   conjugated, and runs the stages of a chain in reverse. tw_im is not used.
 *   Any count of at least 1, for each group. The main loop takes 2 columns for each iteration;
 *   what it leaves: the last column in 128-bit vectors, with the same passes.
 *   The odd transform is taken in passes. Pass 1 forms the sums and the differences of the pairs
 *   of legs l and 17 - l, stores output 0, and parks the pairs in the array S[] on the stack. The
 *   later passes each take a block of 6 pairs of outputs p and 17 - p and read the parked values
 *   back. So the kernel holds about 12 values at once, where a body of one pass opens the sums of
 *   all 17 outputs together. Pass 1 loads the legs pair by pair.
 *
 * Figures, one iteration of the main loop: 2 columns
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             96: 40 add/sub, 16 mul, 32 fused multiply-add, 8 sign flips
 *   shuffles               24
 *   loads / stores         23 / 34, and 48 broadcasts of a scalar
 *   values alive at once   10 at most, in the order written
 *   stack, GCC 16.2 -O3    35 stores, 29 reads (whole function, widest registers, S[] included)
 *
 * Made by
 *   gen_radix.exe 17 --cil-t2c --cil-bwd --isa avx2 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m256d _M_RE = { -0.0, 0.0, -0.0, 0.0 };  /* negate re lanes: x*(+i) */
static const __m128d _M_RE_n = { -0.0, 0.0 };  /* tail twin */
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
void radix17_z_t2c_bwd_avx2(
    const double *            zin,
    const double *            zin_unused,
    double       *            zout,
    double       *            zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im;
    double S[68];  /* half-DFT spill: function-scope, L1-hot across iterations */
    const double *twp = tw_re;
    for (size_t d = 0; d < OGs; d++) {
    size_t k = 0;
    for (; k + 2 <= count; k += 2) {
        { /* ODD PASS 1 (pair order): legs -> X[0], pairs -> S[0..16] */
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        _mm256_storeu_pd(&S[0], z0);
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m256d z17 = _mm256_fmaddsub_pd(z1, _mm256_set1_pd(twp[0]), _mm256_mul_pd(_mm256_set1_pd(twp[1]), _mm256_permute_pd(z1, 0x5)));
        const __m256d z16 = _mm256_loadu_pd(&zin[2*((size_t)16*Ls + k)]);
        const __m256d z32 = _mm256_fmaddsub_pd(z16, _mm256_set1_pd(twp[30]), _mm256_mul_pd(_mm256_set1_pd(twp[31]), _mm256_permute_pd(z16, 0x5)));
        const __m256d z33 = _mm256_add_pd(z17, z32);
        _mm256_storeu_pd(&S[4], z33);
        const __m256d z41 = _mm256_sub_pd(z17, z32);
        const __m256d z42 = _mm256_xor_pd(_mm256_permute_pd(z41, 0x5), _M_RE);
        _mm256_storeu_pd(&S[36], z42);
        const __m256d z60 = _mm256_add_pd(z0, z33);
        const __m256d z2 = _mm256_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m256d z18 = _mm256_fmaddsub_pd(z2, _mm256_set1_pd(twp[2]), _mm256_mul_pd(_mm256_set1_pd(twp[3]), _mm256_permute_pd(z2, 0x5)));
        const __m256d z15 = _mm256_loadu_pd(&zin[2*((size_t)15*Ls + k)]);
        const __m256d z31 = _mm256_fmaddsub_pd(z15, _mm256_set1_pd(twp[28]), _mm256_mul_pd(_mm256_set1_pd(twp[29]), _mm256_permute_pd(z15, 0x5)));
        const __m256d z34 = _mm256_add_pd(z18, z31);
        _mm256_storeu_pd(&S[8], z34);
        const __m256d z43 = _mm256_sub_pd(z18, z31);
        const __m256d z44 = _mm256_xor_pd(_mm256_permute_pd(z43, 0x5), _M_RE);
        _mm256_storeu_pd(&S[40], z44);
        const __m256d z63 = _mm256_add_pd(z60, z34);
        const __m256d z3 = _mm256_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m256d z19 = _mm256_fmaddsub_pd(z3, _mm256_set1_pd(twp[4]), _mm256_mul_pd(_mm256_set1_pd(twp[5]), _mm256_permute_pd(z3, 0x5)));
        const __m256d z14 = _mm256_loadu_pd(&zin[2*((size_t)14*Ls + k)]);
        const __m256d z30 = _mm256_fmaddsub_pd(z14, _mm256_set1_pd(twp[26]), _mm256_mul_pd(_mm256_set1_pd(twp[27]), _mm256_permute_pd(z14, 0x5)));
        const __m256d z35 = _mm256_add_pd(z19, z30);
        _mm256_storeu_pd(&S[12], z35);
        const __m256d z45 = _mm256_sub_pd(z19, z30);
        const __m256d z46 = _mm256_xor_pd(_mm256_permute_pd(z45, 0x5), _M_RE);
        _mm256_storeu_pd(&S[44], z46);
        const __m256d z66 = _mm256_add_pd(z63, z35);
        const __m256d z4 = _mm256_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m256d z20 = _mm256_fmaddsub_pd(z4, _mm256_set1_pd(twp[6]), _mm256_mul_pd(_mm256_set1_pd(twp[7]), _mm256_permute_pd(z4, 0x5)));
        const __m256d z13 = _mm256_loadu_pd(&zin[2*((size_t)13*Ls + k)]);
        const __m256d z29 = _mm256_fmaddsub_pd(z13, _mm256_set1_pd(twp[24]), _mm256_mul_pd(_mm256_set1_pd(twp[25]), _mm256_permute_pd(z13, 0x5)));
        const __m256d z36 = _mm256_add_pd(z20, z29);
        _mm256_storeu_pd(&S[16], z36);
        const __m256d z47 = _mm256_sub_pd(z20, z29);
        const __m256d z48 = _mm256_xor_pd(_mm256_permute_pd(z47, 0x5), _M_RE);
        _mm256_storeu_pd(&S[48], z48);
        const __m256d z69 = _mm256_add_pd(z66, z36);
        const __m256d z5 = _mm256_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m256d z21 = _mm256_fmaddsub_pd(z5, _mm256_set1_pd(twp[8]), _mm256_mul_pd(_mm256_set1_pd(twp[9]), _mm256_permute_pd(z5, 0x5)));
        const __m256d z12 = _mm256_loadu_pd(&zin[2*((size_t)12*Ls + k)]);
        const __m256d z28 = _mm256_fmaddsub_pd(z12, _mm256_set1_pd(twp[22]), _mm256_mul_pd(_mm256_set1_pd(twp[23]), _mm256_permute_pd(z12, 0x5)));
        const __m256d z37 = _mm256_add_pd(z21, z28);
        _mm256_storeu_pd(&S[20], z37);
        const __m256d z49 = _mm256_sub_pd(z21, z28);
        const __m256d z50 = _mm256_xor_pd(_mm256_permute_pd(z49, 0x5), _M_RE);
        _mm256_storeu_pd(&S[52], z50);
        const __m256d z72 = _mm256_add_pd(z69, z37);
        const __m256d z6 = _mm256_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m256d z22 = _mm256_fmaddsub_pd(z6, _mm256_set1_pd(twp[10]), _mm256_mul_pd(_mm256_set1_pd(twp[11]), _mm256_permute_pd(z6, 0x5)));
        const __m256d z11 = _mm256_loadu_pd(&zin[2*((size_t)11*Ls + k)]);
        const __m256d z27 = _mm256_fmaddsub_pd(z11, _mm256_set1_pd(twp[20]), _mm256_mul_pd(_mm256_set1_pd(twp[21]), _mm256_permute_pd(z11, 0x5)));
        const __m256d z38 = _mm256_add_pd(z22, z27);
        _mm256_storeu_pd(&S[24], z38);
        const __m256d z51 = _mm256_sub_pd(z22, z27);
        const __m256d z52 = _mm256_xor_pd(_mm256_permute_pd(z51, 0x5), _M_RE);
        _mm256_storeu_pd(&S[56], z52);
        const __m256d z75 = _mm256_add_pd(z72, z38);
        const __m256d z7 = _mm256_loadu_pd(&zin[2*((size_t)7*Ls + k)]);
        const __m256d z23 = _mm256_fmaddsub_pd(z7, _mm256_set1_pd(twp[12]), _mm256_mul_pd(_mm256_set1_pd(twp[13]), _mm256_permute_pd(z7, 0x5)));
        const __m256d z10 = _mm256_loadu_pd(&zin[2*((size_t)10*Ls + k)]);
        const __m256d z26 = _mm256_fmaddsub_pd(z10, _mm256_set1_pd(twp[18]), _mm256_mul_pd(_mm256_set1_pd(twp[19]), _mm256_permute_pd(z10, 0x5)));
        const __m256d z39 = _mm256_add_pd(z23, z26);
        _mm256_storeu_pd(&S[28], z39);
        const __m256d z53 = _mm256_sub_pd(z23, z26);
        const __m256d z54 = _mm256_xor_pd(_mm256_permute_pd(z53, 0x5), _M_RE);
        _mm256_storeu_pd(&S[60], z54);
        const __m256d z78 = _mm256_add_pd(z75, z39);
        const __m256d z8 = _mm256_loadu_pd(&zin[2*((size_t)8*Ls + k)]);
        const __m256d z24 = _mm256_fmaddsub_pd(z8, _mm256_set1_pd(twp[14]), _mm256_mul_pd(_mm256_set1_pd(twp[15]), _mm256_permute_pd(z8, 0x5)));
        const __m256d z9 = _mm256_loadu_pd(&zin[2*((size_t)9*Ls + k)]);
        const __m256d z25 = _mm256_fmaddsub_pd(z9, _mm256_set1_pd(twp[16]), _mm256_mul_pd(_mm256_set1_pd(twp[17]), _mm256_permute_pd(z9, 0x5)));
        const __m256d z40 = _mm256_add_pd(z24, z25);
        _mm256_storeu_pd(&S[32], z40);
        const __m256d z55 = _mm256_sub_pd(z24, z25);
        const __m256d z56 = _mm256_xor_pd(_mm256_permute_pd(z55, 0x5), _M_RE);
        _mm256_storeu_pd(&S[64], z56);
        const __m256d z81 = _mm256_add_pd(z78, z40);
        _mm256_storeu_pd(&zout[2*((size_t)0*OLs + k)], z81);
        }
        { /* ODD PASS 2: output pairs m = 1..4, term loop over S[] */
        const __m256d x0 = _mm256_loadu_pd(&S[0]);
        __m256d p0 = x0;
        __m256d q0 = _mm256_set1_pd(0.0);
        __m256d p1 = x0;
        __m256d q1 = _mm256_set1_pd(0.0);
        __m256d p2 = x0;
        __m256d q2 = _mm256_set1_pd(0.0);
        __m256d p3 = x0;
        __m256d q3 = _mm256_set1_pd(0.0);
        for (int i = 0; i < 8; i++) {
            const __m256d sv = _mm256_loadu_pd(&S[4 * (1 + i)]);
            const __m256d rv = _mm256_loadu_pd(&S[4 * (9 + i)]);
            p0 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDC_17[0][i]), sv, p0);
            q0 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDS_17[0][i]), rv, q0);
            p1 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDC_17[1][i]), sv, p1);
            q1 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDS_17[1][i]), rv, q1);
            p2 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDC_17[2][i]), sv, p2);
            q2 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDS_17[2][i]), rv, q2);
            p3 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDC_17[3][i]), sv, p3);
            q3 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDS_17[3][i]), rv, q3);
        }
        const __m256d a0 = _mm256_add_pd(p0, q0);
        const __m256d b0 = _mm256_sub_pd(p0, q0);
        const __m256d oa0 = a0;
        _mm256_storeu_pd(&zout[2*((size_t)1*OLs + k)], oa0);
        const __m256d ob0 = b0;
        _mm256_storeu_pd(&zout[2*((size_t)16*OLs + k)], ob0);
        const __m256d a1 = _mm256_add_pd(p1, q1);
        const __m256d b1 = _mm256_sub_pd(p1, q1);
        const __m256d oa1 = a1;
        _mm256_storeu_pd(&zout[2*((size_t)2*OLs + k)], oa1);
        const __m256d ob1 = b1;
        _mm256_storeu_pd(&zout[2*((size_t)15*OLs + k)], ob1);
        const __m256d a2 = _mm256_add_pd(p2, q2);
        const __m256d b2 = _mm256_sub_pd(p2, q2);
        const __m256d oa2 = a2;
        _mm256_storeu_pd(&zout[2*((size_t)3*OLs + k)], oa2);
        const __m256d ob2 = b2;
        _mm256_storeu_pd(&zout[2*((size_t)14*OLs + k)], ob2);
        const __m256d a3 = _mm256_add_pd(p3, q3);
        const __m256d b3 = _mm256_sub_pd(p3, q3);
        const __m256d oa3 = a3;
        _mm256_storeu_pd(&zout[2*((size_t)4*OLs + k)], oa3);
        const __m256d ob3 = b3;
        _mm256_storeu_pd(&zout[2*((size_t)13*OLs + k)], ob3);
        }
        { /* ODD PASS 2: output pairs m = 5..8, term loop over S[] */
        const __m256d x0 = _mm256_loadu_pd(&S[0]);
        __m256d p0 = x0;
        __m256d q0 = _mm256_set1_pd(0.0);
        __m256d p1 = x0;
        __m256d q1 = _mm256_set1_pd(0.0);
        __m256d p2 = x0;
        __m256d q2 = _mm256_set1_pd(0.0);
        __m256d p3 = x0;
        __m256d q3 = _mm256_set1_pd(0.0);
        for (int i = 0; i < 8; i++) {
            const __m256d sv = _mm256_loadu_pd(&S[4 * (1 + i)]);
            const __m256d rv = _mm256_loadu_pd(&S[4 * (9 + i)]);
            p0 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDC_17[4][i]), sv, p0);
            q0 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDS_17[4][i]), rv, q0);
            p1 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDC_17[5][i]), sv, p1);
            q1 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDS_17[5][i]), rv, q1);
            p2 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDC_17[6][i]), sv, p2);
            q2 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDS_17[6][i]), rv, q2);
            p3 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDC_17[7][i]), sv, p3);
            q3 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDS_17[7][i]), rv, q3);
        }
        const __m256d a0 = _mm256_add_pd(p0, q0);
        const __m256d b0 = _mm256_sub_pd(p0, q0);
        const __m256d oa0 = a0;
        _mm256_storeu_pd(&zout[2*((size_t)5*OLs + k)], oa0);
        const __m256d ob0 = b0;
        _mm256_storeu_pd(&zout[2*((size_t)12*OLs + k)], ob0);
        const __m256d a1 = _mm256_add_pd(p1, q1);
        const __m256d b1 = _mm256_sub_pd(p1, q1);
        const __m256d oa1 = a1;
        _mm256_storeu_pd(&zout[2*((size_t)6*OLs + k)], oa1);
        const __m256d ob1 = b1;
        _mm256_storeu_pd(&zout[2*((size_t)11*OLs + k)], ob1);
        const __m256d a2 = _mm256_add_pd(p2, q2);
        const __m256d b2 = _mm256_sub_pd(p2, q2);
        const __m256d oa2 = a2;
        _mm256_storeu_pd(&zout[2*((size_t)7*OLs + k)], oa2);
        const __m256d ob2 = b2;
        _mm256_storeu_pd(&zout[2*((size_t)10*OLs + k)], ob2);
        const __m256d a3 = _mm256_add_pd(p3, q3);
        const __m256d b3 = _mm256_sub_pd(p3, q3);
        const __m256d oa3 = a3;
        _mm256_storeu_pd(&zout[2*((size_t)8*OLs + k)], oa3);
        const __m256d ob3 = b3;
        _mm256_storeu_pd(&zout[2*((size_t)9*OLs + k)], ob3);
        }
    }
    if (k < count) {  /* the odd blocked passes at VEX-128, one complex */
        { /* ODD PASS 1 (pair order): legs -> X[0], pairs -> S[0..16] */
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        _mm_storeu_pd(&S[0], z0);
        const __m128d z1 = _mm_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m128d z17 = _mm_fmaddsub_pd(z1, _mm_set1_pd(twp[0]), _mm_mul_pd(_mm_set1_pd(twp[1]), _mm_permute_pd(z1, 0x1)));
        const __m128d z16 = _mm_loadu_pd(&zin[2*((size_t)16*Ls + k)]);
        const __m128d z32 = _mm_fmaddsub_pd(z16, _mm_set1_pd(twp[30]), _mm_mul_pd(_mm_set1_pd(twp[31]), _mm_permute_pd(z16, 0x1)));
        const __m128d z33 = _mm_add_pd(z17, z32);
        _mm_storeu_pd(&S[4], z33);
        const __m128d z41 = _mm_sub_pd(z17, z32);
        const __m128d z42 = _mm_xor_pd(_mm_permute_pd(z41, 0x1), _M_RE_n);
        _mm_storeu_pd(&S[36], z42);
        const __m128d z60 = _mm_add_pd(z0, z33);
        const __m128d z2 = _mm_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m128d z18 = _mm_fmaddsub_pd(z2, _mm_set1_pd(twp[2]), _mm_mul_pd(_mm_set1_pd(twp[3]), _mm_permute_pd(z2, 0x1)));
        const __m128d z15 = _mm_loadu_pd(&zin[2*((size_t)15*Ls + k)]);
        const __m128d z31 = _mm_fmaddsub_pd(z15, _mm_set1_pd(twp[28]), _mm_mul_pd(_mm_set1_pd(twp[29]), _mm_permute_pd(z15, 0x1)));
        const __m128d z34 = _mm_add_pd(z18, z31);
        _mm_storeu_pd(&S[8], z34);
        const __m128d z43 = _mm_sub_pd(z18, z31);
        const __m128d z44 = _mm_xor_pd(_mm_permute_pd(z43, 0x1), _M_RE_n);
        _mm_storeu_pd(&S[40], z44);
        const __m128d z63 = _mm_add_pd(z60, z34);
        const __m128d z3 = _mm_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m128d z19 = _mm_fmaddsub_pd(z3, _mm_set1_pd(twp[4]), _mm_mul_pd(_mm_set1_pd(twp[5]), _mm_permute_pd(z3, 0x1)));
        const __m128d z14 = _mm_loadu_pd(&zin[2*((size_t)14*Ls + k)]);
        const __m128d z30 = _mm_fmaddsub_pd(z14, _mm_set1_pd(twp[26]), _mm_mul_pd(_mm_set1_pd(twp[27]), _mm_permute_pd(z14, 0x1)));
        const __m128d z35 = _mm_add_pd(z19, z30);
        _mm_storeu_pd(&S[12], z35);
        const __m128d z45 = _mm_sub_pd(z19, z30);
        const __m128d z46 = _mm_xor_pd(_mm_permute_pd(z45, 0x1), _M_RE_n);
        _mm_storeu_pd(&S[44], z46);
        const __m128d z66 = _mm_add_pd(z63, z35);
        const __m128d z4 = _mm_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m128d z20 = _mm_fmaddsub_pd(z4, _mm_set1_pd(twp[6]), _mm_mul_pd(_mm_set1_pd(twp[7]), _mm_permute_pd(z4, 0x1)));
        const __m128d z13 = _mm_loadu_pd(&zin[2*((size_t)13*Ls + k)]);
        const __m128d z29 = _mm_fmaddsub_pd(z13, _mm_set1_pd(twp[24]), _mm_mul_pd(_mm_set1_pd(twp[25]), _mm_permute_pd(z13, 0x1)));
        const __m128d z36 = _mm_add_pd(z20, z29);
        _mm_storeu_pd(&S[16], z36);
        const __m128d z47 = _mm_sub_pd(z20, z29);
        const __m128d z48 = _mm_xor_pd(_mm_permute_pd(z47, 0x1), _M_RE_n);
        _mm_storeu_pd(&S[48], z48);
        const __m128d z69 = _mm_add_pd(z66, z36);
        const __m128d z5 = _mm_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m128d z21 = _mm_fmaddsub_pd(z5, _mm_set1_pd(twp[8]), _mm_mul_pd(_mm_set1_pd(twp[9]), _mm_permute_pd(z5, 0x1)));
        const __m128d z12 = _mm_loadu_pd(&zin[2*((size_t)12*Ls + k)]);
        const __m128d z28 = _mm_fmaddsub_pd(z12, _mm_set1_pd(twp[22]), _mm_mul_pd(_mm_set1_pd(twp[23]), _mm_permute_pd(z12, 0x1)));
        const __m128d z37 = _mm_add_pd(z21, z28);
        _mm_storeu_pd(&S[20], z37);
        const __m128d z49 = _mm_sub_pd(z21, z28);
        const __m128d z50 = _mm_xor_pd(_mm_permute_pd(z49, 0x1), _M_RE_n);
        _mm_storeu_pd(&S[52], z50);
        const __m128d z72 = _mm_add_pd(z69, z37);
        const __m128d z6 = _mm_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m128d z22 = _mm_fmaddsub_pd(z6, _mm_set1_pd(twp[10]), _mm_mul_pd(_mm_set1_pd(twp[11]), _mm_permute_pd(z6, 0x1)));
        const __m128d z11 = _mm_loadu_pd(&zin[2*((size_t)11*Ls + k)]);
        const __m128d z27 = _mm_fmaddsub_pd(z11, _mm_set1_pd(twp[20]), _mm_mul_pd(_mm_set1_pd(twp[21]), _mm_permute_pd(z11, 0x1)));
        const __m128d z38 = _mm_add_pd(z22, z27);
        _mm_storeu_pd(&S[24], z38);
        const __m128d z51 = _mm_sub_pd(z22, z27);
        const __m128d z52 = _mm_xor_pd(_mm_permute_pd(z51, 0x1), _M_RE_n);
        _mm_storeu_pd(&S[56], z52);
        const __m128d z75 = _mm_add_pd(z72, z38);
        const __m128d z7 = _mm_loadu_pd(&zin[2*((size_t)7*Ls + k)]);
        const __m128d z23 = _mm_fmaddsub_pd(z7, _mm_set1_pd(twp[12]), _mm_mul_pd(_mm_set1_pd(twp[13]), _mm_permute_pd(z7, 0x1)));
        const __m128d z10 = _mm_loadu_pd(&zin[2*((size_t)10*Ls + k)]);
        const __m128d z26 = _mm_fmaddsub_pd(z10, _mm_set1_pd(twp[18]), _mm_mul_pd(_mm_set1_pd(twp[19]), _mm_permute_pd(z10, 0x1)));
        const __m128d z39 = _mm_add_pd(z23, z26);
        _mm_storeu_pd(&S[28], z39);
        const __m128d z53 = _mm_sub_pd(z23, z26);
        const __m128d z54 = _mm_xor_pd(_mm_permute_pd(z53, 0x1), _M_RE_n);
        _mm_storeu_pd(&S[60], z54);
        const __m128d z78 = _mm_add_pd(z75, z39);
        const __m128d z8 = _mm_loadu_pd(&zin[2*((size_t)8*Ls + k)]);
        const __m128d z24 = _mm_fmaddsub_pd(z8, _mm_set1_pd(twp[14]), _mm_mul_pd(_mm_set1_pd(twp[15]), _mm_permute_pd(z8, 0x1)));
        const __m128d z9 = _mm_loadu_pd(&zin[2*((size_t)9*Ls + k)]);
        const __m128d z25 = _mm_fmaddsub_pd(z9, _mm_set1_pd(twp[16]), _mm_mul_pd(_mm_set1_pd(twp[17]), _mm_permute_pd(z9, 0x1)));
        const __m128d z40 = _mm_add_pd(z24, z25);
        _mm_storeu_pd(&S[32], z40);
        const __m128d z55 = _mm_sub_pd(z24, z25);
        const __m128d z56 = _mm_xor_pd(_mm_permute_pd(z55, 0x1), _M_RE_n);
        _mm_storeu_pd(&S[64], z56);
        const __m128d z81 = _mm_add_pd(z78, z40);
        _mm_storeu_pd(&zout[2*((size_t)0*OLs + k)], z81);
        }
        { /* ODD PASS 2: output pairs m = 1..4, term loop over S[] */
        const __m128d x0 = _mm_loadu_pd(&S[0]);
        __m128d p0 = x0;
        __m128d q0 = _mm_set1_pd(0.0);
        __m128d p1 = x0;
        __m128d q1 = _mm_set1_pd(0.0);
        __m128d p2 = x0;
        __m128d q2 = _mm_set1_pd(0.0);
        __m128d p3 = x0;
        __m128d q3 = _mm_set1_pd(0.0);
        for (int i = 0; i < 8; i++) {
            const __m128d sv = _mm_loadu_pd(&S[4 * (1 + i)]);
            const __m128d rv = _mm_loadu_pd(&S[4 * (9 + i)]);
            p0 = _mm_fmadd_pd(_mm_set1_pd(_ODDC_17[0][i]), sv, p0);
            q0 = _mm_fmadd_pd(_mm_set1_pd(_ODDS_17[0][i]), rv, q0);
            p1 = _mm_fmadd_pd(_mm_set1_pd(_ODDC_17[1][i]), sv, p1);
            q1 = _mm_fmadd_pd(_mm_set1_pd(_ODDS_17[1][i]), rv, q1);
            p2 = _mm_fmadd_pd(_mm_set1_pd(_ODDC_17[2][i]), sv, p2);
            q2 = _mm_fmadd_pd(_mm_set1_pd(_ODDS_17[2][i]), rv, q2);
            p3 = _mm_fmadd_pd(_mm_set1_pd(_ODDC_17[3][i]), sv, p3);
            q3 = _mm_fmadd_pd(_mm_set1_pd(_ODDS_17[3][i]), rv, q3);
        }
        const __m128d a0 = _mm_add_pd(p0, q0);
        const __m128d b0 = _mm_sub_pd(p0, q0);
        const __m128d oa0 = a0;
        _mm_storeu_pd(&zout[2*((size_t)1*OLs + k)], oa0);
        const __m128d ob0 = b0;
        _mm_storeu_pd(&zout[2*((size_t)16*OLs + k)], ob0);
        const __m128d a1 = _mm_add_pd(p1, q1);
        const __m128d b1 = _mm_sub_pd(p1, q1);
        const __m128d oa1 = a1;
        _mm_storeu_pd(&zout[2*((size_t)2*OLs + k)], oa1);
        const __m128d ob1 = b1;
        _mm_storeu_pd(&zout[2*((size_t)15*OLs + k)], ob1);
        const __m128d a2 = _mm_add_pd(p2, q2);
        const __m128d b2 = _mm_sub_pd(p2, q2);
        const __m128d oa2 = a2;
        _mm_storeu_pd(&zout[2*((size_t)3*OLs + k)], oa2);
        const __m128d ob2 = b2;
        _mm_storeu_pd(&zout[2*((size_t)14*OLs + k)], ob2);
        const __m128d a3 = _mm_add_pd(p3, q3);
        const __m128d b3 = _mm_sub_pd(p3, q3);
        const __m128d oa3 = a3;
        _mm_storeu_pd(&zout[2*((size_t)4*OLs + k)], oa3);
        const __m128d ob3 = b3;
        _mm_storeu_pd(&zout[2*((size_t)13*OLs + k)], ob3);
        }
        { /* ODD PASS 2: output pairs m = 5..8, term loop over S[] */
        const __m128d x0 = _mm_loadu_pd(&S[0]);
        __m128d p0 = x0;
        __m128d q0 = _mm_set1_pd(0.0);
        __m128d p1 = x0;
        __m128d q1 = _mm_set1_pd(0.0);
        __m128d p2 = x0;
        __m128d q2 = _mm_set1_pd(0.0);
        __m128d p3 = x0;
        __m128d q3 = _mm_set1_pd(0.0);
        for (int i = 0; i < 8; i++) {
            const __m128d sv = _mm_loadu_pd(&S[4 * (1 + i)]);
            const __m128d rv = _mm_loadu_pd(&S[4 * (9 + i)]);
            p0 = _mm_fmadd_pd(_mm_set1_pd(_ODDC_17[4][i]), sv, p0);
            q0 = _mm_fmadd_pd(_mm_set1_pd(_ODDS_17[4][i]), rv, q0);
            p1 = _mm_fmadd_pd(_mm_set1_pd(_ODDC_17[5][i]), sv, p1);
            q1 = _mm_fmadd_pd(_mm_set1_pd(_ODDS_17[5][i]), rv, q1);
            p2 = _mm_fmadd_pd(_mm_set1_pd(_ODDC_17[6][i]), sv, p2);
            q2 = _mm_fmadd_pd(_mm_set1_pd(_ODDS_17[6][i]), rv, q2);
            p3 = _mm_fmadd_pd(_mm_set1_pd(_ODDC_17[7][i]), sv, p3);
            q3 = _mm_fmadd_pd(_mm_set1_pd(_ODDS_17[7][i]), rv, q3);
        }
        const __m128d a0 = _mm_add_pd(p0, q0);
        const __m128d b0 = _mm_sub_pd(p0, q0);
        const __m128d oa0 = a0;
        _mm_storeu_pd(&zout[2*((size_t)5*OLs + k)], oa0);
        const __m128d ob0 = b0;
        _mm_storeu_pd(&zout[2*((size_t)12*OLs + k)], ob0);
        const __m128d a1 = _mm_add_pd(p1, q1);
        const __m128d b1 = _mm_sub_pd(p1, q1);
        const __m128d oa1 = a1;
        _mm_storeu_pd(&zout[2*((size_t)6*OLs + k)], oa1);
        const __m128d ob1 = b1;
        _mm_storeu_pd(&zout[2*((size_t)11*OLs + k)], ob1);
        const __m128d a2 = _mm_add_pd(p2, q2);
        const __m128d b2 = _mm_sub_pd(p2, q2);
        const __m128d oa2 = a2;
        _mm_storeu_pd(&zout[2*((size_t)7*OLs + k)], oa2);
        const __m128d ob2 = b2;
        _mm_storeu_pd(&zout[2*((size_t)10*OLs + k)], ob2);
        const __m128d a3 = _mm_add_pd(p3, q3);
        const __m128d b3 = _mm_sub_pd(p3, q3);
        const __m128d oa3 = a3;
        _mm_storeu_pd(&zout[2*((size_t)8*OLs + k)], oa3);
        const __m128d ob3 = b3;
        _mm_storeu_pd(&zout[2*((size_t)9*OLs + k)], ob3);
        }
    }
    twp += 32;
    zin += 2 * Gs;
    zout += 2 * Gs;
    }
}
