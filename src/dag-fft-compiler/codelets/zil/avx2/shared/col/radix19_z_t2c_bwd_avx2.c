/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix19_z_t2c_bwd_avx2 - one backward stage of radix 19, in place, with one twiddle for each
 * leg and group.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   One call is one stage, in place, over OGs groups that stand Gs apart. For group d the 19 legs
 *   start at zin + 2*(l*Ls + d*Gs), l = 0..18, and `count` is the number of adjacent columns of a
 *   group. Leg l, for l = 1..18, is multiplied by its twiddle, and then the backward DFT of the
 *   legs is taken. Output p goes to the place of leg p. The backward DFT is not normalized. A
 *   column chain of a 2D plan passes the digits of its stage as the groups, with Gs the distance
 *   between two rows; the flat chain passes its blocks.
 *   tw_re holds, for each group d and each leg 1..18, one record [c, s] of two doubles: the
 *   twiddle c + i s, which the kernel broadcasts to all the columns. The caller builds the table,
 *   conjugated, and runs the stages of a chain in reverse. tw_im is not used.
 *   Any count of at least 1, for each group. The main loop takes 2 columns for each iteration;
 *   what it leaves: the last column in 128-bit vectors, with the same passes.
 *   The odd transform is taken in passes. Pass 1 forms the sums and the differences of the pairs
 *   of legs l and 19 - l, stores output 0, and parks the pairs in the array S[] on the stack. The
 *   later passes each take a block of 6 pairs of outputs p and 19 - p and read the parked values
 *   back. So the kernel holds about 12 values at once, where a body of one pass opens the sums of
 *   all 19 outputs together. Pass 1 loads the legs pair by pair.
 *
 * Figures, one iteration of the main loop: 2 columns
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             108: 45 add/sub, 18 mul, 36 fused multiply-add, 9 sign flips
 *   shuffles               27
 *   loads / stores         25 / 38, and 54 broadcasts of a scalar
 *   values alive at once   12 at most, in the order written
 *   stack, GCC 16.2 -O3    46 stores, 36 reads (whole function, widest registers, S[] included)
 *
 * Made by
 *   gen_radix.exe 19 --cil-t2c --cil-bwd --isa avx2 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m256d _M_RE = { -0.0, 0.0, -0.0, 0.0 };  /* negate re lanes: x*(+i) */
static const __m128d _M_RE_n = { -0.0, 0.0 };  /* tail twin */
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
void radix19_z_t2c_bwd_avx2(
    const double *            zin,
    const double *            zin_unused,
    double       *            zout,
    double       *            zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im;
    double S[76];  /* half-DFT spill: function-scope, L1-hot across iterations */
    const double *twp = tw_re;
    for (size_t d = 0; d < OGs; d++) {
    size_t k = 0;
    for (; k + 2 <= count; k += 2) {
        { /* ODD PASS 1 (pair order): legs -> X[0], pairs -> S[0..18] */
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        _mm256_storeu_pd(&S[0], z0);
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m256d z19 = _mm256_fmaddsub_pd(z1, _mm256_set1_pd(twp[0]), _mm256_mul_pd(_mm256_set1_pd(twp[1]), _mm256_permute_pd(z1, 0x5)));
        const __m256d z18 = _mm256_loadu_pd(&zin[2*((size_t)18*Ls + k)]);
        const __m256d z36 = _mm256_fmaddsub_pd(z18, _mm256_set1_pd(twp[34]), _mm256_mul_pd(_mm256_set1_pd(twp[35]), _mm256_permute_pd(z18, 0x5)));
        const __m256d z37 = _mm256_add_pd(z19, z36);
        _mm256_storeu_pd(&S[4], z37);
        const __m256d z46 = _mm256_sub_pd(z19, z36);
        const __m256d z47 = _mm256_xor_pd(_mm256_permute_pd(z46, 0x5), _M_RE);
        _mm256_storeu_pd(&S[40], z47);
        const __m256d z67 = _mm256_add_pd(z0, z37);
        const __m256d z2 = _mm256_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m256d z20 = _mm256_fmaddsub_pd(z2, _mm256_set1_pd(twp[2]), _mm256_mul_pd(_mm256_set1_pd(twp[3]), _mm256_permute_pd(z2, 0x5)));
        const __m256d z17 = _mm256_loadu_pd(&zin[2*((size_t)17*Ls + k)]);
        const __m256d z35 = _mm256_fmaddsub_pd(z17, _mm256_set1_pd(twp[32]), _mm256_mul_pd(_mm256_set1_pd(twp[33]), _mm256_permute_pd(z17, 0x5)));
        const __m256d z38 = _mm256_add_pd(z20, z35);
        _mm256_storeu_pd(&S[8], z38);
        const __m256d z48 = _mm256_sub_pd(z20, z35);
        const __m256d z49 = _mm256_xor_pd(_mm256_permute_pd(z48, 0x5), _M_RE);
        _mm256_storeu_pd(&S[44], z49);
        const __m256d z70 = _mm256_add_pd(z67, z38);
        const __m256d z3 = _mm256_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m256d z21 = _mm256_fmaddsub_pd(z3, _mm256_set1_pd(twp[4]), _mm256_mul_pd(_mm256_set1_pd(twp[5]), _mm256_permute_pd(z3, 0x5)));
        const __m256d z16 = _mm256_loadu_pd(&zin[2*((size_t)16*Ls + k)]);
        const __m256d z34 = _mm256_fmaddsub_pd(z16, _mm256_set1_pd(twp[30]), _mm256_mul_pd(_mm256_set1_pd(twp[31]), _mm256_permute_pd(z16, 0x5)));
        const __m256d z39 = _mm256_add_pd(z21, z34);
        _mm256_storeu_pd(&S[12], z39);
        const __m256d z50 = _mm256_sub_pd(z21, z34);
        const __m256d z51 = _mm256_xor_pd(_mm256_permute_pd(z50, 0x5), _M_RE);
        _mm256_storeu_pd(&S[48], z51);
        const __m256d z73 = _mm256_add_pd(z70, z39);
        const __m256d z4 = _mm256_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m256d z22 = _mm256_fmaddsub_pd(z4, _mm256_set1_pd(twp[6]), _mm256_mul_pd(_mm256_set1_pd(twp[7]), _mm256_permute_pd(z4, 0x5)));
        const __m256d z15 = _mm256_loadu_pd(&zin[2*((size_t)15*Ls + k)]);
        const __m256d z33 = _mm256_fmaddsub_pd(z15, _mm256_set1_pd(twp[28]), _mm256_mul_pd(_mm256_set1_pd(twp[29]), _mm256_permute_pd(z15, 0x5)));
        const __m256d z40 = _mm256_add_pd(z22, z33);
        _mm256_storeu_pd(&S[16], z40);
        const __m256d z52 = _mm256_sub_pd(z22, z33);
        const __m256d z53 = _mm256_xor_pd(_mm256_permute_pd(z52, 0x5), _M_RE);
        _mm256_storeu_pd(&S[52], z53);
        const __m256d z76 = _mm256_add_pd(z73, z40);
        const __m256d z5 = _mm256_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m256d z23 = _mm256_fmaddsub_pd(z5, _mm256_set1_pd(twp[8]), _mm256_mul_pd(_mm256_set1_pd(twp[9]), _mm256_permute_pd(z5, 0x5)));
        const __m256d z14 = _mm256_loadu_pd(&zin[2*((size_t)14*Ls + k)]);
        const __m256d z32 = _mm256_fmaddsub_pd(z14, _mm256_set1_pd(twp[26]), _mm256_mul_pd(_mm256_set1_pd(twp[27]), _mm256_permute_pd(z14, 0x5)));
        const __m256d z41 = _mm256_add_pd(z23, z32);
        _mm256_storeu_pd(&S[20], z41);
        const __m256d z54 = _mm256_sub_pd(z23, z32);
        const __m256d z55 = _mm256_xor_pd(_mm256_permute_pd(z54, 0x5), _M_RE);
        _mm256_storeu_pd(&S[56], z55);
        const __m256d z79 = _mm256_add_pd(z76, z41);
        const __m256d z6 = _mm256_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m256d z24 = _mm256_fmaddsub_pd(z6, _mm256_set1_pd(twp[10]), _mm256_mul_pd(_mm256_set1_pd(twp[11]), _mm256_permute_pd(z6, 0x5)));
        const __m256d z13 = _mm256_loadu_pd(&zin[2*((size_t)13*Ls + k)]);
        const __m256d z31 = _mm256_fmaddsub_pd(z13, _mm256_set1_pd(twp[24]), _mm256_mul_pd(_mm256_set1_pd(twp[25]), _mm256_permute_pd(z13, 0x5)));
        const __m256d z42 = _mm256_add_pd(z24, z31);
        _mm256_storeu_pd(&S[24], z42);
        const __m256d z56 = _mm256_sub_pd(z24, z31);
        const __m256d z57 = _mm256_xor_pd(_mm256_permute_pd(z56, 0x5), _M_RE);
        _mm256_storeu_pd(&S[60], z57);
        const __m256d z82 = _mm256_add_pd(z79, z42);
        const __m256d z7 = _mm256_loadu_pd(&zin[2*((size_t)7*Ls + k)]);
        const __m256d z25 = _mm256_fmaddsub_pd(z7, _mm256_set1_pd(twp[12]), _mm256_mul_pd(_mm256_set1_pd(twp[13]), _mm256_permute_pd(z7, 0x5)));
        const __m256d z12 = _mm256_loadu_pd(&zin[2*((size_t)12*Ls + k)]);
        const __m256d z30 = _mm256_fmaddsub_pd(z12, _mm256_set1_pd(twp[22]), _mm256_mul_pd(_mm256_set1_pd(twp[23]), _mm256_permute_pd(z12, 0x5)));
        const __m256d z43 = _mm256_add_pd(z25, z30);
        _mm256_storeu_pd(&S[28], z43);
        const __m256d z58 = _mm256_sub_pd(z25, z30);
        const __m256d z59 = _mm256_xor_pd(_mm256_permute_pd(z58, 0x5), _M_RE);
        _mm256_storeu_pd(&S[64], z59);
        const __m256d z85 = _mm256_add_pd(z82, z43);
        const __m256d z8 = _mm256_loadu_pd(&zin[2*((size_t)8*Ls + k)]);
        const __m256d z26 = _mm256_fmaddsub_pd(z8, _mm256_set1_pd(twp[14]), _mm256_mul_pd(_mm256_set1_pd(twp[15]), _mm256_permute_pd(z8, 0x5)));
        const __m256d z11 = _mm256_loadu_pd(&zin[2*((size_t)11*Ls + k)]);
        const __m256d z29 = _mm256_fmaddsub_pd(z11, _mm256_set1_pd(twp[20]), _mm256_mul_pd(_mm256_set1_pd(twp[21]), _mm256_permute_pd(z11, 0x5)));
        const __m256d z44 = _mm256_add_pd(z26, z29);
        _mm256_storeu_pd(&S[32], z44);
        const __m256d z60 = _mm256_sub_pd(z26, z29);
        const __m256d z61 = _mm256_xor_pd(_mm256_permute_pd(z60, 0x5), _M_RE);
        _mm256_storeu_pd(&S[68], z61);
        const __m256d z88 = _mm256_add_pd(z85, z44);
        const __m256d z9 = _mm256_loadu_pd(&zin[2*((size_t)9*Ls + k)]);
        const __m256d z27 = _mm256_fmaddsub_pd(z9, _mm256_set1_pd(twp[16]), _mm256_mul_pd(_mm256_set1_pd(twp[17]), _mm256_permute_pd(z9, 0x5)));
        const __m256d z10 = _mm256_loadu_pd(&zin[2*((size_t)10*Ls + k)]);
        const __m256d z28 = _mm256_fmaddsub_pd(z10, _mm256_set1_pd(twp[18]), _mm256_mul_pd(_mm256_set1_pd(twp[19]), _mm256_permute_pd(z10, 0x5)));
        const __m256d z45 = _mm256_add_pd(z27, z28);
        _mm256_storeu_pd(&S[36], z45);
        const __m256d z62 = _mm256_sub_pd(z27, z28);
        const __m256d z63 = _mm256_xor_pd(_mm256_permute_pd(z62, 0x5), _M_RE);
        _mm256_storeu_pd(&S[72], z63);
        const __m256d z91 = _mm256_add_pd(z88, z45);
        _mm256_storeu_pd(&zout[2*((size_t)0*OLs + k)], z91);
        }
        { /* ODD PASS 2: output pairs m = 1..5, term loop over S[] */
        const __m256d x0 = _mm256_loadu_pd(&S[0]);
        __m256d p0 = x0;
        __m256d q0 = _mm256_set1_pd(0.0);
        __m256d p1 = x0;
        __m256d q1 = _mm256_set1_pd(0.0);
        __m256d p2 = x0;
        __m256d q2 = _mm256_set1_pd(0.0);
        __m256d p3 = x0;
        __m256d q3 = _mm256_set1_pd(0.0);
        __m256d p4 = x0;
        __m256d q4 = _mm256_set1_pd(0.0);
        for (int i = 0; i < 9; i++) {
            const __m256d sv = _mm256_loadu_pd(&S[4 * (1 + i)]);
            const __m256d rv = _mm256_loadu_pd(&S[4 * (10 + i)]);
            p0 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDC_19[0][i]), sv, p0);
            q0 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDS_19[0][i]), rv, q0);
            p1 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDC_19[1][i]), sv, p1);
            q1 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDS_19[1][i]), rv, q1);
            p2 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDC_19[2][i]), sv, p2);
            q2 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDS_19[2][i]), rv, q2);
            p3 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDC_19[3][i]), sv, p3);
            q3 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDS_19[3][i]), rv, q3);
            p4 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDC_19[4][i]), sv, p4);
            q4 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDS_19[4][i]), rv, q4);
        }
        const __m256d a0 = _mm256_add_pd(p0, q0);
        const __m256d b0 = _mm256_sub_pd(p0, q0);
        const __m256d oa0 = a0;
        _mm256_storeu_pd(&zout[2*((size_t)1*OLs + k)], oa0);
        const __m256d ob0 = b0;
        _mm256_storeu_pd(&zout[2*((size_t)18*OLs + k)], ob0);
        const __m256d a1 = _mm256_add_pd(p1, q1);
        const __m256d b1 = _mm256_sub_pd(p1, q1);
        const __m256d oa1 = a1;
        _mm256_storeu_pd(&zout[2*((size_t)2*OLs + k)], oa1);
        const __m256d ob1 = b1;
        _mm256_storeu_pd(&zout[2*((size_t)17*OLs + k)], ob1);
        const __m256d a2 = _mm256_add_pd(p2, q2);
        const __m256d b2 = _mm256_sub_pd(p2, q2);
        const __m256d oa2 = a2;
        _mm256_storeu_pd(&zout[2*((size_t)3*OLs + k)], oa2);
        const __m256d ob2 = b2;
        _mm256_storeu_pd(&zout[2*((size_t)16*OLs + k)], ob2);
        const __m256d a3 = _mm256_add_pd(p3, q3);
        const __m256d b3 = _mm256_sub_pd(p3, q3);
        const __m256d oa3 = a3;
        _mm256_storeu_pd(&zout[2*((size_t)4*OLs + k)], oa3);
        const __m256d ob3 = b3;
        _mm256_storeu_pd(&zout[2*((size_t)15*OLs + k)], ob3);
        const __m256d a4 = _mm256_add_pd(p4, q4);
        const __m256d b4 = _mm256_sub_pd(p4, q4);
        const __m256d oa4 = a4;
        _mm256_storeu_pd(&zout[2*((size_t)5*OLs + k)], oa4);
        const __m256d ob4 = b4;
        _mm256_storeu_pd(&zout[2*((size_t)14*OLs + k)], ob4);
        }
        { /* ODD PASS 2: output pairs m = 6..9, term loop over S[] */
        const __m256d x0 = _mm256_loadu_pd(&S[0]);
        __m256d p0 = x0;
        __m256d q0 = _mm256_set1_pd(0.0);
        __m256d p1 = x0;
        __m256d q1 = _mm256_set1_pd(0.0);
        __m256d p2 = x0;
        __m256d q2 = _mm256_set1_pd(0.0);
        __m256d p3 = x0;
        __m256d q3 = _mm256_set1_pd(0.0);
        for (int i = 0; i < 9; i++) {
            const __m256d sv = _mm256_loadu_pd(&S[4 * (1 + i)]);
            const __m256d rv = _mm256_loadu_pd(&S[4 * (10 + i)]);
            p0 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDC_19[5][i]), sv, p0);
            q0 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDS_19[5][i]), rv, q0);
            p1 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDC_19[6][i]), sv, p1);
            q1 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDS_19[6][i]), rv, q1);
            p2 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDC_19[7][i]), sv, p2);
            q2 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDS_19[7][i]), rv, q2);
            p3 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDC_19[8][i]), sv, p3);
            q3 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDS_19[8][i]), rv, q3);
        }
        const __m256d a0 = _mm256_add_pd(p0, q0);
        const __m256d b0 = _mm256_sub_pd(p0, q0);
        const __m256d oa0 = a0;
        _mm256_storeu_pd(&zout[2*((size_t)6*OLs + k)], oa0);
        const __m256d ob0 = b0;
        _mm256_storeu_pd(&zout[2*((size_t)13*OLs + k)], ob0);
        const __m256d a1 = _mm256_add_pd(p1, q1);
        const __m256d b1 = _mm256_sub_pd(p1, q1);
        const __m256d oa1 = a1;
        _mm256_storeu_pd(&zout[2*((size_t)7*OLs + k)], oa1);
        const __m256d ob1 = b1;
        _mm256_storeu_pd(&zout[2*((size_t)12*OLs + k)], ob1);
        const __m256d a2 = _mm256_add_pd(p2, q2);
        const __m256d b2 = _mm256_sub_pd(p2, q2);
        const __m256d oa2 = a2;
        _mm256_storeu_pd(&zout[2*((size_t)8*OLs + k)], oa2);
        const __m256d ob2 = b2;
        _mm256_storeu_pd(&zout[2*((size_t)11*OLs + k)], ob2);
        const __m256d a3 = _mm256_add_pd(p3, q3);
        const __m256d b3 = _mm256_sub_pd(p3, q3);
        const __m256d oa3 = a3;
        _mm256_storeu_pd(&zout[2*((size_t)9*OLs + k)], oa3);
        const __m256d ob3 = b3;
        _mm256_storeu_pd(&zout[2*((size_t)10*OLs + k)], ob3);
        }
    }
    if (k < count) {  /* the odd blocked passes at VEX-128, one complex */
        { /* ODD PASS 1 (pair order): legs -> X[0], pairs -> S[0..18] */
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        _mm_storeu_pd(&S[0], z0);
        const __m128d z1 = _mm_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m128d z19 = _mm_fmaddsub_pd(z1, _mm_set1_pd(twp[0]), _mm_mul_pd(_mm_set1_pd(twp[1]), _mm_permute_pd(z1, 0x1)));
        const __m128d z18 = _mm_loadu_pd(&zin[2*((size_t)18*Ls + k)]);
        const __m128d z36 = _mm_fmaddsub_pd(z18, _mm_set1_pd(twp[34]), _mm_mul_pd(_mm_set1_pd(twp[35]), _mm_permute_pd(z18, 0x1)));
        const __m128d z37 = _mm_add_pd(z19, z36);
        _mm_storeu_pd(&S[4], z37);
        const __m128d z46 = _mm_sub_pd(z19, z36);
        const __m128d z47 = _mm_xor_pd(_mm_permute_pd(z46, 0x1), _M_RE_n);
        _mm_storeu_pd(&S[40], z47);
        const __m128d z67 = _mm_add_pd(z0, z37);
        const __m128d z2 = _mm_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m128d z20 = _mm_fmaddsub_pd(z2, _mm_set1_pd(twp[2]), _mm_mul_pd(_mm_set1_pd(twp[3]), _mm_permute_pd(z2, 0x1)));
        const __m128d z17 = _mm_loadu_pd(&zin[2*((size_t)17*Ls + k)]);
        const __m128d z35 = _mm_fmaddsub_pd(z17, _mm_set1_pd(twp[32]), _mm_mul_pd(_mm_set1_pd(twp[33]), _mm_permute_pd(z17, 0x1)));
        const __m128d z38 = _mm_add_pd(z20, z35);
        _mm_storeu_pd(&S[8], z38);
        const __m128d z48 = _mm_sub_pd(z20, z35);
        const __m128d z49 = _mm_xor_pd(_mm_permute_pd(z48, 0x1), _M_RE_n);
        _mm_storeu_pd(&S[44], z49);
        const __m128d z70 = _mm_add_pd(z67, z38);
        const __m128d z3 = _mm_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m128d z21 = _mm_fmaddsub_pd(z3, _mm_set1_pd(twp[4]), _mm_mul_pd(_mm_set1_pd(twp[5]), _mm_permute_pd(z3, 0x1)));
        const __m128d z16 = _mm_loadu_pd(&zin[2*((size_t)16*Ls + k)]);
        const __m128d z34 = _mm_fmaddsub_pd(z16, _mm_set1_pd(twp[30]), _mm_mul_pd(_mm_set1_pd(twp[31]), _mm_permute_pd(z16, 0x1)));
        const __m128d z39 = _mm_add_pd(z21, z34);
        _mm_storeu_pd(&S[12], z39);
        const __m128d z50 = _mm_sub_pd(z21, z34);
        const __m128d z51 = _mm_xor_pd(_mm_permute_pd(z50, 0x1), _M_RE_n);
        _mm_storeu_pd(&S[48], z51);
        const __m128d z73 = _mm_add_pd(z70, z39);
        const __m128d z4 = _mm_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m128d z22 = _mm_fmaddsub_pd(z4, _mm_set1_pd(twp[6]), _mm_mul_pd(_mm_set1_pd(twp[7]), _mm_permute_pd(z4, 0x1)));
        const __m128d z15 = _mm_loadu_pd(&zin[2*((size_t)15*Ls + k)]);
        const __m128d z33 = _mm_fmaddsub_pd(z15, _mm_set1_pd(twp[28]), _mm_mul_pd(_mm_set1_pd(twp[29]), _mm_permute_pd(z15, 0x1)));
        const __m128d z40 = _mm_add_pd(z22, z33);
        _mm_storeu_pd(&S[16], z40);
        const __m128d z52 = _mm_sub_pd(z22, z33);
        const __m128d z53 = _mm_xor_pd(_mm_permute_pd(z52, 0x1), _M_RE_n);
        _mm_storeu_pd(&S[52], z53);
        const __m128d z76 = _mm_add_pd(z73, z40);
        const __m128d z5 = _mm_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m128d z23 = _mm_fmaddsub_pd(z5, _mm_set1_pd(twp[8]), _mm_mul_pd(_mm_set1_pd(twp[9]), _mm_permute_pd(z5, 0x1)));
        const __m128d z14 = _mm_loadu_pd(&zin[2*((size_t)14*Ls + k)]);
        const __m128d z32 = _mm_fmaddsub_pd(z14, _mm_set1_pd(twp[26]), _mm_mul_pd(_mm_set1_pd(twp[27]), _mm_permute_pd(z14, 0x1)));
        const __m128d z41 = _mm_add_pd(z23, z32);
        _mm_storeu_pd(&S[20], z41);
        const __m128d z54 = _mm_sub_pd(z23, z32);
        const __m128d z55 = _mm_xor_pd(_mm_permute_pd(z54, 0x1), _M_RE_n);
        _mm_storeu_pd(&S[56], z55);
        const __m128d z79 = _mm_add_pd(z76, z41);
        const __m128d z6 = _mm_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m128d z24 = _mm_fmaddsub_pd(z6, _mm_set1_pd(twp[10]), _mm_mul_pd(_mm_set1_pd(twp[11]), _mm_permute_pd(z6, 0x1)));
        const __m128d z13 = _mm_loadu_pd(&zin[2*((size_t)13*Ls + k)]);
        const __m128d z31 = _mm_fmaddsub_pd(z13, _mm_set1_pd(twp[24]), _mm_mul_pd(_mm_set1_pd(twp[25]), _mm_permute_pd(z13, 0x1)));
        const __m128d z42 = _mm_add_pd(z24, z31);
        _mm_storeu_pd(&S[24], z42);
        const __m128d z56 = _mm_sub_pd(z24, z31);
        const __m128d z57 = _mm_xor_pd(_mm_permute_pd(z56, 0x1), _M_RE_n);
        _mm_storeu_pd(&S[60], z57);
        const __m128d z82 = _mm_add_pd(z79, z42);
        const __m128d z7 = _mm_loadu_pd(&zin[2*((size_t)7*Ls + k)]);
        const __m128d z25 = _mm_fmaddsub_pd(z7, _mm_set1_pd(twp[12]), _mm_mul_pd(_mm_set1_pd(twp[13]), _mm_permute_pd(z7, 0x1)));
        const __m128d z12 = _mm_loadu_pd(&zin[2*((size_t)12*Ls + k)]);
        const __m128d z30 = _mm_fmaddsub_pd(z12, _mm_set1_pd(twp[22]), _mm_mul_pd(_mm_set1_pd(twp[23]), _mm_permute_pd(z12, 0x1)));
        const __m128d z43 = _mm_add_pd(z25, z30);
        _mm_storeu_pd(&S[28], z43);
        const __m128d z58 = _mm_sub_pd(z25, z30);
        const __m128d z59 = _mm_xor_pd(_mm_permute_pd(z58, 0x1), _M_RE_n);
        _mm_storeu_pd(&S[64], z59);
        const __m128d z85 = _mm_add_pd(z82, z43);
        const __m128d z8 = _mm_loadu_pd(&zin[2*((size_t)8*Ls + k)]);
        const __m128d z26 = _mm_fmaddsub_pd(z8, _mm_set1_pd(twp[14]), _mm_mul_pd(_mm_set1_pd(twp[15]), _mm_permute_pd(z8, 0x1)));
        const __m128d z11 = _mm_loadu_pd(&zin[2*((size_t)11*Ls + k)]);
        const __m128d z29 = _mm_fmaddsub_pd(z11, _mm_set1_pd(twp[20]), _mm_mul_pd(_mm_set1_pd(twp[21]), _mm_permute_pd(z11, 0x1)));
        const __m128d z44 = _mm_add_pd(z26, z29);
        _mm_storeu_pd(&S[32], z44);
        const __m128d z60 = _mm_sub_pd(z26, z29);
        const __m128d z61 = _mm_xor_pd(_mm_permute_pd(z60, 0x1), _M_RE_n);
        _mm_storeu_pd(&S[68], z61);
        const __m128d z88 = _mm_add_pd(z85, z44);
        const __m128d z9 = _mm_loadu_pd(&zin[2*((size_t)9*Ls + k)]);
        const __m128d z27 = _mm_fmaddsub_pd(z9, _mm_set1_pd(twp[16]), _mm_mul_pd(_mm_set1_pd(twp[17]), _mm_permute_pd(z9, 0x1)));
        const __m128d z10 = _mm_loadu_pd(&zin[2*((size_t)10*Ls + k)]);
        const __m128d z28 = _mm_fmaddsub_pd(z10, _mm_set1_pd(twp[18]), _mm_mul_pd(_mm_set1_pd(twp[19]), _mm_permute_pd(z10, 0x1)));
        const __m128d z45 = _mm_add_pd(z27, z28);
        _mm_storeu_pd(&S[36], z45);
        const __m128d z62 = _mm_sub_pd(z27, z28);
        const __m128d z63 = _mm_xor_pd(_mm_permute_pd(z62, 0x1), _M_RE_n);
        _mm_storeu_pd(&S[72], z63);
        const __m128d z91 = _mm_add_pd(z88, z45);
        _mm_storeu_pd(&zout[2*((size_t)0*OLs + k)], z91);
        }
        { /* ODD PASS 2: output pairs m = 1..5, term loop over S[] */
        const __m128d x0 = _mm_loadu_pd(&S[0]);
        __m128d p0 = x0;
        __m128d q0 = _mm_set1_pd(0.0);
        __m128d p1 = x0;
        __m128d q1 = _mm_set1_pd(0.0);
        __m128d p2 = x0;
        __m128d q2 = _mm_set1_pd(0.0);
        __m128d p3 = x0;
        __m128d q3 = _mm_set1_pd(0.0);
        __m128d p4 = x0;
        __m128d q4 = _mm_set1_pd(0.0);
        for (int i = 0; i < 9; i++) {
            const __m128d sv = _mm_loadu_pd(&S[4 * (1 + i)]);
            const __m128d rv = _mm_loadu_pd(&S[4 * (10 + i)]);
            p0 = _mm_fmadd_pd(_mm_set1_pd(_ODDC_19[0][i]), sv, p0);
            q0 = _mm_fmadd_pd(_mm_set1_pd(_ODDS_19[0][i]), rv, q0);
            p1 = _mm_fmadd_pd(_mm_set1_pd(_ODDC_19[1][i]), sv, p1);
            q1 = _mm_fmadd_pd(_mm_set1_pd(_ODDS_19[1][i]), rv, q1);
            p2 = _mm_fmadd_pd(_mm_set1_pd(_ODDC_19[2][i]), sv, p2);
            q2 = _mm_fmadd_pd(_mm_set1_pd(_ODDS_19[2][i]), rv, q2);
            p3 = _mm_fmadd_pd(_mm_set1_pd(_ODDC_19[3][i]), sv, p3);
            q3 = _mm_fmadd_pd(_mm_set1_pd(_ODDS_19[3][i]), rv, q3);
            p4 = _mm_fmadd_pd(_mm_set1_pd(_ODDC_19[4][i]), sv, p4);
            q4 = _mm_fmadd_pd(_mm_set1_pd(_ODDS_19[4][i]), rv, q4);
        }
        const __m128d a0 = _mm_add_pd(p0, q0);
        const __m128d b0 = _mm_sub_pd(p0, q0);
        const __m128d oa0 = a0;
        _mm_storeu_pd(&zout[2*((size_t)1*OLs + k)], oa0);
        const __m128d ob0 = b0;
        _mm_storeu_pd(&zout[2*((size_t)18*OLs + k)], ob0);
        const __m128d a1 = _mm_add_pd(p1, q1);
        const __m128d b1 = _mm_sub_pd(p1, q1);
        const __m128d oa1 = a1;
        _mm_storeu_pd(&zout[2*((size_t)2*OLs + k)], oa1);
        const __m128d ob1 = b1;
        _mm_storeu_pd(&zout[2*((size_t)17*OLs + k)], ob1);
        const __m128d a2 = _mm_add_pd(p2, q2);
        const __m128d b2 = _mm_sub_pd(p2, q2);
        const __m128d oa2 = a2;
        _mm_storeu_pd(&zout[2*((size_t)3*OLs + k)], oa2);
        const __m128d ob2 = b2;
        _mm_storeu_pd(&zout[2*((size_t)16*OLs + k)], ob2);
        const __m128d a3 = _mm_add_pd(p3, q3);
        const __m128d b3 = _mm_sub_pd(p3, q3);
        const __m128d oa3 = a3;
        _mm_storeu_pd(&zout[2*((size_t)4*OLs + k)], oa3);
        const __m128d ob3 = b3;
        _mm_storeu_pd(&zout[2*((size_t)15*OLs + k)], ob3);
        const __m128d a4 = _mm_add_pd(p4, q4);
        const __m128d b4 = _mm_sub_pd(p4, q4);
        const __m128d oa4 = a4;
        _mm_storeu_pd(&zout[2*((size_t)5*OLs + k)], oa4);
        const __m128d ob4 = b4;
        _mm_storeu_pd(&zout[2*((size_t)14*OLs + k)], ob4);
        }
        { /* ODD PASS 2: output pairs m = 6..9, term loop over S[] */
        const __m128d x0 = _mm_loadu_pd(&S[0]);
        __m128d p0 = x0;
        __m128d q0 = _mm_set1_pd(0.0);
        __m128d p1 = x0;
        __m128d q1 = _mm_set1_pd(0.0);
        __m128d p2 = x0;
        __m128d q2 = _mm_set1_pd(0.0);
        __m128d p3 = x0;
        __m128d q3 = _mm_set1_pd(0.0);
        for (int i = 0; i < 9; i++) {
            const __m128d sv = _mm_loadu_pd(&S[4 * (1 + i)]);
            const __m128d rv = _mm_loadu_pd(&S[4 * (10 + i)]);
            p0 = _mm_fmadd_pd(_mm_set1_pd(_ODDC_19[5][i]), sv, p0);
            q0 = _mm_fmadd_pd(_mm_set1_pd(_ODDS_19[5][i]), rv, q0);
            p1 = _mm_fmadd_pd(_mm_set1_pd(_ODDC_19[6][i]), sv, p1);
            q1 = _mm_fmadd_pd(_mm_set1_pd(_ODDS_19[6][i]), rv, q1);
            p2 = _mm_fmadd_pd(_mm_set1_pd(_ODDC_19[7][i]), sv, p2);
            q2 = _mm_fmadd_pd(_mm_set1_pd(_ODDS_19[7][i]), rv, q2);
            p3 = _mm_fmadd_pd(_mm_set1_pd(_ODDC_19[8][i]), sv, p3);
            q3 = _mm_fmadd_pd(_mm_set1_pd(_ODDS_19[8][i]), rv, q3);
        }
        const __m128d a0 = _mm_add_pd(p0, q0);
        const __m128d b0 = _mm_sub_pd(p0, q0);
        const __m128d oa0 = a0;
        _mm_storeu_pd(&zout[2*((size_t)6*OLs + k)], oa0);
        const __m128d ob0 = b0;
        _mm_storeu_pd(&zout[2*((size_t)13*OLs + k)], ob0);
        const __m128d a1 = _mm_add_pd(p1, q1);
        const __m128d b1 = _mm_sub_pd(p1, q1);
        const __m128d oa1 = a1;
        _mm_storeu_pd(&zout[2*((size_t)7*OLs + k)], oa1);
        const __m128d ob1 = b1;
        _mm_storeu_pd(&zout[2*((size_t)12*OLs + k)], ob1);
        const __m128d a2 = _mm_add_pd(p2, q2);
        const __m128d b2 = _mm_sub_pd(p2, q2);
        const __m128d oa2 = a2;
        _mm_storeu_pd(&zout[2*((size_t)8*OLs + k)], oa2);
        const __m128d ob2 = b2;
        _mm_storeu_pd(&zout[2*((size_t)11*OLs + k)], ob2);
        const __m128d a3 = _mm_add_pd(p3, q3);
        const __m128d b3 = _mm_sub_pd(p3, q3);
        const __m128d oa3 = a3;
        _mm_storeu_pd(&zout[2*((size_t)9*OLs + k)], oa3);
        const __m128d ob3 = b3;
        _mm_storeu_pd(&zout[2*((size_t)10*OLs + k)], ob3);
        }
    }
    twp += 36;
    zin += 2 * Gs;
    zout += 2 * Gs;
    }
}
