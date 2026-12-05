/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix11_z_t2csgh_fwd_avx512 - an 11-point forward DFT with twiddles that the kernel generates,
 * on columns that stand a stride apart, for all the groups of a stage in one call, at the edge of
 * a half spectrum.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns k: leg l, for l = 1..10, is multiplied by its twiddle, and then
 *   the forward DFT of the 11 legs zin[2*(l*Ls + k*Gs)] is taken. Output p of column k goes to
 *   zout[2*(p*OLs + k*OGs)]. A column is one block of a stage of the flat chain: the columns
 *   stand Gs apart in the input and OGs apart in the output. zout may be zin: an iteration loads
 *   all its inputs before it stores.
 *   The twiddles are generated from two tables. tw_re, for the stage: for each group of 4
 *   columns, one record for each base twiddle of the radix (3 of them), with the step of the
 *   twiddle from column to column raised to the base. tw_im, for the call: the twiddle of the
 *   first column raised to each base. The kernel forms a base twiddle as the product of the two,
 *   and the twiddles of the other legs from the bases. A record is 16 values: the cosines of the
 *   columns, each twice, then their sines with alternating sign.
 *   The exported function runs a whole stage in one call: Gs groups of `count` columns. Group g
 *   reads its columns from zin + 2*g*count*11*Ls and writes them at zout + 2*obase[g*count],
 *   where obase is a table of positions that is passed as the second argument; its part of tw_im
 *   starts 48*g values in. All this is repeated for the Ls positions inside a block. This is the
 *   last stage of a real transform: the stores write the half spectrum, and an output of the
 *   other half is stored as its conjugate at the mirror position, which the fourth argument
 *   locates.
 *   Any count of at least 1. The main loop takes 4 columns for each iteration; what it leaves:
 *   two columns in one 256-bit pass, and then one in a 128-bit pass.
 *   The odd transform is taken in passes. Pass 1 forms the sums and the differences of the pairs
 *   of legs l and 11 - l, stores output 0, and parks the pairs in the array S[] on the stack. The
 *   later passes each take a block of 6 pairs of outputs p and 11 - p and read the parked values
 *   back. So the kernel holds about 12 values at once, where a body of one pass opens the sums of
 *   all 11 outputs together.
 *
 * Figures, one iteration of the main loop: 4 columns
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             109: 25 add/sub, 30 mul, 40 fused multiply-add, 14 sign flips
 *   shuffles               42
 *   loads / stores         31 / 39, and 10 broadcasts of a scalar
 *   values alive at once   31 at most, in the order written
 *   stack, GCC 16.2 -O3    14 stores, 11 reads (whole function, widest registers, S[] included)
 *
 * Made by
 *   gen_radix.exe 11 --cil-t2csgh --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m512d _M_IM = { 0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0 };  /* negate im lanes: x*(-i) */
static const __m128d _M_IM_n = { 0.0, -0.0 };  /* tail twin */
static const __m256d _M_IM_y = { 0.0, -0.0, 0.0, -0.0 };  /* ymm tail twin */
static const __m256d _ZW0_c = { 0.54064081745559756, 0.54064081745559756, 0.54064081745559756, 0.54064081745559756 };
static const __m256d _ZW0_s = { -0, 0, -0, 0 };
static const __m256d _ZW1_c = { 0.90963199535451833, 0.90963199535451833, 0.90963199535451833, 0.90963199535451833 };
static const __m256d _ZW1_s = { -0, 0, -0, 0 };
static const __m256d _ZW10_c = { 1, 1, 1, 1 };
static const __m256d _ZW10_s = { -0.9898214418809328, 0.9898214418809328, -0.9898214418809328, 0.9898214418809328 };
static const __m256d _ZW11_c = { 1, 1, 1, 1 };
static const __m256d _ZW11_s = { -0.90963199535451855, 0.90963199535451855, -0.90963199535451855, 0.90963199535451855 };
static const __m256d _ZW12_c = { 1, 1, 1, 1 };
static const __m256d _ZW12_s = { -0.54064081745559756, 0.54064081745559756, -0.54064081745559756, 0.54064081745559756 };
static const __m256d _ZW13_c = { 1, 1, 1, 1 };
static const __m256d _ZW13_s = { -0.28173255684142967, 0.28173255684142967, -0.28173255684142967, 0.28173255684142967 };
static const __m128d _ZW14_c = { 0.54064081745559756, 0.54064081745559756 };
static const __m128d _ZW14_s = { -0, 0 };
static const __m128d _ZW15_c = { 0.90963199535451833, 0.90963199535451833 };
static const __m128d _ZW15_s = { -0, 0 };
static const __m128d _ZW16_c = { 0.9898214418809328, 0.9898214418809328 };
static const __m128d _ZW16_s = { -0, 0 };
static const __m128d _ZW17_c = { 0.75574957435425827, 0.75574957435425827 };
static const __m128d _ZW17_s = { -0, 0 };
static const __m128d _ZW18_c = { 0.28173255684142967, 0.28173255684142967 };
static const __m128d _ZW18_s = { -0, 0 };
static const __m128d _ZW19_c = { 1, 1 };
static const __m128d _ZW19_s = { -0.90963199535451833, 0.90963199535451833 };
static const __m256d _ZW2_c = { 0.9898214418809328, 0.9898214418809328, 0.9898214418809328, 0.9898214418809328 };
static const __m256d _ZW2_s = { -0, 0, -0, 0 };
static const __m128d _ZW20_c = { 1, 1 };
static const __m128d _ZW20_s = { -0.75574957435425827, 0.75574957435425827 };
static const __m128d _ZW21_c = { 1, 1 };
static const __m128d _ZW21_s = { -0.28173255684142939, 0.28173255684142939 };
static const __m128d _ZW22_c = { 1, 1 };
static const __m128d _ZW22_s = { -0.98982144188093268, 0.98982144188093268 };
static const __m128d _ZW23_c = { 1, 1 };
static const __m128d _ZW23_s = { -0.54064081745559744, 0.54064081745559744 };
static const __m128d _ZW24_c = { 1, 1 };
static const __m128d _ZW24_s = { -0.9898214418809328, 0.9898214418809328 };
static const __m128d _ZW25_c = { 1, 1 };
static const __m128d _ZW25_s = { -0.90963199535451855, 0.90963199535451855 };
static const __m128d _ZW26_c = { 1, 1 };
static const __m128d _ZW26_s = { -0.54064081745559756, 0.54064081745559756 };
static const __m128d _ZW27_c = { 1, 1 };
static const __m128d _ZW27_s = { -0.28173255684142967, 0.28173255684142967 };
static const __m256d _ZW3_c = { 0.75574957435425827, 0.75574957435425827, 0.75574957435425827, 0.75574957435425827 };
static const __m256d _ZW3_s = { -0, 0, -0, 0 };
static const __m256d _ZW4_c = { 0.28173255684142967, 0.28173255684142967, 0.28173255684142967, 0.28173255684142967 };
static const __m256d _ZW4_s = { -0, 0, -0, 0 };
static const __m256d _ZW5_c = { 1, 1, 1, 1 };
static const __m256d _ZW5_s = { -0.90963199535451833, 0.90963199535451833, -0.90963199535451833, 0.90963199535451833 };
static const __m256d _ZW6_c = { 1, 1, 1, 1 };
static const __m256d _ZW6_s = { -0.75574957435425827, 0.75574957435425827, -0.75574957435425827, 0.75574957435425827 };
static const __m256d _ZW7_c = { 1, 1, 1, 1 };
static const __m256d _ZW7_s = { -0.28173255684142939, 0.28173255684142939, -0.28173255684142939, 0.28173255684142939 };
static const __m256d _ZW8_c = { 1, 1, 1, 1 };
static const __m256d _ZW8_s = { -0.98982144188093268, 0.98982144188093268, -0.98982144188093268, 0.98982144188093268 };
static const __m256d _ZW9_c = { 1, 1, 1, 1 };
static const __m256d _ZW9_s = { -0.54064081745559744, 0.54064081745559744, -0.54064081745559744, 0.54064081745559744 };
/* odd blocked: the weights of output m (row m-1) at term i (column i), cos / sin of 2*pi*((i+1)*m mod 11)/11 */
static const double _ODDC_11[5][5] = {
  { 0.84125353283118121, 0.41541501300188644, -0.142314838273285, -0.65486073394528499, -0.95949297361449737 },
  { 0.41541501300188644, -0.65486073394528499, -0.95949297361449748, -0.14231483827328523, 0.84125353283118121 },
  { -0.142314838273285, -0.95949297361449748, 0.41541501300188605, 0.84125353283118121, -0.65486073394528499 },
  { -0.65486073394528499, -0.14231483827328523, 0.84125353283118121, -0.95949297361449737, 0.41541501300188605 },
  { -0.95949297361449737, 0.84125353283118121, -0.65486073394528499, 0.41541501300188605, -0.142314838273285 }
};
static const double _ODDS_11[5][5] = {
  { 0.54064081745559756, 0.90963199535451833, 0.9898214418809328, 0.75574957435425827, 0.28173255684142967 },
  { 0.90963199535451833, 0.75574957435425827, -0.28173255684142939, -0.98982144188093268, -0.54064081745559744 },
  { 0.9898214418809328, -0.28173255684142939, -0.90963199535451855, 0.54064081745559756, 0.75574957435425827 },
  { 0.75574957435425827, -0.98982144188093268, 0.54064081745559756, 0.28173255684142967, -0.90963199535451855 },
  { 0.28173255684142967, -0.54064081745559744, 0.75574957435425827, -0.90963199535451855, 0.9898214418809328 }
};

static __attribute__((always_inline)) inline void _t2csgh11_body(
    const double *            zin,
    const double *            zin_unused,
    double       *            zout,
    double       *            zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im; (void)Gs; (void)OGs;
    const size_t _d0 = (size_t)(zout - zin_unused) / 2;   /* this column's place in the half spectrum */
    double S[88];  /* half-DFT spill: function-scope, L1-hot across iterations */
    const __m512d _wgc0 = _mm512_loadu_pd(&tw_im[0]);
    const __m512d _wgs0 = _mm512_loadu_pd(&tw_im[8]);
    const __m512d _wgc1 = _mm512_loadu_pd(&tw_im[16]);
    const __m512d _wgs1 = _mm512_loadu_pd(&tw_im[24]);
    const __m512d _wgc2 = _mm512_loadu_pd(&tw_im[32]);
    const __m512d _wgs2 = _mm512_loadu_pd(&tw_im[40]);
    size_t k = 0;
    for (; k + 4 <= count; k += 4) {
        const double *twp = tw_re + (k / 4) * (size_t)48;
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
        /* gen2/log3: 3 bases = T1[pair] x T2, 7 legs derived */
        { /* ODD PASS 1: legs -> X[0], pairs -> S[0..10] */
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
        const __m512d z11 = _mm512_fmadd_pd(_wc1, z1, _mm512_mul_pd(_ws1, _mm512_permute_pd(z1, 0x55)));
        const __m512d z12 = _mm512_fmadd_pd(_wc2, z2, _mm512_mul_pd(_ws2, _mm512_permute_pd(z2, 0x55)));
        const __m512d z13 = _mm512_fmadd_pd(_wc3, z3, _mm512_mul_pd(_ws3, _mm512_permute_pd(z3, 0x55)));
        const __m512d z14 = _mm512_fmadd_pd(_wc4, z4, _mm512_mul_pd(_ws4, _mm512_permute_pd(z4, 0x55)));
        const __m512d z15 = _mm512_fmadd_pd(_wc5, z5, _mm512_mul_pd(_ws5, _mm512_permute_pd(z5, 0x55)));
        const __m512d z16 = _mm512_fmadd_pd(_wc6, z6, _mm512_mul_pd(_ws6, _mm512_permute_pd(z6, 0x55)));
        const __m512d z34 = _mm512_sub_pd(z15, z16);
        const __m512d z35 = _mm512_xor_pd(_mm512_permute_pd(z34, 0x55), _M_IM);
        const __m512d z25 = _mm512_add_pd(z15, z16);
        const __m512d z17 = _mm512_fmadd_pd(_wc7, z7, _mm512_mul_pd(_ws7, _mm512_permute_pd(z7, 0x55)));
        const __m512d z32 = _mm512_sub_pd(z14, z17);
        const __m512d z33 = _mm512_xor_pd(_mm512_permute_pd(z32, 0x55), _M_IM);
        const __m512d z24 = _mm512_add_pd(z14, z17);
        const __m512d z18 = _mm512_fmadd_pd(_wc8, z8, _mm512_mul_pd(_ws8, _mm512_permute_pd(z8, 0x55)));
        const __m512d z30 = _mm512_sub_pd(z13, z18);
        const __m512d z31 = _mm512_xor_pd(_mm512_permute_pd(z30, 0x55), _M_IM);
        const __m512d z23 = _mm512_add_pd(z13, z18);
        const __m512d z19 = _mm512_fmadd_pd(_wc9, z9, _mm512_mul_pd(_ws9, _mm512_permute_pd(z9, 0x55)));
        const __m512d z28 = _mm512_sub_pd(z12, z19);
        const __m512d z29 = _mm512_xor_pd(_mm512_permute_pd(z28, 0x55), _M_IM);
        const __m512d z22 = _mm512_add_pd(z12, z19);
        const __m512d z20 = _mm512_fmadd_pd(_wc10, z10, _mm512_mul_pd(_ws10, _mm512_permute_pd(z10, 0x55)));
        const __m512d z26 = _mm512_sub_pd(z11, z20);
        const __m512d z27 = _mm512_xor_pd(_mm512_permute_pd(z26, 0x55), _M_IM);
        const __m512d z21 = _mm512_add_pd(z11, z20);
        const __m512d z36 = _mm512_add_pd(z0, z21);
        const __m512d z37 = _mm512_add_pd(z36, z22);
        const __m512d z38 = _mm512_add_pd(z37, z23);
        const __m512d z39 = _mm512_add_pd(z38, z24);
        const __m512d z40 = _mm512_add_pd(z39, z25);
        { const __m512d _cv = z40; _mm256_storeu2_m128d(&zout[2*((size_t)0*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)0*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)0*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)0*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        _mm512_storeu_pd(&S[0], z0);
        _mm512_storeu_pd(&S[8], z21);
        _mm512_storeu_pd(&S[16], z22);
        _mm512_storeu_pd(&S[24], z23);
        _mm512_storeu_pd(&S[32], z24);
        _mm512_storeu_pd(&S[40], z25);
        _mm512_storeu_pd(&S[48], z27);
        _mm512_storeu_pd(&S[56], z29);
        _mm512_storeu_pd(&S[64], z31);
        _mm512_storeu_pd(&S[72], z33);
        _mm512_storeu_pd(&S[80], z35);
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
        for (int i = 0; i < 5; i++) {
            const __m512d sv = _mm512_loadu_pd(&S[8 * (1 + i)]);
            const __m512d rv = _mm512_loadu_pd(&S[8 * (6 + i)]);
            p0 = _mm512_fmadd_pd(_mm512_set1_pd(_ODDC_11[0][i]), sv, p0);
            q0 = _mm512_fmadd_pd(_mm512_set1_pd(_ODDS_11[0][i]), rv, q0);
            p1 = _mm512_fmadd_pd(_mm512_set1_pd(_ODDC_11[1][i]), sv, p1);
            q1 = _mm512_fmadd_pd(_mm512_set1_pd(_ODDS_11[1][i]), rv, q1);
            p2 = _mm512_fmadd_pd(_mm512_set1_pd(_ODDC_11[2][i]), sv, p2);
            q2 = _mm512_fmadd_pd(_mm512_set1_pd(_ODDS_11[2][i]), rv, q2);
            p3 = _mm512_fmadd_pd(_mm512_set1_pd(_ODDC_11[3][i]), sv, p3);
            q3 = _mm512_fmadd_pd(_mm512_set1_pd(_ODDS_11[3][i]), rv, q3);
            p4 = _mm512_fmadd_pd(_mm512_set1_pd(_ODDC_11[4][i]), sv, p4);
            q4 = _mm512_fmadd_pd(_mm512_set1_pd(_ODDS_11[4][i]), rv, q4);
        }
        const __m512d a0 = _mm512_add_pd(p0, q0);
        const __m512d b0 = _mm512_sub_pd(p0, q0);
        const __m512d oa0 = a0;
        { const __m512d _cv = oa0; _mm256_storeu2_m128d(&zout[2*((size_t)1*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)1*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)1*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)1*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        const __m512d ob0 = b0;
        { const __m512d _hv = _mm512_xor_pd(ob0, _M_IM); _mm256_storeu2_m128d(zout_unused - 2*(_d0 + ((size_t)k + 1)*OGs + (size_t)10*OLs), zout_unused - 2*(_d0 + ((size_t)k + 0)*OGs + (size_t)10*OLs), _mm512_castpd512_pd256(_hv)); _mm256_storeu2_m128d(zout_unused - 2*(_d0 + ((size_t)k + 3)*OGs + (size_t)10*OLs), zout_unused - 2*(_d0 + ((size_t)k + 2)*OGs + (size_t)10*OLs), _mm512_extractf64x4_pd(_hv, 1)); };
        const __m512d a1 = _mm512_add_pd(p1, q1);
        const __m512d b1 = _mm512_sub_pd(p1, q1);
        const __m512d oa1 = a1;
        { const __m512d _cv = oa1; _mm256_storeu2_m128d(&zout[2*((size_t)2*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)2*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)2*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)2*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        const __m512d ob1 = b1;
        { const __m512d _hv = _mm512_xor_pd(ob1, _M_IM); _mm256_storeu2_m128d(zout_unused - 2*(_d0 + ((size_t)k + 1)*OGs + (size_t)9*OLs), zout_unused - 2*(_d0 + ((size_t)k + 0)*OGs + (size_t)9*OLs), _mm512_castpd512_pd256(_hv)); _mm256_storeu2_m128d(zout_unused - 2*(_d0 + ((size_t)k + 3)*OGs + (size_t)9*OLs), zout_unused - 2*(_d0 + ((size_t)k + 2)*OGs + (size_t)9*OLs), _mm512_extractf64x4_pd(_hv, 1)); };
        const __m512d a2 = _mm512_add_pd(p2, q2);
        const __m512d b2 = _mm512_sub_pd(p2, q2);
        const __m512d oa2 = a2;
        { const __m512d _cv = oa2; _mm256_storeu2_m128d(&zout[2*((size_t)3*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)3*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)3*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)3*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        const __m512d ob2 = b2;
        { const __m512d _hv = _mm512_xor_pd(ob2, _M_IM); _mm256_storeu2_m128d(zout_unused - 2*(_d0 + ((size_t)k + 1)*OGs + (size_t)8*OLs), zout_unused - 2*(_d0 + ((size_t)k + 0)*OGs + (size_t)8*OLs), _mm512_castpd512_pd256(_hv)); _mm256_storeu2_m128d(zout_unused - 2*(_d0 + ((size_t)k + 3)*OGs + (size_t)8*OLs), zout_unused - 2*(_d0 + ((size_t)k + 2)*OGs + (size_t)8*OLs), _mm512_extractf64x4_pd(_hv, 1)); };
        const __m512d a3 = _mm512_add_pd(p3, q3);
        const __m512d b3 = _mm512_sub_pd(p3, q3);
        const __m512d oa3 = a3;
        { const __m512d _cv = oa3; _mm256_storeu2_m128d(&zout[2*((size_t)4*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)4*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)4*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)4*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        const __m512d ob3 = b3;
        { const __m512d _hv = _mm512_xor_pd(ob3, _M_IM); _mm256_storeu2_m128d(zout_unused - 2*(_d0 + ((size_t)k + 1)*OGs + (size_t)7*OLs), zout_unused - 2*(_d0 + ((size_t)k + 0)*OGs + (size_t)7*OLs), _mm512_castpd512_pd256(_hv)); _mm256_storeu2_m128d(zout_unused - 2*(_d0 + ((size_t)k + 3)*OGs + (size_t)7*OLs), zout_unused - 2*(_d0 + ((size_t)k + 2)*OGs + (size_t)7*OLs), _mm512_extractf64x4_pd(_hv, 1)); };
        const __m512d a4 = _mm512_add_pd(p4, q4);
        const __m512d b4 = _mm512_sub_pd(p4, q4);
        const __m512d oa4 = a4;
        { const __m512d _hv = oa4; { const size_t _dk0 = _d0 + ((size_t)k + 0)*OGs; if (2*_dk0 < OLs) _mm_storeu_pd(&zout[2*((size_t)5*OLs + ((size_t)k + 0)*OGs)], _mm512_castpd512_pd128(_hv)); else _mm_storeu_pd(zout_unused - 2*(_dk0 + (size_t)5*OLs), _mm_xor_pd(_mm512_castpd512_pd128(_hv), _M_IM_n)); } { const size_t _dk1 = _d0 + ((size_t)k + 1)*OGs; if (2*_dk1 < OLs) _mm_storeu_pd(&zout[2*((size_t)5*OLs + ((size_t)k + 1)*OGs)], _mm512_extractf64x2_pd(_hv, 1)); else _mm_storeu_pd(zout_unused - 2*(_dk1 + (size_t)5*OLs), _mm_xor_pd(_mm512_extractf64x2_pd(_hv, 1), _M_IM_n)); } { const size_t _dk2 = _d0 + ((size_t)k + 2)*OGs; if (2*_dk2 < OLs) _mm_storeu_pd(&zout[2*((size_t)5*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x2_pd(_hv, 2)); else _mm_storeu_pd(zout_unused - 2*(_dk2 + (size_t)5*OLs), _mm_xor_pd(_mm512_extractf64x2_pd(_hv, 2), _M_IM_n)); } { const size_t _dk3 = _d0 + ((size_t)k + 3)*OGs; if (2*_dk3 < OLs) _mm_storeu_pd(&zout[2*((size_t)5*OLs + ((size_t)k + 3)*OGs)], _mm512_extractf64x2_pd(_hv, 3)); else _mm_storeu_pd(zout_unused - 2*(_dk3 + (size_t)5*OLs), _mm_xor_pd(_mm512_extractf64x2_pd(_hv, 3), _M_IM_n)); } };
        const __m512d ob4 = b4;
        { const __m512d _hv = _mm512_xor_pd(ob4, _M_IM); _mm256_storeu2_m128d(zout_unused - 2*(_d0 + ((size_t)k + 1)*OGs + (size_t)6*OLs), zout_unused - 2*(_d0 + ((size_t)k + 0)*OGs + (size_t)6*OLs), _mm512_castpd512_pd256(_hv)); _mm256_storeu2_m128d(zout_unused - 2*(_d0 + ((size_t)k + 3)*OGs + (size_t)6*OLs), zout_unused - 2*(_d0 + ((size_t)k + 2)*OGs + (size_t)6*OLs), _mm512_extractf64x4_pd(_hv, 1)); };
        }
    }
    const __m256d _wgc0_y = _mm256_loadu_pd(&tw_im[0]);
    const __m256d _wgs0_y = _mm256_loadu_pd(&tw_im[8]);
    const __m256d _wgc1_y = _mm256_loadu_pd(&tw_im[16]);
    const __m256d _wgs1_y = _mm256_loadu_pd(&tw_im[24]);
    const __m256d _wgc2_y = _mm256_loadu_pd(&tw_im[32]);
    const __m256d _wgs2_y = _mm256_loadu_pd(&tw_im[40]);
    const __m128d _wgc0_n = _mm_loadu_pd(&tw_im[0]);
    const __m128d _wgs0_n = _mm_loadu_pd(&tw_im[8]);
    const __m128d _wgc1_n = _mm_loadu_pd(&tw_im[16]);
    const __m128d _wgs1_n = _mm_loadu_pd(&tw_im[24]);
    const __m128d _wgc2_n = _mm_loadu_pd(&tw_im[32]);
    const __m128d _wgs2_n = _mm_loadu_pd(&tw_im[40]);
    if (k + 2 <= count) {  /* ladder: ymm pass, 2 complex */
        const double *twp = tw_re + (k / 4) * (size_t)48 + 2 * (k % 4);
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
        /* gen2/log3: 3 bases = T1[pair] x T2, 7 legs derived */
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
        const __m256d z2 = _mm256_fmadd_pd(_wc1_y, z1, _mm256_mul_pd(_ws1_y, _mm256_permute_pd(z1, 0x5)));
        const __m256d z4 = _mm256_fmadd_pd(_wc2_y, z3, _mm256_mul_pd(_ws2_y, _mm256_permute_pd(z3, 0x5)));
        const __m256d z6 = _mm256_fmadd_pd(_wc3_y, z5, _mm256_mul_pd(_ws3_y, _mm256_permute_pd(z5, 0x5)));
        const __m256d z8 = _mm256_fmadd_pd(_wc4_y, z7, _mm256_mul_pd(_ws4_y, _mm256_permute_pd(z7, 0x5)));
        const __m256d z10 = _mm256_fmadd_pd(_wc5_y, z9, _mm256_mul_pd(_ws5_y, _mm256_permute_pd(z9, 0x5)));
        const __m256d z12 = _mm256_fmadd_pd(_wc6_y, z11, _mm256_mul_pd(_ws6_y, _mm256_permute_pd(z11, 0x5)));
        const __m256d z34 = _mm256_sub_pd(z10, z12);
        const __m256d z25 = _mm256_add_pd(z10, z12);
        const __m256d z14 = _mm256_fmadd_pd(_wc7_y, z13, _mm256_mul_pd(_ws7_y, _mm256_permute_pd(z13, 0x5)));
        const __m256d z32 = _mm256_sub_pd(z8, z14);
        const __m256d z24 = _mm256_add_pd(z8, z14);
        const __m256d z16 = _mm256_fmadd_pd(_wc8_y, z15, _mm256_mul_pd(_ws8_y, _mm256_permute_pd(z15, 0x5)));
        const __m256d z30 = _mm256_sub_pd(z6, z16);
        const __m256d z23 = _mm256_add_pd(z6, z16);
        const __m256d z18 = _mm256_fmadd_pd(_wc9_y, z17, _mm256_mul_pd(_ws9_y, _mm256_permute_pd(z17, 0x5)));
        const __m256d z28 = _mm256_sub_pd(z4, z18);
        const __m256d z22 = _mm256_add_pd(z4, z18);
        const __m256d z20 = _mm256_fmadd_pd(_wc10_y, z19, _mm256_mul_pd(_ws10_y, _mm256_permute_pd(z19, 0x5)));
        const __m256d z26 = _mm256_sub_pd(z2, z20);
        const __m256d z21 = _mm256_add_pd(z2, z20);
        const __m256d z27 = _mm256_xor_pd(_mm256_permute_pd(z26, 0x5), _M_IM_y);
        const __m256d z41 = _mm256_fmadd_pd(_mm256_set1_pd(0.84125353283118121), z21, z0);
        const __m256d z42 = _mm256_mul_pd(_ZW0_c, z27);
        const __m256d z53 = _mm256_fmadd_pd(_mm256_set1_pd(0.41541501300188644), z21, z0);
        const __m256d z54 = _mm256_mul_pd(_ZW1_c, z27);
        const __m256d z65 = _mm256_fnmadd_pd(_mm256_set1_pd(0.142314838273285), z21, z0);
        const __m256d z66 = _mm256_mul_pd(_ZW2_c, z27);
        const __m256d z77 = _mm256_fnmadd_pd(_mm256_set1_pd(0.65486073394528499), z21, z0);
        const __m256d z78 = _mm256_mul_pd(_ZW3_c, z27);
        const __m256d z89 = _mm256_fnmadd_pd(_mm256_set1_pd(0.95949297361449737), z21, z0);
        const __m256d z90 = _mm256_mul_pd(_ZW4_c, z27);
        const __m256d z36 = _mm256_add_pd(z0, z21);
        const __m256d z43 = _mm256_fmadd_pd(_mm256_set1_pd(0.41541501300188644), z22, z41);
        const __m256d z44 = _mm256_fnmadd_pd(_ZW5_s, _mm256_permute_pd(z28, 0x5), z42);
        const __m256d z55 = _mm256_fnmadd_pd(_mm256_set1_pd(0.65486073394528499), z22, z53);
        const __m256d z56 = _mm256_fnmadd_pd(_ZW6_s, _mm256_permute_pd(z28, 0x5), z54);
        const __m256d z67 = _mm256_fnmadd_pd(_mm256_set1_pd(0.95949297361449748), z22, z65);
        const __m256d z68 = _mm256_fmadd_pd(_ZW7_s, _mm256_permute_pd(z28, 0x5), z66);
        const __m256d z79 = _mm256_fnmadd_pd(_mm256_set1_pd(0.14231483827328523), z22, z77);
        const __m256d z80 = _mm256_fmadd_pd(_ZW8_s, _mm256_permute_pd(z28, 0x5), z78);
        const __m256d z91 = _mm256_fmadd_pd(_mm256_set1_pd(0.84125353283118121), z22, z89);
        const __m256d z92 = _mm256_fmadd_pd(_ZW9_s, _mm256_permute_pd(z28, 0x5), z90);
        const __m256d z37 = _mm256_add_pd(z36, z22);
        const __m256d z45 = _mm256_fnmadd_pd(_mm256_set1_pd(0.142314838273285), z23, z43);
        const __m256d z46 = _mm256_fnmadd_pd(_ZW10_s, _mm256_permute_pd(z30, 0x5), z44);
        const __m256d z57 = _mm256_fnmadd_pd(_mm256_set1_pd(0.95949297361449748), z23, z55);
        const __m256d z58 = _mm256_fmadd_pd(_ZW7_s, _mm256_permute_pd(z30, 0x5), z56);
        const __m256d z69 = _mm256_fmadd_pd(_mm256_set1_pd(0.41541501300188605), z23, z67);
        const __m256d z70 = _mm256_fmadd_pd(_ZW11_s, _mm256_permute_pd(z30, 0x5), z68);
        const __m256d z81 = _mm256_fmadd_pd(_mm256_set1_pd(0.84125353283118121), z23, z79);
        const __m256d z82 = _mm256_fnmadd_pd(_ZW12_s, _mm256_permute_pd(z30, 0x5), z80);
        const __m256d z93 = _mm256_fnmadd_pd(_mm256_set1_pd(0.65486073394528499), z23, z91);
        const __m256d z94 = _mm256_fnmadd_pd(_ZW6_s, _mm256_permute_pd(z30, 0x5), z92);
        const __m256d z38 = _mm256_add_pd(z37, z23);
        const __m256d z47 = _mm256_fnmadd_pd(_mm256_set1_pd(0.65486073394528499), z24, z45);
        const __m256d z48 = _mm256_fnmadd_pd(_ZW6_s, _mm256_permute_pd(z32, 0x5), z46);
        const __m256d z59 = _mm256_fnmadd_pd(_mm256_set1_pd(0.14231483827328523), z24, z57);
        const __m256d z60 = _mm256_fmadd_pd(_ZW8_s, _mm256_permute_pd(z32, 0x5), z58);
        const __m256d z71 = _mm256_fmadd_pd(_mm256_set1_pd(0.84125353283118121), z24, z69);
        const __m256d z72 = _mm256_fnmadd_pd(_ZW12_s, _mm256_permute_pd(z32, 0x5), z70);
        const __m256d z83 = _mm256_fnmadd_pd(_mm256_set1_pd(0.95949297361449737), z24, z81);
        const __m256d z84 = _mm256_fnmadd_pd(_ZW13_s, _mm256_permute_pd(z32, 0x5), z82);
        const __m256d z95 = _mm256_fmadd_pd(_mm256_set1_pd(0.41541501300188605), z24, z93);
        const __m256d z96 = _mm256_fmadd_pd(_ZW11_s, _mm256_permute_pd(z32, 0x5), z94);
        const __m256d z39 = _mm256_add_pd(z38, z24);
        const __m256d z40 = _mm256_add_pd(z39, z25);
        const __m256d z49 = _mm256_fnmadd_pd(_mm256_set1_pd(0.95949297361449737), z25, z47);
        const __m256d z50 = _mm256_fnmadd_pd(_ZW13_s, _mm256_permute_pd(z34, 0x5), z48);
        const __m256d z51 = _mm256_sub_pd(z49, z50);
        const __m256d z52 = _mm256_add_pd(z49, z50);
        const __m256d z61 = _mm256_fmadd_pd(_mm256_set1_pd(0.84125353283118121), z25, z59);
        const __m256d z62 = _mm256_fmadd_pd(_ZW9_s, _mm256_permute_pd(z34, 0x5), z60);
        const __m256d z63 = _mm256_sub_pd(z61, z62);
        const __m256d z64 = _mm256_add_pd(z61, z62);
        const __m256d z73 = _mm256_fnmadd_pd(_mm256_set1_pd(0.65486073394528499), z25, z71);
        const __m256d z74 = _mm256_fnmadd_pd(_ZW6_s, _mm256_permute_pd(z34, 0x5), z72);
        const __m256d z75 = _mm256_sub_pd(z73, z74);
        const __m256d z76 = _mm256_add_pd(z73, z74);
        const __m256d z85 = _mm256_fmadd_pd(_mm256_set1_pd(0.41541501300188605), z25, z83);
        const __m256d z86 = _mm256_fmadd_pd(_ZW11_s, _mm256_permute_pd(z34, 0x5), z84);
        const __m256d z87 = _mm256_sub_pd(z85, z86);
        const __m256d z88 = _mm256_add_pd(z85, z86);
        const __m256d z97 = _mm256_fnmadd_pd(_mm256_set1_pd(0.142314838273285), z25, z95);
        const __m256d z98 = _mm256_fnmadd_pd(_ZW10_s, _mm256_permute_pd(z34, 0x5), z96);
        const __m256d z99 = _mm256_sub_pd(z97, z98);
        const __m256d z100 = _mm256_add_pd(z97, z98);
        _mm256_storeu2_m128d(&zout[2*((size_t)0*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)0*OLs + (size_t)k*OGs)], z40);
        _mm256_storeu2_m128d(&zout[2*((size_t)1*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)1*OLs + (size_t)k*OGs)], z52);
        _mm256_storeu2_m128d(&zout[2*((size_t)2*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)2*OLs + (size_t)k*OGs)], z64);
        _mm256_storeu2_m128d(&zout[2*((size_t)3*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)3*OLs + (size_t)k*OGs)], z76);
        _mm256_storeu2_m128d(&zout[2*((size_t)4*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)4*OLs + (size_t)k*OGs)], z88);
        { const __m256d _hv = z100; const size_t _dk = _d0 + (size_t)k*OGs, _dk1 = _d0 + ((size_t)k + 1)*OGs; if (2*_dk < OLs) _mm_storeu_pd(&zout[2*((size_t)5*OLs + (size_t)k*OGs)], _mm256_castpd256_pd128(_hv)); else _mm_storeu_pd(zout_unused - 2*(_dk + (size_t)5*OLs), _mm_xor_pd(_mm256_castpd256_pd128(_hv), _M_IM_n)); if (2*_dk1 < OLs) _mm_storeu_pd(&zout[2*((size_t)5*OLs + ((size_t)k + 1)*OGs)], _mm256_extractf128_pd(_hv, 1)); else _mm_storeu_pd(zout_unused - 2*(_dk1 + (size_t)5*OLs), _mm_xor_pd(_mm256_extractf128_pd(_hv, 1), _M_IM_n)); };
        _mm256_storeu2_m128d(zout_unused - 2*(_d0 + ((size_t)k + 1)*OGs + (size_t)6*OLs), zout_unused - 2*(_d0 + (size_t)k*OGs + (size_t)6*OLs), _mm256_xor_pd(z99, _M_IM_y));
        _mm256_storeu2_m128d(zout_unused - 2*(_d0 + ((size_t)k + 1)*OGs + (size_t)7*OLs), zout_unused - 2*(_d0 + (size_t)k*OGs + (size_t)7*OLs), _mm256_xor_pd(z87, _M_IM_y));
        _mm256_storeu2_m128d(zout_unused - 2*(_d0 + ((size_t)k + 1)*OGs + (size_t)8*OLs), zout_unused - 2*(_d0 + (size_t)k*OGs + (size_t)8*OLs), _mm256_xor_pd(z75, _M_IM_y));
        _mm256_storeu2_m128d(zout_unused - 2*(_d0 + ((size_t)k + 1)*OGs + (size_t)9*OLs), zout_unused - 2*(_d0 + (size_t)k*OGs + (size_t)9*OLs), _mm256_xor_pd(z63, _M_IM_y));
        _mm256_storeu2_m128d(zout_unused - 2*(_d0 + ((size_t)k + 1)*OGs + (size_t)10*OLs), zout_unused - 2*(_d0 + (size_t)k*OGs + (size_t)10*OLs), _mm256_xor_pd(z51, _M_IM_y));
        k += 2;
    }
    if (k < count) {  /* ladder: xmm pass, 1 complex */
        const double *twp = tw_re + (k / 4) * (size_t)48 + 2 * (k % 4);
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
        /* gen2/log3: 3 bases = T1[pair] x T2, 7 legs derived */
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
        const __m128d z2 = _mm_fmadd_pd(_wc1_n, z1, _mm_mul_pd(_ws1_n, _mm_permute_pd(z1, 0x1)));
        const __m128d z4 = _mm_fmadd_pd(_wc2_n, z3, _mm_mul_pd(_ws2_n, _mm_permute_pd(z3, 0x1)));
        const __m128d z6 = _mm_fmadd_pd(_wc3_n, z5, _mm_mul_pd(_ws3_n, _mm_permute_pd(z5, 0x1)));
        const __m128d z8 = _mm_fmadd_pd(_wc4_n, z7, _mm_mul_pd(_ws4_n, _mm_permute_pd(z7, 0x1)));
        const __m128d z10 = _mm_fmadd_pd(_wc5_n, z9, _mm_mul_pd(_ws5_n, _mm_permute_pd(z9, 0x1)));
        const __m128d z12 = _mm_fmadd_pd(_wc6_n, z11, _mm_mul_pd(_ws6_n, _mm_permute_pd(z11, 0x1)));
        const __m128d z34 = _mm_sub_pd(z10, z12);
        const __m128d z25 = _mm_add_pd(z10, z12);
        const __m128d z14 = _mm_fmadd_pd(_wc7_n, z13, _mm_mul_pd(_ws7_n, _mm_permute_pd(z13, 0x1)));
        const __m128d z32 = _mm_sub_pd(z8, z14);
        const __m128d z24 = _mm_add_pd(z8, z14);
        const __m128d z16 = _mm_fmadd_pd(_wc8_n, z15, _mm_mul_pd(_ws8_n, _mm_permute_pd(z15, 0x1)));
        const __m128d z30 = _mm_sub_pd(z6, z16);
        const __m128d z23 = _mm_add_pd(z6, z16);
        const __m128d z18 = _mm_fmadd_pd(_wc9_n, z17, _mm_mul_pd(_ws9_n, _mm_permute_pd(z17, 0x1)));
        const __m128d z28 = _mm_sub_pd(z4, z18);
        const __m128d z22 = _mm_add_pd(z4, z18);
        const __m128d z20 = _mm_fmadd_pd(_wc10_n, z19, _mm_mul_pd(_ws10_n, _mm_permute_pd(z19, 0x1)));
        const __m128d z26 = _mm_sub_pd(z2, z20);
        const __m128d z21 = _mm_add_pd(z2, z20);
        const __m128d z27 = _mm_xor_pd(_mm_permute_pd(z26, 0x1), _M_IM_n);
        const __m128d z41 = _mm_fmadd_pd(_mm_set1_pd(0.84125353283118121), z21, z0);
        const __m128d z42 = _mm_mul_pd(_ZW14_c, z27);
        const __m128d z53 = _mm_fmadd_pd(_mm_set1_pd(0.41541501300188644), z21, z0);
        const __m128d z54 = _mm_mul_pd(_ZW15_c, z27);
        const __m128d z65 = _mm_fnmadd_pd(_mm_set1_pd(0.142314838273285), z21, z0);
        const __m128d z66 = _mm_mul_pd(_ZW16_c, z27);
        const __m128d z77 = _mm_fnmadd_pd(_mm_set1_pd(0.65486073394528499), z21, z0);
        const __m128d z78 = _mm_mul_pd(_ZW17_c, z27);
        const __m128d z89 = _mm_fnmadd_pd(_mm_set1_pd(0.95949297361449737), z21, z0);
        const __m128d z90 = _mm_mul_pd(_ZW18_c, z27);
        const __m128d z36 = _mm_add_pd(z0, z21);
        const __m128d z43 = _mm_fmadd_pd(_mm_set1_pd(0.41541501300188644), z22, z41);
        const __m128d z44 = _mm_fnmadd_pd(_ZW19_s, _mm_permute_pd(z28, 0x1), z42);
        const __m128d z55 = _mm_fnmadd_pd(_mm_set1_pd(0.65486073394528499), z22, z53);
        const __m128d z56 = _mm_fnmadd_pd(_ZW20_s, _mm_permute_pd(z28, 0x1), z54);
        const __m128d z67 = _mm_fnmadd_pd(_mm_set1_pd(0.95949297361449748), z22, z65);
        const __m128d z68 = _mm_fmadd_pd(_ZW21_s, _mm_permute_pd(z28, 0x1), z66);
        const __m128d z79 = _mm_fnmadd_pd(_mm_set1_pd(0.14231483827328523), z22, z77);
        const __m128d z80 = _mm_fmadd_pd(_ZW22_s, _mm_permute_pd(z28, 0x1), z78);
        const __m128d z91 = _mm_fmadd_pd(_mm_set1_pd(0.84125353283118121), z22, z89);
        const __m128d z92 = _mm_fmadd_pd(_ZW23_s, _mm_permute_pd(z28, 0x1), z90);
        const __m128d z37 = _mm_add_pd(z36, z22);
        const __m128d z45 = _mm_fnmadd_pd(_mm_set1_pd(0.142314838273285), z23, z43);
        const __m128d z46 = _mm_fnmadd_pd(_ZW24_s, _mm_permute_pd(z30, 0x1), z44);
        const __m128d z57 = _mm_fnmadd_pd(_mm_set1_pd(0.95949297361449748), z23, z55);
        const __m128d z58 = _mm_fmadd_pd(_ZW21_s, _mm_permute_pd(z30, 0x1), z56);
        const __m128d z69 = _mm_fmadd_pd(_mm_set1_pd(0.41541501300188605), z23, z67);
        const __m128d z70 = _mm_fmadd_pd(_ZW25_s, _mm_permute_pd(z30, 0x1), z68);
        const __m128d z81 = _mm_fmadd_pd(_mm_set1_pd(0.84125353283118121), z23, z79);
        const __m128d z82 = _mm_fnmadd_pd(_ZW26_s, _mm_permute_pd(z30, 0x1), z80);
        const __m128d z93 = _mm_fnmadd_pd(_mm_set1_pd(0.65486073394528499), z23, z91);
        const __m128d z94 = _mm_fnmadd_pd(_ZW20_s, _mm_permute_pd(z30, 0x1), z92);
        const __m128d z38 = _mm_add_pd(z37, z23);
        const __m128d z47 = _mm_fnmadd_pd(_mm_set1_pd(0.65486073394528499), z24, z45);
        const __m128d z48 = _mm_fnmadd_pd(_ZW20_s, _mm_permute_pd(z32, 0x1), z46);
        const __m128d z59 = _mm_fnmadd_pd(_mm_set1_pd(0.14231483827328523), z24, z57);
        const __m128d z60 = _mm_fmadd_pd(_ZW22_s, _mm_permute_pd(z32, 0x1), z58);
        const __m128d z71 = _mm_fmadd_pd(_mm_set1_pd(0.84125353283118121), z24, z69);
        const __m128d z72 = _mm_fnmadd_pd(_ZW26_s, _mm_permute_pd(z32, 0x1), z70);
        const __m128d z83 = _mm_fnmadd_pd(_mm_set1_pd(0.95949297361449737), z24, z81);
        const __m128d z84 = _mm_fnmadd_pd(_ZW27_s, _mm_permute_pd(z32, 0x1), z82);
        const __m128d z95 = _mm_fmadd_pd(_mm_set1_pd(0.41541501300188605), z24, z93);
        const __m128d z96 = _mm_fmadd_pd(_ZW25_s, _mm_permute_pd(z32, 0x1), z94);
        const __m128d z39 = _mm_add_pd(z38, z24);
        const __m128d z40 = _mm_add_pd(z39, z25);
        const __m128d z49 = _mm_fnmadd_pd(_mm_set1_pd(0.95949297361449737), z25, z47);
        const __m128d z50 = _mm_fnmadd_pd(_ZW27_s, _mm_permute_pd(z34, 0x1), z48);
        const __m128d z51 = _mm_sub_pd(z49, z50);
        const __m128d z52 = _mm_add_pd(z49, z50);
        const __m128d z61 = _mm_fmadd_pd(_mm_set1_pd(0.84125353283118121), z25, z59);
        const __m128d z62 = _mm_fmadd_pd(_ZW23_s, _mm_permute_pd(z34, 0x1), z60);
        const __m128d z63 = _mm_sub_pd(z61, z62);
        const __m128d z64 = _mm_add_pd(z61, z62);
        const __m128d z73 = _mm_fnmadd_pd(_mm_set1_pd(0.65486073394528499), z25, z71);
        const __m128d z74 = _mm_fnmadd_pd(_ZW20_s, _mm_permute_pd(z34, 0x1), z72);
        const __m128d z75 = _mm_sub_pd(z73, z74);
        const __m128d z76 = _mm_add_pd(z73, z74);
        const __m128d z85 = _mm_fmadd_pd(_mm_set1_pd(0.41541501300188605), z25, z83);
        const __m128d z86 = _mm_fmadd_pd(_ZW25_s, _mm_permute_pd(z34, 0x1), z84);
        const __m128d z87 = _mm_sub_pd(z85, z86);
        const __m128d z88 = _mm_add_pd(z85, z86);
        const __m128d z97 = _mm_fnmadd_pd(_mm_set1_pd(0.142314838273285), z25, z95);
        const __m128d z98 = _mm_fnmadd_pd(_ZW24_s, _mm_permute_pd(z34, 0x1), z96);
        const __m128d z99 = _mm_sub_pd(z97, z98);
        const __m128d z100 = _mm_add_pd(z97, z98);
        _mm_storeu_pd(&zout[2*((size_t)0*OLs + (size_t)k*OGs)], z40);
        _mm_storeu_pd(&zout[2*((size_t)1*OLs + (size_t)k*OGs)], z52);
        _mm_storeu_pd(&zout[2*((size_t)2*OLs + (size_t)k*OGs)], z64);
        _mm_storeu_pd(&zout[2*((size_t)3*OLs + (size_t)k*OGs)], z76);
        _mm_storeu_pd(&zout[2*((size_t)4*OLs + (size_t)k*OGs)], z88);
        { const __m128d _hv = z100; if (2*(_d0 + (size_t)k*OGs) < OLs) _mm_storeu_pd(&zout[2*((size_t)5*OLs + (size_t)k*OGs)], _hv); else _mm_storeu_pd(zout_unused - 2*(_d0 + (size_t)k*OGs + (size_t)5*OLs), _mm_xor_pd(_hv, _M_IM_n)); };
        _mm_storeu_pd(zout_unused - 2*(_d0 + (size_t)k*OGs + (size_t)6*OLs), _mm_xor_pd(z99, _M_IM_n));
        _mm_storeu_pd(zout_unused - 2*(_d0 + (size_t)k*OGs + (size_t)7*OLs), _mm_xor_pd(z87, _M_IM_n));
        _mm_storeu_pd(zout_unused - 2*(_d0 + (size_t)k*OGs + (size_t)8*OLs), _mm_xor_pd(z75, _M_IM_n));
        _mm_storeu_pd(zout_unused - 2*(_d0 + (size_t)k*OGs + (size_t)9*OLs), _mm_xor_pd(z63, _M_IM_n));
        _mm_storeu_pd(zout_unused - 2*(_d0 + (size_t)k*OGs + (size_t)10*OLs), _mm_xor_pd(z51, _M_IM_n));
    }
}

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix11_z_t2csgh_fwd_avx512(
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
            _t2csgh11_body(zin + 2 * (g * count * 11 * Ls + c), zout,
                           zout + 2 * (obase[g * count] + c), zout_unused,
                           tw_re, tw_im + 48 * g, Ls, 11 * Ls, OLs, OGs, count);
    }
}
