/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix21_z_t2csgh_fwd_avx2 - a 21-point forward DFT with twiddles that the kernel generates, on
 * columns that stand a stride apart, for all the groups of a stage in one call, at the edge of a
 * half spectrum.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns k: leg l, for l = 1..20, is multiplied by its twiddle, and then
 *   the forward DFT of the 21 legs zin[2*(l*Ls + k*Gs)] is taken. Output p of column k goes to
 *   zout[2*(p*OLs + k*OGs)]. A column is one block of a stage of the flat chain: the columns
 *   stand Gs apart in the input and OGs apart in the output. zout may be zin: an iteration loads
 *   all its inputs before it stores.
 *   The twiddles are generated from two tables. tw_re, for the stage: for each group of 2
 *   columns, one record for each base twiddle of the radix (4 of them), with the step of the
 *   twiddle from column to column raised to the base. tw_im, for the call: the twiddle of the
 *   first column raised to each base. The kernel forms a base twiddle as the product of the two,
 *   and the twiddles of the other legs from the bases. A record is 8 values: the cosines of the
 *   columns, each twice, then their sines with alternating sign.
 *   The exported function runs a whole stage in one call: Gs groups of `count` columns. Group g
 *   reads its columns from zin + 2*g*count*21*Ls and writes them at zout + 2*obase[g*count],
 *   where obase is a table of positions that is passed as the second argument; its part of tw_im
 *   starts 32*g values in. All this is repeated for the Ls positions inside a block. This is the
 *   last stage of a real transform: the stores write the half spectrum, and an output of the
 *   other half is stored as its conjugate at the mirror position, which the fourth argument
 *   locates.
 *   Any count of at least 1. The main loop takes 2 columns for each iteration; what it leaves:
 *   the last column in 128-bit vectors, with the same passes.
 *   The odd transform is taken in passes. Pass 1 forms the sums and the differences of the pairs
 *   of legs l and 21 - l, stores output 0, and parks the pairs in the array S[] on the stack. The
 *   later passes each take a block of 6 pairs of outputs p and 21 - p and read the parked values
 *   back. So the kernel holds about 12 values at once, where a body of one pass opens the sums of
 *   all 21 outputs together. Pass 1 loads the legs pair by pair. The loops over the parked values
 *   are kept as loops, and S[] is aligned to 64 bytes.
 *
 * Figures, one iteration of the main loop: 2 columns
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             212: 50 add/sub, 60 mul, 80 fused multiply-add, 22 sign flips
 *   shuffles               32
 *   loads / stores         35 / 45, and 20 broadcasts of a scalar
 *   values alive at once   42 at most, in the order written
 *   stack, GCC 16.2 -O3    36 stores, 45 reads (whole function, widest registers, S[] included)
 *
 * Made by
 *   gen_radix.exe 21 --cil-t2csgh --isa avx2 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m256d _M_IM = { 0.0, -0.0, 0.0, -0.0 };  /* negate im lanes: x*(-i) */
static const __m128d _M_IM_n = { 0.0, -0.0 };  /* tail twin */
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

static __attribute__((always_inline)) inline void _t2csgh21_body(
    const double *            zin,
    const double *            zin_unused,
    double       *            zout,
    double       *            zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im; (void)Gs; (void)OGs;
    const size_t _d0 = (size_t)(zout - zin_unused) / 2;   /* this column's place in the half spectrum */
    double S[84] __attribute__((aligned(64)));  /* half-DFT spill: function-scope, L1-hot across iterations */
    const __m256d _wgc0 = _mm256_loadu_pd(&tw_im[0]);
    const __m256d _wgs0 = _mm256_loadu_pd(&tw_im[4]);
    const __m256d _wgc1 = _mm256_loadu_pd(&tw_im[8]);
    const __m256d _wgs1 = _mm256_loadu_pd(&tw_im[12]);
    const __m256d _wgc2 = _mm256_loadu_pd(&tw_im[16]);
    const __m256d _wgs2 = _mm256_loadu_pd(&tw_im[20]);
    const __m256d _wgc3 = _mm256_loadu_pd(&tw_im[24]);
    const __m256d _wgs3 = _mm256_loadu_pd(&tw_im[28]);
    size_t k = 0;
    for (; k + 2 <= count; k += 2) {
        const double *twp = tw_re + (k / 2) * (size_t)32;
        const __m256d _t1c0 = _mm256_loadu_pd(&twp[0]);
        const __m256d _t1s0 = _mm256_loadu_pd(&twp[4]);
        const __m256d _wc1 = _mm256_fnmadd_pd(_t1s0, _wgs0, _mm256_mul_pd(_t1c0, _wgc0));
        const __m256d _ws1 = _mm256_fmadd_pd(_t1c0, _wgs0, _mm256_mul_pd(_t1s0, _wgc0));
        const __m256d _t1c1 = _mm256_loadu_pd(&twp[8]);
        const __m256d _t1s1 = _mm256_loadu_pd(&twp[12]);
        const __m256d _wc3 = _mm256_fnmadd_pd(_t1s1, _wgs1, _mm256_mul_pd(_t1c1, _wgc1));
        const __m256d _ws3 = _mm256_fmadd_pd(_t1c1, _wgs1, _mm256_mul_pd(_t1s1, _wgc1));
        const __m256d _t1c2 = _mm256_loadu_pd(&twp[16]);
        const __m256d _t1s2 = _mm256_loadu_pd(&twp[20]);
        const __m256d _wc9 = _mm256_fnmadd_pd(_t1s2, _wgs2, _mm256_mul_pd(_t1c2, _wgc2));
        const __m256d _ws9 = _mm256_fmadd_pd(_t1c2, _wgs2, _mm256_mul_pd(_t1s2, _wgc2));
        const __m256d _t1c3 = _mm256_loadu_pd(&twp[24]);
        const __m256d _t1s3 = _mm256_loadu_pd(&twp[28]);
        const __m256d _wc20 = _mm256_fnmadd_pd(_t1s3, _wgs3, _mm256_mul_pd(_t1c3, _wgc3));
        const __m256d _ws20 = _mm256_fmadd_pd(_t1c3, _wgs3, _mm256_mul_pd(_t1s3, _wgc3));
        const __m256d _wc2 = _mm256_fmadd_pd(_ws1, _ws3, _mm256_mul_pd(_wc1, _wc3));
        const __m256d _ws2 = _mm256_fnmadd_pd(_ws1, _wc3, _mm256_mul_pd(_wc1, _ws3));
        const __m256d _wc4 = _mm256_fnmadd_pd(_ws1, _ws3, _mm256_mul_pd(_wc1, _wc3));
        const __m256d _ws4 = _mm256_fmadd_pd(_wc1, _ws3, _mm256_mul_pd(_ws1, _wc3));
        const __m256d _wc5 = _mm256_fmadd_pd(_ws4, _ws9, _mm256_mul_pd(_wc4, _wc9));
        const __m256d _ws5 = _mm256_fnmadd_pd(_ws4, _wc9, _mm256_mul_pd(_wc4, _ws9));
        const __m256d _wc6 = _mm256_fmadd_pd(_ws3, _ws9, _mm256_mul_pd(_wc3, _wc9));
        const __m256d _ws6 = _mm256_fnmadd_pd(_ws3, _wc9, _mm256_mul_pd(_wc3, _ws9));
        const __m256d _wc7 = _mm256_fmadd_pd(_ws2, _ws9, _mm256_mul_pd(_wc2, _wc9));
        const __m256d _ws7 = _mm256_fnmadd_pd(_ws2, _wc9, _mm256_mul_pd(_wc2, _ws9));
        const __m256d _wc8 = _mm256_fmadd_pd(_ws1, _ws9, _mm256_mul_pd(_wc1, _wc9));
        const __m256d _ws8 = _mm256_fnmadd_pd(_ws1, _wc9, _mm256_mul_pd(_wc1, _ws9));
        const __m256d _wc10 = _mm256_fnmadd_pd(_ws1, _ws9, _mm256_mul_pd(_wc1, _wc9));
        const __m256d _ws10 = _mm256_fmadd_pd(_wc1, _ws9, _mm256_mul_pd(_ws1, _wc9));
        const __m256d _wc11 = _mm256_fnmadd_pd(_ws2, _ws9, _mm256_mul_pd(_wc2, _wc9));
        const __m256d _ws11 = _mm256_fmadd_pd(_wc2, _ws9, _mm256_mul_pd(_ws2, _wc9));
        const __m256d _wc12 = _mm256_fnmadd_pd(_ws3, _ws9, _mm256_mul_pd(_wc3, _wc9));
        const __m256d _ws12 = _mm256_fmadd_pd(_wc3, _ws9, _mm256_mul_pd(_ws3, _wc9));
        const __m256d _wc13 = _mm256_fnmadd_pd(_ws4, _ws9, _mm256_mul_pd(_wc4, _wc9));
        const __m256d _ws13 = _mm256_fmadd_pd(_wc4, _ws9, _mm256_mul_pd(_ws4, _wc9));
        const __m256d _wc14 = _mm256_fmadd_pd(_ws6, _ws20, _mm256_mul_pd(_wc6, _wc20));
        const __m256d _ws14 = _mm256_fnmadd_pd(_ws6, _wc20, _mm256_mul_pd(_wc6, _ws20));
        const __m256d _wc15 = _mm256_fmadd_pd(_ws5, _ws20, _mm256_mul_pd(_wc5, _wc20));
        const __m256d _ws15 = _mm256_fnmadd_pd(_ws5, _wc20, _mm256_mul_pd(_wc5, _ws20));
        const __m256d _wc16 = _mm256_fmadd_pd(_ws4, _ws20, _mm256_mul_pd(_wc4, _wc20));
        const __m256d _ws16 = _mm256_fnmadd_pd(_ws4, _wc20, _mm256_mul_pd(_wc4, _ws20));
        const __m256d _wc17 = _mm256_fmadd_pd(_ws3, _ws20, _mm256_mul_pd(_wc3, _wc20));
        const __m256d _ws17 = _mm256_fnmadd_pd(_ws3, _wc20, _mm256_mul_pd(_wc3, _ws20));
        const __m256d _wc18 = _mm256_fmadd_pd(_ws2, _ws20, _mm256_mul_pd(_wc2, _wc20));
        const __m256d _ws18 = _mm256_fnmadd_pd(_ws2, _wc20, _mm256_mul_pd(_wc2, _ws20));
        const __m256d _wc19 = _mm256_fmadd_pd(_ws1, _ws20, _mm256_mul_pd(_wc1, _wc20));
        const __m256d _ws19 = _mm256_fnmadd_pd(_ws1, _wc20, _mm256_mul_pd(_wc1, _ws20));
        /* gen2/log3: 4 bases = T1[pair] x T2, 16 legs derived */
        { /* ODD PASS 1 (pair order): legs -> X[0], pairs -> S[0..20] */
        const __m256d z0 = _mm256_loadu2_m128d(&zin[2*((size_t)0*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)0*Ls + (size_t)k*Gs)]);
        _mm256_storeu_pd(&S[0], z0);
        const __m256d z1 = _mm256_loadu2_m128d(&zin[2*((size_t)1*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)1*Ls + (size_t)k*Gs)]);
        const __m256d z21 = _mm256_fmadd_pd(_wc1, z1, _mm256_mul_pd(_ws1, _mm256_permute_pd(z1, 0x5)));
        const __m256d z20 = _mm256_loadu2_m128d(&zin[2*((size_t)20*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)20*Ls + (size_t)k*Gs)]);
        const __m256d z40 = _mm256_fmadd_pd(_wc20, z20, _mm256_mul_pd(_ws20, _mm256_permute_pd(z20, 0x5)));
        const __m256d z41 = _mm256_add_pd(z21, z40);
        _mm256_storeu_pd(&S[4], z41);
        const __m256d z51 = _mm256_sub_pd(z21, z40);
        const __m256d z52 = _mm256_xor_pd(_mm256_permute_pd(z51, 0x5), _M_IM);
        _mm256_storeu_pd(&S[44], z52);
        const __m256d z74 = _mm256_add_pd(z0, z41);
        const __m256d z2 = _mm256_loadu2_m128d(&zin[2*((size_t)2*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)2*Ls + (size_t)k*Gs)]);
        const __m256d z22 = _mm256_fmadd_pd(_wc2, z2, _mm256_mul_pd(_ws2, _mm256_permute_pd(z2, 0x5)));
        const __m256d z19 = _mm256_loadu2_m128d(&zin[2*((size_t)19*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)19*Ls + (size_t)k*Gs)]);
        const __m256d z39 = _mm256_fmadd_pd(_wc19, z19, _mm256_mul_pd(_ws19, _mm256_permute_pd(z19, 0x5)));
        const __m256d z42 = _mm256_add_pd(z22, z39);
        _mm256_storeu_pd(&S[8], z42);
        const __m256d z53 = _mm256_sub_pd(z22, z39);
        const __m256d z54 = _mm256_xor_pd(_mm256_permute_pd(z53, 0x5), _M_IM);
        _mm256_storeu_pd(&S[48], z54);
        const __m256d z77 = _mm256_add_pd(z74, z42);
        const __m256d z3 = _mm256_loadu2_m128d(&zin[2*((size_t)3*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)3*Ls + (size_t)k*Gs)]);
        const __m256d z23 = _mm256_fmadd_pd(_wc3, z3, _mm256_mul_pd(_ws3, _mm256_permute_pd(z3, 0x5)));
        const __m256d z18 = _mm256_loadu2_m128d(&zin[2*((size_t)18*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)18*Ls + (size_t)k*Gs)]);
        const __m256d z38 = _mm256_fmadd_pd(_wc18, z18, _mm256_mul_pd(_ws18, _mm256_permute_pd(z18, 0x5)));
        const __m256d z43 = _mm256_add_pd(z23, z38);
        _mm256_storeu_pd(&S[12], z43);
        const __m256d z55 = _mm256_sub_pd(z23, z38);
        const __m256d z56 = _mm256_xor_pd(_mm256_permute_pd(z55, 0x5), _M_IM);
        _mm256_storeu_pd(&S[52], z56);
        const __m256d z80 = _mm256_add_pd(z77, z43);
        const __m256d z4 = _mm256_loadu2_m128d(&zin[2*((size_t)4*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)4*Ls + (size_t)k*Gs)]);
        const __m256d z24 = _mm256_fmadd_pd(_wc4, z4, _mm256_mul_pd(_ws4, _mm256_permute_pd(z4, 0x5)));
        const __m256d z17 = _mm256_loadu2_m128d(&zin[2*((size_t)17*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)17*Ls + (size_t)k*Gs)]);
        const __m256d z37 = _mm256_fmadd_pd(_wc17, z17, _mm256_mul_pd(_ws17, _mm256_permute_pd(z17, 0x5)));
        const __m256d z44 = _mm256_add_pd(z24, z37);
        _mm256_storeu_pd(&S[16], z44);
        const __m256d z57 = _mm256_sub_pd(z24, z37);
        const __m256d z58 = _mm256_xor_pd(_mm256_permute_pd(z57, 0x5), _M_IM);
        _mm256_storeu_pd(&S[56], z58);
        const __m256d z83 = _mm256_add_pd(z80, z44);
        const __m256d z5 = _mm256_loadu2_m128d(&zin[2*((size_t)5*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)5*Ls + (size_t)k*Gs)]);
        const __m256d z25 = _mm256_fmadd_pd(_wc5, z5, _mm256_mul_pd(_ws5, _mm256_permute_pd(z5, 0x5)));
        const __m256d z16 = _mm256_loadu2_m128d(&zin[2*((size_t)16*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)16*Ls + (size_t)k*Gs)]);
        const __m256d z36 = _mm256_fmadd_pd(_wc16, z16, _mm256_mul_pd(_ws16, _mm256_permute_pd(z16, 0x5)));
        const __m256d z45 = _mm256_add_pd(z25, z36);
        _mm256_storeu_pd(&S[20], z45);
        const __m256d z59 = _mm256_sub_pd(z25, z36);
        const __m256d z60 = _mm256_xor_pd(_mm256_permute_pd(z59, 0x5), _M_IM);
        _mm256_storeu_pd(&S[60], z60);
        const __m256d z86 = _mm256_add_pd(z83, z45);
        const __m256d z6 = _mm256_loadu2_m128d(&zin[2*((size_t)6*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)6*Ls + (size_t)k*Gs)]);
        const __m256d z26 = _mm256_fmadd_pd(_wc6, z6, _mm256_mul_pd(_ws6, _mm256_permute_pd(z6, 0x5)));
        const __m256d z15 = _mm256_loadu2_m128d(&zin[2*((size_t)15*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)15*Ls + (size_t)k*Gs)]);
        const __m256d z35 = _mm256_fmadd_pd(_wc15, z15, _mm256_mul_pd(_ws15, _mm256_permute_pd(z15, 0x5)));
        const __m256d z46 = _mm256_add_pd(z26, z35);
        _mm256_storeu_pd(&S[24], z46);
        const __m256d z61 = _mm256_sub_pd(z26, z35);
        const __m256d z62 = _mm256_xor_pd(_mm256_permute_pd(z61, 0x5), _M_IM);
        _mm256_storeu_pd(&S[64], z62);
        const __m256d z89 = _mm256_add_pd(z86, z46);
        const __m256d z7 = _mm256_loadu2_m128d(&zin[2*((size_t)7*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)7*Ls + (size_t)k*Gs)]);
        const __m256d z27 = _mm256_fmadd_pd(_wc7, z7, _mm256_mul_pd(_ws7, _mm256_permute_pd(z7, 0x5)));
        const __m256d z14 = _mm256_loadu2_m128d(&zin[2*((size_t)14*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)14*Ls + (size_t)k*Gs)]);
        const __m256d z34 = _mm256_fmadd_pd(_wc14, z14, _mm256_mul_pd(_ws14, _mm256_permute_pd(z14, 0x5)));
        const __m256d z47 = _mm256_add_pd(z27, z34);
        _mm256_storeu_pd(&S[28], z47);
        const __m256d z63 = _mm256_sub_pd(z27, z34);
        const __m256d z64 = _mm256_xor_pd(_mm256_permute_pd(z63, 0x5), _M_IM);
        _mm256_storeu_pd(&S[68], z64);
        const __m256d z92 = _mm256_add_pd(z89, z47);
        const __m256d z8 = _mm256_loadu2_m128d(&zin[2*((size_t)8*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)8*Ls + (size_t)k*Gs)]);
        const __m256d z28 = _mm256_fmadd_pd(_wc8, z8, _mm256_mul_pd(_ws8, _mm256_permute_pd(z8, 0x5)));
        const __m256d z13 = _mm256_loadu2_m128d(&zin[2*((size_t)13*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)13*Ls + (size_t)k*Gs)]);
        const __m256d z33 = _mm256_fmadd_pd(_wc13, z13, _mm256_mul_pd(_ws13, _mm256_permute_pd(z13, 0x5)));
        const __m256d z48 = _mm256_add_pd(z28, z33);
        _mm256_storeu_pd(&S[32], z48);
        const __m256d z65 = _mm256_sub_pd(z28, z33);
        const __m256d z66 = _mm256_xor_pd(_mm256_permute_pd(z65, 0x5), _M_IM);
        _mm256_storeu_pd(&S[72], z66);
        const __m256d z95 = _mm256_add_pd(z92, z48);
        const __m256d z9 = _mm256_loadu2_m128d(&zin[2*((size_t)9*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)9*Ls + (size_t)k*Gs)]);
        const __m256d z29 = _mm256_fmadd_pd(_wc9, z9, _mm256_mul_pd(_ws9, _mm256_permute_pd(z9, 0x5)));
        const __m256d z12 = _mm256_loadu2_m128d(&zin[2*((size_t)12*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)12*Ls + (size_t)k*Gs)]);
        const __m256d z32 = _mm256_fmadd_pd(_wc12, z12, _mm256_mul_pd(_ws12, _mm256_permute_pd(z12, 0x5)));
        const __m256d z49 = _mm256_add_pd(z29, z32);
        _mm256_storeu_pd(&S[36], z49);
        const __m256d z67 = _mm256_sub_pd(z29, z32);
        const __m256d z68 = _mm256_xor_pd(_mm256_permute_pd(z67, 0x5), _M_IM);
        _mm256_storeu_pd(&S[76], z68);
        const __m256d z98 = _mm256_add_pd(z95, z49);
        const __m256d z10 = _mm256_loadu2_m128d(&zin[2*((size_t)10*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)10*Ls + (size_t)k*Gs)]);
        const __m256d z30 = _mm256_fmadd_pd(_wc10, z10, _mm256_mul_pd(_ws10, _mm256_permute_pd(z10, 0x5)));
        const __m256d z11 = _mm256_loadu2_m128d(&zin[2*((size_t)11*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)11*Ls + (size_t)k*Gs)]);
        const __m256d z31 = _mm256_fmadd_pd(_wc11, z11, _mm256_mul_pd(_ws11, _mm256_permute_pd(z11, 0x5)));
        const __m256d z50 = _mm256_add_pd(z30, z31);
        _mm256_storeu_pd(&S[40], z50);
        const __m256d z69 = _mm256_sub_pd(z30, z31);
        const __m256d z70 = _mm256_xor_pd(_mm256_permute_pd(z69, 0x5), _M_IM);
        _mm256_storeu_pd(&S[80], z70);
        const __m256d z101 = _mm256_add_pd(z98, z50);
        _mm256_storeu2_m128d(&zout[2*((size_t)0*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)0*OLs + (size_t)k*OGs)], z101);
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
        #pragma GCC unroll 1
        for (int i = 0; i < 10; i++) {
            const __m256d sv = _mm256_loadu_pd(&S[4 * (1 + i)]);
            const __m256d rv = _mm256_loadu_pd(&S[4 * (11 + i)]);
            p0 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDC_21[0][i]), sv, p0);
            q0 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDS_21[0][i]), rv, q0);
            p1 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDC_21[1][i]), sv, p1);
            q1 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDS_21[1][i]), rv, q1);
            p2 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDC_21[2][i]), sv, p2);
            q2 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDS_21[2][i]), rv, q2);
            p3 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDC_21[3][i]), sv, p3);
            q3 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDS_21[3][i]), rv, q3);
            p4 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDC_21[4][i]), sv, p4);
            q4 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDS_21[4][i]), rv, q4);
        }
        const __m256d a0 = _mm256_add_pd(p0, q0);
        const __m256d b0 = _mm256_sub_pd(p0, q0);
        const __m256d oa0 = a0;
        _mm256_storeu2_m128d(&zout[2*((size_t)1*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)1*OLs + (size_t)k*OGs)], oa0);
        const __m256d ob0 = b0;
        _mm256_storeu2_m128d(zout_unused - 2*(_d0 + ((size_t)k + 1)*OGs + (size_t)20*OLs), zout_unused - 2*(_d0 + (size_t)k*OGs + (size_t)20*OLs), _mm256_xor_pd(ob0, _M_IM));
        const __m256d a1 = _mm256_add_pd(p1, q1);
        const __m256d b1 = _mm256_sub_pd(p1, q1);
        const __m256d oa1 = a1;
        _mm256_storeu2_m128d(&zout[2*((size_t)2*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)2*OLs + (size_t)k*OGs)], oa1);
        const __m256d ob1 = b1;
        _mm256_storeu2_m128d(zout_unused - 2*(_d0 + ((size_t)k + 1)*OGs + (size_t)19*OLs), zout_unused - 2*(_d0 + (size_t)k*OGs + (size_t)19*OLs), _mm256_xor_pd(ob1, _M_IM));
        const __m256d a2 = _mm256_add_pd(p2, q2);
        const __m256d b2 = _mm256_sub_pd(p2, q2);
        const __m256d oa2 = a2;
        _mm256_storeu2_m128d(&zout[2*((size_t)3*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)3*OLs + (size_t)k*OGs)], oa2);
        const __m256d ob2 = b2;
        _mm256_storeu2_m128d(zout_unused - 2*(_d0 + ((size_t)k + 1)*OGs + (size_t)18*OLs), zout_unused - 2*(_d0 + (size_t)k*OGs + (size_t)18*OLs), _mm256_xor_pd(ob2, _M_IM));
        const __m256d a3 = _mm256_add_pd(p3, q3);
        const __m256d b3 = _mm256_sub_pd(p3, q3);
        const __m256d oa3 = a3;
        _mm256_storeu2_m128d(&zout[2*((size_t)4*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)4*OLs + (size_t)k*OGs)], oa3);
        const __m256d ob3 = b3;
        _mm256_storeu2_m128d(zout_unused - 2*(_d0 + ((size_t)k + 1)*OGs + (size_t)17*OLs), zout_unused - 2*(_d0 + (size_t)k*OGs + (size_t)17*OLs), _mm256_xor_pd(ob3, _M_IM));
        const __m256d a4 = _mm256_add_pd(p4, q4);
        const __m256d b4 = _mm256_sub_pd(p4, q4);
        const __m256d oa4 = a4;
        _mm256_storeu2_m128d(&zout[2*((size_t)5*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)5*OLs + (size_t)k*OGs)], oa4);
        const __m256d ob4 = b4;
        _mm256_storeu2_m128d(zout_unused - 2*(_d0 + ((size_t)k + 1)*OGs + (size_t)16*OLs), zout_unused - 2*(_d0 + (size_t)k*OGs + (size_t)16*OLs), _mm256_xor_pd(ob4, _M_IM));
        }
        { /* ODD PASS 2: output pairs m = 6..10, term loop over S[] */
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
        #pragma GCC unroll 1
        for (int i = 0; i < 10; i++) {
            const __m256d sv = _mm256_loadu_pd(&S[4 * (1 + i)]);
            const __m256d rv = _mm256_loadu_pd(&S[4 * (11 + i)]);
            p0 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDC_21[5][i]), sv, p0);
            q0 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDS_21[5][i]), rv, q0);
            p1 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDC_21[6][i]), sv, p1);
            q1 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDS_21[6][i]), rv, q1);
            p2 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDC_21[7][i]), sv, p2);
            q2 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDS_21[7][i]), rv, q2);
            p3 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDC_21[8][i]), sv, p3);
            q3 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDS_21[8][i]), rv, q3);
            p4 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDC_21[9][i]), sv, p4);
            q4 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDS_21[9][i]), rv, q4);
        }
        const __m256d a0 = _mm256_add_pd(p0, q0);
        const __m256d b0 = _mm256_sub_pd(p0, q0);
        const __m256d oa0 = a0;
        _mm256_storeu2_m128d(&zout[2*((size_t)6*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)6*OLs + (size_t)k*OGs)], oa0);
        const __m256d ob0 = b0;
        _mm256_storeu2_m128d(zout_unused - 2*(_d0 + ((size_t)k + 1)*OGs + (size_t)15*OLs), zout_unused - 2*(_d0 + (size_t)k*OGs + (size_t)15*OLs), _mm256_xor_pd(ob0, _M_IM));
        const __m256d a1 = _mm256_add_pd(p1, q1);
        const __m256d b1 = _mm256_sub_pd(p1, q1);
        const __m256d oa1 = a1;
        _mm256_storeu2_m128d(&zout[2*((size_t)7*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)7*OLs + (size_t)k*OGs)], oa1);
        const __m256d ob1 = b1;
        _mm256_storeu2_m128d(zout_unused - 2*(_d0 + ((size_t)k + 1)*OGs + (size_t)14*OLs), zout_unused - 2*(_d0 + (size_t)k*OGs + (size_t)14*OLs), _mm256_xor_pd(ob1, _M_IM));
        const __m256d a2 = _mm256_add_pd(p2, q2);
        const __m256d b2 = _mm256_sub_pd(p2, q2);
        const __m256d oa2 = a2;
        _mm256_storeu2_m128d(&zout[2*((size_t)8*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)8*OLs + (size_t)k*OGs)], oa2);
        const __m256d ob2 = b2;
        _mm256_storeu2_m128d(zout_unused - 2*(_d0 + ((size_t)k + 1)*OGs + (size_t)13*OLs), zout_unused - 2*(_d0 + (size_t)k*OGs + (size_t)13*OLs), _mm256_xor_pd(ob2, _M_IM));
        const __m256d a3 = _mm256_add_pd(p3, q3);
        const __m256d b3 = _mm256_sub_pd(p3, q3);
        const __m256d oa3 = a3;
        _mm256_storeu2_m128d(&zout[2*((size_t)9*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)9*OLs + (size_t)k*OGs)], oa3);
        const __m256d ob3 = b3;
        _mm256_storeu2_m128d(zout_unused - 2*(_d0 + ((size_t)k + 1)*OGs + (size_t)12*OLs), zout_unused - 2*(_d0 + (size_t)k*OGs + (size_t)12*OLs), _mm256_xor_pd(ob3, _M_IM));
        const __m256d a4 = _mm256_add_pd(p4, q4);
        const __m256d b4 = _mm256_sub_pd(p4, q4);
        const __m256d oa4 = a4;
        { const __m256d _hv = oa4; const size_t _dk = _d0 + (size_t)k*OGs, _dk1 = _d0 + ((size_t)k + 1)*OGs; if (2*_dk < OLs) _mm_storeu_pd(&zout[2*((size_t)10*OLs + (size_t)k*OGs)], _mm256_castpd256_pd128(_hv)); else _mm_storeu_pd(zout_unused - 2*(_dk + (size_t)10*OLs), _mm_xor_pd(_mm256_castpd256_pd128(_hv), _M_IM_n)); if (2*_dk1 < OLs) _mm_storeu_pd(&zout[2*((size_t)10*OLs + ((size_t)k + 1)*OGs)], _mm256_extractf128_pd(_hv, 1)); else _mm_storeu_pd(zout_unused - 2*(_dk1 + (size_t)10*OLs), _mm_xor_pd(_mm256_extractf128_pd(_hv, 1), _M_IM_n)); };
        const __m256d ob4 = b4;
        _mm256_storeu2_m128d(zout_unused - 2*(_d0 + ((size_t)k + 1)*OGs + (size_t)11*OLs), zout_unused - 2*(_d0 + (size_t)k*OGs + (size_t)11*OLs), _mm256_xor_pd(ob4, _M_IM));
        }
    }
    const __m128d _wgc0_n = _mm_loadu_pd(&tw_im[0]);
    const __m128d _wgs0_n = _mm_loadu_pd(&tw_im[4]);
    const __m128d _wgc1_n = _mm_loadu_pd(&tw_im[8]);
    const __m128d _wgs1_n = _mm_loadu_pd(&tw_im[12]);
    const __m128d _wgc2_n = _mm_loadu_pd(&tw_im[16]);
    const __m128d _wgs2_n = _mm_loadu_pd(&tw_im[20]);
    const __m128d _wgc3_n = _mm_loadu_pd(&tw_im[24]);
    const __m128d _wgs3_n = _mm_loadu_pd(&tw_im[28]);
    if (k < count) {  /* the odd blocked passes at VEX-128, one complex */
        const double *twp = tw_re + (k / 2) * (size_t)32;
        const __m128d _t1c0_n = _mm_loadu_pd(&twp[0]);
        const __m128d _t1s0_n = _mm_loadu_pd(&twp[4]);
        const __m128d _wc1_n = _mm_fnmadd_pd(_t1s0_n, _wgs0_n, _mm_mul_pd(_t1c0_n, _wgc0_n));
        const __m128d _ws1_n = _mm_fmadd_pd(_t1c0_n, _wgs0_n, _mm_mul_pd(_t1s0_n, _wgc0_n));
        const __m128d _t1c1_n = _mm_loadu_pd(&twp[8]);
        const __m128d _t1s1_n = _mm_loadu_pd(&twp[12]);
        const __m128d _wc3_n = _mm_fnmadd_pd(_t1s1_n, _wgs1_n, _mm_mul_pd(_t1c1_n, _wgc1_n));
        const __m128d _ws3_n = _mm_fmadd_pd(_t1c1_n, _wgs1_n, _mm_mul_pd(_t1s1_n, _wgc1_n));
        const __m128d _t1c2_n = _mm_loadu_pd(&twp[16]);
        const __m128d _t1s2_n = _mm_loadu_pd(&twp[20]);
        const __m128d _wc9_n = _mm_fnmadd_pd(_t1s2_n, _wgs2_n, _mm_mul_pd(_t1c2_n, _wgc2_n));
        const __m128d _ws9_n = _mm_fmadd_pd(_t1c2_n, _wgs2_n, _mm_mul_pd(_t1s2_n, _wgc2_n));
        const __m128d _t1c3_n = _mm_loadu_pd(&twp[24]);
        const __m128d _t1s3_n = _mm_loadu_pd(&twp[28]);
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
        { /* ODD PASS 1 (pair order): legs -> X[0], pairs -> S[0..20] */
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)0*Ls + (size_t)k*Gs)]);
        _mm_storeu_pd(&S[0], z0);
        const __m128d z1 = _mm_loadu_pd(&zin[2*((size_t)1*Ls + (size_t)k*Gs)]);
        const __m128d z21 = _mm_fmadd_pd(_wc1_n, z1, _mm_mul_pd(_ws1_n, _mm_permute_pd(z1, 0x1)));
        const __m128d z20 = _mm_loadu_pd(&zin[2*((size_t)20*Ls + (size_t)k*Gs)]);
        const __m128d z40 = _mm_fmadd_pd(_wc20_n, z20, _mm_mul_pd(_ws20_n, _mm_permute_pd(z20, 0x1)));
        const __m128d z41 = _mm_add_pd(z21, z40);
        _mm_storeu_pd(&S[4], z41);
        const __m128d z51 = _mm_sub_pd(z21, z40);
        const __m128d z52 = _mm_xor_pd(_mm_permute_pd(z51, 0x1), _M_IM_n);
        _mm_storeu_pd(&S[44], z52);
        const __m128d z74 = _mm_add_pd(z0, z41);
        const __m128d z2 = _mm_loadu_pd(&zin[2*((size_t)2*Ls + (size_t)k*Gs)]);
        const __m128d z22 = _mm_fmadd_pd(_wc2_n, z2, _mm_mul_pd(_ws2_n, _mm_permute_pd(z2, 0x1)));
        const __m128d z19 = _mm_loadu_pd(&zin[2*((size_t)19*Ls + (size_t)k*Gs)]);
        const __m128d z39 = _mm_fmadd_pd(_wc19_n, z19, _mm_mul_pd(_ws19_n, _mm_permute_pd(z19, 0x1)));
        const __m128d z42 = _mm_add_pd(z22, z39);
        _mm_storeu_pd(&S[8], z42);
        const __m128d z53 = _mm_sub_pd(z22, z39);
        const __m128d z54 = _mm_xor_pd(_mm_permute_pd(z53, 0x1), _M_IM_n);
        _mm_storeu_pd(&S[48], z54);
        const __m128d z77 = _mm_add_pd(z74, z42);
        const __m128d z3 = _mm_loadu_pd(&zin[2*((size_t)3*Ls + (size_t)k*Gs)]);
        const __m128d z23 = _mm_fmadd_pd(_wc3_n, z3, _mm_mul_pd(_ws3_n, _mm_permute_pd(z3, 0x1)));
        const __m128d z18 = _mm_loadu_pd(&zin[2*((size_t)18*Ls + (size_t)k*Gs)]);
        const __m128d z38 = _mm_fmadd_pd(_wc18_n, z18, _mm_mul_pd(_ws18_n, _mm_permute_pd(z18, 0x1)));
        const __m128d z43 = _mm_add_pd(z23, z38);
        _mm_storeu_pd(&S[12], z43);
        const __m128d z55 = _mm_sub_pd(z23, z38);
        const __m128d z56 = _mm_xor_pd(_mm_permute_pd(z55, 0x1), _M_IM_n);
        _mm_storeu_pd(&S[52], z56);
        const __m128d z80 = _mm_add_pd(z77, z43);
        const __m128d z4 = _mm_loadu_pd(&zin[2*((size_t)4*Ls + (size_t)k*Gs)]);
        const __m128d z24 = _mm_fmadd_pd(_wc4_n, z4, _mm_mul_pd(_ws4_n, _mm_permute_pd(z4, 0x1)));
        const __m128d z17 = _mm_loadu_pd(&zin[2*((size_t)17*Ls + (size_t)k*Gs)]);
        const __m128d z37 = _mm_fmadd_pd(_wc17_n, z17, _mm_mul_pd(_ws17_n, _mm_permute_pd(z17, 0x1)));
        const __m128d z44 = _mm_add_pd(z24, z37);
        _mm_storeu_pd(&S[16], z44);
        const __m128d z57 = _mm_sub_pd(z24, z37);
        const __m128d z58 = _mm_xor_pd(_mm_permute_pd(z57, 0x1), _M_IM_n);
        _mm_storeu_pd(&S[56], z58);
        const __m128d z83 = _mm_add_pd(z80, z44);
        const __m128d z5 = _mm_loadu_pd(&zin[2*((size_t)5*Ls + (size_t)k*Gs)]);
        const __m128d z25 = _mm_fmadd_pd(_wc5_n, z5, _mm_mul_pd(_ws5_n, _mm_permute_pd(z5, 0x1)));
        const __m128d z16 = _mm_loadu_pd(&zin[2*((size_t)16*Ls + (size_t)k*Gs)]);
        const __m128d z36 = _mm_fmadd_pd(_wc16_n, z16, _mm_mul_pd(_ws16_n, _mm_permute_pd(z16, 0x1)));
        const __m128d z45 = _mm_add_pd(z25, z36);
        _mm_storeu_pd(&S[20], z45);
        const __m128d z59 = _mm_sub_pd(z25, z36);
        const __m128d z60 = _mm_xor_pd(_mm_permute_pd(z59, 0x1), _M_IM_n);
        _mm_storeu_pd(&S[60], z60);
        const __m128d z86 = _mm_add_pd(z83, z45);
        const __m128d z6 = _mm_loadu_pd(&zin[2*((size_t)6*Ls + (size_t)k*Gs)]);
        const __m128d z26 = _mm_fmadd_pd(_wc6_n, z6, _mm_mul_pd(_ws6_n, _mm_permute_pd(z6, 0x1)));
        const __m128d z15 = _mm_loadu_pd(&zin[2*((size_t)15*Ls + (size_t)k*Gs)]);
        const __m128d z35 = _mm_fmadd_pd(_wc15_n, z15, _mm_mul_pd(_ws15_n, _mm_permute_pd(z15, 0x1)));
        const __m128d z46 = _mm_add_pd(z26, z35);
        _mm_storeu_pd(&S[24], z46);
        const __m128d z61 = _mm_sub_pd(z26, z35);
        const __m128d z62 = _mm_xor_pd(_mm_permute_pd(z61, 0x1), _M_IM_n);
        _mm_storeu_pd(&S[64], z62);
        const __m128d z89 = _mm_add_pd(z86, z46);
        const __m128d z7 = _mm_loadu_pd(&zin[2*((size_t)7*Ls + (size_t)k*Gs)]);
        const __m128d z27 = _mm_fmadd_pd(_wc7_n, z7, _mm_mul_pd(_ws7_n, _mm_permute_pd(z7, 0x1)));
        const __m128d z14 = _mm_loadu_pd(&zin[2*((size_t)14*Ls + (size_t)k*Gs)]);
        const __m128d z34 = _mm_fmadd_pd(_wc14_n, z14, _mm_mul_pd(_ws14_n, _mm_permute_pd(z14, 0x1)));
        const __m128d z47 = _mm_add_pd(z27, z34);
        _mm_storeu_pd(&S[28], z47);
        const __m128d z63 = _mm_sub_pd(z27, z34);
        const __m128d z64 = _mm_xor_pd(_mm_permute_pd(z63, 0x1), _M_IM_n);
        _mm_storeu_pd(&S[68], z64);
        const __m128d z92 = _mm_add_pd(z89, z47);
        const __m128d z8 = _mm_loadu_pd(&zin[2*((size_t)8*Ls + (size_t)k*Gs)]);
        const __m128d z28 = _mm_fmadd_pd(_wc8_n, z8, _mm_mul_pd(_ws8_n, _mm_permute_pd(z8, 0x1)));
        const __m128d z13 = _mm_loadu_pd(&zin[2*((size_t)13*Ls + (size_t)k*Gs)]);
        const __m128d z33 = _mm_fmadd_pd(_wc13_n, z13, _mm_mul_pd(_ws13_n, _mm_permute_pd(z13, 0x1)));
        const __m128d z48 = _mm_add_pd(z28, z33);
        _mm_storeu_pd(&S[32], z48);
        const __m128d z65 = _mm_sub_pd(z28, z33);
        const __m128d z66 = _mm_xor_pd(_mm_permute_pd(z65, 0x1), _M_IM_n);
        _mm_storeu_pd(&S[72], z66);
        const __m128d z95 = _mm_add_pd(z92, z48);
        const __m128d z9 = _mm_loadu_pd(&zin[2*((size_t)9*Ls + (size_t)k*Gs)]);
        const __m128d z29 = _mm_fmadd_pd(_wc9_n, z9, _mm_mul_pd(_ws9_n, _mm_permute_pd(z9, 0x1)));
        const __m128d z12 = _mm_loadu_pd(&zin[2*((size_t)12*Ls + (size_t)k*Gs)]);
        const __m128d z32 = _mm_fmadd_pd(_wc12_n, z12, _mm_mul_pd(_ws12_n, _mm_permute_pd(z12, 0x1)));
        const __m128d z49 = _mm_add_pd(z29, z32);
        _mm_storeu_pd(&S[36], z49);
        const __m128d z67 = _mm_sub_pd(z29, z32);
        const __m128d z68 = _mm_xor_pd(_mm_permute_pd(z67, 0x1), _M_IM_n);
        _mm_storeu_pd(&S[76], z68);
        const __m128d z98 = _mm_add_pd(z95, z49);
        const __m128d z10 = _mm_loadu_pd(&zin[2*((size_t)10*Ls + (size_t)k*Gs)]);
        const __m128d z30 = _mm_fmadd_pd(_wc10_n, z10, _mm_mul_pd(_ws10_n, _mm_permute_pd(z10, 0x1)));
        const __m128d z11 = _mm_loadu_pd(&zin[2*((size_t)11*Ls + (size_t)k*Gs)]);
        const __m128d z31 = _mm_fmadd_pd(_wc11_n, z11, _mm_mul_pd(_ws11_n, _mm_permute_pd(z11, 0x1)));
        const __m128d z50 = _mm_add_pd(z30, z31);
        _mm_storeu_pd(&S[40], z50);
        const __m128d z69 = _mm_sub_pd(z30, z31);
        const __m128d z70 = _mm_xor_pd(_mm_permute_pd(z69, 0x1), _M_IM_n);
        _mm_storeu_pd(&S[80], z70);
        const __m128d z101 = _mm_add_pd(z98, z50);
        _mm_storeu_pd(&zout[2*((size_t)0*OLs + (size_t)k*OGs)], z101);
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
        #pragma GCC unroll 1
        for (int i = 0; i < 10; i++) {
            const __m128d sv = _mm_loadu_pd(&S[4 * (1 + i)]);
            const __m128d rv = _mm_loadu_pd(&S[4 * (11 + i)]);
            p0 = _mm_fmadd_pd(_mm_set1_pd(_ODDC_21[0][i]), sv, p0);
            q0 = _mm_fmadd_pd(_mm_set1_pd(_ODDS_21[0][i]), rv, q0);
            p1 = _mm_fmadd_pd(_mm_set1_pd(_ODDC_21[1][i]), sv, p1);
            q1 = _mm_fmadd_pd(_mm_set1_pd(_ODDS_21[1][i]), rv, q1);
            p2 = _mm_fmadd_pd(_mm_set1_pd(_ODDC_21[2][i]), sv, p2);
            q2 = _mm_fmadd_pd(_mm_set1_pd(_ODDS_21[2][i]), rv, q2);
            p3 = _mm_fmadd_pd(_mm_set1_pd(_ODDC_21[3][i]), sv, p3);
            q3 = _mm_fmadd_pd(_mm_set1_pd(_ODDS_21[3][i]), rv, q3);
            p4 = _mm_fmadd_pd(_mm_set1_pd(_ODDC_21[4][i]), sv, p4);
            q4 = _mm_fmadd_pd(_mm_set1_pd(_ODDS_21[4][i]), rv, q4);
        }
        const __m128d a0 = _mm_add_pd(p0, q0);
        const __m128d b0 = _mm_sub_pd(p0, q0);
        const __m128d oa0 = a0;
        _mm_storeu_pd(&zout[2*((size_t)1*OLs + (size_t)k*OGs)], oa0);
        const __m128d ob0 = b0;
        _mm_storeu_pd(zout_unused - 2*(_d0 + (size_t)k*OGs + (size_t)20*OLs), _mm_xor_pd(ob0, _M_IM_n));
        const __m128d a1 = _mm_add_pd(p1, q1);
        const __m128d b1 = _mm_sub_pd(p1, q1);
        const __m128d oa1 = a1;
        _mm_storeu_pd(&zout[2*((size_t)2*OLs + (size_t)k*OGs)], oa1);
        const __m128d ob1 = b1;
        _mm_storeu_pd(zout_unused - 2*(_d0 + (size_t)k*OGs + (size_t)19*OLs), _mm_xor_pd(ob1, _M_IM_n));
        const __m128d a2 = _mm_add_pd(p2, q2);
        const __m128d b2 = _mm_sub_pd(p2, q2);
        const __m128d oa2 = a2;
        _mm_storeu_pd(&zout[2*((size_t)3*OLs + (size_t)k*OGs)], oa2);
        const __m128d ob2 = b2;
        _mm_storeu_pd(zout_unused - 2*(_d0 + (size_t)k*OGs + (size_t)18*OLs), _mm_xor_pd(ob2, _M_IM_n));
        const __m128d a3 = _mm_add_pd(p3, q3);
        const __m128d b3 = _mm_sub_pd(p3, q3);
        const __m128d oa3 = a3;
        _mm_storeu_pd(&zout[2*((size_t)4*OLs + (size_t)k*OGs)], oa3);
        const __m128d ob3 = b3;
        _mm_storeu_pd(zout_unused - 2*(_d0 + (size_t)k*OGs + (size_t)17*OLs), _mm_xor_pd(ob3, _M_IM_n));
        const __m128d a4 = _mm_add_pd(p4, q4);
        const __m128d b4 = _mm_sub_pd(p4, q4);
        const __m128d oa4 = a4;
        _mm_storeu_pd(&zout[2*((size_t)5*OLs + (size_t)k*OGs)], oa4);
        const __m128d ob4 = b4;
        _mm_storeu_pd(zout_unused - 2*(_d0 + (size_t)k*OGs + (size_t)16*OLs), _mm_xor_pd(ob4, _M_IM_n));
        }
        { /* ODD PASS 2: output pairs m = 6..10, term loop over S[] */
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
        #pragma GCC unroll 1
        for (int i = 0; i < 10; i++) {
            const __m128d sv = _mm_loadu_pd(&S[4 * (1 + i)]);
            const __m128d rv = _mm_loadu_pd(&S[4 * (11 + i)]);
            p0 = _mm_fmadd_pd(_mm_set1_pd(_ODDC_21[5][i]), sv, p0);
            q0 = _mm_fmadd_pd(_mm_set1_pd(_ODDS_21[5][i]), rv, q0);
            p1 = _mm_fmadd_pd(_mm_set1_pd(_ODDC_21[6][i]), sv, p1);
            q1 = _mm_fmadd_pd(_mm_set1_pd(_ODDS_21[6][i]), rv, q1);
            p2 = _mm_fmadd_pd(_mm_set1_pd(_ODDC_21[7][i]), sv, p2);
            q2 = _mm_fmadd_pd(_mm_set1_pd(_ODDS_21[7][i]), rv, q2);
            p3 = _mm_fmadd_pd(_mm_set1_pd(_ODDC_21[8][i]), sv, p3);
            q3 = _mm_fmadd_pd(_mm_set1_pd(_ODDS_21[8][i]), rv, q3);
            p4 = _mm_fmadd_pd(_mm_set1_pd(_ODDC_21[9][i]), sv, p4);
            q4 = _mm_fmadd_pd(_mm_set1_pd(_ODDS_21[9][i]), rv, q4);
        }
        const __m128d a0 = _mm_add_pd(p0, q0);
        const __m128d b0 = _mm_sub_pd(p0, q0);
        const __m128d oa0 = a0;
        _mm_storeu_pd(&zout[2*((size_t)6*OLs + (size_t)k*OGs)], oa0);
        const __m128d ob0 = b0;
        _mm_storeu_pd(zout_unused - 2*(_d0 + (size_t)k*OGs + (size_t)15*OLs), _mm_xor_pd(ob0, _M_IM_n));
        const __m128d a1 = _mm_add_pd(p1, q1);
        const __m128d b1 = _mm_sub_pd(p1, q1);
        const __m128d oa1 = a1;
        _mm_storeu_pd(&zout[2*((size_t)7*OLs + (size_t)k*OGs)], oa1);
        const __m128d ob1 = b1;
        _mm_storeu_pd(zout_unused - 2*(_d0 + (size_t)k*OGs + (size_t)14*OLs), _mm_xor_pd(ob1, _M_IM_n));
        const __m128d a2 = _mm_add_pd(p2, q2);
        const __m128d b2 = _mm_sub_pd(p2, q2);
        const __m128d oa2 = a2;
        _mm_storeu_pd(&zout[2*((size_t)8*OLs + (size_t)k*OGs)], oa2);
        const __m128d ob2 = b2;
        _mm_storeu_pd(zout_unused - 2*(_d0 + (size_t)k*OGs + (size_t)13*OLs), _mm_xor_pd(ob2, _M_IM_n));
        const __m128d a3 = _mm_add_pd(p3, q3);
        const __m128d b3 = _mm_sub_pd(p3, q3);
        const __m128d oa3 = a3;
        _mm_storeu_pd(&zout[2*((size_t)9*OLs + (size_t)k*OGs)], oa3);
        const __m128d ob3 = b3;
        _mm_storeu_pd(zout_unused - 2*(_d0 + (size_t)k*OGs + (size_t)12*OLs), _mm_xor_pd(ob3, _M_IM_n));
        const __m128d a4 = _mm_add_pd(p4, q4);
        const __m128d b4 = _mm_sub_pd(p4, q4);
        const __m128d oa4 = a4;
        { const __m128d _hv = oa4; if (2*(_d0 + (size_t)k*OGs) < OLs) _mm_storeu_pd(&zout[2*((size_t)10*OLs + (size_t)k*OGs)], _hv); else _mm_storeu_pd(zout_unused - 2*(_d0 + (size_t)k*OGs + (size_t)10*OLs), _mm_xor_pd(_hv, _M_IM_n)); };
        const __m128d ob4 = b4;
        _mm_storeu_pd(zout_unused - 2*(_d0 + (size_t)k*OGs + (size_t)11*OLs), _mm_xor_pd(ob4, _M_IM_n));
        }
    }
}

__attribute__((target("avx2,fma")))
void radix21_z_t2csgh_fwd_avx2(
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
            _t2csgh21_body(zin + 2 * (g * count * 21 * Ls + c), zout,
                           zout + 2 * (obase[g * count] + c), zout_unused,
                           tw_re, tw_im + 32 * g, Ls, 21 * Ls, OLs, OGs, count);
    }
}
