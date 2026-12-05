/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix7_z_t2csgh_fwd_avx512 - a 7-point forward DFT with twiddles that the kernel generates, on
 * columns that stand a stride apart, for all the groups of a stage in one call, at the edge of a
 * half spectrum.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns k: leg l, for l = 1..6, is multiplied by its twiddle, and then
 *   the forward DFT of the 7 legs zin[2*(l*Ls + k*Gs)] is taken. Output p of column k goes to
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
 *   reads its columns from zin + 2*g*count*7*Ls and writes them at zout + 2*obase[g*count], where
 *   obase is a table of positions that is passed as the second argument; its part of tw_im starts
 *   48*g values in. All this is repeated for the Ls positions inside a block. This is the last
 *   stage of a real transform: the stores write the half spectrum, and an output of the other
 *   half is stored as its conjugate at the mirror position, which the fourth argument locates.
 *   Any count of at least 1. The main loop takes 4 columns for each iteration; what it leaves:
 *   two columns in one 256-bit pass, and then one in a 128-bit pass.
 *
 * Figures, one iteration of the main loop: 4 columns
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             76: 9 add/sub, 18 mul, 39 fused multiply-add, 10 sign flips
 *   shuffles               28
 *   loads / stores         20 / 20
 *   values alive at once   19 at most, in the order written
 *   stack, GCC 16.2 -O3    8 stores, 5 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 7 --cil-t2csgh --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m512d _M_IM = { 0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0 };  /* negate im lanes: x*(-i) */
static const __m128d _M_IM_n = { 0.0, -0.0 };  /* tail twin */
static const __m256d _M_IM_y = { 0.0, -0.0, 0.0, -0.0 };  /* ymm tail twin */

static __attribute__((always_inline)) inline void _t2csgh7_body(
    const double *            zin,
    const double *            zin_unused,
    double       *            zout,
    double       *            zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im; (void)Gs; (void)OGs;
    const size_t _d0 = (size_t)(zout - zin_unused) / 2;   /* this column's place in the half spectrum */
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
        const __m512d _wc6 = _mm512_fnmadd_pd(_t1s2, _wgs2, _mm512_mul_pd(_t1c2, _wgc2));
        const __m512d _ws6 = _mm512_fmadd_pd(_t1c2, _wgs2, _mm512_mul_pd(_t1s2, _wgc2));
        const __m512d _wc2 = _mm512_fmadd_pd(_ws1, _ws3, _mm512_mul_pd(_wc1, _wc3));
        const __m512d _ws2 = _mm512_fnmadd_pd(_ws1, _wc3, _mm512_mul_pd(_wc1, _ws3));
        const __m512d _wc4 = _mm512_fnmadd_pd(_ws1, _ws3, _mm512_mul_pd(_wc1, _wc3));
        const __m512d _ws4 = _mm512_fmadd_pd(_wc1, _ws3, _mm512_mul_pd(_ws1, _wc3));
        const __m512d _wc5 = _mm512_fmadd_pd(_ws1, _ws6, _mm512_mul_pd(_wc1, _wc6));
        const __m512d _ws5 = _mm512_fnmadd_pd(_ws1, _wc6, _mm512_mul_pd(_wc1, _ws6));
        /* gen2/log3: 3 bases = T1[pair] x T2, 3 legs derived */
        const __m512d z0 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(&zin[2*((size_t)0*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)0*Ls + (size_t)k*Gs)])), _mm256_loadu2_m128d(&zin[2*((size_t)0*Ls + ((size_t)k + 3)*Gs)], &zin[2*((size_t)0*Ls + ((size_t)k + 2)*Gs)]), 1);
        const __m512d z1 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(&zin[2*((size_t)1*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)1*Ls + (size_t)k*Gs)])), _mm256_loadu2_m128d(&zin[2*((size_t)1*Ls + ((size_t)k + 3)*Gs)], &zin[2*((size_t)1*Ls + ((size_t)k + 2)*Gs)]), 1);
        const __m512d z3 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(&zin[2*((size_t)2*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)2*Ls + (size_t)k*Gs)])), _mm256_loadu2_m128d(&zin[2*((size_t)2*Ls + ((size_t)k + 3)*Gs)], &zin[2*((size_t)2*Ls + ((size_t)k + 2)*Gs)]), 1);
        const __m512d z5 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(&zin[2*((size_t)3*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)3*Ls + (size_t)k*Gs)])), _mm256_loadu2_m128d(&zin[2*((size_t)3*Ls + ((size_t)k + 3)*Gs)], &zin[2*((size_t)3*Ls + ((size_t)k + 2)*Gs)]), 1);
        const __m512d z7 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(&zin[2*((size_t)4*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)4*Ls + (size_t)k*Gs)])), _mm256_loadu2_m128d(&zin[2*((size_t)4*Ls + ((size_t)k + 3)*Gs)], &zin[2*((size_t)4*Ls + ((size_t)k + 2)*Gs)]), 1);
        const __m512d z9 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(&zin[2*((size_t)5*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)5*Ls + (size_t)k*Gs)])), _mm256_loadu2_m128d(&zin[2*((size_t)5*Ls + ((size_t)k + 3)*Gs)], &zin[2*((size_t)5*Ls + ((size_t)k + 2)*Gs)]), 1);
        const __m512d z11 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(&zin[2*((size_t)6*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)6*Ls + (size_t)k*Gs)])), _mm256_loadu2_m128d(&zin[2*((size_t)6*Ls + ((size_t)k + 3)*Gs)], &zin[2*((size_t)6*Ls + ((size_t)k + 2)*Gs)]), 1);
        const __m512d z2 = _mm512_fmadd_pd(_wc1, z1, _mm512_mul_pd(_ws1, _mm512_permute_pd(z1, 0x55)));
        const __m512d z4 = _mm512_fmadd_pd(_wc2, z3, _mm512_mul_pd(_ws2, _mm512_permute_pd(z3, 0x55)));
        const __m512d z6 = _mm512_fmadd_pd(_wc3, z5, _mm512_mul_pd(_ws3, _mm512_permute_pd(z5, 0x55)));
        const __m512d z8 = _mm512_fmadd_pd(_wc4, z7, _mm512_mul_pd(_ws4, _mm512_permute_pd(z7, 0x55)));
        const __m512d z20 = _mm512_sub_pd(z6, z8);
        const __m512d z21 = _mm512_xor_pd(_mm512_permute_pd(z20, 0x55), _M_IM);
        const __m512d z15 = _mm512_add_pd(z6, z8);
        const __m512d z10 = _mm512_fmadd_pd(_wc5, z9, _mm512_mul_pd(_ws5, _mm512_permute_pd(z9, 0x55)));
        const __m512d z18 = _mm512_sub_pd(z4, z10);
        const __m512d z14 = _mm512_add_pd(z4, z10);
        const __m512d z19 = _mm512_xor_pd(_mm512_permute_pd(z18, 0x55), _M_IM);
        const __m512d z12 = _mm512_fmadd_pd(_wc6, z11, _mm512_mul_pd(_ws6, _mm512_permute_pd(z11, 0x55)));
        const __m512d z13 = _mm512_add_pd(z2, z12);
        const __m512d z16 = _mm512_sub_pd(z2, z12);
        const __m512d z17 = _mm512_xor_pd(_mm512_permute_pd(z16, 0x55), _M_IM);
        const __m512d z25 = _mm512_fmadd_pd(_mm512_set1_pd(0.62348980185873359), z13, z0);
        const __m512d z32 = _mm512_fnmadd_pd(_mm512_set1_pd(0.22252093395631434), z13, z0);
        const __m512d z39 = _mm512_fnmadd_pd(_mm512_set1_pd(0.90096886790241903), z13, z0);
        const __m512d z22 = _mm512_add_pd(z0, z13);
        const __m512d z26 = _mm512_fnmadd_pd(_mm512_set1_pd(0.22252093395631434), z14, z25);
        const __m512d z28 = _mm512_fmadd_pd(_mm512_set1_pd(0.80193773580483829), z17, z19);
        const __m512d z33 = _mm512_fnmadd_pd(_mm512_set1_pd(0.90096886790241915), z14, z32);
        const __m512d z35 = _mm512_fnmadd_pd(_mm512_set1_pd(0.44504186791262867), z19, z17);
        const __m512d z40 = _mm512_fmadd_pd(_mm512_set1_pd(0.62348980185873337), z14, z39);
        const __m512d z42 = _mm512_fmadd_pd(_mm512_set1_pd(0.4450418679126289), z17, z21);
        const __m512d z23 = _mm512_add_pd(z22, z14);
        const __m512d z24 = _mm512_add_pd(z23, z15);
        const __m512d z27 = _mm512_fnmadd_pd(_mm512_set1_pd(0.90096886790241903), z15, z26);
        const __m512d z29 = _mm512_fmadd_pd(_mm512_set1_pd(0.4450418679126289), z21, z28);
        const __m512d z30 = _mm512_fnmadd_pd(_mm512_set1_pd(0.97492791218182362), z29, z27);
        const __m512d z31 = _mm512_fmadd_pd(_mm512_set1_pd(0.97492791218182362), z29, z27);
        const __m512d z34 = _mm512_fmadd_pd(_mm512_set1_pd(0.62348980185873337), z15, z33);
        const __m512d z36 = _mm512_fnmadd_pd(_mm512_set1_pd(0.8019377358048384), z21, z35);
        const __m512d z37 = _mm512_fnmadd_pd(_mm512_set1_pd(0.97492791218182362), z36, z34);
        const __m512d z38 = _mm512_fmadd_pd(_mm512_set1_pd(0.97492791218182362), z36, z34);
        const __m512d z41 = _mm512_fnmadd_pd(_mm512_set1_pd(0.22252093395631434), z15, z40);
        const __m512d z43 = _mm512_fnmadd_pd(_mm512_set1_pd(0.8019377358048384), z19, z42);
        const __m512d z44 = _mm512_fnmadd_pd(_mm512_set1_pd(0.97492791218182362), z43, z41);
        const __m512d z45 = _mm512_fmadd_pd(_mm512_set1_pd(0.97492791218182362), z43, z41);
        { const __m512d _cv = z24; _mm256_storeu2_m128d(&zout[2*((size_t)0*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)0*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)0*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)0*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        { const __m512d _cv = z31; _mm256_storeu2_m128d(&zout[2*((size_t)1*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)1*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)1*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)1*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        { const __m512d _cv = z38; _mm256_storeu2_m128d(&zout[2*((size_t)2*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)2*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)2*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)2*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        { const __m512d _hv = z45; { const size_t _dk0 = _d0 + ((size_t)k + 0)*OGs; if (2*_dk0 < OLs) _mm_storeu_pd(&zout[2*((size_t)3*OLs + ((size_t)k + 0)*OGs)], _mm512_castpd512_pd128(_hv)); else _mm_storeu_pd(zout_unused - 2*(_dk0 + (size_t)3*OLs), _mm_xor_pd(_mm512_castpd512_pd128(_hv), _M_IM_n)); } { const size_t _dk1 = _d0 + ((size_t)k + 1)*OGs; if (2*_dk1 < OLs) _mm_storeu_pd(&zout[2*((size_t)3*OLs + ((size_t)k + 1)*OGs)], _mm512_extractf64x2_pd(_hv, 1)); else _mm_storeu_pd(zout_unused - 2*(_dk1 + (size_t)3*OLs), _mm_xor_pd(_mm512_extractf64x2_pd(_hv, 1), _M_IM_n)); } { const size_t _dk2 = _d0 + ((size_t)k + 2)*OGs; if (2*_dk2 < OLs) _mm_storeu_pd(&zout[2*((size_t)3*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x2_pd(_hv, 2)); else _mm_storeu_pd(zout_unused - 2*(_dk2 + (size_t)3*OLs), _mm_xor_pd(_mm512_extractf64x2_pd(_hv, 2), _M_IM_n)); } { const size_t _dk3 = _d0 + ((size_t)k + 3)*OGs; if (2*_dk3 < OLs) _mm_storeu_pd(&zout[2*((size_t)3*OLs + ((size_t)k + 3)*OGs)], _mm512_extractf64x2_pd(_hv, 3)); else _mm_storeu_pd(zout_unused - 2*(_dk3 + (size_t)3*OLs), _mm_xor_pd(_mm512_extractf64x2_pd(_hv, 3), _M_IM_n)); } };
        { const __m512d _hv = _mm512_xor_pd(z44, _M_IM); _mm256_storeu2_m128d(zout_unused - 2*(_d0 + ((size_t)k + 1)*OGs + (size_t)4*OLs), zout_unused - 2*(_d0 + ((size_t)k + 0)*OGs + (size_t)4*OLs), _mm512_castpd512_pd256(_hv)); _mm256_storeu2_m128d(zout_unused - 2*(_d0 + ((size_t)k + 3)*OGs + (size_t)4*OLs), zout_unused - 2*(_d0 + ((size_t)k + 2)*OGs + (size_t)4*OLs), _mm512_extractf64x4_pd(_hv, 1)); };
        { const __m512d _hv = _mm512_xor_pd(z37, _M_IM); _mm256_storeu2_m128d(zout_unused - 2*(_d0 + ((size_t)k + 1)*OGs + (size_t)5*OLs), zout_unused - 2*(_d0 + ((size_t)k + 0)*OGs + (size_t)5*OLs), _mm512_castpd512_pd256(_hv)); _mm256_storeu2_m128d(zout_unused - 2*(_d0 + ((size_t)k + 3)*OGs + (size_t)5*OLs), zout_unused - 2*(_d0 + ((size_t)k + 2)*OGs + (size_t)5*OLs), _mm512_extractf64x4_pd(_hv, 1)); };
        { const __m512d _hv = _mm512_xor_pd(z30, _M_IM); _mm256_storeu2_m128d(zout_unused - 2*(_d0 + ((size_t)k + 1)*OGs + (size_t)6*OLs), zout_unused - 2*(_d0 + ((size_t)k + 0)*OGs + (size_t)6*OLs), _mm512_castpd512_pd256(_hv)); _mm256_storeu2_m128d(zout_unused - 2*(_d0 + ((size_t)k + 3)*OGs + (size_t)6*OLs), zout_unused - 2*(_d0 + ((size_t)k + 2)*OGs + (size_t)6*OLs), _mm512_extractf64x4_pd(_hv, 1)); };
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
        const __m256d _wc6_y = _mm256_fnmadd_pd(_t1s2_y, _wgs2_y, _mm256_mul_pd(_t1c2_y, _wgc2_y));
        const __m256d _ws6_y = _mm256_fmadd_pd(_t1c2_y, _wgs2_y, _mm256_mul_pd(_t1s2_y, _wgc2_y));
        const __m256d _wc2_y = _mm256_fmadd_pd(_ws1_y, _ws3_y, _mm256_mul_pd(_wc1_y, _wc3_y));
        const __m256d _ws2_y = _mm256_fnmadd_pd(_ws1_y, _wc3_y, _mm256_mul_pd(_wc1_y, _ws3_y));
        const __m256d _wc4_y = _mm256_fnmadd_pd(_ws1_y, _ws3_y, _mm256_mul_pd(_wc1_y, _wc3_y));
        const __m256d _ws4_y = _mm256_fmadd_pd(_wc1_y, _ws3_y, _mm256_mul_pd(_ws1_y, _wc3_y));
        const __m256d _wc5_y = _mm256_fmadd_pd(_ws1_y, _ws6_y, _mm256_mul_pd(_wc1_y, _wc6_y));
        const __m256d _ws5_y = _mm256_fnmadd_pd(_ws1_y, _wc6_y, _mm256_mul_pd(_wc1_y, _ws6_y));
        /* gen2/log3: 3 bases = T1[pair] x T2, 3 legs derived */
        const __m256d z0 = _mm256_loadu2_m128d(&zin[2*((size_t)0*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)0*Ls + (size_t)k*Gs)]);
        const __m256d z1 = _mm256_loadu2_m128d(&zin[2*((size_t)1*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)1*Ls + (size_t)k*Gs)]);
        const __m256d z3 = _mm256_loadu2_m128d(&zin[2*((size_t)2*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)2*Ls + (size_t)k*Gs)]);
        const __m256d z5 = _mm256_loadu2_m128d(&zin[2*((size_t)3*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)3*Ls + (size_t)k*Gs)]);
        const __m256d z7 = _mm256_loadu2_m128d(&zin[2*((size_t)4*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)4*Ls + (size_t)k*Gs)]);
        const __m256d z9 = _mm256_loadu2_m128d(&zin[2*((size_t)5*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)5*Ls + (size_t)k*Gs)]);
        const __m256d z11 = _mm256_loadu2_m128d(&zin[2*((size_t)6*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)6*Ls + (size_t)k*Gs)]);
        const __m256d z2 = _mm256_fmadd_pd(_wc1_y, z1, _mm256_mul_pd(_ws1_y, _mm256_permute_pd(z1, 0x5)));
        const __m256d z4 = _mm256_fmadd_pd(_wc2_y, z3, _mm256_mul_pd(_ws2_y, _mm256_permute_pd(z3, 0x5)));
        const __m256d z6 = _mm256_fmadd_pd(_wc3_y, z5, _mm256_mul_pd(_ws3_y, _mm256_permute_pd(z5, 0x5)));
        const __m256d z8 = _mm256_fmadd_pd(_wc4_y, z7, _mm256_mul_pd(_ws4_y, _mm256_permute_pd(z7, 0x5)));
        const __m256d z20 = _mm256_sub_pd(z6, z8);
        const __m256d z21 = _mm256_xor_pd(_mm256_permute_pd(z20, 0x5), _M_IM_y);
        const __m256d z15 = _mm256_add_pd(z6, z8);
        const __m256d z10 = _mm256_fmadd_pd(_wc5_y, z9, _mm256_mul_pd(_ws5_y, _mm256_permute_pd(z9, 0x5)));
        const __m256d z18 = _mm256_sub_pd(z4, z10);
        const __m256d z14 = _mm256_add_pd(z4, z10);
        const __m256d z19 = _mm256_xor_pd(_mm256_permute_pd(z18, 0x5), _M_IM_y);
        const __m256d z12 = _mm256_fmadd_pd(_wc6_y, z11, _mm256_mul_pd(_ws6_y, _mm256_permute_pd(z11, 0x5)));
        const __m256d z13 = _mm256_add_pd(z2, z12);
        const __m256d z16 = _mm256_sub_pd(z2, z12);
        const __m256d z17 = _mm256_xor_pd(_mm256_permute_pd(z16, 0x5), _M_IM_y);
        const __m256d z25 = _mm256_fmadd_pd(_mm256_set1_pd(0.62348980185873359), z13, z0);
        const __m256d z32 = _mm256_fnmadd_pd(_mm256_set1_pd(0.22252093395631434), z13, z0);
        const __m256d z39 = _mm256_fnmadd_pd(_mm256_set1_pd(0.90096886790241903), z13, z0);
        const __m256d z22 = _mm256_add_pd(z0, z13);
        const __m256d z26 = _mm256_fnmadd_pd(_mm256_set1_pd(0.22252093395631434), z14, z25);
        const __m256d z28 = _mm256_fmadd_pd(_mm256_set1_pd(0.80193773580483829), z17, z19);
        const __m256d z33 = _mm256_fnmadd_pd(_mm256_set1_pd(0.90096886790241915), z14, z32);
        const __m256d z35 = _mm256_fnmadd_pd(_mm256_set1_pd(0.44504186791262867), z19, z17);
        const __m256d z40 = _mm256_fmadd_pd(_mm256_set1_pd(0.62348980185873337), z14, z39);
        const __m256d z42 = _mm256_fmadd_pd(_mm256_set1_pd(0.4450418679126289), z17, z21);
        const __m256d z23 = _mm256_add_pd(z22, z14);
        const __m256d z24 = _mm256_add_pd(z23, z15);
        const __m256d z27 = _mm256_fnmadd_pd(_mm256_set1_pd(0.90096886790241903), z15, z26);
        const __m256d z29 = _mm256_fmadd_pd(_mm256_set1_pd(0.4450418679126289), z21, z28);
        const __m256d z30 = _mm256_fnmadd_pd(_mm256_set1_pd(0.97492791218182362), z29, z27);
        const __m256d z31 = _mm256_fmadd_pd(_mm256_set1_pd(0.97492791218182362), z29, z27);
        const __m256d z34 = _mm256_fmadd_pd(_mm256_set1_pd(0.62348980185873337), z15, z33);
        const __m256d z36 = _mm256_fnmadd_pd(_mm256_set1_pd(0.8019377358048384), z21, z35);
        const __m256d z37 = _mm256_fnmadd_pd(_mm256_set1_pd(0.97492791218182362), z36, z34);
        const __m256d z38 = _mm256_fmadd_pd(_mm256_set1_pd(0.97492791218182362), z36, z34);
        const __m256d z41 = _mm256_fnmadd_pd(_mm256_set1_pd(0.22252093395631434), z15, z40);
        const __m256d z43 = _mm256_fnmadd_pd(_mm256_set1_pd(0.8019377358048384), z19, z42);
        const __m256d z44 = _mm256_fnmadd_pd(_mm256_set1_pd(0.97492791218182362), z43, z41);
        const __m256d z45 = _mm256_fmadd_pd(_mm256_set1_pd(0.97492791218182362), z43, z41);
        _mm256_storeu2_m128d(&zout[2*((size_t)0*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)0*OLs + (size_t)k*OGs)], z24);
        _mm256_storeu2_m128d(&zout[2*((size_t)1*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)1*OLs + (size_t)k*OGs)], z31);
        _mm256_storeu2_m128d(&zout[2*((size_t)2*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)2*OLs + (size_t)k*OGs)], z38);
        { const __m256d _hv = z45; const size_t _dk = _d0 + (size_t)k*OGs, _dk1 = _d0 + ((size_t)k + 1)*OGs; if (2*_dk < OLs) _mm_storeu_pd(&zout[2*((size_t)3*OLs + (size_t)k*OGs)], _mm256_castpd256_pd128(_hv)); else _mm_storeu_pd(zout_unused - 2*(_dk + (size_t)3*OLs), _mm_xor_pd(_mm256_castpd256_pd128(_hv), _M_IM_n)); if (2*_dk1 < OLs) _mm_storeu_pd(&zout[2*((size_t)3*OLs + ((size_t)k + 1)*OGs)], _mm256_extractf128_pd(_hv, 1)); else _mm_storeu_pd(zout_unused - 2*(_dk1 + (size_t)3*OLs), _mm_xor_pd(_mm256_extractf128_pd(_hv, 1), _M_IM_n)); };
        _mm256_storeu2_m128d(zout_unused - 2*(_d0 + ((size_t)k + 1)*OGs + (size_t)4*OLs), zout_unused - 2*(_d0 + (size_t)k*OGs + (size_t)4*OLs), _mm256_xor_pd(z44, _M_IM_y));
        _mm256_storeu2_m128d(zout_unused - 2*(_d0 + ((size_t)k + 1)*OGs + (size_t)5*OLs), zout_unused - 2*(_d0 + (size_t)k*OGs + (size_t)5*OLs), _mm256_xor_pd(z37, _M_IM_y));
        _mm256_storeu2_m128d(zout_unused - 2*(_d0 + ((size_t)k + 1)*OGs + (size_t)6*OLs), zout_unused - 2*(_d0 + (size_t)k*OGs + (size_t)6*OLs), _mm256_xor_pd(z30, _M_IM_y));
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
        const __m128d _wc6_n = _mm_fnmadd_pd(_t1s2_n, _wgs2_n, _mm_mul_pd(_t1c2_n, _wgc2_n));
        const __m128d _ws6_n = _mm_fmadd_pd(_t1c2_n, _wgs2_n, _mm_mul_pd(_t1s2_n, _wgc2_n));
        const __m128d _wc2_n = _mm_fmadd_pd(_ws1_n, _ws3_n, _mm_mul_pd(_wc1_n, _wc3_n));
        const __m128d _ws2_n = _mm_fnmadd_pd(_ws1_n, _wc3_n, _mm_mul_pd(_wc1_n, _ws3_n));
        const __m128d _wc4_n = _mm_fnmadd_pd(_ws1_n, _ws3_n, _mm_mul_pd(_wc1_n, _wc3_n));
        const __m128d _ws4_n = _mm_fmadd_pd(_wc1_n, _ws3_n, _mm_mul_pd(_ws1_n, _wc3_n));
        const __m128d _wc5_n = _mm_fmadd_pd(_ws1_n, _ws6_n, _mm_mul_pd(_wc1_n, _wc6_n));
        const __m128d _ws5_n = _mm_fnmadd_pd(_ws1_n, _wc6_n, _mm_mul_pd(_wc1_n, _ws6_n));
        /* gen2/log3: 3 bases = T1[pair] x T2, 3 legs derived */
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)0*Ls + (size_t)k*Gs)]);
        const __m128d z1 = _mm_loadu_pd(&zin[2*((size_t)1*Ls + (size_t)k*Gs)]);
        const __m128d z3 = _mm_loadu_pd(&zin[2*((size_t)2*Ls + (size_t)k*Gs)]);
        const __m128d z5 = _mm_loadu_pd(&zin[2*((size_t)3*Ls + (size_t)k*Gs)]);
        const __m128d z7 = _mm_loadu_pd(&zin[2*((size_t)4*Ls + (size_t)k*Gs)]);
        const __m128d z9 = _mm_loadu_pd(&zin[2*((size_t)5*Ls + (size_t)k*Gs)]);
        const __m128d z11 = _mm_loadu_pd(&zin[2*((size_t)6*Ls + (size_t)k*Gs)]);
        const __m128d z2 = _mm_fmadd_pd(_wc1_n, z1, _mm_mul_pd(_ws1_n, _mm_permute_pd(z1, 0x1)));
        const __m128d z4 = _mm_fmadd_pd(_wc2_n, z3, _mm_mul_pd(_ws2_n, _mm_permute_pd(z3, 0x1)));
        const __m128d z6 = _mm_fmadd_pd(_wc3_n, z5, _mm_mul_pd(_ws3_n, _mm_permute_pd(z5, 0x1)));
        const __m128d z8 = _mm_fmadd_pd(_wc4_n, z7, _mm_mul_pd(_ws4_n, _mm_permute_pd(z7, 0x1)));
        const __m128d z20 = _mm_sub_pd(z6, z8);
        const __m128d z21 = _mm_xor_pd(_mm_permute_pd(z20, 0x1), _M_IM_n);
        const __m128d z15 = _mm_add_pd(z6, z8);
        const __m128d z10 = _mm_fmadd_pd(_wc5_n, z9, _mm_mul_pd(_ws5_n, _mm_permute_pd(z9, 0x1)));
        const __m128d z18 = _mm_sub_pd(z4, z10);
        const __m128d z14 = _mm_add_pd(z4, z10);
        const __m128d z19 = _mm_xor_pd(_mm_permute_pd(z18, 0x1), _M_IM_n);
        const __m128d z12 = _mm_fmadd_pd(_wc6_n, z11, _mm_mul_pd(_ws6_n, _mm_permute_pd(z11, 0x1)));
        const __m128d z13 = _mm_add_pd(z2, z12);
        const __m128d z16 = _mm_sub_pd(z2, z12);
        const __m128d z17 = _mm_xor_pd(_mm_permute_pd(z16, 0x1), _M_IM_n);
        const __m128d z25 = _mm_fmadd_pd(_mm_set1_pd(0.62348980185873359), z13, z0);
        const __m128d z32 = _mm_fnmadd_pd(_mm_set1_pd(0.22252093395631434), z13, z0);
        const __m128d z39 = _mm_fnmadd_pd(_mm_set1_pd(0.90096886790241903), z13, z0);
        const __m128d z22 = _mm_add_pd(z0, z13);
        const __m128d z26 = _mm_fnmadd_pd(_mm_set1_pd(0.22252093395631434), z14, z25);
        const __m128d z28 = _mm_fmadd_pd(_mm_set1_pd(0.80193773580483829), z17, z19);
        const __m128d z33 = _mm_fnmadd_pd(_mm_set1_pd(0.90096886790241915), z14, z32);
        const __m128d z35 = _mm_fnmadd_pd(_mm_set1_pd(0.44504186791262867), z19, z17);
        const __m128d z40 = _mm_fmadd_pd(_mm_set1_pd(0.62348980185873337), z14, z39);
        const __m128d z42 = _mm_fmadd_pd(_mm_set1_pd(0.4450418679126289), z17, z21);
        const __m128d z23 = _mm_add_pd(z22, z14);
        const __m128d z24 = _mm_add_pd(z23, z15);
        const __m128d z27 = _mm_fnmadd_pd(_mm_set1_pd(0.90096886790241903), z15, z26);
        const __m128d z29 = _mm_fmadd_pd(_mm_set1_pd(0.4450418679126289), z21, z28);
        const __m128d z30 = _mm_fnmadd_pd(_mm_set1_pd(0.97492791218182362), z29, z27);
        const __m128d z31 = _mm_fmadd_pd(_mm_set1_pd(0.97492791218182362), z29, z27);
        const __m128d z34 = _mm_fmadd_pd(_mm_set1_pd(0.62348980185873337), z15, z33);
        const __m128d z36 = _mm_fnmadd_pd(_mm_set1_pd(0.8019377358048384), z21, z35);
        const __m128d z37 = _mm_fnmadd_pd(_mm_set1_pd(0.97492791218182362), z36, z34);
        const __m128d z38 = _mm_fmadd_pd(_mm_set1_pd(0.97492791218182362), z36, z34);
        const __m128d z41 = _mm_fnmadd_pd(_mm_set1_pd(0.22252093395631434), z15, z40);
        const __m128d z43 = _mm_fnmadd_pd(_mm_set1_pd(0.8019377358048384), z19, z42);
        const __m128d z44 = _mm_fnmadd_pd(_mm_set1_pd(0.97492791218182362), z43, z41);
        const __m128d z45 = _mm_fmadd_pd(_mm_set1_pd(0.97492791218182362), z43, z41);
        _mm_storeu_pd(&zout[2*((size_t)0*OLs + (size_t)k*OGs)], z24);
        _mm_storeu_pd(&zout[2*((size_t)1*OLs + (size_t)k*OGs)], z31);
        _mm_storeu_pd(&zout[2*((size_t)2*OLs + (size_t)k*OGs)], z38);
        { const __m128d _hv = z45; if (2*(_d0 + (size_t)k*OGs) < OLs) _mm_storeu_pd(&zout[2*((size_t)3*OLs + (size_t)k*OGs)], _hv); else _mm_storeu_pd(zout_unused - 2*(_d0 + (size_t)k*OGs + (size_t)3*OLs), _mm_xor_pd(_hv, _M_IM_n)); };
        _mm_storeu_pd(zout_unused - 2*(_d0 + (size_t)k*OGs + (size_t)4*OLs), _mm_xor_pd(z44, _M_IM_n));
        _mm_storeu_pd(zout_unused - 2*(_d0 + (size_t)k*OGs + (size_t)5*OLs), _mm_xor_pd(z37, _M_IM_n));
        _mm_storeu_pd(zout_unused - 2*(_d0 + (size_t)k*OGs + (size_t)6*OLs), _mm_xor_pd(z30, _M_IM_n));
    }
}

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix7_z_t2csgh_fwd_avx512(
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
            _t2csgh7_body(zin + 2 * (g * count * 7 * Ls + c), zout,
                           zout + 2 * (obase[g * count] + c), zout_unused,
                           tw_re, tw_im + 48 * g, Ls, 7 * Ls, OLs, OGs, count);
    }
}
