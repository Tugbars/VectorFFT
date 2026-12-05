/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix5_z_t2csght_bwd_avx512 - a 5-point backward DFT with twiddles that the kernel generates,
 * on columns that stand a stride apart, for all the groups of a stage in one call, at the edge of
 * a half spectrum.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns k: the backward DFT of the 5 legs zin[2*(l*Ls + k*Gs)] is taken,
 *   and then output p, for p = 1..4, is multiplied by its twiddle. Output p of column k goes to
 *   zout[2*(p*OLs + k*OGs)]. A column is one block of a stage of the flat chain: the columns
 *   stand Gs apart in the input and OGs apart in the output. The backward DFT is not normalized.
 *   The twiddles are generated from two tables. tw_re, for the stage: for each group of 4
 *   columns, one record for each base twiddle of the radix (2 of them), with the step of the
 *   twiddle from column to column raised to the base. tw_im, for the call: the twiddle of the
 *   first column raised to each base. The kernel forms a base twiddle as the product of the two,
 *   and the twiddles of the other legs from the bases. A record is 16 values: the cosines of the
 *   columns, each twice, then their sines with alternating sign.
 *   The exported function runs a whole stage in one call: Gs groups of `count` columns. Group g
 *   reads its columns from zin + 2*g*count*5*Ls and writes them at zout + 2*obase[g*count], where
 *   obase is a table of positions that is passed as the second argument; its part of tw_im starts
 *   32*g values in. All this is repeated for the Ls positions inside a block. This is the first
 *   backward stage of a real transform: the loads read the half spectrum, and an input of the
 *   other half is the conjugate of its mirror, which the fourth argument locates.
 *   Any count of at least 1. The main loop takes 4 columns for each iteration; what it leaves:
 *   two columns in one 256-bit pass, and then one in a 128-bit pass.
 *
 * Figures, one iteration of the main loop: 4 columns
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             48: 6 add/sub, 12 mul, 22 fused multiply-add, 8 sign flips
 *   shuffles               18
 *   loads / stores         20 / 10
 *   values alive at once   16 at most, in the order written
 *   stack, GCC 16.2 -O3    2 stores, 2 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 5 --cil-t2csght --cil-bwd --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m512d _M_IM = { 0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0 };  /* conj at the mirror */
static const __m128d _M_IM_n = { 0.0, -0.0 };  /* tail twin */
static const __m256d _M_IM_y = { 0.0, -0.0, 0.0, -0.0 };  /* conj at the mirror, ymm tail twin */
static const __m512d _M_RE = { -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0 };  /* negate re lanes: x*(+i) */
static const __m128d _M_RE_n = { -0.0, 0.0 };  /* tail twin */
static const __m256d _M_RE_y = { -0.0, 0.0, -0.0, 0.0 };  /* ymm tail twin */

static __attribute__((always_inline)) inline void _t2csght5_body(
    const double * __restrict__ zin,
    const double * __restrict__ zin_unused,
    double       * __restrict__ zout,
    double       * __restrict__ zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im; (void)Gs; (void)OGs;
    const size_t _d0 = (size_t)(zin - zout_unused) / 2;   /* this column's place in the half spectrum */
    const __m512d _wgc0 = _mm512_loadu_pd(&tw_im[0]);
    const __m512d _wgs0 = _mm512_loadu_pd(&tw_im[8]);
    const __m512d _wgc1 = _mm512_loadu_pd(&tw_im[16]);
    const __m512d _wgs1 = _mm512_loadu_pd(&tw_im[24]);
    size_t k = 0;
    for (; k + 4 <= count; k += 4) {
        const double *twp = tw_re + (k / 4) * (size_t)32;
        const __m512d _t1c0 = _mm512_loadu_pd(&twp[0]);
        const __m512d _t1s0 = _mm512_loadu_pd(&twp[8]);
        const __m512d _wc1 = _mm512_fnmadd_pd(_t1s0, _wgs0, _mm512_mul_pd(_t1c0, _wgc0));
        const __m512d _ws1 = _mm512_fmadd_pd(_t1c0, _wgs0, _mm512_mul_pd(_t1s0, _wgc0));
        const __m512d _t1c1 = _mm512_loadu_pd(&twp[16]);
        const __m512d _t1s1 = _mm512_loadu_pd(&twp[24]);
        const __m512d _wc3 = _mm512_fnmadd_pd(_t1s1, _wgs1, _mm512_mul_pd(_t1c1, _wgc1));
        const __m512d _ws3 = _mm512_fmadd_pd(_t1c1, _wgs1, _mm512_mul_pd(_t1s1, _wgc1));
        const __m512d _wc2 = _mm512_fmadd_pd(_ws1, _ws3, _mm512_mul_pd(_wc1, _wc3));
        const __m512d _ws2 = _mm512_fnmadd_pd(_ws1, _wc3, _mm512_mul_pd(_wc1, _ws3));
        const __m512d _wc4 = _mm512_fnmadd_pd(_ws1, _ws3, _mm512_mul_pd(_wc1, _wc3));
        const __m512d _ws4 = _mm512_fmadd_pd(_wc1, _ws3, _mm512_mul_pd(_ws1, _wc3));
        /* gen2/log3: 2 bases = T1[pair] x T2, 2 legs derived */
        const __m512d z0 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(&zin[2*((size_t)0*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)0*Ls + (size_t)k*Gs)])), _mm256_loadu2_m128d(&zin[2*((size_t)0*Ls + ((size_t)k + 3)*Gs)], &zin[2*((size_t)0*Ls + ((size_t)k + 2)*Gs)]), 1);
        const __m512d z1 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(&zin[2*((size_t)1*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)1*Ls + (size_t)k*Gs)])), _mm256_loadu2_m128d(&zin[2*((size_t)1*Ls + ((size_t)k + 3)*Gs)], &zin[2*((size_t)1*Ls + ((size_t)k + 2)*Gs)]), 1);
        const __m512d z2 = ({ const size_t _dk0 = _d0 + ((size_t)k + 0)*Gs; const __m128d _c0 = (2*_dk0 < Ls) ? _mm_loadu_pd(&zin[2*((size_t)2*Ls + ((size_t)k + 0)*Gs)]) : _mm_xor_pd(_mm_loadu_pd(zin_unused - 2*(_dk0 + (size_t)2*Ls)), _M_IM_n); const size_t _dk1 = _d0 + ((size_t)k + 1)*Gs; const __m128d _c1 = (2*_dk1 < Ls) ? _mm_loadu_pd(&zin[2*((size_t)2*Ls + ((size_t)k + 1)*Gs)]) : _mm_xor_pd(_mm_loadu_pd(zin_unused - 2*(_dk1 + (size_t)2*Ls)), _M_IM_n); const size_t _dk2 = _d0 + ((size_t)k + 2)*Gs; const __m128d _c2 = (2*_dk2 < Ls) ? _mm_loadu_pd(&zin[2*((size_t)2*Ls + ((size_t)k + 2)*Gs)]) : _mm_xor_pd(_mm_loadu_pd(zin_unused - 2*(_dk2 + (size_t)2*Ls)), _M_IM_n); const size_t _dk3 = _d0 + ((size_t)k + 3)*Gs; const __m128d _c3 = (2*_dk3 < Ls) ? _mm_loadu_pd(&zin[2*((size_t)2*Ls + ((size_t)k + 3)*Gs)]) : _mm_xor_pd(_mm_loadu_pd(zin_unused - 2*(_dk3 + (size_t)2*Ls)), _M_IM_n); _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_insertf128_pd(_mm256_castpd128_pd256(_c0), _c1, 1)), _mm256_insertf128_pd(_mm256_castpd128_pd256(_c2), _c3, 1), 1); });
        const __m512d z3 = _mm512_xor_pd(_mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(zin_unused - 2*(_d0 + ((size_t)k + 1)*Gs + (size_t)3*Ls), zin_unused - 2*(_d0 + ((size_t)k + 0)*Gs + (size_t)3*Ls))), _mm256_loadu2_m128d(zin_unused - 2*(_d0 + ((size_t)k + 3)*Gs + (size_t)3*Ls), zin_unused - 2*(_d0 + ((size_t)k + 2)*Gs + (size_t)3*Ls)), 1), _M_IM);
        const __m512d z4 = _mm512_xor_pd(_mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(zin_unused - 2*(_d0 + ((size_t)k + 1)*Gs + (size_t)4*Ls), zin_unused - 2*(_d0 + ((size_t)k + 0)*Gs + (size_t)4*Ls))), _mm256_loadu2_m128d(zin_unused - 2*(_d0 + ((size_t)k + 3)*Gs + (size_t)4*Ls), zin_unused - 2*(_d0 + ((size_t)k + 2)*Gs + (size_t)4*Ls)), 1), _M_IM);
        const __m512d z9 = _mm512_sub_pd(z2, z3);
        const __m512d z6 = _mm512_add_pd(z2, z3);
        const __m512d z10 = _mm512_xor_pd(_mm512_permute_pd(z9, 0x55), _M_RE);
        const __m512d z5 = _mm512_add_pd(z1, z4);
        const __m512d z7 = _mm512_sub_pd(z1, z4);
        const __m512d z8 = _mm512_xor_pd(_mm512_permute_pd(z7, 0x55), _M_RE);
        const __m512d z13 = _mm512_fmadd_pd(_mm512_set1_pd(0.30901699437494745), z5, z0);
        const __m512d z18 = _mm512_fnmadd_pd(_mm512_set1_pd(0.80901699437494734), z5, z0);
        const __m512d z14 = _mm512_fnmadd_pd(_mm512_set1_pd(0.80901699437494734), z6, z13);
        const __m512d z15 = _mm512_fmadd_pd(_mm512_set1_pd(0.61803398874989501), z10, z8);
        const __m512d z19 = _mm512_fmadd_pd(_mm512_set1_pd(0.30901699437494723), z6, z18);
        const __m512d z20 = _mm512_fnmadd_pd(_mm512_set1_pd(0.6180339887498949), z8, z10);
        const __m512d z11 = _mm512_add_pd(z0, z5);
        const __m512d z12 = _mm512_add_pd(z11, z6);
        const __m512d z16 = _mm512_fnmadd_pd(_mm512_set1_pd(0.95105651629515353), z15, z14);
        const __m512d z26 = _mm512_fmadd_pd(_wc4, z16, _mm512_mul_pd(_ws4, _mm512_permute_pd(z16, 0x55)));
        const __m512d z17 = _mm512_fmadd_pd(_mm512_set1_pd(0.95105651629515353), z15, z14);
        const __m512d z23 = _mm512_fmadd_pd(_wc1, z17, _mm512_mul_pd(_ws1, _mm512_permute_pd(z17, 0x55)));
        const __m512d z21 = _mm512_fmadd_pd(_mm512_set1_pd(0.95105651629515364), z20, z19);
        const __m512d z25 = _mm512_fmadd_pd(_wc3, z21, _mm512_mul_pd(_ws3, _mm512_permute_pd(z21, 0x55)));
        const __m512d z22 = _mm512_fnmadd_pd(_mm512_set1_pd(0.95105651629515364), z20, z19);
        const __m512d z24 = _mm512_fmadd_pd(_wc2, z22, _mm512_mul_pd(_ws2, _mm512_permute_pd(z22, 0x55)));
        { const __m512d _cv = z12; _mm256_storeu2_m128d(&zout[2*((size_t)0*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)0*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)0*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)0*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        { const __m512d _cv = z23; _mm256_storeu2_m128d(&zout[2*((size_t)1*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)1*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)1*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)1*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        { const __m512d _cv = z24; _mm256_storeu2_m128d(&zout[2*((size_t)2*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)2*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)2*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)2*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        { const __m512d _cv = z25; _mm256_storeu2_m128d(&zout[2*((size_t)3*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)3*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)3*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)3*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        { const __m512d _cv = z26; _mm256_storeu2_m128d(&zout[2*((size_t)4*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)4*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)4*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)4*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
    }
    const __m256d _wgc0_y = _mm256_loadu_pd(&tw_im[0]);
    const __m256d _wgs0_y = _mm256_loadu_pd(&tw_im[8]);
    const __m256d _wgc1_y = _mm256_loadu_pd(&tw_im[16]);
    const __m256d _wgs1_y = _mm256_loadu_pd(&tw_im[24]);
    const __m128d _wgc0_n = _mm_loadu_pd(&tw_im[0]);
    const __m128d _wgs0_n = _mm_loadu_pd(&tw_im[8]);
    const __m128d _wgc1_n = _mm_loadu_pd(&tw_im[16]);
    const __m128d _wgs1_n = _mm_loadu_pd(&tw_im[24]);
    if (k + 2 <= count) {  /* ladder: ymm pass, 2 complex */
        const double *twp = tw_re + (k / 4) * (size_t)32 + 2 * (k % 4);
        const __m256d _t1c0_y = _mm256_loadu_pd(&twp[0]);
        const __m256d _t1s0_y = _mm256_loadu_pd(&twp[8]);
        const __m256d _wc1_y = _mm256_fnmadd_pd(_t1s0_y, _wgs0_y, _mm256_mul_pd(_t1c0_y, _wgc0_y));
        const __m256d _ws1_y = _mm256_fmadd_pd(_t1c0_y, _wgs0_y, _mm256_mul_pd(_t1s0_y, _wgc0_y));
        const __m256d _t1c1_y = _mm256_loadu_pd(&twp[16]);
        const __m256d _t1s1_y = _mm256_loadu_pd(&twp[24]);
        const __m256d _wc3_y = _mm256_fnmadd_pd(_t1s1_y, _wgs1_y, _mm256_mul_pd(_t1c1_y, _wgc1_y));
        const __m256d _ws3_y = _mm256_fmadd_pd(_t1c1_y, _wgs1_y, _mm256_mul_pd(_t1s1_y, _wgc1_y));
        const __m256d _wc2_y = _mm256_fmadd_pd(_ws1_y, _ws3_y, _mm256_mul_pd(_wc1_y, _wc3_y));
        const __m256d _ws2_y = _mm256_fnmadd_pd(_ws1_y, _wc3_y, _mm256_mul_pd(_wc1_y, _ws3_y));
        const __m256d _wc4_y = _mm256_fnmadd_pd(_ws1_y, _ws3_y, _mm256_mul_pd(_wc1_y, _wc3_y));
        const __m256d _ws4_y = _mm256_fmadd_pd(_wc1_y, _ws3_y, _mm256_mul_pd(_ws1_y, _wc3_y));
        /* gen2/log3: 2 bases = T1[pair] x T2, 2 legs derived */
        const __m256d z0 = _mm256_loadu2_m128d(&zin[2*((size_t)0*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)0*Ls + (size_t)k*Gs)]);
        const __m256d z1 = _mm256_loadu2_m128d(&zin[2*((size_t)1*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)1*Ls + (size_t)k*Gs)]);
        const __m256d z2 = ({ const size_t _dk = _d0 + (size_t)k*Gs, _dk1 = _d0 + ((size_t)k + 1)*Gs; const __m128d _c0 = (2*_dk < Ls) ? _mm_loadu_pd(&zin[2*((size_t)2*Ls + (size_t)k*Gs)]) : _mm_xor_pd(_mm_loadu_pd(zin_unused - 2*(_dk + (size_t)2*Ls)), _M_IM_n); const __m128d _c1 = (2*_dk1 < Ls) ? _mm_loadu_pd(&zin[2*((size_t)2*Ls + ((size_t)k + 1)*Gs)]) : _mm_xor_pd(_mm_loadu_pd(zin_unused - 2*(_dk1 + (size_t)2*Ls)), _M_IM_n); _mm256_insertf128_pd(_mm256_castpd128_pd256(_c0), _c1, 1); });
        const __m256d z3 = _mm256_xor_pd(_mm256_loadu2_m128d(zin_unused - 2*(_d0 + ((size_t)k + 1)*Gs + (size_t)3*Ls), zin_unused - 2*(_d0 + (size_t)k*Gs + (size_t)3*Ls)), _M_IM_y);
        const __m256d z4 = _mm256_xor_pd(_mm256_loadu2_m128d(zin_unused - 2*(_d0 + ((size_t)k + 1)*Gs + (size_t)4*Ls), zin_unused - 2*(_d0 + (size_t)k*Gs + (size_t)4*Ls)), _M_IM_y);
        const __m256d z9 = _mm256_sub_pd(z2, z3);
        const __m256d z6 = _mm256_add_pd(z2, z3);
        const __m256d z10 = _mm256_xor_pd(_mm256_permute_pd(z9, 0x5), _M_RE_y);
        const __m256d z5 = _mm256_add_pd(z1, z4);
        const __m256d z7 = _mm256_sub_pd(z1, z4);
        const __m256d z8 = _mm256_xor_pd(_mm256_permute_pd(z7, 0x5), _M_RE_y);
        const __m256d z13 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494745), z5, z0);
        const __m256d z18 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494734), z5, z0);
        const __m256d z14 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494734), z6, z13);
        const __m256d z15 = _mm256_fmadd_pd(_mm256_set1_pd(0.61803398874989501), z10, z8);
        const __m256d z19 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494723), z6, z18);
        const __m256d z20 = _mm256_fnmadd_pd(_mm256_set1_pd(0.6180339887498949), z8, z10);
        const __m256d z11 = _mm256_add_pd(z0, z5);
        const __m256d z12 = _mm256_add_pd(z11, z6);
        const __m256d z16 = _mm256_fnmadd_pd(_mm256_set1_pd(0.95105651629515353), z15, z14);
        const __m256d z26 = _mm256_fmadd_pd(_wc4_y, z16, _mm256_mul_pd(_ws4_y, _mm256_permute_pd(z16, 0x5)));
        const __m256d z17 = _mm256_fmadd_pd(_mm256_set1_pd(0.95105651629515353), z15, z14);
        const __m256d z23 = _mm256_fmadd_pd(_wc1_y, z17, _mm256_mul_pd(_ws1_y, _mm256_permute_pd(z17, 0x5)));
        const __m256d z21 = _mm256_fmadd_pd(_mm256_set1_pd(0.95105651629515364), z20, z19);
        const __m256d z25 = _mm256_fmadd_pd(_wc3_y, z21, _mm256_mul_pd(_ws3_y, _mm256_permute_pd(z21, 0x5)));
        const __m256d z22 = _mm256_fnmadd_pd(_mm256_set1_pd(0.95105651629515364), z20, z19);
        const __m256d z24 = _mm256_fmadd_pd(_wc2_y, z22, _mm256_mul_pd(_ws2_y, _mm256_permute_pd(z22, 0x5)));
        _mm256_storeu2_m128d(&zout[2*((size_t)0*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)0*OLs + (size_t)k*OGs)], z12);
        _mm256_storeu2_m128d(&zout[2*((size_t)1*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)1*OLs + (size_t)k*OGs)], z23);
        _mm256_storeu2_m128d(&zout[2*((size_t)2*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)2*OLs + (size_t)k*OGs)], z24);
        _mm256_storeu2_m128d(&zout[2*((size_t)3*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)3*OLs + (size_t)k*OGs)], z25);
        _mm256_storeu2_m128d(&zout[2*((size_t)4*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)4*OLs + (size_t)k*OGs)], z26);
        k += 2;
    }
    if (k < count) {  /* ladder: xmm pass, 1 complex */
        const double *twp = tw_re + (k / 4) * (size_t)32 + 2 * (k % 4);
        const __m128d _t1c0_n = _mm_loadu_pd(&twp[0]);
        const __m128d _t1s0_n = _mm_loadu_pd(&twp[8]);
        const __m128d _wc1_n = _mm_fnmadd_pd(_t1s0_n, _wgs0_n, _mm_mul_pd(_t1c0_n, _wgc0_n));
        const __m128d _ws1_n = _mm_fmadd_pd(_t1c0_n, _wgs0_n, _mm_mul_pd(_t1s0_n, _wgc0_n));
        const __m128d _t1c1_n = _mm_loadu_pd(&twp[16]);
        const __m128d _t1s1_n = _mm_loadu_pd(&twp[24]);
        const __m128d _wc3_n = _mm_fnmadd_pd(_t1s1_n, _wgs1_n, _mm_mul_pd(_t1c1_n, _wgc1_n));
        const __m128d _ws3_n = _mm_fmadd_pd(_t1c1_n, _wgs1_n, _mm_mul_pd(_t1s1_n, _wgc1_n));
        const __m128d _wc2_n = _mm_fmadd_pd(_ws1_n, _ws3_n, _mm_mul_pd(_wc1_n, _wc3_n));
        const __m128d _ws2_n = _mm_fnmadd_pd(_ws1_n, _wc3_n, _mm_mul_pd(_wc1_n, _ws3_n));
        const __m128d _wc4_n = _mm_fnmadd_pd(_ws1_n, _ws3_n, _mm_mul_pd(_wc1_n, _wc3_n));
        const __m128d _ws4_n = _mm_fmadd_pd(_wc1_n, _ws3_n, _mm_mul_pd(_ws1_n, _wc3_n));
        /* gen2/log3: 2 bases = T1[pair] x T2, 2 legs derived */
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)0*Ls + (size_t)k*Gs)]);
        const __m128d z1 = _mm_loadu_pd(&zin[2*((size_t)1*Ls + (size_t)k*Gs)]);
        const __m128d z2 = ((2*(_d0 + (size_t)k*Gs) < Ls) ? _mm_loadu_pd(&zin[2*((size_t)2*Ls + (size_t)k*Gs)]) : _mm_xor_pd(_mm_loadu_pd(zin_unused - 2*(_d0 + (size_t)k*Gs + (size_t)2*Ls)), _M_IM_n));
        const __m128d z3 = _mm_xor_pd(_mm_loadu_pd(zin_unused - 2*(_d0 + (size_t)k*Gs + (size_t)3*Ls)), _M_IM_n);
        const __m128d z4 = _mm_xor_pd(_mm_loadu_pd(zin_unused - 2*(_d0 + (size_t)k*Gs + (size_t)4*Ls)), _M_IM_n);
        const __m128d z9 = _mm_sub_pd(z2, z3);
        const __m128d z6 = _mm_add_pd(z2, z3);
        const __m128d z10 = _mm_xor_pd(_mm_permute_pd(z9, 0x1), _M_RE_n);
        const __m128d z5 = _mm_add_pd(z1, z4);
        const __m128d z7 = _mm_sub_pd(z1, z4);
        const __m128d z8 = _mm_xor_pd(_mm_permute_pd(z7, 0x1), _M_RE_n);
        const __m128d z13 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494745), z5, z0);
        const __m128d z18 = _mm_fnmadd_pd(_mm_set1_pd(0.80901699437494734), z5, z0);
        const __m128d z14 = _mm_fnmadd_pd(_mm_set1_pd(0.80901699437494734), z6, z13);
        const __m128d z15 = _mm_fmadd_pd(_mm_set1_pd(0.61803398874989501), z10, z8);
        const __m128d z19 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494723), z6, z18);
        const __m128d z20 = _mm_fnmadd_pd(_mm_set1_pd(0.6180339887498949), z8, z10);
        const __m128d z11 = _mm_add_pd(z0, z5);
        const __m128d z12 = _mm_add_pd(z11, z6);
        const __m128d z16 = _mm_fnmadd_pd(_mm_set1_pd(0.95105651629515353), z15, z14);
        const __m128d z26 = _mm_fmadd_pd(_wc4_n, z16, _mm_mul_pd(_ws4_n, _mm_permute_pd(z16, 0x1)));
        const __m128d z17 = _mm_fmadd_pd(_mm_set1_pd(0.95105651629515353), z15, z14);
        const __m128d z23 = _mm_fmadd_pd(_wc1_n, z17, _mm_mul_pd(_ws1_n, _mm_permute_pd(z17, 0x1)));
        const __m128d z21 = _mm_fmadd_pd(_mm_set1_pd(0.95105651629515364), z20, z19);
        const __m128d z25 = _mm_fmadd_pd(_wc3_n, z21, _mm_mul_pd(_ws3_n, _mm_permute_pd(z21, 0x1)));
        const __m128d z22 = _mm_fnmadd_pd(_mm_set1_pd(0.95105651629515364), z20, z19);
        const __m128d z24 = _mm_fmadd_pd(_wc2_n, z22, _mm_mul_pd(_ws2_n, _mm_permute_pd(z22, 0x1)));
        _mm_storeu_pd(&zout[2*((size_t)0*OLs + (size_t)k*OGs)], z12);
        _mm_storeu_pd(&zout[2*((size_t)1*OLs + (size_t)k*OGs)], z23);
        _mm_storeu_pd(&zout[2*((size_t)2*OLs + (size_t)k*OGs)], z24);
        _mm_storeu_pd(&zout[2*((size_t)3*OLs + (size_t)k*OGs)], z25);
        _mm_storeu_pd(&zout[2*((size_t)4*OLs + (size_t)k*OGs)], z26);
    }
}

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix5_z_t2csght_bwd_avx512(
    const double *            zin,
    const double *            zin_unused,
    double       *            zout,
    double       *            zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    /* t2csght: the transposed group loop reading the HALF SPECTRUM: zin = the caller's spectrum, zin_unused = obase (its natural bases, scaled, stride count), zout_unused = its mirror base (in + 2N); Ls / OLs = the leg stride and column pitch there; the blocks go out in block order (a last stage: one column per block, leg stride 1, column pitch R). Gs = groups; one call per stage. */
    const size_t *obase = (const size_t *)zin_unused;
    for (size_t g = 0; g < Gs; g++)   /* a last stage: one column per block */
        _t2csght5_body(zin + 2 * obase[g * count], zout_unused,
                        zout + 2 * (g * count * 5), zin,
                        tw_re, tw_im + 32 * g, Ls, OLs, 1, 5, count);
}
