/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix9_z_t2csght_bwd_avx512 - a 9-point backward DFT with twiddles that the kernel generates,
 * on columns that stand a stride apart, for all the groups of a stage in one call, at the edge of
 * a half spectrum.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns k: the backward DFT of the 9 legs zin[2*(l*Ls + k*Gs)] is taken,
 *   and then output p, for p = 1..8, is multiplied by its twiddle. Output p of column k goes to
 *   zout[2*(p*OLs + k*OGs)]. A column is one block of a stage of the flat chain: the columns
 *   stand Gs apart in the input and OGs apart in the output. The backward DFT is not normalized.
 *   The twiddles are generated from two tables. tw_re, for the stage: for each group of 4
 *   columns, one record for each base twiddle of the radix (3 of them), with the step of the
 *   twiddle from column to column raised to the base. tw_im, for the call: the twiddle of the
 *   first column raised to each base. The kernel forms a base twiddle as the product of the two,
 *   and the twiddles of the other legs from the bases. A record is 16 values: the cosines of the
 *   columns, each twice, then their sines with alternating sign.
 *   The exported function runs a whole stage in one call: Gs groups of `count` columns. Group g
 *   reads its columns from zin + 2*g*count*9*Ls and writes them at zout + 2*obase[g*count], where
 *   obase is a table of positions that is passed as the second argument; its part of tw_im starts
 *   48*g values in. All this is repeated for the Ls positions inside a block. This is the first
 *   backward stage of a real transform: the loads read the half spectrum, and an input of the
 *   other half is the conjugate of its mirror, which the fourth argument locates.
 *   Any count of at least 1. The main loop takes 4 columns for each iteration; what it leaves:
 *   two columns in one 256-bit pass, and then one in a 128-bit pass.
 *   The odd transform is taken in passes. Pass 1 forms the sums and the differences of the pairs
 *   of legs l and 9 - l, stores output 0, and parks the pairs in the array S[] on the stack. The
 *   later passes each take a block of 6 pairs of outputs p and 9 - p and read the parked values
 *   back. So the kernel holds about 12 values at once, where a body of one pass opens the sums of
 *   all 9 outputs together.
 *
 * Figures, one iteration of the main loop: 4 columns
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             88: 20 add/sub, 24 mul, 32 fused multiply-add, 12 sign flips
 *   shuffles               32
 *   loads / stores         33 / 27, and 8 broadcasts of a scalar
 *   values alive at once   26 at most, in the order written
 *   stack, GCC 16.2 -O3    10 stores, 8 reads (whole function, widest registers, S[] included)
 *
 * Made by
 *   gen_radix.exe 9 --cil-t2csght --cil-bwd --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m512d _M_IM = { 0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0 };  /* conj at the mirror */
static const __m128d _M_IM_n = { 0.0, -0.0 };  /* tail twin */
static const __m256d _M_IM_y = { 0.0, -0.0, 0.0, -0.0 };  /* conj at the mirror, ymm tail twin */
static const __m512d _M_RE = { -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0 };  /* negate re lanes: x*(+i) */
static const __m128d _M_RE_n = { -0.0, 0.0 };  /* tail twin */
static const __m256d _M_RE_y = { -0.0, 0.0, -0.0, 0.0 };  /* ymm tail twin */
static const __m256d _ZW0_c = { 0.64278760968653925, 0.64278760968653925, 0.64278760968653925, 0.64278760968653925 };
static const __m256d _ZW0_s = { -0, 0, -0, 0 };
static const __m256d _ZW1_c = { 0.98480775301220802, 0.98480775301220802, 0.98480775301220802, 0.98480775301220802 };
static const __m256d _ZW1_s = { -0, 0, -0, 0 };
static const __m128d _ZW10_c = { 0.64278760968653925, 0.64278760968653925 };
static const __m128d _ZW10_s = { -0, 0 };
static const __m128d _ZW11_c = { 0.98480775301220802, 0.98480775301220802 };
static const __m128d _ZW11_s = { -0, 0 };
static const __m128d _ZW12_c = { 0.34202014332566888, 0.34202014332566888 };
static const __m128d _ZW12_s = { -0, 0 };
static const __m128d _ZW13_c = { 0.86602540378443871, 0.86602540378443871 };
static const __m128d _ZW13_s = { -0, 0 };
static const __m128d _ZW14_c = { 1, 1 };
static const __m128d _ZW14_s = { -0.98480775301220802, 0.98480775301220802 };
static const __m128d _ZW15_c = { 1, 1 };
static const __m128d _ZW15_s = { -0.34202014332566888, 0.34202014332566888 };
static const __m128d _ZW16_c = { 1, 1 };
static const __m128d _ZW16_s = { -0.64278760968653958, 0.64278760968653958 };
static const __m128d _ZW17_c = { 1, 1 };
static const __m128d _ZW17_s = { -0.86602540378443871, 0.86602540378443871 };
static const __m128d _ZW18_c = { 1, 1 };
static const __m128d _ZW18_s = { -0.86602540378443837, 0.86602540378443837 };
static const __m128d _ZW19_c = { 1, 1 };
static const __m128d _ZW19_s = { -0.98480775301220813, 0.98480775301220813 };
static const __m256d _ZW2_c = { 0.34202014332566888, 0.34202014332566888, 0.34202014332566888, 0.34202014332566888 };
static const __m256d _ZW2_s = { -0, 0, -0, 0 };
static const __m256d _ZW3_c = { 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871 };
static const __m256d _ZW3_s = { -0, 0, -0, 0 };
static const __m256d _ZW4_c = { 1, 1, 1, 1 };
static const __m256d _ZW4_s = { -0.98480775301220802, 0.98480775301220802, -0.98480775301220802, 0.98480775301220802 };
static const __m256d _ZW5_c = { 1, 1, 1, 1 };
static const __m256d _ZW5_s = { -0.34202014332566888, 0.34202014332566888, -0.34202014332566888, 0.34202014332566888 };
static const __m256d _ZW6_c = { 1, 1, 1, 1 };
static const __m256d _ZW6_s = { -0.64278760968653958, 0.64278760968653958, -0.64278760968653958, 0.64278760968653958 };
static const __m256d _ZW7_c = { 1, 1, 1, 1 };
static const __m256d _ZW7_s = { -0.86602540378443871, 0.86602540378443871, -0.86602540378443871, 0.86602540378443871 };
static const __m256d _ZW8_c = { 1, 1, 1, 1 };
static const __m256d _ZW8_s = { -0.86602540378443837, 0.86602540378443837, -0.86602540378443837, 0.86602540378443837 };
static const __m256d _ZW9_c = { 1, 1, 1, 1 };
static const __m256d _ZW9_s = { -0.98480775301220813, 0.98480775301220813, -0.98480775301220813, 0.98480775301220813 };
/* odd blocked: the weights of output m (row m-1) at term i (column i), cos / sin of 2*pi*((i+1)*m mod 9)/9 */
static const double _ODDC_9[4][4] = {
  { 0.76604444311897801, 0.17364817766693041, -0.49999999999999978, -0.93969262078590832 },
  { 0.17364817766693041, -0.93969262078590832, -0.50000000000000044, 0.76604444311897779 },
  { -0.49999999999999978, -0.50000000000000044, 1, -0.49999999999999978 },
  { -0.93969262078590832, 0.76604444311897779, -0.49999999999999978, 0.17364817766692997 }
};
static const double _ODDS_9[4][4] = {
  { 0.64278760968653925, 0.98480775301220802, 0.86602540378443871, 0.34202014332566888 },
  { 0.98480775301220802, 0.34202014332566888, -0.86602540378443837, -0.64278760968653958 },
  { 0.86602540378443871, -0.86602540378443837, 0, 0.86602540378443871 },
  { 0.34202014332566888, -0.64278760968653958, 0.86602540378443871, -0.98480775301220813 }
};

static __attribute__((always_inline)) inline void _t2csght9_body(
    const double * __restrict__ zin,
    const double * __restrict__ zin_unused,
    double       * __restrict__ zout,
    double       * __restrict__ zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im; (void)Gs; (void)OGs;
    const size_t _d0 = (size_t)(zin - zout_unused) / 2;   /* this column's place in the half spectrum */
    double S[72];  /* half-DFT spill: function-scope, L1-hot across iterations */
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
        const __m512d _wc8 = _mm512_fnmadd_pd(_t1s2, _wgs2, _mm512_mul_pd(_t1c2, _wgc2));
        const __m512d _ws8 = _mm512_fmadd_pd(_t1c2, _wgs2, _mm512_mul_pd(_t1s2, _wgc2));
        const __m512d _wc2 = _mm512_fmadd_pd(_ws1, _ws3, _mm512_mul_pd(_wc1, _wc3));
        const __m512d _ws2 = _mm512_fnmadd_pd(_ws1, _wc3, _mm512_mul_pd(_wc1, _ws3));
        const __m512d _wc4 = _mm512_fnmadd_pd(_ws1, _ws3, _mm512_mul_pd(_wc1, _wc3));
        const __m512d _ws4 = _mm512_fmadd_pd(_wc1, _ws3, _mm512_mul_pd(_ws1, _wc3));
        const __m512d _wc5 = _mm512_fmadd_pd(_ws3, _ws8, _mm512_mul_pd(_wc3, _wc8));
        const __m512d _ws5 = _mm512_fnmadd_pd(_ws3, _wc8, _mm512_mul_pd(_wc3, _ws8));
        const __m512d _wc6 = _mm512_fmadd_pd(_ws2, _ws8, _mm512_mul_pd(_wc2, _wc8));
        const __m512d _ws6 = _mm512_fnmadd_pd(_ws2, _wc8, _mm512_mul_pd(_wc2, _ws8));
        const __m512d _wc7 = _mm512_fmadd_pd(_ws1, _ws8, _mm512_mul_pd(_wc1, _wc8));
        const __m512d _ws7 = _mm512_fnmadd_pd(_ws1, _wc8, _mm512_mul_pd(_wc1, _ws8));
        /* gen2/log3: 3 bases = T1[pair] x T2, 5 legs derived */
        { /* ODD PASS 1: legs -> X[0], pairs -> S[0..8] */
        const __m512d z0 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(&zin[2*((size_t)0*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)0*Ls + (size_t)k*Gs)])), _mm256_loadu2_m128d(&zin[2*((size_t)0*Ls + ((size_t)k + 3)*Gs)], &zin[2*((size_t)0*Ls + ((size_t)k + 2)*Gs)]), 1);
        const __m512d z1 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(&zin[2*((size_t)1*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)1*Ls + (size_t)k*Gs)])), _mm256_loadu2_m128d(&zin[2*((size_t)1*Ls + ((size_t)k + 3)*Gs)], &zin[2*((size_t)1*Ls + ((size_t)k + 2)*Gs)]), 1);
        const __m512d z2 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(&zin[2*((size_t)2*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)2*Ls + (size_t)k*Gs)])), _mm256_loadu2_m128d(&zin[2*((size_t)2*Ls + ((size_t)k + 3)*Gs)], &zin[2*((size_t)2*Ls + ((size_t)k + 2)*Gs)]), 1);
        const __m512d z3 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(&zin[2*((size_t)3*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)3*Ls + (size_t)k*Gs)])), _mm256_loadu2_m128d(&zin[2*((size_t)3*Ls + ((size_t)k + 3)*Gs)], &zin[2*((size_t)3*Ls + ((size_t)k + 2)*Gs)]), 1);
        const __m512d z4 = ({ const size_t _dk0 = _d0 + ((size_t)k + 0)*Gs; const __m128d _c0 = (2*_dk0 < Ls) ? _mm_loadu_pd(&zin[2*((size_t)4*Ls + ((size_t)k + 0)*Gs)]) : _mm_xor_pd(_mm_loadu_pd(zin_unused - 2*(_dk0 + (size_t)4*Ls)), _M_IM_n); const size_t _dk1 = _d0 + ((size_t)k + 1)*Gs; const __m128d _c1 = (2*_dk1 < Ls) ? _mm_loadu_pd(&zin[2*((size_t)4*Ls + ((size_t)k + 1)*Gs)]) : _mm_xor_pd(_mm_loadu_pd(zin_unused - 2*(_dk1 + (size_t)4*Ls)), _M_IM_n); const size_t _dk2 = _d0 + ((size_t)k + 2)*Gs; const __m128d _c2 = (2*_dk2 < Ls) ? _mm_loadu_pd(&zin[2*((size_t)4*Ls + ((size_t)k + 2)*Gs)]) : _mm_xor_pd(_mm_loadu_pd(zin_unused - 2*(_dk2 + (size_t)4*Ls)), _M_IM_n); const size_t _dk3 = _d0 + ((size_t)k + 3)*Gs; const __m128d _c3 = (2*_dk3 < Ls) ? _mm_loadu_pd(&zin[2*((size_t)4*Ls + ((size_t)k + 3)*Gs)]) : _mm_xor_pd(_mm_loadu_pd(zin_unused - 2*(_dk3 + (size_t)4*Ls)), _M_IM_n); _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_insertf128_pd(_mm256_castpd128_pd256(_c0), _c1, 1)), _mm256_insertf128_pd(_mm256_castpd128_pd256(_c2), _c3, 1), 1); });
        const __m512d z5 = _mm512_xor_pd(_mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(zin_unused - 2*(_d0 + ((size_t)k + 1)*Gs + (size_t)5*Ls), zin_unused - 2*(_d0 + ((size_t)k + 0)*Gs + (size_t)5*Ls))), _mm256_loadu2_m128d(zin_unused - 2*(_d0 + ((size_t)k + 3)*Gs + (size_t)5*Ls), zin_unused - 2*(_d0 + ((size_t)k + 2)*Gs + (size_t)5*Ls)), 1), _M_IM);
        const __m512d z6 = _mm512_xor_pd(_mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(zin_unused - 2*(_d0 + ((size_t)k + 1)*Gs + (size_t)6*Ls), zin_unused - 2*(_d0 + ((size_t)k + 0)*Gs + (size_t)6*Ls))), _mm256_loadu2_m128d(zin_unused - 2*(_d0 + ((size_t)k + 3)*Gs + (size_t)6*Ls), zin_unused - 2*(_d0 + ((size_t)k + 2)*Gs + (size_t)6*Ls)), 1), _M_IM);
        const __m512d z7 = _mm512_xor_pd(_mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(zin_unused - 2*(_d0 + ((size_t)k + 1)*Gs + (size_t)7*Ls), zin_unused - 2*(_d0 + ((size_t)k + 0)*Gs + (size_t)7*Ls))), _mm256_loadu2_m128d(zin_unused - 2*(_d0 + ((size_t)k + 3)*Gs + (size_t)7*Ls), zin_unused - 2*(_d0 + ((size_t)k + 2)*Gs + (size_t)7*Ls)), 1), _M_IM);
        const __m512d z8 = _mm512_xor_pd(_mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(zin_unused - 2*(_d0 + ((size_t)k + 1)*Gs + (size_t)8*Ls), zin_unused - 2*(_d0 + ((size_t)k + 0)*Gs + (size_t)8*Ls))), _mm256_loadu2_m128d(zin_unused - 2*(_d0 + ((size_t)k + 3)*Gs + (size_t)8*Ls), zin_unused - 2*(_d0 + ((size_t)k + 2)*Gs + (size_t)8*Ls)), 1), _M_IM);
        const __m512d z19 = _mm512_sub_pd(z4, z5);
        const __m512d z20 = _mm512_xor_pd(_mm512_permute_pd(z19, 0x55), _M_RE);
        const __m512d z12 = _mm512_add_pd(z4, z5);
        const __m512d z17 = _mm512_sub_pd(z3, z6);
        const __m512d z18 = _mm512_xor_pd(_mm512_permute_pd(z17, 0x55), _M_RE);
        const __m512d z11 = _mm512_add_pd(z3, z6);
        const __m512d z15 = _mm512_sub_pd(z2, z7);
        const __m512d z16 = _mm512_xor_pd(_mm512_permute_pd(z15, 0x55), _M_RE);
        const __m512d z10 = _mm512_add_pd(z2, z7);
        const __m512d z13 = _mm512_sub_pd(z1, z8);
        const __m512d z14 = _mm512_xor_pd(_mm512_permute_pd(z13, 0x55), _M_RE);
        const __m512d z9 = _mm512_add_pd(z1, z8);
        const __m512d z21 = _mm512_add_pd(z0, z9);
        const __m512d z22 = _mm512_add_pd(z21, z10);
        const __m512d z23 = _mm512_add_pd(z22, z11);
        const __m512d z24 = _mm512_add_pd(z23, z12);
        { const __m512d _cv = z24; _mm256_storeu2_m128d(&zout[2*((size_t)0*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)0*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)0*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)0*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        _mm512_storeu_pd(&S[0], z0);
        _mm512_storeu_pd(&S[8], z9);
        _mm512_storeu_pd(&S[16], z10);
        _mm512_storeu_pd(&S[24], z11);
        _mm512_storeu_pd(&S[32], z12);
        _mm512_storeu_pd(&S[40], z14);
        _mm512_storeu_pd(&S[48], z16);
        _mm512_storeu_pd(&S[56], z18);
        _mm512_storeu_pd(&S[64], z20);
        }
        { /* ODD PASS 2: output pairs m = 1..4, term loop over S[] */
        const __m512d x0 = _mm512_loadu_pd(&S[0]);
        __m512d p0 = x0;
        __m512d q0 = _mm512_set1_pd(0.0);
        __m512d p1 = x0;
        __m512d q1 = _mm512_set1_pd(0.0);
        __m512d p2 = x0;
        __m512d q2 = _mm512_set1_pd(0.0);
        __m512d p3 = x0;
        __m512d q3 = _mm512_set1_pd(0.0);
        for (int i = 0; i < 4; i++) {
            const __m512d sv = _mm512_loadu_pd(&S[8 * (1 + i)]);
            const __m512d rv = _mm512_loadu_pd(&S[8 * (5 + i)]);
            p0 = _mm512_fmadd_pd(_mm512_set1_pd(_ODDC_9[0][i]), sv, p0);
            q0 = _mm512_fmadd_pd(_mm512_set1_pd(_ODDS_9[0][i]), rv, q0);
            p1 = _mm512_fmadd_pd(_mm512_set1_pd(_ODDC_9[1][i]), sv, p1);
            q1 = _mm512_fmadd_pd(_mm512_set1_pd(_ODDS_9[1][i]), rv, q1);
            p2 = _mm512_fmadd_pd(_mm512_set1_pd(_ODDC_9[2][i]), sv, p2);
            q2 = _mm512_fmadd_pd(_mm512_set1_pd(_ODDS_9[2][i]), rv, q2);
            p3 = _mm512_fmadd_pd(_mm512_set1_pd(_ODDC_9[3][i]), sv, p3);
            q3 = _mm512_fmadd_pd(_mm512_set1_pd(_ODDS_9[3][i]), rv, q3);
        }
        const __m512d a0 = _mm512_add_pd(p0, q0);
        const __m512d b0 = _mm512_sub_pd(p0, q0);
        const __m512d oa0 = _mm512_fmadd_pd(_wc1, a0, _mm512_mul_pd(_ws1, _mm512_permute_pd(a0, 0x55)));
        { const __m512d _cv = oa0; _mm256_storeu2_m128d(&zout[2*((size_t)1*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)1*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)1*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)1*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        const __m512d ob0 = _mm512_fmadd_pd(_wc8, b0, _mm512_mul_pd(_ws8, _mm512_permute_pd(b0, 0x55)));
        { const __m512d _cv = ob0; _mm256_storeu2_m128d(&zout[2*((size_t)8*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)8*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)8*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)8*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        const __m512d a1 = _mm512_add_pd(p1, q1);
        const __m512d b1 = _mm512_sub_pd(p1, q1);
        const __m512d oa1 = _mm512_fmadd_pd(_wc2, a1, _mm512_mul_pd(_ws2, _mm512_permute_pd(a1, 0x55)));
        { const __m512d _cv = oa1; _mm256_storeu2_m128d(&zout[2*((size_t)2*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)2*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)2*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)2*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        const __m512d ob1 = _mm512_fmadd_pd(_wc7, b1, _mm512_mul_pd(_ws7, _mm512_permute_pd(b1, 0x55)));
        { const __m512d _cv = ob1; _mm256_storeu2_m128d(&zout[2*((size_t)7*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)7*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)7*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)7*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        const __m512d a2 = _mm512_add_pd(p2, q2);
        const __m512d b2 = _mm512_sub_pd(p2, q2);
        const __m512d oa2 = _mm512_fmadd_pd(_wc3, a2, _mm512_mul_pd(_ws3, _mm512_permute_pd(a2, 0x55)));
        { const __m512d _cv = oa2; _mm256_storeu2_m128d(&zout[2*((size_t)3*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)3*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)3*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)3*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        const __m512d ob2 = _mm512_fmadd_pd(_wc6, b2, _mm512_mul_pd(_ws6, _mm512_permute_pd(b2, 0x55)));
        { const __m512d _cv = ob2; _mm256_storeu2_m128d(&zout[2*((size_t)6*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)6*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)6*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)6*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        const __m512d a3 = _mm512_add_pd(p3, q3);
        const __m512d b3 = _mm512_sub_pd(p3, q3);
        const __m512d oa3 = _mm512_fmadd_pd(_wc4, a3, _mm512_mul_pd(_ws4, _mm512_permute_pd(a3, 0x55)));
        { const __m512d _cv = oa3; _mm256_storeu2_m128d(&zout[2*((size_t)4*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)4*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)4*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)4*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        const __m512d ob3 = _mm512_fmadd_pd(_wc5, b3, _mm512_mul_pd(_ws5, _mm512_permute_pd(b3, 0x55)));
        { const __m512d _cv = ob3; _mm256_storeu2_m128d(&zout[2*((size_t)5*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)5*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)5*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)5*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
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
        const __m256d _wc8_y = _mm256_fnmadd_pd(_t1s2_y, _wgs2_y, _mm256_mul_pd(_t1c2_y, _wgc2_y));
        const __m256d _ws8_y = _mm256_fmadd_pd(_t1c2_y, _wgs2_y, _mm256_mul_pd(_t1s2_y, _wgc2_y));
        const __m256d _wc2_y = _mm256_fmadd_pd(_ws1_y, _ws3_y, _mm256_mul_pd(_wc1_y, _wc3_y));
        const __m256d _ws2_y = _mm256_fnmadd_pd(_ws1_y, _wc3_y, _mm256_mul_pd(_wc1_y, _ws3_y));
        const __m256d _wc4_y = _mm256_fnmadd_pd(_ws1_y, _ws3_y, _mm256_mul_pd(_wc1_y, _wc3_y));
        const __m256d _ws4_y = _mm256_fmadd_pd(_wc1_y, _ws3_y, _mm256_mul_pd(_ws1_y, _wc3_y));
        const __m256d _wc5_y = _mm256_fmadd_pd(_ws3_y, _ws8_y, _mm256_mul_pd(_wc3_y, _wc8_y));
        const __m256d _ws5_y = _mm256_fnmadd_pd(_ws3_y, _wc8_y, _mm256_mul_pd(_wc3_y, _ws8_y));
        const __m256d _wc6_y = _mm256_fmadd_pd(_ws2_y, _ws8_y, _mm256_mul_pd(_wc2_y, _wc8_y));
        const __m256d _ws6_y = _mm256_fnmadd_pd(_ws2_y, _wc8_y, _mm256_mul_pd(_wc2_y, _ws8_y));
        const __m256d _wc7_y = _mm256_fmadd_pd(_ws1_y, _ws8_y, _mm256_mul_pd(_wc1_y, _wc8_y));
        const __m256d _ws7_y = _mm256_fnmadd_pd(_ws1_y, _wc8_y, _mm256_mul_pd(_wc1_y, _ws8_y));
        /* gen2/log3: 3 bases = T1[pair] x T2, 5 legs derived */
        const __m256d z0 = _mm256_loadu2_m128d(&zin[2*((size_t)0*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)0*Ls + (size_t)k*Gs)]);
        const __m256d z1 = _mm256_loadu2_m128d(&zin[2*((size_t)1*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)1*Ls + (size_t)k*Gs)]);
        const __m256d z2 = _mm256_loadu2_m128d(&zin[2*((size_t)2*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)2*Ls + (size_t)k*Gs)]);
        const __m256d z3 = _mm256_loadu2_m128d(&zin[2*((size_t)3*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)3*Ls + (size_t)k*Gs)]);
        const __m256d z4 = ({ const size_t _dk = _d0 + (size_t)k*Gs, _dk1 = _d0 + ((size_t)k + 1)*Gs; const __m128d _c0 = (2*_dk < Ls) ? _mm_loadu_pd(&zin[2*((size_t)4*Ls + (size_t)k*Gs)]) : _mm_xor_pd(_mm_loadu_pd(zin_unused - 2*(_dk + (size_t)4*Ls)), _M_IM_n); const __m128d _c1 = (2*_dk1 < Ls) ? _mm_loadu_pd(&zin[2*((size_t)4*Ls + ((size_t)k + 1)*Gs)]) : _mm_xor_pd(_mm_loadu_pd(zin_unused - 2*(_dk1 + (size_t)4*Ls)), _M_IM_n); _mm256_insertf128_pd(_mm256_castpd128_pd256(_c0), _c1, 1); });
        const __m256d z5 = _mm256_xor_pd(_mm256_loadu2_m128d(zin_unused - 2*(_d0 + ((size_t)k + 1)*Gs + (size_t)5*Ls), zin_unused - 2*(_d0 + (size_t)k*Gs + (size_t)5*Ls)), _M_IM_y);
        const __m256d z6 = _mm256_xor_pd(_mm256_loadu2_m128d(zin_unused - 2*(_d0 + ((size_t)k + 1)*Gs + (size_t)6*Ls), zin_unused - 2*(_d0 + (size_t)k*Gs + (size_t)6*Ls)), _M_IM_y);
        const __m256d z7 = _mm256_xor_pd(_mm256_loadu2_m128d(zin_unused - 2*(_d0 + ((size_t)k + 1)*Gs + (size_t)7*Ls), zin_unused - 2*(_d0 + (size_t)k*Gs + (size_t)7*Ls)), _M_IM_y);
        const __m256d z8 = _mm256_xor_pd(_mm256_loadu2_m128d(zin_unused - 2*(_d0 + ((size_t)k + 1)*Gs + (size_t)8*Ls), zin_unused - 2*(_d0 + (size_t)k*Gs + (size_t)8*Ls)), _M_IM_y);
        const __m256d z19 = _mm256_sub_pd(z4, z5);
        const __m256d z12 = _mm256_add_pd(z4, z5);
        const __m256d z17 = _mm256_sub_pd(z3, z6);
        const __m256d z11 = _mm256_add_pd(z3, z6);
        const __m256d z15 = _mm256_sub_pd(z2, z7);
        const __m256d z10 = _mm256_add_pd(z2, z7);
        const __m256d z13 = _mm256_sub_pd(z1, z8);
        const __m256d z9 = _mm256_add_pd(z1, z8);
        const __m256d z14 = _mm256_xor_pd(_mm256_permute_pd(z13, 0x5), _M_RE_y);
        const __m256d z25 = _mm256_fmadd_pd(_mm256_set1_pd(0.76604444311897801), z9, z0);
        const __m256d z26 = _mm256_mul_pd(_ZW0_c, z14);
        const __m256d z35 = _mm256_fmadd_pd(_mm256_set1_pd(0.17364817766693041), z9, z0);
        const __m256d z36 = _mm256_mul_pd(_ZW1_c, z14);
        const __m256d z45 = _mm256_fnmadd_pd(_mm256_set1_pd(0.49999999999999978), z9, z0);
        const __m256d z54 = _mm256_fnmadd_pd(_mm256_set1_pd(0.93969262078590832), z9, z0);
        const __m256d z55 = _mm256_mul_pd(_ZW2_c, z14);
        const __m256d z46 = _mm256_mul_pd(_ZW3_c, z14);
        const __m256d z27 = _mm256_fmadd_pd(_mm256_set1_pd(0.17364817766693041), z10, z25);
        const __m256d z28 = _mm256_fmadd_pd(_ZW4_s, _mm256_permute_pd(z15, 0x5), z26);
        const __m256d z37 = _mm256_fnmadd_pd(_mm256_set1_pd(0.93969262078590832), z10, z35);
        const __m256d z38 = _mm256_fmadd_pd(_ZW5_s, _mm256_permute_pd(z15, 0x5), z36);
        const __m256d z47 = _mm256_fnmadd_pd(_mm256_set1_pd(0.50000000000000044), z10, z45);
        const __m256d z56 = _mm256_fmadd_pd(_mm256_set1_pd(0.76604444311897779), z10, z54);
        const __m256d z57 = _mm256_fnmadd_pd(_ZW6_s, _mm256_permute_pd(z15, 0x5), z55);
        const __m256d z21 = _mm256_add_pd(z0, z9);
        const __m256d z29 = _mm256_fnmadd_pd(_mm256_set1_pd(0.49999999999999978), z11, z27);
        const __m256d z30 = _mm256_fmadd_pd(_ZW7_s, _mm256_permute_pd(z17, 0x5), z28);
        const __m256d z39 = _mm256_fnmadd_pd(_mm256_set1_pd(0.50000000000000044), z11, z37);
        const __m256d z40 = _mm256_fnmadd_pd(_ZW8_s, _mm256_permute_pd(z17, 0x5), z38);
        const __m256d z48 = _mm256_fnmadd_pd(_ZW8_s, _mm256_permute_pd(z15, 0x5), z46);
        const __m256d z49 = _mm256_add_pd(z47, z11);
        const __m256d z58 = _mm256_fnmadd_pd(_mm256_set1_pd(0.49999999999999978), z11, z56);
        const __m256d z59 = _mm256_fmadd_pd(_ZW7_s, _mm256_permute_pd(z17, 0x5), z57);
        const __m256d z22 = _mm256_add_pd(z21, z10);
        const __m256d z31 = _mm256_fnmadd_pd(_mm256_set1_pd(0.93969262078590832), z12, z29);
        const __m256d z32 = _mm256_fmadd_pd(_ZW5_s, _mm256_permute_pd(z19, 0x5), z30);
        const __m256d z41 = _mm256_fmadd_pd(_mm256_set1_pd(0.76604444311897779), z12, z39);
        const __m256d z42 = _mm256_fnmadd_pd(_ZW6_s, _mm256_permute_pd(z19, 0x5), z40);
        const __m256d z50 = _mm256_fnmadd_pd(_mm256_set1_pd(0.49999999999999978), z12, z49);
        const __m256d z51 = _mm256_fmadd_pd(_ZW7_s, _mm256_permute_pd(z19, 0x5), z48);
        const __m256d z60 = _mm256_fmadd_pd(_mm256_set1_pd(0.17364817766692997), z12, z58);
        const __m256d z61 = _mm256_fnmadd_pd(_ZW9_s, _mm256_permute_pd(z19, 0x5), z59);
        const __m256d z23 = _mm256_add_pd(z22, z11);
        const __m256d z24 = _mm256_add_pd(z23, z12);
        const __m256d z33 = _mm256_sub_pd(z31, z32);
        const __m256d z71 = _mm256_fmadd_pd(_wc8_y, z33, _mm256_mul_pd(_ws8_y, _mm256_permute_pd(z33, 0x5)));
        const __m256d z34 = _mm256_add_pd(z31, z32);
        const __m256d z64 = _mm256_fmadd_pd(_wc1_y, z34, _mm256_mul_pd(_ws1_y, _mm256_permute_pd(z34, 0x5)));
        const __m256d z43 = _mm256_sub_pd(z41, z42);
        const __m256d z70 = _mm256_fmadd_pd(_wc7_y, z43, _mm256_mul_pd(_ws7_y, _mm256_permute_pd(z43, 0x5)));
        const __m256d z44 = _mm256_add_pd(z41, z42);
        const __m256d z65 = _mm256_fmadd_pd(_wc2_y, z44, _mm256_mul_pd(_ws2_y, _mm256_permute_pd(z44, 0x5)));
        const __m256d z52 = _mm256_sub_pd(z50, z51);
        const __m256d z69 = _mm256_fmadd_pd(_wc6_y, z52, _mm256_mul_pd(_ws6_y, _mm256_permute_pd(z52, 0x5)));
        const __m256d z53 = _mm256_add_pd(z50, z51);
        const __m256d z66 = _mm256_fmadd_pd(_wc3_y, z53, _mm256_mul_pd(_ws3_y, _mm256_permute_pd(z53, 0x5)));
        const __m256d z62 = _mm256_sub_pd(z60, z61);
        const __m256d z68 = _mm256_fmadd_pd(_wc5_y, z62, _mm256_mul_pd(_ws5_y, _mm256_permute_pd(z62, 0x5)));
        const __m256d z63 = _mm256_add_pd(z60, z61);
        const __m256d z67 = _mm256_fmadd_pd(_wc4_y, z63, _mm256_mul_pd(_ws4_y, _mm256_permute_pd(z63, 0x5)));
        _mm256_storeu2_m128d(&zout[2*((size_t)0*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)0*OLs + (size_t)k*OGs)], z24);
        _mm256_storeu2_m128d(&zout[2*((size_t)1*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)1*OLs + (size_t)k*OGs)], z64);
        _mm256_storeu2_m128d(&zout[2*((size_t)2*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)2*OLs + (size_t)k*OGs)], z65);
        _mm256_storeu2_m128d(&zout[2*((size_t)3*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)3*OLs + (size_t)k*OGs)], z66);
        _mm256_storeu2_m128d(&zout[2*((size_t)4*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)4*OLs + (size_t)k*OGs)], z67);
        _mm256_storeu2_m128d(&zout[2*((size_t)5*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)5*OLs + (size_t)k*OGs)], z68);
        _mm256_storeu2_m128d(&zout[2*((size_t)6*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)6*OLs + (size_t)k*OGs)], z69);
        _mm256_storeu2_m128d(&zout[2*((size_t)7*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)7*OLs + (size_t)k*OGs)], z70);
        _mm256_storeu2_m128d(&zout[2*((size_t)8*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)8*OLs + (size_t)k*OGs)], z71);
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
        const __m128d _wc8_n = _mm_fnmadd_pd(_t1s2_n, _wgs2_n, _mm_mul_pd(_t1c2_n, _wgc2_n));
        const __m128d _ws8_n = _mm_fmadd_pd(_t1c2_n, _wgs2_n, _mm_mul_pd(_t1s2_n, _wgc2_n));
        const __m128d _wc2_n = _mm_fmadd_pd(_ws1_n, _ws3_n, _mm_mul_pd(_wc1_n, _wc3_n));
        const __m128d _ws2_n = _mm_fnmadd_pd(_ws1_n, _wc3_n, _mm_mul_pd(_wc1_n, _ws3_n));
        const __m128d _wc4_n = _mm_fnmadd_pd(_ws1_n, _ws3_n, _mm_mul_pd(_wc1_n, _wc3_n));
        const __m128d _ws4_n = _mm_fmadd_pd(_wc1_n, _ws3_n, _mm_mul_pd(_ws1_n, _wc3_n));
        const __m128d _wc5_n = _mm_fmadd_pd(_ws3_n, _ws8_n, _mm_mul_pd(_wc3_n, _wc8_n));
        const __m128d _ws5_n = _mm_fnmadd_pd(_ws3_n, _wc8_n, _mm_mul_pd(_wc3_n, _ws8_n));
        const __m128d _wc6_n = _mm_fmadd_pd(_ws2_n, _ws8_n, _mm_mul_pd(_wc2_n, _wc8_n));
        const __m128d _ws6_n = _mm_fnmadd_pd(_ws2_n, _wc8_n, _mm_mul_pd(_wc2_n, _ws8_n));
        const __m128d _wc7_n = _mm_fmadd_pd(_ws1_n, _ws8_n, _mm_mul_pd(_wc1_n, _wc8_n));
        const __m128d _ws7_n = _mm_fnmadd_pd(_ws1_n, _wc8_n, _mm_mul_pd(_wc1_n, _ws8_n));
        /* gen2/log3: 3 bases = T1[pair] x T2, 5 legs derived */
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)0*Ls + (size_t)k*Gs)]);
        const __m128d z1 = _mm_loadu_pd(&zin[2*((size_t)1*Ls + (size_t)k*Gs)]);
        const __m128d z2 = _mm_loadu_pd(&zin[2*((size_t)2*Ls + (size_t)k*Gs)]);
        const __m128d z3 = _mm_loadu_pd(&zin[2*((size_t)3*Ls + (size_t)k*Gs)]);
        const __m128d z4 = ((2*(_d0 + (size_t)k*Gs) < Ls) ? _mm_loadu_pd(&zin[2*((size_t)4*Ls + (size_t)k*Gs)]) : _mm_xor_pd(_mm_loadu_pd(zin_unused - 2*(_d0 + (size_t)k*Gs + (size_t)4*Ls)), _M_IM_n));
        const __m128d z5 = _mm_xor_pd(_mm_loadu_pd(zin_unused - 2*(_d0 + (size_t)k*Gs + (size_t)5*Ls)), _M_IM_n);
        const __m128d z6 = _mm_xor_pd(_mm_loadu_pd(zin_unused - 2*(_d0 + (size_t)k*Gs + (size_t)6*Ls)), _M_IM_n);
        const __m128d z7 = _mm_xor_pd(_mm_loadu_pd(zin_unused - 2*(_d0 + (size_t)k*Gs + (size_t)7*Ls)), _M_IM_n);
        const __m128d z8 = _mm_xor_pd(_mm_loadu_pd(zin_unused - 2*(_d0 + (size_t)k*Gs + (size_t)8*Ls)), _M_IM_n);
        const __m128d z19 = _mm_sub_pd(z4, z5);
        const __m128d z12 = _mm_add_pd(z4, z5);
        const __m128d z17 = _mm_sub_pd(z3, z6);
        const __m128d z11 = _mm_add_pd(z3, z6);
        const __m128d z15 = _mm_sub_pd(z2, z7);
        const __m128d z10 = _mm_add_pd(z2, z7);
        const __m128d z13 = _mm_sub_pd(z1, z8);
        const __m128d z9 = _mm_add_pd(z1, z8);
        const __m128d z14 = _mm_xor_pd(_mm_permute_pd(z13, 0x1), _M_RE_n);
        const __m128d z25 = _mm_fmadd_pd(_mm_set1_pd(0.76604444311897801), z9, z0);
        const __m128d z26 = _mm_mul_pd(_ZW10_c, z14);
        const __m128d z35 = _mm_fmadd_pd(_mm_set1_pd(0.17364817766693041), z9, z0);
        const __m128d z36 = _mm_mul_pd(_ZW11_c, z14);
        const __m128d z45 = _mm_fnmadd_pd(_mm_set1_pd(0.49999999999999978), z9, z0);
        const __m128d z54 = _mm_fnmadd_pd(_mm_set1_pd(0.93969262078590832), z9, z0);
        const __m128d z55 = _mm_mul_pd(_ZW12_c, z14);
        const __m128d z46 = _mm_mul_pd(_ZW13_c, z14);
        const __m128d z27 = _mm_fmadd_pd(_mm_set1_pd(0.17364817766693041), z10, z25);
        const __m128d z28 = _mm_fmadd_pd(_ZW14_s, _mm_permute_pd(z15, 0x1), z26);
        const __m128d z37 = _mm_fnmadd_pd(_mm_set1_pd(0.93969262078590832), z10, z35);
        const __m128d z38 = _mm_fmadd_pd(_ZW15_s, _mm_permute_pd(z15, 0x1), z36);
        const __m128d z47 = _mm_fnmadd_pd(_mm_set1_pd(0.50000000000000044), z10, z45);
        const __m128d z56 = _mm_fmadd_pd(_mm_set1_pd(0.76604444311897779), z10, z54);
        const __m128d z57 = _mm_fnmadd_pd(_ZW16_s, _mm_permute_pd(z15, 0x1), z55);
        const __m128d z21 = _mm_add_pd(z0, z9);
        const __m128d z29 = _mm_fnmadd_pd(_mm_set1_pd(0.49999999999999978), z11, z27);
        const __m128d z30 = _mm_fmadd_pd(_ZW17_s, _mm_permute_pd(z17, 0x1), z28);
        const __m128d z39 = _mm_fnmadd_pd(_mm_set1_pd(0.50000000000000044), z11, z37);
        const __m128d z40 = _mm_fnmadd_pd(_ZW18_s, _mm_permute_pd(z17, 0x1), z38);
        const __m128d z48 = _mm_fnmadd_pd(_ZW18_s, _mm_permute_pd(z15, 0x1), z46);
        const __m128d z49 = _mm_add_pd(z47, z11);
        const __m128d z58 = _mm_fnmadd_pd(_mm_set1_pd(0.49999999999999978), z11, z56);
        const __m128d z59 = _mm_fmadd_pd(_ZW17_s, _mm_permute_pd(z17, 0x1), z57);
        const __m128d z22 = _mm_add_pd(z21, z10);
        const __m128d z31 = _mm_fnmadd_pd(_mm_set1_pd(0.93969262078590832), z12, z29);
        const __m128d z32 = _mm_fmadd_pd(_ZW15_s, _mm_permute_pd(z19, 0x1), z30);
        const __m128d z41 = _mm_fmadd_pd(_mm_set1_pd(0.76604444311897779), z12, z39);
        const __m128d z42 = _mm_fnmadd_pd(_ZW16_s, _mm_permute_pd(z19, 0x1), z40);
        const __m128d z50 = _mm_fnmadd_pd(_mm_set1_pd(0.49999999999999978), z12, z49);
        const __m128d z51 = _mm_fmadd_pd(_ZW17_s, _mm_permute_pd(z19, 0x1), z48);
        const __m128d z60 = _mm_fmadd_pd(_mm_set1_pd(0.17364817766692997), z12, z58);
        const __m128d z61 = _mm_fnmadd_pd(_ZW19_s, _mm_permute_pd(z19, 0x1), z59);
        const __m128d z23 = _mm_add_pd(z22, z11);
        const __m128d z24 = _mm_add_pd(z23, z12);
        const __m128d z33 = _mm_sub_pd(z31, z32);
        const __m128d z71 = _mm_fmadd_pd(_wc8_n, z33, _mm_mul_pd(_ws8_n, _mm_permute_pd(z33, 0x1)));
        const __m128d z34 = _mm_add_pd(z31, z32);
        const __m128d z64 = _mm_fmadd_pd(_wc1_n, z34, _mm_mul_pd(_ws1_n, _mm_permute_pd(z34, 0x1)));
        const __m128d z43 = _mm_sub_pd(z41, z42);
        const __m128d z70 = _mm_fmadd_pd(_wc7_n, z43, _mm_mul_pd(_ws7_n, _mm_permute_pd(z43, 0x1)));
        const __m128d z44 = _mm_add_pd(z41, z42);
        const __m128d z65 = _mm_fmadd_pd(_wc2_n, z44, _mm_mul_pd(_ws2_n, _mm_permute_pd(z44, 0x1)));
        const __m128d z52 = _mm_sub_pd(z50, z51);
        const __m128d z69 = _mm_fmadd_pd(_wc6_n, z52, _mm_mul_pd(_ws6_n, _mm_permute_pd(z52, 0x1)));
        const __m128d z53 = _mm_add_pd(z50, z51);
        const __m128d z66 = _mm_fmadd_pd(_wc3_n, z53, _mm_mul_pd(_ws3_n, _mm_permute_pd(z53, 0x1)));
        const __m128d z62 = _mm_sub_pd(z60, z61);
        const __m128d z68 = _mm_fmadd_pd(_wc5_n, z62, _mm_mul_pd(_ws5_n, _mm_permute_pd(z62, 0x1)));
        const __m128d z63 = _mm_add_pd(z60, z61);
        const __m128d z67 = _mm_fmadd_pd(_wc4_n, z63, _mm_mul_pd(_ws4_n, _mm_permute_pd(z63, 0x1)));
        _mm_storeu_pd(&zout[2*((size_t)0*OLs + (size_t)k*OGs)], z24);
        _mm_storeu_pd(&zout[2*((size_t)1*OLs + (size_t)k*OGs)], z64);
        _mm_storeu_pd(&zout[2*((size_t)2*OLs + (size_t)k*OGs)], z65);
        _mm_storeu_pd(&zout[2*((size_t)3*OLs + (size_t)k*OGs)], z66);
        _mm_storeu_pd(&zout[2*((size_t)4*OLs + (size_t)k*OGs)], z67);
        _mm_storeu_pd(&zout[2*((size_t)5*OLs + (size_t)k*OGs)], z68);
        _mm_storeu_pd(&zout[2*((size_t)6*OLs + (size_t)k*OGs)], z69);
        _mm_storeu_pd(&zout[2*((size_t)7*OLs + (size_t)k*OGs)], z70);
        _mm_storeu_pd(&zout[2*((size_t)8*OLs + (size_t)k*OGs)], z71);
    }
}

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix9_z_t2csght_bwd_avx512(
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
        _t2csght9_body(zin + 2 * obase[g * count], zout_unused,
                        zout + 2 * (g * count * 9), zin,
                        tw_re, tw_im + 48 * g, Ls, OLs, 1, 9, count);
}
