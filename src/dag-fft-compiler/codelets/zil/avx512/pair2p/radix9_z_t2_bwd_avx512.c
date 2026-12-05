/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix9_z_t2_bwd_avx512 - a 9-point backward DFT with twiddles.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns k: the backward DFT of the 9 legs zin[2*(l*Ls + k)] is taken, and
 *   then output p, for p = 1..8, is multiplied by its twiddle. Output p of column k goes to
 *   zout[2*(p*OLs + k)]. The backward DFT is not normalized.
 *   tw_re is a stream of twiddle records, one set for each group of 4 columns: for each leg 1..8
 *   one record of 16 values, the cosines of the columns, each twice, and then their sines with
 *   alternating sign, [c c ..][-s +s ..]. A set is 128 values, and the kernel reads the set of
 *   its group of columns. A twiddle costs one fused multiply-add and one swap of the real and the
 *   imaginary parts. The caller passes the conjugated table: the conjugation is in the table, not
 *   in the kernel. tw_im is not used.
 *   Any count of at least 1. The main loop takes 4 columns for each iteration; what it leaves:
 *   three columns in one masked 512-bit pass; otherwise two in one 256-bit pass, and then one in
 *   a 128-bit pass.
 *   The odd transform is taken in passes. Pass 1 forms the sums and the differences of the pairs
 *   of legs l and 9 - l, stores output 0, and parks the pairs in the array S[] on the stack. The
 *   later passes each take a block of 6 pairs of outputs p and 9 - p and read the parked values
 *   back. So the kernel holds about 12 values at once, where a body of one pass opens the sums of
 *   all 9 outputs together.
 *
 * Figures, one iteration of the main loop: 4 columns
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             48: 20 add/sub, 8 mul, 16 fused multiply-add, 4 sign flips
 *   shuffles               12
 *   loads / stores         28 / 18, and 8 broadcasts of a scalar
 *   values alive at once   10 at most, in the order written
 *   stack, GCC 16.2 -O3    2 stores, 2 reads (whole function, widest registers, S[] included)
 *
 * Made by
 *   gen_radix.exe 9 --cil-t2 --cil-bwd --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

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
static const __m512d _ZW20_c = { 0.64278760968653925, 0.64278760968653925, 0.64278760968653925, 0.64278760968653925, 0.64278760968653925, 0.64278760968653925, 0.64278760968653925, 0.64278760968653925 };
static const __m512d _ZW20_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m512d _ZW21_c = { 0.98480775301220802, 0.98480775301220802, 0.98480775301220802, 0.98480775301220802, 0.98480775301220802, 0.98480775301220802, 0.98480775301220802, 0.98480775301220802 };
static const __m512d _ZW21_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m512d _ZW22_c = { 0.34202014332566888, 0.34202014332566888, 0.34202014332566888, 0.34202014332566888, 0.34202014332566888, 0.34202014332566888, 0.34202014332566888, 0.34202014332566888 };
static const __m512d _ZW22_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m512d _ZW23_c = { 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871 };
static const __m512d _ZW23_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m512d _ZW24_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW24_s = { -0.98480775301220802, 0.98480775301220802, -0.98480775301220802, 0.98480775301220802, -0.98480775301220802, 0.98480775301220802, -0.98480775301220802, 0.98480775301220802 };
static const __m512d _ZW25_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW25_s = { -0.34202014332566888, 0.34202014332566888, -0.34202014332566888, 0.34202014332566888, -0.34202014332566888, 0.34202014332566888, -0.34202014332566888, 0.34202014332566888 };
static const __m512d _ZW26_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW26_s = { -0.64278760968653958, 0.64278760968653958, -0.64278760968653958, 0.64278760968653958, -0.64278760968653958, 0.64278760968653958, -0.64278760968653958, 0.64278760968653958 };
static const __m512d _ZW27_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW27_s = { -0.86602540378443871, 0.86602540378443871, -0.86602540378443871, 0.86602540378443871, -0.86602540378443871, 0.86602540378443871, -0.86602540378443871, 0.86602540378443871 };
static const __m512d _ZW28_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW28_s = { -0.86602540378443837, 0.86602540378443837, -0.86602540378443837, 0.86602540378443837, -0.86602540378443837, 0.86602540378443837, -0.86602540378443837, 0.86602540378443837 };
static const __m512d _ZW29_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW29_s = { -0.98480775301220813, 0.98480775301220813, -0.98480775301220813, 0.98480775301220813, -0.98480775301220813, 0.98480775301220813, -0.98480775301220813, 0.98480775301220813 };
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

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix9_z_t2_bwd_avx512(
    const double * __restrict__ zin,
    const double * __restrict__ zin_unused,
    double       * __restrict__ zout,
    double       * __restrict__ zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im; (void)Gs; (void)OGs;
    double S[72];  /* half-DFT spill: function-scope, L1-hot across iterations */
    size_t k = 0;
    for (; k + 4 <= count; k += 4) {
        const double *twp = tw_re + (k / 4) * (size_t)128;
        { /* ODD PASS 1: legs -> X[0], pairs -> S[0..8] */
        const __m512d z0 = _mm512_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m512d z1 = _mm512_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m512d z2 = _mm512_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m512d z3 = _mm512_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m512d z4 = _mm512_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m512d z5 = _mm512_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m512d z6 = _mm512_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m512d z7 = _mm512_loadu_pd(&zin[2*((size_t)7*Ls + k)]);
        const __m512d z8 = _mm512_loadu_pd(&zin[2*((size_t)8*Ls + k)]);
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
        _mm512_storeu_pd(&zout[2*((size_t)0*OLs + k)], z24);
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
        const __m512d oa0 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[0]), a0, _mm512_mul_pd(_mm512_loadu_pd(&twp[8]), _mm512_permute_pd(a0, 0x55)));
        _mm512_storeu_pd(&zout[2*((size_t)1*OLs + k)], oa0);
        const __m512d ob0 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[112]), b0, _mm512_mul_pd(_mm512_loadu_pd(&twp[120]), _mm512_permute_pd(b0, 0x55)));
        _mm512_storeu_pd(&zout[2*((size_t)8*OLs + k)], ob0);
        const __m512d a1 = _mm512_add_pd(p1, q1);
        const __m512d b1 = _mm512_sub_pd(p1, q1);
        const __m512d oa1 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[16]), a1, _mm512_mul_pd(_mm512_loadu_pd(&twp[24]), _mm512_permute_pd(a1, 0x55)));
        _mm512_storeu_pd(&zout[2*((size_t)2*OLs + k)], oa1);
        const __m512d ob1 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[96]), b1, _mm512_mul_pd(_mm512_loadu_pd(&twp[104]), _mm512_permute_pd(b1, 0x55)));
        _mm512_storeu_pd(&zout[2*((size_t)7*OLs + k)], ob1);
        const __m512d a2 = _mm512_add_pd(p2, q2);
        const __m512d b2 = _mm512_sub_pd(p2, q2);
        const __m512d oa2 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[32]), a2, _mm512_mul_pd(_mm512_loadu_pd(&twp[40]), _mm512_permute_pd(a2, 0x55)));
        _mm512_storeu_pd(&zout[2*((size_t)3*OLs + k)], oa2);
        const __m512d ob2 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[80]), b2, _mm512_mul_pd(_mm512_loadu_pd(&twp[88]), _mm512_permute_pd(b2, 0x55)));
        _mm512_storeu_pd(&zout[2*((size_t)6*OLs + k)], ob2);
        const __m512d a3 = _mm512_add_pd(p3, q3);
        const __m512d b3 = _mm512_sub_pd(p3, q3);
        const __m512d oa3 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[48]), a3, _mm512_mul_pd(_mm512_loadu_pd(&twp[56]), _mm512_permute_pd(a3, 0x55)));
        _mm512_storeu_pd(&zout[2*((size_t)4*OLs + k)], oa3);
        const __m512d ob3 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[64]), b3, _mm512_mul_pd(_mm512_loadu_pd(&twp[72]), _mm512_permute_pd(b3, 0x55)));
        _mm512_storeu_pd(&zout[2*((size_t)5*OLs + k)], ob3);
        }
    }
    if (count - k == 3) {  /* 3 leftover complex: ONE k-masked zmm pass (policy.h L10) */
        const __mmask8 _tm = (__mmask8)((1u << (2u * (unsigned)(count - k))) - 1u);
        const double *twp = tw_re + (k / 4) * (size_t)128;
        const __m512d z0 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)0*Ls + k)]);
        const __m512d z1 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)1*Ls + k)]);
        const __m512d z2 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)2*Ls + k)]);
        const __m512d z3 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)3*Ls + k)]);
        const __m512d z4 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)4*Ls + k)]);
        const __m512d z5 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)5*Ls + k)]);
        const __m512d z6 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)6*Ls + k)]);
        const __m512d z7 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)7*Ls + k)]);
        const __m512d z8 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)8*Ls + k)]);
        const __m512d z19 = _mm512_sub_pd(z4, z5);
        const __m512d z12 = _mm512_add_pd(z4, z5);
        const __m512d z17 = _mm512_sub_pd(z3, z6);
        const __m512d z11 = _mm512_add_pd(z3, z6);
        const __m512d z15 = _mm512_sub_pd(z2, z7);
        const __m512d z10 = _mm512_add_pd(z2, z7);
        const __m512d z13 = _mm512_sub_pd(z1, z8);
        const __m512d z9 = _mm512_add_pd(z1, z8);
        const __m512d z14 = _mm512_xor_pd(_mm512_permute_pd(z13, 0x55), _M_RE);
        const __m512d z25 = _mm512_fmadd_pd(_mm512_set1_pd(0.76604444311897801), z9, z0);
        const __m512d z26 = _mm512_mul_pd(_ZW20_c, z14);
        const __m512d z35 = _mm512_fmadd_pd(_mm512_set1_pd(0.17364817766693041), z9, z0);
        const __m512d z36 = _mm512_mul_pd(_ZW21_c, z14);
        const __m512d z45 = _mm512_fnmadd_pd(_mm512_set1_pd(0.49999999999999978), z9, z0);
        const __m512d z54 = _mm512_fnmadd_pd(_mm512_set1_pd(0.93969262078590832), z9, z0);
        const __m512d z55 = _mm512_mul_pd(_ZW22_c, z14);
        const __m512d z46 = _mm512_mul_pd(_ZW23_c, z14);
        const __m512d z27 = _mm512_fmadd_pd(_mm512_set1_pd(0.17364817766693041), z10, z25);
        const __m512d z28 = _mm512_fmadd_pd(_ZW24_s, _mm512_permute_pd(z15, 0x55), z26);
        const __m512d z37 = _mm512_fnmadd_pd(_mm512_set1_pd(0.93969262078590832), z10, z35);
        const __m512d z38 = _mm512_fmadd_pd(_ZW25_s, _mm512_permute_pd(z15, 0x55), z36);
        const __m512d z47 = _mm512_fnmadd_pd(_mm512_set1_pd(0.50000000000000044), z10, z45);
        const __m512d z56 = _mm512_fmadd_pd(_mm512_set1_pd(0.76604444311897779), z10, z54);
        const __m512d z57 = _mm512_fnmadd_pd(_ZW26_s, _mm512_permute_pd(z15, 0x55), z55);
        const __m512d z21 = _mm512_add_pd(z0, z9);
        const __m512d z29 = _mm512_fnmadd_pd(_mm512_set1_pd(0.49999999999999978), z11, z27);
        const __m512d z30 = _mm512_fmadd_pd(_ZW27_s, _mm512_permute_pd(z17, 0x55), z28);
        const __m512d z39 = _mm512_fnmadd_pd(_mm512_set1_pd(0.50000000000000044), z11, z37);
        const __m512d z40 = _mm512_fnmadd_pd(_ZW28_s, _mm512_permute_pd(z17, 0x55), z38);
        const __m512d z48 = _mm512_fnmadd_pd(_ZW28_s, _mm512_permute_pd(z15, 0x55), z46);
        const __m512d z49 = _mm512_add_pd(z47, z11);
        const __m512d z58 = _mm512_fnmadd_pd(_mm512_set1_pd(0.49999999999999978), z11, z56);
        const __m512d z59 = _mm512_fmadd_pd(_ZW27_s, _mm512_permute_pd(z17, 0x55), z57);
        const __m512d z22 = _mm512_add_pd(z21, z10);
        const __m512d z31 = _mm512_fnmadd_pd(_mm512_set1_pd(0.93969262078590832), z12, z29);
        const __m512d z32 = _mm512_fmadd_pd(_ZW25_s, _mm512_permute_pd(z19, 0x55), z30);
        const __m512d z41 = _mm512_fmadd_pd(_mm512_set1_pd(0.76604444311897779), z12, z39);
        const __m512d z42 = _mm512_fnmadd_pd(_ZW26_s, _mm512_permute_pd(z19, 0x55), z40);
        const __m512d z50 = _mm512_fnmadd_pd(_mm512_set1_pd(0.49999999999999978), z12, z49);
        const __m512d z51 = _mm512_fmadd_pd(_ZW27_s, _mm512_permute_pd(z19, 0x55), z48);
        const __m512d z60 = _mm512_fmadd_pd(_mm512_set1_pd(0.17364817766692997), z12, z58);
        const __m512d z61 = _mm512_fnmadd_pd(_ZW29_s, _mm512_permute_pd(z19, 0x55), z59);
        const __m512d z23 = _mm512_add_pd(z22, z11);
        const __m512d z24 = _mm512_add_pd(z23, z12);
        const __m512d z33 = _mm512_sub_pd(z31, z32);
        const __m512d z71 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(_tm, &twp[112]), z33, _mm512_mul_pd(_mm512_maskz_loadu_pd(_tm, &twp[120]), _mm512_permute_pd(z33, 0x55)));
        const __m512d z34 = _mm512_add_pd(z31, z32);
        const __m512d z64 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(_tm, &twp[0]), z34, _mm512_mul_pd(_mm512_maskz_loadu_pd(_tm, &twp[8]), _mm512_permute_pd(z34, 0x55)));
        const __m512d z43 = _mm512_sub_pd(z41, z42);
        const __m512d z70 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(_tm, &twp[96]), z43, _mm512_mul_pd(_mm512_maskz_loadu_pd(_tm, &twp[104]), _mm512_permute_pd(z43, 0x55)));
        const __m512d z44 = _mm512_add_pd(z41, z42);
        const __m512d z65 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(_tm, &twp[16]), z44, _mm512_mul_pd(_mm512_maskz_loadu_pd(_tm, &twp[24]), _mm512_permute_pd(z44, 0x55)));
        const __m512d z52 = _mm512_sub_pd(z50, z51);
        const __m512d z69 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(_tm, &twp[80]), z52, _mm512_mul_pd(_mm512_maskz_loadu_pd(_tm, &twp[88]), _mm512_permute_pd(z52, 0x55)));
        const __m512d z53 = _mm512_add_pd(z50, z51);
        const __m512d z66 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(_tm, &twp[32]), z53, _mm512_mul_pd(_mm512_maskz_loadu_pd(_tm, &twp[40]), _mm512_permute_pd(z53, 0x55)));
        const __m512d z62 = _mm512_sub_pd(z60, z61);
        const __m512d z68 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(_tm, &twp[64]), z62, _mm512_mul_pd(_mm512_maskz_loadu_pd(_tm, &twp[72]), _mm512_permute_pd(z62, 0x55)));
        const __m512d z63 = _mm512_add_pd(z60, z61);
        const __m512d z67 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(_tm, &twp[48]), z63, _mm512_mul_pd(_mm512_maskz_loadu_pd(_tm, &twp[56]), _mm512_permute_pd(z63, 0x55)));
        _mm512_mask_storeu_pd(&zout[2*((size_t)0*OLs + k)], _tm, z24);
        _mm512_mask_storeu_pd(&zout[2*((size_t)1*OLs + k)], _tm, z64);
        _mm512_mask_storeu_pd(&zout[2*((size_t)2*OLs + k)], _tm, z65);
        _mm512_mask_storeu_pd(&zout[2*((size_t)3*OLs + k)], _tm, z66);
        _mm512_mask_storeu_pd(&zout[2*((size_t)4*OLs + k)], _tm, z67);
        _mm512_mask_storeu_pd(&zout[2*((size_t)5*OLs + k)], _tm, z68);
        _mm512_mask_storeu_pd(&zout[2*((size_t)6*OLs + k)], _tm, z69);
        _mm512_mask_storeu_pd(&zout[2*((size_t)7*OLs + k)], _tm, z70);
        _mm512_mask_storeu_pd(&zout[2*((size_t)8*OLs + k)], _tm, z71);
        k = count;
    }
    if (k + 2 <= count) {  /* ladder: ymm pass, 2 complex */
        const double *twp = tw_re + (k / 4) * (size_t)128 + 2 * (k % 4);
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m256d z2 = _mm256_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m256d z3 = _mm256_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m256d z4 = _mm256_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m256d z5 = _mm256_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m256d z6 = _mm256_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m256d z7 = _mm256_loadu_pd(&zin[2*((size_t)7*Ls + k)]);
        const __m256d z8 = _mm256_loadu_pd(&zin[2*((size_t)8*Ls + k)]);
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
        const __m256d z71 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[112]), z33, _mm256_mul_pd(_mm256_loadu_pd(&twp[120]), _mm256_permute_pd(z33, 0x5)));
        const __m256d z34 = _mm256_add_pd(z31, z32);
        const __m256d z64 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[0]), z34, _mm256_mul_pd(_mm256_loadu_pd(&twp[8]), _mm256_permute_pd(z34, 0x5)));
        const __m256d z43 = _mm256_sub_pd(z41, z42);
        const __m256d z70 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[96]), z43, _mm256_mul_pd(_mm256_loadu_pd(&twp[104]), _mm256_permute_pd(z43, 0x5)));
        const __m256d z44 = _mm256_add_pd(z41, z42);
        const __m256d z65 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[16]), z44, _mm256_mul_pd(_mm256_loadu_pd(&twp[24]), _mm256_permute_pd(z44, 0x5)));
        const __m256d z52 = _mm256_sub_pd(z50, z51);
        const __m256d z69 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[80]), z52, _mm256_mul_pd(_mm256_loadu_pd(&twp[88]), _mm256_permute_pd(z52, 0x5)));
        const __m256d z53 = _mm256_add_pd(z50, z51);
        const __m256d z66 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[32]), z53, _mm256_mul_pd(_mm256_loadu_pd(&twp[40]), _mm256_permute_pd(z53, 0x5)));
        const __m256d z62 = _mm256_sub_pd(z60, z61);
        const __m256d z68 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[64]), z62, _mm256_mul_pd(_mm256_loadu_pd(&twp[72]), _mm256_permute_pd(z62, 0x5)));
        const __m256d z63 = _mm256_add_pd(z60, z61);
        const __m256d z67 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[48]), z63, _mm256_mul_pd(_mm256_loadu_pd(&twp[56]), _mm256_permute_pd(z63, 0x5)));
        _mm256_storeu_pd(&zout[2*((size_t)0*OLs + k)], z24);
        _mm256_storeu_pd(&zout[2*((size_t)1*OLs + k)], z64);
        _mm256_storeu_pd(&zout[2*((size_t)2*OLs + k)], z65);
        _mm256_storeu_pd(&zout[2*((size_t)3*OLs + k)], z66);
        _mm256_storeu_pd(&zout[2*((size_t)4*OLs + k)], z67);
        _mm256_storeu_pd(&zout[2*((size_t)5*OLs + k)], z68);
        _mm256_storeu_pd(&zout[2*((size_t)6*OLs + k)], z69);
        _mm256_storeu_pd(&zout[2*((size_t)7*OLs + k)], z70);
        _mm256_storeu_pd(&zout[2*((size_t)8*OLs + k)], z71);
        k += 2;
    }
    if (k < count) {  /* ladder: xmm pass, 1 complex */
        const double *twp = tw_re + (k / 4) * (size_t)128 + 2 * (k % 4);
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m128d z1 = _mm_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m128d z2 = _mm_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m128d z3 = _mm_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m128d z4 = _mm_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m128d z5 = _mm_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m128d z6 = _mm_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m128d z7 = _mm_loadu_pd(&zin[2*((size_t)7*Ls + k)]);
        const __m128d z8 = _mm_loadu_pd(&zin[2*((size_t)8*Ls + k)]);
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
        const __m128d z71 = _mm_fmadd_pd(_mm_loadu_pd(&twp[112]), z33, _mm_mul_pd(_mm_loadu_pd(&twp[120]), _mm_permute_pd(z33, 0x1)));
        const __m128d z34 = _mm_add_pd(z31, z32);
        const __m128d z64 = _mm_fmadd_pd(_mm_loadu_pd(&twp[0]), z34, _mm_mul_pd(_mm_loadu_pd(&twp[8]), _mm_permute_pd(z34, 0x1)));
        const __m128d z43 = _mm_sub_pd(z41, z42);
        const __m128d z70 = _mm_fmadd_pd(_mm_loadu_pd(&twp[96]), z43, _mm_mul_pd(_mm_loadu_pd(&twp[104]), _mm_permute_pd(z43, 0x1)));
        const __m128d z44 = _mm_add_pd(z41, z42);
        const __m128d z65 = _mm_fmadd_pd(_mm_loadu_pd(&twp[16]), z44, _mm_mul_pd(_mm_loadu_pd(&twp[24]), _mm_permute_pd(z44, 0x1)));
        const __m128d z52 = _mm_sub_pd(z50, z51);
        const __m128d z69 = _mm_fmadd_pd(_mm_loadu_pd(&twp[80]), z52, _mm_mul_pd(_mm_loadu_pd(&twp[88]), _mm_permute_pd(z52, 0x1)));
        const __m128d z53 = _mm_add_pd(z50, z51);
        const __m128d z66 = _mm_fmadd_pd(_mm_loadu_pd(&twp[32]), z53, _mm_mul_pd(_mm_loadu_pd(&twp[40]), _mm_permute_pd(z53, 0x1)));
        const __m128d z62 = _mm_sub_pd(z60, z61);
        const __m128d z68 = _mm_fmadd_pd(_mm_loadu_pd(&twp[64]), z62, _mm_mul_pd(_mm_loadu_pd(&twp[72]), _mm_permute_pd(z62, 0x1)));
        const __m128d z63 = _mm_add_pd(z60, z61);
        const __m128d z67 = _mm_fmadd_pd(_mm_loadu_pd(&twp[48]), z63, _mm_mul_pd(_mm_loadu_pd(&twp[56]), _mm_permute_pd(z63, 0x1)));
        _mm_storeu_pd(&zout[2*((size_t)0*OLs + k)], z24);
        _mm_storeu_pd(&zout[2*((size_t)1*OLs + k)], z64);
        _mm_storeu_pd(&zout[2*((size_t)2*OLs + k)], z65);
        _mm_storeu_pd(&zout[2*((size_t)3*OLs + k)], z66);
        _mm_storeu_pd(&zout[2*((size_t)4*OLs + k)], z67);
        _mm_storeu_pd(&zout[2*((size_t)5*OLs + k)], z68);
        _mm_storeu_pd(&zout[2*((size_t)6*OLs + k)], z69);
        _mm_storeu_pd(&zout[2*((size_t)7*OLs + k)], z70);
        _mm_storeu_pd(&zout[2*((size_t)8*OLs + k)], z71);
    }
}
