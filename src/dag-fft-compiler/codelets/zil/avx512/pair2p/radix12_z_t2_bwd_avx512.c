/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix12_z_t2_bwd_avx512 - a 12-point backward DFT with twiddles.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns k: the backward DFT of the 12 legs zin[2*(l*Ls + k)] is taken,
 *   and then output p, for p = 1..11, is multiplied by its twiddle. Output p of column k goes to
 *   zout[2*(p*OLs + k)]. The backward DFT is not normalized.
 *   tw_re is a stream of twiddle records, one set for each group of 4 columns: for each leg 1..11
 *   one record of 16 values, the cosines of the columns, each twice, and then their sines with
 *   alternating sign, [c c ..][-s +s ..]. A set is 176 values, and the kernel reads the set of
 *   its group of columns. A twiddle costs one fused multiply-add and one swap of the real and the
 *   imaginary parts. The caller passes the conjugated table: the conjugation is in the table, not
 *   in the kernel. tw_im is not used.
 *   Any count of at least 1. The main loop takes 4 columns for each iteration; what it leaves:
 *   three columns in one masked 512-bit pass; otherwise two in one 256-bit pass, and then one in
 *   a 128-bit pass.
 *
 * Figures, one iteration of the main loop: 4 columns
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             94: 42 add/sub, 23 mul, 25 fused multiply-add, 4 sign flips
 *   shuffles               25
 *   loads / stores         34 / 12
 *   values alive at once   14 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 12 --cil-t2 --cil-bwd --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m512d _M_RE = { -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0 };  /* negate re lanes: x*(+i) */
static const __m128d _M_RE_n = { -0.0, 0.0 };  /* tail twin */
static const __m256d _M_RE_y = { -0.0, 0.0, -0.0, 0.0 };  /* ymm tail twin */
static const __m512d _ZW0_c = { 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871 };
static const __m512d _ZW0_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m512d _ZW1_c = { 0.50000000000000011, 0.50000000000000011, 0.50000000000000011, 0.50000000000000011, 0.50000000000000011, 0.50000000000000011, 0.50000000000000011, 0.50000000000000011 };
static const __m512d _ZW1_s = { -0.8660254037844386, 0.8660254037844386, -0.8660254037844386, 0.8660254037844386, -0.8660254037844386, 0.8660254037844386, -0.8660254037844386, 0.8660254037844386 };
static const __m256d _ZW10_c = { -0.86602540378443871, -0.86602540378443871, -0.86602540378443871, -0.86602540378443871 };
static const __m256d _ZW10_s = { -0.49999999999999994, 0.49999999999999994, -0.49999999999999994, 0.49999999999999994 };
static const __m256d _ZW11_c = { 1, 1, 1, 1 };
static const __m256d _ZW11_s = { -1, 1, -1, 1 };
static const __m128d _ZW12_c = { 0.86602540378443871, 0.86602540378443871 };
static const __m128d _ZW12_s = { -0, 0 };
static const __m128d _ZW13_c = { 0.50000000000000011, 0.50000000000000011 };
static const __m128d _ZW13_s = { -0.8660254037844386, 0.8660254037844386 };
static const __m128d _ZW14_c = { -0.49999999999999978, -0.49999999999999978 };
static const __m128d _ZW14_s = { -0.86602540378443871, 0.86602540378443871 };
static const __m128d _ZW15_c = { 0.86602540378443871, 0.86602540378443871 };
static const __m128d _ZW15_s = { -0.49999999999999994, 0.49999999999999994 };
static const __m128d _ZW16_c = { -0.86602540378443871, -0.86602540378443871 };
static const __m128d _ZW16_s = { -0.49999999999999994, 0.49999999999999994 };
static const __m128d _ZW17_c = { 1, 1 };
static const __m128d _ZW17_s = { -1, 1 };
static const __m512d _ZW2_c = { -0.49999999999999978, -0.49999999999999978, -0.49999999999999978, -0.49999999999999978, -0.49999999999999978, -0.49999999999999978, -0.49999999999999978, -0.49999999999999978 };
static const __m512d _ZW2_s = { -0.86602540378443871, 0.86602540378443871, -0.86602540378443871, 0.86602540378443871, -0.86602540378443871, 0.86602540378443871, -0.86602540378443871, 0.86602540378443871 };
static const __m512d _ZW3_c = { 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871 };
static const __m512d _ZW3_s = { -0.49999999999999994, 0.49999999999999994, -0.49999999999999994, 0.49999999999999994, -0.49999999999999994, 0.49999999999999994, -0.49999999999999994, 0.49999999999999994 };
static const __m512d _ZW4_c = { -0.86602540378443871, -0.86602540378443871, -0.86602540378443871, -0.86602540378443871, -0.86602540378443871, -0.86602540378443871, -0.86602540378443871, -0.86602540378443871 };
static const __m512d _ZW4_s = { -0.49999999999999994, 0.49999999999999994, -0.49999999999999994, 0.49999999999999994, -0.49999999999999994, 0.49999999999999994, -0.49999999999999994, 0.49999999999999994 };
static const __m512d _ZW5_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW5_s = { -1, 1, -1, 1, -1, 1, -1, 1 };
static const __m256d _ZW6_c = { 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871 };
static const __m256d _ZW6_s = { -0, 0, -0, 0 };
static const __m256d _ZW7_c = { 0.50000000000000011, 0.50000000000000011, 0.50000000000000011, 0.50000000000000011 };
static const __m256d _ZW7_s = { -0.8660254037844386, 0.8660254037844386, -0.8660254037844386, 0.8660254037844386 };
static const __m256d _ZW8_c = { -0.49999999999999978, -0.49999999999999978, -0.49999999999999978, -0.49999999999999978 };
static const __m256d _ZW8_s = { -0.86602540378443871, 0.86602540378443871, -0.86602540378443871, 0.86602540378443871 };
static const __m256d _ZW9_c = { 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871 };
static const __m256d _ZW9_s = { -0.49999999999999994, 0.49999999999999994, -0.49999999999999994, 0.49999999999999994 };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix12_z_t2_bwd_avx512(
    const double * __restrict__ zin,
    const double * __restrict__ zin_unused,
    double       * __restrict__ zout,
    double       * __restrict__ zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im; (void)Gs; (void)OGs;
    size_t k = 0;
    for (; k + 4 <= count; k += 4) {
        const double *twp = tw_re + (k / 4) * (size_t)176;
        const __m512d z0 = _mm512_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m512d z1 = _mm512_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m512d z2 = _mm512_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m512d z3 = _mm512_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m512d z4 = _mm512_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m512d z5 = _mm512_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m512d z6 = _mm512_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m512d z7 = _mm512_loadu_pd(&zin[2*((size_t)7*Ls + k)]);
        const __m512d z8 = _mm512_loadu_pd(&zin[2*((size_t)8*Ls + k)]);
        const __m512d z9 = _mm512_loadu_pd(&zin[2*((size_t)9*Ls + k)]);
        const __m512d z10 = _mm512_loadu_pd(&zin[2*((size_t)10*Ls + k)]);
        const __m512d z11 = _mm512_loadu_pd(&zin[2*((size_t)11*Ls + k)]);
        const __m512d z13 = _mm512_sub_pd(z4, z8);
        const __m512d z12 = _mm512_add_pd(z4, z8);
        const __m512d z14 = _mm512_xor_pd(_mm512_permute_pd(z13, 0x55), _M_RE);
        const __m512d z16 = _mm512_fnmadd_pd(_mm512_set1_pd(0.49999999999999978), z12, z0);
        const __m512d z17 = _mm512_mul_pd(_ZW0_c, z14);
        const __m512d z15 = _mm512_add_pd(z0, z12);
        const __m512d z18 = _mm512_sub_pd(z16, z17);
        const __m512d z19 = _mm512_add_pd(z16, z17);
        const __m512d z37 = _mm512_sub_pd(z5, z9);
        const __m512d z36 = _mm512_add_pd(z5, z9);
        const __m512d z38 = _mm512_xor_pd(_mm512_permute_pd(z37, 0x55), _M_RE);
        const __m512d z40 = _mm512_fnmadd_pd(_mm512_set1_pd(0.49999999999999978), z36, z1);
        const __m512d z41 = _mm512_mul_pd(_ZW0_c, z38);
        const __m512d z39 = _mm512_add_pd(z1, z36);
        const __m512d z42 = _mm512_sub_pd(z40, z41);
        const __m512d z43 = _mm512_add_pd(z40, z41);
        const __m512d z21 = _mm512_sub_pd(z6, z10);
        const __m512d z20 = _mm512_add_pd(z6, z10);
        const __m512d z22 = _mm512_xor_pd(_mm512_permute_pd(z21, 0x55), _M_RE);
        const __m512d z24 = _mm512_fnmadd_pd(_mm512_set1_pd(0.49999999999999978), z20, z2);
        const __m512d z25 = _mm512_mul_pd(_ZW0_c, z22);
        const __m512d z26 = _mm512_sub_pd(z24, z25);
        const __m512d z27 = _mm512_add_pd(z24, z25);
        const __m512d z23 = _mm512_add_pd(z2, z20);
        const __m512d z30 = _mm512_fmadd_pd(_ZW1_c, z27, _mm512_mul_pd(_ZW1_s, _mm512_permute_pd(z27, 0x55)));
        const __m512d z33 = _mm512_fmadd_pd(_ZW2_c, z26, _mm512_mul_pd(_ZW2_s, _mm512_permute_pd(z26, 0x55)));
        const __m512d z28 = _mm512_sub_pd(z15, z23);
        const __m512d z29 = _mm512_add_pd(z15, z23);
        const __m512d z31 = _mm512_sub_pd(z19, z30);
        const __m512d z32 = _mm512_add_pd(z19, z30);
        const __m512d z34 = _mm512_sub_pd(z18, z33);
        const __m512d z35 = _mm512_add_pd(z18, z33);
        const __m512d z45 = _mm512_sub_pd(z7, z11);
        const __m512d z44 = _mm512_add_pd(z7, z11);
        const __m512d z46 = _mm512_xor_pd(_mm512_permute_pd(z45, 0x55), _M_RE);
        const __m512d z48 = _mm512_fnmadd_pd(_mm512_set1_pd(0.49999999999999978), z44, z3);
        const __m512d z49 = _mm512_mul_pd(_ZW0_c, z46);
        const __m512d z50 = _mm512_sub_pd(z48, z49);
        const __m512d z51 = _mm512_add_pd(z48, z49);
        const __m512d z47 = _mm512_add_pd(z3, z44);
        const __m512d z54 = _mm512_fmadd_pd(_ZW1_c, z51, _mm512_mul_pd(_ZW1_s, _mm512_permute_pd(z51, 0x55)));
        const __m512d z57 = _mm512_fmadd_pd(_ZW2_c, z50, _mm512_mul_pd(_ZW2_s, _mm512_permute_pd(z50, 0x55)));
        const __m512d z52 = _mm512_sub_pd(z39, z47);
        const __m512d z55 = _mm512_sub_pd(z43, z54);
        const __m512d z56 = _mm512_add_pd(z43, z54);
        const __m512d z58 = _mm512_sub_pd(z42, z57);
        const __m512d z59 = _mm512_add_pd(z42, z57);
        const __m512d z53 = _mm512_add_pd(z39, z47);
        const __m512d z61 = _mm512_add_pd(z29, z53);
        const __m512d z62 = _mm512_fmadd_pd(_ZW3_c, z56, _mm512_mul_pd(_ZW3_s, _mm512_permute_pd(z56, 0x55)));
        const __m512d z65 = _mm512_fmadd_pd(_ZW1_c, z59, _mm512_mul_pd(_ZW1_s, _mm512_permute_pd(z59, 0x55)));
        const __m512d z71 = _mm512_fmadd_pd(_ZW2_c, z55, _mm512_mul_pd(_ZW2_s, _mm512_permute_pd(z55, 0x55)));
        const __m512d z74 = _mm512_fmadd_pd(_ZW4_c, z58, _mm512_mul_pd(_ZW4_s, _mm512_permute_pd(z58, 0x55)));
        const __m512d z60 = _mm512_sub_pd(z29, z53);
        const __m512d z82 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[80]), z60, _mm512_mul_pd(_mm512_loadu_pd(&twp[88]), _mm512_permute_pd(z60, 0x55)));
        const __m512d z69 = _mm512_fnmadd_pd(_ZW5_s, _mm512_permute_pd(z52, 0x55), z28);
        const __m512d z85 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[128]), z69, _mm512_mul_pd(_mm512_loadu_pd(&twp[136]), _mm512_permute_pd(z69, 0x55)));
        const __m512d z70 = _mm512_fmadd_pd(_ZW5_s, _mm512_permute_pd(z52, 0x55), z28);
        const __m512d z79 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[32]), z70, _mm512_mul_pd(_mm512_loadu_pd(&twp[40]), _mm512_permute_pd(z70, 0x55)));
        const __m512d z63 = _mm512_sub_pd(z32, z62);
        const __m512d z83 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[96]), z63, _mm512_mul_pd(_mm512_loadu_pd(&twp[104]), _mm512_permute_pd(z63, 0x55)));
        const __m512d z64 = _mm512_add_pd(z32, z62);
        const __m512d z77 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[0]), z64, _mm512_mul_pd(_mm512_loadu_pd(&twp[8]), _mm512_permute_pd(z64, 0x55)));
        const __m512d z66 = _mm512_sub_pd(z35, z65);
        const __m512d z84 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[112]), z66, _mm512_mul_pd(_mm512_loadu_pd(&twp[120]), _mm512_permute_pd(z66, 0x55)));
        const __m512d z67 = _mm512_add_pd(z35, z65);
        const __m512d z78 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[16]), z67, _mm512_mul_pd(_mm512_loadu_pd(&twp[24]), _mm512_permute_pd(z67, 0x55)));
        const __m512d z72 = _mm512_sub_pd(z31, z71);
        const __m512d z86 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[144]), z72, _mm512_mul_pd(_mm512_loadu_pd(&twp[152]), _mm512_permute_pd(z72, 0x55)));
        const __m512d z73 = _mm512_add_pd(z31, z71);
        const __m512d z80 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[48]), z73, _mm512_mul_pd(_mm512_loadu_pd(&twp[56]), _mm512_permute_pd(z73, 0x55)));
        const __m512d z75 = _mm512_sub_pd(z34, z74);
        const __m512d z87 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[160]), z75, _mm512_mul_pd(_mm512_loadu_pd(&twp[168]), _mm512_permute_pd(z75, 0x55)));
        const __m512d z76 = _mm512_add_pd(z34, z74);
        const __m512d z81 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[64]), z76, _mm512_mul_pd(_mm512_loadu_pd(&twp[72]), _mm512_permute_pd(z76, 0x55)));
        _mm512_storeu_pd(&zout[2*((size_t)0*OLs + k)], z61);
        _mm512_storeu_pd(&zout[2*((size_t)1*OLs + k)], z77);
        _mm512_storeu_pd(&zout[2*((size_t)2*OLs + k)], z78);
        _mm512_storeu_pd(&zout[2*((size_t)3*OLs + k)], z79);
        _mm512_storeu_pd(&zout[2*((size_t)4*OLs + k)], z80);
        _mm512_storeu_pd(&zout[2*((size_t)5*OLs + k)], z81);
        _mm512_storeu_pd(&zout[2*((size_t)6*OLs + k)], z82);
        _mm512_storeu_pd(&zout[2*((size_t)7*OLs + k)], z83);
        _mm512_storeu_pd(&zout[2*((size_t)8*OLs + k)], z84);
        _mm512_storeu_pd(&zout[2*((size_t)9*OLs + k)], z85);
        _mm512_storeu_pd(&zout[2*((size_t)10*OLs + k)], z86);
        _mm512_storeu_pd(&zout[2*((size_t)11*OLs + k)], z87);
    }
    if (count - k == 3) {  /* 3 leftover complex: ONE k-masked zmm pass (policy.h L10) */
        const __mmask8 _tm = (__mmask8)((1u << (2u * (unsigned)(count - k))) - 1u);
        const double *twp = tw_re + (k / 4) * (size_t)176;
        const __m512d z0 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)0*Ls + k)]);
        const __m512d z1 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)1*Ls + k)]);
        const __m512d z2 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)2*Ls + k)]);
        const __m512d z3 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)3*Ls + k)]);
        const __m512d z4 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)4*Ls + k)]);
        const __m512d z5 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)5*Ls + k)]);
        const __m512d z6 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)6*Ls + k)]);
        const __m512d z7 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)7*Ls + k)]);
        const __m512d z8 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)8*Ls + k)]);
        const __m512d z9 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)9*Ls + k)]);
        const __m512d z10 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)10*Ls + k)]);
        const __m512d z11 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)11*Ls + k)]);
        const __m512d z13 = _mm512_sub_pd(z4, z8);
        const __m512d z12 = _mm512_add_pd(z4, z8);
        const __m512d z14 = _mm512_xor_pd(_mm512_permute_pd(z13, 0x55), _M_RE);
        const __m512d z16 = _mm512_fnmadd_pd(_mm512_set1_pd(0.49999999999999978), z12, z0);
        const __m512d z17 = _mm512_mul_pd(_ZW0_c, z14);
        const __m512d z15 = _mm512_add_pd(z0, z12);
        const __m512d z18 = _mm512_sub_pd(z16, z17);
        const __m512d z19 = _mm512_add_pd(z16, z17);
        const __m512d z37 = _mm512_sub_pd(z5, z9);
        const __m512d z36 = _mm512_add_pd(z5, z9);
        const __m512d z38 = _mm512_xor_pd(_mm512_permute_pd(z37, 0x55), _M_RE);
        const __m512d z40 = _mm512_fnmadd_pd(_mm512_set1_pd(0.49999999999999978), z36, z1);
        const __m512d z41 = _mm512_mul_pd(_ZW0_c, z38);
        const __m512d z39 = _mm512_add_pd(z1, z36);
        const __m512d z42 = _mm512_sub_pd(z40, z41);
        const __m512d z43 = _mm512_add_pd(z40, z41);
        const __m512d z21 = _mm512_sub_pd(z6, z10);
        const __m512d z20 = _mm512_add_pd(z6, z10);
        const __m512d z22 = _mm512_xor_pd(_mm512_permute_pd(z21, 0x55), _M_RE);
        const __m512d z24 = _mm512_fnmadd_pd(_mm512_set1_pd(0.49999999999999978), z20, z2);
        const __m512d z25 = _mm512_mul_pd(_ZW0_c, z22);
        const __m512d z26 = _mm512_sub_pd(z24, z25);
        const __m512d z27 = _mm512_add_pd(z24, z25);
        const __m512d z23 = _mm512_add_pd(z2, z20);
        const __m512d z30 = _mm512_fmadd_pd(_ZW1_c, z27, _mm512_mul_pd(_ZW1_s, _mm512_permute_pd(z27, 0x55)));
        const __m512d z33 = _mm512_fmadd_pd(_ZW2_c, z26, _mm512_mul_pd(_ZW2_s, _mm512_permute_pd(z26, 0x55)));
        const __m512d z28 = _mm512_sub_pd(z15, z23);
        const __m512d z29 = _mm512_add_pd(z15, z23);
        const __m512d z31 = _mm512_sub_pd(z19, z30);
        const __m512d z32 = _mm512_add_pd(z19, z30);
        const __m512d z34 = _mm512_sub_pd(z18, z33);
        const __m512d z35 = _mm512_add_pd(z18, z33);
        const __m512d z45 = _mm512_sub_pd(z7, z11);
        const __m512d z44 = _mm512_add_pd(z7, z11);
        const __m512d z46 = _mm512_xor_pd(_mm512_permute_pd(z45, 0x55), _M_RE);
        const __m512d z48 = _mm512_fnmadd_pd(_mm512_set1_pd(0.49999999999999978), z44, z3);
        const __m512d z49 = _mm512_mul_pd(_ZW0_c, z46);
        const __m512d z50 = _mm512_sub_pd(z48, z49);
        const __m512d z51 = _mm512_add_pd(z48, z49);
        const __m512d z47 = _mm512_add_pd(z3, z44);
        const __m512d z54 = _mm512_fmadd_pd(_ZW1_c, z51, _mm512_mul_pd(_ZW1_s, _mm512_permute_pd(z51, 0x55)));
        const __m512d z57 = _mm512_fmadd_pd(_ZW2_c, z50, _mm512_mul_pd(_ZW2_s, _mm512_permute_pd(z50, 0x55)));
        const __m512d z52 = _mm512_sub_pd(z39, z47);
        const __m512d z55 = _mm512_sub_pd(z43, z54);
        const __m512d z56 = _mm512_add_pd(z43, z54);
        const __m512d z58 = _mm512_sub_pd(z42, z57);
        const __m512d z59 = _mm512_add_pd(z42, z57);
        const __m512d z53 = _mm512_add_pd(z39, z47);
        const __m512d z61 = _mm512_add_pd(z29, z53);
        const __m512d z62 = _mm512_fmadd_pd(_ZW3_c, z56, _mm512_mul_pd(_ZW3_s, _mm512_permute_pd(z56, 0x55)));
        const __m512d z65 = _mm512_fmadd_pd(_ZW1_c, z59, _mm512_mul_pd(_ZW1_s, _mm512_permute_pd(z59, 0x55)));
        const __m512d z71 = _mm512_fmadd_pd(_ZW2_c, z55, _mm512_mul_pd(_ZW2_s, _mm512_permute_pd(z55, 0x55)));
        const __m512d z74 = _mm512_fmadd_pd(_ZW4_c, z58, _mm512_mul_pd(_ZW4_s, _mm512_permute_pd(z58, 0x55)));
        const __m512d z60 = _mm512_sub_pd(z29, z53);
        const __m512d z82 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(_tm, &twp[80]), z60, _mm512_mul_pd(_mm512_maskz_loadu_pd(_tm, &twp[88]), _mm512_permute_pd(z60, 0x55)));
        const __m512d z69 = _mm512_fnmadd_pd(_ZW5_s, _mm512_permute_pd(z52, 0x55), z28);
        const __m512d z85 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(_tm, &twp[128]), z69, _mm512_mul_pd(_mm512_maskz_loadu_pd(_tm, &twp[136]), _mm512_permute_pd(z69, 0x55)));
        const __m512d z70 = _mm512_fmadd_pd(_ZW5_s, _mm512_permute_pd(z52, 0x55), z28);
        const __m512d z79 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(_tm, &twp[32]), z70, _mm512_mul_pd(_mm512_maskz_loadu_pd(_tm, &twp[40]), _mm512_permute_pd(z70, 0x55)));
        const __m512d z63 = _mm512_sub_pd(z32, z62);
        const __m512d z83 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(_tm, &twp[96]), z63, _mm512_mul_pd(_mm512_maskz_loadu_pd(_tm, &twp[104]), _mm512_permute_pd(z63, 0x55)));
        const __m512d z64 = _mm512_add_pd(z32, z62);
        const __m512d z77 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(_tm, &twp[0]), z64, _mm512_mul_pd(_mm512_maskz_loadu_pd(_tm, &twp[8]), _mm512_permute_pd(z64, 0x55)));
        const __m512d z66 = _mm512_sub_pd(z35, z65);
        const __m512d z84 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(_tm, &twp[112]), z66, _mm512_mul_pd(_mm512_maskz_loadu_pd(_tm, &twp[120]), _mm512_permute_pd(z66, 0x55)));
        const __m512d z67 = _mm512_add_pd(z35, z65);
        const __m512d z78 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(_tm, &twp[16]), z67, _mm512_mul_pd(_mm512_maskz_loadu_pd(_tm, &twp[24]), _mm512_permute_pd(z67, 0x55)));
        const __m512d z72 = _mm512_sub_pd(z31, z71);
        const __m512d z86 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(_tm, &twp[144]), z72, _mm512_mul_pd(_mm512_maskz_loadu_pd(_tm, &twp[152]), _mm512_permute_pd(z72, 0x55)));
        const __m512d z73 = _mm512_add_pd(z31, z71);
        const __m512d z80 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(_tm, &twp[48]), z73, _mm512_mul_pd(_mm512_maskz_loadu_pd(_tm, &twp[56]), _mm512_permute_pd(z73, 0x55)));
        const __m512d z75 = _mm512_sub_pd(z34, z74);
        const __m512d z87 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(_tm, &twp[160]), z75, _mm512_mul_pd(_mm512_maskz_loadu_pd(_tm, &twp[168]), _mm512_permute_pd(z75, 0x55)));
        const __m512d z76 = _mm512_add_pd(z34, z74);
        const __m512d z81 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(_tm, &twp[64]), z76, _mm512_mul_pd(_mm512_maskz_loadu_pd(_tm, &twp[72]), _mm512_permute_pd(z76, 0x55)));
        _mm512_mask_storeu_pd(&zout[2*((size_t)0*OLs + k)], _tm, z61);
        _mm512_mask_storeu_pd(&zout[2*((size_t)1*OLs + k)], _tm, z77);
        _mm512_mask_storeu_pd(&zout[2*((size_t)2*OLs + k)], _tm, z78);
        _mm512_mask_storeu_pd(&zout[2*((size_t)3*OLs + k)], _tm, z79);
        _mm512_mask_storeu_pd(&zout[2*((size_t)4*OLs + k)], _tm, z80);
        _mm512_mask_storeu_pd(&zout[2*((size_t)5*OLs + k)], _tm, z81);
        _mm512_mask_storeu_pd(&zout[2*((size_t)6*OLs + k)], _tm, z82);
        _mm512_mask_storeu_pd(&zout[2*((size_t)7*OLs + k)], _tm, z83);
        _mm512_mask_storeu_pd(&zout[2*((size_t)8*OLs + k)], _tm, z84);
        _mm512_mask_storeu_pd(&zout[2*((size_t)9*OLs + k)], _tm, z85);
        _mm512_mask_storeu_pd(&zout[2*((size_t)10*OLs + k)], _tm, z86);
        _mm512_mask_storeu_pd(&zout[2*((size_t)11*OLs + k)], _tm, z87);
        k = count;
    }
    if (k + 2 <= count) {  /* ladder: ymm pass, 2 complex */
        const double *twp = tw_re + (k / 4) * (size_t)176 + 2 * (k % 4);
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m256d z2 = _mm256_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m256d z3 = _mm256_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m256d z4 = _mm256_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m256d z5 = _mm256_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m256d z6 = _mm256_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m256d z7 = _mm256_loadu_pd(&zin[2*((size_t)7*Ls + k)]);
        const __m256d z8 = _mm256_loadu_pd(&zin[2*((size_t)8*Ls + k)]);
        const __m256d z9 = _mm256_loadu_pd(&zin[2*((size_t)9*Ls + k)]);
        const __m256d z10 = _mm256_loadu_pd(&zin[2*((size_t)10*Ls + k)]);
        const __m256d z11 = _mm256_loadu_pd(&zin[2*((size_t)11*Ls + k)]);
        const __m256d z13 = _mm256_sub_pd(z4, z8);
        const __m256d z12 = _mm256_add_pd(z4, z8);
        const __m256d z14 = _mm256_xor_pd(_mm256_permute_pd(z13, 0x5), _M_RE_y);
        const __m256d z16 = _mm256_fnmadd_pd(_mm256_set1_pd(0.49999999999999978), z12, z0);
        const __m256d z17 = _mm256_mul_pd(_ZW6_c, z14);
        const __m256d z15 = _mm256_add_pd(z0, z12);
        const __m256d z18 = _mm256_sub_pd(z16, z17);
        const __m256d z19 = _mm256_add_pd(z16, z17);
        const __m256d z37 = _mm256_sub_pd(z5, z9);
        const __m256d z36 = _mm256_add_pd(z5, z9);
        const __m256d z38 = _mm256_xor_pd(_mm256_permute_pd(z37, 0x5), _M_RE_y);
        const __m256d z40 = _mm256_fnmadd_pd(_mm256_set1_pd(0.49999999999999978), z36, z1);
        const __m256d z41 = _mm256_mul_pd(_ZW6_c, z38);
        const __m256d z39 = _mm256_add_pd(z1, z36);
        const __m256d z42 = _mm256_sub_pd(z40, z41);
        const __m256d z43 = _mm256_add_pd(z40, z41);
        const __m256d z21 = _mm256_sub_pd(z6, z10);
        const __m256d z20 = _mm256_add_pd(z6, z10);
        const __m256d z22 = _mm256_xor_pd(_mm256_permute_pd(z21, 0x5), _M_RE_y);
        const __m256d z24 = _mm256_fnmadd_pd(_mm256_set1_pd(0.49999999999999978), z20, z2);
        const __m256d z25 = _mm256_mul_pd(_ZW6_c, z22);
        const __m256d z26 = _mm256_sub_pd(z24, z25);
        const __m256d z27 = _mm256_add_pd(z24, z25);
        const __m256d z23 = _mm256_add_pd(z2, z20);
        const __m256d z30 = _mm256_fmadd_pd(_ZW7_c, z27, _mm256_mul_pd(_ZW7_s, _mm256_permute_pd(z27, 0x5)));
        const __m256d z33 = _mm256_fmadd_pd(_ZW8_c, z26, _mm256_mul_pd(_ZW8_s, _mm256_permute_pd(z26, 0x5)));
        const __m256d z28 = _mm256_sub_pd(z15, z23);
        const __m256d z29 = _mm256_add_pd(z15, z23);
        const __m256d z31 = _mm256_sub_pd(z19, z30);
        const __m256d z32 = _mm256_add_pd(z19, z30);
        const __m256d z34 = _mm256_sub_pd(z18, z33);
        const __m256d z35 = _mm256_add_pd(z18, z33);
        const __m256d z45 = _mm256_sub_pd(z7, z11);
        const __m256d z44 = _mm256_add_pd(z7, z11);
        const __m256d z46 = _mm256_xor_pd(_mm256_permute_pd(z45, 0x5), _M_RE_y);
        const __m256d z48 = _mm256_fnmadd_pd(_mm256_set1_pd(0.49999999999999978), z44, z3);
        const __m256d z49 = _mm256_mul_pd(_ZW6_c, z46);
        const __m256d z50 = _mm256_sub_pd(z48, z49);
        const __m256d z51 = _mm256_add_pd(z48, z49);
        const __m256d z47 = _mm256_add_pd(z3, z44);
        const __m256d z54 = _mm256_fmadd_pd(_ZW7_c, z51, _mm256_mul_pd(_ZW7_s, _mm256_permute_pd(z51, 0x5)));
        const __m256d z57 = _mm256_fmadd_pd(_ZW8_c, z50, _mm256_mul_pd(_ZW8_s, _mm256_permute_pd(z50, 0x5)));
        const __m256d z52 = _mm256_sub_pd(z39, z47);
        const __m256d z55 = _mm256_sub_pd(z43, z54);
        const __m256d z56 = _mm256_add_pd(z43, z54);
        const __m256d z58 = _mm256_sub_pd(z42, z57);
        const __m256d z59 = _mm256_add_pd(z42, z57);
        const __m256d z53 = _mm256_add_pd(z39, z47);
        const __m256d z61 = _mm256_add_pd(z29, z53);
        const __m256d z62 = _mm256_fmadd_pd(_ZW9_c, z56, _mm256_mul_pd(_ZW9_s, _mm256_permute_pd(z56, 0x5)));
        const __m256d z65 = _mm256_fmadd_pd(_ZW7_c, z59, _mm256_mul_pd(_ZW7_s, _mm256_permute_pd(z59, 0x5)));
        const __m256d z71 = _mm256_fmadd_pd(_ZW8_c, z55, _mm256_mul_pd(_ZW8_s, _mm256_permute_pd(z55, 0x5)));
        const __m256d z74 = _mm256_fmadd_pd(_ZW10_c, z58, _mm256_mul_pd(_ZW10_s, _mm256_permute_pd(z58, 0x5)));
        const __m256d z60 = _mm256_sub_pd(z29, z53);
        const __m256d z82 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[80]), z60, _mm256_mul_pd(_mm256_loadu_pd(&twp[88]), _mm256_permute_pd(z60, 0x5)));
        const __m256d z69 = _mm256_fnmadd_pd(_ZW11_s, _mm256_permute_pd(z52, 0x5), z28);
        const __m256d z85 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[128]), z69, _mm256_mul_pd(_mm256_loadu_pd(&twp[136]), _mm256_permute_pd(z69, 0x5)));
        const __m256d z70 = _mm256_fmadd_pd(_ZW11_s, _mm256_permute_pd(z52, 0x5), z28);
        const __m256d z79 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[32]), z70, _mm256_mul_pd(_mm256_loadu_pd(&twp[40]), _mm256_permute_pd(z70, 0x5)));
        const __m256d z63 = _mm256_sub_pd(z32, z62);
        const __m256d z83 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[96]), z63, _mm256_mul_pd(_mm256_loadu_pd(&twp[104]), _mm256_permute_pd(z63, 0x5)));
        const __m256d z64 = _mm256_add_pd(z32, z62);
        const __m256d z77 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[0]), z64, _mm256_mul_pd(_mm256_loadu_pd(&twp[8]), _mm256_permute_pd(z64, 0x5)));
        const __m256d z66 = _mm256_sub_pd(z35, z65);
        const __m256d z84 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[112]), z66, _mm256_mul_pd(_mm256_loadu_pd(&twp[120]), _mm256_permute_pd(z66, 0x5)));
        const __m256d z67 = _mm256_add_pd(z35, z65);
        const __m256d z78 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[16]), z67, _mm256_mul_pd(_mm256_loadu_pd(&twp[24]), _mm256_permute_pd(z67, 0x5)));
        const __m256d z72 = _mm256_sub_pd(z31, z71);
        const __m256d z86 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[144]), z72, _mm256_mul_pd(_mm256_loadu_pd(&twp[152]), _mm256_permute_pd(z72, 0x5)));
        const __m256d z73 = _mm256_add_pd(z31, z71);
        const __m256d z80 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[48]), z73, _mm256_mul_pd(_mm256_loadu_pd(&twp[56]), _mm256_permute_pd(z73, 0x5)));
        const __m256d z75 = _mm256_sub_pd(z34, z74);
        const __m256d z87 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[160]), z75, _mm256_mul_pd(_mm256_loadu_pd(&twp[168]), _mm256_permute_pd(z75, 0x5)));
        const __m256d z76 = _mm256_add_pd(z34, z74);
        const __m256d z81 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[64]), z76, _mm256_mul_pd(_mm256_loadu_pd(&twp[72]), _mm256_permute_pd(z76, 0x5)));
        _mm256_storeu_pd(&zout[2*((size_t)0*OLs + k)], z61);
        _mm256_storeu_pd(&zout[2*((size_t)1*OLs + k)], z77);
        _mm256_storeu_pd(&zout[2*((size_t)2*OLs + k)], z78);
        _mm256_storeu_pd(&zout[2*((size_t)3*OLs + k)], z79);
        _mm256_storeu_pd(&zout[2*((size_t)4*OLs + k)], z80);
        _mm256_storeu_pd(&zout[2*((size_t)5*OLs + k)], z81);
        _mm256_storeu_pd(&zout[2*((size_t)6*OLs + k)], z82);
        _mm256_storeu_pd(&zout[2*((size_t)7*OLs + k)], z83);
        _mm256_storeu_pd(&zout[2*((size_t)8*OLs + k)], z84);
        _mm256_storeu_pd(&zout[2*((size_t)9*OLs + k)], z85);
        _mm256_storeu_pd(&zout[2*((size_t)10*OLs + k)], z86);
        _mm256_storeu_pd(&zout[2*((size_t)11*OLs + k)], z87);
        k += 2;
    }
    if (k < count) {  /* ladder: xmm pass, 1 complex */
        const double *twp = tw_re + (k / 4) * (size_t)176 + 2 * (k % 4);
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m128d z1 = _mm_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m128d z2 = _mm_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m128d z3 = _mm_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m128d z4 = _mm_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m128d z5 = _mm_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m128d z6 = _mm_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m128d z7 = _mm_loadu_pd(&zin[2*((size_t)7*Ls + k)]);
        const __m128d z8 = _mm_loadu_pd(&zin[2*((size_t)8*Ls + k)]);
        const __m128d z9 = _mm_loadu_pd(&zin[2*((size_t)9*Ls + k)]);
        const __m128d z10 = _mm_loadu_pd(&zin[2*((size_t)10*Ls + k)]);
        const __m128d z11 = _mm_loadu_pd(&zin[2*((size_t)11*Ls + k)]);
        const __m128d z13 = _mm_sub_pd(z4, z8);
        const __m128d z12 = _mm_add_pd(z4, z8);
        const __m128d z14 = _mm_xor_pd(_mm_permute_pd(z13, 0x1), _M_RE_n);
        const __m128d z16 = _mm_fnmadd_pd(_mm_set1_pd(0.49999999999999978), z12, z0);
        const __m128d z17 = _mm_mul_pd(_ZW12_c, z14);
        const __m128d z15 = _mm_add_pd(z0, z12);
        const __m128d z18 = _mm_sub_pd(z16, z17);
        const __m128d z19 = _mm_add_pd(z16, z17);
        const __m128d z37 = _mm_sub_pd(z5, z9);
        const __m128d z36 = _mm_add_pd(z5, z9);
        const __m128d z38 = _mm_xor_pd(_mm_permute_pd(z37, 0x1), _M_RE_n);
        const __m128d z40 = _mm_fnmadd_pd(_mm_set1_pd(0.49999999999999978), z36, z1);
        const __m128d z41 = _mm_mul_pd(_ZW12_c, z38);
        const __m128d z39 = _mm_add_pd(z1, z36);
        const __m128d z42 = _mm_sub_pd(z40, z41);
        const __m128d z43 = _mm_add_pd(z40, z41);
        const __m128d z21 = _mm_sub_pd(z6, z10);
        const __m128d z20 = _mm_add_pd(z6, z10);
        const __m128d z22 = _mm_xor_pd(_mm_permute_pd(z21, 0x1), _M_RE_n);
        const __m128d z24 = _mm_fnmadd_pd(_mm_set1_pd(0.49999999999999978), z20, z2);
        const __m128d z25 = _mm_mul_pd(_ZW12_c, z22);
        const __m128d z26 = _mm_sub_pd(z24, z25);
        const __m128d z27 = _mm_add_pd(z24, z25);
        const __m128d z23 = _mm_add_pd(z2, z20);
        const __m128d z30 = _mm_fmadd_pd(_ZW13_c, z27, _mm_mul_pd(_ZW13_s, _mm_permute_pd(z27, 0x1)));
        const __m128d z33 = _mm_fmadd_pd(_ZW14_c, z26, _mm_mul_pd(_ZW14_s, _mm_permute_pd(z26, 0x1)));
        const __m128d z28 = _mm_sub_pd(z15, z23);
        const __m128d z29 = _mm_add_pd(z15, z23);
        const __m128d z31 = _mm_sub_pd(z19, z30);
        const __m128d z32 = _mm_add_pd(z19, z30);
        const __m128d z34 = _mm_sub_pd(z18, z33);
        const __m128d z35 = _mm_add_pd(z18, z33);
        const __m128d z45 = _mm_sub_pd(z7, z11);
        const __m128d z44 = _mm_add_pd(z7, z11);
        const __m128d z46 = _mm_xor_pd(_mm_permute_pd(z45, 0x1), _M_RE_n);
        const __m128d z48 = _mm_fnmadd_pd(_mm_set1_pd(0.49999999999999978), z44, z3);
        const __m128d z49 = _mm_mul_pd(_ZW12_c, z46);
        const __m128d z50 = _mm_sub_pd(z48, z49);
        const __m128d z51 = _mm_add_pd(z48, z49);
        const __m128d z47 = _mm_add_pd(z3, z44);
        const __m128d z54 = _mm_fmadd_pd(_ZW13_c, z51, _mm_mul_pd(_ZW13_s, _mm_permute_pd(z51, 0x1)));
        const __m128d z57 = _mm_fmadd_pd(_ZW14_c, z50, _mm_mul_pd(_ZW14_s, _mm_permute_pd(z50, 0x1)));
        const __m128d z52 = _mm_sub_pd(z39, z47);
        const __m128d z55 = _mm_sub_pd(z43, z54);
        const __m128d z56 = _mm_add_pd(z43, z54);
        const __m128d z58 = _mm_sub_pd(z42, z57);
        const __m128d z59 = _mm_add_pd(z42, z57);
        const __m128d z53 = _mm_add_pd(z39, z47);
        const __m128d z61 = _mm_add_pd(z29, z53);
        const __m128d z62 = _mm_fmadd_pd(_ZW15_c, z56, _mm_mul_pd(_ZW15_s, _mm_permute_pd(z56, 0x1)));
        const __m128d z65 = _mm_fmadd_pd(_ZW13_c, z59, _mm_mul_pd(_ZW13_s, _mm_permute_pd(z59, 0x1)));
        const __m128d z71 = _mm_fmadd_pd(_ZW14_c, z55, _mm_mul_pd(_ZW14_s, _mm_permute_pd(z55, 0x1)));
        const __m128d z74 = _mm_fmadd_pd(_ZW16_c, z58, _mm_mul_pd(_ZW16_s, _mm_permute_pd(z58, 0x1)));
        const __m128d z60 = _mm_sub_pd(z29, z53);
        const __m128d z82 = _mm_fmadd_pd(_mm_loadu_pd(&twp[80]), z60, _mm_mul_pd(_mm_loadu_pd(&twp[88]), _mm_permute_pd(z60, 0x1)));
        const __m128d z69 = _mm_fnmadd_pd(_ZW17_s, _mm_permute_pd(z52, 0x1), z28);
        const __m128d z85 = _mm_fmadd_pd(_mm_loadu_pd(&twp[128]), z69, _mm_mul_pd(_mm_loadu_pd(&twp[136]), _mm_permute_pd(z69, 0x1)));
        const __m128d z70 = _mm_fmadd_pd(_ZW17_s, _mm_permute_pd(z52, 0x1), z28);
        const __m128d z79 = _mm_fmadd_pd(_mm_loadu_pd(&twp[32]), z70, _mm_mul_pd(_mm_loadu_pd(&twp[40]), _mm_permute_pd(z70, 0x1)));
        const __m128d z63 = _mm_sub_pd(z32, z62);
        const __m128d z83 = _mm_fmadd_pd(_mm_loadu_pd(&twp[96]), z63, _mm_mul_pd(_mm_loadu_pd(&twp[104]), _mm_permute_pd(z63, 0x1)));
        const __m128d z64 = _mm_add_pd(z32, z62);
        const __m128d z77 = _mm_fmadd_pd(_mm_loadu_pd(&twp[0]), z64, _mm_mul_pd(_mm_loadu_pd(&twp[8]), _mm_permute_pd(z64, 0x1)));
        const __m128d z66 = _mm_sub_pd(z35, z65);
        const __m128d z84 = _mm_fmadd_pd(_mm_loadu_pd(&twp[112]), z66, _mm_mul_pd(_mm_loadu_pd(&twp[120]), _mm_permute_pd(z66, 0x1)));
        const __m128d z67 = _mm_add_pd(z35, z65);
        const __m128d z78 = _mm_fmadd_pd(_mm_loadu_pd(&twp[16]), z67, _mm_mul_pd(_mm_loadu_pd(&twp[24]), _mm_permute_pd(z67, 0x1)));
        const __m128d z72 = _mm_sub_pd(z31, z71);
        const __m128d z86 = _mm_fmadd_pd(_mm_loadu_pd(&twp[144]), z72, _mm_mul_pd(_mm_loadu_pd(&twp[152]), _mm_permute_pd(z72, 0x1)));
        const __m128d z73 = _mm_add_pd(z31, z71);
        const __m128d z80 = _mm_fmadd_pd(_mm_loadu_pd(&twp[48]), z73, _mm_mul_pd(_mm_loadu_pd(&twp[56]), _mm_permute_pd(z73, 0x1)));
        const __m128d z75 = _mm_sub_pd(z34, z74);
        const __m128d z87 = _mm_fmadd_pd(_mm_loadu_pd(&twp[160]), z75, _mm_mul_pd(_mm_loadu_pd(&twp[168]), _mm_permute_pd(z75, 0x1)));
        const __m128d z76 = _mm_add_pd(z34, z74);
        const __m128d z81 = _mm_fmadd_pd(_mm_loadu_pd(&twp[64]), z76, _mm_mul_pd(_mm_loadu_pd(&twp[72]), _mm_permute_pd(z76, 0x1)));
        _mm_storeu_pd(&zout[2*((size_t)0*OLs + k)], z61);
        _mm_storeu_pd(&zout[2*((size_t)1*OLs + k)], z77);
        _mm_storeu_pd(&zout[2*((size_t)2*OLs + k)], z78);
        _mm_storeu_pd(&zout[2*((size_t)3*OLs + k)], z79);
        _mm_storeu_pd(&zout[2*((size_t)4*OLs + k)], z80);
        _mm_storeu_pd(&zout[2*((size_t)5*OLs + k)], z81);
        _mm_storeu_pd(&zout[2*((size_t)6*OLs + k)], z82);
        _mm_storeu_pd(&zout[2*((size_t)7*OLs + k)], z83);
        _mm_storeu_pd(&zout[2*((size_t)8*OLs + k)], z84);
        _mm_storeu_pd(&zout[2*((size_t)9*OLs + k)], z85);
        _mm_storeu_pd(&zout[2*((size_t)10*OLs + k)], z86);
        _mm_storeu_pd(&zout[2*((size_t)11*OLs + k)], z87);
    }
}
