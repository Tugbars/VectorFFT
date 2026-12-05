/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix12_z_t2tg_bwd_avx512 - a 12-point backward DFT with twiddles, stored transposed with its
 * outputs a stride apart.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns k: the backward DFT of the 12 legs zin[2*(l*Ls + k)] is taken,
 *   and then output p, for p = 1..11, is multiplied by its twiddle. Output p of column k goes to
 *   zout[2*(k*OLs + p*OGs)]. The outputs of one column stand OGs apart: this is a middle stage of
 *   a backward chain, and the next stage reads its legs at that stride. The backward DFT is not
 *   normalized.
 *   tw_re is a stream of twiddle records, one set for each group of 4 columns: for each leg 1..11
 *   one record of 16 values, the cosines of the columns, each twice, and then their sines with
 *   alternating sign, [c c ..][-s +s ..]. A set is 176 values, and the kernel reads the set of
 *   its group of columns. A twiddle costs one fused multiply-add and one swap of the real and the
 *   imaginary parts. The caller passes the conjugated table: the conjugation is in the table, not
 *   in the kernel. tw_im is not used.
 *   Any count of at least 1. The main loop takes 4 columns for each iteration; what it leaves:
 *   one column at a time in 128-bit vectors.
 *
 * Figures, one iteration of the main loop: 4 columns
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             94: 42 add/sub, 23 mul, 25 fused multiply-add, 4 sign flips
 *   shuffles               61
 *   loads / stores         34 / 48
 *   values alive at once   14 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 12 --cil-t2 --cil-turnst-gs --cil-bwd --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m512d _M_RE = { -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0 };  /* negate re lanes: x*(+i) */
static const __m128d _M_RE_n = { -0.0, 0.0 };  /* tail twin */
static const __m512d _ZW0_c = { 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871 };
static const __m512d _ZW0_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m512d _ZW1_c = { 0.50000000000000011, 0.50000000000000011, 0.50000000000000011, 0.50000000000000011, 0.50000000000000011, 0.50000000000000011, 0.50000000000000011, 0.50000000000000011 };
static const __m512d _ZW1_s = { -0.8660254037844386, 0.8660254037844386, -0.8660254037844386, 0.8660254037844386, -0.8660254037844386, 0.8660254037844386, -0.8660254037844386, 0.8660254037844386 };
static const __m128d _ZW10_c = { -0.86602540378443871, -0.86602540378443871 };
static const __m128d _ZW10_s = { -0.49999999999999994, 0.49999999999999994 };
static const __m128d _ZW11_c = { 1, 1 };
static const __m128d _ZW11_s = { -1, 1 };
static const __m512d _ZW2_c = { -0.49999999999999978, -0.49999999999999978, -0.49999999999999978, -0.49999999999999978, -0.49999999999999978, -0.49999999999999978, -0.49999999999999978, -0.49999999999999978 };
static const __m512d _ZW2_s = { -0.86602540378443871, 0.86602540378443871, -0.86602540378443871, 0.86602540378443871, -0.86602540378443871, 0.86602540378443871, -0.86602540378443871, 0.86602540378443871 };
static const __m512d _ZW3_c = { 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871 };
static const __m512d _ZW3_s = { -0.49999999999999994, 0.49999999999999994, -0.49999999999999994, 0.49999999999999994, -0.49999999999999994, 0.49999999999999994, -0.49999999999999994, 0.49999999999999994 };
static const __m512d _ZW4_c = { -0.86602540378443871, -0.86602540378443871, -0.86602540378443871, -0.86602540378443871, -0.86602540378443871, -0.86602540378443871, -0.86602540378443871, -0.86602540378443871 };
static const __m512d _ZW4_s = { -0.49999999999999994, 0.49999999999999994, -0.49999999999999994, 0.49999999999999994, -0.49999999999999994, 0.49999999999999994, -0.49999999999999994, 0.49999999999999994 };
static const __m512d _ZW5_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW5_s = { -1, 1, -1, 1, -1, 1, -1, 1 };
static const __m128d _ZW6_c = { 0.86602540378443871, 0.86602540378443871 };
static const __m128d _ZW6_s = { -0, 0 };
static const __m128d _ZW7_c = { 0.50000000000000011, 0.50000000000000011 };
static const __m128d _ZW7_s = { -0.8660254037844386, 0.8660254037844386 };
static const __m128d _ZW8_c = { -0.49999999999999978, -0.49999999999999978 };
static const __m128d _ZW8_s = { -0.86602540378443871, 0.86602540378443871 };
static const __m128d _ZW9_c = { 0.86602540378443871, 0.86602540378443871 };
static const __m128d _ZW9_s = { -0.49999999999999994, 0.49999999999999994 };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix12_z_t2tg_bwd_avx512(
    const double * __restrict__ zin,
    const double * __restrict__ zin_unused,
    double       * __restrict__ zout,
    double       * __restrict__ zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im; (void)Gs;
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
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)0*OGs)], _mm512_castpd512_pd128(z61));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)0*OGs)], _mm512_extractf64x2_pd(z61, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + (size_t)0*OGs)], _mm512_extractf64x2_pd(z61, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + (size_t)0*OGs)], _mm512_extractf64x2_pd(z61, 3));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)1*OGs)], _mm512_castpd512_pd128(z77));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)1*OGs)], _mm512_extractf64x2_pd(z77, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + (size_t)1*OGs)], _mm512_extractf64x2_pd(z77, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + (size_t)1*OGs)], _mm512_extractf64x2_pd(z77, 3));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)2*OGs)], _mm512_castpd512_pd128(z78));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)2*OGs)], _mm512_extractf64x2_pd(z78, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + (size_t)2*OGs)], _mm512_extractf64x2_pd(z78, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + (size_t)2*OGs)], _mm512_extractf64x2_pd(z78, 3));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)3*OGs)], _mm512_castpd512_pd128(z79));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)3*OGs)], _mm512_extractf64x2_pd(z79, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + (size_t)3*OGs)], _mm512_extractf64x2_pd(z79, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + (size_t)3*OGs)], _mm512_extractf64x2_pd(z79, 3));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)4*OGs)], _mm512_castpd512_pd128(z80));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)4*OGs)], _mm512_extractf64x2_pd(z80, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + (size_t)4*OGs)], _mm512_extractf64x2_pd(z80, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + (size_t)4*OGs)], _mm512_extractf64x2_pd(z80, 3));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)5*OGs)], _mm512_castpd512_pd128(z81));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)5*OGs)], _mm512_extractf64x2_pd(z81, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + (size_t)5*OGs)], _mm512_extractf64x2_pd(z81, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + (size_t)5*OGs)], _mm512_extractf64x2_pd(z81, 3));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)6*OGs)], _mm512_castpd512_pd128(z82));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)6*OGs)], _mm512_extractf64x2_pd(z82, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + (size_t)6*OGs)], _mm512_extractf64x2_pd(z82, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + (size_t)6*OGs)], _mm512_extractf64x2_pd(z82, 3));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)7*OGs)], _mm512_castpd512_pd128(z83));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)7*OGs)], _mm512_extractf64x2_pd(z83, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + (size_t)7*OGs)], _mm512_extractf64x2_pd(z83, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + (size_t)7*OGs)], _mm512_extractf64x2_pd(z83, 3));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)8*OGs)], _mm512_castpd512_pd128(z84));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)8*OGs)], _mm512_extractf64x2_pd(z84, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + (size_t)8*OGs)], _mm512_extractf64x2_pd(z84, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + (size_t)8*OGs)], _mm512_extractf64x2_pd(z84, 3));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)9*OGs)], _mm512_castpd512_pd128(z85));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)9*OGs)], _mm512_extractf64x2_pd(z85, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + (size_t)9*OGs)], _mm512_extractf64x2_pd(z85, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + (size_t)9*OGs)], _mm512_extractf64x2_pd(z85, 3));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)10*OGs)], _mm512_castpd512_pd128(z86));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)10*OGs)], _mm512_extractf64x2_pd(z86, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + (size_t)10*OGs)], _mm512_extractf64x2_pd(z86, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + (size_t)10*OGs)], _mm512_extractf64x2_pd(z86, 3));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)11*OGs)], _mm512_castpd512_pd128(z87));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)11*OGs)], _mm512_extractf64x2_pd(z87, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + (size_t)11*OGs)], _mm512_extractf64x2_pd(z87, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + (size_t)11*OGs)], _mm512_extractf64x2_pd(z87, 3));
    }
    /* odd-count tail: same DAG at VEX-128, one complex per iteration */
    for (; k < count; ++k) {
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
        const __m128d z17 = _mm_mul_pd(_ZW6_c, z14);
        const __m128d z15 = _mm_add_pd(z0, z12);
        const __m128d z18 = _mm_sub_pd(z16, z17);
        const __m128d z19 = _mm_add_pd(z16, z17);
        const __m128d z37 = _mm_sub_pd(z5, z9);
        const __m128d z36 = _mm_add_pd(z5, z9);
        const __m128d z38 = _mm_xor_pd(_mm_permute_pd(z37, 0x1), _M_RE_n);
        const __m128d z40 = _mm_fnmadd_pd(_mm_set1_pd(0.49999999999999978), z36, z1);
        const __m128d z41 = _mm_mul_pd(_ZW6_c, z38);
        const __m128d z39 = _mm_add_pd(z1, z36);
        const __m128d z42 = _mm_sub_pd(z40, z41);
        const __m128d z43 = _mm_add_pd(z40, z41);
        const __m128d z21 = _mm_sub_pd(z6, z10);
        const __m128d z20 = _mm_add_pd(z6, z10);
        const __m128d z22 = _mm_xor_pd(_mm_permute_pd(z21, 0x1), _M_RE_n);
        const __m128d z24 = _mm_fnmadd_pd(_mm_set1_pd(0.49999999999999978), z20, z2);
        const __m128d z25 = _mm_mul_pd(_ZW6_c, z22);
        const __m128d z26 = _mm_sub_pd(z24, z25);
        const __m128d z27 = _mm_add_pd(z24, z25);
        const __m128d z23 = _mm_add_pd(z2, z20);
        const __m128d z30 = _mm_fmadd_pd(_ZW7_c, z27, _mm_mul_pd(_ZW7_s, _mm_permute_pd(z27, 0x1)));
        const __m128d z33 = _mm_fmadd_pd(_ZW8_c, z26, _mm_mul_pd(_ZW8_s, _mm_permute_pd(z26, 0x1)));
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
        const __m128d z49 = _mm_mul_pd(_ZW6_c, z46);
        const __m128d z50 = _mm_sub_pd(z48, z49);
        const __m128d z51 = _mm_add_pd(z48, z49);
        const __m128d z47 = _mm_add_pd(z3, z44);
        const __m128d z54 = _mm_fmadd_pd(_ZW7_c, z51, _mm_mul_pd(_ZW7_s, _mm_permute_pd(z51, 0x1)));
        const __m128d z57 = _mm_fmadd_pd(_ZW8_c, z50, _mm_mul_pd(_ZW8_s, _mm_permute_pd(z50, 0x1)));
        const __m128d z52 = _mm_sub_pd(z39, z47);
        const __m128d z55 = _mm_sub_pd(z43, z54);
        const __m128d z56 = _mm_add_pd(z43, z54);
        const __m128d z58 = _mm_sub_pd(z42, z57);
        const __m128d z59 = _mm_add_pd(z42, z57);
        const __m128d z53 = _mm_add_pd(z39, z47);
        const __m128d z61 = _mm_add_pd(z29, z53);
        const __m128d z62 = _mm_fmadd_pd(_ZW9_c, z56, _mm_mul_pd(_ZW9_s, _mm_permute_pd(z56, 0x1)));
        const __m128d z65 = _mm_fmadd_pd(_ZW7_c, z59, _mm_mul_pd(_ZW7_s, _mm_permute_pd(z59, 0x1)));
        const __m128d z71 = _mm_fmadd_pd(_ZW8_c, z55, _mm_mul_pd(_ZW8_s, _mm_permute_pd(z55, 0x1)));
        const __m128d z74 = _mm_fmadd_pd(_ZW10_c, z58, _mm_mul_pd(_ZW10_s, _mm_permute_pd(z58, 0x1)));
        const __m128d z60 = _mm_sub_pd(z29, z53);
        const __m128d z82 = _mm_fmadd_pd(_mm_loadu_pd(&twp[80]), z60, _mm_mul_pd(_mm_loadu_pd(&twp[88]), _mm_permute_pd(z60, 0x1)));
        const __m128d z69 = _mm_fnmadd_pd(_ZW11_s, _mm_permute_pd(z52, 0x1), z28);
        const __m128d z85 = _mm_fmadd_pd(_mm_loadu_pd(&twp[128]), z69, _mm_mul_pd(_mm_loadu_pd(&twp[136]), _mm_permute_pd(z69, 0x1)));
        const __m128d z70 = _mm_fmadd_pd(_ZW11_s, _mm_permute_pd(z52, 0x1), z28);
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
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)0*OGs)], z61);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)1*OGs)], z77);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)2*OGs)], z78);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)3*OGs)], z79);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)4*OGs)], z80);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)5*OGs)], z81);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)6*OGs)], z82);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)7*OGs)], z83);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)8*OGs)], z84);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)9*OGs)], z85);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)10*OGs)], z86);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)11*OGs)], z87);
    }
}
