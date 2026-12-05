/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix16_z_t2tg_bwd_avx512 - a 16-point backward DFT with twiddles, stored transposed with its
 * outputs a stride apart.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns k: the backward DFT of the 16 legs zin[2*(l*Ls + k)] is taken,
 *   and then output p, for p = 1..15, is multiplied by its twiddle. Output p of column k goes to
 *   zout[2*(k*OLs + p*OGs)]. The outputs of one column stand OGs apart: this is a middle stage of
 *   a backward chain, and the next stage reads its legs at that stride. The backward DFT is not
 *   normalized.
 *   tw_re is a stream of twiddle records, one set for each group of 4 columns: for each leg 1..15
 *   one record of 16 values, the cosines of the columns, each twice, and then their sines with
 *   alternating sign, [c c ..][-s +s ..]. A set is 240 values, and the kernel reads the set of
 *   its group of columns. A twiddle costs one fused multiply-add and one swap of the real and the
 *   imaginary parts. The caller passes the conjugated table: the conjugation is in the table, not
 *   in the kernel. tw_im is not used.
 *   Any count of at least 1. The main loop takes 4 columns for each iteration; what it leaves:
 *   one column at a time in 128-bit vectors.
 *
 * Figures, one iteration of the main loop: 4 columns
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             111: 41 add/sub, 19 mul, 48 fused multiply-add, 3 sign flips
 *   shuffles               87
 *   loads / stores         46 / 64
 *   values alive at once   18 at most, in the order written
 *   stack, GCC 16.2 -O3    2 stores, 2 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 16 --cil-t2 --cil-turnst-gs --cil-bwd --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m512d _M_RE = { -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0 };  /* negate re lanes: x*(+i) */
static const __m128d _M_RE_n = { -0.0, 0.0 };  /* tail twin */
static const __m512d _ZW0_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW0_s = { -1, 1, -1, 1, -1, 1, -1, 1 };
static const __m512d _ZW1_c = { 0.92387953251128674, 0.92387953251128674, 0.92387953251128674, 0.92387953251128674, 0.92387953251128674, 0.92387953251128674, 0.92387953251128674, 0.92387953251128674 };
static const __m512d _ZW1_s = { -0.38268343236508978, 0.38268343236508978, -0.38268343236508978, 0.38268343236508978, -0.38268343236508978, 0.38268343236508978, -0.38268343236508978, 0.38268343236508978 };
static const __m512d _ZW2_c = { 0.38268343236508984, 0.38268343236508984, 0.38268343236508984, 0.38268343236508984, 0.38268343236508984, 0.38268343236508984, 0.38268343236508984, 0.38268343236508984 };
static const __m512d _ZW2_s = { -0.92387953251128674, 0.92387953251128674, -0.92387953251128674, 0.92387953251128674, -0.92387953251128674, 0.92387953251128674, -0.92387953251128674, 0.92387953251128674 };
static const __m512d _ZW3_c = { -0.38268343236508973, -0.38268343236508973, -0.38268343236508973, -0.38268343236508973, -0.38268343236508973, -0.38268343236508973, -0.38268343236508973, -0.38268343236508973 };
static const __m512d _ZW3_s = { -0.92387953251128674, 0.92387953251128674, -0.92387953251128674, 0.92387953251128674, -0.92387953251128674, 0.92387953251128674, -0.92387953251128674, 0.92387953251128674 };
static const __m512d _ZW4_c = { -0.92387953251128674, -0.92387953251128674, -0.92387953251128674, -0.92387953251128674, -0.92387953251128674, -0.92387953251128674, -0.92387953251128674, -0.92387953251128674 };
static const __m512d _ZW4_s = { -0.38268343236508989, 0.38268343236508989, -0.38268343236508989, 0.38268343236508989, -0.38268343236508989, 0.38268343236508989, -0.38268343236508989, 0.38268343236508989 };
static const __m128d _ZW5_c = { 1, 1 };
static const __m128d _ZW5_s = { -1, 1 };
static const __m128d _ZW6_c = { 0.92387953251128674, 0.92387953251128674 };
static const __m128d _ZW6_s = { -0.38268343236508978, 0.38268343236508978 };
static const __m128d _ZW7_c = { 0.38268343236508984, 0.38268343236508984 };
static const __m128d _ZW7_s = { -0.92387953251128674, 0.92387953251128674 };
static const __m128d _ZW8_c = { -0.38268343236508973, -0.38268343236508973 };
static const __m128d _ZW8_s = { -0.92387953251128674, 0.92387953251128674 };
static const __m128d _ZW9_c = { -0.92387953251128674, -0.92387953251128674 };
static const __m128d _ZW9_s = { -0.38268343236508989, 0.38268343236508989 };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix16_z_t2tg_bwd_avx512(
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
        const double *twp = tw_re + (k / 4) * (size_t)240;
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
        const __m512d z12 = _mm512_loadu_pd(&zin[2*((size_t)12*Ls + k)]);
        const __m512d z13 = _mm512_loadu_pd(&zin[2*((size_t)13*Ls + k)]);
        const __m512d z14 = _mm512_loadu_pd(&zin[2*((size_t)14*Ls + k)]);
        const __m512d z15 = _mm512_loadu_pd(&zin[2*((size_t)15*Ls + k)]);
        const __m512d z16 = _mm512_sub_pd(z0, z8);
        const __m512d z17 = _mm512_add_pd(z0, z8);
        const __m512d z48 = _mm512_add_pd(z1, z9);
        const __m512d z47 = _mm512_sub_pd(z1, z9);
        const __m512d z25 = _mm512_sub_pd(z2, z10);
        const __m512d z26 = _mm512_add_pd(z2, z10);
        const __m512d z56 = _mm512_sub_pd(z3, z11);
        const __m512d z57 = _mm512_add_pd(z3, z11);
        const __m512d z18 = _mm512_sub_pd(z4, z12);
        const __m512d z19 = _mm512_add_pd(z4, z12);
        const __m512d z20 = _mm512_sub_pd(z17, z19);
        const __m512d z21 = _mm512_add_pd(z17, z19);
        const __m512d z23 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z18, 0x55), z16);
        const __m512d z24 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z18, 0x55), z16);
        const __m512d z49 = _mm512_sub_pd(z5, z13);
        const __m512d z50 = _mm512_add_pd(z5, z13);
        const __m512d z51 = _mm512_sub_pd(z48, z50);
        const __m512d z52 = _mm512_add_pd(z48, z50);
        const __m512d z54 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z49, 0x55), z47);
        const __m512d z55 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z49, 0x55), z47);
        const __m512d z27 = _mm512_sub_pd(z6, z14);
        const __m512d z28 = _mm512_add_pd(z6, z14);
        const __m512d z32 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z27, 0x55), z25);
        const __m512d z33 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z27, 0x55), z25);
        const __m512d z29 = _mm512_sub_pd(z26, z28);
        const __m512d z43 = _mm512_xor_pd(_mm512_permute_pd(z32, 0x55), _M_RE);
        const __m512d z30 = _mm512_add_pd(z26, z28);
        const __m512d z37 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z33, 0x55), z33);
        const __m512d z44 = _mm512_sub_pd(z43, z32);
        const __m512d z34 = _mm512_sub_pd(z21, z30);
        const __m512d z35 = _mm512_add_pd(z21, z30);
        const __m512d z38 = _mm512_fnmadd_pd(_mm512_set1_pd(0.70710678118654757), z37, z24);
        const __m512d z39 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654757), z37, z24);
        const __m512d z41 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z29, 0x55), z20);
        const __m512d z42 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z29, 0x55), z20);
        const __m512d z45 = _mm512_fnmadd_pd(_mm512_set1_pd(0.70710678118654757), z44, z23);
        const __m512d z46 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654757), z44, z23);
        const __m512d z58 = _mm512_sub_pd(z7, z15);
        const __m512d z59 = _mm512_add_pd(z7, z15);
        const __m512d z60 = _mm512_sub_pd(z57, z59);
        const __m512d z63 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z58, 0x55), z56);
        const __m512d z64 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z58, 0x55), z56);
        const __m512d z74 = _mm512_xor_pd(_mm512_permute_pd(z63, 0x55), _M_RE);
        const __m512d z61 = _mm512_add_pd(z57, z59);
        const __m512d z68 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z64, 0x55), z64);
        const __m512d z72 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z60, 0x55), z51);
        const __m512d z73 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z60, 0x55), z51);
        const __m512d z75 = _mm512_sub_pd(z74, z63);
        const __m512d z65 = _mm512_sub_pd(z52, z61);
        const __m512d z69 = _mm512_fnmadd_pd(_mm512_set1_pd(0.70710678118654757), z68, z55);
        const __m512d z70 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654757), z68, z55);
        const __m512d z76 = _mm512_fnmadd_pd(_mm512_set1_pd(0.70710678118654757), z75, z54);
        const __m512d z77 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654757), z75, z54);
        const __m512d z96 = _mm512_xor_pd(_mm512_permute_pd(z72, 0x55), _M_RE);
        const __m512d z66 = _mm512_add_pd(z52, z61);
        const __m512d z79 = _mm512_add_pd(z35, z66);
        const __m512d z80 = _mm512_fmadd_pd(_ZW1_c, z70, _mm512_mul_pd(_ZW1_s, _mm512_permute_pd(z70, 0x55)));
        const __m512d z87 = _mm512_fmadd_pd(_ZW2_c, z77, _mm512_mul_pd(_ZW2_s, _mm512_permute_pd(z77, 0x55)));
        const __m512d z93 = _mm512_fmadd_pd(_ZW3_c, z69, _mm512_mul_pd(_ZW3_s, _mm512_permute_pd(z69, 0x55)));
        const __m512d z100 = _mm512_fmadd_pd(_ZW4_c, z76, _mm512_mul_pd(_ZW4_s, _mm512_permute_pd(z76, 0x55)));
        const __m512d z84 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z73, 0x55), z73);
        const __m512d z97 = _mm512_sub_pd(z96, z72);
        const __m512d z78 = _mm512_sub_pd(z35, z66);
        const __m512d z110 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[112]), z78, _mm512_mul_pd(_mm512_loadu_pd(&twp[120]), _mm512_permute_pd(z78, 0x55)));
        const __m512d z81 = _mm512_sub_pd(z39, z80);
        const __m512d z111 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[128]), z81, _mm512_mul_pd(_mm512_loadu_pd(&twp[136]), _mm512_permute_pd(z81, 0x55)));
        const __m512d z82 = _mm512_add_pd(z39, z80);
        const __m512d z103 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[0]), z82, _mm512_mul_pd(_mm512_loadu_pd(&twp[8]), _mm512_permute_pd(z82, 0x55)));
        const __m512d z85 = _mm512_fnmadd_pd(_mm512_set1_pd(0.70710678118654757), z84, z42);
        const __m512d z112 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[144]), z85, _mm512_mul_pd(_mm512_loadu_pd(&twp[152]), _mm512_permute_pd(z85, 0x55)));
        const __m512d z86 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654757), z84, z42);
        const __m512d z104 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[16]), z86, _mm512_mul_pd(_mm512_loadu_pd(&twp[24]), _mm512_permute_pd(z86, 0x55)));
        const __m512d z88 = _mm512_sub_pd(z46, z87);
        const __m512d z113 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[160]), z88, _mm512_mul_pd(_mm512_loadu_pd(&twp[168]), _mm512_permute_pd(z88, 0x55)));
        const __m512d z89 = _mm512_add_pd(z46, z87);
        const __m512d z105 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[32]), z89, _mm512_mul_pd(_mm512_loadu_pd(&twp[40]), _mm512_permute_pd(z89, 0x55)));
        const __m512d z91 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z65, 0x55), z34);
        const __m512d z114 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[176]), z91, _mm512_mul_pd(_mm512_loadu_pd(&twp[184]), _mm512_permute_pd(z91, 0x55)));
        const __m512d z92 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z65, 0x55), z34);
        const __m512d z106 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[48]), z92, _mm512_mul_pd(_mm512_loadu_pd(&twp[56]), _mm512_permute_pd(z92, 0x55)));
        const __m512d z94 = _mm512_sub_pd(z38, z93);
        const __m512d z115 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[192]), z94, _mm512_mul_pd(_mm512_loadu_pd(&twp[200]), _mm512_permute_pd(z94, 0x55)));
        const __m512d z95 = _mm512_add_pd(z38, z93);
        const __m512d z107 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[64]), z95, _mm512_mul_pd(_mm512_loadu_pd(&twp[72]), _mm512_permute_pd(z95, 0x55)));
        const __m512d z98 = _mm512_fnmadd_pd(_mm512_set1_pd(0.70710678118654757), z97, z41);
        const __m512d z116 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[208]), z98, _mm512_mul_pd(_mm512_loadu_pd(&twp[216]), _mm512_permute_pd(z98, 0x55)));
        const __m512d z99 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654757), z97, z41);
        const __m512d z108 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[80]), z99, _mm512_mul_pd(_mm512_loadu_pd(&twp[88]), _mm512_permute_pd(z99, 0x55)));
        const __m512d z101 = _mm512_sub_pd(z45, z100);
        const __m512d z117 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[224]), z101, _mm512_mul_pd(_mm512_loadu_pd(&twp[232]), _mm512_permute_pd(z101, 0x55)));
        const __m512d z102 = _mm512_add_pd(z45, z100);
        const __m512d z109 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[96]), z102, _mm512_mul_pd(_mm512_loadu_pd(&twp[104]), _mm512_permute_pd(z102, 0x55)));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)0*OGs)], _mm512_castpd512_pd128(z79));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)0*OGs)], _mm512_extractf64x2_pd(z79, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + (size_t)0*OGs)], _mm512_extractf64x2_pd(z79, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + (size_t)0*OGs)], _mm512_extractf64x2_pd(z79, 3));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)1*OGs)], _mm512_castpd512_pd128(z103));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)1*OGs)], _mm512_extractf64x2_pd(z103, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + (size_t)1*OGs)], _mm512_extractf64x2_pd(z103, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + (size_t)1*OGs)], _mm512_extractf64x2_pd(z103, 3));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)2*OGs)], _mm512_castpd512_pd128(z104));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)2*OGs)], _mm512_extractf64x2_pd(z104, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + (size_t)2*OGs)], _mm512_extractf64x2_pd(z104, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + (size_t)2*OGs)], _mm512_extractf64x2_pd(z104, 3));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)3*OGs)], _mm512_castpd512_pd128(z105));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)3*OGs)], _mm512_extractf64x2_pd(z105, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + (size_t)3*OGs)], _mm512_extractf64x2_pd(z105, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + (size_t)3*OGs)], _mm512_extractf64x2_pd(z105, 3));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)4*OGs)], _mm512_castpd512_pd128(z106));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)4*OGs)], _mm512_extractf64x2_pd(z106, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + (size_t)4*OGs)], _mm512_extractf64x2_pd(z106, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + (size_t)4*OGs)], _mm512_extractf64x2_pd(z106, 3));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)5*OGs)], _mm512_castpd512_pd128(z107));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)5*OGs)], _mm512_extractf64x2_pd(z107, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + (size_t)5*OGs)], _mm512_extractf64x2_pd(z107, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + (size_t)5*OGs)], _mm512_extractf64x2_pd(z107, 3));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)6*OGs)], _mm512_castpd512_pd128(z108));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)6*OGs)], _mm512_extractf64x2_pd(z108, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + (size_t)6*OGs)], _mm512_extractf64x2_pd(z108, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + (size_t)6*OGs)], _mm512_extractf64x2_pd(z108, 3));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)7*OGs)], _mm512_castpd512_pd128(z109));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)7*OGs)], _mm512_extractf64x2_pd(z109, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + (size_t)7*OGs)], _mm512_extractf64x2_pd(z109, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + (size_t)7*OGs)], _mm512_extractf64x2_pd(z109, 3));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)8*OGs)], _mm512_castpd512_pd128(z110));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)8*OGs)], _mm512_extractf64x2_pd(z110, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + (size_t)8*OGs)], _mm512_extractf64x2_pd(z110, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + (size_t)8*OGs)], _mm512_extractf64x2_pd(z110, 3));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)9*OGs)], _mm512_castpd512_pd128(z111));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)9*OGs)], _mm512_extractf64x2_pd(z111, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + (size_t)9*OGs)], _mm512_extractf64x2_pd(z111, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + (size_t)9*OGs)], _mm512_extractf64x2_pd(z111, 3));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)10*OGs)], _mm512_castpd512_pd128(z112));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)10*OGs)], _mm512_extractf64x2_pd(z112, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + (size_t)10*OGs)], _mm512_extractf64x2_pd(z112, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + (size_t)10*OGs)], _mm512_extractf64x2_pd(z112, 3));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)11*OGs)], _mm512_castpd512_pd128(z113));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)11*OGs)], _mm512_extractf64x2_pd(z113, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + (size_t)11*OGs)], _mm512_extractf64x2_pd(z113, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + (size_t)11*OGs)], _mm512_extractf64x2_pd(z113, 3));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)12*OGs)], _mm512_castpd512_pd128(z114));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)12*OGs)], _mm512_extractf64x2_pd(z114, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + (size_t)12*OGs)], _mm512_extractf64x2_pd(z114, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + (size_t)12*OGs)], _mm512_extractf64x2_pd(z114, 3));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)13*OGs)], _mm512_castpd512_pd128(z115));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)13*OGs)], _mm512_extractf64x2_pd(z115, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + (size_t)13*OGs)], _mm512_extractf64x2_pd(z115, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + (size_t)13*OGs)], _mm512_extractf64x2_pd(z115, 3));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)14*OGs)], _mm512_castpd512_pd128(z116));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)14*OGs)], _mm512_extractf64x2_pd(z116, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + (size_t)14*OGs)], _mm512_extractf64x2_pd(z116, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + (size_t)14*OGs)], _mm512_extractf64x2_pd(z116, 3));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)15*OGs)], _mm512_castpd512_pd128(z117));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)15*OGs)], _mm512_extractf64x2_pd(z117, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + (size_t)15*OGs)], _mm512_extractf64x2_pd(z117, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + (size_t)15*OGs)], _mm512_extractf64x2_pd(z117, 3));
    }
    /* odd-count tail: same DAG at VEX-128, one complex per iteration */
    for (; k < count; ++k) {
        const double *twp = tw_re + (k / 4) * (size_t)240 + 2 * (k % 4);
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
        const __m128d z12 = _mm_loadu_pd(&zin[2*((size_t)12*Ls + k)]);
        const __m128d z13 = _mm_loadu_pd(&zin[2*((size_t)13*Ls + k)]);
        const __m128d z14 = _mm_loadu_pd(&zin[2*((size_t)14*Ls + k)]);
        const __m128d z15 = _mm_loadu_pd(&zin[2*((size_t)15*Ls + k)]);
        const __m128d z16 = _mm_sub_pd(z0, z8);
        const __m128d z17 = _mm_add_pd(z0, z8);
        const __m128d z48 = _mm_add_pd(z1, z9);
        const __m128d z47 = _mm_sub_pd(z1, z9);
        const __m128d z25 = _mm_sub_pd(z2, z10);
        const __m128d z26 = _mm_add_pd(z2, z10);
        const __m128d z56 = _mm_sub_pd(z3, z11);
        const __m128d z57 = _mm_add_pd(z3, z11);
        const __m128d z18 = _mm_sub_pd(z4, z12);
        const __m128d z19 = _mm_add_pd(z4, z12);
        const __m128d z20 = _mm_sub_pd(z17, z19);
        const __m128d z21 = _mm_add_pd(z17, z19);
        const __m128d z23 = _mm_fnmadd_pd(_ZW5_s, _mm_permute_pd(z18, 0x1), z16);
        const __m128d z24 = _mm_fmadd_pd(_ZW5_s, _mm_permute_pd(z18, 0x1), z16);
        const __m128d z49 = _mm_sub_pd(z5, z13);
        const __m128d z50 = _mm_add_pd(z5, z13);
        const __m128d z51 = _mm_sub_pd(z48, z50);
        const __m128d z52 = _mm_add_pd(z48, z50);
        const __m128d z54 = _mm_fnmadd_pd(_ZW5_s, _mm_permute_pd(z49, 0x1), z47);
        const __m128d z55 = _mm_fmadd_pd(_ZW5_s, _mm_permute_pd(z49, 0x1), z47);
        const __m128d z27 = _mm_sub_pd(z6, z14);
        const __m128d z28 = _mm_add_pd(z6, z14);
        const __m128d z32 = _mm_fnmadd_pd(_ZW5_s, _mm_permute_pd(z27, 0x1), z25);
        const __m128d z33 = _mm_fmadd_pd(_ZW5_s, _mm_permute_pd(z27, 0x1), z25);
        const __m128d z29 = _mm_sub_pd(z26, z28);
        const __m128d z43 = _mm_xor_pd(_mm_permute_pd(z32, 0x1), _M_RE_n);
        const __m128d z30 = _mm_add_pd(z26, z28);
        const __m128d z37 = _mm_fmadd_pd(_ZW5_s, _mm_permute_pd(z33, 0x1), z33);
        const __m128d z44 = _mm_sub_pd(z43, z32);
        const __m128d z34 = _mm_sub_pd(z21, z30);
        const __m128d z35 = _mm_add_pd(z21, z30);
        const __m128d z38 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z37, z24);
        const __m128d z39 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z37, z24);
        const __m128d z41 = _mm_fnmadd_pd(_ZW5_s, _mm_permute_pd(z29, 0x1), z20);
        const __m128d z42 = _mm_fmadd_pd(_ZW5_s, _mm_permute_pd(z29, 0x1), z20);
        const __m128d z45 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z44, z23);
        const __m128d z46 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z44, z23);
        const __m128d z58 = _mm_sub_pd(z7, z15);
        const __m128d z59 = _mm_add_pd(z7, z15);
        const __m128d z60 = _mm_sub_pd(z57, z59);
        const __m128d z63 = _mm_fnmadd_pd(_ZW5_s, _mm_permute_pd(z58, 0x1), z56);
        const __m128d z64 = _mm_fmadd_pd(_ZW5_s, _mm_permute_pd(z58, 0x1), z56);
        const __m128d z74 = _mm_xor_pd(_mm_permute_pd(z63, 0x1), _M_RE_n);
        const __m128d z61 = _mm_add_pd(z57, z59);
        const __m128d z68 = _mm_fmadd_pd(_ZW5_s, _mm_permute_pd(z64, 0x1), z64);
        const __m128d z72 = _mm_fnmadd_pd(_ZW5_s, _mm_permute_pd(z60, 0x1), z51);
        const __m128d z73 = _mm_fmadd_pd(_ZW5_s, _mm_permute_pd(z60, 0x1), z51);
        const __m128d z75 = _mm_sub_pd(z74, z63);
        const __m128d z65 = _mm_sub_pd(z52, z61);
        const __m128d z69 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z68, z55);
        const __m128d z70 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z68, z55);
        const __m128d z76 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z75, z54);
        const __m128d z77 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z75, z54);
        const __m128d z96 = _mm_xor_pd(_mm_permute_pd(z72, 0x1), _M_RE_n);
        const __m128d z66 = _mm_add_pd(z52, z61);
        const __m128d z79 = _mm_add_pd(z35, z66);
        const __m128d z80 = _mm_fmadd_pd(_ZW6_c, z70, _mm_mul_pd(_ZW6_s, _mm_permute_pd(z70, 0x1)));
        const __m128d z87 = _mm_fmadd_pd(_ZW7_c, z77, _mm_mul_pd(_ZW7_s, _mm_permute_pd(z77, 0x1)));
        const __m128d z93 = _mm_fmadd_pd(_ZW8_c, z69, _mm_mul_pd(_ZW8_s, _mm_permute_pd(z69, 0x1)));
        const __m128d z100 = _mm_fmadd_pd(_ZW9_c, z76, _mm_mul_pd(_ZW9_s, _mm_permute_pd(z76, 0x1)));
        const __m128d z84 = _mm_fmadd_pd(_ZW5_s, _mm_permute_pd(z73, 0x1), z73);
        const __m128d z97 = _mm_sub_pd(z96, z72);
        const __m128d z78 = _mm_sub_pd(z35, z66);
        const __m128d z110 = _mm_fmadd_pd(_mm_loadu_pd(&twp[112]), z78, _mm_mul_pd(_mm_loadu_pd(&twp[120]), _mm_permute_pd(z78, 0x1)));
        const __m128d z81 = _mm_sub_pd(z39, z80);
        const __m128d z111 = _mm_fmadd_pd(_mm_loadu_pd(&twp[128]), z81, _mm_mul_pd(_mm_loadu_pd(&twp[136]), _mm_permute_pd(z81, 0x1)));
        const __m128d z82 = _mm_add_pd(z39, z80);
        const __m128d z103 = _mm_fmadd_pd(_mm_loadu_pd(&twp[0]), z82, _mm_mul_pd(_mm_loadu_pd(&twp[8]), _mm_permute_pd(z82, 0x1)));
        const __m128d z85 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z84, z42);
        const __m128d z112 = _mm_fmadd_pd(_mm_loadu_pd(&twp[144]), z85, _mm_mul_pd(_mm_loadu_pd(&twp[152]), _mm_permute_pd(z85, 0x1)));
        const __m128d z86 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z84, z42);
        const __m128d z104 = _mm_fmadd_pd(_mm_loadu_pd(&twp[16]), z86, _mm_mul_pd(_mm_loadu_pd(&twp[24]), _mm_permute_pd(z86, 0x1)));
        const __m128d z88 = _mm_sub_pd(z46, z87);
        const __m128d z113 = _mm_fmadd_pd(_mm_loadu_pd(&twp[160]), z88, _mm_mul_pd(_mm_loadu_pd(&twp[168]), _mm_permute_pd(z88, 0x1)));
        const __m128d z89 = _mm_add_pd(z46, z87);
        const __m128d z105 = _mm_fmadd_pd(_mm_loadu_pd(&twp[32]), z89, _mm_mul_pd(_mm_loadu_pd(&twp[40]), _mm_permute_pd(z89, 0x1)));
        const __m128d z91 = _mm_fnmadd_pd(_ZW5_s, _mm_permute_pd(z65, 0x1), z34);
        const __m128d z114 = _mm_fmadd_pd(_mm_loadu_pd(&twp[176]), z91, _mm_mul_pd(_mm_loadu_pd(&twp[184]), _mm_permute_pd(z91, 0x1)));
        const __m128d z92 = _mm_fmadd_pd(_ZW5_s, _mm_permute_pd(z65, 0x1), z34);
        const __m128d z106 = _mm_fmadd_pd(_mm_loadu_pd(&twp[48]), z92, _mm_mul_pd(_mm_loadu_pd(&twp[56]), _mm_permute_pd(z92, 0x1)));
        const __m128d z94 = _mm_sub_pd(z38, z93);
        const __m128d z115 = _mm_fmadd_pd(_mm_loadu_pd(&twp[192]), z94, _mm_mul_pd(_mm_loadu_pd(&twp[200]), _mm_permute_pd(z94, 0x1)));
        const __m128d z95 = _mm_add_pd(z38, z93);
        const __m128d z107 = _mm_fmadd_pd(_mm_loadu_pd(&twp[64]), z95, _mm_mul_pd(_mm_loadu_pd(&twp[72]), _mm_permute_pd(z95, 0x1)));
        const __m128d z98 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z97, z41);
        const __m128d z116 = _mm_fmadd_pd(_mm_loadu_pd(&twp[208]), z98, _mm_mul_pd(_mm_loadu_pd(&twp[216]), _mm_permute_pd(z98, 0x1)));
        const __m128d z99 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z97, z41);
        const __m128d z108 = _mm_fmadd_pd(_mm_loadu_pd(&twp[80]), z99, _mm_mul_pd(_mm_loadu_pd(&twp[88]), _mm_permute_pd(z99, 0x1)));
        const __m128d z101 = _mm_sub_pd(z45, z100);
        const __m128d z117 = _mm_fmadd_pd(_mm_loadu_pd(&twp[224]), z101, _mm_mul_pd(_mm_loadu_pd(&twp[232]), _mm_permute_pd(z101, 0x1)));
        const __m128d z102 = _mm_add_pd(z45, z100);
        const __m128d z109 = _mm_fmadd_pd(_mm_loadu_pd(&twp[96]), z102, _mm_mul_pd(_mm_loadu_pd(&twp[104]), _mm_permute_pd(z102, 0x1)));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)0*OGs)], z79);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)1*OGs)], z103);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)2*OGs)], z104);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)3*OGs)], z105);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)4*OGs)], z106);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)5*OGs)], z107);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)6*OGs)], z108);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)7*OGs)], z109);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)8*OGs)], z110);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)9*OGs)], z111);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)10*OGs)], z112);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)11*OGs)], z113);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)12*OGs)], z114);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)13*OGs)], z115);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)14*OGs)], z116);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)15*OGs)], z117);
    }
}
