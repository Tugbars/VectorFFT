/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix16_z_n1tr_fwd_avx512 - a 16-point forward DFT on interleaved complex data, stored
 * transposed.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns k: the forward DFT of the 16 values zin[2*(l*Ls + k)], l = 0..15.
 *   Output p of column k goes to zout[2*(k*OLs + p)]. The outputs of one column are adjacent, so
 *   the next pass reads whole columns and no pass transposes. No twiddle table: tw_re and tw_im
 *   are not used.
 *   One call runs count / Ls rows: `count` is the total number of columns, the rows times Ls, and
 *   Ls is both the stride between the legs and the number of columns of a row. A row of the input
 *   starts Gs after the one before it, and a row of the output OGs after.
 *   Any count of at least 1. The main loop takes 4 columns for each iteration; what it leaves:
 *   one column at a time in 128-bit vectors.
 *
 * Figures, one iteration of the main loop: 4 columns
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             81: 41 add/sub, 4 mul, 33 fused multiply-add, 3 sign flips
 *   shuffles               56
 *   loads / stores         16 / 16
 *   values alive at once   18 at most, in the order written
 *   stack, GCC 16.2 -O3    1 store, 1 read (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 16 --cil-n1t --cil-rowloop --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m512d _M_IM = { 0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0 };  /* negate im lanes: x*(-i) */
static const __m128d _M_IM_n = { 0.0, -0.0 };  /* tail twin */
static const __m512d _ZW0_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW0_s = { -1, 1, -1, 1, -1, 1, -1, 1 };
static const __m512d _ZW1_c = { 0.92387953251128674, 0.92387953251128674, 0.92387953251128674, 0.92387953251128674, 0.92387953251128674, 0.92387953251128674, 0.92387953251128674, 0.92387953251128674 };
static const __m512d _ZW1_s = { 0.38268343236508978, -0.38268343236508978, 0.38268343236508978, -0.38268343236508978, 0.38268343236508978, -0.38268343236508978, 0.38268343236508978, -0.38268343236508978 };
static const __m512d _ZW2_c = { 0.38268343236508984, 0.38268343236508984, 0.38268343236508984, 0.38268343236508984, 0.38268343236508984, 0.38268343236508984, 0.38268343236508984, 0.38268343236508984 };
static const __m512d _ZW2_s = { 0.92387953251128674, -0.92387953251128674, 0.92387953251128674, -0.92387953251128674, 0.92387953251128674, -0.92387953251128674, 0.92387953251128674, -0.92387953251128674 };
static const __m512d _ZW3_c = { -0.38268343236508973, -0.38268343236508973, -0.38268343236508973, -0.38268343236508973, -0.38268343236508973, -0.38268343236508973, -0.38268343236508973, -0.38268343236508973 };
static const __m512d _ZW3_s = { 0.92387953251128674, -0.92387953251128674, 0.92387953251128674, -0.92387953251128674, 0.92387953251128674, -0.92387953251128674, 0.92387953251128674, -0.92387953251128674 };
static const __m512d _ZW4_c = { -0.92387953251128674, -0.92387953251128674, -0.92387953251128674, -0.92387953251128674, -0.92387953251128674, -0.92387953251128674, -0.92387953251128674, -0.92387953251128674 };
static const __m512d _ZW4_s = { 0.38268343236508989, -0.38268343236508989, 0.38268343236508989, -0.38268343236508989, 0.38268343236508989, -0.38268343236508989, 0.38268343236508989, -0.38268343236508989 };
static const __m128d _ZW5_c = { 1, 1 };
static const __m128d _ZW5_s = { -1, 1 };
static const __m128d _ZW6_c = { 0.92387953251128674, 0.92387953251128674 };
static const __m128d _ZW6_s = { 0.38268343236508978, -0.38268343236508978 };
static const __m128d _ZW7_c = { 0.38268343236508984, 0.38268343236508984 };
static const __m128d _ZW7_s = { 0.92387953251128674, -0.92387953251128674 };
static const __m128d _ZW8_c = { -0.38268343236508973, -0.38268343236508973 };
static const __m128d _ZW8_s = { 0.92387953251128674, -0.92387953251128674 };
static const __m128d _ZW9_c = { -0.92387953251128674, -0.92387953251128674 };
static const __m128d _ZW9_s = { 0.38268343236508989, -0.38268343236508989 };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix16_z_n1tr_fwd_avx512(
    const double * __restrict__ zin,
    const double * __restrict__ zin_unused,
    double       * __restrict__ zout,
    double       * __restrict__ zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im; (void)Gs; (void)OGs; (void)tw_re;
    const size_t rows_ = count / Ls, cnt_ = Ls;   /* the ROW LOOP: rows x Ls lanes, in pitch Gs, out pitch OGs */
    for (size_t r_ = 0; r_ < rows_; r_++) {
    size_t k = 0;
    for (; k + 4 <= cnt_; k += 4) {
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
        const __m512d z23 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z18, 0x55), z16);
        const __m512d z24 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z18, 0x55), z16);
        const __m512d z49 = _mm512_sub_pd(z5, z13);
        const __m512d z50 = _mm512_add_pd(z5, z13);
        const __m512d z51 = _mm512_sub_pd(z48, z50);
        const __m512d z52 = _mm512_add_pd(z48, z50);
        const __m512d z54 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z49, 0x55), z47);
        const __m512d z55 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z49, 0x55), z47);
        const __m512d z27 = _mm512_sub_pd(z6, z14);
        const __m512d z28 = _mm512_add_pd(z6, z14);
        const __m512d z32 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z27, 0x55), z25);
        const __m512d z33 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z27, 0x55), z25);
        const __m512d z29 = _mm512_sub_pd(z26, z28);
        const __m512d z43 = _mm512_xor_pd(_mm512_permute_pd(z32, 0x55), _M_IM);
        const __m512d z30 = _mm512_add_pd(z26, z28);
        const __m512d z37 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z33, 0x55), z33);
        const __m512d z44 = _mm512_sub_pd(z43, z32);
        const __m512d z34 = _mm512_sub_pd(z21, z30);
        const __m512d z35 = _mm512_add_pd(z21, z30);
        const __m512d z38 = _mm512_fnmadd_pd(_mm512_set1_pd(0.70710678118654757), z37, z24);
        const __m512d z39 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654757), z37, z24);
        const __m512d z41 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z29, 0x55), z20);
        const __m512d z42 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z29, 0x55), z20);
        const __m512d z45 = _mm512_fnmadd_pd(_mm512_set1_pd(0.70710678118654757), z44, z23);
        const __m512d z46 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654757), z44, z23);
        const __m512d z58 = _mm512_sub_pd(z7, z15);
        const __m512d z59 = _mm512_add_pd(z7, z15);
        const __m512d z60 = _mm512_sub_pd(z57, z59);
        const __m512d z63 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z58, 0x55), z56);
        const __m512d z64 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z58, 0x55), z56);
        const __m512d z74 = _mm512_xor_pd(_mm512_permute_pd(z63, 0x55), _M_IM);
        const __m512d z61 = _mm512_add_pd(z57, z59);
        const __m512d z68 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z64, 0x55), z64);
        const __m512d z72 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z60, 0x55), z51);
        const __m512d z73 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z60, 0x55), z51);
        const __m512d z75 = _mm512_sub_pd(z74, z63);
        const __m512d z65 = _mm512_sub_pd(z52, z61);
        const __m512d z69 = _mm512_fnmadd_pd(_mm512_set1_pd(0.70710678118654757), z68, z55);
        const __m512d z70 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654757), z68, z55);
        const __m512d z76 = _mm512_fnmadd_pd(_mm512_set1_pd(0.70710678118654757), z75, z54);
        const __m512d z77 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654757), z75, z54);
        const __m512d z96 = _mm512_xor_pd(_mm512_permute_pd(z72, 0x55), _M_IM);
        const __m512d z66 = _mm512_add_pd(z52, z61);
        const __m512d z78 = _mm512_sub_pd(z35, z66);
        const __m512d z79 = _mm512_add_pd(z35, z66);
        const __m512d z80 = _mm512_fmadd_pd(_ZW1_c, z70, _mm512_mul_pd(_ZW1_s, _mm512_permute_pd(z70, 0x55)));
        const __m512d z81 = _mm512_sub_pd(z39, z80);
        const __m512d z82 = _mm512_add_pd(z39, z80);
        const __m512d z87 = _mm512_fmadd_pd(_ZW2_c, z77, _mm512_mul_pd(_ZW2_s, _mm512_permute_pd(z77, 0x55)));
        const __m512d z88 = _mm512_sub_pd(z46, z87);
        const __m512d z89 = _mm512_add_pd(z46, z87);
        const __m512d z91 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z65, 0x55), z34);
        const __m512d z92 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z65, 0x55), z34);
        const __m512d z93 = _mm512_fmadd_pd(_ZW3_c, z69, _mm512_mul_pd(_ZW3_s, _mm512_permute_pd(z69, 0x55)));
        const __m512d z94 = _mm512_sub_pd(z38, z93);
        const __m512d z95 = _mm512_add_pd(z38, z93);
        const __m512d z100 = _mm512_fmadd_pd(_ZW4_c, z76, _mm512_mul_pd(_ZW4_s, _mm512_permute_pd(z76, 0x55)));
        const __m512d z101 = _mm512_sub_pd(z45, z100);
        const __m512d z102 = _mm512_add_pd(z45, z100);
        const __m512d z84 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z73, 0x55), z73);
        const __m512d z85 = _mm512_fnmadd_pd(_mm512_set1_pd(0.70710678118654757), z84, z42);
        const __m512d z86 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654757), z84, z42);
        const __m512d z97 = _mm512_sub_pd(z96, z72);
        const __m512d z98 = _mm512_fnmadd_pd(_mm512_set1_pd(0.70710678118654757), z97, z41);
        const __m512d z99 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654757), z97, z41);
        const __m512d z103 = _mm512_shuffle_f64x2(z79, z82, 0x88);
        const __m512d z105 = _mm512_shuffle_f64x2(z86, z89, 0x88);
        const __m512d z104 = _mm512_shuffle_f64x2(z79, z82, 0xDD);
        const __m512d z106 = _mm512_shuffle_f64x2(z86, z89, 0xDD);
        _mm512_storeu_pd(&zout[2*((size_t)k*OLs + 0)], _mm512_shuffle_f64x2(z103, z105, 0x88));
        _mm512_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 0)], _mm512_shuffle_f64x2(z104, z106, 0x88));
        _mm512_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 0)], _mm512_shuffle_f64x2(z103, z105, 0xDD));
        _mm512_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 0)], _mm512_shuffle_f64x2(z104, z106, 0xDD));
        const __m512d z115 = _mm512_shuffle_f64x2(z92, z95, 0x88);
        const __m512d z117 = _mm512_shuffle_f64x2(z99, z102, 0x88);
        const __m512d z116 = _mm512_shuffle_f64x2(z92, z95, 0xDD);
        const __m512d z118 = _mm512_shuffle_f64x2(z99, z102, 0xDD);
        _mm512_storeu_pd(&zout[2*((size_t)k*OLs + 4)], _mm512_shuffle_f64x2(z115, z117, 0x88));
        _mm512_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 4)], _mm512_shuffle_f64x2(z116, z118, 0x88));
        _mm512_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 4)], _mm512_shuffle_f64x2(z115, z117, 0xDD));
        _mm512_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 4)], _mm512_shuffle_f64x2(z116, z118, 0xDD));
        const __m512d z127 = _mm512_shuffle_f64x2(z78, z81, 0x88);
        const __m512d z129 = _mm512_shuffle_f64x2(z85, z88, 0x88);
        const __m512d z128 = _mm512_shuffle_f64x2(z78, z81, 0xDD);
        const __m512d z130 = _mm512_shuffle_f64x2(z85, z88, 0xDD);
        _mm512_storeu_pd(&zout[2*((size_t)k*OLs + 8)], _mm512_shuffle_f64x2(z127, z129, 0x88));
        _mm512_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 8)], _mm512_shuffle_f64x2(z128, z130, 0x88));
        _mm512_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 8)], _mm512_shuffle_f64x2(z127, z129, 0xDD));
        _mm512_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 8)], _mm512_shuffle_f64x2(z128, z130, 0xDD));
        const __m512d z139 = _mm512_shuffle_f64x2(z91, z94, 0x88);
        const __m512d z141 = _mm512_shuffle_f64x2(z98, z101, 0x88);
        const __m512d z140 = _mm512_shuffle_f64x2(z91, z94, 0xDD);
        const __m512d z142 = _mm512_shuffle_f64x2(z98, z101, 0xDD);
        _mm512_storeu_pd(&zout[2*((size_t)k*OLs + 12)], _mm512_shuffle_f64x2(z139, z141, 0x88));
        _mm512_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 12)], _mm512_shuffle_f64x2(z140, z142, 0x88));
        _mm512_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 12)], _mm512_shuffle_f64x2(z139, z141, 0xDD));
        _mm512_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 12)], _mm512_shuffle_f64x2(z140, z142, 0xDD));
    }
    /* odd-count tail: same DAG at VEX-128, one complex per iteration */
    for (; k < cnt_; ++k) {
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
        const __m128d z23 = _mm_fmadd_pd(_ZW5_s, _mm_permute_pd(z18, 0x1), z16);
        const __m128d z24 = _mm_fnmadd_pd(_ZW5_s, _mm_permute_pd(z18, 0x1), z16);
        const __m128d z49 = _mm_sub_pd(z5, z13);
        const __m128d z50 = _mm_add_pd(z5, z13);
        const __m128d z51 = _mm_sub_pd(z48, z50);
        const __m128d z52 = _mm_add_pd(z48, z50);
        const __m128d z54 = _mm_fmadd_pd(_ZW5_s, _mm_permute_pd(z49, 0x1), z47);
        const __m128d z55 = _mm_fnmadd_pd(_ZW5_s, _mm_permute_pd(z49, 0x1), z47);
        const __m128d z27 = _mm_sub_pd(z6, z14);
        const __m128d z28 = _mm_add_pd(z6, z14);
        const __m128d z32 = _mm_fmadd_pd(_ZW5_s, _mm_permute_pd(z27, 0x1), z25);
        const __m128d z33 = _mm_fnmadd_pd(_ZW5_s, _mm_permute_pd(z27, 0x1), z25);
        const __m128d z29 = _mm_sub_pd(z26, z28);
        const __m128d z43 = _mm_xor_pd(_mm_permute_pd(z32, 0x1), _M_IM_n);
        const __m128d z30 = _mm_add_pd(z26, z28);
        const __m128d z37 = _mm_fnmadd_pd(_ZW5_s, _mm_permute_pd(z33, 0x1), z33);
        const __m128d z44 = _mm_sub_pd(z43, z32);
        const __m128d z34 = _mm_sub_pd(z21, z30);
        const __m128d z35 = _mm_add_pd(z21, z30);
        const __m128d z38 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z37, z24);
        const __m128d z39 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z37, z24);
        const __m128d z41 = _mm_fmadd_pd(_ZW5_s, _mm_permute_pd(z29, 0x1), z20);
        const __m128d z42 = _mm_fnmadd_pd(_ZW5_s, _mm_permute_pd(z29, 0x1), z20);
        const __m128d z45 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z44, z23);
        const __m128d z46 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z44, z23);
        const __m128d z58 = _mm_sub_pd(z7, z15);
        const __m128d z59 = _mm_add_pd(z7, z15);
        const __m128d z60 = _mm_sub_pd(z57, z59);
        const __m128d z63 = _mm_fmadd_pd(_ZW5_s, _mm_permute_pd(z58, 0x1), z56);
        const __m128d z64 = _mm_fnmadd_pd(_ZW5_s, _mm_permute_pd(z58, 0x1), z56);
        const __m128d z74 = _mm_xor_pd(_mm_permute_pd(z63, 0x1), _M_IM_n);
        const __m128d z61 = _mm_add_pd(z57, z59);
        const __m128d z68 = _mm_fnmadd_pd(_ZW5_s, _mm_permute_pd(z64, 0x1), z64);
        const __m128d z72 = _mm_fmadd_pd(_ZW5_s, _mm_permute_pd(z60, 0x1), z51);
        const __m128d z73 = _mm_fnmadd_pd(_ZW5_s, _mm_permute_pd(z60, 0x1), z51);
        const __m128d z75 = _mm_sub_pd(z74, z63);
        const __m128d z65 = _mm_sub_pd(z52, z61);
        const __m128d z69 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z68, z55);
        const __m128d z70 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z68, z55);
        const __m128d z76 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z75, z54);
        const __m128d z77 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z75, z54);
        const __m128d z96 = _mm_xor_pd(_mm_permute_pd(z72, 0x1), _M_IM_n);
        const __m128d z66 = _mm_add_pd(z52, z61);
        const __m128d z78 = _mm_sub_pd(z35, z66);
        const __m128d z79 = _mm_add_pd(z35, z66);
        const __m128d z80 = _mm_fmadd_pd(_ZW6_c, z70, _mm_mul_pd(_ZW6_s, _mm_permute_pd(z70, 0x1)));
        const __m128d z81 = _mm_sub_pd(z39, z80);
        const __m128d z82 = _mm_add_pd(z39, z80);
        const __m128d z87 = _mm_fmadd_pd(_ZW7_c, z77, _mm_mul_pd(_ZW7_s, _mm_permute_pd(z77, 0x1)));
        const __m128d z88 = _mm_sub_pd(z46, z87);
        const __m128d z89 = _mm_add_pd(z46, z87);
        const __m128d z91 = _mm_fmadd_pd(_ZW5_s, _mm_permute_pd(z65, 0x1), z34);
        const __m128d z92 = _mm_fnmadd_pd(_ZW5_s, _mm_permute_pd(z65, 0x1), z34);
        const __m128d z93 = _mm_fmadd_pd(_ZW8_c, z69, _mm_mul_pd(_ZW8_s, _mm_permute_pd(z69, 0x1)));
        const __m128d z94 = _mm_sub_pd(z38, z93);
        const __m128d z95 = _mm_add_pd(z38, z93);
        const __m128d z100 = _mm_fmadd_pd(_ZW9_c, z76, _mm_mul_pd(_ZW9_s, _mm_permute_pd(z76, 0x1)));
        const __m128d z101 = _mm_sub_pd(z45, z100);
        const __m128d z102 = _mm_add_pd(z45, z100);
        const __m128d z84 = _mm_fnmadd_pd(_ZW5_s, _mm_permute_pd(z73, 0x1), z73);
        const __m128d z85 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z84, z42);
        const __m128d z86 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z84, z42);
        const __m128d z97 = _mm_sub_pd(z96, z72);
        const __m128d z98 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z97, z41);
        const __m128d z99 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z97, z41);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 0)], z79);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 1)], z82);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 2)], z86);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 3)], z89);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 4)], z92);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 5)], z95);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 6)], z99);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 7)], z102);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 8)], z78);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 9)], z81);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 10)], z85);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 11)], z88);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 12)], z91);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 13)], z94);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 14)], z98);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 15)], z101);
    }
    zin += 2 * Gs;
    zout += 2 * OGs;
    }
}
