/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix16_z_t2trtan_bwd_avx512 - a 16-point backward DFT with twiddles, stored transposed.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns k: the backward DFT of the 16 legs zin[2*(l*Ls + k)] is taken,
 *   and then output p, for p = 1..15, is multiplied by its twiddle. Output p of column k goes to
 *   zout[2*(k*OLs + p)]. The outputs of one column are adjacent, so the next pass reads whole
 *   columns and no pass transposes. The backward DFT is not normalized.
 *   tw_re is a stream of twiddle records, one set for each group of 4 columns: for each leg 1..15
 *   one record of 16 values, the cosines of the columns, each twice, and then their sines with
 *   alternating sign, [c c ..][-s +s ..]. A set is 240 values, and the kernel reads the set of
 *   its group of columns. A twiddle costs one fused multiply-add and one swap of the real and the
 *   imaginary parts. The caller passes the conjugated table: the conjugation is in the table, not
 *   in the kernel. tw_im is not used.
 *   One call runs count / Ls rows: `count` is the total number of columns, the rows times Ls, and
 *   Ls is both the stride between the legs and the number of columns of a row. A row of the input
 *   starts Gs after the one before it, and a row of the output OGs after.
 *   Any count of at least 1. The main loop takes 4 columns for each iteration; what it leaves:
 *   one column at a time in 128-bit vectors.
 *   Tangent form: a rotation by a twiddle is taken as cos x (1 + i tan), so that the shear by the
 *   tangent is one fused multiply-add and the cosine is folded into the fused multiply-adds of
 *   the next butterfly. The butterflies then have no add or subtract without a multiply.
 *
 * Figures, one iteration of the main loop: 4 columns
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             104: 30 add/sub, 15 mul, 59 fused multiply-add, 0 sign flips
 *   shuffles               71
 *   loads / stores         46 / 16
 *   values alive at once   18 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 16 --cil-t2 --cil-tangent --cil-rowloop --cil-turnst --cil-form-tag --cil-bwd --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m512d _M_RE = { -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0 };  /* negate re lanes: x*(+i) */
static const __m128d _M_RE_n = { -0.0, 0.0 };  /* tail twin */
static const __m512d _ZW0_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW0_s = { -1, 1, -1, 1, -1, 1, -1, 1 };
static const __m512d _ZW1_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW1_s = { 1, -1, 1, -1, 1, -1, 1, -1 };
static const __m128d _ZW10_c = { 1, 1 };
static const __m128d _ZW10_s = { 2.4142135623730954, -2.4142135623730954 };
static const __m128d _ZW11_c = { 1, 1 };
static const __m128d _ZW11_s = { 0.4142135623730952, -0.4142135623730952 };
static const __m512d _ZW2_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW2_s = { -0.41421356237309503, 0.41421356237309503, -0.41421356237309503, 0.41421356237309503, -0.41421356237309503, 0.41421356237309503, -0.41421356237309503, 0.41421356237309503 };
static const __m512d _ZW3_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW3_s = { -2.4142135623730949, 2.4142135623730949, -2.4142135623730949, 2.4142135623730949, -2.4142135623730949, 2.4142135623730949, -2.4142135623730949, 2.4142135623730949 };
static const __m512d _ZW4_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW4_s = { 2.4142135623730954, -2.4142135623730954, 2.4142135623730954, -2.4142135623730954, 2.4142135623730954, -2.4142135623730954, 2.4142135623730954, -2.4142135623730954 };
static const __m512d _ZW5_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW5_s = { 0.4142135623730952, -0.4142135623730952, 0.4142135623730952, -0.4142135623730952, 0.4142135623730952, -0.4142135623730952, 0.4142135623730952, -0.4142135623730952 };
static const __m128d _ZW6_c = { 1, 1 };
static const __m128d _ZW6_s = { -1, 1 };
static const __m128d _ZW7_c = { 1, 1 };
static const __m128d _ZW7_s = { 1, -1 };
static const __m128d _ZW8_c = { 1, 1 };
static const __m128d _ZW8_s = { -0.41421356237309503, 0.41421356237309503 };
static const __m128d _ZW9_c = { 1, 1 };
static const __m128d _ZW9_s = { -2.4142135623730949, 2.4142135623730949 };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix16_z_t2trtan_bwd_avx512(
    const double * __restrict__ zin,
    const double * __restrict__ zin_unused,
    double       * __restrict__ zout,
    double       * __restrict__ zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im; (void)Gs; (void)OGs;
    const size_t rows_ = count / Ls, cnt_ = Ls;   /* the ROW LOOP: rows x Ls lanes, in pitch Gs, out pitch OGs */
    for (size_t r_ = 0; r_ < rows_; r_++) {
    size_t k = 0;
    for (; k + 4 <= cnt_; k += 4) {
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
        const __m512d z45 = _mm512_sub_pd(z1, z9);
        const __m512d z46 = _mm512_add_pd(z1, z9);
        const __m512d z25 = _mm512_sub_pd(z2, z10);
        const __m512d z26 = _mm512_add_pd(z2, z10);
        const __m512d z54 = _mm512_sub_pd(z3, z11);
        const __m512d z55 = _mm512_add_pd(z3, z11);
        const __m512d z18 = _mm512_sub_pd(z4, z12);
        const __m512d z19 = _mm512_add_pd(z4, z12);
        const __m512d z20 = _mm512_sub_pd(z17, z19);
        const __m512d z21 = _mm512_add_pd(z17, z19);
        const __m512d z23 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z18, 0x55), z16);
        const __m512d z24 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z18, 0x55), z16);
        const __m512d z47 = _mm512_sub_pd(z5, z13);
        const __m512d z48 = _mm512_add_pd(z5, z13);
        const __m512d z49 = _mm512_sub_pd(z46, z48);
        const __m512d z50 = _mm512_add_pd(z46, z48);
        const __m512d z52 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z47, 0x55), z45);
        const __m512d z53 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z47, 0x55), z45);
        const __m512d z27 = _mm512_sub_pd(z6, z14);
        const __m512d z28 = _mm512_add_pd(z6, z14);
        const __m512d z29 = _mm512_sub_pd(z26, z28);
        const __m512d z32 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z27, 0x55), z25);
        const __m512d z33 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z27, 0x55), z25);
        const __m512d z30 = _mm512_add_pd(z26, z28);
        const __m512d z36 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z33, 0x55), z33);
        const __m512d z42 = _mm512_fmadd_pd(_ZW1_s, _mm512_permute_pd(z32, 0x55), z32);
        const __m512d z34 = _mm512_sub_pd(z21, z30);
        const __m512d z35 = _mm512_add_pd(z21, z30);
        const __m512d z37 = _mm512_fnmadd_pd(_mm512_set1_pd(0.70710678118654757), z36, z24);
        const __m512d z38 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654757), z36, z24);
        const __m512d z40 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z29, 0x55), z20);
        const __m512d z41 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z29, 0x55), z20);
        const __m512d z43 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654757), z42, z23);
        const __m512d z44 = _mm512_fnmadd_pd(_mm512_set1_pd(0.70710678118654757), z42, z23);
        const __m512d z56 = _mm512_sub_pd(z7, z15);
        const __m512d z57 = _mm512_add_pd(z7, z15);
        const __m512d z58 = _mm512_sub_pd(z55, z57);
        const __m512d z61 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z56, 0x55), z54);
        const __m512d z62 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z56, 0x55), z54);
        const __m512d z59 = _mm512_add_pd(z55, z57);
        const __m512d z65 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z62, 0x55), z62);
        const __m512d z71 = _mm512_fmadd_pd(_ZW1_s, _mm512_permute_pd(z61, 0x55), z61);
        const __m512d z63 = _mm512_sub_pd(z50, z59);
        const __m512d z66 = _mm512_fnmadd_pd(_mm512_set1_pd(0.70710678118654757), z65, z53);
        const __m512d z67 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654757), z65, z53);
        const __m512d z69 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z58, 0x55), z49);
        const __m512d z70 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z58, 0x55), z49);
        const __m512d z72 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654757), z71, z52);
        const __m512d z73 = _mm512_fnmadd_pd(_mm512_set1_pd(0.70710678118654757), z71, z52);
        const __m512d z64 = _mm512_add_pd(z50, z59);
        const __m512d z75 = _mm512_add_pd(z35, z64);
        const __m512d z76 = _mm512_fmadd_pd(_ZW2_s, _mm512_permute_pd(z67, 0x55), z67);
        const __m512d z79 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z70, 0x55), z70);
        const __m512d z82 = _mm512_fmadd_pd(_ZW3_s, _mm512_permute_pd(z73, 0x55), z73);
        const __m512d z88 = _mm512_fmadd_pd(_ZW4_s, _mm512_permute_pd(z66, 0x55), z66);
        const __m512d z91 = _mm512_fmadd_pd(_ZW1_s, _mm512_permute_pd(z69, 0x55), z69);
        const __m512d z94 = _mm512_fmadd_pd(_ZW5_s, _mm512_permute_pd(z72, 0x55), z72);
        const __m512d z74 = _mm512_sub_pd(z35, z64);
        const __m512d z104 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[112]), z74, _mm512_mul_pd(_mm512_loadu_pd(&twp[120]), _mm512_permute_pd(z74, 0x55)));
        const __m512d z77 = _mm512_fnmadd_pd(_mm512_set1_pd(0.92387953251128674), z76, z38);
        const __m512d z105 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[128]), z77, _mm512_mul_pd(_mm512_loadu_pd(&twp[136]), _mm512_permute_pd(z77, 0x55)));
        const __m512d z78 = _mm512_fmadd_pd(_mm512_set1_pd(0.92387953251128674), z76, z38);
        const __m512d z97 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[0]), z78, _mm512_mul_pd(_mm512_loadu_pd(&twp[8]), _mm512_permute_pd(z78, 0x55)));
        const __m512d z80 = _mm512_fnmadd_pd(_mm512_set1_pd(0.70710678118654757), z79, z41);
        const __m512d z106 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[144]), z80, _mm512_mul_pd(_mm512_loadu_pd(&twp[152]), _mm512_permute_pd(z80, 0x55)));
        const __m512d z81 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654757), z79, z41);
        const __m512d z98 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[16]), z81, _mm512_mul_pd(_mm512_loadu_pd(&twp[24]), _mm512_permute_pd(z81, 0x55)));
        const __m512d z83 = _mm512_fnmadd_pd(_mm512_set1_pd(0.38268343236508984), z82, z44);
        const __m512d z107 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[160]), z83, _mm512_mul_pd(_mm512_loadu_pd(&twp[168]), _mm512_permute_pd(z83, 0x55)));
        const __m512d z84 = _mm512_fmadd_pd(_mm512_set1_pd(0.38268343236508984), z82, z44);
        const __m512d z99 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[32]), z84, _mm512_mul_pd(_mm512_loadu_pd(&twp[40]), _mm512_permute_pd(z84, 0x55)));
        const __m512d z86 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z63, 0x55), z34);
        const __m512d z108 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[176]), z86, _mm512_mul_pd(_mm512_loadu_pd(&twp[184]), _mm512_permute_pd(z86, 0x55)));
        const __m512d z87 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z63, 0x55), z34);
        const __m512d z100 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[48]), z87, _mm512_mul_pd(_mm512_loadu_pd(&twp[56]), _mm512_permute_pd(z87, 0x55)));
        const __m512d z89 = _mm512_fmadd_pd(_mm512_set1_pd(0.38268343236508973), z88, z37);
        const __m512d z109 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[192]), z89, _mm512_mul_pd(_mm512_loadu_pd(&twp[200]), _mm512_permute_pd(z89, 0x55)));
        const __m512d z90 = _mm512_fnmadd_pd(_mm512_set1_pd(0.38268343236508973), z88, z37);
        const __m512d z101 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[64]), z90, _mm512_mul_pd(_mm512_loadu_pd(&twp[72]), _mm512_permute_pd(z90, 0x55)));
        const __m512d z92 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654757), z91, z40);
        const __m512d z110 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[208]), z92, _mm512_mul_pd(_mm512_loadu_pd(&twp[216]), _mm512_permute_pd(z92, 0x55)));
        const __m512d z93 = _mm512_fnmadd_pd(_mm512_set1_pd(0.70710678118654757), z91, z40);
        const __m512d z102 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[80]), z93, _mm512_mul_pd(_mm512_loadu_pd(&twp[88]), _mm512_permute_pd(z93, 0x55)));
        const __m512d z95 = _mm512_fmadd_pd(_mm512_set1_pd(0.92387953251128674), z94, z43);
        const __m512d z111 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[224]), z95, _mm512_mul_pd(_mm512_loadu_pd(&twp[232]), _mm512_permute_pd(z95, 0x55)));
        const __m512d z96 = _mm512_fnmadd_pd(_mm512_set1_pd(0.92387953251128674), z94, z43);
        const __m512d z103 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[96]), z96, _mm512_mul_pd(_mm512_loadu_pd(&twp[104]), _mm512_permute_pd(z96, 0x55)));
        const __m512d z112 = _mm512_shuffle_f64x2(z75, z97, 0x88);
        const __m512d z114 = _mm512_shuffle_f64x2(z98, z99, 0x88);
        const __m512d z113 = _mm512_shuffle_f64x2(z75, z97, 0xDD);
        const __m512d z115 = _mm512_shuffle_f64x2(z98, z99, 0xDD);
        _mm512_storeu_pd(&zout[2*((size_t)k*OLs + 0)], _mm512_shuffle_f64x2(z112, z114, 0x88));
        _mm512_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 0)], _mm512_shuffle_f64x2(z113, z115, 0x88));
        _mm512_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 0)], _mm512_shuffle_f64x2(z112, z114, 0xDD));
        _mm512_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 0)], _mm512_shuffle_f64x2(z113, z115, 0xDD));
        const __m512d z124 = _mm512_shuffle_f64x2(z100, z101, 0x88);
        const __m512d z126 = _mm512_shuffle_f64x2(z102, z103, 0x88);
        const __m512d z125 = _mm512_shuffle_f64x2(z100, z101, 0xDD);
        const __m512d z127 = _mm512_shuffle_f64x2(z102, z103, 0xDD);
        _mm512_storeu_pd(&zout[2*((size_t)k*OLs + 4)], _mm512_shuffle_f64x2(z124, z126, 0x88));
        _mm512_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 4)], _mm512_shuffle_f64x2(z125, z127, 0x88));
        _mm512_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 4)], _mm512_shuffle_f64x2(z124, z126, 0xDD));
        _mm512_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 4)], _mm512_shuffle_f64x2(z125, z127, 0xDD));
        const __m512d z136 = _mm512_shuffle_f64x2(z104, z105, 0x88);
        const __m512d z138 = _mm512_shuffle_f64x2(z106, z107, 0x88);
        const __m512d z137 = _mm512_shuffle_f64x2(z104, z105, 0xDD);
        const __m512d z139 = _mm512_shuffle_f64x2(z106, z107, 0xDD);
        _mm512_storeu_pd(&zout[2*((size_t)k*OLs + 8)], _mm512_shuffle_f64x2(z136, z138, 0x88));
        _mm512_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 8)], _mm512_shuffle_f64x2(z137, z139, 0x88));
        _mm512_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 8)], _mm512_shuffle_f64x2(z136, z138, 0xDD));
        _mm512_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 8)], _mm512_shuffle_f64x2(z137, z139, 0xDD));
        const __m512d z148 = _mm512_shuffle_f64x2(z108, z109, 0x88);
        const __m512d z150 = _mm512_shuffle_f64x2(z110, z111, 0x88);
        const __m512d z149 = _mm512_shuffle_f64x2(z108, z109, 0xDD);
        const __m512d z151 = _mm512_shuffle_f64x2(z110, z111, 0xDD);
        _mm512_storeu_pd(&zout[2*((size_t)k*OLs + 12)], _mm512_shuffle_f64x2(z148, z150, 0x88));
        _mm512_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 12)], _mm512_shuffle_f64x2(z149, z151, 0x88));
        _mm512_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 12)], _mm512_shuffle_f64x2(z148, z150, 0xDD));
        _mm512_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 12)], _mm512_shuffle_f64x2(z149, z151, 0xDD));
    }
    /* odd-count tail: same DAG at VEX-128, one complex per iteration */
    for (; k < cnt_; ++k) {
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
        const __m128d z45 = _mm_sub_pd(z1, z9);
        const __m128d z46 = _mm_add_pd(z1, z9);
        const __m128d z25 = _mm_sub_pd(z2, z10);
        const __m128d z26 = _mm_add_pd(z2, z10);
        const __m128d z54 = _mm_sub_pd(z3, z11);
        const __m128d z55 = _mm_add_pd(z3, z11);
        const __m128d z18 = _mm_sub_pd(z4, z12);
        const __m128d z19 = _mm_add_pd(z4, z12);
        const __m128d z20 = _mm_sub_pd(z17, z19);
        const __m128d z21 = _mm_add_pd(z17, z19);
        const __m128d z23 = _mm_fnmadd_pd(_ZW6_s, _mm_permute_pd(z18, 0x1), z16);
        const __m128d z24 = _mm_fmadd_pd(_ZW6_s, _mm_permute_pd(z18, 0x1), z16);
        const __m128d z47 = _mm_sub_pd(z5, z13);
        const __m128d z48 = _mm_add_pd(z5, z13);
        const __m128d z49 = _mm_sub_pd(z46, z48);
        const __m128d z50 = _mm_add_pd(z46, z48);
        const __m128d z52 = _mm_fnmadd_pd(_ZW6_s, _mm_permute_pd(z47, 0x1), z45);
        const __m128d z53 = _mm_fmadd_pd(_ZW6_s, _mm_permute_pd(z47, 0x1), z45);
        const __m128d z27 = _mm_sub_pd(z6, z14);
        const __m128d z28 = _mm_add_pd(z6, z14);
        const __m128d z29 = _mm_sub_pd(z26, z28);
        const __m128d z32 = _mm_fnmadd_pd(_ZW6_s, _mm_permute_pd(z27, 0x1), z25);
        const __m128d z33 = _mm_fmadd_pd(_ZW6_s, _mm_permute_pd(z27, 0x1), z25);
        const __m128d z30 = _mm_add_pd(z26, z28);
        const __m128d z36 = _mm_fmadd_pd(_ZW6_s, _mm_permute_pd(z33, 0x1), z33);
        const __m128d z42 = _mm_fmadd_pd(_ZW7_s, _mm_permute_pd(z32, 0x1), z32);
        const __m128d z34 = _mm_sub_pd(z21, z30);
        const __m128d z35 = _mm_add_pd(z21, z30);
        const __m128d z37 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z36, z24);
        const __m128d z38 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z36, z24);
        const __m128d z40 = _mm_fnmadd_pd(_ZW6_s, _mm_permute_pd(z29, 0x1), z20);
        const __m128d z41 = _mm_fmadd_pd(_ZW6_s, _mm_permute_pd(z29, 0x1), z20);
        const __m128d z43 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z42, z23);
        const __m128d z44 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z42, z23);
        const __m128d z56 = _mm_sub_pd(z7, z15);
        const __m128d z57 = _mm_add_pd(z7, z15);
        const __m128d z58 = _mm_sub_pd(z55, z57);
        const __m128d z61 = _mm_fnmadd_pd(_ZW6_s, _mm_permute_pd(z56, 0x1), z54);
        const __m128d z62 = _mm_fmadd_pd(_ZW6_s, _mm_permute_pd(z56, 0x1), z54);
        const __m128d z59 = _mm_add_pd(z55, z57);
        const __m128d z65 = _mm_fmadd_pd(_ZW6_s, _mm_permute_pd(z62, 0x1), z62);
        const __m128d z71 = _mm_fmadd_pd(_ZW7_s, _mm_permute_pd(z61, 0x1), z61);
        const __m128d z63 = _mm_sub_pd(z50, z59);
        const __m128d z66 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z65, z53);
        const __m128d z67 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z65, z53);
        const __m128d z69 = _mm_fnmadd_pd(_ZW6_s, _mm_permute_pd(z58, 0x1), z49);
        const __m128d z70 = _mm_fmadd_pd(_ZW6_s, _mm_permute_pd(z58, 0x1), z49);
        const __m128d z72 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z71, z52);
        const __m128d z73 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z71, z52);
        const __m128d z64 = _mm_add_pd(z50, z59);
        const __m128d z75 = _mm_add_pd(z35, z64);
        const __m128d z76 = _mm_fmadd_pd(_ZW8_s, _mm_permute_pd(z67, 0x1), z67);
        const __m128d z79 = _mm_fmadd_pd(_ZW6_s, _mm_permute_pd(z70, 0x1), z70);
        const __m128d z82 = _mm_fmadd_pd(_ZW9_s, _mm_permute_pd(z73, 0x1), z73);
        const __m128d z88 = _mm_fmadd_pd(_ZW10_s, _mm_permute_pd(z66, 0x1), z66);
        const __m128d z91 = _mm_fmadd_pd(_ZW7_s, _mm_permute_pd(z69, 0x1), z69);
        const __m128d z94 = _mm_fmadd_pd(_ZW11_s, _mm_permute_pd(z72, 0x1), z72);
        const __m128d z74 = _mm_sub_pd(z35, z64);
        const __m128d z104 = _mm_fmadd_pd(_mm_loadu_pd(&twp[112]), z74, _mm_mul_pd(_mm_loadu_pd(&twp[120]), _mm_permute_pd(z74, 0x1)));
        const __m128d z77 = _mm_fnmadd_pd(_mm_set1_pd(0.92387953251128674), z76, z38);
        const __m128d z105 = _mm_fmadd_pd(_mm_loadu_pd(&twp[128]), z77, _mm_mul_pd(_mm_loadu_pd(&twp[136]), _mm_permute_pd(z77, 0x1)));
        const __m128d z78 = _mm_fmadd_pd(_mm_set1_pd(0.92387953251128674), z76, z38);
        const __m128d z97 = _mm_fmadd_pd(_mm_loadu_pd(&twp[0]), z78, _mm_mul_pd(_mm_loadu_pd(&twp[8]), _mm_permute_pd(z78, 0x1)));
        const __m128d z80 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z79, z41);
        const __m128d z106 = _mm_fmadd_pd(_mm_loadu_pd(&twp[144]), z80, _mm_mul_pd(_mm_loadu_pd(&twp[152]), _mm_permute_pd(z80, 0x1)));
        const __m128d z81 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z79, z41);
        const __m128d z98 = _mm_fmadd_pd(_mm_loadu_pd(&twp[16]), z81, _mm_mul_pd(_mm_loadu_pd(&twp[24]), _mm_permute_pd(z81, 0x1)));
        const __m128d z83 = _mm_fnmadd_pd(_mm_set1_pd(0.38268343236508984), z82, z44);
        const __m128d z107 = _mm_fmadd_pd(_mm_loadu_pd(&twp[160]), z83, _mm_mul_pd(_mm_loadu_pd(&twp[168]), _mm_permute_pd(z83, 0x1)));
        const __m128d z84 = _mm_fmadd_pd(_mm_set1_pd(0.38268343236508984), z82, z44);
        const __m128d z99 = _mm_fmadd_pd(_mm_loadu_pd(&twp[32]), z84, _mm_mul_pd(_mm_loadu_pd(&twp[40]), _mm_permute_pd(z84, 0x1)));
        const __m128d z86 = _mm_fnmadd_pd(_ZW6_s, _mm_permute_pd(z63, 0x1), z34);
        const __m128d z108 = _mm_fmadd_pd(_mm_loadu_pd(&twp[176]), z86, _mm_mul_pd(_mm_loadu_pd(&twp[184]), _mm_permute_pd(z86, 0x1)));
        const __m128d z87 = _mm_fmadd_pd(_ZW6_s, _mm_permute_pd(z63, 0x1), z34);
        const __m128d z100 = _mm_fmadd_pd(_mm_loadu_pd(&twp[48]), z87, _mm_mul_pd(_mm_loadu_pd(&twp[56]), _mm_permute_pd(z87, 0x1)));
        const __m128d z89 = _mm_fmadd_pd(_mm_set1_pd(0.38268343236508973), z88, z37);
        const __m128d z109 = _mm_fmadd_pd(_mm_loadu_pd(&twp[192]), z89, _mm_mul_pd(_mm_loadu_pd(&twp[200]), _mm_permute_pd(z89, 0x1)));
        const __m128d z90 = _mm_fnmadd_pd(_mm_set1_pd(0.38268343236508973), z88, z37);
        const __m128d z101 = _mm_fmadd_pd(_mm_loadu_pd(&twp[64]), z90, _mm_mul_pd(_mm_loadu_pd(&twp[72]), _mm_permute_pd(z90, 0x1)));
        const __m128d z92 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z91, z40);
        const __m128d z110 = _mm_fmadd_pd(_mm_loadu_pd(&twp[208]), z92, _mm_mul_pd(_mm_loadu_pd(&twp[216]), _mm_permute_pd(z92, 0x1)));
        const __m128d z93 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z91, z40);
        const __m128d z102 = _mm_fmadd_pd(_mm_loadu_pd(&twp[80]), z93, _mm_mul_pd(_mm_loadu_pd(&twp[88]), _mm_permute_pd(z93, 0x1)));
        const __m128d z95 = _mm_fmadd_pd(_mm_set1_pd(0.92387953251128674), z94, z43);
        const __m128d z111 = _mm_fmadd_pd(_mm_loadu_pd(&twp[224]), z95, _mm_mul_pd(_mm_loadu_pd(&twp[232]), _mm_permute_pd(z95, 0x1)));
        const __m128d z96 = _mm_fnmadd_pd(_mm_set1_pd(0.92387953251128674), z94, z43);
        const __m128d z103 = _mm_fmadd_pd(_mm_loadu_pd(&twp[96]), z96, _mm_mul_pd(_mm_loadu_pd(&twp[104]), _mm_permute_pd(z96, 0x1)));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 0)], z75);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 1)], z97);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 2)], z98);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 3)], z99);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 4)], z100);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 5)], z101);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 6)], z102);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 7)], z103);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 8)], z104);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 9)], z105);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 10)], z106);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 11)], z107);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 12)], z108);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 13)], z109);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 14)], z110);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 15)], z111);
    }
    zin += 2 * Gs;
    zout += 2 * OGs;
    }
}
