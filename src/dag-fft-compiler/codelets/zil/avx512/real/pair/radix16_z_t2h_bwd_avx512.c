/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix16_z_t2h_bwd_avx512 - the first backward stage, of radix 16, of a real transform of N = R1
 * x R2 points: from the half spectrum to the transforms of the packed columns.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   R1 = 16 is the radix of this stage. Its input is the half spectrum X[0..N/2]. For each column
 *   p the legs are the bins X[q*R2 + p], read directly for q below R1/2 and, conjugated, from the
 *   mirror bin above. The stage takes the backward DFT of the R1 legs, multiplies each output by
 *   its twiddle, and joins the two real results into the packed values at p and at the mirror R2
 *   - p. They are stored turned, column p and packed leg c at zout[2*(p*OLs + c)], for the
 *   backward kernel n1 of the next stage. Not normalized.
 *   tw_re holds the twiddle records: one set for each group of 4 of columns, in sequence, and
 *   then the set of the two columns that are their own mirrors, at index (count + 2) / 4. A set
 *   is 15 records of 16 values: the cosines of the columns, each twice, and then their sines with
 *   alternating sign. The caller passes them conjugated. Ls and OLs are the distances between the
 *   legs of the input and of the output. tw_im, Gs and OGs are not used.
 *   `count` is R2/2, the number of stored columns. The columns 1 to count - 1 run four for each
 *   iteration of the main loop, then two at 256 bits and a last one in 128-bit vectors. The
 *   columns 0 and count are their own mirrors: they run together, as one pass of two lanes at 256
 *   bits.
 *
 * Figures, one iteration of the main loop: 4 columns
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             151: 49 add/sub, 19 mul, 56 fused multiply-add, 27 sign flips
 *   shuffles               95
 *   loads / stores         54 / 16
 *   values alive at once   24 at most, in the order written
 *   stack, GCC 16.2 -O3    5 stores, 4 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 16 --cil-t2h --cil-bwd --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m512d _M_IM = { 0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0 };  /* negate im lanes: conj, x*(-i) */
static const __m256d _M_IM_y = { 0.0, -0.0, 0.0, -0.0 };  /* the 256-bit arms' twin */
static const __m128d _M_IM_n = { 0.0, -0.0 };  /* tail twin */
static const __m512d _M_RE = { -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0 };  /* negate re lanes: x*(+i) */
static const __m256d _M_RE_y = { -0.0, 0.0, -0.0, 0.0 };  /* the 256-bit arms' twin */
static const __m128d _M_RE_n = { -0.0, 0.0 };  /* tail twin */
static const __m256d _M_IMHI = { 0.0, 0.0, 0.0, -0.0 };  /* conj lane 1 only (the special gather) */
static const __m512d _ZW0_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW0_s = { -1, 1, -1, 1, -1, 1, -1, 1 };
static const __m512d _ZW1_c = { 0.92387953251128674, 0.92387953251128674, 0.92387953251128674, 0.92387953251128674, 0.92387953251128674, 0.92387953251128674, 0.92387953251128674, 0.92387953251128674 };
static const __m512d _ZW1_s = { -0.38268343236508978, 0.38268343236508978, -0.38268343236508978, 0.38268343236508978, -0.38268343236508978, 0.38268343236508978, -0.38268343236508978, 0.38268343236508978 };
static const __m128d _ZW10_c = { 1, 1 };
static const __m128d _ZW10_s = { -1, 1 };
static const __m128d _ZW11_c = { 0.92387953251128674, 0.92387953251128674 };
static const __m128d _ZW11_s = { -0.38268343236508978, 0.38268343236508978 };
static const __m128d _ZW12_c = { 0.38268343236508984, 0.38268343236508984 };
static const __m128d _ZW12_s = { -0.92387953251128674, 0.92387953251128674 };
static const __m128d _ZW13_c = { -0.38268343236508973, -0.38268343236508973 };
static const __m128d _ZW13_s = { -0.92387953251128674, 0.92387953251128674 };
static const __m128d _ZW14_c = { -0.92387953251128674, -0.92387953251128674 };
static const __m128d _ZW14_s = { -0.38268343236508989, 0.38268343236508989 };
static const __m512d _ZW2_c = { 0.38268343236508984, 0.38268343236508984, 0.38268343236508984, 0.38268343236508984, 0.38268343236508984, 0.38268343236508984, 0.38268343236508984, 0.38268343236508984 };
static const __m512d _ZW2_s = { -0.92387953251128674, 0.92387953251128674, -0.92387953251128674, 0.92387953251128674, -0.92387953251128674, 0.92387953251128674, -0.92387953251128674, 0.92387953251128674 };
static const __m512d _ZW3_c = { -0.38268343236508973, -0.38268343236508973, -0.38268343236508973, -0.38268343236508973, -0.38268343236508973, -0.38268343236508973, -0.38268343236508973, -0.38268343236508973 };
static const __m512d _ZW3_s = { -0.92387953251128674, 0.92387953251128674, -0.92387953251128674, 0.92387953251128674, -0.92387953251128674, 0.92387953251128674, -0.92387953251128674, 0.92387953251128674 };
static const __m512d _ZW4_c = { -0.92387953251128674, -0.92387953251128674, -0.92387953251128674, -0.92387953251128674, -0.92387953251128674, -0.92387953251128674, -0.92387953251128674, -0.92387953251128674 };
static const __m512d _ZW4_s = { -0.38268343236508989, 0.38268343236508989, -0.38268343236508989, 0.38268343236508989, -0.38268343236508989, 0.38268343236508989, -0.38268343236508989, 0.38268343236508989 };
static const __m256d _ZW5_c = { 1, 1, 1, 1 };
static const __m256d _ZW5_s = { -1, 1, -1, 1 };
static const __m256d _ZW6_c = { 0.92387953251128674, 0.92387953251128674, 0.92387953251128674, 0.92387953251128674 };
static const __m256d _ZW6_s = { -0.38268343236508978, 0.38268343236508978, -0.38268343236508978, 0.38268343236508978 };
static const __m256d _ZW7_c = { 0.38268343236508984, 0.38268343236508984, 0.38268343236508984, 0.38268343236508984 };
static const __m256d _ZW7_s = { -0.92387953251128674, 0.92387953251128674, -0.92387953251128674, 0.92387953251128674 };
static const __m256d _ZW8_c = { -0.38268343236508973, -0.38268343236508973, -0.38268343236508973, -0.38268343236508973 };
static const __m256d _ZW8_s = { -0.92387953251128674, 0.92387953251128674, -0.92387953251128674, 0.92387953251128674 };
static const __m256d _ZW9_c = { -0.92387953251128674, -0.92387953251128674, -0.92387953251128674, -0.92387953251128674 };
static const __m256d _ZW9_s = { -0.38268343236508989, 0.38268343236508989, -0.38268343236508989, 0.38268343236508989 };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix16_z_t2h_bwd_avx512(
    const double * __restrict__ zin,
    const double * __restrict__ zin_unused,
    double       * __restrict__ zout,
    double       * __restrict__ zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im; (void)Gs; (void)OGs;
    size_t k = 1;
    for (; k + 4 <= count; k += 4) {
        const double *twp = tw_re + ((k - 1) / 4) * (size_t)240;
        { /* the column quad (k .. k+3) */
        const __m512d z0 = _mm512_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m512d z1 = _mm512_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m512d z2 = _mm512_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m512d z3 = _mm512_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m512d z4 = _mm512_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m512d z5 = _mm512_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m512d z6 = _mm512_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m512d z7 = _mm512_loadu_pd(&zin[2*((size_t)7*Ls + k)]);
        const __m512d z8 = _mm512_xor_pd(_mm512_shuffle_f64x2(_mm512_loadu_pd(&zin[2*((size_t)8*Ls - k - 3)]), _mm512_loadu_pd(&zin[2*((size_t)8*Ls - k - 3)]), 0x1B), _M_IM);
        const __m512d z9 = _mm512_xor_pd(_mm512_shuffle_f64x2(_mm512_loadu_pd(&zin[2*((size_t)7*Ls - k - 3)]), _mm512_loadu_pd(&zin[2*((size_t)7*Ls - k - 3)]), 0x1B), _M_IM);
        const __m512d z10 = _mm512_xor_pd(_mm512_shuffle_f64x2(_mm512_loadu_pd(&zin[2*((size_t)6*Ls - k - 3)]), _mm512_loadu_pd(&zin[2*((size_t)6*Ls - k - 3)]), 0x1B), _M_IM);
        const __m512d z11 = _mm512_xor_pd(_mm512_shuffle_f64x2(_mm512_loadu_pd(&zin[2*((size_t)5*Ls - k - 3)]), _mm512_loadu_pd(&zin[2*((size_t)5*Ls - k - 3)]), 0x1B), _M_IM);
        const __m512d z12 = _mm512_xor_pd(_mm512_shuffle_f64x2(_mm512_loadu_pd(&zin[2*((size_t)4*Ls - k - 3)]), _mm512_loadu_pd(&zin[2*((size_t)4*Ls - k - 3)]), 0x1B), _M_IM);
        const __m512d z13 = _mm512_xor_pd(_mm512_shuffle_f64x2(_mm512_loadu_pd(&zin[2*((size_t)3*Ls - k - 3)]), _mm512_loadu_pd(&zin[2*((size_t)3*Ls - k - 3)]), 0x1B), _M_IM);
        const __m512d z14 = _mm512_xor_pd(_mm512_shuffle_f64x2(_mm512_loadu_pd(&zin[2*((size_t)2*Ls - k - 3)]), _mm512_loadu_pd(&zin[2*((size_t)2*Ls - k - 3)]), 0x1B), _M_IM);
        const __m512d z15 = _mm512_xor_pd(_mm512_shuffle_f64x2(_mm512_loadu_pd(&zin[2*((size_t)1*Ls - k - 3)]), _mm512_loadu_pd(&zin[2*((size_t)1*Ls - k - 3)]), 0x1B), _M_IM);
        const __m512d z16 = _mm512_sub_pd(z0, z8);
        const __m512d z17 = _mm512_add_pd(z0, z8);
        const __m512d z47 = _mm512_sub_pd(z1, z9);
        const __m512d z48 = _mm512_add_pd(z1, z9);
        const __m512d z25 = _mm512_sub_pd(z2, z10);
        const __m512d z26 = _mm512_add_pd(z2, z10);
        const __m512d z56 = _mm512_sub_pd(z3, z11);
        const __m512d z57 = _mm512_add_pd(z3, z11);
        const __m512d z18 = _mm512_sub_pd(z4, z12);
        const __m512d z19 = _mm512_add_pd(z4, z12);
        const __m512d z23 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z18, 0x55), z16);
        const __m512d z24 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z18, 0x55), z16);
        const __m512d z20 = _mm512_sub_pd(z17, z19);
        const __m512d z21 = _mm512_add_pd(z17, z19);
        const __m512d z49 = _mm512_sub_pd(z5, z13);
        const __m512d z50 = _mm512_add_pd(z5, z13);
        const __m512d z51 = _mm512_sub_pd(z48, z50);
        const __m512d z54 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z49, 0x55), z47);
        const __m512d z55 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z49, 0x55), z47);
        const __m512d z52 = _mm512_add_pd(z48, z50);
        const __m512d z27 = _mm512_sub_pd(z6, z14);
        const __m512d z32 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z27, 0x55), z25);
        const __m512d z33 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z27, 0x55), z25);
        const __m512d z28 = _mm512_add_pd(z6, z14);
        const __m512d z43 = _mm512_xor_pd(_mm512_permute_pd(z32, 0x55), _M_RE);
        const __m512d z29 = _mm512_sub_pd(z26, z28);
        const __m512d z37 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z33, 0x55), z33);
        const __m512d z44 = _mm512_sub_pd(z43, z32);
        const __m512d z30 = _mm512_add_pd(z26, z28);
        const __m512d z38 = _mm512_fnmadd_pd(_mm512_set1_pd(0.70710678118654757), z37, z24);
        const __m512d z39 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654757), z37, z24);
        const __m512d z45 = _mm512_fnmadd_pd(_mm512_set1_pd(0.70710678118654757), z44, z23);
        const __m512d z46 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654757), z44, z23);
        const __m512d z34 = _mm512_sub_pd(z21, z30);
        const __m512d z35 = _mm512_add_pd(z21, z30);
        const __m512d z41 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z29, 0x55), z20);
        const __m512d z42 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z29, 0x55), z20);
        const __m512d z58 = _mm512_sub_pd(z7, z15);
        const __m512d z59 = _mm512_add_pd(z7, z15);
        const __m512d z63 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z58, 0x55), z56);
        const __m512d z64 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z58, 0x55), z56);
        const __m512d z60 = _mm512_sub_pd(z57, z59);
        const __m512d z74 = _mm512_xor_pd(_mm512_permute_pd(z63, 0x55), _M_RE);
        const __m512d z68 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z64, 0x55), z64);
        const __m512d z75 = _mm512_sub_pd(z74, z63);
        const __m512d z61 = _mm512_add_pd(z57, z59);
        const __m512d z69 = _mm512_fnmadd_pd(_mm512_set1_pd(0.70710678118654757), z68, z55);
        const __m512d z70 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654757), z68, z55);
        const __m512d z72 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z60, 0x55), z51);
        const __m512d z73 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z60, 0x55), z51);
        const __m512d z76 = _mm512_fnmadd_pd(_mm512_set1_pd(0.70710678118654757), z75, z54);
        const __m512d z77 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654757), z75, z54);
        const __m512d z65 = _mm512_sub_pd(z52, z61);
        const __m512d z80 = _mm512_fmadd_pd(_ZW1_c, z70, _mm512_mul_pd(_ZW1_s, _mm512_permute_pd(z70, 0x55)));
        const __m512d z87 = _mm512_fmadd_pd(_ZW2_c, z77, _mm512_mul_pd(_ZW2_s, _mm512_permute_pd(z77, 0x55)));
        const __m512d z93 = _mm512_fmadd_pd(_ZW3_c, z69, _mm512_mul_pd(_ZW3_s, _mm512_permute_pd(z69, 0x55)));
        const __m512d z96 = _mm512_xor_pd(_mm512_permute_pd(z72, 0x55), _M_RE);
        const __m512d z100 = _mm512_fmadd_pd(_ZW4_c, z76, _mm512_mul_pd(_ZW4_s, _mm512_permute_pd(z76, 0x55)));
        const __m512d z66 = _mm512_add_pd(z52, z61);
        const __m512d z81 = _mm512_sub_pd(z39, z80);
        const __m512d z82 = _mm512_add_pd(z39, z80);
        const __m512d z84 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z73, 0x55), z73);
        const __m512d z88 = _mm512_sub_pd(z46, z87);
        const __m512d z89 = _mm512_add_pd(z46, z87);
        const __m512d z94 = _mm512_sub_pd(z38, z93);
        const __m512d z95 = _mm512_add_pd(z38, z93);
        const __m512d z97 = _mm512_sub_pd(z96, z72);
        const __m512d z101 = _mm512_sub_pd(z45, z100);
        const __m512d z102 = _mm512_add_pd(z45, z100);
        const __m512d z78 = _mm512_sub_pd(z35, z66);
        const __m512d z85 = _mm512_fnmadd_pd(_mm512_set1_pd(0.70710678118654757), z84, z42);
        const __m512d z86 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654757), z84, z42);
        const __m512d z91 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z65, 0x55), z34);
        const __m512d z92 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z65, 0x55), z34);
        const __m512d z98 = _mm512_fnmadd_pd(_mm512_set1_pd(0.70710678118654757), z97, z41);
        const __m512d z99 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654757), z97, z41);
        const __m512d z103 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[0]), z82, _mm512_mul_pd(_mm512_loadu_pd(&twp[8]), _mm512_permute_pd(z82, 0x55)));
        const __m512d z105 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[32]), z89, _mm512_mul_pd(_mm512_loadu_pd(&twp[40]), _mm512_permute_pd(z89, 0x55)));
        const __m512d z107 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[64]), z95, _mm512_mul_pd(_mm512_loadu_pd(&twp[72]), _mm512_permute_pd(z95, 0x55)));
        const __m512d z109 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[96]), z102, _mm512_mul_pd(_mm512_loadu_pd(&twp[104]), _mm512_permute_pd(z102, 0x55)));
        const __m512d z111 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[128]), z81, _mm512_mul_pd(_mm512_loadu_pd(&twp[136]), _mm512_permute_pd(z81, 0x55)));
        const __m512d z113 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[160]), z88, _mm512_mul_pd(_mm512_loadu_pd(&twp[168]), _mm512_permute_pd(z88, 0x55)));
        const __m512d z115 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[192]), z94, _mm512_mul_pd(_mm512_loadu_pd(&twp[200]), _mm512_permute_pd(z94, 0x55)));
        const __m512d z117 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[224]), z101, _mm512_mul_pd(_mm512_loadu_pd(&twp[232]), _mm512_permute_pd(z101, 0x55)));
        const __m512d z79 = _mm512_add_pd(z35, z66);
        const __m512d z104 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[16]), z86, _mm512_mul_pd(_mm512_loadu_pd(&twp[24]), _mm512_permute_pd(z86, 0x55)));
        const __m512d z106 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[48]), z92, _mm512_mul_pd(_mm512_loadu_pd(&twp[56]), _mm512_permute_pd(z92, 0x55)));
        const __m512d z108 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[80]), z99, _mm512_mul_pd(_mm512_loadu_pd(&twp[88]), _mm512_permute_pd(z99, 0x55)));
        const __m512d z110 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[112]), z78, _mm512_mul_pd(_mm512_loadu_pd(&twp[120]), _mm512_permute_pd(z78, 0x55)));
        const __m512d z112 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[144]), z85, _mm512_mul_pd(_mm512_loadu_pd(&twp[152]), _mm512_permute_pd(z85, 0x55)));
        const __m512d z114 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[176]), z91, _mm512_mul_pd(_mm512_loadu_pd(&twp[184]), _mm512_permute_pd(z91, 0x55)));
        const __m512d z116 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[208]), z98, _mm512_mul_pd(_mm512_loadu_pd(&twp[216]), _mm512_permute_pd(z98, 0x55)));
        const __m512d z119 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z103, 0x55), z79);
        const __m512d z121 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z105, 0x55), z104);
        const __m512d z123 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z107, 0x55), z106);
        const __m512d z125 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z109, 0x55), z108);
        const __m512d z127 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z111, 0x55), z110);
        const __m512d z129 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z113, 0x55), z112);
        const __m512d z131 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z115, 0x55), z114);
        const __m512d z133 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z117, 0x55), z116);
        const __m512d z134 = _mm512_sub_pd(z79, _mm512_xor_pd(_mm512_permute_pd(z103, 0x55), _M_IM));
        const __m512d z135 = _mm512_sub_pd(z104, _mm512_xor_pd(_mm512_permute_pd(z105, 0x55), _M_IM));
        const __m512d z136 = _mm512_sub_pd(z106, _mm512_xor_pd(_mm512_permute_pd(z107, 0x55), _M_IM));
        const __m512d z137 = _mm512_sub_pd(z108, _mm512_xor_pd(_mm512_permute_pd(z109, 0x55), _M_IM));
        const __m512d z138 = _mm512_sub_pd(z110, _mm512_xor_pd(_mm512_permute_pd(z111, 0x55), _M_IM));
        const __m512d z139 = _mm512_sub_pd(z112, _mm512_xor_pd(_mm512_permute_pd(z113, 0x55), _M_IM));
        const __m512d z140 = _mm512_sub_pd(z114, _mm512_xor_pd(_mm512_permute_pd(z115, 0x55), _M_IM));
        const __m512d z141 = _mm512_sub_pd(z116, _mm512_xor_pd(_mm512_permute_pd(z117, 0x55), _M_IM));
        const __m512d z142 = _mm512_shuffle_f64x2(z134, z135, 0x88);
        const __m512d z143 = _mm512_shuffle_f64x2(z134, z135, 0xDD);
        const __m512d z144 = _mm512_shuffle_f64x2(z136, z137, 0x88);
        const __m512d z146 = _mm512_shuffle_f64x2(z142, z144, 0x88);
        const __m512d z147 = _mm512_shuffle_f64x2(z142, z144, 0xDD);
        const __m512d z145 = _mm512_shuffle_f64x2(z136, z137, 0xDD);
        const __m512d z148 = _mm512_shuffle_f64x2(z143, z145, 0x88);
        const __m512d z149 = _mm512_shuffle_f64x2(z143, z145, 0xDD);
        const __m512d z150 = _mm512_shuffle_f64x2(z138, z139, 0x88);
        const __m512d z151 = _mm512_shuffle_f64x2(z138, z139, 0xDD);
        const __m512d z152 = _mm512_shuffle_f64x2(z140, z141, 0x88);
        const __m512d z154 = _mm512_shuffle_f64x2(z150, z152, 0x88);
        const __m512d z155 = _mm512_shuffle_f64x2(z150, z152, 0xDD);
        const __m512d z153 = _mm512_shuffle_f64x2(z140, z141, 0xDD);
        const __m512d z156 = _mm512_shuffle_f64x2(z151, z153, 0x88);
        const __m512d z157 = _mm512_shuffle_f64x2(z151, z153, 0xDD);
        const __m512d z158 = _mm512_shuffle_f64x2(z119, z121, 0x88);
        const __m512d z159 = _mm512_shuffle_f64x2(z119, z121, 0xDD);
        const __m512d z160 = _mm512_shuffle_f64x2(z123, z125, 0x88);
        const __m512d z162 = _mm512_shuffle_f64x2(z158, z160, 0x88);
        const __m512d z163 = _mm512_shuffle_f64x2(z158, z160, 0xDD);
        const __m512d z161 = _mm512_shuffle_f64x2(z123, z125, 0xDD);
        const __m512d z164 = _mm512_shuffle_f64x2(z159, z161, 0x88);
        const __m512d z165 = _mm512_shuffle_f64x2(z159, z161, 0xDD);
        const __m512d z166 = _mm512_shuffle_f64x2(z127, z129, 0x88);
        const __m512d z167 = _mm512_shuffle_f64x2(z127, z129, 0xDD);
        const __m512d z168 = _mm512_shuffle_f64x2(z131, z133, 0x88);
        const __m512d z170 = _mm512_shuffle_f64x2(z166, z168, 0x88);
        const __m512d z171 = _mm512_shuffle_f64x2(z166, z168, 0xDD);
        const __m512d z169 = _mm512_shuffle_f64x2(z131, z133, 0xDD);
        const __m512d z172 = _mm512_shuffle_f64x2(z167, z169, 0x88);
        const __m512d z173 = _mm512_shuffle_f64x2(z167, z169, 0xDD);
        _mm512_storeu_pd(&zout[2*((size_t)k*OLs + 0)], z146);
        _mm512_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 0)], z148);
        _mm512_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 0)], z147);
        _mm512_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 0)], z149);
        _mm512_storeu_pd(&zout[2*((size_t)k*OLs + 4)], z154);
        _mm512_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 4)], z156);
        _mm512_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 4)], z155);
        _mm512_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 4)], z157);
        _mm512_storeu_pd(&zout[2*(((size_t)Ls - k - 0)*OLs + 0)], _mm512_xor_pd(z162, _M_IM));
        _mm512_storeu_pd(&zout[2*(((size_t)Ls - k - 1)*OLs + 0)], _mm512_xor_pd(z164, _M_IM));
        _mm512_storeu_pd(&zout[2*(((size_t)Ls - k - 2)*OLs + 0)], _mm512_xor_pd(z163, _M_IM));
        _mm512_storeu_pd(&zout[2*(((size_t)Ls - k - 3)*OLs + 0)], _mm512_xor_pd(z165, _M_IM));
        _mm512_storeu_pd(&zout[2*(((size_t)Ls - k - 0)*OLs + 4)], _mm512_xor_pd(z170, _M_IM));
        _mm512_storeu_pd(&zout[2*(((size_t)Ls - k - 1)*OLs + 4)], _mm512_xor_pd(z172, _M_IM));
        _mm512_storeu_pd(&zout[2*(((size_t)Ls - k - 2)*OLs + 4)], _mm512_xor_pd(z171, _M_IM));
        _mm512_storeu_pd(&zout[2*(((size_t)Ls - k - 3)*OLs + 4)], _mm512_xor_pd(z173, _M_IM));
        }
    }
    if (k + 2 <= count) {  /* two regular columns: the same DAG at 256 bits, the record's lanes 0 and 1 */
        const double *twp = tw_re + ((k - 1) / 4) * (size_t)240;
        { /* a regular column pair at 256 bits */
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m256d z2 = _mm256_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m256d z3 = _mm256_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m256d z4 = _mm256_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m256d z5 = _mm256_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m256d z6 = _mm256_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m256d z7 = _mm256_loadu_pd(&zin[2*((size_t)7*Ls + k)]);
        const __m256d z8 = _mm256_xor_pd(_mm256_permute4x64_pd(_mm256_loadu_pd(&zin[2*((size_t)8*Ls - k - 1)]), 0x4E), _M_IM_y);
        const __m256d z9 = _mm256_xor_pd(_mm256_permute4x64_pd(_mm256_loadu_pd(&zin[2*((size_t)7*Ls - k - 1)]), 0x4E), _M_IM_y);
        const __m256d z10 = _mm256_xor_pd(_mm256_permute4x64_pd(_mm256_loadu_pd(&zin[2*((size_t)6*Ls - k - 1)]), 0x4E), _M_IM_y);
        const __m256d z11 = _mm256_xor_pd(_mm256_permute4x64_pd(_mm256_loadu_pd(&zin[2*((size_t)5*Ls - k - 1)]), 0x4E), _M_IM_y);
        const __m256d z12 = _mm256_xor_pd(_mm256_permute4x64_pd(_mm256_loadu_pd(&zin[2*((size_t)4*Ls - k - 1)]), 0x4E), _M_IM_y);
        const __m256d z13 = _mm256_xor_pd(_mm256_permute4x64_pd(_mm256_loadu_pd(&zin[2*((size_t)3*Ls - k - 1)]), 0x4E), _M_IM_y);
        const __m256d z14 = _mm256_xor_pd(_mm256_permute4x64_pd(_mm256_loadu_pd(&zin[2*((size_t)2*Ls - k - 1)]), 0x4E), _M_IM_y);
        const __m256d z15 = _mm256_xor_pd(_mm256_permute4x64_pd(_mm256_loadu_pd(&zin[2*((size_t)1*Ls - k - 1)]), 0x4E), _M_IM_y);
        const __m256d z16 = _mm256_sub_pd(z0, z8);
        const __m256d z17 = _mm256_add_pd(z0, z8);
        const __m256d z47 = _mm256_sub_pd(z1, z9);
        const __m256d z48 = _mm256_add_pd(z1, z9);
        const __m256d z25 = _mm256_sub_pd(z2, z10);
        const __m256d z26 = _mm256_add_pd(z2, z10);
        const __m256d z56 = _mm256_sub_pd(z3, z11);
        const __m256d z57 = _mm256_add_pd(z3, z11);
        const __m256d z18 = _mm256_sub_pd(z4, z12);
        const __m256d z19 = _mm256_add_pd(z4, z12);
        const __m256d z23 = _mm256_fnmadd_pd(_ZW5_s, _mm256_permute_pd(z18, 0x5), z16);
        const __m256d z24 = _mm256_fmadd_pd(_ZW5_s, _mm256_permute_pd(z18, 0x5), z16);
        const __m256d z20 = _mm256_sub_pd(z17, z19);
        const __m256d z21 = _mm256_add_pd(z17, z19);
        const __m256d z49 = _mm256_sub_pd(z5, z13);
        const __m256d z50 = _mm256_add_pd(z5, z13);
        const __m256d z51 = _mm256_sub_pd(z48, z50);
        const __m256d z54 = _mm256_fnmadd_pd(_ZW5_s, _mm256_permute_pd(z49, 0x5), z47);
        const __m256d z55 = _mm256_fmadd_pd(_ZW5_s, _mm256_permute_pd(z49, 0x5), z47);
        const __m256d z52 = _mm256_add_pd(z48, z50);
        const __m256d z27 = _mm256_sub_pd(z6, z14);
        const __m256d z32 = _mm256_fnmadd_pd(_ZW5_s, _mm256_permute_pd(z27, 0x5), z25);
        const __m256d z33 = _mm256_fmadd_pd(_ZW5_s, _mm256_permute_pd(z27, 0x5), z25);
        const __m256d z28 = _mm256_add_pd(z6, z14);
        const __m256d z43 = _mm256_xor_pd(_mm256_permute_pd(z32, 0x5), _M_RE_y);
        const __m256d z29 = _mm256_sub_pd(z26, z28);
        const __m256d z37 = _mm256_fmadd_pd(_ZW5_s, _mm256_permute_pd(z33, 0x5), z33);
        const __m256d z44 = _mm256_sub_pd(z43, z32);
        const __m256d z30 = _mm256_add_pd(z26, z28);
        const __m256d z38 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z37, z24);
        const __m256d z39 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z37, z24);
        const __m256d z45 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z44, z23);
        const __m256d z46 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z44, z23);
        const __m256d z34 = _mm256_sub_pd(z21, z30);
        const __m256d z35 = _mm256_add_pd(z21, z30);
        const __m256d z41 = _mm256_fnmadd_pd(_ZW5_s, _mm256_permute_pd(z29, 0x5), z20);
        const __m256d z42 = _mm256_fmadd_pd(_ZW5_s, _mm256_permute_pd(z29, 0x5), z20);
        const __m256d z58 = _mm256_sub_pd(z7, z15);
        const __m256d z59 = _mm256_add_pd(z7, z15);
        const __m256d z63 = _mm256_fnmadd_pd(_ZW5_s, _mm256_permute_pd(z58, 0x5), z56);
        const __m256d z64 = _mm256_fmadd_pd(_ZW5_s, _mm256_permute_pd(z58, 0x5), z56);
        const __m256d z60 = _mm256_sub_pd(z57, z59);
        const __m256d z74 = _mm256_xor_pd(_mm256_permute_pd(z63, 0x5), _M_RE_y);
        const __m256d z68 = _mm256_fmadd_pd(_ZW5_s, _mm256_permute_pd(z64, 0x5), z64);
        const __m256d z75 = _mm256_sub_pd(z74, z63);
        const __m256d z61 = _mm256_add_pd(z57, z59);
        const __m256d z69 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z68, z55);
        const __m256d z70 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z68, z55);
        const __m256d z72 = _mm256_fnmadd_pd(_ZW5_s, _mm256_permute_pd(z60, 0x5), z51);
        const __m256d z73 = _mm256_fmadd_pd(_ZW5_s, _mm256_permute_pd(z60, 0x5), z51);
        const __m256d z76 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z75, z54);
        const __m256d z77 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z75, z54);
        const __m256d z65 = _mm256_sub_pd(z52, z61);
        const __m256d z80 = _mm256_fmadd_pd(_ZW6_c, z70, _mm256_mul_pd(_ZW6_s, _mm256_permute_pd(z70, 0x5)));
        const __m256d z87 = _mm256_fmadd_pd(_ZW7_c, z77, _mm256_mul_pd(_ZW7_s, _mm256_permute_pd(z77, 0x5)));
        const __m256d z93 = _mm256_fmadd_pd(_ZW8_c, z69, _mm256_mul_pd(_ZW8_s, _mm256_permute_pd(z69, 0x5)));
        const __m256d z96 = _mm256_xor_pd(_mm256_permute_pd(z72, 0x5), _M_RE_y);
        const __m256d z100 = _mm256_fmadd_pd(_ZW9_c, z76, _mm256_mul_pd(_ZW9_s, _mm256_permute_pd(z76, 0x5)));
        const __m256d z66 = _mm256_add_pd(z52, z61);
        const __m256d z81 = _mm256_sub_pd(z39, z80);
        const __m256d z82 = _mm256_add_pd(z39, z80);
        const __m256d z84 = _mm256_fmadd_pd(_ZW5_s, _mm256_permute_pd(z73, 0x5), z73);
        const __m256d z88 = _mm256_sub_pd(z46, z87);
        const __m256d z89 = _mm256_add_pd(z46, z87);
        const __m256d z94 = _mm256_sub_pd(z38, z93);
        const __m256d z95 = _mm256_add_pd(z38, z93);
        const __m256d z97 = _mm256_sub_pd(z96, z72);
        const __m256d z101 = _mm256_sub_pd(z45, z100);
        const __m256d z102 = _mm256_add_pd(z45, z100);
        const __m256d z78 = _mm256_sub_pd(z35, z66);
        const __m256d z85 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z84, z42);
        const __m256d z86 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z84, z42);
        const __m256d z91 = _mm256_fnmadd_pd(_ZW5_s, _mm256_permute_pd(z65, 0x5), z34);
        const __m256d z92 = _mm256_fmadd_pd(_ZW5_s, _mm256_permute_pd(z65, 0x5), z34);
        const __m256d z98 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z97, z41);
        const __m256d z99 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z97, z41);
        const __m256d z103 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[0]), z82, _mm256_mul_pd(_mm256_loadu_pd(&twp[8]), _mm256_permute_pd(z82, 0x5)));
        const __m256d z105 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[32]), z89, _mm256_mul_pd(_mm256_loadu_pd(&twp[40]), _mm256_permute_pd(z89, 0x5)));
        const __m256d z107 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[64]), z95, _mm256_mul_pd(_mm256_loadu_pd(&twp[72]), _mm256_permute_pd(z95, 0x5)));
        const __m256d z109 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[96]), z102, _mm256_mul_pd(_mm256_loadu_pd(&twp[104]), _mm256_permute_pd(z102, 0x5)));
        const __m256d z111 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[128]), z81, _mm256_mul_pd(_mm256_loadu_pd(&twp[136]), _mm256_permute_pd(z81, 0x5)));
        const __m256d z113 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[160]), z88, _mm256_mul_pd(_mm256_loadu_pd(&twp[168]), _mm256_permute_pd(z88, 0x5)));
        const __m256d z115 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[192]), z94, _mm256_mul_pd(_mm256_loadu_pd(&twp[200]), _mm256_permute_pd(z94, 0x5)));
        const __m256d z117 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[224]), z101, _mm256_mul_pd(_mm256_loadu_pd(&twp[232]), _mm256_permute_pd(z101, 0x5)));
        const __m256d z79 = _mm256_add_pd(z35, z66);
        const __m256d z104 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[16]), z86, _mm256_mul_pd(_mm256_loadu_pd(&twp[24]), _mm256_permute_pd(z86, 0x5)));
        const __m256d z106 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[48]), z92, _mm256_mul_pd(_mm256_loadu_pd(&twp[56]), _mm256_permute_pd(z92, 0x5)));
        const __m256d z108 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[80]), z99, _mm256_mul_pd(_mm256_loadu_pd(&twp[88]), _mm256_permute_pd(z99, 0x5)));
        const __m256d z110 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[112]), z78, _mm256_mul_pd(_mm256_loadu_pd(&twp[120]), _mm256_permute_pd(z78, 0x5)));
        const __m256d z112 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[144]), z85, _mm256_mul_pd(_mm256_loadu_pd(&twp[152]), _mm256_permute_pd(z85, 0x5)));
        const __m256d z114 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[176]), z91, _mm256_mul_pd(_mm256_loadu_pd(&twp[184]), _mm256_permute_pd(z91, 0x5)));
        const __m256d z116 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[208]), z98, _mm256_mul_pd(_mm256_loadu_pd(&twp[216]), _mm256_permute_pd(z98, 0x5)));
        const __m256d z119 = _mm256_fnmadd_pd(_ZW5_s, _mm256_permute_pd(z103, 0x5), z79);
        const __m256d z121 = _mm256_fnmadd_pd(_ZW5_s, _mm256_permute_pd(z105, 0x5), z104);
        const __m256d z150 = _mm256_permute2f128_pd(z119, z121, 0x20);
        const __m256d z151 = _mm256_permute2f128_pd(z119, z121, 0x31);
        const __m256d z123 = _mm256_fnmadd_pd(_ZW5_s, _mm256_permute_pd(z107, 0x5), z106);
        const __m256d z125 = _mm256_fnmadd_pd(_ZW5_s, _mm256_permute_pd(z109, 0x5), z108);
        const __m256d z152 = _mm256_permute2f128_pd(z123, z125, 0x20);
        const __m256d z153 = _mm256_permute2f128_pd(z123, z125, 0x31);
        const __m256d z127 = _mm256_fnmadd_pd(_ZW5_s, _mm256_permute_pd(z111, 0x5), z110);
        const __m256d z129 = _mm256_fnmadd_pd(_ZW5_s, _mm256_permute_pd(z113, 0x5), z112);
        const __m256d z154 = _mm256_permute2f128_pd(z127, z129, 0x20);
        const __m256d z155 = _mm256_permute2f128_pd(z127, z129, 0x31);
        const __m256d z131 = _mm256_fnmadd_pd(_ZW5_s, _mm256_permute_pd(z115, 0x5), z114);
        const __m256d z133 = _mm256_fnmadd_pd(_ZW5_s, _mm256_permute_pd(z117, 0x5), z116);
        const __m256d z156 = _mm256_permute2f128_pd(z131, z133, 0x20);
        const __m256d z157 = _mm256_permute2f128_pd(z131, z133, 0x31);
        const __m256d z134 = _mm256_addsub_pd(z79, _mm256_permute_pd(z103, 0x5));
        const __m256d z135 = _mm256_addsub_pd(z104, _mm256_permute_pd(z105, 0x5));
        const __m256d z142 = _mm256_permute2f128_pd(z134, z135, 0x20);
        const __m256d z143 = _mm256_permute2f128_pd(z134, z135, 0x31);
        const __m256d z136 = _mm256_addsub_pd(z106, _mm256_permute_pd(z107, 0x5));
        const __m256d z137 = _mm256_addsub_pd(z108, _mm256_permute_pd(z109, 0x5));
        const __m256d z144 = _mm256_permute2f128_pd(z136, z137, 0x20);
        const __m256d z145 = _mm256_permute2f128_pd(z136, z137, 0x31);
        const __m256d z138 = _mm256_addsub_pd(z110, _mm256_permute_pd(z111, 0x5));
        const __m256d z139 = _mm256_addsub_pd(z112, _mm256_permute_pd(z113, 0x5));
        const __m256d z146 = _mm256_permute2f128_pd(z138, z139, 0x20);
        const __m256d z147 = _mm256_permute2f128_pd(z138, z139, 0x31);
        const __m256d z140 = _mm256_addsub_pd(z114, _mm256_permute_pd(z115, 0x5));
        const __m256d z141 = _mm256_addsub_pd(z116, _mm256_permute_pd(z117, 0x5));
        const __m256d z148 = _mm256_permute2f128_pd(z140, z141, 0x20);
        const __m256d z149 = _mm256_permute2f128_pd(z140, z141, 0x31);
        _mm256_storeu_pd(&zout[2*((size_t)k*OLs + 0)], z142);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 0)], z143);
        _mm256_storeu_pd(&zout[2*((size_t)k*OLs + 2)], z144);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 2)], z145);
        _mm256_storeu_pd(&zout[2*((size_t)k*OLs + 4)], z146);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 4)], z147);
        _mm256_storeu_pd(&zout[2*((size_t)k*OLs + 6)], z148);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 6)], z149);
        _mm256_storeu_pd(&zout[2*(((size_t)Ls - k - 0)*OLs + 0)], _mm256_xor_pd(z150, _M_IM_y));
        _mm256_storeu_pd(&zout[2*(((size_t)Ls - k - 1)*OLs + 0)], _mm256_xor_pd(z151, _M_IM_y));
        _mm256_storeu_pd(&zout[2*(((size_t)Ls - k - 0)*OLs + 2)], _mm256_xor_pd(z152, _M_IM_y));
        _mm256_storeu_pd(&zout[2*(((size_t)Ls - k - 1)*OLs + 2)], _mm256_xor_pd(z153, _M_IM_y));
        _mm256_storeu_pd(&zout[2*(((size_t)Ls - k - 0)*OLs + 4)], _mm256_xor_pd(z154, _M_IM_y));
        _mm256_storeu_pd(&zout[2*(((size_t)Ls - k - 1)*OLs + 4)], _mm256_xor_pd(z155, _M_IM_y));
        _mm256_storeu_pd(&zout[2*(((size_t)Ls - k - 0)*OLs + 6)], _mm256_xor_pd(z156, _M_IM_y));
        _mm256_storeu_pd(&zout[2*(((size_t)Ls - k - 1)*OLs + 6)], _mm256_xor_pd(z157, _M_IM_y));
        }
        k += 2;
    }
    if (k < count) {  /* the last regular column: the same DAG at VEX-128, at its lane of the record */
        const double *twp = tw_re + ((k - 1) / 4) * (size_t)240 + 2 * ((k - 1) % 4);
        { /* the last regular column at VEX-128 */
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m128d z1 = _mm_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m128d z2 = _mm_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m128d z3 = _mm_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m128d z4 = _mm_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m128d z5 = _mm_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m128d z6 = _mm_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m128d z7 = _mm_loadu_pd(&zin[2*((size_t)7*Ls + k)]);
        const __m128d z8 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)8*Ls - k - 0)]), _M_IM_n);
        const __m128d z9 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)7*Ls - k - 0)]), _M_IM_n);
        const __m128d z10 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)6*Ls - k - 0)]), _M_IM_n);
        const __m128d z11 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)5*Ls - k - 0)]), _M_IM_n);
        const __m128d z12 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)4*Ls - k - 0)]), _M_IM_n);
        const __m128d z13 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)3*Ls - k - 0)]), _M_IM_n);
        const __m128d z14 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)2*Ls - k - 0)]), _M_IM_n);
        const __m128d z15 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)1*Ls - k - 0)]), _M_IM_n);
        const __m128d z16 = _mm_sub_pd(z0, z8);
        const __m128d z17 = _mm_add_pd(z0, z8);
        const __m128d z47 = _mm_sub_pd(z1, z9);
        const __m128d z48 = _mm_add_pd(z1, z9);
        const __m128d z25 = _mm_sub_pd(z2, z10);
        const __m128d z26 = _mm_add_pd(z2, z10);
        const __m128d z56 = _mm_sub_pd(z3, z11);
        const __m128d z57 = _mm_add_pd(z3, z11);
        const __m128d z18 = _mm_sub_pd(z4, z12);
        const __m128d z19 = _mm_add_pd(z4, z12);
        const __m128d z23 = _mm_fnmadd_pd(_ZW10_s, _mm_permute_pd(z18, 0x1), z16);
        const __m128d z24 = _mm_fmadd_pd(_ZW10_s, _mm_permute_pd(z18, 0x1), z16);
        const __m128d z20 = _mm_sub_pd(z17, z19);
        const __m128d z21 = _mm_add_pd(z17, z19);
        const __m128d z49 = _mm_sub_pd(z5, z13);
        const __m128d z50 = _mm_add_pd(z5, z13);
        const __m128d z51 = _mm_sub_pd(z48, z50);
        const __m128d z54 = _mm_fnmadd_pd(_ZW10_s, _mm_permute_pd(z49, 0x1), z47);
        const __m128d z55 = _mm_fmadd_pd(_ZW10_s, _mm_permute_pd(z49, 0x1), z47);
        const __m128d z52 = _mm_add_pd(z48, z50);
        const __m128d z27 = _mm_sub_pd(z6, z14);
        const __m128d z32 = _mm_fnmadd_pd(_ZW10_s, _mm_permute_pd(z27, 0x1), z25);
        const __m128d z33 = _mm_fmadd_pd(_ZW10_s, _mm_permute_pd(z27, 0x1), z25);
        const __m128d z28 = _mm_add_pd(z6, z14);
        const __m128d z43 = _mm_xor_pd(_mm_permute_pd(z32, 0x1), _M_RE_n);
        const __m128d z29 = _mm_sub_pd(z26, z28);
        const __m128d z37 = _mm_fmadd_pd(_ZW10_s, _mm_permute_pd(z33, 0x1), z33);
        const __m128d z44 = _mm_sub_pd(z43, z32);
        const __m128d z30 = _mm_add_pd(z26, z28);
        const __m128d z38 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z37, z24);
        const __m128d z39 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z37, z24);
        const __m128d z45 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z44, z23);
        const __m128d z46 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z44, z23);
        const __m128d z34 = _mm_sub_pd(z21, z30);
        const __m128d z35 = _mm_add_pd(z21, z30);
        const __m128d z41 = _mm_fnmadd_pd(_ZW10_s, _mm_permute_pd(z29, 0x1), z20);
        const __m128d z42 = _mm_fmadd_pd(_ZW10_s, _mm_permute_pd(z29, 0x1), z20);
        const __m128d z58 = _mm_sub_pd(z7, z15);
        const __m128d z59 = _mm_add_pd(z7, z15);
        const __m128d z63 = _mm_fnmadd_pd(_ZW10_s, _mm_permute_pd(z58, 0x1), z56);
        const __m128d z64 = _mm_fmadd_pd(_ZW10_s, _mm_permute_pd(z58, 0x1), z56);
        const __m128d z60 = _mm_sub_pd(z57, z59);
        const __m128d z74 = _mm_xor_pd(_mm_permute_pd(z63, 0x1), _M_RE_n);
        const __m128d z68 = _mm_fmadd_pd(_ZW10_s, _mm_permute_pd(z64, 0x1), z64);
        const __m128d z75 = _mm_sub_pd(z74, z63);
        const __m128d z61 = _mm_add_pd(z57, z59);
        const __m128d z69 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z68, z55);
        const __m128d z70 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z68, z55);
        const __m128d z72 = _mm_fnmadd_pd(_ZW10_s, _mm_permute_pd(z60, 0x1), z51);
        const __m128d z73 = _mm_fmadd_pd(_ZW10_s, _mm_permute_pd(z60, 0x1), z51);
        const __m128d z76 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z75, z54);
        const __m128d z77 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z75, z54);
        const __m128d z65 = _mm_sub_pd(z52, z61);
        const __m128d z80 = _mm_fmadd_pd(_ZW11_c, z70, _mm_mul_pd(_ZW11_s, _mm_permute_pd(z70, 0x1)));
        const __m128d z87 = _mm_fmadd_pd(_ZW12_c, z77, _mm_mul_pd(_ZW12_s, _mm_permute_pd(z77, 0x1)));
        const __m128d z93 = _mm_fmadd_pd(_ZW13_c, z69, _mm_mul_pd(_ZW13_s, _mm_permute_pd(z69, 0x1)));
        const __m128d z96 = _mm_xor_pd(_mm_permute_pd(z72, 0x1), _M_RE_n);
        const __m128d z100 = _mm_fmadd_pd(_ZW14_c, z76, _mm_mul_pd(_ZW14_s, _mm_permute_pd(z76, 0x1)));
        const __m128d z66 = _mm_add_pd(z52, z61);
        const __m128d z81 = _mm_sub_pd(z39, z80);
        const __m128d z82 = _mm_add_pd(z39, z80);
        const __m128d z84 = _mm_fmadd_pd(_ZW10_s, _mm_permute_pd(z73, 0x1), z73);
        const __m128d z88 = _mm_sub_pd(z46, z87);
        const __m128d z89 = _mm_add_pd(z46, z87);
        const __m128d z94 = _mm_sub_pd(z38, z93);
        const __m128d z95 = _mm_add_pd(z38, z93);
        const __m128d z97 = _mm_sub_pd(z96, z72);
        const __m128d z101 = _mm_sub_pd(z45, z100);
        const __m128d z102 = _mm_add_pd(z45, z100);
        const __m128d z78 = _mm_sub_pd(z35, z66);
        const __m128d z85 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z84, z42);
        const __m128d z86 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z84, z42);
        const __m128d z91 = _mm_fnmadd_pd(_ZW10_s, _mm_permute_pd(z65, 0x1), z34);
        const __m128d z92 = _mm_fmadd_pd(_ZW10_s, _mm_permute_pd(z65, 0x1), z34);
        const __m128d z98 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z97, z41);
        const __m128d z99 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z97, z41);
        const __m128d z103 = _mm_fmadd_pd(_mm_loadu_pd(&twp[0]), z82, _mm_mul_pd(_mm_loadu_pd(&twp[8]), _mm_permute_pd(z82, 0x1)));
        const __m128d z105 = _mm_fmadd_pd(_mm_loadu_pd(&twp[32]), z89, _mm_mul_pd(_mm_loadu_pd(&twp[40]), _mm_permute_pd(z89, 0x1)));
        const __m128d z107 = _mm_fmadd_pd(_mm_loadu_pd(&twp[64]), z95, _mm_mul_pd(_mm_loadu_pd(&twp[72]), _mm_permute_pd(z95, 0x1)));
        const __m128d z109 = _mm_fmadd_pd(_mm_loadu_pd(&twp[96]), z102, _mm_mul_pd(_mm_loadu_pd(&twp[104]), _mm_permute_pd(z102, 0x1)));
        const __m128d z111 = _mm_fmadd_pd(_mm_loadu_pd(&twp[128]), z81, _mm_mul_pd(_mm_loadu_pd(&twp[136]), _mm_permute_pd(z81, 0x1)));
        const __m128d z113 = _mm_fmadd_pd(_mm_loadu_pd(&twp[160]), z88, _mm_mul_pd(_mm_loadu_pd(&twp[168]), _mm_permute_pd(z88, 0x1)));
        const __m128d z115 = _mm_fmadd_pd(_mm_loadu_pd(&twp[192]), z94, _mm_mul_pd(_mm_loadu_pd(&twp[200]), _mm_permute_pd(z94, 0x1)));
        const __m128d z117 = _mm_fmadd_pd(_mm_loadu_pd(&twp[224]), z101, _mm_mul_pd(_mm_loadu_pd(&twp[232]), _mm_permute_pd(z101, 0x1)));
        const __m128d z79 = _mm_add_pd(z35, z66);
        const __m128d z134 = _mm_addsub_pd(z79, _mm_permute_pd(z103, 0x1));
        const __m128d z104 = _mm_fmadd_pd(_mm_loadu_pd(&twp[16]), z86, _mm_mul_pd(_mm_loadu_pd(&twp[24]), _mm_permute_pd(z86, 0x1)));
        const __m128d z135 = _mm_addsub_pd(z104, _mm_permute_pd(z105, 0x1));
        const __m128d z106 = _mm_fmadd_pd(_mm_loadu_pd(&twp[48]), z92, _mm_mul_pd(_mm_loadu_pd(&twp[56]), _mm_permute_pd(z92, 0x1)));
        const __m128d z136 = _mm_addsub_pd(z106, _mm_permute_pd(z107, 0x1));
        const __m128d z108 = _mm_fmadd_pd(_mm_loadu_pd(&twp[80]), z99, _mm_mul_pd(_mm_loadu_pd(&twp[88]), _mm_permute_pd(z99, 0x1)));
        const __m128d z137 = _mm_addsub_pd(z108, _mm_permute_pd(z109, 0x1));
        const __m128d z110 = _mm_fmadd_pd(_mm_loadu_pd(&twp[112]), z78, _mm_mul_pd(_mm_loadu_pd(&twp[120]), _mm_permute_pd(z78, 0x1)));
        const __m128d z138 = _mm_addsub_pd(z110, _mm_permute_pd(z111, 0x1));
        const __m128d z112 = _mm_fmadd_pd(_mm_loadu_pd(&twp[144]), z85, _mm_mul_pd(_mm_loadu_pd(&twp[152]), _mm_permute_pd(z85, 0x1)));
        const __m128d z139 = _mm_addsub_pd(z112, _mm_permute_pd(z113, 0x1));
        const __m128d z114 = _mm_fmadd_pd(_mm_loadu_pd(&twp[176]), z91, _mm_mul_pd(_mm_loadu_pd(&twp[184]), _mm_permute_pd(z91, 0x1)));
        const __m128d z140 = _mm_addsub_pd(z114, _mm_permute_pd(z115, 0x1));
        const __m128d z116 = _mm_fmadd_pd(_mm_loadu_pd(&twp[208]), z98, _mm_mul_pd(_mm_loadu_pd(&twp[216]), _mm_permute_pd(z98, 0x1)));
        const __m128d z141 = _mm_addsub_pd(z116, _mm_permute_pd(z117, 0x1));
        const __m128d z119 = _mm_fnmadd_pd(_ZW10_s, _mm_permute_pd(z103, 0x1), z79);
        const __m128d z121 = _mm_fnmadd_pd(_ZW10_s, _mm_permute_pd(z105, 0x1), z104);
        const __m128d z123 = _mm_fnmadd_pd(_ZW10_s, _mm_permute_pd(z107, 0x1), z106);
        const __m128d z125 = _mm_fnmadd_pd(_ZW10_s, _mm_permute_pd(z109, 0x1), z108);
        const __m128d z127 = _mm_fnmadd_pd(_ZW10_s, _mm_permute_pd(z111, 0x1), z110);
        const __m128d z129 = _mm_fnmadd_pd(_ZW10_s, _mm_permute_pd(z113, 0x1), z112);
        const __m128d z131 = _mm_fnmadd_pd(_ZW10_s, _mm_permute_pd(z115, 0x1), z114);
        const __m128d z133 = _mm_fnmadd_pd(_ZW10_s, _mm_permute_pd(z117, 0x1), z116);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 0)], z134);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 1)], z135);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 2)], z136);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 3)], z137);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 4)], z138);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 5)], z139);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 6)], z140);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 7)], z141);
        _mm_storeu_pd(&zout[2*(((size_t)Ls - k - 0)*OLs + 0)], _mm_xor_pd(z119, _M_IM_n));
        _mm_storeu_pd(&zout[2*(((size_t)Ls - k - 0)*OLs + 1)], _mm_xor_pd(z121, _M_IM_n));
        _mm_storeu_pd(&zout[2*(((size_t)Ls - k - 0)*OLs + 2)], _mm_xor_pd(z123, _M_IM_n));
        _mm_storeu_pd(&zout[2*(((size_t)Ls - k - 0)*OLs + 3)], _mm_xor_pd(z125, _M_IM_n));
        _mm_storeu_pd(&zout[2*(((size_t)Ls - k - 0)*OLs + 4)], _mm_xor_pd(z127, _M_IM_n));
        _mm_storeu_pd(&zout[2*(((size_t)Ls - k - 0)*OLs + 5)], _mm_xor_pd(z129, _M_IM_n));
        _mm_storeu_pd(&zout[2*(((size_t)Ls - k - 0)*OLs + 6)], _mm_xor_pd(z131, _M_IM_n));
        _mm_storeu_pd(&zout[2*(((size_t)Ls - k - 0)*OLs + 7)], _mm_xor_pd(z133, _M_IM_n));
        }
    }
    {  /* the self-mirrored columns 0 and count: one 2-lane pass at 256 bits */
        const double *twp = tw_re + ((count + 2) / 4) * (size_t)240;
        { /* the self-mirrored columns 0 and count */
        const __m256d z0 = _mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)0*Ls)])), _mm_loadu_pd(&zin[2*((size_t)0*Ls + count)]), 1);
        const __m256d z1 = _mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)1*Ls)])), _mm_loadu_pd(&zin[2*((size_t)1*Ls + count)]), 1);
        const __m256d z2 = _mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)2*Ls)])), _mm_loadu_pd(&zin[2*((size_t)2*Ls + count)]), 1);
        const __m256d z3 = _mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)3*Ls)])), _mm_loadu_pd(&zin[2*((size_t)3*Ls + count)]), 1);
        const __m256d z4 = _mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)4*Ls)])), _mm_loadu_pd(&zin[2*((size_t)4*Ls + count)]), 1);
        const __m256d z5 = _mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)5*Ls)])), _mm_loadu_pd(&zin[2*((size_t)5*Ls + count)]), 1);
        const __m256d z6 = _mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)6*Ls)])), _mm_loadu_pd(&zin[2*((size_t)6*Ls + count)]), 1);
        const __m256d z7 = _mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)7*Ls)])), _mm_loadu_pd(&zin[2*((size_t)7*Ls + count)]), 1);
        const __m256d z8 = _mm256_xor_pd(_mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)8*Ls)])), _mm_loadu_pd(&zin[2*((size_t)7*Ls + count)]), 1), _M_IMHI);
        const __m256d z9 = _mm256_xor_pd(_mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)7*Ls)])), _mm_loadu_pd(&zin[2*((size_t)6*Ls + count)]), 1), _M_IM_y);
        const __m256d z10 = _mm256_xor_pd(_mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)6*Ls)])), _mm_loadu_pd(&zin[2*((size_t)5*Ls + count)]), 1), _M_IM_y);
        const __m256d z11 = _mm256_xor_pd(_mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)5*Ls)])), _mm_loadu_pd(&zin[2*((size_t)4*Ls + count)]), 1), _M_IM_y);
        const __m256d z12 = _mm256_xor_pd(_mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)4*Ls)])), _mm_loadu_pd(&zin[2*((size_t)3*Ls + count)]), 1), _M_IM_y);
        const __m256d z13 = _mm256_xor_pd(_mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)3*Ls)])), _mm_loadu_pd(&zin[2*((size_t)2*Ls + count)]), 1), _M_IM_y);
        const __m256d z14 = _mm256_xor_pd(_mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)2*Ls)])), _mm_loadu_pd(&zin[2*((size_t)1*Ls + count)]), 1), _M_IM_y);
        const __m256d z15 = _mm256_xor_pd(_mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)1*Ls)])), _mm_loadu_pd(&zin[2*((size_t)0*Ls + count)]), 1), _M_IM_y);
        const __m256d z16 = _mm256_sub_pd(z0, z8);
        const __m256d z17 = _mm256_add_pd(z0, z8);
        const __m256d z48 = _mm256_add_pd(z1, z9);
        const __m256d z47 = _mm256_sub_pd(z1, z9);
        const __m256d z25 = _mm256_sub_pd(z2, z10);
        const __m256d z26 = _mm256_add_pd(z2, z10);
        const __m256d z56 = _mm256_sub_pd(z3, z11);
        const __m256d z57 = _mm256_add_pd(z3, z11);
        const __m256d z18 = _mm256_sub_pd(z4, z12);
        const __m256d z19 = _mm256_add_pd(z4, z12);
        const __m256d z20 = _mm256_sub_pd(z17, z19);
        const __m256d z21 = _mm256_add_pd(z17, z19);
        const __m256d z23 = _mm256_fnmadd_pd(_ZW5_s, _mm256_permute_pd(z18, 0x5), z16);
        const __m256d z24 = _mm256_fmadd_pd(_ZW5_s, _mm256_permute_pd(z18, 0x5), z16);
        const __m256d z49 = _mm256_sub_pd(z5, z13);
        const __m256d z50 = _mm256_add_pd(z5, z13);
        const __m256d z51 = _mm256_sub_pd(z48, z50);
        const __m256d z52 = _mm256_add_pd(z48, z50);
        const __m256d z54 = _mm256_fnmadd_pd(_ZW5_s, _mm256_permute_pd(z49, 0x5), z47);
        const __m256d z55 = _mm256_fmadd_pd(_ZW5_s, _mm256_permute_pd(z49, 0x5), z47);
        const __m256d z27 = _mm256_sub_pd(z6, z14);
        const __m256d z28 = _mm256_add_pd(z6, z14);
        const __m256d z32 = _mm256_fnmadd_pd(_ZW5_s, _mm256_permute_pd(z27, 0x5), z25);
        const __m256d z33 = _mm256_fmadd_pd(_ZW5_s, _mm256_permute_pd(z27, 0x5), z25);
        const __m256d z29 = _mm256_sub_pd(z26, z28);
        const __m256d z43 = _mm256_xor_pd(_mm256_permute_pd(z32, 0x5), _M_RE_y);
        const __m256d z30 = _mm256_add_pd(z26, z28);
        const __m256d z37 = _mm256_fmadd_pd(_ZW5_s, _mm256_permute_pd(z33, 0x5), z33);
        const __m256d z44 = _mm256_sub_pd(z43, z32);
        const __m256d z34 = _mm256_sub_pd(z21, z30);
        const __m256d z35 = _mm256_add_pd(z21, z30);
        const __m256d z38 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z37, z24);
        const __m256d z39 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z37, z24);
        const __m256d z41 = _mm256_fnmadd_pd(_ZW5_s, _mm256_permute_pd(z29, 0x5), z20);
        const __m256d z42 = _mm256_fmadd_pd(_ZW5_s, _mm256_permute_pd(z29, 0x5), z20);
        const __m256d z45 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z44, z23);
        const __m256d z46 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z44, z23);
        const __m256d z58 = _mm256_sub_pd(z7, z15);
        const __m256d z59 = _mm256_add_pd(z7, z15);
        const __m256d z60 = _mm256_sub_pd(z57, z59);
        const __m256d z63 = _mm256_fnmadd_pd(_ZW5_s, _mm256_permute_pd(z58, 0x5), z56);
        const __m256d z64 = _mm256_fmadd_pd(_ZW5_s, _mm256_permute_pd(z58, 0x5), z56);
        const __m256d z74 = _mm256_xor_pd(_mm256_permute_pd(z63, 0x5), _M_RE_y);
        const __m256d z61 = _mm256_add_pd(z57, z59);
        const __m256d z68 = _mm256_fmadd_pd(_ZW5_s, _mm256_permute_pd(z64, 0x5), z64);
        const __m256d z72 = _mm256_fnmadd_pd(_ZW5_s, _mm256_permute_pd(z60, 0x5), z51);
        const __m256d z73 = _mm256_fmadd_pd(_ZW5_s, _mm256_permute_pd(z60, 0x5), z51);
        const __m256d z75 = _mm256_sub_pd(z74, z63);
        const __m256d z65 = _mm256_sub_pd(z52, z61);
        const __m256d z69 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z68, z55);
        const __m256d z70 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z68, z55);
        const __m256d z76 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z75, z54);
        const __m256d z77 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z75, z54);
        const __m256d z96 = _mm256_xor_pd(_mm256_permute_pd(z72, 0x5), _M_RE_y);
        const __m256d z66 = _mm256_add_pd(z52, z61);
        const __m256d z79 = _mm256_add_pd(z35, z66);
        const __m256d z80 = _mm256_fmadd_pd(_ZW6_c, z70, _mm256_mul_pd(_ZW6_s, _mm256_permute_pd(z70, 0x5)));
        const __m256d z87 = _mm256_fmadd_pd(_ZW7_c, z77, _mm256_mul_pd(_ZW7_s, _mm256_permute_pd(z77, 0x5)));
        const __m256d z93 = _mm256_fmadd_pd(_ZW8_c, z69, _mm256_mul_pd(_ZW8_s, _mm256_permute_pd(z69, 0x5)));
        const __m256d z100 = _mm256_fmadd_pd(_ZW9_c, z76, _mm256_mul_pd(_ZW9_s, _mm256_permute_pd(z76, 0x5)));
        const __m256d z84 = _mm256_fmadd_pd(_ZW5_s, _mm256_permute_pd(z73, 0x5), z73);
        const __m256d z97 = _mm256_sub_pd(z96, z72);
        const __m256d z78 = _mm256_sub_pd(z35, z66);
        const __m256d z110 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[112]), z78, _mm256_mul_pd(_mm256_loadu_pd(&twp[120]), _mm256_permute_pd(z78, 0x5)));
        const __m256d z81 = _mm256_sub_pd(z39, z80);
        const __m256d z111 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[128]), z81, _mm256_mul_pd(_mm256_loadu_pd(&twp[136]), _mm256_permute_pd(z81, 0x5)));
        const __m256d z82 = _mm256_add_pd(z39, z80);
        const __m256d z103 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[0]), z82, _mm256_mul_pd(_mm256_loadu_pd(&twp[8]), _mm256_permute_pd(z82, 0x5)));
        const __m256d z85 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z84, z42);
        const __m256d z112 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[144]), z85, _mm256_mul_pd(_mm256_loadu_pd(&twp[152]), _mm256_permute_pd(z85, 0x5)));
        const __m256d z86 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z84, z42);
        const __m256d z104 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[16]), z86, _mm256_mul_pd(_mm256_loadu_pd(&twp[24]), _mm256_permute_pd(z86, 0x5)));
        const __m256d z88 = _mm256_sub_pd(z46, z87);
        const __m256d z113 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[160]), z88, _mm256_mul_pd(_mm256_loadu_pd(&twp[168]), _mm256_permute_pd(z88, 0x5)));
        const __m256d z89 = _mm256_add_pd(z46, z87);
        const __m256d z105 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[32]), z89, _mm256_mul_pd(_mm256_loadu_pd(&twp[40]), _mm256_permute_pd(z89, 0x5)));
        const __m256d z91 = _mm256_fnmadd_pd(_ZW5_s, _mm256_permute_pd(z65, 0x5), z34);
        const __m256d z114 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[176]), z91, _mm256_mul_pd(_mm256_loadu_pd(&twp[184]), _mm256_permute_pd(z91, 0x5)));
        const __m256d z92 = _mm256_fmadd_pd(_ZW5_s, _mm256_permute_pd(z65, 0x5), z34);
        const __m256d z106 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[48]), z92, _mm256_mul_pd(_mm256_loadu_pd(&twp[56]), _mm256_permute_pd(z92, 0x5)));
        const __m256d z94 = _mm256_sub_pd(z38, z93);
        const __m256d z115 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[192]), z94, _mm256_mul_pd(_mm256_loadu_pd(&twp[200]), _mm256_permute_pd(z94, 0x5)));
        const __m256d z95 = _mm256_add_pd(z38, z93);
        const __m256d z107 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[64]), z95, _mm256_mul_pd(_mm256_loadu_pd(&twp[72]), _mm256_permute_pd(z95, 0x5)));
        const __m256d z98 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z97, z41);
        const __m256d z116 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[208]), z98, _mm256_mul_pd(_mm256_loadu_pd(&twp[216]), _mm256_permute_pd(z98, 0x5)));
        const __m256d z99 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z97, z41);
        const __m256d z108 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[80]), z99, _mm256_mul_pd(_mm256_loadu_pd(&twp[88]), _mm256_permute_pd(z99, 0x5)));
        const __m256d z101 = _mm256_sub_pd(z45, z100);
        const __m256d z117 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[224]), z101, _mm256_mul_pd(_mm256_loadu_pd(&twp[232]), _mm256_permute_pd(z101, 0x5)));
        const __m256d z102 = _mm256_add_pd(z45, z100);
        const __m256d z109 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[96]), z102, _mm256_mul_pd(_mm256_loadu_pd(&twp[104]), _mm256_permute_pd(z102, 0x5)));
        { const __m256d _u = _mm256_unpacklo_pd(z79, z103);
          _mm_storeu_pd(&zout[2*((size_t)0)], _mm256_castpd256_pd128(_u));
          _mm_storeu_pd(&zout[2*((size_t)count*OLs + 0)], _mm256_extractf128_pd(_u, 1)); }
        { const __m256d _u = _mm256_unpacklo_pd(z104, z105);
          _mm_storeu_pd(&zout[2*((size_t)1)], _mm256_castpd256_pd128(_u));
          _mm_storeu_pd(&zout[2*((size_t)count*OLs + 1)], _mm256_extractf128_pd(_u, 1)); }
        { const __m256d _u = _mm256_unpacklo_pd(z106, z107);
          _mm_storeu_pd(&zout[2*((size_t)2)], _mm256_castpd256_pd128(_u));
          _mm_storeu_pd(&zout[2*((size_t)count*OLs + 2)], _mm256_extractf128_pd(_u, 1)); }
        { const __m256d _u = _mm256_unpacklo_pd(z108, z109);
          _mm_storeu_pd(&zout[2*((size_t)3)], _mm256_castpd256_pd128(_u));
          _mm_storeu_pd(&zout[2*((size_t)count*OLs + 3)], _mm256_extractf128_pd(_u, 1)); }
        { const __m256d _u = _mm256_unpacklo_pd(z110, z111);
          _mm_storeu_pd(&zout[2*((size_t)4)], _mm256_castpd256_pd128(_u));
          _mm_storeu_pd(&zout[2*((size_t)count*OLs + 4)], _mm256_extractf128_pd(_u, 1)); }
        { const __m256d _u = _mm256_unpacklo_pd(z112, z113);
          _mm_storeu_pd(&zout[2*((size_t)5)], _mm256_castpd256_pd128(_u));
          _mm_storeu_pd(&zout[2*((size_t)count*OLs + 5)], _mm256_extractf128_pd(_u, 1)); }
        { const __m256d _u = _mm256_unpacklo_pd(z114, z115);
          _mm_storeu_pd(&zout[2*((size_t)6)], _mm256_castpd256_pd128(_u));
          _mm_storeu_pd(&zout[2*((size_t)count*OLs + 6)], _mm256_extractf128_pd(_u, 1)); }
        { const __m256d _u = _mm256_unpacklo_pd(z116, z117);
          _mm_storeu_pd(&zout[2*((size_t)7)], _mm256_castpd256_pd128(_u));
          _mm_storeu_pd(&zout[2*((size_t)count*OLs + 7)], _mm256_extractf128_pd(_u, 1)); }
        }
    }
}
