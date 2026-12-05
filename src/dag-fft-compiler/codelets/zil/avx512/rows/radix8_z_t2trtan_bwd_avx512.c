/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix8_z_t2trtan_bwd_avx512 - an 8-point backward DFT with twiddles, stored transposed.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns k: the backward DFT of the 8 legs zin[2*(l*Ls + k)] is taken, and
 *   then output p, for p = 1..7, is multiplied by its twiddle. Output p of column k goes to
 *   zout[2*(k*OLs + p)]. The outputs of one column are adjacent, so the next pass reads whole
 *   columns and no pass transposes. The backward DFT is not normalized.
 *   tw_re is a stream of twiddle records, one set for each group of 4 columns: for each leg 1..7
 *   one record of 16 values, the cosines of the columns, each twice, and then their sines with
 *   alternating sign, [c c ..][-s +s ..]. A set is 112 values, and the kernel reads the set of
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
 *   arithmetic             40: 14 add/sub, 7 mul, 19 fused multiply-add, 0 sign flips
 *   shuffles               31
 *   loads / stores         22 / 8
 *   values alive at once   10 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 8 --cil-t2 --cil-tangent --cil-rowloop --cil-turnst --cil-form-tag --cil-bwd --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m512d _M_RE = { -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0 };  /* negate re lanes: x*(+i) */
static const __m128d _M_RE_n = { -0.0, 0.0 };  /* tail twin */
static const __m512d _ZW0_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW0_s = { -1, 1, -1, 1, -1, 1, -1, 1 };
static const __m512d _ZW1_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW1_s = { 1, -1, 1, -1, 1, -1, 1, -1 };
static const __m128d _ZW2_c = { 1, 1 };
static const __m128d _ZW2_s = { -1, 1 };
static const __m128d _ZW3_c = { 1, 1 };
static const __m128d _ZW3_s = { 1, -1 };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix8_z_t2trtan_bwd_avx512(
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
        const double *twp = tw_re + (k / 4) * (size_t)112;
        const __m512d z0 = _mm512_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m512d z1 = _mm512_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m512d z2 = _mm512_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m512d z3 = _mm512_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m512d z4 = _mm512_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m512d z5 = _mm512_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m512d z6 = _mm512_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m512d z7 = _mm512_loadu_pd(&zin[2*((size_t)7*Ls + k)]);
        const __m512d z8 = _mm512_sub_pd(z0, z4);
        const __m512d z9 = _mm512_add_pd(z0, z4);
        const __m512d z17 = _mm512_sub_pd(z1, z5);
        const __m512d z18 = _mm512_add_pd(z1, z5);
        const __m512d z10 = _mm512_sub_pd(z2, z6);
        const __m512d z11 = _mm512_add_pd(z2, z6);
        const __m512d z12 = _mm512_sub_pd(z9, z11);
        const __m512d z13 = _mm512_add_pd(z9, z11);
        const __m512d z15 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z10, 0x55), z8);
        const __m512d z16 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z10, 0x55), z8);
        const __m512d z19 = _mm512_sub_pd(z3, z7);
        const __m512d z20 = _mm512_add_pd(z3, z7);
        const __m512d z21 = _mm512_sub_pd(z18, z20);
        const __m512d z24 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z19, 0x55), z17);
        const __m512d z25 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z19, 0x55), z17);
        const __m512d z22 = _mm512_add_pd(z18, z20);
        const __m512d z27 = _mm512_add_pd(z13, z22);
        const __m512d z28 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z25, 0x55), z25);
        const __m512d z34 = _mm512_fmadd_pd(_ZW1_s, _mm512_permute_pd(z24, 0x55), z24);
        const __m512d z26 = _mm512_sub_pd(z13, z22);
        const __m512d z40 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[48]), z26, _mm512_mul_pd(_mm512_loadu_pd(&twp[56]), _mm512_permute_pd(z26, 0x55)));
        const __m512d z29 = _mm512_fnmadd_pd(_mm512_set1_pd(0.70710678118654757), z28, z16);
        const __m512d z41 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[64]), z29, _mm512_mul_pd(_mm512_loadu_pd(&twp[72]), _mm512_permute_pd(z29, 0x55)));
        const __m512d z30 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654757), z28, z16);
        const __m512d z37 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[0]), z30, _mm512_mul_pd(_mm512_loadu_pd(&twp[8]), _mm512_permute_pd(z30, 0x55)));
        const __m512d z32 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z21, 0x55), z12);
        const __m512d z42 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[80]), z32, _mm512_mul_pd(_mm512_loadu_pd(&twp[88]), _mm512_permute_pd(z32, 0x55)));
        const __m512d z33 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z21, 0x55), z12);
        const __m512d z38 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[16]), z33, _mm512_mul_pd(_mm512_loadu_pd(&twp[24]), _mm512_permute_pd(z33, 0x55)));
        const __m512d z35 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654757), z34, z15);
        const __m512d z43 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[96]), z35, _mm512_mul_pd(_mm512_loadu_pd(&twp[104]), _mm512_permute_pd(z35, 0x55)));
        const __m512d z36 = _mm512_fnmadd_pd(_mm512_set1_pd(0.70710678118654757), z34, z15);
        const __m512d z39 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[32]), z36, _mm512_mul_pd(_mm512_loadu_pd(&twp[40]), _mm512_permute_pd(z36, 0x55)));
        const __m512d z44 = _mm512_shuffle_f64x2(z27, z37, 0x88);
        const __m512d z46 = _mm512_shuffle_f64x2(z38, z39, 0x88);
        const __m512d z45 = _mm512_shuffle_f64x2(z27, z37, 0xDD);
        const __m512d z47 = _mm512_shuffle_f64x2(z38, z39, 0xDD);
        _mm512_storeu_pd(&zout[2*((size_t)k*OLs + 0)], _mm512_shuffle_f64x2(z44, z46, 0x88));
        _mm512_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 0)], _mm512_shuffle_f64x2(z45, z47, 0x88));
        _mm512_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 0)], _mm512_shuffle_f64x2(z44, z46, 0xDD));
        _mm512_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 0)], _mm512_shuffle_f64x2(z45, z47, 0xDD));
        const __m512d z56 = _mm512_shuffle_f64x2(z40, z41, 0x88);
        const __m512d z58 = _mm512_shuffle_f64x2(z42, z43, 0x88);
        const __m512d z57 = _mm512_shuffle_f64x2(z40, z41, 0xDD);
        const __m512d z59 = _mm512_shuffle_f64x2(z42, z43, 0xDD);
        _mm512_storeu_pd(&zout[2*((size_t)k*OLs + 4)], _mm512_shuffle_f64x2(z56, z58, 0x88));
        _mm512_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 4)], _mm512_shuffle_f64x2(z57, z59, 0x88));
        _mm512_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 4)], _mm512_shuffle_f64x2(z56, z58, 0xDD));
        _mm512_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 4)], _mm512_shuffle_f64x2(z57, z59, 0xDD));
    }
    /* odd-count tail: same DAG at VEX-128, one complex per iteration */
    for (; k < cnt_; ++k) {
        const double *twp = tw_re + (k / 4) * (size_t)112 + 2 * (k % 4);
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m128d z1 = _mm_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m128d z2 = _mm_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m128d z3 = _mm_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m128d z4 = _mm_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m128d z5 = _mm_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m128d z6 = _mm_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m128d z7 = _mm_loadu_pd(&zin[2*((size_t)7*Ls + k)]);
        const __m128d z8 = _mm_sub_pd(z0, z4);
        const __m128d z9 = _mm_add_pd(z0, z4);
        const __m128d z17 = _mm_sub_pd(z1, z5);
        const __m128d z18 = _mm_add_pd(z1, z5);
        const __m128d z10 = _mm_sub_pd(z2, z6);
        const __m128d z11 = _mm_add_pd(z2, z6);
        const __m128d z12 = _mm_sub_pd(z9, z11);
        const __m128d z13 = _mm_add_pd(z9, z11);
        const __m128d z15 = _mm_fnmadd_pd(_ZW2_s, _mm_permute_pd(z10, 0x1), z8);
        const __m128d z16 = _mm_fmadd_pd(_ZW2_s, _mm_permute_pd(z10, 0x1), z8);
        const __m128d z19 = _mm_sub_pd(z3, z7);
        const __m128d z20 = _mm_add_pd(z3, z7);
        const __m128d z21 = _mm_sub_pd(z18, z20);
        const __m128d z24 = _mm_fnmadd_pd(_ZW2_s, _mm_permute_pd(z19, 0x1), z17);
        const __m128d z25 = _mm_fmadd_pd(_ZW2_s, _mm_permute_pd(z19, 0x1), z17);
        const __m128d z22 = _mm_add_pd(z18, z20);
        const __m128d z27 = _mm_add_pd(z13, z22);
        const __m128d z28 = _mm_fmadd_pd(_ZW2_s, _mm_permute_pd(z25, 0x1), z25);
        const __m128d z34 = _mm_fmadd_pd(_ZW3_s, _mm_permute_pd(z24, 0x1), z24);
        const __m128d z26 = _mm_sub_pd(z13, z22);
        const __m128d z40 = _mm_fmadd_pd(_mm_loadu_pd(&twp[48]), z26, _mm_mul_pd(_mm_loadu_pd(&twp[56]), _mm_permute_pd(z26, 0x1)));
        const __m128d z29 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z28, z16);
        const __m128d z41 = _mm_fmadd_pd(_mm_loadu_pd(&twp[64]), z29, _mm_mul_pd(_mm_loadu_pd(&twp[72]), _mm_permute_pd(z29, 0x1)));
        const __m128d z30 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z28, z16);
        const __m128d z37 = _mm_fmadd_pd(_mm_loadu_pd(&twp[0]), z30, _mm_mul_pd(_mm_loadu_pd(&twp[8]), _mm_permute_pd(z30, 0x1)));
        const __m128d z32 = _mm_fnmadd_pd(_ZW2_s, _mm_permute_pd(z21, 0x1), z12);
        const __m128d z42 = _mm_fmadd_pd(_mm_loadu_pd(&twp[80]), z32, _mm_mul_pd(_mm_loadu_pd(&twp[88]), _mm_permute_pd(z32, 0x1)));
        const __m128d z33 = _mm_fmadd_pd(_ZW2_s, _mm_permute_pd(z21, 0x1), z12);
        const __m128d z38 = _mm_fmadd_pd(_mm_loadu_pd(&twp[16]), z33, _mm_mul_pd(_mm_loadu_pd(&twp[24]), _mm_permute_pd(z33, 0x1)));
        const __m128d z35 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z34, z15);
        const __m128d z43 = _mm_fmadd_pd(_mm_loadu_pd(&twp[96]), z35, _mm_mul_pd(_mm_loadu_pd(&twp[104]), _mm_permute_pd(z35, 0x1)));
        const __m128d z36 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z34, z15);
        const __m128d z39 = _mm_fmadd_pd(_mm_loadu_pd(&twp[32]), z36, _mm_mul_pd(_mm_loadu_pd(&twp[40]), _mm_permute_pd(z36, 0x1)));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 0)], z27);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 1)], z37);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 2)], z38);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 3)], z39);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 4)], z40);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 5)], z41);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 6)], z42);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 7)], z43);
    }
    zin += 2 * Gs;
    zout += 2 * OGs;
    }
}
