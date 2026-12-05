/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix10_z_t2h_bwd_avx512 - the first backward stage, of radix 10, of a real transform of N = R1
 * x R2 points: from the half spectrum to the transforms of the packed columns.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   R1 = 10 is the radix of this stage. Its input is the half spectrum X[0..N/2]. For each column
 *   p the legs are the bins X[q*R2 + p], read directly for q below R1/2 and, conjugated, from the
 *   mirror bin above. The stage takes the backward DFT of the R1 legs, multiplies each output by
 *   its twiddle, and joins the two real results into the packed values at p and at the mirror R2
 *   - p. They are stored turned, column p and packed leg c at zout[2*(p*OLs + c)], for the
 *   backward kernel n1 of the next stage. Not normalized.
 *   tw_re holds the twiddle records: one set for each group of 4 of columns, in sequence, and
 *   then the set of the two columns that are their own mirrors, at index (count + 2) / 4. A set
 *   is 9 records of 16 values: the cosines of the columns, each twice, and then their sines with
 *   alternating sign. The caller passes them conjugated. Ls and OLs are the distances between the
 *   legs of the input and of the output. tw_im, Gs and OGs are not used.
 *   `count` is R2/2, the number of stored columns. The columns 1 to count - 1 run four for each
 *   iteration of the main loop, then two at 256 bits and a last one in 128-bit vectors. The
 *   columns 0 and count are their own mirrors: they run together, as one pass of two lanes at 256
 *   bits.
 *
 * Figures, one iteration of the main loop: 4 columns
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             105: 32 add/sub, 13 mul, 33 fused multiply-add, 27 sign flips
 *   shuffles               54
 *   loads / stores         33 / 16
 *   values alive at once   15 at most, in the order written
 *   stack, GCC 16.2 -O3    10 stores, 5 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 10 --cil-t2h --cil-bwd --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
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
static const __m512d _ZW0_c = { 0.80901699437494745, 0.80901699437494745, 0.80901699437494745, 0.80901699437494745, 0.80901699437494745, 0.80901699437494745, 0.80901699437494745, 0.80901699437494745 };
static const __m512d _ZW0_s = { -0.58778525229247314, 0.58778525229247314, -0.58778525229247314, 0.58778525229247314, -0.58778525229247314, 0.58778525229247314, -0.58778525229247314, 0.58778525229247314 };
static const __m512d _ZW1_c = { 0.30901699437494745, 0.30901699437494745, 0.30901699437494745, 0.30901699437494745, 0.30901699437494745, 0.30901699437494745, 0.30901699437494745, 0.30901699437494745 };
static const __m512d _ZW1_s = { -0.95105651629515353, 0.95105651629515353, -0.95105651629515353, 0.95105651629515353, -0.95105651629515353, 0.95105651629515353, -0.95105651629515353, 0.95105651629515353 };
static const __m128d _ZW10_c = { -0.30901699437494734, -0.30901699437494734 };
static const __m128d _ZW10_s = { -0.95105651629515364, 0.95105651629515364 };
static const __m128d _ZW11_c = { -0.80901699437494734, -0.80901699437494734 };
static const __m128d _ZW11_s = { -0.58778525229247325, 0.58778525229247325 };
static const __m512d _ZW2_c = { -0.30901699437494734, -0.30901699437494734, -0.30901699437494734, -0.30901699437494734, -0.30901699437494734, -0.30901699437494734, -0.30901699437494734, -0.30901699437494734 };
static const __m512d _ZW2_s = { -0.95105651629515364, 0.95105651629515364, -0.95105651629515364, 0.95105651629515364, -0.95105651629515364, 0.95105651629515364, -0.95105651629515364, 0.95105651629515364 };
static const __m512d _ZW3_c = { -0.80901699437494734, -0.80901699437494734, -0.80901699437494734, -0.80901699437494734, -0.80901699437494734, -0.80901699437494734, -0.80901699437494734, -0.80901699437494734 };
static const __m512d _ZW3_s = { -0.58778525229247325, 0.58778525229247325, -0.58778525229247325, 0.58778525229247325, -0.58778525229247325, 0.58778525229247325, -0.58778525229247325, 0.58778525229247325 };
static const __m256d _ZW4_c = { 0.80901699437494745, 0.80901699437494745, 0.80901699437494745, 0.80901699437494745 };
static const __m256d _ZW4_s = { -0.58778525229247314, 0.58778525229247314, -0.58778525229247314, 0.58778525229247314 };
static const __m256d _ZW5_c = { 0.30901699437494745, 0.30901699437494745, 0.30901699437494745, 0.30901699437494745 };
static const __m256d _ZW5_s = { -0.95105651629515353, 0.95105651629515353, -0.95105651629515353, 0.95105651629515353 };
static const __m256d _ZW6_c = { -0.30901699437494734, -0.30901699437494734, -0.30901699437494734, -0.30901699437494734 };
static const __m256d _ZW6_s = { -0.95105651629515364, 0.95105651629515364, -0.95105651629515364, 0.95105651629515364 };
static const __m256d _ZW7_c = { -0.80901699437494734, -0.80901699437494734, -0.80901699437494734, -0.80901699437494734 };
static const __m256d _ZW7_s = { -0.58778525229247325, 0.58778525229247325, -0.58778525229247325, 0.58778525229247325 };
static const __m128d _ZW8_c = { 0.80901699437494745, 0.80901699437494745 };
static const __m128d _ZW8_s = { -0.58778525229247314, 0.58778525229247314 };
static const __m128d _ZW9_c = { 0.30901699437494745, 0.30901699437494745 };
static const __m128d _ZW9_s = { -0.95105651629515353, 0.95105651629515353 };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix10_z_t2h_bwd_avx512(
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
        const double *twp = tw_re + ((k - 1) / 4) * (size_t)144;
        { /* the column quad (k .. k+3) */
        const __m512d z0 = _mm512_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m512d z1 = _mm512_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m512d z2 = _mm512_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m512d z3 = _mm512_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m512d z4 = _mm512_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m512d z5 = _mm512_xor_pd(_mm512_shuffle_f64x2(_mm512_loadu_pd(&zin[2*((size_t)5*Ls - k - 3)]), _mm512_loadu_pd(&zin[2*((size_t)5*Ls - k - 3)]), 0x1B), _M_IM);
        const __m512d z6 = _mm512_xor_pd(_mm512_shuffle_f64x2(_mm512_loadu_pd(&zin[2*((size_t)4*Ls - k - 3)]), _mm512_loadu_pd(&zin[2*((size_t)4*Ls - k - 3)]), 0x1B), _M_IM);
        const __m512d z7 = _mm512_xor_pd(_mm512_shuffle_f64x2(_mm512_loadu_pd(&zin[2*((size_t)3*Ls - k - 3)]), _mm512_loadu_pd(&zin[2*((size_t)3*Ls - k - 3)]), 0x1B), _M_IM);
        const __m512d z8 = _mm512_xor_pd(_mm512_shuffle_f64x2(_mm512_loadu_pd(&zin[2*((size_t)2*Ls - k - 3)]), _mm512_loadu_pd(&zin[2*((size_t)2*Ls - k - 3)]), 0x1B), _M_IM);
        const __m512d z9 = _mm512_xor_pd(_mm512_shuffle_f64x2(_mm512_loadu_pd(&zin[2*((size_t)1*Ls - k - 3)]), _mm512_loadu_pd(&zin[2*((size_t)1*Ls - k - 3)]), 0x1B), _M_IM);
        const __m512d z14 = _mm512_sub_pd(z4, z6);
        const __m512d z11 = _mm512_add_pd(z4, z6);
        const __m512d z15 = _mm512_xor_pd(_mm512_permute_pd(z14, 0x55), _M_RE);
        const __m512d z32 = _mm512_sub_pd(z5, z7);
        const __m512d z29 = _mm512_add_pd(z5, z7);
        const __m512d z33 = _mm512_xor_pd(_mm512_permute_pd(z32, 0x55), _M_RE);
        const __m512d z10 = _mm512_add_pd(z2, z8);
        const __m512d z12 = _mm512_sub_pd(z2, z8);
        const __m512d z13 = _mm512_xor_pd(_mm512_permute_pd(z12, 0x55), _M_RE);
        const __m512d z18 = _mm512_fmadd_pd(_mm512_set1_pd(0.30901699437494745), z10, z0);
        const __m512d z23 = _mm512_fnmadd_pd(_mm512_set1_pd(0.80901699437494734), z10, z0);
        const __m512d z16 = _mm512_add_pd(z0, z10);
        const __m512d z19 = _mm512_fnmadd_pd(_mm512_set1_pd(0.80901699437494734), z11, z18);
        const __m512d z20 = _mm512_fmadd_pd(_mm512_set1_pd(0.61803398874989501), z15, z13);
        const __m512d z24 = _mm512_fmadd_pd(_mm512_set1_pd(0.30901699437494723), z11, z23);
        const __m512d z25 = _mm512_fnmadd_pd(_mm512_set1_pd(0.6180339887498949), z13, z15);
        const __m512d z17 = _mm512_add_pd(z16, z11);
        const __m512d z22 = _mm512_fmadd_pd(_mm512_set1_pd(0.95105651629515353), z20, z19);
        const __m512d z26 = _mm512_fmadd_pd(_mm512_set1_pd(0.95105651629515364), z25, z24);
        const __m512d z27 = _mm512_fnmadd_pd(_mm512_set1_pd(0.95105651629515364), z25, z24);
        const __m512d z21 = _mm512_fnmadd_pd(_mm512_set1_pd(0.95105651629515353), z20, z19);
        const __m512d z28 = _mm512_add_pd(z3, z9);
        const __m512d z30 = _mm512_sub_pd(z3, z9);
        const __m512d z31 = _mm512_xor_pd(_mm512_permute_pd(z30, 0x55), _M_RE);
        const __m512d z36 = _mm512_fmadd_pd(_mm512_set1_pd(0.30901699437494745), z28, z1);
        const __m512d z41 = _mm512_fnmadd_pd(_mm512_set1_pd(0.80901699437494734), z28, z1);
        const __m512d z37 = _mm512_fnmadd_pd(_mm512_set1_pd(0.80901699437494734), z29, z36);
        const __m512d z38 = _mm512_fmadd_pd(_mm512_set1_pd(0.61803398874989501), z33, z31);
        const __m512d z42 = _mm512_fmadd_pd(_mm512_set1_pd(0.30901699437494723), z29, z41);
        const __m512d z43 = _mm512_fnmadd_pd(_mm512_set1_pd(0.6180339887498949), z31, z33);
        const __m512d z34 = _mm512_add_pd(z1, z28);
        const __m512d z40 = _mm512_fmadd_pd(_mm512_set1_pd(0.95105651629515353), z38, z37);
        const __m512d z44 = _mm512_fmadd_pd(_mm512_set1_pd(0.95105651629515364), z43, z42);
        const __m512d z45 = _mm512_fnmadd_pd(_mm512_set1_pd(0.95105651629515364), z43, z42);
        const __m512d z35 = _mm512_add_pd(z34, z29);
        const __m512d z39 = _mm512_fnmadd_pd(_mm512_set1_pd(0.95105651629515353), z38, z37);
        const __m512d z48 = _mm512_fmadd_pd(_ZW0_c, z40, _mm512_mul_pd(_ZW0_s, _mm512_permute_pd(z40, 0x55)));
        const __m512d z51 = _mm512_fmadd_pd(_ZW1_c, z45, _mm512_mul_pd(_ZW1_s, _mm512_permute_pd(z45, 0x55)));
        const __m512d z54 = _mm512_fmadd_pd(_ZW2_c, z44, _mm512_mul_pd(_ZW2_s, _mm512_permute_pd(z44, 0x55)));
        const __m512d z46 = _mm512_sub_pd(z17, z35);
        const __m512d z57 = _mm512_fmadd_pd(_ZW3_c, z39, _mm512_mul_pd(_ZW3_s, _mm512_permute_pd(z39, 0x55)));
        const __m512d z50 = _mm512_add_pd(z22, z48);
        const __m512d z52 = _mm512_sub_pd(z27, z51);
        const __m512d z56 = _mm512_add_pd(z26, z54);
        const __m512d z64 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[64]), z46, _mm512_mul_pd(_mm512_loadu_pd(&twp[72]), _mm512_permute_pd(z46, 0x55)));
        const __m512d z49 = _mm512_sub_pd(z22, z48);
        const __m512d z53 = _mm512_add_pd(z27, z51);
        const __m512d z59 = _mm512_add_pd(z21, z57);
        const __m512d z60 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[0]), z50, _mm512_mul_pd(_mm512_loadu_pd(&twp[8]), _mm512_permute_pd(z50, 0x55)));
        const __m512d z62 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[32]), z56, _mm512_mul_pd(_mm512_loadu_pd(&twp[40]), _mm512_permute_pd(z56, 0x55)));
        const __m512d z66 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[96]), z52, _mm512_mul_pd(_mm512_loadu_pd(&twp[104]), _mm512_permute_pd(z52, 0x55)));
        const __m512d z47 = _mm512_add_pd(z17, z35);
        const __m512d z73 = _mm512_xor_pd(_mm512_permute_pd(z64, 0x55), _M_IM);
        const __m512d z58 = _mm512_sub_pd(z21, z57);
        const __m512d z61 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[16]), z53, _mm512_mul_pd(_mm512_loadu_pd(&twp[24]), _mm512_permute_pd(z53, 0x55)));
        const __m512d z63 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[48]), z59, _mm512_mul_pd(_mm512_loadu_pd(&twp[56]), _mm512_permute_pd(z59, 0x55)));
        const __m512d z65 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[80]), z49, _mm512_mul_pd(_mm512_loadu_pd(&twp[88]), _mm512_permute_pd(z49, 0x55)));
        const __m512d z69 = _mm512_xor_pd(_mm512_permute_pd(z60, 0x55), _M_IM);
        const __m512d z71 = _mm512_xor_pd(_mm512_permute_pd(z62, 0x55), _M_IM);
        const __m512d z75 = _mm512_xor_pd(_mm512_permute_pd(z66, 0x55), _M_IM);
        const __m512d z55 = _mm512_sub_pd(z26, z54);
        const __m512d z68 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[128]), z58, _mm512_mul_pd(_mm512_loadu_pd(&twp[136]), _mm512_permute_pd(z58, 0x55)));
        const __m512d z70 = _mm512_add_pd(z47, z69);
        const __m512d z74 = _mm512_add_pd(z63, z73);
        const __m512d z79 = _mm512_sub_pd(z47, _mm512_xor_pd(_mm512_permute_pd(z60, 0x55), _M_IM));
        const __m512d z81 = _mm512_sub_pd(z63, _mm512_xor_pd(_mm512_permute_pd(z64, 0x55), _M_IM));
        const __m512d z72 = _mm512_add_pd(z61, z71);
        const __m512d z76 = _mm512_add_pd(z65, z75);
        const __m512d z80 = _mm512_sub_pd(z61, _mm512_xor_pd(_mm512_permute_pd(z62, 0x55), _M_IM));
        const __m512d z82 = _mm512_sub_pd(z65, _mm512_xor_pd(_mm512_permute_pd(z66, 0x55), _M_IM));
        const __m512d z67 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[112]), z55, _mm512_mul_pd(_mm512_loadu_pd(&twp[120]), _mm512_permute_pd(z55, 0x55)));
        const __m512d z83 = _mm512_sub_pd(z67, _mm512_xor_pd(_mm512_permute_pd(z68, 0x55), _M_IM));
        const __m512d z77 = _mm512_xor_pd(_mm512_permute_pd(z68, 0x55), _M_IM);
        const __m512d z78 = _mm512_add_pd(z67, z77);
        const __m512d z84 = _mm512_shuffle_f64x2(z79, z80, 0x88);
        const __m512d z85 = _mm512_shuffle_f64x2(z79, z80, 0xDD);
        const __m512d z86 = _mm512_shuffle_f64x2(z81, z82, 0x88);
        const __m512d z88 = _mm512_shuffle_f64x2(z84, z86, 0x88);
        const __m512d z89 = _mm512_shuffle_f64x2(z84, z86, 0xDD);
        const __m512d z87 = _mm512_shuffle_f64x2(z81, z82, 0xDD);
        const __m512d z90 = _mm512_shuffle_f64x2(z85, z87, 0x88);
        const __m512d z91 = _mm512_shuffle_f64x2(z85, z87, 0xDD);
        const __m512d z92 = _mm512_shuffle_f64x2(z70, z72, 0x88);
        const __m512d z93 = _mm512_shuffle_f64x2(z70, z72, 0xDD);
        const __m512d z94 = _mm512_shuffle_f64x2(z74, z76, 0x88);
        const __m512d z96 = _mm512_shuffle_f64x2(z92, z94, 0x88);
        const __m512d z97 = _mm512_shuffle_f64x2(z92, z94, 0xDD);
        const __m512d z95 = _mm512_shuffle_f64x2(z74, z76, 0xDD);
        const __m512d z98 = _mm512_shuffle_f64x2(z93, z95, 0x88);
        const __m512d z99 = _mm512_shuffle_f64x2(z93, z95, 0xDD);
        _mm512_storeu_pd(&zout[2*((size_t)k*OLs + 0)], z88);
        _mm512_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 0)], z90);
        _mm512_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 0)], z89);
        _mm512_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 0)], z91);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 4)], _mm512_castpd512_pd128(z83));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 4)], _mm512_extractf64x2_pd(z83, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 4)], _mm512_extractf64x2_pd(z83, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 4)], _mm512_extractf64x2_pd(z83, 3));
        _mm512_storeu_pd(&zout[2*(((size_t)Ls - k - 0)*OLs + 0)], _mm512_xor_pd(z96, _M_IM));
        _mm512_storeu_pd(&zout[2*(((size_t)Ls - k - 1)*OLs + 0)], _mm512_xor_pd(z98, _M_IM));
        _mm512_storeu_pd(&zout[2*(((size_t)Ls - k - 2)*OLs + 0)], _mm512_xor_pd(z97, _M_IM));
        _mm512_storeu_pd(&zout[2*(((size_t)Ls - k - 3)*OLs + 0)], _mm512_xor_pd(z99, _M_IM));
        _mm_storeu_pd(&zout[2*(((size_t)Ls - k - 0)*OLs + 4)], _mm_xor_pd(_mm512_castpd512_pd128(z78), _M_IM_n));
        _mm_storeu_pd(&zout[2*(((size_t)Ls - k - 1)*OLs + 4)], _mm_xor_pd(_mm512_extractf64x2_pd(z78, 1), _M_IM_n));
        _mm_storeu_pd(&zout[2*(((size_t)Ls - k - 2)*OLs + 4)], _mm_xor_pd(_mm512_extractf64x2_pd(z78, 2), _M_IM_n));
        _mm_storeu_pd(&zout[2*(((size_t)Ls - k - 3)*OLs + 4)], _mm_xor_pd(_mm512_extractf64x2_pd(z78, 3), _M_IM_n));
        }
    }
    if (k + 2 <= count) {  /* two regular columns: the same DAG at 256 bits, the record's lanes 0 and 1 */
        const double *twp = tw_re + ((k - 1) / 4) * (size_t)144;
        { /* a regular column pair at 256 bits */
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m256d z2 = _mm256_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m256d z3 = _mm256_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m256d z4 = _mm256_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m256d z5 = _mm256_xor_pd(_mm256_permute4x64_pd(_mm256_loadu_pd(&zin[2*((size_t)5*Ls - k - 1)]), 0x4E), _M_IM_y);
        const __m256d z6 = _mm256_xor_pd(_mm256_permute4x64_pd(_mm256_loadu_pd(&zin[2*((size_t)4*Ls - k - 1)]), 0x4E), _M_IM_y);
        const __m256d z7 = _mm256_xor_pd(_mm256_permute4x64_pd(_mm256_loadu_pd(&zin[2*((size_t)3*Ls - k - 1)]), 0x4E), _M_IM_y);
        const __m256d z8 = _mm256_xor_pd(_mm256_permute4x64_pd(_mm256_loadu_pd(&zin[2*((size_t)2*Ls - k - 1)]), 0x4E), _M_IM_y);
        const __m256d z9 = _mm256_xor_pd(_mm256_permute4x64_pd(_mm256_loadu_pd(&zin[2*((size_t)1*Ls - k - 1)]), 0x4E), _M_IM_y);
        const __m256d z14 = _mm256_sub_pd(z4, z6);
        const __m256d z11 = _mm256_add_pd(z4, z6);
        const __m256d z15 = _mm256_xor_pd(_mm256_permute_pd(z14, 0x5), _M_RE_y);
        const __m256d z32 = _mm256_sub_pd(z5, z7);
        const __m256d z29 = _mm256_add_pd(z5, z7);
        const __m256d z33 = _mm256_xor_pd(_mm256_permute_pd(z32, 0x5), _M_RE_y);
        const __m256d z10 = _mm256_add_pd(z2, z8);
        const __m256d z12 = _mm256_sub_pd(z2, z8);
        const __m256d z13 = _mm256_xor_pd(_mm256_permute_pd(z12, 0x5), _M_RE_y);
        const __m256d z18 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494745), z10, z0);
        const __m256d z23 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494734), z10, z0);
        const __m256d z16 = _mm256_add_pd(z0, z10);
        const __m256d z19 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494734), z11, z18);
        const __m256d z20 = _mm256_fmadd_pd(_mm256_set1_pd(0.61803398874989501), z15, z13);
        const __m256d z24 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494723), z11, z23);
        const __m256d z25 = _mm256_fnmadd_pd(_mm256_set1_pd(0.6180339887498949), z13, z15);
        const __m256d z17 = _mm256_add_pd(z16, z11);
        const __m256d z22 = _mm256_fmadd_pd(_mm256_set1_pd(0.95105651629515353), z20, z19);
        const __m256d z26 = _mm256_fmadd_pd(_mm256_set1_pd(0.95105651629515364), z25, z24);
        const __m256d z27 = _mm256_fnmadd_pd(_mm256_set1_pd(0.95105651629515364), z25, z24);
        const __m256d z21 = _mm256_fnmadd_pd(_mm256_set1_pd(0.95105651629515353), z20, z19);
        const __m256d z28 = _mm256_add_pd(z3, z9);
        const __m256d z30 = _mm256_sub_pd(z3, z9);
        const __m256d z31 = _mm256_xor_pd(_mm256_permute_pd(z30, 0x5), _M_RE_y);
        const __m256d z36 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494745), z28, z1);
        const __m256d z41 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494734), z28, z1);
        const __m256d z37 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494734), z29, z36);
        const __m256d z38 = _mm256_fmadd_pd(_mm256_set1_pd(0.61803398874989501), z33, z31);
        const __m256d z42 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494723), z29, z41);
        const __m256d z43 = _mm256_fnmadd_pd(_mm256_set1_pd(0.6180339887498949), z31, z33);
        const __m256d z34 = _mm256_add_pd(z1, z28);
        const __m256d z40 = _mm256_fmadd_pd(_mm256_set1_pd(0.95105651629515353), z38, z37);
        const __m256d z44 = _mm256_fmadd_pd(_mm256_set1_pd(0.95105651629515364), z43, z42);
        const __m256d z45 = _mm256_fnmadd_pd(_mm256_set1_pd(0.95105651629515364), z43, z42);
        const __m256d z35 = _mm256_add_pd(z34, z29);
        const __m256d z39 = _mm256_fnmadd_pd(_mm256_set1_pd(0.95105651629515353), z38, z37);
        const __m256d z48 = _mm256_fmadd_pd(_ZW4_c, z40, _mm256_mul_pd(_ZW4_s, _mm256_permute_pd(z40, 0x5)));
        const __m256d z51 = _mm256_fmadd_pd(_ZW5_c, z45, _mm256_mul_pd(_ZW5_s, _mm256_permute_pd(z45, 0x5)));
        const __m256d z54 = _mm256_fmadd_pd(_ZW6_c, z44, _mm256_mul_pd(_ZW6_s, _mm256_permute_pd(z44, 0x5)));
        const __m256d z46 = _mm256_sub_pd(z17, z35);
        const __m256d z57 = _mm256_fmadd_pd(_ZW7_c, z39, _mm256_mul_pd(_ZW7_s, _mm256_permute_pd(z39, 0x5)));
        const __m256d z50 = _mm256_add_pd(z22, z48);
        const __m256d z52 = _mm256_sub_pd(z27, z51);
        const __m256d z56 = _mm256_add_pd(z26, z54);
        const __m256d z64 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[64]), z46, _mm256_mul_pd(_mm256_loadu_pd(&twp[72]), _mm256_permute_pd(z46, 0x5)));
        const __m256d z49 = _mm256_sub_pd(z22, z48);
        const __m256d z53 = _mm256_add_pd(z27, z51);
        const __m256d z58 = _mm256_sub_pd(z21, z57);
        const __m256d z59 = _mm256_add_pd(z21, z57);
        const __m256d z60 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[0]), z50, _mm256_mul_pd(_mm256_loadu_pd(&twp[8]), _mm256_permute_pd(z50, 0x5)));
        const __m256d z62 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[32]), z56, _mm256_mul_pd(_mm256_loadu_pd(&twp[40]), _mm256_permute_pd(z56, 0x5)));
        const __m256d z66 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[96]), z52, _mm256_mul_pd(_mm256_loadu_pd(&twp[104]), _mm256_permute_pd(z52, 0x5)));
        const __m256d z47 = _mm256_add_pd(z17, z35);
        const __m256d z73 = _mm256_xor_pd(_mm256_permute_pd(z64, 0x5), _M_IM_y);
        const __m256d z55 = _mm256_sub_pd(z26, z54);
        const __m256d z61 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[16]), z53, _mm256_mul_pd(_mm256_loadu_pd(&twp[24]), _mm256_permute_pd(z53, 0x5)));
        const __m256d z63 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[48]), z59, _mm256_mul_pd(_mm256_loadu_pd(&twp[56]), _mm256_permute_pd(z59, 0x5)));
        const __m256d z65 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[80]), z49, _mm256_mul_pd(_mm256_loadu_pd(&twp[88]), _mm256_permute_pd(z49, 0x5)));
        const __m256d z68 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[128]), z58, _mm256_mul_pd(_mm256_loadu_pd(&twp[136]), _mm256_permute_pd(z58, 0x5)));
        const __m256d z69 = _mm256_xor_pd(_mm256_permute_pd(z60, 0x5), _M_IM_y);
        const __m256d z71 = _mm256_xor_pd(_mm256_permute_pd(z62, 0x5), _M_IM_y);
        const __m256d z75 = _mm256_xor_pd(_mm256_permute_pd(z66, 0x5), _M_IM_y);
        const __m256d z67 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[112]), z55, _mm256_mul_pd(_mm256_loadu_pd(&twp[120]), _mm256_permute_pd(z55, 0x5)));
        const __m256d z83 = _mm256_addsub_pd(z67, _mm256_permute_pd(z68, 0x5));
        const __m256d z70 = _mm256_add_pd(z47, z69);
        const __m256d z74 = _mm256_add_pd(z63, z73);
        const __m256d z77 = _mm256_xor_pd(_mm256_permute_pd(z68, 0x5), _M_IM_y);
        const __m256d z78 = _mm256_add_pd(z67, z77);
        const __m256d z79 = _mm256_addsub_pd(z47, _mm256_permute_pd(z60, 0x5));
        const __m256d z81 = _mm256_addsub_pd(z63, _mm256_permute_pd(z64, 0x5));
        const __m256d z72 = _mm256_add_pd(z61, z71);
        const __m256d z88 = _mm256_permute2f128_pd(z70, z72, 0x20);
        const __m256d z89 = _mm256_permute2f128_pd(z70, z72, 0x31);
        const __m256d z76 = _mm256_add_pd(z65, z75);
        const __m256d z90 = _mm256_permute2f128_pd(z74, z76, 0x20);
        const __m256d z91 = _mm256_permute2f128_pd(z74, z76, 0x31);
        const __m256d z80 = _mm256_addsub_pd(z61, _mm256_permute_pd(z62, 0x5));
        const __m256d z84 = _mm256_permute2f128_pd(z79, z80, 0x20);
        const __m256d z85 = _mm256_permute2f128_pd(z79, z80, 0x31);
        const __m256d z82 = _mm256_addsub_pd(z65, _mm256_permute_pd(z66, 0x5));
        const __m256d z86 = _mm256_permute2f128_pd(z81, z82, 0x20);
        const __m256d z87 = _mm256_permute2f128_pd(z81, z82, 0x31);
        _mm256_storeu_pd(&zout[2*((size_t)k*OLs + 0)], z84);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 0)], z85);
        _mm256_storeu_pd(&zout[2*((size_t)k*OLs + 2)], z86);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 2)], z87);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 4)], _mm256_castpd256_pd128(z83));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 4)], _mm256_extractf128_pd(z83, 1));
        _mm256_storeu_pd(&zout[2*(((size_t)Ls - k - 0)*OLs + 0)], _mm256_xor_pd(z88, _M_IM_y));
        _mm256_storeu_pd(&zout[2*(((size_t)Ls - k - 1)*OLs + 0)], _mm256_xor_pd(z89, _M_IM_y));
        _mm256_storeu_pd(&zout[2*(((size_t)Ls - k - 0)*OLs + 2)], _mm256_xor_pd(z90, _M_IM_y));
        _mm256_storeu_pd(&zout[2*(((size_t)Ls - k - 1)*OLs + 2)], _mm256_xor_pd(z91, _M_IM_y));
        _mm_storeu_pd(&zout[2*(((size_t)Ls - k - 0)*OLs + 4)], _mm_xor_pd(_mm256_castpd256_pd128(z78), _M_IM_n));
        _mm_storeu_pd(&zout[2*(((size_t)Ls - k - 1)*OLs + 4)], _mm_xor_pd(_mm256_extractf128_pd(z78, 1), _M_IM_n));
        }
        k += 2;
    }
    if (k < count) {  /* the last regular column: the same DAG at VEX-128, at its lane of the record */
        const double *twp = tw_re + ((k - 1) / 4) * (size_t)144 + 2 * ((k - 1) % 4);
        { /* the last regular column at VEX-128 */
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m128d z1 = _mm_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m128d z2 = _mm_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m128d z3 = _mm_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m128d z4 = _mm_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m128d z5 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)5*Ls - k - 0)]), _M_IM_n);
        const __m128d z6 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)4*Ls - k - 0)]), _M_IM_n);
        const __m128d z7 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)3*Ls - k - 0)]), _M_IM_n);
        const __m128d z8 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)2*Ls - k - 0)]), _M_IM_n);
        const __m128d z9 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)1*Ls - k - 0)]), _M_IM_n);
        const __m128d z14 = _mm_sub_pd(z4, z6);
        const __m128d z11 = _mm_add_pd(z4, z6);
        const __m128d z15 = _mm_xor_pd(_mm_permute_pd(z14, 0x1), _M_RE_n);
        const __m128d z32 = _mm_sub_pd(z5, z7);
        const __m128d z29 = _mm_add_pd(z5, z7);
        const __m128d z33 = _mm_xor_pd(_mm_permute_pd(z32, 0x1), _M_RE_n);
        const __m128d z10 = _mm_add_pd(z2, z8);
        const __m128d z12 = _mm_sub_pd(z2, z8);
        const __m128d z13 = _mm_xor_pd(_mm_permute_pd(z12, 0x1), _M_RE_n);
        const __m128d z18 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494745), z10, z0);
        const __m128d z23 = _mm_fnmadd_pd(_mm_set1_pd(0.80901699437494734), z10, z0);
        const __m128d z16 = _mm_add_pd(z0, z10);
        const __m128d z19 = _mm_fnmadd_pd(_mm_set1_pd(0.80901699437494734), z11, z18);
        const __m128d z20 = _mm_fmadd_pd(_mm_set1_pd(0.61803398874989501), z15, z13);
        const __m128d z24 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494723), z11, z23);
        const __m128d z25 = _mm_fnmadd_pd(_mm_set1_pd(0.6180339887498949), z13, z15);
        const __m128d z17 = _mm_add_pd(z16, z11);
        const __m128d z21 = _mm_fnmadd_pd(_mm_set1_pd(0.95105651629515353), z20, z19);
        const __m128d z22 = _mm_fmadd_pd(_mm_set1_pd(0.95105651629515353), z20, z19);
        const __m128d z26 = _mm_fmadd_pd(_mm_set1_pd(0.95105651629515364), z25, z24);
        const __m128d z27 = _mm_fnmadd_pd(_mm_set1_pd(0.95105651629515364), z25, z24);
        const __m128d z28 = _mm_add_pd(z3, z9);
        const __m128d z30 = _mm_sub_pd(z3, z9);
        const __m128d z31 = _mm_xor_pd(_mm_permute_pd(z30, 0x1), _M_RE_n);
        const __m128d z36 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494745), z28, z1);
        const __m128d z41 = _mm_fnmadd_pd(_mm_set1_pd(0.80901699437494734), z28, z1);
        const __m128d z37 = _mm_fnmadd_pd(_mm_set1_pd(0.80901699437494734), z29, z36);
        const __m128d z38 = _mm_fmadd_pd(_mm_set1_pd(0.61803398874989501), z33, z31);
        const __m128d z42 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494723), z29, z41);
        const __m128d z43 = _mm_fnmadd_pd(_mm_set1_pd(0.6180339887498949), z31, z33);
        const __m128d z34 = _mm_add_pd(z1, z28);
        const __m128d z39 = _mm_fnmadd_pd(_mm_set1_pd(0.95105651629515353), z38, z37);
        const __m128d z40 = _mm_fmadd_pd(_mm_set1_pd(0.95105651629515353), z38, z37);
        const __m128d z44 = _mm_fmadd_pd(_mm_set1_pd(0.95105651629515364), z43, z42);
        const __m128d z45 = _mm_fnmadd_pd(_mm_set1_pd(0.95105651629515364), z43, z42);
        const __m128d z35 = _mm_add_pd(z34, z29);
        const __m128d z48 = _mm_fmadd_pd(_ZW8_c, z40, _mm_mul_pd(_ZW8_s, _mm_permute_pd(z40, 0x1)));
        const __m128d z51 = _mm_fmadd_pd(_ZW9_c, z45, _mm_mul_pd(_ZW9_s, _mm_permute_pd(z45, 0x1)));
        const __m128d z54 = _mm_fmadd_pd(_ZW10_c, z44, _mm_mul_pd(_ZW10_s, _mm_permute_pd(z44, 0x1)));
        const __m128d z57 = _mm_fmadd_pd(_ZW11_c, z39, _mm_mul_pd(_ZW11_s, _mm_permute_pd(z39, 0x1)));
        const __m128d z46 = _mm_sub_pd(z17, z35);
        const __m128d z50 = _mm_add_pd(z22, z48);
        const __m128d z52 = _mm_sub_pd(z27, z51);
        const __m128d z56 = _mm_add_pd(z26, z54);
        const __m128d z58 = _mm_sub_pd(z21, z57);
        const __m128d z64 = _mm_fmadd_pd(_mm_loadu_pd(&twp[64]), z46, _mm_mul_pd(_mm_loadu_pd(&twp[72]), _mm_permute_pd(z46, 0x1)));
        const __m128d z49 = _mm_sub_pd(z22, z48);
        const __m128d z53 = _mm_add_pd(z27, z51);
        const __m128d z55 = _mm_sub_pd(z26, z54);
        const __m128d z59 = _mm_add_pd(z21, z57);
        const __m128d z60 = _mm_fmadd_pd(_mm_loadu_pd(&twp[0]), z50, _mm_mul_pd(_mm_loadu_pd(&twp[8]), _mm_permute_pd(z50, 0x1)));
        const __m128d z62 = _mm_fmadd_pd(_mm_loadu_pd(&twp[32]), z56, _mm_mul_pd(_mm_loadu_pd(&twp[40]), _mm_permute_pd(z56, 0x1)));
        const __m128d z66 = _mm_fmadd_pd(_mm_loadu_pd(&twp[96]), z52, _mm_mul_pd(_mm_loadu_pd(&twp[104]), _mm_permute_pd(z52, 0x1)));
        const __m128d z68 = _mm_fmadd_pd(_mm_loadu_pd(&twp[128]), z58, _mm_mul_pd(_mm_loadu_pd(&twp[136]), _mm_permute_pd(z58, 0x1)));
        const __m128d z47 = _mm_add_pd(z17, z35);
        const __m128d z79 = _mm_addsub_pd(z47, _mm_permute_pd(z60, 0x1));
        const __m128d z73 = _mm_xor_pd(_mm_permute_pd(z64, 0x1), _M_IM_n);
        const __m128d z61 = _mm_fmadd_pd(_mm_loadu_pd(&twp[16]), z53, _mm_mul_pd(_mm_loadu_pd(&twp[24]), _mm_permute_pd(z53, 0x1)));
        const __m128d z80 = _mm_addsub_pd(z61, _mm_permute_pd(z62, 0x1));
        const __m128d z63 = _mm_fmadd_pd(_mm_loadu_pd(&twp[48]), z59, _mm_mul_pd(_mm_loadu_pd(&twp[56]), _mm_permute_pd(z59, 0x1)));
        const __m128d z74 = _mm_add_pd(z63, z73);
        const __m128d z81 = _mm_addsub_pd(z63, _mm_permute_pd(z64, 0x1));
        const __m128d z65 = _mm_fmadd_pd(_mm_loadu_pd(&twp[80]), z49, _mm_mul_pd(_mm_loadu_pd(&twp[88]), _mm_permute_pd(z49, 0x1)));
        const __m128d z82 = _mm_addsub_pd(z65, _mm_permute_pd(z66, 0x1));
        const __m128d z67 = _mm_fmadd_pd(_mm_loadu_pd(&twp[112]), z55, _mm_mul_pd(_mm_loadu_pd(&twp[120]), _mm_permute_pd(z55, 0x1)));
        const __m128d z83 = _mm_addsub_pd(z67, _mm_permute_pd(z68, 0x1));
        const __m128d z69 = _mm_xor_pd(_mm_permute_pd(z60, 0x1), _M_IM_n);
        const __m128d z70 = _mm_add_pd(z47, z69);
        const __m128d z71 = _mm_xor_pd(_mm_permute_pd(z62, 0x1), _M_IM_n);
        const __m128d z72 = _mm_add_pd(z61, z71);
        const __m128d z75 = _mm_xor_pd(_mm_permute_pd(z66, 0x1), _M_IM_n);
        const __m128d z76 = _mm_add_pd(z65, z75);
        const __m128d z77 = _mm_xor_pd(_mm_permute_pd(z68, 0x1), _M_IM_n);
        const __m128d z78 = _mm_add_pd(z67, z77);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 0)], z79);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 1)], z80);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 2)], z81);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 3)], z82);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 4)], z83);
        _mm_storeu_pd(&zout[2*(((size_t)Ls - k - 0)*OLs + 0)], _mm_xor_pd(z70, _M_IM_n));
        _mm_storeu_pd(&zout[2*(((size_t)Ls - k - 0)*OLs + 1)], _mm_xor_pd(z72, _M_IM_n));
        _mm_storeu_pd(&zout[2*(((size_t)Ls - k - 0)*OLs + 2)], _mm_xor_pd(z74, _M_IM_n));
        _mm_storeu_pd(&zout[2*(((size_t)Ls - k - 0)*OLs + 3)], _mm_xor_pd(z76, _M_IM_n));
        _mm_storeu_pd(&zout[2*(((size_t)Ls - k - 0)*OLs + 4)], _mm_xor_pd(z78, _M_IM_n));
        }
    }
    {  /* the self-mirrored columns 0 and count: one 2-lane pass at 256 bits */
        const double *twp = tw_re + ((count + 2) / 4) * (size_t)144;
        { /* the self-mirrored columns 0 and count */
        const __m256d z0 = _mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)0*Ls)])), _mm_loadu_pd(&zin[2*((size_t)0*Ls + count)]), 1);
        const __m256d z1 = _mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)1*Ls)])), _mm_loadu_pd(&zin[2*((size_t)1*Ls + count)]), 1);
        const __m256d z2 = _mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)2*Ls)])), _mm_loadu_pd(&zin[2*((size_t)2*Ls + count)]), 1);
        const __m256d z3 = _mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)3*Ls)])), _mm_loadu_pd(&zin[2*((size_t)3*Ls + count)]), 1);
        const __m256d z4 = _mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)4*Ls)])), _mm_loadu_pd(&zin[2*((size_t)4*Ls + count)]), 1);
        const __m256d z5 = _mm256_xor_pd(_mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)5*Ls)])), _mm_loadu_pd(&zin[2*((size_t)4*Ls + count)]), 1), _M_IMHI);
        const __m256d z6 = _mm256_xor_pd(_mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)4*Ls)])), _mm_loadu_pd(&zin[2*((size_t)3*Ls + count)]), 1), _M_IM_y);
        const __m256d z7 = _mm256_xor_pd(_mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)3*Ls)])), _mm_loadu_pd(&zin[2*((size_t)2*Ls + count)]), 1), _M_IM_y);
        const __m256d z8 = _mm256_xor_pd(_mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)2*Ls)])), _mm_loadu_pd(&zin[2*((size_t)1*Ls + count)]), 1), _M_IM_y);
        const __m256d z9 = _mm256_xor_pd(_mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)1*Ls)])), _mm_loadu_pd(&zin[2*((size_t)0*Ls + count)]), 1), _M_IM_y);
        const __m256d z14 = _mm256_sub_pd(z4, z6);
        const __m256d z11 = _mm256_add_pd(z4, z6);
        const __m256d z15 = _mm256_xor_pd(_mm256_permute_pd(z14, 0x5), _M_RE_y);
        const __m256d z32 = _mm256_sub_pd(z5, z7);
        const __m256d z29 = _mm256_add_pd(z5, z7);
        const __m256d z33 = _mm256_xor_pd(_mm256_permute_pd(z32, 0x5), _M_RE_y);
        const __m256d z10 = _mm256_add_pd(z2, z8);
        const __m256d z12 = _mm256_sub_pd(z2, z8);
        const __m256d z13 = _mm256_xor_pd(_mm256_permute_pd(z12, 0x5), _M_RE_y);
        const __m256d z18 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494745), z10, z0);
        const __m256d z23 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494734), z10, z0);
        const __m256d z16 = _mm256_add_pd(z0, z10);
        const __m256d z19 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494734), z11, z18);
        const __m256d z20 = _mm256_fmadd_pd(_mm256_set1_pd(0.61803398874989501), z15, z13);
        const __m256d z24 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494723), z11, z23);
        const __m256d z25 = _mm256_fnmadd_pd(_mm256_set1_pd(0.6180339887498949), z13, z15);
        const __m256d z17 = _mm256_add_pd(z16, z11);
        const __m256d z21 = _mm256_fnmadd_pd(_mm256_set1_pd(0.95105651629515353), z20, z19);
        const __m256d z22 = _mm256_fmadd_pd(_mm256_set1_pd(0.95105651629515353), z20, z19);
        const __m256d z26 = _mm256_fmadd_pd(_mm256_set1_pd(0.95105651629515364), z25, z24);
        const __m256d z27 = _mm256_fnmadd_pd(_mm256_set1_pd(0.95105651629515364), z25, z24);
        const __m256d z28 = _mm256_add_pd(z3, z9);
        const __m256d z30 = _mm256_sub_pd(z3, z9);
        const __m256d z31 = _mm256_xor_pd(_mm256_permute_pd(z30, 0x5), _M_RE_y);
        const __m256d z36 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494745), z28, z1);
        const __m256d z41 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494734), z28, z1);
        const __m256d z37 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494734), z29, z36);
        const __m256d z38 = _mm256_fmadd_pd(_mm256_set1_pd(0.61803398874989501), z33, z31);
        const __m256d z42 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494723), z29, z41);
        const __m256d z43 = _mm256_fnmadd_pd(_mm256_set1_pd(0.6180339887498949), z31, z33);
        const __m256d z34 = _mm256_add_pd(z1, z28);
        const __m256d z39 = _mm256_fnmadd_pd(_mm256_set1_pd(0.95105651629515353), z38, z37);
        const __m256d z40 = _mm256_fmadd_pd(_mm256_set1_pd(0.95105651629515353), z38, z37);
        const __m256d z44 = _mm256_fmadd_pd(_mm256_set1_pd(0.95105651629515364), z43, z42);
        const __m256d z45 = _mm256_fnmadd_pd(_mm256_set1_pd(0.95105651629515364), z43, z42);
        const __m256d z35 = _mm256_add_pd(z34, z29);
        const __m256d z47 = _mm256_add_pd(z17, z35);
        const __m256d z48 = _mm256_fmadd_pd(_ZW4_c, z40, _mm256_mul_pd(_ZW4_s, _mm256_permute_pd(z40, 0x5)));
        const __m256d z51 = _mm256_fmadd_pd(_ZW5_c, z45, _mm256_mul_pd(_ZW5_s, _mm256_permute_pd(z45, 0x5)));
        const __m256d z54 = _mm256_fmadd_pd(_ZW6_c, z44, _mm256_mul_pd(_ZW6_s, _mm256_permute_pd(z44, 0x5)));
        const __m256d z57 = _mm256_fmadd_pd(_ZW7_c, z39, _mm256_mul_pd(_ZW7_s, _mm256_permute_pd(z39, 0x5)));
        const __m256d z46 = _mm256_sub_pd(z17, z35);
        const __m256d z64 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[64]), z46, _mm256_mul_pd(_mm256_loadu_pd(&twp[72]), _mm256_permute_pd(z46, 0x5)));
        const __m256d z49 = _mm256_sub_pd(z22, z48);
        const __m256d z65 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[80]), z49, _mm256_mul_pd(_mm256_loadu_pd(&twp[88]), _mm256_permute_pd(z49, 0x5)));
        const __m256d z50 = _mm256_add_pd(z22, z48);
        const __m256d z60 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[0]), z50, _mm256_mul_pd(_mm256_loadu_pd(&twp[8]), _mm256_permute_pd(z50, 0x5)));
        const __m256d z52 = _mm256_sub_pd(z27, z51);
        const __m256d z66 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[96]), z52, _mm256_mul_pd(_mm256_loadu_pd(&twp[104]), _mm256_permute_pd(z52, 0x5)));
        const __m256d z53 = _mm256_add_pd(z27, z51);
        const __m256d z61 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[16]), z53, _mm256_mul_pd(_mm256_loadu_pd(&twp[24]), _mm256_permute_pd(z53, 0x5)));
        const __m256d z55 = _mm256_sub_pd(z26, z54);
        const __m256d z67 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[112]), z55, _mm256_mul_pd(_mm256_loadu_pd(&twp[120]), _mm256_permute_pd(z55, 0x5)));
        const __m256d z56 = _mm256_add_pd(z26, z54);
        const __m256d z62 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[32]), z56, _mm256_mul_pd(_mm256_loadu_pd(&twp[40]), _mm256_permute_pd(z56, 0x5)));
        const __m256d z58 = _mm256_sub_pd(z21, z57);
        const __m256d z68 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[128]), z58, _mm256_mul_pd(_mm256_loadu_pd(&twp[136]), _mm256_permute_pd(z58, 0x5)));
        const __m256d z59 = _mm256_add_pd(z21, z57);
        const __m256d z63 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[48]), z59, _mm256_mul_pd(_mm256_loadu_pd(&twp[56]), _mm256_permute_pd(z59, 0x5)));
        { const __m256d _u = _mm256_unpacklo_pd(z47, z60);
          _mm_storeu_pd(&zout[2*((size_t)0)], _mm256_castpd256_pd128(_u));
          _mm_storeu_pd(&zout[2*((size_t)count*OLs + 0)], _mm256_extractf128_pd(_u, 1)); }
        { const __m256d _u = _mm256_unpacklo_pd(z61, z62);
          _mm_storeu_pd(&zout[2*((size_t)1)], _mm256_castpd256_pd128(_u));
          _mm_storeu_pd(&zout[2*((size_t)count*OLs + 1)], _mm256_extractf128_pd(_u, 1)); }
        { const __m256d _u = _mm256_unpacklo_pd(z63, z64);
          _mm_storeu_pd(&zout[2*((size_t)2)], _mm256_castpd256_pd128(_u));
          _mm_storeu_pd(&zout[2*((size_t)count*OLs + 2)], _mm256_extractf128_pd(_u, 1)); }
        { const __m256d _u = _mm256_unpacklo_pd(z65, z66);
          _mm_storeu_pd(&zout[2*((size_t)3)], _mm256_castpd256_pd128(_u));
          _mm_storeu_pd(&zout[2*((size_t)count*OLs + 3)], _mm256_extractf128_pd(_u, 1)); }
        { const __m256d _u = _mm256_unpacklo_pd(z67, z68);
          _mm_storeu_pd(&zout[2*((size_t)4)], _mm256_castpd256_pd128(_u));
          _mm_storeu_pd(&zout[2*((size_t)count*OLs + 4)], _mm256_extractf128_pd(_u, 1)); }
        }
    }
}
