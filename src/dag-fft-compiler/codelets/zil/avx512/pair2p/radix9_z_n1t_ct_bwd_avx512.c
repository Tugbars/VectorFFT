/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix9_z_n1t_ct_bwd_avx512 - a 9-point backward DFT on interleaved complex data, stored
 * transposed.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns k: the backward DFT of the 9 values zin[2*(l*Ls + k)], l = 0..8.
 *   Output p of column k goes to zout[2*(k*OLs + p)]. The outputs of one column are adjacent, so
 *   the next pass reads whole columns and no pass transposes. The backward DFT is not normalized.
 *   No twiddle table: tw_re and tw_im are not used.
 *   Any count of at least 1. The main loop takes 4 columns for each iteration; what it leaves:
 *   one column at a time in 128-bit vectors.
 *   The radix is taken as the product of its factors, 3 x 3, not as one direct transform of 9
 *   points.
 *
 * Figures, one iteration of the main loop: 4 columns
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             56: 30 add/sub, 10 mul, 10 fused multiply-add, 6 sign flips
 *   shuffles               29
 *   loads / stores         9 / 12
 *   values alive at once   12 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 9 --cil-n1t --cil-oddct --cil-bwd --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m512d _M_RE = { -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0 };  /* negate re lanes: x*(+i) */
static const __m128d _M_RE_n = { -0.0, 0.0 };  /* tail twin */
static const __m512d _ZW0_c = { 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871 };
static const __m512d _ZW0_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m512d _ZW1_c = { 0.76604444311897801, 0.76604444311897801, 0.76604444311897801, 0.76604444311897801, 0.76604444311897801, 0.76604444311897801, 0.76604444311897801, 0.76604444311897801 };
static const __m512d _ZW1_s = { -0.64278760968653925, 0.64278760968653925, -0.64278760968653925, 0.64278760968653925, -0.64278760968653925, 0.64278760968653925, -0.64278760968653925, 0.64278760968653925 };
static const __m512d _ZW2_c = { 0.17364817766693041, 0.17364817766693041, 0.17364817766693041, 0.17364817766693041, 0.17364817766693041, 0.17364817766693041, 0.17364817766693041, 0.17364817766693041 };
static const __m512d _ZW2_s = { -0.98480775301220802, 0.98480775301220802, -0.98480775301220802, 0.98480775301220802, -0.98480775301220802, 0.98480775301220802, -0.98480775301220802, 0.98480775301220802 };
static const __m512d _ZW3_c = { -0.93969262078590832, -0.93969262078590832, -0.93969262078590832, -0.93969262078590832, -0.93969262078590832, -0.93969262078590832, -0.93969262078590832, -0.93969262078590832 };
static const __m512d _ZW3_s = { -0.34202014332566888, 0.34202014332566888, -0.34202014332566888, 0.34202014332566888, -0.34202014332566888, 0.34202014332566888, -0.34202014332566888, 0.34202014332566888 };
static const __m128d _ZW4_c = { 0.86602540378443871, 0.86602540378443871 };
static const __m128d _ZW4_s = { -0, 0 };
static const __m128d _ZW5_c = { 0.76604444311897801, 0.76604444311897801 };
static const __m128d _ZW5_s = { -0.64278760968653925, 0.64278760968653925 };
static const __m128d _ZW6_c = { 0.17364817766693041, 0.17364817766693041 };
static const __m128d _ZW6_s = { -0.98480775301220802, 0.98480775301220802 };
static const __m128d _ZW7_c = { -0.93969262078590832, -0.93969262078590832 };
static const __m128d _ZW7_s = { -0.34202014332566888, 0.34202014332566888 };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix9_z_n1t_ct_bwd_avx512(
    const double * __restrict__ zin,
    const double * __restrict__ zin_unused,
    double       * __restrict__ zout,
    double       * __restrict__ zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im; (void)Gs; (void)OGs; (void)tw_re;
    size_t k = 0;
    for (; k + 4 <= count; k += 4) {
        const __m512d z0 = _mm512_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m512d z1 = _mm512_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m512d z2 = _mm512_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m512d z3 = _mm512_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m512d z4 = _mm512_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m512d z5 = _mm512_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m512d z6 = _mm512_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m512d z7 = _mm512_loadu_pd(&zin[2*((size_t)7*Ls + k)]);
        const __m512d z8 = _mm512_loadu_pd(&zin[2*((size_t)8*Ls + k)]);
        const __m512d z10 = _mm512_sub_pd(z3, z6);
        const __m512d z9 = _mm512_add_pd(z3, z6);
        const __m512d z11 = _mm512_xor_pd(_mm512_permute_pd(z10, 0x55), _M_RE);
        const __m512d z13 = _mm512_fnmadd_pd(_mm512_set1_pd(0.49999999999999978), z9, z0);
        const __m512d z14 = _mm512_mul_pd(_ZW0_c, z11);
        const __m512d z12 = _mm512_add_pd(z0, z9);
        const __m512d z15 = _mm512_sub_pd(z13, z14);
        const __m512d z16 = _mm512_add_pd(z13, z14);
        const __m512d z18 = _mm512_sub_pd(z4, z7);
        const __m512d z17 = _mm512_add_pd(z4, z7);
        const __m512d z19 = _mm512_xor_pd(_mm512_permute_pd(z18, 0x55), _M_RE);
        const __m512d z21 = _mm512_fnmadd_pd(_mm512_set1_pd(0.49999999999999978), z17, z1);
        const __m512d z22 = _mm512_mul_pd(_ZW0_c, z19);
        const __m512d z23 = _mm512_sub_pd(z21, z22);
        const __m512d z24 = _mm512_add_pd(z21, z22);
        const __m512d z20 = _mm512_add_pd(z1, z17);
        const __m512d z41 = _mm512_fmadd_pd(_ZW1_c, z24, _mm512_mul_pd(_ZW1_s, _mm512_permute_pd(z24, 0x55)));
        const __m512d z51 = _mm512_fmadd_pd(_ZW2_c, z23, _mm512_mul_pd(_ZW2_s, _mm512_permute_pd(z23, 0x55)));
        const __m512d z26 = _mm512_sub_pd(z5, z8);
        const __m512d z25 = _mm512_add_pd(z5, z8);
        const __m512d z27 = _mm512_xor_pd(_mm512_permute_pd(z26, 0x55), _M_RE);
        const __m512d z29 = _mm512_fnmadd_pd(_mm512_set1_pd(0.49999999999999978), z25, z2);
        const __m512d z30 = _mm512_mul_pd(_ZW0_c, z27);
        const __m512d z31 = _mm512_sub_pd(z29, z30);
        const __m512d z32 = _mm512_add_pd(z29, z30);
        const __m512d z28 = _mm512_add_pd(z2, z25);
        const __m512d z42 = _mm512_fmadd_pd(_ZW2_c, z32, _mm512_mul_pd(_ZW2_s, _mm512_permute_pd(z32, 0x55)));
        const __m512d z52 = _mm512_fmadd_pd(_ZW3_c, z31, _mm512_mul_pd(_ZW3_s, _mm512_permute_pd(z31, 0x55)));
        const __m512d z34 = _mm512_sub_pd(z20, z28);
        const __m512d z44 = _mm512_sub_pd(z41, z42);
        const __m512d z54 = _mm512_sub_pd(z51, z52);
        const __m512d z33 = _mm512_add_pd(z20, z28);
        const __m512d z36 = _mm512_add_pd(z12, z33);
        const __m512d z35 = _mm512_xor_pd(_mm512_permute_pd(z34, 0x55), _M_RE);
        const __m512d z43 = _mm512_add_pd(z41, z42);
        const __m512d z46 = _mm512_add_pd(z16, z43);
        const __m512d z45 = _mm512_xor_pd(_mm512_permute_pd(z44, 0x55), _M_RE);
        const __m512d z53 = _mm512_add_pd(z51, z52);
        const __m512d z56 = _mm512_add_pd(z15, z53);
        const __m512d z55 = _mm512_xor_pd(_mm512_permute_pd(z54, 0x55), _M_RE);
        const __m512d z37 = _mm512_fnmadd_pd(_mm512_set1_pd(0.49999999999999978), z33, z12);
        const __m512d z38 = _mm512_mul_pd(_ZW0_c, z35);
        const __m512d z39 = _mm512_sub_pd(z37, z38);
        const __m512d z40 = _mm512_add_pd(z37, z38);
        const __m512d z47 = _mm512_fnmadd_pd(_mm512_set1_pd(0.49999999999999978), z43, z16);
        const __m512d z48 = _mm512_mul_pd(_ZW0_c, z45);
        const __m512d z49 = _mm512_sub_pd(z47, z48);
        const __m512d z50 = _mm512_add_pd(z47, z48);
        const __m512d z57 = _mm512_fnmadd_pd(_mm512_set1_pd(0.49999999999999978), z53, z15);
        const __m512d z58 = _mm512_mul_pd(_ZW0_c, z55);
        const __m512d z59 = _mm512_sub_pd(z57, z58);
        const __m512d z60 = _mm512_add_pd(z57, z58);
        const __m512d z61 = _mm512_shuffle_f64x2(z36, z46, 0x88);
        const __m512d z63 = _mm512_shuffle_f64x2(z56, z40, 0x88);
        const __m512d z62 = _mm512_shuffle_f64x2(z36, z46, 0xDD);
        const __m512d z64 = _mm512_shuffle_f64x2(z56, z40, 0xDD);
        _mm512_storeu_pd(&zout[2*((size_t)k*OLs + 0)], _mm512_shuffle_f64x2(z61, z63, 0x88));
        _mm512_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 0)], _mm512_shuffle_f64x2(z62, z64, 0x88));
        _mm512_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 0)], _mm512_shuffle_f64x2(z61, z63, 0xDD));
        _mm512_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 0)], _mm512_shuffle_f64x2(z62, z64, 0xDD));
        const __m512d z73 = _mm512_shuffle_f64x2(z50, z60, 0x88);
        const __m512d z75 = _mm512_shuffle_f64x2(z39, z49, 0x88);
        const __m512d z74 = _mm512_shuffle_f64x2(z50, z60, 0xDD);
        const __m512d z76 = _mm512_shuffle_f64x2(z39, z49, 0xDD);
        _mm512_storeu_pd(&zout[2*((size_t)k*OLs + 4)], _mm512_shuffle_f64x2(z73, z75, 0x88));
        _mm512_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 4)], _mm512_shuffle_f64x2(z74, z76, 0x88));
        _mm512_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 4)], _mm512_shuffle_f64x2(z73, z75, 0xDD));
        _mm512_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 4)], _mm512_shuffle_f64x2(z74, z76, 0xDD));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 8)], _mm512_castpd512_pd128(z59));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 8)], _mm512_extractf64x2_pd(z59, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 8)], _mm512_extractf64x2_pd(z59, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 8)], _mm512_extractf64x2_pd(z59, 3));
    }
    /* odd-count tail: same DAG at VEX-128, one complex per iteration */
    for (; k < count; ++k) {
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m128d z1 = _mm_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m128d z2 = _mm_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m128d z3 = _mm_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m128d z4 = _mm_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m128d z5 = _mm_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m128d z6 = _mm_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m128d z7 = _mm_loadu_pd(&zin[2*((size_t)7*Ls + k)]);
        const __m128d z8 = _mm_loadu_pd(&zin[2*((size_t)8*Ls + k)]);
        const __m128d z10 = _mm_sub_pd(z3, z6);
        const __m128d z9 = _mm_add_pd(z3, z6);
        const __m128d z11 = _mm_xor_pd(_mm_permute_pd(z10, 0x1), _M_RE_n);
        const __m128d z13 = _mm_fnmadd_pd(_mm_set1_pd(0.49999999999999978), z9, z0);
        const __m128d z14 = _mm_mul_pd(_ZW4_c, z11);
        const __m128d z12 = _mm_add_pd(z0, z9);
        const __m128d z15 = _mm_sub_pd(z13, z14);
        const __m128d z16 = _mm_add_pd(z13, z14);
        const __m128d z18 = _mm_sub_pd(z4, z7);
        const __m128d z17 = _mm_add_pd(z4, z7);
        const __m128d z19 = _mm_xor_pd(_mm_permute_pd(z18, 0x1), _M_RE_n);
        const __m128d z21 = _mm_fnmadd_pd(_mm_set1_pd(0.49999999999999978), z17, z1);
        const __m128d z22 = _mm_mul_pd(_ZW4_c, z19);
        const __m128d z23 = _mm_sub_pd(z21, z22);
        const __m128d z24 = _mm_add_pd(z21, z22);
        const __m128d z20 = _mm_add_pd(z1, z17);
        const __m128d z41 = _mm_fmadd_pd(_ZW5_c, z24, _mm_mul_pd(_ZW5_s, _mm_permute_pd(z24, 0x1)));
        const __m128d z51 = _mm_fmadd_pd(_ZW6_c, z23, _mm_mul_pd(_ZW6_s, _mm_permute_pd(z23, 0x1)));
        const __m128d z26 = _mm_sub_pd(z5, z8);
        const __m128d z25 = _mm_add_pd(z5, z8);
        const __m128d z27 = _mm_xor_pd(_mm_permute_pd(z26, 0x1), _M_RE_n);
        const __m128d z29 = _mm_fnmadd_pd(_mm_set1_pd(0.49999999999999978), z25, z2);
        const __m128d z30 = _mm_mul_pd(_ZW4_c, z27);
        const __m128d z31 = _mm_sub_pd(z29, z30);
        const __m128d z32 = _mm_add_pd(z29, z30);
        const __m128d z28 = _mm_add_pd(z2, z25);
        const __m128d z42 = _mm_fmadd_pd(_ZW6_c, z32, _mm_mul_pd(_ZW6_s, _mm_permute_pd(z32, 0x1)));
        const __m128d z52 = _mm_fmadd_pd(_ZW7_c, z31, _mm_mul_pd(_ZW7_s, _mm_permute_pd(z31, 0x1)));
        const __m128d z34 = _mm_sub_pd(z20, z28);
        const __m128d z44 = _mm_sub_pd(z41, z42);
        const __m128d z54 = _mm_sub_pd(z51, z52);
        const __m128d z33 = _mm_add_pd(z20, z28);
        const __m128d z36 = _mm_add_pd(z12, z33);
        const __m128d z35 = _mm_xor_pd(_mm_permute_pd(z34, 0x1), _M_RE_n);
        const __m128d z43 = _mm_add_pd(z41, z42);
        const __m128d z46 = _mm_add_pd(z16, z43);
        const __m128d z45 = _mm_xor_pd(_mm_permute_pd(z44, 0x1), _M_RE_n);
        const __m128d z53 = _mm_add_pd(z51, z52);
        const __m128d z56 = _mm_add_pd(z15, z53);
        const __m128d z55 = _mm_xor_pd(_mm_permute_pd(z54, 0x1), _M_RE_n);
        const __m128d z37 = _mm_fnmadd_pd(_mm_set1_pd(0.49999999999999978), z33, z12);
        const __m128d z38 = _mm_mul_pd(_ZW4_c, z35);
        const __m128d z39 = _mm_sub_pd(z37, z38);
        const __m128d z40 = _mm_add_pd(z37, z38);
        const __m128d z47 = _mm_fnmadd_pd(_mm_set1_pd(0.49999999999999978), z43, z16);
        const __m128d z48 = _mm_mul_pd(_ZW4_c, z45);
        const __m128d z49 = _mm_sub_pd(z47, z48);
        const __m128d z50 = _mm_add_pd(z47, z48);
        const __m128d z57 = _mm_fnmadd_pd(_mm_set1_pd(0.49999999999999978), z53, z15);
        const __m128d z58 = _mm_mul_pd(_ZW4_c, z55);
        const __m128d z59 = _mm_sub_pd(z57, z58);
        const __m128d z60 = _mm_add_pd(z57, z58);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 0)], z36);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 1)], z46);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 2)], z56);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 3)], z40);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 4)], z50);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 5)], z60);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 6)], z39);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 7)], z49);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 8)], z59);
    }
}
