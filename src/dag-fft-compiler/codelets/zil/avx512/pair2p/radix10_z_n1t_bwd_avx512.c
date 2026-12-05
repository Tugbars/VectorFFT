/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix10_z_n1t_bwd_avx512 - a 10-point backward DFT on interleaved complex data, stored
 * transposed.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns k: the backward DFT of the 10 values zin[2*(l*Ls + k)], l = 0..9.
 *   Output p of column k goes to zout[2*(k*OLs + p)]. The outputs of one column are adjacent, so
 *   the next pass reads whole columns and no pass transposes. The backward DFT is not normalized.
 *   No twiddle table: tw_re and tw_im are not used.
 *   Any count of at least 1. The main loop takes 4 columns for each iteration; what it leaves:
 *   one column at a time in 128-bit vectors.
 *
 * Figures, one iteration of the main loop: 4 columns
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             54: 22 add/sub, 4 mul, 24 fused multiply-add, 4 sign flips
 *   shuffles               30
 *   loads / stores         10 / 12
 *   values alive at once   13 at most, in the order written
 *   stack, GCC 16.2 -O3    6 stores, 6 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 10 --cil-n1t --cil-bwd --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m512d _M_RE = { -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0 };  /* negate re lanes: x*(+i) */
static const __m128d _M_RE_n = { -0.0, 0.0 };  /* tail twin */
static const __m512d _ZW0_c = { 0.80901699437494745, 0.80901699437494745, 0.80901699437494745, 0.80901699437494745, 0.80901699437494745, 0.80901699437494745, 0.80901699437494745, 0.80901699437494745 };
static const __m512d _ZW0_s = { -0.58778525229247314, 0.58778525229247314, -0.58778525229247314, 0.58778525229247314, -0.58778525229247314, 0.58778525229247314, -0.58778525229247314, 0.58778525229247314 };
static const __m512d _ZW1_c = { 0.30901699437494745, 0.30901699437494745, 0.30901699437494745, 0.30901699437494745, 0.30901699437494745, 0.30901699437494745, 0.30901699437494745, 0.30901699437494745 };
static const __m512d _ZW1_s = { -0.95105651629515353, 0.95105651629515353, -0.95105651629515353, 0.95105651629515353, -0.95105651629515353, 0.95105651629515353, -0.95105651629515353, 0.95105651629515353 };
static const __m512d _ZW2_c = { -0.30901699437494734, -0.30901699437494734, -0.30901699437494734, -0.30901699437494734, -0.30901699437494734, -0.30901699437494734, -0.30901699437494734, -0.30901699437494734 };
static const __m512d _ZW2_s = { -0.95105651629515364, 0.95105651629515364, -0.95105651629515364, 0.95105651629515364, -0.95105651629515364, 0.95105651629515364, -0.95105651629515364, 0.95105651629515364 };
static const __m512d _ZW3_c = { -0.80901699437494734, -0.80901699437494734, -0.80901699437494734, -0.80901699437494734, -0.80901699437494734, -0.80901699437494734, -0.80901699437494734, -0.80901699437494734 };
static const __m512d _ZW3_s = { -0.58778525229247325, 0.58778525229247325, -0.58778525229247325, 0.58778525229247325, -0.58778525229247325, 0.58778525229247325, -0.58778525229247325, 0.58778525229247325 };
static const __m128d _ZW4_c = { 0.80901699437494745, 0.80901699437494745 };
static const __m128d _ZW4_s = { -0.58778525229247314, 0.58778525229247314 };
static const __m128d _ZW5_c = { 0.30901699437494745, 0.30901699437494745 };
static const __m128d _ZW5_s = { -0.95105651629515353, 0.95105651629515353 };
static const __m128d _ZW6_c = { -0.30901699437494734, -0.30901699437494734 };
static const __m128d _ZW6_s = { -0.95105651629515364, 0.95105651629515364 };
static const __m128d _ZW7_c = { -0.80901699437494734, -0.80901699437494734 };
static const __m128d _ZW7_s = { -0.58778525229247325, 0.58778525229247325 };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix10_z_n1t_bwd_avx512(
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
        const __m512d z9 = _mm512_loadu_pd(&zin[2*((size_t)9*Ls + k)]);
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
        const __m512d z21 = _mm512_fnmadd_pd(_mm512_set1_pd(0.95105651629515353), z20, z19);
        const __m512d z22 = _mm512_fmadd_pd(_mm512_set1_pd(0.95105651629515353), z20, z19);
        const __m512d z26 = _mm512_fmadd_pd(_mm512_set1_pd(0.95105651629515364), z25, z24);
        const __m512d z27 = _mm512_fnmadd_pd(_mm512_set1_pd(0.95105651629515364), z25, z24);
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
        const __m512d z39 = _mm512_fnmadd_pd(_mm512_set1_pd(0.95105651629515353), z38, z37);
        const __m512d z40 = _mm512_fmadd_pd(_mm512_set1_pd(0.95105651629515353), z38, z37);
        const __m512d z44 = _mm512_fmadd_pd(_mm512_set1_pd(0.95105651629515364), z43, z42);
        const __m512d z45 = _mm512_fnmadd_pd(_mm512_set1_pd(0.95105651629515364), z43, z42);
        const __m512d z35 = _mm512_add_pd(z34, z29);
        const __m512d z46 = _mm512_sub_pd(z17, z35);
        const __m512d z47 = _mm512_add_pd(z17, z35);
        const __m512d z48 = _mm512_fmadd_pd(_ZW0_c, z40, _mm512_mul_pd(_ZW0_s, _mm512_permute_pd(z40, 0x55)));
        const __m512d z49 = _mm512_sub_pd(z22, z48);
        const __m512d z50 = _mm512_add_pd(z22, z48);
        const __m512d z51 = _mm512_fmadd_pd(_ZW1_c, z45, _mm512_mul_pd(_ZW1_s, _mm512_permute_pd(z45, 0x55)));
        const __m512d z52 = _mm512_sub_pd(z27, z51);
        const __m512d z53 = _mm512_add_pd(z27, z51);
        const __m512d z54 = _mm512_fmadd_pd(_ZW2_c, z44, _mm512_mul_pd(_ZW2_s, _mm512_permute_pd(z44, 0x55)));
        const __m512d z55 = _mm512_sub_pd(z26, z54);
        const __m512d z56 = _mm512_add_pd(z26, z54);
        const __m512d z57 = _mm512_fmadd_pd(_ZW3_c, z39, _mm512_mul_pd(_ZW3_s, _mm512_permute_pd(z39, 0x55)));
        const __m512d z58 = _mm512_sub_pd(z21, z57);
        const __m512d z59 = _mm512_add_pd(z21, z57);
        const __m512d z60 = _mm512_shuffle_f64x2(z47, z50, 0x88);
        const __m512d z62 = _mm512_shuffle_f64x2(z53, z56, 0x88);
        const __m512d z61 = _mm512_shuffle_f64x2(z47, z50, 0xDD);
        const __m512d z63 = _mm512_shuffle_f64x2(z53, z56, 0xDD);
        _mm512_storeu_pd(&zout[2*((size_t)k*OLs + 0)], _mm512_shuffle_f64x2(z60, z62, 0x88));
        _mm512_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 0)], _mm512_shuffle_f64x2(z61, z63, 0x88));
        _mm512_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 0)], _mm512_shuffle_f64x2(z60, z62, 0xDD));
        _mm512_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 0)], _mm512_shuffle_f64x2(z61, z63, 0xDD));
        const __m512d z72 = _mm512_shuffle_f64x2(z59, z46, 0x88);
        const __m512d z74 = _mm512_shuffle_f64x2(z49, z52, 0x88);
        const __m512d z73 = _mm512_shuffle_f64x2(z59, z46, 0xDD);
        const __m512d z75 = _mm512_shuffle_f64x2(z49, z52, 0xDD);
        _mm512_storeu_pd(&zout[2*((size_t)k*OLs + 4)], _mm512_shuffle_f64x2(z72, z74, 0x88));
        _mm512_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 4)], _mm512_shuffle_f64x2(z73, z75, 0x88));
        _mm512_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 4)], _mm512_shuffle_f64x2(z72, z74, 0xDD));
        _mm512_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 4)], _mm512_shuffle_f64x2(z73, z75, 0xDD));
        const __m512d z84 = _mm512_shuffle_f64x2(z55, z58, 0x88);
        const __m512d z85 = _mm512_shuffle_f64x2(z55, z58, 0xDD);
        _mm256_storeu_pd(&zout[2*((size_t)k*OLs + 8)], _mm512_castpd512_pd256(_mm512_shuffle_f64x2(z84, z84, 0x88)));
        _mm256_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 8)], _mm512_castpd512_pd256(_mm512_shuffle_f64x2(z85, z85, 0x88)));
        _mm256_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 8)], _mm512_castpd512_pd256(_mm512_shuffle_f64x2(z84, z84, 0xDD)));
        _mm256_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 8)], _mm512_castpd512_pd256(_mm512_shuffle_f64x2(z85, z85, 0xDD)));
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
        const __m128d z9 = _mm_loadu_pd(&zin[2*((size_t)9*Ls + k)]);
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
        const __m128d z46 = _mm_sub_pd(z17, z35);
        const __m128d z47 = _mm_add_pd(z17, z35);
        const __m128d z48 = _mm_fmadd_pd(_ZW4_c, z40, _mm_mul_pd(_ZW4_s, _mm_permute_pd(z40, 0x1)));
        const __m128d z49 = _mm_sub_pd(z22, z48);
        const __m128d z50 = _mm_add_pd(z22, z48);
        const __m128d z51 = _mm_fmadd_pd(_ZW5_c, z45, _mm_mul_pd(_ZW5_s, _mm_permute_pd(z45, 0x1)));
        const __m128d z52 = _mm_sub_pd(z27, z51);
        const __m128d z53 = _mm_add_pd(z27, z51);
        const __m128d z54 = _mm_fmadd_pd(_ZW6_c, z44, _mm_mul_pd(_ZW6_s, _mm_permute_pd(z44, 0x1)));
        const __m128d z55 = _mm_sub_pd(z26, z54);
        const __m128d z56 = _mm_add_pd(z26, z54);
        const __m128d z57 = _mm_fmadd_pd(_ZW7_c, z39, _mm_mul_pd(_ZW7_s, _mm_permute_pd(z39, 0x1)));
        const __m128d z58 = _mm_sub_pd(z21, z57);
        const __m128d z59 = _mm_add_pd(z21, z57);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 0)], z47);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 1)], z50);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 2)], z53);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 3)], z56);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 4)], z59);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 5)], z46);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 6)], z49);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 7)], z52);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 8)], z55);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 9)], z58);
    }
}
