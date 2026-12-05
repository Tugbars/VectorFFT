/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix16_z_n1ttan_fwd_avx512 - a 16-point forward DFT on interleaved complex data, stored
 * transposed.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns k: the forward DFT of the 16 values zin[2*(l*Ls + k)], l = 0..15.
 *   Output p of column k goes to zout[2*(k*OLs + p)]. The outputs of one column are adjacent, so
 *   the next pass reads whole columns and no pass transposes. No twiddle table: tw_re and tw_im
 *   are not used.
 *   Any count of at least 1. The main loop takes 4 columns for each iteration; what it leaves:
 *   one column at a time in 128-bit vectors.
 *   Tangent form: a rotation by a twiddle is taken as cos x (1 + i tan), so that the shear by the
 *   tangent is one fused multiply-add and the cosine is folded into the fused multiply-adds of
 *   the next butterfly. The butterflies then have no add or subtract without a multiply.
 *
 * Figures, one iteration of the main loop: 4 columns
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             79: 45 add/sub, 0 mul, 27 fused multiply-add, 7 sign flips
 *   shuffles               46
 *   loads / stores         16 / 16
 *   values alive at once   21 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 16 --cil-n1t --cil-tangent --isa avx512 --uarch sapphire_rapids_avx512 --emit-c --cil-form-tag
 *   with the environment: VFFT_CX_WING=1 VFFT_CX_SCHED=asis VFFT_CX_LAZYLOAD=1
 */
#include <immintrin.h>
#include <stddef.h>

static const __m512d _M_IM = { 0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0 };  /* negate im lanes: x*(-i) */
static const __m128d _M_IM_n = { 0.0, -0.0 };  /* tail twin */
static const __m512d _ZW0_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW0_s = { -1, 1, -1, 1, -1, 1, -1, 1 };
static const __m128d _ZW1_c = { 1, 1 };
static const __m128d _ZW1_s = { -1, 1 };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix16_z_n1ttan_fwd_avx512(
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
        const __m512d z8 = _mm512_loadu_pd(&zin[2*((size_t)8*Ls + k)]);
        const __m512d z16 = _mm512_add_pd(z0, z8);
        const __m512d z17 = _mm512_sub_pd(z0, z8);
        const __m512d z4 = _mm512_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m512d z12 = _mm512_loadu_pd(&zin[2*((size_t)12*Ls + k)]);
        const __m512d z18 = _mm512_add_pd(z4, z12);
        const __m512d z19 = _mm512_sub_pd(z4, z12);
        const __m512d z6 = _mm512_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m512d z14 = _mm512_loadu_pd(&zin[2*((size_t)14*Ls + k)]);
        const __m512d z20 = _mm512_add_pd(z6, z14);
        const __m512d z21 = _mm512_sub_pd(z14, z6);
        const __m512d z2 = _mm512_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m512d z10 = _mm512_loadu_pd(&zin[2*((size_t)10*Ls + k)]);
        const __m512d z22 = _mm512_sub_pd(z2, z10);
        const __m512d z23 = _mm512_add_pd(z2, z10);
        const __m512d z24 = _mm512_add_pd(z21, z22);
        const __m512d z25 = _mm512_sub_pd(z21, z22);
        const __m512d z1 = _mm512_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m512d z9 = _mm512_loadu_pd(&zin[2*((size_t)9*Ls + k)]);
        const __m512d z26 = _mm512_add_pd(z1, z9);
        const __m512d z27 = _mm512_sub_pd(z1, z9);
        const __m512d z5 = _mm512_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m512d z13 = _mm512_loadu_pd(&zin[2*((size_t)13*Ls + k)]);
        const __m512d z28 = _mm512_sub_pd(z5, z13);
        const __m512d z29 = _mm512_add_pd(z13, z5);
        const __m512d z30 = _mm512_sub_pd(z26, z29);
        const __m512d z31 = _mm512_add_pd(z26, z29);
        const __m512d z32 = _mm512_fmadd_pd(_mm512_set1_pd(0.41421356237309503), z27, z28);
        const __m512d z33 = _mm512_fnmadd_pd(_mm512_set1_pd(0.41421356237309503), z28, z27);
        const __m512d z15 = _mm512_loadu_pd(&zin[2*((size_t)15*Ls + k)]);
        const __m512d z7 = _mm512_loadu_pd(&zin[2*((size_t)7*Ls + k)]);
        const __m512d z34 = _mm512_sub_pd(z15, z7);
        const __m512d z35 = _mm512_add_pd(z15, z7);
        const __m512d z11 = _mm512_loadu_pd(&zin[2*((size_t)11*Ls + k)]);
        const __m512d z3 = _mm512_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m512d z36 = _mm512_add_pd(z11, z3);
        const __m512d z37 = _mm512_sub_pd(z11, z3);
        const __m512d z38 = _mm512_add_pd(z36, z35);
        const __m512d z39 = _mm512_sub_pd(z35, z36);
        const __m512d z40 = _mm512_fnmadd_pd(_mm512_set1_pd(0.41421356237309503), z37, z34);
        const __m512d z41 = _mm512_fmadd_pd(_mm512_set1_pd(0.41421356237309503), z34, z37);
        const __m512d z42 = _mm512_sub_pd(z39, z30);
        const __m512d z43 = _mm512_add_pd(z30, z39);
        const __m512d z44 = _mm512_sub_pd(z16, z18);
        const __m512d z45 = _mm512_fnmadd_pd(_mm512_set1_pd(0.70710678118654757), z43, z44);
        const __m512d z46 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654757), z43, z44);
        const __m512d z47 = _mm512_sub_pd(z20, z23);
        const __m512d z48 = _mm512_fnmadd_pd(_mm512_set1_pd(0.70710678118654757), z42, z47);
        const __m512d z49 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654757), z42, z47);
        const __m512d z51 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z48, 0x55), z45);
        const __m512d z52 = _mm512_sub_pd(z46, _mm512_xor_pd(_mm512_permute_pd(z49, 0x55), _M_IM));
        const __m512d z53 = _mm512_add_pd(z18, z16);
        const __m512d z54 = _mm512_sub_pd(z45, _mm512_xor_pd(_mm512_permute_pd(z48, 0x55), _M_IM));
        const __m512d z56 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z49, 0x55), z46);
        const __m512d z57 = _mm512_add_pd(z23, z20);
        const __m512d z58 = _mm512_fnmadd_pd(_mm512_set1_pd(0.70710678118654757), z24, z17);
        const __m512d z59 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654757), z24, z17);
        const __m512d z60 = _mm512_add_pd(z41, z32);
        const __m512d z61 = _mm512_fnmadd_pd(_mm512_set1_pd(0.92387953251128674), z60, z58);
        const __m512d z62 = _mm512_fmadd_pd(_mm512_set1_pd(0.92387953251128674), z60, z58);
        const __m512d z63 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654757), z25, z19);
        const __m512d z64 = _mm512_sub_pd(z40, z33);
        const __m512d z65 = _mm512_fnmadd_pd(_mm512_set1_pd(0.92387953251128674), z64, z63);
        const __m512d z66 = _mm512_fmadd_pd(_mm512_set1_pd(0.92387953251128674), z64, z63);
        const __m512d z68 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z65, 0x55), z61);
        const __m512d z70 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z66, 0x55), z62);
        const __m512d z71 = _mm512_sub_pd(z32, z41);
        const __m512d z72 = _mm512_sub_pd(z61, _mm512_xor_pd(_mm512_permute_pd(z65, 0x55), _M_IM));
        const __m512d z73 = _mm512_fnmadd_pd(_mm512_set1_pd(0.70710678118654757), z25, z19);
        const __m512d z74 = _mm512_sub_pd(z62, _mm512_xor_pd(_mm512_permute_pd(z66, 0x55), _M_IM));
        const __m512d z75 = _mm512_add_pd(z40, z33);
        const __m512d z76 = _mm512_add_pd(z53, z57);
        const __m512d z77 = _mm512_sub_pd(z53, z57);
        const __m512d z78 = _mm512_add_pd(z31, z38);
        const __m512d z79 = _mm512_sub_pd(z38, z31);
        const __m512d z80 = _mm512_sub_pd(z76, z78);
        const __m512d z81 = _mm512_sub_pd(z77, _mm512_xor_pd(_mm512_permute_pd(z79, 0x55), _M_IM));
        const __m512d z82 = _mm512_add_pd(z76, z78);
        const __m512d z84 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z79, 0x55), z77);
        const __m512d z85 = _mm512_fnmadd_pd(_mm512_set1_pd(0.92387953251128674), z75, z59);
        const __m512d z86 = _mm512_fmadd_pd(_mm512_set1_pd(0.92387953251128674), z75, z59);
        const __m512d z87 = _mm512_fnmadd_pd(_mm512_set1_pd(0.92387953251128674), z71, z73);
        const __m512d z88 = _mm512_fmadd_pd(_mm512_set1_pd(0.92387953251128674), z71, z73);
        const __m512d z90 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z87, 0x55), z85);
        const __m512d z91 = _mm512_sub_pd(z86, _mm512_xor_pd(_mm512_permute_pd(z88, 0x55), _M_IM));
        const __m512d z92 = _mm512_sub_pd(z85, _mm512_xor_pd(_mm512_permute_pd(z87, 0x55), _M_IM));
        const __m512d z94 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z88, 0x55), z86);
        const __m512d z95 = _mm512_shuffle_f64x2(z82, z94, 0x88);
        const __m512d z97 = _mm512_shuffle_f64x2(z52, z74, 0x88);
        const __m512d z96 = _mm512_shuffle_f64x2(z82, z94, 0xDD);
        const __m512d z98 = _mm512_shuffle_f64x2(z52, z74, 0xDD);
        _mm512_storeu_pd(&zout[2*((size_t)k*OLs + 0)], _mm512_shuffle_f64x2(z95, z97, 0x88));
        _mm512_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 0)], _mm512_shuffle_f64x2(z96, z98, 0x88));
        _mm512_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 0)], _mm512_shuffle_f64x2(z95, z97, 0xDD));
        _mm512_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 0)], _mm512_shuffle_f64x2(z96, z98, 0xDD));
        const __m512d z107 = _mm512_shuffle_f64x2(z81, z68, 0x88);
        const __m512d z109 = _mm512_shuffle_f64x2(z51, z92, 0x88);
        const __m512d z108 = _mm512_shuffle_f64x2(z81, z68, 0xDD);
        const __m512d z110 = _mm512_shuffle_f64x2(z51, z92, 0xDD);
        _mm512_storeu_pd(&zout[2*((size_t)k*OLs + 4)], _mm512_shuffle_f64x2(z107, z109, 0x88));
        _mm512_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 4)], _mm512_shuffle_f64x2(z108, z110, 0x88));
        _mm512_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 4)], _mm512_shuffle_f64x2(z107, z109, 0xDD));
        _mm512_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 4)], _mm512_shuffle_f64x2(z108, z110, 0xDD));
        const __m512d z119 = _mm512_shuffle_f64x2(z80, z90, 0x88);
        const __m512d z121 = _mm512_shuffle_f64x2(z54, z72, 0x88);
        const __m512d z120 = _mm512_shuffle_f64x2(z80, z90, 0xDD);
        const __m512d z122 = _mm512_shuffle_f64x2(z54, z72, 0xDD);
        _mm512_storeu_pd(&zout[2*((size_t)k*OLs + 8)], _mm512_shuffle_f64x2(z119, z121, 0x88));
        _mm512_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 8)], _mm512_shuffle_f64x2(z120, z122, 0x88));
        _mm512_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 8)], _mm512_shuffle_f64x2(z119, z121, 0xDD));
        _mm512_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 8)], _mm512_shuffle_f64x2(z120, z122, 0xDD));
        const __m512d z131 = _mm512_shuffle_f64x2(z84, z70, 0x88);
        const __m512d z133 = _mm512_shuffle_f64x2(z56, z91, 0x88);
        const __m512d z132 = _mm512_shuffle_f64x2(z84, z70, 0xDD);
        const __m512d z134 = _mm512_shuffle_f64x2(z56, z91, 0xDD);
        _mm512_storeu_pd(&zout[2*((size_t)k*OLs + 12)], _mm512_shuffle_f64x2(z131, z133, 0x88));
        _mm512_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 12)], _mm512_shuffle_f64x2(z132, z134, 0x88));
        _mm512_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 12)], _mm512_shuffle_f64x2(z131, z133, 0xDD));
        _mm512_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 12)], _mm512_shuffle_f64x2(z132, z134, 0xDD));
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
        const __m128d z10 = _mm_loadu_pd(&zin[2*((size_t)10*Ls + k)]);
        const __m128d z11 = _mm_loadu_pd(&zin[2*((size_t)11*Ls + k)]);
        const __m128d z12 = _mm_loadu_pd(&zin[2*((size_t)12*Ls + k)]);
        const __m128d z13 = _mm_loadu_pd(&zin[2*((size_t)13*Ls + k)]);
        const __m128d z14 = _mm_loadu_pd(&zin[2*((size_t)14*Ls + k)]);
        const __m128d z15 = _mm_loadu_pd(&zin[2*((size_t)15*Ls + k)]);
        const __m128d z16 = _mm_add_pd(z0, z8);
        const __m128d z17 = _mm_sub_pd(z0, z8);
        const __m128d z18 = _mm_add_pd(z4, z12);
        const __m128d z19 = _mm_sub_pd(z4, z12);
        const __m128d z20 = _mm_add_pd(z6, z14);
        const __m128d z21 = _mm_sub_pd(z14, z6);
        const __m128d z22 = _mm_sub_pd(z2, z10);
        const __m128d z23 = _mm_add_pd(z2, z10);
        const __m128d z24 = _mm_add_pd(z21, z22);
        const __m128d z25 = _mm_sub_pd(z21, z22);
        const __m128d z26 = _mm_add_pd(z1, z9);
        const __m128d z27 = _mm_sub_pd(z1, z9);
        const __m128d z28 = _mm_sub_pd(z5, z13);
        const __m128d z29 = _mm_add_pd(z13, z5);
        const __m128d z30 = _mm_sub_pd(z26, z29);
        const __m128d z31 = _mm_add_pd(z26, z29);
        const __m128d z32 = _mm_fmadd_pd(_mm_set1_pd(0.41421356237309503), z27, z28);
        const __m128d z33 = _mm_fnmadd_pd(_mm_set1_pd(0.41421356237309503), z28, z27);
        const __m128d z34 = _mm_sub_pd(z15, z7);
        const __m128d z35 = _mm_add_pd(z15, z7);
        const __m128d z36 = _mm_add_pd(z11, z3);
        const __m128d z37 = _mm_sub_pd(z11, z3);
        const __m128d z38 = _mm_add_pd(z36, z35);
        const __m128d z39 = _mm_sub_pd(z35, z36);
        const __m128d z40 = _mm_fnmadd_pd(_mm_set1_pd(0.41421356237309503), z37, z34);
        const __m128d z41 = _mm_fmadd_pd(_mm_set1_pd(0.41421356237309503), z34, z37);
        const __m128d z42 = _mm_sub_pd(z39, z30);
        const __m128d z43 = _mm_add_pd(z30, z39);
        const __m128d z44 = _mm_sub_pd(z16, z18);
        const __m128d z45 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z43, z44);
        const __m128d z46 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z43, z44);
        const __m128d z47 = _mm_sub_pd(z20, z23);
        const __m128d z48 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z42, z47);
        const __m128d z49 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z42, z47);
        const __m128d z51 = _mm_fnmadd_pd(_ZW1_s, _mm_permute_pd(z48, 0x1), z45);
        const __m128d z52 = _mm_addsub_pd(z46, _mm_permute_pd(z49, 0x1));
        const __m128d z53 = _mm_add_pd(z18, z16);
        const __m128d z54 = _mm_addsub_pd(z45, _mm_permute_pd(z48, 0x1));
        const __m128d z56 = _mm_fnmadd_pd(_ZW1_s, _mm_permute_pd(z49, 0x1), z46);
        const __m128d z57 = _mm_add_pd(z23, z20);
        const __m128d z58 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z24, z17);
        const __m128d z59 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z24, z17);
        const __m128d z60 = _mm_add_pd(z41, z32);
        const __m128d z61 = _mm_fnmadd_pd(_mm_set1_pd(0.92387953251128674), z60, z58);
        const __m128d z62 = _mm_fmadd_pd(_mm_set1_pd(0.92387953251128674), z60, z58);
        const __m128d z63 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z25, z19);
        const __m128d z64 = _mm_sub_pd(z40, z33);
        const __m128d z65 = _mm_fnmadd_pd(_mm_set1_pd(0.92387953251128674), z64, z63);
        const __m128d z66 = _mm_fmadd_pd(_mm_set1_pd(0.92387953251128674), z64, z63);
        const __m128d z68 = _mm_fnmadd_pd(_ZW1_s, _mm_permute_pd(z65, 0x1), z61);
        const __m128d z70 = _mm_fnmadd_pd(_ZW1_s, _mm_permute_pd(z66, 0x1), z62);
        const __m128d z71 = _mm_sub_pd(z32, z41);
        const __m128d z72 = _mm_addsub_pd(z61, _mm_permute_pd(z65, 0x1));
        const __m128d z73 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z25, z19);
        const __m128d z74 = _mm_addsub_pd(z62, _mm_permute_pd(z66, 0x1));
        const __m128d z75 = _mm_add_pd(z40, z33);
        const __m128d z76 = _mm_add_pd(z53, z57);
        const __m128d z77 = _mm_sub_pd(z53, z57);
        const __m128d z78 = _mm_add_pd(z31, z38);
        const __m128d z79 = _mm_sub_pd(z38, z31);
        const __m128d z80 = _mm_sub_pd(z76, z78);
        const __m128d z81 = _mm_addsub_pd(z77, _mm_permute_pd(z79, 0x1));
        const __m128d z82 = _mm_add_pd(z76, z78);
        const __m128d z84 = _mm_fnmadd_pd(_ZW1_s, _mm_permute_pd(z79, 0x1), z77);
        const __m128d z85 = _mm_fnmadd_pd(_mm_set1_pd(0.92387953251128674), z75, z59);
        const __m128d z86 = _mm_fmadd_pd(_mm_set1_pd(0.92387953251128674), z75, z59);
        const __m128d z87 = _mm_fnmadd_pd(_mm_set1_pd(0.92387953251128674), z71, z73);
        const __m128d z88 = _mm_fmadd_pd(_mm_set1_pd(0.92387953251128674), z71, z73);
        const __m128d z90 = _mm_fnmadd_pd(_ZW1_s, _mm_permute_pd(z87, 0x1), z85);
        const __m128d z91 = _mm_addsub_pd(z86, _mm_permute_pd(z88, 0x1));
        const __m128d z92 = _mm_addsub_pd(z85, _mm_permute_pd(z87, 0x1));
        const __m128d z94 = _mm_fnmadd_pd(_ZW1_s, _mm_permute_pd(z88, 0x1), z86);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 0)], z82);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 1)], z94);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 2)], z52);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 3)], z74);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 4)], z81);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 5)], z68);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 6)], z51);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 7)], z92);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 8)], z80);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 9)], z90);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 10)], z54);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 11)], z72);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 12)], z84);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 13)], z70);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 14)], z56);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 15)], z91);
    }
}
