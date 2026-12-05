/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix12_z_n1ccs_bwd_avx512 - a batch of whole 12-point backward DFTs that stand a pitch apart,
 * without twiddles.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   Column k is one whole transform: the backward DFT of the 12 points zin[2*(l*Ls + k*Gs)], l =
 *   0..11, with output p at zout[2*(p*OLs + k*OGs)]. With Ls = OLs = 1 the points of a transform
 *   are adjacent and the transforms stand Gs apart: the rows of a plane, or the transforms of a
 *   batch. The lanes of a vector hold different transforms. The backward DFT is not normalized.
 *   No twiddle table: tw_re and tw_im are not used. In place: zout may be zin.
 *   Any count of at least 1. The main loop takes 4 columns for each iteration; what it leaves:
 *   two columns in one 256-bit pass, and then one in a 128-bit pass.
 *
 * Figures, one iteration of the main loop: 4 columns
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             72: 42 add/sub, 12 mul, 14 fused multiply-add, 4 sign flips
 *   shuffles               38
 *   loads / stores         24 / 24
 *   values alive at once   14 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 12 --cil-n1ccs --cil-bwd --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m512d _M_RE = { -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0 };  /* negate re lanes: x*(+i) */
static const __m128d _M_RE_n = { -0.0, 0.0 };  /* tail twin */
static const __m256d _M_RE_y = { -0.0, 0.0, -0.0, 0.0 };  /* ymm tail twin */
static const __m512d _ZW0_c = { 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871 };
static const __m512d _ZW0_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m512d _ZW1_c = { 0.50000000000000011, 0.50000000000000011, 0.50000000000000011, 0.50000000000000011, 0.50000000000000011, 0.50000000000000011, 0.50000000000000011, 0.50000000000000011 };
static const __m512d _ZW1_s = { -0.8660254037844386, 0.8660254037844386, -0.8660254037844386, 0.8660254037844386, -0.8660254037844386, 0.8660254037844386, -0.8660254037844386, 0.8660254037844386 };
static const __m256d _ZW10_c = { 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871 };
static const __m256d _ZW10_s = { -0.49999999999999994, 0.49999999999999994, -0.49999999999999994, 0.49999999999999994 };
static const __m256d _ZW11_c = { -0.86602540378443871, -0.86602540378443871, -0.86602540378443871, -0.86602540378443871 };
static const __m256d _ZW11_s = { -0.49999999999999994, 0.49999999999999994, -0.49999999999999994, 0.49999999999999994 };
static const __m128d _ZW12_c = { 0.86602540378443871, 0.86602540378443871 };
static const __m128d _ZW12_s = { -0, 0 };
static const __m128d _ZW13_c = { 0.50000000000000011, 0.50000000000000011 };
static const __m128d _ZW13_s = { -0.8660254037844386, 0.8660254037844386 };
static const __m128d _ZW14_c = { -0.49999999999999978, -0.49999999999999978 };
static const __m128d _ZW14_s = { -0.86602540378443871, 0.86602540378443871 };
static const __m128d _ZW15_c = { 1, 1 };
static const __m128d _ZW15_s = { -1, 1 };
static const __m128d _ZW16_c = { 0.86602540378443871, 0.86602540378443871 };
static const __m128d _ZW16_s = { -0.49999999999999994, 0.49999999999999994 };
static const __m128d _ZW17_c = { -0.86602540378443871, -0.86602540378443871 };
static const __m128d _ZW17_s = { -0.49999999999999994, 0.49999999999999994 };
static const __m512d _ZW2_c = { -0.49999999999999978, -0.49999999999999978, -0.49999999999999978, -0.49999999999999978, -0.49999999999999978, -0.49999999999999978, -0.49999999999999978, -0.49999999999999978 };
static const __m512d _ZW2_s = { -0.86602540378443871, 0.86602540378443871, -0.86602540378443871, 0.86602540378443871, -0.86602540378443871, 0.86602540378443871, -0.86602540378443871, 0.86602540378443871 };
static const __m512d _ZW3_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW3_s = { -1, 1, -1, 1, -1, 1, -1, 1 };
static const __m512d _ZW4_c = { 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871 };
static const __m512d _ZW4_s = { -0.49999999999999994, 0.49999999999999994, -0.49999999999999994, 0.49999999999999994, -0.49999999999999994, 0.49999999999999994, -0.49999999999999994, 0.49999999999999994 };
static const __m512d _ZW5_c = { -0.86602540378443871, -0.86602540378443871, -0.86602540378443871, -0.86602540378443871, -0.86602540378443871, -0.86602540378443871, -0.86602540378443871, -0.86602540378443871 };
static const __m512d _ZW5_s = { -0.49999999999999994, 0.49999999999999994, -0.49999999999999994, 0.49999999999999994, -0.49999999999999994, 0.49999999999999994, -0.49999999999999994, 0.49999999999999994 };
static const __m256d _ZW6_c = { 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871 };
static const __m256d _ZW6_s = { -0, 0, -0, 0 };
static const __m256d _ZW7_c = { 0.50000000000000011, 0.50000000000000011, 0.50000000000000011, 0.50000000000000011 };
static const __m256d _ZW7_s = { -0.8660254037844386, 0.8660254037844386, -0.8660254037844386, 0.8660254037844386 };
static const __m256d _ZW8_c = { -0.49999999999999978, -0.49999999999999978, -0.49999999999999978, -0.49999999999999978 };
static const __m256d _ZW8_s = { -0.86602540378443871, 0.86602540378443871, -0.86602540378443871, 0.86602540378443871 };
static const __m256d _ZW9_c = { 1, 1, 1, 1 };
static const __m256d _ZW9_s = { -1, 1, -1, 1 };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix12_z_n1ccs_bwd_avx512(
    const double *            zin,
    const double *            zin_unused,
    double       *            zout,
    double       *            zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im; (void)Gs; (void)OGs; (void)tw_re;
    size_t k = 0;
    for (; k + 4 <= count; k += 4) {
        const __m512d z0 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(&zin[2*((size_t)0*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)0*Ls + (size_t)k*Gs)])), _mm256_loadu2_m128d(&zin[2*((size_t)0*Ls + ((size_t)k + 3)*Gs)], &zin[2*((size_t)0*Ls + ((size_t)k + 2)*Gs)]), 1);
        const __m512d z1 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(&zin[2*((size_t)1*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)1*Ls + (size_t)k*Gs)])), _mm256_loadu2_m128d(&zin[2*((size_t)1*Ls + ((size_t)k + 3)*Gs)], &zin[2*((size_t)1*Ls + ((size_t)k + 2)*Gs)]), 1);
        const __m512d z2 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(&zin[2*((size_t)2*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)2*Ls + (size_t)k*Gs)])), _mm256_loadu2_m128d(&zin[2*((size_t)2*Ls + ((size_t)k + 3)*Gs)], &zin[2*((size_t)2*Ls + ((size_t)k + 2)*Gs)]), 1);
        const __m512d z3 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(&zin[2*((size_t)3*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)3*Ls + (size_t)k*Gs)])), _mm256_loadu2_m128d(&zin[2*((size_t)3*Ls + ((size_t)k + 3)*Gs)], &zin[2*((size_t)3*Ls + ((size_t)k + 2)*Gs)]), 1);
        const __m512d z4 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(&zin[2*((size_t)4*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)4*Ls + (size_t)k*Gs)])), _mm256_loadu2_m128d(&zin[2*((size_t)4*Ls + ((size_t)k + 3)*Gs)], &zin[2*((size_t)4*Ls + ((size_t)k + 2)*Gs)]), 1);
        const __m512d z5 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(&zin[2*((size_t)5*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)5*Ls + (size_t)k*Gs)])), _mm256_loadu2_m128d(&zin[2*((size_t)5*Ls + ((size_t)k + 3)*Gs)], &zin[2*((size_t)5*Ls + ((size_t)k + 2)*Gs)]), 1);
        const __m512d z6 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(&zin[2*((size_t)6*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)6*Ls + (size_t)k*Gs)])), _mm256_loadu2_m128d(&zin[2*((size_t)6*Ls + ((size_t)k + 3)*Gs)], &zin[2*((size_t)6*Ls + ((size_t)k + 2)*Gs)]), 1);
        const __m512d z7 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(&zin[2*((size_t)7*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)7*Ls + (size_t)k*Gs)])), _mm256_loadu2_m128d(&zin[2*((size_t)7*Ls + ((size_t)k + 3)*Gs)], &zin[2*((size_t)7*Ls + ((size_t)k + 2)*Gs)]), 1);
        const __m512d z8 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(&zin[2*((size_t)8*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)8*Ls + (size_t)k*Gs)])), _mm256_loadu2_m128d(&zin[2*((size_t)8*Ls + ((size_t)k + 3)*Gs)], &zin[2*((size_t)8*Ls + ((size_t)k + 2)*Gs)]), 1);
        const __m512d z9 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(&zin[2*((size_t)9*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)9*Ls + (size_t)k*Gs)])), _mm256_loadu2_m128d(&zin[2*((size_t)9*Ls + ((size_t)k + 3)*Gs)], &zin[2*((size_t)9*Ls + ((size_t)k + 2)*Gs)]), 1);
        const __m512d z10 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(&zin[2*((size_t)10*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)10*Ls + (size_t)k*Gs)])), _mm256_loadu2_m128d(&zin[2*((size_t)10*Ls + ((size_t)k + 3)*Gs)], &zin[2*((size_t)10*Ls + ((size_t)k + 2)*Gs)]), 1);
        const __m512d z11 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(&zin[2*((size_t)11*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)11*Ls + (size_t)k*Gs)])), _mm256_loadu2_m128d(&zin[2*((size_t)11*Ls + ((size_t)k + 3)*Gs)], &zin[2*((size_t)11*Ls + ((size_t)k + 2)*Gs)]), 1);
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
        const __m512d z60 = _mm512_sub_pd(z29, z53);
        const __m512d z61 = _mm512_add_pd(z29, z53);
        const __m512d z69 = _mm512_fnmadd_pd(_ZW3_s, _mm512_permute_pd(z52, 0x55), z28);
        const __m512d z70 = _mm512_fmadd_pd(_ZW3_s, _mm512_permute_pd(z52, 0x55), z28);
        const __m512d z62 = _mm512_fmadd_pd(_ZW4_c, z56, _mm512_mul_pd(_ZW4_s, _mm512_permute_pd(z56, 0x55)));
        const __m512d z63 = _mm512_sub_pd(z32, z62);
        const __m512d z64 = _mm512_add_pd(z32, z62);
        const __m512d z65 = _mm512_fmadd_pd(_ZW1_c, z59, _mm512_mul_pd(_ZW1_s, _mm512_permute_pd(z59, 0x55)));
        const __m512d z66 = _mm512_sub_pd(z35, z65);
        const __m512d z67 = _mm512_add_pd(z35, z65);
        const __m512d z71 = _mm512_fmadd_pd(_ZW2_c, z55, _mm512_mul_pd(_ZW2_s, _mm512_permute_pd(z55, 0x55)));
        const __m512d z72 = _mm512_sub_pd(z31, z71);
        const __m512d z73 = _mm512_add_pd(z31, z71);
        const __m512d z74 = _mm512_fmadd_pd(_ZW5_c, z58, _mm512_mul_pd(_ZW5_s, _mm512_permute_pd(z58, 0x55)));
        const __m512d z75 = _mm512_sub_pd(z34, z74);
        const __m512d z76 = _mm512_add_pd(z34, z74);
        { const __m512d _cv = z61; _mm256_storeu2_m128d(&zout[2*((size_t)0*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)0*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)0*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)0*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        { const __m512d _cv = z64; _mm256_storeu2_m128d(&zout[2*((size_t)1*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)1*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)1*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)1*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        { const __m512d _cv = z67; _mm256_storeu2_m128d(&zout[2*((size_t)2*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)2*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)2*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)2*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        { const __m512d _cv = z70; _mm256_storeu2_m128d(&zout[2*((size_t)3*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)3*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)3*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)3*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        { const __m512d _cv = z73; _mm256_storeu2_m128d(&zout[2*((size_t)4*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)4*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)4*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)4*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        { const __m512d _cv = z76; _mm256_storeu2_m128d(&zout[2*((size_t)5*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)5*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)5*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)5*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        { const __m512d _cv = z60; _mm256_storeu2_m128d(&zout[2*((size_t)6*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)6*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)6*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)6*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        { const __m512d _cv = z63; _mm256_storeu2_m128d(&zout[2*((size_t)7*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)7*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)7*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)7*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        { const __m512d _cv = z66; _mm256_storeu2_m128d(&zout[2*((size_t)8*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)8*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)8*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)8*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        { const __m512d _cv = z69; _mm256_storeu2_m128d(&zout[2*((size_t)9*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)9*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)9*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)9*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        { const __m512d _cv = z72; _mm256_storeu2_m128d(&zout[2*((size_t)10*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)10*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)10*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)10*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        { const __m512d _cv = z75; _mm256_storeu2_m128d(&zout[2*((size_t)11*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)11*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)11*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)11*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
    }
    if (k + 2 <= count) {  /* ladder: ymm pass, 2 complex */
        const __m256d z0 = _mm256_loadu2_m128d(&zin[2*((size_t)0*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)0*Ls + (size_t)k*Gs)]);
        const __m256d z1 = _mm256_loadu2_m128d(&zin[2*((size_t)1*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)1*Ls + (size_t)k*Gs)]);
        const __m256d z2 = _mm256_loadu2_m128d(&zin[2*((size_t)2*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)2*Ls + (size_t)k*Gs)]);
        const __m256d z3 = _mm256_loadu2_m128d(&zin[2*((size_t)3*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)3*Ls + (size_t)k*Gs)]);
        const __m256d z4 = _mm256_loadu2_m128d(&zin[2*((size_t)4*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)4*Ls + (size_t)k*Gs)]);
        const __m256d z5 = _mm256_loadu2_m128d(&zin[2*((size_t)5*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)5*Ls + (size_t)k*Gs)]);
        const __m256d z6 = _mm256_loadu2_m128d(&zin[2*((size_t)6*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)6*Ls + (size_t)k*Gs)]);
        const __m256d z7 = _mm256_loadu2_m128d(&zin[2*((size_t)7*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)7*Ls + (size_t)k*Gs)]);
        const __m256d z8 = _mm256_loadu2_m128d(&zin[2*((size_t)8*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)8*Ls + (size_t)k*Gs)]);
        const __m256d z9 = _mm256_loadu2_m128d(&zin[2*((size_t)9*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)9*Ls + (size_t)k*Gs)]);
        const __m256d z10 = _mm256_loadu2_m128d(&zin[2*((size_t)10*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)10*Ls + (size_t)k*Gs)]);
        const __m256d z11 = _mm256_loadu2_m128d(&zin[2*((size_t)11*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)11*Ls + (size_t)k*Gs)]);
        const __m256d z13 = _mm256_sub_pd(z4, z8);
        const __m256d z12 = _mm256_add_pd(z4, z8);
        const __m256d z14 = _mm256_xor_pd(_mm256_permute_pd(z13, 0x5), _M_RE_y);
        const __m256d z16 = _mm256_fnmadd_pd(_mm256_set1_pd(0.49999999999999978), z12, z0);
        const __m256d z17 = _mm256_mul_pd(_ZW6_c, z14);
        const __m256d z15 = _mm256_add_pd(z0, z12);
        const __m256d z18 = _mm256_sub_pd(z16, z17);
        const __m256d z19 = _mm256_add_pd(z16, z17);
        const __m256d z37 = _mm256_sub_pd(z5, z9);
        const __m256d z36 = _mm256_add_pd(z5, z9);
        const __m256d z38 = _mm256_xor_pd(_mm256_permute_pd(z37, 0x5), _M_RE_y);
        const __m256d z40 = _mm256_fnmadd_pd(_mm256_set1_pd(0.49999999999999978), z36, z1);
        const __m256d z41 = _mm256_mul_pd(_ZW6_c, z38);
        const __m256d z39 = _mm256_add_pd(z1, z36);
        const __m256d z42 = _mm256_sub_pd(z40, z41);
        const __m256d z43 = _mm256_add_pd(z40, z41);
        const __m256d z21 = _mm256_sub_pd(z6, z10);
        const __m256d z20 = _mm256_add_pd(z6, z10);
        const __m256d z22 = _mm256_xor_pd(_mm256_permute_pd(z21, 0x5), _M_RE_y);
        const __m256d z24 = _mm256_fnmadd_pd(_mm256_set1_pd(0.49999999999999978), z20, z2);
        const __m256d z25 = _mm256_mul_pd(_ZW6_c, z22);
        const __m256d z26 = _mm256_sub_pd(z24, z25);
        const __m256d z27 = _mm256_add_pd(z24, z25);
        const __m256d z23 = _mm256_add_pd(z2, z20);
        const __m256d z30 = _mm256_fmadd_pd(_ZW7_c, z27, _mm256_mul_pd(_ZW7_s, _mm256_permute_pd(z27, 0x5)));
        const __m256d z33 = _mm256_fmadd_pd(_ZW8_c, z26, _mm256_mul_pd(_ZW8_s, _mm256_permute_pd(z26, 0x5)));
        const __m256d z28 = _mm256_sub_pd(z15, z23);
        const __m256d z29 = _mm256_add_pd(z15, z23);
        const __m256d z31 = _mm256_sub_pd(z19, z30);
        const __m256d z32 = _mm256_add_pd(z19, z30);
        const __m256d z34 = _mm256_sub_pd(z18, z33);
        const __m256d z35 = _mm256_add_pd(z18, z33);
        const __m256d z45 = _mm256_sub_pd(z7, z11);
        const __m256d z44 = _mm256_add_pd(z7, z11);
        const __m256d z46 = _mm256_xor_pd(_mm256_permute_pd(z45, 0x5), _M_RE_y);
        const __m256d z48 = _mm256_fnmadd_pd(_mm256_set1_pd(0.49999999999999978), z44, z3);
        const __m256d z49 = _mm256_mul_pd(_ZW6_c, z46);
        const __m256d z50 = _mm256_sub_pd(z48, z49);
        const __m256d z51 = _mm256_add_pd(z48, z49);
        const __m256d z47 = _mm256_add_pd(z3, z44);
        const __m256d z54 = _mm256_fmadd_pd(_ZW7_c, z51, _mm256_mul_pd(_ZW7_s, _mm256_permute_pd(z51, 0x5)));
        const __m256d z57 = _mm256_fmadd_pd(_ZW8_c, z50, _mm256_mul_pd(_ZW8_s, _mm256_permute_pd(z50, 0x5)));
        const __m256d z52 = _mm256_sub_pd(z39, z47);
        const __m256d z55 = _mm256_sub_pd(z43, z54);
        const __m256d z56 = _mm256_add_pd(z43, z54);
        const __m256d z58 = _mm256_sub_pd(z42, z57);
        const __m256d z59 = _mm256_add_pd(z42, z57);
        const __m256d z53 = _mm256_add_pd(z39, z47);
        const __m256d z60 = _mm256_sub_pd(z29, z53);
        const __m256d z61 = _mm256_add_pd(z29, z53);
        const __m256d z69 = _mm256_fnmadd_pd(_ZW9_s, _mm256_permute_pd(z52, 0x5), z28);
        const __m256d z70 = _mm256_fmadd_pd(_ZW9_s, _mm256_permute_pd(z52, 0x5), z28);
        const __m256d z62 = _mm256_fmadd_pd(_ZW10_c, z56, _mm256_mul_pd(_ZW10_s, _mm256_permute_pd(z56, 0x5)));
        const __m256d z63 = _mm256_sub_pd(z32, z62);
        const __m256d z64 = _mm256_add_pd(z32, z62);
        const __m256d z65 = _mm256_fmadd_pd(_ZW7_c, z59, _mm256_mul_pd(_ZW7_s, _mm256_permute_pd(z59, 0x5)));
        const __m256d z66 = _mm256_sub_pd(z35, z65);
        const __m256d z67 = _mm256_add_pd(z35, z65);
        const __m256d z71 = _mm256_fmadd_pd(_ZW8_c, z55, _mm256_mul_pd(_ZW8_s, _mm256_permute_pd(z55, 0x5)));
        const __m256d z72 = _mm256_sub_pd(z31, z71);
        const __m256d z73 = _mm256_add_pd(z31, z71);
        const __m256d z74 = _mm256_fmadd_pd(_ZW11_c, z58, _mm256_mul_pd(_ZW11_s, _mm256_permute_pd(z58, 0x5)));
        const __m256d z75 = _mm256_sub_pd(z34, z74);
        const __m256d z76 = _mm256_add_pd(z34, z74);
        _mm256_storeu2_m128d(&zout[2*((size_t)0*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)0*OLs + (size_t)k*OGs)], z61);
        _mm256_storeu2_m128d(&zout[2*((size_t)1*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)1*OLs + (size_t)k*OGs)], z64);
        _mm256_storeu2_m128d(&zout[2*((size_t)2*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)2*OLs + (size_t)k*OGs)], z67);
        _mm256_storeu2_m128d(&zout[2*((size_t)3*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)3*OLs + (size_t)k*OGs)], z70);
        _mm256_storeu2_m128d(&zout[2*((size_t)4*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)4*OLs + (size_t)k*OGs)], z73);
        _mm256_storeu2_m128d(&zout[2*((size_t)5*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)5*OLs + (size_t)k*OGs)], z76);
        _mm256_storeu2_m128d(&zout[2*((size_t)6*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)6*OLs + (size_t)k*OGs)], z60);
        _mm256_storeu2_m128d(&zout[2*((size_t)7*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)7*OLs + (size_t)k*OGs)], z63);
        _mm256_storeu2_m128d(&zout[2*((size_t)8*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)8*OLs + (size_t)k*OGs)], z66);
        _mm256_storeu2_m128d(&zout[2*((size_t)9*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)9*OLs + (size_t)k*OGs)], z69);
        _mm256_storeu2_m128d(&zout[2*((size_t)10*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)10*OLs + (size_t)k*OGs)], z72);
        _mm256_storeu2_m128d(&zout[2*((size_t)11*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)11*OLs + (size_t)k*OGs)], z75);
        k += 2;
    }
    if (k < count) {  /* ladder: xmm pass, 1 complex */
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)0*Ls + (size_t)k*Gs)]);
        const __m128d z1 = _mm_loadu_pd(&zin[2*((size_t)1*Ls + (size_t)k*Gs)]);
        const __m128d z2 = _mm_loadu_pd(&zin[2*((size_t)2*Ls + (size_t)k*Gs)]);
        const __m128d z3 = _mm_loadu_pd(&zin[2*((size_t)3*Ls + (size_t)k*Gs)]);
        const __m128d z4 = _mm_loadu_pd(&zin[2*((size_t)4*Ls + (size_t)k*Gs)]);
        const __m128d z5 = _mm_loadu_pd(&zin[2*((size_t)5*Ls + (size_t)k*Gs)]);
        const __m128d z6 = _mm_loadu_pd(&zin[2*((size_t)6*Ls + (size_t)k*Gs)]);
        const __m128d z7 = _mm_loadu_pd(&zin[2*((size_t)7*Ls + (size_t)k*Gs)]);
        const __m128d z8 = _mm_loadu_pd(&zin[2*((size_t)8*Ls + (size_t)k*Gs)]);
        const __m128d z9 = _mm_loadu_pd(&zin[2*((size_t)9*Ls + (size_t)k*Gs)]);
        const __m128d z10 = _mm_loadu_pd(&zin[2*((size_t)10*Ls + (size_t)k*Gs)]);
        const __m128d z11 = _mm_loadu_pd(&zin[2*((size_t)11*Ls + (size_t)k*Gs)]);
        const __m128d z13 = _mm_sub_pd(z4, z8);
        const __m128d z12 = _mm_add_pd(z4, z8);
        const __m128d z14 = _mm_xor_pd(_mm_permute_pd(z13, 0x1), _M_RE_n);
        const __m128d z16 = _mm_fnmadd_pd(_mm_set1_pd(0.49999999999999978), z12, z0);
        const __m128d z17 = _mm_mul_pd(_ZW12_c, z14);
        const __m128d z15 = _mm_add_pd(z0, z12);
        const __m128d z18 = _mm_sub_pd(z16, z17);
        const __m128d z19 = _mm_add_pd(z16, z17);
        const __m128d z37 = _mm_sub_pd(z5, z9);
        const __m128d z36 = _mm_add_pd(z5, z9);
        const __m128d z38 = _mm_xor_pd(_mm_permute_pd(z37, 0x1), _M_RE_n);
        const __m128d z40 = _mm_fnmadd_pd(_mm_set1_pd(0.49999999999999978), z36, z1);
        const __m128d z41 = _mm_mul_pd(_ZW12_c, z38);
        const __m128d z39 = _mm_add_pd(z1, z36);
        const __m128d z42 = _mm_sub_pd(z40, z41);
        const __m128d z43 = _mm_add_pd(z40, z41);
        const __m128d z21 = _mm_sub_pd(z6, z10);
        const __m128d z20 = _mm_add_pd(z6, z10);
        const __m128d z22 = _mm_xor_pd(_mm_permute_pd(z21, 0x1), _M_RE_n);
        const __m128d z24 = _mm_fnmadd_pd(_mm_set1_pd(0.49999999999999978), z20, z2);
        const __m128d z25 = _mm_mul_pd(_ZW12_c, z22);
        const __m128d z26 = _mm_sub_pd(z24, z25);
        const __m128d z27 = _mm_add_pd(z24, z25);
        const __m128d z23 = _mm_add_pd(z2, z20);
        const __m128d z30 = _mm_fmadd_pd(_ZW13_c, z27, _mm_mul_pd(_ZW13_s, _mm_permute_pd(z27, 0x1)));
        const __m128d z33 = _mm_fmadd_pd(_ZW14_c, z26, _mm_mul_pd(_ZW14_s, _mm_permute_pd(z26, 0x1)));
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
        const __m128d z49 = _mm_mul_pd(_ZW12_c, z46);
        const __m128d z50 = _mm_sub_pd(z48, z49);
        const __m128d z51 = _mm_add_pd(z48, z49);
        const __m128d z47 = _mm_add_pd(z3, z44);
        const __m128d z54 = _mm_fmadd_pd(_ZW13_c, z51, _mm_mul_pd(_ZW13_s, _mm_permute_pd(z51, 0x1)));
        const __m128d z57 = _mm_fmadd_pd(_ZW14_c, z50, _mm_mul_pd(_ZW14_s, _mm_permute_pd(z50, 0x1)));
        const __m128d z52 = _mm_sub_pd(z39, z47);
        const __m128d z55 = _mm_sub_pd(z43, z54);
        const __m128d z56 = _mm_add_pd(z43, z54);
        const __m128d z58 = _mm_sub_pd(z42, z57);
        const __m128d z59 = _mm_add_pd(z42, z57);
        const __m128d z53 = _mm_add_pd(z39, z47);
        const __m128d z60 = _mm_sub_pd(z29, z53);
        const __m128d z61 = _mm_add_pd(z29, z53);
        const __m128d z69 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z52, 0x1), z28);
        const __m128d z70 = _mm_fmadd_pd(_ZW15_s, _mm_permute_pd(z52, 0x1), z28);
        const __m128d z62 = _mm_fmadd_pd(_ZW16_c, z56, _mm_mul_pd(_ZW16_s, _mm_permute_pd(z56, 0x1)));
        const __m128d z63 = _mm_sub_pd(z32, z62);
        const __m128d z64 = _mm_add_pd(z32, z62);
        const __m128d z65 = _mm_fmadd_pd(_ZW13_c, z59, _mm_mul_pd(_ZW13_s, _mm_permute_pd(z59, 0x1)));
        const __m128d z66 = _mm_sub_pd(z35, z65);
        const __m128d z67 = _mm_add_pd(z35, z65);
        const __m128d z71 = _mm_fmadd_pd(_ZW14_c, z55, _mm_mul_pd(_ZW14_s, _mm_permute_pd(z55, 0x1)));
        const __m128d z72 = _mm_sub_pd(z31, z71);
        const __m128d z73 = _mm_add_pd(z31, z71);
        const __m128d z74 = _mm_fmadd_pd(_ZW17_c, z58, _mm_mul_pd(_ZW17_s, _mm_permute_pd(z58, 0x1)));
        const __m128d z75 = _mm_sub_pd(z34, z74);
        const __m128d z76 = _mm_add_pd(z34, z74);
        _mm_storeu_pd(&zout[2*((size_t)0*OLs + (size_t)k*OGs)], z61);
        _mm_storeu_pd(&zout[2*((size_t)1*OLs + (size_t)k*OGs)], z64);
        _mm_storeu_pd(&zout[2*((size_t)2*OLs + (size_t)k*OGs)], z67);
        _mm_storeu_pd(&zout[2*((size_t)3*OLs + (size_t)k*OGs)], z70);
        _mm_storeu_pd(&zout[2*((size_t)4*OLs + (size_t)k*OGs)], z73);
        _mm_storeu_pd(&zout[2*((size_t)5*OLs + (size_t)k*OGs)], z76);
        _mm_storeu_pd(&zout[2*((size_t)6*OLs + (size_t)k*OGs)], z60);
        _mm_storeu_pd(&zout[2*((size_t)7*OLs + (size_t)k*OGs)], z63);
        _mm_storeu_pd(&zout[2*((size_t)8*OLs + (size_t)k*OGs)], z66);
        _mm_storeu_pd(&zout[2*((size_t)9*OLs + (size_t)k*OGs)], z69);
        _mm_storeu_pd(&zout[2*((size_t)10*OLs + (size_t)k*OGs)], z72);
        _mm_storeu_pd(&zout[2*((size_t)11*OLs + (size_t)k*OGs)], z75);
    }
}
