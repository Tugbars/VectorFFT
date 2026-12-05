/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix15_z_n1ccs_ct_bwd_avx512 - a batch of whole 15-point backward DFTs that stand a pitch
 * apart, without twiddles.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   Column k is one whole transform: the backward DFT of the 15 points zin[2*(l*Ls + k*Gs)], l =
 *   0..14, with output p at zout[2*(p*OLs + k*OGs)]. With Ls = OLs = 1 the points of a transform
 *   are adjacent and the transforms stand Gs apart: the rows of a plane, or the transforms of a
 *   batch. The lanes of a vector hold different transforms. The backward DFT is not normalized.
 *   No twiddle table: tw_re and tw_im are not used. In place: zout may be zin.
 *   Any count of at least 1. The main loop takes 4 columns for each iteration; what it leaves:
 *   two columns in one 256-bit pass, and then one in a 128-bit pass.
 *   The radix is taken as the product of its factors, 3 x 5, not as one direct transform of 15
 *   points.
 *
 * Figures, one iteration of the main loop: 4 columns
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             110: 43 add/sub, 13 mul, 43 fused multiply-add, 11 sign flips
 *   shuffles               49
 *   loads / stores         30 / 30
 *   values alive at once   20 at most, in the order written
 *   stack, GCC 16.2 -O3    11 stores, 4 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 15 --cil-n1ccs --cil-oddct --cil-bwd --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m512d _M_RE = { -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0 };  /* negate re lanes: x*(+i) */
static const __m128d _M_RE_n = { -0.0, 0.0 };  /* tail twin */
static const __m256d _M_RE_y = { -0.0, 0.0, -0.0, 0.0 };  /* ymm tail twin */
static const __m512d _ZW0_c = { 0.91354545764260087, 0.91354545764260087, 0.91354545764260087, 0.91354545764260087, 0.91354545764260087, 0.91354545764260087, 0.91354545764260087, 0.91354545764260087 };
static const __m512d _ZW0_s = { -0.40673664307580015, 0.40673664307580015, -0.40673664307580015, 0.40673664307580015, -0.40673664307580015, 0.40673664307580015, -0.40673664307580015, 0.40673664307580015 };
static const __m512d _ZW1_c = { 0.66913060635885824, 0.66913060635885824, 0.66913060635885824, 0.66913060635885824, 0.66913060635885824, 0.66913060635885824, 0.66913060635885824, 0.66913060635885824 };
static const __m512d _ZW1_s = { -0.74314482547739413, 0.74314482547739413, -0.74314482547739413, 0.74314482547739413, -0.74314482547739413, 0.74314482547739413, -0.74314482547739413, 0.74314482547739413 };
static const __m256d _ZW10_c = { -0.10452846326765333, -0.10452846326765333, -0.10452846326765333, -0.10452846326765333 };
static const __m256d _ZW10_s = { -0.9945218953682734, 0.9945218953682734, -0.9945218953682734, 0.9945218953682734 };
static const __m256d _ZW11_c = { -0.80901699437494734, -0.80901699437494734, -0.80901699437494734, -0.80901699437494734 };
static const __m256d _ZW11_s = { -0.58778525229247325, 0.58778525229247325, -0.58778525229247325, 0.58778525229247325 };
static const __m256d _ZW12_c = { -0.97814760073380569, -0.97814760073380569, -0.97814760073380569, -0.97814760073380569 };
static const __m256d _ZW12_s = { 0.20791169081775907, -0.20791169081775907, 0.20791169081775907, -0.20791169081775907 };
static const __m256d _ZW13_c = { 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871 };
static const __m256d _ZW13_s = { -0, 0, -0, 0 };
static const __m128d _ZW14_c = { 0.91354545764260087, 0.91354545764260087 };
static const __m128d _ZW14_s = { -0.40673664307580015, 0.40673664307580015 };
static const __m128d _ZW15_c = { 0.66913060635885824, 0.66913060635885824 };
static const __m128d _ZW15_s = { -0.74314482547739413, 0.74314482547739413 };
static const __m128d _ZW16_c = { 0.30901699437494745, 0.30901699437494745 };
static const __m128d _ZW16_s = { -0.95105651629515353, 0.95105651629515353 };
static const __m128d _ZW17_c = { -0.10452846326765333, -0.10452846326765333 };
static const __m128d _ZW17_s = { -0.9945218953682734, 0.9945218953682734 };
static const __m128d _ZW18_c = { -0.80901699437494734, -0.80901699437494734 };
static const __m128d _ZW18_s = { -0.58778525229247325, 0.58778525229247325 };
static const __m128d _ZW19_c = { -0.97814760073380569, -0.97814760073380569 };
static const __m128d _ZW19_s = { 0.20791169081775907, -0.20791169081775907 };
static const __m512d _ZW2_c = { 0.30901699437494745, 0.30901699437494745, 0.30901699437494745, 0.30901699437494745, 0.30901699437494745, 0.30901699437494745, 0.30901699437494745, 0.30901699437494745 };
static const __m512d _ZW2_s = { -0.95105651629515353, 0.95105651629515353, -0.95105651629515353, 0.95105651629515353, -0.95105651629515353, 0.95105651629515353, -0.95105651629515353, 0.95105651629515353 };
static const __m128d _ZW20_c = { 0.86602540378443871, 0.86602540378443871 };
static const __m128d _ZW20_s = { -0, 0 };
static const __m512d _ZW3_c = { -0.10452846326765333, -0.10452846326765333, -0.10452846326765333, -0.10452846326765333, -0.10452846326765333, -0.10452846326765333, -0.10452846326765333, -0.10452846326765333 };
static const __m512d _ZW3_s = { -0.9945218953682734, 0.9945218953682734, -0.9945218953682734, 0.9945218953682734, -0.9945218953682734, 0.9945218953682734, -0.9945218953682734, 0.9945218953682734 };
static const __m512d _ZW4_c = { -0.80901699437494734, -0.80901699437494734, -0.80901699437494734, -0.80901699437494734, -0.80901699437494734, -0.80901699437494734, -0.80901699437494734, -0.80901699437494734 };
static const __m512d _ZW4_s = { -0.58778525229247325, 0.58778525229247325, -0.58778525229247325, 0.58778525229247325, -0.58778525229247325, 0.58778525229247325, -0.58778525229247325, 0.58778525229247325 };
static const __m512d _ZW5_c = { -0.97814760073380569, -0.97814760073380569, -0.97814760073380569, -0.97814760073380569, -0.97814760073380569, -0.97814760073380569, -0.97814760073380569, -0.97814760073380569 };
static const __m512d _ZW5_s = { 0.20791169081775907, -0.20791169081775907, 0.20791169081775907, -0.20791169081775907, 0.20791169081775907, -0.20791169081775907, 0.20791169081775907, -0.20791169081775907 };
static const __m512d _ZW6_c = { 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871 };
static const __m512d _ZW6_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m256d _ZW7_c = { 0.91354545764260087, 0.91354545764260087, 0.91354545764260087, 0.91354545764260087 };
static const __m256d _ZW7_s = { -0.40673664307580015, 0.40673664307580015, -0.40673664307580015, 0.40673664307580015 };
static const __m256d _ZW8_c = { 0.66913060635885824, 0.66913060635885824, 0.66913060635885824, 0.66913060635885824 };
static const __m256d _ZW8_s = { -0.74314482547739413, 0.74314482547739413, -0.74314482547739413, 0.74314482547739413 };
static const __m256d _ZW9_c = { 0.30901699437494745, 0.30901699437494745, 0.30901699437494745, 0.30901699437494745 };
static const __m256d _ZW9_s = { -0.95105651629515353, 0.95105651629515353, -0.95105651629515353, 0.95105651629515353 };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix15_z_n1ccs_ct_bwd_avx512(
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
        const __m512d z12 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(&zin[2*((size_t)12*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)12*Ls + (size_t)k*Gs)])), _mm256_loadu2_m128d(&zin[2*((size_t)12*Ls + ((size_t)k + 3)*Gs)], &zin[2*((size_t)12*Ls + ((size_t)k + 2)*Gs)]), 1);
        const __m512d z13 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(&zin[2*((size_t)13*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)13*Ls + (size_t)k*Gs)])), _mm256_loadu2_m128d(&zin[2*((size_t)13*Ls + ((size_t)k + 3)*Gs)], &zin[2*((size_t)13*Ls + ((size_t)k + 2)*Gs)]), 1);
        const __m512d z14 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(&zin[2*((size_t)14*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)14*Ls + (size_t)k*Gs)])), _mm256_loadu2_m128d(&zin[2*((size_t)14*Ls + ((size_t)k + 3)*Gs)], &zin[2*((size_t)14*Ls + ((size_t)k + 2)*Gs)]), 1);
        const __m512d z19 = _mm512_sub_pd(z6, z9);
        const __m512d z16 = _mm512_add_pd(z6, z9);
        const __m512d z20 = _mm512_xor_pd(_mm512_permute_pd(z19, 0x55), _M_RE);
        const __m512d z37 = _mm512_sub_pd(z7, z10);
        const __m512d z34 = _mm512_add_pd(z7, z10);
        const __m512d z38 = _mm512_xor_pd(_mm512_permute_pd(z37, 0x55), _M_RE);
        const __m512d z55 = _mm512_sub_pd(z8, z11);
        const __m512d z52 = _mm512_add_pd(z8, z11);
        const __m512d z56 = _mm512_xor_pd(_mm512_permute_pd(z55, 0x55), _M_RE);
        const __m512d z15 = _mm512_add_pd(z3, z12);
        const __m512d z17 = _mm512_sub_pd(z3, z12);
        const __m512d z18 = _mm512_xor_pd(_mm512_permute_pd(z17, 0x55), _M_RE);
        const __m512d z23 = _mm512_fmadd_pd(_mm512_set1_pd(0.30901699437494745), z15, z0);
        const __m512d z28 = _mm512_fnmadd_pd(_mm512_set1_pd(0.80901699437494734), z15, z0);
        const __m512d z21 = _mm512_add_pd(z0, z15);
        const __m512d z24 = _mm512_fnmadd_pd(_mm512_set1_pd(0.80901699437494734), z16, z23);
        const __m512d z25 = _mm512_fmadd_pd(_mm512_set1_pd(0.61803398874989501), z20, z18);
        const __m512d z29 = _mm512_fmadd_pd(_mm512_set1_pd(0.30901699437494723), z16, z28);
        const __m512d z30 = _mm512_fnmadd_pd(_mm512_set1_pd(0.6180339887498949), z18, z20);
        const __m512d z22 = _mm512_add_pd(z21, z16);
        const __m512d z26 = _mm512_fnmadd_pd(_mm512_set1_pd(0.95105651629515353), z25, z24);
        const __m512d z27 = _mm512_fmadd_pd(_mm512_set1_pd(0.95105651629515353), z25, z24);
        const __m512d z31 = _mm512_fmadd_pd(_mm512_set1_pd(0.95105651629515364), z30, z29);
        const __m512d z32 = _mm512_fnmadd_pd(_mm512_set1_pd(0.95105651629515364), z30, z29);
        const __m512d z33 = _mm512_add_pd(z4, z13);
        const __m512d z35 = _mm512_sub_pd(z4, z13);
        const __m512d z36 = _mm512_xor_pd(_mm512_permute_pd(z35, 0x55), _M_RE);
        const __m512d z41 = _mm512_fmadd_pd(_mm512_set1_pd(0.30901699437494745), z33, z1);
        const __m512d z46 = _mm512_fnmadd_pd(_mm512_set1_pd(0.80901699437494734), z33, z1);
        const __m512d z42 = _mm512_fnmadd_pd(_mm512_set1_pd(0.80901699437494734), z34, z41);
        const __m512d z43 = _mm512_fmadd_pd(_mm512_set1_pd(0.61803398874989501), z38, z36);
        const __m512d z47 = _mm512_fmadd_pd(_mm512_set1_pd(0.30901699437494723), z34, z46);
        const __m512d z48 = _mm512_fnmadd_pd(_mm512_set1_pd(0.6180339887498949), z36, z38);
        const __m512d z39 = _mm512_add_pd(z1, z33);
        const __m512d z44 = _mm512_fnmadd_pd(_mm512_set1_pd(0.95105651629515353), z43, z42);
        const __m512d z45 = _mm512_fmadd_pd(_mm512_set1_pd(0.95105651629515353), z43, z42);
        const __m512d z49 = _mm512_fmadd_pd(_mm512_set1_pd(0.95105651629515364), z48, z47);
        const __m512d z50 = _mm512_fnmadd_pd(_mm512_set1_pd(0.95105651629515364), z48, z47);
        const __m512d z40 = _mm512_add_pd(z39, z34);
        const __m512d z77 = _mm512_fmadd_pd(_ZW0_c, z45, _mm512_mul_pd(_ZW0_s, _mm512_permute_pd(z45, 0x55)));
        const __m512d z87 = _mm512_fmadd_pd(_ZW1_c, z50, _mm512_mul_pd(_ZW1_s, _mm512_permute_pd(z50, 0x55)));
        const __m512d z97 = _mm512_fmadd_pd(_ZW2_c, z49, _mm512_mul_pd(_ZW2_s, _mm512_permute_pd(z49, 0x55)));
        const __m512d z107 = _mm512_fmadd_pd(_ZW3_c, z44, _mm512_mul_pd(_ZW3_s, _mm512_permute_pd(z44, 0x55)));
        const __m512d z51 = _mm512_add_pd(z5, z14);
        const __m512d z53 = _mm512_sub_pd(z5, z14);
        const __m512d z54 = _mm512_xor_pd(_mm512_permute_pd(z53, 0x55), _M_RE);
        const __m512d z59 = _mm512_fmadd_pd(_mm512_set1_pd(0.30901699437494745), z51, z2);
        const __m512d z64 = _mm512_fnmadd_pd(_mm512_set1_pd(0.80901699437494734), z51, z2);
        const __m512d z60 = _mm512_fnmadd_pd(_mm512_set1_pd(0.80901699437494734), z52, z59);
        const __m512d z61 = _mm512_fmadd_pd(_mm512_set1_pd(0.61803398874989501), z56, z54);
        const __m512d z65 = _mm512_fmadd_pd(_mm512_set1_pd(0.30901699437494723), z52, z64);
        const __m512d z66 = _mm512_fnmadd_pd(_mm512_set1_pd(0.6180339887498949), z54, z56);
        const __m512d z57 = _mm512_add_pd(z2, z51);
        const __m512d z62 = _mm512_fnmadd_pd(_mm512_set1_pd(0.95105651629515353), z61, z60);
        const __m512d z63 = _mm512_fmadd_pd(_mm512_set1_pd(0.95105651629515353), z61, z60);
        const __m512d z67 = _mm512_fmadd_pd(_mm512_set1_pd(0.95105651629515364), z66, z65);
        const __m512d z68 = _mm512_fnmadd_pd(_mm512_set1_pd(0.95105651629515364), z66, z65);
        const __m512d z58 = _mm512_add_pd(z57, z52);
        const __m512d z78 = _mm512_fmadd_pd(_ZW1_c, z63, _mm512_mul_pd(_ZW1_s, _mm512_permute_pd(z63, 0x55)));
        const __m512d z88 = _mm512_fmadd_pd(_ZW3_c, z68, _mm512_mul_pd(_ZW3_s, _mm512_permute_pd(z68, 0x55)));
        const __m512d z98 = _mm512_fmadd_pd(_ZW4_c, z67, _mm512_mul_pd(_ZW4_s, _mm512_permute_pd(z67, 0x55)));
        const __m512d z108 = _mm512_fmadd_pd(_ZW5_c, z62, _mm512_mul_pd(_ZW5_s, _mm512_permute_pd(z62, 0x55)));
        const __m512d z70 = _mm512_sub_pd(z40, z58);
        const __m512d z80 = _mm512_sub_pd(z77, z78);
        const __m512d z90 = _mm512_sub_pd(z87, z88);
        const __m512d z100 = _mm512_sub_pd(z97, z98);
        const __m512d z110 = _mm512_sub_pd(z107, z108);
        const __m512d z69 = _mm512_add_pd(z40, z58);
        const __m512d z72 = _mm512_add_pd(z22, z69);
        const __m512d z71 = _mm512_xor_pd(_mm512_permute_pd(z70, 0x55), _M_RE);
        const __m512d z79 = _mm512_add_pd(z77, z78);
        const __m512d z82 = _mm512_add_pd(z27, z79);
        const __m512d z81 = _mm512_xor_pd(_mm512_permute_pd(z80, 0x55), _M_RE);
        const __m512d z89 = _mm512_add_pd(z87, z88);
        const __m512d z92 = _mm512_add_pd(z32, z89);
        const __m512d z91 = _mm512_xor_pd(_mm512_permute_pd(z90, 0x55), _M_RE);
        const __m512d z99 = _mm512_add_pd(z97, z98);
        const __m512d z102 = _mm512_add_pd(z31, z99);
        const __m512d z101 = _mm512_xor_pd(_mm512_permute_pd(z100, 0x55), _M_RE);
        const __m512d z109 = _mm512_add_pd(z107, z108);
        const __m512d z112 = _mm512_add_pd(z26, z109);
        const __m512d z111 = _mm512_xor_pd(_mm512_permute_pd(z110, 0x55), _M_RE);
        const __m512d z73 = _mm512_fnmadd_pd(_mm512_set1_pd(0.49999999999999978), z69, z22);
        const __m512d z74 = _mm512_mul_pd(_ZW6_c, z71);
        const __m512d z75 = _mm512_sub_pd(z73, z74);
        const __m512d z76 = _mm512_add_pd(z73, z74);
        const __m512d z83 = _mm512_fnmadd_pd(_mm512_set1_pd(0.49999999999999978), z79, z27);
        const __m512d z84 = _mm512_mul_pd(_ZW6_c, z81);
        const __m512d z85 = _mm512_sub_pd(z83, z84);
        const __m512d z86 = _mm512_add_pd(z83, z84);
        const __m512d z93 = _mm512_fnmadd_pd(_mm512_set1_pd(0.49999999999999978), z89, z32);
        const __m512d z94 = _mm512_mul_pd(_ZW6_c, z91);
        const __m512d z95 = _mm512_sub_pd(z93, z94);
        const __m512d z96 = _mm512_add_pd(z93, z94);
        const __m512d z103 = _mm512_fnmadd_pd(_mm512_set1_pd(0.49999999999999978), z99, z31);
        const __m512d z104 = _mm512_mul_pd(_ZW6_c, z101);
        const __m512d z105 = _mm512_sub_pd(z103, z104);
        const __m512d z106 = _mm512_add_pd(z103, z104);
        const __m512d z113 = _mm512_fnmadd_pd(_mm512_set1_pd(0.49999999999999978), z109, z26);
        const __m512d z114 = _mm512_mul_pd(_ZW6_c, z111);
        const __m512d z115 = _mm512_sub_pd(z113, z114);
        const __m512d z116 = _mm512_add_pd(z113, z114);
        { const __m512d _cv = z72; _mm256_storeu2_m128d(&zout[2*((size_t)0*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)0*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)0*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)0*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        { const __m512d _cv = z82; _mm256_storeu2_m128d(&zout[2*((size_t)1*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)1*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)1*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)1*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        { const __m512d _cv = z92; _mm256_storeu2_m128d(&zout[2*((size_t)2*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)2*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)2*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)2*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        { const __m512d _cv = z102; _mm256_storeu2_m128d(&zout[2*((size_t)3*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)3*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)3*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)3*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        { const __m512d _cv = z112; _mm256_storeu2_m128d(&zout[2*((size_t)4*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)4*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)4*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)4*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        { const __m512d _cv = z76; _mm256_storeu2_m128d(&zout[2*((size_t)5*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)5*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)5*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)5*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        { const __m512d _cv = z86; _mm256_storeu2_m128d(&zout[2*((size_t)6*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)6*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)6*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)6*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        { const __m512d _cv = z96; _mm256_storeu2_m128d(&zout[2*((size_t)7*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)7*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)7*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)7*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        { const __m512d _cv = z106; _mm256_storeu2_m128d(&zout[2*((size_t)8*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)8*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)8*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)8*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        { const __m512d _cv = z116; _mm256_storeu2_m128d(&zout[2*((size_t)9*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)9*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)9*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)9*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        { const __m512d _cv = z75; _mm256_storeu2_m128d(&zout[2*((size_t)10*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)10*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)10*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)10*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        { const __m512d _cv = z85; _mm256_storeu2_m128d(&zout[2*((size_t)11*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)11*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)11*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)11*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        { const __m512d _cv = z95; _mm256_storeu2_m128d(&zout[2*((size_t)12*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)12*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)12*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)12*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        { const __m512d _cv = z105; _mm256_storeu2_m128d(&zout[2*((size_t)13*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)13*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)13*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)13*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        { const __m512d _cv = z115; _mm256_storeu2_m128d(&zout[2*((size_t)14*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)14*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)14*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)14*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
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
        const __m256d z12 = _mm256_loadu2_m128d(&zin[2*((size_t)12*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)12*Ls + (size_t)k*Gs)]);
        const __m256d z13 = _mm256_loadu2_m128d(&zin[2*((size_t)13*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)13*Ls + (size_t)k*Gs)]);
        const __m256d z14 = _mm256_loadu2_m128d(&zin[2*((size_t)14*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)14*Ls + (size_t)k*Gs)]);
        const __m256d z19 = _mm256_sub_pd(z6, z9);
        const __m256d z16 = _mm256_add_pd(z6, z9);
        const __m256d z20 = _mm256_xor_pd(_mm256_permute_pd(z19, 0x5), _M_RE_y);
        const __m256d z37 = _mm256_sub_pd(z7, z10);
        const __m256d z34 = _mm256_add_pd(z7, z10);
        const __m256d z38 = _mm256_xor_pd(_mm256_permute_pd(z37, 0x5), _M_RE_y);
        const __m256d z55 = _mm256_sub_pd(z8, z11);
        const __m256d z52 = _mm256_add_pd(z8, z11);
        const __m256d z56 = _mm256_xor_pd(_mm256_permute_pd(z55, 0x5), _M_RE_y);
        const __m256d z15 = _mm256_add_pd(z3, z12);
        const __m256d z17 = _mm256_sub_pd(z3, z12);
        const __m256d z18 = _mm256_xor_pd(_mm256_permute_pd(z17, 0x5), _M_RE_y);
        const __m256d z23 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494745), z15, z0);
        const __m256d z28 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494734), z15, z0);
        const __m256d z21 = _mm256_add_pd(z0, z15);
        const __m256d z24 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494734), z16, z23);
        const __m256d z25 = _mm256_fmadd_pd(_mm256_set1_pd(0.61803398874989501), z20, z18);
        const __m256d z29 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494723), z16, z28);
        const __m256d z30 = _mm256_fnmadd_pd(_mm256_set1_pd(0.6180339887498949), z18, z20);
        const __m256d z22 = _mm256_add_pd(z21, z16);
        const __m256d z26 = _mm256_fnmadd_pd(_mm256_set1_pd(0.95105651629515353), z25, z24);
        const __m256d z27 = _mm256_fmadd_pd(_mm256_set1_pd(0.95105651629515353), z25, z24);
        const __m256d z31 = _mm256_fmadd_pd(_mm256_set1_pd(0.95105651629515364), z30, z29);
        const __m256d z32 = _mm256_fnmadd_pd(_mm256_set1_pd(0.95105651629515364), z30, z29);
        const __m256d z33 = _mm256_add_pd(z4, z13);
        const __m256d z35 = _mm256_sub_pd(z4, z13);
        const __m256d z36 = _mm256_xor_pd(_mm256_permute_pd(z35, 0x5), _M_RE_y);
        const __m256d z41 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494745), z33, z1);
        const __m256d z46 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494734), z33, z1);
        const __m256d z42 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494734), z34, z41);
        const __m256d z43 = _mm256_fmadd_pd(_mm256_set1_pd(0.61803398874989501), z38, z36);
        const __m256d z47 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494723), z34, z46);
        const __m256d z48 = _mm256_fnmadd_pd(_mm256_set1_pd(0.6180339887498949), z36, z38);
        const __m256d z39 = _mm256_add_pd(z1, z33);
        const __m256d z44 = _mm256_fnmadd_pd(_mm256_set1_pd(0.95105651629515353), z43, z42);
        const __m256d z45 = _mm256_fmadd_pd(_mm256_set1_pd(0.95105651629515353), z43, z42);
        const __m256d z49 = _mm256_fmadd_pd(_mm256_set1_pd(0.95105651629515364), z48, z47);
        const __m256d z50 = _mm256_fnmadd_pd(_mm256_set1_pd(0.95105651629515364), z48, z47);
        const __m256d z40 = _mm256_add_pd(z39, z34);
        const __m256d z77 = _mm256_fmadd_pd(_ZW7_c, z45, _mm256_mul_pd(_ZW7_s, _mm256_permute_pd(z45, 0x5)));
        const __m256d z87 = _mm256_fmadd_pd(_ZW8_c, z50, _mm256_mul_pd(_ZW8_s, _mm256_permute_pd(z50, 0x5)));
        const __m256d z97 = _mm256_fmadd_pd(_ZW9_c, z49, _mm256_mul_pd(_ZW9_s, _mm256_permute_pd(z49, 0x5)));
        const __m256d z107 = _mm256_fmadd_pd(_ZW10_c, z44, _mm256_mul_pd(_ZW10_s, _mm256_permute_pd(z44, 0x5)));
        const __m256d z51 = _mm256_add_pd(z5, z14);
        const __m256d z53 = _mm256_sub_pd(z5, z14);
        const __m256d z54 = _mm256_xor_pd(_mm256_permute_pd(z53, 0x5), _M_RE_y);
        const __m256d z59 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494745), z51, z2);
        const __m256d z64 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494734), z51, z2);
        const __m256d z60 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494734), z52, z59);
        const __m256d z61 = _mm256_fmadd_pd(_mm256_set1_pd(0.61803398874989501), z56, z54);
        const __m256d z65 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494723), z52, z64);
        const __m256d z66 = _mm256_fnmadd_pd(_mm256_set1_pd(0.6180339887498949), z54, z56);
        const __m256d z57 = _mm256_add_pd(z2, z51);
        const __m256d z62 = _mm256_fnmadd_pd(_mm256_set1_pd(0.95105651629515353), z61, z60);
        const __m256d z63 = _mm256_fmadd_pd(_mm256_set1_pd(0.95105651629515353), z61, z60);
        const __m256d z67 = _mm256_fmadd_pd(_mm256_set1_pd(0.95105651629515364), z66, z65);
        const __m256d z68 = _mm256_fnmadd_pd(_mm256_set1_pd(0.95105651629515364), z66, z65);
        const __m256d z58 = _mm256_add_pd(z57, z52);
        const __m256d z78 = _mm256_fmadd_pd(_ZW8_c, z63, _mm256_mul_pd(_ZW8_s, _mm256_permute_pd(z63, 0x5)));
        const __m256d z88 = _mm256_fmadd_pd(_ZW10_c, z68, _mm256_mul_pd(_ZW10_s, _mm256_permute_pd(z68, 0x5)));
        const __m256d z98 = _mm256_fmadd_pd(_ZW11_c, z67, _mm256_mul_pd(_ZW11_s, _mm256_permute_pd(z67, 0x5)));
        const __m256d z108 = _mm256_fmadd_pd(_ZW12_c, z62, _mm256_mul_pd(_ZW12_s, _mm256_permute_pd(z62, 0x5)));
        const __m256d z70 = _mm256_sub_pd(z40, z58);
        const __m256d z80 = _mm256_sub_pd(z77, z78);
        const __m256d z90 = _mm256_sub_pd(z87, z88);
        const __m256d z100 = _mm256_sub_pd(z97, z98);
        const __m256d z110 = _mm256_sub_pd(z107, z108);
        const __m256d z69 = _mm256_add_pd(z40, z58);
        const __m256d z72 = _mm256_add_pd(z22, z69);
        const __m256d z71 = _mm256_xor_pd(_mm256_permute_pd(z70, 0x5), _M_RE_y);
        const __m256d z79 = _mm256_add_pd(z77, z78);
        const __m256d z82 = _mm256_add_pd(z27, z79);
        const __m256d z81 = _mm256_xor_pd(_mm256_permute_pd(z80, 0x5), _M_RE_y);
        const __m256d z89 = _mm256_add_pd(z87, z88);
        const __m256d z92 = _mm256_add_pd(z32, z89);
        const __m256d z91 = _mm256_xor_pd(_mm256_permute_pd(z90, 0x5), _M_RE_y);
        const __m256d z99 = _mm256_add_pd(z97, z98);
        const __m256d z102 = _mm256_add_pd(z31, z99);
        const __m256d z101 = _mm256_xor_pd(_mm256_permute_pd(z100, 0x5), _M_RE_y);
        const __m256d z109 = _mm256_add_pd(z107, z108);
        const __m256d z112 = _mm256_add_pd(z26, z109);
        const __m256d z111 = _mm256_xor_pd(_mm256_permute_pd(z110, 0x5), _M_RE_y);
        const __m256d z73 = _mm256_fnmadd_pd(_mm256_set1_pd(0.49999999999999978), z69, z22);
        const __m256d z74 = _mm256_mul_pd(_ZW13_c, z71);
        const __m256d z75 = _mm256_sub_pd(z73, z74);
        const __m256d z76 = _mm256_add_pd(z73, z74);
        const __m256d z83 = _mm256_fnmadd_pd(_mm256_set1_pd(0.49999999999999978), z79, z27);
        const __m256d z84 = _mm256_mul_pd(_ZW13_c, z81);
        const __m256d z85 = _mm256_sub_pd(z83, z84);
        const __m256d z86 = _mm256_add_pd(z83, z84);
        const __m256d z93 = _mm256_fnmadd_pd(_mm256_set1_pd(0.49999999999999978), z89, z32);
        const __m256d z94 = _mm256_mul_pd(_ZW13_c, z91);
        const __m256d z95 = _mm256_sub_pd(z93, z94);
        const __m256d z96 = _mm256_add_pd(z93, z94);
        const __m256d z103 = _mm256_fnmadd_pd(_mm256_set1_pd(0.49999999999999978), z99, z31);
        const __m256d z104 = _mm256_mul_pd(_ZW13_c, z101);
        const __m256d z105 = _mm256_sub_pd(z103, z104);
        const __m256d z106 = _mm256_add_pd(z103, z104);
        const __m256d z113 = _mm256_fnmadd_pd(_mm256_set1_pd(0.49999999999999978), z109, z26);
        const __m256d z114 = _mm256_mul_pd(_ZW13_c, z111);
        const __m256d z115 = _mm256_sub_pd(z113, z114);
        const __m256d z116 = _mm256_add_pd(z113, z114);
        _mm256_storeu2_m128d(&zout[2*((size_t)0*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)0*OLs + (size_t)k*OGs)], z72);
        _mm256_storeu2_m128d(&zout[2*((size_t)1*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)1*OLs + (size_t)k*OGs)], z82);
        _mm256_storeu2_m128d(&zout[2*((size_t)2*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)2*OLs + (size_t)k*OGs)], z92);
        _mm256_storeu2_m128d(&zout[2*((size_t)3*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)3*OLs + (size_t)k*OGs)], z102);
        _mm256_storeu2_m128d(&zout[2*((size_t)4*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)4*OLs + (size_t)k*OGs)], z112);
        _mm256_storeu2_m128d(&zout[2*((size_t)5*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)5*OLs + (size_t)k*OGs)], z76);
        _mm256_storeu2_m128d(&zout[2*((size_t)6*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)6*OLs + (size_t)k*OGs)], z86);
        _mm256_storeu2_m128d(&zout[2*((size_t)7*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)7*OLs + (size_t)k*OGs)], z96);
        _mm256_storeu2_m128d(&zout[2*((size_t)8*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)8*OLs + (size_t)k*OGs)], z106);
        _mm256_storeu2_m128d(&zout[2*((size_t)9*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)9*OLs + (size_t)k*OGs)], z116);
        _mm256_storeu2_m128d(&zout[2*((size_t)10*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)10*OLs + (size_t)k*OGs)], z75);
        _mm256_storeu2_m128d(&zout[2*((size_t)11*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)11*OLs + (size_t)k*OGs)], z85);
        _mm256_storeu2_m128d(&zout[2*((size_t)12*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)12*OLs + (size_t)k*OGs)], z95);
        _mm256_storeu2_m128d(&zout[2*((size_t)13*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)13*OLs + (size_t)k*OGs)], z105);
        _mm256_storeu2_m128d(&zout[2*((size_t)14*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)14*OLs + (size_t)k*OGs)], z115);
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
        const __m128d z12 = _mm_loadu_pd(&zin[2*((size_t)12*Ls + (size_t)k*Gs)]);
        const __m128d z13 = _mm_loadu_pd(&zin[2*((size_t)13*Ls + (size_t)k*Gs)]);
        const __m128d z14 = _mm_loadu_pd(&zin[2*((size_t)14*Ls + (size_t)k*Gs)]);
        const __m128d z19 = _mm_sub_pd(z6, z9);
        const __m128d z16 = _mm_add_pd(z6, z9);
        const __m128d z20 = _mm_xor_pd(_mm_permute_pd(z19, 0x1), _M_RE_n);
        const __m128d z37 = _mm_sub_pd(z7, z10);
        const __m128d z34 = _mm_add_pd(z7, z10);
        const __m128d z38 = _mm_xor_pd(_mm_permute_pd(z37, 0x1), _M_RE_n);
        const __m128d z55 = _mm_sub_pd(z8, z11);
        const __m128d z52 = _mm_add_pd(z8, z11);
        const __m128d z56 = _mm_xor_pd(_mm_permute_pd(z55, 0x1), _M_RE_n);
        const __m128d z15 = _mm_add_pd(z3, z12);
        const __m128d z17 = _mm_sub_pd(z3, z12);
        const __m128d z18 = _mm_xor_pd(_mm_permute_pd(z17, 0x1), _M_RE_n);
        const __m128d z23 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494745), z15, z0);
        const __m128d z28 = _mm_fnmadd_pd(_mm_set1_pd(0.80901699437494734), z15, z0);
        const __m128d z21 = _mm_add_pd(z0, z15);
        const __m128d z24 = _mm_fnmadd_pd(_mm_set1_pd(0.80901699437494734), z16, z23);
        const __m128d z25 = _mm_fmadd_pd(_mm_set1_pd(0.61803398874989501), z20, z18);
        const __m128d z29 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494723), z16, z28);
        const __m128d z30 = _mm_fnmadd_pd(_mm_set1_pd(0.6180339887498949), z18, z20);
        const __m128d z22 = _mm_add_pd(z21, z16);
        const __m128d z26 = _mm_fnmadd_pd(_mm_set1_pd(0.95105651629515353), z25, z24);
        const __m128d z27 = _mm_fmadd_pd(_mm_set1_pd(0.95105651629515353), z25, z24);
        const __m128d z31 = _mm_fmadd_pd(_mm_set1_pd(0.95105651629515364), z30, z29);
        const __m128d z32 = _mm_fnmadd_pd(_mm_set1_pd(0.95105651629515364), z30, z29);
        const __m128d z33 = _mm_add_pd(z4, z13);
        const __m128d z35 = _mm_sub_pd(z4, z13);
        const __m128d z36 = _mm_xor_pd(_mm_permute_pd(z35, 0x1), _M_RE_n);
        const __m128d z41 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494745), z33, z1);
        const __m128d z46 = _mm_fnmadd_pd(_mm_set1_pd(0.80901699437494734), z33, z1);
        const __m128d z42 = _mm_fnmadd_pd(_mm_set1_pd(0.80901699437494734), z34, z41);
        const __m128d z43 = _mm_fmadd_pd(_mm_set1_pd(0.61803398874989501), z38, z36);
        const __m128d z47 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494723), z34, z46);
        const __m128d z48 = _mm_fnmadd_pd(_mm_set1_pd(0.6180339887498949), z36, z38);
        const __m128d z39 = _mm_add_pd(z1, z33);
        const __m128d z44 = _mm_fnmadd_pd(_mm_set1_pd(0.95105651629515353), z43, z42);
        const __m128d z45 = _mm_fmadd_pd(_mm_set1_pd(0.95105651629515353), z43, z42);
        const __m128d z49 = _mm_fmadd_pd(_mm_set1_pd(0.95105651629515364), z48, z47);
        const __m128d z50 = _mm_fnmadd_pd(_mm_set1_pd(0.95105651629515364), z48, z47);
        const __m128d z40 = _mm_add_pd(z39, z34);
        const __m128d z77 = _mm_fmadd_pd(_ZW14_c, z45, _mm_mul_pd(_ZW14_s, _mm_permute_pd(z45, 0x1)));
        const __m128d z87 = _mm_fmadd_pd(_ZW15_c, z50, _mm_mul_pd(_ZW15_s, _mm_permute_pd(z50, 0x1)));
        const __m128d z97 = _mm_fmadd_pd(_ZW16_c, z49, _mm_mul_pd(_ZW16_s, _mm_permute_pd(z49, 0x1)));
        const __m128d z107 = _mm_fmadd_pd(_ZW17_c, z44, _mm_mul_pd(_ZW17_s, _mm_permute_pd(z44, 0x1)));
        const __m128d z51 = _mm_add_pd(z5, z14);
        const __m128d z53 = _mm_sub_pd(z5, z14);
        const __m128d z54 = _mm_xor_pd(_mm_permute_pd(z53, 0x1), _M_RE_n);
        const __m128d z59 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494745), z51, z2);
        const __m128d z64 = _mm_fnmadd_pd(_mm_set1_pd(0.80901699437494734), z51, z2);
        const __m128d z60 = _mm_fnmadd_pd(_mm_set1_pd(0.80901699437494734), z52, z59);
        const __m128d z61 = _mm_fmadd_pd(_mm_set1_pd(0.61803398874989501), z56, z54);
        const __m128d z65 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494723), z52, z64);
        const __m128d z66 = _mm_fnmadd_pd(_mm_set1_pd(0.6180339887498949), z54, z56);
        const __m128d z57 = _mm_add_pd(z2, z51);
        const __m128d z62 = _mm_fnmadd_pd(_mm_set1_pd(0.95105651629515353), z61, z60);
        const __m128d z63 = _mm_fmadd_pd(_mm_set1_pd(0.95105651629515353), z61, z60);
        const __m128d z67 = _mm_fmadd_pd(_mm_set1_pd(0.95105651629515364), z66, z65);
        const __m128d z68 = _mm_fnmadd_pd(_mm_set1_pd(0.95105651629515364), z66, z65);
        const __m128d z58 = _mm_add_pd(z57, z52);
        const __m128d z78 = _mm_fmadd_pd(_ZW15_c, z63, _mm_mul_pd(_ZW15_s, _mm_permute_pd(z63, 0x1)));
        const __m128d z88 = _mm_fmadd_pd(_ZW17_c, z68, _mm_mul_pd(_ZW17_s, _mm_permute_pd(z68, 0x1)));
        const __m128d z98 = _mm_fmadd_pd(_ZW18_c, z67, _mm_mul_pd(_ZW18_s, _mm_permute_pd(z67, 0x1)));
        const __m128d z108 = _mm_fmadd_pd(_ZW19_c, z62, _mm_mul_pd(_ZW19_s, _mm_permute_pd(z62, 0x1)));
        const __m128d z70 = _mm_sub_pd(z40, z58);
        const __m128d z80 = _mm_sub_pd(z77, z78);
        const __m128d z90 = _mm_sub_pd(z87, z88);
        const __m128d z100 = _mm_sub_pd(z97, z98);
        const __m128d z110 = _mm_sub_pd(z107, z108);
        const __m128d z69 = _mm_add_pd(z40, z58);
        const __m128d z72 = _mm_add_pd(z22, z69);
        const __m128d z71 = _mm_xor_pd(_mm_permute_pd(z70, 0x1), _M_RE_n);
        const __m128d z79 = _mm_add_pd(z77, z78);
        const __m128d z82 = _mm_add_pd(z27, z79);
        const __m128d z81 = _mm_xor_pd(_mm_permute_pd(z80, 0x1), _M_RE_n);
        const __m128d z89 = _mm_add_pd(z87, z88);
        const __m128d z92 = _mm_add_pd(z32, z89);
        const __m128d z91 = _mm_xor_pd(_mm_permute_pd(z90, 0x1), _M_RE_n);
        const __m128d z99 = _mm_add_pd(z97, z98);
        const __m128d z102 = _mm_add_pd(z31, z99);
        const __m128d z101 = _mm_xor_pd(_mm_permute_pd(z100, 0x1), _M_RE_n);
        const __m128d z109 = _mm_add_pd(z107, z108);
        const __m128d z112 = _mm_add_pd(z26, z109);
        const __m128d z111 = _mm_xor_pd(_mm_permute_pd(z110, 0x1), _M_RE_n);
        const __m128d z73 = _mm_fnmadd_pd(_mm_set1_pd(0.49999999999999978), z69, z22);
        const __m128d z74 = _mm_mul_pd(_ZW20_c, z71);
        const __m128d z75 = _mm_sub_pd(z73, z74);
        const __m128d z76 = _mm_add_pd(z73, z74);
        const __m128d z83 = _mm_fnmadd_pd(_mm_set1_pd(0.49999999999999978), z79, z27);
        const __m128d z84 = _mm_mul_pd(_ZW20_c, z81);
        const __m128d z85 = _mm_sub_pd(z83, z84);
        const __m128d z86 = _mm_add_pd(z83, z84);
        const __m128d z93 = _mm_fnmadd_pd(_mm_set1_pd(0.49999999999999978), z89, z32);
        const __m128d z94 = _mm_mul_pd(_ZW20_c, z91);
        const __m128d z95 = _mm_sub_pd(z93, z94);
        const __m128d z96 = _mm_add_pd(z93, z94);
        const __m128d z103 = _mm_fnmadd_pd(_mm_set1_pd(0.49999999999999978), z99, z31);
        const __m128d z104 = _mm_mul_pd(_ZW20_c, z101);
        const __m128d z105 = _mm_sub_pd(z103, z104);
        const __m128d z106 = _mm_add_pd(z103, z104);
        const __m128d z113 = _mm_fnmadd_pd(_mm_set1_pd(0.49999999999999978), z109, z26);
        const __m128d z114 = _mm_mul_pd(_ZW20_c, z111);
        const __m128d z115 = _mm_sub_pd(z113, z114);
        const __m128d z116 = _mm_add_pd(z113, z114);
        _mm_storeu_pd(&zout[2*((size_t)0*OLs + (size_t)k*OGs)], z72);
        _mm_storeu_pd(&zout[2*((size_t)1*OLs + (size_t)k*OGs)], z82);
        _mm_storeu_pd(&zout[2*((size_t)2*OLs + (size_t)k*OGs)], z92);
        _mm_storeu_pd(&zout[2*((size_t)3*OLs + (size_t)k*OGs)], z102);
        _mm_storeu_pd(&zout[2*((size_t)4*OLs + (size_t)k*OGs)], z112);
        _mm_storeu_pd(&zout[2*((size_t)5*OLs + (size_t)k*OGs)], z76);
        _mm_storeu_pd(&zout[2*((size_t)6*OLs + (size_t)k*OGs)], z86);
        _mm_storeu_pd(&zout[2*((size_t)7*OLs + (size_t)k*OGs)], z96);
        _mm_storeu_pd(&zout[2*((size_t)8*OLs + (size_t)k*OGs)], z106);
        _mm_storeu_pd(&zout[2*((size_t)9*OLs + (size_t)k*OGs)], z116);
        _mm_storeu_pd(&zout[2*((size_t)10*OLs + (size_t)k*OGs)], z75);
        _mm_storeu_pd(&zout[2*((size_t)11*OLs + (size_t)k*OGs)], z85);
        _mm_storeu_pd(&zout[2*((size_t)12*OLs + (size_t)k*OGs)], z95);
        _mm_storeu_pd(&zout[2*((size_t)13*OLs + (size_t)k*OGs)], z105);
        _mm_storeu_pd(&zout[2*((size_t)14*OLs + (size_t)k*OGs)], z115);
    }
}
