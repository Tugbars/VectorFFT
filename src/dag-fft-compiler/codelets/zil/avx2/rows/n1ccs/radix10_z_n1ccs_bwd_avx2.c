/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix10_z_n1ccs_bwd_avx2 - a batch of whole 10-point backward DFTs that stand a pitch apart,
 * without twiddles.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   Column k is one whole transform: the backward DFT of the 10 points zin[2*(l*Ls + k*Gs)], l =
 *   0..9, with output p at zout[2*(p*OLs + k*OGs)]. With Ls = OLs = 1 the points of a transform
 *   are adjacent and the transforms stand Gs apart: the rows of a plane, or the transforms of a
 *   batch. The lanes of a vector hold different transforms. The backward DFT is not normalized.
 *   No twiddle table: tw_re and tw_im are not used. In place: zout may be zin.
 *   Any count of at least 1. The main loop takes 2 columns for each iteration; what it leaves:
 *   one column at a time in 128-bit vectors.
 *
 * Figures, one iteration of the main loop: 2 columns
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             54: 22 add/sub, 4 mul, 24 fused multiply-add, 4 sign flips
 *   shuffles               8
 *   loads / stores         10 / 10
 *   values alive at once   13 at most, in the order written
 *   stack, GCC 16.2 -O3    10 stores, 4 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 10 --cil-n1ccs --cil-bwd --isa avx2 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m256d _M_RE = { -0.0, 0.0, -0.0, 0.0 };  /* negate re lanes: x*(+i) */
static const __m128d _M_RE_n = { -0.0, 0.0 };  /* tail twin */
static const __m256d _ZW0_c = { 0.80901699437494745, 0.80901699437494745, 0.80901699437494745, 0.80901699437494745 };
static const __m256d _ZW0_s = { -0.58778525229247314, 0.58778525229247314, -0.58778525229247314, 0.58778525229247314 };
static const __m256d _ZW1_c = { 0.30901699437494745, 0.30901699437494745, 0.30901699437494745, 0.30901699437494745 };
static const __m256d _ZW1_s = { -0.95105651629515353, 0.95105651629515353, -0.95105651629515353, 0.95105651629515353 };
static const __m256d _ZW2_c = { -0.30901699437494734, -0.30901699437494734, -0.30901699437494734, -0.30901699437494734 };
static const __m256d _ZW2_s = { -0.95105651629515364, 0.95105651629515364, -0.95105651629515364, 0.95105651629515364 };
static const __m256d _ZW3_c = { -0.80901699437494734, -0.80901699437494734, -0.80901699437494734, -0.80901699437494734 };
static const __m256d _ZW3_s = { -0.58778525229247325, 0.58778525229247325, -0.58778525229247325, 0.58778525229247325 };
static const __m128d _ZW4_c = { 0.80901699437494745, 0.80901699437494745 };
static const __m128d _ZW4_s = { -0.58778525229247314, 0.58778525229247314 };
static const __m128d _ZW5_c = { 0.30901699437494745, 0.30901699437494745 };
static const __m128d _ZW5_s = { -0.95105651629515353, 0.95105651629515353 };
static const __m128d _ZW6_c = { -0.30901699437494734, -0.30901699437494734 };
static const __m128d _ZW6_s = { -0.95105651629515364, 0.95105651629515364 };
static const __m128d _ZW7_c = { -0.80901699437494734, -0.80901699437494734 };
static const __m128d _ZW7_s = { -0.58778525229247325, 0.58778525229247325 };

__attribute__((target("avx2,fma")))
void radix10_z_n1ccs_bwd_avx2(
    const double *            zin,
    const double *            zin_unused,
    double       *            zout,
    double       *            zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im; (void)Gs; (void)OGs; (void)tw_re;
    size_t k = 0;
    for (; k + 2 <= count; k += 2) {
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
        const __m256d z14 = _mm256_sub_pd(z4, z6);
        const __m256d z11 = _mm256_add_pd(z4, z6);
        const __m256d z15 = _mm256_xor_pd(_mm256_permute_pd(z14, 0x5), _M_RE);
        const __m256d z32 = _mm256_sub_pd(z5, z7);
        const __m256d z29 = _mm256_add_pd(z5, z7);
        const __m256d z33 = _mm256_xor_pd(_mm256_permute_pd(z32, 0x5), _M_RE);
        const __m256d z10 = _mm256_add_pd(z2, z8);
        const __m256d z12 = _mm256_sub_pd(z2, z8);
        const __m256d z13 = _mm256_xor_pd(_mm256_permute_pd(z12, 0x5), _M_RE);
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
        const __m256d z31 = _mm256_xor_pd(_mm256_permute_pd(z30, 0x5), _M_RE);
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
        const __m256d z46 = _mm256_sub_pd(z17, z35);
        const __m256d z47 = _mm256_add_pd(z17, z35);
        const __m256d z48 = _mm256_fmadd_pd(_ZW0_c, z40, _mm256_mul_pd(_ZW0_s, _mm256_permute_pd(z40, 0x5)));
        const __m256d z49 = _mm256_sub_pd(z22, z48);
        const __m256d z50 = _mm256_add_pd(z22, z48);
        const __m256d z51 = _mm256_fmadd_pd(_ZW1_c, z45, _mm256_mul_pd(_ZW1_s, _mm256_permute_pd(z45, 0x5)));
        const __m256d z52 = _mm256_sub_pd(z27, z51);
        const __m256d z53 = _mm256_add_pd(z27, z51);
        const __m256d z54 = _mm256_fmadd_pd(_ZW2_c, z44, _mm256_mul_pd(_ZW2_s, _mm256_permute_pd(z44, 0x5)));
        const __m256d z55 = _mm256_sub_pd(z26, z54);
        const __m256d z56 = _mm256_add_pd(z26, z54);
        const __m256d z57 = _mm256_fmadd_pd(_ZW3_c, z39, _mm256_mul_pd(_ZW3_s, _mm256_permute_pd(z39, 0x5)));
        const __m256d z58 = _mm256_sub_pd(z21, z57);
        const __m256d z59 = _mm256_add_pd(z21, z57);
        _mm256_storeu2_m128d(&zout[2*((size_t)0*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)0*OLs + (size_t)k*OGs)], z47);
        _mm256_storeu2_m128d(&zout[2*((size_t)1*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)1*OLs + (size_t)k*OGs)], z50);
        _mm256_storeu2_m128d(&zout[2*((size_t)2*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)2*OLs + (size_t)k*OGs)], z53);
        _mm256_storeu2_m128d(&zout[2*((size_t)3*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)3*OLs + (size_t)k*OGs)], z56);
        _mm256_storeu2_m128d(&zout[2*((size_t)4*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)4*OLs + (size_t)k*OGs)], z59);
        _mm256_storeu2_m128d(&zout[2*((size_t)5*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)5*OLs + (size_t)k*OGs)], z46);
        _mm256_storeu2_m128d(&zout[2*((size_t)6*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)6*OLs + (size_t)k*OGs)], z49);
        _mm256_storeu2_m128d(&zout[2*((size_t)7*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)7*OLs + (size_t)k*OGs)], z52);
        _mm256_storeu2_m128d(&zout[2*((size_t)8*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)8*OLs + (size_t)k*OGs)], z55);
        _mm256_storeu2_m128d(&zout[2*((size_t)9*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)9*OLs + (size_t)k*OGs)], z58);
    }
    /* odd-count tail: same DAG at VEX-128, one complex per iteration */
    for (; k < count; ++k) {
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
        _mm_storeu_pd(&zout[2*((size_t)0*OLs + (size_t)k*OGs)], z47);
        _mm_storeu_pd(&zout[2*((size_t)1*OLs + (size_t)k*OGs)], z50);
        _mm_storeu_pd(&zout[2*((size_t)2*OLs + (size_t)k*OGs)], z53);
        _mm_storeu_pd(&zout[2*((size_t)3*OLs + (size_t)k*OGs)], z56);
        _mm_storeu_pd(&zout[2*((size_t)4*OLs + (size_t)k*OGs)], z59);
        _mm_storeu_pd(&zout[2*((size_t)5*OLs + (size_t)k*OGs)], z46);
        _mm_storeu_pd(&zout[2*((size_t)6*OLs + (size_t)k*OGs)], z49);
        _mm_storeu_pd(&zout[2*((size_t)7*OLs + (size_t)k*OGs)], z52);
        _mm_storeu_pd(&zout[2*((size_t)8*OLs + (size_t)k*OGs)], z55);
        _mm_storeu_pd(&zout[2*((size_t)9*OLs + (size_t)k*OGs)], z58);
    }
}
