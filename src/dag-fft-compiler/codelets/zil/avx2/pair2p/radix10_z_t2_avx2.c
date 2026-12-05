/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix10_z_t2_fwd_avx2 - a 10-point forward DFT with twiddles.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns k: leg l, for l = 1..9, is multiplied by its twiddle, and then
 *   the forward DFT of the 10 legs zin[2*(l*Ls + k)] is taken. Output p of column k goes to
 *   zout[2*(p*OLs + k)]. zout may be zin: an iteration loads all its inputs before it stores.
 *   tw_re is a stream of twiddle records, one set for each group of 2 columns: for each leg 1..9
 *   one record of 8 values, the cosines of the columns, each twice, and then their sines with
 *   alternating sign, [c c ..][-s +s ..]. A set is 72 values, and the kernel reads the set of its
 *   group of columns. A twiddle costs one fused multiply-add and one swap of the real and the
 *   imaginary parts. tw_im is not used.
 *   Any count of at least 1. The main loop takes 2 columns for each iteration; what it leaves:
 *   one column at a time in 128-bit vectors.
 *
 * Figures, one iteration of the main loop: 2 columns
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             72: 22 add/sub, 13 mul, 33 fused multiply-add, 4 sign flips
 *   shuffles               17
 *   loads / stores         28 / 10
 *   values alive at once   13 at most, in the order written
 *   stack, GCC 16.2 -O3    10 stores, 4 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 10 --cil-t2 --isa avx2 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m256d _M_IM = { 0.0, -0.0, 0.0, -0.0 };  /* negate im lanes: x*(-i) */
static const __m128d _M_IM_n = { 0.0, -0.0 };  /* tail twin */
static const __m256d _ZW0_c = { 0.80901699437494745, 0.80901699437494745, 0.80901699437494745, 0.80901699437494745 };
static const __m256d _ZW0_s = { 0.58778525229247314, -0.58778525229247314, 0.58778525229247314, -0.58778525229247314 };
static const __m256d _ZW1_c = { 0.30901699437494745, 0.30901699437494745, 0.30901699437494745, 0.30901699437494745 };
static const __m256d _ZW1_s = { 0.95105651629515353, -0.95105651629515353, 0.95105651629515353, -0.95105651629515353 };
static const __m256d _ZW2_c = { -0.30901699437494734, -0.30901699437494734, -0.30901699437494734, -0.30901699437494734 };
static const __m256d _ZW2_s = { 0.95105651629515364, -0.95105651629515364, 0.95105651629515364, -0.95105651629515364 };
static const __m256d _ZW3_c = { -0.80901699437494734, -0.80901699437494734, -0.80901699437494734, -0.80901699437494734 };
static const __m256d _ZW3_s = { 0.58778525229247325, -0.58778525229247325, 0.58778525229247325, -0.58778525229247325 };
static const __m128d _ZW4_c = { 0.80901699437494745, 0.80901699437494745 };
static const __m128d _ZW4_s = { 0.58778525229247314, -0.58778525229247314 };
static const __m128d _ZW5_c = { 0.30901699437494745, 0.30901699437494745 };
static const __m128d _ZW5_s = { 0.95105651629515353, -0.95105651629515353 };
static const __m128d _ZW6_c = { -0.30901699437494734, -0.30901699437494734 };
static const __m128d _ZW6_s = { 0.95105651629515364, -0.95105651629515364 };
static const __m128d _ZW7_c = { -0.80901699437494734, -0.80901699437494734 };
static const __m128d _ZW7_s = { 0.58778525229247325, -0.58778525229247325 };

__attribute__((target("avx2,fma")))
void radix10_z_t2_fwd_avx2(
    const double *            zin,
    const double *            zin_unused,
    double       *            zout,
    double       *            zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im; (void)Gs; (void)OGs;
    size_t k = 0;
    for (; k + 2 <= count; k += 2) {
        const double *twp = tw_re + (k / 2) * (size_t)72;
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m256d z3 = _mm256_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m256d z5 = _mm256_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m256d z7 = _mm256_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m256d z9 = _mm256_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m256d z11 = _mm256_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m256d z13 = _mm256_loadu_pd(&zin[2*((size_t)7*Ls + k)]);
        const __m256d z15 = _mm256_loadu_pd(&zin[2*((size_t)8*Ls + k)]);
        const __m256d z17 = _mm256_loadu_pd(&zin[2*((size_t)9*Ls + k)]);
        const __m256d z2 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[0]), z1, _mm256_mul_pd(_mm256_loadu_pd(&twp[4]), _mm256_permute_pd(z1, 0x5)));
        const __m256d z4 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[8]), z3, _mm256_mul_pd(_mm256_loadu_pd(&twp[12]), _mm256_permute_pd(z3, 0x5)));
        const __m256d z6 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[16]), z5, _mm256_mul_pd(_mm256_loadu_pd(&twp[20]), _mm256_permute_pd(z5, 0x5)));
        const __m256d z8 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[24]), z7, _mm256_mul_pd(_mm256_loadu_pd(&twp[28]), _mm256_permute_pd(z7, 0x5)));
        const __m256d z10 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[32]), z9, _mm256_mul_pd(_mm256_loadu_pd(&twp[36]), _mm256_permute_pd(z9, 0x5)));
        const __m256d z12 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[40]), z11, _mm256_mul_pd(_mm256_loadu_pd(&twp[44]), _mm256_permute_pd(z11, 0x5)));
        const __m256d z23 = _mm256_sub_pd(z8, z12);
        const __m256d z20 = _mm256_add_pd(z8, z12);
        const __m256d z24 = _mm256_xor_pd(_mm256_permute_pd(z23, 0x5), _M_IM);
        const __m256d z14 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[48]), z13, _mm256_mul_pd(_mm256_loadu_pd(&twp[52]), _mm256_permute_pd(z13, 0x5)));
        const __m256d z41 = _mm256_sub_pd(z10, z14);
        const __m256d z38 = _mm256_add_pd(z10, z14);
        const __m256d z42 = _mm256_xor_pd(_mm256_permute_pd(z41, 0x5), _M_IM);
        const __m256d z16 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[56]), z15, _mm256_mul_pd(_mm256_loadu_pd(&twp[60]), _mm256_permute_pd(z15, 0x5)));
        const __m256d z19 = _mm256_add_pd(z4, z16);
        const __m256d z21 = _mm256_sub_pd(z4, z16);
        const __m256d z22 = _mm256_xor_pd(_mm256_permute_pd(z21, 0x5), _M_IM);
        const __m256d z27 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494745), z19, z0);
        const __m256d z32 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494734), z19, z0);
        const __m256d z25 = _mm256_add_pd(z0, z19);
        const __m256d z28 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494734), z20, z27);
        const __m256d z29 = _mm256_fmadd_pd(_mm256_set1_pd(0.61803398874989501), z24, z22);
        const __m256d z33 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494723), z20, z32);
        const __m256d z34 = _mm256_fnmadd_pd(_mm256_set1_pd(0.6180339887498949), z22, z24);
        const __m256d z26 = _mm256_add_pd(z25, z20);
        const __m256d z30 = _mm256_fnmadd_pd(_mm256_set1_pd(0.95105651629515353), z29, z28);
        const __m256d z31 = _mm256_fmadd_pd(_mm256_set1_pd(0.95105651629515353), z29, z28);
        const __m256d z35 = _mm256_fmadd_pd(_mm256_set1_pd(0.95105651629515364), z34, z33);
        const __m256d z36 = _mm256_fnmadd_pd(_mm256_set1_pd(0.95105651629515364), z34, z33);
        const __m256d z18 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[64]), z17, _mm256_mul_pd(_mm256_loadu_pd(&twp[68]), _mm256_permute_pd(z17, 0x5)));
        const __m256d z37 = _mm256_add_pd(z6, z18);
        const __m256d z39 = _mm256_sub_pd(z6, z18);
        const __m256d z40 = _mm256_xor_pd(_mm256_permute_pd(z39, 0x5), _M_IM);
        const __m256d z45 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494745), z37, z2);
        const __m256d z50 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494734), z37, z2);
        const __m256d z46 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494734), z38, z45);
        const __m256d z47 = _mm256_fmadd_pd(_mm256_set1_pd(0.61803398874989501), z42, z40);
        const __m256d z51 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494723), z38, z50);
        const __m256d z52 = _mm256_fnmadd_pd(_mm256_set1_pd(0.6180339887498949), z40, z42);
        const __m256d z43 = _mm256_add_pd(z2, z37);
        const __m256d z48 = _mm256_fnmadd_pd(_mm256_set1_pd(0.95105651629515353), z47, z46);
        const __m256d z49 = _mm256_fmadd_pd(_mm256_set1_pd(0.95105651629515353), z47, z46);
        const __m256d z53 = _mm256_fmadd_pd(_mm256_set1_pd(0.95105651629515364), z52, z51);
        const __m256d z54 = _mm256_fnmadd_pd(_mm256_set1_pd(0.95105651629515364), z52, z51);
        const __m256d z44 = _mm256_add_pd(z43, z38);
        const __m256d z55 = _mm256_sub_pd(z26, z44);
        const __m256d z56 = _mm256_add_pd(z26, z44);
        const __m256d z57 = _mm256_fmadd_pd(_ZW0_c, z49, _mm256_mul_pd(_ZW0_s, _mm256_permute_pd(z49, 0x5)));
        const __m256d z58 = _mm256_sub_pd(z31, z57);
        const __m256d z59 = _mm256_add_pd(z31, z57);
        const __m256d z60 = _mm256_fmadd_pd(_ZW1_c, z54, _mm256_mul_pd(_ZW1_s, _mm256_permute_pd(z54, 0x5)));
        const __m256d z61 = _mm256_sub_pd(z36, z60);
        const __m256d z62 = _mm256_add_pd(z36, z60);
        const __m256d z63 = _mm256_fmadd_pd(_ZW2_c, z53, _mm256_mul_pd(_ZW2_s, _mm256_permute_pd(z53, 0x5)));
        const __m256d z64 = _mm256_sub_pd(z35, z63);
        const __m256d z65 = _mm256_add_pd(z35, z63);
        const __m256d z66 = _mm256_fmadd_pd(_ZW3_c, z48, _mm256_mul_pd(_ZW3_s, _mm256_permute_pd(z48, 0x5)));
        const __m256d z67 = _mm256_sub_pd(z30, z66);
        const __m256d z68 = _mm256_add_pd(z30, z66);
        _mm256_storeu_pd(&zout[2*((size_t)0*OLs + k)], z56);
        _mm256_storeu_pd(&zout[2*((size_t)1*OLs + k)], z59);
        _mm256_storeu_pd(&zout[2*((size_t)2*OLs + k)], z62);
        _mm256_storeu_pd(&zout[2*((size_t)3*OLs + k)], z65);
        _mm256_storeu_pd(&zout[2*((size_t)4*OLs + k)], z68);
        _mm256_storeu_pd(&zout[2*((size_t)5*OLs + k)], z55);
        _mm256_storeu_pd(&zout[2*((size_t)6*OLs + k)], z58);
        _mm256_storeu_pd(&zout[2*((size_t)7*OLs + k)], z61);
        _mm256_storeu_pd(&zout[2*((size_t)8*OLs + k)], z64);
        _mm256_storeu_pd(&zout[2*((size_t)9*OLs + k)], z67);
    }
    /* odd-count tail: same DAG at VEX-128, one complex per iteration */
    for (; k < count; ++k) {
        const double *twp = tw_re + (k / 2) * (size_t)72;
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m128d z1 = _mm_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m128d z3 = _mm_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m128d z5 = _mm_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m128d z7 = _mm_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m128d z9 = _mm_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m128d z11 = _mm_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m128d z13 = _mm_loadu_pd(&zin[2*((size_t)7*Ls + k)]);
        const __m128d z15 = _mm_loadu_pd(&zin[2*((size_t)8*Ls + k)]);
        const __m128d z17 = _mm_loadu_pd(&zin[2*((size_t)9*Ls + k)]);
        const __m128d z2 = _mm_fmadd_pd(_mm_loadu_pd(&twp[0]), z1, _mm_mul_pd(_mm_loadu_pd(&twp[4]), _mm_permute_pd(z1, 0x1)));
        const __m128d z4 = _mm_fmadd_pd(_mm_loadu_pd(&twp[8]), z3, _mm_mul_pd(_mm_loadu_pd(&twp[12]), _mm_permute_pd(z3, 0x1)));
        const __m128d z6 = _mm_fmadd_pd(_mm_loadu_pd(&twp[16]), z5, _mm_mul_pd(_mm_loadu_pd(&twp[20]), _mm_permute_pd(z5, 0x1)));
        const __m128d z8 = _mm_fmadd_pd(_mm_loadu_pd(&twp[24]), z7, _mm_mul_pd(_mm_loadu_pd(&twp[28]), _mm_permute_pd(z7, 0x1)));
        const __m128d z10 = _mm_fmadd_pd(_mm_loadu_pd(&twp[32]), z9, _mm_mul_pd(_mm_loadu_pd(&twp[36]), _mm_permute_pd(z9, 0x1)));
        const __m128d z12 = _mm_fmadd_pd(_mm_loadu_pd(&twp[40]), z11, _mm_mul_pd(_mm_loadu_pd(&twp[44]), _mm_permute_pd(z11, 0x1)));
        const __m128d z23 = _mm_sub_pd(z8, z12);
        const __m128d z20 = _mm_add_pd(z8, z12);
        const __m128d z24 = _mm_xor_pd(_mm_permute_pd(z23, 0x1), _M_IM_n);
        const __m128d z14 = _mm_fmadd_pd(_mm_loadu_pd(&twp[48]), z13, _mm_mul_pd(_mm_loadu_pd(&twp[52]), _mm_permute_pd(z13, 0x1)));
        const __m128d z41 = _mm_sub_pd(z10, z14);
        const __m128d z38 = _mm_add_pd(z10, z14);
        const __m128d z42 = _mm_xor_pd(_mm_permute_pd(z41, 0x1), _M_IM_n);
        const __m128d z16 = _mm_fmadd_pd(_mm_loadu_pd(&twp[56]), z15, _mm_mul_pd(_mm_loadu_pd(&twp[60]), _mm_permute_pd(z15, 0x1)));
        const __m128d z19 = _mm_add_pd(z4, z16);
        const __m128d z21 = _mm_sub_pd(z4, z16);
        const __m128d z22 = _mm_xor_pd(_mm_permute_pd(z21, 0x1), _M_IM_n);
        const __m128d z27 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494745), z19, z0);
        const __m128d z32 = _mm_fnmadd_pd(_mm_set1_pd(0.80901699437494734), z19, z0);
        const __m128d z25 = _mm_add_pd(z0, z19);
        const __m128d z28 = _mm_fnmadd_pd(_mm_set1_pd(0.80901699437494734), z20, z27);
        const __m128d z29 = _mm_fmadd_pd(_mm_set1_pd(0.61803398874989501), z24, z22);
        const __m128d z33 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494723), z20, z32);
        const __m128d z34 = _mm_fnmadd_pd(_mm_set1_pd(0.6180339887498949), z22, z24);
        const __m128d z26 = _mm_add_pd(z25, z20);
        const __m128d z30 = _mm_fnmadd_pd(_mm_set1_pd(0.95105651629515353), z29, z28);
        const __m128d z31 = _mm_fmadd_pd(_mm_set1_pd(0.95105651629515353), z29, z28);
        const __m128d z35 = _mm_fmadd_pd(_mm_set1_pd(0.95105651629515364), z34, z33);
        const __m128d z36 = _mm_fnmadd_pd(_mm_set1_pd(0.95105651629515364), z34, z33);
        const __m128d z18 = _mm_fmadd_pd(_mm_loadu_pd(&twp[64]), z17, _mm_mul_pd(_mm_loadu_pd(&twp[68]), _mm_permute_pd(z17, 0x1)));
        const __m128d z37 = _mm_add_pd(z6, z18);
        const __m128d z39 = _mm_sub_pd(z6, z18);
        const __m128d z40 = _mm_xor_pd(_mm_permute_pd(z39, 0x1), _M_IM_n);
        const __m128d z45 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494745), z37, z2);
        const __m128d z50 = _mm_fnmadd_pd(_mm_set1_pd(0.80901699437494734), z37, z2);
        const __m128d z46 = _mm_fnmadd_pd(_mm_set1_pd(0.80901699437494734), z38, z45);
        const __m128d z47 = _mm_fmadd_pd(_mm_set1_pd(0.61803398874989501), z42, z40);
        const __m128d z51 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494723), z38, z50);
        const __m128d z52 = _mm_fnmadd_pd(_mm_set1_pd(0.6180339887498949), z40, z42);
        const __m128d z43 = _mm_add_pd(z2, z37);
        const __m128d z48 = _mm_fnmadd_pd(_mm_set1_pd(0.95105651629515353), z47, z46);
        const __m128d z49 = _mm_fmadd_pd(_mm_set1_pd(0.95105651629515353), z47, z46);
        const __m128d z53 = _mm_fmadd_pd(_mm_set1_pd(0.95105651629515364), z52, z51);
        const __m128d z54 = _mm_fnmadd_pd(_mm_set1_pd(0.95105651629515364), z52, z51);
        const __m128d z44 = _mm_add_pd(z43, z38);
        const __m128d z55 = _mm_sub_pd(z26, z44);
        const __m128d z56 = _mm_add_pd(z26, z44);
        const __m128d z57 = _mm_fmadd_pd(_ZW4_c, z49, _mm_mul_pd(_ZW4_s, _mm_permute_pd(z49, 0x1)));
        const __m128d z58 = _mm_sub_pd(z31, z57);
        const __m128d z59 = _mm_add_pd(z31, z57);
        const __m128d z60 = _mm_fmadd_pd(_ZW5_c, z54, _mm_mul_pd(_ZW5_s, _mm_permute_pd(z54, 0x1)));
        const __m128d z61 = _mm_sub_pd(z36, z60);
        const __m128d z62 = _mm_add_pd(z36, z60);
        const __m128d z63 = _mm_fmadd_pd(_ZW6_c, z53, _mm_mul_pd(_ZW6_s, _mm_permute_pd(z53, 0x1)));
        const __m128d z64 = _mm_sub_pd(z35, z63);
        const __m128d z65 = _mm_add_pd(z35, z63);
        const __m128d z66 = _mm_fmadd_pd(_ZW7_c, z48, _mm_mul_pd(_ZW7_s, _mm_permute_pd(z48, 0x1)));
        const __m128d z67 = _mm_sub_pd(z30, z66);
        const __m128d z68 = _mm_add_pd(z30, z66);
        _mm_storeu_pd(&zout[2*((size_t)0*OLs + k)], z56);
        _mm_storeu_pd(&zout[2*((size_t)1*OLs + k)], z59);
        _mm_storeu_pd(&zout[2*((size_t)2*OLs + k)], z62);
        _mm_storeu_pd(&zout[2*((size_t)3*OLs + k)], z65);
        _mm_storeu_pd(&zout[2*((size_t)4*OLs + k)], z68);
        _mm_storeu_pd(&zout[2*((size_t)5*OLs + k)], z55);
        _mm_storeu_pd(&zout[2*((size_t)6*OLs + k)], z58);
        _mm_storeu_pd(&zout[2*((size_t)7*OLs + k)], z61);
        _mm_storeu_pd(&zout[2*((size_t)8*OLs + k)], z64);
        _mm_storeu_pd(&zout[2*((size_t)9*OLs + k)], z67);
    }
}
