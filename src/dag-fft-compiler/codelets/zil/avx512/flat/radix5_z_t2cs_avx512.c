/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix5_z_t2cs_fwd_avx512 - a 5-point forward DFT with twiddles, on columns that stand a stride
 * apart.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns k: leg l, for l = 1..4, is multiplied by its twiddle, and then
 *   the forward DFT of the 5 legs zin[2*(l*Ls + k*Gs)] is taken. Output p of column k goes to
 *   zout[2*(p*OLs + k*OGs)]. A column is one block of a stage of the flat chain: the columns
 *   stand Gs apart in the input and OGs apart in the output. zout may be zin: an iteration loads
 *   all its inputs before it stores.
 *   tw_re is a stream of twiddle records, one set for each group of 4 columns: for each leg 1..4
 *   one record of 16 values, the cosines of the columns, each twice, and then their sines with
 *   alternating sign, [c c ..][-s +s ..]. A set is 64 values, and the kernel reads the set of its
 *   group of columns. A twiddle costs one fused multiply-add and one swap of the real and the
 *   imaginary parts. tw_im is not used.
 *   Any count of at least 1. The main loop takes 4 columns for each iteration; what it leaves:
 *   two columns in one 256-bit pass, and then one in a 128-bit pass.
 *
 * Figures, one iteration of the main loop: 4 columns
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             26: 6 add/sub, 4 mul, 14 fused multiply-add, 2 sign flips
 *   shuffles               16
 *   loads / stores         18 / 10
 *   values alive at once   8 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 5 --cil-t2cs --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m512d _M_IM = { 0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0 };  /* negate im lanes: x*(-i) */
static const __m128d _M_IM_n = { 0.0, -0.0 };  /* tail twin */
static const __m256d _M_IM_y = { 0.0, -0.0, 0.0, -0.0 };  /* ymm tail twin */

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix5_z_t2cs_fwd_avx512(
    const double *            zin,
    const double *            zin_unused,
    double       *            zout,
    double       *            zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im; (void)Gs; (void)OGs;
    size_t k = 0;
    for (; k + 4 <= count; k += 4) {
        const double *twp = tw_re + (k / 4) * (size_t)64;
        const __m512d z0 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(&zin[2*((size_t)0*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)0*Ls + (size_t)k*Gs)])), _mm256_loadu2_m128d(&zin[2*((size_t)0*Ls + ((size_t)k + 3)*Gs)], &zin[2*((size_t)0*Ls + ((size_t)k + 2)*Gs)]), 1);
        const __m512d z1 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(&zin[2*((size_t)1*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)1*Ls + (size_t)k*Gs)])), _mm256_loadu2_m128d(&zin[2*((size_t)1*Ls + ((size_t)k + 3)*Gs)], &zin[2*((size_t)1*Ls + ((size_t)k + 2)*Gs)]), 1);
        const __m512d z3 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(&zin[2*((size_t)2*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)2*Ls + (size_t)k*Gs)])), _mm256_loadu2_m128d(&zin[2*((size_t)2*Ls + ((size_t)k + 3)*Gs)], &zin[2*((size_t)2*Ls + ((size_t)k + 2)*Gs)]), 1);
        const __m512d z5 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(&zin[2*((size_t)3*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)3*Ls + (size_t)k*Gs)])), _mm256_loadu2_m128d(&zin[2*((size_t)3*Ls + ((size_t)k + 3)*Gs)], &zin[2*((size_t)3*Ls + ((size_t)k + 2)*Gs)]), 1);
        const __m512d z7 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(&zin[2*((size_t)4*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)4*Ls + (size_t)k*Gs)])), _mm256_loadu2_m128d(&zin[2*((size_t)4*Ls + ((size_t)k + 3)*Gs)], &zin[2*((size_t)4*Ls + ((size_t)k + 2)*Gs)]), 1);
        const __m512d z2 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[0]), z1, _mm512_mul_pd(_mm512_loadu_pd(&twp[8]), _mm512_permute_pd(z1, 0x55)));
        const __m512d z4 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[16]), z3, _mm512_mul_pd(_mm512_loadu_pd(&twp[24]), _mm512_permute_pd(z3, 0x55)));
        const __m512d z6 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[32]), z5, _mm512_mul_pd(_mm512_loadu_pd(&twp[40]), _mm512_permute_pd(z5, 0x55)));
        const __m512d z13 = _mm512_sub_pd(z4, z6);
        const __m512d z10 = _mm512_add_pd(z4, z6);
        const __m512d z14 = _mm512_xor_pd(_mm512_permute_pd(z13, 0x55), _M_IM);
        const __m512d z8 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[48]), z7, _mm512_mul_pd(_mm512_loadu_pd(&twp[56]), _mm512_permute_pd(z7, 0x55)));
        const __m512d z9 = _mm512_add_pd(z2, z8);
        const __m512d z11 = _mm512_sub_pd(z2, z8);
        const __m512d z12 = _mm512_xor_pd(_mm512_permute_pd(z11, 0x55), _M_IM);
        const __m512d z17 = _mm512_fmadd_pd(_mm512_set1_pd(0.30901699437494745), z9, z0);
        const __m512d z22 = _mm512_fnmadd_pd(_mm512_set1_pd(0.80901699437494734), z9, z0);
        const __m512d z15 = _mm512_add_pd(z0, z9);
        const __m512d z16 = _mm512_add_pd(z15, z10);
        const __m512d z18 = _mm512_fnmadd_pd(_mm512_set1_pd(0.80901699437494734), z10, z17);
        const __m512d z19 = _mm512_fmadd_pd(_mm512_set1_pd(0.61803398874989501), z14, z12);
        const __m512d z20 = _mm512_fnmadd_pd(_mm512_set1_pd(0.95105651629515353), z19, z18);
        const __m512d z21 = _mm512_fmadd_pd(_mm512_set1_pd(0.95105651629515353), z19, z18);
        const __m512d z23 = _mm512_fmadd_pd(_mm512_set1_pd(0.30901699437494723), z10, z22);
        const __m512d z24 = _mm512_fnmadd_pd(_mm512_set1_pd(0.6180339887498949), z12, z14);
        const __m512d z25 = _mm512_fmadd_pd(_mm512_set1_pd(0.95105651629515364), z24, z23);
        const __m512d z26 = _mm512_fnmadd_pd(_mm512_set1_pd(0.95105651629515364), z24, z23);
        { const __m512d _cv = z16; _mm256_storeu2_m128d(&zout[2*((size_t)0*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)0*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)0*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)0*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        { const __m512d _cv = z21; _mm256_storeu2_m128d(&zout[2*((size_t)1*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)1*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)1*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)1*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        { const __m512d _cv = z26; _mm256_storeu2_m128d(&zout[2*((size_t)2*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)2*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)2*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)2*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        { const __m512d _cv = z25; _mm256_storeu2_m128d(&zout[2*((size_t)3*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)3*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)3*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)3*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        { const __m512d _cv = z20; _mm256_storeu2_m128d(&zout[2*((size_t)4*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)4*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)4*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)4*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
    }
    if (k + 2 <= count) {  /* ladder: ymm pass, 2 complex */
        const double *twp = tw_re + (k / 4) * (size_t)64 + 2 * (k % 4);
        const __m256d z0 = _mm256_loadu2_m128d(&zin[2*((size_t)0*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)0*Ls + (size_t)k*Gs)]);
        const __m256d z1 = _mm256_loadu2_m128d(&zin[2*((size_t)1*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)1*Ls + (size_t)k*Gs)]);
        const __m256d z3 = _mm256_loadu2_m128d(&zin[2*((size_t)2*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)2*Ls + (size_t)k*Gs)]);
        const __m256d z5 = _mm256_loadu2_m128d(&zin[2*((size_t)3*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)3*Ls + (size_t)k*Gs)]);
        const __m256d z7 = _mm256_loadu2_m128d(&zin[2*((size_t)4*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)4*Ls + (size_t)k*Gs)]);
        const __m256d z2 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[0]), z1, _mm256_mul_pd(_mm256_loadu_pd(&twp[8]), _mm256_permute_pd(z1, 0x5)));
        const __m256d z4 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[16]), z3, _mm256_mul_pd(_mm256_loadu_pd(&twp[24]), _mm256_permute_pd(z3, 0x5)));
        const __m256d z6 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[32]), z5, _mm256_mul_pd(_mm256_loadu_pd(&twp[40]), _mm256_permute_pd(z5, 0x5)));
        const __m256d z13 = _mm256_sub_pd(z4, z6);
        const __m256d z10 = _mm256_add_pd(z4, z6);
        const __m256d z14 = _mm256_xor_pd(_mm256_permute_pd(z13, 0x5), _M_IM_y);
        const __m256d z8 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[48]), z7, _mm256_mul_pd(_mm256_loadu_pd(&twp[56]), _mm256_permute_pd(z7, 0x5)));
        const __m256d z9 = _mm256_add_pd(z2, z8);
        const __m256d z11 = _mm256_sub_pd(z2, z8);
        const __m256d z12 = _mm256_xor_pd(_mm256_permute_pd(z11, 0x5), _M_IM_y);
        const __m256d z17 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494745), z9, z0);
        const __m256d z22 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494734), z9, z0);
        const __m256d z15 = _mm256_add_pd(z0, z9);
        const __m256d z16 = _mm256_add_pd(z15, z10);
        const __m256d z18 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494734), z10, z17);
        const __m256d z19 = _mm256_fmadd_pd(_mm256_set1_pd(0.61803398874989501), z14, z12);
        const __m256d z20 = _mm256_fnmadd_pd(_mm256_set1_pd(0.95105651629515353), z19, z18);
        const __m256d z21 = _mm256_fmadd_pd(_mm256_set1_pd(0.95105651629515353), z19, z18);
        const __m256d z23 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494723), z10, z22);
        const __m256d z24 = _mm256_fnmadd_pd(_mm256_set1_pd(0.6180339887498949), z12, z14);
        const __m256d z25 = _mm256_fmadd_pd(_mm256_set1_pd(0.95105651629515364), z24, z23);
        const __m256d z26 = _mm256_fnmadd_pd(_mm256_set1_pd(0.95105651629515364), z24, z23);
        _mm256_storeu2_m128d(&zout[2*((size_t)0*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)0*OLs + (size_t)k*OGs)], z16);
        _mm256_storeu2_m128d(&zout[2*((size_t)1*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)1*OLs + (size_t)k*OGs)], z21);
        _mm256_storeu2_m128d(&zout[2*((size_t)2*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)2*OLs + (size_t)k*OGs)], z26);
        _mm256_storeu2_m128d(&zout[2*((size_t)3*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)3*OLs + (size_t)k*OGs)], z25);
        _mm256_storeu2_m128d(&zout[2*((size_t)4*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)4*OLs + (size_t)k*OGs)], z20);
        k += 2;
    }
    if (k < count) {  /* ladder: xmm pass, 1 complex */
        const double *twp = tw_re + (k / 4) * (size_t)64 + 2 * (k % 4);
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)0*Ls + (size_t)k*Gs)]);
        const __m128d z1 = _mm_loadu_pd(&zin[2*((size_t)1*Ls + (size_t)k*Gs)]);
        const __m128d z3 = _mm_loadu_pd(&zin[2*((size_t)2*Ls + (size_t)k*Gs)]);
        const __m128d z5 = _mm_loadu_pd(&zin[2*((size_t)3*Ls + (size_t)k*Gs)]);
        const __m128d z7 = _mm_loadu_pd(&zin[2*((size_t)4*Ls + (size_t)k*Gs)]);
        const __m128d z2 = _mm_fmadd_pd(_mm_loadu_pd(&twp[0]), z1, _mm_mul_pd(_mm_loadu_pd(&twp[8]), _mm_permute_pd(z1, 0x1)));
        const __m128d z4 = _mm_fmadd_pd(_mm_loadu_pd(&twp[16]), z3, _mm_mul_pd(_mm_loadu_pd(&twp[24]), _mm_permute_pd(z3, 0x1)));
        const __m128d z6 = _mm_fmadd_pd(_mm_loadu_pd(&twp[32]), z5, _mm_mul_pd(_mm_loadu_pd(&twp[40]), _mm_permute_pd(z5, 0x1)));
        const __m128d z13 = _mm_sub_pd(z4, z6);
        const __m128d z10 = _mm_add_pd(z4, z6);
        const __m128d z14 = _mm_xor_pd(_mm_permute_pd(z13, 0x1), _M_IM_n);
        const __m128d z8 = _mm_fmadd_pd(_mm_loadu_pd(&twp[48]), z7, _mm_mul_pd(_mm_loadu_pd(&twp[56]), _mm_permute_pd(z7, 0x1)));
        const __m128d z9 = _mm_add_pd(z2, z8);
        const __m128d z11 = _mm_sub_pd(z2, z8);
        const __m128d z12 = _mm_xor_pd(_mm_permute_pd(z11, 0x1), _M_IM_n);
        const __m128d z17 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494745), z9, z0);
        const __m128d z22 = _mm_fnmadd_pd(_mm_set1_pd(0.80901699437494734), z9, z0);
        const __m128d z15 = _mm_add_pd(z0, z9);
        const __m128d z16 = _mm_add_pd(z15, z10);
        const __m128d z18 = _mm_fnmadd_pd(_mm_set1_pd(0.80901699437494734), z10, z17);
        const __m128d z19 = _mm_fmadd_pd(_mm_set1_pd(0.61803398874989501), z14, z12);
        const __m128d z20 = _mm_fnmadd_pd(_mm_set1_pd(0.95105651629515353), z19, z18);
        const __m128d z21 = _mm_fmadd_pd(_mm_set1_pd(0.95105651629515353), z19, z18);
        const __m128d z23 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494723), z10, z22);
        const __m128d z24 = _mm_fnmadd_pd(_mm_set1_pd(0.6180339887498949), z12, z14);
        const __m128d z25 = _mm_fmadd_pd(_mm_set1_pd(0.95105651629515364), z24, z23);
        const __m128d z26 = _mm_fnmadd_pd(_mm_set1_pd(0.95105651629515364), z24, z23);
        _mm_storeu_pd(&zout[2*((size_t)0*OLs + (size_t)k*OGs)], z16);
        _mm_storeu_pd(&zout[2*((size_t)1*OLs + (size_t)k*OGs)], z21);
        _mm_storeu_pd(&zout[2*((size_t)2*OLs + (size_t)k*OGs)], z26);
        _mm_storeu_pd(&zout[2*((size_t)3*OLs + (size_t)k*OGs)], z25);
        _mm_storeu_pd(&zout[2*((size_t)4*OLs + (size_t)k*OGs)], z20);
    }
}
