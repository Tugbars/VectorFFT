/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix4_z_t2cs_fwd_avx512 - a 4-point forward DFT with twiddles, on columns that stand a stride
 * apart.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns k: leg l, for l = 1..3, is multiplied by its twiddle, and then
 *   the forward DFT of the 4 legs zin[2*(l*Ls + k*Gs)] is taken. Output p of column k goes to
 *   zout[2*(p*OLs + k*OGs)]. A column is one block of a stage of the flat chain: the columns
 *   stand Gs apart in the input and OGs apart in the output. zout may be zin: an iteration loads
 *   all its inputs before it stores.
 *   tw_re is a stream of twiddle records, one set for each group of 4 columns: for each leg 1..3
 *   one record of 16 values, the cosines of the columns, each twice, and then their sines with
 *   alternating sign, [c c ..][-s +s ..]. A set is 48 values, and the kernel reads the set of its
 *   group of columns. A twiddle costs one fused multiply-add and one swap of the real and the
 *   imaginary parts. tw_im is not used.
 *   Any count of at least 1. The main loop takes 4 columns for each iteration; what it leaves:
 *   two columns in one 256-bit pass, and then one in a 128-bit pass.
 *
 * Figures, one iteration of the main loop: 4 columns
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             14: 6 add/sub, 3 mul, 5 fused multiply-add, 0 sign flips
 *   shuffles               13
 *   loads / stores         14 / 8
 *   values alive at once   5 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 4 --cil-t2cs --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m512d _M_IM = { 0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0 };  /* negate im lanes: x*(-i) */
static const __m128d _M_IM_n = { 0.0, -0.0 };  /* tail twin */
static const __m256d _M_IM_y = { 0.0, -0.0, 0.0, -0.0 };  /* ymm tail twin */
static const __m512d _ZW0_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW0_s = { -1, 1, -1, 1, -1, 1, -1, 1 };
static const __m256d _ZW1_c = { 1, 1, 1, 1 };
static const __m256d _ZW1_s = { -1, 1, -1, 1 };
static const __m128d _ZW2_c = { 1, 1 };
static const __m128d _ZW2_s = { -1, 1 };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix4_z_t2cs_fwd_avx512(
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
        const double *twp = tw_re + (k / 4) * (size_t)48;
        const __m512d z0 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(&zin[2*((size_t)0*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)0*Ls + (size_t)k*Gs)])), _mm256_loadu2_m128d(&zin[2*((size_t)0*Ls + ((size_t)k + 3)*Gs)], &zin[2*((size_t)0*Ls + ((size_t)k + 2)*Gs)]), 1);
        const __m512d z1 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(&zin[2*((size_t)1*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)1*Ls + (size_t)k*Gs)])), _mm256_loadu2_m128d(&zin[2*((size_t)1*Ls + ((size_t)k + 3)*Gs)], &zin[2*((size_t)1*Ls + ((size_t)k + 2)*Gs)]), 1);
        const __m512d z3 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(&zin[2*((size_t)2*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)2*Ls + (size_t)k*Gs)])), _mm256_loadu2_m128d(&zin[2*((size_t)2*Ls + ((size_t)k + 3)*Gs)], &zin[2*((size_t)2*Ls + ((size_t)k + 2)*Gs)]), 1);
        const __m512d z5 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(&zin[2*((size_t)3*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)3*Ls + (size_t)k*Gs)])), _mm256_loadu2_m128d(&zin[2*((size_t)3*Ls + ((size_t)k + 3)*Gs)], &zin[2*((size_t)3*Ls + ((size_t)k + 2)*Gs)]), 1);
        const __m512d z2 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[0]), z1, _mm512_mul_pd(_mm512_loadu_pd(&twp[8]), _mm512_permute_pd(z1, 0x55)));
        const __m512d z4 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[16]), z3, _mm512_mul_pd(_mm512_loadu_pd(&twp[24]), _mm512_permute_pd(z3, 0x55)));
        const __m512d z7 = _mm512_sub_pd(z0, z4);
        const __m512d z8 = _mm512_add_pd(z0, z4);
        const __m512d z6 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[32]), z5, _mm512_mul_pd(_mm512_loadu_pd(&twp[40]), _mm512_permute_pd(z5, 0x55)));
        const __m512d z9 = _mm512_sub_pd(z2, z6);
        const __m512d z10 = _mm512_add_pd(z2, z6);
        const __m512d z11 = _mm512_sub_pd(z8, z10);
        const __m512d z12 = _mm512_add_pd(z8, z10);
        const __m512d z14 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z9, 0x55), z7);
        const __m512d z15 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z9, 0x55), z7);
        { const __m512d _cv = z12; _mm256_storeu2_m128d(&zout[2*((size_t)0*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)0*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)0*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)0*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        { const __m512d _cv = z15; _mm256_storeu2_m128d(&zout[2*((size_t)1*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)1*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)1*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)1*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        { const __m512d _cv = z11; _mm256_storeu2_m128d(&zout[2*((size_t)2*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)2*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)2*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)2*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        { const __m512d _cv = z14; _mm256_storeu2_m128d(&zout[2*((size_t)3*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)3*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)3*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)3*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
    }
    if (k + 2 <= count) {  /* ladder: ymm pass, 2 complex */
        const double *twp = tw_re + (k / 4) * (size_t)48 + 2 * (k % 4);
        const __m256d z0 = _mm256_loadu2_m128d(&zin[2*((size_t)0*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)0*Ls + (size_t)k*Gs)]);
        const __m256d z1 = _mm256_loadu2_m128d(&zin[2*((size_t)1*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)1*Ls + (size_t)k*Gs)]);
        const __m256d z3 = _mm256_loadu2_m128d(&zin[2*((size_t)2*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)2*Ls + (size_t)k*Gs)]);
        const __m256d z5 = _mm256_loadu2_m128d(&zin[2*((size_t)3*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)3*Ls + (size_t)k*Gs)]);
        const __m256d z2 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[0]), z1, _mm256_mul_pd(_mm256_loadu_pd(&twp[8]), _mm256_permute_pd(z1, 0x5)));
        const __m256d z4 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[16]), z3, _mm256_mul_pd(_mm256_loadu_pd(&twp[24]), _mm256_permute_pd(z3, 0x5)));
        const __m256d z7 = _mm256_sub_pd(z0, z4);
        const __m256d z8 = _mm256_add_pd(z0, z4);
        const __m256d z6 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[32]), z5, _mm256_mul_pd(_mm256_loadu_pd(&twp[40]), _mm256_permute_pd(z5, 0x5)));
        const __m256d z9 = _mm256_sub_pd(z2, z6);
        const __m256d z10 = _mm256_add_pd(z2, z6);
        const __m256d z11 = _mm256_sub_pd(z8, z10);
        const __m256d z12 = _mm256_add_pd(z8, z10);
        const __m256d z14 = _mm256_fmadd_pd(_ZW1_s, _mm256_permute_pd(z9, 0x5), z7);
        const __m256d z15 = _mm256_fnmadd_pd(_ZW1_s, _mm256_permute_pd(z9, 0x5), z7);
        _mm256_storeu2_m128d(&zout[2*((size_t)0*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)0*OLs + (size_t)k*OGs)], z12);
        _mm256_storeu2_m128d(&zout[2*((size_t)1*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)1*OLs + (size_t)k*OGs)], z15);
        _mm256_storeu2_m128d(&zout[2*((size_t)2*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)2*OLs + (size_t)k*OGs)], z11);
        _mm256_storeu2_m128d(&zout[2*((size_t)3*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)3*OLs + (size_t)k*OGs)], z14);
        k += 2;
    }
    if (k < count) {  /* ladder: xmm pass, 1 complex */
        const double *twp = tw_re + (k / 4) * (size_t)48 + 2 * (k % 4);
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)0*Ls + (size_t)k*Gs)]);
        const __m128d z1 = _mm_loadu_pd(&zin[2*((size_t)1*Ls + (size_t)k*Gs)]);
        const __m128d z3 = _mm_loadu_pd(&zin[2*((size_t)2*Ls + (size_t)k*Gs)]);
        const __m128d z5 = _mm_loadu_pd(&zin[2*((size_t)3*Ls + (size_t)k*Gs)]);
        const __m128d z2 = _mm_fmadd_pd(_mm_loadu_pd(&twp[0]), z1, _mm_mul_pd(_mm_loadu_pd(&twp[8]), _mm_permute_pd(z1, 0x1)));
        const __m128d z4 = _mm_fmadd_pd(_mm_loadu_pd(&twp[16]), z3, _mm_mul_pd(_mm_loadu_pd(&twp[24]), _mm_permute_pd(z3, 0x1)));
        const __m128d z7 = _mm_sub_pd(z0, z4);
        const __m128d z8 = _mm_add_pd(z0, z4);
        const __m128d z6 = _mm_fmadd_pd(_mm_loadu_pd(&twp[32]), z5, _mm_mul_pd(_mm_loadu_pd(&twp[40]), _mm_permute_pd(z5, 0x1)));
        const __m128d z9 = _mm_sub_pd(z2, z6);
        const __m128d z10 = _mm_add_pd(z2, z6);
        const __m128d z11 = _mm_sub_pd(z8, z10);
        const __m128d z12 = _mm_add_pd(z8, z10);
        const __m128d z14 = _mm_fmadd_pd(_ZW2_s, _mm_permute_pd(z9, 0x1), z7);
        const __m128d z15 = _mm_fnmadd_pd(_ZW2_s, _mm_permute_pd(z9, 0x1), z7);
        _mm_storeu_pd(&zout[2*((size_t)0*OLs + (size_t)k*OGs)], z12);
        _mm_storeu_pd(&zout[2*((size_t)1*OLs + (size_t)k*OGs)], z15);
        _mm_storeu_pd(&zout[2*((size_t)2*OLs + (size_t)k*OGs)], z11);
        _mm_storeu_pd(&zout[2*((size_t)3*OLs + (size_t)k*OGs)], z14);
    }
}
