/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix3_z_rn1_bwd_avx2 - the whole backward transform to 3 real points.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns k: the backward DFT that gives 3 real values. Its input is the
 *   half spectrum, bin p at zin[2*(p*Ls + k)] for p = 0..1; a bin above 1 is the conjugate of its
 *   mirror. The real output l goes to zout[l*OLs + k], l = 0..2. Not normalized. No twiddle
 *   table. With count = 1 the kernel is one whole real transform.
 *   Any count of at least 1. The main loop takes 2 columns for each iteration; what it leaves:
 *   one column at a time in 128-bit vectors.
 *
 * Figures, one iteration of the main loop: 2 columns
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             9: 5 add/sub, 1 mul, 1 fused multiply-add, 2 sign flips
 *   shuffles               4
 *   loads / stores         3 / 6
 *   values alive at once   4 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 3 --cil-rn1 --cil-bwd --isa avx2 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m256d _M_RE = { -0.0, 0.0, -0.0, 0.0 };  /* negate re lanes: x*(+i) */
static const __m128d _M_RE_n = { -0.0, 0.0 };  /* tail twin */
static const __m256d _ZW0_c = { 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871 };
static const __m256d _ZW0_s = { -0, 0, -0, 0 };
static const __m128d _ZW1_c = { 0.86602540378443871, 0.86602540378443871 };
static const __m128d _ZW1_s = { -0, 0 };

__attribute__((target("avx2,fma")))
void radix3_z_rn1_bwd_avx2(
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
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m256d z2 = _mm256_xor_pd(_mm256_loadu_pd(&zin[2*((size_t)1*Ls + k)]), _mm256_setr_pd(0.0, -0.0, 0.0, -0.0));
        const __m256d z4 = _mm256_sub_pd(z1, z2);
        const __m256d z3 = _mm256_add_pd(z1, z2);
        const __m256d z6 = _mm256_add_pd(z0, z3);
        const __m256d z5 = _mm256_xor_pd(_mm256_permute_pd(z4, 0x5), _M_RE);
        const __m256d z7 = _mm256_fnmadd_pd(_mm256_set1_pd(0.49999999999999978), z3, z0);
        const __m256d z8 = _mm256_mul_pd(_ZW0_c, z5);
        const __m256d z9 = _mm256_sub_pd(z7, z8);
        const __m256d z10 = _mm256_add_pd(z7, z8);
        _mm_store_sd(&zout[(size_t)0*OLs + k], _mm256_castpd256_pd128(z6)); _mm_store_sd(&zout[(size_t)0*OLs + k + 1], _mm256_extractf128_pd(z6, 1));
        _mm_store_sd(&zout[(size_t)1*OLs + k], _mm256_castpd256_pd128(z10)); _mm_store_sd(&zout[(size_t)1*OLs + k + 1], _mm256_extractf128_pd(z10, 1));
        _mm_store_sd(&zout[(size_t)2*OLs + k], _mm256_castpd256_pd128(z9)); _mm_store_sd(&zout[(size_t)2*OLs + k + 1], _mm256_extractf128_pd(z9, 1));
    }
    /* odd-count tail: same DAG at VEX-128, one complex per iteration */
    for (; k < count; ++k) {
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m128d z1 = _mm_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m128d z2 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)1*Ls + k)]), _mm_setr_pd(0.0, -0.0));
        const __m128d z4 = _mm_sub_pd(z1, z2);
        const __m128d z3 = _mm_add_pd(z1, z2);
        const __m128d z6 = _mm_add_pd(z0, z3);
        const __m128d z5 = _mm_xor_pd(_mm_permute_pd(z4, 0x1), _M_RE_n);
        const __m128d z7 = _mm_fnmadd_pd(_mm_set1_pd(0.49999999999999978), z3, z0);
        const __m128d z8 = _mm_mul_pd(_ZW1_c, z5);
        const __m128d z9 = _mm_sub_pd(z7, z8);
        const __m128d z10 = _mm_add_pd(z7, z8);
        _mm_store_sd(&zout[(size_t)0*OLs + k], z6);
        _mm_store_sd(&zout[(size_t)1*OLs + k], z10);
        _mm_store_sd(&zout[(size_t)2*OLs + k], z9);
    }
}
