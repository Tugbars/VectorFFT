/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix4_z_n1ch_fwd_avx2 - a 4-point forward DFT down the columns of a plane, without twiddles.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` adjacent columns k of a plane whose rows are Ls apart: the forward DFT of
 *   the 4 values zin[2*(l*Ls + k)], l = 0..3. Output p of column k goes to zout[2*(p*OLs + k)].
 *   No twiddle table: tw_re and tw_im are not used. The stage works in place: zout may be zin.
 *   Any count of at least 1. The main loop takes 2 columns for each iteration; what it leaves:
 *   one column at a time in 128-bit vectors.
 *   The stores to the plane leave as two 128-bit halves. On a plane with an odd number of columns
 *   in a row, a 256-bit store of two columns crosses a cache line on every other row; a 128-bit
 *   store of one complex value never does.
 *
 * Figures, one iteration of the main loop: 2 columns
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             8: 6 add/sub, 0 mul, 2 fused multiply-add, 0 sign flips
 *   shuffles               6
 *   loads / stores         4 / 8
 *   values alive at once   5 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 4 --cil-n1c --cil-st128 --isa avx2 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m256d _M_IM = { 0.0, -0.0, 0.0, -0.0 };  /* negate im lanes: x*(-i) */
static const __m128d _M_IM_n = { 0.0, -0.0 };  /* tail twin */
static const __m256d _ZW0_c = { 1, 1, 1, 1 };
static const __m256d _ZW0_s = { -1, 1, -1, 1 };
static const __m128d _ZW1_c = { 1, 1 };
static const __m128d _ZW1_s = { -1, 1 };

__attribute__((target("avx2,fma")))
void radix4_z_n1ch_fwd_avx2(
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
        const __m256d z2 = _mm256_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m256d z3 = _mm256_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m256d z4 = _mm256_sub_pd(z0, z2);
        const __m256d z5 = _mm256_add_pd(z0, z2);
        const __m256d z6 = _mm256_sub_pd(z1, z3);
        const __m256d z7 = _mm256_add_pd(z1, z3);
        const __m256d z8 = _mm256_sub_pd(z5, z7);
        const __m256d z9 = _mm256_add_pd(z5, z7);
        const __m256d z11 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z6, 0x5), z4);
        const __m256d z12 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z6, 0x5), z4);
        _mm_storeu_pd(&zout[2*((size_t)0*OLs + k)], _mm256_castpd256_pd128(z9)); _mm_storeu_pd(&zout[2*((size_t)0*OLs + k)] + 2, _mm256_extractf128_pd(z9, 1));
        _mm_storeu_pd(&zout[2*((size_t)1*OLs + k)], _mm256_castpd256_pd128(z12)); _mm_storeu_pd(&zout[2*((size_t)1*OLs + k)] + 2, _mm256_extractf128_pd(z12, 1));
        _mm_storeu_pd(&zout[2*((size_t)2*OLs + k)], _mm256_castpd256_pd128(z8)); _mm_storeu_pd(&zout[2*((size_t)2*OLs + k)] + 2, _mm256_extractf128_pd(z8, 1));
        _mm_storeu_pd(&zout[2*((size_t)3*OLs + k)], _mm256_castpd256_pd128(z11)); _mm_storeu_pd(&zout[2*((size_t)3*OLs + k)] + 2, _mm256_extractf128_pd(z11, 1));
    }
    /* odd-count tail: same DAG at VEX-128, one complex per iteration */
    for (; k < count; ++k) {
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m128d z1 = _mm_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m128d z2 = _mm_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m128d z3 = _mm_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m128d z4 = _mm_sub_pd(z0, z2);
        const __m128d z5 = _mm_add_pd(z0, z2);
        const __m128d z6 = _mm_sub_pd(z1, z3);
        const __m128d z7 = _mm_add_pd(z1, z3);
        const __m128d z8 = _mm_sub_pd(z5, z7);
        const __m128d z9 = _mm_add_pd(z5, z7);
        const __m128d z11 = _mm_fmadd_pd(_ZW1_s, _mm_permute_pd(z6, 0x1), z4);
        const __m128d z12 = _mm_fnmadd_pd(_ZW1_s, _mm_permute_pd(z6, 0x1), z4);
        _mm_storeu_pd(&zout[2*((size_t)0*OLs + k)], z9);
        _mm_storeu_pd(&zout[2*((size_t)1*OLs + k)], z12);
        _mm_storeu_pd(&zout[2*((size_t)2*OLs + k)], z8);
        _mm_storeu_pd(&zout[2*((size_t)3*OLs + k)], z11);
    }
}
