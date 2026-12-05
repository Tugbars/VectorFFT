/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix3_z_rn1_fwd_avx2 - the whole forward transform of 3 real points.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns k: the forward DFT of the 3 real values zin[l*Ls + k], l = 0..2
 *   (real numbers, so no factor 2 in the address). The outputs 0..1 are stored, output p at
 *   zout[2*(p*OLs + k)]: the half of the spectrum that a real input does not repeat. No twiddle
 *   table. With count = 1 the kernel is one whole real transform.
 *   Any count of at least 1. The main loop takes 2 columns for each iteration; what it leaves:
 *   one column at a time in 128-bit vectors.
 *
 * Figures, one iteration of the main loop: 2 columns
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             7: 4 add/sub, 1 mul, 1 fused multiply-add, 1 sign flip
 *   shuffles               1
 *   loads / stores         0 / 2, and 3 broadcasts of a scalar
 *   values alive at once   4 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 3 --cil-rn1 --isa avx2 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m256d _M_IM = { 0.0, -0.0, 0.0, -0.0 };  /* negate im lanes: x*(-i) */
static const __m128d _M_IM_n = { 0.0, -0.0 };  /* tail twin */
static const __m256d _ZW0_c = { 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871 };
static const __m256d _ZW0_s = { -0, 0, -0, 0 };
static const __m128d _ZW1_c = { 0.86602540378443871, 0.86602540378443871 };
static const __m128d _ZW1_s = { -0, 0 };

__attribute__((target("avx2,fma")))
void radix3_z_rn1_fwd_avx2(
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
        const __m256d z0 = _mm256_setr_pd(zin[(size_t)0*Ls + k], 0.0, zin[(size_t)0*Ls + k + 1], 0.0);
        const __m256d z1 = _mm256_setr_pd(zin[(size_t)1*Ls + k], 0.0, zin[(size_t)1*Ls + k + 1], 0.0);
        const __m256d z2 = _mm256_setr_pd(zin[(size_t)2*Ls + k], 0.0, zin[(size_t)2*Ls + k + 1], 0.0);
        const __m256d z4 = _mm256_sub_pd(z1, z2);
        const __m256d z3 = _mm256_add_pd(z1, z2);
        const __m256d z6 = _mm256_add_pd(z0, z3);
        const __m256d z5 = _mm256_xor_pd(_mm256_permute_pd(z4, 0x5), _M_IM);
        const __m256d z7 = _mm256_fnmadd_pd(_mm256_set1_pd(0.49999999999999978), z3, z0);
        const __m256d z8 = _mm256_mul_pd(_ZW0_c, z5);
        const __m256d z10 = _mm256_add_pd(z7, z8);
        _mm256_storeu_pd(&zout[2*((size_t)0*OLs + k)], z6);
        _mm256_storeu_pd(&zout[2*((size_t)1*OLs + k)], z10);
    }
    /* odd-count tail: same DAG at VEX-128, one complex per iteration */
    for (; k < count; ++k) {
        const __m128d z0 = _mm_load_sd(&zin[(size_t)0*Ls + k]);
        const __m128d z1 = _mm_load_sd(&zin[(size_t)1*Ls + k]);
        const __m128d z2 = _mm_load_sd(&zin[(size_t)2*Ls + k]);
        const __m128d z4 = _mm_sub_pd(z1, z2);
        const __m128d z3 = _mm_add_pd(z1, z2);
        const __m128d z6 = _mm_add_pd(z0, z3);
        const __m128d z5 = _mm_xor_pd(_mm_permute_pd(z4, 0x1), _M_IM_n);
        const __m128d z7 = _mm_fnmadd_pd(_mm_set1_pd(0.49999999999999978), z3, z0);
        const __m128d z8 = _mm_mul_pd(_ZW1_c, z5);
        const __m128d z10 = _mm_add_pd(z7, z8);
        _mm_storeu_pd(&zout[2*((size_t)0*OLs + k)], z6);
        _mm_storeu_pd(&zout[2*((size_t)1*OLs + k)], z10);
    }
}
