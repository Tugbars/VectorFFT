/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix4_z_n1t_bwd_avx2_f32 - a 4-point backward DFT on interleaved complex data, stored
 * transposed.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns k: the backward DFT of the 4 values zin[2*(l*Ls + k)], l = 0..3.
 *   Output p of column k goes to zout[2*(k*OLs + p)]. The outputs of one column are adjacent, so
 *   the next pass reads whole columns and no pass transposes. The backward DFT is not normalized.
 *   No twiddle table: tw_re and tw_im are not used.
 *   Any count of at least 1. The main loop takes 4 columns for each iteration; what it leaves:
 *   one column at a time, 64 bits for each leg.
 *   --cil-port 50: 6 of the 12 plain additions and subtractions of the data are written as fused
 *   multiply-adds by 1, fmadd(b, 1, a), which gives the same bits and runs on the multiplier
 *   ports.
 *
 * Figures, one iteration of the main loop: 4 columns
 *   register width         256 bits (ymm): 8 floats in a register, 16 registers
 *   arithmetic             8: 3 add/sub, 0 mul, 5 fused multiply-add, 0 sign flips
 *   shuffles               10
 *   loads / stores         4 / 8
 *   values alive at once   5 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 4 --cil-n1t --cil-port 50 --cil-bwd --isa avx2_f32 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m256 _M_RE = { -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f };  /* negate re lanes: x*(+i) */
static const __m128 _M_RE_n = { -0.0f, 0.0f, -0.0f, 0.0f };  /* 128-bit tail twin (both narrow arms) */
static const __m256 _ZW0_c = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m256 _ZW0_s = { -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f };
static const __m128 _ZW1_c = { 1.0f, 1.0f };
static const __m128 _ZW1_s = { -1.0f, 1.0f };

__attribute__((target("avx2,fma")))
void radix4_z_n1t_bwd_avx2_f32(
    const float * __restrict__ zin,
    const float * __restrict__ zin_unused,
    float       * __restrict__ zout,
    float       * __restrict__ zout_unused,
    const float * tw_re, const float * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im; (void)Gs; (void)OGs; (void)tw_re;
    size_t k = 0;
    for (; k + 4 <= count; k += 4) {
        const __m256 z0 = _mm256_loadu_ps(&zin[2*((size_t)0*Ls + k)]);
        const __m256 z1 = _mm256_loadu_ps(&zin[2*((size_t)1*Ls + k)]);
        const __m256 z2 = _mm256_loadu_ps(&zin[2*((size_t)2*Ls + k)]);
        const __m256 z3 = _mm256_loadu_ps(&zin[2*((size_t)3*Ls + k)]);
        const __m256 z4 = _mm256_fnmadd_ps(z2, _ZW0_c, z0);
        const __m256 z5 = _mm256_add_ps(z0, z2);
        const __m256 z6 = _mm256_fnmadd_ps(z3, _ZW0_c, z1);
        const __m256 z7 = _mm256_add_ps(z1, z3);
        const __m256 z8 = _mm256_fnmadd_ps(z7, _ZW0_c, z5);
        const __m256 z9 = _mm256_add_ps(z5, z7);
        const __m256 z11 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z6, 0xB1), z4);
        const __m256 z12 = _mm256_fmadd_ps(_ZW0_s, _mm256_permute_ps(z6, 0xB1), z4);
        const __m256 z13 = _mm256_castpd_ps(_mm256_unpacklo_pd(_mm256_castps_pd(z9), _mm256_castps_pd(z12)));
        const __m256 z14 = _mm256_castpd_ps(_mm256_unpackhi_pd(_mm256_castps_pd(z9), _mm256_castps_pd(z12)));
        const __m256 z15 = _mm256_castpd_ps(_mm256_unpacklo_pd(_mm256_castps_pd(z8), _mm256_castps_pd(z11)));
        const __m256 z16 = _mm256_castpd_ps(_mm256_unpackhi_pd(_mm256_castps_pd(z8), _mm256_castps_pd(z11)));
        _mm_storeu_ps(&zout[2*((size_t)k*OLs + 0)], _mm256_castps256_ps128(z13));
        _mm_storeu_ps(&zout[2*((size_t)k*OLs + 2)], _mm256_castps256_ps128(z15));
        _mm_storeu_ps(&zout[2*(((size_t)k + 1)*OLs + 0)], _mm256_castps256_ps128(z14));
        _mm_storeu_ps(&zout[2*(((size_t)k + 1)*OLs + 2)], _mm256_castps256_ps128(z16));
        _mm_storeu_ps(&zout[2*(((size_t)k + 2)*OLs + 0)], _mm256_extractf128_ps(z13, 1));
        _mm_storeu_ps(&zout[2*(((size_t)k + 2)*OLs + 2)], _mm256_extractf128_ps(z15, 1));
        _mm_storeu_ps(&zout[2*(((size_t)k + 3)*OLs + 0)], _mm256_extractf128_ps(z14, 1));
        _mm_storeu_ps(&zout[2*(((size_t)k + 3)*OLs + 2)], _mm256_extractf128_ps(z16, 1));
    }
    for (; k < count; ++k) {  /* FP32 tail: the leftover columns one at a time, one complex (64 bits) per leg */
        const __m128 z0 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)0*Ls + k)]));
        const __m128 z1 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)1*Ls + k)]));
        const __m128 z2 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)2*Ls + k)]));
        const __m128 z3 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)3*Ls + k)]));
        const __m128 z4 = _mm_fnmadd_ps(z2, _ZW1_c, z0);
        const __m128 z5 = _mm_add_ps(z0, z2);
        const __m128 z6 = _mm_fnmadd_ps(z3, _ZW1_c, z1);
        const __m128 z7 = _mm_add_ps(z1, z3);
        const __m128 z8 = _mm_fnmadd_ps(z7, _ZW1_c, z5);
        const __m128 z9 = _mm_add_ps(z5, z7);
        const __m128 z11 = _mm_fnmadd_ps(_ZW1_s, _mm_permute_ps(z6, 0xB1), z4);
        const __m128 z12 = _mm_fmadd_ps(_ZW1_s, _mm_permute_ps(z6, 0xB1), z4);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)k*OLs + 0)], z9);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)k*OLs + 1)], z12);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)k*OLs + 2)], z8);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)k*OLs + 3)], z11);
    }
}
