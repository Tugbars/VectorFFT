/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix8_z_n1t_bwd_avx2_f32 - an 8-point backward DFT on interleaved complex data, stored
 * transposed.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns k: the backward DFT of the 8 values zin[2*(l*Ls + k)], l = 0..7.
 *   Output p of column k goes to zout[2*(k*OLs + p)]. The outputs of one column are adjacent, so
 *   the next pass reads whole columns and no pass transposes. The backward DFT is not normalized.
 *   No twiddle table: tw_re and tw_im are not used.
 *   Any count of at least 1. The main loop takes 4 columns for each iteration; what it leaves:
 *   one column at a time, 64 bits for each leg.
 *   --cil-port 50: 16 of the 30 plain additions and subtractions of the data are written as fused
 *   multiply-adds by 1, fmadd(b, 1, a), which gives the same bits and runs on the multiplier
 *   ports.
 *
 * Figures, one iteration of the main loop: 4 columns
 *   register width         256 bits (ymm): 8 floats in a register, 16 registers
 *   arithmetic             27: 7 add/sub, 0 mul, 19 fused multiply-add, 1 sign flip
 *   shuffles               24
 *   loads / stores         8 / 16
 *   values alive at once   10 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 8 --cil-n1t --cil-port 50 --cil-bwd --isa avx2_f32 --uarch raptor_lake_avx2 --emit-c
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
void radix8_z_n1t_bwd_avx2_f32(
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
        const __m256 z4 = _mm256_loadu_ps(&zin[2*((size_t)4*Ls + k)]);
        const __m256 z5 = _mm256_loadu_ps(&zin[2*((size_t)5*Ls + k)]);
        const __m256 z6 = _mm256_loadu_ps(&zin[2*((size_t)6*Ls + k)]);
        const __m256 z7 = _mm256_loadu_ps(&zin[2*((size_t)7*Ls + k)]);
        const __m256 z8 = _mm256_fnmadd_ps(z4, _ZW0_c, z0);
        const __m256 z9 = _mm256_add_ps(z0, z4);
        const __m256 z17 = _mm256_fnmadd_ps(z5, _ZW0_c, z1);
        const __m256 z18 = _mm256_add_ps(z1, z5);
        const __m256 z10 = _mm256_fnmadd_ps(z6, _ZW0_c, z2);
        const __m256 z11 = _mm256_add_ps(z2, z6);
        const __m256 z12 = _mm256_fnmadd_ps(z11, _ZW0_c, z9);
        const __m256 z13 = _mm256_add_ps(z9, z11);
        const __m256 z15 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z10, 0xB1), z8);
        const __m256 z16 = _mm256_fmadd_ps(_ZW0_s, _mm256_permute_ps(z10, 0xB1), z8);
        const __m256 z19 = _mm256_fnmadd_ps(z7, _ZW0_c, z3);
        const __m256 z20 = _mm256_add_ps(z3, z7);
        const __m256 z24 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z19, 0xB1), z17);
        const __m256 z25 = _mm256_fmadd_ps(_ZW0_s, _mm256_permute_ps(z19, 0xB1), z17);
        const __m256 z21 = _mm256_fnmadd_ps(z20, _ZW0_c, z18);
        const __m256 z35 = _mm256_xor_ps(_mm256_permute_ps(z24, 0xB1), _M_RE);
        const __m256 z22 = _mm256_add_ps(z18, z20);
        const __m256 z26 = _mm256_fnmadd_ps(z22, _ZW0_c, z13);
        const __m256 z27 = _mm256_add_ps(z13, z22);
        const __m256 z33 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z21, 0xB1), z12);
        const __m256 z34 = _mm256_fmadd_ps(_ZW0_s, _mm256_permute_ps(z21, 0xB1), z12);
        const __m256 z29 = _mm256_fmadd_ps(_ZW0_s, _mm256_permute_ps(z25, 0xB1), z25);
        const __m256 z30 = _mm256_fnmadd_ps(_mm256_set1_ps(0.707106769f), z29, z16);
        const __m256 z31 = _mm256_fmadd_ps(_mm256_set1_ps(0.707106769f), z29, z16);
        const __m256 z36 = _mm256_fnmadd_ps(z24, _ZW0_c, z35);
        const __m256 z37 = _mm256_fnmadd_ps(_mm256_set1_ps(0.707106769f), z36, z15);
        const __m256 z38 = _mm256_fmadd_ps(_mm256_set1_ps(0.707106769f), z36, z15);
        const __m256 z39 = _mm256_castpd_ps(_mm256_unpacklo_pd(_mm256_castps_pd(z27), _mm256_castps_pd(z31)));
        const __m256 z40 = _mm256_castpd_ps(_mm256_unpackhi_pd(_mm256_castps_pd(z27), _mm256_castps_pd(z31)));
        const __m256 z41 = _mm256_castpd_ps(_mm256_unpacklo_pd(_mm256_castps_pd(z34), _mm256_castps_pd(z38)));
        const __m256 z42 = _mm256_castpd_ps(_mm256_unpackhi_pd(_mm256_castps_pd(z34), _mm256_castps_pd(z38)));
        _mm_storeu_ps(&zout[2*((size_t)k*OLs + 0)], _mm256_castps256_ps128(z39));
        _mm_storeu_ps(&zout[2*((size_t)k*OLs + 2)], _mm256_castps256_ps128(z41));
        _mm_storeu_ps(&zout[2*(((size_t)k + 1)*OLs + 0)], _mm256_castps256_ps128(z40));
        _mm_storeu_ps(&zout[2*(((size_t)k + 1)*OLs + 2)], _mm256_castps256_ps128(z42));
        _mm_storeu_ps(&zout[2*(((size_t)k + 2)*OLs + 0)], _mm256_extractf128_ps(z39, 1));
        _mm_storeu_ps(&zout[2*(((size_t)k + 2)*OLs + 2)], _mm256_extractf128_ps(z41, 1));
        _mm_storeu_ps(&zout[2*(((size_t)k + 3)*OLs + 0)], _mm256_extractf128_ps(z40, 1));
        _mm_storeu_ps(&zout[2*(((size_t)k + 3)*OLs + 2)], _mm256_extractf128_ps(z42, 1));
        const __m256 z43 = _mm256_castpd_ps(_mm256_unpacklo_pd(_mm256_castps_pd(z26), _mm256_castps_pd(z30)));
        const __m256 z44 = _mm256_castpd_ps(_mm256_unpackhi_pd(_mm256_castps_pd(z26), _mm256_castps_pd(z30)));
        const __m256 z45 = _mm256_castpd_ps(_mm256_unpacklo_pd(_mm256_castps_pd(z33), _mm256_castps_pd(z37)));
        const __m256 z46 = _mm256_castpd_ps(_mm256_unpackhi_pd(_mm256_castps_pd(z33), _mm256_castps_pd(z37)));
        _mm_storeu_ps(&zout[2*((size_t)k*OLs + 4)], _mm256_castps256_ps128(z43));
        _mm_storeu_ps(&zout[2*((size_t)k*OLs + 6)], _mm256_castps256_ps128(z45));
        _mm_storeu_ps(&zout[2*(((size_t)k + 1)*OLs + 4)], _mm256_castps256_ps128(z44));
        _mm_storeu_ps(&zout[2*(((size_t)k + 1)*OLs + 6)], _mm256_castps256_ps128(z46));
        _mm_storeu_ps(&zout[2*(((size_t)k + 2)*OLs + 4)], _mm256_extractf128_ps(z43, 1));
        _mm_storeu_ps(&zout[2*(((size_t)k + 2)*OLs + 6)], _mm256_extractf128_ps(z45, 1));
        _mm_storeu_ps(&zout[2*(((size_t)k + 3)*OLs + 4)], _mm256_extractf128_ps(z44, 1));
        _mm_storeu_ps(&zout[2*(((size_t)k + 3)*OLs + 6)], _mm256_extractf128_ps(z46, 1));
    }
    for (; k < count; ++k) {  /* FP32 tail: the leftover columns one at a time, one complex (64 bits) per leg */
        const __m128 z0 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)0*Ls + k)]));
        const __m128 z1 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)1*Ls + k)]));
        const __m128 z2 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)2*Ls + k)]));
        const __m128 z3 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)3*Ls + k)]));
        const __m128 z4 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)4*Ls + k)]));
        const __m128 z5 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)5*Ls + k)]));
        const __m128 z6 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)6*Ls + k)]));
        const __m128 z7 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)7*Ls + k)]));
        const __m128 z8 = _mm_fnmadd_ps(z4, _ZW1_c, z0);
        const __m128 z9 = _mm_add_ps(z0, z4);
        const __m128 z17 = _mm_fnmadd_ps(z5, _ZW1_c, z1);
        const __m128 z18 = _mm_add_ps(z1, z5);
        const __m128 z10 = _mm_fnmadd_ps(z6, _ZW1_c, z2);
        const __m128 z11 = _mm_add_ps(z2, z6);
        const __m128 z12 = _mm_fnmadd_ps(z11, _ZW1_c, z9);
        const __m128 z13 = _mm_add_ps(z9, z11);
        const __m128 z15 = _mm_fnmadd_ps(_ZW1_s, _mm_permute_ps(z10, 0xB1), z8);
        const __m128 z16 = _mm_fmadd_ps(_ZW1_s, _mm_permute_ps(z10, 0xB1), z8);
        const __m128 z19 = _mm_fnmadd_ps(z7, _ZW1_c, z3);
        const __m128 z20 = _mm_add_ps(z3, z7);
        const __m128 z24 = _mm_fnmadd_ps(_ZW1_s, _mm_permute_ps(z19, 0xB1), z17);
        const __m128 z25 = _mm_fmadd_ps(_ZW1_s, _mm_permute_ps(z19, 0xB1), z17);
        const __m128 z21 = _mm_fnmadd_ps(z20, _ZW1_c, z18);
        const __m128 z35 = _mm_xor_ps(_mm_permute_ps(z24, 0xB1), _M_RE_n);
        const __m128 z22 = _mm_add_ps(z18, z20);
        const __m128 z26 = _mm_fnmadd_ps(z22, _ZW1_c, z13);
        const __m128 z27 = _mm_add_ps(z13, z22);
        const __m128 z33 = _mm_fnmadd_ps(_ZW1_s, _mm_permute_ps(z21, 0xB1), z12);
        const __m128 z34 = _mm_fmadd_ps(_ZW1_s, _mm_permute_ps(z21, 0xB1), z12);
        const __m128 z29 = _mm_fmadd_ps(_ZW1_s, _mm_permute_ps(z25, 0xB1), z25);
        const __m128 z30 = _mm_fnmadd_ps(_mm_set1_ps(0.707106769f), z29, z16);
        const __m128 z31 = _mm_fmadd_ps(_mm_set1_ps(0.707106769f), z29, z16);
        const __m128 z36 = _mm_fnmadd_ps(z24, _ZW1_c, z35);
        const __m128 z37 = _mm_fnmadd_ps(_mm_set1_ps(0.707106769f), z36, z15);
        const __m128 z38 = _mm_fmadd_ps(_mm_set1_ps(0.707106769f), z36, z15);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)k*OLs + 0)], z27);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)k*OLs + 1)], z31);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)k*OLs + 2)], z34);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)k*OLs + 3)], z38);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)k*OLs + 4)], z26);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)k*OLs + 5)], z30);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)k*OLs + 6)], z33);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)k*OLs + 7)], z37);
    }
}
