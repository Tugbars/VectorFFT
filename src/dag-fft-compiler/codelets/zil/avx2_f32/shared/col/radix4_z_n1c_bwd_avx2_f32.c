/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix4_z_n1c_bwd_avx2_f32 - a 4-point backward DFT down the columns of a plane, without
 * twiddles.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` adjacent columns k of a plane whose rows are Ls apart: the backward DFT
 *   of the 4 values zin[2*(l*Ls + k)], l = 0..3. Output p of column k goes to
 *   zout[2*(p*OLs + k)]. The backward DFT is not normalized. No twiddle table: tw_re and tw_im
 *   are not used. The stage works in place: zout may be zin.
 *   Any count of at least 1. The main loop takes 4 columns for each iteration; what it leaves:
 *   two columns in one 128-bit pass, and then one in a 64-bit pass.
 *
 * Figures, one iteration of the main loop: 4 columns
 *   register width         256 bits (ymm): 8 floats in a register, 16 registers
 *   arithmetic             8: 6 add/sub, 0 mul, 2 fused multiply-add, 0 sign flips
 *   shuffles               2
 *   loads / stores         4 / 4
 *   values alive at once   5 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 4 --cil-n1c --cil-bwd --isa avx2_f32 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m256 _M_RE = { -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f };  /* negate re lanes: x*(+i) */
static const __m128 _M_RE_n = { -0.0f, 0.0f, -0.0f, 0.0f };  /* 128-bit tail twin (both narrow arms) */
static const __m256 _ZW0_c = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m256 _ZW0_s = { -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f };
static const __m128 _ZW1_c = { 1.0f, 1.0f, 1.0f, 1.0f };
static const __m128 _ZW1_s = { -1.0f, 1.0f, -1.0f, 1.0f };
static const __m128 _ZW2_c = { 1.0f, 1.0f };
static const __m128 _ZW2_s = { -1.0f, 1.0f };

__attribute__((target("avx2,fma")))
void radix4_z_n1c_bwd_avx2_f32(
    const float *            zin,
    const float *            zin_unused,
    float       *            zout,
    float       *            zout_unused,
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
        const __m256 z4 = _mm256_sub_ps(z0, z2);
        const __m256 z5 = _mm256_add_ps(z0, z2);
        const __m256 z6 = _mm256_sub_ps(z1, z3);
        const __m256 z7 = _mm256_add_ps(z1, z3);
        const __m256 z8 = _mm256_sub_ps(z5, z7);
        const __m256 z9 = _mm256_add_ps(z5, z7);
        const __m256 z11 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z6, 0xB1), z4);
        const __m256 z12 = _mm256_fmadd_ps(_ZW0_s, _mm256_permute_ps(z6, 0xB1), z4);
        _mm256_storeu_ps(&zout[2*((size_t)0*OLs + k)], z9);
        _mm256_storeu_ps(&zout[2*((size_t)1*OLs + k)], z12);
        _mm256_storeu_ps(&zout[2*((size_t)2*OLs + k)], z8);
        _mm256_storeu_ps(&zout[2*((size_t)3*OLs + k)], z11);
    }
    if (k + 2 <= count) {  /* FP32 tail: one 128-bit pass, 2 complex */
        const __m128 z0 = _mm_loadu_ps(&zin[2*((size_t)0*Ls + k)]);
        const __m128 z1 = _mm_loadu_ps(&zin[2*((size_t)1*Ls + k)]);
        const __m128 z2 = _mm_loadu_ps(&zin[2*((size_t)2*Ls + k)]);
        const __m128 z3 = _mm_loadu_ps(&zin[2*((size_t)3*Ls + k)]);
        const __m128 z4 = _mm_sub_ps(z0, z2);
        const __m128 z5 = _mm_add_ps(z0, z2);
        const __m128 z6 = _mm_sub_ps(z1, z3);
        const __m128 z7 = _mm_add_ps(z1, z3);
        const __m128 z8 = _mm_sub_ps(z5, z7);
        const __m128 z9 = _mm_add_ps(z5, z7);
        const __m128 z11 = _mm_fnmadd_ps(_ZW1_s, _mm_permute_ps(z6, 0xB1), z4);
        const __m128 z12 = _mm_fmadd_ps(_ZW1_s, _mm_permute_ps(z6, 0xB1), z4);
        _mm_storeu_ps(&zout[2*((size_t)0*OLs + k)], z9);
        _mm_storeu_ps(&zout[2*((size_t)1*OLs + k)], z12);
        _mm_storeu_ps(&zout[2*((size_t)2*OLs + k)], z8);
        _mm_storeu_ps(&zout[2*((size_t)3*OLs + k)], z11);
        k += 2;
    }
    if (k < count) {  /* FP32 tail: one 64-bit pass, the last complex */
        const __m128 z0 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)0*Ls + k)]));
        const __m128 z1 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)1*Ls + k)]));
        const __m128 z2 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)2*Ls + k)]));
        const __m128 z3 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)3*Ls + k)]));
        const __m128 z4 = _mm_sub_ps(z0, z2);
        const __m128 z5 = _mm_add_ps(z0, z2);
        const __m128 z6 = _mm_sub_ps(z1, z3);
        const __m128 z7 = _mm_add_ps(z1, z3);
        const __m128 z8 = _mm_sub_ps(z5, z7);
        const __m128 z9 = _mm_add_ps(z5, z7);
        const __m128 z11 = _mm_fnmadd_ps(_ZW2_s, _mm_permute_ps(z6, 0xB1), z4);
        const __m128 z12 = _mm_fmadd_ps(_ZW2_s, _mm_permute_ps(z6, 0xB1), z4);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)0*OLs + k)], z9);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)1*OLs + k)], z12);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)2*OLs + k)], z8);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)3*OLs + k)], z11);
    }
}
