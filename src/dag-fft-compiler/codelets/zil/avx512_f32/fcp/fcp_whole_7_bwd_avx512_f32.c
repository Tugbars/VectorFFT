/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* fcp_whole_7_bwd_avx512_f32 - the transform of 7 points, whole.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   One backward complex DFT of 7 points, not normalized, from in to out, which may be one array.
 *   The values are interleaved, and the buffers need no alignment beyond that of a number.
 *   Every element of the input stands in all lanes of a vector. The elements j and N - j are
 *   added and subtracted first, and each lane adds up one result from them. The results 4 to 6
 *   are made of the two sums of the lanes 3 to 1, with the other sign of the second.
 *   The kernel has the parameters of a plan's executor, so that a plan calls it without anything
 *   in between. It does not read the first two.
 *
 * Figures, the whole transform
 *   register width         256 bits (ymm): 8 floats in a register, 32 registers
 *   arithmetic             14: 8 add/sub, 1 mul, 5 fused multiply-add, 0 sign flips
 *   shuffles               4
 *   loads / stores         0 / 2, and 7 broadcasts of a scalar
 *   values alive at once   7 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_fcp.exe --isa avx512_f32 --kernel fcp_whole_7_bwd_avx512_f32
 */
#include <immintrin.h>
#include <stddef.h>
/* shuffles, those within the 16-byte lanes in the forms that run on two ports */
#define SWAP(a) _mm256_castsi256_ps(_mm256_shuffle_epi32(_mm256_castps_si256(a), 0xB1))
#define THREE_BACK(a) _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(a), 0x6C))
/* the value at p in all four places of the vector */
static inline __attribute__((always_inline)) __m256 every_lane(const char *p)
{
    return _mm256_castsi256_ps(_mm256_broadcastq_epi64(_mm_loadl_epi64((const __m128i *)p)));
}
static const __m256 K_cos1 = { 1.0f, 1.0f, 0.6234898f, 0.6234898f, -0.22252093f, -0.22252093f, -0.90096887f, -0.90096887f };
static const __m256 K_cos2 = { 1.0f, 1.0f, -0.22252093f, -0.22252093f, -0.90096887f, -0.90096887f, 0.6234898f, 0.6234898f };
static const __m256 K_cos3 = { 1.0f, 1.0f, -0.90096887f, -0.90096887f, 0.6234898f, 0.6234898f, -0.22252093f, -0.22252093f };
static const __m256 K_sin1 = { 0.0f, 0.0f, -0.7818315f, 0.7818315f, -0.9749279f, 0.9749279f, -0.43388374f, 0.43388374f };
static const __m256 K_sin2 = { 0.0f, 0.0f, -0.9749279f, 0.9749279f, 0.43388374f, -0.43388374f, 0.7818315f, -0.7818315f };
static const __m256 K_sin3 = { 0.0f, 0.0f, -0.43388374f, 0.43388374f, 0.7818315f, -0.7818315f, -0.9749279f, 0.9749279f };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
int fcp_whole_7_bwd_avx512_f32(const void *plan, int dir, const float *in, float *out)
{
    const char *const x = (const char *)in;
    char *const y = (char *)out;
    (void)plan;
    (void)dir;
    const __m256 v1 = every_lane(x + 8);
    const __m256 v2 = every_lane(x + 48);
    const __m256 v3 = _mm256_add_ps(v1, v2);
    const __m256 v4 = _mm256_sub_ps(v1, v2);
    const __m256 v5 = SWAP(v4);
    const __m256 v6 = every_lane(x + 16);
    const __m256 v7 = every_lane(x + 40);
    const __m256 v8 = _mm256_add_ps(v6, v7);
    const __m256 v9 = _mm256_sub_ps(v6, v7);
    const __m256 v10 = SWAP(v9);
    const __m256 v11 = every_lane(x + 24);
    const __m256 v12 = every_lane(x + 32);
    const __m256 v13 = _mm256_add_ps(v11, v12);
    const __m256 v14 = _mm256_sub_ps(v11, v12);
    const __m256 v15 = SWAP(v14);
    const __m256 v0 = every_lane(x);
    const __m256 v16 = _mm256_fmadd_ps(K_cos1, v3, v0);
    const __m256 v17 = _mm256_fmadd_ps(K_cos2, v8, v16);
    const __m256 v18 = _mm256_fmadd_ps(K_cos3, v13, v17);
    const __m256 v19 = _mm256_mul_ps(K_sin1, v5);
    const __m256 v20 = _mm256_fmadd_ps(K_sin2, v10, v19);
    const __m256 v21 = _mm256_fmadd_ps(K_sin3, v15, v20);
    const __m256 v22 = _mm256_sub_ps(v18, v21);
    const __m256 v23 = _mm256_add_ps(v18, v21);
    const __m256 v24 = THREE_BACK(v22);
    _mm256_storeu_ps((float *)(y + 24), v24);
    _mm256_storeu_ps((float *)y, v23);
    return 0;
}
