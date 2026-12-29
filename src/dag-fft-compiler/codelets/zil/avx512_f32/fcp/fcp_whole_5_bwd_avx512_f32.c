/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* fcp_whole_5_bwd_avx512_f32 - the transform of 5 points, whole.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   One backward complex DFT of 5 points, not normalized, from in to out, which may be one array.
 *   The values are interleaved, and the buffers need no alignment beyond that of a number.
 *   Every element of the input stands in all lanes of a vector. The elements j and N - j are
 *   added and subtracted first, and each lane adds up one result from them. Result 4 is made of
 *   the two sums of lane 1, with the other sign of the second.
 *   The kernel has the parameters of a plan's executor, so that a plan calls it without anything
 *   in between. It does not read the first two.
 *
 * Figures, the whole transform
 *   register width         256 bits (ymm): 8 floats in a register, 32 registers
 *   arithmetic             10: 6 add/sub, 1 mul, 3 fused multiply-add, 0 sign flips
 *   shuffles               2
 *   loads / stores         0 / 2, and 5 broadcasts of a scalar
 *   values alive at once   5 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_fcp.exe --isa avx512_f32 --kernel fcp_whole_5_bwd_avx512_f32
 */
#include <immintrin.h>
#include <stddef.h>
/* shuffles, those within the 16-byte lanes in the forms that run on two ports */
#define SWAP(a) _mm256_castsi256_ps(_mm256_shuffle_epi32(_mm256_castps_si256(a), 0xB1))
/* the value at p in all four places of the vector */
static inline __attribute__((always_inline)) __m256 every_lane(const char *p)
{
    return _mm256_castsi256_ps(_mm256_broadcastq_epi64(_mm_loadl_epi64((const __m128i *)p)));
}
static const __m256 K_cos1 = { 1.0f, 1.0f, 0.309017f, 0.309017f, -0.809017f, -0.809017f, -0.809017f, -0.809017f };
static const __m256 K_cos2 = { 1.0f, 1.0f, -0.809017f, -0.809017f, 0.309017f, 0.309017f, 0.309017f, 0.309017f };
static const __m256 K_sin1 = { 0.0f, 0.0f, -0.95105652f, 0.95105652f, -0.58778525f, 0.58778525f, 0.58778525f, -0.58778525f };
static const __m256 K_sin2 = { 0.0f, 0.0f, -0.58778525f, 0.58778525f, 0.95105652f, -0.95105652f, -0.95105652f, 0.95105652f };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
int fcp_whole_5_bwd_avx512_f32(const void *plan, int dir, const float *in, float *out)
{
    const char *const x = (const char *)in;
    char *const y = (char *)out;
    (void)plan;
    (void)dir;
    const __m256 v1 = every_lane(x + 8);
    const __m256 v2 = every_lane(x + 32);
    const __m256 v3 = _mm256_add_ps(v1, v2);
    const __m256 v4 = _mm256_sub_ps(v1, v2);
    const __m256 v5 = SWAP(v4);
    const __m256 v6 = every_lane(x + 16);
    const __m256 v7 = every_lane(x + 24);
    const __m256 v8 = _mm256_add_ps(v6, v7);
    const __m256 v9 = _mm256_sub_ps(v6, v7);
    const __m256 v10 = SWAP(v9);
    const __m256 v0 = every_lane(x);
    const __m256 v11 = _mm256_fmadd_ps(K_cos1, v3, v0);
    const __m256 v12 = _mm256_fmadd_ps(K_cos2, v8, v11);
    const __m256 v13 = _mm256_mul_ps(K_sin1, v5);
    const __m256 v14 = _mm256_fmadd_ps(K_sin2, v10, v13);
    const __m256 v15 = _mm256_sub_ps(v12, v14);
    const __m256 v16 = _mm256_add_ps(v12, v14);
    _mm256_storeu_ps((float *)y, v16);
    _mm_storeh_pi((__m64 *)(y + 32), _mm256_castps256_ps128(v15));
    return 0;
}
