/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* fcp_whole_3_bwd_avx512_f32 - the transform of 3 points, whole.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   One backward complex DFT of 3 points, not normalized, from in to out, which may be one array.
 *   The values are interleaved, and the buffers need no alignment beyond that of a number.
 *   Every element of the input stands in all lanes of a vector. The elements j and N - j are
 *   added and subtracted first, and each lane adds up one result from them.
 *   The kernel has the parameters of a plan's executor, so that a plan calls it without anything
 *   in between. It does not read the first two.
 *
 * Figures, the whole transform
 *   register width         256 bits (ymm): 8 floats in a register, 32 registers
 *   arithmetic             4: 2 add/sub, 0 mul, 2 fused multiply-add, 0 sign flips
 *   shuffles               1
 *   loads / stores         0 / 1, and 3 broadcasts of a scalar
 *   values alive at once   3 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_fcp.exe --isa avx512_f32 --kernel fcp_whole_3_bwd_avx512_f32
 */
#include <immintrin.h>
#include <stddef.h>
/* shuffles, those within the 16-byte lanes in the forms that run on two ports */
#define SWAP(a) _mm256_castsi256_ps(_mm256_shuffle_epi32(_mm256_castps_si256(a), 0xB1))
/* the first n values of v to p, n = 1, 2 or 3; nothing behind them is written */
static inline __attribute__((always_inline)) void store_first(float *p, __m256 v, int n)
{
    const __m128 low = _mm256_castps256_ps128(v);
    if (n == 1) { _mm_storel_pi((__m64 *)p, low); return; }
    _mm_storeu_ps(p, low);
    if (n == 3) _mm_storel_pi((__m64 *)(p + 4), _mm256_extractf128_ps(v, 1));
}
/* the value at p in all four places of the vector */
static inline __attribute__((always_inline)) __m256 every_lane(const char *p)
{
    return _mm256_castsi256_ps(_mm256_broadcastq_epi64(_mm_loadl_epi64((const __m128i *)p)));
}
static const __m256 K_cos1 = { 1.0f, 1.0f, -0.5f, -0.5f, -0.5f, -0.5f, 1.0f, 1.0f };
static const __m256 K_sin1 = { 0.0f, 0.0f, -0.8660254f, 0.8660254f, 0.8660254f, -0.8660254f, 0.0f, 0.0f };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
int fcp_whole_3_bwd_avx512_f32(const void *plan, int dir, const float *in, float *out)
{
    const char *const x = (const char *)in;
    char *const y = (char *)out;
    (void)plan;
    (void)dir;
    const __m256 v1 = every_lane(x + 8);
    const __m256 v2 = every_lane(x + 16);
    const __m256 v3 = _mm256_add_ps(v1, v2);
    const __m256 v4 = _mm256_sub_ps(v1, v2);
    const __m256 v5 = SWAP(v4);
    const __m256 v0 = every_lane(x);
    const __m256 v6 = _mm256_fmadd_ps(K_cos1, v3, v0);
    const __m256 v7 = _mm256_fmadd_ps(K_sin1, v5, v6);
    store_first((float *)y, v7, 3);
    return 0;
}
