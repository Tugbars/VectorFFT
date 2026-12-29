/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* fcp_whole_6_bwd_avx512_f32 - the transform of 6 points, whole.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   One backward complex DFT of 6 points, not normalized, from in to out, which may be one array.
 *   The values are interleaved, and the buffers need no alignment beyond that of a number.
 *   The transform is one of 2 x 3 points: transforms of 2 points over the 3 columns, then
 *   butterflies of radix 3 under the twiddles of 4 rows, or of the rows that are left. The
 *   columns are taken in signed digits, so the legs j and -j of these butterflies have conjugate
 *   twiddles, and the constants hold the products of the twiddles and the butterfly.
 *   The kernel has the parameters of a plan's executor, so that a plan calls it without anything
 *   in between. It does not read the first two.
 *
 * Figures, the whole transform
 *   register width         256 bits (ymm): 8 floats in a register, 32 registers
 *   arithmetic             10: 4 add/sub, 0 mul, 6 fused multiply-add, 0 sign flips
 *   shuffles               5
 *   loads / stores         2 / 3
 *   values alive at once   4 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_fcp.exe --isa avx512_f32 --kernel fcp_whole_6_bwd_avx512_f32
 */
#include <immintrin.h>
#include <stddef.h>
/* shuffles, those within the 16-byte lanes in the forms that run on two ports */
#define PAIRLO(a, b) \
    _mm256_castsi256_ps(_mm256_unpacklo_epi64(_mm256_castps_si256(a), _mm256_castps_si256(b)))
#define PAIRHI(a, b) \
    _mm256_castsi256_ps(_mm256_unpackhi_epi64(_mm256_castps_si256(a), _mm256_castps_si256(b)))
#define SWAP(a) _mm256_castsi256_ps(_mm256_shuffle_epi32(_mm256_castps_si256(a), 0xB1))
#define LANES_SWAP(a) _mm256_permute2f128_ps(a, a, 0x01)
/* the first n values of v to p, n = 1, 2 or 3; nothing behind them is written */
static inline __attribute__((always_inline)) void store_first(float *p, __m256 v, int n)
{
    const __m128 low = _mm256_castps256_ps128(v);
    if (n == 1) { _mm_storel_pi((__m64 *)p, low); return; }
    _mm_storeu_ps(p, low);
    if (n == 3) _mm_storel_pi((__m64 *)(p + 4), _mm256_extractf128_ps(v, 1));
}
/* 4 values of a cyclic array: the 2 at last, which are its last ones, and its first 2 */
static inline __attribute__((always_inline)) __m256 wrapped_2(const char *last, const char *start)
{
    return _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps((const float *)last)),
                                _mm_loadu_ps((const float *)start), 1);
}
static const __m256 W0_0 = { 0.0f, 0.0f, 1.7320508f, -1.7320508f, 0.0f, 0.0f, 0.0f, 0.0f };
static const __m256 W0_1 = { 1.0f, 1.0f, 0.5f, 0.5f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m256 W0_2 = { 0.5f, 0.5f, 0.25f, 0.25f, 0.5f, 0.5f, 0.5f, 0.5f };
static const __m256 W0_3 = { -0.8660254f, 0.8660254f, -0.4330127f, 0.4330127f, -0.8660254f, 0.8660254f, -0.8660254f, 0.8660254f };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
int fcp_whole_6_bwd_avx512_f32(const void *plan, int dir, const float *in, float *out)
{
    const char *const x = (const char *)in;
    char *const y = (char *)out;
    (void)plan;
    (void)dir;
    const __m256 v0 = wrapped_2(x + 32, x);
    const __m256 v1 = _mm256_loadu_ps((const float *)(x + 8));
    const __m256 v2 = _mm256_add_ps(v0, v1);
    const __m256 v3 = _mm256_sub_ps(v0, v1);
    const __m256 v4 = PAIRLO(v2, v3);
    const __m256 v5 = PAIRHI(v2, v3);
    const __m256 v6 = LANES_SWAP(v4);
    const __m256 v7 = LANES_SWAP(v5);
    const __m256 v8 = _mm256_add_ps(v7, v5);
    const __m256 v9 = _mm256_sub_ps(v7, v5);
    const __m256 v10 = SWAP(v9);
    const __m256 v11 = _mm256_fnmadd_ps(W0_0, v10, v8);
    const __m256 v12 = _mm256_fmadd_ps(W0_0, v8, v10);
    const __m256 v13 = _mm256_fmadd_ps(W0_1, v11, v6);
    const __m256 v14 = _mm256_fnmadd_ps(W0_2, v11, v6);
    const __m256 v15 = _mm256_fmadd_ps(W0_3, v12, v14);
    const __m256 v16 = _mm256_fnmadd_ps(W0_3, v12, v14);
    store_first((float *)y, v13, 2);
    store_first((float *)(y + 16), v15, 2);
    store_first((float *)(y + 32), v16, 2);
    return 0;
}
