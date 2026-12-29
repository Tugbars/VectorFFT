/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* fcp_whole_10_bwd_avx512_f32 - the transform of 10 points, whole.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   One backward complex DFT of 10 points, not normalized, from in to out, which may be one
 *   array. The values are interleaved, and the buffers need no alignment beyond that of a number.
 *   The transform is one of 2 x 5 points: transforms of 2 points over the 5 columns, then
 *   butterflies of radix 5 under the twiddles of 4 rows, or of the rows that are left. The
 *   columns are taken in signed digits, so the legs j and -j of these butterflies have conjugate
 *   twiddles, and the constants hold the products of the twiddles and the butterfly.
 *   The kernel has the parameters of a plan's executor, so that a plan calls it without anything
 *   in between. It does not read the first two.
 *
 * Figures, the whole transform
 *   register width         256 bits (ymm): 8 floats in a register, 32 registers
 *   arithmetic             24: 8 add/sub, 0 mul, 16 fused multiply-add, 0 sign flips
 *   shuffles               7
 *   loads / stores         4 / 5
 *   values alive at once   7 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_fcp.exe --isa avx512_f32 --kernel fcp_whole_10_bwd_avx512_f32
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
/* the first n values at p, n = 1, 2 or 3; nothing behind them is read, and the others are 0 */
static inline __attribute__((always_inline)) __m256 load_first(const float *p, int n)
{
    if (n == 1) return _mm256_zextps128_ps256(_mm_castsi128_ps(_mm_loadl_epi64((const __m128i *)p)));
    const __m256 two = _mm256_zextps128_ps256(_mm_loadu_ps(p));
    return n == 2 ? two : _mm256_insertf128_ps(two, _mm_castsi128_ps(_mm_loadl_epi64((const __m128i *)(p + 4))), 1);
}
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
static const __m256 W0_0 = { 0.0f, 0.0f, 0.72654253f, -0.72654253f, 0.0f, 0.0f, 0.0f, 0.0f };
static const __m256 W0_1 = { 0.0f, 0.0f, 3.0776835f, -3.0776835f, 0.0f, 0.0f, 0.0f, 0.0f };
static const __m256 W0_2 = { 1.0f, 1.0f, 0.38196601f, 0.38196601f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m256 W0_3 = { 1.0f, 1.0f, 0.809017f, 0.809017f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m256 W0_4 = { 0.25f, 0.25f, 0.20225425f, 0.20225425f, 0.25f, 0.25f, 0.25f, 0.25f };
static const __m256 W0_5 = { 0.559017f, 0.559017f, 0.45225425f, 0.45225425f, 0.559017f, 0.559017f, 0.559017f, 0.559017f };
static const __m256 W0_6 = { 0.618034f, 0.618034f, 0.23606798f, 0.23606798f, 0.618034f, 0.618034f, 0.618034f, 0.618034f };
static const __m256 W0_7 = { -0.95105652f, 0.95105652f, -0.76942088f, 0.76942088f, -0.95105652f, 0.95105652f, -0.95105652f, 0.95105652f };
static const __m256 W0_8 = { 1.618034f, 1.618034f, 0.618034f, 0.618034f, 1.618034f, 1.618034f, 1.618034f, 1.618034f };
static const __m256 W0_9 = { -0.58778525f, 0.58778525f, -0.47552826f, 0.47552826f, -0.58778525f, 0.58778525f, -0.58778525f, 0.58778525f };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
int fcp_whole_10_bwd_avx512_f32(const void *plan, int dir, const float *in, float *out)
{
    const char *const x = (const char *)in;
    char *const y = (char *)out;
    (void)plan;
    (void)dir;
    const __m256 v0 = wrapped_2(x + 64, x);
    const __m256 v1 = _mm256_loadu_ps((const float *)(x + 24));
    const __m256 v2 = _mm256_add_ps(v0, v1);
    const __m256 v3 = _mm256_sub_ps(v0, v1);
    const __m256 v4 = PAIRLO(v2, v3);
    const __m256 v5 = PAIRHI(v2, v3);
    const __m256 v6 = LANES_SWAP(v4);
    const __m256 v7 = LANES_SWAP(v5);
    const __m256 v8 = load_first((const float *)(x + 16), 1);
    const __m256 v9 = load_first((const float *)(x + 56), 1);
    const __m256 v10 = _mm256_add_ps(v8, v9);
    const __m256 v11 = _mm256_sub_ps(v8, v9);
    const __m256 v12 = PAIRLO(v10, v11);
    const __m256 v16 = _mm256_add_ps(v7, v5);
    const __m256 v17 = _mm256_sub_ps(v7, v5);
    const __m256 v18 = SWAP(v17);
    const __m256 v19 = _mm256_fnmadd_ps(W0_0, v18, v16);
    const __m256 v20 = _mm256_fmadd_ps(W0_0, v16, v18);
    const __m256 v21 = _mm256_add_ps(v12, v4);
    const __m256 v22 = _mm256_sub_ps(v12, v4);
    const __m256 v23 = SWAP(v22);
    const __m256 v24 = _mm256_fnmadd_ps(W0_1, v23, v21);
    const __m256 v25 = _mm256_fmadd_ps(W0_1, v21, v23);
    const __m256 v26 = _mm256_fnmadd_ps(W0_2, v24, v19);
    const __m256 v27 = _mm256_fmadd_ps(W0_2, v24, v19);
    const __m256 v28 = _mm256_fmadd_ps(W0_3, v27, v6);
    const __m256 v29 = _mm256_fnmadd_ps(W0_4, v27, v6);
    const __m256 v30 = _mm256_fnmadd_ps(W0_5, v26, v29);
    const __m256 v31 = _mm256_fmadd_ps(W0_5, v26, v29);
    const __m256 v32 = _mm256_fmadd_ps(W0_6, v25, v20);
    const __m256 v33 = _mm256_fnmadd_ps(W0_8, v25, v20);
    const __m256 v34 = _mm256_fmadd_ps(W0_7, v32, v31);
    const __m256 v35 = _mm256_fnmadd_ps(W0_7, v32, v31);
    const __m256 v36 = _mm256_fmadd_ps(W0_9, v33, v30);
    const __m256 v37 = _mm256_fnmadd_ps(W0_9, v33, v30);
    store_first((float *)y, v28, 2);
    store_first((float *)(y + 16), v34, 2);
    store_first((float *)(y + 32), v36, 2);
    store_first((float *)(y + 48), v37, 2);
    store_first((float *)(y + 64), v35, 2);
    return 0;
}
