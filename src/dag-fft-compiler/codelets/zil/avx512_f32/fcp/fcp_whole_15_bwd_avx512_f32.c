/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* fcp_whole_15_bwd_avx512_f32 - the transform of 15 points, whole.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   One backward complex DFT of 15 points, not normalized, from in to out, which may be one
 *   array. The values are interleaved, and the buffers need no alignment beyond that of a number.
 *   The transform is one of 3 x 5 points: transforms of 3 points over the 5 columns, then
 *   butterflies of radix 5 under the twiddles of 4 rows, or of the rows that are left. The
 *   columns are taken in signed digits, so the legs j and -j of these butterflies have conjugate
 *   twiddles, and the constants hold the products of the twiddles and the butterfly.
 *   The kernel has the parameters of a plan's executor, so that a plan calls it without anything
 *   in between. It does not read the first two.
 *
 * Figures, the whole transform
 *   register width         256 bits (ymm): 8 floats in a register, 32 registers
 *   arithmetic             32: 10 add/sub, 0 mul, 22 fused multiply-add, 0 sign flips
 *   shuffles               13
 *   loads / stores         6 / 5
 *   values alive at once   8 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_fcp.exe --isa avx512_f32 --kernel fcp_whole_15_bwd_avx512_f32
 */
#include <immintrin.h>
#include <stddef.h>
/* shuffles, those within the 16-byte lanes in the forms that run on two ports */
#define PAIRLO(a, b) \
    _mm256_castsi256_ps(_mm256_unpacklo_epi64(_mm256_castps_si256(a), _mm256_castps_si256(b)))
#define PAIRHI(a, b) \
    _mm256_castsi256_ps(_mm256_unpackhi_epi64(_mm256_castps_si256(a), _mm256_castps_si256(b)))
#define SWAP(a) _mm256_castsi256_ps(_mm256_shuffle_epi32(_mm256_castps_si256(a), 0xB1))
#define LANES_LOW(a, b) _mm256_permute2f128_ps(a, b, 0x20)
#define LANES_HIGH(a, b) _mm256_permute2f128_ps(a, b, 0x31)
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
static const __m256 K_half = { 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f };
static const __m256 K_sin_3 = { -0.8660254f, 0.8660254f, -0.8660254f, 0.8660254f, -0.8660254f, 0.8660254f, -0.8660254f, 0.8660254f };
static const __m256 W0_0 = { 0.0f, 0.0f, 0.4452287f, -0.4452287f, 1.1106125f, -1.1106125f, 0.0f, 0.0f };
static const __m256 W0_1 = { 0.0f, 0.0f, 1.1106125f, -1.1106125f, -9.514364f, 9.514364f, 0.0f, 0.0f };
static const __m256 W0_2 = { 1.0f, 1.0f, 0.73245464f, 0.73245464f, -0.15621534f, -0.15621534f, 1.0f, 1.0f };
static const __m256 W0_3 = { 1.0f, 1.0f, 0.913545458f, 0.913545458f, 0.6691306f, 0.6691306f, 1.0f, 1.0f };
static const __m256 W0_4 = { 0.25f, 0.25f, 0.22838636f, 0.22838636f, 0.16728265f, 0.16728265f, 0.25f, 0.25f };
static const __m256 W0_5 = { 0.559017f, 0.559017f, 0.5106874f, 0.5106874f, 0.3740554f, 0.3740554f, 0.559017f, 0.559017f };
static const __m256 W0_6 = { 0.618034f, 0.618034f, 0.45268186f, 0.45268186f, -0.09654639f, -0.09654639f, 0.618034f, 0.618034f };
static const __m256 W0_7 = { -0.95105652f, 0.95105652f, -0.86883336f, 0.86883336f, -0.63638102f, 0.63638102f, -0.95105652f, 0.95105652f };
static const __m256 W0_8 = { 1.618034f, 1.618034f, 1.1851365f, 1.1851365f, -0.25276173f, -0.25276173f, 1.618034f, 1.618034f };
static const __m256 W0_9 = { -0.58778525f, 0.58778525f, -0.5369685f, 0.5369685f, -0.3933051f, 0.3933051f, -0.58778525f, 0.58778525f };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
int fcp_whole_15_bwd_avx512_f32(const void *plan, int dir, const float *in, float *out)
{
    const char *const x = (const char *)in;
    char *const y = (char *)out;
    (void)plan;
    (void)dir;
    const __m256 v1 = _mm256_loadu_ps((const float *)(x + 24));
    const __m256 v2 = _mm256_loadu_ps((const float *)(x + 64));
    const __m256 v3 = _mm256_add_ps(v1, v2);
    const __m256 v4 = _mm256_sub_ps(v1, v2);
    const __m256 v5 = SWAP(v4);
    const __m256 v0 = wrapped_2(x + 104, x);
    const __m256 v6 = _mm256_add_ps(v0, v3);
    const __m256 v7 = _mm256_fnmadd_ps(K_half, v3, v0);
    const __m256 v8 = _mm256_fmadd_ps(K_sin_3, v5, v7);
    const __m256 v9 = _mm256_fnmadd_ps(K_sin_3, v5, v7);
    const __m256 v10 = PAIRLO(v6, v8);
    const __m256 v11 = PAIRHI(v6, v8);
    const __m256 v12 = PAIRHI(v9, v9);
    const __m256 v13 = LANES_LOW(v10, v9);
    const __m256 v14 = LANES_LOW(v11, v12);
    const __m256 v15 = LANES_HIGH(v10, v9);
    const __m256 v16 = LANES_HIGH(v11, v12);
    const __m256 v18 = load_first((const float *)(x + 56), 1);
    const __m256 v19 = load_first((const float *)(x + 96), 1);
    const __m256 v20 = _mm256_add_ps(v18, v19);
    const __m256 v21 = _mm256_sub_ps(v18, v19);
    const __m256 v22 = SWAP(v21);
    const __m256 v17 = load_first((const float *)(x + 16), 1);
    const __m256 v23 = _mm256_add_ps(v17, v20);
    const __m256 v24 = _mm256_fnmadd_ps(K_half, v20, v17);
    const __m256 v25 = _mm256_fmadd_ps(K_sin_3, v22, v24);
    const __m256 v26 = _mm256_fnmadd_ps(K_sin_3, v22, v24);
    const __m256 v27 = PAIRLO(v23, v25);
    const __m256 v30 = LANES_LOW(v27, v26);
    const __m256 v34 = _mm256_add_ps(v16, v14);
    const __m256 v35 = _mm256_sub_ps(v16, v14);
    const __m256 v36 = SWAP(v35);
    const __m256 v37 = _mm256_fnmadd_ps(W0_0, v36, v34);
    const __m256 v38 = _mm256_fmadd_ps(W0_0, v34, v36);
    const __m256 v39 = _mm256_add_ps(v30, v13);
    const __m256 v40 = _mm256_sub_ps(v30, v13);
    const __m256 v41 = SWAP(v40);
    const __m256 v42 = _mm256_fnmadd_ps(W0_1, v41, v39);
    const __m256 v43 = _mm256_fmadd_ps(W0_1, v39, v41);
    const __m256 v44 = _mm256_fnmadd_ps(W0_2, v42, v37);
    const __m256 v45 = _mm256_fmadd_ps(W0_2, v42, v37);
    const __m256 v46 = _mm256_fmadd_ps(W0_3, v45, v15);
    const __m256 v47 = _mm256_fnmadd_ps(W0_4, v45, v15);
    const __m256 v48 = _mm256_fnmadd_ps(W0_5, v44, v47);
    const __m256 v49 = _mm256_fmadd_ps(W0_5, v44, v47);
    const __m256 v50 = _mm256_fmadd_ps(W0_6, v43, v38);
    const __m256 v51 = _mm256_fnmadd_ps(W0_8, v43, v38);
    const __m256 v52 = _mm256_fmadd_ps(W0_7, v50, v49);
    const __m256 v53 = _mm256_fnmadd_ps(W0_7, v50, v49);
    const __m256 v54 = _mm256_fmadd_ps(W0_9, v51, v48);
    const __m256 v55 = _mm256_fnmadd_ps(W0_9, v51, v48);
    _mm256_storeu_ps((float *)y, v46);
    _mm256_storeu_ps((float *)(y + 24), v52);
    _mm256_storeu_ps((float *)(y + 48), v54);
    _mm256_storeu_ps((float *)(y + 72), v55);
    store_first((float *)(y + 96), v53, 3);
    return 0;
}
