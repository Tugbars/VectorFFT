/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* fcp_whole_20_bwd_avx512_f32 - the transform of 20 points, whole.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   One backward complex DFT of 20 points, not normalized, from in to out, which may be one
 *   array. The values are interleaved, and the buffers need no alignment beyond that of a number.
 *   The transform is one of 4 x 5 points: transforms of 4 points over the 5 columns, then
 *   butterflies of radix 5 under the twiddles of 4 rows, or of the rows that are left. The
 *   columns are taken in signed digits, so the legs j and -j of these butterflies have conjugate
 *   twiddles, and the constants hold the products of the twiddles and the butterfly.
 *   The kernel has the parameters of a plan's executor, so that a plan calls it without anything
 *   in between. It does not read the first two.
 *
 * Figures, the whole transform
 *   register width         256 bits (ymm): 8 floats in a register, 32 registers
 *   arithmetic             36: 16 add/sub, 0 mul, 20 fused multiply-add, 0 sign flips
 *   shuffles               15
 *   loads / stores         8 / 5
 *   values alive at once   9 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_fcp.exe --isa avx512_f32 --kernel fcp_whole_20_bwd_avx512_f32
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
/* 4 values of a cyclic array: the 2 at last, which are its last ones, and its first 2 */
static inline __attribute__((always_inline)) __m256 wrapped_2(const char *last, const char *start)
{
    return _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps((const float *)last)),
                                _mm_loadu_ps((const float *)start), 1);
}
static const __m256 K_turn = { -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f };
static const __m256 W0_0 = { 0.0f, 0.0f, 0.3249197f, -0.3249197f, 0.72654253f, -0.72654253f, 1.3763819f, -1.3763819f };
static const __m256 W0_1 = { 0.0f, 0.0f, 0.72654253f, -0.72654253f, 3.0776835f, -3.0776835f, -3.0776835f, 3.0776835f };
static const __m256 W0_2 = { 1.0f, 1.0f, 0.8506508f, 0.8506508f, 0.38196601f, 0.38196601f, -0.5257311f, -0.5257311f };
static const __m256 W0_3 = { 1.0f, 1.0f, 0.95105652f, 0.95105652f, 0.809017f, 0.809017f, 0.58778525f, 0.58778525f };
static const __m256 W0_4 = { 0.25f, 0.25f, 0.23776413f, 0.23776413f, 0.20225425f, 0.20225425f, 0.14694631f, 0.14694631f };
static const __m256 W0_5 = { 0.559017f, 0.559017f, 0.53165676f, 0.53165676f, 0.45225425f, 0.45225425f, 0.32858195f, 0.32858195f };
static const __m256 W0_6 = { 0.618034f, 0.618034f, 0.5257311f, 0.5257311f, 0.23606798f, 0.23606798f, -0.3249197f, -0.3249197f };
static const __m256 W0_7 = { -0.95105652f, 0.95105652f, -0.9045085f, 0.9045085f, -0.76942088f, 0.76942088f, -0.559017f, 0.559017f };
static const __m256 W0_8 = { 1.618034f, 1.618034f, 1.3763819f, 1.3763819f, 0.618034f, 0.618034f, -0.8506508f, -0.8506508f };
static const __m256 W0_9 = { -0.58778525f, 0.58778525f, -0.559017f, 0.559017f, -0.47552826f, 0.47552826f, -0.3454915f, 0.3454915f };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
int fcp_whole_20_bwd_avx512_f32(const void *plan, int dir, const float *in, float *out)
{
    const char *const x = (const char *)in;
    char *const y = (char *)out;
    (void)plan;
    (void)dir;
    const __m256 v0 = wrapped_2(x + 144, x);
    const __m256 v1 = _mm256_loadu_ps((const float *)(x + 64));
    const __m256 v2 = _mm256_add_ps(v0, v1);
    const __m256 v3 = _mm256_sub_ps(v0, v1);
    const __m256 v4 = _mm256_loadu_ps((const float *)(x + 24));
    const __m256 v5 = _mm256_loadu_ps((const float *)(x + 104));
    const __m256 v6 = _mm256_add_ps(v4, v5);
    const __m256 v7 = _mm256_sub_ps(v4, v5);
    const __m256 v8 = SWAP(v7);
    const __m256 v9 = _mm256_add_ps(v2, v6);
    const __m256 v10 = _mm256_sub_ps(v2, v6);
    const __m256 v11 = _mm256_fmadd_ps(K_turn, v8, v3);
    const __m256 v12 = _mm256_fnmadd_ps(K_turn, v8, v3);
    const __m256 v13 = PAIRLO(v9, v11);
    const __m256 v14 = PAIRHI(v9, v11);
    const __m256 v15 = PAIRLO(v10, v12);
    const __m256 v16 = PAIRHI(v10, v12);
    const __m256 v17 = LANES_LOW(v13, v15);
    const __m256 v18 = LANES_LOW(v14, v16);
    const __m256 v19 = LANES_HIGH(v13, v15);
    const __m256 v20 = LANES_HIGH(v14, v16);
    const __m256 v21 = load_first((const float *)(x + 16), 1);
    const __m256 v22 = load_first((const float *)(x + 96), 1);
    const __m256 v23 = _mm256_add_ps(v21, v22);
    const __m256 v24 = _mm256_sub_ps(v21, v22);
    const __m256 v25 = load_first((const float *)(x + 56), 1);
    const __m256 v26 = load_first((const float *)(x + 136), 1);
    const __m256 v27 = _mm256_add_ps(v25, v26);
    const __m256 v28 = _mm256_sub_ps(v25, v26);
    const __m256 v29 = SWAP(v28);
    const __m256 v30 = _mm256_add_ps(v23, v27);
    const __m256 v31 = _mm256_sub_ps(v23, v27);
    const __m256 v32 = _mm256_fmadd_ps(K_turn, v29, v24);
    const __m256 v33 = _mm256_fnmadd_ps(K_turn, v29, v24);
    const __m256 v34 = PAIRLO(v30, v32);
    const __m256 v36 = PAIRLO(v31, v33);
    const __m256 v38 = LANES_LOW(v34, v36);
    const __m256 v42 = _mm256_add_ps(v20, v18);
    const __m256 v43 = _mm256_sub_ps(v20, v18);
    const __m256 v44 = SWAP(v43);
    const __m256 v45 = _mm256_fnmadd_ps(W0_0, v44, v42);
    const __m256 v46 = _mm256_fmadd_ps(W0_0, v42, v44);
    const __m256 v47 = _mm256_add_ps(v38, v17);
    const __m256 v48 = _mm256_sub_ps(v38, v17);
    const __m256 v49 = SWAP(v48);
    const __m256 v50 = _mm256_fnmadd_ps(W0_1, v49, v47);
    const __m256 v51 = _mm256_fmadd_ps(W0_1, v47, v49);
    const __m256 v52 = _mm256_fnmadd_ps(W0_2, v50, v45);
    const __m256 v53 = _mm256_fmadd_ps(W0_2, v50, v45);
    const __m256 v54 = _mm256_fmadd_ps(W0_3, v53, v19);
    const __m256 v55 = _mm256_fnmadd_ps(W0_4, v53, v19);
    const __m256 v56 = _mm256_fnmadd_ps(W0_5, v52, v55);
    const __m256 v57 = _mm256_fmadd_ps(W0_5, v52, v55);
    const __m256 v58 = _mm256_fmadd_ps(W0_6, v51, v46);
    const __m256 v59 = _mm256_fnmadd_ps(W0_8, v51, v46);
    const __m256 v60 = _mm256_fmadd_ps(W0_7, v58, v57);
    const __m256 v61 = _mm256_fnmadd_ps(W0_7, v58, v57);
    const __m256 v62 = _mm256_fmadd_ps(W0_9, v59, v56);
    const __m256 v63 = _mm256_fnmadd_ps(W0_9, v59, v56);
    _mm256_storeu_ps((float *)y, v54);
    _mm256_storeu_ps((float *)(y + 32), v60);
    _mm256_storeu_ps((float *)(y + 64), v62);
    _mm256_storeu_ps((float *)(y + 96), v63);
    _mm256_storeu_ps((float *)(y + 128), v61);
    return 0;
}
