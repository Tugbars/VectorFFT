/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* fcp_whole_11_bwd_avx512_f32 - the transform of 11 points, whole.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   One backward complex DFT of 11 points, not normalized, from in to out, which may be one
 *   array. The values are interleaved, and the buffers need no alignment beyond that of a number.
 *   Every element of the input stands in all lanes of a vector. The elements j and N - j are
 *   added and subtracted first, and each lane adds up one result from them. The results 0 to 7
 *   take 2 vectors, and the results 8 to 10 are made of the two sums of the results 3 to 1, with
 *   the other sign of the second.
 *   The kernel has the parameters of a plan's executor, so that a plan calls it without anything
 *   in between. It does not read the first two.
 *
 * Figures, the whole transform
 *   register width         256 bits (ymm): 8 floats in a register, 32 registers
 *   arithmetic             33: 13 add/sub, 2 mul, 18 fused multiply-add, 0 sign flips
 *   shuffles               6
 *   loads / stores         0 / 3, and 11 broadcasts of a scalar
 *   values alive at once   14 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_fcp.exe --isa avx512_f32 --kernel fcp_whole_11_bwd_avx512_f32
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
static const __m256 K_cos1 = { 1.0f, 1.0f, 0.8412535f, 0.8412535f, 0.41541501f, 0.41541501f, -0.14231484f, -0.14231484f };
static const __m256 K_cos1_4 = { -0.65486073f, -0.65486073f, -0.959493f, -0.959493f, -0.959493f, -0.959493f, -0.65486073f, -0.65486073f };
static const __m256 K_cos2 = { 1.0f, 1.0f, 0.41541501f, 0.41541501f, -0.65486073f, -0.65486073f, -0.959493f, -0.959493f };
static const __m256 K_cos2_4 = { -0.14231484f, -0.14231484f, 0.8412535f, 0.8412535f, 0.8412535f, 0.8412535f, -0.14231484f, -0.14231484f };
static const __m256 K_cos3 = { 1.0f, 1.0f, -0.14231484f, -0.14231484f, -0.959493f, -0.959493f, 0.41541501f, 0.41541501f };
static const __m256 K_cos3_4 = { 0.8412535f, 0.8412535f, -0.65486073f, -0.65486073f, -0.65486073f, -0.65486073f, 0.8412535f, 0.8412535f };
static const __m256 K_cos4 = { 1.0f, 1.0f, -0.65486073f, -0.65486073f, -0.14231484f, -0.14231484f, 0.8412535f, 0.8412535f };
static const __m256 K_cos4_4 = { -0.959493f, -0.959493f, 0.41541501f, 0.41541501f, 0.41541501f, 0.41541501f, -0.959493f, -0.959493f };
static const __m256 K_cos5 = { 1.0f, 1.0f, -0.959493f, -0.959493f, 0.8412535f, 0.8412535f, -0.65486073f, -0.65486073f };
static const __m256 K_cos5_4 = { 0.41541501f, 0.41541501f, -0.14231484f, -0.14231484f, -0.14231484f, -0.14231484f, 0.41541501f, 0.41541501f };
static const __m256 K_sin1 = { 0.0f, 0.0f, -0.54064082f, 0.54064082f, -0.909631995f, 0.909631995f, -0.98982144f, 0.98982144f };
static const __m256 K_sin1_4 = { -0.7557496f, 0.7557496f, -0.28173256f, 0.28173256f, 0.28173256f, -0.28173256f, 0.7557496f, -0.7557496f };
static const __m256 K_sin2 = { 0.0f, 0.0f, -0.909631995f, 0.909631995f, -0.7557496f, 0.7557496f, 0.28173256f, -0.28173256f };
static const __m256 K_sin2_4 = { 0.98982144f, -0.98982144f, 0.54064082f, -0.54064082f, -0.54064082f, 0.54064082f, -0.98982144f, 0.98982144f };
static const __m256 K_sin3 = { 0.0f, 0.0f, -0.98982144f, 0.98982144f, 0.28173256f, -0.28173256f, 0.909631995f, -0.909631995f };
static const __m256 K_sin3_4 = { -0.54064082f, 0.54064082f, -0.7557496f, 0.7557496f, 0.7557496f, -0.7557496f, 0.54064082f, -0.54064082f };
static const __m256 K_sin4 = { 0.0f, 0.0f, -0.7557496f, 0.7557496f, 0.98982144f, -0.98982144f, -0.54064082f, 0.54064082f };
static const __m256 K_sin4_4 = { -0.28173256f, 0.28173256f, 0.909631995f, -0.909631995f, -0.909631995f, 0.909631995f, 0.28173256f, -0.28173256f };
static const __m256 K_sin5 = { 0.0f, 0.0f, -0.28173256f, 0.28173256f, 0.54064082f, -0.54064082f, -0.7557496f, 0.7557496f };
static const __m256 K_sin5_4 = { 0.909631995f, -0.909631995f, -0.98982144f, 0.98982144f, 0.98982144f, -0.98982144f, -0.909631995f, 0.909631995f };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
int fcp_whole_11_bwd_avx512_f32(const void *plan, int dir, const float *in, float *out)
{
    const char *const x = (const char *)in;
    char *const y = (char *)out;
    (void)plan;
    (void)dir;
    const __m256 v1 = every_lane(x + 8);
    const __m256 v2 = every_lane(x + 80);
    const __m256 v3 = _mm256_add_ps(v1, v2);
    const __m256 v4 = _mm256_sub_ps(v1, v2);
    const __m256 v5 = SWAP(v4);
    const __m256 v6 = every_lane(x + 16);
    const __m256 v7 = every_lane(x + 72);
    const __m256 v8 = _mm256_add_ps(v6, v7);
    const __m256 v9 = _mm256_sub_ps(v6, v7);
    const __m256 v10 = SWAP(v9);
    const __m256 v11 = every_lane(x + 24);
    const __m256 v12 = every_lane(x + 64);
    const __m256 v13 = _mm256_add_ps(v11, v12);
    const __m256 v14 = _mm256_sub_ps(v11, v12);
    const __m256 v15 = SWAP(v14);
    const __m256 v16 = every_lane(x + 32);
    const __m256 v17 = every_lane(x + 56);
    const __m256 v18 = _mm256_add_ps(v16, v17);
    const __m256 v19 = _mm256_sub_ps(v16, v17);
    const __m256 v20 = SWAP(v19);
    const __m256 v21 = every_lane(x + 40);
    const __m256 v22 = every_lane(x + 48);
    const __m256 v23 = _mm256_add_ps(v21, v22);
    const __m256 v24 = _mm256_sub_ps(v21, v22);
    const __m256 v25 = SWAP(v24);
    const __m256 v0 = every_lane(x);
    const __m256 v26 = _mm256_fmadd_ps(K_cos1, v3, v0);
    const __m256 v27 = _mm256_fmadd_ps(K_cos2, v8, v26);
    const __m256 v28 = _mm256_fmadd_ps(K_cos3, v13, v27);
    const __m256 v29 = _mm256_fmadd_ps(K_cos4, v18, v28);
    const __m256 v30 = _mm256_fmadd_ps(K_cos5, v23, v29);
    const __m256 v31 = _mm256_mul_ps(K_sin1, v5);
    const __m256 v32 = _mm256_fmadd_ps(K_sin2, v10, v31);
    const __m256 v33 = _mm256_fmadd_ps(K_sin3, v15, v32);
    const __m256 v34 = _mm256_fmadd_ps(K_sin4, v20, v33);
    const __m256 v35 = _mm256_fmadd_ps(K_sin5, v25, v34);
    const __m256 v36 = _mm256_sub_ps(v30, v35);
    const __m256 v37 = _mm256_add_ps(v30, v35);
    const __m256 v38 = _mm256_fmadd_ps(K_cos1_4, v3, v0);
    const __m256 v39 = _mm256_fmadd_ps(K_cos2_4, v8, v38);
    const __m256 v40 = _mm256_fmadd_ps(K_cos3_4, v13, v39);
    const __m256 v41 = _mm256_fmadd_ps(K_cos4_4, v18, v40);
    const __m256 v42 = _mm256_fmadd_ps(K_cos5_4, v23, v41);
    const __m256 v43 = _mm256_mul_ps(K_sin1_4, v5);
    const __m256 v44 = _mm256_fmadd_ps(K_sin2_4, v10, v43);
    const __m256 v45 = _mm256_fmadd_ps(K_sin3_4, v15, v44);
    const __m256 v46 = _mm256_fmadd_ps(K_sin4_4, v20, v45);
    const __m256 v47 = _mm256_fmadd_ps(K_sin5_4, v25, v46);
    const __m256 v49 = _mm256_add_ps(v42, v47);
    const __m256 v50 = THREE_BACK(v36);
    _mm256_storeu_ps((float *)(y + 56), v50);
    _mm256_storeu_ps((float *)y, v37);
    _mm256_storeu_ps((float *)(y + 32), v49);
    return 0;
}
