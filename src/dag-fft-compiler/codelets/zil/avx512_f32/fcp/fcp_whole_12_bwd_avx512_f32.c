/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* fcp_whole_12_bwd_avx512_f32 - the transform of 12 points, whole.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   One backward complex DFT of 12 points, not normalized, from in to out, which may be one
 *   array. The values are interleaved, and the buffers need no alignment beyond that of a number.
 *   The transform is one of 4 x 3 points: transforms of 4 points over the 3 columns, then
 *   butterflies of radix 3 under the twiddles of 4 rows, or of the rows that are left. The
 *   columns are taken in signed digits, so the legs j and -j of these butterflies have conjugate
 *   twiddles, and the constants hold the products of the twiddles and the butterfly.
 *   The kernel has the parameters of a plan's executor, so that a plan calls it without anything
 *   in between. It does not read the first two.
 *
 * Figures, the whole transform
 *   register width         256 bits (ymm): 8 floats in a register, 32 registers
 *   arithmetic             16: 8 add/sub, 0 mul, 8 fused multiply-add, 0 sign flips
 *   shuffles               9
 *   loads / stores         4 / 3
 *   values alive at once   5 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_fcp.exe --isa avx512_f32 --kernel fcp_whole_12_bwd_avx512_f32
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
/* 4 values of a cyclic array: the 2 at last, which are its last ones, and its first 2 */
static inline __attribute__((always_inline)) __m256 wrapped_2(const char *last, const char *start)
{
    return _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps((const float *)last)),
                                _mm_loadu_ps((const float *)start), 1);
}
static const __m256 K_turn = { -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f };
static const __m256 W0_0 = { 0.0f, 0.0f, 0.57735027f, -0.57735027f, 1.7320508f, -1.7320508f, 1.0737418e+09f, -1.0737418e+09f };
static const __m256 W0_1 = { 1.0f, 1.0f, 0.8660254f, 0.8660254f, 0.5f, 0.5f, 9.313226e-10f, 9.313226e-10f };
static const __m256 W0_2 = { 0.5f, 0.5f, 0.4330127f, 0.4330127f, 0.25f, 0.25f, 4.656613e-10f, 4.656613e-10f };
static const __m256 W0_3 = { -0.8660254f, 0.8660254f, -0.75f, 0.75f, -0.4330127f, 0.4330127f, -8.06549e-10f, 8.06549e-10f };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
int fcp_whole_12_bwd_avx512_f32(const void *plan, int dir, const float *in, float *out)
{
    const char *const x = (const char *)in;
    char *const y = (char *)out;
    (void)plan;
    (void)dir;
    const __m256 v0 = wrapped_2(x + 80, x);
    const __m256 v1 = _mm256_loadu_ps((const float *)(x + 32));
    const __m256 v2 = _mm256_add_ps(v0, v1);
    const __m256 v3 = _mm256_sub_ps(v0, v1);
    const __m256 v4 = _mm256_loadu_ps((const float *)(x + 8));
    const __m256 v5 = _mm256_loadu_ps((const float *)(x + 56));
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
    const __m256 v18 = LANES_LOW(v14, v16);
    const __m256 v19 = LANES_HIGH(v13, v15);
    const __m256 v20 = LANES_HIGH(v14, v16);
    const __m256 v21 = _mm256_add_ps(v20, v18);
    const __m256 v22 = _mm256_sub_ps(v20, v18);
    const __m256 v23 = SWAP(v22);
    const __m256 v24 = _mm256_fnmadd_ps(W0_0, v23, v21);
    const __m256 v25 = _mm256_fmadd_ps(W0_0, v21, v23);
    const __m256 v26 = _mm256_fmadd_ps(W0_1, v24, v19);
    const __m256 v27 = _mm256_fnmadd_ps(W0_2, v24, v19);
    const __m256 v28 = _mm256_fmadd_ps(W0_3, v25, v27);
    const __m256 v29 = _mm256_fnmadd_ps(W0_3, v25, v27);
    _mm256_storeu_ps((float *)y, v26);
    _mm256_storeu_ps((float *)(y + 32), v28);
    _mm256_storeu_ps((float *)(y + 64), v29);
    return 0;
}
