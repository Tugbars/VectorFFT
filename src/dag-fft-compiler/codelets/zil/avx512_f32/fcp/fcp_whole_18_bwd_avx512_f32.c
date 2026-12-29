/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* fcp_whole_18_bwd_avx512_f32 - the transform of 18 points, whole.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   One backward complex DFT of 18 points, not normalized, from in to out, which may be one
 *   array. The values are interleaved, and the buffers need no alignment beyond that of a number.
 *   The transform is one of 6 x 3 points: transforms of 6 points over the 3 columns, then
 *   butterflies of radix 3 under the twiddles of 4 rows, or of the rows that are left. The
 *   columns are taken in signed digits, so the legs j and -j of these butterflies have conjugate
 *   twiddles, and the constants hold the products of the twiddles and the butterfly.
 *   The kernel has the parameters of a plan's executor, so that a plan calls it without anything
 *   in between. It does not read the first two.
 *
 * Figures, the whole transform
 *   register width         256 bits (ymm): 8 floats in a register, 32 registers
 *   arithmetic             34: 16 add/sub, 0 mul, 18 fused multiply-add, 0 sign flips
 *   shuffles               15
 *   loads / stores         6 / 6
 *   values alive at once   7 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_fcp.exe --isa avx512_f32 --kernel fcp_whole_18_bwd_avx512_f32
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
static const __m256 K_half = { 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f };
static const __m256 K_sin_3 = { -0.8660254f, 0.8660254f, -0.8660254f, 0.8660254f, -0.8660254f, 0.8660254f, -0.8660254f, 0.8660254f };
static const __m256 W0_0 = { 0.0f, 0.0f, 0.36397023f, -0.36397023f, 0.83909963f, -0.83909963f, 1.7320508f, -1.7320508f };
static const __m256 W0_1 = { 1.0f, 1.0f, 0.9396926f, 0.9396926f, 0.76604444f, 0.76604444f, 0.5f, 0.5f };
static const __m256 W0_2 = { 0.5f, 0.5f, 0.4698463f, 0.4698463f, 0.38302222f, 0.38302222f, 0.25f, 0.25f };
static const __m256 W0_3 = { -0.8660254f, 0.8660254f, -0.81379768f, 0.81379768f, -0.66341395f, 0.66341395f, -0.4330127f, 0.4330127f };
static const __m256 W1_0 = { 5.671282f, -5.671282f, -5.671282f, 5.671282f, 5.671282f, -5.671282f, 5.671282f, -5.671282f };
static const __m256 W1_1 = { 0.17364818f, 0.17364818f, -0.17364818f, -0.17364818f, 0.17364818f, 0.17364818f, 0.17364818f, 0.17364818f };
static const __m256 W1_2 = { 0.08682409f, 0.08682409f, -0.08682409f, -0.08682409f, 0.08682409f, 0.08682409f, 0.08682409f, 0.08682409f };
static const __m256 W1_3 = { -0.15038373f, 0.15038373f, 0.15038373f, -0.15038373f, -0.15038373f, 0.15038373f, -0.15038373f, 0.15038373f };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
int fcp_whole_18_bwd_avx512_f32(const void *plan, int dir, const float *in, float *out)
{
    const char *const x = (const char *)in;
    char *const y = (char *)out;
    (void)plan;
    (void)dir;
    const __m256 v0 = wrapped_2(x + 128, x);
    const __m256 v1 = _mm256_loadu_ps((const float *)(x + 56));
    const __m256 v2 = _mm256_add_ps(v0, v1);
    const __m256 v3 = _mm256_sub_ps(v0, v1);
    const __m256 v4 = _mm256_loadu_ps((const float *)(x + 32));
    const __m256 v5 = _mm256_loadu_ps((const float *)(x + 104));
    const __m256 v6 = _mm256_add_ps(v4, v5);
    const __m256 v7 = _mm256_sub_ps(v4, v5);
    const __m256 v8 = _mm256_loadu_ps((const float *)(x + 80));
    const __m256 v9 = _mm256_loadu_ps((const float *)(x + 8));
    const __m256 v10 = _mm256_add_ps(v8, v9);
    const __m256 v11 = _mm256_sub_ps(v8, v9);
    const __m256 v12 = _mm256_add_ps(v6, v10);
    const __m256 v13 = _mm256_sub_ps(v6, v10);
    const __m256 v14 = SWAP(v13);
    const __m256 v15 = _mm256_add_ps(v2, v12);
    const __m256 v16 = _mm256_fnmadd_ps(K_half, v12, v2);
    const __m256 v17 = _mm256_fmadd_ps(K_sin_3, v14, v16);
    const __m256 v18 = _mm256_fnmadd_ps(K_sin_3, v14, v16);
    const __m256 v19 = _mm256_add_ps(v7, v11);
    const __m256 v20 = _mm256_sub_ps(v7, v11);
    const __m256 v21 = SWAP(v20);
    const __m256 v22 = _mm256_add_ps(v3, v19);
    const __m256 v23 = _mm256_fnmadd_ps(K_half, v19, v3);
    const __m256 v24 = _mm256_fmadd_ps(K_sin_3, v21, v23);
    const __m256 v25 = _mm256_fnmadd_ps(K_sin_3, v21, v23);
    const __m256 v26 = PAIRLO(v15, v24);
    const __m256 v27 = PAIRHI(v15, v24);
    const __m256 v28 = PAIRLO(v18, v22);
    const __m256 v29 = PAIRHI(v18, v22);
    const __m256 v31 = LANES_LOW(v27, v29);
    const __m256 v32 = LANES_HIGH(v26, v28);
    const __m256 v33 = LANES_HIGH(v27, v29);
    const __m256 v34 = PAIRLO(v17, v25);
    const __m256 v35 = PAIRHI(v17, v25);
    const __m256 v36 = LANES_SWAP(v34);
    const __m256 v37 = LANES_SWAP(v35);
    const __m256 v38 = _mm256_add_ps(v37, v35);
    const __m256 v39 = _mm256_sub_ps(v37, v35);
    const __m256 v40 = SWAP(v39);
    const __m256 v41 = _mm256_fnmadd_ps(W1_0, v40, v38);
    const __m256 v42 = _mm256_fmadd_ps(W1_0, v38, v40);
    const __m256 v43 = _mm256_fmadd_ps(W1_1, v41, v36);
    const __m256 v44 = _mm256_fnmadd_ps(W1_2, v41, v36);
    const __m256 v45 = _mm256_fmadd_ps(W1_3, v42, v44);
    const __m256 v46 = _mm256_fnmadd_ps(W1_3, v42, v44);
    store_first((float *)(y + 32), v43, 2);
    store_first((float *)(y + 80), v45, 2);
    store_first((float *)(y + 128), v46, 2);
    const __m256 v47 = _mm256_add_ps(v33, v31);
    const __m256 v48 = _mm256_sub_ps(v33, v31);
    const __m256 v49 = SWAP(v48);
    const __m256 v50 = _mm256_fnmadd_ps(W0_0, v49, v47);
    const __m256 v51 = _mm256_fmadd_ps(W0_0, v47, v49);
    const __m256 v52 = _mm256_fmadd_ps(W0_1, v50, v32);
    const __m256 v53 = _mm256_fnmadd_ps(W0_2, v50, v32);
    const __m256 v54 = _mm256_fmadd_ps(W0_3, v51, v53);
    const __m256 v55 = _mm256_fnmadd_ps(W0_3, v51, v53);
    _mm256_storeu_ps((float *)y, v52);
    _mm256_storeu_ps((float *)(y + 48), v54);
    _mm256_storeu_ps((float *)(y + 96), v55);
    return 0;
}
