/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* fcp_whole_14_bwd_avx512_f32 - the transform of 14 points, whole.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   One backward complex DFT of 14 points, not normalized, from in to out, which may be one
 *   array. The values are interleaved, and the buffers need no alignment beyond that of a number.
 *   The transform is one of 2 x 7 points: transforms of 2 points over the 7 columns, then
 *   butterflies of radix 7 under the twiddles of 4 rows, or of the rows that are left. The
 *   columns are taken in signed digits, so the legs j and -j of these butterflies have conjugate
 *   twiddles, and the constants hold the products of the twiddles and the butterfly.
 *   The kernel has the parameters of a plan's executor, so that a plan calls it without anything
 *   in between. It does not read the first two.
 *
 * Figures, the whole transform
 *   register width         256 bits (ymm): 8 floats in a register, 32 registers
 *   arithmetic             42: 14 add/sub, 2 mul, 26 fused multiply-add, 0 sign flips
 *   shuffles               11
 *   loads / stores         4 / 7
 *   values alive at once   13 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_fcp.exe --isa avx512_f32 --kernel fcp_whole_14_bwd_avx512_f32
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
static const __m256 W0_0 = { 0.0f, 0.0f, 0.48157462f, -0.48157462f, 0.0f, 0.0f, 0.0f, 0.0f };
static const __m256 W0_1 = { 0.0f, 0.0f, 1.25396034f, -1.25396034f, 0.0f, 0.0f, 0.0f, 0.0f };
static const __m256 W0_10 = { 0.5549581f, 0.5549581f, 0.13706334f, 0.13706334f, 0.5549581f, 0.5549581f, 0.5549581f, 0.5549581f };
static const __m256 W0_11 = { -0.7818315f, 0.7818315f, -0.70440583f, 0.70440583f, -0.7818315f, 0.7818315f, -0.7818315f, 0.7818315f };
static const __m256 W0_12 = { -0.22252093f, -0.22252093f, -0.200484434f, -0.200484434f, -0.22252093f, -0.22252093f, -0.22252093f, -0.22252093f };
static const __m256 W0_13 = { -0.90096887f, -0.90096887f, -0.5617449f, -0.5617449f, -0.90096887f, -0.90096887f, -0.90096887f, -0.90096887f };
static const __m256 W0_14 = { 0.6234898f, 0.6234898f, 0.13873953f, 0.13873953f, 0.6234898f, 0.6234898f, 0.6234898f, 0.6234898f };
static const __m256 W0_15 = { -0.44504187f, -0.44504187f, -0.30797853f, -0.30797853f, -0.44504187f, -0.44504187f, -0.44504187f, -0.44504187f };
static const __m256 W0_16 = { -0.80193774f, -0.80193774f, -0.198062264f, -0.198062264f, -0.80193774f, -0.80193774f, -0.80193774f, -0.80193774f };
static const __m256 W0_17 = { -0.9749279f, 0.9749279f, -0.8783797f, 0.8783797f, -0.9749279f, 0.9749279f, -0.9749279f, 0.9749279f };
static const __m256 W0_18 = { -0.90096887f, -0.90096887f, -0.8117449f, -0.8117449f, -0.90096887f, -0.90096887f, -0.90096887f, -0.90096887f };
static const __m256 W0_19 = { 0.6234898f, 0.6234898f, 0.38873953f, 0.38873953f, 0.6234898f, 0.6234898f, 0.6234898f, 0.6234898f };
static const __m256 W0_2 = { 0.0f, 0.0f, 4.381286f, -4.381286f, 0.0f, 0.0f, 0.0f, 0.0f };
static const __m256 W0_20 = { -0.22252093f, -0.22252093f, -0.049515566f, -0.049515566f, -0.22252093f, -0.22252093f, -0.22252093f, -0.22252093f };
static const __m256 W0_21 = { -1.8019377f, -1.8019377f, -1.2469796f, -1.2469796f, -1.8019377f, -1.8019377f, -1.8019377f, -1.8019377f };
static const __m256 W0_22 = { 2.2469796f, 2.2469796f, 0.5549581f, 0.5549581f, 2.2469796f, 2.2469796f, 2.2469796f, 2.2469796f };
static const __m256 W0_23 = { -0.43388374f, 0.43388374f, -0.39091574f, 0.39091574f, -0.43388374f, 0.43388374f, -0.43388374f, 0.43388374f };
static const __m256 W0_3 = { 1.0f, 1.0f, 0.90096887f, 0.90096887f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m256 W0_4 = { 1.0f, 1.0f, 0.6234898f, 0.6234898f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m256 W0_5 = { 1.0f, 1.0f, 0.22252093f, 0.22252093f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m256 W0_6 = { 0.6234898f, 0.6234898f, 0.5617449f, 0.5617449f, 0.6234898f, 0.6234898f, 0.6234898f, 0.6234898f };
static const __m256 W0_7 = { -0.22252093f, -0.22252093f, -0.13873953f, -0.13873953f, -0.22252093f, -0.22252093f, -0.22252093f, -0.22252093f };
static const __m256 W0_8 = { -0.90096887f, -0.90096887f, -0.200484434f, -0.200484434f, -0.90096887f, -0.90096887f, -0.90096887f, -0.90096887f };
static const __m256 W0_9 = { 1.2469796f, 1.2469796f, 0.8629367f, 0.8629367f, 1.2469796f, 1.2469796f, 1.2469796f, 1.2469796f };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
int fcp_whole_14_bwd_avx512_f32(const void *plan, int dir, const float *in, float *out)
{
    const char *const x = (const char *)in;
    char *const y = (char *)out;
    (void)plan;
    (void)dir;
    const __m256 v0 = _mm256_loadu_ps((const float *)(x + 80));
    const __m256 v1 = _mm256_loadu_ps((const float *)(x + 24));
    const __m256 v2 = _mm256_add_ps(v0, v1);
    const __m256 v3 = _mm256_sub_ps(v0, v1);
    const __m256 v4 = PAIRLO(v2, v3);
    const __m256 v5 = PAIRHI(v2, v3);
    const __m256 v6 = LANES_SWAP(v4);
    const __m256 v7 = LANES_SWAP(v5);
    const __m256 v8 = _mm256_loadu_ps((const float *)x);
    const __m256 v9 = _mm256_loadu_ps((const float *)(x + 56));
    const __m256 v10 = _mm256_add_ps(v8, v9);
    const __m256 v11 = _mm256_sub_ps(v8, v9);
    const __m256 v12 = PAIRLO(v10, v11);
    const __m256 v13 = PAIRHI(v10, v11);
    const __m256 v14 = LANES_SWAP(v12);
    const __m256 v15 = LANES_SWAP(v13);
    const __m256 v16 = _mm256_add_ps(v13, v7);
    const __m256 v17 = _mm256_sub_ps(v13, v7);
    const __m256 v18 = SWAP(v17);
    const __m256 v19 = _mm256_fnmadd_ps(W0_0, v18, v16);
    const __m256 v20 = _mm256_fmadd_ps(W0_0, v16, v18);
    const __m256 v21 = _mm256_add_ps(v14, v6);
    const __m256 v22 = _mm256_sub_ps(v14, v6);
    const __m256 v23 = SWAP(v22);
    const __m256 v24 = _mm256_fnmadd_ps(W0_1, v23, v21);
    const __m256 v25 = _mm256_fmadd_ps(W0_1, v21, v23);
    const __m256 v26 = _mm256_add_ps(v15, v5);
    const __m256 v27 = _mm256_sub_ps(v15, v5);
    const __m256 v28 = SWAP(v27);
    const __m256 v29 = _mm256_fnmadd_ps(W0_2, v28, v26);
    const __m256 v30 = _mm256_fmadd_ps(W0_2, v26, v28);
    const __m256 v31 = _mm256_fmadd_ps(W0_3, v19, v12);
    const __m256 v32 = _mm256_fmadd_ps(W0_4, v24, v31);
    const __m256 v33 = _mm256_fmadd_ps(W0_5, v29, v32);
    const __m256 v34 = _mm256_fmadd_ps(W0_6, v19, v12);
    const __m256 v35 = _mm256_fmadd_ps(W0_7, v24, v34);
    const __m256 v36 = _mm256_fmadd_ps(W0_8, v29, v35);
    const __m256 v37 = _mm256_fmadd_ps(W0_9, v25, v20);
    const __m256 v38 = _mm256_fmadd_ps(W0_10, v30, v37);
    const __m256 v39 = _mm256_mul_ps(W0_11, v38);
    const __m256 v40 = _mm256_add_ps(v36, v39);
    const __m256 v41 = _mm256_sub_ps(v36, v39);
    const __m256 v42 = _mm256_fmadd_ps(W0_12, v19, v12);
    const __m256 v43 = _mm256_fmadd_ps(W0_13, v24, v42);
    const __m256 v44 = _mm256_fmadd_ps(W0_14, v29, v43);
    const __m256 v45 = _mm256_fmadd_ps(W0_15, v25, v20);
    const __m256 v46 = _mm256_fmadd_ps(W0_16, v30, v45);
    const __m256 v47 = _mm256_mul_ps(W0_17, v46);
    const __m256 v48 = _mm256_add_ps(v44, v47);
    const __m256 v49 = _mm256_sub_ps(v44, v47);
    const __m256 v50 = _mm256_fmadd_ps(W0_18, v19, v12);
    const __m256 v51 = _mm256_fmadd_ps(W0_19, v24, v50);
    const __m256 v52 = _mm256_fmadd_ps(W0_20, v29, v51);
    const __m256 v53 = _mm256_fmadd_ps(W0_21, v25, v20);
    const __m256 v54 = _mm256_fmadd_ps(W0_22, v30, v53);
    const __m256 v55 = _mm256_fmadd_ps(W0_23, v54, v52);
    const __m256 v56 = _mm256_fnmadd_ps(W0_23, v54, v52);
    store_first((float *)y, v33, 2);
    store_first((float *)(y + 16), v40, 2);
    store_first((float *)(y + 32), v48, 2);
    store_first((float *)(y + 48), v55, 2);
    store_first((float *)(y + 64), v56, 2);
    store_first((float *)(y + 80), v49, 2);
    store_first((float *)(y + 96), v41, 2);
    return 0;
}
