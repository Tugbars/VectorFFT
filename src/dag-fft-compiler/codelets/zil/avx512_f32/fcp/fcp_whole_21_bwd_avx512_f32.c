/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* fcp_whole_21_bwd_avx512_f32 - the transform of 21 points, whole.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   One backward complex DFT of 21 points, not normalized, from in to out, which may be one
 *   array. The values are interleaved, and the buffers need no alignment beyond that of a number.
 *   The transform is one of 3 x 7 points: transforms of 3 points over the 7 columns, then
 *   butterflies of radix 7 under the twiddles of 4 rows, or of the rows that are left. The
 *   columns are taken in signed digits, so the legs j and -j of these butterflies have conjugate
 *   twiddles, and the constants hold the products of the twiddles and the butterfly.
 *   The kernel has the parameters of a plan's executor, so that a plan calls it without anything
 *   in between. It does not read the first two.
 *
 * Figures, the whole transform
 *   register width         256 bits (ymm): 8 floats in a register, 32 registers
 *   arithmetic             50: 16 add/sub, 2 mul, 32 fused multiply-add, 0 sign flips
 *   shuffles               18
 *   loads / stores         6 / 7
 *   values alive at once   13 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_fcp.exe --isa avx512_f32 --kernel fcp_whole_21_bwd_avx512_f32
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
/* the first n values of v to p, n = 1, 2 or 3; nothing behind them is written */
static inline __attribute__((always_inline)) void store_first(float *p, __m256 v, int n)
{
    const __m128 low = _mm256_castps256_ps128(v);
    if (n == 1) { _mm_storel_pi((__m64 *)p, low); return; }
    _mm_storeu_ps(p, low);
    if (n == 3) _mm_storel_pi((__m64 *)(p + 4), _mm256_extractf128_ps(v, 1));
}
static const __m256 K_half = { 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f };
static const __m256 K_sin_3 = { -0.8660254f, 0.8660254f, -0.8660254f, 0.8660254f, -0.8660254f, 0.8660254f, -0.8660254f, 0.8660254f };
static const __m256 W0_0 = { 0.0f, 0.0f, 0.30845915f, -0.30845915f, 0.68178846f, -0.68178846f, 0.0f, 0.0f };
static const __m256 W0_1 = { 0.0f, 0.0f, 0.68178846f, -0.68178846f, 2.5479584f, -2.5479584f, 0.0f, 0.0f };
static const __m256 W0_10 = { 0.5549581f, 0.5549581f, 0.3620977f, 0.3620977f, -0.149460187f, -0.149460187f, 0.5549581f, 0.5549581f };
static const __m256 W0_11 = { -0.7818315f, 0.7818315f, -0.7470969f, 0.7470969f, -0.64597949f, 0.64597949f, -0.7818315f, 0.7818315f };
static const __m256 W0_12 = { -0.22252093f, -0.22252093f, -0.21263495f, -0.21263495f, -0.183855424f, -0.183855424f, -0.22252093f, -0.22252093f };
static const __m256 W0_13 = { -0.90096887f, -0.90096887f, -0.7444154f, -0.7444154f, -0.3291609f, -0.3291609f, -0.90096887f, -0.90096887f };
static const __m256 W0_14 = { 0.6234898f, 0.6234898f, 0.38873953f, 0.38873953f, -0.13873953f, -0.13873953f, 0.6234898f, 0.6234898f };
static const __m256 W0_15 = { -0.44504187f, -0.44504187f, -0.38480673f, -0.38480673f, -0.1967858f, -0.1967858f, -0.44504187f, -0.44504187f };
static const __m256 W0_16 = { -0.80193774f, -0.80193774f, -0.52324637f, -0.52324637f, 0.21597623f, 0.21597623f, -0.80193774f, -0.80193774f };
static const __m256 W0_17 = { -0.9749279f, 0.9749279f, -0.9316146f, 0.9316146f, -0.8055232f, 0.8055232f, -0.9749279f, 0.9749279f };
static const __m256 W0_18 = { -0.90096887f, -0.90096887f, -0.86094135f, -0.86094135f, -0.7444154f, -0.7444154f, -0.90096887f, -0.90096887f };
static const __m256 W0_19 = { 0.6234898f, 0.6234898f, 0.51515145f, 0.51515145f, 0.2277864f, 0.2277864f, 0.6234898f, 0.6234898f };
static const __m256 W0_2 = { 0.0f, 0.0f, 1.25396034f, -1.25396034f, -4.381286f, 4.381286f, 0.0f, 0.0f };
static const __m256 W0_20 = { -0.22252093f, -0.22252093f, -0.13873953f, -0.13873953f, 0.049515566f, 0.049515566f, -0.22252093f, -0.22252093f };
static const __m256 W0_21 = { -1.8019377f, -1.8019377f, -1.5580506f, -1.5580506f, -0.7967694f, -0.7967694f, -1.8019377f, -1.8019377f };
static const __m256 W0_22 = { 2.2469796f, 2.2469796f, 1.46610374f, 1.46610374f, -0.60515194f, -0.60515194f, 2.2469796f, 2.2469796f };
static const __m256 W0_23 = { -0.43388374f, 0.43388374f, -0.4146075f, 0.4146075f, -0.35849157f, 0.35849157f, -0.43388374f, 0.43388374f };
static const __m256 W0_3 = { 1.0f, 1.0f, 0.9555728f, 0.9555728f, 0.82623877f, 0.82623877f, 1.0f, 1.0f };
static const __m256 W0_4 = { 1.0f, 1.0f, 0.82623877f, 0.82623877f, 0.365341024f, 0.365341024f, 1.0f, 1.0f };
static const __m256 W0_5 = { 1.0f, 1.0f, 0.6234898f, 0.6234898f, -0.22252093f, -0.22252093f, 1.0f, 1.0f };
static const __m256 W0_6 = { 0.6234898f, 0.6234898f, 0.5957899f, 0.5957899f, 0.51515145f, 0.51515145f, 0.6234898f, 0.6234898f };
static const __m256 W0_7 = { -0.22252093f, -0.22252093f, -0.183855424f, -0.183855424f, -0.08129603f, -0.08129603f, -0.22252093f, -0.22252093f };
static const __m256 W0_8 = { -0.90096887f, -0.90096887f, -0.5617449f, -0.5617449f, 0.200484434f, 0.200484434f, -0.90096887f, -0.90096887f };
static const __m256 W0_9 = { 1.2469796f, 1.2469796f, 1.0782045f, 1.0782045f, 0.5513815f, 0.5513815f, 1.2469796f, 1.2469796f };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
int fcp_whole_21_bwd_avx512_f32(const void *plan, int dir, const float *in, float *out)
{
    const char *const x = (const char *)in;
    char *const y = (char *)out;
    (void)plan;
    (void)dir;
    const __m256 v1 = _mm256_loadu_ps((const float *)(x + 24));
    const __m256 v2 = _mm256_loadu_ps((const float *)(x + 80));
    const __m256 v3 = _mm256_add_ps(v1, v2);
    const __m256 v4 = _mm256_sub_ps(v1, v2);
    const __m256 v5 = SWAP(v4);
    const __m256 v0 = _mm256_loadu_ps((const float *)(x + 136));
    const __m256 v6 = _mm256_add_ps(v0, v3);
    const __m256 v7 = _mm256_fnmadd_ps(K_half, v3, v0);
    const __m256 v8 = _mm256_fmadd_ps(K_sin_3, v5, v7);
    const __m256 v9 = _mm256_fnmadd_ps(K_sin_3, v5, v7);
    const __m256 v10 = PAIRLO(v6, v8);
    const __m256 v11 = PAIRHI(v6, v8);
    const __m256 v12 = PAIRHI(v9, v9);
    const __m256 v14 = LANES_LOW(v11, v12);
    const __m256 v15 = LANES_HIGH(v10, v9);
    const __m256 v16 = LANES_HIGH(v11, v12);
    const __m256 v18 = _mm256_loadu_ps((const float *)(x + 56));
    const __m256 v19 = _mm256_loadu_ps((const float *)(x + 112));
    const __m256 v20 = _mm256_add_ps(v18, v19);
    const __m256 v21 = _mm256_sub_ps(v18, v19);
    const __m256 v22 = SWAP(v21);
    const __m256 v17 = _mm256_loadu_ps((const float *)x);
    const __m256 v23 = _mm256_add_ps(v17, v20);
    const __m256 v24 = _mm256_fnmadd_ps(K_half, v20, v17);
    const __m256 v25 = _mm256_fmadd_ps(K_sin_3, v22, v24);
    const __m256 v26 = _mm256_fnmadd_ps(K_sin_3, v22, v24);
    const __m256 v27 = PAIRLO(v23, v25);
    const __m256 v28 = PAIRHI(v23, v25);
    const __m256 v29 = PAIRHI(v26, v26);
    const __m256 v30 = LANES_LOW(v27, v26);
    const __m256 v31 = LANES_LOW(v28, v29);
    const __m256 v32 = LANES_HIGH(v27, v26);
    const __m256 v33 = LANES_HIGH(v28, v29);
    const __m256 v34 = _mm256_add_ps(v31, v16);
    const __m256 v35 = _mm256_sub_ps(v31, v16);
    const __m256 v36 = SWAP(v35);
    const __m256 v37 = _mm256_fnmadd_ps(W0_0, v36, v34);
    const __m256 v38 = _mm256_fmadd_ps(W0_0, v34, v36);
    const __m256 v39 = _mm256_add_ps(v32, v15);
    const __m256 v40 = _mm256_sub_ps(v32, v15);
    const __m256 v41 = SWAP(v40);
    const __m256 v42 = _mm256_fnmadd_ps(W0_1, v41, v39);
    const __m256 v43 = _mm256_fmadd_ps(W0_1, v39, v41);
    const __m256 v44 = _mm256_add_ps(v33, v14);
    const __m256 v45 = _mm256_sub_ps(v33, v14);
    const __m256 v46 = SWAP(v45);
    const __m256 v47 = _mm256_fnmadd_ps(W0_2, v46, v44);
    const __m256 v48 = _mm256_fmadd_ps(W0_2, v44, v46);
    const __m256 v49 = _mm256_fmadd_ps(W0_3, v37, v30);
    const __m256 v50 = _mm256_fmadd_ps(W0_4, v42, v49);
    const __m256 v51 = _mm256_fmadd_ps(W0_5, v47, v50);
    const __m256 v52 = _mm256_fmadd_ps(W0_6, v37, v30);
    const __m256 v53 = _mm256_fmadd_ps(W0_7, v42, v52);
    const __m256 v54 = _mm256_fmadd_ps(W0_8, v47, v53);
    const __m256 v55 = _mm256_fmadd_ps(W0_9, v43, v38);
    const __m256 v56 = _mm256_fmadd_ps(W0_10, v48, v55);
    const __m256 v57 = _mm256_mul_ps(W0_11, v56);
    const __m256 v58 = _mm256_add_ps(v54, v57);
    const __m256 v59 = _mm256_sub_ps(v54, v57);
    const __m256 v60 = _mm256_fmadd_ps(W0_12, v37, v30);
    const __m256 v61 = _mm256_fmadd_ps(W0_13, v42, v60);
    const __m256 v62 = _mm256_fmadd_ps(W0_14, v47, v61);
    const __m256 v63 = _mm256_fmadd_ps(W0_15, v43, v38);
    const __m256 v64 = _mm256_fmadd_ps(W0_16, v48, v63);
    const __m256 v65 = _mm256_mul_ps(W0_17, v64);
    const __m256 v66 = _mm256_add_ps(v62, v65);
    const __m256 v67 = _mm256_sub_ps(v62, v65);
    const __m256 v68 = _mm256_fmadd_ps(W0_18, v37, v30);
    const __m256 v69 = _mm256_fmadd_ps(W0_19, v42, v68);
    const __m256 v70 = _mm256_fmadd_ps(W0_20, v47, v69);
    const __m256 v71 = _mm256_fmadd_ps(W0_21, v43, v38);
    const __m256 v72 = _mm256_fmadd_ps(W0_22, v48, v71);
    const __m256 v73 = _mm256_fmadd_ps(W0_23, v72, v70);
    const __m256 v74 = _mm256_fnmadd_ps(W0_23, v72, v70);
    _mm256_storeu_ps((float *)y, v51);
    _mm256_storeu_ps((float *)(y + 24), v58);
    _mm256_storeu_ps((float *)(y + 48), v66);
    _mm256_storeu_ps((float *)(y + 72), v73);
    _mm256_storeu_ps((float *)(y + 96), v74);
    _mm256_storeu_ps((float *)(y + 120), v67);
    store_first((float *)(y + 144), v59, 3);
    return 0;
}
