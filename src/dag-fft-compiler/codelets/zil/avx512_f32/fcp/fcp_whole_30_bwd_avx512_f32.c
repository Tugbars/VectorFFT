/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* fcp_whole_30_bwd_avx512_f32 - the transform of 30 points, whole.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   One backward complex DFT of 30 points, not normalized, from in to out, which may be one
 *   array. The values are interleaved, and the buffers need no alignment beyond that of a number.
 *   The transform is one of 10 x 3 points: transforms of 10 points over the 3 columns, then
 *   butterflies of radix 3 under the twiddles of 4 rows, or of the rows that are left. The
 *   columns are taken in signed digits, so the legs j and -j of these butterflies have conjugate
 *   twiddles, and the constants hold the products of the twiddles and the butterfly.
 *   The kernel has the parameters of a plan's executor, so that a plan calls it without anything
 *   in between. It does not read the first two.
 *
 * Figures, the whole transform
 *   register width         256 bits (ymm): 8 floats in a register, 32 registers
 *   arithmetic             66: 30 add/sub, 0 mul, 36 fused multiply-add, 0 sign flips
 *   shuffles               25
 *   loads / stores         10 / 9
 *   values alive at once   11 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_fcp.exe --isa avx512_f32 --kernel fcp_whole_30_bwd_avx512_f32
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
static const __m256 K_quarter = { 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f };
static const __m256 K_ratio_5 = { 0.618034f, 0.618034f, 0.618034f, 0.618034f, 0.618034f, 0.618034f, 0.618034f, 0.618034f };
static const __m256 K_root_5 = { 0.559017f, 0.559017f, 0.559017f, 0.559017f, 0.559017f, 0.559017f, 0.559017f, 0.559017f };
static const __m256 K_sin_5 = { -0.95105652f, 0.95105652f, -0.95105652f, 0.95105652f, -0.95105652f, 0.95105652f, -0.95105652f, 0.95105652f };
static const __m256 W0_0 = { 0.0f, 0.0f, 0.21255656f, -0.21255656f, 0.4452287f, -0.4452287f, 0.72654253f, -0.72654253f };
static const __m256 W0_1 = { 1.0f, 1.0f, 0.9781476f, 0.9781476f, 0.913545458f, 0.913545458f, 0.809017f, 0.809017f };
static const __m256 W0_2 = { 0.5f, 0.5f, 0.4890738f, 0.4890738f, 0.4567727f, 0.4567727f, 0.4045085f, 0.4045085f };
static const __m256 W0_3 = { -0.8660254f, 0.8660254f, -0.8471007f, 0.8471007f, -0.79115357f, 0.79115357f, -0.7006293f, 0.7006293f };
static const __m256 W1_0 = { 1.1106125f, -1.1106125f, 1.7320508f, -1.7320508f, 3.0776835f, -3.0776835f, 9.514364f, -9.514364f };
static const __m256 W1_1 = { 0.6691306f, 0.6691306f, 0.5f, 0.5f, 0.309017f, 0.309017f, 0.104528463f, 0.104528463f };
static const __m256 W1_2 = { 0.3345653f, 0.3345653f, 0.25f, 0.25f, 0.1545085f, 0.1545085f, 0.052264232f, 0.052264232f };
static const __m256 W1_3 = { -0.5794841f, 0.5794841f, -0.4330127f, 0.4330127f, -0.26761657f, 0.26761657f, -0.0905243f, 0.0905243f };
static const __m256 W2_0 = { -9.514364f, 9.514364f, -3.0776835f, 3.0776835f, -9.514364f, 9.514364f, -9.514364f, 9.514364f };
static const __m256 W2_1 = { -0.104528463f, -0.104528463f, -0.309017f, -0.309017f, -0.104528463f, -0.104528463f, -0.104528463f, -0.104528463f };
static const __m256 W2_2 = { -0.052264232f, -0.052264232f, -0.1545085f, -0.1545085f, -0.052264232f, -0.052264232f, -0.052264232f, -0.052264232f };
static const __m256 W2_3 = { 0.0905243f, -0.0905243f, 0.26761657f, -0.26761657f, 0.0905243f, -0.0905243f, 0.0905243f, -0.0905243f };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
int fcp_whole_30_bwd_avx512_f32(const void *plan, int dir, const float *in, float *out)
{
    const char *const x = (const char *)in;
    char *const y = (char *)out;
    (void)plan;
    (void)dir;
    const __m256 v0 = wrapped_2(x + 224, x);
    const __m256 v1 = _mm256_loadu_ps((const float *)(x + 104));
    const __m256 v2 = _mm256_add_ps(v0, v1);
    const __m256 v3 = _mm256_sub_ps(v0, v1);
    const __m256 v4 = _mm256_loadu_ps((const float *)(x + 32));
    const __m256 v5 = _mm256_loadu_ps((const float *)(x + 152));
    const __m256 v6 = _mm256_add_ps(v4, v5);
    const __m256 v7 = _mm256_sub_ps(v4, v5);
    const __m256 v8 = _mm256_loadu_ps((const float *)(x + 80));
    const __m256 v9 = _mm256_loadu_ps((const float *)(x + 200));
    const __m256 v10 = _mm256_add_ps(v8, v9);
    const __m256 v11 = _mm256_sub_ps(v8, v9);
    const __m256 v12 = _mm256_loadu_ps((const float *)(x + 128));
    const __m256 v13 = _mm256_loadu_ps((const float *)(x + 8));
    const __m256 v14 = _mm256_add_ps(v12, v13);
    const __m256 v15 = _mm256_sub_ps(v12, v13);
    const __m256 v16 = _mm256_loadu_ps((const float *)(x + 176));
    const __m256 v17 = _mm256_loadu_ps((const float *)(x + 56));
    const __m256 v18 = _mm256_add_ps(v16, v17);
    const __m256 v19 = _mm256_sub_ps(v16, v17);
    const __m256 v20 = _mm256_add_ps(v6, v18);
    const __m256 v21 = _mm256_sub_ps(v6, v18);
    const __m256 v22 = SWAP(v21);
    const __m256 v23 = _mm256_add_ps(v10, v14);
    const __m256 v24 = _mm256_sub_ps(v10, v14);
    const __m256 v25 = SWAP(v24);
    const __m256 v26 = _mm256_add_ps(v20, v23);
    const __m256 v27 = _mm256_sub_ps(v20, v23);
    const __m256 v28 = _mm256_add_ps(v2, v26);
    const __m256 v29 = _mm256_fnmadd_ps(K_quarter, v26, v2);
    const __m256 v30 = _mm256_fmadd_ps(K_root_5, v27, v29);
    const __m256 v31 = _mm256_fnmadd_ps(K_root_5, v27, v29);
    const __m256 v32 = _mm256_fmadd_ps(K_ratio_5, v25, v22);
    const __m256 v33 = _mm256_fmsub_ps(K_ratio_5, v22, v25);
    const __m256 v34 = _mm256_fmadd_ps(K_sin_5, v32, v30);
    const __m256 v35 = _mm256_fnmadd_ps(K_sin_5, v32, v30);
    const __m256 v36 = _mm256_fmadd_ps(K_sin_5, v33, v31);
    const __m256 v37 = _mm256_fnmadd_ps(K_sin_5, v33, v31);
    const __m256 v38 = _mm256_add_ps(v7, v19);
    const __m256 v39 = _mm256_sub_ps(v7, v19);
    const __m256 v40 = SWAP(v39);
    const __m256 v41 = _mm256_add_ps(v11, v15);
    const __m256 v42 = _mm256_sub_ps(v11, v15);
    const __m256 v43 = SWAP(v42);
    const __m256 v44 = _mm256_add_ps(v38, v41);
    const __m256 v45 = _mm256_sub_ps(v38, v41);
    const __m256 v46 = _mm256_add_ps(v3, v44);
    const __m256 v47 = _mm256_fnmadd_ps(K_quarter, v44, v3);
    const __m256 v48 = _mm256_fmadd_ps(K_root_5, v45, v47);
    const __m256 v49 = _mm256_fnmadd_ps(K_root_5, v45, v47);
    const __m256 v50 = _mm256_fmadd_ps(K_ratio_5, v43, v40);
    const __m256 v51 = _mm256_fmsub_ps(K_ratio_5, v40, v43);
    const __m256 v52 = _mm256_fmadd_ps(K_sin_5, v50, v48);
    const __m256 v53 = _mm256_fnmadd_ps(K_sin_5, v50, v48);
    const __m256 v54 = _mm256_fmadd_ps(K_sin_5, v51, v49);
    const __m256 v55 = _mm256_fnmadd_ps(K_sin_5, v51, v49);
    const __m256 v56 = PAIRLO(v28, v52);
    const __m256 v57 = PAIRHI(v28, v52);
    const __m256 v58 = PAIRLO(v36, v55);
    const __m256 v59 = PAIRHI(v36, v55);
    const __m256 v61 = LANES_LOW(v57, v59);
    const __m256 v62 = LANES_HIGH(v56, v58);
    const __m256 v63 = LANES_HIGH(v57, v59);
    const __m256 v64 = PAIRLO(v35, v46);
    const __m256 v65 = PAIRHI(v35, v46);
    const __m256 v66 = PAIRLO(v34, v54);
    const __m256 v67 = PAIRHI(v34, v54);
    const __m256 v69 = LANES_LOW(v65, v67);
    const __m256 v70 = LANES_HIGH(v64, v66);
    const __m256 v71 = LANES_HIGH(v65, v67);
    const __m256 v72 = PAIRLO(v37, v53);
    const __m256 v73 = PAIRHI(v37, v53);
    const __m256 v74 = LANES_SWAP(v72);
    const __m256 v75 = LANES_SWAP(v73);
    const __m256 v76 = _mm256_add_ps(v75, v73);
    const __m256 v77 = _mm256_sub_ps(v75, v73);
    const __m256 v78 = SWAP(v77);
    const __m256 v79 = _mm256_fnmadd_ps(W2_0, v78, v76);
    const __m256 v80 = _mm256_fmadd_ps(W2_0, v76, v78);
    const __m256 v81 = _mm256_fmadd_ps(W2_1, v79, v74);
    const __m256 v82 = _mm256_fnmadd_ps(W2_2, v79, v74);
    const __m256 v83 = _mm256_fmadd_ps(W2_3, v80, v82);
    const __m256 v84 = _mm256_fnmadd_ps(W2_3, v80, v82);
    store_first((float *)(y + 64), v81, 2);
    store_first((float *)(y + 144), v83, 2);
    store_first((float *)(y + 224), v84, 2);
    const __m256 v85 = _mm256_add_ps(v63, v61);
    const __m256 v86 = _mm256_sub_ps(v63, v61);
    const __m256 v87 = SWAP(v86);
    const __m256 v88 = _mm256_fnmadd_ps(W0_0, v87, v85);
    const __m256 v89 = _mm256_fmadd_ps(W0_0, v85, v87);
    const __m256 v90 = _mm256_fmadd_ps(W0_1, v88, v62);
    const __m256 v91 = _mm256_fnmadd_ps(W0_2, v88, v62);
    const __m256 v92 = _mm256_fmadd_ps(W0_3, v89, v91);
    const __m256 v93 = _mm256_fnmadd_ps(W0_3, v89, v91);
    _mm256_storeu_ps((float *)y, v90);
    _mm256_storeu_ps((float *)(y + 80), v92);
    _mm256_storeu_ps((float *)(y + 160), v93);
    const __m256 v94 = _mm256_add_ps(v71, v69);
    const __m256 v95 = _mm256_sub_ps(v71, v69);
    const __m256 v96 = SWAP(v95);
    const __m256 v97 = _mm256_fnmadd_ps(W1_0, v96, v94);
    const __m256 v98 = _mm256_fmadd_ps(W1_0, v94, v96);
    const __m256 v99 = _mm256_fmadd_ps(W1_1, v97, v70);
    const __m256 v100 = _mm256_fnmadd_ps(W1_2, v97, v70);
    const __m256 v101 = _mm256_fmadd_ps(W1_3, v98, v100);
    const __m256 v102 = _mm256_fnmadd_ps(W1_3, v98, v100);
    _mm256_storeu_ps((float *)(y + 32), v99);
    _mm256_storeu_ps((float *)(y + 112), v101);
    _mm256_storeu_ps((float *)(y + 192), v102);
    return 0;
}
