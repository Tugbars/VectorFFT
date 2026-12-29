/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* fcp_whole_25_bwd_avx512_f32 - the transform of 25 points, whole.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   One backward complex DFT of 25 points, not normalized, from in to out, which may be one
 *   array. The values are interleaved, and the buffers need no alignment beyond that of a number.
 *   The transform is one of 5 x 5 points: transforms of 5 points over the 5 columns, then
 *   butterflies of radix 5 under the twiddles of 4 rows, or of the rows that are left. The
 *   columns are taken in signed digits, so the legs j and -j of these butterflies have conjugate
 *   twiddles, and the constants hold the products of the twiddles and the butterfly.
 *   The kernel has the parameters of a plan's executor, so that a plan calls it without anything
 *   in between. It does not read the first two.
 *
 * Figures, the whole transform
 *   register width         256 bits (ymm): 8 floats in a register, 32 registers
 *   arithmetic             72: 22 add/sub, 0 mul, 50 fused multiply-add, 0 sign flips
 *   shuffles               22
 *   loads / stores         10 / 10
 *   values alive at once   14 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_fcp.exe --isa avx512_f32 --kernel fcp_whole_25_bwd_avx512_f32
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
static const __m256 K_quarter = { 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f };
static const __m256 K_ratio_5 = { 0.618034f, 0.618034f, 0.618034f, 0.618034f, 0.618034f, 0.618034f, 0.618034f, 0.618034f };
static const __m256 K_root_5 = { 0.559017f, 0.559017f, 0.559017f, 0.559017f, 0.559017f, 0.559017f, 0.559017f, 0.559017f };
static const __m256 K_sin_5 = { -0.95105652f, 0.95105652f, -0.95105652f, 0.95105652f, -0.95105652f, 0.95105652f, -0.95105652f, 0.95105652f };
static const __m256 W0_0 = { 0.0f, 0.0f, 0.25675636f, -0.25675636f, 0.5497547f, -0.5497547f, 0.9390625f, -0.9390625f };
static const __m256 W0_1 = { 0.0f, 0.0f, 0.5497547f, -0.5497547f, 1.5757479f, -1.5757479f, 15.894545f, -15.894545f };
static const __m256 W0_2 = { 1.0f, 1.0f, 0.90473045f, 0.90473045f, 0.611460356f, 0.611460356f, 0.08613611f, 0.08613611f };
static const __m256 W0_3 = { 1.0f, 1.0f, 0.96858316f, 0.96858316f, 0.87630668f, 0.87630668f, 0.7289686f, 0.7289686f };
static const __m256 W0_4 = { 0.25f, 0.25f, 0.24214579f, 0.24214579f, 0.21907667f, 0.21907667f, 0.18224216f, 0.18224216f };
static const __m256 W0_5 = { 0.559017f, 0.559017f, 0.54145445f, 0.54145445f, 0.48987033f, 0.48987033f, 0.40750585f, 0.40750585f };
static const __m256 W0_6 = { 0.618034f, 0.618034f, 0.55915417f, 0.55915417f, 0.37790328f, 0.37790328f, 0.053235042f, 0.053235042f };
static const __m256 W0_7 = { -0.95105652f, 0.95105652f, -0.9211773f, 0.9211773f, -0.8334172f, 0.8334172f, -0.69329036f, 0.69329036f };
static const __m256 W0_8 = { 1.618034f, 1.618034f, 1.4638846f, 1.4638846f, 0.9893636f, 0.9893636f, 0.139371148f, 0.139371148f };
static const __m256 W0_9 = { -0.58778525f, 0.58778525f, -0.5693189f, 0.5693189f, -0.51508014f, 0.51508014f, -0.42847701f, 0.42847701f };
static const __m256 W1_0 = { 1.5757479f, -1.5757479f, 1.5757479f, -1.5757479f, 1.5757479f, -1.5757479f, 1.5757479f, -1.5757479f };
static const __m256 W1_1 = { -2.1251082f, 2.1251082f, -2.1251082f, 2.1251082f, -2.1251082f, 2.1251082f, -2.1251082f, 2.1251082f };
static const __m256 W1_2 = { -0.7946211f, -0.7946211f, -0.7946211f, -0.7946211f, -0.7946211f, -0.7946211f, -0.7946211f, -0.7946211f };
static const __m256 W1_3 = { 0.5358268f, 0.5358268f, 0.5358268f, 0.5358268f, 0.5358268f, 0.5358268f, 0.5358268f, 0.5358268f };
static const __m256 W1_4 = { 0.1339567f, 0.1339567f, 0.1339567f, 0.1339567f, 0.1339567f, 0.1339567f, 0.1339567f, 0.1339567f };
static const __m256 W1_5 = { 0.2995363f, 0.2995363f, 0.2995363f, 0.2995363f, 0.2995363f, 0.2995363f, 0.2995363f, 0.2995363f };
static const __m256 W1_6 = { -0.49110286f, -0.49110286f, -0.49110286f, -0.49110286f, -0.49110286f, -0.49110286f, -0.49110286f, -0.49110286f };
static const __m256 W1_7 = { -0.5096016f, 0.5096016f, -0.5096016f, 0.5096016f, -0.5096016f, 0.5096016f, -0.5096016f, 0.5096016f };
static const __m256 W1_8 = { -1.285724f, -1.285724f, -1.285724f, -1.285724f, -1.285724f, -1.285724f, -1.285724f, -1.285724f };
static const __m256 W1_9 = { -0.3149511f, 0.3149511f, -0.3149511f, 0.3149511f, -0.3149511f, 0.3149511f, -0.3149511f, 0.3149511f };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
int fcp_whole_25_bwd_avx512_f32(const void *plan, int dir, const float *in, float *out)
{
    const char *const x = (const char *)in;
    char *const y = (char *)out;
    (void)plan;
    (void)dir;
    const __m256 v1 = _mm256_loadu_ps((const float *)(x + 24));
    const __m256 v2 = _mm256_loadu_ps((const float *)(x + 144));
    const __m256 v3 = _mm256_add_ps(v1, v2);
    const __m256 v4 = _mm256_sub_ps(v1, v2);
    const __m256 v5 = SWAP(v4);
    const __m256 v6 = _mm256_loadu_ps((const float *)(x + 64));
    const __m256 v7 = _mm256_loadu_ps((const float *)(x + 104));
    const __m256 v8 = _mm256_add_ps(v6, v7);
    const __m256 v9 = _mm256_sub_ps(v6, v7);
    const __m256 v10 = SWAP(v9);
    const __m256 v11 = _mm256_add_ps(v3, v8);
    const __m256 v12 = _mm256_sub_ps(v3, v8);
    const __m256 v0 = wrapped_2(x + 184, x);
    const __m256 v13 = _mm256_add_ps(v0, v11);
    const __m256 v14 = _mm256_fnmadd_ps(K_quarter, v11, v0);
    const __m256 v15 = _mm256_fmadd_ps(K_root_5, v12, v14);
    const __m256 v16 = _mm256_fnmadd_ps(K_root_5, v12, v14);
    const __m256 v17 = _mm256_fmadd_ps(K_ratio_5, v10, v5);
    const __m256 v18 = _mm256_fmsub_ps(K_ratio_5, v5, v10);
    const __m256 v19 = _mm256_fmadd_ps(K_sin_5, v17, v15);
    const __m256 v20 = _mm256_fnmadd_ps(K_sin_5, v17, v15);
    const __m256 v21 = _mm256_fmadd_ps(K_sin_5, v18, v16);
    const __m256 v22 = _mm256_fnmadd_ps(K_sin_5, v18, v16);
    const __m256 v23 = PAIRLO(v13, v19);
    const __m256 v24 = PAIRHI(v13, v19);
    const __m256 v25 = PAIRLO(v21, v22);
    const __m256 v26 = PAIRHI(v21, v22);
    const __m256 v27 = LANES_LOW(v23, v25);
    const __m256 v28 = LANES_LOW(v24, v26);
    const __m256 v29 = LANES_HIGH(v23, v25);
    const __m256 v30 = LANES_HIGH(v24, v26);
    const __m256 v31 = PAIRHI(v20, v20);
    const __m256 v32 = LANES_SWAP(v20);
    const __m256 v33 = LANES_SWAP(v31);
    const __m256 v35 = load_first((const float *)(x + 56), 1);
    const __m256 v36 = load_first((const float *)(x + 176), 1);
    const __m256 v37 = _mm256_add_ps(v35, v36);
    const __m256 v38 = _mm256_sub_ps(v35, v36);
    const __m256 v39 = SWAP(v38);
    const __m256 v40 = load_first((const float *)(x + 96), 1);
    const __m256 v41 = load_first((const float *)(x + 136), 1);
    const __m256 v42 = _mm256_add_ps(v40, v41);
    const __m256 v43 = _mm256_sub_ps(v40, v41);
    const __m256 v44 = SWAP(v43);
    const __m256 v45 = _mm256_add_ps(v37, v42);
    const __m256 v46 = _mm256_sub_ps(v37, v42);
    const __m256 v34 = load_first((const float *)(x + 16), 1);
    const __m256 v47 = _mm256_add_ps(v34, v45);
    const __m256 v48 = _mm256_fnmadd_ps(K_quarter, v45, v34);
    const __m256 v49 = _mm256_fmadd_ps(K_root_5, v46, v48);
    const __m256 v50 = _mm256_fnmadd_ps(K_root_5, v46, v48);
    const __m256 v51 = _mm256_fmadd_ps(K_ratio_5, v44, v39);
    const __m256 v52 = _mm256_fmsub_ps(K_ratio_5, v39, v44);
    const __m256 v53 = _mm256_fmadd_ps(K_sin_5, v51, v49);
    const __m256 v54 = _mm256_fnmadd_ps(K_sin_5, v51, v49);
    const __m256 v55 = _mm256_fmadd_ps(K_sin_5, v52, v50);
    const __m256 v56 = _mm256_fnmadd_ps(K_sin_5, v52, v50);
    const __m256 v57 = PAIRLO(v47, v53);
    const __m256 v59 = PAIRLO(v55, v56);
    const __m256 v61 = LANES_LOW(v57, v59);
    const __m256 v68 = _mm256_add_ps(v33, v31);
    const __m256 v69 = _mm256_sub_ps(v33, v31);
    const __m256 v70 = SWAP(v69);
    const __m256 v71 = _mm256_fnmadd_ps(W1_0, v70, v68);
    const __m256 v72 = _mm256_fmadd_ps(W1_0, v68, v70);
    const __m256 v73 = _mm256_add_ps(v54, v20);
    const __m256 v74 = _mm256_sub_ps(v54, v20);
    const __m256 v75 = SWAP(v74);
    const __m256 v76 = _mm256_fnmadd_ps(W1_1, v75, v73);
    const __m256 v77 = _mm256_fmadd_ps(W1_1, v73, v75);
    const __m256 v78 = _mm256_fnmadd_ps(W1_2, v76, v71);
    const __m256 v79 = _mm256_fmadd_ps(W1_2, v76, v71);
    const __m256 v80 = _mm256_fmadd_ps(W1_3, v79, v32);
    const __m256 v81 = _mm256_fnmadd_ps(W1_4, v79, v32);
    const __m256 v82 = _mm256_fnmadd_ps(W1_5, v78, v81);
    const __m256 v83 = _mm256_fmadd_ps(W1_5, v78, v81);
    const __m256 v84 = _mm256_fmadd_ps(W1_6, v77, v72);
    const __m256 v85 = _mm256_fnmadd_ps(W1_8, v77, v72);
    const __m256 v86 = _mm256_fmadd_ps(W1_7, v84, v83);
    const __m256 v87 = _mm256_fnmadd_ps(W1_7, v84, v83);
    const __m256 v88 = _mm256_fmadd_ps(W1_9, v85, v82);
    const __m256 v89 = _mm256_fnmadd_ps(W1_9, v85, v82);
    store_first((float *)(y + 32), v80, 1);
    store_first((float *)(y + 72), v86, 1);
    store_first((float *)(y + 112), v88, 1);
    store_first((float *)(y + 152), v89, 1);
    store_first((float *)(y + 192), v87, 1);
    const __m256 v90 = _mm256_add_ps(v30, v28);
    const __m256 v91 = _mm256_sub_ps(v30, v28);
    const __m256 v92 = SWAP(v91);
    const __m256 v93 = _mm256_fnmadd_ps(W0_0, v92, v90);
    const __m256 v94 = _mm256_fmadd_ps(W0_0, v90, v92);
    const __m256 v95 = _mm256_add_ps(v61, v27);
    const __m256 v96 = _mm256_sub_ps(v61, v27);
    const __m256 v97 = SWAP(v96);
    const __m256 v98 = _mm256_fnmadd_ps(W0_1, v97, v95);
    const __m256 v99 = _mm256_fmadd_ps(W0_1, v95, v97);
    const __m256 v100 = _mm256_fnmadd_ps(W0_2, v98, v93);
    const __m256 v101 = _mm256_fmadd_ps(W0_2, v98, v93);
    const __m256 v102 = _mm256_fmadd_ps(W0_3, v101, v29);
    const __m256 v103 = _mm256_fnmadd_ps(W0_4, v101, v29);
    const __m256 v104 = _mm256_fnmadd_ps(W0_5, v100, v103);
    const __m256 v105 = _mm256_fmadd_ps(W0_5, v100, v103);
    const __m256 v106 = _mm256_fmadd_ps(W0_6, v99, v94);
    const __m256 v107 = _mm256_fnmadd_ps(W0_8, v99, v94);
    const __m256 v108 = _mm256_fmadd_ps(W0_7, v106, v105);
    const __m256 v109 = _mm256_fnmadd_ps(W0_7, v106, v105);
    const __m256 v110 = _mm256_fmadd_ps(W0_9, v107, v104);
    const __m256 v111 = _mm256_fnmadd_ps(W0_9, v107, v104);
    _mm256_storeu_ps((float *)y, v102);
    _mm256_storeu_ps((float *)(y + 40), v108);
    _mm256_storeu_ps((float *)(y + 80), v110);
    _mm256_storeu_ps((float *)(y + 120), v111);
    _mm256_storeu_ps((float *)(y + 160), v109);
    return 0;
}
