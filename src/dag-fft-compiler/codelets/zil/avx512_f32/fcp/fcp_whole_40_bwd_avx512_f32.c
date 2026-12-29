/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* fcp_whole_40_bwd_avx512_f32 - the transform of 40 points, whole.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   One backward complex DFT of 40 points, not normalized, from in to out, which may be one
 *   array. The values are interleaved, and the buffers need no alignment beyond that of a number.
 *   The transform is one of 10 x 4 points: transforms of 10 points over the 4 columns, then
 *   butterflies of radix 4 under the twiddles of 4 rows, or of the rows that are left. The
 *   columns are taken in signed digits, so the legs j and -j of these butterflies have conjugate
 *   twiddles, and the constants hold the products of the twiddles and the butterfly.
 *   The kernel has the parameters of a plan's executor, so that a plan calls it without anything
 *   in between. It does not read the first two.
 *
 * Figures, the whole transform
 *   register width         256 bits (ymm): 8 floats in a register, 32 registers
 *   arithmetic             75: 30 add/sub, 0 mul, 45 fused multiply-add, 0 sign flips
 *   shuffles               30
 *   loads / stores         10 / 12
 *   values alive at once   13 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_fcp.exe --isa avx512_f32 --kernel fcp_whole_40_bwd_avx512_f32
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
static const __m256 W0_0 = { 0.0f, 0.0f, -0.3249197f, 0.3249197f, -0.72654253f, 0.72654253f, -1.3763819f, 1.3763819f };
static const __m256 W0_1 = { 1.0f, 1.0f, 0.95105652f, 0.95105652f, 0.809017f, 0.809017f, 0.58778525f, 0.58778525f };
static const __m256 W0_2 = { 0.0f, 0.0f, 0.15838444f, -0.15838444f, 0.3249197f, -0.3249197f, 0.50952545f, -0.50952545f };
static const __m256 W0_3 = { 1.0f, 1.0f, 0.98768834f, 0.98768834f, 0.95105652f, 0.95105652f, 0.8910065f, 0.8910065f };
static const __m256 W0_4 = { -1.0f, 1.0f, -0.98768834f, 0.98768834f, -0.95105652f, 0.95105652f, -0.8910065f, 0.8910065f };
static const __m256 W1_0 = { -3.0776835f, 3.0776835f, -1.0737418e+09f, 1.0737418e+09f, 3.0776835f, -3.0776835f, 1.3763819f, -1.3763819f };
static const __m256 W1_1 = { 0.309017f, 0.309017f, 9.313226e-10f, 9.313226e-10f, -0.309017f, -0.309017f, -0.58778525f, -0.58778525f };
static const __m256 W1_2 = { 0.72654253f, -0.72654253f, 1.0f, -1.0f, 1.3763819f, -1.3763819f, 1.9626105f, -1.9626105f };
static const __m256 W1_3 = { 0.809017f, 0.809017f, 0.70710678f, 0.70710678f, 0.58778525f, 0.58778525f, 0.4539905f, 0.4539905f };
static const __m256 W1_4 = { -0.809017f, 0.809017f, -0.70710678f, 0.70710678f, -0.58778525f, 0.58778525f, -0.4539905f, 0.4539905f };
static const __m256 W2_0 = { 0.72654253f, -0.72654253f, 0.3249197f, -0.3249197f, 0.72654253f, -0.72654253f, 0.72654253f, -0.72654253f };
static const __m256 W2_1 = { -0.809017f, -0.809017f, -0.95105652f, -0.95105652f, -0.809017f, -0.809017f, -0.809017f, -0.809017f };
static const __m256 W2_2 = { 3.0776835f, -3.0776835f, 6.3137515f, -6.3137515f, 3.0776835f, -3.0776835f, 3.0776835f, -3.0776835f };
static const __m256 W2_3 = { 0.309017f, 0.309017f, 0.156434465f, 0.156434465f, 0.309017f, 0.309017f, 0.309017f, 0.309017f };
static const __m256 W2_4 = { -0.309017f, 0.309017f, -0.156434465f, 0.156434465f, -0.309017f, 0.309017f, -0.309017f, 0.309017f };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
int fcp_whole_40_bwd_avx512_f32(const void *plan, int dir, const float *in, float *out)
{
    const char *const x = (const char *)in;
    char *const y = (char *)out;
    (void)plan;
    (void)dir;
    const __m256 v0 = wrapped_2(x + 304, x);
    const __m256 v1 = _mm256_loadu_ps((const float *)(x + 144));
    const __m256 v2 = _mm256_add_ps(v0, v1);
    const __m256 v3 = _mm256_sub_ps(v0, v1);
    const __m256 v4 = _mm256_loadu_ps((const float *)(x + 48));
    const __m256 v5 = _mm256_loadu_ps((const float *)(x + 208));
    const __m256 v6 = _mm256_add_ps(v4, v5);
    const __m256 v7 = _mm256_sub_ps(v4, v5);
    const __m256 v8 = _mm256_loadu_ps((const float *)(x + 112));
    const __m256 v9 = _mm256_loadu_ps((const float *)(x + 272));
    const __m256 v10 = _mm256_add_ps(v8, v9);
    const __m256 v11 = _mm256_sub_ps(v8, v9);
    const __m256 v12 = _mm256_loadu_ps((const float *)(x + 176));
    const __m256 v13 = _mm256_loadu_ps((const float *)(x + 16));
    const __m256 v14 = _mm256_add_ps(v12, v13);
    const __m256 v15 = _mm256_sub_ps(v12, v13);
    const __m256 v16 = _mm256_loadu_ps((const float *)(x + 240));
    const __m256 v17 = _mm256_loadu_ps((const float *)(x + 80));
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
    const __m256 v60 = LANES_LOW(v56, v58);
    const __m256 v61 = LANES_LOW(v57, v59);
    const __m256 v62 = LANES_HIGH(v56, v58);
    const __m256 v63 = LANES_HIGH(v57, v59);
    const __m256 v64 = PAIRLO(v35, v46);
    const __m256 v65 = PAIRHI(v35, v46);
    const __m256 v66 = PAIRLO(v34, v54);
    const __m256 v67 = PAIRHI(v34, v54);
    const __m256 v68 = LANES_LOW(v64, v66);
    const __m256 v69 = LANES_LOW(v65, v67);
    const __m256 v70 = LANES_HIGH(v64, v66);
    const __m256 v71 = LANES_HIGH(v65, v67);
    const __m256 v72 = PAIRLO(v37, v53);
    const __m256 v73 = PAIRHI(v37, v53);
    const __m256 v74 = LANES_SWAP(v72);
    const __m256 v75 = LANES_SWAP(v73);
    const __m256 v76 = SWAP(v72);
    const __m256 v77 = _mm256_fnmadd_ps(W2_0, v76, v72);
    const __m256 v78 = _mm256_fnmadd_ps(W2_1, v77, v74);
    const __m256 v79 = _mm256_fmadd_ps(W2_1, v77, v74);
    const __m256 v80 = _mm256_add_ps(v75, v73);
    const __m256 v81 = _mm256_sub_ps(v75, v73);
    const __m256 v82 = SWAP(v81);
    const __m256 v83 = _mm256_fnmadd_ps(W2_2, v82, v80);
    const __m256 v84 = _mm256_fmadd_ps(W2_2, v80, v82);
    const __m256 v85 = _mm256_fnmadd_ps(W2_3, v83, v79);
    const __m256 v86 = _mm256_fmadd_ps(W2_3, v83, v79);
    const __m256 v87 = _mm256_fmadd_ps(W2_4, v84, v78);
    const __m256 v88 = _mm256_fnmadd_ps(W2_4, v84, v78);
    store_first((float *)(y + 64), v86, 2);
    store_first((float *)(y + 144), v87, 2);
    store_first((float *)(y + 224), v85, 2);
    store_first((float *)(y + 304), v88, 2);
    const __m256 v89 = SWAP(v60);
    const __m256 v90 = _mm256_fnmadd_ps(W0_0, v89, v60);
    const __m256 v91 = _mm256_fnmadd_ps(W0_1, v90, v62);
    const __m256 v92 = _mm256_fmadd_ps(W0_1, v90, v62);
    const __m256 v93 = _mm256_add_ps(v63, v61);
    const __m256 v94 = _mm256_sub_ps(v63, v61);
    const __m256 v95 = SWAP(v94);
    const __m256 v96 = _mm256_fnmadd_ps(W0_2, v95, v93);
    const __m256 v97 = _mm256_fmadd_ps(W0_2, v93, v95);
    const __m256 v98 = _mm256_fnmadd_ps(W0_3, v96, v92);
    const __m256 v99 = _mm256_fmadd_ps(W0_3, v96, v92);
    const __m256 v100 = _mm256_fmadd_ps(W0_4, v97, v91);
    const __m256 v101 = _mm256_fnmadd_ps(W0_4, v97, v91);
    _mm256_storeu_ps((float *)y, v99);
    _mm256_storeu_ps((float *)(y + 80), v100);
    _mm256_storeu_ps((float *)(y + 160), v98);
    _mm256_storeu_ps((float *)(y + 240), v101);
    const __m256 v102 = SWAP(v68);
    const __m256 v103 = _mm256_fnmadd_ps(W1_0, v102, v68);
    const __m256 v104 = _mm256_fnmadd_ps(W1_1, v103, v70);
    const __m256 v105 = _mm256_fmadd_ps(W1_1, v103, v70);
    const __m256 v106 = _mm256_add_ps(v71, v69);
    const __m256 v107 = _mm256_sub_ps(v71, v69);
    const __m256 v108 = SWAP(v107);
    const __m256 v109 = _mm256_fnmadd_ps(W1_2, v108, v106);
    const __m256 v110 = _mm256_fmadd_ps(W1_2, v106, v108);
    const __m256 v111 = _mm256_fnmadd_ps(W1_3, v109, v105);
    const __m256 v112 = _mm256_fmadd_ps(W1_3, v109, v105);
    const __m256 v113 = _mm256_fmadd_ps(W1_4, v110, v104);
    const __m256 v114 = _mm256_fnmadd_ps(W1_4, v110, v104);
    _mm256_storeu_ps((float *)(y + 32), v112);
    _mm256_storeu_ps((float *)(y + 112), v113);
    _mm256_storeu_ps((float *)(y + 192), v111);
    _mm256_storeu_ps((float *)(y + 272), v114);
    return 0;
}
