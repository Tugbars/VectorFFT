/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* fcp_whole_27_bwd_avx512_f32 - the transform of 27 points, whole.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   One backward complex DFT of 27 points, not normalized, from in to out, which may be one
 *   array. The values are interleaved, and the buffers need no alignment beyond that of a number.
 *   The transform is one of 9 x 3 points: transforms of 9 points over the 3 columns, then
 *   butterflies of radix 3 under the twiddles of 4 rows, or of the rows that are left. The
 *   columns are taken in signed digits, so the legs j and -j of these butterflies have conjugate
 *   twiddles, and the constants hold the products of the twiddles and the butterfly.
 *   The kernel has the parameters of a plan's executor, so that a plan calls it without anything
 *   in between. It does not read the first two.
 *
 * Figures, the whole transform
 *   register width         256 bits (ymm): 8 floats in a register, 32 registers
 *   arithmetic             64: 22 add/sub, 0 mul, 42 fused multiply-add, 0 sign flips
 *   shuffles               26
 *   loads / stores         9 / 9
 *   values alive at once   10 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_fcp.exe --isa avx512_f32 --kernel fcp_whole_27_bwd_avx512_f32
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
static const __m256 K_w9_1_0 = { 0.83909963f, -0.83909963f, 0.83909963f, -0.83909963f, 0.83909963f, -0.83909963f, 0.83909963f, -0.83909963f };
static const __m256 K_w9_1_1 = { 0.76604444f, 0.76604444f, 0.76604444f, 0.76604444f, 0.76604444f, 0.76604444f, 0.76604444f, 0.76604444f };
static const __m256 K_w9_1_2 = { 0.38302222f, 0.38302222f, 0.38302222f, 0.38302222f, 0.38302222f, 0.38302222f, 0.38302222f, 0.38302222f };
static const __m256 K_w9_1_3 = { -0.66341395f, 0.66341395f, -0.66341395f, 0.66341395f, -0.66341395f, 0.66341395f, -0.66341395f, 0.66341395f };
static const __m256 K_w9_2_0 = { -0.83909963f, 0.83909963f, -0.83909963f, 0.83909963f, -0.83909963f, 0.83909963f, -0.83909963f, 0.83909963f };
static const __m256 K_w9_2_1 = { 0.76604444f, 0.76604444f, 0.76604444f, 0.76604444f, 0.76604444f, 0.76604444f, 0.76604444f, 0.76604444f };
static const __m256 K_w9_2_2 = { 0.38302222f, 0.38302222f, 0.38302222f, 0.38302222f, 0.38302222f, 0.38302222f, 0.38302222f, 0.38302222f };
static const __m256 K_w9_2_3 = { -0.66341395f, 0.66341395f, -0.66341395f, 0.66341395f, -0.66341395f, 0.66341395f, -0.66341395f, 0.66341395f };
static const __m256 W0_0 = { 0.0f, 0.0f, 0.23700435f, -0.23700435f, 0.5022189f, -0.5022189f, 0.83909963f, -0.83909963f };
static const __m256 W0_1 = { 1.0f, 1.0f, 0.9730449f, 0.9730449f, 0.89363264f, 0.89363264f, 0.76604444f, 0.76604444f };
static const __m256 W0_2 = { 0.5f, 0.5f, 0.48652244f, 0.48652244f, 0.44681632f, 0.44681632f, 0.38302222f, 0.38302222f };
static const __m256 W0_3 = { -0.8660254f, 0.8660254f, -0.8426816f, 0.8426816f, -0.77390857f, 0.77390857f, -0.66341395f, 0.66341395f };
static const __m256 W1_0 = { 1.3432331f, -1.3432331f, 2.3182606f, -2.3182606f, 5.671282f, -5.671282f, -17.169337f, 17.169337f };
static const __m256 W1_1 = { 0.5971586f, 0.5971586f, 0.39607977f, 0.39607977f, 0.17364818f, 0.17364818f, -0.05814483f, -0.05814483f };
static const __m256 W1_2 = { 0.2985793f, 0.2985793f, 0.198039883f, 0.198039883f, 0.08682409f, 0.08682409f, -0.0290724145f, -0.0290724145f };
static const __m256 W1_3 = { -0.5171545f, 0.5171545f, -0.34301514f, 0.34301514f, -0.15038373f, 0.15038373f, 0.050354899f, -0.050354899f };
static const __m256 W2_0 = { -3.3402326f, 3.3402326f, -3.3402326f, 3.3402326f, -3.3402326f, 3.3402326f, -3.3402326f, 3.3402326f };
static const __m256 W2_1 = { -0.286803233f, -0.286803233f, -0.286803233f, -0.286803233f, -0.286803233f, -0.286803233f, -0.286803233f, -0.286803233f };
static const __m256 W2_2 = { -0.14340162f, -0.14340162f, -0.14340162f, -0.14340162f, -0.14340162f, -0.14340162f, -0.14340162f, -0.14340162f };
static const __m256 W2_3 = { 0.24837889f, -0.24837889f, 0.24837889f, -0.24837889f, 0.24837889f, -0.24837889f, 0.24837889f, -0.24837889f };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
int fcp_whole_27_bwd_avx512_f32(const void *plan, int dir, const float *in, float *out)
{
    const char *const x = (const char *)in;
    char *const y = (char *)out;
    (void)plan;
    (void)dir;
    const __m256 v1 = _mm256_loadu_ps((const float *)(x + 56));
    const __m256 v2 = _mm256_loadu_ps((const float *)(x + 128));
    const __m256 v3 = _mm256_add_ps(v1, v2);
    const __m256 v4 = _mm256_sub_ps(v1, v2);
    const __m256 v5 = SWAP(v4);
    const __m256 v0 = wrapped_2(x + 200, x);
    const __m256 v6 = _mm256_add_ps(v0, v3);
    const __m256 v7 = _mm256_fnmadd_ps(K_half, v3, v0);
    const __m256 v8 = _mm256_fmadd_ps(K_sin_3, v5, v7);
    const __m256 v9 = _mm256_fnmadd_ps(K_sin_3, v5, v7);
    const __m256 v11 = _mm256_loadu_ps((const float *)(x + 80));
    const __m256 v12 = _mm256_loadu_ps((const float *)(x + 152));
    const __m256 v13 = _mm256_add_ps(v11, v12);
    const __m256 v14 = _mm256_sub_ps(v11, v12);
    const __m256 v15 = SWAP(v14);
    const __m256 v10 = _mm256_loadu_ps((const float *)(x + 8));
    const __m256 v16 = _mm256_add_ps(v10, v13);
    const __m256 v17 = _mm256_fnmadd_ps(K_half, v13, v10);
    const __m256 v18 = _mm256_fmadd_ps(K_sin_3, v15, v17);
    const __m256 v19 = _mm256_fnmadd_ps(K_sin_3, v15, v17);
    const __m256 v21 = _mm256_loadu_ps((const float *)(x + 32));
    const __m256 v22 = _mm256_loadu_ps((const float *)(x + 104));
    const __m256 v23 = _mm256_add_ps(v21, v22);
    const __m256 v24 = _mm256_sub_ps(v21, v22);
    const __m256 v25 = SWAP(v24);
    const __m256 v20 = _mm256_loadu_ps((const float *)(x + 176));
    const __m256 v26 = _mm256_add_ps(v20, v23);
    const __m256 v27 = _mm256_fnmadd_ps(K_half, v23, v20);
    const __m256 v28 = _mm256_fmadd_ps(K_sin_3, v25, v27);
    const __m256 v29 = _mm256_fnmadd_ps(K_sin_3, v25, v27);
    const __m256 v30 = _mm256_add_ps(v16, v26);
    const __m256 v31 = _mm256_sub_ps(v16, v26);
    const __m256 v32 = SWAP(v31);
    const __m256 v33 = _mm256_add_ps(v6, v30);
    const __m256 v34 = _mm256_fnmadd_ps(K_half, v30, v6);
    const __m256 v35 = _mm256_fmadd_ps(K_sin_3, v32, v34);
    const __m256 v36 = _mm256_fnmadd_ps(K_sin_3, v32, v34);
    const __m256 v37 = _mm256_add_ps(v18, v28);
    const __m256 v38 = _mm256_sub_ps(v18, v28);
    const __m256 v39 = SWAP(v38);
    const __m256 v40 = _mm256_fnmadd_ps(K_w9_1_0, v39, v37);
    const __m256 v41 = _mm256_fmadd_ps(K_w9_1_0, v37, v39);
    const __m256 v42 = _mm256_fmadd_ps(K_w9_1_1, v40, v8);
    const __m256 v43 = _mm256_fnmadd_ps(K_w9_1_2, v40, v8);
    const __m256 v44 = _mm256_fmadd_ps(K_w9_1_3, v41, v43);
    const __m256 v45 = _mm256_fnmadd_ps(K_w9_1_3, v41, v43);
    const __m256 v46 = _mm256_add_ps(v19, v29);
    const __m256 v47 = _mm256_sub_ps(v19, v29);
    const __m256 v48 = SWAP(v47);
    const __m256 v49 = _mm256_fnmadd_ps(K_w9_2_0, v48, v46);
    const __m256 v50 = _mm256_fmadd_ps(K_w9_2_0, v46, v48);
    const __m256 v51 = _mm256_fmadd_ps(K_w9_2_1, v49, v9);
    const __m256 v52 = _mm256_fnmadd_ps(K_w9_2_2, v49, v9);
    const __m256 v53 = _mm256_fmadd_ps(K_w9_2_3, v50, v52);
    const __m256 v54 = _mm256_fnmadd_ps(K_w9_2_3, v50, v52);
    const __m256 v55 = PAIRLO(v33, v42);
    const __m256 v56 = PAIRHI(v33, v42);
    const __m256 v57 = PAIRLO(v53, v35);
    const __m256 v58 = PAIRHI(v53, v35);
    const __m256 v60 = LANES_LOW(v56, v58);
    const __m256 v61 = LANES_HIGH(v55, v57);
    const __m256 v62 = LANES_HIGH(v56, v58);
    const __m256 v63 = PAIRLO(v44, v54);
    const __m256 v64 = PAIRHI(v44, v54);
    const __m256 v65 = PAIRLO(v36, v45);
    const __m256 v66 = PAIRHI(v36, v45);
    const __m256 v68 = LANES_LOW(v64, v66);
    const __m256 v69 = LANES_HIGH(v63, v65);
    const __m256 v70 = LANES_HIGH(v64, v66);
    const __m256 v71 = PAIRHI(v51, v51);
    const __m256 v72 = LANES_SWAP(v51);
    const __m256 v73 = LANES_SWAP(v71);
    const __m256 v74 = _mm256_add_ps(v73, v71);
    const __m256 v75 = _mm256_sub_ps(v73, v71);
    const __m256 v76 = SWAP(v75);
    const __m256 v77 = _mm256_fnmadd_ps(W2_0, v76, v74);
    const __m256 v78 = _mm256_fmadd_ps(W2_0, v74, v76);
    const __m256 v79 = _mm256_fmadd_ps(W2_1, v77, v72);
    const __m256 v80 = _mm256_fnmadd_ps(W2_2, v77, v72);
    const __m256 v81 = _mm256_fmadd_ps(W2_3, v78, v80);
    const __m256 v82 = _mm256_fnmadd_ps(W2_3, v78, v80);
    store_first((float *)(y + 64), v79, 1);
    store_first((float *)(y + 136), v81, 1);
    store_first((float *)(y + 208), v82, 1);
    const __m256 v83 = _mm256_add_ps(v62, v60);
    const __m256 v84 = _mm256_sub_ps(v62, v60);
    const __m256 v85 = SWAP(v84);
    const __m256 v86 = _mm256_fnmadd_ps(W0_0, v85, v83);
    const __m256 v87 = _mm256_fmadd_ps(W0_0, v83, v85);
    const __m256 v88 = _mm256_fmadd_ps(W0_1, v86, v61);
    const __m256 v89 = _mm256_fnmadd_ps(W0_2, v86, v61);
    const __m256 v90 = _mm256_fmadd_ps(W0_3, v87, v89);
    const __m256 v91 = _mm256_fnmadd_ps(W0_3, v87, v89);
    _mm256_storeu_ps((float *)y, v88);
    _mm256_storeu_ps((float *)(y + 72), v90);
    _mm256_storeu_ps((float *)(y + 144), v91);
    const __m256 v92 = _mm256_add_ps(v70, v68);
    const __m256 v93 = _mm256_sub_ps(v70, v68);
    const __m256 v94 = SWAP(v93);
    const __m256 v95 = _mm256_fnmadd_ps(W1_0, v94, v92);
    const __m256 v96 = _mm256_fmadd_ps(W1_0, v92, v94);
    const __m256 v97 = _mm256_fmadd_ps(W1_1, v95, v69);
    const __m256 v98 = _mm256_fnmadd_ps(W1_2, v95, v69);
    const __m256 v99 = _mm256_fmadd_ps(W1_3, v96, v98);
    const __m256 v100 = _mm256_fnmadd_ps(W1_3, v96, v98);
    _mm256_storeu_ps((float *)(y + 32), v97);
    _mm256_storeu_ps((float *)(y + 104), v99);
    _mm256_storeu_ps((float *)(y + 176), v100);
    return 0;
}
