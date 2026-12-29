/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* fcp_whole_81_bwd_avx512_f32 - the transform of 81 points, whole.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   One backward complex DFT of 81 points, not normalized, from in to out, which may be one
 *   array. The values are interleaved, and the buffers need no alignment beyond that of a number.
 *   The transform is one of 9 x 9 points: transforms of 9 points over the 9 columns, then
 *   butterflies of radix 9 under the twiddles of 4 rows, or of the rows that are left. The
 *   columns are taken in signed digits, so the legs j and -j of these butterflies have conjugate
 *   twiddles, and the constants hold the products of the twiddles and the butterfly.
 *   The kernel has the parameters of a plan's executor, so that a plan calls it without anything
 *   in between. It does not read the first two.
 *
 * Figures, the whole transform
 *   register width         256 bits (ymm): 8 floats in a register, 32 registers
 *   arithmetic             264: 84 add/sub, 0 mul, 180 fused multiply-add, 0 sign flips
 *   shuffles               80
 *   loads / stores         27 / 27
 *   values alive at once   34 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_fcp.exe --isa avx512_f32 --kernel fcp_whole_81_bwd_avx512_f32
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
static const __m256 W0_10 = { 0.38302222f, 0.38302222f, 0.35696487f, 0.35696487f, 0.32876068f, 0.32876068f, 0.2985793f, 0.2985793f };
static const __m256 W0_11 = { -0.66341395f, 0.66341395f, -0.6182813f, 0.6182813f, -0.56943021f, 0.56943021f, -0.5171545f, 0.5171545f };
static const __m256 W0_12 = { -0.83909963f, 0.83909963f, -0.714757f, 0.714757f, -0.6035031f, 0.6035031f, -0.5022189f, 0.5022189f };
static const __m256 W0_13 = { 0.76604444f, 0.76604444f, 0.8135521f, 0.8135521f, 0.8561669f, 0.8561669f, 0.89363264f, 0.89363264f };
static const __m256 W0_14 = { 0.38302222f, 0.38302222f, 0.40677604f, 0.40677604f, 0.42808345f, 0.42808345f, 0.44681632f, 0.44681632f };
static const __m256 W0_15 = { -0.66341395f, 0.66341395f, -0.70455676f, 0.70455676f, -0.7414623f, 0.7414623f, -0.77390857f, 0.77390857f };
static const __m256 W0_2 = { 0.5f, 0.5f, 0.48652244f, 0.48652244f, 0.44681632f, 0.44681632f, 0.38302222f, 0.38302222f };
static const __m256 W0_3 = { -0.8660254f, 0.8660254f, -0.8426816f, 0.8426816f, -0.77390857f, 0.77390857f, -0.66341395f, 0.66341395f };
static const __m256 W0_4 = { 0.0f, 0.0f, 0.07772615f, -0.07772615f, 0.15639715f, -0.15639715f, 0.23700435f, -0.23700435f };
static const __m256 W0_5 = { 1.0f, 1.0f, 0.99699294f, 0.99699294f, 0.98798985f, 0.98798985f, 0.9730449f, 0.9730449f };
static const __m256 W0_6 = { 0.5f, 0.5f, 0.49849647f, 0.49849647f, 0.49399492f, 0.49399492f, 0.48652244f, 0.48652244f };
static const __m256 W0_7 = { -0.8660254f, 0.8660254f, -0.8634212f, 0.8634212f, -0.8556243f, 0.8556243f, -0.8426816f, 0.8426816f };
static const __m256 W0_8 = { 0.83909963f, -0.83909963f, 0.980793086f, -0.980793086f, 1.14587287f, -1.14587287f, 1.3432331f, -1.3432331f };
static const __m256 W0_9 = { 0.76604444f, 0.76604444f, 0.7139297f, 0.7139297f, 0.65752137f, 0.65752137f, 0.5971586f, 0.5971586f };
static const __m256 W1_0 = { 1.3432331f, -1.3432331f, 2.3182606f, -2.3182606f, 5.671282f, -5.671282f, -17.169337f, 17.169337f };
static const __m256 W1_1 = { 0.5971586f, 0.5971586f, 0.39607977f, 0.39607977f, 0.17364818f, 0.17364818f, -0.05814483f, -0.05814483f };
static const __m256 W1_10 = { 0.26660222f, 0.26660222f, 0.23302176f, 0.23302176f, 0.198039883f, 0.198039883f, 0.161866971f, 0.161866971f };
static const __m256 W1_11 = { -0.4617686f, 0.4617686f, -0.40360553f, 0.40360553f, -0.34301514f, 0.34301514f, -0.28036182f, 0.28036182f };
static const __m256 W1_12 = { -0.40854496f, 0.40854496f, -0.3206371f, 0.3206371f, -0.23700435f, 0.23700435f, -0.15639715f, 0.15639715f };
static const __m256 W1_13 = { 0.92572397f, 0.92572397f, 0.952247885f, 0.952247885f, 0.9730449f, 0.9730449f, 0.98798985f, 0.98798985f };
static const __m256 W1_14 = { 0.46286198f, 0.46286198f, 0.47612394f, 0.47612394f, 0.48652244f, 0.48652244f, 0.49399492f, 0.49399492f };
static const __m256 W1_15 = { -0.8017005f, 0.8017005f, -0.82467086f, 0.82467086f, -0.8426816f, 0.8426816f, -0.8556243f, 0.8556243f };
static const __m256 W1_2 = { 0.2985793f, 0.2985793f, 0.198039883f, 0.198039883f, 0.08682409f, 0.08682409f, -0.0290724145f, -0.0290724145f };
static const __m256 W1_3 = { -0.5171545f, 0.5171545f, -0.34301514f, 0.34301514f, -0.15038373f, 0.15038373f, 0.050354899f, -0.050354899f };
static const __m256 W1_4 = { 0.3206371f, -0.3206371f, 0.40854496f, -0.40854496f, 0.5022189f, -0.5022189f, 0.6035031f, -0.6035031f };
static const __m256 W1_5 = { 0.952247885f, 0.952247885f, 0.92572397f, 0.92572397f, 0.89363264f, 0.89363264f, 0.8561669f, 0.8561669f };
static const __m256 W1_6 = { 0.47612394f, 0.47612394f, 0.46286198f, 0.46286198f, 0.44681632f, 0.44681632f, 0.42808345f, 0.42808345f };
static const __m256 W1_7 = { -0.82467086f, 0.82467086f, -0.8017005f, 0.8017005f, -0.77390857f, 0.77390857f, -0.7414623f, 0.7414623f };
static const __m256 W1_8 = { 1.586608f, -1.586608f, 1.89845317f, -1.89845317f, 2.3182606f, -2.3182606f, 2.9226103f, -2.9226103f };
static const __m256 W1_9 = { 0.53320443f, 0.53320443f, 0.46604352f, 0.46604352f, 0.39607977f, 0.39607977f, 0.323733942f, 0.323733942f };
static const __m256 W2_0 = { -3.3402326f, 3.3402326f, -3.3402326f, 3.3402326f, -3.3402326f, 3.3402326f, -3.3402326f, 3.3402326f };
static const __m256 W2_1 = { -0.286803233f, -0.286803233f, -0.286803233f, -0.286803233f, -0.286803233f, -0.286803233f, -0.286803233f, -0.286803233f };
static const __m256 W2_10 = { 0.12472057f, 0.12472057f, 0.12472057f, 0.12472057f, 0.12472057f, 0.12472057f, 0.12472057f, 0.12472057f };
static const __m256 W2_11 = { -0.21602237f, 0.21602237f, -0.21602237f, 0.21602237f, -0.21602237f, 0.21602237f, -0.21602237f, 0.21602237f };
static const __m256 W2_12 = { -0.07772615f, 0.07772615f, -0.07772615f, 0.07772615f, -0.07772615f, 0.07772615f, -0.07772615f, 0.07772615f };
static const __m256 W2_13 = { 0.99699294f, 0.99699294f, 0.99699294f, 0.99699294f, 0.99699294f, 0.99699294f, 0.99699294f, 0.99699294f };
static const __m256 W2_14 = { 0.49849647f, 0.49849647f, 0.49849647f, 0.49849647f, 0.49849647f, 0.49849647f, 0.49849647f, 0.49849647f };
static const __m256 W2_15 = { -0.8634212f, 0.8634212f, -0.8634212f, 0.8634212f, -0.8634212f, 0.8634212f, -0.8634212f, 0.8634212f };
static const __m256 W2_2 = { -0.14340162f, -0.14340162f, -0.14340162f, -0.14340162f, -0.14340162f, -0.14340162f, -0.14340162f, -0.14340162f };
static const __m256 W2_3 = { 0.24837889f, -0.24837889f, 0.24837889f, -0.24837889f, 0.24837889f, -0.24837889f, 0.24837889f, -0.24837889f };
static const __m256 W2_4 = { 0.714757f, -0.714757f, 0.714757f, -0.714757f, 0.714757f, -0.714757f, 0.714757f, -0.714757f };
static const __m256 W2_5 = { 0.8135521f, 0.8135521f, 0.8135521f, 0.8135521f, 0.8135521f, 0.8135521f, 0.8135521f, 0.8135521f };
static const __m256 W2_6 = { 0.40677604f, 0.40677604f, 0.40677604f, 0.40677604f, 0.40677604f, 0.40677604f, 0.40677604f, 0.40677604f };
static const __m256 W2_7 = { -0.70455676f, 0.70455676f, -0.70455676f, 0.70455676f, -0.70455676f, 0.70455676f, -0.70455676f, 0.70455676f };
static const __m256 W2_8 = { 3.8822383f, -3.8822383f, 3.8822383f, -3.8822383f, 3.8822383f, -3.8822383f, 3.8822383f, -3.8822383f };
static const __m256 W2_9 = { 0.24944114f, 0.24944114f, 0.24944114f, 0.24944114f, 0.24944114f, 0.24944114f, 0.24944114f, 0.24944114f };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
int fcp_whole_81_bwd_avx512_f32(const void *plan, int dir, const float *in, float *out)
{
    const char *const x = (const char *)in;
    char *const y = (char *)out;
    (void)plan;
    (void)dir;
    const __m256 v1 = _mm256_loadu_ps((const float *)(x + 184));
    const __m256 v2 = _mm256_loadu_ps((const float *)(x + 400));
    const __m256 v3 = _mm256_add_ps(v1, v2);
    const __m256 v4 = _mm256_sub_ps(v1, v2);
    const __m256 v5 = SWAP(v4);
    const __m256 v0 = _mm256_loadu_ps((const float *)(x + 616));
    const __m256 v6 = _mm256_add_ps(v0, v3);
    const __m256 v7 = _mm256_fnmadd_ps(K_half, v3, v0);
    const __m256 v8 = _mm256_fmadd_ps(K_sin_3, v5, v7);
    const __m256 v9 = _mm256_fnmadd_ps(K_sin_3, v5, v7);
    const __m256 v11 = _mm256_loadu_ps((const float *)(x + 256));
    const __m256 v12 = _mm256_loadu_ps((const float *)(x + 472));
    const __m256 v13 = _mm256_add_ps(v11, v12);
    const __m256 v14 = _mm256_sub_ps(v11, v12);
    const __m256 v15 = SWAP(v14);
    const __m256 v10 = _mm256_loadu_ps((const float *)(x + 40));
    const __m256 v16 = _mm256_add_ps(v10, v13);
    const __m256 v17 = _mm256_fnmadd_ps(K_half, v13, v10);
    const __m256 v18 = _mm256_fmadd_ps(K_sin_3, v15, v17);
    const __m256 v19 = _mm256_fnmadd_ps(K_sin_3, v15, v17);
    const __m256 v21 = _mm256_loadu_ps((const float *)(x + 112));
    const __m256 v22 = _mm256_loadu_ps((const float *)(x + 328));
    const __m256 v23 = _mm256_add_ps(v21, v22);
    const __m256 v24 = _mm256_sub_ps(v21, v22);
    const __m256 v25 = SWAP(v24);
    const __m256 v20 = _mm256_loadu_ps((const float *)(x + 544));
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
    const __m256 v59 = LANES_LOW(v55, v57);
    const __m256 v60 = LANES_LOW(v56, v58);
    const __m256 v61 = LANES_HIGH(v55, v57);
    const __m256 v62 = LANES_HIGH(v56, v58);
    const __m256 v63 = PAIRLO(v44, v54);
    const __m256 v64 = PAIRHI(v44, v54);
    const __m256 v65 = PAIRLO(v36, v45);
    const __m256 v66 = PAIRHI(v36, v45);
    const __m256 v67 = LANES_LOW(v63, v65);
    const __m256 v68 = LANES_LOW(v64, v66);
    const __m256 v69 = LANES_HIGH(v63, v65);
    const __m256 v70 = LANES_HIGH(v64, v66);
    const __m256 v71 = PAIRHI(v51, v51);
    const __m256 v72 = LANES_SWAP(v51);
    const __m256 v73 = LANES_SWAP(v71);
    const __m256 v75 = _mm256_loadu_ps((const float *)(x + 216));
    const __m256 v76 = _mm256_loadu_ps((const float *)(x + 432));
    const __m256 v77 = _mm256_add_ps(v75, v76);
    const __m256 v78 = _mm256_sub_ps(v75, v76);
    const __m256 v79 = SWAP(v78);
    const __m256 v74 = _mm256_loadu_ps((const float *)x);
    const __m256 v80 = _mm256_add_ps(v74, v77);
    const __m256 v81 = _mm256_fnmadd_ps(K_half, v77, v74);
    const __m256 v82 = _mm256_fmadd_ps(K_sin_3, v79, v81);
    const __m256 v83 = _mm256_fnmadd_ps(K_sin_3, v79, v81);
    const __m256 v85 = _mm256_loadu_ps((const float *)(x + 288));
    const __m256 v86 = _mm256_loadu_ps((const float *)(x + 504));
    const __m256 v87 = _mm256_add_ps(v85, v86);
    const __m256 v88 = _mm256_sub_ps(v85, v86);
    const __m256 v89 = SWAP(v88);
    const __m256 v84 = _mm256_loadu_ps((const float *)(x + 72));
    const __m256 v90 = _mm256_add_ps(v84, v87);
    const __m256 v91 = _mm256_fnmadd_ps(K_half, v87, v84);
    const __m256 v92 = _mm256_fmadd_ps(K_sin_3, v89, v91);
    const __m256 v93 = _mm256_fnmadd_ps(K_sin_3, v89, v91);
    const __m256 v95 = _mm256_loadu_ps((const float *)(x + 144));
    const __m256 v96 = _mm256_loadu_ps((const float *)(x + 360));
    const __m256 v97 = _mm256_add_ps(v95, v96);
    const __m256 v98 = _mm256_sub_ps(v95, v96);
    const __m256 v99 = SWAP(v98);
    const __m256 v94 = _mm256_loadu_ps((const float *)(x + 576));
    const __m256 v100 = _mm256_add_ps(v94, v97);
    const __m256 v101 = _mm256_fnmadd_ps(K_half, v97, v94);
    const __m256 v102 = _mm256_fmadd_ps(K_sin_3, v99, v101);
    const __m256 v103 = _mm256_fnmadd_ps(K_sin_3, v99, v101);
    const __m256 v104 = _mm256_add_ps(v90, v100);
    const __m256 v105 = _mm256_sub_ps(v90, v100);
    const __m256 v106 = SWAP(v105);
    const __m256 v107 = _mm256_add_ps(v80, v104);
    const __m256 v108 = _mm256_fnmadd_ps(K_half, v104, v80);
    const __m256 v109 = _mm256_fmadd_ps(K_sin_3, v106, v108);
    const __m256 v110 = _mm256_fnmadd_ps(K_sin_3, v106, v108);
    const __m256 v111 = _mm256_add_ps(v92, v102);
    const __m256 v112 = _mm256_sub_ps(v92, v102);
    const __m256 v113 = SWAP(v112);
    const __m256 v114 = _mm256_fnmadd_ps(K_w9_1_0, v113, v111);
    const __m256 v115 = _mm256_fmadd_ps(K_w9_1_0, v111, v113);
    const __m256 v116 = _mm256_fmadd_ps(K_w9_1_1, v114, v82);
    const __m256 v117 = _mm256_fnmadd_ps(K_w9_1_2, v114, v82);
    const __m256 v118 = _mm256_fmadd_ps(K_w9_1_3, v115, v117);
    const __m256 v119 = _mm256_fnmadd_ps(K_w9_1_3, v115, v117);
    const __m256 v120 = _mm256_add_ps(v93, v103);
    const __m256 v121 = _mm256_sub_ps(v93, v103);
    const __m256 v122 = SWAP(v121);
    const __m256 v123 = _mm256_fnmadd_ps(K_w9_2_0, v122, v120);
    const __m256 v124 = _mm256_fmadd_ps(K_w9_2_0, v120, v122);
    const __m256 v125 = _mm256_fmadd_ps(K_w9_2_1, v123, v83);
    const __m256 v126 = _mm256_fnmadd_ps(K_w9_2_2, v123, v83);
    const __m256 v127 = _mm256_fmadd_ps(K_w9_2_3, v124, v126);
    const __m256 v128 = _mm256_fnmadd_ps(K_w9_2_3, v124, v126);
    const __m256 v129 = PAIRLO(v107, v116);
    const __m256 v130 = PAIRHI(v107, v116);
    const __m256 v131 = PAIRLO(v127, v109);
    const __m256 v132 = PAIRHI(v127, v109);
    const __m256 v133 = LANES_LOW(v129, v131);
    const __m256 v134 = LANES_LOW(v130, v132);
    const __m256 v135 = LANES_HIGH(v129, v131);
    const __m256 v136 = LANES_HIGH(v130, v132);
    const __m256 v137 = PAIRLO(v118, v128);
    const __m256 v138 = PAIRHI(v118, v128);
    const __m256 v139 = PAIRLO(v110, v119);
    const __m256 v140 = PAIRHI(v110, v119);
    const __m256 v141 = LANES_LOW(v137, v139);
    const __m256 v142 = LANES_LOW(v138, v140);
    const __m256 v143 = LANES_HIGH(v137, v139);
    const __m256 v144 = LANES_HIGH(v138, v140);
    const __m256 v145 = PAIRHI(v125, v125);
    const __m256 v146 = LANES_SWAP(v125);
    const __m256 v147 = LANES_SWAP(v145);
    const __m256 v149 = load_first((const float *)(x + 248), 1);
    const __m256 v150 = load_first((const float *)(x + 464), 1);
    const __m256 v151 = _mm256_add_ps(v149, v150);
    const __m256 v152 = _mm256_sub_ps(v149, v150);
    const __m256 v153 = SWAP(v152);
    const __m256 v148 = load_first((const float *)(x + 32), 1);
    const __m256 v154 = _mm256_add_ps(v148, v151);
    const __m256 v155 = _mm256_fnmadd_ps(K_half, v151, v148);
    const __m256 v156 = _mm256_fmadd_ps(K_sin_3, v153, v155);
    const __m256 v157 = _mm256_fnmadd_ps(K_sin_3, v153, v155);
    const __m256 v159 = load_first((const float *)(x + 320), 1);
    const __m256 v160 = load_first((const float *)(x + 536), 1);
    const __m256 v161 = _mm256_add_ps(v159, v160);
    const __m256 v162 = _mm256_sub_ps(v159, v160);
    const __m256 v163 = SWAP(v162);
    const __m256 v158 = load_first((const float *)(x + 104), 1);
    const __m256 v164 = _mm256_add_ps(v158, v161);
    const __m256 v165 = _mm256_fnmadd_ps(K_half, v161, v158);
    const __m256 v166 = _mm256_fmadd_ps(K_sin_3, v163, v165);
    const __m256 v167 = _mm256_fnmadd_ps(K_sin_3, v163, v165);
    const __m256 v169 = load_first((const float *)(x + 176), 1);
    const __m256 v170 = load_first((const float *)(x + 392), 1);
    const __m256 v171 = _mm256_add_ps(v169, v170);
    const __m256 v172 = _mm256_sub_ps(v169, v170);
    const __m256 v173 = SWAP(v172);
    const __m256 v168 = load_first((const float *)(x + 608), 1);
    const __m256 v174 = _mm256_add_ps(v168, v171);
    const __m256 v175 = _mm256_fnmadd_ps(K_half, v171, v168);
    const __m256 v176 = _mm256_fmadd_ps(K_sin_3, v173, v175);
    const __m256 v177 = _mm256_fnmadd_ps(K_sin_3, v173, v175);
    const __m256 v178 = _mm256_add_ps(v164, v174);
    const __m256 v179 = _mm256_sub_ps(v164, v174);
    const __m256 v180 = SWAP(v179);
    const __m256 v181 = _mm256_add_ps(v154, v178);
    const __m256 v182 = _mm256_fnmadd_ps(K_half, v178, v154);
    const __m256 v183 = _mm256_fmadd_ps(K_sin_3, v180, v182);
    const __m256 v184 = _mm256_fnmadd_ps(K_sin_3, v180, v182);
    const __m256 v185 = _mm256_add_ps(v166, v176);
    const __m256 v186 = _mm256_sub_ps(v166, v176);
    const __m256 v187 = SWAP(v186);
    const __m256 v188 = _mm256_fnmadd_ps(K_w9_1_0, v187, v185);
    const __m256 v189 = _mm256_fmadd_ps(K_w9_1_0, v185, v187);
    const __m256 v190 = _mm256_fmadd_ps(K_w9_1_1, v188, v156);
    const __m256 v191 = _mm256_fnmadd_ps(K_w9_1_2, v188, v156);
    const __m256 v192 = _mm256_fmadd_ps(K_w9_1_3, v189, v191);
    const __m256 v193 = _mm256_fnmadd_ps(K_w9_1_3, v189, v191);
    const __m256 v194 = _mm256_add_ps(v167, v177);
    const __m256 v195 = _mm256_sub_ps(v167, v177);
    const __m256 v196 = SWAP(v195);
    const __m256 v197 = _mm256_fnmadd_ps(K_w9_2_0, v196, v194);
    const __m256 v198 = _mm256_fmadd_ps(K_w9_2_0, v194, v196);
    const __m256 v199 = _mm256_fmadd_ps(K_w9_2_1, v197, v157);
    const __m256 v200 = _mm256_fnmadd_ps(K_w9_2_2, v197, v157);
    const __m256 v201 = _mm256_fmadd_ps(K_w9_2_3, v198, v200);
    const __m256 v202 = _mm256_fnmadd_ps(K_w9_2_3, v198, v200);
    const __m256 v203 = PAIRLO(v181, v190);
    const __m256 v205 = PAIRLO(v201, v183);
    const __m256 v207 = LANES_LOW(v203, v205);
    const __m256 v211 = PAIRLO(v192, v202);
    const __m256 v213 = PAIRLO(v184, v193);
    const __m256 v215 = LANES_LOW(v211, v213);
    const __m256 v222 = _mm256_add_ps(v147, v71);
    const __m256 v223 = _mm256_sub_ps(v147, v71);
    const __m256 v224 = SWAP(v223);
    const __m256 v225 = _mm256_fnmadd_ps(W2_0, v224, v222);
    const __m256 v226 = _mm256_fmadd_ps(W2_0, v222, v224);
    const __m256 v227 = _mm256_fmadd_ps(W2_1, v225, v125);
    const __m256 v228 = _mm256_fnmadd_ps(W2_2, v225, v125);
    const __m256 v229 = _mm256_fmadd_ps(W2_3, v226, v228);
    const __m256 v230 = _mm256_fnmadd_ps(W2_3, v226, v228);
    const __m256 v231 = _mm256_add_ps(v199, v72);
    const __m256 v232 = _mm256_sub_ps(v199, v72);
    const __m256 v233 = SWAP(v232);
    const __m256 v234 = _mm256_fnmadd_ps(W2_0, v233, v231);
    const __m256 v235 = _mm256_fmadd_ps(W2_0, v231, v233);
    const __m256 v236 = _mm256_fmadd_ps(W2_1, v234, v145);
    const __m256 v237 = _mm256_fnmadd_ps(W2_2, v234, v145);
    const __m256 v238 = _mm256_fmadd_ps(W2_3, v235, v237);
    const __m256 v239 = _mm256_fnmadd_ps(W2_3, v235, v237);
    const __m256 v240 = _mm256_add_ps(v146, v51);
    const __m256 v241 = _mm256_sub_ps(v146, v51);
    const __m256 v242 = SWAP(v241);
    const __m256 v243 = _mm256_fnmadd_ps(W2_0, v242, v240);
    const __m256 v244 = _mm256_fmadd_ps(W2_0, v240, v242);
    const __m256 v245 = _mm256_fmadd_ps(W2_1, v243, v73);
    const __m256 v246 = _mm256_fnmadd_ps(W2_2, v243, v73);
    const __m256 v247 = _mm256_fmadd_ps(W2_3, v244, v246);
    const __m256 v248 = _mm256_fnmadd_ps(W2_3, v244, v246);
    const __m256 v249 = _mm256_add_ps(v236, v245);
    const __m256 v250 = _mm256_sub_ps(v236, v245);
    const __m256 v251 = SWAP(v250);
    const __m256 v252 = _mm256_fnmadd_ps(W2_4, v251, v249);
    const __m256 v253 = _mm256_fmadd_ps(W2_4, v249, v251);
    const __m256 v254 = _mm256_fmadd_ps(W2_5, v252, v227);
    const __m256 v255 = _mm256_fnmadd_ps(W2_6, v252, v227);
    const __m256 v256 = _mm256_fmadd_ps(W2_7, v253, v255);
    const __m256 v257 = _mm256_fnmadd_ps(W2_7, v253, v255);
    const __m256 v258 = _mm256_add_ps(v238, v247);
    const __m256 v259 = _mm256_sub_ps(v238, v247);
    const __m256 v260 = SWAP(v259);
    const __m256 v261 = _mm256_fnmadd_ps(W2_8, v260, v258);
    const __m256 v262 = _mm256_fmadd_ps(W2_8, v258, v260);
    const __m256 v263 = _mm256_fmadd_ps(W2_9, v261, v229);
    const __m256 v264 = _mm256_fnmadd_ps(W2_10, v261, v229);
    const __m256 v265 = _mm256_fmadd_ps(W2_11, v262, v264);
    const __m256 v266 = _mm256_fnmadd_ps(W2_11, v262, v264);
    const __m256 v267 = _mm256_add_ps(v239, v248);
    const __m256 v268 = _mm256_sub_ps(v239, v248);
    const __m256 v269 = SWAP(v268);
    const __m256 v270 = _mm256_fnmadd_ps(W2_12, v269, v267);
    const __m256 v271 = _mm256_fmadd_ps(W2_12, v267, v269);
    const __m256 v272 = _mm256_fmadd_ps(W2_13, v270, v230);
    const __m256 v273 = _mm256_fnmadd_ps(W2_14, v270, v230);
    const __m256 v274 = _mm256_fmadd_ps(W2_15, v271, v273);
    const __m256 v275 = _mm256_fnmadd_ps(W2_15, v271, v273);
    store_first((float *)(y + 64), v254, 1);
    store_first((float *)(y + 136), v263, 1);
    store_first((float *)(y + 208), v274, 1);
    store_first((float *)(y + 280), v256, 1);
    store_first((float *)(y + 352), v265, 1);
    store_first((float *)(y + 424), v275, 1);
    store_first((float *)(y + 496), v257, 1);
    store_first((float *)(y + 568), v266, 1);
    store_first((float *)(y + 640), v272, 1);
    const __m256 v276 = _mm256_add_ps(v136, v60);
    const __m256 v277 = _mm256_sub_ps(v136, v60);
    const __m256 v278 = SWAP(v277);
    const __m256 v279 = _mm256_fnmadd_ps(W0_0, v278, v276);
    const __m256 v280 = _mm256_fmadd_ps(W0_0, v276, v278);
    const __m256 v281 = _mm256_fmadd_ps(W0_1, v279, v133);
    const __m256 v282 = _mm256_fnmadd_ps(W0_2, v279, v133);
    const __m256 v283 = _mm256_fmadd_ps(W0_3, v280, v282);
    const __m256 v284 = _mm256_fnmadd_ps(W0_3, v280, v282);
    const __m256 v285 = _mm256_add_ps(v207, v61);
    const __m256 v286 = _mm256_sub_ps(v207, v61);
    const __m256 v287 = SWAP(v286);
    const __m256 v288 = _mm256_fnmadd_ps(W0_0, v287, v285);
    const __m256 v289 = _mm256_fmadd_ps(W0_0, v285, v287);
    const __m256 v290 = _mm256_fmadd_ps(W0_1, v288, v134);
    const __m256 v291 = _mm256_fnmadd_ps(W0_2, v288, v134);
    const __m256 v292 = _mm256_fmadd_ps(W0_3, v289, v291);
    const __m256 v293 = _mm256_fnmadd_ps(W0_3, v289, v291);
    const __m256 v294 = _mm256_add_ps(v135, v59);
    const __m256 v295 = _mm256_sub_ps(v135, v59);
    const __m256 v296 = SWAP(v295);
    const __m256 v297 = _mm256_fnmadd_ps(W0_0, v296, v294);
    const __m256 v298 = _mm256_fmadd_ps(W0_0, v294, v296);
    const __m256 v299 = _mm256_fmadd_ps(W0_1, v297, v62);
    const __m256 v300 = _mm256_fnmadd_ps(W0_2, v297, v62);
    const __m256 v301 = _mm256_fmadd_ps(W0_3, v298, v300);
    const __m256 v302 = _mm256_fnmadd_ps(W0_3, v298, v300);
    const __m256 v303 = _mm256_add_ps(v290, v299);
    const __m256 v304 = _mm256_sub_ps(v290, v299);
    const __m256 v305 = SWAP(v304);
    const __m256 v306 = _mm256_fnmadd_ps(W0_4, v305, v303);
    const __m256 v307 = _mm256_fmadd_ps(W0_4, v303, v305);
    const __m256 v308 = _mm256_fmadd_ps(W0_5, v306, v281);
    const __m256 v309 = _mm256_fnmadd_ps(W0_6, v306, v281);
    const __m256 v310 = _mm256_fmadd_ps(W0_7, v307, v309);
    const __m256 v311 = _mm256_fnmadd_ps(W0_7, v307, v309);
    const __m256 v312 = _mm256_add_ps(v292, v301);
    const __m256 v313 = _mm256_sub_ps(v292, v301);
    const __m256 v314 = SWAP(v313);
    const __m256 v315 = _mm256_fnmadd_ps(W0_8, v314, v312);
    const __m256 v316 = _mm256_fmadd_ps(W0_8, v312, v314);
    const __m256 v317 = _mm256_fmadd_ps(W0_9, v315, v283);
    const __m256 v318 = _mm256_fnmadd_ps(W0_10, v315, v283);
    const __m256 v319 = _mm256_fmadd_ps(W0_11, v316, v318);
    const __m256 v320 = _mm256_fnmadd_ps(W0_11, v316, v318);
    const __m256 v321 = _mm256_add_ps(v293, v302);
    const __m256 v322 = _mm256_sub_ps(v293, v302);
    const __m256 v323 = SWAP(v322);
    const __m256 v324 = _mm256_fnmadd_ps(W0_12, v323, v321);
    const __m256 v325 = _mm256_fmadd_ps(W0_12, v321, v323);
    const __m256 v326 = _mm256_fmadd_ps(W0_13, v324, v284);
    const __m256 v327 = _mm256_fnmadd_ps(W0_14, v324, v284);
    const __m256 v328 = _mm256_fmadd_ps(W0_15, v325, v327);
    const __m256 v329 = _mm256_fnmadd_ps(W0_15, v325, v327);
    _mm256_storeu_ps((float *)y, v308);
    _mm256_storeu_ps((float *)(y + 72), v317);
    _mm256_storeu_ps((float *)(y + 144), v328);
    _mm256_storeu_ps((float *)(y + 216), v310);
    _mm256_storeu_ps((float *)(y + 288), v319);
    _mm256_storeu_ps((float *)(y + 360), v329);
    _mm256_storeu_ps((float *)(y + 432), v311);
    _mm256_storeu_ps((float *)(y + 504), v320);
    _mm256_storeu_ps((float *)(y + 576), v326);
    const __m256 v330 = _mm256_add_ps(v144, v68);
    const __m256 v331 = _mm256_sub_ps(v144, v68);
    const __m256 v332 = SWAP(v331);
    const __m256 v333 = _mm256_fnmadd_ps(W1_0, v332, v330);
    const __m256 v334 = _mm256_fmadd_ps(W1_0, v330, v332);
    const __m256 v335 = _mm256_fmadd_ps(W1_1, v333, v141);
    const __m256 v336 = _mm256_fnmadd_ps(W1_2, v333, v141);
    const __m256 v337 = _mm256_fmadd_ps(W1_3, v334, v336);
    const __m256 v338 = _mm256_fnmadd_ps(W1_3, v334, v336);
    const __m256 v339 = _mm256_add_ps(v215, v69);
    const __m256 v340 = _mm256_sub_ps(v215, v69);
    const __m256 v341 = SWAP(v340);
    const __m256 v342 = _mm256_fnmadd_ps(W1_0, v341, v339);
    const __m256 v343 = _mm256_fmadd_ps(W1_0, v339, v341);
    const __m256 v344 = _mm256_fmadd_ps(W1_1, v342, v142);
    const __m256 v345 = _mm256_fnmadd_ps(W1_2, v342, v142);
    const __m256 v346 = _mm256_fmadd_ps(W1_3, v343, v345);
    const __m256 v347 = _mm256_fnmadd_ps(W1_3, v343, v345);
    const __m256 v348 = _mm256_add_ps(v143, v67);
    const __m256 v349 = _mm256_sub_ps(v143, v67);
    const __m256 v350 = SWAP(v349);
    const __m256 v351 = _mm256_fnmadd_ps(W1_0, v350, v348);
    const __m256 v352 = _mm256_fmadd_ps(W1_0, v348, v350);
    const __m256 v353 = _mm256_fmadd_ps(W1_1, v351, v70);
    const __m256 v354 = _mm256_fnmadd_ps(W1_2, v351, v70);
    const __m256 v355 = _mm256_fmadd_ps(W1_3, v352, v354);
    const __m256 v356 = _mm256_fnmadd_ps(W1_3, v352, v354);
    const __m256 v357 = _mm256_add_ps(v344, v353);
    const __m256 v358 = _mm256_sub_ps(v344, v353);
    const __m256 v359 = SWAP(v358);
    const __m256 v360 = _mm256_fnmadd_ps(W1_4, v359, v357);
    const __m256 v361 = _mm256_fmadd_ps(W1_4, v357, v359);
    const __m256 v362 = _mm256_fmadd_ps(W1_5, v360, v335);
    const __m256 v363 = _mm256_fnmadd_ps(W1_6, v360, v335);
    const __m256 v364 = _mm256_fmadd_ps(W1_7, v361, v363);
    const __m256 v365 = _mm256_fnmadd_ps(W1_7, v361, v363);
    const __m256 v366 = _mm256_add_ps(v346, v355);
    const __m256 v367 = _mm256_sub_ps(v346, v355);
    const __m256 v368 = SWAP(v367);
    const __m256 v369 = _mm256_fnmadd_ps(W1_8, v368, v366);
    const __m256 v370 = _mm256_fmadd_ps(W1_8, v366, v368);
    const __m256 v371 = _mm256_fmadd_ps(W1_9, v369, v337);
    const __m256 v372 = _mm256_fnmadd_ps(W1_10, v369, v337);
    const __m256 v373 = _mm256_fmadd_ps(W1_11, v370, v372);
    const __m256 v374 = _mm256_fnmadd_ps(W1_11, v370, v372);
    const __m256 v375 = _mm256_add_ps(v347, v356);
    const __m256 v376 = _mm256_sub_ps(v347, v356);
    const __m256 v377 = SWAP(v376);
    const __m256 v378 = _mm256_fnmadd_ps(W1_12, v377, v375);
    const __m256 v379 = _mm256_fmadd_ps(W1_12, v375, v377);
    const __m256 v380 = _mm256_fmadd_ps(W1_13, v378, v338);
    const __m256 v381 = _mm256_fnmadd_ps(W1_14, v378, v338);
    const __m256 v382 = _mm256_fmadd_ps(W1_15, v379, v381);
    const __m256 v383 = _mm256_fnmadd_ps(W1_15, v379, v381);
    _mm256_storeu_ps((float *)(y + 32), v362);
    _mm256_storeu_ps((float *)(y + 104), v371);
    _mm256_storeu_ps((float *)(y + 176), v382);
    _mm256_storeu_ps((float *)(y + 248), v364);
    _mm256_storeu_ps((float *)(y + 320), v373);
    _mm256_storeu_ps((float *)(y + 392), v383);
    _mm256_storeu_ps((float *)(y + 464), v365);
    _mm256_storeu_ps((float *)(y + 536), v374);
    _mm256_storeu_ps((float *)(y + 608), v380);
    return 0;
}
