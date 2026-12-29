/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* fcp_whole_75_bwd_avx512_f32 - the transform of 75 points, whole.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   One backward complex DFT of 75 points, not normalized, from in to out, which may be one
 *   array. The values are interleaved, and the buffers need no alignment beyond that of a number.
 *   The transform is one of 15 x 5 points: transforms of 15 points over the 5 columns, then
 *   butterflies of radix 5 under the twiddles of 4 rows, or of the rows that are left. The
 *   columns are taken in signed digits, so the legs j and -j of these butterflies have conjugate
 *   twiddles, and the constants hold the products of the twiddles and the butterfly.
 *   The kernel has the parameters of a plan's executor, so that a plan calls it without anything
 *   in between. It does not read the first two.
 *
 * Figures, the whole transform
 *   register width         256 bits (ymm): 8 floats in a register, 32 registers
 *   arithmetic             236: 88 add/sub, 0 mul, 148 fused multiply-add, 0 sign flips
 *   shuffles               72
 *   loads / stores         30 / 20
 *   values alive at once   32 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_fcp.exe --isa avx512_f32 --kernel fcp_whole_75_bwd_avx512_f32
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
static const __m256 K_half = { 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f };
static const __m256 K_quarter = { 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f };
static const __m256 K_ratio_5 = { 0.618034f, 0.618034f, 0.618034f, 0.618034f, 0.618034f, 0.618034f, 0.618034f, 0.618034f };
static const __m256 K_root_5 = { 0.559017f, 0.559017f, 0.559017f, 0.559017f, 0.559017f, 0.559017f, 0.559017f, 0.559017f };
static const __m256 K_sin_3 = { -0.8660254f, 0.8660254f, -0.8660254f, 0.8660254f, -0.8660254f, 0.8660254f, -0.8660254f, 0.8660254f };
static const __m256 K_sin_5 = { -0.95105652f, 0.95105652f, -0.95105652f, 0.95105652f, -0.95105652f, 0.95105652f, -0.95105652f, 0.95105652f };
static const __m256 W0_0 = { 0.0f, 0.0f, 0.08397235f, -0.08397235f, 0.16913734f, -0.16913734f, 0.25675636f, -0.25675636f };
static const __m256 W0_1 = { 0.0f, 0.0f, 0.16913734f, -0.16913734f, 0.348236844f, -0.348236844f, 0.5497547f, -0.5497547f };
static const __m256 W0_2 = { 1.0f, 1.0f, 0.98946623f, 0.98946623f, 0.957789215f, 0.957789215f, 0.90473045f, 0.90473045f };
static const __m256 W0_3 = { 1.0f, 1.0f, 0.99649286f, 0.99649286f, 0.985996f, 0.985996f, 0.96858316f, 0.96858316f };
static const __m256 W0_4 = { 0.25f, 0.25f, 0.24912321f, 0.24912321f, 0.246499f, 0.246499f, 0.24214579f, 0.24214579f };
static const __m256 W0_5 = { 0.559017f, 0.559017f, 0.5570564f, 0.5570564f, 0.5511885f, 0.5511885f, 0.54145445f, 0.54145445f };
static const __m256 W0_6 = { 0.618034f, 0.618034f, 0.61152376f, 0.61152376f, 0.5919463f, 0.5919463f, 0.55915417f, 0.55915417f };
static const __m256 W0_7 = { -0.95105652f, 0.95105652f, -0.947721f, 0.947721f, -0.93773796f, 0.93773796f, -0.9211773f, 0.9211773f };
static const __m256 W0_8 = { 1.618034f, 1.618034f, 1.60099f, 1.60099f, 1.5497355f, 1.5497355f, 1.4638846f, 1.4638846f };
static const __m256 W0_9 = { -0.58778525f, 0.58778525f, -0.5857238f, 0.5857238f, -0.5795539f, 0.5795539f, -0.5693189f, 0.5693189f };
static const __m256 W1_0 = { 0.348236844f, -0.348236844f, 0.4452287f, -0.4452287f, 0.5497547f, -0.5497547f, 0.66439841f, -0.66439841f };
static const __m256 W1_1 = { 0.792590233f, -0.792590233f, 1.1106125f, -1.1106125f, 1.5757479f, -1.5757479f, 2.378906f, -2.378906f };
static const __m256 W1_2 = { 0.8298529f, 0.8298529f, 0.73245464f, 0.73245464f, 0.611460356f, 0.611460356f, 0.46524877f, 0.46524877f };
static const __m256 W1_3 = { 0.94437637f, 0.94437637f, 0.913545458f, 0.913545458f, 0.87630668f, 0.87630668f, 0.83292124f, 0.83292124f };
static const __m256 W1_4 = { 0.23609409f, 0.23609409f, 0.22838636f, 0.22838636f, 0.21907667f, 0.21907667f, 0.20823031f, 0.20823031f };
static const __m256 W1_5 = { 0.52792244f, 0.52792244f, 0.5106874f, 0.5106874f, 0.48987033f, 0.48987033f, 0.46561713f, 0.46561713f };
static const __m256 W1_6 = { 0.5128773f, 0.5128773f, 0.45268186f, 0.45268186f, 0.37790328f, 0.37790328f, 0.287539556f, 0.287539556f };
static const __m256 W1_7 = { -0.8981553f, 0.8981553f, -0.86883336f, 0.86883336f, -0.8334172f, 0.8334172f, -0.79215517f, 0.79215517f };
static const __m256 W1_8 = { 1.3427302f, 1.3427302f, 1.1851365f, 1.1851365f, 0.9893636f, 0.9893636f, 0.7527883f, 0.7527883f };
static const __m256 W1_9 = { -0.5550905f, 0.5550905f, -0.5369685f, 0.5369685f, -0.51508014f, 0.51508014f, -0.4895788f, 0.4895788f };
static const __m256 W2_0 = { 0.792590233f, -0.792590233f, 0.9390625f, -0.9390625f, 1.1106125f, -1.1106125f, 1.3174513f, -1.3174513f };
static const __m256 W2_1 = { 4.2635218f, -4.2635218f, 15.894545f, -15.894545f, -9.514364f, 9.514364f, -3.5815975f, 3.5815975f };
static const __m256 W2_2 = { 0.29137779f, 0.29137779f, 0.08613611f, 0.08613611f, -0.15621534f, -0.15621534f, -0.4447903f, -0.4447903f };
static const __m256 W2_3 = { 0.78369346f, 0.78369346f, 0.7289686f, 0.7289686f, 0.6691306f, 0.6691306f, 0.6045991f, 0.6045991f };
static const __m256 W2_4 = { 0.19592336f, 0.19592336f, 0.18224216f, 0.18224216f, 0.16728265f, 0.16728265f, 0.15114978f, 0.15114978f };
static const __m256 W2_5 = { 0.43809796f, 0.43809796f, 0.40750585f, 0.40750585f, 0.3740554f, 0.3740554f, 0.3379812f, 0.3379812f };
static const __m256 W2_6 = { 0.18008138f, 0.18008138f, 0.053235042f, 0.053235042f, -0.09654639f, -0.09654639f, -0.27489552f, -0.27489552f };
static const __m256 W2_7 = { -0.7453368f, 0.7453368f, -0.69329036f, 0.69329036f, -0.63638102f, 0.63638102f, -0.5750079f, 0.5750079f };
static const __m256 W2_8 = { 0.47145917f, 0.47145917f, 0.139371148f, 0.139371148f, -0.25276173f, -0.25276173f, -0.7196858f, -0.7196858f };
static const __m256 W2_9 = { -0.46064346f, 0.46064346f, -0.42847701f, 0.42847701f, -0.3933051f, 0.3933051f, -0.355374443f, 0.355374443f };
static const __m256 W3_0 = { 1.5757479f, -1.5757479f, 1.9128236f, -1.9128236f, 2.378906f, -2.378906f, 1.5757479f, -1.5757479f };
static const __m256 W3_1 = { -2.1251082f, 2.1251082f, -1.4388114f, 1.4388114f, -1.02116638f, 1.02116638f, -2.1251082f, 2.1251082f };
static const __m256 W3_2 = { -0.7946211f, -0.7946211f, -1.231855f, -1.231855f, -1.8055102f, -1.8055102f, -0.7946211f, -0.7946211f };
static const __m256 W3_3 = { 0.5358268f, 0.5358268f, 0.46329604f, 0.46329604f, 0.387515586f, 0.387515586f, 0.5358268f, 0.5358268f };
static const __m256 W3_4 = { 0.1339567f, 0.1339567f, 0.11582401f, 0.11582401f, 0.096878897f, 0.096878897f, 0.1339567f, 0.1339567f };
static const __m256 W3_5 = { 0.2995363f, 0.2995363f, 0.25899036f, 0.25899036f, 0.216627798f, 0.216627798f, 0.2995363f, 0.2995363f };
static const __m256 W3_6 = { -0.49110286f, -0.49110286f, -0.7613283f, -0.7613283f, -1.1158667f, -1.1158667f, -0.49110286f, -0.49110286f };
static const __m256 W3_7 = { -0.5096016f, 0.5096016f, -0.44062071f, 0.44062071f, -0.36854922f, 0.36854922f, -0.5096016f, 0.5096016f };
static const __m256 W3_8 = { -1.285724f, -1.285724f, -1.9931834f, -1.9931834f, -2.921377f, -2.921377f, -1.285724f, -1.285724f };
static const __m256 W3_9 = { -0.3149511f, 0.3149511f, -0.27231858f, 0.27231858f, -0.22777595f, 0.22777595f, -0.3149511f, 0.3149511f };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
int fcp_whole_75_bwd_avx512_f32(const void *plan, int dir, const float *in, float *out)
{
    const char *const x = (const char *)in;
    char *const y = (char *)out;
    (void)plan;
    (void)dir;
    const __m256 v1 = _mm256_loadu_ps((const float *)(x + 184));
    const __m256 v2 = _mm256_loadu_ps((const float *)(x + 384));
    const __m256 v3 = _mm256_add_ps(v1, v2);
    const __m256 v4 = _mm256_sub_ps(v1, v2);
    const __m256 v5 = SWAP(v4);
    const __m256 v0 = wrapped_2(x + 584, x);
    const __m256 v6 = _mm256_add_ps(v0, v3);
    const __m256 v7 = _mm256_fnmadd_ps(K_half, v3, v0);
    const __m256 v8 = _mm256_fmadd_ps(K_sin_3, v5, v7);
    const __m256 v9 = _mm256_fnmadd_ps(K_sin_3, v5, v7);
    const __m256 v11 = _mm256_loadu_ps((const float *)(x + 304));
    const __m256 v12 = _mm256_loadu_ps((const float *)(x + 504));
    const __m256 v13 = _mm256_add_ps(v11, v12);
    const __m256 v14 = _mm256_sub_ps(v11, v12);
    const __m256 v15 = SWAP(v14);
    const __m256 v10 = _mm256_loadu_ps((const float *)(x + 104));
    const __m256 v16 = _mm256_add_ps(v10, v13);
    const __m256 v17 = _mm256_fnmadd_ps(K_half, v13, v10);
    const __m256 v18 = _mm256_fmadd_ps(K_sin_3, v15, v17);
    const __m256 v19 = _mm256_fnmadd_ps(K_sin_3, v15, v17);
    const __m256 v21 = _mm256_loadu_ps((const float *)(x + 424));
    const __m256 v22 = _mm256_loadu_ps((const float *)(x + 24));
    const __m256 v23 = _mm256_add_ps(v21, v22);
    const __m256 v24 = _mm256_sub_ps(v21, v22);
    const __m256 v25 = SWAP(v24);
    const __m256 v20 = _mm256_loadu_ps((const float *)(x + 224));
    const __m256 v26 = _mm256_add_ps(v20, v23);
    const __m256 v27 = _mm256_fnmadd_ps(K_half, v23, v20);
    const __m256 v28 = _mm256_fmadd_ps(K_sin_3, v25, v27);
    const __m256 v29 = _mm256_fnmadd_ps(K_sin_3, v25, v27);
    const __m256 v31 = _mm256_loadu_ps((const float *)(x + 544));
    const __m256 v32 = _mm256_loadu_ps((const float *)(x + 144));
    const __m256 v33 = _mm256_add_ps(v31, v32);
    const __m256 v34 = _mm256_sub_ps(v31, v32);
    const __m256 v35 = SWAP(v34);
    const __m256 v30 = _mm256_loadu_ps((const float *)(x + 344));
    const __m256 v36 = _mm256_add_ps(v30, v33);
    const __m256 v37 = _mm256_fnmadd_ps(K_half, v33, v30);
    const __m256 v38 = _mm256_fmadd_ps(K_sin_3, v35, v37);
    const __m256 v39 = _mm256_fnmadd_ps(K_sin_3, v35, v37);
    const __m256 v41 = _mm256_loadu_ps((const float *)(x + 64));
    const __m256 v42 = _mm256_loadu_ps((const float *)(x + 264));
    const __m256 v43 = _mm256_add_ps(v41, v42);
    const __m256 v44 = _mm256_sub_ps(v41, v42);
    const __m256 v45 = SWAP(v44);
    const __m256 v40 = _mm256_loadu_ps((const float *)(x + 464));
    const __m256 v46 = _mm256_add_ps(v40, v43);
    const __m256 v47 = _mm256_fnmadd_ps(K_half, v43, v40);
    const __m256 v48 = _mm256_fmadd_ps(K_sin_3, v45, v47);
    const __m256 v49 = _mm256_fnmadd_ps(K_sin_3, v45, v47);
    const __m256 v50 = _mm256_add_ps(v16, v46);
    const __m256 v51 = _mm256_sub_ps(v16, v46);
    const __m256 v52 = SWAP(v51);
    const __m256 v53 = _mm256_add_ps(v26, v36);
    const __m256 v54 = _mm256_sub_ps(v26, v36);
    const __m256 v55 = SWAP(v54);
    const __m256 v56 = _mm256_add_ps(v50, v53);
    const __m256 v57 = _mm256_sub_ps(v50, v53);
    const __m256 v58 = _mm256_add_ps(v6, v56);
    const __m256 v59 = _mm256_fnmadd_ps(K_quarter, v56, v6);
    const __m256 v60 = _mm256_fmadd_ps(K_root_5, v57, v59);
    const __m256 v61 = _mm256_fnmadd_ps(K_root_5, v57, v59);
    const __m256 v62 = _mm256_fmadd_ps(K_ratio_5, v55, v52);
    const __m256 v63 = _mm256_fmsub_ps(K_ratio_5, v52, v55);
    const __m256 v64 = _mm256_fmadd_ps(K_sin_5, v62, v60);
    const __m256 v65 = _mm256_fnmadd_ps(K_sin_5, v62, v60);
    const __m256 v66 = _mm256_fmadd_ps(K_sin_5, v63, v61);
    const __m256 v67 = _mm256_fnmadd_ps(K_sin_5, v63, v61);
    const __m256 v68 = _mm256_add_ps(v18, v48);
    const __m256 v69 = _mm256_sub_ps(v18, v48);
    const __m256 v70 = SWAP(v69);
    const __m256 v71 = _mm256_add_ps(v28, v38);
    const __m256 v72 = _mm256_sub_ps(v28, v38);
    const __m256 v73 = SWAP(v72);
    const __m256 v74 = _mm256_add_ps(v68, v71);
    const __m256 v75 = _mm256_sub_ps(v68, v71);
    const __m256 v76 = _mm256_add_ps(v8, v74);
    const __m256 v77 = _mm256_fnmadd_ps(K_quarter, v74, v8);
    const __m256 v78 = _mm256_fmadd_ps(K_root_5, v75, v77);
    const __m256 v79 = _mm256_fnmadd_ps(K_root_5, v75, v77);
    const __m256 v80 = _mm256_fmadd_ps(K_ratio_5, v73, v70);
    const __m256 v81 = _mm256_fmsub_ps(K_ratio_5, v70, v73);
    const __m256 v82 = _mm256_fmadd_ps(K_sin_5, v80, v78);
    const __m256 v83 = _mm256_fnmadd_ps(K_sin_5, v80, v78);
    const __m256 v84 = _mm256_fmadd_ps(K_sin_5, v81, v79);
    const __m256 v85 = _mm256_fnmadd_ps(K_sin_5, v81, v79);
    const __m256 v86 = _mm256_add_ps(v19, v49);
    const __m256 v87 = _mm256_sub_ps(v19, v49);
    const __m256 v88 = SWAP(v87);
    const __m256 v89 = _mm256_add_ps(v29, v39);
    const __m256 v90 = _mm256_sub_ps(v29, v39);
    const __m256 v91 = SWAP(v90);
    const __m256 v92 = _mm256_add_ps(v86, v89);
    const __m256 v93 = _mm256_sub_ps(v86, v89);
    const __m256 v94 = _mm256_add_ps(v9, v92);
    const __m256 v95 = _mm256_fnmadd_ps(K_quarter, v92, v9);
    const __m256 v96 = _mm256_fmadd_ps(K_root_5, v93, v95);
    const __m256 v97 = _mm256_fnmadd_ps(K_root_5, v93, v95);
    const __m256 v98 = _mm256_fmadd_ps(K_ratio_5, v91, v88);
    const __m256 v99 = _mm256_fmsub_ps(K_ratio_5, v88, v91);
    const __m256 v100 = _mm256_fmadd_ps(K_sin_5, v98, v96);
    const __m256 v101 = _mm256_fnmadd_ps(K_sin_5, v98, v96);
    const __m256 v102 = _mm256_fmadd_ps(K_sin_5, v99, v97);
    const __m256 v103 = _mm256_fnmadd_ps(K_sin_5, v99, v97);
    const __m256 v104 = PAIRLO(v58, v82);
    const __m256 v105 = PAIRHI(v58, v82);
    const __m256 v106 = PAIRLO(v102, v67);
    const __m256 v107 = PAIRHI(v102, v67);
    const __m256 v108 = LANES_LOW(v104, v106);
    const __m256 v109 = LANES_LOW(v105, v107);
    const __m256 v110 = LANES_HIGH(v104, v106);
    const __m256 v111 = LANES_HIGH(v105, v107);
    const __m256 v112 = PAIRLO(v83, v94);
    const __m256 v113 = PAIRHI(v83, v94);
    const __m256 v114 = PAIRLO(v64, v84);
    const __m256 v115 = PAIRHI(v64, v84);
    const __m256 v116 = LANES_LOW(v112, v114);
    const __m256 v117 = LANES_LOW(v113, v115);
    const __m256 v118 = LANES_HIGH(v112, v114);
    const __m256 v119 = LANES_HIGH(v113, v115);
    const __m256 v120 = PAIRLO(v103, v65);
    const __m256 v121 = PAIRHI(v103, v65);
    const __m256 v122 = PAIRLO(v76, v100);
    const __m256 v123 = PAIRHI(v76, v100);
    const __m256 v124 = LANES_LOW(v120, v122);
    const __m256 v125 = LANES_LOW(v121, v123);
    const __m256 v126 = LANES_HIGH(v120, v122);
    const __m256 v127 = LANES_HIGH(v121, v123);
    const __m256 v128 = PAIRLO(v66, v85);
    const __m256 v129 = PAIRHI(v66, v85);
    const __m256 v130 = PAIRHI(v101, v101);
    const __m256 v131 = LANES_LOW(v128, v101);
    const __m256 v132 = LANES_LOW(v129, v130);
    const __m256 v133 = LANES_HIGH(v128, v101);
    const __m256 v134 = LANES_HIGH(v129, v130);
    const __m256 v136 = load_first((const float *)(x + 216), 1);
    const __m256 v137 = load_first((const float *)(x + 416), 1);
    const __m256 v138 = _mm256_add_ps(v136, v137);
    const __m256 v139 = _mm256_sub_ps(v136, v137);
    const __m256 v140 = SWAP(v139);
    const __m256 v135 = load_first((const float *)(x + 16), 1);
    const __m256 v141 = _mm256_add_ps(v135, v138);
    const __m256 v142 = _mm256_fnmadd_ps(K_half, v138, v135);
    const __m256 v143 = _mm256_fmadd_ps(K_sin_3, v140, v142);
    const __m256 v144 = _mm256_fnmadd_ps(K_sin_3, v140, v142);
    const __m256 v146 = load_first((const float *)(x + 336), 1);
    const __m256 v147 = load_first((const float *)(x + 536), 1);
    const __m256 v148 = _mm256_add_ps(v146, v147);
    const __m256 v149 = _mm256_sub_ps(v146, v147);
    const __m256 v150 = SWAP(v149);
    const __m256 v145 = load_first((const float *)(x + 136), 1);
    const __m256 v151 = _mm256_add_ps(v145, v148);
    const __m256 v152 = _mm256_fnmadd_ps(K_half, v148, v145);
    const __m256 v153 = _mm256_fmadd_ps(K_sin_3, v150, v152);
    const __m256 v154 = _mm256_fnmadd_ps(K_sin_3, v150, v152);
    const __m256 v156 = load_first((const float *)(x + 456), 1);
    const __m256 v157 = load_first((const float *)(x + 56), 1);
    const __m256 v158 = _mm256_add_ps(v156, v157);
    const __m256 v159 = _mm256_sub_ps(v156, v157);
    const __m256 v160 = SWAP(v159);
    const __m256 v155 = load_first((const float *)(x + 256), 1);
    const __m256 v161 = _mm256_add_ps(v155, v158);
    const __m256 v162 = _mm256_fnmadd_ps(K_half, v158, v155);
    const __m256 v163 = _mm256_fmadd_ps(K_sin_3, v160, v162);
    const __m256 v164 = _mm256_fnmadd_ps(K_sin_3, v160, v162);
    const __m256 v166 = load_first((const float *)(x + 576), 1);
    const __m256 v167 = load_first((const float *)(x + 176), 1);
    const __m256 v168 = _mm256_add_ps(v166, v167);
    const __m256 v169 = _mm256_sub_ps(v166, v167);
    const __m256 v170 = SWAP(v169);
    const __m256 v165 = load_first((const float *)(x + 376), 1);
    const __m256 v171 = _mm256_add_ps(v165, v168);
    const __m256 v172 = _mm256_fnmadd_ps(K_half, v168, v165);
    const __m256 v173 = _mm256_fmadd_ps(K_sin_3, v170, v172);
    const __m256 v174 = _mm256_fnmadd_ps(K_sin_3, v170, v172);
    const __m256 v176 = load_first((const float *)(x + 96), 1);
    const __m256 v177 = load_first((const float *)(x + 296), 1);
    const __m256 v178 = _mm256_add_ps(v176, v177);
    const __m256 v179 = _mm256_sub_ps(v176, v177);
    const __m256 v180 = SWAP(v179);
    const __m256 v175 = load_first((const float *)(x + 496), 1);
    const __m256 v181 = _mm256_add_ps(v175, v178);
    const __m256 v182 = _mm256_fnmadd_ps(K_half, v178, v175);
    const __m256 v183 = _mm256_fmadd_ps(K_sin_3, v180, v182);
    const __m256 v184 = _mm256_fnmadd_ps(K_sin_3, v180, v182);
    const __m256 v185 = _mm256_add_ps(v151, v181);
    const __m256 v186 = _mm256_sub_ps(v151, v181);
    const __m256 v187 = SWAP(v186);
    const __m256 v188 = _mm256_add_ps(v161, v171);
    const __m256 v189 = _mm256_sub_ps(v161, v171);
    const __m256 v190 = SWAP(v189);
    const __m256 v191 = _mm256_add_ps(v185, v188);
    const __m256 v192 = _mm256_sub_ps(v185, v188);
    const __m256 v193 = _mm256_add_ps(v141, v191);
    const __m256 v194 = _mm256_fnmadd_ps(K_quarter, v191, v141);
    const __m256 v195 = _mm256_fmadd_ps(K_root_5, v192, v194);
    const __m256 v196 = _mm256_fnmadd_ps(K_root_5, v192, v194);
    const __m256 v197 = _mm256_fmadd_ps(K_ratio_5, v190, v187);
    const __m256 v198 = _mm256_fmsub_ps(K_ratio_5, v187, v190);
    const __m256 v199 = _mm256_fmadd_ps(K_sin_5, v197, v195);
    const __m256 v200 = _mm256_fnmadd_ps(K_sin_5, v197, v195);
    const __m256 v201 = _mm256_fmadd_ps(K_sin_5, v198, v196);
    const __m256 v202 = _mm256_fnmadd_ps(K_sin_5, v198, v196);
    const __m256 v203 = _mm256_add_ps(v153, v183);
    const __m256 v204 = _mm256_sub_ps(v153, v183);
    const __m256 v205 = SWAP(v204);
    const __m256 v206 = _mm256_add_ps(v163, v173);
    const __m256 v207 = _mm256_sub_ps(v163, v173);
    const __m256 v208 = SWAP(v207);
    const __m256 v209 = _mm256_add_ps(v203, v206);
    const __m256 v210 = _mm256_sub_ps(v203, v206);
    const __m256 v211 = _mm256_add_ps(v143, v209);
    const __m256 v212 = _mm256_fnmadd_ps(K_quarter, v209, v143);
    const __m256 v213 = _mm256_fmadd_ps(K_root_5, v210, v212);
    const __m256 v214 = _mm256_fnmadd_ps(K_root_5, v210, v212);
    const __m256 v215 = _mm256_fmadd_ps(K_ratio_5, v208, v205);
    const __m256 v216 = _mm256_fmsub_ps(K_ratio_5, v205, v208);
    const __m256 v217 = _mm256_fmadd_ps(K_sin_5, v215, v213);
    const __m256 v218 = _mm256_fnmadd_ps(K_sin_5, v215, v213);
    const __m256 v219 = _mm256_fmadd_ps(K_sin_5, v216, v214);
    const __m256 v220 = _mm256_fnmadd_ps(K_sin_5, v216, v214);
    const __m256 v221 = _mm256_add_ps(v154, v184);
    const __m256 v222 = _mm256_sub_ps(v154, v184);
    const __m256 v223 = SWAP(v222);
    const __m256 v224 = _mm256_add_ps(v164, v174);
    const __m256 v225 = _mm256_sub_ps(v164, v174);
    const __m256 v226 = SWAP(v225);
    const __m256 v227 = _mm256_add_ps(v221, v224);
    const __m256 v228 = _mm256_sub_ps(v221, v224);
    const __m256 v229 = _mm256_add_ps(v144, v227);
    const __m256 v230 = _mm256_fnmadd_ps(K_quarter, v227, v144);
    const __m256 v231 = _mm256_fmadd_ps(K_root_5, v228, v230);
    const __m256 v232 = _mm256_fnmadd_ps(K_root_5, v228, v230);
    const __m256 v233 = _mm256_fmadd_ps(K_ratio_5, v226, v223);
    const __m256 v234 = _mm256_fmsub_ps(K_ratio_5, v223, v226);
    const __m256 v235 = _mm256_fmadd_ps(K_sin_5, v233, v231);
    const __m256 v236 = _mm256_fnmadd_ps(K_sin_5, v233, v231);
    const __m256 v237 = _mm256_fmadd_ps(K_sin_5, v234, v232);
    const __m256 v238 = _mm256_fnmadd_ps(K_sin_5, v234, v232);
    const __m256 v239 = PAIRLO(v193, v217);
    const __m256 v241 = PAIRLO(v237, v202);
    const __m256 v243 = LANES_LOW(v239, v241);
    const __m256 v247 = PAIRLO(v218, v229);
    const __m256 v249 = PAIRLO(v199, v219);
    const __m256 v251 = LANES_LOW(v247, v249);
    const __m256 v255 = PAIRLO(v238, v200);
    const __m256 v257 = PAIRLO(v211, v235);
    const __m256 v259 = LANES_LOW(v255, v257);
    const __m256 v263 = PAIRLO(v201, v220);
    const __m256 v266 = LANES_LOW(v263, v236);
    const __m256 v270 = _mm256_add_ps(v134, v132);
    const __m256 v271 = _mm256_sub_ps(v134, v132);
    const __m256 v272 = SWAP(v271);
    const __m256 v273 = _mm256_fnmadd_ps(W3_0, v272, v270);
    const __m256 v274 = _mm256_fmadd_ps(W3_0, v270, v272);
    const __m256 v275 = _mm256_add_ps(v266, v131);
    const __m256 v276 = _mm256_sub_ps(v266, v131);
    const __m256 v277 = SWAP(v276);
    const __m256 v278 = _mm256_fnmadd_ps(W3_1, v277, v275);
    const __m256 v279 = _mm256_fmadd_ps(W3_1, v275, v277);
    const __m256 v280 = _mm256_fnmadd_ps(W3_2, v278, v273);
    const __m256 v281 = _mm256_fmadd_ps(W3_2, v278, v273);
    const __m256 v282 = _mm256_fmadd_ps(W3_3, v281, v133);
    const __m256 v283 = _mm256_fnmadd_ps(W3_4, v281, v133);
    const __m256 v284 = _mm256_fnmadd_ps(W3_5, v280, v283);
    const __m256 v285 = _mm256_fmadd_ps(W3_5, v280, v283);
    const __m256 v286 = _mm256_fmadd_ps(W3_6, v279, v274);
    const __m256 v287 = _mm256_fnmadd_ps(W3_8, v279, v274);
    const __m256 v288 = _mm256_fmadd_ps(W3_7, v286, v285);
    const __m256 v289 = _mm256_fnmadd_ps(W3_7, v286, v285);
    const __m256 v290 = _mm256_fmadd_ps(W3_9, v287, v284);
    const __m256 v291 = _mm256_fnmadd_ps(W3_9, v287, v284);
    _mm256_storeu_ps((float *)(y + 96), v282);
    _mm256_storeu_ps((float *)(y + 216), v288);
    _mm256_storeu_ps((float *)(y + 336), v290);
    _mm256_storeu_ps((float *)(y + 456), v291);
    store_first((float *)(y + 576), v289, 3);
    const __m256 v292 = _mm256_add_ps(v111, v109);
    const __m256 v293 = _mm256_sub_ps(v111, v109);
    const __m256 v294 = SWAP(v293);
    const __m256 v295 = _mm256_fnmadd_ps(W0_0, v294, v292);
    const __m256 v296 = _mm256_fmadd_ps(W0_0, v292, v294);
    const __m256 v297 = _mm256_add_ps(v243, v108);
    const __m256 v298 = _mm256_sub_ps(v243, v108);
    const __m256 v299 = SWAP(v298);
    const __m256 v300 = _mm256_fnmadd_ps(W0_1, v299, v297);
    const __m256 v301 = _mm256_fmadd_ps(W0_1, v297, v299);
    const __m256 v302 = _mm256_fnmadd_ps(W0_2, v300, v295);
    const __m256 v303 = _mm256_fmadd_ps(W0_2, v300, v295);
    const __m256 v304 = _mm256_fmadd_ps(W0_3, v303, v110);
    const __m256 v305 = _mm256_fnmadd_ps(W0_4, v303, v110);
    const __m256 v306 = _mm256_fnmadd_ps(W0_5, v302, v305);
    const __m256 v307 = _mm256_fmadd_ps(W0_5, v302, v305);
    const __m256 v308 = _mm256_fmadd_ps(W0_6, v301, v296);
    const __m256 v309 = _mm256_fnmadd_ps(W0_8, v301, v296);
    const __m256 v310 = _mm256_fmadd_ps(W0_7, v308, v307);
    const __m256 v311 = _mm256_fnmadd_ps(W0_7, v308, v307);
    const __m256 v312 = _mm256_fmadd_ps(W0_9, v309, v306);
    const __m256 v313 = _mm256_fnmadd_ps(W0_9, v309, v306);
    _mm256_storeu_ps((float *)y, v304);
    _mm256_storeu_ps((float *)(y + 120), v310);
    _mm256_storeu_ps((float *)(y + 240), v312);
    _mm256_storeu_ps((float *)(y + 360), v313);
    _mm256_storeu_ps((float *)(y + 480), v311);
    const __m256 v314 = _mm256_add_ps(v119, v117);
    const __m256 v315 = _mm256_sub_ps(v119, v117);
    const __m256 v316 = SWAP(v315);
    const __m256 v317 = _mm256_fnmadd_ps(W1_0, v316, v314);
    const __m256 v318 = _mm256_fmadd_ps(W1_0, v314, v316);
    const __m256 v319 = _mm256_add_ps(v251, v116);
    const __m256 v320 = _mm256_sub_ps(v251, v116);
    const __m256 v321 = SWAP(v320);
    const __m256 v322 = _mm256_fnmadd_ps(W1_1, v321, v319);
    const __m256 v323 = _mm256_fmadd_ps(W1_1, v319, v321);
    const __m256 v324 = _mm256_fnmadd_ps(W1_2, v322, v317);
    const __m256 v325 = _mm256_fmadd_ps(W1_2, v322, v317);
    const __m256 v326 = _mm256_fmadd_ps(W1_3, v325, v118);
    const __m256 v327 = _mm256_fnmadd_ps(W1_4, v325, v118);
    const __m256 v328 = _mm256_fnmadd_ps(W1_5, v324, v327);
    const __m256 v329 = _mm256_fmadd_ps(W1_5, v324, v327);
    const __m256 v330 = _mm256_fmadd_ps(W1_6, v323, v318);
    const __m256 v331 = _mm256_fnmadd_ps(W1_8, v323, v318);
    const __m256 v332 = _mm256_fmadd_ps(W1_7, v330, v329);
    const __m256 v333 = _mm256_fnmadd_ps(W1_7, v330, v329);
    const __m256 v334 = _mm256_fmadd_ps(W1_9, v331, v328);
    const __m256 v335 = _mm256_fnmadd_ps(W1_9, v331, v328);
    _mm256_storeu_ps((float *)(y + 32), v326);
    _mm256_storeu_ps((float *)(y + 152), v332);
    _mm256_storeu_ps((float *)(y + 272), v334);
    _mm256_storeu_ps((float *)(y + 392), v335);
    _mm256_storeu_ps((float *)(y + 512), v333);
    const __m256 v336 = _mm256_add_ps(v127, v125);
    const __m256 v337 = _mm256_sub_ps(v127, v125);
    const __m256 v338 = SWAP(v337);
    const __m256 v339 = _mm256_fnmadd_ps(W2_0, v338, v336);
    const __m256 v340 = _mm256_fmadd_ps(W2_0, v336, v338);
    const __m256 v341 = _mm256_add_ps(v259, v124);
    const __m256 v342 = _mm256_sub_ps(v259, v124);
    const __m256 v343 = SWAP(v342);
    const __m256 v344 = _mm256_fnmadd_ps(W2_1, v343, v341);
    const __m256 v345 = _mm256_fmadd_ps(W2_1, v341, v343);
    const __m256 v346 = _mm256_fnmadd_ps(W2_2, v344, v339);
    const __m256 v347 = _mm256_fmadd_ps(W2_2, v344, v339);
    const __m256 v348 = _mm256_fmadd_ps(W2_3, v347, v126);
    const __m256 v349 = _mm256_fnmadd_ps(W2_4, v347, v126);
    const __m256 v350 = _mm256_fnmadd_ps(W2_5, v346, v349);
    const __m256 v351 = _mm256_fmadd_ps(W2_5, v346, v349);
    const __m256 v352 = _mm256_fmadd_ps(W2_6, v345, v340);
    const __m256 v353 = _mm256_fnmadd_ps(W2_8, v345, v340);
    const __m256 v354 = _mm256_fmadd_ps(W2_7, v352, v351);
    const __m256 v355 = _mm256_fnmadd_ps(W2_7, v352, v351);
    const __m256 v356 = _mm256_fmadd_ps(W2_9, v353, v350);
    const __m256 v357 = _mm256_fnmadd_ps(W2_9, v353, v350);
    _mm256_storeu_ps((float *)(y + 64), v348);
    _mm256_storeu_ps((float *)(y + 184), v354);
    _mm256_storeu_ps((float *)(y + 304), v356);
    _mm256_storeu_ps((float *)(y + 424), v357);
    _mm256_storeu_ps((float *)(y + 544), v355);
    return 0;
}
