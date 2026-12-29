/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* fcp_whole_50_bwd_avx512_f32 - the transform of 50 points, whole.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   One backward complex DFT of 50 points, not normalized, from in to out, which may be one
 *   array. The values are interleaved, and the buffers need no alignment beyond that of a number.
 *   The transform is one of 10 x 5 points: transforms of 10 points over the 5 columns, then
 *   butterflies of radix 5 under the twiddles of 4 rows, or of the rows that are left. The
 *   columns are taken in signed digits, so the legs j and -j of these butterflies have conjugate
 *   twiddles, and the constants hold the products of the twiddles and the butterfly.
 *   The kernel has the parameters of a plan's executor, so that a plan calls it without anything
 *   in between. It does not read the first two.
 *
 * Figures, the whole transform
 *   register width         256 bits (ymm): 8 floats in a register, 32 registers
 *   arithmetic             144: 60 add/sub, 0 mul, 84 fused multiply-add, 0 sign flips
 *   shuffles               41
 *   loads / stores         20 / 15
 *   values alive at once   23 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_fcp.exe --isa avx512_f32 --kernel fcp_whole_50_bwd_avx512_f32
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
static const __m256 W0_0 = { 0.0f, 0.0f, 0.12632938f, -0.12632938f, 0.25675636f, -0.25675636f, 0.395928f, -0.395928f };
static const __m256 W0_1 = { 0.0f, 0.0f, 0.25675636f, -0.25675636f, 0.5497547f, -0.5497547f, 0.9390625f, -0.9390625f };
static const __m256 W0_2 = { 1.0f, 1.0f, 0.9762814f, 0.9762814f, 0.90473045f, 0.90473045f, 0.78402566f, 0.78402566f };
static const __m256 W0_3 = { 1.0f, 1.0f, 0.9921147f, 0.9921147f, 0.96858316f, 0.96858316f, 0.9297765f, 0.9297765f };
static const __m256 W0_4 = { 0.25f, 0.25f, 0.24802868f, 0.24802868f, 0.24214579f, 0.24214579f, 0.23244412f, 0.23244412f };
static const __m256 W0_5 = { 0.559017f, 0.559017f, 0.554609f, 0.554609f, 0.54145445f, 0.54145445f, 0.51976086f, 0.51976086f };
static const __m256 W0_6 = { 0.618034f, 0.618034f, 0.60337511f, 0.60337511f, 0.55915417f, 0.55915417f, 0.4845545f, 0.4845545f };
static const __m256 W0_7 = { -0.95105652f, 0.95105652f, -0.94355715f, 0.94355715f, -0.9211773f, 0.9211773f, -0.88427f, 0.88427f };
static const __m256 W0_8 = { 1.618034f, 1.618034f, 1.5796565f, 1.5796565f, 1.4638846f, 1.4638846f, 1.2685802f, 1.2685802f };
static const __m256 W0_9 = { -0.58778525f, 0.58778525f, -0.5831504f, 0.5831504f, -0.5693189f, 0.5693189f, -0.5465089f, 0.5465089f };
static const __m256 W1_0 = { 0.5497547f, -0.5497547f, 0.72654253f, -0.72654253f, 0.9390625f, -0.9390625f, 1.20879235f, -1.20879235f };
static const __m256 W1_1 = { 1.5757479f, -1.5757479f, 3.0776835f, -3.0776835f, 15.894545f, -15.894545f, -5.2421836f, 5.2421836f };
static const __m256 W1_2 = { 0.611460356f, 0.611460356f, 0.38196601f, 0.38196601f, 0.08613611f, 0.08613611f, -0.29396652f, -0.29396652f };
static const __m256 W1_3 = { 0.87630668f, 0.87630668f, 0.809017f, 0.809017f, 0.7289686f, 0.7289686f, 0.637424f, 0.637424f };
static const __m256 W1_4 = { 0.21907667f, 0.21907667f, 0.20225425f, 0.20225425f, 0.18224216f, 0.18224216f, 0.159356f, 0.159356f };
static const __m256 W1_5 = { 0.48987033f, 0.48987033f, 0.45225425f, 0.45225425f, 0.40750585f, 0.40750585f, 0.35633084f, 0.35633084f };
static const __m256 W1_6 = { 0.37790328f, 0.37790328f, 0.23606798f, 0.23606798f, 0.053235042f, 0.053235042f, -0.1816813f, -0.1816813f };
static const __m256 W1_7 = { -0.8334172f, 0.8334172f, -0.76942088f, 0.76942088f, -0.69329036f, 0.69329036f, -0.60622624f, 0.60622624f };
static const __m256 W1_8 = { 0.9893636f, 0.9893636f, 0.618034f, 0.618034f, 0.139371148f, 0.139371148f, -0.47564783f, -0.47564783f };
static const __m256 W1_9 = { -0.51508014f, 0.51508014f, -0.47552826f, 0.47552826f, -0.42847701f, 0.42847701f, -0.37466842f, 0.37466842f };
static const __m256 W2_0 = { 1.5757479f, -1.5757479f, 2.1251082f, -2.1251082f, 1.5757479f, -1.5757479f, 1.5757479f, -1.5757479f };
static const __m256 W2_1 = { -2.1251082f, 2.1251082f, -1.20879235f, 1.20879235f, -2.1251082f, 2.1251082f, -2.1251082f, 2.1251082f };
static const __m256 W2_2 = { -0.7946211f, -0.7946211f, -1.497076f, -1.497076f, -0.7946211f, -0.7946211f, -0.7946211f, -0.7946211f };
static const __m256 W2_3 = { 0.5358268f, 0.5358268f, 0.42577929f, 0.42577929f, 0.5358268f, 0.5358268f, 0.5358268f, 0.5358268f };
static const __m256 W2_4 = { 0.1339567f, 0.1339567f, 0.10644482f, 0.10644482f, 0.1339567f, 0.1339567f, 0.1339567f, 0.1339567f };
static const __m256 W2_5 = { 0.2995363f, 0.2995363f, 0.23801786f, 0.23801786f, 0.2995363f, 0.2995363f, 0.2995363f, 0.2995363f };
static const __m256 W2_6 = { -0.49110286f, -0.49110286f, -0.9252439f, -0.9252439f, -0.49110286f, -0.49110286f, -0.49110286f, -0.49110286f };
static const __m256 W2_7 = { -0.5096016f, 0.5096016f, -0.40494017f, 0.40494017f, -0.5096016f, 0.5096016f, -0.5096016f, 0.5096016f };
static const __m256 W2_8 = { -1.285724f, -1.285724f, -2.42232f, -2.42232f, -1.285724f, -1.285724f, -1.285724f, -1.285724f };
static const __m256 W2_9 = { -0.3149511f, 0.3149511f, -0.2502668f, 0.2502668f, -0.3149511f, 0.3149511f, -0.3149511f, 0.3149511f };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
int fcp_whole_50_bwd_avx512_f32(const void *plan, int dir, const float *in, float *out)
{
    const char *const x = (const char *)in;
    char *const y = (char *)out;
    (void)plan;
    (void)dir;
    const __m256 v0 = wrapped_2(x + 384, x);
    const __m256 v1 = _mm256_loadu_ps((const float *)(x + 184));
    const __m256 v2 = _mm256_add_ps(v0, v1);
    const __m256 v3 = _mm256_sub_ps(v0, v1);
    const __m256 v4 = _mm256_loadu_ps((const float *)(x + 64));
    const __m256 v5 = _mm256_loadu_ps((const float *)(x + 264));
    const __m256 v6 = _mm256_add_ps(v4, v5);
    const __m256 v7 = _mm256_sub_ps(v4, v5);
    const __m256 v8 = _mm256_loadu_ps((const float *)(x + 144));
    const __m256 v9 = _mm256_loadu_ps((const float *)(x + 344));
    const __m256 v10 = _mm256_add_ps(v8, v9);
    const __m256 v11 = _mm256_sub_ps(v8, v9);
    const __m256 v12 = _mm256_loadu_ps((const float *)(x + 224));
    const __m256 v13 = _mm256_loadu_ps((const float *)(x + 24));
    const __m256 v14 = _mm256_add_ps(v12, v13);
    const __m256 v15 = _mm256_sub_ps(v12, v13);
    const __m256 v16 = _mm256_loadu_ps((const float *)(x + 304));
    const __m256 v17 = _mm256_loadu_ps((const float *)(x + 104));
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
    const __m256 v76 = load_first((const float *)(x + 16), 1);
    const __m256 v77 = load_first((const float *)(x + 216), 1);
    const __m256 v78 = _mm256_add_ps(v76, v77);
    const __m256 v79 = _mm256_sub_ps(v76, v77);
    const __m256 v80 = load_first((const float *)(x + 96), 1);
    const __m256 v81 = load_first((const float *)(x + 296), 1);
    const __m256 v82 = _mm256_add_ps(v80, v81);
    const __m256 v83 = _mm256_sub_ps(v80, v81);
    const __m256 v84 = load_first((const float *)(x + 176), 1);
    const __m256 v85 = load_first((const float *)(x + 376), 1);
    const __m256 v86 = _mm256_add_ps(v84, v85);
    const __m256 v87 = _mm256_sub_ps(v84, v85);
    const __m256 v88 = load_first((const float *)(x + 256), 1);
    const __m256 v89 = load_first((const float *)(x + 56), 1);
    const __m256 v90 = _mm256_add_ps(v88, v89);
    const __m256 v91 = _mm256_sub_ps(v88, v89);
    const __m256 v92 = load_first((const float *)(x + 336), 1);
    const __m256 v93 = load_first((const float *)(x + 136), 1);
    const __m256 v94 = _mm256_add_ps(v92, v93);
    const __m256 v95 = _mm256_sub_ps(v92, v93);
    const __m256 v96 = _mm256_add_ps(v82, v94);
    const __m256 v97 = _mm256_sub_ps(v82, v94);
    const __m256 v98 = SWAP(v97);
    const __m256 v99 = _mm256_add_ps(v86, v90);
    const __m256 v100 = _mm256_sub_ps(v86, v90);
    const __m256 v101 = SWAP(v100);
    const __m256 v102 = _mm256_add_ps(v96, v99);
    const __m256 v103 = _mm256_sub_ps(v96, v99);
    const __m256 v104 = _mm256_add_ps(v78, v102);
    const __m256 v105 = _mm256_fnmadd_ps(K_quarter, v102, v78);
    const __m256 v106 = _mm256_fmadd_ps(K_root_5, v103, v105);
    const __m256 v107 = _mm256_fnmadd_ps(K_root_5, v103, v105);
    const __m256 v108 = _mm256_fmadd_ps(K_ratio_5, v101, v98);
    const __m256 v109 = _mm256_fmsub_ps(K_ratio_5, v98, v101);
    const __m256 v110 = _mm256_fmadd_ps(K_sin_5, v108, v106);
    const __m256 v111 = _mm256_fnmadd_ps(K_sin_5, v108, v106);
    const __m256 v112 = _mm256_fmadd_ps(K_sin_5, v109, v107);
    const __m256 v113 = _mm256_fnmadd_ps(K_sin_5, v109, v107);
    const __m256 v114 = _mm256_add_ps(v83, v95);
    const __m256 v115 = _mm256_sub_ps(v83, v95);
    const __m256 v116 = SWAP(v115);
    const __m256 v117 = _mm256_add_ps(v87, v91);
    const __m256 v118 = _mm256_sub_ps(v87, v91);
    const __m256 v119 = SWAP(v118);
    const __m256 v120 = _mm256_add_ps(v114, v117);
    const __m256 v121 = _mm256_sub_ps(v114, v117);
    const __m256 v122 = _mm256_add_ps(v79, v120);
    const __m256 v123 = _mm256_fnmadd_ps(K_quarter, v120, v79);
    const __m256 v124 = _mm256_fmadd_ps(K_root_5, v121, v123);
    const __m256 v125 = _mm256_fnmadd_ps(K_root_5, v121, v123);
    const __m256 v126 = _mm256_fmadd_ps(K_ratio_5, v119, v116);
    const __m256 v127 = _mm256_fmsub_ps(K_ratio_5, v116, v119);
    const __m256 v128 = _mm256_fmadd_ps(K_sin_5, v126, v124);
    const __m256 v129 = _mm256_fnmadd_ps(K_sin_5, v126, v124);
    const __m256 v130 = _mm256_fmadd_ps(K_sin_5, v127, v125);
    const __m256 v131 = _mm256_fnmadd_ps(K_sin_5, v127, v125);
    const __m256 v132 = PAIRLO(v104, v128);
    const __m256 v134 = PAIRLO(v112, v131);
    const __m256 v136 = LANES_LOW(v132, v134);
    const __m256 v140 = PAIRLO(v111, v122);
    const __m256 v142 = PAIRLO(v110, v130);
    const __m256 v144 = LANES_LOW(v140, v142);
    const __m256 v148 = PAIRLO(v113, v129);
    const __m256 v152 = _mm256_add_ps(v75, v73);
    const __m256 v153 = _mm256_sub_ps(v75, v73);
    const __m256 v154 = SWAP(v153);
    const __m256 v155 = _mm256_fnmadd_ps(W2_0, v154, v152);
    const __m256 v156 = _mm256_fmadd_ps(W2_0, v152, v154);
    const __m256 v157 = _mm256_add_ps(v148, v72);
    const __m256 v158 = _mm256_sub_ps(v148, v72);
    const __m256 v159 = SWAP(v158);
    const __m256 v160 = _mm256_fnmadd_ps(W2_1, v159, v157);
    const __m256 v161 = _mm256_fmadd_ps(W2_1, v157, v159);
    const __m256 v162 = _mm256_fnmadd_ps(W2_2, v160, v155);
    const __m256 v163 = _mm256_fmadd_ps(W2_2, v160, v155);
    const __m256 v164 = _mm256_fmadd_ps(W2_3, v163, v74);
    const __m256 v165 = _mm256_fnmadd_ps(W2_4, v163, v74);
    const __m256 v166 = _mm256_fnmadd_ps(W2_5, v162, v165);
    const __m256 v167 = _mm256_fmadd_ps(W2_5, v162, v165);
    const __m256 v168 = _mm256_fmadd_ps(W2_6, v161, v156);
    const __m256 v169 = _mm256_fnmadd_ps(W2_8, v161, v156);
    const __m256 v170 = _mm256_fmadd_ps(W2_7, v168, v167);
    const __m256 v171 = _mm256_fnmadd_ps(W2_7, v168, v167);
    const __m256 v172 = _mm256_fmadd_ps(W2_9, v169, v166);
    const __m256 v173 = _mm256_fnmadd_ps(W2_9, v169, v166);
    store_first((float *)(y + 64), v164, 2);
    store_first((float *)(y + 144), v170, 2);
    store_first((float *)(y + 224), v172, 2);
    store_first((float *)(y + 304), v173, 2);
    store_first((float *)(y + 384), v171, 2);
    const __m256 v174 = _mm256_add_ps(v63, v61);
    const __m256 v175 = _mm256_sub_ps(v63, v61);
    const __m256 v176 = SWAP(v175);
    const __m256 v177 = _mm256_fnmadd_ps(W0_0, v176, v174);
    const __m256 v178 = _mm256_fmadd_ps(W0_0, v174, v176);
    const __m256 v179 = _mm256_add_ps(v136, v60);
    const __m256 v180 = _mm256_sub_ps(v136, v60);
    const __m256 v181 = SWAP(v180);
    const __m256 v182 = _mm256_fnmadd_ps(W0_1, v181, v179);
    const __m256 v183 = _mm256_fmadd_ps(W0_1, v179, v181);
    const __m256 v184 = _mm256_fnmadd_ps(W0_2, v182, v177);
    const __m256 v185 = _mm256_fmadd_ps(W0_2, v182, v177);
    const __m256 v186 = _mm256_fmadd_ps(W0_3, v185, v62);
    const __m256 v187 = _mm256_fnmadd_ps(W0_4, v185, v62);
    const __m256 v188 = _mm256_fnmadd_ps(W0_5, v184, v187);
    const __m256 v189 = _mm256_fmadd_ps(W0_5, v184, v187);
    const __m256 v190 = _mm256_fmadd_ps(W0_6, v183, v178);
    const __m256 v191 = _mm256_fnmadd_ps(W0_8, v183, v178);
    const __m256 v192 = _mm256_fmadd_ps(W0_7, v190, v189);
    const __m256 v193 = _mm256_fnmadd_ps(W0_7, v190, v189);
    const __m256 v194 = _mm256_fmadd_ps(W0_9, v191, v188);
    const __m256 v195 = _mm256_fnmadd_ps(W0_9, v191, v188);
    _mm256_storeu_ps((float *)y, v186);
    _mm256_storeu_ps((float *)(y + 80), v192);
    _mm256_storeu_ps((float *)(y + 160), v194);
    _mm256_storeu_ps((float *)(y + 240), v195);
    _mm256_storeu_ps((float *)(y + 320), v193);
    const __m256 v196 = _mm256_add_ps(v71, v69);
    const __m256 v197 = _mm256_sub_ps(v71, v69);
    const __m256 v198 = SWAP(v197);
    const __m256 v199 = _mm256_fnmadd_ps(W1_0, v198, v196);
    const __m256 v200 = _mm256_fmadd_ps(W1_0, v196, v198);
    const __m256 v201 = _mm256_add_ps(v144, v68);
    const __m256 v202 = _mm256_sub_ps(v144, v68);
    const __m256 v203 = SWAP(v202);
    const __m256 v204 = _mm256_fnmadd_ps(W1_1, v203, v201);
    const __m256 v205 = _mm256_fmadd_ps(W1_1, v201, v203);
    const __m256 v206 = _mm256_fnmadd_ps(W1_2, v204, v199);
    const __m256 v207 = _mm256_fmadd_ps(W1_2, v204, v199);
    const __m256 v208 = _mm256_fmadd_ps(W1_3, v207, v70);
    const __m256 v209 = _mm256_fnmadd_ps(W1_4, v207, v70);
    const __m256 v210 = _mm256_fnmadd_ps(W1_5, v206, v209);
    const __m256 v211 = _mm256_fmadd_ps(W1_5, v206, v209);
    const __m256 v212 = _mm256_fmadd_ps(W1_6, v205, v200);
    const __m256 v213 = _mm256_fnmadd_ps(W1_8, v205, v200);
    const __m256 v214 = _mm256_fmadd_ps(W1_7, v212, v211);
    const __m256 v215 = _mm256_fnmadd_ps(W1_7, v212, v211);
    const __m256 v216 = _mm256_fmadd_ps(W1_9, v213, v210);
    const __m256 v217 = _mm256_fnmadd_ps(W1_9, v213, v210);
    _mm256_storeu_ps((float *)(y + 32), v208);
    _mm256_storeu_ps((float *)(y + 112), v214);
    _mm256_storeu_ps((float *)(y + 192), v216);
    _mm256_storeu_ps((float *)(y + 272), v217);
    _mm256_storeu_ps((float *)(y + 352), v215);
    return 0;
}
