/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* fcp_whole_54_bwd_avx512_f32 - the transform of 54 points, whole.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   One backward complex DFT of 54 points, not normalized, from in to out, which may be one
 *   array. The values are interleaved, and the buffers need no alignment beyond that of a number.
 *   The transform is one of 6 x 9 points: transforms of 6 points over the 9 columns, then
 *   butterflies of radix 9 under the twiddles of 4 rows, or of the rows that are left. The
 *   columns are taken in signed digits, so the legs j and -j of these butterflies have conjugate
 *   twiddles, and the constants hold the products of the twiddles and the butterfly.
 *   The kernel has the parameters of a plan's executor, so that a plan calls it without anything
 *   in between. It does not read the first two.
 *
 * Figures, the whole transform
 *   register width         256 bits (ymm): 8 floats in a register, 32 registers
 *   arithmetic             150: 60 add/sub, 0 mul, 90 fused multiply-add, 0 sign flips
 *   shuffles               46
 *   loads / stores         18 / 18
 *   values alive at once   23 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_fcp.exe --isa avx512_f32 --kernel fcp_whole_54_bwd_avx512_f32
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
static const __m256 W0_0 = { 0.0f, 0.0f, 0.36397023f, -0.36397023f, 0.83909963f, -0.83909963f, 1.7320508f, -1.7320508f };
static const __m256 W0_1 = { 1.0f, 1.0f, 0.9396926f, 0.9396926f, 0.76604444f, 0.76604444f, 0.5f, 0.5f };
static const __m256 W0_10 = { 0.38302222f, 0.38302222f, 0.3431208f, 0.3431208f, 0.2985793f, 0.2985793f, 0.25f, 0.25f };
static const __m256 W0_11 = { -0.66341395f, 0.66341395f, -0.5943027f, 0.5943027f, -0.5171545f, 0.5171545f, -0.4330127f, 0.4330127f };
static const __m256 W0_12 = { -0.83909963f, 0.83909963f, -0.65771035f, 0.65771035f, -0.5022189f, 0.5022189f, -0.36397023f, 0.36397023f };
static const __m256 W0_13 = { 0.76604444f, 0.76604444f, 0.8354878f, 0.8354878f, 0.89363264f, 0.89363264f, 0.9396926f, 0.9396926f };
static const __m256 W0_14 = { 0.38302222f, 0.38302222f, 0.4177439f, 0.4177439f, 0.44681632f, 0.44681632f, 0.4698463f, 0.4698463f };
static const __m256 W0_15 = { -0.66341395f, 0.66341395f, -0.72355367f, 0.72355367f, -0.77390857f, 0.77390857f, -0.81379768f, 0.81379768f };
static const __m256 W0_2 = { 0.5f, 0.5f, 0.4698463f, 0.4698463f, 0.38302222f, 0.38302222f, 0.25f, 0.25f };
static const __m256 W0_3 = { -0.8660254f, 0.8660254f, -0.81379768f, 0.81379768f, -0.66341395f, 0.66341395f, -0.4330127f, 0.4330127f };
static const __m256 W0_4 = { 0.0f, 0.0f, 0.1168832368f, -0.1168832368f, 0.23700435f, -0.23700435f, 0.36397023f, -0.36397023f };
static const __m256 W0_5 = { 1.0f, 1.0f, 0.993238358f, 0.993238358f, 0.9730449f, 0.9730449f, 0.9396926f, 0.9396926f };
static const __m256 W0_6 = { 0.5f, 0.5f, 0.496619179f, 0.496619179f, 0.48652244f, 0.48652244f, 0.4698463f, 0.4698463f };
static const __m256 W0_7 = { -0.8660254f, 0.8660254f, -0.86016965f, 0.86016965f, -0.8426816f, 0.8426816f, -0.81379768f, 0.81379768f };
static const __m256 W0_8 = { 0.83909963f, -0.83909963f, 1.0599381f, -1.0599381f, 1.3432331f, -1.3432331f, 1.7320508f, -1.7320508f };
static const __m256 W0_9 = { 0.76604444f, 0.76604444f, 0.6862416f, 0.6862416f, 0.5971586f, 0.5971586f, 0.5f, 0.5f };
static const __m256 W1_0 = { 5.671282f, -5.671282f, -5.671282f, 5.671282f, 5.671282f, -5.671282f, 5.671282f, -5.671282f };
static const __m256 W1_1 = { 0.17364818f, 0.17364818f, -0.17364818f, -0.17364818f, 0.17364818f, 0.17364818f, 0.17364818f, 0.17364818f };
static const __m256 W1_10 = { 0.198039883f, 0.198039883f, 0.14340162f, 0.14340162f, 0.198039883f, 0.198039883f, 0.198039883f, 0.198039883f };
static const __m256 W1_11 = { -0.34301514f, 0.34301514f, -0.24837889f, 0.24837889f, -0.34301514f, 0.34301514f, -0.34301514f, 0.34301514f };
static const __m256 W1_12 = { -0.23700435f, 0.23700435f, -0.1168832368f, 0.1168832368f, -0.23700435f, 0.23700435f, -0.23700435f, 0.23700435f };
static const __m256 W1_13 = { 0.9730449f, 0.9730449f, 0.993238358f, 0.993238358f, 0.9730449f, 0.9730449f, 0.9730449f, 0.9730449f };
static const __m256 W1_14 = { 0.48652244f, 0.48652244f, 0.496619179f, 0.496619179f, 0.48652244f, 0.48652244f, 0.48652244f, 0.48652244f };
static const __m256 W1_15 = { -0.8426816f, 0.8426816f, -0.86016965f, 0.86016965f, -0.8426816f, 0.8426816f, -0.8426816f, 0.8426816f };
static const __m256 W1_2 = { 0.08682409f, 0.08682409f, -0.08682409f, -0.08682409f, 0.08682409f, 0.08682409f, 0.08682409f, 0.08682409f };
static const __m256 W1_3 = { -0.15038373f, 0.15038373f, 0.15038373f, -0.15038373f, -0.15038373f, 0.15038373f, -0.15038373f, 0.15038373f };
static const __m256 W1_4 = { 0.5022189f, -0.5022189f, 0.65771035f, -0.65771035f, 0.5022189f, -0.5022189f, 0.5022189f, -0.5022189f };
static const __m256 W1_5 = { 0.89363264f, 0.89363264f, 0.8354878f, 0.8354878f, 0.89363264f, 0.89363264f, 0.89363264f, 0.89363264f };
static const __m256 W1_6 = { 0.44681632f, 0.44681632f, 0.4177439f, 0.4177439f, 0.44681632f, 0.44681632f, 0.44681632f, 0.44681632f };
static const __m256 W1_7 = { -0.77390857f, 0.77390857f, -0.72355367f, 0.72355367f, -0.77390857f, 0.77390857f, -0.77390857f, 0.77390857f };
static const __m256 W1_8 = { 2.3182606f, -2.3182606f, 3.3402326f, -3.3402326f, 2.3182606f, -2.3182606f, 2.3182606f, -2.3182606f };
static const __m256 W1_9 = { 0.39607977f, 0.39607977f, 0.286803233f, 0.286803233f, 0.39607977f, 0.39607977f, 0.39607977f, 0.39607977f };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
int fcp_whole_54_bwd_avx512_f32(const void *plan, int dir, const float *in, float *out)
{
    const char *const x = (const char *)in;
    char *const y = (char *)out;
    (void)plan;
    (void)dir;
    const __m256 v0 = _mm256_loadu_ps((const float *)(x + 400));
    const __m256 v1 = _mm256_loadu_ps((const float *)(x + 184));
    const __m256 v2 = _mm256_add_ps(v0, v1);
    const __m256 v3 = _mm256_sub_ps(v0, v1);
    const __m256 v4 = _mm256_loadu_ps((const float *)(x + 112));
    const __m256 v5 = _mm256_loadu_ps((const float *)(x + 328));
    const __m256 v6 = _mm256_add_ps(v4, v5);
    const __m256 v7 = _mm256_sub_ps(v4, v5);
    const __m256 v8 = _mm256_loadu_ps((const float *)(x + 256));
    const __m256 v9 = _mm256_loadu_ps((const float *)(x + 40));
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
    const __m256 v30 = LANES_LOW(v26, v28);
    const __m256 v31 = LANES_LOW(v27, v29);
    const __m256 v32 = LANES_HIGH(v26, v28);
    const __m256 v33 = LANES_HIGH(v27, v29);
    const __m256 v34 = PAIRLO(v17, v25);
    const __m256 v35 = PAIRHI(v17, v25);
    const __m256 v36 = LANES_SWAP(v34);
    const __m256 v37 = LANES_SWAP(v35);
    const __m256 v38 = _mm256_loadu_ps((const float *)x);
    const __m256 v39 = _mm256_loadu_ps((const float *)(x + 216));
    const __m256 v40 = _mm256_add_ps(v38, v39);
    const __m256 v41 = _mm256_sub_ps(v38, v39);
    const __m256 v42 = _mm256_loadu_ps((const float *)(x + 144));
    const __m256 v43 = _mm256_loadu_ps((const float *)(x + 360));
    const __m256 v44 = _mm256_add_ps(v42, v43);
    const __m256 v45 = _mm256_sub_ps(v42, v43);
    const __m256 v46 = _mm256_loadu_ps((const float *)(x + 288));
    const __m256 v47 = _mm256_loadu_ps((const float *)(x + 72));
    const __m256 v48 = _mm256_add_ps(v46, v47);
    const __m256 v49 = _mm256_sub_ps(v46, v47);
    const __m256 v50 = _mm256_add_ps(v44, v48);
    const __m256 v51 = _mm256_sub_ps(v44, v48);
    const __m256 v52 = SWAP(v51);
    const __m256 v53 = _mm256_add_ps(v40, v50);
    const __m256 v54 = _mm256_fnmadd_ps(K_half, v50, v40);
    const __m256 v55 = _mm256_fmadd_ps(K_sin_3, v52, v54);
    const __m256 v56 = _mm256_fnmadd_ps(K_sin_3, v52, v54);
    const __m256 v57 = _mm256_add_ps(v45, v49);
    const __m256 v58 = _mm256_sub_ps(v45, v49);
    const __m256 v59 = SWAP(v58);
    const __m256 v60 = _mm256_add_ps(v41, v57);
    const __m256 v61 = _mm256_fnmadd_ps(K_half, v57, v41);
    const __m256 v62 = _mm256_fmadd_ps(K_sin_3, v59, v61);
    const __m256 v63 = _mm256_fnmadd_ps(K_sin_3, v59, v61);
    const __m256 v64 = PAIRLO(v53, v62);
    const __m256 v65 = PAIRHI(v53, v62);
    const __m256 v66 = PAIRLO(v56, v60);
    const __m256 v67 = PAIRHI(v56, v60);
    const __m256 v68 = LANES_LOW(v64, v66);
    const __m256 v69 = LANES_LOW(v65, v67);
    const __m256 v70 = LANES_HIGH(v64, v66);
    const __m256 v71 = LANES_HIGH(v65, v67);
    const __m256 v72 = PAIRLO(v55, v63);
    const __m256 v73 = PAIRHI(v55, v63);
    const __m256 v74 = LANES_SWAP(v72);
    const __m256 v75 = LANES_SWAP(v73);
    const __m256 v76 = load_first((const float *)(x + 32), 1);
    const __m256 v77 = load_first((const float *)(x + 248), 1);
    const __m256 v78 = _mm256_add_ps(v76, v77);
    const __m256 v79 = _mm256_sub_ps(v76, v77);
    const __m256 v80 = load_first((const float *)(x + 176), 1);
    const __m256 v81 = load_first((const float *)(x + 392), 1);
    const __m256 v82 = _mm256_add_ps(v80, v81);
    const __m256 v83 = _mm256_sub_ps(v80, v81);
    const __m256 v84 = load_first((const float *)(x + 320), 1);
    const __m256 v85 = load_first((const float *)(x + 104), 1);
    const __m256 v86 = _mm256_add_ps(v84, v85);
    const __m256 v87 = _mm256_sub_ps(v84, v85);
    const __m256 v88 = _mm256_add_ps(v82, v86);
    const __m256 v89 = _mm256_sub_ps(v82, v86);
    const __m256 v90 = SWAP(v89);
    const __m256 v91 = _mm256_add_ps(v78, v88);
    const __m256 v92 = _mm256_fnmadd_ps(K_half, v88, v78);
    const __m256 v93 = _mm256_fmadd_ps(K_sin_3, v90, v92);
    const __m256 v94 = _mm256_fnmadd_ps(K_sin_3, v90, v92);
    const __m256 v95 = _mm256_add_ps(v83, v87);
    const __m256 v96 = _mm256_sub_ps(v83, v87);
    const __m256 v97 = SWAP(v96);
    const __m256 v98 = _mm256_add_ps(v79, v95);
    const __m256 v99 = _mm256_fnmadd_ps(K_half, v95, v79);
    const __m256 v100 = _mm256_fmadd_ps(K_sin_3, v97, v99);
    const __m256 v101 = _mm256_fnmadd_ps(K_sin_3, v97, v99);
    const __m256 v102 = PAIRLO(v91, v100);
    const __m256 v104 = PAIRLO(v94, v98);
    const __m256 v106 = LANES_LOW(v102, v104);
    const __m256 v110 = PAIRLO(v93, v101);
    const __m256 v114 = _mm256_add_ps(v75, v35);
    const __m256 v115 = _mm256_sub_ps(v75, v35);
    const __m256 v116 = SWAP(v115);
    const __m256 v117 = _mm256_fnmadd_ps(W1_0, v116, v114);
    const __m256 v118 = _mm256_fmadd_ps(W1_0, v114, v116);
    const __m256 v119 = _mm256_fmadd_ps(W1_1, v117, v72);
    const __m256 v120 = _mm256_fnmadd_ps(W1_2, v117, v72);
    const __m256 v121 = _mm256_fmadd_ps(W1_3, v118, v120);
    const __m256 v122 = _mm256_fnmadd_ps(W1_3, v118, v120);
    const __m256 v123 = _mm256_add_ps(v110, v36);
    const __m256 v124 = _mm256_sub_ps(v110, v36);
    const __m256 v125 = SWAP(v124);
    const __m256 v126 = _mm256_fnmadd_ps(W1_0, v125, v123);
    const __m256 v127 = _mm256_fmadd_ps(W1_0, v123, v125);
    const __m256 v128 = _mm256_fmadd_ps(W1_1, v126, v73);
    const __m256 v129 = _mm256_fnmadd_ps(W1_2, v126, v73);
    const __m256 v130 = _mm256_fmadd_ps(W1_3, v127, v129);
    const __m256 v131 = _mm256_fnmadd_ps(W1_3, v127, v129);
    const __m256 v132 = _mm256_add_ps(v74, v34);
    const __m256 v133 = _mm256_sub_ps(v74, v34);
    const __m256 v134 = SWAP(v133);
    const __m256 v135 = _mm256_fnmadd_ps(W1_0, v134, v132);
    const __m256 v136 = _mm256_fmadd_ps(W1_0, v132, v134);
    const __m256 v137 = _mm256_fmadd_ps(W1_1, v135, v37);
    const __m256 v138 = _mm256_fnmadd_ps(W1_2, v135, v37);
    const __m256 v139 = _mm256_fmadd_ps(W1_3, v136, v138);
    const __m256 v140 = _mm256_fnmadd_ps(W1_3, v136, v138);
    const __m256 v141 = _mm256_add_ps(v128, v137);
    const __m256 v142 = _mm256_sub_ps(v128, v137);
    const __m256 v143 = SWAP(v142);
    const __m256 v144 = _mm256_fnmadd_ps(W1_4, v143, v141);
    const __m256 v145 = _mm256_fmadd_ps(W1_4, v141, v143);
    const __m256 v146 = _mm256_fmadd_ps(W1_5, v144, v119);
    const __m256 v147 = _mm256_fnmadd_ps(W1_6, v144, v119);
    const __m256 v148 = _mm256_fmadd_ps(W1_7, v145, v147);
    const __m256 v149 = _mm256_fnmadd_ps(W1_7, v145, v147);
    const __m256 v150 = _mm256_add_ps(v130, v139);
    const __m256 v151 = _mm256_sub_ps(v130, v139);
    const __m256 v152 = SWAP(v151);
    const __m256 v153 = _mm256_fnmadd_ps(W1_8, v152, v150);
    const __m256 v154 = _mm256_fmadd_ps(W1_8, v150, v152);
    const __m256 v155 = _mm256_fmadd_ps(W1_9, v153, v121);
    const __m256 v156 = _mm256_fnmadd_ps(W1_10, v153, v121);
    const __m256 v157 = _mm256_fmadd_ps(W1_11, v154, v156);
    const __m256 v158 = _mm256_fnmadd_ps(W1_11, v154, v156);
    const __m256 v159 = _mm256_add_ps(v131, v140);
    const __m256 v160 = _mm256_sub_ps(v131, v140);
    const __m256 v161 = SWAP(v160);
    const __m256 v162 = _mm256_fnmadd_ps(W1_12, v161, v159);
    const __m256 v163 = _mm256_fmadd_ps(W1_12, v159, v161);
    const __m256 v164 = _mm256_fmadd_ps(W1_13, v162, v122);
    const __m256 v165 = _mm256_fnmadd_ps(W1_14, v162, v122);
    const __m256 v166 = _mm256_fmadd_ps(W1_15, v163, v165);
    const __m256 v167 = _mm256_fnmadd_ps(W1_15, v163, v165);
    store_first((float *)(y + 32), v146, 2);
    store_first((float *)(y + 80), v155, 2);
    store_first((float *)(y + 128), v166, 2);
    store_first((float *)(y + 176), v148, 2);
    store_first((float *)(y + 224), v157, 2);
    store_first((float *)(y + 272), v167, 2);
    store_first((float *)(y + 320), v149, 2);
    store_first((float *)(y + 368), v158, 2);
    store_first((float *)(y + 416), v164, 2);
    const __m256 v168 = _mm256_add_ps(v71, v31);
    const __m256 v169 = _mm256_sub_ps(v71, v31);
    const __m256 v170 = SWAP(v169);
    const __m256 v171 = _mm256_fnmadd_ps(W0_0, v170, v168);
    const __m256 v172 = _mm256_fmadd_ps(W0_0, v168, v170);
    const __m256 v173 = _mm256_fmadd_ps(W0_1, v171, v68);
    const __m256 v174 = _mm256_fnmadd_ps(W0_2, v171, v68);
    const __m256 v175 = _mm256_fmadd_ps(W0_3, v172, v174);
    const __m256 v176 = _mm256_fnmadd_ps(W0_3, v172, v174);
    const __m256 v177 = _mm256_add_ps(v106, v32);
    const __m256 v178 = _mm256_sub_ps(v106, v32);
    const __m256 v179 = SWAP(v178);
    const __m256 v180 = _mm256_fnmadd_ps(W0_0, v179, v177);
    const __m256 v181 = _mm256_fmadd_ps(W0_0, v177, v179);
    const __m256 v182 = _mm256_fmadd_ps(W0_1, v180, v69);
    const __m256 v183 = _mm256_fnmadd_ps(W0_2, v180, v69);
    const __m256 v184 = _mm256_fmadd_ps(W0_3, v181, v183);
    const __m256 v185 = _mm256_fnmadd_ps(W0_3, v181, v183);
    const __m256 v186 = _mm256_add_ps(v70, v30);
    const __m256 v187 = _mm256_sub_ps(v70, v30);
    const __m256 v188 = SWAP(v187);
    const __m256 v189 = _mm256_fnmadd_ps(W0_0, v188, v186);
    const __m256 v190 = _mm256_fmadd_ps(W0_0, v186, v188);
    const __m256 v191 = _mm256_fmadd_ps(W0_1, v189, v33);
    const __m256 v192 = _mm256_fnmadd_ps(W0_2, v189, v33);
    const __m256 v193 = _mm256_fmadd_ps(W0_3, v190, v192);
    const __m256 v194 = _mm256_fnmadd_ps(W0_3, v190, v192);
    const __m256 v195 = _mm256_add_ps(v182, v191);
    const __m256 v196 = _mm256_sub_ps(v182, v191);
    const __m256 v197 = SWAP(v196);
    const __m256 v198 = _mm256_fnmadd_ps(W0_4, v197, v195);
    const __m256 v199 = _mm256_fmadd_ps(W0_4, v195, v197);
    const __m256 v200 = _mm256_fmadd_ps(W0_5, v198, v173);
    const __m256 v201 = _mm256_fnmadd_ps(W0_6, v198, v173);
    const __m256 v202 = _mm256_fmadd_ps(W0_7, v199, v201);
    const __m256 v203 = _mm256_fnmadd_ps(W0_7, v199, v201);
    const __m256 v204 = _mm256_add_ps(v184, v193);
    const __m256 v205 = _mm256_sub_ps(v184, v193);
    const __m256 v206 = SWAP(v205);
    const __m256 v207 = _mm256_fnmadd_ps(W0_8, v206, v204);
    const __m256 v208 = _mm256_fmadd_ps(W0_8, v204, v206);
    const __m256 v209 = _mm256_fmadd_ps(W0_9, v207, v175);
    const __m256 v210 = _mm256_fnmadd_ps(W0_10, v207, v175);
    const __m256 v211 = _mm256_fmadd_ps(W0_11, v208, v210);
    const __m256 v212 = _mm256_fnmadd_ps(W0_11, v208, v210);
    const __m256 v213 = _mm256_add_ps(v185, v194);
    const __m256 v214 = _mm256_sub_ps(v185, v194);
    const __m256 v215 = SWAP(v214);
    const __m256 v216 = _mm256_fnmadd_ps(W0_12, v215, v213);
    const __m256 v217 = _mm256_fmadd_ps(W0_12, v213, v215);
    const __m256 v218 = _mm256_fmadd_ps(W0_13, v216, v176);
    const __m256 v219 = _mm256_fnmadd_ps(W0_14, v216, v176);
    const __m256 v220 = _mm256_fmadd_ps(W0_15, v217, v219);
    const __m256 v221 = _mm256_fnmadd_ps(W0_15, v217, v219);
    _mm256_storeu_ps((float *)y, v200);
    _mm256_storeu_ps((float *)(y + 48), v209);
    _mm256_storeu_ps((float *)(y + 96), v220);
    _mm256_storeu_ps((float *)(y + 144), v202);
    _mm256_storeu_ps((float *)(y + 192), v211);
    _mm256_storeu_ps((float *)(y + 240), v221);
    _mm256_storeu_ps((float *)(y + 288), v203);
    _mm256_storeu_ps((float *)(y + 336), v212);
    _mm256_storeu_ps((float *)(y + 384), v218);
    return 0;
}
