/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* fcp_whole_56_bwd_avx512_f32 - the transform of 56 points, whole.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   One backward complex DFT of 56 points, not normalized, from in to out, which may be one
 *   array. The values are interleaved, and the buffers need no alignment beyond that of a number.
 *   The transform is one of 14 x 4 points: transforms of 14 points over the 4 columns, then
 *   butterflies of radix 4 under the twiddles of 4 rows, or of the rows that are left. The
 *   columns are taken in signed digits, so the legs j and -j of these butterflies have conjugate
 *   twiddles, and the constants hold the products of the twiddles and the butterfly.
 *   The kernel has the parameters of a plan's executor, so that a plan calls it without anything
 *   in between. It does not read the first two.
 *
 * Figures, the whole transform
 *   register width         256 bits (ymm): 8 floats in a register, 32 registers
 *   arithmetic             118: 40 add/sub, 0 mul, 78 fused multiply-add, 0 sign flips
 *   shuffles               42
 *   loads / stores         14 / 16
 *   values alive at once   20 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_fcp.exe --isa avx512_f32 --kernel fcp_whole_56_bwd_avx512_f32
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
static const __m256 K_cos_7_1 = { 0.6234898f, 0.6234898f, 0.6234898f, 0.6234898f, 0.6234898f, 0.6234898f, 0.6234898f, 0.6234898f };
static const __m256 K_cos_7_2 = { -0.22252093f, -0.22252093f, -0.22252093f, -0.22252093f, -0.22252093f, -0.22252093f, -0.22252093f, -0.22252093f };
static const __m256 K_cos_7_3 = { -0.90096887f, -0.90096887f, -0.90096887f, -0.90096887f, -0.90096887f, -0.90096887f, -0.90096887f, -0.90096887f };
static const __m256 K_ratio_7_1_2 = { 1.2469796f, 1.2469796f, 1.2469796f, 1.2469796f, 1.2469796f, 1.2469796f, 1.2469796f, 1.2469796f };
static const __m256 K_ratio_7_1_3 = { 0.5549581f, 0.5549581f, 0.5549581f, 0.5549581f, 0.5549581f, 0.5549581f, 0.5549581f, 0.5549581f };
static const __m256 K_ratio_7_2_2 = { -0.44504187f, -0.44504187f, -0.44504187f, -0.44504187f, -0.44504187f, -0.44504187f, -0.44504187f, -0.44504187f };
static const __m256 K_ratio_7_2_3 = { -0.80193774f, -0.80193774f, -0.80193774f, -0.80193774f, -0.80193774f, -0.80193774f, -0.80193774f, -0.80193774f };
static const __m256 K_ratio_7_3_2 = { -1.8019377f, -1.8019377f, -1.8019377f, -1.8019377f, -1.8019377f, -1.8019377f, -1.8019377f, -1.8019377f };
static const __m256 K_ratio_7_3_3 = { 2.2469796f, 2.2469796f, 2.2469796f, 2.2469796f, 2.2469796f, 2.2469796f, 2.2469796f, 2.2469796f };
static const __m256 K_sin_7_1 = { -0.7818315f, 0.7818315f, -0.7818315f, 0.7818315f, -0.7818315f, 0.7818315f, -0.7818315f, 0.7818315f };
static const __m256 K_sin_7_2 = { -0.9749279f, 0.9749279f, -0.9749279f, 0.9749279f, -0.9749279f, 0.9749279f, -0.9749279f, 0.9749279f };
static const __m256 K_sin_7_3 = { -0.43388374f, 0.43388374f, -0.43388374f, 0.43388374f, -0.43388374f, 0.43388374f, -0.43388374f, 0.43388374f };
static const __m256 W0_0 = { 0.0f, 0.0f, -0.22824347f, 0.22824347f, -0.48157462f, 0.48157462f, -0.7974734f, 0.7974734f };
static const __m256 W0_1 = { 1.0f, 1.0f, 0.9749279f, 0.9749279f, 0.90096887f, 0.90096887f, 0.7818315f, 0.7818315f };
static const __m256 W0_2 = { 0.0f, 0.0f, 0.11267294f, -0.11267294f, 0.22824347f, -0.22824347f, 0.349915134f, -0.349915134f };
static const __m256 W0_3 = { 1.0f, 1.0f, 0.9937122f, 0.9937122f, 0.9749279f, 0.9749279f, 0.94388333f, 0.94388333f };
static const __m256 W0_4 = { -1.0f, 1.0f, -0.9937122f, 0.9937122f, -0.9749279f, 0.9749279f, -0.94388333f, 0.94388333f };
static const __m256 W1_0 = { -1.25396034f, 1.25396034f, -2.0765214f, 2.0765214f, -4.381286f, 4.381286f, -1.0737418e+09f, 1.0737418e+09f };
static const __m256 W1_1 = { 0.6234898f, 0.6234898f, 0.43388374f, 0.43388374f, 0.22252093f, 0.22252093f, 9.313226e-10f, 9.313226e-10f };
static const __m256 W1_2 = { 0.48157462f, -0.48157462f, 0.62834165f, -0.62834165f, 0.7974734f, -0.7974734f, 1.0f, -1.0f };
static const __m256 W1_3 = { 0.90096887f, 0.90096887f, 0.8467242f, 0.8467242f, 0.7818315f, 0.7818315f, 0.70710678f, 0.70710678f };
static const __m256 W1_4 = { -0.90096887f, 0.90096887f, -0.8467242f, 0.8467242f, -0.7818315f, 0.7818315f, -0.70710678f, 0.70710678f };
static const __m256 W2_0 = { 4.381286f, -4.381286f, 2.0765214f, -2.0765214f, 1.25396034f, -1.25396034f, 0.7974734f, -0.7974734f };
static const __m256 W2_1 = { -0.22252093f, -0.22252093f, -0.43388374f, -0.43388374f, -0.6234898f, -0.6234898f, -0.7818315f, -0.7818315f };
static const __m256 W2_2 = { 1.25396034f, -1.25396034f, 1.5914909f, -1.5914909f, 2.0765214f, -2.0765214f, 2.8578358f, -2.8578358f };
static const __m256 W2_3 = { 0.6234898f, 0.6234898f, 0.5320321f, 0.5320321f, 0.43388374f, 0.43388374f, 0.33027906f, 0.33027906f };
static const __m256 W2_4 = { -0.6234898f, 0.6234898f, -0.5320321f, 0.5320321f, -0.43388374f, 0.43388374f, -0.33027906f, 0.33027906f };
static const __m256 W3_0 = { 0.48157462f, -0.48157462f, 0.22824347f, -0.22824347f, 0.48157462f, -0.48157462f, 0.48157462f, -0.48157462f };
static const __m256 W3_1 = { -0.90096887f, -0.90096887f, -0.9749279f, -0.9749279f, -0.90096887f, -0.90096887f, -0.90096887f, -0.90096887f };
static const __m256 W3_2 = { 4.381286f, -4.381286f, 8.875245f, -8.875245f, 4.381286f, -4.381286f, 4.381286f, -4.381286f };
static const __m256 W3_3 = { 0.22252093f, 0.22252093f, 0.11196448f, 0.11196448f, 0.22252093f, 0.22252093f, 0.22252093f, 0.22252093f };
static const __m256 W3_4 = { -0.22252093f, 0.22252093f, -0.11196448f, 0.11196448f, -0.22252093f, 0.22252093f, -0.22252093f, 0.22252093f };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
int fcp_whole_56_bwd_avx512_f32(const void *plan, int dir, const float *in, float *out)
{
    const char *const x = (const char *)in;
    char *const y = (char *)out;
    (void)plan;
    (void)dir;
    const __m256 v0 = wrapped_2(x + 432, x);
    const __m256 v1 = _mm256_loadu_ps((const float *)(x + 208));
    const __m256 v2 = _mm256_add_ps(v0, v1);
    const __m256 v3 = _mm256_sub_ps(v0, v1);
    const __m256 v4 = _mm256_loadu_ps((const float *)(x + 48));
    const __m256 v5 = _mm256_loadu_ps((const float *)(x + 272));
    const __m256 v6 = _mm256_add_ps(v4, v5);
    const __m256 v7 = _mm256_sub_ps(v4, v5);
    const __m256 v8 = _mm256_loadu_ps((const float *)(x + 112));
    const __m256 v9 = _mm256_loadu_ps((const float *)(x + 336));
    const __m256 v10 = _mm256_add_ps(v8, v9);
    const __m256 v11 = _mm256_sub_ps(v8, v9);
    const __m256 v12 = _mm256_loadu_ps((const float *)(x + 176));
    const __m256 v13 = _mm256_loadu_ps((const float *)(x + 400));
    const __m256 v14 = _mm256_add_ps(v12, v13);
    const __m256 v15 = _mm256_sub_ps(v12, v13);
    const __m256 v16 = _mm256_loadu_ps((const float *)(x + 240));
    const __m256 v17 = _mm256_loadu_ps((const float *)(x + 16));
    const __m256 v18 = _mm256_add_ps(v16, v17);
    const __m256 v19 = _mm256_sub_ps(v16, v17);
    const __m256 v20 = _mm256_loadu_ps((const float *)(x + 304));
    const __m256 v21 = _mm256_loadu_ps((const float *)(x + 80));
    const __m256 v22 = _mm256_add_ps(v20, v21);
    const __m256 v23 = _mm256_sub_ps(v20, v21);
    const __m256 v24 = _mm256_loadu_ps((const float *)(x + 368));
    const __m256 v25 = _mm256_loadu_ps((const float *)(x + 144));
    const __m256 v26 = _mm256_add_ps(v24, v25);
    const __m256 v27 = _mm256_sub_ps(v24, v25);
    const __m256 v28 = _mm256_add_ps(v6, v26);
    const __m256 v29 = _mm256_sub_ps(v6, v26);
    const __m256 v30 = SWAP(v29);
    const __m256 v31 = _mm256_add_ps(v10, v22);
    const __m256 v32 = _mm256_sub_ps(v10, v22);
    const __m256 v33 = SWAP(v32);
    const __m256 v34 = _mm256_add_ps(v14, v18);
    const __m256 v35 = _mm256_sub_ps(v14, v18);
    const __m256 v36 = SWAP(v35);
    const __m256 v37 = _mm256_add_ps(v31, v34);
    const __m256 v38 = _mm256_add_ps(v28, v37);
    const __m256 v39 = _mm256_add_ps(v2, v38);
    const __m256 v40 = _mm256_fmadd_ps(K_cos_7_1, v28, v2);
    const __m256 v41 = _mm256_fmadd_ps(K_cos_7_2, v31, v40);
    const __m256 v42 = _mm256_fmadd_ps(K_cos_7_3, v34, v41);
    const __m256 v43 = _mm256_fmadd_ps(K_ratio_7_1_2, v33, v30);
    const __m256 v44 = _mm256_fmadd_ps(K_ratio_7_1_3, v36, v43);
    const __m256 v45 = _mm256_fmadd_ps(K_sin_7_1, v44, v42);
    const __m256 v46 = _mm256_fnmadd_ps(K_sin_7_1, v44, v42);
    const __m256 v47 = _mm256_fmadd_ps(K_cos_7_2, v28, v2);
    const __m256 v48 = _mm256_fmadd_ps(K_cos_7_3, v31, v47);
    const __m256 v49 = _mm256_fmadd_ps(K_cos_7_1, v34, v48);
    const __m256 v50 = _mm256_fmadd_ps(K_ratio_7_2_2, v33, v30);
    const __m256 v51 = _mm256_fmadd_ps(K_ratio_7_2_3, v36, v50);
    const __m256 v52 = _mm256_fmadd_ps(K_sin_7_2, v51, v49);
    const __m256 v53 = _mm256_fnmadd_ps(K_sin_7_2, v51, v49);
    const __m256 v54 = _mm256_fmadd_ps(K_cos_7_3, v28, v2);
    const __m256 v55 = _mm256_fmadd_ps(K_cos_7_1, v31, v54);
    const __m256 v56 = _mm256_fmadd_ps(K_cos_7_2, v34, v55);
    const __m256 v57 = _mm256_fmadd_ps(K_ratio_7_3_2, v33, v30);
    const __m256 v58 = _mm256_fmadd_ps(K_ratio_7_3_3, v36, v57);
    const __m256 v59 = _mm256_fmadd_ps(K_sin_7_3, v58, v56);
    const __m256 v60 = _mm256_fnmadd_ps(K_sin_7_3, v58, v56);
    const __m256 v61 = _mm256_add_ps(v7, v27);
    const __m256 v62 = _mm256_sub_ps(v7, v27);
    const __m256 v63 = SWAP(v62);
    const __m256 v64 = _mm256_add_ps(v11, v23);
    const __m256 v65 = _mm256_sub_ps(v11, v23);
    const __m256 v66 = SWAP(v65);
    const __m256 v67 = _mm256_add_ps(v15, v19);
    const __m256 v68 = _mm256_sub_ps(v15, v19);
    const __m256 v69 = SWAP(v68);
    const __m256 v70 = _mm256_add_ps(v64, v67);
    const __m256 v71 = _mm256_add_ps(v61, v70);
    const __m256 v72 = _mm256_add_ps(v3, v71);
    const __m256 v73 = _mm256_fmadd_ps(K_cos_7_1, v61, v3);
    const __m256 v74 = _mm256_fmadd_ps(K_cos_7_2, v64, v73);
    const __m256 v75 = _mm256_fmadd_ps(K_cos_7_3, v67, v74);
    const __m256 v76 = _mm256_fmadd_ps(K_ratio_7_1_2, v66, v63);
    const __m256 v77 = _mm256_fmadd_ps(K_ratio_7_1_3, v69, v76);
    const __m256 v78 = _mm256_fmadd_ps(K_sin_7_1, v77, v75);
    const __m256 v79 = _mm256_fnmadd_ps(K_sin_7_1, v77, v75);
    const __m256 v80 = _mm256_fmadd_ps(K_cos_7_2, v61, v3);
    const __m256 v81 = _mm256_fmadd_ps(K_cos_7_3, v64, v80);
    const __m256 v82 = _mm256_fmadd_ps(K_cos_7_1, v67, v81);
    const __m256 v83 = _mm256_fmadd_ps(K_ratio_7_2_2, v66, v63);
    const __m256 v84 = _mm256_fmadd_ps(K_ratio_7_2_3, v69, v83);
    const __m256 v85 = _mm256_fmadd_ps(K_sin_7_2, v84, v82);
    const __m256 v86 = _mm256_fnmadd_ps(K_sin_7_2, v84, v82);
    const __m256 v87 = _mm256_fmadd_ps(K_cos_7_3, v61, v3);
    const __m256 v88 = _mm256_fmadd_ps(K_cos_7_1, v64, v87);
    const __m256 v89 = _mm256_fmadd_ps(K_cos_7_2, v67, v88);
    const __m256 v90 = _mm256_fmadd_ps(K_ratio_7_3_2, v66, v63);
    const __m256 v91 = _mm256_fmadd_ps(K_ratio_7_3_3, v69, v90);
    const __m256 v92 = _mm256_fmadd_ps(K_sin_7_3, v91, v89);
    const __m256 v93 = _mm256_fnmadd_ps(K_sin_7_3, v91, v89);
    const __m256 v94 = PAIRLO(v39, v78);
    const __m256 v95 = PAIRHI(v39, v78);
    const __m256 v96 = PAIRLO(v52, v92);
    const __m256 v97 = PAIRHI(v52, v92);
    const __m256 v98 = LANES_LOW(v94, v96);
    const __m256 v99 = LANES_LOW(v95, v97);
    const __m256 v100 = LANES_HIGH(v94, v96);
    const __m256 v101 = LANES_HIGH(v95, v97);
    const __m256 v102 = PAIRLO(v60, v86);
    const __m256 v103 = PAIRHI(v60, v86);
    const __m256 v104 = PAIRLO(v46, v72);
    const __m256 v105 = PAIRHI(v46, v72);
    const __m256 v106 = LANES_LOW(v102, v104);
    const __m256 v107 = LANES_LOW(v103, v105);
    const __m256 v108 = LANES_HIGH(v102, v104);
    const __m256 v109 = LANES_HIGH(v103, v105);
    const __m256 v110 = PAIRLO(v45, v85);
    const __m256 v111 = PAIRHI(v45, v85);
    const __m256 v112 = PAIRLO(v59, v93);
    const __m256 v113 = PAIRHI(v59, v93);
    const __m256 v114 = LANES_LOW(v110, v112);
    const __m256 v115 = LANES_LOW(v111, v113);
    const __m256 v116 = LANES_HIGH(v110, v112);
    const __m256 v117 = LANES_HIGH(v111, v113);
    const __m256 v118 = PAIRLO(v53, v79);
    const __m256 v119 = PAIRHI(v53, v79);
    const __m256 v120 = LANES_SWAP(v118);
    const __m256 v121 = LANES_SWAP(v119);
    const __m256 v122 = SWAP(v118);
    const __m256 v123 = _mm256_fnmadd_ps(W3_0, v122, v118);
    const __m256 v124 = _mm256_fnmadd_ps(W3_1, v123, v120);
    const __m256 v125 = _mm256_fmadd_ps(W3_1, v123, v120);
    const __m256 v126 = _mm256_add_ps(v121, v119);
    const __m256 v127 = _mm256_sub_ps(v121, v119);
    const __m256 v128 = SWAP(v127);
    const __m256 v129 = _mm256_fnmadd_ps(W3_2, v128, v126);
    const __m256 v130 = _mm256_fmadd_ps(W3_2, v126, v128);
    const __m256 v131 = _mm256_fnmadd_ps(W3_3, v129, v125);
    const __m256 v132 = _mm256_fmadd_ps(W3_3, v129, v125);
    const __m256 v133 = _mm256_fmadd_ps(W3_4, v130, v124);
    const __m256 v134 = _mm256_fnmadd_ps(W3_4, v130, v124);
    store_first((float *)(y + 96), v132, 2);
    store_first((float *)(y + 208), v133, 2);
    store_first((float *)(y + 320), v131, 2);
    store_first((float *)(y + 432), v134, 2);
    const __m256 v135 = SWAP(v98);
    const __m256 v136 = _mm256_fnmadd_ps(W0_0, v135, v98);
    const __m256 v137 = _mm256_fnmadd_ps(W0_1, v136, v100);
    const __m256 v138 = _mm256_fmadd_ps(W0_1, v136, v100);
    const __m256 v139 = _mm256_add_ps(v101, v99);
    const __m256 v140 = _mm256_sub_ps(v101, v99);
    const __m256 v141 = SWAP(v140);
    const __m256 v142 = _mm256_fnmadd_ps(W0_2, v141, v139);
    const __m256 v143 = _mm256_fmadd_ps(W0_2, v139, v141);
    const __m256 v144 = _mm256_fnmadd_ps(W0_3, v142, v138);
    const __m256 v145 = _mm256_fmadd_ps(W0_3, v142, v138);
    const __m256 v146 = _mm256_fmadd_ps(W0_4, v143, v137);
    const __m256 v147 = _mm256_fnmadd_ps(W0_4, v143, v137);
    _mm256_storeu_ps((float *)y, v145);
    _mm256_storeu_ps((float *)(y + 112), v146);
    _mm256_storeu_ps((float *)(y + 224), v144);
    _mm256_storeu_ps((float *)(y + 336), v147);
    const __m256 v148 = SWAP(v106);
    const __m256 v149 = _mm256_fnmadd_ps(W1_0, v148, v106);
    const __m256 v150 = _mm256_fnmadd_ps(W1_1, v149, v108);
    const __m256 v151 = _mm256_fmadd_ps(W1_1, v149, v108);
    const __m256 v152 = _mm256_add_ps(v109, v107);
    const __m256 v153 = _mm256_sub_ps(v109, v107);
    const __m256 v154 = SWAP(v153);
    const __m256 v155 = _mm256_fnmadd_ps(W1_2, v154, v152);
    const __m256 v156 = _mm256_fmadd_ps(W1_2, v152, v154);
    const __m256 v157 = _mm256_fnmadd_ps(W1_3, v155, v151);
    const __m256 v158 = _mm256_fmadd_ps(W1_3, v155, v151);
    const __m256 v159 = _mm256_fmadd_ps(W1_4, v156, v150);
    const __m256 v160 = _mm256_fnmadd_ps(W1_4, v156, v150);
    _mm256_storeu_ps((float *)(y + 32), v158);
    _mm256_storeu_ps((float *)(y + 144), v159);
    _mm256_storeu_ps((float *)(y + 256), v157);
    _mm256_storeu_ps((float *)(y + 368), v160);
    const __m256 v161 = SWAP(v114);
    const __m256 v162 = _mm256_fnmadd_ps(W2_0, v161, v114);
    const __m256 v163 = _mm256_fnmadd_ps(W2_1, v162, v116);
    const __m256 v164 = _mm256_fmadd_ps(W2_1, v162, v116);
    const __m256 v165 = _mm256_add_ps(v117, v115);
    const __m256 v166 = _mm256_sub_ps(v117, v115);
    const __m256 v167 = SWAP(v166);
    const __m256 v168 = _mm256_fnmadd_ps(W2_2, v167, v165);
    const __m256 v169 = _mm256_fmadd_ps(W2_2, v165, v167);
    const __m256 v170 = _mm256_fnmadd_ps(W2_3, v168, v164);
    const __m256 v171 = _mm256_fmadd_ps(W2_3, v168, v164);
    const __m256 v172 = _mm256_fmadd_ps(W2_4, v169, v163);
    const __m256 v173 = _mm256_fnmadd_ps(W2_4, v169, v163);
    _mm256_storeu_ps((float *)(y + 64), v171);
    _mm256_storeu_ps((float *)(y + 176), v172);
    _mm256_storeu_ps((float *)(y + 288), v170);
    _mm256_storeu_ps((float *)(y + 400), v173);
    return 0;
}
