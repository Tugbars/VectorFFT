/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* fcp_whole_84_bwd_avx512_f32 - the transform of 84 points, whole.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   One backward complex DFT of 84 points, not normalized, from in to out, which may be one
 *   array. The values are interleaved, and the buffers need no alignment beyond that of a number.
 *   The transform is one of 21 x 4 points: transforms of 21 points over the 4 columns, then
 *   butterflies of radix 4 under the twiddles of 4 rows, or of the rows that are left. The
 *   columns are taken in signed digits, so the legs j and -j of these butterflies have conjugate
 *   twiddles, and the constants hold the products of the twiddles and the butterfly.
 *   The kernel has the parameters of a plan's executor, so that a plan calls it without anything
 *   in between. It does not read the first two.
 *
 * Figures, the whole transform
 *   register width         256 bits (ymm): 8 floats in a register, 32 registers
 *   arithmetic             198: 60 add/sub, 0 mul, 138 fused multiply-add, 0 sign flips
 *   shuffles               71
 *   loads / stores         21 / 24
 *   values alive at once   27 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_fcp.exe --isa avx512_f32 --kernel fcp_whole_84_bwd_avx512_f32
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
static const __m256 K_half = { 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f };
static const __m256 K_ratio_7_1_2 = { 1.2469796f, 1.2469796f, 1.2469796f, 1.2469796f, 1.2469796f, 1.2469796f, 1.2469796f, 1.2469796f };
static const __m256 K_ratio_7_1_3 = { 0.5549581f, 0.5549581f, 0.5549581f, 0.5549581f, 0.5549581f, 0.5549581f, 0.5549581f, 0.5549581f };
static const __m256 K_ratio_7_2_2 = { -0.44504187f, -0.44504187f, -0.44504187f, -0.44504187f, -0.44504187f, -0.44504187f, -0.44504187f, -0.44504187f };
static const __m256 K_ratio_7_2_3 = { -0.80193774f, -0.80193774f, -0.80193774f, -0.80193774f, -0.80193774f, -0.80193774f, -0.80193774f, -0.80193774f };
static const __m256 K_ratio_7_3_2 = { -1.8019377f, -1.8019377f, -1.8019377f, -1.8019377f, -1.8019377f, -1.8019377f, -1.8019377f, -1.8019377f };
static const __m256 K_ratio_7_3_3 = { 2.2469796f, 2.2469796f, 2.2469796f, 2.2469796f, 2.2469796f, 2.2469796f, 2.2469796f, 2.2469796f };
static const __m256 K_sin_3 = { -0.8660254f, 0.8660254f, -0.8660254f, 0.8660254f, -0.8660254f, 0.8660254f, -0.8660254f, 0.8660254f };
static const __m256 K_sin_7_1 = { -0.7818315f, 0.7818315f, -0.7818315f, 0.7818315f, -0.7818315f, 0.7818315f, -0.7818315f, 0.7818315f };
static const __m256 K_sin_7_2 = { -0.9749279f, 0.9749279f, -0.9749279f, 0.9749279f, -0.9749279f, 0.9749279f, -0.9749279f, 0.9749279f };
static const __m256 K_sin_7_3 = { -0.43388374f, 0.43388374f, -0.43388374f, 0.43388374f, -0.43388374f, 0.43388374f, -0.43388374f, 0.43388374f };
static const __m256 W0_0 = { 0.0f, 0.0f, -0.15072575f, 0.15072575f, -0.30845915f, 0.30845915f, -0.48157462f, 0.48157462f };
static const __m256 W0_1 = { 1.0f, 1.0f, 0.9888308f, 0.9888308f, 0.9555728f, 0.9555728f, 0.90096887f, 0.90096887f };
static const __m256 W0_2 = { 0.0f, 0.0f, 0.07493964f, -0.07493964f, 0.15072575f, -0.15072575f, 0.22824347f, -0.22824347f };
static const __m256 W0_3 = { 1.0f, 1.0f, 0.9972038f, 0.9972038f, 0.9888308f, 0.9888308f, 0.9749279f, 0.9749279f };
static const __m256 W0_4 = { -1.0f, 1.0f, -0.9972038f, 0.9972038f, -0.9888308f, 0.9888308f, -0.9749279f, 0.9749279f };
static const __m256 W1_0 = { -0.68178846f, 0.68178846f, -0.927864403f, 0.927864403f, -1.25396034f, 1.25396034f, -1.7320508f, 1.7320508f };
static const __m256 W1_1 = { 0.82623877f, 0.82623877f, 0.7330519f, 0.7330519f, 0.6234898f, 0.6234898f, 0.5f, 0.5f };
static const __m256 W1_2 = { 0.30845915f, -0.30845915f, 0.39247108f, -0.39247108f, 0.48157462f, -0.48157462f, 0.57735027f, -0.57735027f };
static const __m256 W1_3 = { 0.9555728f, 0.9555728f, 0.93087375f, 0.93087375f, 0.90096887f, 0.90096887f, 0.8660254f, 0.8660254f };
static const __m256 W1_4 = { -0.9555728f, 0.9555728f, -0.93087375f, 0.93087375f, -0.90096887f, 0.90096887f, -0.8660254f, 0.8660254f };
static const __m256 W2_0 = { -2.5479584f, 2.5479584f, -4.381286f, 4.381286f, -13.3440726f, 13.3440726f, 13.3440726f, -13.3440726f };
static const __m256 W2_1 = { 0.365341024f, 0.365341024f, 0.22252093f, 0.22252093f, 0.07473009f, 0.07473009f, -0.07473009f, -0.07473009f };
static const __m256 W2_2 = { 0.68178846f, -0.68178846f, 0.7974734f, -0.7974734f, 0.927864403f, -0.927864403f, 1.0777437f, -1.0777437f };
static const __m256 W2_3 = { 0.82623877f, 0.82623877f, 0.7818315f, 0.7818315f, 0.7330519f, 0.7330519f, 0.68017274f, 0.68017274f };
static const __m256 W2_4 = { -0.82623877f, 0.82623877f, -0.7818315f, 0.7818315f, -0.7330519f, 0.7330519f, -0.68017274f, 0.68017274f };
static const __m256 W3_0 = { 4.381286f, -4.381286f, 2.5479584f, -2.5479584f, 1.7320508f, -1.7320508f, 1.25396034f, -1.25396034f };
static const __m256 W3_1 = { -0.22252093f, -0.22252093f, -0.365341024f, -0.365341024f, -0.5f, -0.5f, -0.6234898f, -0.6234898f };
static const __m256 W3_2 = { 1.25396034f, -1.25396034f, 1.4667306f, -1.4667306f, 1.7320508f, -1.7320508f, 2.0765214f, -2.0765214f };
static const __m256 W3_3 = { 0.6234898f, 0.6234898f, 0.56332006f, 0.56332006f, 0.5f, 0.5f, 0.43388374f, 0.43388374f };
static const __m256 W3_4 = { -0.6234898f, 0.6234898f, -0.56332006f, 0.56332006f, -0.5f, 0.5f, -0.43388374f, 0.43388374f };
static const __m256 W4_0 = { 0.927864403f, -0.927864403f, 0.68178846f, -0.68178846f, 0.48157462f, -0.48157462f, 0.30845915f, -0.30845915f };
static const __m256 W4_1 = { -0.7330519f, -0.7330519f, -0.82623877f, -0.82623877f, -0.90096887f, -0.90096887f, -0.9555728f, -0.9555728f };
static const __m256 W4_2 = { 2.5479584f, -2.5479584f, 3.2419204f, -3.2419204f, 4.381286f, -4.381286f, 6.6345665f, -6.6345665f };
static const __m256 W4_3 = { 0.365341024f, 0.365341024f, 0.29475517f, 0.29475517f, 0.22252093f, 0.22252093f, 0.14904227f, 0.14904227f };
static const __m256 W4_4 = { -0.365341024f, 0.365341024f, -0.29475517f, 0.29475517f, -0.22252093f, 0.22252093f, -0.14904227f, 0.14904227f };
static const __m256 W5_0 = { 0.15072575f, -0.15072575f, 0.15072575f, -0.15072575f, 0.15072575f, -0.15072575f, 0.15072575f, -0.15072575f };
static const __m256 W5_1 = { -0.9888308f, -0.9888308f, -0.9888308f, -0.9888308f, -0.9888308f, -0.9888308f, -0.9888308f, -0.9888308f };
static const __m256 W5_2 = { 13.3440726f, -13.3440726f, 13.3440726f, -13.3440726f, 13.3440726f, -13.3440726f, 13.3440726f, -13.3440726f };
static const __m256 W5_3 = { 0.07473009f, 0.07473009f, 0.07473009f, 0.07473009f, 0.07473009f, 0.07473009f, 0.07473009f, 0.07473009f };
static const __m256 W5_4 = { -0.07473009f, 0.07473009f, -0.07473009f, 0.07473009f, -0.07473009f, 0.07473009f, -0.07473009f, 0.07473009f };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
int fcp_whole_84_bwd_avx512_f32(const void *plan, int dir, const float *in, float *out)
{
    const char *const x = (const char *)in;
    char *const y = (char *)out;
    (void)plan;
    (void)dir;
    const __m256 v1 = _mm256_loadu_ps((const float *)(x + 208));
    const __m256 v2 = _mm256_loadu_ps((const float *)(x + 432));
    const __m256 v3 = _mm256_add_ps(v1, v2);
    const __m256 v4 = _mm256_sub_ps(v1, v2);
    const __m256 v5 = SWAP(v4);
    const __m256 v0 = wrapped_2(x + 656, x);
    const __m256 v6 = _mm256_add_ps(v0, v3);
    const __m256 v7 = _mm256_fnmadd_ps(K_half, v3, v0);
    const __m256 v8 = _mm256_fmadd_ps(K_sin_3, v5, v7);
    const __m256 v9 = _mm256_fnmadd_ps(K_sin_3, v5, v7);
    const __m256 v11 = _mm256_loadu_ps((const float *)(x + 304));
    const __m256 v12 = _mm256_loadu_ps((const float *)(x + 528));
    const __m256 v13 = _mm256_add_ps(v11, v12);
    const __m256 v14 = _mm256_sub_ps(v11, v12);
    const __m256 v15 = SWAP(v14);
    const __m256 v10 = _mm256_loadu_ps((const float *)(x + 80));
    const __m256 v16 = _mm256_add_ps(v10, v13);
    const __m256 v17 = _mm256_fnmadd_ps(K_half, v13, v10);
    const __m256 v18 = _mm256_fmadd_ps(K_sin_3, v15, v17);
    const __m256 v19 = _mm256_fnmadd_ps(K_sin_3, v15, v17);
    const __m256 v21 = _mm256_loadu_ps((const float *)(x + 400));
    const __m256 v22 = _mm256_loadu_ps((const float *)(x + 624));
    const __m256 v23 = _mm256_add_ps(v21, v22);
    const __m256 v24 = _mm256_sub_ps(v21, v22);
    const __m256 v25 = SWAP(v24);
    const __m256 v20 = _mm256_loadu_ps((const float *)(x + 176));
    const __m256 v26 = _mm256_add_ps(v20, v23);
    const __m256 v27 = _mm256_fnmadd_ps(K_half, v23, v20);
    const __m256 v28 = _mm256_fmadd_ps(K_sin_3, v25, v27);
    const __m256 v29 = _mm256_fnmadd_ps(K_sin_3, v25, v27);
    const __m256 v31 = _mm256_loadu_ps((const float *)(x + 496));
    const __m256 v32 = _mm256_loadu_ps((const float *)(x + 48));
    const __m256 v33 = _mm256_add_ps(v31, v32);
    const __m256 v34 = _mm256_sub_ps(v31, v32);
    const __m256 v35 = SWAP(v34);
    const __m256 v30 = _mm256_loadu_ps((const float *)(x + 272));
    const __m256 v36 = _mm256_add_ps(v30, v33);
    const __m256 v37 = _mm256_fnmadd_ps(K_half, v33, v30);
    const __m256 v38 = _mm256_fmadd_ps(K_sin_3, v35, v37);
    const __m256 v39 = _mm256_fnmadd_ps(K_sin_3, v35, v37);
    const __m256 v41 = _mm256_loadu_ps((const float *)(x + 592));
    const __m256 v42 = _mm256_loadu_ps((const float *)(x + 144));
    const __m256 v43 = _mm256_add_ps(v41, v42);
    const __m256 v44 = _mm256_sub_ps(v41, v42);
    const __m256 v45 = SWAP(v44);
    const __m256 v40 = _mm256_loadu_ps((const float *)(x + 368));
    const __m256 v46 = _mm256_add_ps(v40, v43);
    const __m256 v47 = _mm256_fnmadd_ps(K_half, v43, v40);
    const __m256 v48 = _mm256_fmadd_ps(K_sin_3, v45, v47);
    const __m256 v49 = _mm256_fnmadd_ps(K_sin_3, v45, v47);
    const __m256 v51 = _mm256_loadu_ps((const float *)(x + 16));
    const __m256 v52 = _mm256_loadu_ps((const float *)(x + 240));
    const __m256 v53 = _mm256_add_ps(v51, v52);
    const __m256 v54 = _mm256_sub_ps(v51, v52);
    const __m256 v55 = SWAP(v54);
    const __m256 v50 = _mm256_loadu_ps((const float *)(x + 464));
    const __m256 v56 = _mm256_add_ps(v50, v53);
    const __m256 v57 = _mm256_fnmadd_ps(K_half, v53, v50);
    const __m256 v58 = _mm256_fmadd_ps(K_sin_3, v55, v57);
    const __m256 v59 = _mm256_fnmadd_ps(K_sin_3, v55, v57);
    const __m256 v61 = _mm256_loadu_ps((const float *)(x + 112));
    const __m256 v62 = _mm256_loadu_ps((const float *)(x + 336));
    const __m256 v63 = _mm256_add_ps(v61, v62);
    const __m256 v64 = _mm256_sub_ps(v61, v62);
    const __m256 v65 = SWAP(v64);
    const __m256 v60 = _mm256_loadu_ps((const float *)(x + 560));
    const __m256 v66 = _mm256_add_ps(v60, v63);
    const __m256 v67 = _mm256_fnmadd_ps(K_half, v63, v60);
    const __m256 v68 = _mm256_fmadd_ps(K_sin_3, v65, v67);
    const __m256 v69 = _mm256_fnmadd_ps(K_sin_3, v65, v67);
    const __m256 v70 = _mm256_add_ps(v16, v66);
    const __m256 v71 = _mm256_sub_ps(v16, v66);
    const __m256 v72 = SWAP(v71);
    const __m256 v73 = _mm256_add_ps(v26, v56);
    const __m256 v74 = _mm256_sub_ps(v26, v56);
    const __m256 v75 = SWAP(v74);
    const __m256 v76 = _mm256_add_ps(v36, v46);
    const __m256 v77 = _mm256_sub_ps(v36, v46);
    const __m256 v78 = SWAP(v77);
    const __m256 v79 = _mm256_add_ps(v73, v76);
    const __m256 v80 = _mm256_add_ps(v70, v79);
    const __m256 v81 = _mm256_add_ps(v6, v80);
    const __m256 v82 = _mm256_fmadd_ps(K_cos_7_1, v70, v6);
    const __m256 v83 = _mm256_fmadd_ps(K_cos_7_2, v73, v82);
    const __m256 v84 = _mm256_fmadd_ps(K_cos_7_3, v76, v83);
    const __m256 v85 = _mm256_fmadd_ps(K_ratio_7_1_2, v75, v72);
    const __m256 v86 = _mm256_fmadd_ps(K_ratio_7_1_3, v78, v85);
    const __m256 v87 = _mm256_fmadd_ps(K_sin_7_1, v86, v84);
    const __m256 v88 = _mm256_fnmadd_ps(K_sin_7_1, v86, v84);
    const __m256 v89 = _mm256_fmadd_ps(K_cos_7_2, v70, v6);
    const __m256 v90 = _mm256_fmadd_ps(K_cos_7_3, v73, v89);
    const __m256 v91 = _mm256_fmadd_ps(K_cos_7_1, v76, v90);
    const __m256 v92 = _mm256_fmadd_ps(K_ratio_7_2_2, v75, v72);
    const __m256 v93 = _mm256_fmadd_ps(K_ratio_7_2_3, v78, v92);
    const __m256 v94 = _mm256_fmadd_ps(K_sin_7_2, v93, v91);
    const __m256 v95 = _mm256_fnmadd_ps(K_sin_7_2, v93, v91);
    const __m256 v96 = _mm256_fmadd_ps(K_cos_7_3, v70, v6);
    const __m256 v97 = _mm256_fmadd_ps(K_cos_7_1, v73, v96);
    const __m256 v98 = _mm256_fmadd_ps(K_cos_7_2, v76, v97);
    const __m256 v99 = _mm256_fmadd_ps(K_ratio_7_3_2, v75, v72);
    const __m256 v100 = _mm256_fmadd_ps(K_ratio_7_3_3, v78, v99);
    const __m256 v101 = _mm256_fmadd_ps(K_sin_7_3, v100, v98);
    const __m256 v102 = _mm256_fnmadd_ps(K_sin_7_3, v100, v98);
    const __m256 v103 = _mm256_add_ps(v18, v68);
    const __m256 v104 = _mm256_sub_ps(v18, v68);
    const __m256 v105 = SWAP(v104);
    const __m256 v106 = _mm256_add_ps(v28, v58);
    const __m256 v107 = _mm256_sub_ps(v28, v58);
    const __m256 v108 = SWAP(v107);
    const __m256 v109 = _mm256_add_ps(v38, v48);
    const __m256 v110 = _mm256_sub_ps(v38, v48);
    const __m256 v111 = SWAP(v110);
    const __m256 v112 = _mm256_add_ps(v106, v109);
    const __m256 v113 = _mm256_add_ps(v103, v112);
    const __m256 v114 = _mm256_add_ps(v8, v113);
    const __m256 v115 = _mm256_fmadd_ps(K_cos_7_1, v103, v8);
    const __m256 v116 = _mm256_fmadd_ps(K_cos_7_2, v106, v115);
    const __m256 v117 = _mm256_fmadd_ps(K_cos_7_3, v109, v116);
    const __m256 v118 = _mm256_fmadd_ps(K_ratio_7_1_2, v108, v105);
    const __m256 v119 = _mm256_fmadd_ps(K_ratio_7_1_3, v111, v118);
    const __m256 v120 = _mm256_fmadd_ps(K_sin_7_1, v119, v117);
    const __m256 v121 = _mm256_fnmadd_ps(K_sin_7_1, v119, v117);
    const __m256 v122 = _mm256_fmadd_ps(K_cos_7_2, v103, v8);
    const __m256 v123 = _mm256_fmadd_ps(K_cos_7_3, v106, v122);
    const __m256 v124 = _mm256_fmadd_ps(K_cos_7_1, v109, v123);
    const __m256 v125 = _mm256_fmadd_ps(K_ratio_7_2_2, v108, v105);
    const __m256 v126 = _mm256_fmadd_ps(K_ratio_7_2_3, v111, v125);
    const __m256 v127 = _mm256_fmadd_ps(K_sin_7_2, v126, v124);
    const __m256 v128 = _mm256_fnmadd_ps(K_sin_7_2, v126, v124);
    const __m256 v129 = _mm256_fmadd_ps(K_cos_7_3, v103, v8);
    const __m256 v130 = _mm256_fmadd_ps(K_cos_7_1, v106, v129);
    const __m256 v131 = _mm256_fmadd_ps(K_cos_7_2, v109, v130);
    const __m256 v132 = _mm256_fmadd_ps(K_ratio_7_3_2, v108, v105);
    const __m256 v133 = _mm256_fmadd_ps(K_ratio_7_3_3, v111, v132);
    const __m256 v134 = _mm256_fmadd_ps(K_sin_7_3, v133, v131);
    const __m256 v135 = _mm256_fnmadd_ps(K_sin_7_3, v133, v131);
    const __m256 v136 = _mm256_add_ps(v19, v69);
    const __m256 v137 = _mm256_sub_ps(v19, v69);
    const __m256 v138 = SWAP(v137);
    const __m256 v139 = _mm256_add_ps(v29, v59);
    const __m256 v140 = _mm256_sub_ps(v29, v59);
    const __m256 v141 = SWAP(v140);
    const __m256 v142 = _mm256_add_ps(v39, v49);
    const __m256 v143 = _mm256_sub_ps(v39, v49);
    const __m256 v144 = SWAP(v143);
    const __m256 v145 = _mm256_add_ps(v139, v142);
    const __m256 v146 = _mm256_add_ps(v136, v145);
    const __m256 v147 = _mm256_add_ps(v9, v146);
    const __m256 v148 = _mm256_fmadd_ps(K_cos_7_1, v136, v9);
    const __m256 v149 = _mm256_fmadd_ps(K_cos_7_2, v139, v148);
    const __m256 v150 = _mm256_fmadd_ps(K_cos_7_3, v142, v149);
    const __m256 v151 = _mm256_fmadd_ps(K_ratio_7_1_2, v141, v138);
    const __m256 v152 = _mm256_fmadd_ps(K_ratio_7_1_3, v144, v151);
    const __m256 v153 = _mm256_fmadd_ps(K_sin_7_1, v152, v150);
    const __m256 v154 = _mm256_fnmadd_ps(K_sin_7_1, v152, v150);
    const __m256 v155 = _mm256_fmadd_ps(K_cos_7_2, v136, v9);
    const __m256 v156 = _mm256_fmadd_ps(K_cos_7_3, v139, v155);
    const __m256 v157 = _mm256_fmadd_ps(K_cos_7_1, v142, v156);
    const __m256 v158 = _mm256_fmadd_ps(K_ratio_7_2_2, v141, v138);
    const __m256 v159 = _mm256_fmadd_ps(K_ratio_7_2_3, v144, v158);
    const __m256 v160 = _mm256_fmadd_ps(K_sin_7_2, v159, v157);
    const __m256 v161 = _mm256_fnmadd_ps(K_sin_7_2, v159, v157);
    const __m256 v162 = _mm256_fmadd_ps(K_cos_7_3, v136, v9);
    const __m256 v163 = _mm256_fmadd_ps(K_cos_7_1, v139, v162);
    const __m256 v164 = _mm256_fmadd_ps(K_cos_7_2, v142, v163);
    const __m256 v165 = _mm256_fmadd_ps(K_ratio_7_3_2, v141, v138);
    const __m256 v166 = _mm256_fmadd_ps(K_ratio_7_3_3, v144, v165);
    const __m256 v167 = _mm256_fmadd_ps(K_sin_7_3, v166, v164);
    const __m256 v168 = _mm256_fnmadd_ps(K_sin_7_3, v166, v164);
    const __m256 v169 = PAIRLO(v81, v120);
    const __m256 v170 = PAIRHI(v81, v120);
    const __m256 v171 = PAIRLO(v160, v101);
    const __m256 v172 = PAIRHI(v160, v101);
    const __m256 v173 = LANES_LOW(v169, v171);
    const __m256 v174 = LANES_LOW(v170, v172);
    const __m256 v175 = LANES_HIGH(v169, v171);
    const __m256 v176 = LANES_HIGH(v170, v172);
    const __m256 v177 = PAIRLO(v135, v161);
    const __m256 v178 = PAIRHI(v135, v161);
    const __m256 v179 = PAIRLO(v88, v114);
    const __m256 v180 = PAIRHI(v88, v114);
    const __m256 v181 = LANES_LOW(v177, v179);
    const __m256 v182 = LANES_LOW(v178, v180);
    const __m256 v183 = LANES_HIGH(v177, v179);
    const __m256 v184 = LANES_HIGH(v178, v180);
    const __m256 v185 = PAIRLO(v153, v94);
    const __m256 v186 = PAIRHI(v153, v94);
    const __m256 v187 = PAIRLO(v134, v168);
    const __m256 v188 = PAIRHI(v134, v168);
    const __m256 v189 = LANES_LOW(v185, v187);
    const __m256 v190 = LANES_LOW(v186, v188);
    const __m256 v191 = LANES_HIGH(v185, v187);
    const __m256 v192 = LANES_HIGH(v186, v188);
    const __m256 v193 = PAIRLO(v95, v121);
    const __m256 v194 = PAIRHI(v95, v121);
    const __m256 v195 = PAIRLO(v147, v87);
    const __m256 v196 = PAIRHI(v147, v87);
    const __m256 v197 = LANES_LOW(v193, v195);
    const __m256 v198 = LANES_LOW(v194, v196);
    const __m256 v199 = LANES_HIGH(v193, v195);
    const __m256 v200 = LANES_HIGH(v194, v196);
    const __m256 v201 = PAIRLO(v127, v167);
    const __m256 v202 = PAIRHI(v127, v167);
    const __m256 v203 = PAIRLO(v102, v128);
    const __m256 v204 = PAIRHI(v102, v128);
    const __m256 v205 = LANES_LOW(v201, v203);
    const __m256 v206 = LANES_LOW(v202, v204);
    const __m256 v207 = LANES_HIGH(v201, v203);
    const __m256 v208 = LANES_HIGH(v202, v204);
    const __m256 v209 = PAIRHI(v154, v154);
    const __m256 v210 = LANES_SWAP(v154);
    const __m256 v211 = LANES_SWAP(v209);
    const __m256 v212 = SWAP(v154);
    const __m256 v213 = _mm256_fnmadd_ps(W5_0, v212, v154);
    const __m256 v214 = _mm256_fnmadd_ps(W5_1, v213, v210);
    const __m256 v215 = _mm256_fmadd_ps(W5_1, v213, v210);
    const __m256 v216 = _mm256_add_ps(v211, v209);
    const __m256 v217 = _mm256_sub_ps(v211, v209);
    const __m256 v218 = SWAP(v217);
    const __m256 v219 = _mm256_fnmadd_ps(W5_2, v218, v216);
    const __m256 v220 = _mm256_fmadd_ps(W5_2, v216, v218);
    const __m256 v221 = _mm256_fnmadd_ps(W5_3, v219, v215);
    const __m256 v222 = _mm256_fmadd_ps(W5_3, v219, v215);
    const __m256 v223 = _mm256_fmadd_ps(W5_4, v220, v214);
    const __m256 v224 = _mm256_fnmadd_ps(W5_4, v220, v214);
    store_first((float *)(y + 160), v222, 1);
    store_first((float *)(y + 328), v223, 1);
    store_first((float *)(y + 496), v221, 1);
    store_first((float *)(y + 664), v224, 1);
    const __m256 v225 = SWAP(v173);
    const __m256 v226 = _mm256_fnmadd_ps(W0_0, v225, v173);
    const __m256 v227 = _mm256_fnmadd_ps(W0_1, v226, v175);
    const __m256 v228 = _mm256_fmadd_ps(W0_1, v226, v175);
    const __m256 v229 = _mm256_add_ps(v176, v174);
    const __m256 v230 = _mm256_sub_ps(v176, v174);
    const __m256 v231 = SWAP(v230);
    const __m256 v232 = _mm256_fnmadd_ps(W0_2, v231, v229);
    const __m256 v233 = _mm256_fmadd_ps(W0_2, v229, v231);
    const __m256 v234 = _mm256_fnmadd_ps(W0_3, v232, v228);
    const __m256 v235 = _mm256_fmadd_ps(W0_3, v232, v228);
    const __m256 v236 = _mm256_fmadd_ps(W0_4, v233, v227);
    const __m256 v237 = _mm256_fnmadd_ps(W0_4, v233, v227);
    _mm256_storeu_ps((float *)y, v235);
    _mm256_storeu_ps((float *)(y + 168), v236);
    _mm256_storeu_ps((float *)(y + 336), v234);
    _mm256_storeu_ps((float *)(y + 504), v237);
    const __m256 v238 = SWAP(v181);
    const __m256 v239 = _mm256_fnmadd_ps(W1_0, v238, v181);
    const __m256 v240 = _mm256_fnmadd_ps(W1_1, v239, v183);
    const __m256 v241 = _mm256_fmadd_ps(W1_1, v239, v183);
    const __m256 v242 = _mm256_add_ps(v184, v182);
    const __m256 v243 = _mm256_sub_ps(v184, v182);
    const __m256 v244 = SWAP(v243);
    const __m256 v245 = _mm256_fnmadd_ps(W1_2, v244, v242);
    const __m256 v246 = _mm256_fmadd_ps(W1_2, v242, v244);
    const __m256 v247 = _mm256_fnmadd_ps(W1_3, v245, v241);
    const __m256 v248 = _mm256_fmadd_ps(W1_3, v245, v241);
    const __m256 v249 = _mm256_fmadd_ps(W1_4, v246, v240);
    const __m256 v250 = _mm256_fnmadd_ps(W1_4, v246, v240);
    _mm256_storeu_ps((float *)(y + 32), v248);
    _mm256_storeu_ps((float *)(y + 200), v249);
    _mm256_storeu_ps((float *)(y + 368), v247);
    _mm256_storeu_ps((float *)(y + 536), v250);
    const __m256 v251 = SWAP(v189);
    const __m256 v252 = _mm256_fnmadd_ps(W2_0, v251, v189);
    const __m256 v253 = _mm256_fnmadd_ps(W2_1, v252, v191);
    const __m256 v254 = _mm256_fmadd_ps(W2_1, v252, v191);
    const __m256 v255 = _mm256_add_ps(v192, v190);
    const __m256 v256 = _mm256_sub_ps(v192, v190);
    const __m256 v257 = SWAP(v256);
    const __m256 v258 = _mm256_fnmadd_ps(W2_2, v257, v255);
    const __m256 v259 = _mm256_fmadd_ps(W2_2, v255, v257);
    const __m256 v260 = _mm256_fnmadd_ps(W2_3, v258, v254);
    const __m256 v261 = _mm256_fmadd_ps(W2_3, v258, v254);
    const __m256 v262 = _mm256_fmadd_ps(W2_4, v259, v253);
    const __m256 v263 = _mm256_fnmadd_ps(W2_4, v259, v253);
    _mm256_storeu_ps((float *)(y + 64), v261);
    _mm256_storeu_ps((float *)(y + 232), v262);
    _mm256_storeu_ps((float *)(y + 400), v260);
    _mm256_storeu_ps((float *)(y + 568), v263);
    const __m256 v264 = SWAP(v197);
    const __m256 v265 = _mm256_fnmadd_ps(W3_0, v264, v197);
    const __m256 v266 = _mm256_fnmadd_ps(W3_1, v265, v199);
    const __m256 v267 = _mm256_fmadd_ps(W3_1, v265, v199);
    const __m256 v268 = _mm256_add_ps(v200, v198);
    const __m256 v269 = _mm256_sub_ps(v200, v198);
    const __m256 v270 = SWAP(v269);
    const __m256 v271 = _mm256_fnmadd_ps(W3_2, v270, v268);
    const __m256 v272 = _mm256_fmadd_ps(W3_2, v268, v270);
    const __m256 v273 = _mm256_fnmadd_ps(W3_3, v271, v267);
    const __m256 v274 = _mm256_fmadd_ps(W3_3, v271, v267);
    const __m256 v275 = _mm256_fmadd_ps(W3_4, v272, v266);
    const __m256 v276 = _mm256_fnmadd_ps(W3_4, v272, v266);
    _mm256_storeu_ps((float *)(y + 96), v274);
    _mm256_storeu_ps((float *)(y + 264), v275);
    _mm256_storeu_ps((float *)(y + 432), v273);
    _mm256_storeu_ps((float *)(y + 600), v276);
    const __m256 v277 = SWAP(v205);
    const __m256 v278 = _mm256_fnmadd_ps(W4_0, v277, v205);
    const __m256 v279 = _mm256_fnmadd_ps(W4_1, v278, v207);
    const __m256 v280 = _mm256_fmadd_ps(W4_1, v278, v207);
    const __m256 v281 = _mm256_add_ps(v208, v206);
    const __m256 v282 = _mm256_sub_ps(v208, v206);
    const __m256 v283 = SWAP(v282);
    const __m256 v284 = _mm256_fnmadd_ps(W4_2, v283, v281);
    const __m256 v285 = _mm256_fmadd_ps(W4_2, v281, v283);
    const __m256 v286 = _mm256_fnmadd_ps(W4_3, v284, v280);
    const __m256 v287 = _mm256_fmadd_ps(W4_3, v284, v280);
    const __m256 v288 = _mm256_fmadd_ps(W4_4, v285, v279);
    const __m256 v289 = _mm256_fnmadd_ps(W4_4, v285, v279);
    _mm256_storeu_ps((float *)(y + 128), v287);
    _mm256_storeu_ps((float *)(y + 296), v288);
    _mm256_storeu_ps((float *)(y + 464), v286);
    _mm256_storeu_ps((float *)(y + 632), v289);
    return 0;
}
