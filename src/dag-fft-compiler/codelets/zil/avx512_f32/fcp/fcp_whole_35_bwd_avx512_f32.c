/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* fcp_whole_35_bwd_avx512_f32 - the transform of 35 points, whole.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   One backward complex DFT of 35 points, not normalized, from in to out, which may be one
 *   array. The values are interleaved, and the buffers need no alignment beyond that of a number.
 *   The transform is one of 7 x 5 points: transforms of 7 points over the 5 columns, then
 *   butterflies of radix 5 under the twiddles of 4 rows, or of the rows that are left. The
 *   columns are taken in signed digits, so the legs j and -j of these butterflies have conjugate
 *   twiddles, and the constants hold the products of the twiddles and the butterfly.
 *   The kernel has the parameters of a plan's executor, so that a plan calls it without anything
 *   in between. It does not read the first two.
 *
 * Figures, the whole transform
 *   register width         256 bits (ymm): 8 floats in a register, 32 registers
 *   arithmetic             100: 26 add/sub, 0 mul, 74 fused multiply-add, 0 sign flips
 *   shuffles               30
 *   loads / stores         14 / 10
 *   values alive at once   21 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_fcp.exe --isa avx512_f32 --kernel fcp_whole_35_bwd_avx512_f32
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
static const __m256 W0_0 = { 0.0f, 0.0f, 0.18147324f, -0.18147324f, 0.37530628f, -0.37530628f, 0.5974722f, -0.5974722f };
static const __m256 W0_1 = { 0.0f, 0.0f, 0.37530628f, -0.37530628f, 0.8736737f, -0.8736737f, 1.8583114f, -1.8583114f };
static const __m256 W0_2 = { 1.0f, 1.0f, 0.9515263f, 0.9515263f, 0.8043617f, 0.8043617f, 0.55200574f, 0.55200574f };
static const __m256 W0_3 = { 1.0f, 1.0f, 0.9839296f, 0.9839296f, 0.9362349f, 0.9362349f, 0.8584488f, 0.8584488f };
static const __m256 W0_4 = { 0.25f, 0.25f, 0.2459824f, 0.2459824f, 0.23405872f, 0.23405872f, 0.2146122f, 0.2146122f };
static const __m256 W0_5 = { 0.559017f, 0.559017f, 0.5500334f, 0.5500334f, 0.5233712f, 0.5233712f, 0.47988746f, 0.47988746f };
static const __m256 W0_6 = { 0.618034f, 0.618034f, 0.5880756f, 0.5880756f, 0.497122866f, 0.497122866f, 0.3411583f, 0.3411583f };
static const __m256 W0_7 = { -0.95105652f, 0.95105652f, -0.93577265f, 0.93577265f, -0.8904123f, 0.8904123f, -0.8164333f, 0.8164333f };
static const __m256 W0_8 = { 1.618034f, 1.618034f, 1.5396019f, 1.5396019f, 1.3014846f, 1.3014846f, 0.89316405f, 0.89316405f };
static const __m256 W0_9 = { -0.58778525f, 0.58778525f, -0.5783393f, 0.5783393f, -0.55030505f, 0.55030505f, -0.50458354f, 0.50458354f };
static const __m256 W1_0 = { 0.8736737f, -0.8736737f, 1.25396034f, -1.25396034f, 1.8583114f, -1.8583114f, 0.8736737f, -0.8736737f };
static const __m256 W1_1 = { 7.3822965f, -7.3822965f, -4.381286f, 4.381286f, -1.5149352f, 1.5149352f, 7.3822965f, -7.3822965f };
static const __m256 W1_2 = { 0.1782477f, 0.1782477f, -0.35689587f, -0.35689587f, -1.162552f, -1.162552f, 0.1782477f, 0.1782477f };
static const __m256 W1_3 = { 0.7530715f, 0.7530715f, 0.6234898f, 0.6234898f, 0.47386866f, 0.47386866f, 0.7530715f, 0.7530715f };
static const __m256 W1_4 = { 0.18826787f, 0.18826787f, 0.15587245f, 0.15587245f, 0.11846717f, 0.11846717f, 0.18826787f, 0.18826787f };
static const __m256 W1_5 = { 0.42097975f, 0.42097975f, 0.3485414f, 0.3485414f, 0.264900635f, 0.264900635f, 0.42097975f, 0.42097975f };
static const __m256 W1_6 = { 0.110163144f, 0.110163144f, -0.22057378f, -0.22057378f, -0.7184967f, -0.7184967f, 0.110163144f, 0.110163144f };
static const __m256 W1_7 = { -0.7162135f, 0.7162135f, -0.59297404f, 0.59297404f, -0.45067588f, 0.45067588f, -0.7162135f, 0.7162135f };
static const __m256 W1_8 = { 0.288410856f, 0.288410856f, -0.57746964f, -0.57746964f, -1.8810487f, -1.8810487f, 0.288410856f, 0.288410856f };
static const __m256 W1_9 = { -0.4426443f, 0.4426443f, -0.36647811f, 0.36647811f, -0.278533f, 0.278533f, -0.4426443f, 0.4426443f };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
int fcp_whole_35_bwd_avx512_f32(const void *plan, int dir, const float *in, float *out)
{
    const char *const x = (const char *)in;
    char *const y = (char *)out;
    (void)plan;
    (void)dir;
    const __m256 v1 = _mm256_loadu_ps((const float *)(x + 24));
    const __m256 v2 = _mm256_loadu_ps((const float *)(x + 224));
    const __m256 v3 = _mm256_add_ps(v1, v2);
    const __m256 v4 = _mm256_sub_ps(v1, v2);
    const __m256 v5 = SWAP(v4);
    const __m256 v6 = _mm256_loadu_ps((const float *)(x + 64));
    const __m256 v7 = _mm256_loadu_ps((const float *)(x + 184));
    const __m256 v8 = _mm256_add_ps(v6, v7);
    const __m256 v9 = _mm256_sub_ps(v6, v7);
    const __m256 v10 = SWAP(v9);
    const __m256 v11 = _mm256_loadu_ps((const float *)(x + 104));
    const __m256 v12 = _mm256_loadu_ps((const float *)(x + 144));
    const __m256 v13 = _mm256_add_ps(v11, v12);
    const __m256 v14 = _mm256_sub_ps(v11, v12);
    const __m256 v15 = SWAP(v14);
    const __m256 v16 = _mm256_add_ps(v8, v13);
    const __m256 v17 = _mm256_add_ps(v3, v16);
    const __m256 v0 = wrapped_2(x + 264, x);
    const __m256 v18 = _mm256_add_ps(v0, v17);
    const __m256 v19 = _mm256_fmadd_ps(K_cos_7_1, v3, v0);
    const __m256 v20 = _mm256_fmadd_ps(K_cos_7_2, v8, v19);
    const __m256 v21 = _mm256_fmadd_ps(K_cos_7_3, v13, v20);
    const __m256 v22 = _mm256_fmadd_ps(K_ratio_7_1_2, v10, v5);
    const __m256 v23 = _mm256_fmadd_ps(K_ratio_7_1_3, v15, v22);
    const __m256 v24 = _mm256_fmadd_ps(K_sin_7_1, v23, v21);
    const __m256 v25 = _mm256_fnmadd_ps(K_sin_7_1, v23, v21);
    const __m256 v26 = _mm256_fmadd_ps(K_cos_7_2, v3, v0);
    const __m256 v27 = _mm256_fmadd_ps(K_cos_7_3, v8, v26);
    const __m256 v28 = _mm256_fmadd_ps(K_cos_7_1, v13, v27);
    const __m256 v29 = _mm256_fmadd_ps(K_ratio_7_2_2, v10, v5);
    const __m256 v30 = _mm256_fmadd_ps(K_ratio_7_2_3, v15, v29);
    const __m256 v31 = _mm256_fmadd_ps(K_sin_7_2, v30, v28);
    const __m256 v32 = _mm256_fnmadd_ps(K_sin_7_2, v30, v28);
    const __m256 v33 = _mm256_fmadd_ps(K_cos_7_3, v3, v0);
    const __m256 v34 = _mm256_fmadd_ps(K_cos_7_1, v8, v33);
    const __m256 v35 = _mm256_fmadd_ps(K_cos_7_2, v13, v34);
    const __m256 v36 = _mm256_fmadd_ps(K_ratio_7_3_2, v10, v5);
    const __m256 v37 = _mm256_fmadd_ps(K_ratio_7_3_3, v15, v36);
    const __m256 v38 = _mm256_fmadd_ps(K_sin_7_3, v37, v35);
    const __m256 v39 = _mm256_fnmadd_ps(K_sin_7_3, v37, v35);
    const __m256 v40 = PAIRLO(v18, v24);
    const __m256 v41 = PAIRHI(v18, v24);
    const __m256 v42 = PAIRLO(v31, v38);
    const __m256 v43 = PAIRHI(v31, v38);
    const __m256 v44 = LANES_LOW(v40, v42);
    const __m256 v45 = LANES_LOW(v41, v43);
    const __m256 v46 = LANES_HIGH(v40, v42);
    const __m256 v47 = LANES_HIGH(v41, v43);
    const __m256 v48 = PAIRLO(v39, v32);
    const __m256 v49 = PAIRHI(v39, v32);
    const __m256 v50 = PAIRHI(v25, v25);
    const __m256 v51 = LANES_LOW(v48, v25);
    const __m256 v52 = LANES_LOW(v49, v50);
    const __m256 v53 = LANES_HIGH(v48, v25);
    const __m256 v54 = LANES_HIGH(v49, v50);
    const __m256 v56 = load_first((const float *)(x + 56), 1);
    const __m256 v57 = load_first((const float *)(x + 256), 1);
    const __m256 v58 = _mm256_add_ps(v56, v57);
    const __m256 v59 = _mm256_sub_ps(v56, v57);
    const __m256 v60 = SWAP(v59);
    const __m256 v61 = load_first((const float *)(x + 96), 1);
    const __m256 v62 = load_first((const float *)(x + 216), 1);
    const __m256 v63 = _mm256_add_ps(v61, v62);
    const __m256 v64 = _mm256_sub_ps(v61, v62);
    const __m256 v65 = SWAP(v64);
    const __m256 v66 = load_first((const float *)(x + 136), 1);
    const __m256 v67 = load_first((const float *)(x + 176), 1);
    const __m256 v68 = _mm256_add_ps(v66, v67);
    const __m256 v69 = _mm256_sub_ps(v66, v67);
    const __m256 v70 = SWAP(v69);
    const __m256 v71 = _mm256_add_ps(v63, v68);
    const __m256 v72 = _mm256_add_ps(v58, v71);
    const __m256 v55 = load_first((const float *)(x + 16), 1);
    const __m256 v73 = _mm256_add_ps(v55, v72);
    const __m256 v74 = _mm256_fmadd_ps(K_cos_7_1, v58, v55);
    const __m256 v75 = _mm256_fmadd_ps(K_cos_7_2, v63, v74);
    const __m256 v76 = _mm256_fmadd_ps(K_cos_7_3, v68, v75);
    const __m256 v77 = _mm256_fmadd_ps(K_ratio_7_1_2, v65, v60);
    const __m256 v78 = _mm256_fmadd_ps(K_ratio_7_1_3, v70, v77);
    const __m256 v79 = _mm256_fmadd_ps(K_sin_7_1, v78, v76);
    const __m256 v80 = _mm256_fnmadd_ps(K_sin_7_1, v78, v76);
    const __m256 v81 = _mm256_fmadd_ps(K_cos_7_2, v58, v55);
    const __m256 v82 = _mm256_fmadd_ps(K_cos_7_3, v63, v81);
    const __m256 v83 = _mm256_fmadd_ps(K_cos_7_1, v68, v82);
    const __m256 v84 = _mm256_fmadd_ps(K_ratio_7_2_2, v65, v60);
    const __m256 v85 = _mm256_fmadd_ps(K_ratio_7_2_3, v70, v84);
    const __m256 v86 = _mm256_fmadd_ps(K_sin_7_2, v85, v83);
    const __m256 v87 = _mm256_fnmadd_ps(K_sin_7_2, v85, v83);
    const __m256 v88 = _mm256_fmadd_ps(K_cos_7_3, v58, v55);
    const __m256 v89 = _mm256_fmadd_ps(K_cos_7_1, v63, v88);
    const __m256 v90 = _mm256_fmadd_ps(K_cos_7_2, v68, v89);
    const __m256 v91 = _mm256_fmadd_ps(K_ratio_7_3_2, v65, v60);
    const __m256 v92 = _mm256_fmadd_ps(K_ratio_7_3_3, v70, v91);
    const __m256 v93 = _mm256_fmadd_ps(K_sin_7_3, v92, v90);
    const __m256 v94 = _mm256_fnmadd_ps(K_sin_7_3, v92, v90);
    const __m256 v95 = PAIRLO(v73, v79);
    const __m256 v97 = PAIRLO(v86, v93);
    const __m256 v99 = LANES_LOW(v95, v97);
    const __m256 v103 = PAIRLO(v94, v87);
    const __m256 v106 = LANES_LOW(v103, v80);
    const __m256 v110 = _mm256_add_ps(v54, v52);
    const __m256 v111 = _mm256_sub_ps(v54, v52);
    const __m256 v112 = SWAP(v111);
    const __m256 v113 = _mm256_fnmadd_ps(W1_0, v112, v110);
    const __m256 v114 = _mm256_fmadd_ps(W1_0, v110, v112);
    const __m256 v115 = _mm256_add_ps(v106, v51);
    const __m256 v116 = _mm256_sub_ps(v106, v51);
    const __m256 v117 = SWAP(v116);
    const __m256 v118 = _mm256_fnmadd_ps(W1_1, v117, v115);
    const __m256 v119 = _mm256_fmadd_ps(W1_1, v115, v117);
    const __m256 v120 = _mm256_fnmadd_ps(W1_2, v118, v113);
    const __m256 v121 = _mm256_fmadd_ps(W1_2, v118, v113);
    const __m256 v122 = _mm256_fmadd_ps(W1_3, v121, v53);
    const __m256 v123 = _mm256_fnmadd_ps(W1_4, v121, v53);
    const __m256 v124 = _mm256_fnmadd_ps(W1_5, v120, v123);
    const __m256 v125 = _mm256_fmadd_ps(W1_5, v120, v123);
    const __m256 v126 = _mm256_fmadd_ps(W1_6, v119, v114);
    const __m256 v127 = _mm256_fnmadd_ps(W1_8, v119, v114);
    const __m256 v128 = _mm256_fmadd_ps(W1_7, v126, v125);
    const __m256 v129 = _mm256_fnmadd_ps(W1_7, v126, v125);
    const __m256 v130 = _mm256_fmadd_ps(W1_9, v127, v124);
    const __m256 v131 = _mm256_fnmadd_ps(W1_9, v127, v124);
    _mm256_storeu_ps((float *)(y + 32), v122);
    _mm256_storeu_ps((float *)(y + 88), v128);
    _mm256_storeu_ps((float *)(y + 144), v130);
    _mm256_storeu_ps((float *)(y + 200), v131);
    store_first((float *)(y + 256), v129, 3);
    const __m256 v132 = _mm256_add_ps(v47, v45);
    const __m256 v133 = _mm256_sub_ps(v47, v45);
    const __m256 v134 = SWAP(v133);
    const __m256 v135 = _mm256_fnmadd_ps(W0_0, v134, v132);
    const __m256 v136 = _mm256_fmadd_ps(W0_0, v132, v134);
    const __m256 v137 = _mm256_add_ps(v99, v44);
    const __m256 v138 = _mm256_sub_ps(v99, v44);
    const __m256 v139 = SWAP(v138);
    const __m256 v140 = _mm256_fnmadd_ps(W0_1, v139, v137);
    const __m256 v141 = _mm256_fmadd_ps(W0_1, v137, v139);
    const __m256 v142 = _mm256_fnmadd_ps(W0_2, v140, v135);
    const __m256 v143 = _mm256_fmadd_ps(W0_2, v140, v135);
    const __m256 v144 = _mm256_fmadd_ps(W0_3, v143, v46);
    const __m256 v145 = _mm256_fnmadd_ps(W0_4, v143, v46);
    const __m256 v146 = _mm256_fnmadd_ps(W0_5, v142, v145);
    const __m256 v147 = _mm256_fmadd_ps(W0_5, v142, v145);
    const __m256 v148 = _mm256_fmadd_ps(W0_6, v141, v136);
    const __m256 v149 = _mm256_fnmadd_ps(W0_8, v141, v136);
    const __m256 v150 = _mm256_fmadd_ps(W0_7, v148, v147);
    const __m256 v151 = _mm256_fnmadd_ps(W0_7, v148, v147);
    const __m256 v152 = _mm256_fmadd_ps(W0_9, v149, v146);
    const __m256 v153 = _mm256_fnmadd_ps(W0_9, v149, v146);
    _mm256_storeu_ps((float *)y, v144);
    _mm256_storeu_ps((float *)(y + 56), v150);
    _mm256_storeu_ps((float *)(y + 112), v152);
    _mm256_storeu_ps((float *)(y + 168), v153);
    _mm256_storeu_ps((float *)(y + 224), v151);
    return 0;
}
