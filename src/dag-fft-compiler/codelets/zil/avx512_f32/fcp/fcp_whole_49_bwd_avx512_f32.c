/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* fcp_whole_49_bwd_avx512_f32 - the transform of 49 points, whole.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   One backward complex DFT of 49 points, not normalized, from in to out, which may be one
 *   array. The values are interleaved, and the buffers need no alignment beyond that of a number.
 *   The transform is one of 7 x 7 points: transforms of 7 points over the 7 columns, then
 *   butterflies of radix 7 under the twiddles of 4 rows, or of the rows that are left. The
 *   columns are taken in signed digits, so the legs j and -j of these butterflies have conjugate
 *   twiddles, and the constants hold the products of the twiddles and the butterfly.
 *   The kernel has the parameters of a plan's executor, so that a plan calls it without anything
 *   in between. It does not read the first two.
 *
 * Figures, the whole transform
 *   register width         256 bits (ymm): 8 floats in a register, 32 registers
 *   arithmetic             136: 38 add/sub, 4 mul, 94 fused multiply-add, 0 sign flips
 *   shuffles               40
 *   loads / stores         14 / 14
 *   values alive at once   20 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_fcp.exe --isa avx512_f32 --kernel fcp_whole_49_bwd_avx512_f32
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
/* the first n values of v to p, n = 1, 2 or 3; nothing behind them is written */
static inline __attribute__((always_inline)) void store_first(float *p, __m256 v, int n)
{
    const __m128 low = _mm256_castps256_ps128(v);
    if (n == 1) { _mm_storel_pi((__m64 *)p, low); return; }
    _mm_storeu_ps(p, low);
    if (n == 3) _mm_storel_pi((__m64 *)(p + 4), _mm256_extractf128_ps(v, 1));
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
static const __m256 W0_0 = { 0.0f, 0.0f, 0.12893572f, -0.12893572f, 0.26223088f, -0.26223088f, 0.40485513f, -0.40485513f };
static const __m256 W0_1 = { 0.0f, 0.0f, 0.26223088f, -0.26223088f, 0.5631895f, -0.5631895f, 0.968446f, -0.968446f };
static const __m256 W0_10 = { 0.5549581f, 0.5549581f, 0.51865817f, 0.51865817f, 0.41213267f, 0.41213267f, 0.24234949f, 0.24234949f };
static const __m256 W0_11 = { -0.7818315f, 0.7818315f, -0.7754127f, 0.7754127f, -0.7562616f, 0.7562616f, -0.7246927f, 0.7246927f };
static const __m256 W0_12 = { -0.22252093f, -0.22252093f, -0.22069404f, -0.22069404f, -0.21524336f, -0.21524336f, -0.20625838f, -0.20625838f };
static const __m256 W0_13 = { -0.90096887f, -0.90096887f, -0.8715026f, -0.8715026f, -0.785031f, -0.785031f, -0.6472104f, -0.6472104f };
static const __m256 W0_14 = { 0.6234898f, 0.6234898f, 0.5779231f, 0.5779231f, 0.4478835f, 0.4478835f, 0.25237829f, 0.25237829f };
static const __m256 W0_15 = { -0.44504187f, -0.44504187f, -0.43405026f, -0.43405026f, -0.40088428f, -0.40088428f, -0.3449021f, -0.3449021f };
static const __m256 W0_16 = { -0.80193774f, -0.80193774f, -0.74948277f, -0.74948277f, -0.595549f, -0.595549f, -0.350205167f, -0.350205167f };
static const __m256 W0_17 = { -0.9749279f, 0.9749279f, -0.9669238f, 0.9669238f, -0.94304276f, 0.94304276f, -0.90367702f, 0.90367702f };
static const __m256 W0_18 = { -0.90096887f, -0.90096887f, -0.8935719f, -0.8935719f, -0.8715026f, -0.8715026f, -0.8351231f, -0.8351231f };
static const __m256 W0_19 = { 0.6234898f, 0.6234898f, 0.6030985f, 0.6030985f, 0.5432583f, 0.5432583f, 0.4478835f, 0.4478835f };
static const __m256 W0_2 = { 0.0f, 0.0f, 0.40485513f, -0.40485513f, 0.968446f, -0.968446f, 2.2590174f, -2.2590174f };
static const __m256 W0_20 = { -0.22252093f, -0.22252093f, -0.20625838f, -0.20625838f, -0.15984777f, -0.15984777f, -0.090072768f, -0.090072768f };
static const __m256 W0_21 = { -1.8019377f, -1.8019377f, -1.7574336f, -1.7574336f, -1.6231473f, -1.6231473f, -1.3964801f, -1.3964801f };
static const __m256 W0_22 = { 2.2469796f, 2.2469796f, 2.100004f, 2.100004f, 1.6686911f, 1.6686911f, 0.9812531f, 0.9812531f };
static const __m256 W0_23 = { -0.43388374f, 0.43388374f, -0.43032156f, 0.43032156f, -0.4196935f, 0.4196935f, -0.40217411f, 0.40217411f };
static const __m256 W0_3 = { 1.0f, 1.0f, 0.99179f, 0.99179f, 0.9672949f, 0.9672949f, 0.9269168f, 0.9269168f };
static const __m256 W0_4 = { 1.0f, 1.0f, 0.9672949f, 0.9672949f, 0.8713187f, 0.8713187f, 0.71834935f, 0.71834935f };
static const __m256 W0_5 = { 1.0f, 1.0f, 0.9269168f, 0.9269168f, 0.71834935f, 0.71834935f, 0.40478334f, 0.40478334f };
static const __m256 W0_6 = { 0.6234898f, 0.6234898f, 0.61837096f, 0.61837096f, 0.6030985f, 0.6030985f, 0.5779231f, 0.5779231f };
static const __m256 W0_7 = { -0.22252093f, -0.22252093f, -0.21524336f, -0.21524336f, -0.19388665f, -0.19388665f, -0.15984777f, -0.15984777f };
static const __m256 W0_8 = { -0.90096887f, -0.90096887f, -0.8351231f, -0.8351231f, -0.6472104f, -0.6472104f, -0.3646972f, -0.3646972f };
static const __m256 W0_9 = { 1.2469796f, 1.2469796f, 1.2161818f, 1.2161818f, 1.1232528f, 1.1232528f, 0.9663942f, 0.9663942f };
static const __m256 W1_0 = { 0.5631895f, -0.5631895f, 0.7463194f, -0.7463194f, 0.968446f, -0.968446f, 0.5631895f, -0.5631895f };
static const __m256 W1_1 = { 1.6496046f, -1.6496046f, 3.3693318f, -3.3693318f, 31.183682f, -31.183682f, 1.6496046f, -1.6496046f };
static const __m256 W1_10 = { 0.02041421f, 0.02041421f, -0.23915634f, -0.23915634f, -0.51938356f, -0.51938356f, 0.02041421f, 0.02041421f };
static const __m256 W1_11 = { -0.6812244f, 0.6812244f, -0.6265704f, 0.6265704f, -0.56162814f, 0.56162814f, -0.6812244f, 0.6812244f };
static const __m256 W1_12 = { -0.19388665f, -0.19388665f, -0.1783313f, -0.1783313f, -0.15984777f, -0.15984777f, -0.19388665f, -0.19388665f };
static const __m256 W1_13 = { -0.46705557f, -0.46705557f, -0.2563505f, -0.2563505f, -0.028877474f, -0.028877474f, -0.46705557f, -0.46705557f };
static const __m256 W1_14 = { 0.019983832f, 0.019983832f, -0.21533159f, -0.21533159f, -0.4191727489f, -0.4191727489f, 0.019983832f, 0.019983832f };
static const __m256 W1_15 = { -0.26477843f, -0.26477843f, -0.15800416f, -0.15800416f, -0.019857043f, -0.019857043f, -0.26477843f, -0.26477843f };
static const __m256 W1_16 = { -0.02949939f, -0.02949939f, 0.34559092f, 0.34559092f, 0.750531f, 0.750531f, -0.02949939f, -0.02949939f };
static const __m256 W1_17 = { -0.84947293f, 0.84947293f, -0.7813205f, 0.7813205f, -0.70033883f, 0.70033883f, -0.84947293f, 0.84947293f };
static const __m256 W1_18 = { -0.785031f, -0.785031f, -0.7220487f, -0.7220487f, -0.6472104f, -0.6472104f, -0.785031f, -0.785031f };
static const __m256 W1_19 = { 0.32321248f, 0.32321248f, 0.17740005f, 0.17740005f, 0.019983832f, 0.019983832f, 0.32321248f, 0.32321248f };
static const __m256 W1_2 = { 31.183682f, -31.183682f, -2.717323f, 2.717323f, -1.10111114f, 1.10111114f, 31.183682f, -31.183682f };
static const __m256 W1_20 = { -0.007132147f, -0.007132147f, 0.0768509545f, 0.0768509545f, 0.14960102f, 0.14960102f, -0.007132147f, -0.007132147f };
static const __m256 W1_21 = { -1.072066f, -1.072066f, -0.6397458f, -0.6397458f, -0.08039953f, -0.08039953f, -1.072066f, -1.072066f };
static const __m256 W1_22 = { 0.08265545f, 0.08265545f, -0.96832424f, -0.96832424f, -2.102941f, -2.102941f, 0.08265545f, 0.08265545f };
static const __m256 W1_23 = { -0.378051f, 0.378051f, -0.347720339f, 0.347720339f, -0.3116801f, 0.3116801f, -0.378051f, 0.378051f };
static const __m256 W1_3 = { 0.8713187f, 0.8713187f, 0.8014136f, 0.8014136f, 0.71834935f, 0.71834935f, 0.8713187f, 0.8713187f };
static const __m256 W1_4 = { 0.51839257f, 0.51839257f, 0.2845276f, 0.2845276f, 0.03205158f, 0.03205158f, 0.51839257f, 0.51839257f };
static const __m256 W1_5 = { 0.03205158f, 0.03205158f, -0.34536505f, -0.34536505f, -0.6723009f, -0.6723009f, 0.03205158f, 0.03205158f };
static const __m256 W1_6 = { 0.5432583f, 0.5432583f, 0.49967322f, 0.49967322f, 0.4478835f, 0.4478835f, 0.5432583f, 0.5432583f };
static const __m256 W1_7 = { -0.1153532f, -0.1153532f, -0.06331334f, -0.06331334f, -0.007132147f, -0.007132147f, -0.1153532f, -0.1153532f };
static const __m256 W1_8 = { -0.028877474f, -0.028877474f, 0.31116316f, 0.31116316f, 0.6057222f, 0.6057222f, -0.028877474f, -0.028877474f };
static const __m256 W1_9 = { 0.7418927f, 0.7418927f, 0.44271783f, 0.44271783f, 0.055638198f, 0.055638198f, 0.7418927f, 0.7418927f };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
int fcp_whole_49_bwd_avx512_f32(const void *plan, int dir, const float *in, float *out)
{
    const char *const x = (const char *)in;
    char *const y = (char *)out;
    (void)plan;
    (void)dir;
    const __m256 v1 = _mm256_loadu_ps((const float *)(x + 24));
    const __m256 v2 = _mm256_loadu_ps((const float *)(x + 304));
    const __m256 v3 = _mm256_add_ps(v1, v2);
    const __m256 v4 = _mm256_sub_ps(v1, v2);
    const __m256 v5 = SWAP(v4);
    const __m256 v6 = _mm256_loadu_ps((const float *)(x + 80));
    const __m256 v7 = _mm256_loadu_ps((const float *)(x + 248));
    const __m256 v8 = _mm256_add_ps(v6, v7);
    const __m256 v9 = _mm256_sub_ps(v6, v7);
    const __m256 v10 = SWAP(v9);
    const __m256 v11 = _mm256_loadu_ps((const float *)(x + 136));
    const __m256 v12 = _mm256_loadu_ps((const float *)(x + 192));
    const __m256 v13 = _mm256_add_ps(v11, v12);
    const __m256 v14 = _mm256_sub_ps(v11, v12);
    const __m256 v15 = SWAP(v14);
    const __m256 v16 = _mm256_add_ps(v8, v13);
    const __m256 v17 = _mm256_add_ps(v3, v16);
    const __m256 v0 = _mm256_loadu_ps((const float *)(x + 360));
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
    const __m256 v45 = LANES_LOW(v41, v43);
    const __m256 v46 = LANES_HIGH(v40, v42);
    const __m256 v47 = LANES_HIGH(v41, v43);
    const __m256 v48 = PAIRLO(v39, v32);
    const __m256 v49 = PAIRHI(v39, v32);
    const __m256 v50 = PAIRHI(v25, v25);
    const __m256 v52 = LANES_LOW(v49, v50);
    const __m256 v53 = LANES_HIGH(v48, v25);
    const __m256 v54 = LANES_HIGH(v49, v50);
    const __m256 v56 = _mm256_loadu_ps((const float *)(x + 56));
    const __m256 v57 = _mm256_loadu_ps((const float *)(x + 336));
    const __m256 v58 = _mm256_add_ps(v56, v57);
    const __m256 v59 = _mm256_sub_ps(v56, v57);
    const __m256 v60 = SWAP(v59);
    const __m256 v61 = _mm256_loadu_ps((const float *)(x + 112));
    const __m256 v62 = _mm256_loadu_ps((const float *)(x + 280));
    const __m256 v63 = _mm256_add_ps(v61, v62);
    const __m256 v64 = _mm256_sub_ps(v61, v62);
    const __m256 v65 = SWAP(v64);
    const __m256 v66 = _mm256_loadu_ps((const float *)(x + 168));
    const __m256 v67 = _mm256_loadu_ps((const float *)(x + 224));
    const __m256 v68 = _mm256_add_ps(v66, v67);
    const __m256 v69 = _mm256_sub_ps(v66, v67);
    const __m256 v70 = SWAP(v69);
    const __m256 v71 = _mm256_add_ps(v63, v68);
    const __m256 v72 = _mm256_add_ps(v58, v71);
    const __m256 v55 = _mm256_loadu_ps((const float *)x);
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
    const __m256 v96 = PAIRHI(v73, v79);
    const __m256 v97 = PAIRLO(v86, v93);
    const __m256 v98 = PAIRHI(v86, v93);
    const __m256 v99 = LANES_LOW(v95, v97);
    const __m256 v100 = LANES_LOW(v96, v98);
    const __m256 v101 = LANES_HIGH(v95, v97);
    const __m256 v102 = LANES_HIGH(v96, v98);
    const __m256 v103 = PAIRLO(v94, v87);
    const __m256 v104 = PAIRHI(v94, v87);
    const __m256 v105 = PAIRHI(v80, v80);
    const __m256 v106 = LANES_LOW(v103, v80);
    const __m256 v107 = LANES_LOW(v104, v105);
    const __m256 v108 = LANES_HIGH(v103, v80);
    const __m256 v109 = LANES_HIGH(v104, v105);
    const __m256 v110 = _mm256_add_ps(v107, v54);
    const __m256 v111 = _mm256_sub_ps(v107, v54);
    const __m256 v112 = SWAP(v111);
    const __m256 v113 = _mm256_fnmadd_ps(W1_0, v112, v110);
    const __m256 v114 = _mm256_fmadd_ps(W1_0, v110, v112);
    const __m256 v115 = _mm256_add_ps(v108, v53);
    const __m256 v116 = _mm256_sub_ps(v108, v53);
    const __m256 v117 = SWAP(v116);
    const __m256 v118 = _mm256_fnmadd_ps(W1_1, v117, v115);
    const __m256 v119 = _mm256_fmadd_ps(W1_1, v115, v117);
    const __m256 v120 = _mm256_add_ps(v109, v52);
    const __m256 v121 = _mm256_sub_ps(v109, v52);
    const __m256 v122 = SWAP(v121);
    const __m256 v123 = _mm256_fnmadd_ps(W1_2, v122, v120);
    const __m256 v124 = _mm256_fmadd_ps(W1_2, v120, v122);
    const __m256 v125 = _mm256_fmadd_ps(W1_3, v113, v106);
    const __m256 v126 = _mm256_fmadd_ps(W1_4, v118, v125);
    const __m256 v127 = _mm256_fmadd_ps(W1_5, v123, v126);
    const __m256 v128 = _mm256_fmadd_ps(W1_6, v113, v106);
    const __m256 v129 = _mm256_fmadd_ps(W1_7, v118, v128);
    const __m256 v130 = _mm256_fmadd_ps(W1_8, v123, v129);
    const __m256 v131 = _mm256_fmadd_ps(W1_9, v119, v114);
    const __m256 v132 = _mm256_fmadd_ps(W1_10, v124, v131);
    const __m256 v133 = _mm256_mul_ps(W1_11, v132);
    const __m256 v134 = _mm256_add_ps(v130, v133);
    const __m256 v135 = _mm256_sub_ps(v130, v133);
    const __m256 v136 = _mm256_fmadd_ps(W1_12, v113, v106);
    const __m256 v137 = _mm256_fmadd_ps(W1_13, v118, v136);
    const __m256 v138 = _mm256_fmadd_ps(W1_14, v123, v137);
    const __m256 v139 = _mm256_fmadd_ps(W1_15, v119, v114);
    const __m256 v140 = _mm256_fmadd_ps(W1_16, v124, v139);
    const __m256 v141 = _mm256_mul_ps(W1_17, v140);
    const __m256 v142 = _mm256_add_ps(v138, v141);
    const __m256 v143 = _mm256_sub_ps(v138, v141);
    const __m256 v144 = _mm256_fmadd_ps(W1_18, v113, v106);
    const __m256 v145 = _mm256_fmadd_ps(W1_19, v118, v144);
    const __m256 v146 = _mm256_fmadd_ps(W1_20, v123, v145);
    const __m256 v147 = _mm256_fmadd_ps(W1_21, v119, v114);
    const __m256 v148 = _mm256_fmadd_ps(W1_22, v124, v147);
    const __m256 v149 = _mm256_fmadd_ps(W1_23, v148, v146);
    const __m256 v150 = _mm256_fnmadd_ps(W1_23, v148, v146);
    _mm256_storeu_ps((float *)(y + 32), v127);
    _mm256_storeu_ps((float *)(y + 88), v134);
    _mm256_storeu_ps((float *)(y + 144), v142);
    _mm256_storeu_ps((float *)(y + 200), v149);
    _mm256_storeu_ps((float *)(y + 256), v150);
    _mm256_storeu_ps((float *)(y + 312), v143);
    store_first((float *)(y + 368), v135, 3);
    const __m256 v151 = _mm256_add_ps(v100, v47);
    const __m256 v152 = _mm256_sub_ps(v100, v47);
    const __m256 v153 = SWAP(v152);
    const __m256 v154 = _mm256_fnmadd_ps(W0_0, v153, v151);
    const __m256 v155 = _mm256_fmadd_ps(W0_0, v151, v153);
    const __m256 v156 = _mm256_add_ps(v101, v46);
    const __m256 v157 = _mm256_sub_ps(v101, v46);
    const __m256 v158 = SWAP(v157);
    const __m256 v159 = _mm256_fnmadd_ps(W0_1, v158, v156);
    const __m256 v160 = _mm256_fmadd_ps(W0_1, v156, v158);
    const __m256 v161 = _mm256_add_ps(v102, v45);
    const __m256 v162 = _mm256_sub_ps(v102, v45);
    const __m256 v163 = SWAP(v162);
    const __m256 v164 = _mm256_fnmadd_ps(W0_2, v163, v161);
    const __m256 v165 = _mm256_fmadd_ps(W0_2, v161, v163);
    const __m256 v166 = _mm256_fmadd_ps(W0_3, v154, v99);
    const __m256 v167 = _mm256_fmadd_ps(W0_4, v159, v166);
    const __m256 v168 = _mm256_fmadd_ps(W0_5, v164, v167);
    const __m256 v169 = _mm256_fmadd_ps(W0_6, v154, v99);
    const __m256 v170 = _mm256_fmadd_ps(W0_7, v159, v169);
    const __m256 v171 = _mm256_fmadd_ps(W0_8, v164, v170);
    const __m256 v172 = _mm256_fmadd_ps(W0_9, v160, v155);
    const __m256 v173 = _mm256_fmadd_ps(W0_10, v165, v172);
    const __m256 v174 = _mm256_mul_ps(W0_11, v173);
    const __m256 v175 = _mm256_add_ps(v171, v174);
    const __m256 v176 = _mm256_sub_ps(v171, v174);
    const __m256 v177 = _mm256_fmadd_ps(W0_12, v154, v99);
    const __m256 v178 = _mm256_fmadd_ps(W0_13, v159, v177);
    const __m256 v179 = _mm256_fmadd_ps(W0_14, v164, v178);
    const __m256 v180 = _mm256_fmadd_ps(W0_15, v160, v155);
    const __m256 v181 = _mm256_fmadd_ps(W0_16, v165, v180);
    const __m256 v182 = _mm256_mul_ps(W0_17, v181);
    const __m256 v183 = _mm256_add_ps(v179, v182);
    const __m256 v184 = _mm256_sub_ps(v179, v182);
    const __m256 v185 = _mm256_fmadd_ps(W0_18, v154, v99);
    const __m256 v186 = _mm256_fmadd_ps(W0_19, v159, v185);
    const __m256 v187 = _mm256_fmadd_ps(W0_20, v164, v186);
    const __m256 v188 = _mm256_fmadd_ps(W0_21, v160, v155);
    const __m256 v189 = _mm256_fmadd_ps(W0_22, v165, v188);
    const __m256 v190 = _mm256_fmadd_ps(W0_23, v189, v187);
    const __m256 v191 = _mm256_fnmadd_ps(W0_23, v189, v187);
    _mm256_storeu_ps((float *)y, v168);
    _mm256_storeu_ps((float *)(y + 56), v175);
    _mm256_storeu_ps((float *)(y + 112), v183);
    _mm256_storeu_ps((float *)(y + 168), v190);
    _mm256_storeu_ps((float *)(y + 224), v191);
    _mm256_storeu_ps((float *)(y + 280), v184);
    _mm256_storeu_ps((float *)(y + 336), v176);
    return 0;
}
