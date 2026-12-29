/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* fcp_whole_90_bwd_avx512_f32 - the transform of 90 points, whole.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   One backward complex DFT of 90 points, not normalized, from in to out, which may be one
 *   array. The values are interleaved, and the buffers need no alignment beyond that of a number.
 *   The transform is one of 10 x 9 points: transforms of 10 points over the 9 columns, then
 *   butterflies of radix 9 under the twiddles of 4 rows, or of the rows that are left. The
 *   columns are taken in signed digits, so the legs j and -j of these butterflies have conjugate
 *   twiddles, and the constants hold the products of the twiddles and the butterfly.
 *   The kernel has the parameters of a plan's executor, so that a plan calls it without anything
 *   in between. It does not read the first two.
 *
 * Figures, the whole transform
 *   register width         256 bits (ymm): 8 floats in a register, 32 registers
 *   arithmetic             270: 108 add/sub, 0 mul, 162 fused multiply-add, 0 sign flips
 *   shuffles               77
 *   loads / stores         30 / 27
 *   values alive at once   35 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_fcp.exe --isa avx512_f32 --kernel fcp_whole_90_bwd_avx512_f32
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
static const __m256 K_quarter = { 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f };
static const __m256 K_ratio_5 = { 0.618034f, 0.618034f, 0.618034f, 0.618034f, 0.618034f, 0.618034f, 0.618034f, 0.618034f };
static const __m256 K_root_5 = { 0.559017f, 0.559017f, 0.559017f, 0.559017f, 0.559017f, 0.559017f, 0.559017f, 0.559017f };
static const __m256 K_sin_5 = { -0.95105652f, 0.95105652f, -0.95105652f, 0.95105652f, -0.95105652f, 0.95105652f, -0.95105652f, 0.95105652f };
static const __m256 W0_0 = { 0.0f, 0.0f, 0.21255656f, -0.21255656f, 0.4452287f, -0.4452287f, 0.72654253f, -0.72654253f };
static const __m256 W0_1 = { 1.0f, 1.0f, 0.9781476f, 0.9781476f, 0.913545458f, 0.913545458f, 0.809017f, 0.809017f };
static const __m256 W0_10 = { 0.38302222f, 0.38302222f, 0.3596699f, 0.3596699f, 0.3345653f, 0.3345653f, 0.30783074f, 0.30783074f };
static const __m256 W0_11 = { -0.66341395f, 0.66341395f, -0.6229665f, 0.6229665f, -0.5794841f, 0.5794841f, -0.533178478f, 0.533178478f };
static const __m256 W0_12 = { -0.83909963f, 0.83909963f, -0.72654253f, 0.72654253f, -0.62486935f, 0.62486935f, -0.53170943f, 0.53170943f };
static const __m256 W0_13 = { 0.76604444f, 0.76604444f, 0.809017f, 0.809017f, 0.8480481f, 0.8480481f, 0.88294759f, 0.88294759f };
static const __m256 W0_14 = { 0.38302222f, 0.38302222f, 0.4045085f, 0.4045085f, 0.42402405f, 0.42402405f, 0.441473796f, 0.441473796f };
static const __m256 W0_15 = { -0.66341395f, 0.66341395f, -0.7006293f, 0.7006293f, -0.7344312f, 0.7344312f, -0.76465505f, 0.76465505f };
static const __m256 W0_2 = { 0.5f, 0.5f, 0.4890738f, 0.4890738f, 0.4567727f, 0.4567727f, 0.4045085f, 0.4045085f };
static const __m256 W0_3 = { -0.8660254f, 0.8660254f, -0.8471007f, 0.8471007f, -0.79115357f, 0.79115357f, -0.7006293f, 0.7006293f };
static const __m256 W0_4 = { 0.0f, 0.0f, 0.06992681f, -0.06992681f, 0.140540835f, -0.140540835f, 0.21255656f, -0.21255656f };
static const __m256 W0_5 = { 1.0f, 1.0f, 0.9975641f, 0.9975641f, 0.99026807f, 0.99026807f, 0.9781476f, 0.9781476f };
static const __m256 W0_6 = { 0.5f, 0.5f, 0.49878203f, 0.49878203f, 0.49513403f, 0.49513403f, 0.4890738f, 0.4890738f };
static const __m256 W0_7 = { -0.8660254f, 0.8660254f, -0.8639158f, 0.8639158f, -0.8575973f, 0.8575973f, -0.8471007f, 0.8471007f };
static const __m256 W0_8 = { 0.83909963f, -0.83909963f, 0.96568877f, -0.96568877f, 1.1106125f, -1.1106125f, 1.27994163f, -1.27994163f };
static const __m256 W0_9 = { 0.76604444f, 0.76604444f, 0.7193398f, 0.7193398f, 0.6691306f, 0.6691306f, 0.6156615f, 0.6156615f };
static const __m256 W1_0 = { 1.1106125f, -1.1106125f, 1.7320508f, -1.7320508f, 3.0776835f, -3.0776835f, 9.514364f, -9.514364f };
static const __m256 W1_1 = { 0.6691306f, 0.6691306f, 0.5f, 0.5f, 0.309017f, 0.309017f, 0.104528463f, 0.104528463f };
static const __m256 W1_10 = { 0.27959645f, 0.27959645f, 0.25f, 0.25f, 0.21918557f, 0.21918557f, 0.187303297f, 0.187303297f };
static const __m256 W1_11 = { -0.48427526f, 0.48427526f, -0.4330127f, 0.4330127f, -0.37964055f, 0.37964055f, -0.3244188f, 0.3244188f };
static const __m256 W1_12 = { -0.4452287f, 0.4452287f, -0.36397023f, 0.36397023f, -0.2867454f, 0.2867454f, -0.21255656f, 0.21255656f };
static const __m256 W1_13 = { 0.913545458f, 0.913545458f, 0.9396926f, 0.9396926f, 0.9612617f, 0.9612617f, 0.9781476f, 0.9781476f };
static const __m256 W1_14 = { 0.4567727f, 0.4567727f, 0.4698463f, 0.4698463f, 0.48063085f, 0.48063085f, 0.4890738f, 0.4890738f };
static const __m256 W1_15 = { -0.79115357f, 0.79115357f, -0.81379768f, 0.81379768f, -0.83247705f, 0.83247705f, -0.8471007f, 0.8471007f };
static const __m256 W1_2 = { 0.3345653f, 0.3345653f, 0.25f, 0.25f, 0.1545085f, 0.1545085f, 0.052264232f, 0.052264232f };
static const __m256 W1_3 = { -0.5794841f, 0.5794841f, -0.4330127f, 0.4330127f, -0.26761657f, 0.26761657f, -0.0905243f, 0.0905243f };
static const __m256 W1_4 = { 0.2867454f, -0.2867454f, 0.36397023f, -0.36397023f, 0.4452287f, -0.4452287f, 0.53170943f, -0.53170943f };
static const __m256 W1_5 = { 0.9612617f, 0.9612617f, 0.9396926f, 0.9396926f, 0.913545458f, 0.913545458f, 0.88294759f, 0.88294759f };
static const __m256 W1_6 = { 0.48063085f, 0.48063085f, 0.4698463f, 0.4698463f, 0.4567727f, 0.4567727f, 0.441473796f, 0.441473796f };
static const __m256 W1_7 = { -0.83247705f, 0.83247705f, -0.81379768f, 0.81379768f, -0.79115357f, 0.79115357f, -0.76465505f, 0.76465505f };
static const __m256 W1_8 = { 1.482561f, -1.482561f, 1.7320508f, -1.7320508f, 2.050304f, -2.050304f, 2.475087f, -2.475087f };
static const __m256 W1_9 = { 0.5591929f, 0.5591929f, 0.5f, 0.5f, 0.43837115f, 0.43837115f, 0.37460659f, 0.37460659f };
static const __m256 W2_0 = { -9.514364f, 9.514364f, -3.0776835f, 3.0776835f, -9.514364f, 9.514364f, -9.514364f, 9.514364f };
static const __m256 W2_1 = { -0.104528463f, -0.104528463f, -0.309017f, -0.309017f, -0.104528463f, -0.104528463f, -0.104528463f, -0.104528463f };
static const __m256 W2_10 = { 0.1545085f, 0.1545085f, 0.12096095f, 0.12096095f, 0.1545085f, 0.1545085f, 0.1545085f, 0.1545085f };
static const __m256 W2_11 = { -0.26761657f, 0.26761657f, -0.2095105f, 0.2095105f, -0.26761657f, 0.26761657f, -0.26761657f, 0.26761657f };
static const __m256 W2_12 = { -0.140540835f, 0.140540835f, -0.06992681f, 0.06992681f, -0.140540835f, 0.140540835f, -0.140540835f, 0.140540835f };
static const __m256 W2_13 = { 0.99026807f, 0.99026807f, 0.9975641f, 0.9975641f, 0.99026807f, 0.99026807f, 0.99026807f, 0.99026807f };
static const __m256 W2_14 = { 0.49513403f, 0.49513403f, 0.49878203f, 0.49878203f, 0.49513403f, 0.49513403f, 0.49513403f, 0.49513403f };
static const __m256 W2_15 = { -0.8575973f, 0.8575973f, -0.8639158f, 0.8639158f, -0.8575973f, 0.8575973f, -0.8575973f, 0.8575973f };
static const __m256 W2_2 = { -0.052264232f, -0.052264232f, -0.1545085f, -0.1545085f, -0.052264232f, -0.052264232f, -0.052264232f, -0.052264232f };
static const __m256 W2_3 = { 0.0905243f, -0.0905243f, 0.26761657f, -0.26761657f, 0.0905243f, -0.0905243f, 0.0905243f, -0.0905243f };
static const __m256 W2_4 = { 0.62486935f, -0.62486935f, 0.72654253f, -0.72654253f, 0.62486935f, -0.62486935f, 0.62486935f, -0.62486935f };
static const __m256 W2_5 = { 0.8480481f, 0.8480481f, 0.809017f, 0.809017f, 0.8480481f, 0.8480481f, 0.8480481f, 0.8480481f };
static const __m256 W2_6 = { 0.42402405f, 0.42402405f, 0.4045085f, 0.4045085f, 0.42402405f, 0.42402405f, 0.42402405f, 0.42402405f };
static const __m256 W2_7 = { -0.7344312f, 0.7344312f, -0.7006293f, 0.7006293f, -0.7344312f, 0.7344312f, -0.7344312f, 0.7344312f };
static const __m256 W2_8 = { 3.0776835f, -3.0776835f, 4.010781f, -4.010781f, 3.0776835f, -3.0776835f, 3.0776835f, -3.0776835f };
static const __m256 W2_9 = { 0.309017f, 0.309017f, 0.2419219f, 0.2419219f, 0.309017f, 0.309017f, 0.309017f, 0.309017f };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
int fcp_whole_90_bwd_avx512_f32(const void *plan, int dir, const float *in, float *out)
{
    const char *const x = (const char *)in;
    char *const y = (char *)out;
    (void)plan;
    (void)dir;
    const __m256 v0 = _mm256_loadu_ps((const float *)(x + 688));
    const __m256 v1 = _mm256_loadu_ps((const float *)(x + 328));
    const __m256 v2 = _mm256_add_ps(v0, v1);
    const __m256 v3 = _mm256_sub_ps(v0, v1);
    const __m256 v4 = _mm256_loadu_ps((const float *)(x + 112));
    const __m256 v5 = _mm256_loadu_ps((const float *)(x + 472));
    const __m256 v6 = _mm256_add_ps(v4, v5);
    const __m256 v7 = _mm256_sub_ps(v4, v5);
    const __m256 v8 = _mm256_loadu_ps((const float *)(x + 256));
    const __m256 v9 = _mm256_loadu_ps((const float *)(x + 616));
    const __m256 v10 = _mm256_add_ps(v8, v9);
    const __m256 v11 = _mm256_sub_ps(v8, v9);
    const __m256 v12 = _mm256_loadu_ps((const float *)(x + 400));
    const __m256 v13 = _mm256_loadu_ps((const float *)(x + 40));
    const __m256 v14 = _mm256_add_ps(v12, v13);
    const __m256 v15 = _mm256_sub_ps(v12, v13);
    const __m256 v16 = _mm256_loadu_ps((const float *)(x + 544));
    const __m256 v17 = _mm256_loadu_ps((const float *)(x + 184));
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
    const __m256 v76 = _mm256_loadu_ps((const float *)x);
    const __m256 v77 = _mm256_loadu_ps((const float *)(x + 360));
    const __m256 v78 = _mm256_add_ps(v76, v77);
    const __m256 v79 = _mm256_sub_ps(v76, v77);
    const __m256 v80 = _mm256_loadu_ps((const float *)(x + 144));
    const __m256 v81 = _mm256_loadu_ps((const float *)(x + 504));
    const __m256 v82 = _mm256_add_ps(v80, v81);
    const __m256 v83 = _mm256_sub_ps(v80, v81);
    const __m256 v84 = _mm256_loadu_ps((const float *)(x + 288));
    const __m256 v85 = _mm256_loadu_ps((const float *)(x + 648));
    const __m256 v86 = _mm256_add_ps(v84, v85);
    const __m256 v87 = _mm256_sub_ps(v84, v85);
    const __m256 v88 = _mm256_loadu_ps((const float *)(x + 432));
    const __m256 v89 = _mm256_loadu_ps((const float *)(x + 72));
    const __m256 v90 = _mm256_add_ps(v88, v89);
    const __m256 v91 = _mm256_sub_ps(v88, v89);
    const __m256 v92 = _mm256_loadu_ps((const float *)(x + 576));
    const __m256 v93 = _mm256_loadu_ps((const float *)(x + 216));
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
    const __m256 v133 = PAIRHI(v104, v128);
    const __m256 v134 = PAIRLO(v112, v131);
    const __m256 v135 = PAIRHI(v112, v131);
    const __m256 v136 = LANES_LOW(v132, v134);
    const __m256 v137 = LANES_LOW(v133, v135);
    const __m256 v138 = LANES_HIGH(v132, v134);
    const __m256 v139 = LANES_HIGH(v133, v135);
    const __m256 v140 = PAIRLO(v111, v122);
    const __m256 v141 = PAIRHI(v111, v122);
    const __m256 v142 = PAIRLO(v110, v130);
    const __m256 v143 = PAIRHI(v110, v130);
    const __m256 v144 = LANES_LOW(v140, v142);
    const __m256 v145 = LANES_LOW(v141, v143);
    const __m256 v146 = LANES_HIGH(v140, v142);
    const __m256 v147 = LANES_HIGH(v141, v143);
    const __m256 v148 = PAIRLO(v113, v129);
    const __m256 v149 = PAIRHI(v113, v129);
    const __m256 v150 = LANES_SWAP(v148);
    const __m256 v151 = LANES_SWAP(v149);
    const __m256 v152 = load_first((const float *)(x + 32), 1);
    const __m256 v153 = load_first((const float *)(x + 392), 1);
    const __m256 v154 = _mm256_add_ps(v152, v153);
    const __m256 v155 = _mm256_sub_ps(v152, v153);
    const __m256 v156 = load_first((const float *)(x + 176), 1);
    const __m256 v157 = load_first((const float *)(x + 536), 1);
    const __m256 v158 = _mm256_add_ps(v156, v157);
    const __m256 v159 = _mm256_sub_ps(v156, v157);
    const __m256 v160 = load_first((const float *)(x + 320), 1);
    const __m256 v161 = load_first((const float *)(x + 680), 1);
    const __m256 v162 = _mm256_add_ps(v160, v161);
    const __m256 v163 = _mm256_sub_ps(v160, v161);
    const __m256 v164 = load_first((const float *)(x + 464), 1);
    const __m256 v165 = load_first((const float *)(x + 104), 1);
    const __m256 v166 = _mm256_add_ps(v164, v165);
    const __m256 v167 = _mm256_sub_ps(v164, v165);
    const __m256 v168 = load_first((const float *)(x + 608), 1);
    const __m256 v169 = load_first((const float *)(x + 248), 1);
    const __m256 v170 = _mm256_add_ps(v168, v169);
    const __m256 v171 = _mm256_sub_ps(v168, v169);
    const __m256 v172 = _mm256_add_ps(v158, v170);
    const __m256 v173 = _mm256_sub_ps(v158, v170);
    const __m256 v174 = SWAP(v173);
    const __m256 v175 = _mm256_add_ps(v162, v166);
    const __m256 v176 = _mm256_sub_ps(v162, v166);
    const __m256 v177 = SWAP(v176);
    const __m256 v178 = _mm256_add_ps(v172, v175);
    const __m256 v179 = _mm256_sub_ps(v172, v175);
    const __m256 v180 = _mm256_add_ps(v154, v178);
    const __m256 v181 = _mm256_fnmadd_ps(K_quarter, v178, v154);
    const __m256 v182 = _mm256_fmadd_ps(K_root_5, v179, v181);
    const __m256 v183 = _mm256_fnmadd_ps(K_root_5, v179, v181);
    const __m256 v184 = _mm256_fmadd_ps(K_ratio_5, v177, v174);
    const __m256 v185 = _mm256_fmsub_ps(K_ratio_5, v174, v177);
    const __m256 v186 = _mm256_fmadd_ps(K_sin_5, v184, v182);
    const __m256 v187 = _mm256_fnmadd_ps(K_sin_5, v184, v182);
    const __m256 v188 = _mm256_fmadd_ps(K_sin_5, v185, v183);
    const __m256 v189 = _mm256_fnmadd_ps(K_sin_5, v185, v183);
    const __m256 v190 = _mm256_add_ps(v159, v171);
    const __m256 v191 = _mm256_sub_ps(v159, v171);
    const __m256 v192 = SWAP(v191);
    const __m256 v193 = _mm256_add_ps(v163, v167);
    const __m256 v194 = _mm256_sub_ps(v163, v167);
    const __m256 v195 = SWAP(v194);
    const __m256 v196 = _mm256_add_ps(v190, v193);
    const __m256 v197 = _mm256_sub_ps(v190, v193);
    const __m256 v198 = _mm256_add_ps(v155, v196);
    const __m256 v199 = _mm256_fnmadd_ps(K_quarter, v196, v155);
    const __m256 v200 = _mm256_fmadd_ps(K_root_5, v197, v199);
    const __m256 v201 = _mm256_fnmadd_ps(K_root_5, v197, v199);
    const __m256 v202 = _mm256_fmadd_ps(K_ratio_5, v195, v192);
    const __m256 v203 = _mm256_fmsub_ps(K_ratio_5, v192, v195);
    const __m256 v204 = _mm256_fmadd_ps(K_sin_5, v202, v200);
    const __m256 v205 = _mm256_fnmadd_ps(K_sin_5, v202, v200);
    const __m256 v206 = _mm256_fmadd_ps(K_sin_5, v203, v201);
    const __m256 v207 = _mm256_fnmadd_ps(K_sin_5, v203, v201);
    const __m256 v208 = PAIRLO(v180, v204);
    const __m256 v210 = PAIRLO(v188, v207);
    const __m256 v212 = LANES_LOW(v208, v210);
    const __m256 v216 = PAIRLO(v187, v198);
    const __m256 v218 = PAIRLO(v186, v206);
    const __m256 v220 = LANES_LOW(v216, v218);
    const __m256 v224 = PAIRLO(v189, v205);
    const __m256 v228 = _mm256_add_ps(v151, v73);
    const __m256 v229 = _mm256_sub_ps(v151, v73);
    const __m256 v230 = SWAP(v229);
    const __m256 v231 = _mm256_fnmadd_ps(W2_0, v230, v228);
    const __m256 v232 = _mm256_fmadd_ps(W2_0, v228, v230);
    const __m256 v233 = _mm256_fmadd_ps(W2_1, v231, v148);
    const __m256 v234 = _mm256_fnmadd_ps(W2_2, v231, v148);
    const __m256 v235 = _mm256_fmadd_ps(W2_3, v232, v234);
    const __m256 v236 = _mm256_fnmadd_ps(W2_3, v232, v234);
    const __m256 v237 = _mm256_add_ps(v224, v74);
    const __m256 v238 = _mm256_sub_ps(v224, v74);
    const __m256 v239 = SWAP(v238);
    const __m256 v240 = _mm256_fnmadd_ps(W2_0, v239, v237);
    const __m256 v241 = _mm256_fmadd_ps(W2_0, v237, v239);
    const __m256 v242 = _mm256_fmadd_ps(W2_1, v240, v149);
    const __m256 v243 = _mm256_fnmadd_ps(W2_2, v240, v149);
    const __m256 v244 = _mm256_fmadd_ps(W2_3, v241, v243);
    const __m256 v245 = _mm256_fnmadd_ps(W2_3, v241, v243);
    const __m256 v246 = _mm256_add_ps(v150, v72);
    const __m256 v247 = _mm256_sub_ps(v150, v72);
    const __m256 v248 = SWAP(v247);
    const __m256 v249 = _mm256_fnmadd_ps(W2_0, v248, v246);
    const __m256 v250 = _mm256_fmadd_ps(W2_0, v246, v248);
    const __m256 v251 = _mm256_fmadd_ps(W2_1, v249, v75);
    const __m256 v252 = _mm256_fnmadd_ps(W2_2, v249, v75);
    const __m256 v253 = _mm256_fmadd_ps(W2_3, v250, v252);
    const __m256 v254 = _mm256_fnmadd_ps(W2_3, v250, v252);
    const __m256 v255 = _mm256_add_ps(v242, v251);
    const __m256 v256 = _mm256_sub_ps(v242, v251);
    const __m256 v257 = SWAP(v256);
    const __m256 v258 = _mm256_fnmadd_ps(W2_4, v257, v255);
    const __m256 v259 = _mm256_fmadd_ps(W2_4, v255, v257);
    const __m256 v260 = _mm256_fmadd_ps(W2_5, v258, v233);
    const __m256 v261 = _mm256_fnmadd_ps(W2_6, v258, v233);
    const __m256 v262 = _mm256_fmadd_ps(W2_7, v259, v261);
    const __m256 v263 = _mm256_fnmadd_ps(W2_7, v259, v261);
    const __m256 v264 = _mm256_add_ps(v244, v253);
    const __m256 v265 = _mm256_sub_ps(v244, v253);
    const __m256 v266 = SWAP(v265);
    const __m256 v267 = _mm256_fnmadd_ps(W2_8, v266, v264);
    const __m256 v268 = _mm256_fmadd_ps(W2_8, v264, v266);
    const __m256 v269 = _mm256_fmadd_ps(W2_9, v267, v235);
    const __m256 v270 = _mm256_fnmadd_ps(W2_10, v267, v235);
    const __m256 v271 = _mm256_fmadd_ps(W2_11, v268, v270);
    const __m256 v272 = _mm256_fnmadd_ps(W2_11, v268, v270);
    const __m256 v273 = _mm256_add_ps(v245, v254);
    const __m256 v274 = _mm256_sub_ps(v245, v254);
    const __m256 v275 = SWAP(v274);
    const __m256 v276 = _mm256_fnmadd_ps(W2_12, v275, v273);
    const __m256 v277 = _mm256_fmadd_ps(W2_12, v273, v275);
    const __m256 v278 = _mm256_fmadd_ps(W2_13, v276, v236);
    const __m256 v279 = _mm256_fnmadd_ps(W2_14, v276, v236);
    const __m256 v280 = _mm256_fmadd_ps(W2_15, v277, v279);
    const __m256 v281 = _mm256_fnmadd_ps(W2_15, v277, v279);
    store_first((float *)(y + 64), v260, 2);
    store_first((float *)(y + 144), v269, 2);
    store_first((float *)(y + 224), v280, 2);
    store_first((float *)(y + 304), v262, 2);
    store_first((float *)(y + 384), v271, 2);
    store_first((float *)(y + 464), v281, 2);
    store_first((float *)(y + 544), v263, 2);
    store_first((float *)(y + 624), v272, 2);
    store_first((float *)(y + 704), v278, 2);
    const __m256 v282 = _mm256_add_ps(v139, v61);
    const __m256 v283 = _mm256_sub_ps(v139, v61);
    const __m256 v284 = SWAP(v283);
    const __m256 v285 = _mm256_fnmadd_ps(W0_0, v284, v282);
    const __m256 v286 = _mm256_fmadd_ps(W0_0, v282, v284);
    const __m256 v287 = _mm256_fmadd_ps(W0_1, v285, v136);
    const __m256 v288 = _mm256_fnmadd_ps(W0_2, v285, v136);
    const __m256 v289 = _mm256_fmadd_ps(W0_3, v286, v288);
    const __m256 v290 = _mm256_fnmadd_ps(W0_3, v286, v288);
    const __m256 v291 = _mm256_add_ps(v212, v62);
    const __m256 v292 = _mm256_sub_ps(v212, v62);
    const __m256 v293 = SWAP(v292);
    const __m256 v294 = _mm256_fnmadd_ps(W0_0, v293, v291);
    const __m256 v295 = _mm256_fmadd_ps(W0_0, v291, v293);
    const __m256 v296 = _mm256_fmadd_ps(W0_1, v294, v137);
    const __m256 v297 = _mm256_fnmadd_ps(W0_2, v294, v137);
    const __m256 v298 = _mm256_fmadd_ps(W0_3, v295, v297);
    const __m256 v299 = _mm256_fnmadd_ps(W0_3, v295, v297);
    const __m256 v300 = _mm256_add_ps(v138, v60);
    const __m256 v301 = _mm256_sub_ps(v138, v60);
    const __m256 v302 = SWAP(v301);
    const __m256 v303 = _mm256_fnmadd_ps(W0_0, v302, v300);
    const __m256 v304 = _mm256_fmadd_ps(W0_0, v300, v302);
    const __m256 v305 = _mm256_fmadd_ps(W0_1, v303, v63);
    const __m256 v306 = _mm256_fnmadd_ps(W0_2, v303, v63);
    const __m256 v307 = _mm256_fmadd_ps(W0_3, v304, v306);
    const __m256 v308 = _mm256_fnmadd_ps(W0_3, v304, v306);
    const __m256 v309 = _mm256_add_ps(v296, v305);
    const __m256 v310 = _mm256_sub_ps(v296, v305);
    const __m256 v311 = SWAP(v310);
    const __m256 v312 = _mm256_fnmadd_ps(W0_4, v311, v309);
    const __m256 v313 = _mm256_fmadd_ps(W0_4, v309, v311);
    const __m256 v314 = _mm256_fmadd_ps(W0_5, v312, v287);
    const __m256 v315 = _mm256_fnmadd_ps(W0_6, v312, v287);
    const __m256 v316 = _mm256_fmadd_ps(W0_7, v313, v315);
    const __m256 v317 = _mm256_fnmadd_ps(W0_7, v313, v315);
    const __m256 v318 = _mm256_add_ps(v298, v307);
    const __m256 v319 = _mm256_sub_ps(v298, v307);
    const __m256 v320 = SWAP(v319);
    const __m256 v321 = _mm256_fnmadd_ps(W0_8, v320, v318);
    const __m256 v322 = _mm256_fmadd_ps(W0_8, v318, v320);
    const __m256 v323 = _mm256_fmadd_ps(W0_9, v321, v289);
    const __m256 v324 = _mm256_fnmadd_ps(W0_10, v321, v289);
    const __m256 v325 = _mm256_fmadd_ps(W0_11, v322, v324);
    const __m256 v326 = _mm256_fnmadd_ps(W0_11, v322, v324);
    const __m256 v327 = _mm256_add_ps(v299, v308);
    const __m256 v328 = _mm256_sub_ps(v299, v308);
    const __m256 v329 = SWAP(v328);
    const __m256 v330 = _mm256_fnmadd_ps(W0_12, v329, v327);
    const __m256 v331 = _mm256_fmadd_ps(W0_12, v327, v329);
    const __m256 v332 = _mm256_fmadd_ps(W0_13, v330, v290);
    const __m256 v333 = _mm256_fnmadd_ps(W0_14, v330, v290);
    const __m256 v334 = _mm256_fmadd_ps(W0_15, v331, v333);
    const __m256 v335 = _mm256_fnmadd_ps(W0_15, v331, v333);
    _mm256_storeu_ps((float *)y, v314);
    _mm256_storeu_ps((float *)(y + 80), v323);
    _mm256_storeu_ps((float *)(y + 160), v334);
    _mm256_storeu_ps((float *)(y + 240), v316);
    _mm256_storeu_ps((float *)(y + 320), v325);
    _mm256_storeu_ps((float *)(y + 400), v335);
    _mm256_storeu_ps((float *)(y + 480), v317);
    _mm256_storeu_ps((float *)(y + 560), v326);
    _mm256_storeu_ps((float *)(y + 640), v332);
    const __m256 v336 = _mm256_add_ps(v147, v69);
    const __m256 v337 = _mm256_sub_ps(v147, v69);
    const __m256 v338 = SWAP(v337);
    const __m256 v339 = _mm256_fnmadd_ps(W1_0, v338, v336);
    const __m256 v340 = _mm256_fmadd_ps(W1_0, v336, v338);
    const __m256 v341 = _mm256_fmadd_ps(W1_1, v339, v144);
    const __m256 v342 = _mm256_fnmadd_ps(W1_2, v339, v144);
    const __m256 v343 = _mm256_fmadd_ps(W1_3, v340, v342);
    const __m256 v344 = _mm256_fnmadd_ps(W1_3, v340, v342);
    const __m256 v345 = _mm256_add_ps(v220, v70);
    const __m256 v346 = _mm256_sub_ps(v220, v70);
    const __m256 v347 = SWAP(v346);
    const __m256 v348 = _mm256_fnmadd_ps(W1_0, v347, v345);
    const __m256 v349 = _mm256_fmadd_ps(W1_0, v345, v347);
    const __m256 v350 = _mm256_fmadd_ps(W1_1, v348, v145);
    const __m256 v351 = _mm256_fnmadd_ps(W1_2, v348, v145);
    const __m256 v352 = _mm256_fmadd_ps(W1_3, v349, v351);
    const __m256 v353 = _mm256_fnmadd_ps(W1_3, v349, v351);
    const __m256 v354 = _mm256_add_ps(v146, v68);
    const __m256 v355 = _mm256_sub_ps(v146, v68);
    const __m256 v356 = SWAP(v355);
    const __m256 v357 = _mm256_fnmadd_ps(W1_0, v356, v354);
    const __m256 v358 = _mm256_fmadd_ps(W1_0, v354, v356);
    const __m256 v359 = _mm256_fmadd_ps(W1_1, v357, v71);
    const __m256 v360 = _mm256_fnmadd_ps(W1_2, v357, v71);
    const __m256 v361 = _mm256_fmadd_ps(W1_3, v358, v360);
    const __m256 v362 = _mm256_fnmadd_ps(W1_3, v358, v360);
    const __m256 v363 = _mm256_add_ps(v350, v359);
    const __m256 v364 = _mm256_sub_ps(v350, v359);
    const __m256 v365 = SWAP(v364);
    const __m256 v366 = _mm256_fnmadd_ps(W1_4, v365, v363);
    const __m256 v367 = _mm256_fmadd_ps(W1_4, v363, v365);
    const __m256 v368 = _mm256_fmadd_ps(W1_5, v366, v341);
    const __m256 v369 = _mm256_fnmadd_ps(W1_6, v366, v341);
    const __m256 v370 = _mm256_fmadd_ps(W1_7, v367, v369);
    const __m256 v371 = _mm256_fnmadd_ps(W1_7, v367, v369);
    const __m256 v372 = _mm256_add_ps(v352, v361);
    const __m256 v373 = _mm256_sub_ps(v352, v361);
    const __m256 v374 = SWAP(v373);
    const __m256 v375 = _mm256_fnmadd_ps(W1_8, v374, v372);
    const __m256 v376 = _mm256_fmadd_ps(W1_8, v372, v374);
    const __m256 v377 = _mm256_fmadd_ps(W1_9, v375, v343);
    const __m256 v378 = _mm256_fnmadd_ps(W1_10, v375, v343);
    const __m256 v379 = _mm256_fmadd_ps(W1_11, v376, v378);
    const __m256 v380 = _mm256_fnmadd_ps(W1_11, v376, v378);
    const __m256 v381 = _mm256_add_ps(v353, v362);
    const __m256 v382 = _mm256_sub_ps(v353, v362);
    const __m256 v383 = SWAP(v382);
    const __m256 v384 = _mm256_fnmadd_ps(W1_12, v383, v381);
    const __m256 v385 = _mm256_fmadd_ps(W1_12, v381, v383);
    const __m256 v386 = _mm256_fmadd_ps(W1_13, v384, v344);
    const __m256 v387 = _mm256_fnmadd_ps(W1_14, v384, v344);
    const __m256 v388 = _mm256_fmadd_ps(W1_15, v385, v387);
    const __m256 v389 = _mm256_fnmadd_ps(W1_15, v385, v387);
    _mm256_storeu_ps((float *)(y + 32), v368);
    _mm256_storeu_ps((float *)(y + 112), v377);
    _mm256_storeu_ps((float *)(y + 192), v388);
    _mm256_storeu_ps((float *)(y + 272), v370);
    _mm256_storeu_ps((float *)(y + 352), v379);
    _mm256_storeu_ps((float *)(y + 432), v389);
    _mm256_storeu_ps((float *)(y + 512), v371);
    _mm256_storeu_ps((float *)(y + 592), v380);
    _mm256_storeu_ps((float *)(y + 672), v386);
    return 0;
}
