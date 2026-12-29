/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* fcp_whole_19_bwd_avx512_f32 - the transform of 19 points, whole.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   One backward complex DFT of 19 points, not normalized, from in to out, which may be one
 *   array. The values are interleaved, and the buffers need no alignment beyond that of a number.
 *   Every element of the input stands in all lanes of a vector. The elements j and N - j are
 *   added and subtracted first, and each lane adds up one result from them. The results 0 to 11
 *   take 3 vectors, and the results 12 to 18 are made of the two sums of the results 7 to 1, with
 *   the other sign of the second.
 *   The kernel has the parameters of a plan's executor, so that a plan calls it without anything
 *   in between. It does not read the first two.
 *
 * Figures, the whole transform
 *   register width         256 bits (ymm): 8 floats in a register, 32 registers
 *   arithmetic             77: 23 add/sub, 3 mul, 51 fused multiply-add, 0 sign flips
 *   shuffles               11
 *   loads / stores         0 / 5, and 19 broadcasts of a scalar
 *   values alive at once   24 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_fcp.exe --isa avx512_f32 --kernel fcp_whole_19_bwd_avx512_f32
 */
#include <immintrin.h>
#include <stddef.h>
/* shuffles, those within the 16-byte lanes in the forms that run on two ports */
#define SWAP(a) _mm256_castsi256_ps(_mm256_shuffle_epi32(_mm256_castps_si256(a), 0xB1))
#define THREE_BACK(a) _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(a), 0x6C))
#define FOUR_BACK(a) _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(a), 0x1B))
/* the value at p in all four places of the vector */
static inline __attribute__((always_inline)) __m256 every_lane(const char *p)
{
    return _mm256_castsi256_ps(_mm256_broadcastq_epi64(_mm_loadl_epi64((const __m128i *)p)));
}
static const __m256 K_cos1 = { 1.0f, 1.0f, 0.94581724f, 0.94581724f, 0.7891405f, 0.7891405f, 0.54694816f, 0.54694816f };
static const __m256 K_cos1_4 = { 0.24548549f, 0.24548549f, -0.082579345f, -0.082579345f, -0.40169542f, -0.40169542f, -0.67728157f, -0.67728157f };
static const __m256 K_cos1_8 = { -0.87947375f, -0.87947375f, -0.9863613f, -0.9863613f, -0.9863613f, -0.9863613f, -0.87947375f, -0.87947375f };
static const __m256 K_cos2 = { 1.0f, 1.0f, 0.7891405f, 0.7891405f, 0.24548549f, 0.24548549f, -0.40169542f, -0.40169542f };
static const __m256 K_cos2_4 = { -0.87947375f, -0.87947375f, -0.9863613f, -0.9863613f, -0.67728157f, -0.67728157f, -0.082579345f, -0.082579345f };
static const __m256 K_cos2_8 = { 0.54694816f, 0.54694816f, 0.94581724f, 0.94581724f, 0.94581724f, 0.94581724f, 0.54694816f, 0.54694816f };
static const __m256 K_cos3 = { 1.0f, 1.0f, 0.54694816f, 0.54694816f, -0.40169542f, -0.40169542f, -0.9863613f, -0.9863613f };
static const __m256 K_cos3_4 = { -0.67728157f, -0.67728157f, 0.24548549f, 0.24548549f, 0.94581724f, 0.94581724f, 0.7891405f, 0.7891405f };
static const __m256 K_cos3_8 = { -0.082579345f, -0.082579345f, -0.87947375f, -0.87947375f, -0.87947375f, -0.87947375f, -0.082579345f, -0.082579345f };
static const __m256 K_cos4 = { 1.0f, 1.0f, 0.24548549f, 0.24548549f, -0.87947375f, -0.87947375f, -0.67728157f, -0.67728157f };
static const __m256 K_cos4_4 = { 0.54694816f, 0.54694816f, 0.94581724f, 0.94581724f, -0.082579345f, -0.082579345f, -0.9863613f, -0.9863613f };
static const __m256 K_cos4_8 = { -0.40169542f, -0.40169542f, 0.7891405f, 0.7891405f, 0.7891405f, 0.7891405f, -0.40169542f, -0.40169542f };
static const __m256 K_cos5 = { 1.0f, 1.0f, -0.082579345f, -0.082579345f, -0.9863613f, -0.9863613f, 0.24548549f, 0.24548549f };
static const __m256 K_cos5_4 = { 0.94581724f, 0.94581724f, -0.40169542f, -0.40169542f, -0.87947375f, -0.87947375f, 0.54694816f, 0.54694816f };
static const __m256 K_cos5_8 = { 0.7891405f, 0.7891405f, -0.67728157f, -0.67728157f, -0.67728157f, -0.67728157f, 0.7891405f, 0.7891405f };
static const __m256 K_cos6 = { 1.0f, 1.0f, -0.40169542f, -0.40169542f, -0.67728157f, -0.67728157f, 0.94581724f, 0.94581724f };
static const __m256 K_cos6_4 = { -0.082579345f, -0.082579345f, -0.87947375f, -0.87947375f, 0.7891405f, 0.7891405f, 0.24548549f, 0.24548549f };
static const __m256 K_cos6_8 = { -0.9863613f, -0.9863613f, 0.54694816f, 0.54694816f, 0.54694816f, 0.54694816f, -0.9863613f, -0.9863613f };
static const __m256 K_cos7 = { 1.0f, 1.0f, -0.67728157f, -0.67728157f, -0.082579345f, -0.082579345f, 0.7891405f, 0.7891405f };
static const __m256 K_cos7_4 = { -0.9863613f, -0.9863613f, 0.54694816f, 0.54694816f, 0.24548549f, 0.24548549f, -0.87947375f, -0.87947375f };
static const __m256 K_cos7_8 = { 0.94581724f, 0.94581724f, -0.40169542f, -0.40169542f, -0.40169542f, -0.40169542f, 0.94581724f, 0.94581724f };
static const __m256 K_cos8 = { 1.0f, 1.0f, -0.87947375f, -0.87947375f, 0.54694816f, 0.54694816f, -0.082579345f, -0.082579345f };
static const __m256 K_cos8_4 = { -0.40169542f, -0.40169542f, 0.7891405f, 0.7891405f, -0.9863613f, -0.9863613f, 0.94581724f, 0.94581724f };
static const __m256 K_cos8_8 = { -0.67728157f, -0.67728157f, 0.24548549f, 0.24548549f, 0.24548549f, 0.24548549f, -0.67728157f, -0.67728157f };
static const __m256 K_cos9 = { 1.0f, 1.0f, -0.9863613f, -0.9863613f, 0.94581724f, 0.94581724f, -0.87947375f, -0.87947375f };
static const __m256 K_cos9_4 = { 0.7891405f, 0.7891405f, -0.67728157f, -0.67728157f, 0.54694816f, 0.54694816f, -0.40169542f, -0.40169542f };
static const __m256 K_cos9_8 = { 0.24548549f, 0.24548549f, -0.082579345f, -0.082579345f, -0.082579345f, -0.082579345f, 0.24548549f, 0.24548549f };
static const __m256 K_sin1 = { 0.0f, 0.0f, -0.32469947f, 0.32469947f, -0.6142127f, 0.6142127f, -0.8371665f, 0.8371665f };
static const __m256 K_sin1_4 = { -0.9694003f, 0.9694003f, -0.9965845f, 0.9965845f, -0.91577333f, 0.91577333f, -0.7357239f, 0.7357239f };
static const __m256 K_sin1_8 = { -0.47594739f, 0.47594739f, -0.16459459f, 0.16459459f, 0.16459459f, -0.16459459f, 0.47594739f, -0.47594739f };
static const __m256 K_sin2 = { 0.0f, 0.0f, -0.6142127f, 0.6142127f, -0.9694003f, 0.9694003f, -0.91577333f, 0.91577333f };
static const __m256 K_sin2_4 = { -0.47594739f, 0.47594739f, 0.16459459f, -0.16459459f, 0.7357239f, -0.7357239f, 0.9965845f, -0.9965845f };
static const __m256 K_sin2_8 = { 0.8371665f, -0.8371665f, 0.32469947f, -0.32469947f, -0.32469947f, 0.32469947f, -0.8371665f, 0.8371665f };
static const __m256 K_sin3 = { 0.0f, 0.0f, -0.8371665f, 0.8371665f, -0.91577333f, 0.91577333f, -0.16459459f, 0.16459459f };
static const __m256 K_sin3_4 = { 0.7357239f, -0.7357239f, 0.9694003f, -0.9694003f, 0.32469947f, -0.32469947f, -0.6142127f, 0.6142127f };
static const __m256 K_sin3_8 = { -0.9965845f, 0.9965845f, -0.47594739f, 0.47594739f, 0.47594739f, -0.47594739f, 0.9965845f, -0.9965845f };
static const __m256 K_sin4 = { 0.0f, 0.0f, -0.9694003f, 0.9694003f, -0.47594739f, 0.47594739f, 0.7357239f, -0.7357239f };
static const __m256 K_sin4_4 = { 0.8371665f, -0.8371665f, -0.32469947f, 0.32469947f, -0.9965845f, 0.9965845f, -0.16459459f, 0.16459459f };
static const __m256 K_sin4_8 = { 0.91577333f, -0.91577333f, 0.6142127f, -0.6142127f, -0.6142127f, 0.6142127f, -0.91577333f, 0.91577333f };
static const __m256 K_sin5 = { 0.0f, 0.0f, -0.9965845f, 0.9965845f, 0.16459459f, -0.16459459f, 0.9694003f, -0.9694003f };
static const __m256 K_sin5_4 = { -0.32469947f, 0.32469947f, -0.91577333f, 0.91577333f, 0.47594739f, -0.47594739f, 0.8371665f, -0.8371665f };
static const __m256 K_sin5_8 = { -0.6142127f, 0.6142127f, -0.7357239f, 0.7357239f, 0.7357239f, -0.7357239f, 0.6142127f, -0.6142127f };
static const __m256 K_sin6 = { 0.0f, 0.0f, -0.91577333f, 0.91577333f, 0.7357239f, -0.7357239f, 0.32469947f, -0.32469947f };
static const __m256 K_sin6_4 = { -0.9965845f, 0.9965845f, 0.47594739f, -0.47594739f, 0.6142127f, -0.6142127f, -0.9694003f, 0.9694003f };
static const __m256 K_sin6_8 = { 0.16459459f, -0.16459459f, 0.8371665f, -0.8371665f, -0.8371665f, 0.8371665f, -0.16459459f, 0.16459459f };
static const __m256 K_sin7 = { 0.0f, 0.0f, -0.7357239f, 0.7357239f, 0.9965845f, -0.9965845f, -0.6142127f, 0.6142127f };
static const __m256 K_sin7_4 = { -0.16459459f, 0.16459459f, 0.8371665f, -0.8371665f, -0.9694003f, 0.9694003f, 0.47594739f, -0.47594739f };
static const __m256 K_sin7_8 = { 0.32469947f, -0.32469947f, -0.91577333f, 0.91577333f, 0.91577333f, -0.91577333f, -0.32469947f, 0.32469947f };
static const __m256 K_sin8 = { 0.0f, 0.0f, -0.47594739f, 0.47594739f, 0.8371665f, -0.8371665f, -0.9965845f, 0.9965845f };
static const __m256 K_sin8_4 = { 0.91577333f, -0.91577333f, -0.6142127f, 0.6142127f, 0.16459459f, -0.16459459f, 0.32469947f, -0.32469947f };
static const __m256 K_sin8_8 = { -0.7357239f, 0.7357239f, 0.9694003f, -0.9694003f, -0.9694003f, 0.9694003f, 0.7357239f, -0.7357239f };
static const __m256 K_sin9 = { 0.0f, 0.0f, -0.16459459f, 0.16459459f, 0.32469947f, -0.32469947f, -0.47594739f, 0.47594739f };
static const __m256 K_sin9_4 = { 0.6142127f, -0.6142127f, -0.7357239f, 0.7357239f, 0.8371665f, -0.8371665f, -0.91577333f, 0.91577333f };
static const __m256 K_sin9_8 = { 0.9694003f, -0.9694003f, -0.9965845f, 0.9965845f, 0.9965845f, -0.9965845f, -0.9694003f, 0.9694003f };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
int fcp_whole_19_bwd_avx512_f32(const void *plan, int dir, const float *in, float *out)
{
    const char *const x = (const char *)in;
    char *const y = (char *)out;
    (void)plan;
    (void)dir;
    const __m256 v1 = every_lane(x + 8);
    const __m256 v2 = every_lane(x + 144);
    const __m256 v3 = _mm256_add_ps(v1, v2);
    const __m256 v4 = _mm256_sub_ps(v1, v2);
    const __m256 v5 = SWAP(v4);
    const __m256 v6 = every_lane(x + 16);
    const __m256 v7 = every_lane(x + 136);
    const __m256 v8 = _mm256_add_ps(v6, v7);
    const __m256 v9 = _mm256_sub_ps(v6, v7);
    const __m256 v10 = SWAP(v9);
    const __m256 v11 = every_lane(x + 24);
    const __m256 v12 = every_lane(x + 128);
    const __m256 v13 = _mm256_add_ps(v11, v12);
    const __m256 v14 = _mm256_sub_ps(v11, v12);
    const __m256 v15 = SWAP(v14);
    const __m256 v16 = every_lane(x + 32);
    const __m256 v17 = every_lane(x + 120);
    const __m256 v18 = _mm256_add_ps(v16, v17);
    const __m256 v19 = _mm256_sub_ps(v16, v17);
    const __m256 v20 = SWAP(v19);
    const __m256 v21 = every_lane(x + 40);
    const __m256 v22 = every_lane(x + 112);
    const __m256 v23 = _mm256_add_ps(v21, v22);
    const __m256 v24 = _mm256_sub_ps(v21, v22);
    const __m256 v25 = SWAP(v24);
    const __m256 v26 = every_lane(x + 48);
    const __m256 v27 = every_lane(x + 104);
    const __m256 v28 = _mm256_add_ps(v26, v27);
    const __m256 v29 = _mm256_sub_ps(v26, v27);
    const __m256 v30 = SWAP(v29);
    const __m256 v31 = every_lane(x + 56);
    const __m256 v32 = every_lane(x + 96);
    const __m256 v33 = _mm256_add_ps(v31, v32);
    const __m256 v34 = _mm256_sub_ps(v31, v32);
    const __m256 v35 = SWAP(v34);
    const __m256 v36 = every_lane(x + 64);
    const __m256 v37 = every_lane(x + 88);
    const __m256 v38 = _mm256_add_ps(v36, v37);
    const __m256 v39 = _mm256_sub_ps(v36, v37);
    const __m256 v40 = SWAP(v39);
    const __m256 v41 = every_lane(x + 72);
    const __m256 v42 = every_lane(x + 80);
    const __m256 v43 = _mm256_add_ps(v41, v42);
    const __m256 v44 = _mm256_sub_ps(v41, v42);
    const __m256 v45 = SWAP(v44);
    const __m256 v0 = every_lane(x);
    const __m256 v46 = _mm256_fmadd_ps(K_cos1, v3, v0);
    const __m256 v47 = _mm256_fmadd_ps(K_cos2, v8, v46);
    const __m256 v48 = _mm256_fmadd_ps(K_cos3, v13, v47);
    const __m256 v49 = _mm256_fmadd_ps(K_cos4, v18, v48);
    const __m256 v50 = _mm256_fmadd_ps(K_cos5, v23, v49);
    const __m256 v51 = _mm256_fmadd_ps(K_cos6, v28, v50);
    const __m256 v52 = _mm256_fmadd_ps(K_cos7, v33, v51);
    const __m256 v53 = _mm256_fmadd_ps(K_cos8, v38, v52);
    const __m256 v54 = _mm256_fmadd_ps(K_cos9, v43, v53);
    const __m256 v55 = _mm256_mul_ps(K_sin1, v5);
    const __m256 v56 = _mm256_fmadd_ps(K_sin2, v10, v55);
    const __m256 v57 = _mm256_fmadd_ps(K_sin3, v15, v56);
    const __m256 v58 = _mm256_fmadd_ps(K_sin4, v20, v57);
    const __m256 v59 = _mm256_fmadd_ps(K_sin5, v25, v58);
    const __m256 v60 = _mm256_fmadd_ps(K_sin6, v30, v59);
    const __m256 v61 = _mm256_fmadd_ps(K_sin7, v35, v60);
    const __m256 v62 = _mm256_fmadd_ps(K_sin8, v40, v61);
    const __m256 v63 = _mm256_fmadd_ps(K_sin9, v45, v62);
    const __m256 v64 = _mm256_sub_ps(v54, v63);
    const __m256 v65 = _mm256_add_ps(v54, v63);
    const __m256 v66 = _mm256_fmadd_ps(K_cos1_4, v3, v0);
    const __m256 v67 = _mm256_fmadd_ps(K_cos2_4, v8, v66);
    const __m256 v68 = _mm256_fmadd_ps(K_cos3_4, v13, v67);
    const __m256 v69 = _mm256_fmadd_ps(K_cos4_4, v18, v68);
    const __m256 v70 = _mm256_fmadd_ps(K_cos5_4, v23, v69);
    const __m256 v71 = _mm256_fmadd_ps(K_cos6_4, v28, v70);
    const __m256 v72 = _mm256_fmadd_ps(K_cos7_4, v33, v71);
    const __m256 v73 = _mm256_fmadd_ps(K_cos8_4, v38, v72);
    const __m256 v74 = _mm256_fmadd_ps(K_cos9_4, v43, v73);
    const __m256 v75 = _mm256_mul_ps(K_sin1_4, v5);
    const __m256 v76 = _mm256_fmadd_ps(K_sin2_4, v10, v75);
    const __m256 v77 = _mm256_fmadd_ps(K_sin3_4, v15, v76);
    const __m256 v78 = _mm256_fmadd_ps(K_sin4_4, v20, v77);
    const __m256 v79 = _mm256_fmadd_ps(K_sin5_4, v25, v78);
    const __m256 v80 = _mm256_fmadd_ps(K_sin6_4, v30, v79);
    const __m256 v81 = _mm256_fmadd_ps(K_sin7_4, v35, v80);
    const __m256 v82 = _mm256_fmadd_ps(K_sin8_4, v40, v81);
    const __m256 v83 = _mm256_fmadd_ps(K_sin9_4, v45, v82);
    const __m256 v84 = _mm256_sub_ps(v74, v83);
    const __m256 v85 = _mm256_add_ps(v74, v83);
    const __m256 v86 = _mm256_fmadd_ps(K_cos1_8, v3, v0);
    const __m256 v87 = _mm256_fmadd_ps(K_cos2_8, v8, v86);
    const __m256 v88 = _mm256_fmadd_ps(K_cos3_8, v13, v87);
    const __m256 v89 = _mm256_fmadd_ps(K_cos4_8, v18, v88);
    const __m256 v90 = _mm256_fmadd_ps(K_cos5_8, v23, v89);
    const __m256 v91 = _mm256_fmadd_ps(K_cos6_8, v28, v90);
    const __m256 v92 = _mm256_fmadd_ps(K_cos7_8, v33, v91);
    const __m256 v93 = _mm256_fmadd_ps(K_cos8_8, v38, v92);
    const __m256 v94 = _mm256_fmadd_ps(K_cos9_8, v43, v93);
    const __m256 v95 = _mm256_mul_ps(K_sin1_8, v5);
    const __m256 v96 = _mm256_fmadd_ps(K_sin2_8, v10, v95);
    const __m256 v97 = _mm256_fmadd_ps(K_sin3_8, v15, v96);
    const __m256 v98 = _mm256_fmadd_ps(K_sin4_8, v20, v97);
    const __m256 v99 = _mm256_fmadd_ps(K_sin5_8, v25, v98);
    const __m256 v100 = _mm256_fmadd_ps(K_sin6_8, v30, v99);
    const __m256 v101 = _mm256_fmadd_ps(K_sin7_8, v35, v100);
    const __m256 v102 = _mm256_fmadd_ps(K_sin8_8, v40, v101);
    const __m256 v103 = _mm256_fmadd_ps(K_sin9_8, v45, v102);
    const __m256 v105 = _mm256_add_ps(v94, v103);
    const __m256 v106 = THREE_BACK(v64);
    _mm256_storeu_ps((float *)(y + 120), v106);
    const __m256 v107 = FOUR_BACK(v84);
    _mm256_storeu_ps((float *)(y + 96), v107);
    _mm256_storeu_ps((float *)y, v65);
    _mm256_storeu_ps((float *)(y + 32), v85);
    _mm256_storeu_ps((float *)(y + 64), v105);
    return 0;
}
