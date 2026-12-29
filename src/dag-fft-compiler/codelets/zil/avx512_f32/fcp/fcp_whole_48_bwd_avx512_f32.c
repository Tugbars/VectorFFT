/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* fcp_whole_48_bwd_avx512_f32 - the transform of 48 points, whole.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   One backward complex DFT of 48 points, not normalized, from in to out, which may be one
 *   array. The values are interleaved, and the buffers need no alignment beyond that of a number.
 *   The transform is one of 12 x 4 points: transforms of 12 points over the 4 columns, then
 *   butterflies of radix 4 under the twiddles of 4 rows, or of the rows that are left. The
 *   columns are taken in signed digits, so the legs j and -j of these butterflies have conjugate
 *   twiddles, and the constants hold the products of the twiddles and the butterfly.
 *   The kernel has the parameters of a plan's executor, so that a plan calls it without anything
 *   in between. It does not read the first two.
 *
 * Figures, the whole transform
 *   register width         256 bits (ymm): 8 floats in a register, 32 registers
 *   arithmetic             81: 36 add/sub, 0 mul, 45 fused multiply-add, 0 sign flips
 *   shuffles               37
 *   loads / stores         12 / 12
 *   values alive at once   14 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_fcp.exe --isa avx512_f32 --kernel fcp_whole_48_bwd_avx512_f32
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
/* 4 values of a cyclic array: the 2 at last, which are its last ones, and its first 2 */
static inline __attribute__((always_inline)) __m256 wrapped_2(const char *last, const char *start)
{
    return _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps((const float *)last)),
                                _mm_loadu_ps((const float *)start), 1);
}
static const __m256 K_half = { 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f };
static const __m256 K_sin_3 = { -0.8660254f, 0.8660254f, -0.8660254f, 0.8660254f, -0.8660254f, 0.8660254f, -0.8660254f, 0.8660254f };
static const __m256 K_turn = { -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f };
static const __m256 W0_0 = { 0.0f, 0.0f, -0.2679492f, 0.2679492f, -0.57735027f, 0.57735027f, -1.0f, 1.0f };
static const __m256 W0_1 = { 1.0f, 1.0f, 0.9659258f, 0.9659258f, 0.8660254f, 0.8660254f, 0.70710678f, 0.70710678f };
static const __m256 W0_2 = { 0.0f, 0.0f, 0.1316525f, -0.1316525f, 0.2679492f, -0.2679492f, 0.41421356f, -0.41421356f };
static const __m256 W0_3 = { 1.0f, 1.0f, 0.9914449f, 0.9914449f, 0.9659258f, 0.9659258f, 0.9238795f, 0.9238795f };
static const __m256 W0_4 = { -1.0f, 1.0f, -0.9914449f, 0.9914449f, -0.9659258f, 0.9659258f, -0.9238795f, 0.9238795f };
static const __m256 W1_0 = { -1.7320508f, 1.7320508f, -3.732051f, 3.732051f, -1.0737418e+09f, 1.0737418e+09f, 3.732051f, -3.732051f };
static const __m256 W1_1 = { 0.5f, 0.5f, 0.25881905f, 0.25881905f, 9.313226e-10f, 9.313226e-10f, -0.25881905f, -0.25881905f };
static const __m256 W1_2 = { 0.57735027f, -0.57735027f, 0.767327f, -0.767327f, 1.0f, -1.0f, 1.3032254f, -1.3032254f };
static const __m256 W1_3 = { 0.8660254f, 0.8660254f, 0.7933533f, 0.7933533f, 0.70710678f, 0.70710678f, 0.6087614f, 0.6087614f };
static const __m256 W1_4 = { -0.8660254f, 0.8660254f, -0.7933533f, 0.7933533f, -0.70710678f, 0.70710678f, -0.6087614f, 0.6087614f };
static const __m256 W2_0 = { 1.7320508f, -1.7320508f, 1.0f, -1.0f, 0.57735027f, -0.57735027f, 0.2679492f, -0.2679492f };
static const __m256 W2_1 = { -0.5f, -0.5f, -0.70710678f, -0.70710678f, -0.8660254f, -0.8660254f, -0.9659258f, -0.9659258f };
static const __m256 W2_2 = { 1.7320508f, -1.7320508f, 2.4142136f, -2.4142136f, 3.732051f, -3.732051f, 7.595754f, -7.595754f };
static const __m256 W2_3 = { 0.5f, 0.5f, 0.38268343f, 0.38268343f, 0.25881905f, 0.25881905f, 0.13052619f, 0.13052619f };
static const __m256 W2_4 = { -0.5f, 0.5f, -0.38268343f, 0.38268343f, -0.25881905f, 0.25881905f, -0.13052619f, 0.13052619f };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
int fcp_whole_48_bwd_avx512_f32(const void *plan, int dir, const float *in, float *out)
{
    const char *const x = (const char *)in;
    char *const y = (char *)out;
    (void)plan;
    (void)dir;
    const __m256 v0 = wrapped_2(x + 368, x);
    const __m256 v1 = _mm256_loadu_ps((const float *)(x + 176));
    const __m256 v2 = _mm256_add_ps(v0, v1);
    const __m256 v3 = _mm256_sub_ps(v0, v1);
    const __m256 v4 = _mm256_loadu_ps((const float *)(x + 80));
    const __m256 v5 = _mm256_loadu_ps((const float *)(x + 272));
    const __m256 v6 = _mm256_add_ps(v4, v5);
    const __m256 v7 = _mm256_sub_ps(v4, v5);
    const __m256 v8 = SWAP(v7);
    const __m256 v9 = _mm256_add_ps(v2, v6);
    const __m256 v10 = _mm256_sub_ps(v2, v6);
    const __m256 v11 = _mm256_fmadd_ps(K_turn, v8, v3);
    const __m256 v12 = _mm256_fnmadd_ps(K_turn, v8, v3);
    const __m256 v13 = _mm256_loadu_ps((const float *)(x + 112));
    const __m256 v14 = _mm256_loadu_ps((const float *)(x + 304));
    const __m256 v15 = _mm256_add_ps(v13, v14);
    const __m256 v16 = _mm256_sub_ps(v13, v14);
    const __m256 v17 = _mm256_loadu_ps((const float *)(x + 208));
    const __m256 v18 = _mm256_loadu_ps((const float *)(x + 16));
    const __m256 v19 = _mm256_add_ps(v17, v18);
    const __m256 v20 = _mm256_sub_ps(v17, v18);
    const __m256 v21 = SWAP(v20);
    const __m256 v22 = _mm256_add_ps(v15, v19);
    const __m256 v23 = _mm256_sub_ps(v15, v19);
    const __m256 v24 = _mm256_fmadd_ps(K_turn, v21, v16);
    const __m256 v25 = _mm256_fnmadd_ps(K_turn, v21, v16);
    const __m256 v26 = _mm256_loadu_ps((const float *)(x + 240));
    const __m256 v27 = _mm256_loadu_ps((const float *)(x + 48));
    const __m256 v28 = _mm256_add_ps(v26, v27);
    const __m256 v29 = _mm256_sub_ps(v26, v27);
    const __m256 v30 = _mm256_loadu_ps((const float *)(x + 336));
    const __m256 v31 = _mm256_loadu_ps((const float *)(x + 144));
    const __m256 v32 = _mm256_add_ps(v30, v31);
    const __m256 v33 = _mm256_sub_ps(v30, v31);
    const __m256 v34 = SWAP(v33);
    const __m256 v35 = _mm256_add_ps(v28, v32);
    const __m256 v36 = _mm256_sub_ps(v28, v32);
    const __m256 v37 = _mm256_fmadd_ps(K_turn, v34, v29);
    const __m256 v38 = _mm256_fnmadd_ps(K_turn, v34, v29);
    const __m256 v39 = _mm256_add_ps(v22, v35);
    const __m256 v40 = _mm256_sub_ps(v22, v35);
    const __m256 v41 = SWAP(v40);
    const __m256 v42 = _mm256_add_ps(v9, v39);
    const __m256 v43 = _mm256_fnmadd_ps(K_half, v39, v9);
    const __m256 v44 = _mm256_fmadd_ps(K_sin_3, v41, v43);
    const __m256 v45 = _mm256_fnmadd_ps(K_sin_3, v41, v43);
    const __m256 v46 = _mm256_add_ps(v24, v37);
    const __m256 v47 = _mm256_sub_ps(v24, v37);
    const __m256 v48 = SWAP(v47);
    const __m256 v49 = _mm256_add_ps(v11, v46);
    const __m256 v50 = _mm256_fnmadd_ps(K_half, v46, v11);
    const __m256 v51 = _mm256_fmadd_ps(K_sin_3, v48, v50);
    const __m256 v52 = _mm256_fnmadd_ps(K_sin_3, v48, v50);
    const __m256 v53 = _mm256_add_ps(v23, v36);
    const __m256 v54 = _mm256_sub_ps(v23, v36);
    const __m256 v55 = SWAP(v54);
    const __m256 v56 = _mm256_add_ps(v10, v53);
    const __m256 v57 = _mm256_fnmadd_ps(K_half, v53, v10);
    const __m256 v58 = _mm256_fmadd_ps(K_sin_3, v55, v57);
    const __m256 v59 = _mm256_fnmadd_ps(K_sin_3, v55, v57);
    const __m256 v60 = _mm256_add_ps(v25, v38);
    const __m256 v61 = _mm256_sub_ps(v25, v38);
    const __m256 v62 = SWAP(v61);
    const __m256 v63 = _mm256_add_ps(v12, v60);
    const __m256 v64 = _mm256_fnmadd_ps(K_half, v60, v12);
    const __m256 v65 = _mm256_fmadd_ps(K_sin_3, v62, v64);
    const __m256 v66 = _mm256_fnmadd_ps(K_sin_3, v62, v64);
    const __m256 v67 = PAIRLO(v42, v51);
    const __m256 v68 = PAIRHI(v42, v51);
    const __m256 v69 = PAIRLO(v59, v63);
    const __m256 v70 = PAIRHI(v59, v63);
    const __m256 v71 = LANES_LOW(v67, v69);
    const __m256 v72 = LANES_LOW(v68, v70);
    const __m256 v73 = LANES_HIGH(v67, v69);
    const __m256 v74 = LANES_HIGH(v68, v70);
    const __m256 v75 = PAIRLO(v44, v52);
    const __m256 v76 = PAIRHI(v44, v52);
    const __m256 v77 = PAIRLO(v56, v65);
    const __m256 v78 = PAIRHI(v56, v65);
    const __m256 v79 = LANES_LOW(v75, v77);
    const __m256 v80 = LANES_LOW(v76, v78);
    const __m256 v81 = LANES_HIGH(v75, v77);
    const __m256 v82 = LANES_HIGH(v76, v78);
    const __m256 v83 = PAIRLO(v45, v49);
    const __m256 v84 = PAIRHI(v45, v49);
    const __m256 v85 = PAIRLO(v58, v66);
    const __m256 v86 = PAIRHI(v58, v66);
    const __m256 v87 = LANES_LOW(v83, v85);
    const __m256 v88 = LANES_LOW(v84, v86);
    const __m256 v89 = LANES_HIGH(v83, v85);
    const __m256 v90 = LANES_HIGH(v84, v86);
    const __m256 v91 = SWAP(v71);
    const __m256 v92 = _mm256_fnmadd_ps(W0_0, v91, v71);
    const __m256 v93 = _mm256_fnmadd_ps(W0_1, v92, v73);
    const __m256 v94 = _mm256_fmadd_ps(W0_1, v92, v73);
    const __m256 v95 = _mm256_add_ps(v74, v72);
    const __m256 v96 = _mm256_sub_ps(v74, v72);
    const __m256 v97 = SWAP(v96);
    const __m256 v98 = _mm256_fnmadd_ps(W0_2, v97, v95);
    const __m256 v99 = _mm256_fmadd_ps(W0_2, v95, v97);
    const __m256 v100 = _mm256_fnmadd_ps(W0_3, v98, v94);
    const __m256 v101 = _mm256_fmadd_ps(W0_3, v98, v94);
    const __m256 v102 = _mm256_fmadd_ps(W0_4, v99, v93);
    const __m256 v103 = _mm256_fnmadd_ps(W0_4, v99, v93);
    _mm256_storeu_ps((float *)y, v101);
    _mm256_storeu_ps((float *)(y + 96), v102);
    _mm256_storeu_ps((float *)(y + 192), v100);
    _mm256_storeu_ps((float *)(y + 288), v103);
    const __m256 v104 = SWAP(v79);
    const __m256 v105 = _mm256_fnmadd_ps(W1_0, v104, v79);
    const __m256 v106 = _mm256_fnmadd_ps(W1_1, v105, v81);
    const __m256 v107 = _mm256_fmadd_ps(W1_1, v105, v81);
    const __m256 v108 = _mm256_add_ps(v82, v80);
    const __m256 v109 = _mm256_sub_ps(v82, v80);
    const __m256 v110 = SWAP(v109);
    const __m256 v111 = _mm256_fnmadd_ps(W1_2, v110, v108);
    const __m256 v112 = _mm256_fmadd_ps(W1_2, v108, v110);
    const __m256 v113 = _mm256_fnmadd_ps(W1_3, v111, v107);
    const __m256 v114 = _mm256_fmadd_ps(W1_3, v111, v107);
    const __m256 v115 = _mm256_fmadd_ps(W1_4, v112, v106);
    const __m256 v116 = _mm256_fnmadd_ps(W1_4, v112, v106);
    _mm256_storeu_ps((float *)(y + 32), v114);
    _mm256_storeu_ps((float *)(y + 128), v115);
    _mm256_storeu_ps((float *)(y + 224), v113);
    _mm256_storeu_ps((float *)(y + 320), v116);
    const __m256 v117 = SWAP(v87);
    const __m256 v118 = _mm256_fnmadd_ps(W2_0, v117, v87);
    const __m256 v119 = _mm256_fnmadd_ps(W2_1, v118, v89);
    const __m256 v120 = _mm256_fmadd_ps(W2_1, v118, v89);
    const __m256 v121 = _mm256_add_ps(v90, v88);
    const __m256 v122 = _mm256_sub_ps(v90, v88);
    const __m256 v123 = SWAP(v122);
    const __m256 v124 = _mm256_fnmadd_ps(W2_2, v123, v121);
    const __m256 v125 = _mm256_fmadd_ps(W2_2, v121, v123);
    const __m256 v126 = _mm256_fnmadd_ps(W2_3, v124, v120);
    const __m256 v127 = _mm256_fmadd_ps(W2_3, v124, v120);
    const __m256 v128 = _mm256_fmadd_ps(W2_4, v125, v119);
    const __m256 v129 = _mm256_fnmadd_ps(W2_4, v125, v119);
    _mm256_storeu_ps((float *)(y + 64), v127);
    _mm256_storeu_ps((float *)(y + 160), v128);
    _mm256_storeu_ps((float *)(y + 256), v126);
    _mm256_storeu_ps((float *)(y + 352), v129);
    return 0;
}
