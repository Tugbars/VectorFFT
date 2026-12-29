/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* fcp_whole_36_bwd_avx512_f32 - the transform of 36 points, whole.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   One backward complex DFT of 36 points, not normalized, from in to out, which may be one
 *   array. The values are interleaved, and the buffers need no alignment beyond that of a number.
 *   The transform is one of 12 x 3 points: transforms of 12 points over the 3 columns, then
 *   butterflies of radix 3 under the twiddles of 4 rows, or of the rows that are left. The
 *   columns are taken in signed digits, so the legs j and -j of these butterflies have conjugate
 *   twiddles, and the constants hold the products of the twiddles and the butterfly.
 *   The kernel has the parameters of a plan's executor, so that a plan calls it without anything
 *   in between. It does not read the first two.
 *
 * Figures, the whole transform
 *   register width         256 bits (ymm): 8 floats in a register, 32 registers
 *   arithmetic             72: 36 add/sub, 0 mul, 36 fused multiply-add, 0 sign flips
 *   shuffles               31
 *   loads / stores         12 / 9
 *   values alive at once   13 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_fcp.exe --isa avx512_f32 --kernel fcp_whole_36_bwd_avx512_f32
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
static const __m256 W0_0 = { 0.0f, 0.0f, 0.17632698f, -0.17632698f, 0.36397023f, -0.36397023f, 0.57735027f, -0.57735027f };
static const __m256 W0_1 = { 1.0f, 1.0f, 0.98480775f, 0.98480775f, 0.9396926f, 0.9396926f, 0.8660254f, 0.8660254f };
static const __m256 W0_2 = { 0.5f, 0.5f, 0.492403877f, 0.492403877f, 0.4698463f, 0.4698463f, 0.4330127f, 0.4330127f };
static const __m256 W0_3 = { -0.8660254f, 0.8660254f, -0.85286853f, 0.85286853f, -0.81379768f, 0.81379768f, -0.75f, 0.75f };
static const __m256 W1_0 = { 0.83909963f, -0.83909963f, 1.1917536f, -1.1917536f, 1.7320508f, -1.7320508f, 2.74747742f, -2.74747742f };
static const __m256 W1_1 = { 0.76604444f, 0.76604444f, 0.64278761f, 0.64278761f, 0.5f, 0.5f, 0.34202014f, 0.34202014f };
static const __m256 W1_2 = { 0.38302222f, 0.38302222f, 0.321393805f, 0.321393805f, 0.25f, 0.25f, 0.17101007f, 0.17101007f };
static const __m256 W1_3 = { -0.66341395f, 0.66341395f, -0.5566704f, 0.5566704f, -0.4330127f, 0.4330127f, -0.29619813f, 0.29619813f };
static const __m256 W2_0 = { 5.671282f, -5.671282f, 1.0737418e+09f, -1.0737418e+09f, -5.671282f, 5.671282f, -2.74747742f, 2.74747742f };
static const __m256 W2_1 = { 0.17364818f, 0.17364818f, 9.313226e-10f, 9.313226e-10f, -0.17364818f, -0.17364818f, -0.34202014f, -0.34202014f };
static const __m256 W2_2 = { 0.08682409f, 0.08682409f, 4.656613e-10f, 4.656613e-10f, -0.08682409f, -0.08682409f, -0.17101007f, -0.17101007f };
static const __m256 W2_3 = { -0.15038373f, 0.15038373f, -8.06549e-10f, 8.06549e-10f, 0.15038373f, -0.15038373f, 0.29619813f, -0.29619813f };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
int fcp_whole_36_bwd_avx512_f32(const void *plan, int dir, const float *in, float *out)
{
    const char *const x = (const char *)in;
    char *const y = (char *)out;
    (void)plan;
    (void)dir;
    const __m256 v0 = wrapped_2(x + 272, x);
    const __m256 v1 = _mm256_loadu_ps((const float *)(x + 128));
    const __m256 v2 = _mm256_add_ps(v0, v1);
    const __m256 v3 = _mm256_sub_ps(v0, v1);
    const __m256 v4 = _mm256_loadu_ps((const float *)(x + 56));
    const __m256 v5 = _mm256_loadu_ps((const float *)(x + 200));
    const __m256 v6 = _mm256_add_ps(v4, v5);
    const __m256 v7 = _mm256_sub_ps(v4, v5);
    const __m256 v8 = SWAP(v7);
    const __m256 v9 = _mm256_add_ps(v2, v6);
    const __m256 v10 = _mm256_sub_ps(v2, v6);
    const __m256 v11 = _mm256_fmadd_ps(K_turn, v8, v3);
    const __m256 v12 = _mm256_fnmadd_ps(K_turn, v8, v3);
    const __m256 v13 = _mm256_loadu_ps((const float *)(x + 80));
    const __m256 v14 = _mm256_loadu_ps((const float *)(x + 224));
    const __m256 v15 = _mm256_add_ps(v13, v14);
    const __m256 v16 = _mm256_sub_ps(v13, v14);
    const __m256 v17 = _mm256_loadu_ps((const float *)(x + 152));
    const __m256 v18 = _mm256_loadu_ps((const float *)(x + 8));
    const __m256 v19 = _mm256_add_ps(v17, v18);
    const __m256 v20 = _mm256_sub_ps(v17, v18);
    const __m256 v21 = SWAP(v20);
    const __m256 v22 = _mm256_add_ps(v15, v19);
    const __m256 v23 = _mm256_sub_ps(v15, v19);
    const __m256 v24 = _mm256_fmadd_ps(K_turn, v21, v16);
    const __m256 v25 = _mm256_fnmadd_ps(K_turn, v21, v16);
    const __m256 v26 = _mm256_loadu_ps((const float *)(x + 176));
    const __m256 v27 = _mm256_loadu_ps((const float *)(x + 32));
    const __m256 v28 = _mm256_add_ps(v26, v27);
    const __m256 v29 = _mm256_sub_ps(v26, v27);
    const __m256 v30 = _mm256_loadu_ps((const float *)(x + 248));
    const __m256 v31 = _mm256_loadu_ps((const float *)(x + 104));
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
    const __m256 v72 = LANES_LOW(v68, v70);
    const __m256 v73 = LANES_HIGH(v67, v69);
    const __m256 v74 = LANES_HIGH(v68, v70);
    const __m256 v75 = PAIRLO(v44, v52);
    const __m256 v76 = PAIRHI(v44, v52);
    const __m256 v77 = PAIRLO(v56, v65);
    const __m256 v78 = PAIRHI(v56, v65);
    const __m256 v80 = LANES_LOW(v76, v78);
    const __m256 v81 = LANES_HIGH(v75, v77);
    const __m256 v82 = LANES_HIGH(v76, v78);
    const __m256 v83 = PAIRLO(v45, v49);
    const __m256 v84 = PAIRHI(v45, v49);
    const __m256 v85 = PAIRLO(v58, v66);
    const __m256 v86 = PAIRHI(v58, v66);
    const __m256 v88 = LANES_LOW(v84, v86);
    const __m256 v89 = LANES_HIGH(v83, v85);
    const __m256 v90 = LANES_HIGH(v84, v86);
    const __m256 v91 = _mm256_add_ps(v74, v72);
    const __m256 v92 = _mm256_sub_ps(v74, v72);
    const __m256 v93 = SWAP(v92);
    const __m256 v94 = _mm256_fnmadd_ps(W0_0, v93, v91);
    const __m256 v95 = _mm256_fmadd_ps(W0_0, v91, v93);
    const __m256 v96 = _mm256_fmadd_ps(W0_1, v94, v73);
    const __m256 v97 = _mm256_fnmadd_ps(W0_2, v94, v73);
    const __m256 v98 = _mm256_fmadd_ps(W0_3, v95, v97);
    const __m256 v99 = _mm256_fnmadd_ps(W0_3, v95, v97);
    _mm256_storeu_ps((float *)y, v96);
    _mm256_storeu_ps((float *)(y + 96), v98);
    _mm256_storeu_ps((float *)(y + 192), v99);
    const __m256 v100 = _mm256_add_ps(v82, v80);
    const __m256 v101 = _mm256_sub_ps(v82, v80);
    const __m256 v102 = SWAP(v101);
    const __m256 v103 = _mm256_fnmadd_ps(W1_0, v102, v100);
    const __m256 v104 = _mm256_fmadd_ps(W1_0, v100, v102);
    const __m256 v105 = _mm256_fmadd_ps(W1_1, v103, v81);
    const __m256 v106 = _mm256_fnmadd_ps(W1_2, v103, v81);
    const __m256 v107 = _mm256_fmadd_ps(W1_3, v104, v106);
    const __m256 v108 = _mm256_fnmadd_ps(W1_3, v104, v106);
    _mm256_storeu_ps((float *)(y + 32), v105);
    _mm256_storeu_ps((float *)(y + 128), v107);
    _mm256_storeu_ps((float *)(y + 224), v108);
    const __m256 v109 = _mm256_add_ps(v90, v88);
    const __m256 v110 = _mm256_sub_ps(v90, v88);
    const __m256 v111 = SWAP(v110);
    const __m256 v112 = _mm256_fnmadd_ps(W2_0, v111, v109);
    const __m256 v113 = _mm256_fmadd_ps(W2_0, v109, v111);
    const __m256 v114 = _mm256_fmadd_ps(W2_1, v112, v89);
    const __m256 v115 = _mm256_fnmadd_ps(W2_2, v112, v89);
    const __m256 v116 = _mm256_fmadd_ps(W2_3, v113, v115);
    const __m256 v117 = _mm256_fnmadd_ps(W2_3, v113, v115);
    _mm256_storeu_ps((float *)(y + 64), v114);
    _mm256_storeu_ps((float *)(y + 160), v116);
    _mm256_storeu_ps((float *)(y + 256), v117);
    return 0;
}
