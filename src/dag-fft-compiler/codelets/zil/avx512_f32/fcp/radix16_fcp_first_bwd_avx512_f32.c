/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix16_fcp_first_bwd_avx512_f32 - the first stage of FCP, of radix 16.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   The backward DFTs of columns of the caller's array, without twiddles: 16 elements each, S
 *   apart. A turn takes 4 neighbouring columns, and the next turn the 4 after them. in points to
 *   element 1 of the first column and in0 to its element 0, which stands apart where the number
 *   of the column is negative.
 *   The results of a column are one run in the plane W, 16 values. place holds where the runs
 *   begin, 4 for each turn.
 *   The values are interleaved, 4 in a vector. All distances are in bytes.
 *   The transform is one of 4 x 4 points, with the twiddles between the two steps inside the
 *   constants of the second one.
 *
 * Figures, one turn of the loop: 4 columns
 *   register width         256 bits (ymm): 8 floats in a register, 32 registers
 *   arithmetic             73: 36 add/sub, 0 mul, 37 fused multiply-add, 0 sign flips
 *   shuffles               43
 *   loads / stores         16 / 16
 *   values alive at once   17 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_fcp.exe --isa avx512_f32 --kernel radix16_fcp_first_bwd_avx512_f32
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
static const __m256 K_turn = { -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f };
static const __m256 K_w16_1_0 = { 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f };
static const __m256 K_w16_1_1 = { 0.70710678f, 0.70710678f, 0.70710678f, 0.70710678f, 0.70710678f, 0.70710678f, 0.70710678f, 0.70710678f };
static const __m256 K_w16_1_2 = { 0.41421356f, -0.41421356f, 0.41421356f, -0.41421356f, 0.41421356f, -0.41421356f, 0.41421356f, -0.41421356f };
static const __m256 K_w16_1_3 = { 0.9238795f, 0.9238795f, 0.9238795f, 0.9238795f, 0.9238795f, 0.9238795f, 0.9238795f, 0.9238795f };
static const __m256 K_w16_1_4 = { -0.9238795f, 0.9238795f, -0.9238795f, 0.9238795f, -0.9238795f, 0.9238795f, -0.9238795f, 0.9238795f };
static const __m256 K_w16_2_0 = { 1.0737418e+09f, -1.0737418e+09f, 1.0737418e+09f, -1.0737418e+09f, 1.0737418e+09f, -1.0737418e+09f, 1.0737418e+09f, -1.0737418e+09f };
static const __m256 K_w16_2_1 = { 9.313226e-10f, 9.313226e-10f, 9.313226e-10f, 9.313226e-10f, 9.313226e-10f, 9.313226e-10f, 9.313226e-10f, 9.313226e-10f };
static const __m256 K_w16_2_2 = { 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f };
static const __m256 K_w16_2_3 = { 0.70710678f, 0.70710678f, 0.70710678f, 0.70710678f, 0.70710678f, 0.70710678f, 0.70710678f, 0.70710678f };
static const __m256 K_w16_2_4 = { -0.70710678f, 0.70710678f, -0.70710678f, 0.70710678f, -0.70710678f, 0.70710678f, -0.70710678f, 0.70710678f };
static const __m256 K_w16_3_0 = { -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f };
static const __m256 K_w16_3_1 = { 0.70710678f, 0.70710678f, 0.70710678f, 0.70710678f, 0.70710678f, 0.70710678f, 0.70710678f, 0.70710678f };
static const __m256 K_w16_3_2 = { -0.41421356f, 0.41421356f, -0.41421356f, 0.41421356f, -0.41421356f, 0.41421356f, -0.41421356f, 0.41421356f };
static const __m256 K_w16_3_3 = { 0.9238795f, 0.9238795f, 0.9238795f, 0.9238795f, 0.9238795f, 0.9238795f, 0.9238795f, 0.9238795f };
static const __m256 K_w16_3_4 = { -0.9238795f, 0.9238795f, -0.9238795f, 0.9238795f, -0.9238795f, 0.9238795f, -0.9238795f, 0.9238795f };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix16_fcp_first_bwd_avx512_f32(const char *in0, const char *in, size_t S, const unsigned *place, size_t n, char *W)
{
    const size_t S3 = 3 * S;
    const char *in4 = in + 4 * S;
    const char *in8 = in + 8 * S;
    const char *in12 = in + 12 * S;
#pragma GCC unroll 1
    for (; n; n--) {
        char *const run0 = W + place[0];
        char *const run1 = W + place[1];
        char *const run2 = W + place[2];
        char *const run3 = W + place[3];
        const __m256 v0 = _mm256_loadu_ps((const float *)in0);
        const __m256 v1 = _mm256_loadu_ps((const float *)(in4 + S3));
        const __m256 v2 = _mm256_add_ps(v0, v1);
        const __m256 v3 = _mm256_sub_ps(v0, v1);
        const __m256 v4 = _mm256_loadu_ps((const float *)(in + S3));
        const __m256 v5 = _mm256_loadu_ps((const float *)(in8 + S3));
        const __m256 v6 = _mm256_add_ps(v4, v5);
        const __m256 v7 = _mm256_sub_ps(v4, v5);
        const __m256 v8 = SWAP(v7);
        const __m256 v9 = _mm256_add_ps(v2, v6);
        const __m256 v10 = _mm256_sub_ps(v2, v6);
        const __m256 v11 = _mm256_fmadd_ps(K_turn, v8, v3);
        const __m256 v12 = _mm256_fnmadd_ps(K_turn, v8, v3);
        const __m256 v13 = _mm256_loadu_ps((const float *)in);
        const __m256 v14 = _mm256_loadu_ps((const float *)in8);
        const __m256 v15 = _mm256_add_ps(v13, v14);
        const __m256 v16 = _mm256_sub_ps(v13, v14);
        const __m256 v17 = _mm256_loadu_ps((const float *)in4);
        const __m256 v18 = _mm256_loadu_ps((const float *)in12);
        const __m256 v19 = _mm256_add_ps(v17, v18);
        const __m256 v20 = _mm256_sub_ps(v17, v18);
        const __m256 v21 = SWAP(v20);
        const __m256 v22 = _mm256_add_ps(v15, v19);
        const __m256 v23 = _mm256_sub_ps(v15, v19);
        const __m256 v24 = _mm256_fmadd_ps(K_turn, v21, v16);
        const __m256 v25 = _mm256_fnmadd_ps(K_turn, v21, v16);
        const __m256 v26 = _mm256_loadu_ps((const float *)(in + S));
        const __m256 v27 = _mm256_loadu_ps((const float *)(in8 + S));
        const __m256 v28 = _mm256_add_ps(v26, v27);
        const __m256 v29 = _mm256_sub_ps(v26, v27);
        const __m256 v30 = _mm256_loadu_ps((const float *)(in4 + S));
        const __m256 v31 = _mm256_loadu_ps((const float *)(in12 + S));
        const __m256 v32 = _mm256_add_ps(v30, v31);
        const __m256 v33 = _mm256_sub_ps(v30, v31);
        const __m256 v34 = SWAP(v33);
        const __m256 v35 = _mm256_add_ps(v28, v32);
        const __m256 v36 = _mm256_sub_ps(v28, v32);
        const __m256 v37 = _mm256_fmadd_ps(K_turn, v34, v29);
        const __m256 v38 = _mm256_fnmadd_ps(K_turn, v34, v29);
        const __m256 v39 = _mm256_loadu_ps((const float *)(in12 + 2 * S));
        const __m256 v40 = _mm256_loadu_ps((const float *)(in4 + 2 * S));
        const __m256 v41 = _mm256_add_ps(v39, v40);
        const __m256 v42 = _mm256_sub_ps(v39, v40);
        const __m256 v43 = _mm256_loadu_ps((const float *)(in + 2 * S));
        const __m256 v44 = _mm256_loadu_ps((const float *)(in8 + 2 * S));
        const __m256 v45 = _mm256_add_ps(v43, v44);
        const __m256 v46 = _mm256_sub_ps(v43, v44);
        const __m256 v47 = SWAP(v46);
        const __m256 v48 = _mm256_add_ps(v41, v45);
        const __m256 v49 = _mm256_sub_ps(v41, v45);
        const __m256 v50 = _mm256_fmadd_ps(K_turn, v47, v42);
        const __m256 v51 = _mm256_fnmadd_ps(K_turn, v47, v42);
        const __m256 v52 = _mm256_add_ps(v9, v35);
        const __m256 v53 = _mm256_sub_ps(v9, v35);
        const __m256 v54 = _mm256_add_ps(v22, v48);
        const __m256 v55 = _mm256_sub_ps(v22, v48);
        const __m256 v56 = SWAP(v55);
        const __m256 v57 = _mm256_add_ps(v52, v54);
        const __m256 v58 = _mm256_sub_ps(v52, v54);
        const __m256 v59 = _mm256_fmadd_ps(K_turn, v56, v53);
        const __m256 v60 = _mm256_fnmadd_ps(K_turn, v56, v53);
        const __m256 v61 = SWAP(v37);
        const __m256 v62 = _mm256_fnmadd_ps(K_w16_1_0, v61, v37);
        const __m256 v63 = _mm256_fnmadd_ps(K_w16_1_1, v62, v11);
        const __m256 v64 = _mm256_fmadd_ps(K_w16_1_1, v62, v11);
        const __m256 v65 = _mm256_add_ps(v24, v50);
        const __m256 v66 = _mm256_sub_ps(v24, v50);
        const __m256 v67 = SWAP(v66);
        const __m256 v68 = _mm256_fnmadd_ps(K_w16_1_2, v67, v65);
        const __m256 v69 = _mm256_fmadd_ps(K_w16_1_2, v65, v67);
        const __m256 v70 = _mm256_fnmadd_ps(K_w16_1_3, v68, v64);
        const __m256 v71 = _mm256_fmadd_ps(K_w16_1_3, v68, v64);
        const __m256 v72 = _mm256_fmadd_ps(K_w16_1_4, v69, v63);
        const __m256 v73 = _mm256_fnmadd_ps(K_w16_1_4, v69, v63);
        const __m256 v74 = SWAP(v36);
        const __m256 v75 = _mm256_fnmadd_ps(K_w16_2_0, v74, v36);
        const __m256 v76 = _mm256_fnmadd_ps(K_w16_2_1, v75, v10);
        const __m256 v77 = _mm256_fmadd_ps(K_w16_2_1, v75, v10);
        const __m256 v78 = _mm256_add_ps(v23, v49);
        const __m256 v79 = _mm256_sub_ps(v23, v49);
        const __m256 v80 = SWAP(v79);
        const __m256 v81 = _mm256_fnmadd_ps(K_w16_2_2, v80, v78);
        const __m256 v82 = _mm256_fmadd_ps(K_w16_2_2, v78, v80);
        const __m256 v83 = _mm256_fnmadd_ps(K_w16_2_3, v81, v77);
        const __m256 v84 = _mm256_fmadd_ps(K_w16_2_3, v81, v77);
        const __m256 v85 = _mm256_fmadd_ps(K_w16_2_4, v82, v76);
        const __m256 v86 = _mm256_fnmadd_ps(K_w16_2_4, v82, v76);
        const __m256 v87 = SWAP(v38);
        const __m256 v88 = _mm256_fnmadd_ps(K_w16_3_0, v87, v38);
        const __m256 v89 = _mm256_fnmadd_ps(K_w16_3_1, v88, v12);
        const __m256 v90 = _mm256_fmadd_ps(K_w16_3_1, v88, v12);
        const __m256 v91 = _mm256_add_ps(v25, v51);
        const __m256 v92 = _mm256_sub_ps(v25, v51);
        const __m256 v93 = SWAP(v92);
        const __m256 v94 = _mm256_fnmadd_ps(K_w16_3_2, v93, v91);
        const __m256 v95 = _mm256_fmadd_ps(K_w16_3_2, v91, v93);
        const __m256 v96 = _mm256_fnmadd_ps(K_w16_3_3, v94, v90);
        const __m256 v97 = _mm256_fmadd_ps(K_w16_3_3, v94, v90);
        const __m256 v98 = _mm256_fmadd_ps(K_w16_3_4, v95, v89);
        const __m256 v99 = _mm256_fnmadd_ps(K_w16_3_4, v95, v89);
        const __m256 v100 = PAIRLO(v57, v71);
        const __m256 v101 = PAIRHI(v57, v71);
        const __m256 v102 = PAIRLO(v84, v98);
        const __m256 v103 = PAIRHI(v84, v98);
        const __m256 v104 = LANES_LOW(v100, v102);
        _mm256_storeu_ps((float *)run0, v104);
        const __m256 v105 = LANES_LOW(v101, v103);
        _mm256_storeu_ps((float *)run1, v105);
        const __m256 v106 = LANES_HIGH(v100, v102);
        _mm256_storeu_ps((float *)run2, v106);
        const __m256 v107 = LANES_HIGH(v101, v103);
        _mm256_storeu_ps((float *)run3, v107);
        const __m256 v108 = PAIRLO(v59, v72);
        const __m256 v109 = PAIRHI(v59, v72);
        const __m256 v110 = PAIRLO(v85, v96);
        const __m256 v111 = PAIRHI(v85, v96);
        const __m256 v112 = LANES_LOW(v108, v110);
        _mm256_storeu_ps((float *)(run0 + 32), v112);
        const __m256 v113 = LANES_LOW(v109, v111);
        _mm256_storeu_ps((float *)(run1 + 32), v113);
        const __m256 v114 = LANES_HIGH(v108, v110);
        _mm256_storeu_ps((float *)(run2 + 32), v114);
        const __m256 v115 = LANES_HIGH(v109, v111);
        _mm256_storeu_ps((float *)(run3 + 32), v115);
        const __m256 v116 = PAIRLO(v58, v70);
        const __m256 v117 = PAIRHI(v58, v70);
        const __m256 v118 = PAIRLO(v83, v99);
        const __m256 v119 = PAIRHI(v83, v99);
        const __m256 v120 = LANES_LOW(v116, v118);
        _mm256_storeu_ps((float *)(run0 + 64), v120);
        const __m256 v121 = LANES_LOW(v117, v119);
        _mm256_storeu_ps((float *)(run1 + 64), v121);
        const __m256 v122 = LANES_HIGH(v116, v118);
        _mm256_storeu_ps((float *)(run2 + 64), v122);
        const __m256 v123 = LANES_HIGH(v117, v119);
        _mm256_storeu_ps((float *)(run3 + 64), v123);
        const __m256 v124 = PAIRLO(v60, v73);
        const __m256 v125 = PAIRHI(v60, v73);
        const __m256 v126 = PAIRLO(v86, v97);
        const __m256 v127 = PAIRHI(v86, v97);
        const __m256 v128 = LANES_LOW(v124, v126);
        _mm256_storeu_ps((float *)(run0 + 96), v128);
        const __m256 v129 = LANES_LOW(v125, v127);
        _mm256_storeu_ps((float *)(run1 + 96), v129);
        const __m256 v130 = LANES_HIGH(v124, v126);
        _mm256_storeu_ps((float *)(run2 + 96), v130);
        const __m256 v131 = LANES_HIGH(v125, v127);
        _mm256_storeu_ps((float *)(run3 + 96), v131);
        in0 += 32; in += 32; in4 += 32; in8 += 32; in12 += 32; place += 4;
    }
}
