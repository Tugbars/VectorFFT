/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix13_fcp_first_bwd_avx512_f32 - the first stage of FCP, of radix 13.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   The backward DFTs of columns of the caller's array, without twiddles: 13 elements each, S
 *   apart. A turn takes 4 neighbouring columns, and the next turn the 4 after them. in points to
 *   element 1 of the first column and in0 to its element 0, which stands apart where the number
 *   of the column is negative.
 *   The results of a column are one run in the plane W, 16 values, of which the last 3 are
 *   results of other columns and count for nothing. place holds where the runs begin, 4 for each
 *   turn.
 *   The values are interleaved, 4 in a vector. All distances are in bytes.
 *
 * Figures, one turn of the loop: 4 columns
 *   register width         256 bits (ymm): 8 floats in a register, 32 registers
 *   arithmetic             102: 30 add/sub, 6 mul, 66 fused multiply-add, 0 sign flips
 *   shuffles               33
 *   loads / stores         13 / 16
 *   values alive at once   19 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_fcp.exe --isa avx512_f32 --kernel radix13_fcp_first_bwd_avx512_f32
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
static const __m256 J_10 = { 0.9350162f, -0.9350162f, 0.9350162f, -0.9350162f, 0.9350162f, -0.9350162f, 0.9350162f, -0.9350162f };
static const __m256 J_11 = { 0.82298387f, -0.82298387f, 0.82298387f, -0.82298387f, 0.82298387f, -0.82298387f, 0.82298387f, -0.82298387f };
static const __m256 J_12 = { -0.82298387f, 0.82298387f, -0.82298387f, 0.82298387f, -0.82298387f, 0.82298387f, -0.82298387f, 0.82298387f };
static const __m256 J_13 = { -0.23931566f, 0.23931566f, -0.23931566f, 0.23931566f, -0.23931566f, 0.23931566f, -0.23931566f, 0.23931566f };
static const __m256 J_14 = { -0.99270887f, 0.99270887f, -0.99270887f, 0.99270887f, -0.99270887f, 0.99270887f, -0.99270887f, 0.99270887f };
static const __m256 J_15 = { -0.9350162f, 0.9350162f, -0.9350162f, 0.9350162f, -0.9350162f, 0.9350162f, -0.9350162f, 0.9350162f };
static const __m256 J_6 = { -0.46472317f, 0.46472317f, -0.46472317f, 0.46472317f, -0.46472317f, 0.46472317f, -0.46472317f, 0.46472317f };
static const __m256 J_7 = { 0.23931566f, -0.23931566f, 0.23931566f, -0.23931566f, 0.23931566f, -0.23931566f, 0.23931566f, -0.23931566f };
static const __m256 J_8 = { 0.99270887f, -0.99270887f, 0.99270887f, -0.99270887f, 0.99270887f, -0.99270887f, 0.99270887f, -0.99270887f };
static const __m256 J_9 = { -0.66312266f, 0.66312266f, -0.66312266f, 0.66312266f, -0.66312266f, 0.66312266f, -0.66312266f, 0.66312266f };
static const __m256 K_0 = { 0.885456f, 0.885456f, 0.885456f, 0.885456f, 0.885456f, 0.885456f, 0.885456f, 0.885456f };
static const __m256 K_1 = { 0.97094182f, 0.97094182f, 0.97094182f, 0.97094182f, 0.97094182f, 0.97094182f, 0.97094182f, 0.97094182f };
static const __m256 K_2 = { 0.12053668f, 0.12053668f, 0.12053668f, 0.12053668f, 0.12053668f, 0.12053668f, 0.12053668f, 0.12053668f };
static const __m256 K_3 = { 0.74851075f, 0.74851075f, 0.74851075f, 0.74851075f, 0.74851075f, 0.74851075f, 0.74851075f, 0.74851075f };
static const __m256 K_4 = { 0.3546049f, 0.3546049f, 0.3546049f, 0.3546049f, 0.3546049f, 0.3546049f, 0.3546049f, 0.3546049f };
static const __m256 K_5 = { 0.56806475f, 0.56806475f, 0.56806475f, 0.56806475f, 0.56806475f, 0.56806475f, 0.56806475f, 0.56806475f };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix13_fcp_first_bwd_avx512_f32(const char *in0, const char *in, size_t S, const unsigned *place, size_t n, char *W)
{
    const size_t S3 = 3 * S;
    const char *in4 = in + 4 * S;
    const char *in8 = in + 8 * S;
#pragma GCC unroll 1
    for (; n; n--) {
        char *const run0 = W + place[0];
        char *const run1 = W + place[1];
        char *const run2 = W + place[2];
        char *const run3 = W + place[3];
        const __m256 v1 = _mm256_loadu_ps((const float *)in);
        const __m256 v2 = _mm256_loadu_ps((const float *)(in8 + S3));
        const __m256 v3 = _mm256_add_ps(v1, v2);
        const __m256 v4 = _mm256_sub_ps(v1, v2);
        const __m256 v5 = SWAP(v4);
        const __m256 v6 = _mm256_loadu_ps((const float *)(in + S));
        const __m256 v7 = _mm256_loadu_ps((const float *)(in8 + 2 * S));
        const __m256 v8 = _mm256_add_ps(v6, v7);
        const __m256 v9 = _mm256_sub_ps(v6, v7);
        const __m256 v10 = SWAP(v9);
        const __m256 v11 = _mm256_loadu_ps((const float *)(in + S3));
        const __m256 v12 = _mm256_loadu_ps((const float *)in8);
        const __m256 v13 = _mm256_add_ps(v11, v12);
        const __m256 v14 = _mm256_sub_ps(v11, v12);
        const __m256 v15 = SWAP(v14);
        const __m256 v16 = _mm256_loadu_ps((const float *)(in4 + S3));
        const __m256 v17 = _mm256_loadu_ps((const float *)in4);
        const __m256 v18 = _mm256_add_ps(v16, v17);
        const __m256 v19 = _mm256_sub_ps(v16, v17);
        const __m256 v20 = SWAP(v19);
        const __m256 v21 = _mm256_loadu_ps((const float *)(in + 2 * S));
        const __m256 v22 = _mm256_loadu_ps((const float *)(in8 + S));
        const __m256 v23 = _mm256_add_ps(v21, v22);
        const __m256 v24 = _mm256_sub_ps(v21, v22);
        const __m256 v25 = SWAP(v24);
        const __m256 v26 = _mm256_loadu_ps((const float *)(in4 + S));
        const __m256 v27 = _mm256_loadu_ps((const float *)(in4 + 2 * S));
        const __m256 v28 = _mm256_add_ps(v26, v27);
        const __m256 v29 = _mm256_sub_ps(v26, v27);
        const __m256 v30 = SWAP(v29);
        const __m256 v0 = _mm256_loadu_ps((const float *)in0);
        const __m256 v31 = _mm256_add_ps(v0, v3);
        const __m256 v32 = _mm256_add_ps(v31, v8);
        const __m256 v33 = _mm256_add_ps(v32, v13);
        const __m256 v34 = _mm256_add_ps(v33, v18);
        const __m256 v35 = _mm256_add_ps(v34, v23);
        const __m256 v36 = _mm256_add_ps(v35, v28);
        const __m256 v37 = _mm256_fmadd_ps(K_0, v3, v0);
        const __m256 v38 = _mm256_fnmadd_ps(K_1, v3, v0);
        const __m256 v39 = _mm256_fmadd_ps(K_2, v3, v0);
        const __m256 v40 = _mm256_fnmadd_ps(K_3, v3, v0);
        const __m256 v41 = _mm256_fnmadd_ps(K_4, v3, v0);
        const __m256 v42 = _mm256_fmadd_ps(K_5, v3, v0);
        const __m256 v43 = _mm256_fmadd_ps(K_5, v8, v37);
        const __m256 v44 = _mm256_fmadd_ps(K_0, v8, v38);
        const __m256 v45 = _mm256_fnmadd_ps(K_1, v8, v39);
        const __m256 v46 = _mm256_fmadd_ps(K_2, v8, v40);
        const __m256 v47 = _mm256_fnmadd_ps(K_3, v8, v41);
        const __m256 v48 = _mm256_fnmadd_ps(K_4, v8, v42);
        const __m256 v49 = _mm256_fnmadd_ps(K_4, v13, v43);
        const __m256 v50 = _mm256_fmadd_ps(K_5, v13, v44);
        const __m256 v51 = _mm256_fmadd_ps(K_0, v13, v45);
        const __m256 v52 = _mm256_fnmadd_ps(K_1, v13, v46);
        const __m256 v53 = _mm256_fmadd_ps(K_2, v13, v47);
        const __m256 v54 = _mm256_fnmadd_ps(K_3, v13, v48);
        const __m256 v55 = _mm256_fnmadd_ps(K_3, v18, v49);
        const __m256 v56 = _mm256_fnmadd_ps(K_4, v18, v50);
        const __m256 v57 = _mm256_fmadd_ps(K_5, v18, v51);
        const __m256 v58 = _mm256_fmadd_ps(K_0, v18, v52);
        const __m256 v59 = _mm256_fnmadd_ps(K_1, v18, v53);
        const __m256 v60 = _mm256_fmadd_ps(K_2, v18, v54);
        const __m256 v61 = _mm256_fmadd_ps(K_2, v23, v55);
        const __m256 v62 = _mm256_fnmadd_ps(K_3, v23, v56);
        const __m256 v63 = _mm256_fnmadd_ps(K_4, v23, v57);
        const __m256 v64 = _mm256_fmadd_ps(K_5, v23, v58);
        const __m256 v65 = _mm256_fmadd_ps(K_0, v23, v59);
        const __m256 v66 = _mm256_fnmadd_ps(K_1, v23, v60);
        const __m256 v67 = _mm256_fnmadd_ps(K_1, v28, v61);
        const __m256 v68 = _mm256_fmadd_ps(K_2, v28, v62);
        const __m256 v69 = _mm256_fnmadd_ps(K_3, v28, v63);
        const __m256 v70 = _mm256_fnmadd_ps(K_4, v28, v64);
        const __m256 v71 = _mm256_fmadd_ps(K_5, v28, v65);
        const __m256 v72 = _mm256_fmadd_ps(K_0, v28, v66);
        const __m256 v73 = _mm256_mul_ps(J_6, v5);
        const __m256 v74 = _mm256_mul_ps(J_7, v5);
        const __m256 v75 = _mm256_mul_ps(J_8, v5);
        const __m256 v76 = _mm256_mul_ps(J_9, v5);
        const __m256 v77 = _mm256_mul_ps(J_10, v5);
        const __m256 v78 = _mm256_mul_ps(J_11, v5);
        const __m256 v79 = _mm256_fmadd_ps(J_12, v10, v73);
        const __m256 v80 = _mm256_fmadd_ps(J_6, v10, v74);
        const __m256 v81 = _mm256_fnmadd_ps(J_13, v10, v75);
        const __m256 v82 = _mm256_fnmadd_ps(J_14, v10, v76);
        const __m256 v83 = _mm256_fmadd_ps(J_9, v10, v77);
        const __m256 v84 = _mm256_fnmadd_ps(J_15, v10, v78);
        const __m256 v85 = _mm256_fmadd_ps(J_15, v15, v79);
        const __m256 v86 = _mm256_fmadd_ps(J_12, v15, v80);
        const __m256 v87 = _mm256_fmadd_ps(J_6, v15, v81);
        const __m256 v88 = _mm256_fnmadd_ps(J_13, v15, v82);
        const __m256 v89 = _mm256_fnmadd_ps(J_14, v15, v83);
        const __m256 v90 = _mm256_fmadd_ps(J_9, v15, v84);
        const __m256 v91 = _mm256_fnmadd_ps(J_9, v20, v85);
        const __m256 v92 = _mm256_fmadd_ps(J_15, v20, v86);
        const __m256 v93 = _mm256_fmadd_ps(J_12, v20, v87);
        const __m256 v94 = _mm256_fmadd_ps(J_6, v20, v88);
        const __m256 v95 = _mm256_fnmadd_ps(J_13, v20, v89);
        const __m256 v96 = _mm256_fnmadd_ps(J_14, v20, v90);
        const __m256 v97 = _mm256_fmadd_ps(J_14, v25, v91);
        const __m256 v98 = _mm256_fnmadd_ps(J_9, v25, v92);
        const __m256 v99 = _mm256_fmadd_ps(J_15, v25, v93);
        const __m256 v100 = _mm256_fmadd_ps(J_12, v25, v94);
        const __m256 v101 = _mm256_fmadd_ps(J_6, v25, v95);
        const __m256 v102 = _mm256_fnmadd_ps(J_13, v25, v96);
        const __m256 v103 = _mm256_fmadd_ps(J_13, v30, v97);
        const __m256 v104 = _mm256_fmadd_ps(J_14, v30, v98);
        const __m256 v105 = _mm256_fnmadd_ps(J_9, v30, v99);
        const __m256 v106 = _mm256_fmadd_ps(J_15, v30, v100);
        const __m256 v107 = _mm256_fmadd_ps(J_12, v30, v101);
        const __m256 v108 = _mm256_fmadd_ps(J_6, v30, v102);
        const __m256 v109 = _mm256_add_ps(v67, v103);
        const __m256 v110 = _mm256_sub_ps(v67, v103);
        const __m256 v111 = _mm256_add_ps(v68, v104);
        const __m256 v112 = _mm256_sub_ps(v68, v104);
        const __m256 v113 = _mm256_add_ps(v69, v105);
        const __m256 v114 = _mm256_sub_ps(v69, v105);
        const __m256 v115 = _mm256_add_ps(v70, v106);
        const __m256 v116 = _mm256_sub_ps(v70, v106);
        const __m256 v117 = _mm256_add_ps(v71, v107);
        const __m256 v118 = _mm256_sub_ps(v71, v107);
        const __m256 v119 = _mm256_add_ps(v72, v108);
        const __m256 v120 = _mm256_sub_ps(v72, v108);
        const __m256 v121 = PAIRLO(v36, v109);
        const __m256 v122 = PAIRHI(v36, v109);
        const __m256 v123 = PAIRLO(v120, v114);
        const __m256 v124 = PAIRHI(v120, v114);
        const __m256 v125 = LANES_LOW(v121, v123);
        _mm256_storeu_ps((float *)run0, v125);
        const __m256 v126 = LANES_LOW(v122, v124);
        _mm256_storeu_ps((float *)run1, v126);
        const __m256 v127 = LANES_HIGH(v121, v123);
        _mm256_storeu_ps((float *)run2, v127);
        const __m256 v128 = LANES_HIGH(v122, v124);
        _mm256_storeu_ps((float *)run3, v128);
        const __m256 v129 = PAIRLO(v118, v115);
        const __m256 v130 = PAIRHI(v118, v115);
        const __m256 v131 = PAIRLO(v112, v111);
        const __m256 v132 = PAIRHI(v112, v111);
        const __m256 v133 = LANES_LOW(v129, v131);
        _mm256_storeu_ps((float *)(run0 + 32), v133);
        const __m256 v134 = LANES_LOW(v130, v132);
        _mm256_storeu_ps((float *)(run1 + 32), v134);
        const __m256 v135 = LANES_HIGH(v129, v131);
        _mm256_storeu_ps((float *)(run2 + 32), v135);
        const __m256 v136 = LANES_HIGH(v130, v132);
        _mm256_storeu_ps((float *)(run3 + 32), v136);
        const __m256 v137 = PAIRLO(v116, v117);
        const __m256 v138 = PAIRHI(v116, v117);
        const __m256 v139 = PAIRLO(v113, v119);
        const __m256 v140 = PAIRHI(v113, v119);
        const __m256 v141 = LANES_LOW(v137, v139);
        _mm256_storeu_ps((float *)(run0 + 64), v141);
        const __m256 v142 = LANES_LOW(v138, v140);
        _mm256_storeu_ps((float *)(run1 + 64), v142);
        const __m256 v143 = LANES_HIGH(v137, v139);
        _mm256_storeu_ps((float *)(run2 + 64), v143);
        const __m256 v144 = LANES_HIGH(v138, v140);
        _mm256_storeu_ps((float *)(run3 + 64), v144);
        _mm256_storeu_ps((float *)(run0 + 96), v110);
        const __m256 v145 = PAIRHI(v110, v110);
        _mm256_storeu_ps((float *)(run1 + 96), v145);
        const __m256 v146 = LANES_SWAP(v110);
        _mm256_storeu_ps((float *)(run2 + 96), v146);
        const __m256 v147 = LANES_SWAP(v145);
        _mm256_storeu_ps((float *)(run3 + 96), v147);
        in0 += 32; in += 32; in4 += 32; in8 += 32; place += 4;
    }
}
