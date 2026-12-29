/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix20_fcp_first_bwd_avx512_f32 - the first stage of FCP, of radix 20.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   The backward DFTs of columns of the caller's array, without twiddles: 20 elements each, S
 *   apart. A turn takes 4 neighbouring columns, and the next turn the 4 after them. in points to
 *   element 1 of the first column and in0 to its element 0, which stands apart where the number
 *   of the column is negative.
 *   The results of a column are one run in the plane W, 20 values. place holds where the runs
 *   begin, 4 for each turn.
 *   The values are interleaved, 4 in a vector. All distances are in bytes.
 *   The transform is one of 4 x 5 points. The two numbers are coprime, so there are no twiddles
 *   between the two steps.
 *
 * Figures, one turn of the loop: 4 columns
 *   register width         256 bits (ymm): 8 floats in a register, 32 registers
 *   arithmetic             104: 24 add/sub, 0 mul, 80 fused multiply-add, 0 sign flips
 *   shuffles               53
 *   loads / stores         20 / 20
 *   values alive at once   21 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_fcp.exe --isa avx512_f32 --kernel radix20_fcp_first_bwd_avx512_f32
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
/* one, by reference: a multiply-add by it stays one */
extern const float fcp_one_avx512_f32[8];
#define K_one (*(const __m256 *)fcp_one_avx512_f32)
static const __m256 K_quarter = { 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f };
static const __m256 K_ratio_5 = { 0.618034f, 0.618034f, 0.618034f, 0.618034f, 0.618034f, 0.618034f, 0.618034f, 0.618034f };
static const __m256 K_root_5 = { 0.559017f, 0.559017f, 0.559017f, 0.559017f, 0.559017f, 0.559017f, 0.559017f, 0.559017f };
static const __m256 K_sin_5 = { -0.95105652f, 0.95105652f, -0.95105652f, 0.95105652f, -0.95105652f, 0.95105652f, -0.95105652f, 0.95105652f };
static const __m256 K_turn = { -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix20_fcp_first_bwd_avx512_f32(const char *in0, const char *in, size_t S, const unsigned *place, size_t n, char *W)
{
    const size_t S3 = 3 * S;
    const char *in4 = in + 4 * S;
    const char *in8 = in + 8 * S;
    const char *in12 = in + 12 * S;
    const char *in16 = in + 16 * S;
#pragma GCC unroll 1
    for (; n; n--) {
        char *const run0 = W + place[0];
        char *const run1 = W + place[1];
        char *const run2 = W + place[2];
        char *const run3 = W + place[3];
        const __m256 v0 = _mm256_loadu_ps((const float *)in0);
        const __m256 v1 = _mm256_loadu_ps((const float *)(in8 + S));
        const __m256 v2 = _mm256_fmadd_ps(v0, K_one, v1);
        const __m256 v3 = _mm256_fmsub_ps(v0, K_one, v1);
        const __m256 v4 = _mm256_loadu_ps((const float *)in4);
        const __m256 v5 = _mm256_loadu_ps((const float *)(in12 + 2 * S));
        const __m256 v6 = _mm256_fmadd_ps(v4, K_one, v5);
        const __m256 v7 = _mm256_sub_ps(v4, v5);
        const __m256 v8 = SWAP(v7);
        const __m256 v9 = _mm256_add_ps(v2, v6);
        const __m256 v10 = _mm256_fmsub_ps(v2, K_one, v6);
        const __m256 v11 = _mm256_fmadd_ps(K_turn, v8, v3);
        const __m256 v12 = _mm256_fnmadd_ps(K_turn, v8, v3);
        const __m256 v13 = _mm256_loadu_ps((const float *)(in + S3));
        const __m256 v14 = _mm256_loadu_ps((const float *)(in12 + S));
        const __m256 v15 = _mm256_fmadd_ps(v13, K_one, v14);
        const __m256 v16 = _mm256_fmsub_ps(v13, K_one, v14);
        const __m256 v17 = _mm256_loadu_ps((const float *)in8);
        const __m256 v18 = _mm256_loadu_ps((const float *)(in16 + 2 * S));
        const __m256 v19 = _mm256_fmadd_ps(v17, K_one, v18);
        const __m256 v20 = _mm256_sub_ps(v17, v18);
        const __m256 v21 = SWAP(v20);
        const __m256 v22 = _mm256_fmadd_ps(v15, K_one, v19);
        const __m256 v23 = _mm256_fmsub_ps(v15, K_one, v19);
        const __m256 v24 = _mm256_fmadd_ps(K_turn, v21, v16);
        const __m256 v25 = _mm256_fnmadd_ps(K_turn, v21, v16);
        const __m256 v26 = _mm256_loadu_ps((const float *)(in4 + S3));
        const __m256 v27 = _mm256_loadu_ps((const float *)(in16 + S));
        const __m256 v28 = _mm256_fmadd_ps(v26, K_one, v27);
        const __m256 v29 = _mm256_fmsub_ps(v26, K_one, v27);
        const __m256 v30 = _mm256_loadu_ps((const float *)in12);
        const __m256 v31 = _mm256_loadu_ps((const float *)(in + 2 * S));
        const __m256 v32 = _mm256_fmadd_ps(v30, K_one, v31);
        const __m256 v33 = _mm256_fmsub_ps(v30, K_one, v31);
        const __m256 v34 = SWAP(v33);
        const __m256 v35 = _mm256_fmadd_ps(v28, K_one, v32);
        const __m256 v36 = _mm256_fmsub_ps(v28, K_one, v32);
        const __m256 v37 = _mm256_fmadd_ps(K_turn, v34, v29);
        const __m256 v38 = _mm256_fnmadd_ps(K_turn, v34, v29);
        const __m256 v39 = _mm256_loadu_ps((const float *)(in8 + S3));
        const __m256 v40 = _mm256_loadu_ps((const float *)(in + S));
        const __m256 v41 = _mm256_add_ps(v39, v40);
        const __m256 v42 = _mm256_fmsub_ps(v39, K_one, v40);
        const __m256 v43 = _mm256_loadu_ps((const float *)in16);
        const __m256 v44 = _mm256_loadu_ps((const float *)(in4 + 2 * S));
        const __m256 v45 = _mm256_add_ps(v43, v44);
        const __m256 v46 = _mm256_sub_ps(v43, v44);
        const __m256 v47 = SWAP(v46);
        const __m256 v48 = _mm256_fmadd_ps(v41, K_one, v45);
        const __m256 v49 = _mm256_fmsub_ps(v41, K_one, v45);
        const __m256 v50 = _mm256_fmadd_ps(K_turn, v47, v42);
        const __m256 v51 = _mm256_fnmadd_ps(K_turn, v47, v42);
        const __m256 v52 = _mm256_loadu_ps((const float *)(in12 + S3));
        const __m256 v53 = _mm256_loadu_ps((const float *)(in4 + S));
        const __m256 v54 = _mm256_fmadd_ps(v52, K_one, v53);
        const __m256 v55 = _mm256_fmsub_ps(v52, K_one, v53);
        const __m256 v56 = _mm256_loadu_ps((const float *)in);
        const __m256 v57 = _mm256_loadu_ps((const float *)(in8 + 2 * S));
        const __m256 v58 = _mm256_fmadd_ps(v56, K_one, v57);
        const __m256 v59 = _mm256_sub_ps(v56, v57);
        const __m256 v60 = SWAP(v59);
        const __m256 v61 = _mm256_fmadd_ps(v54, K_one, v58);
        const __m256 v62 = _mm256_fmsub_ps(v54, K_one, v58);
        const __m256 v63 = _mm256_fmadd_ps(K_turn, v60, v55);
        const __m256 v64 = _mm256_fnmadd_ps(K_turn, v60, v55);
        const __m256 v65 = _mm256_add_ps(v22, v61);
        const __m256 v66 = _mm256_sub_ps(v22, v61);
        const __m256 v67 = SWAP(v66);
        const __m256 v68 = _mm256_add_ps(v35, v48);
        const __m256 v69 = _mm256_fmsub_ps(v35, K_one, v48);
        const __m256 v70 = SWAP(v69);
        const __m256 v71 = _mm256_add_ps(v65, v68);
        const __m256 v72 = _mm256_fmsub_ps(v65, K_one, v68);
        const __m256 v73 = _mm256_add_ps(v9, v71);
        const __m256 v74 = _mm256_fnmadd_ps(K_quarter, v71, v9);
        const __m256 v75 = _mm256_fmadd_ps(K_root_5, v72, v74);
        const __m256 v76 = _mm256_fnmadd_ps(K_root_5, v72, v74);
        const __m256 v77 = _mm256_fmadd_ps(K_ratio_5, v70, v67);
        const __m256 v78 = _mm256_fmsub_ps(K_ratio_5, v67, v70);
        const __m256 v79 = _mm256_fmadd_ps(K_sin_5, v77, v75);
        const __m256 v80 = _mm256_fnmadd_ps(K_sin_5, v77, v75);
        const __m256 v81 = _mm256_fmadd_ps(K_sin_5, v78, v76);
        const __m256 v82 = _mm256_fnmadd_ps(K_sin_5, v78, v76);
        const __m256 v83 = _mm256_fmadd_ps(v24, K_one, v63);
        const __m256 v84 = _mm256_fmsub_ps(v24, K_one, v63);
        const __m256 v85 = SWAP(v84);
        const __m256 v86 = _mm256_add_ps(v37, v50);
        const __m256 v87 = _mm256_fmsub_ps(v37, K_one, v50);
        const __m256 v88 = SWAP(v87);
        const __m256 v89 = _mm256_fmadd_ps(v83, K_one, v86);
        const __m256 v90 = _mm256_fmsub_ps(v83, K_one, v86);
        const __m256 v91 = _mm256_add_ps(v11, v89);
        const __m256 v92 = _mm256_fnmadd_ps(K_quarter, v89, v11);
        const __m256 v93 = _mm256_fmadd_ps(K_root_5, v90, v92);
        const __m256 v94 = _mm256_fnmadd_ps(K_root_5, v90, v92);
        const __m256 v95 = _mm256_fmadd_ps(K_ratio_5, v88, v85);
        const __m256 v96 = _mm256_fmsub_ps(K_ratio_5, v85, v88);
        const __m256 v97 = _mm256_fmadd_ps(K_sin_5, v95, v93);
        const __m256 v98 = _mm256_fnmadd_ps(K_sin_5, v95, v93);
        const __m256 v99 = _mm256_fmadd_ps(K_sin_5, v96, v94);
        const __m256 v100 = _mm256_fnmadd_ps(K_sin_5, v96, v94);
        const __m256 v101 = _mm256_fmadd_ps(v23, K_one, v62);
        const __m256 v102 = _mm256_fmsub_ps(v23, K_one, v62);
        const __m256 v103 = SWAP(v102);
        const __m256 v104 = _mm256_add_ps(v36, v49);
        const __m256 v105 = _mm256_sub_ps(v36, v49);
        const __m256 v106 = SWAP(v105);
        const __m256 v107 = _mm256_add_ps(v101, v104);
        const __m256 v108 = _mm256_fmsub_ps(v101, K_one, v104);
        const __m256 v109 = _mm256_add_ps(v10, v107);
        const __m256 v110 = _mm256_fnmadd_ps(K_quarter, v107, v10);
        const __m256 v111 = _mm256_fmadd_ps(K_root_5, v108, v110);
        const __m256 v112 = _mm256_fnmadd_ps(K_root_5, v108, v110);
        const __m256 v113 = _mm256_fmadd_ps(K_ratio_5, v106, v103);
        const __m256 v114 = _mm256_fmsub_ps(K_ratio_5, v103, v106);
        const __m256 v115 = _mm256_fmadd_ps(K_sin_5, v113, v111);
        const __m256 v116 = _mm256_fnmadd_ps(K_sin_5, v113, v111);
        const __m256 v117 = _mm256_fmadd_ps(K_sin_5, v114, v112);
        const __m256 v118 = _mm256_fnmadd_ps(K_sin_5, v114, v112);
        const __m256 v119 = _mm256_add_ps(v25, v64);
        const __m256 v120 = _mm256_fmsub_ps(v25, K_one, v64);
        const __m256 v121 = SWAP(v120);
        const __m256 v122 = _mm256_add_ps(v38, v51);
        const __m256 v123 = _mm256_sub_ps(v38, v51);
        const __m256 v124 = SWAP(v123);
        const __m256 v125 = _mm256_add_ps(v119, v122);
        const __m256 v126 = _mm256_sub_ps(v119, v122);
        const __m256 v127 = _mm256_add_ps(v12, v125);
        const __m256 v128 = _mm256_fnmadd_ps(K_quarter, v125, v12);
        const __m256 v129 = _mm256_fmadd_ps(K_root_5, v126, v128);
        const __m256 v130 = _mm256_fnmadd_ps(K_root_5, v126, v128);
        const __m256 v131 = _mm256_fmadd_ps(K_ratio_5, v124, v121);
        const __m256 v132 = _mm256_fmsub_ps(K_ratio_5, v121, v124);
        const __m256 v133 = _mm256_fmadd_ps(K_sin_5, v131, v129);
        const __m256 v134 = _mm256_fnmadd_ps(K_sin_5, v131, v129);
        const __m256 v135 = _mm256_fmadd_ps(K_sin_5, v132, v130);
        const __m256 v136 = _mm256_fnmadd_ps(K_sin_5, v132, v130);
        const __m256 v137 = PAIRLO(v73, v97);
        const __m256 v138 = PAIRHI(v73, v97);
        const __m256 v139 = PAIRLO(v117, v136);
        const __m256 v140 = PAIRHI(v117, v136);
        const __m256 v141 = LANES_LOW(v137, v139);
        _mm256_storeu_ps((float *)run0, v141);
        const __m256 v142 = LANES_LOW(v138, v140);
        _mm256_storeu_ps((float *)run1, v142);
        const __m256 v143 = LANES_HIGH(v137, v139);
        _mm256_storeu_ps((float *)run2, v143);
        const __m256 v144 = LANES_HIGH(v138, v140);
        _mm256_storeu_ps((float *)run3, v144);
        const __m256 v145 = PAIRLO(v80, v91);
        const __m256 v146 = PAIRHI(v80, v91);
        const __m256 v147 = PAIRLO(v115, v135);
        const __m256 v148 = PAIRHI(v115, v135);
        const __m256 v149 = LANES_LOW(v145, v147);
        _mm256_storeu_ps((float *)(run0 + 32), v149);
        const __m256 v150 = LANES_LOW(v146, v148);
        _mm256_storeu_ps((float *)(run1 + 32), v150);
        const __m256 v151 = LANES_HIGH(v145, v147);
        _mm256_storeu_ps((float *)(run2 + 32), v151);
        const __m256 v152 = LANES_HIGH(v146, v148);
        _mm256_storeu_ps((float *)(run3 + 32), v152);
        const __m256 v153 = PAIRLO(v82, v98);
        const __m256 v154 = PAIRHI(v82, v98);
        const __m256 v155 = PAIRLO(v109, v133);
        const __m256 v156 = PAIRHI(v109, v133);
        const __m256 v157 = LANES_LOW(v153, v155);
        _mm256_storeu_ps((float *)(run0 + 64), v157);
        const __m256 v158 = LANES_LOW(v154, v156);
        _mm256_storeu_ps((float *)(run1 + 64), v158);
        const __m256 v159 = LANES_HIGH(v153, v155);
        _mm256_storeu_ps((float *)(run2 + 64), v159);
        const __m256 v160 = LANES_HIGH(v154, v156);
        _mm256_storeu_ps((float *)(run3 + 64), v160);
        const __m256 v161 = PAIRLO(v81, v100);
        const __m256 v162 = PAIRHI(v81, v100);
        const __m256 v163 = PAIRLO(v116, v127);
        const __m256 v164 = PAIRHI(v116, v127);
        const __m256 v165 = LANES_LOW(v161, v163);
        _mm256_storeu_ps((float *)(run0 + 96), v165);
        const __m256 v166 = LANES_LOW(v162, v164);
        _mm256_storeu_ps((float *)(run1 + 96), v166);
        const __m256 v167 = LANES_HIGH(v161, v163);
        _mm256_storeu_ps((float *)(run2 + 96), v167);
        const __m256 v168 = LANES_HIGH(v162, v164);
        _mm256_storeu_ps((float *)(run3 + 96), v168);
        const __m256 v169 = PAIRLO(v79, v99);
        const __m256 v170 = PAIRHI(v79, v99);
        const __m256 v171 = PAIRLO(v118, v134);
        const __m256 v172 = PAIRHI(v118, v134);
        const __m256 v173 = LANES_LOW(v169, v171);
        _mm256_storeu_ps((float *)(run0 + 128), v173);
        const __m256 v174 = LANES_LOW(v170, v172);
        _mm256_storeu_ps((float *)(run1 + 128), v174);
        const __m256 v175 = LANES_HIGH(v169, v171);
        _mm256_storeu_ps((float *)(run2 + 128), v175);
        const __m256 v176 = LANES_HIGH(v170, v172);
        _mm256_storeu_ps((float *)(run3 + 128), v176);
        in0 += 32; in += 32; in4 += 32; in8 += 32; in12 += 32; in16 += 32; place += 4;
    }
}
