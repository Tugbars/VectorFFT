/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix19_fcp_first_bwd_avx512_f32 - the first stage of FCP, of radix 19.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   The backward DFTs of columns of the caller's array, without twiddles: 19 elements each, S
 *   apart. A turn takes 4 neighbouring columns, and the next turn the 4 after them. in points to
 *   element 1 of the first column and in0 to its element 0, which stands apart where the number
 *   of the column is negative.
 *   The results of a column are one run in the plane W, 20 values, of which the last 1 are
 *   results of other columns and count for nothing. place holds where the runs begin, 4 for each
 *   turn.
 *   The values are interleaved, 4 in a vector. All distances are in bytes.
 *
 * Figures, one turn of the loop: 4 columns
 *   register width         256 bits (ymm): 8 floats in a register, 32 registers
 *   arithmetic             207: 45 add/sub, 9 mul, 153 fused multiply-add, 0 sign flips
 *   shuffles               48
 *   loads / stores         19 / 20
 *   values alive at once   28 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_fcp.exe --isa avx512_f32 --kernel radix19_fcp_first_bwd_avx512_f32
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
static const __m256 J_10 = { -0.9965845f, 0.9965845f, -0.9965845f, 0.9965845f, -0.9965845f, 0.9965845f, -0.9965845f, 0.9965845f };
static const __m256 J_11 = { -0.91577333f, 0.91577333f, -0.91577333f, 0.91577333f, -0.91577333f, 0.91577333f, -0.91577333f, 0.91577333f };
static const __m256 J_12 = { 0.47594739f, -0.47594739f, 0.47594739f, -0.47594739f, 0.47594739f, -0.47594739f, 0.47594739f, -0.47594739f };
static const __m256 J_13 = { 0.6142127f, -0.6142127f, 0.6142127f, -0.6142127f, 0.6142127f, -0.6142127f, 0.6142127f, -0.6142127f };
static const __m256 J_14 = { -0.16459459f, 0.16459459f, -0.16459459f, 0.16459459f, -0.16459459f, 0.16459459f, -0.16459459f, 0.16459459f };
static const __m256 J_15 = { -0.7357239f, 0.7357239f, -0.7357239f, 0.7357239f, -0.7357239f, 0.7357239f, -0.7357239f, 0.7357239f };
static const __m256 J_16 = { 0.8371665f, -0.8371665f, 0.8371665f, -0.8371665f, 0.8371665f, -0.8371665f, 0.8371665f, -0.8371665f };
static const __m256 J_17 = { -0.9694003f, 0.9694003f, -0.9694003f, 0.9694003f, -0.9694003f, 0.9694003f, -0.9694003f, 0.9694003f };
static const __m256 J_18 = { -0.47594739f, 0.47594739f, -0.47594739f, 0.47594739f, -0.47594739f, 0.47594739f, -0.47594739f, 0.47594739f };
static const __m256 J_19 = { -0.6142127f, 0.6142127f, -0.6142127f, 0.6142127f, -0.6142127f, 0.6142127f, -0.6142127f, 0.6142127f };
static const __m256 J_20 = { -0.8371665f, 0.8371665f, -0.8371665f, 0.8371665f, -0.8371665f, 0.8371665f, -0.8371665f, 0.8371665f };
static const __m256 J_9 = { -0.32469947f, 0.32469947f, -0.32469947f, 0.32469947f, -0.32469947f, 0.32469947f, -0.32469947f, 0.32469947f };
static const __m256 K_0 = { 0.94581724f, 0.94581724f, 0.94581724f, 0.94581724f, 0.94581724f, 0.94581724f, 0.94581724f, 0.94581724f };
static const __m256 K_1 = { 0.082579345f, 0.082579345f, 0.082579345f, 0.082579345f, 0.082579345f, 0.082579345f, 0.082579345f, 0.082579345f };
static const __m256 K_2 = { 0.40169542f, 0.40169542f, 0.40169542f, 0.40169542f, 0.40169542f, 0.40169542f, 0.40169542f, 0.40169542f };
static const __m256 K_3 = { 0.87947375f, 0.87947375f, 0.87947375f, 0.87947375f, 0.87947375f, 0.87947375f, 0.87947375f, 0.87947375f };
static const __m256 K_4 = { 0.7891405f, 0.7891405f, 0.7891405f, 0.7891405f, 0.7891405f, 0.7891405f, 0.7891405f, 0.7891405f };
static const __m256 K_5 = { 0.9863613f, 0.9863613f, 0.9863613f, 0.9863613f, 0.9863613f, 0.9863613f, 0.9863613f, 0.9863613f };
static const __m256 K_6 = { 0.67728157f, 0.67728157f, 0.67728157f, 0.67728157f, 0.67728157f, 0.67728157f, 0.67728157f, 0.67728157f };
static const __m256 K_7 = { 0.54694816f, 0.54694816f, 0.54694816f, 0.54694816f, 0.54694816f, 0.54694816f, 0.54694816f, 0.54694816f };
static const __m256 K_8 = { 0.24548549f, 0.24548549f, 0.24548549f, 0.24548549f, 0.24548549f, 0.24548549f, 0.24548549f, 0.24548549f };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix19_fcp_first_bwd_avx512_f32(const char *in0, const char *in, size_t S, const unsigned *place, size_t n, char *W)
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
        const __m256 v1 = _mm256_loadu_ps((const float *)in);
        const __m256 v2 = _mm256_loadu_ps((const float *)(in16 + S));
        const __m256 v3 = _mm256_add_ps(v1, v2);
        const __m256 v4 = _mm256_sub_ps(v1, v2);
        const __m256 v5 = SWAP(v4);
        const __m256 v6 = _mm256_loadu_ps((const float *)(in + S3));
        const __m256 v7 = _mm256_loadu_ps((const float *)(in12 + 2 * S));
        const __m256 v8 = _mm256_add_ps(v6, v7);
        const __m256 v9 = _mm256_sub_ps(v6, v7);
        const __m256 v10 = SWAP(v9);
        const __m256 v11 = _mm256_loadu_ps((const float *)(in12 + S3));
        const __m256 v12 = _mm256_loadu_ps((const float *)(in + 2 * S));
        const __m256 v13 = _mm256_add_ps(v11, v12);
        const __m256 v14 = _mm256_sub_ps(v11, v12);
        const __m256 v15 = SWAP(v14);
        const __m256 v16 = _mm256_loadu_ps((const float *)(in4 + 2 * S));
        const __m256 v17 = _mm256_loadu_ps((const float *)(in8 + S3));
        const __m256 v18 = _mm256_add_ps(v16, v17);
        const __m256 v19 = _mm256_sub_ps(v16, v17);
        const __m256 v20 = SWAP(v19);
        const __m256 v21 = _mm256_loadu_ps((const float *)in8);
        const __m256 v22 = _mm256_loadu_ps((const float *)(in8 + S));
        const __m256 v23 = _mm256_add_ps(v21, v22);
        const __m256 v24 = _mm256_sub_ps(v21, v22);
        const __m256 v25 = SWAP(v24);
        const __m256 v26 = _mm256_loadu_ps((const float *)in16);
        const __m256 v27 = _mm256_loadu_ps((const float *)(in + S));
        const __m256 v28 = _mm256_add_ps(v26, v27);
        const __m256 v29 = _mm256_sub_ps(v26, v27);
        const __m256 v30 = SWAP(v29);
        const __m256 v31 = _mm256_loadu_ps((const float *)(in8 + 2 * S));
        const __m256 v32 = _mm256_loadu_ps((const float *)(in4 + S3));
        const __m256 v33 = _mm256_add_ps(v31, v32);
        const __m256 v34 = _mm256_sub_ps(v31, v32);
        const __m256 v35 = SWAP(v34);
        const __m256 v36 = _mm256_loadu_ps((const float *)(in4 + S));
        const __m256 v37 = _mm256_loadu_ps((const float *)in12);
        const __m256 v38 = _mm256_add_ps(v36, v37);
        const __m256 v39 = _mm256_sub_ps(v36, v37);
        const __m256 v40 = SWAP(v39);
        const __m256 v41 = _mm256_loadu_ps((const float *)in4);
        const __m256 v42 = _mm256_loadu_ps((const float *)(in12 + S));
        const __m256 v43 = _mm256_add_ps(v41, v42);
        const __m256 v44 = _mm256_sub_ps(v41, v42);
        const __m256 v45 = SWAP(v44);
        const __m256 v0 = _mm256_loadu_ps((const float *)in0);
        const __m256 v46 = _mm256_add_ps(v0, v3);
        const __m256 v47 = _mm256_add_ps(v46, v8);
        const __m256 v48 = _mm256_add_ps(v47, v13);
        const __m256 v49 = _mm256_add_ps(v48, v18);
        const __m256 v50 = _mm256_add_ps(v49, v23);
        const __m256 v51 = _mm256_add_ps(v50, v28);
        const __m256 v52 = _mm256_add_ps(v51, v33);
        const __m256 v53 = _mm256_add_ps(v52, v38);
        const __m256 v54 = _mm256_add_ps(v53, v43);
        const __m256 v55 = _mm256_fmadd_ps(K_0, v3, v0);
        const __m256 v56 = _mm256_fnmadd_ps(K_1, v3, v0);
        const __m256 v57 = _mm256_fnmadd_ps(K_2, v3, v0);
        const __m256 v58 = _mm256_fnmadd_ps(K_3, v3, v0);
        const __m256 v59 = _mm256_fmadd_ps(K_4, v3, v0);
        const __m256 v60 = _mm256_fnmadd_ps(K_5, v3, v0);
        const __m256 v61 = _mm256_fnmadd_ps(K_6, v3, v0);
        const __m256 v62 = _mm256_fmadd_ps(K_7, v3, v0);
        const __m256 v63 = _mm256_fmadd_ps(K_8, v3, v0);
        const __m256 v64 = _mm256_fmadd_ps(K_8, v8, v55);
        const __m256 v65 = _mm256_fmadd_ps(K_0, v8, v56);
        const __m256 v66 = _mm256_fnmadd_ps(K_1, v8, v57);
        const __m256 v67 = _mm256_fnmadd_ps(K_2, v8, v58);
        const __m256 v68 = _mm256_fnmadd_ps(K_3, v8, v59);
        const __m256 v69 = _mm256_fmadd_ps(K_4, v8, v60);
        const __m256 v70 = _mm256_fnmadd_ps(K_5, v8, v61);
        const __m256 v71 = _mm256_fnmadd_ps(K_6, v8, v62);
        const __m256 v72 = _mm256_fmadd_ps(K_7, v8, v63);
        const __m256 v73 = _mm256_fmadd_ps(K_7, v13, v64);
        const __m256 v74 = _mm256_fmadd_ps(K_8, v13, v65);
        const __m256 v75 = _mm256_fmadd_ps(K_0, v13, v66);
        const __m256 v76 = _mm256_fnmadd_ps(K_1, v13, v67);
        const __m256 v77 = _mm256_fnmadd_ps(K_2, v13, v68);
        const __m256 v78 = _mm256_fnmadd_ps(K_3, v13, v69);
        const __m256 v79 = _mm256_fmadd_ps(K_4, v13, v70);
        const __m256 v80 = _mm256_fnmadd_ps(K_5, v13, v71);
        const __m256 v81 = _mm256_fnmadd_ps(K_6, v13, v72);
        const __m256 v82 = _mm256_fnmadd_ps(K_6, v18, v73);
        const __m256 v83 = _mm256_fmadd_ps(K_7, v18, v74);
        const __m256 v84 = _mm256_fmadd_ps(K_8, v18, v75);
        const __m256 v85 = _mm256_fmadd_ps(K_0, v18, v76);
        const __m256 v86 = _mm256_fnmadd_ps(K_1, v18, v77);
        const __m256 v87 = _mm256_fnmadd_ps(K_2, v18, v78);
        const __m256 v88 = _mm256_fnmadd_ps(K_3, v18, v79);
        const __m256 v89 = _mm256_fmadd_ps(K_4, v18, v80);
        const __m256 v90 = _mm256_fnmadd_ps(K_5, v18, v81);
        const __m256 v91 = _mm256_fnmadd_ps(K_5, v23, v82);
        const __m256 v92 = _mm256_fnmadd_ps(K_6, v23, v83);
        const __m256 v93 = _mm256_fmadd_ps(K_7, v23, v84);
        const __m256 v94 = _mm256_fmadd_ps(K_8, v23, v85);
        const __m256 v95 = _mm256_fmadd_ps(K_0, v23, v86);
        const __m256 v96 = _mm256_fnmadd_ps(K_1, v23, v87);
        const __m256 v97 = _mm256_fnmadd_ps(K_2, v23, v88);
        const __m256 v98 = _mm256_fnmadd_ps(K_3, v23, v89);
        const __m256 v99 = _mm256_fmadd_ps(K_4, v23, v90);
        const __m256 v100 = _mm256_fmadd_ps(K_4, v28, v91);
        const __m256 v101 = _mm256_fnmadd_ps(K_5, v28, v92);
        const __m256 v102 = _mm256_fnmadd_ps(K_6, v28, v93);
        const __m256 v103 = _mm256_fmadd_ps(K_7, v28, v94);
        const __m256 v104 = _mm256_fmadd_ps(K_8, v28, v95);
        const __m256 v105 = _mm256_fmadd_ps(K_0, v28, v96);
        const __m256 v106 = _mm256_fnmadd_ps(K_1, v28, v97);
        const __m256 v107 = _mm256_fnmadd_ps(K_2, v28, v98);
        const __m256 v108 = _mm256_fnmadd_ps(K_3, v28, v99);
        const __m256 v109 = _mm256_fnmadd_ps(K_3, v33, v100);
        const __m256 v110 = _mm256_fmadd_ps(K_4, v33, v101);
        const __m256 v111 = _mm256_fnmadd_ps(K_5, v33, v102);
        const __m256 v112 = _mm256_fnmadd_ps(K_6, v33, v103);
        const __m256 v113 = _mm256_fmadd_ps(K_7, v33, v104);
        const __m256 v114 = _mm256_fmadd_ps(K_8, v33, v105);
        const __m256 v115 = _mm256_fmadd_ps(K_0, v33, v106);
        const __m256 v116 = _mm256_fnmadd_ps(K_1, v33, v107);
        const __m256 v117 = _mm256_fnmadd_ps(K_2, v33, v108);
        const __m256 v118 = _mm256_fnmadd_ps(K_2, v38, v109);
        const __m256 v119 = _mm256_fnmadd_ps(K_3, v38, v110);
        const __m256 v120 = _mm256_fmadd_ps(K_4, v38, v111);
        const __m256 v121 = _mm256_fnmadd_ps(K_5, v38, v112);
        const __m256 v122 = _mm256_fnmadd_ps(K_6, v38, v113);
        const __m256 v123 = _mm256_fmadd_ps(K_7, v38, v114);
        const __m256 v124 = _mm256_fmadd_ps(K_8, v38, v115);
        const __m256 v125 = _mm256_fmadd_ps(K_0, v38, v116);
        const __m256 v126 = _mm256_fnmadd_ps(K_1, v38, v117);
        const __m256 v127 = _mm256_fnmadd_ps(K_1, v43, v118);
        const __m256 v128 = _mm256_fnmadd_ps(K_2, v43, v119);
        const __m256 v129 = _mm256_fnmadd_ps(K_3, v43, v120);
        const __m256 v130 = _mm256_fmadd_ps(K_4, v43, v121);
        const __m256 v131 = _mm256_fnmadd_ps(K_5, v43, v122);
        const __m256 v132 = _mm256_fnmadd_ps(K_6, v43, v123);
        const __m256 v133 = _mm256_fmadd_ps(K_7, v43, v124);
        const __m256 v134 = _mm256_fmadd_ps(K_8, v43, v125);
        const __m256 v135 = _mm256_fmadd_ps(K_0, v43, v126);
        const __m256 v136 = _mm256_mul_ps(J_9, v5);
        const __m256 v137 = _mm256_mul_ps(J_10, v5);
        const __m256 v138 = _mm256_mul_ps(J_11, v5);
        const __m256 v139 = _mm256_mul_ps(J_12, v5);
        const __m256 v140 = _mm256_mul_ps(J_13, v5);
        const __m256 v141 = _mm256_mul_ps(J_14, v5);
        const __m256 v142 = _mm256_mul_ps(J_15, v5);
        const __m256 v143 = _mm256_mul_ps(J_16, v5);
        const __m256 v144 = _mm256_mul_ps(J_17, v5);
        const __m256 v145 = _mm256_fmadd_ps(J_17, v10, v136);
        const __m256 v146 = _mm256_fmadd_ps(J_9, v10, v137);
        const __m256 v147 = _mm256_fmadd_ps(J_10, v10, v138);
        const __m256 v148 = _mm256_fmadd_ps(J_11, v10, v139);
        const __m256 v149 = _mm256_fnmadd_ps(J_18, v10, v140);
        const __m256 v150 = _mm256_fnmadd_ps(J_19, v10, v141);
        const __m256 v151 = _mm256_fmadd_ps(J_14, v10, v142);
        const __m256 v152 = _mm256_fmadd_ps(J_15, v10, v143);
        const __m256 v153 = _mm256_fnmadd_ps(J_20, v10, v144);
        const __m256 v154 = _mm256_fnmadd_ps(J_20, v15, v145);
        const __m256 v155 = _mm256_fmadd_ps(J_17, v15, v146);
        const __m256 v156 = _mm256_fmadd_ps(J_9, v15, v147);
        const __m256 v157 = _mm256_fmadd_ps(J_10, v15, v148);
        const __m256 v158 = _mm256_fmadd_ps(J_11, v15, v149);
        const __m256 v159 = _mm256_fnmadd_ps(J_18, v15, v150);
        const __m256 v160 = _mm256_fnmadd_ps(J_19, v15, v151);
        const __m256 v161 = _mm256_fmadd_ps(J_14, v15, v152);
        const __m256 v162 = _mm256_fmadd_ps(J_15, v15, v153);
        const __m256 v163 = _mm256_fmadd_ps(J_15, v20, v154);
        const __m256 v164 = _mm256_fnmadd_ps(J_20, v20, v155);
        const __m256 v165 = _mm256_fmadd_ps(J_17, v20, v156);
        const __m256 v166 = _mm256_fmadd_ps(J_9, v20, v157);
        const __m256 v167 = _mm256_fmadd_ps(J_10, v20, v158);
        const __m256 v168 = _mm256_fmadd_ps(J_11, v20, v159);
        const __m256 v169 = _mm256_fnmadd_ps(J_18, v20, v160);
        const __m256 v170 = _mm256_fnmadd_ps(J_19, v20, v161);
        const __m256 v171 = _mm256_fmadd_ps(J_14, v20, v162);
        const __m256 v172 = _mm256_fmadd_ps(J_14, v25, v163);
        const __m256 v173 = _mm256_fmadd_ps(J_15, v25, v164);
        const __m256 v174 = _mm256_fnmadd_ps(J_20, v25, v165);
        const __m256 v175 = _mm256_fmadd_ps(J_17, v25, v166);
        const __m256 v176 = _mm256_fmadd_ps(J_9, v25, v167);
        const __m256 v177 = _mm256_fmadd_ps(J_10, v25, v168);
        const __m256 v178 = _mm256_fmadd_ps(J_11, v25, v169);
        const __m256 v179 = _mm256_fnmadd_ps(J_18, v25, v170);
        const __m256 v180 = _mm256_fnmadd_ps(J_19, v25, v171);
        const __m256 v181 = _mm256_fnmadd_ps(J_19, v30, v172);
        const __m256 v182 = _mm256_fmadd_ps(J_14, v30, v173);
        const __m256 v183 = _mm256_fmadd_ps(J_15, v30, v174);
        const __m256 v184 = _mm256_fnmadd_ps(J_20, v30, v175);
        const __m256 v185 = _mm256_fmadd_ps(J_17, v30, v176);
        const __m256 v186 = _mm256_fmadd_ps(J_9, v30, v177);
        const __m256 v187 = _mm256_fmadd_ps(J_10, v30, v178);
        const __m256 v188 = _mm256_fmadd_ps(J_11, v30, v179);
        const __m256 v189 = _mm256_fnmadd_ps(J_18, v30, v180);
        const __m256 v190 = _mm256_fnmadd_ps(J_18, v35, v181);
        const __m256 v191 = _mm256_fnmadd_ps(J_19, v35, v182);
        const __m256 v192 = _mm256_fmadd_ps(J_14, v35, v183);
        const __m256 v193 = _mm256_fmadd_ps(J_15, v35, v184);
        const __m256 v194 = _mm256_fnmadd_ps(J_20, v35, v185);
        const __m256 v195 = _mm256_fmadd_ps(J_17, v35, v186);
        const __m256 v196 = _mm256_fmadd_ps(J_9, v35, v187);
        const __m256 v197 = _mm256_fmadd_ps(J_10, v35, v188);
        const __m256 v198 = _mm256_fmadd_ps(J_11, v35, v189);
        const __m256 v199 = _mm256_fmadd_ps(J_11, v40, v190);
        const __m256 v200 = _mm256_fnmadd_ps(J_18, v40, v191);
        const __m256 v201 = _mm256_fnmadd_ps(J_19, v40, v192);
        const __m256 v202 = _mm256_fmadd_ps(J_14, v40, v193);
        const __m256 v203 = _mm256_fmadd_ps(J_15, v40, v194);
        const __m256 v204 = _mm256_fnmadd_ps(J_20, v40, v195);
        const __m256 v205 = _mm256_fmadd_ps(J_17, v40, v196);
        const __m256 v206 = _mm256_fmadd_ps(J_9, v40, v197);
        const __m256 v207 = _mm256_fmadd_ps(J_10, v40, v198);
        const __m256 v208 = _mm256_fmadd_ps(J_10, v45, v199);
        const __m256 v209 = _mm256_fmadd_ps(J_11, v45, v200);
        const __m256 v210 = _mm256_fnmadd_ps(J_18, v45, v201);
        const __m256 v211 = _mm256_fnmadd_ps(J_19, v45, v202);
        const __m256 v212 = _mm256_fmadd_ps(J_14, v45, v203);
        const __m256 v213 = _mm256_fmadd_ps(J_15, v45, v204);
        const __m256 v214 = _mm256_fnmadd_ps(J_20, v45, v205);
        const __m256 v215 = _mm256_fmadd_ps(J_17, v45, v206);
        const __m256 v216 = _mm256_fmadd_ps(J_9, v45, v207);
        const __m256 v217 = _mm256_add_ps(v127, v208);
        const __m256 v218 = _mm256_sub_ps(v127, v208);
        const __m256 v219 = _mm256_add_ps(v128, v209);
        const __m256 v220 = _mm256_sub_ps(v128, v209);
        const __m256 v221 = _mm256_add_ps(v129, v210);
        const __m256 v222 = _mm256_sub_ps(v129, v210);
        const __m256 v223 = _mm256_add_ps(v130, v211);
        const __m256 v224 = _mm256_sub_ps(v130, v211);
        const __m256 v225 = _mm256_add_ps(v131, v212);
        const __m256 v226 = _mm256_sub_ps(v131, v212);
        const __m256 v227 = _mm256_add_ps(v132, v213);
        const __m256 v228 = _mm256_sub_ps(v132, v213);
        const __m256 v229 = _mm256_add_ps(v133, v214);
        const __m256 v230 = _mm256_sub_ps(v133, v214);
        const __m256 v231 = _mm256_add_ps(v134, v215);
        const __m256 v232 = _mm256_sub_ps(v134, v215);
        const __m256 v233 = _mm256_add_ps(v135, v216);
        const __m256 v234 = _mm256_sub_ps(v135, v216);
        const __m256 v235 = PAIRLO(v54, v217);
        const __m256 v236 = PAIRHI(v54, v217);
        const __m256 v237 = PAIRLO(v226, v232);
        const __m256 v238 = PAIRHI(v226, v232);
        const __m256 v239 = LANES_LOW(v235, v237);
        _mm256_storeu_ps((float *)run0, v239);
        const __m256 v240 = LANES_LOW(v236, v238);
        _mm256_storeu_ps((float *)run1, v240);
        const __m256 v241 = LANES_HIGH(v235, v237);
        _mm256_storeu_ps((float *)run2, v241);
        const __m256 v242 = LANES_HIGH(v236, v238);
        _mm256_storeu_ps((float *)run3, v242);
        const __m256 v243 = PAIRLO(v233, v219);
        const __m256 v244 = PAIRHI(v233, v219);
        const __m256 v245 = PAIRLO(v221, v229);
        const __m256 v246 = PAIRHI(v221, v229);
        const __m256 v247 = LANES_LOW(v243, v245);
        _mm256_storeu_ps((float *)(run0 + 32), v247);
        const __m256 v248 = LANES_LOW(v244, v246);
        _mm256_storeu_ps((float *)(run1 + 32), v248);
        const __m256 v249 = LANES_HIGH(v243, v245);
        _mm256_storeu_ps((float *)(run2 + 32), v249);
        const __m256 v250 = LANES_HIGH(v244, v246);
        _mm256_storeu_ps((float *)(run3 + 32), v250);
        const __m256 v251 = PAIRLO(v224, v227);
        const __m256 v252 = PAIRHI(v224, v227);
        const __m256 v253 = PAIRLO(v228, v223);
        const __m256 v254 = PAIRHI(v228, v223);
        const __m256 v255 = LANES_LOW(v251, v253);
        _mm256_storeu_ps((float *)(run0 + 64), v255);
        const __m256 v256 = LANES_LOW(v252, v254);
        _mm256_storeu_ps((float *)(run1 + 64), v256);
        const __m256 v257 = LANES_HIGH(v251, v253);
        _mm256_storeu_ps((float *)(run2 + 64), v257);
        const __m256 v258 = LANES_HIGH(v252, v254);
        _mm256_storeu_ps((float *)(run3 + 64), v258);
        const __m256 v259 = PAIRLO(v230, v222);
        const __m256 v260 = PAIRHI(v230, v222);
        const __m256 v261 = PAIRLO(v220, v234);
        const __m256 v262 = PAIRHI(v220, v234);
        const __m256 v263 = LANES_LOW(v259, v261);
        _mm256_storeu_ps((float *)(run0 + 96), v263);
        const __m256 v264 = LANES_LOW(v260, v262);
        _mm256_storeu_ps((float *)(run1 + 96), v264);
        const __m256 v265 = LANES_HIGH(v259, v261);
        _mm256_storeu_ps((float *)(run2 + 96), v265);
        const __m256 v266 = LANES_HIGH(v260, v262);
        _mm256_storeu_ps((float *)(run3 + 96), v266);
        const __m256 v267 = PAIRLO(v231, v225);
        const __m256 v268 = PAIRHI(v231, v225);
        const __m256 v269 = PAIRHI(v218, v218);
        const __m256 v270 = LANES_LOW(v267, v218);
        _mm256_storeu_ps((float *)(run0 + 128), v270);
        const __m256 v271 = LANES_LOW(v268, v269);
        _mm256_storeu_ps((float *)(run1 + 128), v271);
        const __m256 v272 = LANES_HIGH(v267, v218);
        _mm256_storeu_ps((float *)(run2 + 128), v272);
        const __m256 v273 = LANES_HIGH(v268, v269);
        _mm256_storeu_ps((float *)(run3 + 128), v273);
        in0 += 32; in += 32; in4 += 32; in8 += 32; in12 += 32; in16 += 32; place += 4;
    }
}
