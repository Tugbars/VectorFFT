/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix28_fcp_first_bwd_avx512_f32 - the first stage of FCP, of radix 28.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   The backward DFTs of columns of the caller's array, without twiddles: 28 elements each, S
 *   apart. A turn takes 4 neighbouring columns, and the next turn the 4 after them. in points to
 *   element 1 of the first column and in0 to its element 0, which stands apart where the number
 *   of the column is negative.
 *   The results of a column are one run in the plane W, 28 values. place holds where the runs
 *   begin, 4 for each turn.
 *   The values are interleaved, 4 in a vector. All distances are in bytes.
 *   The transform is one of 4 x 7 points. The two numbers are coprime, so there are no twiddles
 *   between the two steps.
 *
 * Figures, one turn of the loop: 4 columns
 *   register width         256 bits (ymm): 8 floats in a register, 32 registers
 *   arithmetic             176: 78 add/sub, 0 mul, 98 fused multiply-add, 0 sign flips
 *   shuffles               75
 *   loads / stores         28 / 28
 *   values alive at once   34 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_fcp.exe --isa avx512_f32 --kernel radix28_fcp_first_bwd_avx512_f32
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
static const __m256 K_turn = { -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix28_fcp_first_bwd_avx512_f32(const char *in0, const char *in, size_t S, const unsigned *place, size_t n, char *W)
{
    const size_t S3 = 3 * S;
    const char *in4 = in + 4 * S;
    const char *in8 = in + 8 * S;
    const char *in12 = in + 12 * S;
    const char *in16 = in + 16 * S;
    const char *in20 = in + 20 * S;
    const char *in24 = in + 24 * S;
#pragma GCC unroll 1
    for (; n; n--) {
        char *const run0 = W + place[0];
        char *const run1 = W + place[1];
        char *const run2 = W + place[2];
        char *const run3 = W + place[3];
        const __m256 v0 = _mm256_loadu_ps((const float *)in0);
        const __m256 v1 = _mm256_loadu_ps((const float *)(in12 + S));
        const __m256 v2 = _mm256_add_ps(v0, v1);
        const __m256 v3 = _mm256_sub_ps(v0, v1);
        const __m256 v4 = _mm256_loadu_ps((const float *)(in4 + 2 * S));
        const __m256 v5 = _mm256_loadu_ps((const float *)in20);
        const __m256 v6 = _mm256_add_ps(v4, v5);
        const __m256 v7 = _mm256_sub_ps(v4, v5);
        const __m256 v8 = SWAP(v7);
        const __m256 v9 = _mm256_add_ps(v2, v6);
        const __m256 v10 = _mm256_sub_ps(v2, v6);
        const __m256 v11 = _mm256_fmadd_ps(K_turn, v8, v3);
        const __m256 v12 = _mm256_fnmadd_ps(K_turn, v8, v3);
        const __m256 v13 = _mm256_loadu_ps((const float *)(in + S3));
        const __m256 v14 = _mm256_loadu_ps((const float *)(in16 + S));
        const __m256 v15 = _mm256_add_ps(v13, v14);
        const __m256 v16 = _mm256_sub_ps(v13, v14);
        const __m256 v17 = _mm256_loadu_ps((const float *)(in8 + 2 * S));
        const __m256 v18 = _mm256_loadu_ps((const float *)in24);
        const __m256 v19 = _mm256_add_ps(v17, v18);
        const __m256 v20 = _mm256_sub_ps(v17, v18);
        const __m256 v21 = SWAP(v20);
        const __m256 v22 = _mm256_add_ps(v15, v19);
        const __m256 v23 = _mm256_sub_ps(v15, v19);
        const __m256 v24 = _mm256_fmadd_ps(K_turn, v21, v16);
        const __m256 v25 = _mm256_fnmadd_ps(K_turn, v21, v16);
        const __m256 v26 = _mm256_loadu_ps((const float *)(in4 + S3));
        const __m256 v27 = _mm256_loadu_ps((const float *)(in20 + S));
        const __m256 v28 = _mm256_add_ps(v26, v27);
        const __m256 v29 = _mm256_sub_ps(v26, v27);
        const __m256 v30 = _mm256_loadu_ps((const float *)(in12 + 2 * S));
        const __m256 v31 = _mm256_loadu_ps((const float *)in);
        const __m256 v32 = _mm256_add_ps(v30, v31);
        const __m256 v33 = _mm256_sub_ps(v30, v31);
        const __m256 v34 = SWAP(v33);
        const __m256 v35 = _mm256_add_ps(v28, v32);
        const __m256 v36 = _mm256_sub_ps(v28, v32);
        const __m256 v37 = _mm256_fmadd_ps(K_turn, v34, v29);
        const __m256 v38 = _mm256_fnmadd_ps(K_turn, v34, v29);
        const __m256 v39 = _mm256_loadu_ps((const float *)(in8 + S3));
        const __m256 v40 = _mm256_loadu_ps((const float *)(in24 + S));
        const __m256 v41 = _mm256_add_ps(v39, v40);
        const __m256 v42 = _mm256_sub_ps(v39, v40);
        const __m256 v43 = _mm256_loadu_ps((const float *)(in16 + 2 * S));
        const __m256 v44 = _mm256_loadu_ps((const float *)in4);
        const __m256 v45 = _mm256_add_ps(v43, v44);
        const __m256 v46 = _mm256_sub_ps(v43, v44);
        const __m256 v47 = SWAP(v46);
        const __m256 v48 = _mm256_add_ps(v41, v45);
        const __m256 v49 = _mm256_sub_ps(v41, v45);
        const __m256 v50 = _mm256_fmadd_ps(K_turn, v47, v42);
        const __m256 v51 = _mm256_fnmadd_ps(K_turn, v47, v42);
        const __m256 v52 = _mm256_loadu_ps((const float *)(in12 + S3));
        const __m256 v53 = _mm256_loadu_ps((const float *)(in + S));
        const __m256 v54 = _mm256_add_ps(v52, v53);
        const __m256 v55 = _mm256_sub_ps(v52, v53);
        const __m256 v56 = _mm256_loadu_ps((const float *)(in20 + 2 * S));
        const __m256 v57 = _mm256_loadu_ps((const float *)in8);
        const __m256 v58 = _mm256_add_ps(v56, v57);
        const __m256 v59 = _mm256_sub_ps(v56, v57);
        const __m256 v60 = SWAP(v59);
        const __m256 v61 = _mm256_add_ps(v54, v58);
        const __m256 v62 = _mm256_sub_ps(v54, v58);
        const __m256 v63 = _mm256_fmadd_ps(K_turn, v60, v55);
        const __m256 v64 = _mm256_fnmadd_ps(K_turn, v60, v55);
        const __m256 v65 = _mm256_loadu_ps((const float *)(in16 + S3));
        const __m256 v66 = _mm256_loadu_ps((const float *)(in4 + S));
        const __m256 v67 = _mm256_add_ps(v65, v66);
        const __m256 v68 = _mm256_sub_ps(v65, v66);
        const __m256 v69 = _mm256_loadu_ps((const float *)(in24 + 2 * S));
        const __m256 v70 = _mm256_loadu_ps((const float *)in12);
        const __m256 v71 = _mm256_add_ps(v69, v70);
        const __m256 v72 = _mm256_sub_ps(v69, v70);
        const __m256 v73 = SWAP(v72);
        const __m256 v74 = _mm256_add_ps(v67, v71);
        const __m256 v75 = _mm256_sub_ps(v67, v71);
        const __m256 v76 = _mm256_fmadd_ps(K_turn, v73, v68);
        const __m256 v77 = _mm256_fnmadd_ps(K_turn, v73, v68);
        const __m256 v78 = _mm256_loadu_ps((const float *)(in20 + S3));
        const __m256 v79 = _mm256_loadu_ps((const float *)(in8 + S));
        const __m256 v80 = _mm256_add_ps(v78, v79);
        const __m256 v81 = _mm256_sub_ps(v78, v79);
        const __m256 v82 = _mm256_loadu_ps((const float *)(in + 2 * S));
        const __m256 v83 = _mm256_loadu_ps((const float *)in16);
        const __m256 v84 = _mm256_add_ps(v82, v83);
        const __m256 v85 = _mm256_sub_ps(v82, v83);
        const __m256 v86 = SWAP(v85);
        const __m256 v87 = _mm256_add_ps(v80, v84);
        const __m256 v88 = _mm256_sub_ps(v80, v84);
        const __m256 v89 = _mm256_fmadd_ps(K_turn, v86, v81);
        const __m256 v90 = _mm256_fnmadd_ps(K_turn, v86, v81);
        const __m256 v91 = _mm256_add_ps(v22, v87);
        const __m256 v92 = _mm256_sub_ps(v22, v87);
        const __m256 v93 = SWAP(v92);
        const __m256 v94 = _mm256_add_ps(v35, v74);
        const __m256 v95 = _mm256_sub_ps(v35, v74);
        const __m256 v96 = SWAP(v95);
        const __m256 v97 = _mm256_add_ps(v48, v61);
        const __m256 v98 = _mm256_sub_ps(v48, v61);
        const __m256 v99 = SWAP(v98);
        const __m256 v100 = _mm256_add_ps(v94, v97);
        const __m256 v101 = _mm256_add_ps(v91, v100);
        const __m256 v102 = _mm256_add_ps(v9, v101);
        const __m256 v103 = _mm256_fmadd_ps(K_cos_7_1, v91, v9);
        const __m256 v104 = _mm256_fmadd_ps(K_cos_7_2, v94, v103);
        const __m256 v105 = _mm256_fmadd_ps(K_cos_7_3, v97, v104);
        const __m256 v106 = _mm256_fmadd_ps(K_ratio_7_1_2, v96, v93);
        const __m256 v107 = _mm256_fmadd_ps(K_ratio_7_1_3, v99, v106);
        const __m256 v108 = _mm256_fmadd_ps(K_sin_7_1, v107, v105);
        const __m256 v109 = _mm256_fnmadd_ps(K_sin_7_1, v107, v105);
        const __m256 v110 = _mm256_fmadd_ps(K_cos_7_2, v91, v9);
        const __m256 v111 = _mm256_fmadd_ps(K_cos_7_3, v94, v110);
        const __m256 v112 = _mm256_fmadd_ps(K_cos_7_1, v97, v111);
        const __m256 v113 = _mm256_fmadd_ps(K_ratio_7_2_2, v96, v93);
        const __m256 v114 = _mm256_fmadd_ps(K_ratio_7_2_3, v99, v113);
        const __m256 v115 = _mm256_fmadd_ps(K_sin_7_2, v114, v112);
        const __m256 v116 = _mm256_fnmadd_ps(K_sin_7_2, v114, v112);
        const __m256 v117 = _mm256_fmadd_ps(K_cos_7_3, v91, v9);
        const __m256 v118 = _mm256_fmadd_ps(K_cos_7_1, v94, v117);
        const __m256 v119 = _mm256_fmadd_ps(K_cos_7_2, v97, v118);
        const __m256 v120 = _mm256_fmadd_ps(K_ratio_7_3_2, v96, v93);
        const __m256 v121 = _mm256_fmadd_ps(K_ratio_7_3_3, v99, v120);
        const __m256 v122 = _mm256_fmadd_ps(K_sin_7_3, v121, v119);
        const __m256 v123 = _mm256_fnmadd_ps(K_sin_7_3, v121, v119);
        const __m256 v124 = _mm256_add_ps(v24, v89);
        const __m256 v125 = _mm256_sub_ps(v24, v89);
        const __m256 v126 = SWAP(v125);
        const __m256 v127 = _mm256_add_ps(v37, v76);
        const __m256 v128 = _mm256_sub_ps(v37, v76);
        const __m256 v129 = SWAP(v128);
        const __m256 v130 = _mm256_add_ps(v50, v63);
        const __m256 v131 = _mm256_sub_ps(v50, v63);
        const __m256 v132 = SWAP(v131);
        const __m256 v133 = _mm256_add_ps(v127, v130);
        const __m256 v134 = _mm256_add_ps(v124, v133);
        const __m256 v135 = _mm256_add_ps(v11, v134);
        const __m256 v136 = _mm256_fmadd_ps(K_cos_7_1, v124, v11);
        const __m256 v137 = _mm256_fmadd_ps(K_cos_7_2, v127, v136);
        const __m256 v138 = _mm256_fmadd_ps(K_cos_7_3, v130, v137);
        const __m256 v139 = _mm256_fmadd_ps(K_ratio_7_1_2, v129, v126);
        const __m256 v140 = _mm256_fmadd_ps(K_ratio_7_1_3, v132, v139);
        const __m256 v141 = _mm256_fmadd_ps(K_sin_7_1, v140, v138);
        const __m256 v142 = _mm256_fnmadd_ps(K_sin_7_1, v140, v138);
        const __m256 v143 = _mm256_fmadd_ps(K_cos_7_2, v124, v11);
        const __m256 v144 = _mm256_fmadd_ps(K_cos_7_3, v127, v143);
        const __m256 v145 = _mm256_fmadd_ps(K_cos_7_1, v130, v144);
        const __m256 v146 = _mm256_fmadd_ps(K_ratio_7_2_2, v129, v126);
        const __m256 v147 = _mm256_fmadd_ps(K_ratio_7_2_3, v132, v146);
        const __m256 v148 = _mm256_fmadd_ps(K_sin_7_2, v147, v145);
        const __m256 v149 = _mm256_fnmadd_ps(K_sin_7_2, v147, v145);
        const __m256 v150 = _mm256_fmadd_ps(K_cos_7_3, v124, v11);
        const __m256 v151 = _mm256_fmadd_ps(K_cos_7_1, v127, v150);
        const __m256 v152 = _mm256_fmadd_ps(K_cos_7_2, v130, v151);
        const __m256 v153 = _mm256_fmadd_ps(K_ratio_7_3_2, v129, v126);
        const __m256 v154 = _mm256_fmadd_ps(K_ratio_7_3_3, v132, v153);
        const __m256 v155 = _mm256_fmadd_ps(K_sin_7_3, v154, v152);
        const __m256 v156 = _mm256_fnmadd_ps(K_sin_7_3, v154, v152);
        const __m256 v157 = _mm256_add_ps(v23, v88);
        const __m256 v158 = _mm256_sub_ps(v23, v88);
        const __m256 v159 = SWAP(v158);
        const __m256 v160 = _mm256_add_ps(v36, v75);
        const __m256 v161 = _mm256_sub_ps(v36, v75);
        const __m256 v162 = SWAP(v161);
        const __m256 v163 = _mm256_add_ps(v49, v62);
        const __m256 v164 = _mm256_sub_ps(v49, v62);
        const __m256 v165 = SWAP(v164);
        const __m256 v166 = _mm256_add_ps(v160, v163);
        const __m256 v167 = _mm256_add_ps(v157, v166);
        const __m256 v168 = _mm256_add_ps(v10, v167);
        const __m256 v169 = _mm256_fmadd_ps(K_cos_7_1, v157, v10);
        const __m256 v170 = _mm256_fmadd_ps(K_cos_7_2, v160, v169);
        const __m256 v171 = _mm256_fmadd_ps(K_cos_7_3, v163, v170);
        const __m256 v172 = _mm256_fmadd_ps(K_ratio_7_1_2, v162, v159);
        const __m256 v173 = _mm256_fmadd_ps(K_ratio_7_1_3, v165, v172);
        const __m256 v174 = _mm256_fmadd_ps(K_sin_7_1, v173, v171);
        const __m256 v175 = _mm256_fnmadd_ps(K_sin_7_1, v173, v171);
        const __m256 v176 = _mm256_fmadd_ps(K_cos_7_2, v157, v10);
        const __m256 v177 = _mm256_fmadd_ps(K_cos_7_3, v160, v176);
        const __m256 v178 = _mm256_fmadd_ps(K_cos_7_1, v163, v177);
        const __m256 v179 = _mm256_fmadd_ps(K_ratio_7_2_2, v162, v159);
        const __m256 v180 = _mm256_fmadd_ps(K_ratio_7_2_3, v165, v179);
        const __m256 v181 = _mm256_fmadd_ps(K_sin_7_2, v180, v178);
        const __m256 v182 = _mm256_fnmadd_ps(K_sin_7_2, v180, v178);
        const __m256 v183 = _mm256_fmadd_ps(K_cos_7_3, v157, v10);
        const __m256 v184 = _mm256_fmadd_ps(K_cos_7_1, v160, v183);
        const __m256 v185 = _mm256_fmadd_ps(K_cos_7_2, v163, v184);
        const __m256 v186 = _mm256_fmadd_ps(K_ratio_7_3_2, v162, v159);
        const __m256 v187 = _mm256_fmadd_ps(K_ratio_7_3_3, v165, v186);
        const __m256 v188 = _mm256_fmadd_ps(K_sin_7_3, v187, v185);
        const __m256 v189 = _mm256_fnmadd_ps(K_sin_7_3, v187, v185);
        const __m256 v190 = _mm256_add_ps(v25, v90);
        const __m256 v191 = _mm256_sub_ps(v25, v90);
        const __m256 v192 = SWAP(v191);
        const __m256 v193 = _mm256_add_ps(v38, v77);
        const __m256 v194 = _mm256_sub_ps(v38, v77);
        const __m256 v195 = SWAP(v194);
        const __m256 v196 = _mm256_add_ps(v51, v64);
        const __m256 v197 = _mm256_sub_ps(v51, v64);
        const __m256 v198 = SWAP(v197);
        const __m256 v199 = _mm256_add_ps(v193, v196);
        const __m256 v200 = _mm256_add_ps(v190, v199);
        const __m256 v201 = _mm256_add_ps(v12, v200);
        const __m256 v202 = _mm256_fmadd_ps(K_cos_7_1, v190, v12);
        const __m256 v203 = _mm256_fmadd_ps(K_cos_7_2, v193, v202);
        const __m256 v204 = _mm256_fmadd_ps(K_cos_7_3, v196, v203);
        const __m256 v205 = _mm256_fmadd_ps(K_ratio_7_1_2, v195, v192);
        const __m256 v206 = _mm256_fmadd_ps(K_ratio_7_1_3, v198, v205);
        const __m256 v207 = _mm256_fmadd_ps(K_sin_7_1, v206, v204);
        const __m256 v208 = _mm256_fnmadd_ps(K_sin_7_1, v206, v204);
        const __m256 v209 = _mm256_fmadd_ps(K_cos_7_2, v190, v12);
        const __m256 v210 = _mm256_fmadd_ps(K_cos_7_3, v193, v209);
        const __m256 v211 = _mm256_fmadd_ps(K_cos_7_1, v196, v210);
        const __m256 v212 = _mm256_fmadd_ps(K_ratio_7_2_2, v195, v192);
        const __m256 v213 = _mm256_fmadd_ps(K_ratio_7_2_3, v198, v212);
        const __m256 v214 = _mm256_fmadd_ps(K_sin_7_2, v213, v211);
        const __m256 v215 = _mm256_fnmadd_ps(K_sin_7_2, v213, v211);
        const __m256 v216 = _mm256_fmadd_ps(K_cos_7_3, v190, v12);
        const __m256 v217 = _mm256_fmadd_ps(K_cos_7_1, v193, v216);
        const __m256 v218 = _mm256_fmadd_ps(K_cos_7_2, v196, v217);
        const __m256 v219 = _mm256_fmadd_ps(K_ratio_7_3_2, v195, v192);
        const __m256 v220 = _mm256_fmadd_ps(K_ratio_7_3_3, v198, v219);
        const __m256 v221 = _mm256_fmadd_ps(K_sin_7_3, v220, v218);
        const __m256 v222 = _mm256_fnmadd_ps(K_sin_7_3, v220, v218);
        const __m256 v223 = PAIRLO(v102, v141);
        const __m256 v224 = PAIRHI(v102, v141);
        const __m256 v225 = PAIRLO(v181, v221);
        const __m256 v226 = PAIRHI(v181, v221);
        const __m256 v227 = LANES_LOW(v223, v225);
        _mm256_storeu_ps((float *)run0, v227);
        const __m256 v228 = LANES_LOW(v224, v226);
        _mm256_storeu_ps((float *)run1, v228);
        const __m256 v229 = LANES_HIGH(v223, v225);
        _mm256_storeu_ps((float *)run2, v229);
        const __m256 v230 = LANES_HIGH(v224, v226);
        _mm256_storeu_ps((float *)run3, v230);
        const __m256 v231 = PAIRLO(v123, v149);
        const __m256 v232 = PAIRHI(v123, v149);
        const __m256 v233 = PAIRLO(v175, v201);
        const __m256 v234 = PAIRHI(v175, v201);
        const __m256 v235 = LANES_LOW(v231, v233);
        _mm256_storeu_ps((float *)(run0 + 32), v235);
        const __m256 v236 = LANES_LOW(v232, v234);
        _mm256_storeu_ps((float *)(run1 + 32), v236);
        const __m256 v237 = LANES_HIGH(v231, v233);
        _mm256_storeu_ps((float *)(run2 + 32), v237);
        const __m256 v238 = LANES_HIGH(v232, v234);
        _mm256_storeu_ps((float *)(run3 + 32), v238);
        const __m256 v239 = PAIRLO(v108, v148);
        const __m256 v240 = PAIRHI(v108, v148);
        const __m256 v241 = PAIRLO(v188, v222);
        const __m256 v242 = PAIRHI(v188, v222);
        const __m256 v243 = LANES_LOW(v239, v241);
        _mm256_storeu_ps((float *)(run0 + 64), v243);
        const __m256 v244 = LANES_LOW(v240, v242);
        _mm256_storeu_ps((float *)(run1 + 64), v244);
        const __m256 v245 = LANES_HIGH(v239, v241);
        _mm256_storeu_ps((float *)(run2 + 64), v245);
        const __m256 v246 = LANES_HIGH(v240, v242);
        _mm256_storeu_ps((float *)(run3 + 64), v246);
        const __m256 v247 = PAIRLO(v116, v142);
        const __m256 v248 = PAIRHI(v116, v142);
        const __m256 v249 = PAIRLO(v168, v207);
        const __m256 v250 = PAIRHI(v168, v207);
        const __m256 v251 = LANES_LOW(v247, v249);
        _mm256_storeu_ps((float *)(run0 + 96), v251);
        const __m256 v252 = LANES_LOW(v248, v250);
        _mm256_storeu_ps((float *)(run1 + 96), v252);
        const __m256 v253 = LANES_HIGH(v247, v249);
        _mm256_storeu_ps((float *)(run2 + 96), v253);
        const __m256 v254 = LANES_HIGH(v248, v250);
        _mm256_storeu_ps((float *)(run3 + 96), v254);
        const __m256 v255 = PAIRLO(v115, v155);
        const __m256 v256 = PAIRHI(v115, v155);
        const __m256 v257 = PAIRLO(v189, v215);
        const __m256 v258 = PAIRHI(v189, v215);
        const __m256 v259 = LANES_LOW(v255, v257);
        _mm256_storeu_ps((float *)(run0 + 128), v259);
        const __m256 v260 = LANES_LOW(v256, v258);
        _mm256_storeu_ps((float *)(run1 + 128), v260);
        const __m256 v261 = LANES_HIGH(v255, v257);
        _mm256_storeu_ps((float *)(run2 + 128), v261);
        const __m256 v262 = LANES_HIGH(v256, v258);
        _mm256_storeu_ps((float *)(run3 + 128), v262);
        const __m256 v263 = PAIRLO(v109, v135);
        const __m256 v264 = PAIRHI(v109, v135);
        const __m256 v265 = PAIRLO(v174, v214);
        const __m256 v266 = PAIRHI(v174, v214);
        const __m256 v267 = LANES_LOW(v263, v265);
        _mm256_storeu_ps((float *)(run0 + 160), v267);
        const __m256 v268 = LANES_LOW(v264, v266);
        _mm256_storeu_ps((float *)(run1 + 160), v268);
        const __m256 v269 = LANES_HIGH(v263, v265);
        _mm256_storeu_ps((float *)(run2 + 160), v269);
        const __m256 v270 = LANES_HIGH(v264, v266);
        _mm256_storeu_ps((float *)(run3 + 160), v270);
        const __m256 v271 = PAIRLO(v122, v156);
        const __m256 v272 = PAIRHI(v122, v156);
        const __m256 v273 = PAIRLO(v182, v208);
        const __m256 v274 = PAIRHI(v182, v208);
        const __m256 v275 = LANES_LOW(v271, v273);
        _mm256_storeu_ps((float *)(run0 + 192), v275);
        const __m256 v276 = LANES_LOW(v272, v274);
        _mm256_storeu_ps((float *)(run1 + 192), v276);
        const __m256 v277 = LANES_HIGH(v271, v273);
        _mm256_storeu_ps((float *)(run2 + 192), v277);
        const __m256 v278 = LANES_HIGH(v272, v274);
        _mm256_storeu_ps((float *)(run3 + 192), v278);
        in0 += 32; in += 32; in4 += 32; in8 += 32; in12 += 32; in16 += 32; in20 += 32; in24 += 32; place += 4;
    }
}
