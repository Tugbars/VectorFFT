/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix24_fcp_first_bwd_avx512_f32 - the first stage of FCP, of radix 24.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   The backward DFTs of columns of the caller's array, without twiddles: 24 elements each, S
 *   apart. A turn takes 4 neighbouring columns, and the next turn the 4 after them. in points to
 *   element 1 of the first column and in0 to its element 0, which stands apart where the number
 *   of the column is negative.
 *   The results of a column are one run in the plane W, 24 values. place holds where the runs
 *   begin, 4 for each turn.
 *   The values are interleaved, 4 in a vector. All distances are in bytes.
 *   The transform is one of 8 x 3 points. The two numbers are coprime, so there are no twiddles
 *   between the two steps.
 *
 * Figures, one turn of the loop: 4 columns
 *   register width         256 bits (ymm): 8 floats in a register, 32 registers
 *   arithmetic             126: 39 add/sub, 0 mul, 87 fused multiply-add, 0 sign flips
 *   shuffles               65
 *   loads / stores         24 / 24
 *   values alive at once   25 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_fcp.exe --isa avx512_f32 --kernel radix24_fcp_first_bwd_avx512_f32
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
static const __m256 K_half = { 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f };
static const __m256 K_sin_3 = { -0.8660254f, 0.8660254f, -0.8660254f, 0.8660254f, -0.8660254f, 0.8660254f, -0.8660254f, 0.8660254f };
static const __m256 K_sqrt_half = { 0.70710678f, 0.70710678f, 0.70710678f, 0.70710678f, 0.70710678f, 0.70710678f, 0.70710678f, 0.70710678f };
static const __m256 K_turn = { -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix24_fcp_first_bwd_avx512_f32(const char *in0, const char *in, size_t S, const unsigned *place, size_t n, char *W)
{
    const size_t S3 = 3 * S;
    const char *in4 = in + 4 * S;
    const char *in8 = in + 8 * S;
    const char *in12 = in + 12 * S;
    const char *in16 = in + 16 * S;
    const char *in20 = in + 20 * S;
#pragma GCC unroll 1
    for (; n; n--) {
        char *const run0 = W + place[0];
        char *const run1 = W + place[1];
        char *const run2 = W + place[2];
        char *const run3 = W + place[3];
        const __m256 v0 = _mm256_loadu_ps((const float *)in0);
        const __m256 v1 = _mm256_loadu_ps((const float *)(in8 + S3));
        const __m256 v2 = _mm256_fmadd_ps(v0, K_one, v1);
        const __m256 v3 = _mm256_sub_ps(v0, v1);
        const __m256 v4 = _mm256_loadu_ps((const float *)(in4 + S));
        const __m256 v5 = _mm256_loadu_ps((const float *)(in16 + S));
        const __m256 v6 = _mm256_add_ps(v4, v5);
        const __m256 v7 = _mm256_fmsub_ps(v4, K_one, v5);
        const __m256 v8 = SWAP(v7);
        const __m256 v9 = _mm256_add_ps(v2, v6);
        const __m256 v10 = _mm256_sub_ps(v2, v6);
        const __m256 v11 = _mm256_fmadd_ps(K_turn, v8, v3);
        const __m256 v12 = _mm256_fnmadd_ps(K_turn, v8, v3);
        const __m256 v13 = _mm256_loadu_ps((const float *)(in + 2 * S));
        const __m256 v14 = _mm256_loadu_ps((const float *)in20);
        const __m256 v15 = _mm256_fmadd_ps(v13, K_one, v14);
        const __m256 v16 = _mm256_fmsub_ps(v13, K_one, v14);
        const __m256 v17 = SWAP(v16);
        const __m256 v18 = _mm256_loadu_ps((const float *)in8);
        const __m256 v19 = _mm256_loadu_ps((const float *)(in12 + 2 * S));
        const __m256 v20 = _mm256_fmadd_ps(v18, K_one, v19);
        const __m256 v21 = _mm256_fmsub_ps(v18, K_one, v19);
        const __m256 v22 = SWAP(v21);
        const __m256 v23 = _mm256_fmadd_ps(v15, K_one, v20);
        const __m256 v24 = _mm256_sub_ps(v15, v20);
        const __m256 v25 = _mm256_sub_ps(v17, v22);
        const __m256 v26 = _mm256_add_ps(v17, v22);
        const __m256 v27 = _mm256_fmadd_ps(v9, K_one, v23);
        const __m256 v28 = _mm256_fmsub_ps(v9, K_one, v23);
        const __m256 v29 = _mm256_fmadd_ps(K_turn, v25, v10);
        const __m256 v30 = _mm256_fnmadd_ps(K_turn, v25, v10);
        const __m256 v31 = _mm256_fmadd_ps(K_turn, v26, v24);
        const __m256 v32 = _mm256_fnmadd_ps(K_turn, v26, v24);
        const __m256 v33 = _mm256_fnmadd_ps(K_sqrt_half, v31, v11);
        const __m256 v34 = _mm256_fmadd_ps(K_sqrt_half, v31, v11);
        const __m256 v35 = _mm256_fnmadd_ps(K_sqrt_half, v32, v12);
        const __m256 v36 = _mm256_fmadd_ps(K_sqrt_half, v32, v12);
        const __m256 v37 = _mm256_loadu_ps((const float *)(in4 + S3));
        const __m256 v38 = _mm256_loadu_ps((const float *)(in16 + S3));
        const __m256 v39 = _mm256_fmadd_ps(v37, K_one, v38);
        const __m256 v40 = _mm256_sub_ps(v37, v38);
        const __m256 v41 = _mm256_loadu_ps((const float *)(in12 + S));
        const __m256 v42 = _mm256_loadu_ps((const float *)(in + S));
        const __m256 v43 = _mm256_fmadd_ps(v41, K_one, v42);
        const __m256 v44 = _mm256_fmsub_ps(v41, K_one, v42);
        const __m256 v45 = SWAP(v44);
        const __m256 v46 = _mm256_fmadd_ps(v39, K_one, v43);
        const __m256 v47 = _mm256_fmsub_ps(v39, K_one, v43);
        const __m256 v48 = _mm256_fmadd_ps(K_turn, v45, v40);
        const __m256 v49 = _mm256_fnmadd_ps(K_turn, v45, v40);
        const __m256 v50 = _mm256_loadu_ps((const float *)(in8 + 2 * S));
        const __m256 v51 = _mm256_loadu_ps((const float *)in4);
        const __m256 v52 = _mm256_add_ps(v50, v51);
        const __m256 v53 = _mm256_fmsub_ps(v50, K_one, v51);
        const __m256 v54 = SWAP(v53);
        const __m256 v55 = _mm256_loadu_ps((const float *)in16);
        const __m256 v56 = _mm256_loadu_ps((const float *)(in20 + 2 * S));
        const __m256 v57 = _mm256_fmadd_ps(v55, K_one, v56);
        const __m256 v58 = _mm256_sub_ps(v55, v56);
        const __m256 v59 = SWAP(v58);
        const __m256 v60 = _mm256_fmadd_ps(v52, K_one, v57);
        const __m256 v61 = _mm256_sub_ps(v52, v57);
        const __m256 v62 = _mm256_fmsub_ps(v54, K_one, v59);
        const __m256 v63 = _mm256_fmadd_ps(v54, K_one, v59);
        const __m256 v64 = _mm256_add_ps(v46, v60);
        const __m256 v65 = _mm256_sub_ps(v46, v60);
        const __m256 v66 = _mm256_fmadd_ps(K_turn, v62, v47);
        const __m256 v67 = _mm256_fnmadd_ps(K_turn, v62, v47);
        const __m256 v68 = _mm256_fmadd_ps(K_turn, v63, v61);
        const __m256 v69 = _mm256_fnmadd_ps(K_turn, v63, v61);
        const __m256 v70 = _mm256_fnmadd_ps(K_sqrt_half, v68, v48);
        const __m256 v71 = _mm256_fmadd_ps(K_sqrt_half, v68, v48);
        const __m256 v72 = _mm256_fnmadd_ps(K_sqrt_half, v69, v49);
        const __m256 v73 = _mm256_fmadd_ps(K_sqrt_half, v69, v49);
        const __m256 v74 = _mm256_loadu_ps((const float *)(in12 + S3));
        const __m256 v75 = _mm256_loadu_ps((const float *)(in + S3));
        const __m256 v76 = _mm256_add_ps(v74, v75);
        const __m256 v77 = _mm256_sub_ps(v74, v75);
        const __m256 v78 = _mm256_loadu_ps((const float *)(in20 + S));
        const __m256 v79 = _mm256_loadu_ps((const float *)(in8 + S));
        const __m256 v80 = _mm256_fmadd_ps(v78, K_one, v79);
        const __m256 v81 = _mm256_fmsub_ps(v78, K_one, v79);
        const __m256 v82 = SWAP(v81);
        const __m256 v83 = _mm256_fmadd_ps(v76, K_one, v80);
        const __m256 v84 = _mm256_fmsub_ps(v76, K_one, v80);
        const __m256 v85 = _mm256_fmadd_ps(K_turn, v82, v77);
        const __m256 v86 = _mm256_fnmadd_ps(K_turn, v82, v77);
        const __m256 v87 = _mm256_loadu_ps((const float *)(in16 + 2 * S));
        const __m256 v88 = _mm256_loadu_ps((const float *)in12);
        const __m256 v89 = _mm256_fmadd_ps(v87, K_one, v88);
        const __m256 v90 = _mm256_fmsub_ps(v87, K_one, v88);
        const __m256 v91 = SWAP(v90);
        const __m256 v92 = _mm256_loadu_ps((const float *)in);
        const __m256 v93 = _mm256_loadu_ps((const float *)(in4 + 2 * S));
        const __m256 v94 = _mm256_fmadd_ps(v92, K_one, v93);
        const __m256 v95 = _mm256_sub_ps(v92, v93);
        const __m256 v96 = SWAP(v95);
        const __m256 v97 = _mm256_fmadd_ps(v89, K_one, v94);
        const __m256 v98 = _mm256_sub_ps(v89, v94);
        const __m256 v99 = _mm256_sub_ps(v91, v96);
        const __m256 v100 = _mm256_fmadd_ps(v91, K_one, v96);
        const __m256 v101 = _mm256_add_ps(v83, v97);
        const __m256 v102 = _mm256_sub_ps(v83, v97);
        const __m256 v103 = _mm256_fmadd_ps(K_turn, v99, v84);
        const __m256 v104 = _mm256_fnmadd_ps(K_turn, v99, v84);
        const __m256 v105 = _mm256_fmadd_ps(K_turn, v100, v98);
        const __m256 v106 = _mm256_fnmadd_ps(K_turn, v100, v98);
        const __m256 v107 = _mm256_fnmadd_ps(K_sqrt_half, v105, v85);
        const __m256 v108 = _mm256_fmadd_ps(K_sqrt_half, v105, v85);
        const __m256 v109 = _mm256_fnmadd_ps(K_sqrt_half, v106, v86);
        const __m256 v110 = _mm256_fmadd_ps(K_sqrt_half, v106, v86);
        const __m256 v111 = _mm256_fmadd_ps(v64, K_one, v101);
        const __m256 v112 = _mm256_sub_ps(v64, v101);
        const __m256 v113 = SWAP(v112);
        const __m256 v114 = _mm256_add_ps(v27, v111);
        const __m256 v115 = _mm256_fnmadd_ps(K_half, v111, v27);
        const __m256 v116 = _mm256_fmadd_ps(K_sin_3, v113, v115);
        const __m256 v117 = _mm256_fnmadd_ps(K_sin_3, v113, v115);
        const __m256 v118 = _mm256_fmadd_ps(v71, K_one, v108);
        const __m256 v119 = _mm256_sub_ps(v71, v108);
        const __m256 v120 = SWAP(v119);
        const __m256 v121 = _mm256_add_ps(v34, v118);
        const __m256 v122 = _mm256_fnmadd_ps(K_half, v118, v34);
        const __m256 v123 = _mm256_fmadd_ps(K_sin_3, v120, v122);
        const __m256 v124 = _mm256_fnmadd_ps(K_sin_3, v120, v122);
        const __m256 v125 = _mm256_add_ps(v66, v103);
        const __m256 v126 = _mm256_sub_ps(v66, v103);
        const __m256 v127 = SWAP(v126);
        const __m256 v128 = _mm256_add_ps(v29, v125);
        const __m256 v129 = _mm256_fnmadd_ps(K_half, v125, v29);
        const __m256 v130 = _mm256_fmadd_ps(K_sin_3, v127, v129);
        const __m256 v131 = _mm256_fnmadd_ps(K_sin_3, v127, v129);
        const __m256 v132 = _mm256_add_ps(v72, v109);
        const __m256 v133 = _mm256_fmsub_ps(v72, K_one, v109);
        const __m256 v134 = SWAP(v133);
        const __m256 v135 = _mm256_add_ps(v35, v132);
        const __m256 v136 = _mm256_fnmadd_ps(K_half, v132, v35);
        const __m256 v137 = _mm256_fmadd_ps(K_sin_3, v134, v136);
        const __m256 v138 = _mm256_fnmadd_ps(K_sin_3, v134, v136);
        const __m256 v139 = _mm256_add_ps(v65, v102);
        const __m256 v140 = _mm256_sub_ps(v65, v102);
        const __m256 v141 = SWAP(v140);
        const __m256 v142 = _mm256_add_ps(v28, v139);
        const __m256 v143 = _mm256_fnmadd_ps(K_half, v139, v28);
        const __m256 v144 = _mm256_fmadd_ps(K_sin_3, v141, v143);
        const __m256 v145 = _mm256_fnmadd_ps(K_sin_3, v141, v143);
        const __m256 v146 = _mm256_add_ps(v70, v107);
        const __m256 v147 = _mm256_sub_ps(v70, v107);
        const __m256 v148 = SWAP(v147);
        const __m256 v149 = _mm256_fmadd_ps(v33, K_one, v146);
        const __m256 v150 = _mm256_fnmadd_ps(K_half, v146, v33);
        const __m256 v151 = _mm256_fmadd_ps(K_sin_3, v148, v150);
        const __m256 v152 = _mm256_fnmadd_ps(K_sin_3, v148, v150);
        const __m256 v153 = _mm256_add_ps(v67, v104);
        const __m256 v154 = _mm256_sub_ps(v67, v104);
        const __m256 v155 = SWAP(v154);
        const __m256 v156 = _mm256_add_ps(v30, v153);
        const __m256 v157 = _mm256_fnmadd_ps(K_half, v153, v30);
        const __m256 v158 = _mm256_fmadd_ps(K_sin_3, v155, v157);
        const __m256 v159 = _mm256_fnmadd_ps(K_sin_3, v155, v157);
        const __m256 v160 = _mm256_fmadd_ps(v73, K_one, v110);
        const __m256 v161 = _mm256_sub_ps(v73, v110);
        const __m256 v162 = SWAP(v161);
        const __m256 v163 = _mm256_add_ps(v36, v160);
        const __m256 v164 = _mm256_fnmadd_ps(K_half, v160, v36);
        const __m256 v165 = _mm256_fmadd_ps(K_sin_3, v162, v164);
        const __m256 v166 = _mm256_fnmadd_ps(K_sin_3, v162, v164);
        const __m256 v167 = PAIRLO(v114, v123);
        const __m256 v168 = PAIRHI(v114, v123);
        const __m256 v169 = PAIRLO(v131, v135);
        const __m256 v170 = PAIRHI(v131, v135);
        const __m256 v171 = LANES_LOW(v167, v169);
        _mm256_storeu_ps((float *)run0, v171);
        const __m256 v172 = LANES_LOW(v168, v170);
        _mm256_storeu_ps((float *)run1, v172);
        const __m256 v173 = LANES_HIGH(v167, v169);
        _mm256_storeu_ps((float *)run2, v173);
        const __m256 v174 = LANES_HIGH(v168, v170);
        _mm256_storeu_ps((float *)run3, v174);
        const __m256 v175 = PAIRLO(v144, v152);
        const __m256 v176 = PAIRHI(v144, v152);
        const __m256 v177 = PAIRLO(v156, v165);
        const __m256 v178 = PAIRHI(v156, v165);
        const __m256 v179 = LANES_LOW(v175, v177);
        _mm256_storeu_ps((float *)(run0 + 32), v179);
        const __m256 v180 = LANES_LOW(v176, v178);
        _mm256_storeu_ps((float *)(run1 + 32), v180);
        const __m256 v181 = LANES_HIGH(v175, v177);
        _mm256_storeu_ps((float *)(run2 + 32), v181);
        const __m256 v182 = LANES_HIGH(v176, v178);
        _mm256_storeu_ps((float *)(run3 + 32), v182);
        const __m256 v183 = PAIRLO(v117, v121);
        const __m256 v184 = PAIRHI(v117, v121);
        const __m256 v185 = PAIRLO(v130, v138);
        const __m256 v186 = PAIRHI(v130, v138);
        const __m256 v187 = LANES_LOW(v183, v185);
        _mm256_storeu_ps((float *)(run0 + 64), v187);
        const __m256 v188 = LANES_LOW(v184, v186);
        _mm256_storeu_ps((float *)(run1 + 64), v188);
        const __m256 v189 = LANES_HIGH(v183, v185);
        _mm256_storeu_ps((float *)(run2 + 64), v189);
        const __m256 v190 = LANES_HIGH(v184, v186);
        _mm256_storeu_ps((float *)(run3 + 64), v190);
        const __m256 v191 = PAIRLO(v142, v151);
        const __m256 v192 = PAIRHI(v142, v151);
        const __m256 v193 = PAIRLO(v159, v163);
        const __m256 v194 = PAIRHI(v159, v163);
        const __m256 v195 = LANES_LOW(v191, v193);
        _mm256_storeu_ps((float *)(run0 + 96), v195);
        const __m256 v196 = LANES_LOW(v192, v194);
        _mm256_storeu_ps((float *)(run1 + 96), v196);
        const __m256 v197 = LANES_HIGH(v191, v193);
        _mm256_storeu_ps((float *)(run2 + 96), v197);
        const __m256 v198 = LANES_HIGH(v192, v194);
        _mm256_storeu_ps((float *)(run3 + 96), v198);
        const __m256 v199 = PAIRLO(v116, v124);
        const __m256 v200 = PAIRHI(v116, v124);
        const __m256 v201 = PAIRLO(v128, v137);
        const __m256 v202 = PAIRHI(v128, v137);
        const __m256 v203 = LANES_LOW(v199, v201);
        _mm256_storeu_ps((float *)(run0 + 128), v203);
        const __m256 v204 = LANES_LOW(v200, v202);
        _mm256_storeu_ps((float *)(run1 + 128), v204);
        const __m256 v205 = LANES_HIGH(v199, v201);
        _mm256_storeu_ps((float *)(run2 + 128), v205);
        const __m256 v206 = LANES_HIGH(v200, v202);
        _mm256_storeu_ps((float *)(run3 + 128), v206);
        const __m256 v207 = PAIRLO(v145, v149);
        const __m256 v208 = PAIRHI(v145, v149);
        const __m256 v209 = PAIRLO(v158, v166);
        const __m256 v210 = PAIRHI(v158, v166);
        const __m256 v211 = LANES_LOW(v207, v209);
        _mm256_storeu_ps((float *)(run0 + 160), v211);
        const __m256 v212 = LANES_LOW(v208, v210);
        _mm256_storeu_ps((float *)(run1 + 160), v212);
        const __m256 v213 = LANES_HIGH(v207, v209);
        _mm256_storeu_ps((float *)(run2 + 160), v213);
        const __m256 v214 = LANES_HIGH(v208, v210);
        _mm256_storeu_ps((float *)(run3 + 160), v214);
        in0 += 32; in += 32; in4 += 32; in8 += 32; in12 += 32; in16 += 32; in20 += 32; place += 4;
    }
}
