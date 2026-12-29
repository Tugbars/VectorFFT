/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix21_fcp_first_bwd_avx512_f32 - the first stage of FCP, of radix 21.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   The backward DFTs of columns of the caller's array, without twiddles: 21 elements each, S
 *   apart. A turn takes 4 neighbouring columns, and the next turn the 4 after them. in points to
 *   element 1 of the first column and in0 to its element 0, which stands apart where the number
 *   of the column is negative.
 *   The results of a column are one run in the plane W, 24 values, of which the last 3 are
 *   results of other columns and count for nothing. place holds where the runs begin, 4 for each
 *   turn.
 *   The values are interleaved, 4 in a vector. All distances are in bytes.
 *   The transform is one of 3 x 7 points. The two numbers are coprime, so there are no twiddles
 *   between the two steps.
 *
 * Figures, one turn of the loop: 4 columns
 *   register width         256 bits (ymm): 8 floats in a register, 32 registers
 *   arithmetic             132: 23 add/sub, 0 mul, 109 fused multiply-add, 0 sign flips
 *   shuffles               59
 *   loads / stores         21 / 24
 *   values alive at once   27 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_fcp.exe --isa avx512_f32 --kernel radix21_fcp_first_bwd_avx512_f32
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
/* one, by reference: a multiply-add by it stays one */
extern const float fcp_one_avx512_f32[8];
#define K_one (*(const __m256 *)fcp_one_avx512_f32)
static const __m256 K_cos_7_1 = { 0.6234898f, 0.6234898f, 0.6234898f, 0.6234898f, 0.6234898f, 0.6234898f, 0.6234898f, 0.6234898f };
static const __m256 K_cos_7_2 = { -0.22252093f, -0.22252093f, -0.22252093f, -0.22252093f, -0.22252093f, -0.22252093f, -0.22252093f, -0.22252093f };
static const __m256 K_cos_7_3 = { -0.90096887f, -0.90096887f, -0.90096887f, -0.90096887f, -0.90096887f, -0.90096887f, -0.90096887f, -0.90096887f };
static const __m256 K_half = { 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f };
static const __m256 K_ratio_7_1_2 = { 1.2469796f, 1.2469796f, 1.2469796f, 1.2469796f, 1.2469796f, 1.2469796f, 1.2469796f, 1.2469796f };
static const __m256 K_ratio_7_1_3 = { 0.5549581f, 0.5549581f, 0.5549581f, 0.5549581f, 0.5549581f, 0.5549581f, 0.5549581f, 0.5549581f };
static const __m256 K_ratio_7_2_2 = { -0.44504187f, -0.44504187f, -0.44504187f, -0.44504187f, -0.44504187f, -0.44504187f, -0.44504187f, -0.44504187f };
static const __m256 K_ratio_7_2_3 = { -0.80193774f, -0.80193774f, -0.80193774f, -0.80193774f, -0.80193774f, -0.80193774f, -0.80193774f, -0.80193774f };
static const __m256 K_ratio_7_3_2 = { -1.8019377f, -1.8019377f, -1.8019377f, -1.8019377f, -1.8019377f, -1.8019377f, -1.8019377f, -1.8019377f };
static const __m256 K_ratio_7_3_3 = { 2.2469796f, 2.2469796f, 2.2469796f, 2.2469796f, 2.2469796f, 2.2469796f, 2.2469796f, 2.2469796f };
static const __m256 K_sin_3 = { -0.8660254f, 0.8660254f, -0.8660254f, 0.8660254f, -0.8660254f, 0.8660254f, -0.8660254f, 0.8660254f };
static const __m256 K_sin_7_1 = { -0.7818315f, 0.7818315f, -0.7818315f, 0.7818315f, -0.7818315f, 0.7818315f, -0.7818315f, 0.7818315f };
static const __m256 K_sin_7_2 = { -0.9749279f, 0.9749279f, -0.9749279f, 0.9749279f, -0.9749279f, 0.9749279f, -0.9749279f, 0.9749279f };
static const __m256 K_sin_7_3 = { -0.43388374f, 0.43388374f, -0.43388374f, 0.43388374f, -0.43388374f, 0.43388374f, -0.43388374f, 0.43388374f };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix21_fcp_first_bwd_avx512_f32(const char *in0, const char *in, size_t S, const unsigned *place, size_t n, char *W)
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
        const __m256 v1 = _mm256_loadu_ps((const float *)(in4 + 2 * S));
        const __m256 v2 = _mm256_loadu_ps((const float *)(in12 + S));
        const __m256 v3 = _mm256_fmadd_ps(v1, K_one, v2);
        const __m256 v4 = _mm256_fmsub_ps(v1, K_one, v2);
        const __m256 v5 = SWAP(v4);
        const __m256 v0 = _mm256_loadu_ps((const float *)in0);
        const __m256 v6 = _mm256_fmadd_ps(v0, K_one, v3);
        const __m256 v7 = _mm256_fnmadd_ps(K_half, v3, v0);
        const __m256 v8 = _mm256_fmadd_ps(K_sin_3, v5, v7);
        const __m256 v9 = _mm256_fnmadd_ps(K_sin_3, v5, v7);
        const __m256 v11 = _mm256_loadu_ps((const float *)(in8 + S));
        const __m256 v12 = _mm256_loadu_ps((const float *)in16);
        const __m256 v13 = _mm256_fmadd_ps(v11, K_one, v12);
        const __m256 v14 = _mm256_sub_ps(v11, v12);
        const __m256 v15 = SWAP(v14);
        const __m256 v10 = _mm256_loadu_ps((const float *)(in + 2 * S));
        const __m256 v16 = _mm256_add_ps(v10, v13);
        const __m256 v17 = _mm256_fnmadd_ps(K_half, v13, v10);
        const __m256 v18 = _mm256_fmadd_ps(K_sin_3, v15, v17);
        const __m256 v19 = _mm256_fnmadd_ps(K_sin_3, v15, v17);
        const __m256 v21 = _mm256_loadu_ps((const float *)in12);
        const __m256 v22 = _mm256_loadu_ps((const float *)(in16 + S3));
        const __m256 v23 = _mm256_add_ps(v21, v22);
        const __m256 v24 = _mm256_fmsub_ps(v21, K_one, v22);
        const __m256 v25 = SWAP(v24);
        const __m256 v20 = _mm256_loadu_ps((const float *)(in4 + S));
        const __m256 v26 = _mm256_fmadd_ps(v20, K_one, v23);
        const __m256 v27 = _mm256_fnmadd_ps(K_half, v23, v20);
        const __m256 v28 = _mm256_fmadd_ps(K_sin_3, v25, v27);
        const __m256 v29 = _mm256_fnmadd_ps(K_sin_3, v25, v27);
        const __m256 v31 = _mm256_loadu_ps((const float *)(in12 + S3));
        const __m256 v32 = _mm256_loadu_ps((const float *)(in + S));
        const __m256 v33 = _mm256_fmadd_ps(v31, K_one, v32);
        const __m256 v34 = _mm256_fmsub_ps(v31, K_one, v32);
        const __m256 v35 = SWAP(v34);
        const __m256 v30 = _mm256_loadu_ps((const float *)in8);
        const __m256 v36 = _mm256_fmadd_ps(v30, K_one, v33);
        const __m256 v37 = _mm256_fnmadd_ps(K_half, v33, v30);
        const __m256 v38 = _mm256_fmadd_ps(K_sin_3, v35, v37);
        const __m256 v39 = _mm256_fnmadd_ps(K_sin_3, v35, v37);
        const __m256 v41 = _mm256_loadu_ps((const float *)(in16 + 2 * S));
        const __m256 v42 = _mm256_loadu_ps((const float *)in4);
        const __m256 v43 = _mm256_fmadd_ps(v41, K_one, v42);
        const __m256 v44 = _mm256_fmsub_ps(v41, K_one, v42);
        const __m256 v45 = SWAP(v44);
        const __m256 v40 = _mm256_loadu_ps((const float *)(in8 + S3));
        const __m256 v46 = _mm256_fmadd_ps(v40, K_one, v43);
        const __m256 v47 = _mm256_fnmadd_ps(K_half, v43, v40);
        const __m256 v48 = _mm256_fmadd_ps(K_sin_3, v45, v47);
        const __m256 v49 = _mm256_fnmadd_ps(K_sin_3, v45, v47);
        const __m256 v51 = _mm256_loadu_ps((const float *)in);
        const __m256 v52 = _mm256_loadu_ps((const float *)(in4 + S3));
        const __m256 v53 = _mm256_fmadd_ps(v51, K_one, v52);
        const __m256 v54 = _mm256_fmsub_ps(v51, K_one, v52);
        const __m256 v55 = SWAP(v54);
        const __m256 v50 = _mm256_loadu_ps((const float *)(in12 + 2 * S));
        const __m256 v56 = _mm256_add_ps(v50, v53);
        const __m256 v57 = _mm256_fnmadd_ps(K_half, v53, v50);
        const __m256 v58 = _mm256_fmadd_ps(K_sin_3, v55, v57);
        const __m256 v59 = _mm256_fnmadd_ps(K_sin_3, v55, v57);
        const __m256 v61 = _mm256_loadu_ps((const float *)(in + S3));
        const __m256 v62 = _mm256_loadu_ps((const float *)(in8 + 2 * S));
        const __m256 v63 = _mm256_fmadd_ps(v61, K_one, v62);
        const __m256 v64 = _mm256_sub_ps(v61, v62);
        const __m256 v65 = SWAP(v64);
        const __m256 v60 = _mm256_loadu_ps((const float *)(in16 + S));
        const __m256 v66 = _mm256_fmadd_ps(v60, K_one, v63);
        const __m256 v67 = _mm256_fnmadd_ps(K_half, v63, v60);
        const __m256 v68 = _mm256_fmadd_ps(K_sin_3, v65, v67);
        const __m256 v69 = _mm256_fnmadd_ps(K_sin_3, v65, v67);
        const __m256 v70 = _mm256_add_ps(v16, v66);
        const __m256 v71 = _mm256_fmsub_ps(v16, K_one, v66);
        const __m256 v72 = SWAP(v71);
        const __m256 v73 = _mm256_add_ps(v26, v56);
        const __m256 v74 = _mm256_sub_ps(v26, v56);
        const __m256 v75 = SWAP(v74);
        const __m256 v76 = _mm256_add_ps(v36, v46);
        const __m256 v77 = _mm256_fmsub_ps(v36, K_one, v46);
        const __m256 v78 = SWAP(v77);
        const __m256 v79 = _mm256_add_ps(v73, v76);
        const __m256 v80 = _mm256_fmadd_ps(v70, K_one, v79);
        const __m256 v81 = _mm256_add_ps(v6, v80);
        const __m256 v82 = _mm256_fmadd_ps(K_cos_7_1, v70, v6);
        const __m256 v83 = _mm256_fmadd_ps(K_cos_7_2, v73, v82);
        const __m256 v84 = _mm256_fmadd_ps(K_cos_7_3, v76, v83);
        const __m256 v85 = _mm256_fmadd_ps(K_ratio_7_1_2, v75, v72);
        const __m256 v86 = _mm256_fmadd_ps(K_ratio_7_1_3, v78, v85);
        const __m256 v87 = _mm256_fmadd_ps(K_sin_7_1, v86, v84);
        const __m256 v88 = _mm256_fnmadd_ps(K_sin_7_1, v86, v84);
        const __m256 v89 = _mm256_fmadd_ps(K_cos_7_2, v70, v6);
        const __m256 v90 = _mm256_fmadd_ps(K_cos_7_3, v73, v89);
        const __m256 v91 = _mm256_fmadd_ps(K_cos_7_1, v76, v90);
        const __m256 v92 = _mm256_fmadd_ps(K_ratio_7_2_2, v75, v72);
        const __m256 v93 = _mm256_fmadd_ps(K_ratio_7_2_3, v78, v92);
        const __m256 v94 = _mm256_fmadd_ps(K_sin_7_2, v93, v91);
        const __m256 v95 = _mm256_fnmadd_ps(K_sin_7_2, v93, v91);
        const __m256 v96 = _mm256_fmadd_ps(K_cos_7_3, v70, v6);
        const __m256 v97 = _mm256_fmadd_ps(K_cos_7_1, v73, v96);
        const __m256 v98 = _mm256_fmadd_ps(K_cos_7_2, v76, v97);
        const __m256 v99 = _mm256_fmadd_ps(K_ratio_7_3_2, v75, v72);
        const __m256 v100 = _mm256_fmadd_ps(K_ratio_7_3_3, v78, v99);
        const __m256 v101 = _mm256_fmadd_ps(K_sin_7_3, v100, v98);
        const __m256 v102 = _mm256_fnmadd_ps(K_sin_7_3, v100, v98);
        const __m256 v103 = _mm256_add_ps(v18, v68);
        const __m256 v104 = _mm256_sub_ps(v18, v68);
        const __m256 v105 = SWAP(v104);
        const __m256 v106 = _mm256_fmadd_ps(v28, K_one, v58);
        const __m256 v107 = _mm256_sub_ps(v28, v58);
        const __m256 v108 = SWAP(v107);
        const __m256 v109 = _mm256_add_ps(v38, v48);
        const __m256 v110 = _mm256_sub_ps(v38, v48);
        const __m256 v111 = SWAP(v110);
        const __m256 v112 = _mm256_fmadd_ps(v106, K_one, v109);
        const __m256 v113 = _mm256_add_ps(v103, v112);
        const __m256 v114 = _mm256_add_ps(v8, v113);
        const __m256 v115 = _mm256_fmadd_ps(K_cos_7_1, v103, v8);
        const __m256 v116 = _mm256_fmadd_ps(K_cos_7_2, v106, v115);
        const __m256 v117 = _mm256_fmadd_ps(K_cos_7_3, v109, v116);
        const __m256 v118 = _mm256_fmadd_ps(K_ratio_7_1_2, v108, v105);
        const __m256 v119 = _mm256_fmadd_ps(K_ratio_7_1_3, v111, v118);
        const __m256 v120 = _mm256_fmadd_ps(K_sin_7_1, v119, v117);
        const __m256 v121 = _mm256_fnmadd_ps(K_sin_7_1, v119, v117);
        const __m256 v122 = _mm256_fmadd_ps(K_cos_7_2, v103, v8);
        const __m256 v123 = _mm256_fmadd_ps(K_cos_7_3, v106, v122);
        const __m256 v124 = _mm256_fmadd_ps(K_cos_7_1, v109, v123);
        const __m256 v125 = _mm256_fmadd_ps(K_ratio_7_2_2, v108, v105);
        const __m256 v126 = _mm256_fmadd_ps(K_ratio_7_2_3, v111, v125);
        const __m256 v127 = _mm256_fmadd_ps(K_sin_7_2, v126, v124);
        const __m256 v128 = _mm256_fnmadd_ps(K_sin_7_2, v126, v124);
        const __m256 v129 = _mm256_fmadd_ps(K_cos_7_3, v103, v8);
        const __m256 v130 = _mm256_fmadd_ps(K_cos_7_1, v106, v129);
        const __m256 v131 = _mm256_fmadd_ps(K_cos_7_2, v109, v130);
        const __m256 v132 = _mm256_fmadd_ps(K_ratio_7_3_2, v108, v105);
        const __m256 v133 = _mm256_fmadd_ps(K_ratio_7_3_3, v111, v132);
        const __m256 v134 = _mm256_fmadd_ps(K_sin_7_3, v133, v131);
        const __m256 v135 = _mm256_fnmadd_ps(K_sin_7_3, v133, v131);
        const __m256 v136 = _mm256_fmadd_ps(v19, K_one, v69);
        const __m256 v137 = _mm256_sub_ps(v19, v69);
        const __m256 v138 = SWAP(v137);
        const __m256 v139 = _mm256_fmadd_ps(v29, K_one, v59);
        const __m256 v140 = _mm256_fmsub_ps(v29, K_one, v59);
        const __m256 v141 = SWAP(v140);
        const __m256 v142 = _mm256_fmadd_ps(v39, K_one, v49);
        const __m256 v143 = _mm256_sub_ps(v39, v49);
        const __m256 v144 = SWAP(v143);
        const __m256 v145 = _mm256_add_ps(v139, v142);
        const __m256 v146 = _mm256_add_ps(v136, v145);
        const __m256 v147 = _mm256_add_ps(v9, v146);
        const __m256 v148 = _mm256_fmadd_ps(K_cos_7_1, v136, v9);
        const __m256 v149 = _mm256_fmadd_ps(K_cos_7_2, v139, v148);
        const __m256 v150 = _mm256_fmadd_ps(K_cos_7_3, v142, v149);
        const __m256 v151 = _mm256_fmadd_ps(K_ratio_7_1_2, v141, v138);
        const __m256 v152 = _mm256_fmadd_ps(K_ratio_7_1_3, v144, v151);
        const __m256 v153 = _mm256_fmadd_ps(K_sin_7_1, v152, v150);
        const __m256 v154 = _mm256_fnmadd_ps(K_sin_7_1, v152, v150);
        const __m256 v155 = _mm256_fmadd_ps(K_cos_7_2, v136, v9);
        const __m256 v156 = _mm256_fmadd_ps(K_cos_7_3, v139, v155);
        const __m256 v157 = _mm256_fmadd_ps(K_cos_7_1, v142, v156);
        const __m256 v158 = _mm256_fmadd_ps(K_ratio_7_2_2, v141, v138);
        const __m256 v159 = _mm256_fmadd_ps(K_ratio_7_2_3, v144, v158);
        const __m256 v160 = _mm256_fmadd_ps(K_sin_7_2, v159, v157);
        const __m256 v161 = _mm256_fnmadd_ps(K_sin_7_2, v159, v157);
        const __m256 v162 = _mm256_fmadd_ps(K_cos_7_3, v136, v9);
        const __m256 v163 = _mm256_fmadd_ps(K_cos_7_1, v139, v162);
        const __m256 v164 = _mm256_fmadd_ps(K_cos_7_2, v142, v163);
        const __m256 v165 = _mm256_fmadd_ps(K_ratio_7_3_2, v141, v138);
        const __m256 v166 = _mm256_fmadd_ps(K_ratio_7_3_3, v144, v165);
        const __m256 v167 = _mm256_fmadd_ps(K_sin_7_3, v166, v164);
        const __m256 v168 = _mm256_fnmadd_ps(K_sin_7_3, v166, v164);
        const __m256 v169 = PAIRLO(v81, v120);
        const __m256 v170 = PAIRHI(v81, v120);
        const __m256 v171 = PAIRLO(v160, v101);
        const __m256 v172 = PAIRHI(v160, v101);
        const __m256 v173 = LANES_LOW(v169, v171);
        _mm256_storeu_ps((float *)run0, v173);
        const __m256 v174 = LANES_LOW(v170, v172);
        _mm256_storeu_ps((float *)run1, v174);
        const __m256 v175 = LANES_HIGH(v169, v171);
        _mm256_storeu_ps((float *)run2, v175);
        const __m256 v176 = LANES_HIGH(v170, v172);
        _mm256_storeu_ps((float *)run3, v176);
        const __m256 v177 = PAIRLO(v135, v161);
        const __m256 v178 = PAIRHI(v135, v161);
        const __m256 v179 = PAIRLO(v88, v114);
        const __m256 v180 = PAIRHI(v88, v114);
        const __m256 v181 = LANES_LOW(v177, v179);
        _mm256_storeu_ps((float *)(run0 + 32), v181);
        const __m256 v182 = LANES_LOW(v178, v180);
        _mm256_storeu_ps((float *)(run1 + 32), v182);
        const __m256 v183 = LANES_HIGH(v177, v179);
        _mm256_storeu_ps((float *)(run2 + 32), v183);
        const __m256 v184 = LANES_HIGH(v178, v180);
        _mm256_storeu_ps((float *)(run3 + 32), v184);
        const __m256 v185 = PAIRLO(v153, v94);
        const __m256 v186 = PAIRHI(v153, v94);
        const __m256 v187 = PAIRLO(v134, v168);
        const __m256 v188 = PAIRHI(v134, v168);
        const __m256 v189 = LANES_LOW(v185, v187);
        _mm256_storeu_ps((float *)(run0 + 64), v189);
        const __m256 v190 = LANES_LOW(v186, v188);
        _mm256_storeu_ps((float *)(run1 + 64), v190);
        const __m256 v191 = LANES_HIGH(v185, v187);
        _mm256_storeu_ps((float *)(run2 + 64), v191);
        const __m256 v192 = LANES_HIGH(v186, v188);
        _mm256_storeu_ps((float *)(run3 + 64), v192);
        const __m256 v193 = PAIRLO(v95, v121);
        const __m256 v194 = PAIRHI(v95, v121);
        const __m256 v195 = PAIRLO(v147, v87);
        const __m256 v196 = PAIRHI(v147, v87);
        const __m256 v197 = LANES_LOW(v193, v195);
        _mm256_storeu_ps((float *)(run0 + 96), v197);
        const __m256 v198 = LANES_LOW(v194, v196);
        _mm256_storeu_ps((float *)(run1 + 96), v198);
        const __m256 v199 = LANES_HIGH(v193, v195);
        _mm256_storeu_ps((float *)(run2 + 96), v199);
        const __m256 v200 = LANES_HIGH(v194, v196);
        _mm256_storeu_ps((float *)(run3 + 96), v200);
        const __m256 v201 = PAIRLO(v127, v167);
        const __m256 v202 = PAIRHI(v127, v167);
        const __m256 v203 = PAIRLO(v102, v128);
        const __m256 v204 = PAIRHI(v102, v128);
        const __m256 v205 = LANES_LOW(v201, v203);
        _mm256_storeu_ps((float *)(run0 + 128), v205);
        const __m256 v206 = LANES_LOW(v202, v204);
        _mm256_storeu_ps((float *)(run1 + 128), v206);
        const __m256 v207 = LANES_HIGH(v201, v203);
        _mm256_storeu_ps((float *)(run2 + 128), v207);
        const __m256 v208 = LANES_HIGH(v202, v204);
        _mm256_storeu_ps((float *)(run3 + 128), v208);
        _mm256_storeu_ps((float *)(run0 + 160), v154);
        const __m256 v209 = PAIRHI(v154, v154);
        _mm256_storeu_ps((float *)(run1 + 160), v209);
        const __m256 v210 = LANES_SWAP(v154);
        _mm256_storeu_ps((float *)(run2 + 160), v210);
        const __m256 v211 = LANES_SWAP(v209);
        _mm256_storeu_ps((float *)(run3 + 160), v211);
        in0 += 32; in += 32; in4 += 32; in8 += 32; in12 += 32; in16 += 32; place += 4;
    }
}
