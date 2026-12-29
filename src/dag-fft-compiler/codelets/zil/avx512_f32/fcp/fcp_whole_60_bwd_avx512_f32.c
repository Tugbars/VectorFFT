/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* fcp_whole_60_bwd_avx512_f32 - the transform of 60 points, whole.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   One backward complex DFT of 60 points, not normalized, from in to out, which may be one
 *   array. The values are interleaved, and the buffers need no alignment beyond that of a number.
 *   The transform is one of 20 x 3 points: transforms of 20 points over the 3 columns, then
 *   butterflies of radix 3 under the twiddles of 4 rows, or of the rows that are left. The
 *   columns are taken in signed digits, so the legs j and -j of these butterflies have conjugate
 *   twiddles, and the constants hold the products of the twiddles and the butterfly.
 *   The kernel has the parameters of a plan's executor, so that a plan calls it without anything
 *   in between. It does not read the first two.
 *
 * Figures, the whole transform
 *   register width         256 bits (ymm): 8 floats in a register, 32 registers
 *   arithmetic             144: 68 add/sub, 0 mul, 76 fused multiply-add, 0 sign flips
 *   shuffles               53
 *   loads / stores         20 / 15
 *   values alive at once   21 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_fcp.exe --isa avx512_f32 --kernel fcp_whole_60_bwd_avx512_f32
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
static const __m256 K_quarter = { 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f };
static const __m256 K_ratio_5 = { 0.618034f, 0.618034f, 0.618034f, 0.618034f, 0.618034f, 0.618034f, 0.618034f, 0.618034f };
static const __m256 K_root_5 = { 0.559017f, 0.559017f, 0.559017f, 0.559017f, 0.559017f, 0.559017f, 0.559017f, 0.559017f };
static const __m256 K_sin_5 = { -0.95105652f, 0.95105652f, -0.95105652f, 0.95105652f, -0.95105652f, 0.95105652f, -0.95105652f, 0.95105652f };
static const __m256 K_turn = { -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f };
static const __m256 W0_0 = { 0.0f, 0.0f, 0.10510424f, -0.10510424f, 0.21255656f, -0.21255656f, 0.3249197f, -0.3249197f };
static const __m256 W0_1 = { 1.0f, 1.0f, 0.9945219f, 0.9945219f, 0.9781476f, 0.9781476f, 0.95105652f, 0.95105652f };
static const __m256 W0_2 = { 0.5f, 0.5f, 0.49726095f, 0.49726095f, 0.4890738f, 0.4890738f, 0.47552826f, 0.47552826f };
static const __m256 W0_3 = { -0.8660254f, 0.8660254f, -0.8612812f, 0.8612812f, -0.8471007f, 0.8471007f, -0.8236391f, 0.8236391f };
static const __m256 W1_0 = { 0.4452287f, -0.4452287f, 0.57735027f, -0.57735027f, 0.72654253f, -0.72654253f, 0.90040404f, -0.90040404f };
static const __m256 W1_1 = { 0.913545458f, 0.913545458f, 0.8660254f, 0.8660254f, 0.809017f, 0.809017f, 0.7431448f, 0.7431448f };
static const __m256 W1_2 = { 0.4567727f, 0.4567727f, 0.4330127f, 0.4330127f, 0.4045085f, 0.4045085f, 0.3715724f, 0.3715724f };
static const __m256 W1_3 = { -0.79115357f, 0.79115357f, -0.75f, 0.75f, -0.7006293f, 0.7006293f, -0.6435823f, 0.6435823f };
static const __m256 W2_0 = { 1.1106125f, -1.1106125f, 1.3763819f, -1.3763819f, 1.7320508f, -1.7320508f, 2.2460368f, -2.2460368f };
static const __m256 W2_1 = { 0.6691306f, 0.6691306f, 0.58778525f, 0.58778525f, 0.5f, 0.5f, 0.40673664f, 0.40673664f };
static const __m256 W2_2 = { 0.3345653f, 0.3345653f, 0.29389263f, 0.29389263f, 0.25f, 0.25f, 0.20336832f, 0.20336832f };
static const __m256 W2_3 = { -0.5794841f, 0.5794841f, -0.50903696f, 0.50903696f, -0.4330127f, 0.4330127f, -0.35224427f, 0.35224427f };
static const __m256 W3_0 = { 3.0776835f, -3.0776835f, 4.70463f, -4.70463f, 9.514364f, -9.514364f, 1.0737418e+09f, -1.0737418e+09f };
static const __m256 W3_1 = { 0.309017f, 0.309017f, 0.20791169f, 0.20791169f, 0.104528463f, 0.104528463f, 9.313226e-10f, 9.313226e-10f };
static const __m256 W3_2 = { 0.1545085f, 0.1545085f, 0.103955845f, 0.103955845f, 0.052264232f, 0.052264232f, 4.656613e-10f, 4.656613e-10f };
static const __m256 W3_3 = { -0.26761657f, 0.26761657f, -0.18005681f, 0.18005681f, -0.0905243f, 0.0905243f, -8.06549e-10f, 8.06549e-10f };
static const __m256 W4_0 = { -9.514364f, 9.514364f, -4.70463f, 4.70463f, -3.0776835f, 3.0776835f, -2.2460368f, 2.2460368f };
static const __m256 W4_1 = { -0.104528463f, -0.104528463f, -0.20791169f, -0.20791169f, -0.309017f, -0.309017f, -0.40673664f, -0.40673664f };
static const __m256 W4_2 = { -0.052264232f, -0.052264232f, -0.103955845f, -0.103955845f, -0.1545085f, -0.1545085f, -0.20336832f, -0.20336832f };
static const __m256 W4_3 = { 0.0905243f, -0.0905243f, 0.18005681f, -0.18005681f, 0.26761657f, -0.26761657f, 0.35224427f, -0.35224427f };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
int fcp_whole_60_bwd_avx512_f32(const void *plan, int dir, const float *in, float *out)
{
    const char *const x = (const char *)in;
    char *const y = (char *)out;
    (void)plan;
    (void)dir;
    const __m256 v0 = wrapped_2(x + 464, x);
    const __m256 v1 = _mm256_loadu_ps((const float *)(x + 224));
    const __m256 v2 = _mm256_add_ps(v0, v1);
    const __m256 v3 = _mm256_sub_ps(v0, v1);
    const __m256 v4 = _mm256_loadu_ps((const float *)(x + 104));
    const __m256 v5 = _mm256_loadu_ps((const float *)(x + 344));
    const __m256 v6 = _mm256_add_ps(v4, v5);
    const __m256 v7 = _mm256_sub_ps(v4, v5);
    const __m256 v8 = SWAP(v7);
    const __m256 v9 = _mm256_add_ps(v2, v6);
    const __m256 v10 = _mm256_sub_ps(v2, v6);
    const __m256 v11 = _mm256_fmadd_ps(K_turn, v8, v3);
    const __m256 v12 = _mm256_fnmadd_ps(K_turn, v8, v3);
    const __m256 v13 = _mm256_loadu_ps((const float *)(x + 80));
    const __m256 v14 = _mm256_loadu_ps((const float *)(x + 320));
    const __m256 v15 = _mm256_add_ps(v13, v14);
    const __m256 v16 = _mm256_sub_ps(v13, v14);
    const __m256 v17 = _mm256_loadu_ps((const float *)(x + 200));
    const __m256 v18 = _mm256_loadu_ps((const float *)(x + 440));
    const __m256 v19 = _mm256_add_ps(v17, v18);
    const __m256 v20 = _mm256_sub_ps(v17, v18);
    const __m256 v21 = SWAP(v20);
    const __m256 v22 = _mm256_add_ps(v15, v19);
    const __m256 v23 = _mm256_sub_ps(v15, v19);
    const __m256 v24 = _mm256_fmadd_ps(K_turn, v21, v16);
    const __m256 v25 = _mm256_fnmadd_ps(K_turn, v21, v16);
    const __m256 v26 = _mm256_loadu_ps((const float *)(x + 176));
    const __m256 v27 = _mm256_loadu_ps((const float *)(x + 416));
    const __m256 v28 = _mm256_add_ps(v26, v27);
    const __m256 v29 = _mm256_sub_ps(v26, v27);
    const __m256 v30 = _mm256_loadu_ps((const float *)(x + 296));
    const __m256 v31 = _mm256_loadu_ps((const float *)(x + 56));
    const __m256 v32 = _mm256_add_ps(v30, v31);
    const __m256 v33 = _mm256_sub_ps(v30, v31);
    const __m256 v34 = SWAP(v33);
    const __m256 v35 = _mm256_add_ps(v28, v32);
    const __m256 v36 = _mm256_sub_ps(v28, v32);
    const __m256 v37 = _mm256_fmadd_ps(K_turn, v34, v29);
    const __m256 v38 = _mm256_fnmadd_ps(K_turn, v34, v29);
    const __m256 v39 = _mm256_loadu_ps((const float *)(x + 272));
    const __m256 v40 = _mm256_loadu_ps((const float *)(x + 32));
    const __m256 v41 = _mm256_add_ps(v39, v40);
    const __m256 v42 = _mm256_sub_ps(v39, v40);
    const __m256 v43 = _mm256_loadu_ps((const float *)(x + 392));
    const __m256 v44 = _mm256_loadu_ps((const float *)(x + 152));
    const __m256 v45 = _mm256_add_ps(v43, v44);
    const __m256 v46 = _mm256_sub_ps(v43, v44);
    const __m256 v47 = SWAP(v46);
    const __m256 v48 = _mm256_add_ps(v41, v45);
    const __m256 v49 = _mm256_sub_ps(v41, v45);
    const __m256 v50 = _mm256_fmadd_ps(K_turn, v47, v42);
    const __m256 v51 = _mm256_fnmadd_ps(K_turn, v47, v42);
    const __m256 v52 = _mm256_loadu_ps((const float *)(x + 368));
    const __m256 v53 = _mm256_loadu_ps((const float *)(x + 128));
    const __m256 v54 = _mm256_add_ps(v52, v53);
    const __m256 v55 = _mm256_sub_ps(v52, v53);
    const __m256 v56 = _mm256_loadu_ps((const float *)(x + 8));
    const __m256 v57 = _mm256_loadu_ps((const float *)(x + 248));
    const __m256 v58 = _mm256_add_ps(v56, v57);
    const __m256 v59 = _mm256_sub_ps(v56, v57);
    const __m256 v60 = SWAP(v59);
    const __m256 v61 = _mm256_add_ps(v54, v58);
    const __m256 v62 = _mm256_sub_ps(v54, v58);
    const __m256 v63 = _mm256_fmadd_ps(K_turn, v60, v55);
    const __m256 v64 = _mm256_fnmadd_ps(K_turn, v60, v55);
    const __m256 v65 = _mm256_add_ps(v22, v61);
    const __m256 v66 = _mm256_sub_ps(v22, v61);
    const __m256 v67 = SWAP(v66);
    const __m256 v68 = _mm256_add_ps(v35, v48);
    const __m256 v69 = _mm256_sub_ps(v35, v48);
    const __m256 v70 = SWAP(v69);
    const __m256 v71 = _mm256_add_ps(v65, v68);
    const __m256 v72 = _mm256_sub_ps(v65, v68);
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
    const __m256 v83 = _mm256_add_ps(v24, v63);
    const __m256 v84 = _mm256_sub_ps(v24, v63);
    const __m256 v85 = SWAP(v84);
    const __m256 v86 = _mm256_add_ps(v37, v50);
    const __m256 v87 = _mm256_sub_ps(v37, v50);
    const __m256 v88 = SWAP(v87);
    const __m256 v89 = _mm256_add_ps(v83, v86);
    const __m256 v90 = _mm256_sub_ps(v83, v86);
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
    const __m256 v101 = _mm256_add_ps(v23, v62);
    const __m256 v102 = _mm256_sub_ps(v23, v62);
    const __m256 v103 = SWAP(v102);
    const __m256 v104 = _mm256_add_ps(v36, v49);
    const __m256 v105 = _mm256_sub_ps(v36, v49);
    const __m256 v106 = SWAP(v105);
    const __m256 v107 = _mm256_add_ps(v101, v104);
    const __m256 v108 = _mm256_sub_ps(v101, v104);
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
    const __m256 v120 = _mm256_sub_ps(v25, v64);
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
    const __m256 v142 = LANES_LOW(v138, v140);
    const __m256 v143 = LANES_HIGH(v137, v139);
    const __m256 v144 = LANES_HIGH(v138, v140);
    const __m256 v145 = PAIRLO(v80, v91);
    const __m256 v146 = PAIRHI(v80, v91);
    const __m256 v147 = PAIRLO(v115, v135);
    const __m256 v148 = PAIRHI(v115, v135);
    const __m256 v150 = LANES_LOW(v146, v148);
    const __m256 v151 = LANES_HIGH(v145, v147);
    const __m256 v152 = LANES_HIGH(v146, v148);
    const __m256 v153 = PAIRLO(v82, v98);
    const __m256 v154 = PAIRHI(v82, v98);
    const __m256 v155 = PAIRLO(v109, v133);
    const __m256 v156 = PAIRHI(v109, v133);
    const __m256 v158 = LANES_LOW(v154, v156);
    const __m256 v159 = LANES_HIGH(v153, v155);
    const __m256 v160 = LANES_HIGH(v154, v156);
    const __m256 v161 = PAIRLO(v81, v100);
    const __m256 v162 = PAIRHI(v81, v100);
    const __m256 v163 = PAIRLO(v116, v127);
    const __m256 v164 = PAIRHI(v116, v127);
    const __m256 v166 = LANES_LOW(v162, v164);
    const __m256 v167 = LANES_HIGH(v161, v163);
    const __m256 v168 = LANES_HIGH(v162, v164);
    const __m256 v169 = PAIRLO(v79, v99);
    const __m256 v170 = PAIRHI(v79, v99);
    const __m256 v171 = PAIRLO(v118, v134);
    const __m256 v172 = PAIRHI(v118, v134);
    const __m256 v174 = LANES_LOW(v170, v172);
    const __m256 v175 = LANES_HIGH(v169, v171);
    const __m256 v176 = LANES_HIGH(v170, v172);
    const __m256 v177 = _mm256_add_ps(v144, v142);
    const __m256 v178 = _mm256_sub_ps(v144, v142);
    const __m256 v179 = SWAP(v178);
    const __m256 v180 = _mm256_fnmadd_ps(W0_0, v179, v177);
    const __m256 v181 = _mm256_fmadd_ps(W0_0, v177, v179);
    const __m256 v182 = _mm256_fmadd_ps(W0_1, v180, v143);
    const __m256 v183 = _mm256_fnmadd_ps(W0_2, v180, v143);
    const __m256 v184 = _mm256_fmadd_ps(W0_3, v181, v183);
    const __m256 v185 = _mm256_fnmadd_ps(W0_3, v181, v183);
    _mm256_storeu_ps((float *)y, v182);
    _mm256_storeu_ps((float *)(y + 160), v184);
    _mm256_storeu_ps((float *)(y + 320), v185);
    const __m256 v186 = _mm256_add_ps(v152, v150);
    const __m256 v187 = _mm256_sub_ps(v152, v150);
    const __m256 v188 = SWAP(v187);
    const __m256 v189 = _mm256_fnmadd_ps(W1_0, v188, v186);
    const __m256 v190 = _mm256_fmadd_ps(W1_0, v186, v188);
    const __m256 v191 = _mm256_fmadd_ps(W1_1, v189, v151);
    const __m256 v192 = _mm256_fnmadd_ps(W1_2, v189, v151);
    const __m256 v193 = _mm256_fmadd_ps(W1_3, v190, v192);
    const __m256 v194 = _mm256_fnmadd_ps(W1_3, v190, v192);
    _mm256_storeu_ps((float *)(y + 32), v191);
    _mm256_storeu_ps((float *)(y + 192), v193);
    _mm256_storeu_ps((float *)(y + 352), v194);
    const __m256 v195 = _mm256_add_ps(v160, v158);
    const __m256 v196 = _mm256_sub_ps(v160, v158);
    const __m256 v197 = SWAP(v196);
    const __m256 v198 = _mm256_fnmadd_ps(W2_0, v197, v195);
    const __m256 v199 = _mm256_fmadd_ps(W2_0, v195, v197);
    const __m256 v200 = _mm256_fmadd_ps(W2_1, v198, v159);
    const __m256 v201 = _mm256_fnmadd_ps(W2_2, v198, v159);
    const __m256 v202 = _mm256_fmadd_ps(W2_3, v199, v201);
    const __m256 v203 = _mm256_fnmadd_ps(W2_3, v199, v201);
    _mm256_storeu_ps((float *)(y + 64), v200);
    _mm256_storeu_ps((float *)(y + 224), v202);
    _mm256_storeu_ps((float *)(y + 384), v203);
    const __m256 v204 = _mm256_add_ps(v168, v166);
    const __m256 v205 = _mm256_sub_ps(v168, v166);
    const __m256 v206 = SWAP(v205);
    const __m256 v207 = _mm256_fnmadd_ps(W3_0, v206, v204);
    const __m256 v208 = _mm256_fmadd_ps(W3_0, v204, v206);
    const __m256 v209 = _mm256_fmadd_ps(W3_1, v207, v167);
    const __m256 v210 = _mm256_fnmadd_ps(W3_2, v207, v167);
    const __m256 v211 = _mm256_fmadd_ps(W3_3, v208, v210);
    const __m256 v212 = _mm256_fnmadd_ps(W3_3, v208, v210);
    _mm256_storeu_ps((float *)(y + 96), v209);
    _mm256_storeu_ps((float *)(y + 256), v211);
    _mm256_storeu_ps((float *)(y + 416), v212);
    const __m256 v213 = _mm256_add_ps(v176, v174);
    const __m256 v214 = _mm256_sub_ps(v176, v174);
    const __m256 v215 = SWAP(v214);
    const __m256 v216 = _mm256_fnmadd_ps(W4_0, v215, v213);
    const __m256 v217 = _mm256_fmadd_ps(W4_0, v213, v215);
    const __m256 v218 = _mm256_fmadd_ps(W4_1, v216, v175);
    const __m256 v219 = _mm256_fnmadd_ps(W4_2, v216, v175);
    const __m256 v220 = _mm256_fmadd_ps(W4_3, v217, v219);
    const __m256 v221 = _mm256_fnmadd_ps(W4_3, v217, v219);
    _mm256_storeu_ps((float *)(y + 128), v218);
    _mm256_storeu_ps((float *)(y + 288), v220);
    _mm256_storeu_ps((float *)(y + 448), v221);
    return 0;
}
