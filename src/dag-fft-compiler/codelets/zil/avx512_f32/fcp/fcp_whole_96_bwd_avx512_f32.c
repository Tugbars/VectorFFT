/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* fcp_whole_96_bwd_avx512_f32 - the transform of 96 points, whole.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   One backward complex DFT of 96 points, not normalized, from in to out, which may be one
 *   array. The values are interleaved, and the buffers need no alignment beyond that of a number.
 *   The transform is one of 12 x 8 points: transforms of 12 points over the 8 columns, then
 *   butterflies of radix 8 under the twiddles of 4 rows, or of the rows that are left. The
 *   columns are taken in signed digits, so the legs j and -j of these butterflies have conjugate
 *   twiddles, and the constants hold the products of the twiddles and the butterfly.
 *   The kernel has the parameters of a plan's executor, so that a plan calls it without anything
 *   in between. It does not read the first two.
 *
 * Figures, the whole transform
 *   register width         256 bits (ymm): 8 floats in a register, 32 registers
 *   arithmetic             198: 87 add/sub, 3 mul, 108 fused multiply-add, 0 sign flips
 *   shuffles               74
 *   loads / stores         24 / 24
 *   values alive at once   26 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_fcp.exe --isa avx512_f32 --kernel fcp_whole_96_bwd_avx512_f32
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
static const __m256 K_half = { 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f };
static const __m256 K_sin_3 = { -0.8660254f, 0.8660254f, -0.8660254f, 0.8660254f, -0.8660254f, 0.8660254f, -0.8660254f, 0.8660254f };
static const __m256 K_turn = { -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f };
static const __m256 W0_0 = { 0.0f, 0.0f, -0.2679492f, 0.2679492f, -0.57735027f, 0.57735027f, -1.0f, 1.0f };
static const __m256 W0_1 = { 1.0f, 1.0f, 0.9659258f, 0.9659258f, 0.8660254f, 0.8660254f, 0.70710678f, 0.70710678f };
static const __m256 W0_10 = { 0.70710678f, 0.70710678f, 0.7055928f, 0.7055928f, 0.7010574f, 0.7010574f, 0.693519923f, 0.693519923f };
static const __m256 W0_2 = { 0.0f, 0.0f, 0.1316525f, -0.1316525f, 0.2679492f, -0.2679492f, 0.41421356f, -0.41421356f };
static const __m256 W0_3 = { 1.0f, 1.0f, 0.9914449f, 0.9914449f, 0.9659258f, 0.9659258f, 0.9238795f, 0.9238795f };
static const __m256 W0_4 = { -1.0f, 1.0f, -0.9914449f, 0.9914449f, -0.9659258f, 0.9659258f, -0.9238795f, 0.9238795f };
static const __m256 W0_5 = { 0.0f, 0.0f, 0.065543463f, -0.065543463f, 0.1316525f, -0.1316525f, 0.19891237f, -0.19891237f };
static const __m256 W0_6 = { 0.0f, 0.0f, 0.19891237f, -0.19891237f, 0.41421356f, -0.41421356f, 0.6681786f, -0.6681786f };
static const __m256 W0_7 = { 1.0f, 1.0f, 0.9828897f, 0.9828897f, 0.93185165f, 0.93185165f, 0.84775907f, 0.84775907f };
static const __m256 W0_8 = { 1.0f, 1.0f, 0.99785892f, 0.99785892f, 0.9914449f, 0.9914449f, 0.98078528f, 0.98078528f };
static const __m256 W0_9 = { -1.0f, 1.0f, -0.99785892f, 0.99785892f, -0.9914449f, 0.9914449f, -0.98078528f, 0.98078528f };
static const __m256 W1_0 = { -1.7320508f, 1.7320508f, -3.732051f, 3.732051f, -1.0737418e+09f, 1.0737418e+09f, 3.732051f, -3.732051f };
static const __m256 W1_1 = { 0.5f, 0.5f, 0.25881905f, 0.25881905f, 9.313226e-10f, 9.313226e-10f, -0.25881905f, -0.25881905f };
static const __m256 W1_10 = { 0.6830127f, 0.6830127f, 0.6695807f, 0.6695807f, 0.6532815f, 0.6532815f, 0.6341848f, 0.6341848f };
static const __m256 W1_2 = { 0.57735027f, -0.57735027f, 0.767327f, -0.767327f, 1.0f, -1.0f, 1.3032254f, -1.3032254f };
static const __m256 W1_3 = { 0.8660254f, 0.8660254f, 0.7933533f, 0.7933533f, 0.70710678f, 0.70710678f, 0.6087614f, 0.6087614f };
static const __m256 W1_4 = { -0.8660254f, 0.8660254f, -0.7933533f, 0.7933533f, -0.70710678f, 0.70710678f, -0.6087614f, 0.6087614f };
static const __m256 W1_5 = { 0.2679492f, -0.2679492f, 0.33945426f, -0.33945426f, 0.41421356f, -0.41421356f, 0.49314543f, -0.49314543f };
static const __m256 W1_6 = { 1.0f, -1.0f, 1.4966058f, -1.4966058f, 2.4142136f, -2.4142136f, 5.0273395f, -5.0273395f };
static const __m256 W1_7 = { 0.73205081f, 0.73205081f, 0.5867067f, 0.5867067f, 0.41421356f, 0.41421356f, 0.21752286f, 0.21752286f };
static const __m256 W1_8 = { 0.9659258f, 0.9659258f, 0.9469301f, 0.9469301f, 0.9238795f, 0.9238795f, 0.89687274f, 0.89687274f };
static const __m256 W1_9 = { -0.9659258f, 0.9659258f, -0.9469301f, 0.9469301f, -0.9238795f, 0.9238795f, -0.89687274f, 0.89687274f };
static const __m256 W2_0 = { 1.7320508f, -1.7320508f, 1.0f, -1.0f, 0.57735027f, -0.57735027f, 0.2679492f, -0.2679492f };
static const __m256 W2_1 = { -0.5f, -0.5f, -0.70710678f, -0.70710678f, -0.8660254f, -0.8660254f, -0.9659258f, -0.9659258f };
static const __m256 W2_10 = { 0.61237244f, 0.61237244f, 0.5879378f, 0.5879378f, 0.5609855f, 0.5609855f, 0.53163103f, 0.53163103f };
static const __m256 W2_2 = { 1.7320508f, -1.7320508f, 2.4142136f, -2.4142136f, 3.732051f, -3.732051f, 7.595754f, -7.595754f };
static const __m256 W2_3 = { 0.5f, 0.5f, 0.38268343f, 0.38268343f, 0.25881905f, 0.25881905f, 0.13052619f, 0.13052619f };
static const __m256 W2_4 = { -0.5f, 0.5f, -0.38268343f, 0.38268343f, -0.25881905f, 0.25881905f, -0.13052619f, 0.13052619f };
static const __m256 W2_5 = { 0.57735027f, -0.57735027f, 0.6681786f, -0.6681786f, 0.767327f, -0.767327f, 0.8769765f, -0.8769765f };
static const __m256 W2_6 = { 1.0737418e+09f, -1.0737418e+09f, -5.0273395f, 5.0273395f, -2.4142136f, 2.4142136f, -1.4966058f, 1.4966058f };
static const __m256 W2_7 = { 1.0753987e-09f, 1.0753987e-09f, -0.23463314f, -0.23463314f, -0.4823619f, -0.4823619f, -0.73894762f, -0.73894762f };
static const __m256 W2_8 = { 0.8660254f, 0.8660254f, 0.8314696f, 0.8314696f, 0.7933533f, 0.7933533f, 0.7518398f, 0.7518398f };
static const __m256 W2_9 = { -0.8660254f, 0.8660254f, -0.8314696f, 0.8314696f, -0.7933533f, 0.7933533f, -0.7518398f, 0.7518398f };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
int fcp_whole_96_bwd_avx512_f32(const void *plan, int dir, const float *in, float *out)
{
    const char *const x = (const char *)in;
    char *const y = (char *)out;
    (void)plan;
    (void)dir;
    const __m256 v0 = _mm256_loadu_ps((const float *)(x + 736));
    const __m256 v1 = _mm256_loadu_ps((const float *)(x + 352));
    const __m256 v2 = _mm256_add_ps(v0, v1);
    const __m256 v3 = _mm256_sub_ps(v0, v1);
    const __m256 v4 = _mm256_loadu_ps((const float *)(x + 160));
    const __m256 v5 = _mm256_loadu_ps((const float *)(x + 544));
    const __m256 v6 = _mm256_add_ps(v4, v5);
    const __m256 v7 = _mm256_sub_ps(v4, v5);
    const __m256 v8 = SWAP(v7);
    const __m256 v9 = _mm256_add_ps(v2, v6);
    const __m256 v10 = _mm256_sub_ps(v2, v6);
    const __m256 v11 = _mm256_fmadd_ps(K_turn, v8, v3);
    const __m256 v12 = _mm256_fnmadd_ps(K_turn, v8, v3);
    const __m256 v13 = _mm256_loadu_ps((const float *)(x + 224));
    const __m256 v14 = _mm256_loadu_ps((const float *)(x + 608));
    const __m256 v15 = _mm256_add_ps(v13, v14);
    const __m256 v16 = _mm256_sub_ps(v13, v14);
    const __m256 v17 = _mm256_loadu_ps((const float *)(x + 416));
    const __m256 v18 = _mm256_loadu_ps((const float *)(x + 32));
    const __m256 v19 = _mm256_add_ps(v17, v18);
    const __m256 v20 = _mm256_sub_ps(v17, v18);
    const __m256 v21 = SWAP(v20);
    const __m256 v22 = _mm256_add_ps(v15, v19);
    const __m256 v23 = _mm256_sub_ps(v15, v19);
    const __m256 v24 = _mm256_fmadd_ps(K_turn, v21, v16);
    const __m256 v25 = _mm256_fnmadd_ps(K_turn, v21, v16);
    const __m256 v26 = _mm256_loadu_ps((const float *)(x + 480));
    const __m256 v27 = _mm256_loadu_ps((const float *)(x + 96));
    const __m256 v28 = _mm256_add_ps(v26, v27);
    const __m256 v29 = _mm256_sub_ps(v26, v27);
    const __m256 v30 = _mm256_loadu_ps((const float *)(x + 672));
    const __m256 v31 = _mm256_loadu_ps((const float *)(x + 288));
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
    const __m256 v91 = _mm256_loadu_ps((const float *)x);
    const __m256 v92 = _mm256_loadu_ps((const float *)(x + 384));
    const __m256 v93 = _mm256_add_ps(v91, v92);
    const __m256 v94 = _mm256_sub_ps(v91, v92);
    const __m256 v95 = _mm256_loadu_ps((const float *)(x + 192));
    const __m256 v96 = _mm256_loadu_ps((const float *)(x + 576));
    const __m256 v97 = _mm256_add_ps(v95, v96);
    const __m256 v98 = _mm256_sub_ps(v95, v96);
    const __m256 v99 = SWAP(v98);
    const __m256 v100 = _mm256_add_ps(v93, v97);
    const __m256 v101 = _mm256_sub_ps(v93, v97);
    const __m256 v102 = _mm256_fmadd_ps(K_turn, v99, v94);
    const __m256 v103 = _mm256_fnmadd_ps(K_turn, v99, v94);
    const __m256 v104 = _mm256_loadu_ps((const float *)(x + 256));
    const __m256 v105 = _mm256_loadu_ps((const float *)(x + 640));
    const __m256 v106 = _mm256_add_ps(v104, v105);
    const __m256 v107 = _mm256_sub_ps(v104, v105);
    const __m256 v108 = _mm256_loadu_ps((const float *)(x + 448));
    const __m256 v109 = _mm256_loadu_ps((const float *)(x + 64));
    const __m256 v110 = _mm256_add_ps(v108, v109);
    const __m256 v111 = _mm256_sub_ps(v108, v109);
    const __m256 v112 = SWAP(v111);
    const __m256 v113 = _mm256_add_ps(v106, v110);
    const __m256 v114 = _mm256_sub_ps(v106, v110);
    const __m256 v115 = _mm256_fmadd_ps(K_turn, v112, v107);
    const __m256 v116 = _mm256_fnmadd_ps(K_turn, v112, v107);
    const __m256 v117 = _mm256_loadu_ps((const float *)(x + 512));
    const __m256 v118 = _mm256_loadu_ps((const float *)(x + 128));
    const __m256 v119 = _mm256_add_ps(v117, v118);
    const __m256 v120 = _mm256_sub_ps(v117, v118);
    const __m256 v121 = _mm256_loadu_ps((const float *)(x + 704));
    const __m256 v122 = _mm256_loadu_ps((const float *)(x + 320));
    const __m256 v123 = _mm256_add_ps(v121, v122);
    const __m256 v124 = _mm256_sub_ps(v121, v122);
    const __m256 v125 = SWAP(v124);
    const __m256 v126 = _mm256_add_ps(v119, v123);
    const __m256 v127 = _mm256_sub_ps(v119, v123);
    const __m256 v128 = _mm256_fmadd_ps(K_turn, v125, v120);
    const __m256 v129 = _mm256_fnmadd_ps(K_turn, v125, v120);
    const __m256 v130 = _mm256_add_ps(v113, v126);
    const __m256 v131 = _mm256_sub_ps(v113, v126);
    const __m256 v132 = SWAP(v131);
    const __m256 v133 = _mm256_add_ps(v100, v130);
    const __m256 v134 = _mm256_fnmadd_ps(K_half, v130, v100);
    const __m256 v135 = _mm256_fmadd_ps(K_sin_3, v132, v134);
    const __m256 v136 = _mm256_fnmadd_ps(K_sin_3, v132, v134);
    const __m256 v137 = _mm256_add_ps(v115, v128);
    const __m256 v138 = _mm256_sub_ps(v115, v128);
    const __m256 v139 = SWAP(v138);
    const __m256 v140 = _mm256_add_ps(v102, v137);
    const __m256 v141 = _mm256_fnmadd_ps(K_half, v137, v102);
    const __m256 v142 = _mm256_fmadd_ps(K_sin_3, v139, v141);
    const __m256 v143 = _mm256_fnmadd_ps(K_sin_3, v139, v141);
    const __m256 v144 = _mm256_add_ps(v114, v127);
    const __m256 v145 = _mm256_sub_ps(v114, v127);
    const __m256 v146 = SWAP(v145);
    const __m256 v147 = _mm256_add_ps(v101, v144);
    const __m256 v148 = _mm256_fnmadd_ps(K_half, v144, v101);
    const __m256 v149 = _mm256_fmadd_ps(K_sin_3, v146, v148);
    const __m256 v150 = _mm256_fnmadd_ps(K_sin_3, v146, v148);
    const __m256 v151 = _mm256_add_ps(v116, v129);
    const __m256 v152 = _mm256_sub_ps(v116, v129);
    const __m256 v153 = SWAP(v152);
    const __m256 v154 = _mm256_add_ps(v103, v151);
    const __m256 v155 = _mm256_fnmadd_ps(K_half, v151, v103);
    const __m256 v156 = _mm256_fmadd_ps(K_sin_3, v153, v155);
    const __m256 v157 = _mm256_fnmadd_ps(K_sin_3, v153, v155);
    const __m256 v158 = PAIRLO(v133, v142);
    const __m256 v159 = PAIRHI(v133, v142);
    const __m256 v160 = PAIRLO(v150, v154);
    const __m256 v161 = PAIRHI(v150, v154);
    const __m256 v162 = LANES_LOW(v158, v160);
    const __m256 v163 = LANES_LOW(v159, v161);
    const __m256 v164 = LANES_HIGH(v158, v160);
    const __m256 v165 = LANES_HIGH(v159, v161);
    const __m256 v166 = PAIRLO(v135, v143);
    const __m256 v167 = PAIRHI(v135, v143);
    const __m256 v168 = PAIRLO(v147, v156);
    const __m256 v169 = PAIRHI(v147, v156);
    const __m256 v170 = LANES_LOW(v166, v168);
    const __m256 v171 = LANES_LOW(v167, v169);
    const __m256 v172 = LANES_HIGH(v166, v168);
    const __m256 v173 = LANES_HIGH(v167, v169);
    const __m256 v174 = PAIRLO(v136, v140);
    const __m256 v175 = PAIRHI(v136, v140);
    const __m256 v176 = PAIRLO(v149, v157);
    const __m256 v177 = PAIRHI(v149, v157);
    const __m256 v178 = LANES_LOW(v174, v176);
    const __m256 v179 = LANES_LOW(v175, v177);
    const __m256 v180 = LANES_HIGH(v174, v176);
    const __m256 v181 = LANES_HIGH(v175, v177);
    const __m256 v182 = SWAP(v71);
    const __m256 v183 = _mm256_fnmadd_ps(W0_0, v182, v71);
    const __m256 v184 = _mm256_fnmadd_ps(W0_1, v183, v162);
    const __m256 v185 = _mm256_fmadd_ps(W0_1, v183, v162);
    const __m256 v186 = _mm256_add_ps(v164, v73);
    const __m256 v187 = _mm256_sub_ps(v164, v73);
    const __m256 v188 = SWAP(v187);
    const __m256 v189 = _mm256_fnmadd_ps(W0_2, v188, v186);
    const __m256 v190 = _mm256_fmadd_ps(W0_2, v186, v188);
    const __m256 v191 = _mm256_fnmadd_ps(W0_3, v189, v185);
    const __m256 v192 = _mm256_fmadd_ps(W0_3, v189, v185);
    const __m256 v193 = _mm256_fmadd_ps(W0_4, v190, v184);
    const __m256 v194 = _mm256_fnmadd_ps(W0_4, v190, v184);
    const __m256 v195 = _mm256_add_ps(v163, v74);
    const __m256 v196 = _mm256_sub_ps(v163, v74);
    const __m256 v197 = SWAP(v196);
    const __m256 v198 = _mm256_fnmadd_ps(W0_5, v197, v195);
    const __m256 v199 = _mm256_fmadd_ps(W0_5, v195, v197);
    const __m256 v200 = _mm256_add_ps(v165, v72);
    const __m256 v201 = _mm256_sub_ps(v165, v72);
    const __m256 v202 = SWAP(v201);
    const __m256 v203 = _mm256_fnmadd_ps(W0_6, v202, v200);
    const __m256 v204 = _mm256_fmadd_ps(W0_6, v200, v202);
    const __m256 v205 = _mm256_fnmadd_ps(W0_7, v203, v198);
    const __m256 v206 = _mm256_fmadd_ps(W0_7, v203, v198);
    const __m256 v207 = _mm256_fnmadd_ps(W0_7, v204, v199);
    const __m256 v208 = _mm256_fmadd_ps(W0_7, v204, v199);
    const __m256 v209 = _mm256_fnmadd_ps(W0_8, v206, v192);
    const __m256 v210 = _mm256_fmadd_ps(W0_8, v206, v192);
    const __m256 v211 = _mm256_fmadd_ps(W0_9, v207, v191);
    const __m256 v212 = _mm256_fnmadd_ps(W0_9, v207, v191);
    const __m256 v213 = _mm256_addsub_ps(v205, v208);
    const __m256 v214 = _mm256_fnmadd_ps(K_turn, v208, v205);
    const __m256 v215 = _mm256_mul_ps(W0_10, v213);
    const __m256 v216 = _mm256_sub_ps(v193, v215);
    const __m256 v217 = _mm256_add_ps(v193, v215);
    const __m256 v218 = _mm256_fnmadd_ps(W0_10, v214, v194);
    const __m256 v219 = _mm256_fmadd_ps(W0_10, v214, v194);
    _mm256_storeu_ps((float *)y, v210);
    _mm256_storeu_ps((float *)(y + 96), v217);
    _mm256_storeu_ps((float *)(y + 192), v211);
    _mm256_storeu_ps((float *)(y + 288), v218);
    _mm256_storeu_ps((float *)(y + 384), v209);
    _mm256_storeu_ps((float *)(y + 480), v216);
    _mm256_storeu_ps((float *)(y + 576), v212);
    _mm256_storeu_ps((float *)(y + 672), v219);
    const __m256 v220 = SWAP(v79);
    const __m256 v221 = _mm256_fnmadd_ps(W1_0, v220, v79);
    const __m256 v222 = _mm256_fnmadd_ps(W1_1, v221, v170);
    const __m256 v223 = _mm256_fmadd_ps(W1_1, v221, v170);
    const __m256 v224 = _mm256_add_ps(v172, v81);
    const __m256 v225 = _mm256_sub_ps(v172, v81);
    const __m256 v226 = SWAP(v225);
    const __m256 v227 = _mm256_fnmadd_ps(W1_2, v226, v224);
    const __m256 v228 = _mm256_fmadd_ps(W1_2, v224, v226);
    const __m256 v229 = _mm256_fnmadd_ps(W1_3, v227, v223);
    const __m256 v230 = _mm256_fmadd_ps(W1_3, v227, v223);
    const __m256 v231 = _mm256_fmadd_ps(W1_4, v228, v222);
    const __m256 v232 = _mm256_fnmadd_ps(W1_4, v228, v222);
    const __m256 v233 = _mm256_add_ps(v171, v82);
    const __m256 v234 = _mm256_sub_ps(v171, v82);
    const __m256 v235 = SWAP(v234);
    const __m256 v236 = _mm256_fnmadd_ps(W1_5, v235, v233);
    const __m256 v237 = _mm256_fmadd_ps(W1_5, v233, v235);
    const __m256 v238 = _mm256_add_ps(v173, v80);
    const __m256 v239 = _mm256_sub_ps(v173, v80);
    const __m256 v240 = SWAP(v239);
    const __m256 v241 = _mm256_fnmadd_ps(W1_6, v240, v238);
    const __m256 v242 = _mm256_fmadd_ps(W1_6, v238, v240);
    const __m256 v243 = _mm256_fnmadd_ps(W1_7, v241, v236);
    const __m256 v244 = _mm256_fmadd_ps(W1_7, v241, v236);
    const __m256 v245 = _mm256_fnmadd_ps(W1_7, v242, v237);
    const __m256 v246 = _mm256_fmadd_ps(W1_7, v242, v237);
    const __m256 v247 = _mm256_fnmadd_ps(W1_8, v244, v230);
    const __m256 v248 = _mm256_fmadd_ps(W1_8, v244, v230);
    const __m256 v249 = _mm256_fmadd_ps(W1_9, v245, v229);
    const __m256 v250 = _mm256_fnmadd_ps(W1_9, v245, v229);
    const __m256 v251 = _mm256_addsub_ps(v243, v246);
    const __m256 v252 = _mm256_fnmadd_ps(K_turn, v246, v243);
    const __m256 v253 = _mm256_mul_ps(W1_10, v251);
    const __m256 v254 = _mm256_sub_ps(v231, v253);
    const __m256 v255 = _mm256_add_ps(v231, v253);
    const __m256 v256 = _mm256_fnmadd_ps(W1_10, v252, v232);
    const __m256 v257 = _mm256_fmadd_ps(W1_10, v252, v232);
    _mm256_storeu_ps((float *)(y + 32), v248);
    _mm256_storeu_ps((float *)(y + 128), v255);
    _mm256_storeu_ps((float *)(y + 224), v249);
    _mm256_storeu_ps((float *)(y + 320), v256);
    _mm256_storeu_ps((float *)(y + 416), v247);
    _mm256_storeu_ps((float *)(y + 512), v254);
    _mm256_storeu_ps((float *)(y + 608), v250);
    _mm256_storeu_ps((float *)(y + 704), v257);
    const __m256 v258 = SWAP(v87);
    const __m256 v259 = _mm256_fnmadd_ps(W2_0, v258, v87);
    const __m256 v260 = _mm256_fnmadd_ps(W2_1, v259, v178);
    const __m256 v261 = _mm256_fmadd_ps(W2_1, v259, v178);
    const __m256 v262 = _mm256_add_ps(v180, v89);
    const __m256 v263 = _mm256_sub_ps(v180, v89);
    const __m256 v264 = SWAP(v263);
    const __m256 v265 = _mm256_fnmadd_ps(W2_2, v264, v262);
    const __m256 v266 = _mm256_fmadd_ps(W2_2, v262, v264);
    const __m256 v267 = _mm256_fnmadd_ps(W2_3, v265, v261);
    const __m256 v268 = _mm256_fmadd_ps(W2_3, v265, v261);
    const __m256 v269 = _mm256_fmadd_ps(W2_4, v266, v260);
    const __m256 v270 = _mm256_fnmadd_ps(W2_4, v266, v260);
    const __m256 v271 = _mm256_add_ps(v179, v90);
    const __m256 v272 = _mm256_sub_ps(v179, v90);
    const __m256 v273 = SWAP(v272);
    const __m256 v274 = _mm256_fnmadd_ps(W2_5, v273, v271);
    const __m256 v275 = _mm256_fmadd_ps(W2_5, v271, v273);
    const __m256 v276 = _mm256_add_ps(v181, v88);
    const __m256 v277 = _mm256_sub_ps(v181, v88);
    const __m256 v278 = SWAP(v277);
    const __m256 v279 = _mm256_fnmadd_ps(W2_6, v278, v276);
    const __m256 v280 = _mm256_fmadd_ps(W2_6, v276, v278);
    const __m256 v281 = _mm256_fnmadd_ps(W2_7, v279, v274);
    const __m256 v282 = _mm256_fmadd_ps(W2_7, v279, v274);
    const __m256 v283 = _mm256_fnmadd_ps(W2_7, v280, v275);
    const __m256 v284 = _mm256_fmadd_ps(W2_7, v280, v275);
    const __m256 v285 = _mm256_fnmadd_ps(W2_8, v282, v268);
    const __m256 v286 = _mm256_fmadd_ps(W2_8, v282, v268);
    const __m256 v287 = _mm256_fmadd_ps(W2_9, v283, v267);
    const __m256 v288 = _mm256_fnmadd_ps(W2_9, v283, v267);
    const __m256 v289 = _mm256_addsub_ps(v281, v284);
    const __m256 v290 = _mm256_fnmadd_ps(K_turn, v284, v281);
    const __m256 v291 = _mm256_mul_ps(W2_10, v289);
    const __m256 v292 = _mm256_sub_ps(v269, v291);
    const __m256 v293 = _mm256_add_ps(v269, v291);
    const __m256 v294 = _mm256_fnmadd_ps(W2_10, v290, v270);
    const __m256 v295 = _mm256_fmadd_ps(W2_10, v290, v270);
    _mm256_storeu_ps((float *)(y + 64), v286);
    _mm256_storeu_ps((float *)(y + 160), v293);
    _mm256_storeu_ps((float *)(y + 256), v287);
    _mm256_storeu_ps((float *)(y + 352), v294);
    _mm256_storeu_ps((float *)(y + 448), v285);
    _mm256_storeu_ps((float *)(y + 544), v292);
    _mm256_storeu_ps((float *)(y + 640), v288);
    _mm256_storeu_ps((float *)(y + 736), v295);
    return 0;
}
