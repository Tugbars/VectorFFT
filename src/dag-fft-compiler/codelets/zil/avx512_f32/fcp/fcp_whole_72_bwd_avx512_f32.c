/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* fcp_whole_72_bwd_avx512_f32 - the transform of 72 points, whole.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   One backward complex DFT of 72 points, not normalized, from in to out, which may be one
 *   array. The values are interleaved, and the buffers need no alignment beyond that of a number.
 *   The transform is one of 24 x 3 points: transforms of 24 points over the 3 columns, then
 *   butterflies of radix 3 under the twiddles of 4 rows, or of the rows that are left. The
 *   columns are taken in signed digits, so the legs j and -j of these butterflies have conjugate
 *   twiddles, and the constants hold the products of the twiddles and the butterfly.
 *   The kernel has the parameters of a plan's executor, so that a plan calls it without anything
 *   in between. It does not read the first two.
 *
 * Figures, the whole transform
 *   register width         256 bits (ymm): 8 floats in a register, 32 registers
 *   arithmetic             174: 84 add/sub, 0 mul, 90 fused multiply-add, 0 sign flips
 *   shuffles               65
 *   loads / stores         24 / 18
 *   values alive at once   25 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_fcp.exe --isa avx512_f32 --kernel fcp_whole_72_bwd_avx512_f32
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
static const __m256 K_sqrt_half = { 0.70710678f, 0.70710678f, 0.70710678f, 0.70710678f, 0.70710678f, 0.70710678f, 0.70710678f, 0.70710678f };
static const __m256 K_turn = { -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f };
static const __m256 W0_0 = { 0.0f, 0.0f, 0.087488664f, -0.087488664f, 0.17632698f, -0.17632698f, 0.2679492f, -0.2679492f };
static const __m256 W0_1 = { 1.0f, 1.0f, 0.9961947f, 0.9961947f, 0.98480775f, 0.98480775f, 0.9659258f, 0.9659258f };
static const __m256 W0_2 = { 0.5f, 0.5f, 0.49809735f, 0.49809735f, 0.492403877f, 0.492403877f, 0.4829629f, 0.4829629f };
static const __m256 W0_3 = { -0.8660254f, 0.8660254f, -0.8627299f, 0.8627299f, -0.85286853f, 0.85286853f, -0.8365163f, 0.8365163f };
static const __m256 W1_0 = { 0.36397023f, -0.36397023f, 0.46630766f, -0.46630766f, 0.57735027f, -0.57735027f, 0.70020754f, -0.70020754f };
static const __m256 W1_1 = { 0.9396926f, 0.9396926f, 0.9063078f, 0.9063078f, 0.8660254f, 0.8660254f, 0.81915204f, 0.81915204f };
static const __m256 W1_2 = { 0.4698463f, 0.4698463f, 0.4531539f, 0.4531539f, 0.4330127f, 0.4330127f, 0.40957602f, 0.40957602f };
static const __m256 W1_3 = { -0.81379768f, 0.81379768f, -0.7848856f, 0.7848856f, -0.75f, 0.75f, -0.7094065f, 0.7094065f };
static const __m256 W2_0 = { 0.83909963f, -0.83909963f, 1.0f, -1.0f, 1.1917536f, -1.1917536f, 1.428148f, -1.428148f };
static const __m256 W2_1 = { 0.76604444f, 0.76604444f, 0.70710678f, 0.70710678f, 0.64278761f, 0.64278761f, 0.57357644f, 0.57357644f };
static const __m256 W2_2 = { 0.38302222f, 0.38302222f, 0.35355339f, 0.35355339f, 0.321393805f, 0.321393805f, 0.28678822f, 0.28678822f };
static const __m256 W2_3 = { -0.66341395f, 0.66341395f, -0.61237244f, 0.61237244f, -0.5566704f, 0.5566704f, -0.49673176f, 0.49673176f };
static const __m256 W3_0 = { 1.7320508f, -1.7320508f, 2.144507f, -2.144507f, 2.74747742f, -2.74747742f, 3.732051f, -3.732051f };
static const __m256 W3_1 = { 0.5f, 0.5f, 0.42261826f, 0.42261826f, 0.34202014f, 0.34202014f, 0.25881905f, 0.25881905f };
static const __m256 W3_2 = { 0.25f, 0.25f, 0.21130913f, 0.21130913f, 0.17101007f, 0.17101007f, 0.12940952f, 0.12940952f };
static const __m256 W3_3 = { -0.4330127f, 0.4330127f, -0.36599815f, 0.36599815f, -0.29619813f, 0.29619813f, -0.22414387f, 0.22414387f };
static const __m256 W4_0 = { 5.671282f, -5.671282f, 11.4300523f, -11.4300523f, 1.0737418e+09f, -1.0737418e+09f, -11.4300523f, 11.4300523f };
static const __m256 W4_1 = { 0.17364818f, 0.17364818f, 0.087155743f, 0.087155743f, 9.313226e-10f, 9.313226e-10f, -0.087155743f, -0.087155743f };
static const __m256 W4_2 = { 0.08682409f, 0.08682409f, 0.043577871f, 0.043577871f, 4.656613e-10f, 4.656613e-10f, -0.043577871f, -0.043577871f };
static const __m256 W4_3 = { -0.15038373f, 0.15038373f, -0.07547909f, 0.07547909f, -8.06549e-10f, 8.06549e-10f, 0.07547909f, -0.07547909f };
static const __m256 W5_0 = { -5.671282f, 5.671282f, -3.732051f, 3.732051f, -2.74747742f, 2.74747742f, -2.144507f, 2.144507f };
static const __m256 W5_1 = { -0.17364818f, -0.17364818f, -0.25881905f, -0.25881905f, -0.34202014f, -0.34202014f, -0.42261826f, -0.42261826f };
static const __m256 W5_2 = { -0.08682409f, -0.08682409f, -0.12940952f, -0.12940952f, -0.17101007f, -0.17101007f, -0.21130913f, -0.21130913f };
static const __m256 W5_3 = { 0.15038373f, -0.15038373f, 0.22414387f, -0.22414387f, 0.29619813f, -0.29619813f, 0.36599815f, -0.36599815f };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
int fcp_whole_72_bwd_avx512_f32(const void *plan, int dir, const float *in, float *out)
{
    const char *const x = (const char *)in;
    char *const y = (char *)out;
    (void)plan;
    (void)dir;
    const __m256 v0 = wrapped_2(x + 560, x);
    const __m256 v1 = _mm256_loadu_ps((const float *)(x + 272));
    const __m256 v2 = _mm256_add_ps(v0, v1);
    const __m256 v3 = _mm256_sub_ps(v0, v1);
    const __m256 v4 = _mm256_loadu_ps((const float *)(x + 128));
    const __m256 v5 = _mm256_loadu_ps((const float *)(x + 416));
    const __m256 v6 = _mm256_add_ps(v4, v5);
    const __m256 v7 = _mm256_sub_ps(v4, v5);
    const __m256 v8 = SWAP(v7);
    const __m256 v9 = _mm256_add_ps(v2, v6);
    const __m256 v10 = _mm256_sub_ps(v2, v6);
    const __m256 v11 = _mm256_fmadd_ps(K_turn, v8, v3);
    const __m256 v12 = _mm256_fnmadd_ps(K_turn, v8, v3);
    const __m256 v13 = _mm256_loadu_ps((const float *)(x + 56));
    const __m256 v14 = _mm256_loadu_ps((const float *)(x + 488));
    const __m256 v15 = _mm256_add_ps(v13, v14);
    const __m256 v16 = _mm256_sub_ps(v13, v14);
    const __m256 v17 = SWAP(v16);
    const __m256 v18 = _mm256_loadu_ps((const float *)(x + 200));
    const __m256 v19 = _mm256_loadu_ps((const float *)(x + 344));
    const __m256 v20 = _mm256_add_ps(v18, v19);
    const __m256 v21 = _mm256_sub_ps(v18, v19);
    const __m256 v22 = SWAP(v21);
    const __m256 v23 = _mm256_add_ps(v15, v20);
    const __m256 v24 = _mm256_sub_ps(v15, v20);
    const __m256 v25 = _mm256_sub_ps(v17, v22);
    const __m256 v26 = _mm256_add_ps(v17, v22);
    const __m256 v27 = _mm256_add_ps(v9, v23);
    const __m256 v28 = _mm256_sub_ps(v9, v23);
    const __m256 v29 = _mm256_fmadd_ps(K_turn, v25, v10);
    const __m256 v30 = _mm256_fnmadd_ps(K_turn, v25, v10);
    const __m256 v31 = _mm256_fmadd_ps(K_turn, v26, v24);
    const __m256 v32 = _mm256_fnmadd_ps(K_turn, v26, v24);
    const __m256 v33 = _mm256_fnmadd_ps(K_sqrt_half, v31, v11);
    const __m256 v34 = _mm256_fmadd_ps(K_sqrt_half, v31, v11);
    const __m256 v35 = _mm256_fnmadd_ps(K_sqrt_half, v32, v12);
    const __m256 v36 = _mm256_fmadd_ps(K_sqrt_half, v32, v12);
    const __m256 v37 = _mm256_loadu_ps((const float *)(x + 176));
    const __m256 v38 = _mm256_loadu_ps((const float *)(x + 464));
    const __m256 v39 = _mm256_add_ps(v37, v38);
    const __m256 v40 = _mm256_sub_ps(v37, v38);
    const __m256 v41 = _mm256_loadu_ps((const float *)(x + 320));
    const __m256 v42 = _mm256_loadu_ps((const float *)(x + 32));
    const __m256 v43 = _mm256_add_ps(v41, v42);
    const __m256 v44 = _mm256_sub_ps(v41, v42);
    const __m256 v45 = SWAP(v44);
    const __m256 v46 = _mm256_add_ps(v39, v43);
    const __m256 v47 = _mm256_sub_ps(v39, v43);
    const __m256 v48 = _mm256_fmadd_ps(K_turn, v45, v40);
    const __m256 v49 = _mm256_fnmadd_ps(K_turn, v45, v40);
    const __m256 v50 = _mm256_loadu_ps((const float *)(x + 248));
    const __m256 v51 = _mm256_loadu_ps((const float *)(x + 104));
    const __m256 v52 = _mm256_add_ps(v50, v51);
    const __m256 v53 = _mm256_sub_ps(v50, v51);
    const __m256 v54 = SWAP(v53);
    const __m256 v55 = _mm256_loadu_ps((const float *)(x + 392));
    const __m256 v56 = _mm256_loadu_ps((const float *)(x + 536));
    const __m256 v57 = _mm256_add_ps(v55, v56);
    const __m256 v58 = _mm256_sub_ps(v55, v56);
    const __m256 v59 = SWAP(v58);
    const __m256 v60 = _mm256_add_ps(v52, v57);
    const __m256 v61 = _mm256_sub_ps(v52, v57);
    const __m256 v62 = _mm256_sub_ps(v54, v59);
    const __m256 v63 = _mm256_add_ps(v54, v59);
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
    const __m256 v74 = _mm256_loadu_ps((const float *)(x + 368));
    const __m256 v75 = _mm256_loadu_ps((const float *)(x + 80));
    const __m256 v76 = _mm256_add_ps(v74, v75);
    const __m256 v77 = _mm256_sub_ps(v74, v75);
    const __m256 v78 = _mm256_loadu_ps((const float *)(x + 512));
    const __m256 v79 = _mm256_loadu_ps((const float *)(x + 224));
    const __m256 v80 = _mm256_add_ps(v78, v79);
    const __m256 v81 = _mm256_sub_ps(v78, v79);
    const __m256 v82 = SWAP(v81);
    const __m256 v83 = _mm256_add_ps(v76, v80);
    const __m256 v84 = _mm256_sub_ps(v76, v80);
    const __m256 v85 = _mm256_fmadd_ps(K_turn, v82, v77);
    const __m256 v86 = _mm256_fnmadd_ps(K_turn, v82, v77);
    const __m256 v87 = _mm256_loadu_ps((const float *)(x + 440));
    const __m256 v88 = _mm256_loadu_ps((const float *)(x + 296));
    const __m256 v89 = _mm256_add_ps(v87, v88);
    const __m256 v90 = _mm256_sub_ps(v87, v88);
    const __m256 v91 = SWAP(v90);
    const __m256 v92 = _mm256_loadu_ps((const float *)(x + 8));
    const __m256 v93 = _mm256_loadu_ps((const float *)(x + 152));
    const __m256 v94 = _mm256_add_ps(v92, v93);
    const __m256 v95 = _mm256_sub_ps(v92, v93);
    const __m256 v96 = SWAP(v95);
    const __m256 v97 = _mm256_add_ps(v89, v94);
    const __m256 v98 = _mm256_sub_ps(v89, v94);
    const __m256 v99 = _mm256_sub_ps(v91, v96);
    const __m256 v100 = _mm256_add_ps(v91, v96);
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
    const __m256 v111 = _mm256_add_ps(v64, v101);
    const __m256 v112 = _mm256_sub_ps(v64, v101);
    const __m256 v113 = SWAP(v112);
    const __m256 v114 = _mm256_add_ps(v27, v111);
    const __m256 v115 = _mm256_fnmadd_ps(K_half, v111, v27);
    const __m256 v116 = _mm256_fmadd_ps(K_sin_3, v113, v115);
    const __m256 v117 = _mm256_fnmadd_ps(K_sin_3, v113, v115);
    const __m256 v118 = _mm256_add_ps(v71, v108);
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
    const __m256 v133 = _mm256_sub_ps(v72, v109);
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
    const __m256 v149 = _mm256_add_ps(v33, v146);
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
    const __m256 v160 = _mm256_add_ps(v73, v110);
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
    const __m256 v172 = LANES_LOW(v168, v170);
    const __m256 v173 = LANES_HIGH(v167, v169);
    const __m256 v174 = LANES_HIGH(v168, v170);
    const __m256 v175 = PAIRLO(v144, v152);
    const __m256 v176 = PAIRHI(v144, v152);
    const __m256 v177 = PAIRLO(v156, v165);
    const __m256 v178 = PAIRHI(v156, v165);
    const __m256 v180 = LANES_LOW(v176, v178);
    const __m256 v181 = LANES_HIGH(v175, v177);
    const __m256 v182 = LANES_HIGH(v176, v178);
    const __m256 v183 = PAIRLO(v117, v121);
    const __m256 v184 = PAIRHI(v117, v121);
    const __m256 v185 = PAIRLO(v130, v138);
    const __m256 v186 = PAIRHI(v130, v138);
    const __m256 v188 = LANES_LOW(v184, v186);
    const __m256 v189 = LANES_HIGH(v183, v185);
    const __m256 v190 = LANES_HIGH(v184, v186);
    const __m256 v191 = PAIRLO(v142, v151);
    const __m256 v192 = PAIRHI(v142, v151);
    const __m256 v193 = PAIRLO(v159, v163);
    const __m256 v194 = PAIRHI(v159, v163);
    const __m256 v196 = LANES_LOW(v192, v194);
    const __m256 v197 = LANES_HIGH(v191, v193);
    const __m256 v198 = LANES_HIGH(v192, v194);
    const __m256 v199 = PAIRLO(v116, v124);
    const __m256 v200 = PAIRHI(v116, v124);
    const __m256 v201 = PAIRLO(v128, v137);
    const __m256 v202 = PAIRHI(v128, v137);
    const __m256 v204 = LANES_LOW(v200, v202);
    const __m256 v205 = LANES_HIGH(v199, v201);
    const __m256 v206 = LANES_HIGH(v200, v202);
    const __m256 v207 = PAIRLO(v145, v149);
    const __m256 v208 = PAIRHI(v145, v149);
    const __m256 v209 = PAIRLO(v158, v166);
    const __m256 v210 = PAIRHI(v158, v166);
    const __m256 v212 = LANES_LOW(v208, v210);
    const __m256 v213 = LANES_HIGH(v207, v209);
    const __m256 v214 = LANES_HIGH(v208, v210);
    const __m256 v215 = _mm256_add_ps(v174, v172);
    const __m256 v216 = _mm256_sub_ps(v174, v172);
    const __m256 v217 = SWAP(v216);
    const __m256 v218 = _mm256_fnmadd_ps(W0_0, v217, v215);
    const __m256 v219 = _mm256_fmadd_ps(W0_0, v215, v217);
    const __m256 v220 = _mm256_fmadd_ps(W0_1, v218, v173);
    const __m256 v221 = _mm256_fnmadd_ps(W0_2, v218, v173);
    const __m256 v222 = _mm256_fmadd_ps(W0_3, v219, v221);
    const __m256 v223 = _mm256_fnmadd_ps(W0_3, v219, v221);
    _mm256_storeu_ps((float *)y, v220);
    _mm256_storeu_ps((float *)(y + 192), v222);
    _mm256_storeu_ps((float *)(y + 384), v223);
    const __m256 v224 = _mm256_add_ps(v182, v180);
    const __m256 v225 = _mm256_sub_ps(v182, v180);
    const __m256 v226 = SWAP(v225);
    const __m256 v227 = _mm256_fnmadd_ps(W1_0, v226, v224);
    const __m256 v228 = _mm256_fmadd_ps(W1_0, v224, v226);
    const __m256 v229 = _mm256_fmadd_ps(W1_1, v227, v181);
    const __m256 v230 = _mm256_fnmadd_ps(W1_2, v227, v181);
    const __m256 v231 = _mm256_fmadd_ps(W1_3, v228, v230);
    const __m256 v232 = _mm256_fnmadd_ps(W1_3, v228, v230);
    _mm256_storeu_ps((float *)(y + 32), v229);
    _mm256_storeu_ps((float *)(y + 224), v231);
    _mm256_storeu_ps((float *)(y + 416), v232);
    const __m256 v233 = _mm256_add_ps(v190, v188);
    const __m256 v234 = _mm256_sub_ps(v190, v188);
    const __m256 v235 = SWAP(v234);
    const __m256 v236 = _mm256_fnmadd_ps(W2_0, v235, v233);
    const __m256 v237 = _mm256_fmadd_ps(W2_0, v233, v235);
    const __m256 v238 = _mm256_fmadd_ps(W2_1, v236, v189);
    const __m256 v239 = _mm256_fnmadd_ps(W2_2, v236, v189);
    const __m256 v240 = _mm256_fmadd_ps(W2_3, v237, v239);
    const __m256 v241 = _mm256_fnmadd_ps(W2_3, v237, v239);
    _mm256_storeu_ps((float *)(y + 64), v238);
    _mm256_storeu_ps((float *)(y + 256), v240);
    _mm256_storeu_ps((float *)(y + 448), v241);
    const __m256 v242 = _mm256_add_ps(v198, v196);
    const __m256 v243 = _mm256_sub_ps(v198, v196);
    const __m256 v244 = SWAP(v243);
    const __m256 v245 = _mm256_fnmadd_ps(W3_0, v244, v242);
    const __m256 v246 = _mm256_fmadd_ps(W3_0, v242, v244);
    const __m256 v247 = _mm256_fmadd_ps(W3_1, v245, v197);
    const __m256 v248 = _mm256_fnmadd_ps(W3_2, v245, v197);
    const __m256 v249 = _mm256_fmadd_ps(W3_3, v246, v248);
    const __m256 v250 = _mm256_fnmadd_ps(W3_3, v246, v248);
    _mm256_storeu_ps((float *)(y + 96), v247);
    _mm256_storeu_ps((float *)(y + 288), v249);
    _mm256_storeu_ps((float *)(y + 480), v250);
    const __m256 v251 = _mm256_add_ps(v206, v204);
    const __m256 v252 = _mm256_sub_ps(v206, v204);
    const __m256 v253 = SWAP(v252);
    const __m256 v254 = _mm256_fnmadd_ps(W4_0, v253, v251);
    const __m256 v255 = _mm256_fmadd_ps(W4_0, v251, v253);
    const __m256 v256 = _mm256_fmadd_ps(W4_1, v254, v205);
    const __m256 v257 = _mm256_fnmadd_ps(W4_2, v254, v205);
    const __m256 v258 = _mm256_fmadd_ps(W4_3, v255, v257);
    const __m256 v259 = _mm256_fnmadd_ps(W4_3, v255, v257);
    _mm256_storeu_ps((float *)(y + 128), v256);
    _mm256_storeu_ps((float *)(y + 320), v258);
    _mm256_storeu_ps((float *)(y + 512), v259);
    const __m256 v260 = _mm256_add_ps(v214, v212);
    const __m256 v261 = _mm256_sub_ps(v214, v212);
    const __m256 v262 = SWAP(v261);
    const __m256 v263 = _mm256_fnmadd_ps(W5_0, v262, v260);
    const __m256 v264 = _mm256_fmadd_ps(W5_0, v260, v262);
    const __m256 v265 = _mm256_fmadd_ps(W5_1, v263, v213);
    const __m256 v266 = _mm256_fnmadd_ps(W5_2, v263, v213);
    const __m256 v267 = _mm256_fmadd_ps(W5_3, v264, v266);
    const __m256 v268 = _mm256_fnmadd_ps(W5_3, v264, v266);
    _mm256_storeu_ps((float *)(y + 160), v265);
    _mm256_storeu_ps((float *)(y + 352), v267);
    _mm256_storeu_ps((float *)(y + 544), v268);
    return 0;
}
