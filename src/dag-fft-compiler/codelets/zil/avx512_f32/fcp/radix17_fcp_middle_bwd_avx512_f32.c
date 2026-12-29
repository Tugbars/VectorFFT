/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix17_fcp_middle_bwd_avx512_f32 - a middle stage of FCP, of radix 17, in place.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   z is a block of the plane: 17 runs of L bytes side by side become one run. G blocks follow
 *   one another, all under the same twiddles.
 *   The values are interleaved, 4 in a vector. All distances are in bytes.
 *   tw holds a record of 16 vectors for every 4 columns, the cosine and the sine of the twiddle
 *   of each pair of legs: _fcp_record in src/core/il/rank1/il_flatcp.h writes it.
 *   The digits are signed: leg 17 - k stands for the digit -k, and its twiddle is the conjugate
 *   of leg k's. The two are added and subtracted first, and then the sum and the difference are
 *   each multiplied by the cosine and by the sine of the twiddle. Every result is a sum over the
 *   pairs. The sums are split into smaller ones over sums and differences of the pairs, so that
 *   additions stand in the place of products.
 *   Where a run has at most 4 vectors, the blocks are the inner loop, and the constants stay the
 *   same from turn to turn.
 *   The backward transform reads the same table as the forward one: the signs of the imaginary
 *   parts are in the operations.
 *
 * Figures, one turn of the loop: 4 columns
 *   register width         256 bits (ymm): 8 floats in a register, 32 registers
 *   arithmetic             158: 43 add/sub, 18 mul, 97 fused multiply-add, 0 sign flips
 *   shuffles               8
 *   loads / stores         33 / 17
 *   values alive at once   26 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_fcp.exe --isa avx512_f32 --kernel radix17_fcp_middle_bwd_avx512_f32
 */
#include <immintrin.h>
#include <stddef.h>
/* The order of the statements decides which operations the core finds ready at one time. GCC's
 * scheduling after the register allocation would change it, and so would computing a value that is
 * used once at the place of that use. */
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize("no-schedule-insns2", "no-tree-ter")
#endif
/* shuffles, those within the 16-byte lanes in the forms that run on two ports */
#define SWAP(a) _mm256_castsi256_ps(_mm256_shuffle_epi32(_mm256_castps_si256(a), 0xB1))
/* one, by reference: a multiply-add by it stays one */
extern const float fcp_one_avx512_f32[8];
#define K_one (*(const __m256 *)fcp_one_avx512_f32)
static const __m256 J_22 = { -0.36124167f, 0.36124167f, -0.36124167f, 0.36124167f, -0.36124167f, 0.36124167f, -0.36124167f, 0.36124167f };
static const __m256 J_23 = { -0.8951633f, 0.8951633f, -0.8951633f, 0.8951633f, -0.8951633f, 0.8951633f, -0.8951633f, 0.8951633f };
static const __m256 J_24 = { -0.7980172f, 0.7980172f, -0.7980172f, 0.7980172f, -0.7980172f, 0.7980172f, -0.7980172f, 0.7980172f };
static const __m256 J_25 = { -0.5449912f, 0.5449912f, -0.5449912f, 0.5449912f, -0.5449912f, 0.5449912f, -0.5449912f, 0.5449912f };
static const __m256 J_26 = { -1.4215955f, 1.4215955f, -1.4215955f, 1.4215955f, -1.4215955f, 1.4215955f, -1.4215955f, 1.4215955f };
static const __m256 J_27 = { -0.312454f, 0.312454f, -0.312454f, 0.312454f, -0.312454f, 0.312454f, -0.312454f, 0.312454f };
static const __m256 J_28 = { -0.097146064f, 0.097146064f, -0.097146064f, 0.097146064f, -0.097146064f, 0.097146064f, -0.097146064f, 0.097146064f };
static const __m256 J_29 = { -1.7598429f, 1.7598429f, -1.7598429f, 1.7598429f, -1.7598429f, 1.7598429f, -1.7598429f, 1.7598429f };
static const __m256 J_30 = { -1.3569758f, 1.3569758f, -1.3569758f, 1.3569758f, -1.3569758f, 1.3569758f, -1.3569758f, 1.3569758f };
static const __m256 J_31 = { -0.06666235f, 0.06666235f, -0.06666235f, 0.06666235f, -0.06666235f, 0.06666235f, -0.06666235f, 0.06666235f };
static const __m256 J_32 = { -0.48994613f, 0.48994613f, -0.48994613f, 0.48994613f, -0.48994613f, 0.48994613f, -0.48994613f, 0.48994613f };
static const __m256 J_33 = { -0.271585064f, 0.271585064f, -0.271585064f, 0.271585064f, -0.271585064f, 0.271585064f, -0.271585064f, 0.271585064f };
static const __m256 J_34 = { -0.6344925f, 0.6344925f, -0.6344925f, 0.6344925f, -0.6344925f, 0.6344925f, -0.6344925f, 0.6344925f };
static const __m256 J_35 = { -1.8569889f, 1.8569889f, -1.8569889f, 1.8569889f, -1.8569889f, 1.8569889f, -1.8569889f, 1.8569889f };
static const __m256 J_36 = { -0.8574452f, 0.8574452f, -0.8574452f, 0.8574452f, -0.8574452f, 0.8574452f, -0.8574452f, 0.8574452f };
static const __m256 J_37 = { -1.3244494f, 1.3244494f, -1.3244494f, 1.3244494f, -1.3244494f, 1.3244494f, -1.3244494f, 1.3244494f };
static const __m256 K_0 = { 0.0625f, 0.0625f, 0.0625f, 0.0625f, 0.0625f, 0.0625f, 0.0625f, 0.0625f };
static const __m256 K_1 = { 0.2576941f, 0.2576941f, 0.2576941f, 0.2576941f, 0.2576941f, 0.2576941f, 0.2576941f, 0.2576941f };
static const __m256 K_10 = { 3.393632f, 3.393632f, 3.393632f, 3.393632f, 3.393632f, 3.393632f, 3.393632f, 3.393632f };
static const __m256 K_11 = { 2.9057035f, 2.9057035f, 2.9057035f, 2.9057035f, 2.9057035f, 2.9057035f, 2.9057035f, 2.9057035f };
static const __m256 K_12 = { 6.955185f, 6.955185f, 6.955185f, 6.955185f, 6.955185f, 6.955185f, 6.955185f, 6.955185f };
static const __m256 K_13 = { 0.12379125f, 0.12379125f, 0.12379125f, 0.12379125f, 0.12379125f, 0.12379125f, 0.12379125f, 0.12379125f };
static const __m256 K_14 = { 0.143777634f, 0.143777634f, 0.143777634f, 0.143777634f, 0.143777634f, 0.143777634f, 0.143777634f, 0.143777634f };
static const __m256 K_15 = { 0.48792836f, 0.48792836f, 0.48792836f, 0.48792836f, 0.48792836f, 0.48792836f, 0.48792836f, 0.48792836f };
static const __m256 K_16 = { 0.41777518f, 0.41777518f, 0.41777518f, 0.41777518f, 0.41777518f, 0.41777518f, 0.41777518f, 0.41777518f };
static const __m256 K_17 = { 0.860991f, 0.860991f, 0.860991f, 0.860991f, 0.860991f, 0.860991f, 0.860991f, 0.860991f };
static const __m256 K_18 = { 2.393632f, 2.393632f, 2.393632f, 2.393632f, 2.393632f, 2.393632f, 2.393632f, 2.393632f };
static const __m256 K_19 = { 0.34415073f, 0.34415073f, 0.34415073f, 0.34415073f, 0.34415073f, 0.34415073f, 0.34415073f, 0.34415073f };
static const __m256 K_2 = { 1.2807764f, 1.2807764f, 1.2807764f, 1.2807764f, 1.2807764f, 1.2807764f, 1.2807764f, 1.2807764f };
static const __m256 K_20 = { 1.167921f, 1.167921f, 1.167921f, 1.167921f, 1.167921f, 1.167921f, 1.167921f, 1.167921f };
static const __m256 K_21 = { -0.35970067f, -0.35970067f, -0.35970067f, -0.35970067f, -0.35970067f, -0.35970067f, -0.35970067f, -0.35970067f };
static const __m256 K_3 = { 0.3171762f, 0.3171762f, 0.3171762f, 0.3171762f, 0.3171762f, 0.3171762f, 0.3171762f, 0.3171762f };
static const __m256 K_4 = { 0.7807764f, 0.7807764f, 0.7807764f, 0.7807764f, 0.7807764f, 0.7807764f, 0.7807764f, 0.7807764f };
static const __m256 K_5 = { -0.4062318f, -0.4062318f, -0.4062318f, -0.4062318f, -0.4062318f, -0.4062318f, -0.4062318f, -0.4062318f };
static const __m256 K_6 = { 0.8562224f, 0.8562224f, 0.8562224f, 0.8562224f, 0.8562224f, 0.8562224f, 0.8562224f, 0.8562224f };
static const __m256 K_7 = { 2.0494812f, 2.0494812f, 2.0494812f, 2.0494812f, 2.0494812f, 2.0494812f, 2.0494812f, 2.0494812f };
static const __m256 K_8 = { 0.294669554f, 0.294669554f, 0.294669554f, 0.294669554f, 0.294669554f, 0.294669554f, 0.294669554f, 0.294669554f };
static const __m256 K_9 = { 0.42010193f, 0.42010193f, 0.42010193f, 0.42010193f, 0.42010193f, 0.42010193f, 0.42010193f, 0.42010193f };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix17_fcp_middle_bwd_avx512_f32(char *z, const char *tw, size_t L, size_t G)
{
    const size_t L3 = 3 * L;
    if (L <= 128) {
        const size_t block = 17 * L, back = G * block - 32;
#pragma GCC unroll 1
        for (size_t i = L / 32; i; i--) {
#pragma GCC unroll 1
            for (size_t g = G; g; g--) {
                char *z4 = z + 4 * L;
                char *z8 = z + 8 * L;
                char *z12 = z + 12 * L;
                char *z16 = z + 16 * L;
                const __m256 v56 = _mm256_loadu_ps((const float *)(z4 + L));
                const __m256 v57 = _mm256_loadu_ps((const float *)z12);
                const __m256 v61 = _mm256_sub_ps(v56, v57);
                const __m256 v23 = _mm256_loadu_ps((const float *)(z8 + L));
                const __m256 v24 = _mm256_loadu_ps((const float *)z8);
                const __m256 v27 = _mm256_add_ps(v23, v24);
                const __m256 v67 = _mm256_loadu_ps((const float *)(z12 + L3));
                const __m256 v68 = _mm256_loadu_ps((const float *)(z + 2 * L));
                const __m256 v72 = _mm256_sub_ps(v67, v68);
                const __m256 v1 = _mm256_loadu_ps((const float *)(z + L));
                const __m256 v2 = _mm256_loadu_ps((const float *)z16);
                const __m256 v6 = _mm256_sub_ps(v1, v2);
                const __m256 v12 = _mm256_loadu_ps((const float *)(z + L3));
                const __m256 v13 = _mm256_loadu_ps((const float *)(z12 + 2 * L));
                const __m256 v16 = _mm256_fmadd_ps(v12, K_one, v13);
                const __m256 v17 = _mm256_sub_ps(v12, v13);
                const __m256 v60 = _mm256_add_ps(v56, v57);
                const __m256 v25 = _mm256_loadu_ps((const float *)(tw + 128));
                const __m256 v30 = _mm256_mul_ps(v25, v27);
                const __m256 v18 = SWAP(v17);
                const __m256 v14 = _mm256_loadu_ps((const float *)(tw + 64));
                const __m256 v21 = _mm256_mul_ps(v14, v18);
                const __m256 v15 = _mm256_loadu_ps((const float *)(tw + 96));
                const __m256 v22 = _mm256_fmadd_ps(v15, v16, v21);
                const __m256 v7 = SWAP(v6);
                const __m256 v5 = _mm256_add_ps(v1, v2);
                const __m256 v45 = _mm256_loadu_ps((const float *)(z12 + L));
                const __m256 v46 = _mm256_loadu_ps((const float *)z4);
                const __m256 v50 = _mm256_sub_ps(v45, v46);
                const __m256 v49 = _mm256_add_ps(v45, v46);
                const __m256 v62 = SWAP(v61);
                const __m256 v71 = _mm256_add_ps(v67, v68);
                const __m256 v58 = _mm256_loadu_ps((const float *)(tw + 320));
                const __m256 v63 = _mm256_mul_ps(v58, v60);
                const __m256 v51 = SWAP(v50);
                const __m256 v19 = _mm256_mul_ps(v14, v16);
                const __m256 v28 = _mm256_sub_ps(v23, v24);
                const __m256 v3 = _mm256_loadu_ps((const float *)tw);
                const __m256 v8 = _mm256_mul_ps(v3, v5);
                const __m256 v20 = _mm256_fnmadd_ps(v15, v18, v19);
                const __m256 v65 = _mm256_mul_ps(v58, v62);
                const __m256 v29 = SWAP(v28);
                const __m256 v73 = SWAP(v72);
                const __m256 v59 = _mm256_loadu_ps((const float *)(tw + 352));
                const __m256 v66 = _mm256_fmadd_ps(v59, v60, v65);
                const __m256 v47 = _mm256_loadu_ps((const float *)(tw + 256));
                const __m256 v52 = _mm256_mul_ps(v47, v49);
                const __m256 v54 = _mm256_mul_ps(v47, v51);
                const __m256 v48 = _mm256_loadu_ps((const float *)(tw + 288));
                const __m256 v53 = _mm256_fnmadd_ps(v48, v51, v52);
                const __m256 v64 = _mm256_fnmadd_ps(v59, v62, v63);
                const __m256 v26 = _mm256_loadu_ps((const float *)(tw + 160));
                const __m256 v31 = _mm256_fnmadd_ps(v26, v29, v30);
                const __m256 v32 = _mm256_mul_ps(v25, v29);
                const __m256 v4 = _mm256_loadu_ps((const float *)(tw + 32));
                const __m256 v9 = _mm256_fnmadd_ps(v4, v7, v8);
                const __m256 v33 = _mm256_fmadd_ps(v26, v27, v32);
                const __m256 v69 = _mm256_loadu_ps((const float *)(tw + 384));
                const __m256 v76 = _mm256_mul_ps(v69, v73);
                const __m256 v10 = _mm256_mul_ps(v3, v7);
                const __m256 v74 = _mm256_mul_ps(v69, v71);
                const __m256 v70 = _mm256_loadu_ps((const float *)(tw + 416));
                const __m256 v75 = _mm256_fnmadd_ps(v70, v73, v74);
                const __m256 v55 = _mm256_fmadd_ps(v48, v49, v54);
                const __m256 v11 = _mm256_fmadd_ps(v4, v5, v10);
                const __m256 v133 = _mm256_add_ps(v11, v55);
                const __m256 v93 = _mm256_sub_ps(v9, v53);
                const __m256 v89 = _mm256_fmadd_ps(v9, K_one, v53);
                const __m256 v77 = _mm256_fmadd_ps(v70, v71, v76);
                const __m256 v78 = _mm256_loadu_ps((const float *)(z8 + L3));
                const __m256 v79 = _mm256_loadu_ps((const float *)(z4 + 2 * L));
                const __m256 v83 = _mm256_sub_ps(v78, v79);
                const __m256 v84 = SWAP(v83);
                const __m256 v34 = _mm256_loadu_ps((const float *)(z8 + 2 * L));
                const __m256 v35 = _mm256_loadu_ps((const float *)(z4 + L3));
                const __m256 v39 = _mm256_sub_ps(v34, v35);
                const __m256 v135 = _mm256_add_ps(v33, v77);
                const __m256 v82 = _mm256_add_ps(v78, v79);
                const __m256 v38 = _mm256_add_ps(v34, v35);
                const __m256 v36 = _mm256_loadu_ps((const float *)(tw + 192));
                const __m256 v41 = _mm256_mul_ps(v36, v38);
                const __m256 v40 = SWAP(v39);
                const __m256 v80 = _mm256_loadu_ps((const float *)(tw + 448));
                const __m256 v85 = _mm256_mul_ps(v80, v82);
                const __m256 v81 = _mm256_loadu_ps((const float *)(tw + 480));
                const __m256 v86 = _mm256_fnmadd_ps(v81, v84, v85);
                const __m256 v43 = _mm256_mul_ps(v36, v40);
                const __m256 v87 = _mm256_mul_ps(v80, v84);
                const __m256 v88 = _mm256_fmadd_ps(v81, v82, v87);
                const __m256 v37 = _mm256_loadu_ps((const float *)(tw + 224));
                const __m256 v42 = _mm256_fnmadd_ps(v37, v40, v41);
                const __m256 v90 = _mm256_fmadd_ps(v20, K_one, v64);
                const __m256 v91 = _mm256_add_ps(v31, v75);
                const __m256 v44 = _mm256_fmadd_ps(v37, v38, v43);
                const __m256 v96 = _mm256_sub_ps(v42, v86);
                const __m256 v94 = _mm256_sub_ps(v20, v64);
                const __m256 v92 = _mm256_add_ps(v42, v86);
                const __m256 v136 = _mm256_fmadd_ps(v44, K_one, v88);
                const __m256 v95 = _mm256_fmsub_ps(v31, K_one, v75);
                const __m256 v98 = _mm256_add_ps(v90, v92);
                const __m256 v97 = _mm256_fmadd_ps(v89, K_one, v91);
                const __m256 v137 = _mm256_fmadd_ps(v133, K_one, v135);
                const __m256 v102 = _mm256_fmsub_ps(v97, K_one, v98);
                const __m256 v113 = _mm256_fmadd_ps(K_6, v94, v93);
                const __m256 v101 = _mm256_add_ps(v97, v98);
                const __m256 v99 = _mm256_sub_ps(v89, v91);
                const __m256 v100 = _mm256_sub_ps(v90, v92);
                const __m256 v0 = _mm256_loadu_ps((const float *)z);
                const __m256 v104 = _mm256_fnmadd_ps(K_0, v101, v0);
                const __m256 v128 = _mm256_fnmadd_ps(K_18, v94, v93);
                const __m256 v103 = _mm256_add_ps(v0, v101);
                const __m256 v107 = _mm256_fmadd_ps(K_2, v100, v99);
                const __m256 v106 = _mm256_fmadd_ps(K_1, v102, v104);
                const __m256 v105 = _mm256_fnmadd_ps(K_1, v102, v104);
                const __m256 v109 = _mm256_fmadd_ps(K_3, v107, v106);
                const __m256 v123 = _mm256_fmadd_ps(K_14, v94, v93);
                const __m256 v124 = _mm256_fmadd_ps(K_15, v95, v123);
                const __m256 v118 = _mm256_fmadd_ps(K_10, v94, v93);
                const __m256 v119 = _mm256_fmadd_ps(K_11, v95, v118);
                const __m256 v114 = _mm256_fnmadd_ps(K_7, v95, v113);
                const __m256 v141 = _mm256_mul_ps(J_24, v137);
                const __m256 v110 = _mm256_fnmadd_ps(K_4, v100, v99);
                const __m256 v129 = _mm256_fnmadd_ps(K_19, v95, v128);
                const __m256 v134 = _mm256_add_ps(v22, v66);
                const __m256 v108 = _mm256_fnmadd_ps(K_3, v107, v106);
                const __m256 v139 = _mm256_mul_ps(J_22, v137);
                const __m256 v130 = _mm256_fnmadd_ps(K_20, v96, v129);
                const __m256 v138 = _mm256_add_ps(v134, v136);
                const __m256 v120 = _mm256_fnmadd_ps(K_12, v96, v119);
                const __m256 v112 = _mm256_fmadd_ps(K_5, v110, v105);
                const __m256 v142 = _mm256_fmadd_ps(J_22, v138, v141);
                const __m256 v140 = _mm256_fmadd_ps(J_23, v138, v139);
                const __m256 v115 = _mm256_fnmadd_ps(K_8, v96, v114);
                const __m256 v111 = _mm256_fnmadd_ps(K_5, v110, v105);
                const __m256 v147 = _mm256_fmadd_ps(J_28, v135, v142);
                const __m256 v148 = _mm256_fnmadd_ps(J_25, v136, v147);
                const __m256 v121 = _mm256_fnmadd_ps(K_13, v120, v112);
                const __m256 v143 = _mm256_fnmadd_ps(J_25, v135, v140);
                const __m256 v125 = _mm256_fmadd_ps(K_16, v96, v124);
                const __m256 v126 = _mm256_fnmadd_ps(K_17, v125, v108);
                const __m256 v145 = _mm256_fmadd_ps(J_27, v133, v140);
                const __m256 v144 = _mm256_fnmadd_ps(J_26, v136, v143);
                const __m256 v146 = _mm256_fnmadd_ps(J_28, v134, v145);
                const __m256 v151 = _mm256_fnmadd_ps(J_30, v55, v144);
                const __m256 v149 = _mm256_fnmadd_ps(J_29, v133, v142);
                const __m256 v150 = _mm256_fmadd_ps(J_27, v134, v149);
                const __m256 v175 = _mm256_fmadd_ps(J_35, v55, v150);
                _mm256_storeu_ps((float *)z, v103);
                const __m256 v167 = _mm256_fnmadd_ps(J_36, v55, v146);
                const __m256 v168 = _mm256_fnmadd_ps(J_37, v66, v167);
                const __m256 v159 = _mm256_fnmadd_ps(J_37, v55, v148);
                const __m256 v160 = _mm256_fnmadd_ps(J_30, v66, v159);
                const __m256 v176 = _mm256_fnmadd_ps(J_36, v66, v175);
                const __m256 v152 = _mm256_fmadd_ps(J_31, v66, v151);
                const __m256 v177 = _mm256_fnmadd_ps(J_37, v77, v176);
                const __m256 v161 = _mm256_fmadd_ps(J_31, v77, v160);
                const __m256 v153 = _mm256_fnmadd_ps(J_32, v77, v152);
                const __m256 v169 = _mm256_fnmadd_ps(J_30, v77, v168);
                const __m256 v122 = _mm256_fmadd_ps(K_13, v120, v112);
                const __m256 v117 = _mm256_fmadd_ps(K_9, v115, v109);
                const __m256 v162 = _mm256_fnmadd_ps(J_32, v88, v161);
                const __m256 v185 = _mm256_add_ps(v122, v162);
                const __m256 v163 = _mm256_fnmadd_ps(J_33, v11, v148);
                const __m256 v127 = _mm256_fmadd_ps(K_17, v125, v108);
                const __m256 v171 = _mm256_fnmadd_ps(J_32, v11, v146);
                _mm256_storeu_ps((float *)(z4 + 2 * L), v185);
                const __m256 v179 = _mm256_fmadd_ps(J_31, v11, v150);
                const __m256 v170 = _mm256_fmadd_ps(J_31, v88, v169);
                const __m256 v154 = _mm256_fnmadd_ps(J_33, v88, v153);
                const __m256 v180 = _mm256_fnmadd_ps(J_32, v22, v179);
                const __m256 v155 = _mm256_fmadd_ps(J_34, v11, v144);
                const __m256 v178 = _mm256_fnmadd_ps(J_30, v88, v177);
                const __m256 v172 = _mm256_fnmadd_ps(J_33, v22, v171);
                const __m256 v173 = _mm256_fmadd_ps(J_34, v33, v172);
                const __m256 v156 = _mm256_fnmadd_ps(J_35, v22, v155);
                const __m256 v184 = _mm256_sub_ps(v117, v154);
                const __m256 v186 = _mm256_sub_ps(v122, v162);
                const __m256 v181 = _mm256_fnmadd_ps(J_33, v33, v180);
                const __m256 v157 = _mm256_fmadd_ps(J_36, v33, v156);
                const __m256 v183 = _mm256_add_ps(v117, v154);
                const __m256 v116 = _mm256_fnmadd_ps(K_9, v115, v109);
                const __m256 v188 = _mm256_sub_ps(v127, v170);
                _mm256_storeu_ps((float *)(z + L), v183);
                const __m256 v164 = _mm256_fmadd_ps(J_34, v22, v163);
                _mm256_storeu_ps((float *)z16, v184);
                const __m256 v132 = _mm256_fmadd_ps(K_21, v130, v111);
                const __m256 v165 = _mm256_fnmadd_ps(J_35, v33, v164);
                const __m256 v187 = _mm256_add_ps(v127, v170);
                const __m256 v166 = _mm256_fmadd_ps(J_36, v44, v165);
                _mm256_storeu_ps((float *)(z12 + L3), v188);
                const __m256 v158 = _mm256_fmadd_ps(J_37, v44, v157);
                const __m256 v194 = _mm256_sub_ps(v121, v166);
                _mm256_storeu_ps((float *)(z8 + L3), v186);
                const __m256 v191 = _mm256_add_ps(v116, v158);
                const __m256 v174 = _mm256_fnmadd_ps(J_35, v44, v173);
                const __m256 v189 = _mm256_add_ps(v132, v178);
                _mm256_storeu_ps((float *)z4, v191);
                const __m256 v131 = _mm256_fnmadd_ps(K_21, v130, v111);
                const __m256 v182 = _mm256_fmadd_ps(J_34, v44, v181);
                const __m256 v196 = _mm256_sub_ps(v126, v174);
                _mm256_storeu_ps((float *)(z8 + L), v196);
                const __m256 v197 = _mm256_add_ps(v131, v182);
                const __m256 v190 = _mm256_sub_ps(v132, v178);
                const __m256 v198 = _mm256_fmsub_ps(v131, K_one, v182);
                const __m256 v192 = _mm256_sub_ps(v116, v158);
                const __m256 v195 = _mm256_fmadd_ps(v126, K_one, v174);
                _mm256_storeu_ps((float *)(z12 + L), v192);
                _mm256_storeu_ps((float *)(z + L3), v198);
                _mm256_storeu_ps((float *)z8, v195);
                _mm256_storeu_ps((float *)(z8 + 2 * L), v194);
                _mm256_storeu_ps((float *)z12, v189);
                _mm256_storeu_ps((float *)(z4 + L), v190);
                const __m256 v193 = _mm256_add_ps(v121, v166);
                _mm256_storeu_ps((float *)(z + 2 * L), v187);
                _mm256_storeu_ps((float *)(z4 + L3), v193);
                _mm256_storeu_ps((float *)(z12 + 2 * L), v197);
                z += block;
            }
            z -= back; tw += 512;
        }
        return;
    }
    char *z4 = z + 4 * L;
    char *z8 = z + 8 * L;
    char *z12 = z + 12 * L;
    char *z16 = z + 16 * L;
    for (;;) {
        const char *const table = tw;
#pragma GCC unroll 1
        for (size_t i = L / 32; i; i--) {
            const __m256 v56 = _mm256_loadu_ps((const float *)(z4 + L));
            const __m256 v57 = _mm256_loadu_ps((const float *)z12);
            const __m256 v61 = _mm256_sub_ps(v56, v57);
            const __m256 v23 = _mm256_loadu_ps((const float *)(z8 + L));
            const __m256 v24 = _mm256_loadu_ps((const float *)z8);
            const __m256 v27 = _mm256_add_ps(v23, v24);
            const __m256 v67 = _mm256_loadu_ps((const float *)(z12 + L3));
            const __m256 v68 = _mm256_loadu_ps((const float *)(z + 2 * L));
            const __m256 v72 = _mm256_sub_ps(v67, v68);
            const __m256 v1 = _mm256_loadu_ps((const float *)(z + L));
            const __m256 v2 = _mm256_loadu_ps((const float *)z16);
            const __m256 v6 = _mm256_sub_ps(v1, v2);
            const __m256 v12 = _mm256_loadu_ps((const float *)(z + L3));
            const __m256 v13 = _mm256_loadu_ps((const float *)(z12 + 2 * L));
            const __m256 v16 = _mm256_fmadd_ps(v12, K_one, v13);
            const __m256 v17 = _mm256_sub_ps(v12, v13);
            const __m256 v60 = _mm256_add_ps(v56, v57);
            const __m256 v25 = _mm256_loadu_ps((const float *)(tw + 128));
            const __m256 v30 = _mm256_mul_ps(v25, v27);
            const __m256 v18 = SWAP(v17);
            const __m256 v14 = _mm256_loadu_ps((const float *)(tw + 64));
            const __m256 v21 = _mm256_mul_ps(v14, v18);
            const __m256 v15 = _mm256_loadu_ps((const float *)(tw + 96));
            const __m256 v22 = _mm256_fmadd_ps(v15, v16, v21);
            const __m256 v7 = SWAP(v6);
            const __m256 v5 = _mm256_add_ps(v1, v2);
            const __m256 v45 = _mm256_loadu_ps((const float *)(z12 + L));
            const __m256 v46 = _mm256_loadu_ps((const float *)z4);
            const __m256 v50 = _mm256_sub_ps(v45, v46);
            const __m256 v49 = _mm256_add_ps(v45, v46);
            const __m256 v62 = SWAP(v61);
            const __m256 v71 = _mm256_add_ps(v67, v68);
            const __m256 v58 = _mm256_loadu_ps((const float *)(tw + 320));
            const __m256 v63 = _mm256_mul_ps(v58, v60);
            const __m256 v51 = SWAP(v50);
            const __m256 v19 = _mm256_mul_ps(v14, v16);
            const __m256 v28 = _mm256_sub_ps(v23, v24);
            const __m256 v3 = _mm256_loadu_ps((const float *)tw);
            const __m256 v8 = _mm256_mul_ps(v3, v5);
            const __m256 v20 = _mm256_fnmadd_ps(v15, v18, v19);
            const __m256 v65 = _mm256_mul_ps(v58, v62);
            const __m256 v29 = SWAP(v28);
            const __m256 v73 = SWAP(v72);
            const __m256 v59 = _mm256_loadu_ps((const float *)(tw + 352));
            const __m256 v66 = _mm256_fmadd_ps(v59, v60, v65);
            const __m256 v47 = _mm256_loadu_ps((const float *)(tw + 256));
            const __m256 v52 = _mm256_mul_ps(v47, v49);
            const __m256 v54 = _mm256_mul_ps(v47, v51);
            const __m256 v48 = _mm256_loadu_ps((const float *)(tw + 288));
            const __m256 v53 = _mm256_fnmadd_ps(v48, v51, v52);
            const __m256 v64 = _mm256_fnmadd_ps(v59, v62, v63);
            const __m256 v26 = _mm256_loadu_ps((const float *)(tw + 160));
            const __m256 v31 = _mm256_fnmadd_ps(v26, v29, v30);
            const __m256 v32 = _mm256_mul_ps(v25, v29);
            const __m256 v4 = _mm256_loadu_ps((const float *)(tw + 32));
            const __m256 v9 = _mm256_fnmadd_ps(v4, v7, v8);
            const __m256 v33 = _mm256_fmadd_ps(v26, v27, v32);
            const __m256 v69 = _mm256_loadu_ps((const float *)(tw + 384));
            const __m256 v76 = _mm256_mul_ps(v69, v73);
            const __m256 v10 = _mm256_mul_ps(v3, v7);
            const __m256 v74 = _mm256_mul_ps(v69, v71);
            const __m256 v70 = _mm256_loadu_ps((const float *)(tw + 416));
            const __m256 v75 = _mm256_fnmadd_ps(v70, v73, v74);
            const __m256 v55 = _mm256_fmadd_ps(v48, v49, v54);
            const __m256 v11 = _mm256_fmadd_ps(v4, v5, v10);
            const __m256 v133 = _mm256_add_ps(v11, v55);
            const __m256 v93 = _mm256_sub_ps(v9, v53);
            const __m256 v89 = _mm256_fmadd_ps(v9, K_one, v53);
            const __m256 v77 = _mm256_fmadd_ps(v70, v71, v76);
            const __m256 v78 = _mm256_loadu_ps((const float *)(z8 + L3));
            const __m256 v79 = _mm256_loadu_ps((const float *)(z4 + 2 * L));
            const __m256 v83 = _mm256_sub_ps(v78, v79);
            const __m256 v84 = SWAP(v83);
            const __m256 v34 = _mm256_loadu_ps((const float *)(z8 + 2 * L));
            const __m256 v35 = _mm256_loadu_ps((const float *)(z4 + L3));
            const __m256 v39 = _mm256_sub_ps(v34, v35);
            const __m256 v135 = _mm256_add_ps(v33, v77);
            const __m256 v82 = _mm256_add_ps(v78, v79);
            const __m256 v38 = _mm256_add_ps(v34, v35);
            const __m256 v36 = _mm256_loadu_ps((const float *)(tw + 192));
            const __m256 v41 = _mm256_mul_ps(v36, v38);
            const __m256 v40 = SWAP(v39);
            const __m256 v80 = _mm256_loadu_ps((const float *)(tw + 448));
            const __m256 v85 = _mm256_mul_ps(v80, v82);
            const __m256 v81 = _mm256_loadu_ps((const float *)(tw + 480));
            const __m256 v86 = _mm256_fnmadd_ps(v81, v84, v85);
            const __m256 v43 = _mm256_mul_ps(v36, v40);
            const __m256 v87 = _mm256_mul_ps(v80, v84);
            const __m256 v88 = _mm256_fmadd_ps(v81, v82, v87);
            const __m256 v37 = _mm256_loadu_ps((const float *)(tw + 224));
            const __m256 v42 = _mm256_fnmadd_ps(v37, v40, v41);
            const __m256 v90 = _mm256_fmadd_ps(v20, K_one, v64);
            const __m256 v91 = _mm256_add_ps(v31, v75);
            const __m256 v44 = _mm256_fmadd_ps(v37, v38, v43);
            const __m256 v96 = _mm256_sub_ps(v42, v86);
            const __m256 v94 = _mm256_sub_ps(v20, v64);
            const __m256 v92 = _mm256_add_ps(v42, v86);
            const __m256 v136 = _mm256_fmadd_ps(v44, K_one, v88);
            const __m256 v95 = _mm256_fmsub_ps(v31, K_one, v75);
            const __m256 v98 = _mm256_add_ps(v90, v92);
            const __m256 v97 = _mm256_fmadd_ps(v89, K_one, v91);
            const __m256 v137 = _mm256_fmadd_ps(v133, K_one, v135);
            const __m256 v102 = _mm256_fmsub_ps(v97, K_one, v98);
            const __m256 v113 = _mm256_fmadd_ps(K_6, v94, v93);
            const __m256 v101 = _mm256_add_ps(v97, v98);
            const __m256 v99 = _mm256_sub_ps(v89, v91);
            const __m256 v100 = _mm256_sub_ps(v90, v92);
            const __m256 v0 = _mm256_loadu_ps((const float *)z);
            const __m256 v104 = _mm256_fnmadd_ps(K_0, v101, v0);
            const __m256 v128 = _mm256_fnmadd_ps(K_18, v94, v93);
            const __m256 v103 = _mm256_add_ps(v0, v101);
            const __m256 v107 = _mm256_fmadd_ps(K_2, v100, v99);
            const __m256 v106 = _mm256_fmadd_ps(K_1, v102, v104);
            const __m256 v105 = _mm256_fnmadd_ps(K_1, v102, v104);
            const __m256 v109 = _mm256_fmadd_ps(K_3, v107, v106);
            const __m256 v123 = _mm256_fmadd_ps(K_14, v94, v93);
            const __m256 v124 = _mm256_fmadd_ps(K_15, v95, v123);
            const __m256 v118 = _mm256_fmadd_ps(K_10, v94, v93);
            const __m256 v119 = _mm256_fmadd_ps(K_11, v95, v118);
            const __m256 v114 = _mm256_fnmadd_ps(K_7, v95, v113);
            const __m256 v141 = _mm256_mul_ps(J_24, v137);
            const __m256 v110 = _mm256_fnmadd_ps(K_4, v100, v99);
            const __m256 v129 = _mm256_fnmadd_ps(K_19, v95, v128);
            const __m256 v134 = _mm256_add_ps(v22, v66);
            const __m256 v108 = _mm256_fnmadd_ps(K_3, v107, v106);
            const __m256 v139 = _mm256_mul_ps(J_22, v137);
            const __m256 v130 = _mm256_fnmadd_ps(K_20, v96, v129);
            const __m256 v138 = _mm256_add_ps(v134, v136);
            const __m256 v120 = _mm256_fnmadd_ps(K_12, v96, v119);
            const __m256 v112 = _mm256_fmadd_ps(K_5, v110, v105);
            const __m256 v142 = _mm256_fmadd_ps(J_22, v138, v141);
            const __m256 v140 = _mm256_fmadd_ps(J_23, v138, v139);
            const __m256 v115 = _mm256_fnmadd_ps(K_8, v96, v114);
            const __m256 v111 = _mm256_fnmadd_ps(K_5, v110, v105);
            const __m256 v147 = _mm256_fmadd_ps(J_28, v135, v142);
            const __m256 v148 = _mm256_fnmadd_ps(J_25, v136, v147);
            const __m256 v121 = _mm256_fnmadd_ps(K_13, v120, v112);
            const __m256 v143 = _mm256_fnmadd_ps(J_25, v135, v140);
            const __m256 v125 = _mm256_fmadd_ps(K_16, v96, v124);
            const __m256 v126 = _mm256_fnmadd_ps(K_17, v125, v108);
            const __m256 v145 = _mm256_fmadd_ps(J_27, v133, v140);
            const __m256 v144 = _mm256_fnmadd_ps(J_26, v136, v143);
            const __m256 v146 = _mm256_fnmadd_ps(J_28, v134, v145);
            const __m256 v151 = _mm256_fnmadd_ps(J_30, v55, v144);
            const __m256 v149 = _mm256_fnmadd_ps(J_29, v133, v142);
            const __m256 v150 = _mm256_fmadd_ps(J_27, v134, v149);
            const __m256 v175 = _mm256_fmadd_ps(J_35, v55, v150);
            _mm256_storeu_ps((float *)z, v103);
            const __m256 v167 = _mm256_fnmadd_ps(J_36, v55, v146);
            const __m256 v168 = _mm256_fnmadd_ps(J_37, v66, v167);
            const __m256 v159 = _mm256_fnmadd_ps(J_37, v55, v148);
            const __m256 v160 = _mm256_fnmadd_ps(J_30, v66, v159);
            const __m256 v176 = _mm256_fnmadd_ps(J_36, v66, v175);
            const __m256 v152 = _mm256_fmadd_ps(J_31, v66, v151);
            const __m256 v177 = _mm256_fnmadd_ps(J_37, v77, v176);
            const __m256 v161 = _mm256_fmadd_ps(J_31, v77, v160);
            const __m256 v153 = _mm256_fnmadd_ps(J_32, v77, v152);
            const __m256 v169 = _mm256_fnmadd_ps(J_30, v77, v168);
            const __m256 v122 = _mm256_fmadd_ps(K_13, v120, v112);
            const __m256 v117 = _mm256_fmadd_ps(K_9, v115, v109);
            const __m256 v162 = _mm256_fnmadd_ps(J_32, v88, v161);
            const __m256 v185 = _mm256_add_ps(v122, v162);
            const __m256 v163 = _mm256_fnmadd_ps(J_33, v11, v148);
            const __m256 v127 = _mm256_fmadd_ps(K_17, v125, v108);
            const __m256 v171 = _mm256_fnmadd_ps(J_32, v11, v146);
            _mm256_storeu_ps((float *)(z4 + 2 * L), v185);
            const __m256 v179 = _mm256_fmadd_ps(J_31, v11, v150);
            const __m256 v170 = _mm256_fmadd_ps(J_31, v88, v169);
            const __m256 v154 = _mm256_fnmadd_ps(J_33, v88, v153);
            const __m256 v180 = _mm256_fnmadd_ps(J_32, v22, v179);
            const __m256 v155 = _mm256_fmadd_ps(J_34, v11, v144);
            const __m256 v178 = _mm256_fnmadd_ps(J_30, v88, v177);
            const __m256 v172 = _mm256_fnmadd_ps(J_33, v22, v171);
            const __m256 v173 = _mm256_fmadd_ps(J_34, v33, v172);
            const __m256 v156 = _mm256_fnmadd_ps(J_35, v22, v155);
            const __m256 v184 = _mm256_sub_ps(v117, v154);
            const __m256 v186 = _mm256_sub_ps(v122, v162);
            const __m256 v181 = _mm256_fnmadd_ps(J_33, v33, v180);
            const __m256 v157 = _mm256_fmadd_ps(J_36, v33, v156);
            const __m256 v183 = _mm256_add_ps(v117, v154);
            const __m256 v116 = _mm256_fnmadd_ps(K_9, v115, v109);
            const __m256 v188 = _mm256_sub_ps(v127, v170);
            _mm256_storeu_ps((float *)(z + L), v183);
            const __m256 v164 = _mm256_fmadd_ps(J_34, v22, v163);
            _mm256_storeu_ps((float *)z16, v184);
            const __m256 v132 = _mm256_fmadd_ps(K_21, v130, v111);
            const __m256 v165 = _mm256_fnmadd_ps(J_35, v33, v164);
            const __m256 v187 = _mm256_add_ps(v127, v170);
            const __m256 v166 = _mm256_fmadd_ps(J_36, v44, v165);
            _mm256_storeu_ps((float *)(z12 + L3), v188);
            const __m256 v158 = _mm256_fmadd_ps(J_37, v44, v157);
            const __m256 v194 = _mm256_sub_ps(v121, v166);
            _mm256_storeu_ps((float *)(z8 + L3), v186);
            const __m256 v191 = _mm256_add_ps(v116, v158);
            const __m256 v174 = _mm256_fnmadd_ps(J_35, v44, v173);
            const __m256 v189 = _mm256_add_ps(v132, v178);
            _mm256_storeu_ps((float *)z4, v191);
            const __m256 v131 = _mm256_fnmadd_ps(K_21, v130, v111);
            const __m256 v182 = _mm256_fmadd_ps(J_34, v44, v181);
            const __m256 v196 = _mm256_sub_ps(v126, v174);
            _mm256_storeu_ps((float *)(z8 + L), v196);
            const __m256 v197 = _mm256_add_ps(v131, v182);
            const __m256 v190 = _mm256_sub_ps(v132, v178);
            const __m256 v198 = _mm256_fmsub_ps(v131, K_one, v182);
            const __m256 v192 = _mm256_sub_ps(v116, v158);
            const __m256 v195 = _mm256_fmadd_ps(v126, K_one, v174);
            _mm256_storeu_ps((float *)(z12 + L), v192);
            _mm256_storeu_ps((float *)(z + L3), v198);
            _mm256_storeu_ps((float *)z8, v195);
            _mm256_storeu_ps((float *)(z8 + 2 * L), v194);
            _mm256_storeu_ps((float *)z12, v189);
            _mm256_storeu_ps((float *)(z4 + L), v190);
            const __m256 v193 = _mm256_add_ps(v121, v166);
            _mm256_storeu_ps((float *)(z + 2 * L), v187);
            _mm256_storeu_ps((float *)(z4 + L3), v193);
            _mm256_storeu_ps((float *)(z12 + 2 * L), v197);
            z += 32; z4 += 32; z8 += 32; z12 += 32; z16 += 32; tw += 512;
        }
        if (!--G) return;
        z += 16 * L; z4 += 16 * L; z8 += 16 * L; z12 += 16 * L; z16 += 16 * L; tw = table;
    }
}
