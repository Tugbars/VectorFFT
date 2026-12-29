/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* fcp_whole_80_bwd_avx512_f32 - the transform of 80 points, whole.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   One backward complex DFT of 80 points, not normalized, from in to out, which may be one
 *   array. The values are interleaved, and the buffers need no alignment beyond that of a number.
 *   The transform is one of 20 x 4 points: transforms of 20 points over the 4 columns, then
 *   butterflies of radix 4 under the twiddles of 4 rows, or of the rows that are left. The
 *   columns are taken in signed digits, so the legs j and -j of these butterflies have conjugate
 *   twiddles, and the constants hold the products of the twiddles and the butterfly.
 *   The kernel has the parameters of a plan's executor, so that a plan calls it without anything
 *   in between. It does not read the first two.
 *
 * Figures, the whole transform
 *   register width         256 bits (ymm): 8 floats in a register, 32 registers
 *   arithmetic             159: 68 add/sub, 0 mul, 91 fused multiply-add, 0 sign flips
 *   shuffles               63
 *   loads / stores         20 / 20
 *   values alive at once   22 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_fcp.exe --isa avx512_f32 --kernel fcp_whole_80_bwd_avx512_f32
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
static const __m256 W0_0 = { 0.0f, 0.0f, -0.15838444f, 0.15838444f, -0.3249197f, 0.3249197f, -0.50952545f, 0.50952545f };
static const __m256 W0_1 = { 1.0f, 1.0f, 0.98768834f, 0.98768834f, 0.95105652f, 0.95105652f, 0.8910065f, 0.8910065f };
static const __m256 W0_2 = { 0.0f, 0.0f, 0.078701707f, -0.078701707f, 0.15838444f, -0.15838444f, 0.24007876f, -0.24007876f };
static const __m256 W0_3 = { 1.0f, 1.0f, 0.9969173f, 0.9969173f, 0.98768834f, 0.98768834f, 0.9723699f, 0.9723699f };
static const __m256 W0_4 = { -1.0f, 1.0f, -0.9969173f, 0.9969173f, -0.98768834f, 0.98768834f, -0.9723699f, 0.9723699f };
static const __m256 W1_0 = { -0.72654253f, 0.72654253f, -1.0f, 1.0f, -1.3763819f, 1.3763819f, -1.9626105f, 1.9626105f };
static const __m256 W1_1 = { 0.809017f, 0.809017f, 0.70710678f, 0.70710678f, 0.58778525f, 0.58778525f, 0.4539905f, 0.4539905f };
static const __m256 W1_2 = { 0.3249197f, -0.3249197f, 0.41421356f, -0.41421356f, 0.50952545f, -0.50952545f, 0.6128008f, -0.6128008f };
static const __m256 W1_3 = { 0.95105652f, 0.95105652f, 0.9238795f, 0.9238795f, 0.8910065f, 0.8910065f, 0.85264016f, 0.85264016f };
static const __m256 W1_4 = { -0.95105652f, 0.95105652f, -0.9238795f, 0.9238795f, -0.8910065f, 0.8910065f, -0.85264016f, 0.85264016f };
static const __m256 W2_0 = { -3.0776835f, 3.0776835f, -6.3137515f, 6.3137515f, -1.0737418e+09f, 1.0737418e+09f, 6.3137515f, -6.3137515f };
static const __m256 W2_1 = { 0.309017f, 0.309017f, 0.156434465f, 0.156434465f, 9.313226e-10f, 9.313226e-10f, -0.156434465f, -0.156434465f };
static const __m256 W2_2 = { 0.72654253f, -0.72654253f, 0.8540807f, -0.8540807f, 1.0f, -1.0f, 1.1708496f, -1.1708496f };
static const __m256 W2_3 = { 0.809017f, 0.809017f, 0.76040597f, 0.76040597f, 0.70710678f, 0.70710678f, 0.64944805f, 0.64944805f };
static const __m256 W2_4 = { -0.809017f, 0.809017f, -0.76040597f, 0.76040597f, -0.70710678f, 0.70710678f, -0.64944805f, 0.64944805f };
static const __m256 W3_0 = { 3.0776835f, -3.0776835f, 1.9626105f, -1.9626105f, 1.3763819f, -1.3763819f, 1.0f, -1.0f };
static const __m256 W3_1 = { -0.309017f, -0.309017f, -0.4539905f, -0.4539905f, -0.58778525f, -0.58778525f, -0.70710678f, -0.70710678f };
static const __m256 W3_2 = { 1.3763819f, -1.3763819f, 1.6318517f, -1.6318517f, 1.9626105f, -1.9626105f, 2.4142136f, -2.4142136f };
static const __m256 W3_3 = { 0.58778525f, 0.58778525f, 0.52249856f, 0.52249856f, 0.4539905f, 0.4539905f, 0.38268343f, 0.38268343f };
static const __m256 W3_4 = { -0.58778525f, 0.58778525f, -0.52249856f, 0.52249856f, -0.4539905f, 0.4539905f, -0.38268343f, 0.38268343f };
static const __m256 W4_0 = { 0.72654253f, -0.72654253f, 0.50952545f, -0.50952545f, 0.3249197f, -0.3249197f, 0.15838444f, -0.15838444f };
static const __m256 W4_1 = { -0.809017f, -0.809017f, -0.8910065f, -0.8910065f, -0.95105652f, -0.95105652f, -0.98768834f, -0.98768834f };
static const __m256 W4_2 = { 3.0776835f, -3.0776835f, 4.1653f, -4.1653f, 6.3137515f, -6.3137515f, 12.7062047f, -12.7062047f };
static const __m256 W4_3 = { 0.309017f, 0.309017f, 0.23344536f, 0.23344536f, 0.156434465f, 0.156434465f, 0.0784591f, 0.0784591f };
static const __m256 W4_4 = { -0.309017f, 0.309017f, -0.23344536f, 0.23344536f, -0.156434465f, 0.156434465f, -0.0784591f, 0.0784591f };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
int fcp_whole_80_bwd_avx512_f32(const void *plan, int dir, const float *in, float *out)
{
    const char *const x = (const char *)in;
    char *const y = (char *)out;
    (void)plan;
    (void)dir;
    const __m256 v0 = wrapped_2(x + 624, x);
    const __m256 v1 = _mm256_loadu_ps((const float *)(x + 304));
    const __m256 v2 = _mm256_add_ps(v0, v1);
    const __m256 v3 = _mm256_sub_ps(v0, v1);
    const __m256 v4 = _mm256_loadu_ps((const float *)(x + 144));
    const __m256 v5 = _mm256_loadu_ps((const float *)(x + 464));
    const __m256 v6 = _mm256_add_ps(v4, v5);
    const __m256 v7 = _mm256_sub_ps(v4, v5);
    const __m256 v8 = SWAP(v7);
    const __m256 v9 = _mm256_add_ps(v2, v6);
    const __m256 v10 = _mm256_sub_ps(v2, v6);
    const __m256 v11 = _mm256_fmadd_ps(K_turn, v8, v3);
    const __m256 v12 = _mm256_fnmadd_ps(K_turn, v8, v3);
    const __m256 v13 = _mm256_loadu_ps((const float *)(x + 112));
    const __m256 v14 = _mm256_loadu_ps((const float *)(x + 432));
    const __m256 v15 = _mm256_add_ps(v13, v14);
    const __m256 v16 = _mm256_sub_ps(v13, v14);
    const __m256 v17 = _mm256_loadu_ps((const float *)(x + 272));
    const __m256 v18 = _mm256_loadu_ps((const float *)(x + 592));
    const __m256 v19 = _mm256_add_ps(v17, v18);
    const __m256 v20 = _mm256_sub_ps(v17, v18);
    const __m256 v21 = SWAP(v20);
    const __m256 v22 = _mm256_add_ps(v15, v19);
    const __m256 v23 = _mm256_sub_ps(v15, v19);
    const __m256 v24 = _mm256_fmadd_ps(K_turn, v21, v16);
    const __m256 v25 = _mm256_fnmadd_ps(K_turn, v21, v16);
    const __m256 v26 = _mm256_loadu_ps((const float *)(x + 240));
    const __m256 v27 = _mm256_loadu_ps((const float *)(x + 560));
    const __m256 v28 = _mm256_add_ps(v26, v27);
    const __m256 v29 = _mm256_sub_ps(v26, v27);
    const __m256 v30 = _mm256_loadu_ps((const float *)(x + 400));
    const __m256 v31 = _mm256_loadu_ps((const float *)(x + 80));
    const __m256 v32 = _mm256_add_ps(v30, v31);
    const __m256 v33 = _mm256_sub_ps(v30, v31);
    const __m256 v34 = SWAP(v33);
    const __m256 v35 = _mm256_add_ps(v28, v32);
    const __m256 v36 = _mm256_sub_ps(v28, v32);
    const __m256 v37 = _mm256_fmadd_ps(K_turn, v34, v29);
    const __m256 v38 = _mm256_fnmadd_ps(K_turn, v34, v29);
    const __m256 v39 = _mm256_loadu_ps((const float *)(x + 368));
    const __m256 v40 = _mm256_loadu_ps((const float *)(x + 48));
    const __m256 v41 = _mm256_add_ps(v39, v40);
    const __m256 v42 = _mm256_sub_ps(v39, v40);
    const __m256 v43 = _mm256_loadu_ps((const float *)(x + 528));
    const __m256 v44 = _mm256_loadu_ps((const float *)(x + 208));
    const __m256 v45 = _mm256_add_ps(v43, v44);
    const __m256 v46 = _mm256_sub_ps(v43, v44);
    const __m256 v47 = SWAP(v46);
    const __m256 v48 = _mm256_add_ps(v41, v45);
    const __m256 v49 = _mm256_sub_ps(v41, v45);
    const __m256 v50 = _mm256_fmadd_ps(K_turn, v47, v42);
    const __m256 v51 = _mm256_fnmadd_ps(K_turn, v47, v42);
    const __m256 v52 = _mm256_loadu_ps((const float *)(x + 496));
    const __m256 v53 = _mm256_loadu_ps((const float *)(x + 176));
    const __m256 v54 = _mm256_add_ps(v52, v53);
    const __m256 v55 = _mm256_sub_ps(v52, v53);
    const __m256 v56 = _mm256_loadu_ps((const float *)(x + 16));
    const __m256 v57 = _mm256_loadu_ps((const float *)(x + 336));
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
    const __m256 v141 = LANES_LOW(v137, v139);
    const __m256 v142 = LANES_LOW(v138, v140);
    const __m256 v143 = LANES_HIGH(v137, v139);
    const __m256 v144 = LANES_HIGH(v138, v140);
    const __m256 v145 = PAIRLO(v80, v91);
    const __m256 v146 = PAIRHI(v80, v91);
    const __m256 v147 = PAIRLO(v115, v135);
    const __m256 v148 = PAIRHI(v115, v135);
    const __m256 v149 = LANES_LOW(v145, v147);
    const __m256 v150 = LANES_LOW(v146, v148);
    const __m256 v151 = LANES_HIGH(v145, v147);
    const __m256 v152 = LANES_HIGH(v146, v148);
    const __m256 v153 = PAIRLO(v82, v98);
    const __m256 v154 = PAIRHI(v82, v98);
    const __m256 v155 = PAIRLO(v109, v133);
    const __m256 v156 = PAIRHI(v109, v133);
    const __m256 v157 = LANES_LOW(v153, v155);
    const __m256 v158 = LANES_LOW(v154, v156);
    const __m256 v159 = LANES_HIGH(v153, v155);
    const __m256 v160 = LANES_HIGH(v154, v156);
    const __m256 v161 = PAIRLO(v81, v100);
    const __m256 v162 = PAIRHI(v81, v100);
    const __m256 v163 = PAIRLO(v116, v127);
    const __m256 v164 = PAIRHI(v116, v127);
    const __m256 v165 = LANES_LOW(v161, v163);
    const __m256 v166 = LANES_LOW(v162, v164);
    const __m256 v167 = LANES_HIGH(v161, v163);
    const __m256 v168 = LANES_HIGH(v162, v164);
    const __m256 v169 = PAIRLO(v79, v99);
    const __m256 v170 = PAIRHI(v79, v99);
    const __m256 v171 = PAIRLO(v118, v134);
    const __m256 v172 = PAIRHI(v118, v134);
    const __m256 v173 = LANES_LOW(v169, v171);
    const __m256 v174 = LANES_LOW(v170, v172);
    const __m256 v175 = LANES_HIGH(v169, v171);
    const __m256 v176 = LANES_HIGH(v170, v172);
    const __m256 v177 = SWAP(v141);
    const __m256 v178 = _mm256_fnmadd_ps(W0_0, v177, v141);
    const __m256 v179 = _mm256_fnmadd_ps(W0_1, v178, v143);
    const __m256 v180 = _mm256_fmadd_ps(W0_1, v178, v143);
    const __m256 v181 = _mm256_add_ps(v144, v142);
    const __m256 v182 = _mm256_sub_ps(v144, v142);
    const __m256 v183 = SWAP(v182);
    const __m256 v184 = _mm256_fnmadd_ps(W0_2, v183, v181);
    const __m256 v185 = _mm256_fmadd_ps(W0_2, v181, v183);
    const __m256 v186 = _mm256_fnmadd_ps(W0_3, v184, v180);
    const __m256 v187 = _mm256_fmadd_ps(W0_3, v184, v180);
    const __m256 v188 = _mm256_fmadd_ps(W0_4, v185, v179);
    const __m256 v189 = _mm256_fnmadd_ps(W0_4, v185, v179);
    _mm256_storeu_ps((float *)y, v187);
    _mm256_storeu_ps((float *)(y + 160), v188);
    _mm256_storeu_ps((float *)(y + 320), v186);
    _mm256_storeu_ps((float *)(y + 480), v189);
    const __m256 v190 = SWAP(v149);
    const __m256 v191 = _mm256_fnmadd_ps(W1_0, v190, v149);
    const __m256 v192 = _mm256_fnmadd_ps(W1_1, v191, v151);
    const __m256 v193 = _mm256_fmadd_ps(W1_1, v191, v151);
    const __m256 v194 = _mm256_add_ps(v152, v150);
    const __m256 v195 = _mm256_sub_ps(v152, v150);
    const __m256 v196 = SWAP(v195);
    const __m256 v197 = _mm256_fnmadd_ps(W1_2, v196, v194);
    const __m256 v198 = _mm256_fmadd_ps(W1_2, v194, v196);
    const __m256 v199 = _mm256_fnmadd_ps(W1_3, v197, v193);
    const __m256 v200 = _mm256_fmadd_ps(W1_3, v197, v193);
    const __m256 v201 = _mm256_fmadd_ps(W1_4, v198, v192);
    const __m256 v202 = _mm256_fnmadd_ps(W1_4, v198, v192);
    _mm256_storeu_ps((float *)(y + 32), v200);
    _mm256_storeu_ps((float *)(y + 192), v201);
    _mm256_storeu_ps((float *)(y + 352), v199);
    _mm256_storeu_ps((float *)(y + 512), v202);
    const __m256 v203 = SWAP(v157);
    const __m256 v204 = _mm256_fnmadd_ps(W2_0, v203, v157);
    const __m256 v205 = _mm256_fnmadd_ps(W2_1, v204, v159);
    const __m256 v206 = _mm256_fmadd_ps(W2_1, v204, v159);
    const __m256 v207 = _mm256_add_ps(v160, v158);
    const __m256 v208 = _mm256_sub_ps(v160, v158);
    const __m256 v209 = SWAP(v208);
    const __m256 v210 = _mm256_fnmadd_ps(W2_2, v209, v207);
    const __m256 v211 = _mm256_fmadd_ps(W2_2, v207, v209);
    const __m256 v212 = _mm256_fnmadd_ps(W2_3, v210, v206);
    const __m256 v213 = _mm256_fmadd_ps(W2_3, v210, v206);
    const __m256 v214 = _mm256_fmadd_ps(W2_4, v211, v205);
    const __m256 v215 = _mm256_fnmadd_ps(W2_4, v211, v205);
    _mm256_storeu_ps((float *)(y + 64), v213);
    _mm256_storeu_ps((float *)(y + 224), v214);
    _mm256_storeu_ps((float *)(y + 384), v212);
    _mm256_storeu_ps((float *)(y + 544), v215);
    const __m256 v216 = SWAP(v165);
    const __m256 v217 = _mm256_fnmadd_ps(W3_0, v216, v165);
    const __m256 v218 = _mm256_fnmadd_ps(W3_1, v217, v167);
    const __m256 v219 = _mm256_fmadd_ps(W3_1, v217, v167);
    const __m256 v220 = _mm256_add_ps(v168, v166);
    const __m256 v221 = _mm256_sub_ps(v168, v166);
    const __m256 v222 = SWAP(v221);
    const __m256 v223 = _mm256_fnmadd_ps(W3_2, v222, v220);
    const __m256 v224 = _mm256_fmadd_ps(W3_2, v220, v222);
    const __m256 v225 = _mm256_fnmadd_ps(W3_3, v223, v219);
    const __m256 v226 = _mm256_fmadd_ps(W3_3, v223, v219);
    const __m256 v227 = _mm256_fmadd_ps(W3_4, v224, v218);
    const __m256 v228 = _mm256_fnmadd_ps(W3_4, v224, v218);
    _mm256_storeu_ps((float *)(y + 96), v226);
    _mm256_storeu_ps((float *)(y + 256), v227);
    _mm256_storeu_ps((float *)(y + 416), v225);
    _mm256_storeu_ps((float *)(y + 576), v228);
    const __m256 v229 = SWAP(v173);
    const __m256 v230 = _mm256_fnmadd_ps(W4_0, v229, v173);
    const __m256 v231 = _mm256_fnmadd_ps(W4_1, v230, v175);
    const __m256 v232 = _mm256_fmadd_ps(W4_1, v230, v175);
    const __m256 v233 = _mm256_add_ps(v176, v174);
    const __m256 v234 = _mm256_sub_ps(v176, v174);
    const __m256 v235 = SWAP(v234);
    const __m256 v236 = _mm256_fnmadd_ps(W4_2, v235, v233);
    const __m256 v237 = _mm256_fmadd_ps(W4_2, v233, v235);
    const __m256 v238 = _mm256_fnmadd_ps(W4_3, v236, v232);
    const __m256 v239 = _mm256_fmadd_ps(W4_3, v236, v232);
    const __m256 v240 = _mm256_fmadd_ps(W4_4, v237, v231);
    const __m256 v241 = _mm256_fnmadd_ps(W4_4, v237, v231);
    _mm256_storeu_ps((float *)(y + 128), v239);
    _mm256_storeu_ps((float *)(y + 288), v240);
    _mm256_storeu_ps((float *)(y + 448), v238);
    _mm256_storeu_ps((float *)(y + 608), v241);
    return 0;
}
