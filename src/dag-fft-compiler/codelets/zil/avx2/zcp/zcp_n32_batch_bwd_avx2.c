/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* zcp_n32_batch_bwd_avx2 - transforms of 32 points, one after another in the memory.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   in holds K transforms of 32 values x[j], one transform after another, and out receives in the
 *   same places the sum over j of x[j] exp(+2*pi*i*j*k/32), k = 0 .. 31: the backward DFT in
 *   natural order, without a factor. K may be 0.
 *   All values are complex numbers, the real part first. out may be in, but must not overlap it
 *   in another way. No array has to be aligned.
 *   A vector holds two neighbouring outputs, k and k + 1. The first butterflies take the sum of
 *   two elements into the low lane and their difference into the high one, so no value has to
 *   cross from lane to lane.
 *   Two passes: transforms of 4 points in 8 columns, whose results stand in a work area of 512
 *   bytes on the stack, and then 2 rows of two butterflies of radix 8.
 *   The legs of the last butterflies are the columns 0, 4, 2, -2, 1, -1, 3 and -3. Column -c
 *   starts c elements before the end of the transform, and its twiddle is the conjugate of column
 *   c's: the two are added and subtracted first, and the cosine that this leaves goes into the
 *   fused operations of the next butterfly.
 *
 * Figures, one turn of the loop: 1 transform
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             98: 18 add/sub, 0 mul, 80 fused multiply-add, 0 sign flips
 *   shuffles               14
 *   loads / stores         16 / 32, and 32 broadcasts of 16 bytes
 *   values alive at once   9 at most, in the order written
 *   stack, GCC 16.2 -O3    3 stores, 3 reads (whole function, widest registers)
 *
 * Made by
 *   emit_zcp.exe --isa avx2 --kernel zcp_n32_batch_bwd_avx2
 */
#include <immintrin.h>
#include <stddef.h>
/* shuffles within the 16-byte lanes, in the forms that run on two ports */
#define SWAP(a)                                                                            \
    __extension__({                                                                        \
        __m256d r_;                                                                        \
        __asm__("vshufpd $5, %1, %1, %0" : "=x"(r_) : "x"(a));                             \
        r_;                                                                                \
    })
#define SHUF(a, b, imm)                                                                    \
    __extension__({                                                                        \
        __m256d r_;                                                                        \
        __asm__("vshufpd %3, %2, %1, %0" : "=x"(r_) : "x"(a), "x"(b), "i"(imm));         \
        r_;                                                                                \
    })
static const __m256d K0 = { 1.0, 1.0, -1.0, -1.0 };
static const __m256d K1 = { 1.0, 1.0, -1.0, 1.0 };
static const __m256d K2 = { 0.0, 0.0, -1.0, 1.0 };
static const __m256d K3 = { 0.0, 0.0, -1.0, -1.0 };
static const __m256d K4 = { 1.0, 1.0, 0.7071067811865476, 0.7071067811865476 };
static const __m256d K5 = { 0.0, 0.0, -0.41421356237309503, 0.41421356237309503 };
static const __m256d K6 = { 0.0, 0.0, -0.41421356237309503, -0.41421356237309503 };
static const __m256d K7 = { 1.0, 1.0, 0.9238795325112867, 0.9238795325112867 };
static const __m256d K8 = { 0.0, 0.0, -0.198912367379658, 0.198912367379658 };
static const __m256d K9 = { 0.0, 0.0, -0.198912367379658, -0.198912367379658 };
static const __m256d K10 = { 0.0, 0.0, -0.668178637919299, 0.668178637919299 };
static const __m256d K11 = { 0.0, 0.0, -0.668178637919299, -0.668178637919299 };
static const __m256d K12 = { 1.0, 1.0, 0.8477590650225735, 0.8477590650225735 };
static const __m256d K13 = { 1.0, 1.0, 0.9807852804032304, 0.9807852804032304 };
static const __m256d K14 = { 0.7071067811865476, 0.7071067811865476, 0.6935199226610738, 0.6935199226610738 };
static const __m256d K15 = { -1.0, 1.0, -2.414213562373095, 2.414213562373095 };
static const __m256d K16 = { -1.0, -1.0, -2.414213562373095, -2.414213562373095 };
static const __m256d K17 = { 0.7071067811865476, 0.7071067811865476, 0.3826834323650898, 0.3826834323650898 };
static const __m256d K18 = { -0.41421356237309503, 0.41421356237309503, -0.6681786379192989, 0.6681786379192989 };
static const __m256d K19 = { -0.41421356237309503, -0.41421356237309503, -0.6681786379192989, -0.6681786379192989 };
static const __m256d K20 = { -2.4142135623730954, 2.4142135623730954, 5.027339492125848, -5.027339492125848 };
static const __m256d K21 = { -2.4142135623730954, -2.4142135623730954, 5.027339492125848, 5.027339492125848 };
static const __m256d K22 = { 0.41421356237309503, 0.41421356237309503, -0.23463313526982046, -0.23463313526982046 };
static const __m256d K23 = { 0.9238795325112867, 0.9238795325112867, 0.8314696123025452, 0.8314696123025452 };
static const __m256d K24 = { 0.6532814824381883, 0.6532814824381883, 0.5879378012096793, 0.5879378012096793 };

void zcp_n32_batch_bwd_avx2(const double *in, double *out, size_t K)
{
    double w[64] __attribute__((aligned(64)));
    for (; K; K--, in += 64, out += 64) {
        const __m256d v0 = _mm256_broadcast_pd((const __m128d *)(in + 32));
        const __m256d v1 = _mm256_broadcast_pd((const __m128d *)in);
        const __m256d v2 = _mm256_fmadd_pd(v0, K0, v1);
        const __m256d v3 = _mm256_broadcast_pd((const __m128d *)(in + 48));
        const __m256d v4 = _mm256_broadcast_pd((const __m128d *)(in + 16));
        const __m256d v5 = _mm256_fmadd_pd(v3, K0, v4);
        const __m256d v6 = SHUF(v5, v5, 6);
        const __m256d v7 = _mm256_fmadd_pd(v6, K1, v2);
        const __m256d v8 = _mm256_fnmadd_pd(v6, K1, v2);
        _mm256_store_pd(w, v7);
        _mm256_store_pd(w + 32, v8);
        const __m256d v9 = _mm256_broadcast_pd((const __m128d *)(in + 40));
        const __m256d v10 = _mm256_broadcast_pd((const __m128d *)(in + 8));
        const __m256d v11 = _mm256_fmadd_pd(v9, K0, v10);
        const __m256d v12 = _mm256_broadcast_pd((const __m128d *)(in + 24));
        const __m256d v13 = _mm256_broadcast_pd((const __m128d *)(in + 56));
        const __m256d v14 = _mm256_fmadd_pd(v12, K0, v13);
        const __m256d v15 = _mm256_add_pd(v11, v14);
        const __m256d v16 = _mm256_sub_pd(v11, v14);
        const __m256d v17 = SWAP(v16);
        const __m256d v18 = _mm256_fmadd_pd(v17, K2, v15);
        const __m256d v19 = _mm256_fmaddsub_pd(v15, K3, v17);
        _mm256_store_pd(w + 16, v18);
        _mm256_store_pd(w + 48, v19);
        const __m256d v20 = _mm256_broadcast_pd((const __m128d *)(in + 36));
        const __m256d v21 = _mm256_broadcast_pd((const __m128d *)(in + 4));
        const __m256d v22 = _mm256_fmadd_pd(v20, K0, v21);
        const __m256d v23 = _mm256_broadcast_pd((const __m128d *)(in + 52));
        const __m256d v24 = _mm256_broadcast_pd((const __m128d *)(in + 20));
        const __m256d v25 = _mm256_fmadd_pd(v23, K0, v24);
        const __m256d v26 = SHUF(v25, v25, 6);
        const __m256d v27 = _mm256_fmadd_pd(v26, K1, v22);
        const __m256d v28 = _mm256_fnmadd_pd(v26, K1, v22);
        _mm256_store_pd(w + 8, v27);
        _mm256_store_pd(w + 40, v28);
        const __m256d v29 = _mm256_broadcast_pd((const __m128d *)(in + 28));
        const __m256d v30 = _mm256_broadcast_pd((const __m128d *)(in + 60));
        const __m256d v31 = _mm256_fmadd_pd(v29, K0, v30);
        const __m256d v32 = _mm256_broadcast_pd((const __m128d *)(in + 44));
        const __m256d v33 = _mm256_broadcast_pd((const __m128d *)(in + 12));
        const __m256d v34 = _mm256_fmadd_pd(v32, K0, v33);
        const __m256d v35 = SHUF(v34, v34, 6);
        const __m256d v36 = _mm256_fmadd_pd(v35, K1, v31);
        const __m256d v37 = _mm256_fnmadd_pd(v35, K1, v31);
        _mm256_store_pd(w + 24, v36);
        _mm256_store_pd(w + 56, v37);
        const __m256d v38 = _mm256_broadcast_pd((const __m128d *)(in + 34));
        const __m256d v39 = _mm256_broadcast_pd((const __m128d *)(in + 2));
        const __m256d v40 = _mm256_fmadd_pd(v38, K0, v39);
        const __m256d v41 = _mm256_broadcast_pd((const __m128d *)(in + 50));
        const __m256d v42 = _mm256_broadcast_pd((const __m128d *)(in + 18));
        const __m256d v43 = _mm256_fmadd_pd(v41, K0, v42);
        const __m256d v44 = SHUF(v43, v43, 6);
        const __m256d v45 = _mm256_fmadd_pd(v44, K1, v40);
        const __m256d v46 = _mm256_fnmadd_pd(v44, K1, v40);
        _mm256_store_pd(w + 4, v45);
        _mm256_store_pd(w + 36, v46);
        const __m256d v47 = _mm256_broadcast_pd((const __m128d *)(in + 30));
        const __m256d v48 = _mm256_broadcast_pd((const __m128d *)(in + 62));
        const __m256d v49 = _mm256_fmadd_pd(v47, K0, v48);
        const __m256d v50 = _mm256_broadcast_pd((const __m128d *)(in + 46));
        const __m256d v51 = _mm256_broadcast_pd((const __m128d *)(in + 14));
        const __m256d v52 = _mm256_fmadd_pd(v50, K0, v51);
        const __m256d v53 = SHUF(v52, v52, 6);
        const __m256d v54 = _mm256_fmadd_pd(v53, K1, v49);
        const __m256d v55 = _mm256_fnmadd_pd(v53, K1, v49);
        _mm256_store_pd(w + 28, v54);
        _mm256_store_pd(w + 60, v55);
        const __m256d v56 = _mm256_broadcast_pd((const __m128d *)(in + 38));
        const __m256d v57 = _mm256_broadcast_pd((const __m128d *)(in + 6));
        const __m256d v58 = _mm256_fmadd_pd(v56, K0, v57);
        const __m256d v59 = _mm256_broadcast_pd((const __m128d *)(in + 54));
        const __m256d v60 = _mm256_broadcast_pd((const __m128d *)(in + 22));
        const __m256d v61 = _mm256_fmadd_pd(v59, K0, v60);
        const __m256d v62 = SHUF(v61, v61, 6);
        const __m256d v63 = _mm256_fmadd_pd(v62, K1, v58);
        const __m256d v64 = _mm256_fnmadd_pd(v62, K1, v58);
        _mm256_store_pd(w + 12, v63);
        _mm256_store_pd(w + 44, v64);
        const __m256d v65 = _mm256_broadcast_pd((const __m128d *)(in + 26));
        const __m256d v66 = _mm256_broadcast_pd((const __m128d *)(in + 58));
        const __m256d v67 = _mm256_fmadd_pd(v65, K0, v66);
        const __m256d v68 = _mm256_broadcast_pd((const __m128d *)(in + 42));
        const __m256d v69 = _mm256_broadcast_pd((const __m128d *)(in + 10));
        const __m256d v70 = _mm256_fmadd_pd(v68, K0, v69);
        const __m256d v71 = SHUF(v70, v70, 6);
        const __m256d v72 = _mm256_fmadd_pd(v71, K1, v67);
        const __m256d v73 = _mm256_fnmadd_pd(v71, K1, v67);
        _mm256_store_pd(w + 20, v72);
        _mm256_store_pd(w + 52, v73);
        const __m256d v74 = _mm256_load_pd(w + 16);
        const __m256d v75 = _mm256_load_pd(w);
        const __m256d v76 = _mm256_fmadd_pd(v74, K4, v75);
        const __m256d v77 = _mm256_fnmadd_pd(v74, K4, v75);
        const __m256d v78 = _mm256_load_pd(w + 8);
        const __m256d v79 = _mm256_load_pd(w + 24);
        const __m256d v80 = _mm256_add_pd(v78, v79);
        const __m256d v81 = _mm256_sub_pd(v78, v79);
        const __m256d v82 = SWAP(v81);
        const __m256d v83 = _mm256_fmadd_pd(v82, K5, v80);
        const __m256d v84 = _mm256_fmaddsub_pd(v80, K6, v82);
        const __m256d v85 = _mm256_fmadd_pd(v83, K7, v76);
        const __m256d v86 = _mm256_fnmadd_pd(v83, K7, v76);
        const __m256d v87 = _mm256_fmadd_pd(v84, K7, v77);
        const __m256d v88 = _mm256_fnmadd_pd(v84, K7, v77);
        const __m256d v89 = _mm256_load_pd(w + 4);
        const __m256d v90 = _mm256_load_pd(w + 28);
        const __m256d v91 = _mm256_add_pd(v89, v90);
        const __m256d v92 = _mm256_sub_pd(v89, v90);
        const __m256d v93 = SWAP(v92);
        const __m256d v94 = _mm256_load_pd(w + 12);
        const __m256d v95 = _mm256_load_pd(w + 20);
        const __m256d v96 = _mm256_add_pd(v94, v95);
        const __m256d v97 = _mm256_sub_pd(v94, v95);
        const __m256d v98 = SWAP(v97);
        const __m256d v99 = _mm256_fmadd_pd(v93, K8, v91);
        const __m256d v100 = _mm256_fmaddsub_pd(v91, K9, v93);
        const __m256d v101 = _mm256_fmadd_pd(v98, K10, v96);
        const __m256d v102 = _mm256_fmaddsub_pd(v96, K11, v98);
        const __m256d v103 = _mm256_fmadd_pd(v101, K12, v99);
        const __m256d v104 = _mm256_fnmadd_pd(v101, K12, v99);
        const __m256d v105 = _mm256_fmadd_pd(v102, K12, v100);
        const __m256d v106 = _mm256_fnmadd_pd(v102, K12, v100);
        const __m256d v107 = _mm256_add_pd(v104, v105);
        const __m256d v108 = _mm256_sub_pd(v105, v104);
        const __m256d v109 = _mm256_fmadd_pd(v103, K13, v85);
        const __m256d v110 = _mm256_fnmadd_pd(v103, K13, v85);
        _mm256_storeu_pd(out, v109);
        _mm256_storeu_pd(out + 32, v110);
        const __m256d v111 = _mm256_fmadd_pd(v106, K13, v86);
        const __m256d v112 = _mm256_fnmadd_pd(v106, K13, v86);
        _mm256_storeu_pd(out + 16, v111);
        _mm256_storeu_pd(out + 48, v112);
        const __m256d v113 = _mm256_fmadd_pd(v107, K14, v87);
        const __m256d v114 = _mm256_fnmadd_pd(v107, K14, v87);
        _mm256_storeu_pd(out + 8, v113);
        _mm256_storeu_pd(out + 40, v114);
        const __m256d v115 = _mm256_fmadd_pd(v108, K14, v88);
        const __m256d v116 = _mm256_fnmadd_pd(v108, K14, v88);
        _mm256_storeu_pd(out + 24, v115);
        _mm256_storeu_pd(out + 56, v116);
        const __m256d v117 = _mm256_load_pd(w + 48);
        const __m256d v118 = _mm256_load_pd(w + 32);
        const __m256d v119 = _mm256_fmadd_pd(v117, K4, v118);
        const __m256d v120 = _mm256_fnmadd_pd(v117, K4, v118);
        const __m256d v121 = _mm256_load_pd(w + 40);
        const __m256d v122 = _mm256_load_pd(w + 56);
        const __m256d v123 = _mm256_add_pd(v121, v122);
        const __m256d v124 = _mm256_sub_pd(v121, v122);
        const __m256d v125 = SWAP(v124);
        const __m256d v126 = _mm256_fmadd_pd(v125, K15, v123);
        const __m256d v127 = _mm256_fmaddsub_pd(v123, K16, v125);
        const __m256d v128 = _mm256_fmadd_pd(v126, K17, v119);
        const __m256d v129 = _mm256_fnmadd_pd(v126, K17, v119);
        const __m256d v130 = _mm256_fmadd_pd(v127, K17, v120);
        const __m256d v131 = _mm256_fnmadd_pd(v127, K17, v120);
        const __m256d v132 = _mm256_load_pd(w + 36);
        const __m256d v133 = _mm256_load_pd(w + 60);
        const __m256d v134 = _mm256_add_pd(v132, v133);
        const __m256d v135 = _mm256_sub_pd(v132, v133);
        const __m256d v136 = SWAP(v135);
        const __m256d v137 = _mm256_load_pd(w + 44);
        const __m256d v138 = _mm256_load_pd(w + 52);
        const __m256d v139 = _mm256_add_pd(v137, v138);
        const __m256d v140 = _mm256_sub_pd(v137, v138);
        const __m256d v141 = SWAP(v140);
        const __m256d v142 = _mm256_fmadd_pd(v136, K18, v134);
        const __m256d v143 = _mm256_fmaddsub_pd(v134, K19, v136);
        const __m256d v144 = _mm256_fmadd_pd(v141, K20, v139);
        const __m256d v145 = _mm256_fmaddsub_pd(v139, K21, v141);
        const __m256d v146 = _mm256_fmadd_pd(v144, K22, v142);
        const __m256d v147 = _mm256_fnmadd_pd(v144, K22, v142);
        const __m256d v148 = _mm256_fmadd_pd(v145, K22, v143);
        const __m256d v149 = _mm256_fnmadd_pd(v145, K22, v143);
        const __m256d v150 = _mm256_add_pd(v147, v148);
        const __m256d v151 = _mm256_sub_pd(v148, v147);
        const __m256d v152 = _mm256_fmadd_pd(v146, K23, v128);
        const __m256d v153 = _mm256_fnmadd_pd(v146, K23, v128);
        _mm256_storeu_pd(out + 4, v152);
        _mm256_storeu_pd(out + 36, v153);
        const __m256d v154 = _mm256_fmadd_pd(v149, K23, v129);
        const __m256d v155 = _mm256_fnmadd_pd(v149, K23, v129);
        _mm256_storeu_pd(out + 20, v154);
        _mm256_storeu_pd(out + 52, v155);
        const __m256d v156 = _mm256_fmadd_pd(v150, K24, v130);
        const __m256d v157 = _mm256_fnmadd_pd(v150, K24, v130);
        _mm256_storeu_pd(out + 12, v156);
        _mm256_storeu_pd(out + 44, v157);
        const __m256d v158 = _mm256_fmadd_pd(v151, K24, v131);
        const __m256d v159 = _mm256_fnmadd_pd(v151, K24, v131);
        _mm256_storeu_pd(out + 28, v158);
        _mm256_storeu_pd(out + 60, v159);
    }
}
