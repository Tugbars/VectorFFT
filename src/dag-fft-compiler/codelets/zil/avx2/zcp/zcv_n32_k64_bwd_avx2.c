/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* zcv_n32_k64_bwd_avx2 - transforms of 32 points, 64 of them side by side.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   64 transforms stand side by side: x[j] of transform v is the value 64 j + v of in. out
 *   receives in the same arrangement the sum over j of x[j] exp(+2*pi*i*j*k/32), k = 0 .. 31: the
 *   backward DFT in natural order, without a factor.
 *   The call does the transforms 0 .. 2 pairs - 1 from the pointers on: pairs is 32 for all of
 *   them, and a part of the batch is done with in and out moved to its first transform. pairs has
 *   to be a multiple of 2: so many pairs go through a column of the first pass, and through a row
 *   of the last one, together. A cache line holds two pairs: where in and out begin on a line of
 *   64 bytes, no line is read or written in more than one turn of the outer loop.
 *   All values are complex numbers, the real part first. out may be in, but must not overlap it
 *   in another way. No array has to be aligned.
 *   A vector holds one element of two neighbouring transforms, so its two lanes have the same
 *   twiddle.
 *   Two passes: transforms of 4 points in 8 columns, whose results stand in a work area of 2048
 *   bytes on the stack, and then 4 rows of one butterfly of radix 8.
 *   The legs of the last butterflies are the columns 0, 4, 2, -2, 1, -1, 3 and -3. Column -c
 *   starts c elements before the end of the transform, and its twiddle is the conjugate of column
 *   c's: the two are added and subtracted first, and the cosine that this leaves goes into the
 *   fused operations of the next butterfly.
 *
 * Figures, 2 transforms, one turn of every inner loop
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             188: 100 add/sub, 0 mul, 88 fused multiply-add, 0 sign flips
 *   shuffles               23
 *   loads / stores         64 / 64
 *   values alive at once   9 at most, in the order written
 *   stack, GCC 16.2 -O3    68 stores, 63 reads (whole function, widest registers)
 *
 * Made by
 *   emit_zcp.exe --isa avx2 --kernel zcv_n32_k64_bwd_avx2
 */
#include <immintrin.h>
#include <stddef.h>
/* The statements stand in an order that keeps few values alive, every load just before its
 * first use: GCC's scheduling after the register allocation would change it. */
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize("no-schedule-insns2")
#endif
/* shuffles within the 16-byte lanes, in the forms that run on two ports */
#define SWAP(a)                                                                            \
    __extension__({                                                                        \
        __m256d r_;                                                                        \
        __asm__("vshufpd $5, %1, %1, %0" : "=x"(r_) : "x"(a));                             \
        r_;                                                                                \
    })
static const __m256d K0 = { 1.0, -1.0, 1.0, -1.0 };
static const __m256d K1 = { -1.0, 1.0, -1.0, 1.0 };
static const __m256d K2 = { 0.7071067811865476, 0.7071067811865476, 0.7071067811865476, 0.7071067811865476 };
static const __m256d K3 = { -0.41421356237309503, 0.41421356237309503, -0.41421356237309503, 0.41421356237309503 };
static const __m256d K4 = { -0.41421356237309503, -0.41421356237309503, -0.41421356237309503, -0.41421356237309503 };
static const __m256d K5 = { 0.9238795325112867, 0.9238795325112867, 0.9238795325112867, 0.9238795325112867 };
static const __m256d K6 = { -0.198912367379658, 0.198912367379658, -0.198912367379658, 0.198912367379658 };
static const __m256d K7 = { -0.198912367379658, -0.198912367379658, -0.198912367379658, -0.198912367379658 };
static const __m256d K8 = { -0.668178637919299, 0.668178637919299, -0.668178637919299, 0.668178637919299 };
static const __m256d K9 = { -0.668178637919299, -0.668178637919299, -0.668178637919299, -0.668178637919299 };
static const __m256d K10 = { 0.8477590650225735, 0.8477590650225735, 0.8477590650225735, 0.8477590650225735 };
static const __m256d K11 = { 0.9807852804032304, 0.9807852804032304, 0.9807852804032304, 0.9807852804032304 };
static const __m256d K12 = { 0.6935199226610738, 0.6935199226610738, 0.6935199226610738, 0.6935199226610738 };
static const __m256d K13 = { -1.0, -1.0, -1.0, -1.0 };
static const __m256d K14 = { -2.4142135623730954, 2.4142135623730954, -2.4142135623730954, 2.4142135623730954 };
static const __m256d K15 = { -2.4142135623730954, -2.4142135623730954, -2.4142135623730954, -2.4142135623730954 };
static const __m256d K16 = { 0.41421356237309503, 0.41421356237309503, 0.41421356237309503, 0.41421356237309503 };
static const __m256d K17 = { 0.6532814824381883, 0.6532814824381883, 0.6532814824381883, 0.6532814824381883 };
static const __m256d K18 = { -0.7071067811865476, -0.7071067811865476, -0.7071067811865476, -0.7071067811865476 };
static const __m256d K19 = { -2.414213562373095, 2.414213562373095, -2.414213562373095, 2.414213562373095 };
static const __m256d K20 = { -2.414213562373095, -2.414213562373095, -2.414213562373095, -2.414213562373095 };
static const __m256d K21 = { 0.3826834323650898, 0.3826834323650898, 0.3826834323650898, 0.3826834323650898 };
static const __m256d K22 = { -0.6681786379192989, 0.6681786379192989, -0.6681786379192989, 0.6681786379192989 };
static const __m256d K23 = { -0.6681786379192989, -0.6681786379192989, -0.6681786379192989, -0.6681786379192989 };
static const __m256d K24 = { 5.027339492125848, -5.027339492125848, 5.027339492125848, -5.027339492125848 };
static const __m256d K25 = { 5.027339492125848, 5.027339492125848, 5.027339492125848, 5.027339492125848 };
static const __m256d K26 = { -0.23463313526982046, -0.23463313526982046, -0.23463313526982046, -0.23463313526982046 };
static const __m256d K27 = { 0.8314696123025452, 0.8314696123025452, 0.8314696123025452, 0.8314696123025452 };
static const __m256d K28 = { 0.5879378012096793, 0.5879378012096793, 0.5879378012096793, 0.5879378012096793 };

void zcv_n32_k64_bwd_avx2(const double *in, double *out, int pairs)
{
    double w[256] __attribute__((aligned(64)));
#pragma GCC unroll 1
    for (; pairs > 0; pairs -= 2, in += 8, out += 8) {
#pragma GCC unroll 1
        for (int pair = 0; pair < 2; pair++) {
            const double *from = in + 4 * pair;
            double *work = w + 128 * pair;
            const __m256d v0 = _mm256_loadu_pd(from);
            const __m256d v1 = _mm256_loadu_pd(from + 2048);
            const __m256d v2 = _mm256_add_pd(v0, v1);
            const __m256d v3 = _mm256_sub_pd(v0, v1);
            const __m256d v4 = _mm256_loadu_pd(from + 1024);
            const __m256d v5 = _mm256_loadu_pd(from + 3072);
            const __m256d v6 = _mm256_add_pd(v4, v5);
            const __m256d v7 = _mm256_sub_pd(v4, v5);
            const __m256d v8 = _mm256_add_pd(v2, v6);
            _mm256_store_pd(work, v8);
            const __m256d v9 = _mm256_sub_pd(v2, v6);
            _mm256_store_pd(work + 64, v9);
            const __m256d v10 = SWAP(v7);
            const __m256d v11 = _mm256_addsub_pd(v3, v10);
            const __m256d v12 = _mm256_fmadd_pd(v10, K0, v3);
            _mm256_store_pd(work + 32, v11);
            _mm256_store_pd(work + 96, v12);
        }
#pragma GCC unroll 1
        for (int pair = 0; pair < 2; pair++) {
            const double *from = in + 4 * pair;
            double *work = w + 128 * pair;
            const __m256d v13 = _mm256_loadu_pd(from + 512);
            const __m256d v14 = _mm256_loadu_pd(from + 2560);
            const __m256d v15 = _mm256_add_pd(v13, v14);
            const __m256d v16 = _mm256_sub_pd(v13, v14);
            const __m256d v17 = _mm256_loadu_pd(from + 1536);
            const __m256d v18 = _mm256_loadu_pd(from + 3584);
            const __m256d v19 = _mm256_add_pd(v17, v18);
            const __m256d v20 = _mm256_sub_pd(v17, v18);
            const __m256d v21 = _mm256_add_pd(v15, v19);
            _mm256_store_pd(work + 16, v21);
            const __m256d v22 = _mm256_sub_pd(v15, v19);
            _mm256_store_pd(work + 80, v22);
            const __m256d v23 = SWAP(v20);
            const __m256d v24 = _mm256_addsub_pd(v16, v23);
            const __m256d v25 = _mm256_fmadd_pd(v23, K0, v16);
            _mm256_store_pd(work + 48, v24);
            _mm256_store_pd(work + 112, v25);
        }
#pragma GCC unroll 1
        for (int pair = 0; pair < 2; pair++) {
            const double *from = in + 4 * pair;
            double *work = w + 128 * pair;
            const __m256d v26 = _mm256_loadu_pd(from + 256);
            const __m256d v27 = _mm256_loadu_pd(from + 2304);
            const __m256d v28 = _mm256_add_pd(v26, v27);
            const __m256d v29 = _mm256_sub_pd(v26, v27);
            const __m256d v30 = _mm256_loadu_pd(from + 1280);
            const __m256d v31 = _mm256_loadu_pd(from + 3328);
            const __m256d v32 = _mm256_add_pd(v30, v31);
            const __m256d v33 = _mm256_sub_pd(v30, v31);
            const __m256d v34 = _mm256_add_pd(v28, v32);
            _mm256_store_pd(work + 8, v34);
            const __m256d v35 = _mm256_sub_pd(v28, v32);
            _mm256_store_pd(work + 72, v35);
            const __m256d v36 = SWAP(v33);
            const __m256d v37 = _mm256_addsub_pd(v29, v36);
            const __m256d v38 = _mm256_fmadd_pd(v36, K0, v29);
            _mm256_store_pd(work + 40, v37);
            _mm256_store_pd(work + 104, v38);
        }
#pragma GCC unroll 1
        for (int pair = 0; pair < 2; pair++) {
            const double *from = in + 4 * pair;
            double *work = w + 128 * pair;
            const __m256d v39 = _mm256_loadu_pd(from + 3840);
            const __m256d v40 = _mm256_loadu_pd(from + 1792);
            const __m256d v41 = _mm256_add_pd(v39, v40);
            const __m256d v42 = _mm256_sub_pd(v39, v40);
            const __m256d v43 = _mm256_loadu_pd(from + 768);
            const __m256d v44 = _mm256_loadu_pd(from + 2816);
            const __m256d v45 = _mm256_add_pd(v43, v44);
            const __m256d v46 = _mm256_sub_pd(v43, v44);
            const __m256d v47 = _mm256_add_pd(v41, v45);
            _mm256_store_pd(work + 24, v47);
            const __m256d v48 = _mm256_sub_pd(v41, v45);
            _mm256_store_pd(work + 88, v48);
            const __m256d v49 = SWAP(v46);
            const __m256d v50 = _mm256_addsub_pd(v42, v49);
            const __m256d v51 = _mm256_fmadd_pd(v49, K0, v42);
            _mm256_store_pd(work + 56, v50);
            _mm256_store_pd(work + 120, v51);
        }
#pragma GCC unroll 1
        for (int pair = 0; pair < 2; pair++) {
            const double *from = in + 4 * pair;
            double *work = w + 128 * pair;
            const __m256d v52 = _mm256_loadu_pd(from + 128);
            const __m256d v53 = _mm256_loadu_pd(from + 2176);
            const __m256d v54 = _mm256_add_pd(v52, v53);
            const __m256d v55 = _mm256_sub_pd(v52, v53);
            const __m256d v56 = _mm256_loadu_pd(from + 1152);
            const __m256d v57 = _mm256_loadu_pd(from + 3200);
            const __m256d v58 = _mm256_add_pd(v56, v57);
            const __m256d v59 = _mm256_sub_pd(v56, v57);
            const __m256d v60 = _mm256_add_pd(v54, v58);
            _mm256_store_pd(work + 4, v60);
            const __m256d v61 = _mm256_sub_pd(v54, v58);
            _mm256_store_pd(work + 68, v61);
            const __m256d v62 = SWAP(v59);
            const __m256d v63 = _mm256_addsub_pd(v55, v62);
            const __m256d v64 = _mm256_fmadd_pd(v62, K0, v55);
            _mm256_store_pd(work + 36, v63);
            _mm256_store_pd(work + 100, v64);
        }
#pragma GCC unroll 1
        for (int pair = 0; pair < 2; pair++) {
            const double *from = in + 4 * pair;
            double *work = w + 128 * pair;
            const __m256d v65 = _mm256_loadu_pd(from + 3968);
            const __m256d v66 = _mm256_loadu_pd(from + 1920);
            const __m256d v67 = _mm256_add_pd(v65, v66);
            const __m256d v68 = _mm256_sub_pd(v65, v66);
            const __m256d v69 = _mm256_loadu_pd(from + 896);
            const __m256d v70 = _mm256_loadu_pd(from + 2944);
            const __m256d v71 = _mm256_add_pd(v69, v70);
            const __m256d v72 = _mm256_sub_pd(v69, v70);
            const __m256d v73 = _mm256_add_pd(v67, v71);
            _mm256_store_pd(work + 28, v73);
            const __m256d v74 = _mm256_sub_pd(v67, v71);
            _mm256_store_pd(work + 92, v74);
            const __m256d v75 = SWAP(v72);
            const __m256d v76 = _mm256_addsub_pd(v68, v75);
            const __m256d v77 = _mm256_fmadd_pd(v75, K0, v68);
            _mm256_store_pd(work + 60, v76);
            _mm256_store_pd(work + 124, v77);
        }
#pragma GCC unroll 1
        for (int pair = 0; pair < 2; pair++) {
            const double *from = in + 4 * pair;
            double *work = w + 128 * pair;
            const __m256d v78 = _mm256_loadu_pd(from + 384);
            const __m256d v79 = _mm256_loadu_pd(from + 2432);
            const __m256d v80 = _mm256_add_pd(v78, v79);
            const __m256d v81 = _mm256_sub_pd(v78, v79);
            const __m256d v82 = _mm256_loadu_pd(from + 1408);
            const __m256d v83 = _mm256_loadu_pd(from + 3456);
            const __m256d v84 = _mm256_add_pd(v82, v83);
            const __m256d v85 = _mm256_sub_pd(v82, v83);
            const __m256d v86 = _mm256_add_pd(v80, v84);
            _mm256_store_pd(work + 12, v86);
            const __m256d v87 = _mm256_sub_pd(v80, v84);
            _mm256_store_pd(work + 76, v87);
            const __m256d v88 = SWAP(v85);
            const __m256d v89 = _mm256_addsub_pd(v81, v88);
            const __m256d v90 = _mm256_fmadd_pd(v88, K0, v81);
            _mm256_store_pd(work + 44, v89);
            _mm256_store_pd(work + 108, v90);
        }
#pragma GCC unroll 1
        for (int pair = 0; pair < 2; pair++) {
            const double *from = in + 4 * pair;
            double *work = w + 128 * pair;
            const __m256d v91 = _mm256_loadu_pd(from + 3712);
            const __m256d v92 = _mm256_loadu_pd(from + 1664);
            const __m256d v93 = _mm256_add_pd(v91, v92);
            const __m256d v94 = _mm256_sub_pd(v91, v92);
            const __m256d v95 = _mm256_loadu_pd(from + 640);
            const __m256d v96 = _mm256_loadu_pd(from + 2688);
            const __m256d v97 = _mm256_add_pd(v95, v96);
            const __m256d v98 = _mm256_sub_pd(v95, v96);
            const __m256d v99 = _mm256_add_pd(v93, v97);
            _mm256_store_pd(work + 20, v99);
            const __m256d v100 = _mm256_sub_pd(v93, v97);
            _mm256_store_pd(work + 84, v100);
            const __m256d v101 = SWAP(v98);
            const __m256d v102 = _mm256_addsub_pd(v94, v101);
            const __m256d v103 = _mm256_fmadd_pd(v101, K0, v94);
            _mm256_store_pd(work + 52, v102);
            _mm256_store_pd(work + 116, v103);
        }
#pragma GCC unroll 1
        for (int pair = 0; pair < 2; pair++) {
            double *to = out + 4 * pair;
            const double *work = w + 128 * pair;
            const __m256d v104 = _mm256_load_pd(work);
            const __m256d v105 = _mm256_load_pd(work + 16);
            const __m256d v106 = _mm256_add_pd(v104, v105);
            const __m256d v107 = _mm256_sub_pd(v104, v105);
            const __m256d v108 = _mm256_load_pd(work + 8);
            const __m256d v109 = _mm256_load_pd(work + 24);
            const __m256d v110 = _mm256_add_pd(v108, v109);
            const __m256d v111 = _mm256_sub_pd(v108, v109);
            const __m256d v112 = SWAP(v111);
            const __m256d v113 = _mm256_add_pd(v106, v110);
            const __m256d v114 = _mm256_sub_pd(v106, v110);
            const __m256d v115 = _mm256_addsub_pd(v107, v112);
            const __m256d v116 = _mm256_fmadd_pd(v112, K0, v107);
            const __m256d v117 = _mm256_load_pd(work + 4);
            const __m256d v118 = _mm256_load_pd(work + 28);
            const __m256d v119 = _mm256_add_pd(v117, v118);
            const __m256d v120 = _mm256_sub_pd(v117, v118);
            const __m256d v121 = _mm256_load_pd(work + 12);
            const __m256d v122 = _mm256_load_pd(work + 20);
            const __m256d v123 = _mm256_add_pd(v121, v122);
            const __m256d v124 = _mm256_sub_pd(v121, v122);
            const __m256d v125 = _mm256_add_pd(v119, v123);
            const __m256d v126 = _mm256_sub_pd(v119, v123);
            const __m256d v127 = _mm256_sub_pd(v120, v124);
            const __m256d v128 = SWAP(v127);
            const __m256d v129 = _mm256_add_pd(v120, v124);
            const __m256d v130 = SWAP(v129);
            const __m256d v131 = _mm256_add_pd(v113, v125);
            _mm256_storeu_pd(to, v131);
            const __m256d v132 = _mm256_sub_pd(v113, v125);
            _mm256_storeu_pd(to + 2048, v132);
            const __m256d v133 = _mm256_addsub_pd(v114, v128);
            const __m256d v134 = _mm256_fmadd_pd(v128, K0, v114);
            _mm256_storeu_pd(to + 1024, v133);
            _mm256_storeu_pd(to + 3072, v134);
            const __m256d v135 = _mm256_addsub_pd(v126, v130);
            const __m256d v136 = _mm256_fmsub_pd(v130, K1, v126);
            const __m256d v137 = _mm256_fmadd_pd(v135, K2, v115);
            const __m256d v138 = _mm256_fnmadd_pd(v135, K2, v115);
            _mm256_storeu_pd(to + 512, v137);
            _mm256_storeu_pd(to + 2560, v138);
            const __m256d v139 = _mm256_fmadd_pd(v136, K2, v116);
            const __m256d v140 = _mm256_fnmadd_pd(v136, K2, v116);
            _mm256_storeu_pd(to + 1536, v139);
            _mm256_storeu_pd(to + 3584, v140);
        }
#pragma GCC unroll 1
        for (int pair = 0; pair < 2; pair++) {
            double *to = out + 4 * pair;
            const double *work = w + 128 * pair;
            const __m256d v142 = _mm256_load_pd(work + 48);
            const __m256d v143 = SWAP(v142);
            const __m256d v144 = _mm256_fmadd_pd(v143, K1, v142);
            const __m256d v141 = _mm256_load_pd(work + 32);
            const __m256d v145 = _mm256_fmadd_pd(v144, K2, v141);
            const __m256d v146 = _mm256_fnmadd_pd(v144, K2, v141);
            const __m256d v147 = _mm256_load_pd(work + 40);
            const __m256d v148 = _mm256_load_pd(work + 56);
            const __m256d v149 = _mm256_add_pd(v147, v148);
            const __m256d v150 = _mm256_sub_pd(v147, v148);
            const __m256d v151 = SWAP(v150);
            const __m256d v152 = _mm256_fmadd_pd(v151, K3, v149);
            const __m256d v153 = _mm256_fmaddsub_pd(v149, K4, v151);
            const __m256d v154 = _mm256_fmadd_pd(v152, K5, v145);
            const __m256d v155 = _mm256_fnmadd_pd(v152, K5, v145);
            const __m256d v156 = _mm256_fmadd_pd(v153, K5, v146);
            const __m256d v157 = _mm256_fnmadd_pd(v153, K5, v146);
            const __m256d v158 = _mm256_load_pd(work + 36);
            const __m256d v159 = _mm256_load_pd(work + 60);
            const __m256d v160 = _mm256_add_pd(v158, v159);
            const __m256d v161 = _mm256_sub_pd(v158, v159);
            const __m256d v162 = SWAP(v161);
            const __m256d v163 = _mm256_load_pd(work + 44);
            const __m256d v164 = _mm256_load_pd(work + 52);
            const __m256d v165 = _mm256_add_pd(v163, v164);
            const __m256d v166 = _mm256_sub_pd(v163, v164);
            const __m256d v167 = SWAP(v166);
            const __m256d v168 = _mm256_fmadd_pd(v162, K6, v160);
            const __m256d v169 = _mm256_fmaddsub_pd(v160, K7, v162);
            const __m256d v170 = _mm256_fmadd_pd(v167, K8, v165);
            const __m256d v171 = _mm256_fmaddsub_pd(v165, K9, v167);
            const __m256d v172 = _mm256_fmadd_pd(v170, K10, v168);
            const __m256d v173 = _mm256_fnmadd_pd(v170, K10, v168);
            const __m256d v174 = _mm256_fmadd_pd(v171, K10, v169);
            const __m256d v175 = _mm256_fnmadd_pd(v171, K10, v169);
            const __m256d v176 = _mm256_add_pd(v173, v174);
            const __m256d v177 = _mm256_sub_pd(v174, v173);
            const __m256d v178 = _mm256_fmadd_pd(v172, K11, v154);
            const __m256d v179 = _mm256_fnmadd_pd(v172, K11, v154);
            _mm256_storeu_pd(to + 128, v178);
            _mm256_storeu_pd(to + 2176, v179);
            const __m256d v180 = _mm256_fmadd_pd(v175, K11, v155);
            const __m256d v181 = _mm256_fnmadd_pd(v175, K11, v155);
            _mm256_storeu_pd(to + 1152, v180);
            _mm256_storeu_pd(to + 3200, v181);
            const __m256d v182 = _mm256_fmadd_pd(v176, K12, v156);
            const __m256d v183 = _mm256_fnmadd_pd(v176, K12, v156);
            _mm256_storeu_pd(to + 640, v182);
            _mm256_storeu_pd(to + 2688, v183);
            const __m256d v184 = _mm256_fmadd_pd(v177, K12, v157);
            const __m256d v185 = _mm256_fnmadd_pd(v177, K12, v157);
            _mm256_storeu_pd(to + 1664, v184);
            _mm256_storeu_pd(to + 3712, v185);
        }
#pragma GCC unroll 1
        for (int pair = 0; pair < 2; pair++) {
            double *to = out + 4 * pair;
            const double *work = w + 128 * pair;
            const __m256d v187 = _mm256_load_pd(work + 80);
            const __m256d v188 = SWAP(v187);
            const __m256d v186 = _mm256_load_pd(work + 64);
            const __m256d v189 = _mm256_addsub_pd(v186, v188);
            const __m256d v190 = _mm256_fmadd_pd(v188, K0, v186);
            const __m256d v191 = _mm256_load_pd(work + 72);
            const __m256d v192 = _mm256_load_pd(work + 88);
            const __m256d v193 = _mm256_add_pd(v191, v192);
            const __m256d v194 = _mm256_sub_pd(v191, v192);
            const __m256d v195 = SWAP(v194);
            const __m256d v196 = _mm256_fmadd_pd(v195, K1, v193);
            const __m256d v197 = _mm256_fmaddsub_pd(v193, K13, v195);
            const __m256d v198 = _mm256_fmadd_pd(v196, K2, v189);
            const __m256d v199 = _mm256_fnmadd_pd(v196, K2, v189);
            const __m256d v200 = _mm256_fmadd_pd(v197, K2, v190);
            const __m256d v201 = _mm256_fnmadd_pd(v197, K2, v190);
            const __m256d v202 = _mm256_load_pd(work + 68);
            const __m256d v203 = _mm256_load_pd(work + 92);
            const __m256d v204 = _mm256_add_pd(v202, v203);
            const __m256d v205 = _mm256_sub_pd(v202, v203);
            const __m256d v206 = SWAP(v205);
            const __m256d v207 = _mm256_load_pd(work + 76);
            const __m256d v208 = _mm256_load_pd(work + 84);
            const __m256d v209 = _mm256_add_pd(v207, v208);
            const __m256d v210 = _mm256_sub_pd(v207, v208);
            const __m256d v211 = SWAP(v210);
            const __m256d v212 = _mm256_fmadd_pd(v206, K3, v204);
            const __m256d v213 = _mm256_fmaddsub_pd(v204, K4, v206);
            const __m256d v214 = _mm256_fmadd_pd(v211, K14, v209);
            const __m256d v215 = _mm256_fmaddsub_pd(v209, K15, v211);
            const __m256d v216 = _mm256_fmadd_pd(v214, K16, v212);
            const __m256d v217 = _mm256_fnmadd_pd(v214, K16, v212);
            const __m256d v218 = _mm256_fmadd_pd(v215, K16, v213);
            const __m256d v219 = _mm256_fnmadd_pd(v215, K16, v213);
            const __m256d v220 = _mm256_add_pd(v217, v218);
            const __m256d v221 = _mm256_sub_pd(v218, v217);
            const __m256d v222 = _mm256_fmadd_pd(v216, K5, v198);
            const __m256d v223 = _mm256_fnmadd_pd(v216, K5, v198);
            _mm256_storeu_pd(to + 256, v222);
            _mm256_storeu_pd(to + 2304, v223);
            const __m256d v224 = _mm256_fmadd_pd(v219, K5, v199);
            const __m256d v225 = _mm256_fnmadd_pd(v219, K5, v199);
            _mm256_storeu_pd(to + 1280, v224);
            _mm256_storeu_pd(to + 3328, v225);
            const __m256d v226 = _mm256_fmadd_pd(v220, K17, v200);
            const __m256d v227 = _mm256_fnmadd_pd(v220, K17, v200);
            _mm256_storeu_pd(to + 768, v226);
            _mm256_storeu_pd(to + 2816, v227);
            const __m256d v228 = _mm256_fmadd_pd(v221, K17, v201);
            const __m256d v229 = _mm256_fnmadd_pd(v221, K17, v201);
            _mm256_storeu_pd(to + 1792, v228);
            _mm256_storeu_pd(to + 3840, v229);
        }
#pragma GCC unroll 1
        for (int pair = 0; pair < 2; pair++) {
            double *to = out + 4 * pair;
            const double *work = w + 128 * pair;
            const __m256d v231 = _mm256_load_pd(work + 112);
            const __m256d v232 = SWAP(v231);
            const __m256d v233 = _mm256_fmadd_pd(v232, K0, v231);
            const __m256d v230 = _mm256_load_pd(work + 96);
            const __m256d v234 = _mm256_fmadd_pd(v233, K18, v230);
            const __m256d v235 = _mm256_fnmadd_pd(v233, K18, v230);
            const __m256d v236 = _mm256_load_pd(work + 104);
            const __m256d v237 = _mm256_load_pd(work + 120);
            const __m256d v238 = _mm256_add_pd(v236, v237);
            const __m256d v239 = _mm256_sub_pd(v236, v237);
            const __m256d v240 = SWAP(v239);
            const __m256d v241 = _mm256_fmadd_pd(v240, K19, v238);
            const __m256d v242 = _mm256_fmaddsub_pd(v238, K20, v240);
            const __m256d v243 = _mm256_fmadd_pd(v241, K21, v234);
            const __m256d v244 = _mm256_fnmadd_pd(v241, K21, v234);
            const __m256d v245 = _mm256_fmadd_pd(v242, K21, v235);
            const __m256d v246 = _mm256_fnmadd_pd(v242, K21, v235);
            const __m256d v247 = _mm256_load_pd(work + 100);
            const __m256d v248 = _mm256_load_pd(work + 124);
            const __m256d v249 = _mm256_add_pd(v247, v248);
            const __m256d v250 = _mm256_sub_pd(v247, v248);
            const __m256d v251 = SWAP(v250);
            const __m256d v252 = _mm256_load_pd(work + 108);
            const __m256d v253 = _mm256_load_pd(work + 116);
            const __m256d v254 = _mm256_add_pd(v252, v253);
            const __m256d v255 = _mm256_sub_pd(v252, v253);
            const __m256d v256 = SWAP(v255);
            const __m256d v257 = _mm256_fmadd_pd(v251, K22, v249);
            const __m256d v258 = _mm256_fmaddsub_pd(v249, K23, v251);
            const __m256d v259 = _mm256_fmadd_pd(v256, K24, v254);
            const __m256d v260 = _mm256_fmaddsub_pd(v254, K25, v256);
            const __m256d v261 = _mm256_fmadd_pd(v259, K26, v257);
            const __m256d v262 = _mm256_fnmadd_pd(v259, K26, v257);
            const __m256d v263 = _mm256_fmadd_pd(v260, K26, v258);
            const __m256d v264 = _mm256_fnmadd_pd(v260, K26, v258);
            const __m256d v265 = _mm256_add_pd(v262, v263);
            const __m256d v266 = _mm256_sub_pd(v263, v262);
            const __m256d v267 = _mm256_fmadd_pd(v261, K27, v243);
            const __m256d v268 = _mm256_fnmadd_pd(v261, K27, v243);
            _mm256_storeu_pd(to + 384, v267);
            _mm256_storeu_pd(to + 2432, v268);
            const __m256d v269 = _mm256_fmadd_pd(v264, K27, v244);
            const __m256d v270 = _mm256_fnmadd_pd(v264, K27, v244);
            _mm256_storeu_pd(to + 1408, v269);
            _mm256_storeu_pd(to + 3456, v270);
            const __m256d v271 = _mm256_fmadd_pd(v265, K28, v245);
            const __m256d v272 = _mm256_fnmadd_pd(v265, K28, v245);
            _mm256_storeu_pd(to + 896, v271);
            _mm256_storeu_pd(to + 2944, v272);
            const __m256d v273 = _mm256_fmadd_pd(v266, K28, v246);
            const __m256d v274 = _mm256_fnmadd_pd(v266, K28, v246);
            _mm256_storeu_pd(to + 1920, v273);
            _mm256_storeu_pd(to + 3968, v274);
        }
    }
}
