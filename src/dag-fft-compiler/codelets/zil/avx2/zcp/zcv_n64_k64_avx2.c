/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* zcv_n64_k64_fwd_avx2 - transforms of 64 points, 64 of them side by side.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   64 transforms stand side by side: x[j] of transform v is the value 64 j + v of in. out
 *   receives in the same arrangement the sum over j of x[j] exp(-2*pi*i*j*k/64), k = 0 .. 63: the
 *   forward DFT in natural order, without a factor.
 *   The call does the transforms 0 .. 2 pairs - 1 from the pointers on: pairs is 32 for all of
 *   them, and a part of the batch is done with in and out moved to its first transform. pairs has
 *   to be a multiple of 4: so many pairs go through a column of the first pass, and through a row
 *   of the last one, together. A cache line holds two pairs: where in and out begin on a line of
 *   64 bytes, no line is read or written in more than one turn of the outer loop.
 *   All values are complex numbers, the real part first. out may be in, but must not overlap it
 *   in another way. No array has to be aligned.
 *   A vector holds one element of two neighbouring transforms, so its two lanes have the same
 *   twiddle.
 *   Two passes: transforms of 8 points in 8 columns, whose results stand in a work area of 8192
 *   bytes on the stack, and then 8 rows of one butterfly of radix 8.
 *   The legs of the last butterflies are the columns 0, 4, 2, -2, 1, -1, 3 and -3. Column -c
 *   starts c elements before the end of the transform, and its twiddle is the conjugate of column
 *   c's: the two are added and subtracted first, and the cosine that this leaves goes into the
 *   fused operations of the next butterfly.
 *
 * Figures, 2 transforms, one turn of every inner loop
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             464: 219 add/sub, 0 mul, 245 fused multiply-add, 0 sign flips
 *   shuffles               55
 *   loads / stores         128 / 128
 *   values alive at once   9 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   emit_zcp.exe --isa avx2 --kernel zcv_n64_k64_fwd_avx2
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
static const __m256d K1 = { 0.7071067811865476, 0.7071067811865476, 0.7071067811865476, 0.7071067811865476 };
static const __m256d K2 = { 0.41421356237309503, -0.41421356237309503, 0.41421356237309503, -0.41421356237309503 };
static const __m256d K3 = { 0.9238795325112867, 0.9238795325112867, 0.9238795325112867, 0.9238795325112867 };
static const __m256d K4 = { 0.198912367379658, -0.198912367379658, 0.198912367379658, -0.198912367379658 };
static const __m256d K5 = { -0.198912367379658, -0.198912367379658, -0.198912367379658, -0.198912367379658 };
static const __m256d K6 = { 0.9807852804032304, 0.9807852804032304, 0.9807852804032304, 0.9807852804032304 };
static const __m256d K7 = { 0.09849140335716425, -0.09849140335716425, 0.09849140335716425, -0.09849140335716425 };
static const __m256d K8 = { -0.09849140335716425, -0.09849140335716425, -0.09849140335716425, -0.09849140335716425 };
static const __m256d K9 = { 0.3033466836073424, -0.3033466836073424, 0.3033466836073424, -0.3033466836073424 };
static const __m256d K10 = { -0.3033466836073424, -0.3033466836073424, -0.3033466836073424, -0.3033466836073424 };
static const __m256d K11 = { 0.9615705608064609, 0.9615705608064609, 0.9615705608064609, 0.9615705608064609 };
static const __m256d K12 = { 0.9951847266721969, 0.9951847266721969, 0.9951847266721969, 0.9951847266721969 };
static const __m256d K13 = { 0.7037018687631913, 0.7037018687631913, 0.7037018687631913, 0.7037018687631913 };
static const __m256d K14 = { -0.41421356237309503, -0.41421356237309503, -0.41421356237309503, -0.41421356237309503 };
static const __m256d K15 = { 0.668178637919299, -0.668178637919299, 0.668178637919299, -0.668178637919299 };
static const __m256d K16 = { -0.668178637919299, -0.668178637919299, -0.668178637919299, -0.668178637919299 };
static const __m256d K17 = { 0.8477590650225735, 0.8477590650225735, 0.8477590650225735, 0.8477590650225735 };
static const __m256d K18 = { 0.6935199226610738, 0.6935199226610738, 0.6935199226610738, 0.6935199226610738 };
static const __m256d K19 = { 2.414213562373095, -2.414213562373095, 2.414213562373095, -2.414213562373095 };
static const __m256d K20 = { 0.3826834323650898, 0.3826834323650898, 0.3826834323650898, 0.3826834323650898 };
static const __m256d K21 = { 0.6681786379192989, -0.6681786379192989, 0.6681786379192989, -0.6681786379192989 };
static const __m256d K22 = { -0.6681786379192989, -0.6681786379192989, -0.6681786379192989, -0.6681786379192989 };
static const __m256d K23 = { 0.8314696123025452, 0.8314696123025452, 0.8314696123025452, 0.8314696123025452 };
static const __m256d K24 = { 1.2185035255879764, -1.2185035255879764, 1.2185035255879764, -1.2185035255879764 };
static const __m256d K25 = { -1.2185035255879764, -1.2185035255879764, -1.2185035255879764, -1.2185035255879764 };
static const __m256d K26 = { 0.6629392246050905, 0.6629392246050905, 0.6629392246050905, 0.6629392246050905 };
static const __m256d K27 = { 0.9569403357322088, 0.9569403357322088, 0.9569403357322088, 0.9569403357322088 };
static const __m256d K28 = { 0.6766590005871763, 0.6766590005871763, 0.6766590005871763, 0.6766590005871763 };
static const __m256d K29 = { -1.0, -1.0, -1.0, -1.0 };
static const __m256d K30 = { 2.4142135623730954, -2.4142135623730954, 2.4142135623730954, -2.4142135623730954 };
static const __m256d K31 = { -2.4142135623730954, -2.4142135623730954, -2.4142135623730954, -2.4142135623730954 };
static const __m256d K32 = { 0.41421356237309503, 0.41421356237309503, 0.41421356237309503, 0.41421356237309503 };
static const __m256d K33 = { 0.6532814824381883, 0.6532814824381883, 0.6532814824381883, 0.6532814824381883 };
static const __m256d K34 = { -2.414213562373095, 2.414213562373095, -2.414213562373095, 2.414213562373095 };
static const __m256d K35 = { -0.3826834323650898, -0.3826834323650898, -0.3826834323650898, -0.3826834323650898 };
static const __m256d K36 = { 1.4966057626654892, -1.4966057626654892, 1.4966057626654892, -1.4966057626654892 };
static const __m256d K37 = { -1.4966057626654892, -1.4966057626654892, -1.4966057626654892, -1.4966057626654892 };
static const __m256d K38 = { 0.5555702330196022, 0.5555702330196022, 0.5555702330196022, 0.5555702330196022 };
static const __m256d K39 = { 0.5345111359507916, -0.5345111359507916, 0.5345111359507916, -0.5345111359507916 };
static const __m256d K40 = { -0.5345111359507916, -0.5345111359507916, -0.5345111359507916, -0.5345111359507916 };
static const __m256d K41 = { 10.15317038760886, -10.15317038760886, 10.15317038760886, -10.15317038760886 };
static const __m256d K42 = { -10.15317038760886, -10.15317038760886, -10.15317038760886, -10.15317038760886 };
static const __m256d K43 = { 0.11114046603920445, 0.11114046603920445, 0.11114046603920445, 0.11114046603920445 };
static const __m256d K44 = { 0.881921264348355, 0.881921264348355, 0.881921264348355, 0.881921264348355 };
static const __m256d K45 = { 0.6236125064933357, 0.6236125064933357, 0.6236125064933357, 0.6236125064933357 };
static const __m256d K46 = { -1.0, 1.0, -1.0, 1.0 };
static const __m256d K47 = { -0.7071067811865476, -0.7071067811865476, -0.7071067811865476, -0.7071067811865476 };
static const __m256d K48 = { -2.414213562373095, -2.414213562373095, -2.414213562373095, -2.414213562373095 };
static const __m256d K49 = { -5.027339492125848, 5.027339492125848, -5.027339492125848, 5.027339492125848 };
static const __m256d K50 = { 5.027339492125848, 5.027339492125848, 5.027339492125848, 5.027339492125848 };
static const __m256d K51 = { -0.23463313526982046, -0.23463313526982046, -0.23463313526982046, -0.23463313526982046 };
static const __m256d K52 = { 0.5879378012096793, 0.5879378012096793, 0.5879378012096793, 0.5879378012096793 };
static const __m256d K53 = { -0.41421356237309503, 0.41421356237309503, -0.41421356237309503, 0.41421356237309503 };
static const __m256d K54 = { -0.9238795325112867, -0.9238795325112867, -0.9238795325112867, -0.9238795325112867 };
static const __m256d K55 = { 5.027339492125848, -5.027339492125848, 5.027339492125848, -5.027339492125848 };
static const __m256d K56 = { -5.027339492125848, -5.027339492125848, -5.027339492125848, -5.027339492125848 };
static const __m256d K57 = { 0.19509032201612828, 0.19509032201612828, 0.19509032201612828, 0.19509032201612828 };
static const __m256d K58 = { 0.8206787908286602, -0.8206787908286602, 0.8206787908286602, -0.8206787908286602 };
static const __m256d K59 = { -0.8206787908286602, -0.8206787908286602, -0.8206787908286602, -0.8206787908286602 };
static const __m256d K60 = { -1.8708684117893897, 1.8708684117893897, -1.8708684117893897, 1.8708684117893897 };
static const __m256d K61 = { 1.8708684117893897, 1.8708684117893897, 1.8708684117893897, 1.8708684117893897 };
static const __m256d K62 = { -0.6098193559677434, -0.6098193559677434, -0.6098193559677434, -0.6098193559677434 };
static const __m256d K63 = { 0.773010453362737, 0.773010453362737, 0.773010453362737, 0.773010453362737 };
static const __m256d K64 = { 0.5466009335008788, 0.5466009335008788, 0.5466009335008788, 0.5466009335008788 };

void zcv_n64_k64_fwd_avx2(const double *in, double *out, int pairs)
{
    double w[1024] __attribute__((aligned(64)));
#pragma GCC unroll 1
    for (; pairs > 0; pairs -= 4, in += 16, out += 16) {
#pragma GCC unroll 1
        for (int pair = 0; pair < 4; pair++) {
            const double *from = in + 4 * pair;
            double *work = w + 256 * pair;
            const __m256d v0 = _mm256_loadu_pd(from);
            const __m256d v1 = _mm256_loadu_pd(from + 4096);
            const __m256d v2 = _mm256_add_pd(v0, v1);
            const __m256d v3 = _mm256_sub_pd(v0, v1);
            const __m256d v4 = _mm256_loadu_pd(from + 2048);
            const __m256d v5 = _mm256_loadu_pd(from + 6144);
            const __m256d v6 = _mm256_add_pd(v4, v5);
            const __m256d v7 = _mm256_sub_pd(v4, v5);
            const __m256d v8 = SWAP(v7);
            const __m256d v9 = _mm256_add_pd(v2, v6);
            const __m256d v10 = _mm256_sub_pd(v2, v6);
            const __m256d v11 = _mm256_fmadd_pd(v8, K0, v3);
            const __m256d v12 = _mm256_addsub_pd(v3, v8);
            const __m256d v13 = _mm256_loadu_pd(from + 1024);
            const __m256d v14 = _mm256_loadu_pd(from + 7168);
            const __m256d v15 = _mm256_add_pd(v13, v14);
            const __m256d v16 = _mm256_sub_pd(v13, v14);
            const __m256d v17 = _mm256_loadu_pd(from + 3072);
            const __m256d v18 = _mm256_loadu_pd(from + 5120);
            const __m256d v19 = _mm256_add_pd(v17, v18);
            const __m256d v20 = _mm256_sub_pd(v17, v18);
            const __m256d v21 = _mm256_add_pd(v15, v19);
            const __m256d v22 = _mm256_sub_pd(v15, v19);
            const __m256d v23 = _mm256_sub_pd(v16, v20);
            const __m256d v24 = SWAP(v23);
            const __m256d v25 = _mm256_add_pd(v16, v20);
            const __m256d v26 = SWAP(v25);
            const __m256d v27 = _mm256_add_pd(v9, v21);
            _mm256_store_pd(work, v27);
            const __m256d v28 = _mm256_sub_pd(v9, v21);
            _mm256_store_pd(work + 128, v28);
            const __m256d v29 = _mm256_fmadd_pd(v24, K0, v10);
            const __m256d v30 = _mm256_addsub_pd(v10, v24);
            _mm256_store_pd(work + 64, v29);
            _mm256_store_pd(work + 192, v30);
            const __m256d v31 = _mm256_fmadd_pd(v26, K0, v22);
            const __m256d v32 = _mm256_fmsub_pd(v26, K0, v22);
            const __m256d v33 = _mm256_fmadd_pd(v31, K1, v11);
            const __m256d v34 = _mm256_fnmadd_pd(v31, K1, v11);
            _mm256_store_pd(work + 32, v33);
            _mm256_store_pd(work + 160, v34);
            const __m256d v35 = _mm256_fmadd_pd(v32, K1, v12);
            const __m256d v36 = _mm256_fnmadd_pd(v32, K1, v12);
            _mm256_store_pd(work + 96, v35);
            _mm256_store_pd(work + 224, v36);
        }
#pragma GCC unroll 1
        for (int pair = 0; pair < 4; pair++) {
            const double *from = in + 4 * pair;
            double *work = w + 256 * pair;
            const __m256d v37 = _mm256_loadu_pd(from + 512);
            const __m256d v38 = _mm256_loadu_pd(from + 4608);
            const __m256d v39 = _mm256_add_pd(v37, v38);
            const __m256d v40 = _mm256_sub_pd(v37, v38);
            const __m256d v41 = _mm256_loadu_pd(from + 2560);
            const __m256d v42 = _mm256_loadu_pd(from + 6656);
            const __m256d v43 = _mm256_add_pd(v41, v42);
            const __m256d v44 = _mm256_sub_pd(v41, v42);
            const __m256d v45 = SWAP(v44);
            const __m256d v46 = _mm256_add_pd(v39, v43);
            const __m256d v47 = _mm256_sub_pd(v39, v43);
            const __m256d v48 = _mm256_fmadd_pd(v45, K0, v40);
            const __m256d v49 = _mm256_addsub_pd(v40, v45);
            const __m256d v50 = _mm256_loadu_pd(from + 1536);
            const __m256d v51 = _mm256_loadu_pd(from + 7680);
            const __m256d v52 = _mm256_add_pd(v50, v51);
            const __m256d v53 = _mm256_sub_pd(v50, v51);
            const __m256d v54 = _mm256_loadu_pd(from + 3584);
            const __m256d v55 = _mm256_loadu_pd(from + 5632);
            const __m256d v56 = _mm256_add_pd(v54, v55);
            const __m256d v57 = _mm256_sub_pd(v54, v55);
            const __m256d v58 = _mm256_add_pd(v52, v56);
            const __m256d v59 = _mm256_sub_pd(v52, v56);
            const __m256d v60 = _mm256_sub_pd(v53, v57);
            const __m256d v61 = SWAP(v60);
            const __m256d v62 = _mm256_add_pd(v53, v57);
            const __m256d v63 = SWAP(v62);
            const __m256d v64 = _mm256_add_pd(v46, v58);
            _mm256_store_pd(work + 16, v64);
            const __m256d v65 = _mm256_sub_pd(v46, v58);
            _mm256_store_pd(work + 144, v65);
            const __m256d v66 = _mm256_fmadd_pd(v61, K0, v47);
            const __m256d v67 = _mm256_addsub_pd(v47, v61);
            _mm256_store_pd(work + 80, v66);
            _mm256_store_pd(work + 208, v67);
            const __m256d v68 = _mm256_fmadd_pd(v63, K0, v59);
            const __m256d v69 = _mm256_fmsub_pd(v63, K0, v59);
            const __m256d v70 = _mm256_fmadd_pd(v68, K1, v48);
            const __m256d v71 = _mm256_fnmadd_pd(v68, K1, v48);
            _mm256_store_pd(work + 48, v70);
            _mm256_store_pd(work + 176, v71);
            const __m256d v72 = _mm256_fmadd_pd(v69, K1, v49);
            const __m256d v73 = _mm256_fnmadd_pd(v69, K1, v49);
            _mm256_store_pd(work + 112, v72);
            _mm256_store_pd(work + 240, v73);
        }
#pragma GCC unroll 1
        for (int pair = 0; pair < 4; pair++) {
            const double *from = in + 4 * pair;
            double *work = w + 256 * pair;
            const __m256d v74 = _mm256_loadu_pd(from + 256);
            const __m256d v75 = _mm256_loadu_pd(from + 4352);
            const __m256d v76 = _mm256_add_pd(v74, v75);
            const __m256d v77 = _mm256_sub_pd(v74, v75);
            const __m256d v78 = _mm256_loadu_pd(from + 2304);
            const __m256d v79 = _mm256_loadu_pd(from + 6400);
            const __m256d v80 = _mm256_add_pd(v78, v79);
            const __m256d v81 = _mm256_sub_pd(v78, v79);
            const __m256d v82 = SWAP(v81);
            const __m256d v83 = _mm256_add_pd(v76, v80);
            const __m256d v84 = _mm256_sub_pd(v76, v80);
            const __m256d v85 = _mm256_fmadd_pd(v82, K0, v77);
            const __m256d v86 = _mm256_addsub_pd(v77, v82);
            const __m256d v87 = _mm256_loadu_pd(from + 1280);
            const __m256d v88 = _mm256_loadu_pd(from + 7424);
            const __m256d v89 = _mm256_add_pd(v87, v88);
            const __m256d v90 = _mm256_sub_pd(v87, v88);
            const __m256d v91 = _mm256_loadu_pd(from + 3328);
            const __m256d v92 = _mm256_loadu_pd(from + 5376);
            const __m256d v93 = _mm256_add_pd(v91, v92);
            const __m256d v94 = _mm256_sub_pd(v91, v92);
            const __m256d v95 = _mm256_add_pd(v89, v93);
            const __m256d v96 = _mm256_sub_pd(v89, v93);
            const __m256d v97 = _mm256_sub_pd(v90, v94);
            const __m256d v98 = SWAP(v97);
            const __m256d v99 = _mm256_add_pd(v90, v94);
            const __m256d v100 = SWAP(v99);
            const __m256d v101 = _mm256_add_pd(v83, v95);
            _mm256_store_pd(work + 8, v101);
            const __m256d v102 = _mm256_sub_pd(v83, v95);
            _mm256_store_pd(work + 136, v102);
            const __m256d v103 = _mm256_fmadd_pd(v98, K0, v84);
            const __m256d v104 = _mm256_addsub_pd(v84, v98);
            _mm256_store_pd(work + 72, v103);
            _mm256_store_pd(work + 200, v104);
            const __m256d v105 = _mm256_fmadd_pd(v100, K0, v96);
            const __m256d v106 = _mm256_fmsub_pd(v100, K0, v96);
            const __m256d v107 = _mm256_fmadd_pd(v105, K1, v85);
            const __m256d v108 = _mm256_fnmadd_pd(v105, K1, v85);
            _mm256_store_pd(work + 40, v107);
            _mm256_store_pd(work + 168, v108);
            const __m256d v109 = _mm256_fmadd_pd(v106, K1, v86);
            const __m256d v110 = _mm256_fnmadd_pd(v106, K1, v86);
            _mm256_store_pd(work + 104, v109);
            _mm256_store_pd(work + 232, v110);
        }
#pragma GCC unroll 1
        for (int pair = 0; pair < 4; pair++) {
            const double *from = in + 4 * pair;
            double *work = w + 256 * pair;
            const __m256d v111 = _mm256_loadu_pd(from + 7936);
            const __m256d v112 = _mm256_loadu_pd(from + 3840);
            const __m256d v113 = _mm256_add_pd(v111, v112);
            const __m256d v114 = _mm256_sub_pd(v111, v112);
            const __m256d v115 = _mm256_loadu_pd(from + 1792);
            const __m256d v116 = _mm256_loadu_pd(from + 5888);
            const __m256d v117 = _mm256_add_pd(v115, v116);
            const __m256d v118 = _mm256_sub_pd(v115, v116);
            const __m256d v119 = SWAP(v118);
            const __m256d v120 = _mm256_add_pd(v113, v117);
            const __m256d v121 = _mm256_sub_pd(v113, v117);
            const __m256d v122 = _mm256_fmadd_pd(v119, K0, v114);
            const __m256d v123 = _mm256_addsub_pd(v114, v119);
            const __m256d v124 = _mm256_loadu_pd(from + 768);
            const __m256d v125 = _mm256_loadu_pd(from + 6912);
            const __m256d v126 = _mm256_add_pd(v124, v125);
            const __m256d v127 = _mm256_sub_pd(v124, v125);
            const __m256d v128 = _mm256_loadu_pd(from + 2816);
            const __m256d v129 = _mm256_loadu_pd(from + 4864);
            const __m256d v130 = _mm256_add_pd(v128, v129);
            const __m256d v131 = _mm256_sub_pd(v128, v129);
            const __m256d v132 = _mm256_add_pd(v126, v130);
            const __m256d v133 = _mm256_sub_pd(v126, v130);
            const __m256d v134 = _mm256_sub_pd(v127, v131);
            const __m256d v135 = SWAP(v134);
            const __m256d v136 = _mm256_add_pd(v127, v131);
            const __m256d v137 = SWAP(v136);
            const __m256d v138 = _mm256_add_pd(v120, v132);
            _mm256_store_pd(work + 24, v138);
            const __m256d v139 = _mm256_sub_pd(v120, v132);
            _mm256_store_pd(work + 152, v139);
            const __m256d v140 = _mm256_fmadd_pd(v135, K0, v121);
            const __m256d v141 = _mm256_addsub_pd(v121, v135);
            _mm256_store_pd(work + 88, v140);
            _mm256_store_pd(work + 216, v141);
            const __m256d v142 = _mm256_fmadd_pd(v137, K0, v133);
            const __m256d v143 = _mm256_fmsub_pd(v137, K0, v133);
            const __m256d v144 = _mm256_fmadd_pd(v142, K1, v122);
            const __m256d v145 = _mm256_fnmadd_pd(v142, K1, v122);
            _mm256_store_pd(work + 56, v144);
            _mm256_store_pd(work + 184, v145);
            const __m256d v146 = _mm256_fmadd_pd(v143, K1, v123);
            const __m256d v147 = _mm256_fnmadd_pd(v143, K1, v123);
            _mm256_store_pd(work + 120, v146);
            _mm256_store_pd(work + 248, v147);
        }
#pragma GCC unroll 1
        for (int pair = 0; pair < 4; pair++) {
            const double *from = in + 4 * pair;
            double *work = w + 256 * pair;
            const __m256d v148 = _mm256_loadu_pd(from + 128);
            const __m256d v149 = _mm256_loadu_pd(from + 4224);
            const __m256d v150 = _mm256_add_pd(v148, v149);
            const __m256d v151 = _mm256_sub_pd(v148, v149);
            const __m256d v152 = _mm256_loadu_pd(from + 2176);
            const __m256d v153 = _mm256_loadu_pd(from + 6272);
            const __m256d v154 = _mm256_add_pd(v152, v153);
            const __m256d v155 = _mm256_sub_pd(v152, v153);
            const __m256d v156 = SWAP(v155);
            const __m256d v157 = _mm256_add_pd(v150, v154);
            const __m256d v158 = _mm256_sub_pd(v150, v154);
            const __m256d v159 = _mm256_fmadd_pd(v156, K0, v151);
            const __m256d v160 = _mm256_addsub_pd(v151, v156);
            const __m256d v161 = _mm256_loadu_pd(from + 1152);
            const __m256d v162 = _mm256_loadu_pd(from + 7296);
            const __m256d v163 = _mm256_add_pd(v161, v162);
            const __m256d v164 = _mm256_sub_pd(v161, v162);
            const __m256d v165 = _mm256_loadu_pd(from + 3200);
            const __m256d v166 = _mm256_loadu_pd(from + 5248);
            const __m256d v167 = _mm256_add_pd(v165, v166);
            const __m256d v168 = _mm256_sub_pd(v165, v166);
            const __m256d v169 = _mm256_add_pd(v163, v167);
            const __m256d v170 = _mm256_sub_pd(v163, v167);
            const __m256d v171 = _mm256_sub_pd(v164, v168);
            const __m256d v172 = SWAP(v171);
            const __m256d v173 = _mm256_add_pd(v164, v168);
            const __m256d v174 = SWAP(v173);
            const __m256d v175 = _mm256_add_pd(v157, v169);
            _mm256_store_pd(work + 4, v175);
            const __m256d v176 = _mm256_sub_pd(v157, v169);
            _mm256_store_pd(work + 132, v176);
            const __m256d v177 = _mm256_fmadd_pd(v172, K0, v158);
            const __m256d v178 = _mm256_addsub_pd(v158, v172);
            _mm256_store_pd(work + 68, v177);
            _mm256_store_pd(work + 196, v178);
            const __m256d v179 = _mm256_fmadd_pd(v174, K0, v170);
            const __m256d v180 = _mm256_fmsub_pd(v174, K0, v170);
            const __m256d v181 = _mm256_fmadd_pd(v179, K1, v159);
            const __m256d v182 = _mm256_fnmadd_pd(v179, K1, v159);
            _mm256_store_pd(work + 36, v181);
            _mm256_store_pd(work + 164, v182);
            const __m256d v183 = _mm256_fmadd_pd(v180, K1, v160);
            const __m256d v184 = _mm256_fnmadd_pd(v180, K1, v160);
            _mm256_store_pd(work + 100, v183);
            _mm256_store_pd(work + 228, v184);
        }
#pragma GCC unroll 1
        for (int pair = 0; pair < 4; pair++) {
            const double *from = in + 4 * pair;
            double *work = w + 256 * pair;
            const __m256d v185 = _mm256_loadu_pd(from + 8064);
            const __m256d v186 = _mm256_loadu_pd(from + 3968);
            const __m256d v187 = _mm256_add_pd(v185, v186);
            const __m256d v188 = _mm256_sub_pd(v185, v186);
            const __m256d v189 = _mm256_loadu_pd(from + 1920);
            const __m256d v190 = _mm256_loadu_pd(from + 6016);
            const __m256d v191 = _mm256_add_pd(v189, v190);
            const __m256d v192 = _mm256_sub_pd(v189, v190);
            const __m256d v193 = SWAP(v192);
            const __m256d v194 = _mm256_add_pd(v187, v191);
            const __m256d v195 = _mm256_sub_pd(v187, v191);
            const __m256d v196 = _mm256_fmadd_pd(v193, K0, v188);
            const __m256d v197 = _mm256_addsub_pd(v188, v193);
            const __m256d v198 = _mm256_loadu_pd(from + 896);
            const __m256d v199 = _mm256_loadu_pd(from + 7040);
            const __m256d v200 = _mm256_add_pd(v198, v199);
            const __m256d v201 = _mm256_sub_pd(v198, v199);
            const __m256d v202 = _mm256_loadu_pd(from + 2944);
            const __m256d v203 = _mm256_loadu_pd(from + 4992);
            const __m256d v204 = _mm256_add_pd(v202, v203);
            const __m256d v205 = _mm256_sub_pd(v202, v203);
            const __m256d v206 = _mm256_add_pd(v200, v204);
            const __m256d v207 = _mm256_sub_pd(v200, v204);
            const __m256d v208 = _mm256_sub_pd(v201, v205);
            const __m256d v209 = SWAP(v208);
            const __m256d v210 = _mm256_add_pd(v201, v205);
            const __m256d v211 = SWAP(v210);
            const __m256d v212 = _mm256_add_pd(v194, v206);
            _mm256_store_pd(work + 28, v212);
            const __m256d v213 = _mm256_sub_pd(v194, v206);
            _mm256_store_pd(work + 156, v213);
            const __m256d v214 = _mm256_fmadd_pd(v209, K0, v195);
            const __m256d v215 = _mm256_addsub_pd(v195, v209);
            _mm256_store_pd(work + 92, v214);
            _mm256_store_pd(work + 220, v215);
            const __m256d v216 = _mm256_fmadd_pd(v211, K0, v207);
            const __m256d v217 = _mm256_fmsub_pd(v211, K0, v207);
            const __m256d v218 = _mm256_fmadd_pd(v216, K1, v196);
            const __m256d v219 = _mm256_fnmadd_pd(v216, K1, v196);
            _mm256_store_pd(work + 60, v218);
            _mm256_store_pd(work + 188, v219);
            const __m256d v220 = _mm256_fmadd_pd(v217, K1, v197);
            const __m256d v221 = _mm256_fnmadd_pd(v217, K1, v197);
            _mm256_store_pd(work + 124, v220);
            _mm256_store_pd(work + 252, v221);
        }
#pragma GCC unroll 1
        for (int pair = 0; pair < 4; pair++) {
            const double *from = in + 4 * pair;
            double *work = w + 256 * pair;
            const __m256d v222 = _mm256_loadu_pd(from + 384);
            const __m256d v223 = _mm256_loadu_pd(from + 4480);
            const __m256d v224 = _mm256_add_pd(v222, v223);
            const __m256d v225 = _mm256_sub_pd(v222, v223);
            const __m256d v226 = _mm256_loadu_pd(from + 2432);
            const __m256d v227 = _mm256_loadu_pd(from + 6528);
            const __m256d v228 = _mm256_add_pd(v226, v227);
            const __m256d v229 = _mm256_sub_pd(v226, v227);
            const __m256d v230 = SWAP(v229);
            const __m256d v231 = _mm256_add_pd(v224, v228);
            const __m256d v232 = _mm256_sub_pd(v224, v228);
            const __m256d v233 = _mm256_fmadd_pd(v230, K0, v225);
            const __m256d v234 = _mm256_addsub_pd(v225, v230);
            const __m256d v235 = _mm256_loadu_pd(from + 1408);
            const __m256d v236 = _mm256_loadu_pd(from + 7552);
            const __m256d v237 = _mm256_add_pd(v235, v236);
            const __m256d v238 = _mm256_sub_pd(v235, v236);
            const __m256d v239 = _mm256_loadu_pd(from + 3456);
            const __m256d v240 = _mm256_loadu_pd(from + 5504);
            const __m256d v241 = _mm256_add_pd(v239, v240);
            const __m256d v242 = _mm256_sub_pd(v239, v240);
            const __m256d v243 = _mm256_add_pd(v237, v241);
            const __m256d v244 = _mm256_sub_pd(v237, v241);
            const __m256d v245 = _mm256_sub_pd(v238, v242);
            const __m256d v246 = SWAP(v245);
            const __m256d v247 = _mm256_add_pd(v238, v242);
            const __m256d v248 = SWAP(v247);
            const __m256d v249 = _mm256_add_pd(v231, v243);
            _mm256_store_pd(work + 12, v249);
            const __m256d v250 = _mm256_sub_pd(v231, v243);
            _mm256_store_pd(work + 140, v250);
            const __m256d v251 = _mm256_fmadd_pd(v246, K0, v232);
            const __m256d v252 = _mm256_addsub_pd(v232, v246);
            _mm256_store_pd(work + 76, v251);
            _mm256_store_pd(work + 204, v252);
            const __m256d v253 = _mm256_fmadd_pd(v248, K0, v244);
            const __m256d v254 = _mm256_fmsub_pd(v248, K0, v244);
            const __m256d v255 = _mm256_fmadd_pd(v253, K1, v233);
            const __m256d v256 = _mm256_fnmadd_pd(v253, K1, v233);
            _mm256_store_pd(work + 44, v255);
            _mm256_store_pd(work + 172, v256);
            const __m256d v257 = _mm256_fmadd_pd(v254, K1, v234);
            const __m256d v258 = _mm256_fnmadd_pd(v254, K1, v234);
            _mm256_store_pd(work + 108, v257);
            _mm256_store_pd(work + 236, v258);
        }
#pragma GCC unroll 1
        for (int pair = 0; pair < 4; pair++) {
            const double *from = in + 4 * pair;
            double *work = w + 256 * pair;
            const __m256d v259 = _mm256_loadu_pd(from + 7808);
            const __m256d v260 = _mm256_loadu_pd(from + 3712);
            const __m256d v261 = _mm256_add_pd(v259, v260);
            const __m256d v262 = _mm256_sub_pd(v259, v260);
            const __m256d v263 = _mm256_loadu_pd(from + 1664);
            const __m256d v264 = _mm256_loadu_pd(from + 5760);
            const __m256d v265 = _mm256_add_pd(v263, v264);
            const __m256d v266 = _mm256_sub_pd(v263, v264);
            const __m256d v267 = SWAP(v266);
            const __m256d v268 = _mm256_add_pd(v261, v265);
            const __m256d v269 = _mm256_sub_pd(v261, v265);
            const __m256d v270 = _mm256_fmadd_pd(v267, K0, v262);
            const __m256d v271 = _mm256_addsub_pd(v262, v267);
            const __m256d v272 = _mm256_loadu_pd(from + 640);
            const __m256d v273 = _mm256_loadu_pd(from + 6784);
            const __m256d v274 = _mm256_add_pd(v272, v273);
            const __m256d v275 = _mm256_sub_pd(v272, v273);
            const __m256d v276 = _mm256_loadu_pd(from + 2688);
            const __m256d v277 = _mm256_loadu_pd(from + 4736);
            const __m256d v278 = _mm256_add_pd(v276, v277);
            const __m256d v279 = _mm256_sub_pd(v276, v277);
            const __m256d v280 = _mm256_add_pd(v274, v278);
            const __m256d v281 = _mm256_sub_pd(v274, v278);
            const __m256d v282 = _mm256_sub_pd(v275, v279);
            const __m256d v283 = SWAP(v282);
            const __m256d v284 = _mm256_add_pd(v275, v279);
            const __m256d v285 = SWAP(v284);
            const __m256d v286 = _mm256_add_pd(v268, v280);
            _mm256_store_pd(work + 20, v286);
            const __m256d v287 = _mm256_sub_pd(v268, v280);
            _mm256_store_pd(work + 148, v287);
            const __m256d v288 = _mm256_fmadd_pd(v283, K0, v269);
            const __m256d v289 = _mm256_addsub_pd(v269, v283);
            _mm256_store_pd(work + 84, v288);
            _mm256_store_pd(work + 212, v289);
            const __m256d v290 = _mm256_fmadd_pd(v285, K0, v281);
            const __m256d v291 = _mm256_fmsub_pd(v285, K0, v281);
            const __m256d v292 = _mm256_fmadd_pd(v290, K1, v270);
            const __m256d v293 = _mm256_fnmadd_pd(v290, K1, v270);
            _mm256_store_pd(work + 52, v292);
            _mm256_store_pd(work + 180, v293);
            const __m256d v294 = _mm256_fmadd_pd(v291, K1, v271);
            const __m256d v295 = _mm256_fnmadd_pd(v291, K1, v271);
            _mm256_store_pd(work + 116, v294);
            _mm256_store_pd(work + 244, v295);
        }
#pragma GCC unroll 1
        for (int pair = 0; pair < 4; pair++) {
            double *to = out + 4 * pair;
            const double *work = w + 256 * pair;
            const __m256d v296 = _mm256_load_pd(work);
            const __m256d v297 = _mm256_load_pd(work + 16);
            const __m256d v298 = _mm256_add_pd(v296, v297);
            const __m256d v299 = _mm256_sub_pd(v296, v297);
            const __m256d v300 = _mm256_load_pd(work + 8);
            const __m256d v301 = _mm256_load_pd(work + 24);
            const __m256d v302 = _mm256_add_pd(v300, v301);
            const __m256d v303 = _mm256_sub_pd(v300, v301);
            const __m256d v304 = SWAP(v303);
            const __m256d v305 = _mm256_add_pd(v298, v302);
            const __m256d v306 = _mm256_sub_pd(v298, v302);
            const __m256d v307 = _mm256_fmadd_pd(v304, K0, v299);
            const __m256d v308 = _mm256_addsub_pd(v299, v304);
            const __m256d v309 = _mm256_load_pd(work + 4);
            const __m256d v310 = _mm256_load_pd(work + 28);
            const __m256d v311 = _mm256_add_pd(v309, v310);
            const __m256d v312 = _mm256_sub_pd(v309, v310);
            const __m256d v313 = _mm256_load_pd(work + 12);
            const __m256d v314 = _mm256_load_pd(work + 20);
            const __m256d v315 = _mm256_add_pd(v313, v314);
            const __m256d v316 = _mm256_sub_pd(v313, v314);
            const __m256d v317 = _mm256_add_pd(v311, v315);
            const __m256d v318 = _mm256_sub_pd(v311, v315);
            const __m256d v319 = _mm256_sub_pd(v312, v316);
            const __m256d v320 = SWAP(v319);
            const __m256d v321 = _mm256_add_pd(v312, v316);
            const __m256d v322 = SWAP(v321);
            const __m256d v323 = _mm256_add_pd(v305, v317);
            _mm256_storeu_pd(to, v323);
            const __m256d v324 = _mm256_sub_pd(v305, v317);
            _mm256_storeu_pd(to + 4096, v324);
            const __m256d v325 = _mm256_fmadd_pd(v320, K0, v306);
            const __m256d v326 = _mm256_addsub_pd(v306, v320);
            _mm256_storeu_pd(to + 2048, v325);
            _mm256_storeu_pd(to + 6144, v326);
            const __m256d v327 = _mm256_fmadd_pd(v322, K0, v318);
            const __m256d v328 = _mm256_fmsub_pd(v322, K0, v318);
            const __m256d v329 = _mm256_fmadd_pd(v327, K1, v307);
            const __m256d v330 = _mm256_fnmadd_pd(v327, K1, v307);
            _mm256_storeu_pd(to + 1024, v329);
            _mm256_storeu_pd(to + 5120, v330);
            const __m256d v331 = _mm256_fmadd_pd(v328, K1, v308);
            const __m256d v332 = _mm256_fnmadd_pd(v328, K1, v308);
            _mm256_storeu_pd(to + 3072, v331);
            _mm256_storeu_pd(to + 7168, v332);
        }
#pragma GCC unroll 1
        for (int pair = 0; pair < 4; pair++) {
            double *to = out + 4 * pair;
            const double *work = w + 256 * pair;
            const __m256d v334 = _mm256_load_pd(work + 48);
            const __m256d v335 = SWAP(v334);
            const __m256d v336 = _mm256_fmadd_pd(v335, K2, v334);
            const __m256d v333 = _mm256_load_pd(work + 32);
            const __m256d v337 = _mm256_fmadd_pd(v336, K3, v333);
            const __m256d v338 = _mm256_fnmadd_pd(v336, K3, v333);
            const __m256d v339 = _mm256_load_pd(work + 40);
            const __m256d v340 = _mm256_load_pd(work + 56);
            const __m256d v341 = _mm256_add_pd(v339, v340);
            const __m256d v342 = _mm256_sub_pd(v339, v340);
            const __m256d v343 = SWAP(v342);
            const __m256d v344 = _mm256_fmadd_pd(v343, K4, v341);
            const __m256d v345 = _mm256_fmsubadd_pd(v341, K5, v343);
            const __m256d v346 = _mm256_fmadd_pd(v344, K6, v337);
            const __m256d v347 = _mm256_fnmadd_pd(v344, K6, v337);
            const __m256d v348 = _mm256_fmadd_pd(v345, K6, v338);
            const __m256d v349 = _mm256_fnmadd_pd(v345, K6, v338);
            const __m256d v350 = _mm256_load_pd(work + 36);
            const __m256d v351 = _mm256_load_pd(work + 60);
            const __m256d v352 = _mm256_add_pd(v350, v351);
            const __m256d v353 = _mm256_sub_pd(v350, v351);
            const __m256d v354 = SWAP(v353);
            const __m256d v355 = _mm256_load_pd(work + 44);
            const __m256d v356 = _mm256_load_pd(work + 52);
            const __m256d v357 = _mm256_add_pd(v355, v356);
            const __m256d v358 = _mm256_sub_pd(v355, v356);
            const __m256d v359 = SWAP(v358);
            const __m256d v360 = _mm256_fmadd_pd(v354, K7, v352);
            const __m256d v361 = _mm256_fmsubadd_pd(v352, K8, v354);
            const __m256d v362 = _mm256_fmadd_pd(v359, K9, v357);
            const __m256d v363 = _mm256_fmsubadd_pd(v357, K10, v359);
            const __m256d v364 = _mm256_fmadd_pd(v362, K11, v360);
            const __m256d v365 = _mm256_fnmadd_pd(v362, K11, v360);
            const __m256d v366 = _mm256_fmadd_pd(v363, K11, v361);
            const __m256d v367 = _mm256_fnmadd_pd(v363, K11, v361);
            const __m256d v368 = _mm256_add_pd(v365, v366);
            const __m256d v369 = _mm256_sub_pd(v366, v365);
            const __m256d v370 = _mm256_fmadd_pd(v364, K12, v346);
            const __m256d v371 = _mm256_fnmadd_pd(v364, K12, v346);
            _mm256_storeu_pd(to + 128, v370);
            _mm256_storeu_pd(to + 4224, v371);
            const __m256d v372 = _mm256_fmadd_pd(v367, K12, v347);
            const __m256d v373 = _mm256_fnmadd_pd(v367, K12, v347);
            _mm256_storeu_pd(to + 2176, v372);
            _mm256_storeu_pd(to + 6272, v373);
            const __m256d v374 = _mm256_fmadd_pd(v368, K13, v348);
            const __m256d v375 = _mm256_fnmadd_pd(v368, K13, v348);
            _mm256_storeu_pd(to + 1152, v374);
            _mm256_storeu_pd(to + 5248, v375);
            const __m256d v376 = _mm256_fmadd_pd(v369, K13, v349);
            const __m256d v377 = _mm256_fnmadd_pd(v369, K13, v349);
            _mm256_storeu_pd(to + 3200, v376);
            _mm256_storeu_pd(to + 7296, v377);
        }
#pragma GCC unroll 1
        for (int pair = 0; pair < 4; pair++) {
            double *to = out + 4 * pair;
            const double *work = w + 256 * pair;
            const __m256d v379 = _mm256_load_pd(work + 80);
            const __m256d v380 = SWAP(v379);
            const __m256d v381 = _mm256_fmadd_pd(v380, K0, v379);
            const __m256d v378 = _mm256_load_pd(work + 64);
            const __m256d v382 = _mm256_fmadd_pd(v381, K1, v378);
            const __m256d v383 = _mm256_fnmadd_pd(v381, K1, v378);
            const __m256d v384 = _mm256_load_pd(work + 72);
            const __m256d v385 = _mm256_load_pd(work + 88);
            const __m256d v386 = _mm256_add_pd(v384, v385);
            const __m256d v387 = _mm256_sub_pd(v384, v385);
            const __m256d v388 = SWAP(v387);
            const __m256d v389 = _mm256_fmadd_pd(v388, K2, v386);
            const __m256d v390 = _mm256_fmsubadd_pd(v386, K14, v388);
            const __m256d v391 = _mm256_fmadd_pd(v389, K3, v382);
            const __m256d v392 = _mm256_fnmadd_pd(v389, K3, v382);
            const __m256d v393 = _mm256_fmadd_pd(v390, K3, v383);
            const __m256d v394 = _mm256_fnmadd_pd(v390, K3, v383);
            const __m256d v395 = _mm256_load_pd(work + 68);
            const __m256d v396 = _mm256_load_pd(work + 92);
            const __m256d v397 = _mm256_add_pd(v395, v396);
            const __m256d v398 = _mm256_sub_pd(v395, v396);
            const __m256d v399 = SWAP(v398);
            const __m256d v400 = _mm256_load_pd(work + 76);
            const __m256d v401 = _mm256_load_pd(work + 84);
            const __m256d v402 = _mm256_add_pd(v400, v401);
            const __m256d v403 = _mm256_sub_pd(v400, v401);
            const __m256d v404 = SWAP(v403);
            const __m256d v405 = _mm256_fmadd_pd(v399, K4, v397);
            const __m256d v406 = _mm256_fmsubadd_pd(v397, K5, v399);
            const __m256d v407 = _mm256_fmadd_pd(v404, K15, v402);
            const __m256d v408 = _mm256_fmsubadd_pd(v402, K16, v404);
            const __m256d v409 = _mm256_fmadd_pd(v407, K17, v405);
            const __m256d v410 = _mm256_fnmadd_pd(v407, K17, v405);
            const __m256d v411 = _mm256_fmadd_pd(v408, K17, v406);
            const __m256d v412 = _mm256_fnmadd_pd(v408, K17, v406);
            const __m256d v413 = _mm256_add_pd(v410, v411);
            const __m256d v414 = _mm256_sub_pd(v411, v410);
            const __m256d v415 = _mm256_fmadd_pd(v409, K6, v391);
            const __m256d v416 = _mm256_fnmadd_pd(v409, K6, v391);
            _mm256_storeu_pd(to + 256, v415);
            _mm256_storeu_pd(to + 4352, v416);
            const __m256d v417 = _mm256_fmadd_pd(v412, K6, v392);
            const __m256d v418 = _mm256_fnmadd_pd(v412, K6, v392);
            _mm256_storeu_pd(to + 2304, v417);
            _mm256_storeu_pd(to + 6400, v418);
            const __m256d v419 = _mm256_fmadd_pd(v413, K18, v393);
            const __m256d v420 = _mm256_fnmadd_pd(v413, K18, v393);
            _mm256_storeu_pd(to + 1280, v419);
            _mm256_storeu_pd(to + 5376, v420);
            const __m256d v421 = _mm256_fmadd_pd(v414, K18, v394);
            const __m256d v422 = _mm256_fnmadd_pd(v414, K18, v394);
            _mm256_storeu_pd(to + 3328, v421);
            _mm256_storeu_pd(to + 7424, v422);
        }
#pragma GCC unroll 1
        for (int pair = 0; pair < 4; pair++) {
            double *to = out + 4 * pair;
            const double *work = w + 256 * pair;
            const __m256d v424 = _mm256_load_pd(work + 112);
            const __m256d v425 = SWAP(v424);
            const __m256d v426 = _mm256_fmadd_pd(v425, K19, v424);
            const __m256d v423 = _mm256_load_pd(work + 96);
            const __m256d v427 = _mm256_fmadd_pd(v426, K20, v423);
            const __m256d v428 = _mm256_fnmadd_pd(v426, K20, v423);
            const __m256d v429 = _mm256_load_pd(work + 104);
            const __m256d v430 = _mm256_load_pd(work + 120);
            const __m256d v431 = _mm256_add_pd(v429, v430);
            const __m256d v432 = _mm256_sub_pd(v429, v430);
            const __m256d v433 = SWAP(v432);
            const __m256d v434 = _mm256_fmadd_pd(v433, K21, v431);
            const __m256d v435 = _mm256_fmsubadd_pd(v431, K22, v433);
            const __m256d v436 = _mm256_fmadd_pd(v434, K23, v427);
            const __m256d v437 = _mm256_fnmadd_pd(v434, K23, v427);
            const __m256d v438 = _mm256_fmadd_pd(v435, K23, v428);
            const __m256d v439 = _mm256_fnmadd_pd(v435, K23, v428);
            const __m256d v440 = _mm256_load_pd(work + 100);
            const __m256d v441 = _mm256_load_pd(work + 124);
            const __m256d v442 = _mm256_add_pd(v440, v441);
            const __m256d v443 = _mm256_sub_pd(v440, v441);
            const __m256d v444 = SWAP(v443);
            const __m256d v445 = _mm256_load_pd(work + 108);
            const __m256d v446 = _mm256_load_pd(work + 116);
            const __m256d v447 = _mm256_add_pd(v445, v446);
            const __m256d v448 = _mm256_sub_pd(v445, v446);
            const __m256d v449 = SWAP(v448);
            const __m256d v450 = _mm256_fmadd_pd(v444, K9, v442);
            const __m256d v451 = _mm256_fmsubadd_pd(v442, K10, v444);
            const __m256d v452 = _mm256_fmadd_pd(v449, K24, v447);
            const __m256d v453 = _mm256_fmsubadd_pd(v447, K25, v449);
            const __m256d v454 = _mm256_fmadd_pd(v452, K26, v450);
            const __m256d v455 = _mm256_fnmadd_pd(v452, K26, v450);
            const __m256d v456 = _mm256_fmadd_pd(v453, K26, v451);
            const __m256d v457 = _mm256_fnmadd_pd(v453, K26, v451);
            const __m256d v458 = _mm256_add_pd(v455, v456);
            const __m256d v459 = _mm256_sub_pd(v456, v455);
            const __m256d v460 = _mm256_fmadd_pd(v454, K27, v436);
            const __m256d v461 = _mm256_fnmadd_pd(v454, K27, v436);
            _mm256_storeu_pd(to + 384, v460);
            _mm256_storeu_pd(to + 4480, v461);
            const __m256d v462 = _mm256_fmadd_pd(v457, K27, v437);
            const __m256d v463 = _mm256_fnmadd_pd(v457, K27, v437);
            _mm256_storeu_pd(to + 2432, v462);
            _mm256_storeu_pd(to + 6528, v463);
            const __m256d v464 = _mm256_fmadd_pd(v458, K28, v438);
            const __m256d v465 = _mm256_fnmadd_pd(v458, K28, v438);
            _mm256_storeu_pd(to + 1408, v464);
            _mm256_storeu_pd(to + 5504, v465);
            const __m256d v466 = _mm256_fmadd_pd(v459, K28, v439);
            const __m256d v467 = _mm256_fnmadd_pd(v459, K28, v439);
            _mm256_storeu_pd(to + 3456, v466);
            _mm256_storeu_pd(to + 7552, v467);
        }
#pragma GCC unroll 1
        for (int pair = 0; pair < 4; pair++) {
            double *to = out + 4 * pair;
            const double *work = w + 256 * pair;
            const __m256d v469 = _mm256_load_pd(work + 144);
            const __m256d v470 = SWAP(v469);
            const __m256d v468 = _mm256_load_pd(work + 128);
            const __m256d v471 = _mm256_fmadd_pd(v470, K0, v468);
            const __m256d v472 = _mm256_addsub_pd(v468, v470);
            const __m256d v473 = _mm256_load_pd(work + 136);
            const __m256d v474 = _mm256_load_pd(work + 152);
            const __m256d v475 = _mm256_add_pd(v473, v474);
            const __m256d v476 = _mm256_sub_pd(v473, v474);
            const __m256d v477 = SWAP(v476);
            const __m256d v478 = _mm256_fmadd_pd(v477, K0, v475);
            const __m256d v479 = _mm256_fmsubadd_pd(v475, K29, v477);
            const __m256d v480 = _mm256_fmadd_pd(v478, K1, v471);
            const __m256d v481 = _mm256_fnmadd_pd(v478, K1, v471);
            const __m256d v482 = _mm256_fmadd_pd(v479, K1, v472);
            const __m256d v483 = _mm256_fnmadd_pd(v479, K1, v472);
            const __m256d v484 = _mm256_load_pd(work + 132);
            const __m256d v485 = _mm256_load_pd(work + 156);
            const __m256d v486 = _mm256_add_pd(v484, v485);
            const __m256d v487 = _mm256_sub_pd(v484, v485);
            const __m256d v488 = SWAP(v487);
            const __m256d v489 = _mm256_load_pd(work + 140);
            const __m256d v490 = _mm256_load_pd(work + 148);
            const __m256d v491 = _mm256_add_pd(v489, v490);
            const __m256d v492 = _mm256_sub_pd(v489, v490);
            const __m256d v493 = SWAP(v492);
            const __m256d v494 = _mm256_fmadd_pd(v488, K2, v486);
            const __m256d v495 = _mm256_fmsubadd_pd(v486, K14, v488);
            const __m256d v496 = _mm256_fmadd_pd(v493, K30, v491);
            const __m256d v497 = _mm256_fmsubadd_pd(v491, K31, v493);
            const __m256d v498 = _mm256_fmadd_pd(v496, K32, v494);
            const __m256d v499 = _mm256_fnmadd_pd(v496, K32, v494);
            const __m256d v500 = _mm256_fmadd_pd(v497, K32, v495);
            const __m256d v501 = _mm256_fnmadd_pd(v497, K32, v495);
            const __m256d v502 = _mm256_add_pd(v499, v500);
            const __m256d v503 = _mm256_sub_pd(v500, v499);
            const __m256d v504 = _mm256_fmadd_pd(v498, K3, v480);
            const __m256d v505 = _mm256_fnmadd_pd(v498, K3, v480);
            _mm256_storeu_pd(to + 512, v504);
            _mm256_storeu_pd(to + 4608, v505);
            const __m256d v506 = _mm256_fmadd_pd(v501, K3, v481);
            const __m256d v507 = _mm256_fnmadd_pd(v501, K3, v481);
            _mm256_storeu_pd(to + 2560, v506);
            _mm256_storeu_pd(to + 6656, v507);
            const __m256d v508 = _mm256_fmadd_pd(v502, K33, v482);
            const __m256d v509 = _mm256_fnmadd_pd(v502, K33, v482);
            _mm256_storeu_pd(to + 1536, v508);
            _mm256_storeu_pd(to + 5632, v509);
            const __m256d v510 = _mm256_fmadd_pd(v503, K33, v483);
            const __m256d v511 = _mm256_fnmadd_pd(v503, K33, v483);
            _mm256_storeu_pd(to + 3584, v510);
            _mm256_storeu_pd(to + 7680, v511);
        }
#pragma GCC unroll 1
        for (int pair = 0; pair < 4; pair++) {
            double *to = out + 4 * pair;
            const double *work = w + 256 * pair;
            const __m256d v513 = _mm256_load_pd(work + 176);
            const __m256d v514 = SWAP(v513);
            const __m256d v515 = _mm256_fmadd_pd(v514, K34, v513);
            const __m256d v512 = _mm256_load_pd(work + 160);
            const __m256d v516 = _mm256_fmadd_pd(v515, K35, v512);
            const __m256d v517 = _mm256_fnmadd_pd(v515, K35, v512);
            const __m256d v518 = _mm256_load_pd(work + 168);
            const __m256d v519 = _mm256_load_pd(work + 184);
            const __m256d v520 = _mm256_add_pd(v518, v519);
            const __m256d v521 = _mm256_sub_pd(v518, v519);
            const __m256d v522 = SWAP(v521);
            const __m256d v523 = _mm256_fmadd_pd(v522, K36, v520);
            const __m256d v524 = _mm256_fmsubadd_pd(v520, K37, v522);
            const __m256d v525 = _mm256_fmadd_pd(v523, K38, v516);
            const __m256d v526 = _mm256_fnmadd_pd(v523, K38, v516);
            const __m256d v527 = _mm256_fmadd_pd(v524, K38, v517);
            const __m256d v528 = _mm256_fnmadd_pd(v524, K38, v517);
            const __m256d v529 = _mm256_load_pd(work + 164);
            const __m256d v530 = _mm256_load_pd(work + 188);
            const __m256d v531 = _mm256_add_pd(v529, v530);
            const __m256d v532 = _mm256_sub_pd(v529, v530);
            const __m256d v533 = SWAP(v532);
            const __m256d v534 = _mm256_load_pd(work + 172);
            const __m256d v535 = _mm256_load_pd(work + 180);
            const __m256d v536 = _mm256_add_pd(v534, v535);
            const __m256d v537 = _mm256_sub_pd(v534, v535);
            const __m256d v538 = SWAP(v537);
            const __m256d v539 = _mm256_fmadd_pd(v533, K39, v531);
            const __m256d v540 = _mm256_fmsubadd_pd(v531, K40, v533);
            const __m256d v541 = _mm256_fmadd_pd(v538, K41, v536);
            const __m256d v542 = _mm256_fmsubadd_pd(v536, K42, v538);
            const __m256d v543 = _mm256_fmadd_pd(v541, K43, v539);
            const __m256d v544 = _mm256_fnmadd_pd(v541, K43, v539);
            const __m256d v545 = _mm256_fmadd_pd(v542, K43, v540);
            const __m256d v546 = _mm256_fnmadd_pd(v542, K43, v540);
            const __m256d v547 = _mm256_add_pd(v544, v545);
            const __m256d v548 = _mm256_sub_pd(v545, v544);
            const __m256d v549 = _mm256_fmadd_pd(v543, K44, v525);
            const __m256d v550 = _mm256_fnmadd_pd(v543, K44, v525);
            _mm256_storeu_pd(to + 640, v549);
            _mm256_storeu_pd(to + 4736, v550);
            const __m256d v551 = _mm256_fmadd_pd(v546, K44, v526);
            const __m256d v552 = _mm256_fnmadd_pd(v546, K44, v526);
            _mm256_storeu_pd(to + 2688, v551);
            _mm256_storeu_pd(to + 6784, v552);
            const __m256d v553 = _mm256_fmadd_pd(v547, K45, v527);
            const __m256d v554 = _mm256_fnmadd_pd(v547, K45, v527);
            _mm256_storeu_pd(to + 1664, v553);
            _mm256_storeu_pd(to + 5760, v554);
            const __m256d v555 = _mm256_fmadd_pd(v548, K45, v528);
            const __m256d v556 = _mm256_fnmadd_pd(v548, K45, v528);
            _mm256_storeu_pd(to + 3712, v555);
            _mm256_storeu_pd(to + 7808, v556);
        }
#pragma GCC unroll 1
        for (int pair = 0; pair < 4; pair++) {
            double *to = out + 4 * pair;
            const double *work = w + 256 * pair;
            const __m256d v558 = _mm256_load_pd(work + 208);
            const __m256d v559 = SWAP(v558);
            const __m256d v560 = _mm256_fmadd_pd(v559, K46, v558);
            const __m256d v557 = _mm256_load_pd(work + 192);
            const __m256d v561 = _mm256_fmadd_pd(v560, K47, v557);
            const __m256d v562 = _mm256_fnmadd_pd(v560, K47, v557);
            const __m256d v563 = _mm256_load_pd(work + 200);
            const __m256d v564 = _mm256_load_pd(work + 216);
            const __m256d v565 = _mm256_add_pd(v563, v564);
            const __m256d v566 = _mm256_sub_pd(v563, v564);
            const __m256d v567 = SWAP(v566);
            const __m256d v568 = _mm256_fmadd_pd(v567, K19, v565);
            const __m256d v569 = _mm256_fmsubadd_pd(v565, K48, v567);
            const __m256d v570 = _mm256_fmadd_pd(v568, K20, v561);
            const __m256d v571 = _mm256_fnmadd_pd(v568, K20, v561);
            const __m256d v572 = _mm256_fmadd_pd(v569, K20, v562);
            const __m256d v573 = _mm256_fnmadd_pd(v569, K20, v562);
            const __m256d v574 = _mm256_load_pd(work + 196);
            const __m256d v575 = _mm256_load_pd(work + 220);
            const __m256d v576 = _mm256_add_pd(v574, v575);
            const __m256d v577 = _mm256_sub_pd(v574, v575);
            const __m256d v578 = SWAP(v577);
            const __m256d v579 = _mm256_load_pd(work + 204);
            const __m256d v580 = _mm256_load_pd(work + 212);
            const __m256d v581 = _mm256_add_pd(v579, v580);
            const __m256d v582 = _mm256_sub_pd(v579, v580);
            const __m256d v583 = SWAP(v582);
            const __m256d v584 = _mm256_fmadd_pd(v578, K21, v576);
            const __m256d v585 = _mm256_fmsubadd_pd(v576, K22, v578);
            const __m256d v586 = _mm256_fmadd_pd(v583, K49, v581);
            const __m256d v587 = _mm256_fmsubadd_pd(v581, K50, v583);
            const __m256d v588 = _mm256_fmadd_pd(v586, K51, v584);
            const __m256d v589 = _mm256_fnmadd_pd(v586, K51, v584);
            const __m256d v590 = _mm256_fmadd_pd(v587, K51, v585);
            const __m256d v591 = _mm256_fnmadd_pd(v587, K51, v585);
            const __m256d v592 = _mm256_add_pd(v589, v590);
            const __m256d v593 = _mm256_sub_pd(v590, v589);
            const __m256d v594 = _mm256_fmadd_pd(v588, K23, v570);
            const __m256d v595 = _mm256_fnmadd_pd(v588, K23, v570);
            _mm256_storeu_pd(to + 768, v594);
            _mm256_storeu_pd(to + 4864, v595);
            const __m256d v596 = _mm256_fmadd_pd(v591, K23, v571);
            const __m256d v597 = _mm256_fnmadd_pd(v591, K23, v571);
            _mm256_storeu_pd(to + 2816, v596);
            _mm256_storeu_pd(to + 6912, v597);
            const __m256d v598 = _mm256_fmadd_pd(v592, K52, v572);
            const __m256d v599 = _mm256_fnmadd_pd(v592, K52, v572);
            _mm256_storeu_pd(to + 1792, v598);
            _mm256_storeu_pd(to + 5888, v599);
            const __m256d v600 = _mm256_fmadd_pd(v593, K52, v573);
            const __m256d v601 = _mm256_fnmadd_pd(v593, K52, v573);
            _mm256_storeu_pd(to + 3840, v600);
            _mm256_storeu_pd(to + 7936, v601);
        }
#pragma GCC unroll 1
        for (int pair = 0; pair < 4; pair++) {
            double *to = out + 4 * pair;
            const double *work = w + 256 * pair;
            const __m256d v603 = _mm256_load_pd(work + 240);
            const __m256d v604 = SWAP(v603);
            const __m256d v605 = _mm256_fmadd_pd(v604, K53, v603);
            const __m256d v602 = _mm256_load_pd(work + 224);
            const __m256d v606 = _mm256_fmadd_pd(v605, K54, v602);
            const __m256d v607 = _mm256_fnmadd_pd(v605, K54, v602);
            const __m256d v608 = _mm256_load_pd(work + 232);
            const __m256d v609 = _mm256_load_pd(work + 248);
            const __m256d v610 = _mm256_add_pd(v608, v609);
            const __m256d v611 = _mm256_sub_pd(v608, v609);
            const __m256d v612 = SWAP(v611);
            const __m256d v613 = _mm256_fmadd_pd(v612, K55, v610);
            const __m256d v614 = _mm256_fmsubadd_pd(v610, K56, v612);
            const __m256d v615 = _mm256_fmadd_pd(v613, K57, v606);
            const __m256d v616 = _mm256_fnmadd_pd(v613, K57, v606);
            const __m256d v617 = _mm256_fmadd_pd(v614, K57, v607);
            const __m256d v618 = _mm256_fnmadd_pd(v614, K57, v607);
            const __m256d v619 = _mm256_load_pd(work + 228);
            const __m256d v620 = _mm256_load_pd(work + 252);
            const __m256d v621 = _mm256_add_pd(v619, v620);
            const __m256d v622 = _mm256_sub_pd(v619, v620);
            const __m256d v623 = SWAP(v622);
            const __m256d v624 = _mm256_load_pd(work + 236);
            const __m256d v625 = _mm256_load_pd(work + 244);
            const __m256d v626 = _mm256_add_pd(v624, v625);
            const __m256d v627 = _mm256_sub_pd(v624, v625);
            const __m256d v628 = SWAP(v627);
            const __m256d v629 = _mm256_fmadd_pd(v623, K58, v621);
            const __m256d v630 = _mm256_fmsubadd_pd(v621, K59, v623);
            const __m256d v631 = _mm256_fmadd_pd(v628, K60, v626);
            const __m256d v632 = _mm256_fmsubadd_pd(v626, K61, v628);
            const __m256d v633 = _mm256_fmadd_pd(v631, K62, v629);
            const __m256d v634 = _mm256_fnmadd_pd(v631, K62, v629);
            const __m256d v635 = _mm256_fmadd_pd(v632, K62, v630);
            const __m256d v636 = _mm256_fnmadd_pd(v632, K62, v630);
            const __m256d v637 = _mm256_add_pd(v634, v635);
            const __m256d v638 = _mm256_sub_pd(v635, v634);
            const __m256d v639 = _mm256_fmadd_pd(v633, K63, v615);
            const __m256d v640 = _mm256_fnmadd_pd(v633, K63, v615);
            _mm256_storeu_pd(to + 896, v639);
            _mm256_storeu_pd(to + 4992, v640);
            const __m256d v641 = _mm256_fmadd_pd(v636, K63, v616);
            const __m256d v642 = _mm256_fnmadd_pd(v636, K63, v616);
            _mm256_storeu_pd(to + 2944, v641);
            _mm256_storeu_pd(to + 7040, v642);
            const __m256d v643 = _mm256_fmadd_pd(v637, K64, v617);
            const __m256d v644 = _mm256_fnmadd_pd(v637, K64, v617);
            _mm256_storeu_pd(to + 1920, v643);
            _mm256_storeu_pd(to + 6016, v644);
            const __m256d v645 = _mm256_fmadd_pd(v638, K64, v618);
            const __m256d v646 = _mm256_fnmadd_pd(v638, K64, v618);
            _mm256_storeu_pd(to + 3968, v645);
            _mm256_storeu_pd(to + 8064, v646);
        }
    }
}
