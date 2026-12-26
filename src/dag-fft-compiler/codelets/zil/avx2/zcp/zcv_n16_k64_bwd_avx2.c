/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* zcv_n16_k64_bwd_avx2 - transforms of 16 points, 64 of them side by side.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   64 transforms stand side by side: x[j] of transform v is the value 64 j + v of in. out
 *   receives in the same arrangement the sum over j of x[j] exp(+2*pi*i*j*k/16), k = 0 .. 15: the
 *   backward DFT in natural order, without a factor.
 *   The call does the transforms 0 .. 2 pairs - 1 from the pointers on: pairs is 32 for all of
 *   them, and a part of the batch is done with in and out moved to its first transform.
 *   All values are complex numbers, the real part first. out may be in, but must not overlap it
 *   in another way. No array has to be aligned.
 *   A vector holds one element of two neighbouring transforms, so its two lanes have the same
 *   twiddle.
 *
 * Figures, one turn of the loop: 2 transforms
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             74: 44 add/sub, 0 mul, 30 fused multiply-add, 0 sign flips
 *   shuffles               7
 *   loads / stores         16 / 16
 *   values alive at once   17 at most, in the order written
 *   stack, GCC 16.2 -O3    3 stores, 3 reads (whole function, widest registers)
 *
 * Made by
 *   emit_zcp.exe --isa avx2 --kernel zcv_n16_k64_bwd_avx2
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
static const __m256d K3 = { -1.0, -1.0, -1.0, -1.0 };
static const __m256d K4 = { -0.41421356237309503, 0.41421356237309503, -0.41421356237309503, 0.41421356237309503 };
static const __m256d K5 = { -0.41421356237309503, -0.41421356237309503, -0.41421356237309503, -0.41421356237309503 };
static const __m256d K6 = { -2.4142135623730954, 2.4142135623730954, -2.4142135623730954, 2.4142135623730954 };
static const __m256d K7 = { -2.4142135623730954, -2.4142135623730954, -2.4142135623730954, -2.4142135623730954 };
static const __m256d K8 = { 0.41421356237309503, 0.41421356237309503, 0.41421356237309503, 0.41421356237309503 };
static const __m256d K9 = { 0.9238795325112867, 0.9238795325112867, 0.9238795325112867, 0.9238795325112867 };
static const __m256d K10 = { 0.6532814824381883, 0.6532814824381883, 0.6532814824381883, 0.6532814824381883 };

void zcv_n16_k64_bwd_avx2(const double *in, double *out, int pairs)
{
#pragma GCC unroll 1
    for (; pairs > 0; pairs--, in += 4, out += 4) {
        const __m256d v0 = _mm256_loadu_pd(in);
        const __m256d v1 = _mm256_loadu_pd(in + 1024);
        const __m256d v2 = _mm256_add_pd(v0, v1);
        const __m256d v3 = _mm256_sub_pd(v0, v1);
        const __m256d v4 = _mm256_loadu_pd(in + 512);
        const __m256d v5 = _mm256_loadu_pd(in + 1536);
        const __m256d v6 = _mm256_add_pd(v4, v5);
        const __m256d v7 = _mm256_sub_pd(v4, v5);
        const __m256d v8 = _mm256_loadu_pd(in + 128);
        const __m256d v9 = _mm256_loadu_pd(in + 1152);
        const __m256d v10 = _mm256_add_pd(v8, v9);
        const __m256d v11 = _mm256_sub_pd(v8, v9);
        const __m256d v13 = _mm256_loadu_pd(in + 896);
        const __m256d v12 = _mm256_loadu_pd(in + 1920);
        const __m256d v14 = _mm256_add_pd(v13, v12);
        const __m256d v15 = _mm256_sub_pd(v12, v13);
        const __m256d v16 = _mm256_loadu_pd(in + 256);
        const __m256d v17 = _mm256_loadu_pd(in + 1280);
        const __m256d v18 = _mm256_add_pd(v16, v17);
        const __m256d v19 = _mm256_sub_pd(v16, v17);
        const __m256d v21 = _mm256_loadu_pd(in + 768);
        const __m256d v20 = _mm256_loadu_pd(in + 1792);
        const __m256d v22 = _mm256_add_pd(v21, v20);
        const __m256d v23 = _mm256_sub_pd(v20, v21);
        const __m256d v24 = _mm256_loadu_pd(in + 384);
        const __m256d v25 = _mm256_loadu_pd(in + 1408);
        const __m256d v26 = _mm256_add_pd(v24, v25);
        const __m256d v27 = _mm256_sub_pd(v24, v25);
        const __m256d v29 = _mm256_loadu_pd(in + 640);
        const __m256d v28 = _mm256_loadu_pd(in + 1664);
        const __m256d v30 = _mm256_add_pd(v29, v28);
        const __m256d v31 = _mm256_sub_pd(v28, v29);
        const __m256d v32 = _mm256_add_pd(v2, v6);
        const __m256d v33 = _mm256_sub_pd(v2, v6);
        const __m256d v34 = _mm256_add_pd(v18, v22);
        const __m256d v35 = _mm256_sub_pd(v18, v22);
        const __m256d v36 = SWAP(v35);
        const __m256d v37 = _mm256_add_pd(v32, v34);
        const __m256d v38 = _mm256_sub_pd(v32, v34);
        const __m256d v39 = _mm256_addsub_pd(v33, v36);
        const __m256d v40 = _mm256_fmadd_pd(v36, K0, v33);
        const __m256d v41 = _mm256_add_pd(v10, v14);
        const __m256d v42 = _mm256_sub_pd(v10, v14);
        const __m256d v43 = _mm256_add_pd(v26, v30);
        const __m256d v44 = _mm256_sub_pd(v26, v30);
        const __m256d v45 = _mm256_add_pd(v41, v43);
        const __m256d v46 = _mm256_sub_pd(v41, v43);
        const __m256d v47 = _mm256_sub_pd(v42, v44);
        const __m256d v48 = SWAP(v47);
        const __m256d v49 = _mm256_add_pd(v42, v44);
        const __m256d v50 = SWAP(v49);
        const __m256d v51 = _mm256_add_pd(v37, v45);
        _mm256_storeu_pd(out, v51);
        const __m256d v52 = _mm256_sub_pd(v37, v45);
        _mm256_storeu_pd(out + 1024, v52);
        const __m256d v53 = _mm256_addsub_pd(v38, v48);
        const __m256d v54 = _mm256_fmadd_pd(v48, K0, v38);
        _mm256_storeu_pd(out + 512, v53);
        _mm256_storeu_pd(out + 1536, v54);
        const __m256d v55 = _mm256_addsub_pd(v46, v50);
        const __m256d v56 = _mm256_fmsub_pd(v50, K1, v46);
        const __m256d v57 = _mm256_fmadd_pd(v55, K2, v39);
        const __m256d v58 = _mm256_fnmadd_pd(v55, K2, v39);
        _mm256_storeu_pd(out + 256, v57);
        _mm256_storeu_pd(out + 1280, v58);
        const __m256d v59 = _mm256_fmadd_pd(v56, K2, v40);
        const __m256d v60 = _mm256_fnmadd_pd(v56, K2, v40);
        _mm256_storeu_pd(out + 768, v59);
        _mm256_storeu_pd(out + 1792, v60);
        const __m256d v61 = SWAP(v7);
        const __m256d v62 = _mm256_addsub_pd(v3, v61);
        const __m256d v63 = _mm256_fmadd_pd(v61, K0, v3);
        const __m256d v64 = _mm256_add_pd(v19, v23);
        const __m256d v65 = _mm256_sub_pd(v19, v23);
        const __m256d v66 = SWAP(v65);
        const __m256d v67 = _mm256_fmadd_pd(v66, K1, v64);
        const __m256d v68 = _mm256_fmaddsub_pd(v64, K3, v66);
        const __m256d v69 = _mm256_fmadd_pd(v67, K2, v62);
        const __m256d v70 = _mm256_fnmadd_pd(v67, K2, v62);
        const __m256d v71 = _mm256_fmadd_pd(v68, K2, v63);
        const __m256d v72 = _mm256_fnmadd_pd(v68, K2, v63);
        const __m256d v73 = _mm256_add_pd(v11, v15);
        const __m256d v74 = _mm256_sub_pd(v11, v15);
        const __m256d v75 = SWAP(v74);
        const __m256d v76 = _mm256_add_pd(v27, v31);
        const __m256d v77 = _mm256_sub_pd(v27, v31);
        const __m256d v78 = SWAP(v77);
        const __m256d v79 = _mm256_fmadd_pd(v75, K4, v73);
        const __m256d v80 = _mm256_fmaddsub_pd(v73, K5, v75);
        const __m256d v81 = _mm256_fmadd_pd(v78, K6, v76);
        const __m256d v82 = _mm256_fmaddsub_pd(v76, K7, v78);
        const __m256d v83 = _mm256_fmadd_pd(v81, K8, v79);
        const __m256d v84 = _mm256_fnmadd_pd(v81, K8, v79);
        const __m256d v85 = _mm256_fmadd_pd(v82, K8, v80);
        const __m256d v86 = _mm256_fnmadd_pd(v82, K8, v80);
        const __m256d v87 = _mm256_add_pd(v84, v85);
        const __m256d v88 = _mm256_sub_pd(v85, v84);
        const __m256d v89 = _mm256_fmadd_pd(v83, K9, v69);
        const __m256d v90 = _mm256_fnmadd_pd(v83, K9, v69);
        _mm256_storeu_pd(out + 128, v89);
        _mm256_storeu_pd(out + 1152, v90);
        const __m256d v91 = _mm256_fmadd_pd(v86, K9, v70);
        const __m256d v92 = _mm256_fnmadd_pd(v86, K9, v70);
        _mm256_storeu_pd(out + 640, v91);
        _mm256_storeu_pd(out + 1664, v92);
        const __m256d v93 = _mm256_fmadd_pd(v87, K10, v71);
        const __m256d v94 = _mm256_fnmadd_pd(v87, K10, v71);
        _mm256_storeu_pd(out + 384, v93);
        _mm256_storeu_pd(out + 1408, v94);
        const __m256d v95 = _mm256_fmadd_pd(v88, K10, v72);
        const __m256d v96 = _mm256_fnmadd_pd(v88, K10, v72);
        _mm256_storeu_pd(out + 896, v95);
        _mm256_storeu_pd(out + 1920, v96);
    }
}
