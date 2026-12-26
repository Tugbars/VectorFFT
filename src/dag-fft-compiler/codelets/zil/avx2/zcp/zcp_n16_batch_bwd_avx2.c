/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* zcp_n16_batch_bwd_avx2 - transforms of 16 points, one after another in the memory.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   in holds K transforms of 16 values x[j], one transform after another, and out receives in the
 *   same places the sum over j of x[j] exp(+2*pi*i*j*k/16), k = 0 .. 15: the backward DFT in
 *   natural order, without a factor. K may be 0.
 *   All values are complex numbers, the real part first. out may be in, but must not overlap it
 *   in another way. No array has to be aligned.
 *   A vector holds two neighbouring outputs, k and k + 1. The first butterflies take the sum of
 *   two elements into the low lane and their difference into the high one, so no value has to
 *   cross from lane to lane.
 *
 * Figures, one turn of the loop: 1 transform
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             41: 10 add/sub, 0 mul, 30 fused multiply-add, 1 sign flip
 *   shuffles               4
 *   loads / stores         0 / 8, and 16 broadcasts of 16 bytes
 *   values alive at once   9 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   emit_zcp.exe --isa avx2 --kernel zcp_n16_batch_bwd_avx2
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
static const __m256d K1 = { 0.0, 0.0, -0.0, 0.0 };
static const __m256d K2 = { 0.0, 0.0, -1.0, 1.0 };
static const __m256d K3 = { 0.0, 0.0, -1.0, -1.0 };
static const __m256d K4 = { 1.0, 1.0, 0.7071067811865476, 0.7071067811865476 };
static const __m256d K5 = { 0.0, 0.0, -0.41421356237309503, 0.41421356237309503 };
static const __m256d K6 = { 0.0, 0.0, -0.41421356237309503, -0.41421356237309503 };
static const __m256d K7 = { 0.0, 0.0, -2.4142135623730954, 2.4142135623730954 };
static const __m256d K8 = { 0.0, 0.0, -2.4142135623730954, -2.4142135623730954 };
static const __m256d K9 = { 1.0, 1.0, 0.41421356237309503, 0.41421356237309503 };
static const __m256d K10 = { 1.0, 1.0, 0.9238795325112867, 0.9238795325112867 };
static const __m256d K11 = { 0.7071067811865476, 0.7071067811865476, 0.6532814824381883, 0.6532814824381883 };

void zcp_n16_batch_bwd_avx2(const double *in, double *out, size_t K)
{
    for (; K; K--, in += 32, out += 32) {
        const __m256d v0 = _mm256_broadcast_pd((const __m128d *)(in + 16));
        const __m256d v1 = _mm256_broadcast_pd((const __m128d *)in);
        const __m256d v2 = _mm256_fmadd_pd(v0, K0, v1);
        const __m256d v3 = _mm256_broadcast_pd((const __m128d *)(in + 24));
        const __m256d v4 = _mm256_broadcast_pd((const __m128d *)(in + 8));
        const __m256d v5 = _mm256_fmadd_pd(v3, K0, v4);
        const __m256d v6 = SHUF(v5, v5, 6);
        const __m256d v7 = _mm256_xor_pd(v6, K1);
        const __m256d v8 = _mm256_add_pd(v2, v7);
        const __m256d v9 = _mm256_sub_pd(v2, v7);
        const __m256d v10 = _mm256_broadcast_pd((const __m128d *)(in + 20));
        const __m256d v11 = _mm256_broadcast_pd((const __m128d *)(in + 4));
        const __m256d v12 = _mm256_fmadd_pd(v10, K0, v11);
        const __m256d v13 = _mm256_broadcast_pd((const __m128d *)(in + 12));
        const __m256d v14 = _mm256_broadcast_pd((const __m128d *)(in + 28));
        const __m256d v15 = _mm256_fmadd_pd(v13, K0, v14);
        const __m256d v16 = _mm256_add_pd(v12, v15);
        const __m256d v17 = _mm256_sub_pd(v12, v15);
        const __m256d v18 = SWAP(v17);
        const __m256d v19 = _mm256_fmadd_pd(v18, K2, v16);
        const __m256d v20 = _mm256_fmaddsub_pd(v16, K3, v18);
        const __m256d v21 = _mm256_fmadd_pd(v19, K4, v8);
        const __m256d v22 = _mm256_fnmadd_pd(v19, K4, v8);
        const __m256d v23 = _mm256_fmadd_pd(v20, K4, v9);
        const __m256d v24 = _mm256_fnmadd_pd(v20, K4, v9);
        const __m256d v25 = _mm256_broadcast_pd((const __m128d *)(in + 18));
        const __m256d v26 = _mm256_broadcast_pd((const __m128d *)(in + 2));
        const __m256d v27 = _mm256_fmadd_pd(v25, K0, v26);
        const __m256d v28 = _mm256_broadcast_pd((const __m128d *)(in + 14));
        const __m256d v29 = _mm256_broadcast_pd((const __m128d *)(in + 30));
        const __m256d v30 = _mm256_fmadd_pd(v28, K0, v29);
        const __m256d v31 = _mm256_add_pd(v27, v30);
        const __m256d v32 = _mm256_sub_pd(v27, v30);
        const __m256d v33 = SWAP(v32);
        const __m256d v34 = _mm256_broadcast_pd((const __m128d *)(in + 22));
        const __m256d v35 = _mm256_broadcast_pd((const __m128d *)(in + 6));
        const __m256d v36 = _mm256_fmadd_pd(v34, K0, v35);
        const __m256d v37 = _mm256_broadcast_pd((const __m128d *)(in + 10));
        const __m256d v38 = _mm256_broadcast_pd((const __m128d *)(in + 26));
        const __m256d v39 = _mm256_fmadd_pd(v37, K0, v38);
        const __m256d v40 = _mm256_add_pd(v36, v39);
        const __m256d v41 = _mm256_sub_pd(v36, v39);
        const __m256d v42 = SWAP(v41);
        const __m256d v43 = _mm256_fmadd_pd(v33, K5, v31);
        const __m256d v44 = _mm256_fmaddsub_pd(v31, K6, v33);
        const __m256d v45 = _mm256_fmadd_pd(v42, K7, v40);
        const __m256d v46 = _mm256_fmaddsub_pd(v40, K8, v42);
        const __m256d v47 = _mm256_fmadd_pd(v45, K9, v43);
        const __m256d v48 = _mm256_fnmadd_pd(v45, K9, v43);
        const __m256d v49 = _mm256_fmadd_pd(v46, K9, v44);
        const __m256d v50 = _mm256_fnmadd_pd(v46, K9, v44);
        const __m256d v51 = _mm256_add_pd(v48, v49);
        const __m256d v52 = _mm256_sub_pd(v49, v48);
        const __m256d v53 = _mm256_fmadd_pd(v47, K10, v21);
        const __m256d v54 = _mm256_fnmadd_pd(v47, K10, v21);
        _mm256_storeu_pd(out, v53);
        _mm256_storeu_pd(out + 16, v54);
        const __m256d v55 = _mm256_fmadd_pd(v50, K10, v22);
        const __m256d v56 = _mm256_fnmadd_pd(v50, K10, v22);
        _mm256_storeu_pd(out + 8, v55);
        _mm256_storeu_pd(out + 24, v56);
        const __m256d v57 = _mm256_fmadd_pd(v51, K11, v23);
        const __m256d v58 = _mm256_fnmadd_pd(v51, K11, v23);
        _mm256_storeu_pd(out + 4, v57);
        _mm256_storeu_pd(out + 20, v58);
        const __m256d v59 = _mm256_fmadd_pd(v52, K11, v24);
        const __m256d v60 = _mm256_fnmadd_pd(v52, K11, v24);
        _mm256_storeu_pd(out + 12, v59);
        _mm256_storeu_pd(out + 28, v60);
    }
}
