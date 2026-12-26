/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* zcv_n8_k64_bwd_avx2 - transforms of 8 points, 64 of them side by side.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   64 transforms stand side by side: x[j] of transform v is the value 64 j + v of in. out
 *   receives in the same arrangement the sum over j of x[j] exp(+2*pi*i*j*k/8), k = 0 .. 7: the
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
 *   arithmetic             26: 19 add/sub, 0 mul, 7 fused multiply-add, 0 sign flips
 *   shuffles               3
 *   loads / stores         8 / 8
 *   values alive at once   9 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   emit_zcp.exe --isa avx2 --kernel zcv_n8_k64_bwd_avx2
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

void zcv_n8_k64_bwd_avx2(const double *in, double *out, int pairs)
{
#pragma GCC unroll 1
    for (; pairs > 0; pairs--, in += 4, out += 4) {
        const __m256d v0 = _mm256_loadu_pd(in);
        const __m256d v1 = _mm256_loadu_pd(in + 512);
        const __m256d v2 = _mm256_add_pd(v0, v1);
        const __m256d v3 = _mm256_sub_pd(v0, v1);
        const __m256d v4 = _mm256_loadu_pd(in + 256);
        const __m256d v5 = _mm256_loadu_pd(in + 768);
        const __m256d v6 = _mm256_add_pd(v4, v5);
        const __m256d v7 = _mm256_sub_pd(v4, v5);
        const __m256d v8 = SWAP(v7);
        const __m256d v9 = _mm256_add_pd(v2, v6);
        const __m256d v10 = _mm256_sub_pd(v2, v6);
        const __m256d v11 = _mm256_addsub_pd(v3, v8);
        const __m256d v12 = _mm256_fmadd_pd(v8, K0, v3);
        const __m256d v13 = _mm256_loadu_pd(in + 128);
        const __m256d v14 = _mm256_loadu_pd(in + 896);
        const __m256d v15 = _mm256_add_pd(v13, v14);
        const __m256d v16 = _mm256_sub_pd(v13, v14);
        const __m256d v17 = _mm256_loadu_pd(in + 384);
        const __m256d v18 = _mm256_loadu_pd(in + 640);
        const __m256d v19 = _mm256_add_pd(v17, v18);
        const __m256d v20 = _mm256_sub_pd(v17, v18);
        const __m256d v21 = _mm256_add_pd(v15, v19);
        const __m256d v22 = _mm256_sub_pd(v15, v19);
        const __m256d v23 = _mm256_sub_pd(v16, v20);
        const __m256d v24 = SWAP(v23);
        const __m256d v25 = _mm256_add_pd(v16, v20);
        const __m256d v26 = SWAP(v25);
        const __m256d v27 = _mm256_add_pd(v9, v21);
        _mm256_storeu_pd(out, v27);
        const __m256d v28 = _mm256_sub_pd(v9, v21);
        _mm256_storeu_pd(out + 512, v28);
        const __m256d v29 = _mm256_addsub_pd(v10, v24);
        const __m256d v30 = _mm256_fmadd_pd(v24, K0, v10);
        _mm256_storeu_pd(out + 256, v29);
        _mm256_storeu_pd(out + 768, v30);
        const __m256d v31 = _mm256_addsub_pd(v22, v26);
        const __m256d v32 = _mm256_fmsub_pd(v26, K1, v22);
        const __m256d v33 = _mm256_fmadd_pd(v31, K2, v11);
        const __m256d v34 = _mm256_fnmadd_pd(v31, K2, v11);
        _mm256_storeu_pd(out + 128, v33);
        _mm256_storeu_pd(out + 640, v34);
        const __m256d v35 = _mm256_fmadd_pd(v32, K2, v12);
        const __m256d v36 = _mm256_fnmadd_pd(v32, K2, v12);
        _mm256_storeu_pd(out + 384, v35);
        _mm256_storeu_pd(out + 896, v36);
    }
}
