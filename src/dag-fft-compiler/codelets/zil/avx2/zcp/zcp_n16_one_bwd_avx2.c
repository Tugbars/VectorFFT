/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* zcp_n16_one_bwd_avx2 - one transform of 16 points.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   in holds the 16 values x[j] of one transform, and out receives the sum over j of x[j]
 *   exp(+2*pi*i*j*k/16), k = 0 .. 15: the backward DFT in natural order, without a factor.
 *   All values are complex numbers, the real part first. out may be in, but must not overlap it
 *   in another way. No array has to be aligned.
 *   A vector holds two neighbouring outputs, k and k + 1. The first butterflies take the sum of
 *   two elements into the low lane and their difference into the high one, so no value has to
 *   cross from lane to lane.
 *   The arguments are those of a plan's executor, so that vfft_execute can jump straight to this
 *   function: plan and dir are not read, and the result is 0.
 *
 * Figures, the whole transform
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             41: 6 add/sub, 0 mul, 32 fused multiply-add, 3 sign flips
 *   shuffles               5
 *   loads / stores         0 / 8, and 16 broadcasts of 16 bytes
 *   values alive at once   12 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   emit_zcp.exe --isa avx2 --kernel zcp_n16_one_bwd_avx2
 */
#include <immintrin.h>
#include <stddef.h>
/* The order of the statements decides which operations the core finds ready at one time. GCC's
 * scheduling after the register allocation would change it. */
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
#define SHUF(a, b, imm)                                                                    \
    __extension__({                                                                        \
        __m256d r_;                                                                        \
        __asm__("vshufpd %3, %2, %1, %0" : "=x"(r_) : "x"(a), "x"(b), "i"(imm));         \
        r_;                                                                                \
    })
/* one, by reference: a multiply-add by it stays one */
extern const double zcp_one_avx2[4];
#define K_one (*(const __m256d *)zcp_one_avx2)
static const __m256d K0 = { 1.0, 1.0, -1.0, -1.0 };
static const __m256d K1 = { 0.0, 0.0, -0.0, -0.0 };
static const __m256d K2 = { 1.0, 1.0, -1.0, 1.0 };
static const __m256d K3 = { -0.0, 0.0, -1.0, 1.0 };
static const __m256d K4 = { 1.0, 1.0, 0.7071067811865476, 0.7071067811865476 };
static const __m256d K5 = { -1.0, 1.0, -0.7071067811865476, 0.7071067811865476 };
static const __m256d K6 = { 0.0, 0.0, 0.0, -0.0 };
static const __m256d K7 = { -0.0, 0.0, -0.41421356237309503, 0.41421356237309503 };
static const __m256d K8 = { 1.0, 1.0, 0.9238795325112867, 0.9238795325112867 };
static const __m256d K9 = { -1.0, 1.0, -0.9238795325112867, 0.9238795325112867 };
static const __m256d K10 = { -1.0, 1.0, -2.414213562373095, 2.414213562373095 };
static const __m256d K11 = { 0.7071067811865476, 0.7071067811865476, 0.3826834323650898, 0.3826834323650898 };
static const __m256d K12 = { -0.7071067811865476, 0.7071067811865476, -0.3826834323650898, 0.3826834323650898 };

int zcp_n16_one_bwd_avx2(const void *plan, int dir, const double *in, double *out)
{
    (void)plan;
    (void)dir;
    const __m256d v32 = _mm256_broadcast_pd((const __m128d *)(in + 10));
    const __m256d v34 = _mm256_broadcast_pd((const __m128d *)(in + 22));
    const __m256d v7 = _mm256_broadcast_pd((const __m128d *)(in + 4));
    const __m256d v36 = _mm256_xor_pd(v34, K1);
    const __m256d v10 = _mm256_broadcast_pd((const __m128d *)(in + 28));
    const __m256d v4 = _mm256_broadcast_pd((const __m128d *)(in + 8));
    const __m256d v3 = _mm256_broadcast_pd((const __m128d *)(in + 24));
    const __m256d v9 = _mm256_broadcast_pd((const __m128d *)(in + 12));
    const __m256d v11 = _mm256_xor_pd(v9, K1);
    const __m256d v31 = _mm256_broadcast_pd((const __m128d *)(in + 26));
    const __m256d v25 = _mm256_broadcast_pd((const __m128d *)(in + 18));
    const __m256d v33 = _mm256_fmadd_pd(v31, K0, v32);
    const __m256d v29 = _mm256_broadcast_pd((const __m128d *)(in + 30));
    const __m256d v12 = _mm256_add_pd(v10, v11);
    const __m256d v35 = _mm256_broadcast_pd((const __m128d *)(in + 6));
    const __m256d v37 = _mm256_add_pd(v35, v36);
    const __m256d v40 = _mm256_add_pd(v33, v37);
    const __m256d v41 = _mm256_fmsub_pd(v33, K_one, v37);
    const __m256d v6 = _mm256_broadcast_pd((const __m128d *)(in + 20));
    const __m256d v8 = _mm256_fmadd_pd(v6, K0, v7);
    const __m256d v16 = _mm256_fmadd_pd(v8, K_one, v12);
    const __m256d v42 = SHUF(v40, v40, 6);
    const __m256d v0 = _mm256_broadcast_pd((const __m128d *)(in + 16));
    const __m256d v1 = _mm256_broadcast_pd((const __m128d *)in);
    const __m256d v28 = _mm256_broadcast_pd((const __m128d *)(in + 14));
    const __m256d v17 = _mm256_sub_pd(v8, v12);
    const __m256d v45 = SHUF(v41, v41, 9);
    const __m256d v26 = _mm256_broadcast_pd((const __m128d *)(in + 2));
    const __m256d v18 = SWAP(v17);
    const __m256d v27 = _mm256_fmadd_pd(v25, K0, v26);
    const __m256d v5 = _mm256_fmadd_pd(v3, K0, v4);
    const __m256d v2 = _mm256_fmadd_pd(v0, K0, v1);
    const __m256d v30 = _mm256_fmadd_pd(v28, K0, v29);
    const __m256d v13 = SHUF(v5, v5, 6);
    const __m256d v38 = _mm256_fmadd_pd(v27, K_one, v30);
    const __m256d v39 = _mm256_fmsub_pd(v27, K_one, v30);
    const __m256d v47 = SWAP(v39);
    const __m256d v20 = _mm256_fnmadd_pd(v16, K3, v18);
    const __m256d v43 = _mm256_fmadd_pd(v42, K2, v38);
    const __m256d v44 = _mm256_fnmadd_pd(v42, K2, v38);
    const __m256d v19 = _mm256_fmadd_pd(v18, K3, v16);
    const __m256d v46 = _mm256_xor_pd(v45, K6);
    const __m256d v15 = _mm256_fnmadd_pd(v13, K2, v2);
    const __m256d v14 = _mm256_fmadd_pd(v13, K2, v2);
    const __m256d v22 = _mm256_fnmadd_pd(v19, K4, v14);
    const __m256d v49 = _mm256_sub_pd(v47, v46);
    const __m256d v56 = _mm256_fmadd_pd(v49, K10, v44);
    const __m256d v48 = _mm256_add_pd(v47, v46);
    const __m256d v51 = _mm256_fnmadd_pd(v43, K7, v48);
    const __m256d v55 = _mm256_fnmadd_pd(v51, K9, v22);
    const __m256d v54 = _mm256_fmadd_pd(v51, K9, v22);
    _mm256_storeu_pd(out + 8, v54);
    const __m256d v21 = _mm256_fmadd_pd(v19, K4, v14);
    const __m256d v23 = _mm256_fmadd_pd(v20, K5, v15);
    const __m256d v50 = _mm256_fmadd_pd(v48, K7, v43);
    const __m256d v59 = _mm256_fnmadd_pd(v56, K11, v23);
    const __m256d v58 = _mm256_fmadd_pd(v56, K11, v23);
    const __m256d v57 = _mm256_fnmadd_pd(v44, K10, v49);
    const __m256d v24 = _mm256_fnmadd_pd(v20, K5, v15);
    _mm256_storeu_pd(out + 20, v59);
    const __m256d v60 = _mm256_fmadd_pd(v57, K12, v24);
    const __m256d v53 = _mm256_fnmadd_pd(v50, K8, v21);
    _mm256_storeu_pd(out + 4, v58);
    _mm256_storeu_pd(out + 16, v53);
    const __m256d v61 = _mm256_fnmadd_pd(v57, K12, v24);
    _mm256_storeu_pd(out + 28, v61);
    _mm256_storeu_pd(out + 12, v60);
    const __m256d v52 = _mm256_fmadd_pd(v50, K8, v21);
    _mm256_storeu_pd(out, v52);
    _mm256_storeu_pd(out + 24, v55);
    return 0;
}
