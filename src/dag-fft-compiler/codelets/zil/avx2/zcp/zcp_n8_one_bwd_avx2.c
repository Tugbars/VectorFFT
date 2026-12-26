/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* zcp_n8_one_bwd_avx2 - one transform of 8 points.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   in holds the 8 values x[j] of one transform, and out receives the sum over j of x[j]
 *   exp(+2*pi*i*j*k/8), k = 0 .. 7: the backward DFT in natural order, without a factor.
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
 *   arithmetic             16: 5 add/sub, 0 mul, 9 fused multiply-add, 2 sign flips
 *   shuffles               2
 *   loads / stores         0 / 4, and 8 broadcasts of 16 bytes
 *   values alive at once   6 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   emit_zcp.exe --isa avx2 --kernel zcp_n8_one_bwd_avx2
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
static const __m256d K0 = { 1.0, 1.0, -1.0, -1.0 };
static const __m256d K1 = { 0.0, 0.0, -0.0, -0.0 };
static const __m256d K2 = { 0.0, 0.0, -0.0, 0.0 };
static const __m256d K3 = { -0.0, 0.0, -1.0, 1.0 };
static const __m256d K4 = { 1.0, 1.0, 0.7071067811865476, 0.7071067811865476 };
static const __m256d K5 = { -1.0, 1.0, -0.7071067811865476, 0.7071067811865476 };

int zcp_n8_one_bwd_avx2(const void *plan, int dir, const double *in, double *out)
{
    (void)plan;
    (void)dir;
    const __m256d v10 = _mm256_broadcast_pd((const __m128d *)(in + 14));
    const __m256d v9 = _mm256_broadcast_pd((const __m128d *)(in + 6));
    const __m256d v7 = _mm256_broadcast_pd((const __m128d *)(in + 2));
    const __m256d v11 = _mm256_xor_pd(v9, K1);
    const __m256d v12 = _mm256_add_pd(v10, v11);
    const __m256d v1 = _mm256_broadcast_pd((const __m128d *)in);
    const __m256d v6 = _mm256_broadcast_pd((const __m128d *)(in + 10));
    const __m256d v8 = _mm256_fmadd_pd(v6, K0, v7);
    const __m256d v3 = _mm256_broadcast_pd((const __m128d *)(in + 12));
    const __m256d v4 = _mm256_broadcast_pd((const __m128d *)(in + 4));
    const __m256d v0 = _mm256_broadcast_pd((const __m128d *)(in + 8));
    const __m256d v5 = _mm256_fmadd_pd(v3, K0, v4);
    const __m256d v18 = _mm256_sub_pd(v8, v12);
    const __m256d v2 = _mm256_fmadd_pd(v0, K0, v1);
    const __m256d v17 = _mm256_add_pd(v8, v12);
    const __m256d v13 = SHUF(v5, v5, 6);
    const __m256d v14 = _mm256_xor_pd(v13, K2);
    const __m256d v19 = SWAP(v18);
    const __m256d v15 = _mm256_add_pd(v2, v14);
    const __m256d v20 = _mm256_fmadd_pd(v19, K3, v17);
    const __m256d v21 = _mm256_fnmadd_pd(v17, K3, v19);
    const __m256d v16 = _mm256_sub_pd(v2, v14);
    const __m256d v24 = _mm256_fmadd_pd(v21, K5, v16);
    _mm256_storeu_pd(out + 4, v24);
    const __m256d v25 = _mm256_fnmadd_pd(v21, K5, v16);
    const __m256d v22 = _mm256_fmadd_pd(v20, K4, v15);
    const __m256d v23 = _mm256_fnmadd_pd(v20, K4, v15);
    _mm256_storeu_pd(out + 12, v25);
    _mm256_storeu_pd(out + 8, v23);
    _mm256_storeu_pd(out, v22);
    return 0;
}
