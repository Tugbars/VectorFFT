/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix4_zcp_first4_bwd_avx2 - the first stage of ZCP, of radix 4, for a transform whose last
 * stage has radix 4.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   in is the caller's interleaved array, W the work plane. For each column of the array the
 *   backward DFT of its 4 elements, S apart, is taken; its results are one short run of the
 *   plane.
 *   One turn takes 4 columns, the signed digits of the last stage: those at in and up to 1 before
 *   it. *tab is the place of their runs, Q apart, in the plane. The first turn holds column 0,
 *   then come na turns of positive numbers and nb turns of negative ones, whose legs stand one
 *   row earlier; from turn to turn in moves by step.
 *   The work plane holds complex values in lines of 64 bytes: the real parts of 4 values, then
 *   their imaginary parts. All strides and distances are in bytes.
 *   The 4 values of a line are the elements 0, 2, 1, 3 of a group of 4, so the conversion from
 *   and to interleaved values takes only shuffles within the 16-byte lanes.
 *   The stages between the first and the last one serve both directions: the backward transform
 *   is the forward one with the real and the imaginary parts exchanged at both ends, and this
 *   kernel does the exchange at its end.
 *
 * Figures, one turn of the loop: 4 columns
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             16: 0 add/sub, 0 mul, 16 fused multiply-add, 0 sign flips
 *   shuffles               12
 *   loads / stores         0 / 8, and 16 broadcasts of 16 bytes
 *   values alive at once   12 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   emit_zcp.exe --isa avx2 --kernel radix4_zcp_first4_bwd_avx2
 */
#include <immintrin.h>
#include <stddef.h>
/* The order of the statements decides which operations the core finds ready at one time. GCC's
 * scheduling after the register allocation would change it. */
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize("no-schedule-insns2")
#endif
/* shuffles within the 16-byte lanes, in the forms that run on two ports */
#define UNLO(a, b) \
    _mm256_castsi256_pd(_mm256_unpacklo_epi64(_mm256_castpd_si256(a), _mm256_castpd_si256(b)))
#define UNHI(a, b) \
    _mm256_castsi256_pd(_mm256_unpackhi_epi64(_mm256_castpd_si256(a), _mm256_castpd_si256(b)))
#define SHUF(a, b, imm)                                                                    \
    __extension__({                                                                        \
        __m256d r_;                                                                        \
        __asm__("vshufpd %3, %2, %1, %0" : "=x"(r_) : "x"(a), "x"(b), "i"(imm));         \
        r_;                                                                                \
    })
static const __m256d K_quarter_turn = { 1.0, 1.0, -1.0, 1.0 };
static const __m256d K_sum_difference = { 1.0, 1.0, -1.0, -1.0 };

void radix4_zcp_first4_bwd_avx2(const char *in, char *W, const size_t *tab, size_t S, size_t Q, size_t step, int na, int nb)
{
    const size_t S3 = 3 * S;
    const size_t Q3 = 3 * Q;
    __m256d c_quarter_turn = K_quarter_turn; __asm__("" : "+x"(c_quarter_turn));
    __m256d c_sum_difference = K_sum_difference; __asm__("" : "+x"(c_sum_difference));
#pragma GCC unroll 1
    for (int n = 1; n > 0; n--) {
        const char *in4 = in + 4 * S;
        char *run = W + *tab;
        const __m256d v36 = _mm256_broadcast_pd((const __m128d *)(in + S3 - 16));
        const __m256d v34 = _mm256_broadcast_pd((const __m128d *)(in + S - 16));
        const __m256d v38 = _mm256_fmadd_pd(v36, c_sum_difference, v34);
        const __m256d v24 = _mm256_broadcast_pd((const __m128d *)(in + 2 * S + 32));
        const __m256d v22 = _mm256_broadcast_pd((const __m128d *)(in + 32));
        const __m256d v26 = _mm256_fmadd_pd(v24, c_sum_difference, v22);
        const __m256d v14 = _mm256_broadcast_pd((const __m128d *)(in + S3 + 16));
        const __m256d v12 = _mm256_broadcast_pd((const __m128d *)(in + S + 16));
        const __m256d v16 = _mm256_fmadd_pd(v14, c_sum_difference, v12);
        const __m256d v3 = _mm256_broadcast_pd((const __m128d *)(in + S3 + 0));
        const __m256d v1 = _mm256_broadcast_pd((const __m128d *)(in + S + 0));
        const __m256d v5 = _mm256_fmadd_pd(v3, c_sum_difference, v1);
        const __m256d v6 = SHUF(v5, v5, 6);
        const __m256d v25 = _mm256_broadcast_pd((const __m128d *)(in + S3 + 32));
        const __m256d v23 = _mm256_broadcast_pd((const __m128d *)(in + S + 32));
        const __m256d v27 = _mm256_fmadd_pd(v25, c_sum_difference, v23);
        const __m256d v13 = _mm256_broadcast_pd((const __m128d *)(in + 2 * S + 16));
        const __m256d v11 = _mm256_broadcast_pd((const __m128d *)(in + 16));
        const __m256d v15 = _mm256_fmadd_pd(v13, c_sum_difference, v11);
        const __m256d v28 = SHUF(v27, v27, 6);
        const __m256d v35 = _mm256_broadcast_pd((const __m128d *)(in + 2 * S - 16));
        const __m256d v33 = _mm256_broadcast_pd((const __m128d *)(in4 - 16));
        const __m256d v37 = _mm256_fmadd_pd(v35, c_sum_difference, v33);
        const __m256d v17 = SHUF(v16, v16, 6);
        const __m256d v18 = _mm256_fmadd_pd(v17, c_quarter_turn, v15);
        const __m256d v19 = _mm256_fnmadd_pd(v17, c_quarter_turn, v15);
        const __m256d v29 = _mm256_fmadd_pd(v28, c_quarter_turn, v26);
        const __m256d v39 = SHUF(v38, v38, 6);
        const __m256d v2 = _mm256_broadcast_pd((const __m128d *)(in + 2 * S + 0));
        const __m256d v0 = _mm256_broadcast_pd((const __m128d *)(in + 0));
        const __m256d v4 = _mm256_fmadd_pd(v2, c_sum_difference, v0);
        const __m256d v40 = _mm256_fmadd_pd(v39, c_quarter_turn, v37);
        const __m256d v20 = UNLO(v18, v19);
        const __m256d v7 = _mm256_fmadd_pd(v6, c_quarter_turn, v4);
        const __m256d v8 = _mm256_fnmadd_pd(v6, c_quarter_turn, v4);
        const __m256d v21 = UNHI(v18, v19);
        _mm256_storeu_pd((double *)(run + Q + 0), v21);
        _mm256_storeu_pd((double *)(run + Q + 32), v20);
        const __m256d v30 = _mm256_fnmadd_pd(v28, c_quarter_turn, v26);
        const __m256d v10 = UNHI(v7, v8);
        const __m256d v31 = UNLO(v29, v30);
        _mm256_storeu_pd((double *)(run + 2 * Q + 32), v31);
        const __m256d v41 = _mm256_fnmadd_pd(v39, c_quarter_turn, v37);
        const __m256d v32 = UNHI(v29, v30);
        _mm256_storeu_pd((double *)(run + 2 * Q + 0), v32);
        const __m256d v9 = UNLO(v7, v8);
        const __m256d v43 = UNHI(v40, v41);
        _mm256_storeu_pd((double *)(run + 32), v9);
        const __m256d v42 = UNLO(v40, v41);
        _mm256_storeu_pd((double *)(run + 0), v10);
        _mm256_storeu_pd((double *)(run + Q3 + 32), v42);
        _mm256_storeu_pd((double *)(run + Q3 + 0), v43);
        in += step; tab++;
    }
#pragma GCC unroll 1
    for (int n = na; n > 0; n--) {
        char *run = W + *tab;
        const __m256d v36 = _mm256_broadcast_pd((const __m128d *)(in + S3 - 16));
        const __m256d v34 = _mm256_broadcast_pd((const __m128d *)(in + S - 16));
        const __m256d v38 = _mm256_fmadd_pd(v36, c_sum_difference, v34);
        const __m256d v24 = _mm256_broadcast_pd((const __m128d *)(in + 2 * S + 32));
        const __m256d v22 = _mm256_broadcast_pd((const __m128d *)(in + 32));
        const __m256d v26 = _mm256_fmadd_pd(v24, c_sum_difference, v22);
        const __m256d v14 = _mm256_broadcast_pd((const __m128d *)(in + S3 + 16));
        const __m256d v12 = _mm256_broadcast_pd((const __m128d *)(in + S + 16));
        const __m256d v16 = _mm256_fmadd_pd(v14, c_sum_difference, v12);
        const __m256d v3 = _mm256_broadcast_pd((const __m128d *)(in + S3 + 0));
        const __m256d v1 = _mm256_broadcast_pd((const __m128d *)(in + S + 0));
        const __m256d v5 = _mm256_fmadd_pd(v3, c_sum_difference, v1);
        const __m256d v6 = SHUF(v5, v5, 6);
        const __m256d v25 = _mm256_broadcast_pd((const __m128d *)(in + S3 + 32));
        const __m256d v23 = _mm256_broadcast_pd((const __m128d *)(in + S + 32));
        const __m256d v27 = _mm256_fmadd_pd(v25, c_sum_difference, v23);
        const __m256d v13 = _mm256_broadcast_pd((const __m128d *)(in + 2 * S + 16));
        const __m256d v11 = _mm256_broadcast_pd((const __m128d *)(in + 16));
        const __m256d v15 = _mm256_fmadd_pd(v13, c_sum_difference, v11);
        const __m256d v28 = SHUF(v27, v27, 6);
        const __m256d v35 = _mm256_broadcast_pd((const __m128d *)(in + 2 * S - 16));
        const __m256d v33 = _mm256_broadcast_pd((const __m128d *)(in - 16));
        const __m256d v37 = _mm256_fmadd_pd(v35, c_sum_difference, v33);
        const __m256d v17 = SHUF(v16, v16, 6);
        const __m256d v18 = _mm256_fmadd_pd(v17, c_quarter_turn, v15);
        const __m256d v19 = _mm256_fnmadd_pd(v17, c_quarter_turn, v15);
        const __m256d v29 = _mm256_fmadd_pd(v28, c_quarter_turn, v26);
        const __m256d v39 = SHUF(v38, v38, 6);
        const __m256d v2 = _mm256_broadcast_pd((const __m128d *)(in + 2 * S + 0));
        const __m256d v0 = _mm256_broadcast_pd((const __m128d *)(in + 0));
        const __m256d v4 = _mm256_fmadd_pd(v2, c_sum_difference, v0);
        const __m256d v40 = _mm256_fmadd_pd(v39, c_quarter_turn, v37);
        const __m256d v20 = UNLO(v18, v19);
        const __m256d v7 = _mm256_fmadd_pd(v6, c_quarter_turn, v4);
        const __m256d v8 = _mm256_fnmadd_pd(v6, c_quarter_turn, v4);
        const __m256d v21 = UNHI(v18, v19);
        _mm256_storeu_pd((double *)(run + Q + 0), v21);
        _mm256_storeu_pd((double *)(run + Q + 32), v20);
        const __m256d v30 = _mm256_fnmadd_pd(v28, c_quarter_turn, v26);
        const __m256d v10 = UNHI(v7, v8);
        const __m256d v31 = UNLO(v29, v30);
        _mm256_storeu_pd((double *)(run + 2 * Q + 32), v31);
        const __m256d v41 = _mm256_fnmadd_pd(v39, c_quarter_turn, v37);
        const __m256d v32 = UNHI(v29, v30);
        _mm256_storeu_pd((double *)(run + 2 * Q + 0), v32);
        const __m256d v9 = UNLO(v7, v8);
        const __m256d v43 = UNHI(v40, v41);
        _mm256_storeu_pd((double *)(run + 32), v9);
        const __m256d v42 = UNLO(v40, v41);
        _mm256_storeu_pd((double *)(run + 0), v10);
        _mm256_storeu_pd((double *)(run + Q3 + 32), v42);
        _mm256_storeu_pd((double *)(run + Q3 + 0), v43);
        in += step; tab++;
    }
#pragma GCC unroll 1
    for (int n = nb; n > 0; n--) {
        char *run = W + *tab;
        const __m256d v36 = _mm256_broadcast_pd((const __m128d *)(in + 2 * S - 16));
        const __m256d v34 = _mm256_broadcast_pd((const __m128d *)(in - 16));
        const __m256d v38 = _mm256_fmadd_pd(v36, c_sum_difference, v34);
        const __m256d v24 = _mm256_broadcast_pd((const __m128d *)(in + S + 32));
        const __m256d v22 = _mm256_broadcast_pd((const __m128d *)(in + S3 + 32));
        const __m256d v26 = _mm256_fmadd_pd(v24, c_sum_difference, v22);
        const __m256d v14 = _mm256_broadcast_pd((const __m128d *)(in + 2 * S + 16));
        const __m256d v12 = _mm256_broadcast_pd((const __m128d *)(in + 16));
        const __m256d v16 = _mm256_fmadd_pd(v14, c_sum_difference, v12);
        const __m256d v3 = _mm256_broadcast_pd((const __m128d *)(in + 2 * S + 0));
        const __m256d v1 = _mm256_broadcast_pd((const __m128d *)(in + 0));
        const __m256d v5 = _mm256_fmadd_pd(v3, c_sum_difference, v1);
        const __m256d v6 = SHUF(v5, v5, 6);
        const __m256d v25 = _mm256_broadcast_pd((const __m128d *)(in + 2 * S + 32));
        const __m256d v23 = _mm256_broadcast_pd((const __m128d *)(in + 32));
        const __m256d v27 = _mm256_fmadd_pd(v25, c_sum_difference, v23);
        const __m256d v13 = _mm256_broadcast_pd((const __m128d *)(in + S + 16));
        const __m256d v11 = _mm256_broadcast_pd((const __m128d *)(in + S3 + 16));
        const __m256d v15 = _mm256_fmadd_pd(v13, c_sum_difference, v11);
        const __m256d v28 = SHUF(v27, v27, 6);
        const __m256d v35 = _mm256_broadcast_pd((const __m128d *)(in + S - 16));
        const __m256d v33 = _mm256_broadcast_pd((const __m128d *)(in + S3 - 16));
        const __m256d v37 = _mm256_fmadd_pd(v35, c_sum_difference, v33);
        const __m256d v17 = SHUF(v16, v16, 6);
        const __m256d v18 = _mm256_fmadd_pd(v17, c_quarter_turn, v15);
        const __m256d v19 = _mm256_fnmadd_pd(v17, c_quarter_turn, v15);
        const __m256d v29 = _mm256_fmadd_pd(v28, c_quarter_turn, v26);
        const __m256d v39 = SHUF(v38, v38, 6);
        const __m256d v2 = _mm256_broadcast_pd((const __m128d *)(in + S + 0));
        const __m256d v0 = _mm256_broadcast_pd((const __m128d *)(in + S3 + 0));
        const __m256d v4 = _mm256_fmadd_pd(v2, c_sum_difference, v0);
        const __m256d v40 = _mm256_fmadd_pd(v39, c_quarter_turn, v37);
        const __m256d v20 = UNLO(v18, v19);
        const __m256d v7 = _mm256_fmadd_pd(v6, c_quarter_turn, v4);
        const __m256d v8 = _mm256_fnmadd_pd(v6, c_quarter_turn, v4);
        const __m256d v21 = UNHI(v18, v19);
        _mm256_storeu_pd((double *)(run + Q + 0), v21);
        _mm256_storeu_pd((double *)(run + Q + 32), v20);
        const __m256d v30 = _mm256_fnmadd_pd(v28, c_quarter_turn, v26);
        const __m256d v10 = UNHI(v7, v8);
        const __m256d v31 = UNLO(v29, v30);
        _mm256_storeu_pd((double *)(run + 2 * Q + 32), v31);
        const __m256d v41 = _mm256_fnmadd_pd(v39, c_quarter_turn, v37);
        const __m256d v32 = UNHI(v29, v30);
        _mm256_storeu_pd((double *)(run + 2 * Q + 0), v32);
        const __m256d v9 = UNLO(v7, v8);
        const __m256d v43 = UNHI(v40, v41);
        _mm256_storeu_pd((double *)(run + 32), v9);
        const __m256d v42 = UNLO(v40, v41);
        _mm256_storeu_pd((double *)(run + 0), v10);
        _mm256_storeu_pd((double *)(run + Q3 + 32), v42);
        _mm256_storeu_pd((double *)(run + Q3 + 0), v43);
        in += step; tab++;
    }
}
