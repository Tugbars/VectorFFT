/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix8_zcp_first4_bwd_avx512 - the first stage of ZCP, of radix 8, for a transform whose last
 * stage has radix 4.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   in is the caller's interleaved array, W the work plane. For each column of the array the
 *   backward DFT of its 8 elements, S apart, is taken; its results are one short run of the
 *   plane.
 *   One turn takes 4 columns, the signed digits of the last stage: those at in and up to 1 before
 *   it. *tab is the place of their runs, Q apart, in the plane. The first turn holds column 0,
 *   then come na turns of positive numbers and nb turns of negative ones, whose legs stand one
 *   row earlier; from turn to turn in moves by step.
 *   The work plane holds complex values in lines of 128 bytes: the real parts of 8 values, then
 *   their imaginary parts. All strides and distances are in bytes.
 *   The 8 values of a line are the elements 0, 4, 1, 5, 2, 6, 3, 7 of a group of 8, so the
 *   conversion from and to interleaved values takes only shuffles within the 16-byte lanes.
 *   The stages between the first and the last one serve both directions: the backward transform
 *   is the forward one with the real and the imaginary parts exchanged at both ends, and this
 *   kernel does the exchange at its end.
 *
 * Figures, one turn of the loop: 4 columns
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             26: 14 add/sub, 0 mul, 12 fused multiply-add, 0 sign flips
 *   shuffles               29
 *   loads / stores         8 / 8
 *   values alive at once   14 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_zcp.exe --isa avx512 --kernel radix8_zcp_first4_bwd_avx512
 */
#include <immintrin.h>
#include <stddef.h>
/* The order of the statements decides which operations the core finds ready at one time. GCC's
 * scheduling after the register allocation would change it. */
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize("no-schedule-insns2")
#endif
/* shuffles within the 16-byte lanes, and of whole lanes */
#define UNLO(a, b) _mm512_unpacklo_pd(a, b)
#define UNHI(a, b) _mm512_unpackhi_pd(a, b)
#define SWAP(a) _mm512_permute_pd(a, 0x55)
#define LANES_LOW(a, b) _mm512_shuffle_f64x2(a, b, 0x44)
#define LANES_HIGH(a, b) _mm512_shuffle_f64x2(a, b, 0xEE)
#define LANES_EVEN(a, b) _mm512_shuffle_f64x2(a, b, 0x88)
#define LANES_ODD(a, b) _mm512_shuffle_f64x2(a, b, 0xDD)
/* 4 values of a cyclic array: the one at last, which is its last one, and its first 3 */
static inline __attribute__((always_inline)) __m512d wrapped_1(const char *last, const char *start)
{
    const __m256d one = _mm256_castpd128_pd256(_mm_loadu_pd((const double *)last));
    const __m256d two = _mm256_insertf128_pd(one, _mm_loadu_pd((const double *)start), 1);
    return _mm512_insertf64x4(_mm512_castpd256_pd512(two), _mm256_loadu_pd((const double *)(start + 16)), 1);
}
static const __m512d K_quarter_turn = { -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0 };
static const __m512d K_sqrt_half = { 0.7071067811865476, 0.7071067811865476, 0.7071067811865476, 0.7071067811865476, 0.7071067811865476, 0.7071067811865476, 0.7071067811865476, 0.7071067811865476 };

void radix8_zcp_first4_bwd_avx512(const char *in, char *W, const size_t *tab, size_t S, size_t Q, size_t step, int na, int nb)
{
    const size_t S3 = 3 * S;
    const size_t Q3 = 3 * Q;
    __m512d c_quarter_turn = K_quarter_turn; __asm__("" : "+v"(c_quarter_turn));
    __m512d c_sqrt_half = K_sqrt_half; __asm__("" : "+v"(c_sqrt_half));
#pragma GCC unroll 1
    for (int n = 1; n > 0; n--) {
        const char *in4 = in + 4 * S;
        const char *in8 = in + 8 * S;
        char *run = W + *tab;
        const __m512d v0 = wrapped_1(in8 - 16, in + 0);
        const __m512d v4 = _mm512_loadu_pd((const double *)(in4 - 16));
        const __m512d v8 = _mm512_add_pd(v0, v4);
        const __m512d v9 = _mm512_sub_pd(v0, v4);
        const __m512d v2 = _mm512_loadu_pd((const double *)(in + 2 * S - 16));
        const __m512d v6 = _mm512_loadu_pd((const double *)(in4 + 2 * S - 16));
        const __m512d v10 = _mm512_add_pd(v2, v6);
        const __m512d v11 = _mm512_sub_pd(v2, v6);
        const __m512d v1 = _mm512_loadu_pd((const double *)(in + S - 16));
        const __m512d v5 = _mm512_loadu_pd((const double *)(in4 + S - 16));
        const __m512d v12 = _mm512_add_pd(v1, v5);
        const __m512d v13 = _mm512_sub_pd(v1, v5);
        const __m512d v3 = _mm512_loadu_pd((const double *)(in + S3 - 16));
        const __m512d v7 = _mm512_loadu_pd((const double *)(in4 + S3 - 16));
        const __m512d v14 = _mm512_add_pd(v3, v7);
        const __m512d v15 = _mm512_sub_pd(v3, v7);
        const __m512d v16 = _mm512_add_pd(v8, v10);
        const __m512d v17 = _mm512_sub_pd(v8, v10);
        const __m512d v18 = _mm512_add_pd(v12, v14);
        const __m512d v19 = _mm512_sub_pd(v12, v14);
        const __m512d v20 = SWAP(v11);
        const __m512d v21 = _mm512_fmadd_pd(v20, c_quarter_turn, v9);
        const __m512d v22 = _mm512_fnmadd_pd(v20, c_quarter_turn, v9);
        const __m512d v23 = SWAP(v15);
        const __m512d v24 = _mm512_fmadd_pd(v23, c_quarter_turn, v13);
        const __m512d v25 = _mm512_fnmadd_pd(v23, c_quarter_turn, v13);
        const __m512d v26 = _mm512_add_pd(v16, v18);
        const __m512d v27 = _mm512_sub_pd(v16, v18);
        const __m512d v28 = SWAP(v19);
        const __m512d v29 = _mm512_fmadd_pd(v28, c_quarter_turn, v17);
        const __m512d v30 = _mm512_fnmadd_pd(v28, c_quarter_turn, v17);
        const __m512d v31 = SWAP(v24);
        const __m512d v32 = _mm512_fmadd_pd(v31, c_quarter_turn, v24);
        const __m512d v33 = _mm512_fmadd_pd(v32, c_sqrt_half, v21);
        const __m512d v34 = _mm512_fnmadd_pd(v32, c_sqrt_half, v21);
        const __m512d v35 = SWAP(v25);
        const __m512d v36 = _mm512_fnmadd_pd(v35, c_quarter_turn, v25);
        const __m512d v37 = _mm512_fnmadd_pd(v36, c_sqrt_half, v22);
        const __m512d v38 = _mm512_fmadd_pd(v36, c_sqrt_half, v22);
        const __m512d v39 = UNLO(v26, v27);
        const __m512d v40 = UNLO(v33, v34);
        const __m512d v41 = UNLO(v29, v30);
        const __m512d v42 = UNLO(v37, v38);
        const __m512d v43 = LANES_LOW(v39, v40);
        const __m512d v44 = LANES_LOW(v41, v42);
        const __m512d v45 = LANES_HIGH(v39, v40);
        const __m512d v46 = LANES_HIGH(v41, v42);
        const __m512d v47 = LANES_EVEN(v43, v44);
        _mm512_storeu_pd((double *)(run + Q3 + 64), v47);
        const __m512d v48 = LANES_ODD(v43, v44);
        _mm512_storeu_pd((double *)(run + 64), v48);
        const __m512d v49 = LANES_EVEN(v45, v46);
        _mm512_storeu_pd((double *)(run + Q + 64), v49);
        const __m512d v50 = LANES_ODD(v45, v46);
        _mm512_storeu_pd((double *)(run + 2 * Q + 64), v50);
        const __m512d v51 = UNHI(v26, v27);
        const __m512d v52 = UNHI(v33, v34);
        const __m512d v53 = UNHI(v29, v30);
        const __m512d v54 = UNHI(v37, v38);
        const __m512d v55 = LANES_LOW(v51, v52);
        const __m512d v56 = LANES_LOW(v53, v54);
        const __m512d v57 = LANES_HIGH(v51, v52);
        const __m512d v58 = LANES_HIGH(v53, v54);
        const __m512d v59 = LANES_EVEN(v55, v56);
        _mm512_storeu_pd((double *)(run + Q3 + 0), v59);
        const __m512d v60 = LANES_ODD(v55, v56);
        _mm512_storeu_pd((double *)(run + 0), v60);
        const __m512d v61 = LANES_EVEN(v57, v58);
        _mm512_storeu_pd((double *)(run + Q + 0), v61);
        const __m512d v62 = LANES_ODD(v57, v58);
        _mm512_storeu_pd((double *)(run + 2 * Q + 0), v62);
        in += step; tab++;
    }
#pragma GCC unroll 1
    for (int n = na; n > 0; n--) {
        const char *in4 = in + 4 * S;
        char *run = W + *tab;
        const __m512d v0 = _mm512_loadu_pd((const double *)(in - 16));
        const __m512d v4 = _mm512_loadu_pd((const double *)(in4 - 16));
        const __m512d v8 = _mm512_add_pd(v0, v4);
        const __m512d v9 = _mm512_sub_pd(v0, v4);
        const __m512d v2 = _mm512_loadu_pd((const double *)(in + 2 * S - 16));
        const __m512d v6 = _mm512_loadu_pd((const double *)(in4 + 2 * S - 16));
        const __m512d v10 = _mm512_add_pd(v2, v6);
        const __m512d v11 = _mm512_sub_pd(v2, v6);
        const __m512d v1 = _mm512_loadu_pd((const double *)(in + S - 16));
        const __m512d v5 = _mm512_loadu_pd((const double *)(in4 + S - 16));
        const __m512d v12 = _mm512_add_pd(v1, v5);
        const __m512d v13 = _mm512_sub_pd(v1, v5);
        const __m512d v3 = _mm512_loadu_pd((const double *)(in + S3 - 16));
        const __m512d v7 = _mm512_loadu_pd((const double *)(in4 + S3 - 16));
        const __m512d v14 = _mm512_add_pd(v3, v7);
        const __m512d v15 = _mm512_sub_pd(v3, v7);
        const __m512d v16 = _mm512_add_pd(v8, v10);
        const __m512d v17 = _mm512_sub_pd(v8, v10);
        const __m512d v18 = _mm512_add_pd(v12, v14);
        const __m512d v19 = _mm512_sub_pd(v12, v14);
        const __m512d v20 = SWAP(v11);
        const __m512d v21 = _mm512_fmadd_pd(v20, c_quarter_turn, v9);
        const __m512d v22 = _mm512_fnmadd_pd(v20, c_quarter_turn, v9);
        const __m512d v23 = SWAP(v15);
        const __m512d v24 = _mm512_fmadd_pd(v23, c_quarter_turn, v13);
        const __m512d v25 = _mm512_fnmadd_pd(v23, c_quarter_turn, v13);
        const __m512d v26 = _mm512_add_pd(v16, v18);
        const __m512d v27 = _mm512_sub_pd(v16, v18);
        const __m512d v28 = SWAP(v19);
        const __m512d v29 = _mm512_fmadd_pd(v28, c_quarter_turn, v17);
        const __m512d v30 = _mm512_fnmadd_pd(v28, c_quarter_turn, v17);
        const __m512d v31 = SWAP(v24);
        const __m512d v32 = _mm512_fmadd_pd(v31, c_quarter_turn, v24);
        const __m512d v33 = _mm512_fmadd_pd(v32, c_sqrt_half, v21);
        const __m512d v34 = _mm512_fnmadd_pd(v32, c_sqrt_half, v21);
        const __m512d v35 = SWAP(v25);
        const __m512d v36 = _mm512_fnmadd_pd(v35, c_quarter_turn, v25);
        const __m512d v37 = _mm512_fnmadd_pd(v36, c_sqrt_half, v22);
        const __m512d v38 = _mm512_fmadd_pd(v36, c_sqrt_half, v22);
        const __m512d v39 = UNLO(v26, v27);
        const __m512d v40 = UNLO(v33, v34);
        const __m512d v41 = UNLO(v29, v30);
        const __m512d v42 = UNLO(v37, v38);
        const __m512d v43 = LANES_LOW(v39, v40);
        const __m512d v44 = LANES_LOW(v41, v42);
        const __m512d v45 = LANES_HIGH(v39, v40);
        const __m512d v46 = LANES_HIGH(v41, v42);
        const __m512d v47 = LANES_EVEN(v43, v44);
        _mm512_storeu_pd((double *)(run + Q3 + 64), v47);
        const __m512d v48 = LANES_ODD(v43, v44);
        _mm512_storeu_pd((double *)(run + 64), v48);
        const __m512d v49 = LANES_EVEN(v45, v46);
        _mm512_storeu_pd((double *)(run + Q + 64), v49);
        const __m512d v50 = LANES_ODD(v45, v46);
        _mm512_storeu_pd((double *)(run + 2 * Q + 64), v50);
        const __m512d v51 = UNHI(v26, v27);
        const __m512d v52 = UNHI(v33, v34);
        const __m512d v53 = UNHI(v29, v30);
        const __m512d v54 = UNHI(v37, v38);
        const __m512d v55 = LANES_LOW(v51, v52);
        const __m512d v56 = LANES_LOW(v53, v54);
        const __m512d v57 = LANES_HIGH(v51, v52);
        const __m512d v58 = LANES_HIGH(v53, v54);
        const __m512d v59 = LANES_EVEN(v55, v56);
        _mm512_storeu_pd((double *)(run + Q3 + 0), v59);
        const __m512d v60 = LANES_ODD(v55, v56);
        _mm512_storeu_pd((double *)(run + 0), v60);
        const __m512d v61 = LANES_EVEN(v57, v58);
        _mm512_storeu_pd((double *)(run + Q + 0), v61);
        const __m512d v62 = LANES_ODD(v57, v58);
        _mm512_storeu_pd((double *)(run + 2 * Q + 0), v62);
        in += step; tab++;
    }
#pragma GCC unroll 1
    for (int n = nb; n > 0; n--) {
        const char *in4 = in + 4 * S;
        char *run = W + *tab;
        const __m512d v0 = _mm512_loadu_pd((const double *)(in4 + S3 - 16));
        const __m512d v4 = _mm512_loadu_pd((const double *)(in + S3 - 16));
        const __m512d v8 = _mm512_add_pd(v0, v4);
        const __m512d v9 = _mm512_sub_pd(v0, v4);
        const __m512d v2 = _mm512_loadu_pd((const double *)(in + S - 16));
        const __m512d v6 = _mm512_loadu_pd((const double *)(in4 + S - 16));
        const __m512d v10 = _mm512_add_pd(v2, v6);
        const __m512d v11 = _mm512_sub_pd(v2, v6);
        const __m512d v1 = _mm512_loadu_pd((const double *)(in - 16));
        const __m512d v5 = _mm512_loadu_pd((const double *)(in4 - 16));
        const __m512d v12 = _mm512_add_pd(v1, v5);
        const __m512d v13 = _mm512_sub_pd(v1, v5);
        const __m512d v3 = _mm512_loadu_pd((const double *)(in + 2 * S - 16));
        const __m512d v7 = _mm512_loadu_pd((const double *)(in4 + 2 * S - 16));
        const __m512d v14 = _mm512_add_pd(v3, v7);
        const __m512d v15 = _mm512_sub_pd(v3, v7);
        const __m512d v16 = _mm512_add_pd(v8, v10);
        const __m512d v17 = _mm512_sub_pd(v8, v10);
        const __m512d v18 = _mm512_add_pd(v12, v14);
        const __m512d v19 = _mm512_sub_pd(v12, v14);
        const __m512d v20 = SWAP(v11);
        const __m512d v21 = _mm512_fmadd_pd(v20, c_quarter_turn, v9);
        const __m512d v22 = _mm512_fnmadd_pd(v20, c_quarter_turn, v9);
        const __m512d v23 = SWAP(v15);
        const __m512d v24 = _mm512_fmadd_pd(v23, c_quarter_turn, v13);
        const __m512d v25 = _mm512_fnmadd_pd(v23, c_quarter_turn, v13);
        const __m512d v26 = _mm512_add_pd(v16, v18);
        const __m512d v27 = _mm512_sub_pd(v16, v18);
        const __m512d v28 = SWAP(v19);
        const __m512d v29 = _mm512_fmadd_pd(v28, c_quarter_turn, v17);
        const __m512d v30 = _mm512_fnmadd_pd(v28, c_quarter_turn, v17);
        const __m512d v31 = SWAP(v24);
        const __m512d v32 = _mm512_fmadd_pd(v31, c_quarter_turn, v24);
        const __m512d v33 = _mm512_fmadd_pd(v32, c_sqrt_half, v21);
        const __m512d v34 = _mm512_fnmadd_pd(v32, c_sqrt_half, v21);
        const __m512d v35 = SWAP(v25);
        const __m512d v36 = _mm512_fnmadd_pd(v35, c_quarter_turn, v25);
        const __m512d v37 = _mm512_fnmadd_pd(v36, c_sqrt_half, v22);
        const __m512d v38 = _mm512_fmadd_pd(v36, c_sqrt_half, v22);
        const __m512d v39 = UNLO(v26, v27);
        const __m512d v40 = UNLO(v33, v34);
        const __m512d v41 = UNLO(v29, v30);
        const __m512d v42 = UNLO(v37, v38);
        const __m512d v43 = LANES_LOW(v39, v40);
        const __m512d v44 = LANES_LOW(v41, v42);
        const __m512d v45 = LANES_HIGH(v39, v40);
        const __m512d v46 = LANES_HIGH(v41, v42);
        const __m512d v47 = LANES_EVEN(v43, v44);
        _mm512_storeu_pd((double *)(run + Q3 + 64), v47);
        const __m512d v48 = LANES_ODD(v43, v44);
        _mm512_storeu_pd((double *)(run + 64), v48);
        const __m512d v49 = LANES_EVEN(v45, v46);
        _mm512_storeu_pd((double *)(run + Q + 64), v49);
        const __m512d v50 = LANES_ODD(v45, v46);
        _mm512_storeu_pd((double *)(run + 2 * Q + 64), v50);
        const __m512d v51 = UNHI(v26, v27);
        const __m512d v52 = UNHI(v33, v34);
        const __m512d v53 = UNHI(v29, v30);
        const __m512d v54 = UNHI(v37, v38);
        const __m512d v55 = LANES_LOW(v51, v52);
        const __m512d v56 = LANES_LOW(v53, v54);
        const __m512d v57 = LANES_HIGH(v51, v52);
        const __m512d v58 = LANES_HIGH(v53, v54);
        const __m512d v59 = LANES_EVEN(v55, v56);
        _mm512_storeu_pd((double *)(run + Q3 + 0), v59);
        const __m512d v60 = LANES_ODD(v55, v56);
        _mm512_storeu_pd((double *)(run + 0), v60);
        const __m512d v61 = LANES_EVEN(v57, v58);
        _mm512_storeu_pd((double *)(run + Q + 0), v61);
        const __m512d v62 = LANES_ODD(v57, v58);
        _mm512_storeu_pd((double *)(run + 2 * Q + 0), v62);
        in += step; tab++;
    }
}
