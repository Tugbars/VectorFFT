/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* zcp_whole_1024_bwd_avx512 - a transform of 1024 points by ZCP, its stages of radix 8, 8, 4, 4
 * in one function.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   The backward DFT of the 1024 interleaved values at in, in natural order. W is the work plane:
 *   out itself, or, where out is also the input, a plane of its own from which the last stage
 *   writes the output.
 *   tab holds the places of the runs of the first stage in the plane: one for the columns around
 *   number 0, na for positive numbers and nb for negative ones. tw holds the records of the later
 *   stages.
 *   The work plane holds complex values in lines of 128 bytes: the real parts of 8 values, then
 *   their imaginary parts. All strides and distances are in bytes.
 *
 * Figures, the widest vector code of the file, each statement once
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             238: 86 add/sub, 6 mul, 146 fused multiply-add, 0 sign flips
 *   shuffles               8
 *   loads / stores         96 / 72
 *   values alive at once   19 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_zcp.exe --isa avx512 --kernel zcp_whole_1024_bwd_avx512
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
static const __m512d K_two = { 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0 };

static inline __attribute__((always_inline)) void first(const char *in, char *W, const size_t *tab, size_t S, size_t Q, size_t step, int na, int nb)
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
static inline __attribute__((always_inline)) void middle4(char *io, const char *tw, size_t S, int G)
{
    const size_t S3 = 3 * S;
    for (;;) {
        const char *const t0 = tw;
#pragma GCC unroll 1
        for (size_t i = S / 256; i; i--) {
            const __m512d v2 = _mm512_loadu_pd((const double *)(io + S + 0));
            const __m512d v6 = _mm512_loadu_pd((const double *)(io + S3 + 0));
            const __m512d v12 = _mm512_add_pd(v2, v6);
            const __m512d v3 = _mm512_loadu_pd((const double *)(io + S + 64));
            const __m512d v7 = _mm512_loadu_pd((const double *)(io + S3 + 64));
            const __m512d v13 = _mm512_add_pd(v3, v7);
            const __m512d v14 = _mm512_sub_pd(v2, v6);
            const __m512d v15 = _mm512_sub_pd(v3, v7);
            const __m512d v9 = _mm512_loadu_pd((const double *)(tw + 64));
            const __m512d v16 = _mm512_fnmadd_pd(v9, v15, v12);
            const __m512d v17 = _mm512_fmadd_pd(v9, v14, v13);
            const __m512d v18 = _mm512_fnmadd_pd(v9, v13, v14);
            const __m512d v19 = _mm512_fmadd_pd(v9, v12, v15);
            const __m512d v4 = _mm512_loadu_pd((const double *)(io + 2 * S + 0));
            const __m512d v10 = _mm512_loadu_pd((const double *)(tw + 128));
            const __m512d v20 = _mm512_mul_pd(v4, v10);
            const __m512d v5 = _mm512_loadu_pd((const double *)(io + 2 * S + 64));
            const __m512d v11 = _mm512_loadu_pd((const double *)(tw + 192));
            const __m512d v21 = _mm512_fnmadd_pd(v5, v11, v20);
            const __m512d v22 = _mm512_mul_pd(v5, v10);
            const __m512d v23 = _mm512_fmadd_pd(v4, v11, v22);
            const __m512d v0 = _mm512_loadu_pd((const double *)(io + 0));
            const __m512d v24 = _mm512_add_pd(v21, v0);
            const __m512d v1 = _mm512_loadu_pd((const double *)(io + 64));
            const __m512d v25 = _mm512_add_pd(v23, v1);
            const __m512d v26 = _mm512_sub_pd(v21, v0);
            const __m512d v27 = _mm512_sub_pd(v23, v1);
            const __m512d v8 = _mm512_loadu_pd((const double *)(tw + 0));
            const __m512d v28 = _mm512_fmadd_pd(v8, v16, v24);
            const __m512d v29 = _mm512_fmadd_pd(v8, v17, v25);
            const __m512d v30 = _mm512_fnmadd_pd(v8, v16, v24);
            const __m512d v31 = _mm512_fnmadd_pd(v8, v17, v25);
            const __m512d v32 = _mm512_fmsub_pd(v8, v19, v26);
            const __m512d v33 = _mm512_fnmsub_pd(v8, v18, v27);
            const __m512d v34 = _mm512_fnmsub_pd(v8, v19, v26);
            const __m512d v35 = _mm512_fmsub_pd(v8, v18, v27);
            _mm512_storeu_pd((double *)(io + 0), v28);
            _mm512_storeu_pd((double *)(io + 64), v29);
            _mm512_storeu_pd((double *)(io + S + 0), v32);
            _mm512_storeu_pd((double *)(io + S + 64), v33);
            _mm512_storeu_pd((double *)(io + 2 * S + 0), v30);
            _mm512_storeu_pd((double *)(io + 2 * S + 64), v31);
            _mm512_storeu_pd((double *)(io + S3 + 0), v34);
            _mm512_storeu_pd((double *)(io + S3 + 64), v35);
            const __m512d v38 = _mm512_loadu_pd((const double *)(io + S + 128));
            const __m512d v42 = _mm512_loadu_pd((const double *)(io + S3 + 128));
            const __m512d v48 = _mm512_add_pd(v38, v42);
            const __m512d v39 = _mm512_loadu_pd((const double *)(io + S + 192));
            const __m512d v43 = _mm512_loadu_pd((const double *)(io + S3 + 192));
            const __m512d v49 = _mm512_add_pd(v39, v43);
            const __m512d v50 = _mm512_sub_pd(v38, v42);
            const __m512d v51 = _mm512_sub_pd(v39, v43);
            const __m512d v45 = _mm512_loadu_pd((const double *)(tw + 320));
            const __m512d v52 = _mm512_fnmadd_pd(v45, v51, v48);
            const __m512d v53 = _mm512_fmadd_pd(v45, v50, v49);
            const __m512d v54 = _mm512_fnmadd_pd(v45, v49, v50);
            const __m512d v55 = _mm512_fmadd_pd(v45, v48, v51);
            const __m512d v40 = _mm512_loadu_pd((const double *)(io + 2 * S + 128));
            const __m512d v46 = _mm512_loadu_pd((const double *)(tw + 384));
            const __m512d v56 = _mm512_mul_pd(v40, v46);
            const __m512d v41 = _mm512_loadu_pd((const double *)(io + 2 * S + 192));
            const __m512d v47 = _mm512_loadu_pd((const double *)(tw + 448));
            const __m512d v57 = _mm512_fnmadd_pd(v41, v47, v56);
            const __m512d v58 = _mm512_mul_pd(v41, v46);
            const __m512d v59 = _mm512_fmadd_pd(v40, v47, v58);
            const __m512d v36 = _mm512_loadu_pd((const double *)(io + 128));
            const __m512d v60 = _mm512_add_pd(v57, v36);
            const __m512d v37 = _mm512_loadu_pd((const double *)(io + 192));
            const __m512d v61 = _mm512_add_pd(v59, v37);
            const __m512d v62 = _mm512_sub_pd(v57, v36);
            const __m512d v63 = _mm512_sub_pd(v59, v37);
            const __m512d v44 = _mm512_loadu_pd((const double *)(tw + 256));
            const __m512d v64 = _mm512_fmadd_pd(v44, v52, v60);
            const __m512d v65 = _mm512_fmadd_pd(v44, v53, v61);
            const __m512d v66 = _mm512_fnmadd_pd(v44, v52, v60);
            const __m512d v67 = _mm512_fnmadd_pd(v44, v53, v61);
            const __m512d v68 = _mm512_fmsub_pd(v44, v55, v62);
            const __m512d v69 = _mm512_fnmsub_pd(v44, v54, v63);
            const __m512d v70 = _mm512_fnmsub_pd(v44, v55, v62);
            const __m512d v71 = _mm512_fmsub_pd(v44, v54, v63);
            _mm512_storeu_pd((double *)(io + 128), v64);
            _mm512_storeu_pd((double *)(io + 192), v65);
            _mm512_storeu_pd((double *)(io + S + 128), v68);
            _mm512_storeu_pd((double *)(io + S + 192), v69);
            _mm512_storeu_pd((double *)(io + 2 * S + 128), v66);
            _mm512_storeu_pd((double *)(io + 2 * S + 192), v67);
            _mm512_storeu_pd((double *)(io + S3 + 128), v70);
            _mm512_storeu_pd((double *)(io + S3 + 192), v71);
            io += 256; tw += 512;
        }
        if (!--G) return;
        io += 3 * S; tw = t0;
    }
}
static inline __attribute__((always_inline)) void middle8(char *io, const char *tw, size_t S, int G)
{
    char *io4 = io + 4 * S;
    const size_t S3 = 3 * S;
    for (;;) {
        const char *const t0 = tw;
#pragma GCC unroll 1
        for (size_t i = S / 128; i; i--) {
            const __m512d v2 = _mm512_loadu_pd((const double *)(io + S + 0));
            const __m512d v14 = _mm512_loadu_pd((const double *)(io4 + S3 + 0));
            const __m512d v25 = _mm512_add_pd(v2, v14);
            const __m512d v3 = _mm512_loadu_pd((const double *)(io + S + 64));
            const __m512d v15 = _mm512_loadu_pd((const double *)(io4 + S3 + 64));
            const __m512d v26 = _mm512_add_pd(v3, v15);
            const __m512d v27 = _mm512_sub_pd(v2, v14);
            const __m512d v28 = _mm512_sub_pd(v3, v15);
            const __m512d v17 = _mm512_loadu_pd((const double *)(tw + 64));
            const __m512d v29 = _mm512_fnmadd_pd(v17, v28, v25);
            const __m512d v30 = _mm512_fmadd_pd(v17, v27, v26);
            const __m512d v31 = _mm512_fnmadd_pd(v17, v26, v27);
            const __m512d v32 = _mm512_fmadd_pd(v17, v25, v28);
            const __m512d v6 = _mm512_loadu_pd((const double *)(io + S3 + 0));
            const __m512d v10 = _mm512_loadu_pd((const double *)(io4 + S + 0));
            const __m512d v33 = _mm512_add_pd(v6, v10);
            const __m512d v7 = _mm512_loadu_pd((const double *)(io + S3 + 64));
            const __m512d v11 = _mm512_loadu_pd((const double *)(io4 + S + 64));
            const __m512d v34 = _mm512_add_pd(v7, v11);
            const __m512d v35 = _mm512_sub_pd(v6, v10);
            const __m512d v36 = _mm512_sub_pd(v7, v11);
            const __m512d v19 = _mm512_loadu_pd((const double *)(tw + 192));
            const __m512d v37 = _mm512_fnmadd_pd(v19, v36, v33);
            const __m512d v38 = _mm512_fmadd_pd(v19, v35, v34);
            const __m512d v39 = _mm512_fnmadd_pd(v19, v34, v35);
            const __m512d v40 = _mm512_fmadd_pd(v19, v33, v36);
            const __m512d v18 = _mm512_loadu_pd((const double *)(tw + 128));
            const __m512d v41 = _mm512_fmadd_pd(v18, v37, v29);
            const __m512d v42 = _mm512_fmadd_pd(v18, v38, v30);
            const __m512d v43 = _mm512_fnmadd_pd(v18, v37, v29);
            const __m512d v44 = _mm512_fnmadd_pd(v18, v38, v30);
            const __m512d v45 = _mm512_fmadd_pd(v18, v39, v31);
            const __m512d v46 = _mm512_fmadd_pd(v18, v40, v32);
            const __m512d v47 = _mm512_fnmadd_pd(v18, v39, v31);
            const __m512d v48 = _mm512_fnmadd_pd(v18, v40, v32);
            const __m512d v49 = _mm512_add_pd(v43, v46);
            const __m512d v50 = _mm512_sub_pd(v44, v45);
            const __m512d v51 = _mm512_sub_pd(v43, v46);
            const __m512d v52 = _mm512_add_pd(v44, v45);
            const __m512d v4 = _mm512_loadu_pd((const double *)(io + 2 * S + 0));
            const __m512d v12 = _mm512_loadu_pd((const double *)(io4 + 2 * S + 0));
            const __m512d v53 = _mm512_add_pd(v4, v12);
            const __m512d v5 = _mm512_loadu_pd((const double *)(io + 2 * S + 64));
            const __m512d v13 = _mm512_loadu_pd((const double *)(io4 + 2 * S + 64));
            const __m512d v54 = _mm512_add_pd(v5, v13);
            const __m512d v55 = _mm512_sub_pd(v4, v12);
            const __m512d v56 = _mm512_sub_pd(v5, v13);
            const __m512d v22 = _mm512_loadu_pd((const double *)(tw + 384));
            const __m512d v57 = _mm512_fnmadd_pd(v22, v56, v53);
            const __m512d v58 = _mm512_fmadd_pd(v22, v55, v54);
            const __m512d v59 = _mm512_fnmadd_pd(v22, v54, v55);
            const __m512d v60 = _mm512_fmadd_pd(v22, v53, v56);
            const __m512d v8 = _mm512_loadu_pd((const double *)(io4 + 0));
            const __m512d v23 = _mm512_loadu_pd((const double *)(tw + 448));
            const __m512d v61 = _mm512_mul_pd(v8, v23);
            const __m512d v9 = _mm512_loadu_pd((const double *)(io4 + 64));
            const __m512d v24 = _mm512_loadu_pd((const double *)(tw + 512));
            const __m512d v62 = _mm512_fnmadd_pd(v9, v24, v61);
            const __m512d v63 = _mm512_mul_pd(v9, v23);
            const __m512d v64 = _mm512_fmadd_pd(v8, v24, v63);
            const __m512d v0 = _mm512_loadu_pd((const double *)(io + 0));
            const __m512d v65 = _mm512_add_pd(v62, v0);
            const __m512d v1 = _mm512_loadu_pd((const double *)(io + 64));
            const __m512d v66 = _mm512_add_pd(v64, v1);
            const __m512d v67 = _mm512_sub_pd(v62, v0);
            const __m512d v68 = _mm512_sub_pd(v64, v1);
            const __m512d v21 = _mm512_loadu_pd((const double *)(tw + 320));
            const __m512d v69 = _mm512_fmadd_pd(v21, v57, v65);
            const __m512d v70 = _mm512_fmadd_pd(v21, v58, v66);
            const __m512d v71 = _mm512_fnmadd_pd(v21, v57, v65);
            const __m512d v72 = _mm512_fnmadd_pd(v21, v58, v66);
            const __m512d v73 = _mm512_fmsub_pd(v21, v60, v67);
            const __m512d v74 = _mm512_fnmsub_pd(v21, v59, v68);
            const __m512d v75 = _mm512_fnmsub_pd(v21, v60, v67);
            const __m512d v76 = _mm512_fmsub_pd(v21, v59, v68);
            const __m512d v16 = _mm512_loadu_pd((const double *)(tw + 0));
            const __m512d v77 = _mm512_fmadd_pd(v16, v41, v69);
            const __m512d v78 = _mm512_fmadd_pd(v16, v42, v70);
            const __m512d v79 = _mm512_fnmadd_pd(v16, v41, v69);
            const __m512d v80 = _mm512_fnmadd_pd(v16, v42, v70);
            const __m512d v81 = _mm512_fmadd_pd(v16, v48, v71);
            const __m512d v82 = _mm512_fnmadd_pd(v16, v47, v72);
            const __m512d v83 = _mm512_fnmadd_pd(v16, v48, v71);
            const __m512d v84 = _mm512_fmadd_pd(v16, v47, v72);
            const __m512d v20 = _mm512_loadu_pd((const double *)(tw + 256));
            const __m512d v85 = _mm512_fmadd_pd(v20, v49, v73);
            const __m512d v86 = _mm512_fmadd_pd(v20, v50, v74);
            const __m512d v87 = _mm512_fnmadd_pd(v20, v49, v73);
            const __m512d v88 = _mm512_fnmadd_pd(v20, v50, v74);
            const __m512d v89 = _mm512_fmadd_pd(v20, v51, v75);
            const __m512d v90 = _mm512_fmadd_pd(v20, v52, v76);
            const __m512d v91 = _mm512_fnmadd_pd(v20, v51, v75);
            const __m512d v92 = _mm512_fnmadd_pd(v20, v52, v76);
            _mm512_storeu_pd((double *)(io + 0), v77);
            _mm512_storeu_pd((double *)(io + 64), v78);
            _mm512_storeu_pd((double *)(io4 + 0), v79);
            _mm512_storeu_pd((double *)(io4 + 64), v80);
            _mm512_storeu_pd((double *)(io + 2 * S + 0), v81);
            _mm512_storeu_pd((double *)(io + 2 * S + 64), v82);
            _mm512_storeu_pd((double *)(io4 + 2 * S + 0), v83);
            _mm512_storeu_pd((double *)(io4 + 2 * S + 64), v84);
            _mm512_storeu_pd((double *)(io + S + 0), v85);
            _mm512_storeu_pd((double *)(io + S + 64), v86);
            _mm512_storeu_pd((double *)(io4 + S + 0), v87);
            _mm512_storeu_pd((double *)(io4 + S + 64), v88);
            _mm512_storeu_pd((double *)(io + S3 + 0), v91);
            _mm512_storeu_pd((double *)(io + S3 + 64), v92);
            _mm512_storeu_pd((double *)(io4 + S3 + 0), v89);
            _mm512_storeu_pd((double *)(io4 + S3 + 64), v90);
            io += 128; io4 += 128; tw += 576;
        }
        if (!--G) return;
        io += 7 * S; io4 += 7 * S; tw = t0;
    }
}
static inline __attribute__((always_inline)) void last(char *io, const char *tw, size_t S, int n)
{
    const size_t S3 = 3 * S;
    __m512d c_two = K_two; __asm__("" : "+v"(c_two));
#pragma GCC unroll 1
    for (; n; n--) {
        const __m512d v2 = _mm512_loadu_pd((const double *)(io + S + 0));
        const __m512d v6 = _mm512_loadu_pd((const double *)(io + S3 + 0));
        const __m512d v12 = _mm512_add_pd(v2, v6);
        const __m512d v3 = _mm512_loadu_pd((const double *)(io + S + 64));
        const __m512d v7 = _mm512_loadu_pd((const double *)(io + S3 + 64));
        const __m512d v13 = _mm512_add_pd(v3, v7);
        const __m512d v14 = _mm512_sub_pd(v2, v6);
        const __m512d v15 = _mm512_sub_pd(v3, v7);
        const __m512d v9 = _mm512_loadu_pd((const double *)(tw + 64));
        const __m512d v16 = _mm512_fnmadd_pd(v9, v15, v12);
        const __m512d v17 = _mm512_fmadd_pd(v9, v14, v13);
        const __m512d v18 = _mm512_fnmadd_pd(v9, v13, v14);
        const __m512d v19 = _mm512_fmadd_pd(v9, v12, v15);
        const __m512d v4 = _mm512_loadu_pd((const double *)(io + 2 * S + 0));
        const __m512d v10 = _mm512_loadu_pd((const double *)(tw + 128));
        const __m512d v0 = _mm512_loadu_pd((const double *)(io + 0));
        const __m512d v20 = _mm512_fmadd_pd(v4, v10, v0);
        const __m512d v5 = _mm512_loadu_pd((const double *)(io + 2 * S + 64));
        const __m512d v11 = _mm512_loadu_pd((const double *)(tw + 192));
        const __m512d v21 = _mm512_fnmadd_pd(v5, v11, v20);
        const __m512d v1 = _mm512_loadu_pd((const double *)(io + 64));
        const __m512d v22 = _mm512_fmadd_pd(v5, v10, v1);
        const __m512d v23 = _mm512_fmadd_pd(v4, v11, v22);
        const __m512d v24 = _mm512_fnmadd_pd(c_two, v0, v21);
        const __m512d v25 = _mm512_fnmadd_pd(c_two, v1, v23);
        const __m512d v8 = _mm512_loadu_pd((const double *)(tw + 0));
        const __m512d v26 = _mm512_fmadd_pd(v8, v16, v21);
        const __m512d v27 = _mm512_fmadd_pd(v8, v17, v23);
        const __m512d v28 = _mm512_fnmadd_pd(v8, v16, v21);
        const __m512d v29 = _mm512_fnmadd_pd(v8, v17, v23);
        const __m512d v30 = _mm512_fmsub_pd(v8, v19, v24);
        const __m512d v31 = _mm512_fnmsub_pd(v8, v18, v25);
        const __m512d v32 = _mm512_fnmsub_pd(v8, v19, v24);
        const __m512d v33 = _mm512_fmsub_pd(v8, v18, v25);
        const __m512d v34 = UNLO(v27, v26);
        const __m512d v35 = UNHI(v27, v26);
        _mm512_storeu_pd((double *)(io + 0), v34);
        _mm512_storeu_pd((double *)(io + 64), v35);
        const __m512d v36 = UNLO(v31, v30);
        const __m512d v37 = UNHI(v31, v30);
        _mm512_storeu_pd((double *)(io + S + 0), v36);
        _mm512_storeu_pd((double *)(io + S + 64), v37);
        const __m512d v38 = UNLO(v29, v28);
        const __m512d v39 = UNHI(v29, v28);
        _mm512_storeu_pd((double *)(io + 2 * S + 0), v38);
        _mm512_storeu_pd((double *)(io + 2 * S + 64), v39);
        const __m512d v40 = UNLO(v33, v32);
        const __m512d v41 = UNHI(v33, v32);
        _mm512_storeu_pd((double *)(io + S3 + 0), v40);
        _mm512_storeu_pd((double *)(io + S3 + 64), v41);
        io += 128; tw += 256;
    }
}
static inline __attribute__((always_inline)) void last_out(const char *in, char *out, const char *tw, size_t S)
{
    const size_t S3 = 3 * S;
    __m512d c_two = K_two; __asm__("" : "+v"(c_two));
#pragma GCC unroll 1
    for (size_t i = S / 128; i; i--) {
        const __m512d v2 = _mm512_loadu_pd((const double *)(in + S + 0));
        const __m512d v6 = _mm512_loadu_pd((const double *)(in + S3 + 0));
        const __m512d v12 = _mm512_add_pd(v2, v6);
        const __m512d v3 = _mm512_loadu_pd((const double *)(in + S + 64));
        const __m512d v7 = _mm512_loadu_pd((const double *)(in + S3 + 64));
        const __m512d v13 = _mm512_add_pd(v3, v7);
        const __m512d v14 = _mm512_sub_pd(v2, v6);
        const __m512d v15 = _mm512_sub_pd(v3, v7);
        const __m512d v9 = _mm512_loadu_pd((const double *)(tw + 64));
        const __m512d v16 = _mm512_fnmadd_pd(v9, v15, v12);
        const __m512d v17 = _mm512_fmadd_pd(v9, v14, v13);
        const __m512d v18 = _mm512_fnmadd_pd(v9, v13, v14);
        const __m512d v19 = _mm512_fmadd_pd(v9, v12, v15);
        const __m512d v4 = _mm512_loadu_pd((const double *)(in + 2 * S + 0));
        const __m512d v10 = _mm512_loadu_pd((const double *)(tw + 128));
        const __m512d v0 = _mm512_loadu_pd((const double *)(in + 0));
        const __m512d v20 = _mm512_fmadd_pd(v4, v10, v0);
        const __m512d v5 = _mm512_loadu_pd((const double *)(in + 2 * S + 64));
        const __m512d v11 = _mm512_loadu_pd((const double *)(tw + 192));
        const __m512d v21 = _mm512_fnmadd_pd(v5, v11, v20);
        const __m512d v1 = _mm512_loadu_pd((const double *)(in + 64));
        const __m512d v22 = _mm512_fmadd_pd(v5, v10, v1);
        const __m512d v23 = _mm512_fmadd_pd(v4, v11, v22);
        const __m512d v24 = _mm512_fnmadd_pd(c_two, v0, v21);
        const __m512d v25 = _mm512_fnmadd_pd(c_two, v1, v23);
        const __m512d v8 = _mm512_loadu_pd((const double *)(tw + 0));
        const __m512d v26 = _mm512_fmadd_pd(v8, v16, v21);
        const __m512d v27 = _mm512_fmadd_pd(v8, v17, v23);
        const __m512d v28 = _mm512_fnmadd_pd(v8, v16, v21);
        const __m512d v29 = _mm512_fnmadd_pd(v8, v17, v23);
        const __m512d v30 = _mm512_fmsub_pd(v8, v19, v24);
        const __m512d v31 = _mm512_fnmsub_pd(v8, v18, v25);
        const __m512d v32 = _mm512_fnmsub_pd(v8, v19, v24);
        const __m512d v33 = _mm512_fmsub_pd(v8, v18, v25);
        const __m512d v34 = UNLO(v27, v26);
        const __m512d v35 = UNHI(v27, v26);
        _mm512_storeu_pd((double *)(out + 0), v34);
        _mm512_storeu_pd((double *)(out + 64), v35);
        const __m512d v36 = UNLO(v31, v30);
        const __m512d v37 = UNHI(v31, v30);
        _mm512_storeu_pd((double *)(out + S + 0), v36);
        _mm512_storeu_pd((double *)(out + S + 64), v37);
        const __m512d v38 = UNLO(v29, v28);
        const __m512d v39 = UNHI(v29, v28);
        _mm512_storeu_pd((double *)(out + 2 * S + 0), v38);
        _mm512_storeu_pd((double *)(out + 2 * S + 64), v39);
        const __m512d v40 = UNLO(v33, v32);
        const __m512d v41 = UNHI(v33, v32);
        _mm512_storeu_pd((double *)(out + S3 + 0), v40);
        _mm512_storeu_pd((double *)(out + S3 + 64), v41);
        in += 128; out += 128; tw += 256;
    }
}

void zcp_whole_1024_bwd_avx512(const char *in, char *W, char *out, const size_t *tab, int na, int nb, const char *tw)
{
    first(in, W, tab, 2048, 4096, 64, na, nb);
    middle8(W, tw, 128, 16);
    middle4(W, tw + 576, 1024, 4);
    if (W == out) last(W, tw + 2624, 4096, 32);
    else last_out(W, out, tw + 2624, 4096);
}
