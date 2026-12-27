/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix8_zcp_first4_bwd_avx2_f32 - the first stage of ZCP, of radix 8, for a transform whose last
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
 *   The work plane holds complex values in lines of 64 bytes: the real parts of 8 values, then
 *   their imaginary parts. All strides and distances are in bytes.
 *   The 8 values of a line are the elements 0, 1, 4, 5, 2, 3, 6, 7 of a group of 8, so the
 *   conversion from and to interleaved values takes only shuffles within the 16-byte lanes.
 *   The stages between the first and the last one serve both directions: the backward transform
 *   is the forward one with the real and the imaginary parts exchanged at both ends, and this
 *   kernel does the exchange at its end.
 *
 * Figures, one turn of the loop: 4 columns
 *   register width         256 bits (ymm): 8 floats in a register, 16 registers
 *   arithmetic             26: 5 add/sub, 0 mul, 21 fused multiply-add, 0 sign flips
 *   shuffles               29
 *   loads / stores         8 / 16
 *   values alive at once   12 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_zcp.exe --isa avx2_f32 --kernel radix8_zcp_first4_bwd_avx2_f32
 */
#include <immintrin.h>
#include <stddef.h>
/* The order of the statements decides which operations the core finds ready at one time. GCC's
 * scheduling after the register allocation would change it. */
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize("no-schedule-insns2")
#endif
/* shuffles, those within the 16-byte lanes in the forms that run on two ports */
#define UNLO(a, b) \
    _mm256_castsi256_ps(_mm256_unpacklo_epi32(_mm256_castps_si256(a), _mm256_castps_si256(b)))
#define UNHI(a, b) \
    _mm256_castsi256_ps(_mm256_unpackhi_epi32(_mm256_castps_si256(a), _mm256_castps_si256(b)))
#define PAIRLO(a, b) \
    _mm256_castsi256_ps(_mm256_unpacklo_epi64(_mm256_castps_si256(a), _mm256_castps_si256(b)))
#define PAIRHI(a, b) \
    _mm256_castsi256_ps(_mm256_unpackhi_epi64(_mm256_castps_si256(a), _mm256_castps_si256(b)))
#define SWAP(a) _mm256_castsi256_ps(_mm256_shuffle_epi32(_mm256_castps_si256(a), 0xB1))
/* 4 values of a cyclic array: the one at last, which is its last one, and its first 3 */
static inline __attribute__((always_inline)) __m256 wrapped_1(const char *last, const char *start)
{
    const __m128 low = _mm_castsi128_ps(_mm_loadl_epi64((const __m128i *)last));
    return _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadh_pi(low, (const __m64 *)start)),
                                _mm_loadu_ps((const float *)(start + 8)), 1);
}
/* one, by reference: a multiply-add by it stays one */
extern const float zcp_one_avx2_f32[8];
#define K_one (*(const __m256 *)zcp_one_avx2_f32)
static const __m256 K_quarter_turn = { -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f };
static const __m256 K_sqrt_half = { 0.70710678f, 0.70710678f, 0.70710678f, 0.70710678f, 0.70710678f, 0.70710678f, 0.70710678f, 0.70710678f };

void radix8_zcp_first4_bwd_avx2_f32(const char *in, char *W, const size_t *tab, size_t S, size_t Q, size_t step, int na, int nb)
{
    const size_t S3 = 3 * S;
    const size_t Q3 = 3 * Q;
    __m256 c_one = K_one; __asm__("" : "+x"(c_one));
    __m256 c_quarter_turn = K_quarter_turn; __asm__("" : "+x"(c_quarter_turn));
    __m256 c_sqrt_half = K_sqrt_half; __asm__("" : "+x"(c_sqrt_half));
#pragma GCC unroll 1
    for (int n = 1; n > 0; n--) {
        const char *in4 = in + 4 * S;
        const char *in8 = in + 8 * S;
        char *run = W + *tab;
        const __m256 v3 = _mm256_loadu_ps((const float *)(in + S3 - 8));
        const __m256 v7 = _mm256_loadu_ps((const float *)(in4 + S3 - 8));
        const __m256 v15 = _mm256_fmsub_ps(v3, c_one, v7);
        const __m256 v2 = _mm256_loadu_ps((const float *)(in + 2 * S - 8));
        const __m256 v6 = _mm256_loadu_ps((const float *)(in4 + 2 * S - 8));
        const __m256 v11 = _mm256_fmsub_ps(v2, c_one, v6);
        const __m256 v10 = _mm256_fmadd_ps(v2, c_one, v6);
        const __m256 v14 = _mm256_fmadd_ps(v3, c_one, v7);
        const __m256 v1 = _mm256_loadu_ps((const float *)(in + S - 8));
        const __m256 v5 = _mm256_loadu_ps((const float *)(in4 + S - 8));
        const __m256 v13 = _mm256_sub_ps(v1, v5);
        const __m256 v12 = _mm256_add_ps(v1, v5);
        const __m256 v20 = SWAP(v11);
        const __m256 v0 = wrapped_1(in8 - 8, in + 0);
        const __m256 v4 = _mm256_loadu_ps((const float *)(in4 - 8));
        const __m256 v9 = _mm256_fmsub_ps(v0, c_one, v4);
        const __m256 v23 = SWAP(v15);
        const __m256 v25 = _mm256_fnmadd_ps(v23, c_quarter_turn, v13);
        const __m256 v24 = _mm256_fmadd_ps(v23, c_quarter_turn, v13);
        const __m256 v31 = SWAP(v24);
        const __m256 v22 = _mm256_fnmadd_ps(v20, c_quarter_turn, v9);
        const __m256 v35 = SWAP(v25);
        const __m256 v36 = _mm256_fnmadd_ps(v35, c_quarter_turn, v25);
        const __m256 v38 = _mm256_fmadd_ps(v36, c_sqrt_half, v22);
        const __m256 v21 = _mm256_fmadd_ps(v20, c_quarter_turn, v9);
        const __m256 v19 = _mm256_fmsub_ps(v12, c_one, v14);
        const __m256 v32 = _mm256_fmadd_ps(v31, c_quarter_turn, v24);
        const __m256 v18 = _mm256_add_ps(v12, v14);
        const __m256 v8 = _mm256_fmadd_ps(v0, c_one, v4);
        const __m256 v17 = _mm256_fmsub_ps(v8, c_one, v10);
        const __m256 v28 = SWAP(v19);
        const __m256 v30 = _mm256_fnmadd_ps(v28, c_quarter_turn, v17);
        const __m256 v37 = _mm256_fnmadd_ps(v36, c_sqrt_half, v22);
        const __m256 v16 = _mm256_add_ps(v8, v10);
        const __m256 v33 = _mm256_fmadd_ps(v32, c_sqrt_half, v21);
        const __m256 v34 = _mm256_fnmadd_ps(v32, c_sqrt_half, v21);
        const __m256 v27 = _mm256_fmsub_ps(v16, c_one, v18);
        const __m256 v44 = UNLO(v30, v38);
        const __m256 v29 = _mm256_fmadd_ps(v28, c_quarter_turn, v17);
        const __m256 v26 = _mm256_add_ps(v16, v18);
        const __m256 v43 = UNLO(v29, v37);
        const __m256 v45 = PAIRLO(v43, v44);
        const __m256 v46 = PAIRHI(v43, v44);
        const __m256 v39 = UNLO(v26, v33);
        _mm_storeu_ps((float *)(run + Q + 16), _mm256_extractf128_ps(v46, 1));
        const __m256 v51 = UNHI(v29, v37);
        _mm_storeu_ps((float *)(run + Q + 48), _mm256_extractf128_ps(v45, 1));
        const __m256 v48 = UNHI(v27, v34);
        const __m256 v40 = UNLO(v27, v34);
        const __m256 v41 = PAIRLO(v39, v40);
        _mm_storeu_ps((float *)(run + Q3 + 32), _mm256_castps256_ps128(v41));
        const __m256 v47 = UNHI(v26, v33);
        const __m256 v42 = PAIRHI(v39, v40);
        _mm_storeu_ps((float *)(run + Q + 0), _mm256_extractf128_ps(v42, 1));
        const __m256 v52 = UNHI(v30, v38);
        const __m256 v49 = PAIRLO(v47, v48);
        _mm_storeu_ps((float *)(run + Q3 + 48), _mm256_castps256_ps128(v45));
        _mm_storeu_ps((float *)(run + Q3 + 16), _mm256_castps256_ps128(v46));
        _mm_storeu_ps((float *)(run + Q3 + 0), _mm256_castps256_ps128(v42));
        _mm_storeu_ps((float *)(run + Q + 32), _mm256_extractf128_ps(v41, 1));
        const __m256 v54 = PAIRHI(v51, v52);
        _mm_storeu_ps((float *)(run + 16), _mm256_castps256_ps128(v54));
        _mm_storeu_ps((float *)(run + 2 * Q + 32), _mm256_extractf128_ps(v49, 1));
        _mm_storeu_ps((float *)(run + 32), _mm256_castps256_ps128(v49));
        const __m256 v53 = PAIRLO(v51, v52);
        _mm_storeu_ps((float *)(run + 2 * Q + 48), _mm256_extractf128_ps(v53, 1));
        const __m256 v50 = PAIRHI(v47, v48);
        _mm_storeu_ps((float *)(run + 2 * Q + 0), _mm256_extractf128_ps(v50, 1));
        _mm_storeu_ps((float *)(run + 2 * Q + 16), _mm256_extractf128_ps(v54, 1));
        _mm_storeu_ps((float *)(run + 48), _mm256_castps256_ps128(v53));
        _mm_storeu_ps((float *)(run + 0), _mm256_castps256_ps128(v50));
        in += step; tab++;
    }
#pragma GCC unroll 1
    for (int n = na; n > 0; n--) {
        const char *in4 = in + 4 * S;
        char *run = W + *tab;
        const __m256 v3 = _mm256_loadu_ps((const float *)(in + S3 - 8));
        const __m256 v7 = _mm256_loadu_ps((const float *)(in4 + S3 - 8));
        const __m256 v15 = _mm256_fmsub_ps(v3, c_one, v7);
        const __m256 v2 = _mm256_loadu_ps((const float *)(in + 2 * S - 8));
        const __m256 v6 = _mm256_loadu_ps((const float *)(in4 + 2 * S - 8));
        const __m256 v11 = _mm256_fmsub_ps(v2, c_one, v6);
        const __m256 v10 = _mm256_fmadd_ps(v2, c_one, v6);
        const __m256 v14 = _mm256_fmadd_ps(v3, c_one, v7);
        const __m256 v1 = _mm256_loadu_ps((const float *)(in + S - 8));
        const __m256 v5 = _mm256_loadu_ps((const float *)(in4 + S - 8));
        const __m256 v13 = _mm256_sub_ps(v1, v5);
        const __m256 v12 = _mm256_add_ps(v1, v5);
        const __m256 v20 = SWAP(v11);
        const __m256 v0 = _mm256_loadu_ps((const float *)(in - 8));
        const __m256 v4 = _mm256_loadu_ps((const float *)(in4 - 8));
        const __m256 v9 = _mm256_fmsub_ps(v0, c_one, v4);
        const __m256 v23 = SWAP(v15);
        const __m256 v25 = _mm256_fnmadd_ps(v23, c_quarter_turn, v13);
        const __m256 v24 = _mm256_fmadd_ps(v23, c_quarter_turn, v13);
        const __m256 v31 = SWAP(v24);
        const __m256 v22 = _mm256_fnmadd_ps(v20, c_quarter_turn, v9);
        const __m256 v35 = SWAP(v25);
        const __m256 v36 = _mm256_fnmadd_ps(v35, c_quarter_turn, v25);
        const __m256 v38 = _mm256_fmadd_ps(v36, c_sqrt_half, v22);
        const __m256 v21 = _mm256_fmadd_ps(v20, c_quarter_turn, v9);
        const __m256 v19 = _mm256_fmsub_ps(v12, c_one, v14);
        const __m256 v32 = _mm256_fmadd_ps(v31, c_quarter_turn, v24);
        const __m256 v18 = _mm256_add_ps(v12, v14);
        const __m256 v8 = _mm256_fmadd_ps(v0, c_one, v4);
        const __m256 v17 = _mm256_fmsub_ps(v8, c_one, v10);
        const __m256 v28 = SWAP(v19);
        const __m256 v30 = _mm256_fnmadd_ps(v28, c_quarter_turn, v17);
        const __m256 v37 = _mm256_fnmadd_ps(v36, c_sqrt_half, v22);
        const __m256 v16 = _mm256_add_ps(v8, v10);
        const __m256 v33 = _mm256_fmadd_ps(v32, c_sqrt_half, v21);
        const __m256 v34 = _mm256_fnmadd_ps(v32, c_sqrt_half, v21);
        const __m256 v27 = _mm256_fmsub_ps(v16, c_one, v18);
        const __m256 v44 = UNLO(v30, v38);
        const __m256 v29 = _mm256_fmadd_ps(v28, c_quarter_turn, v17);
        const __m256 v26 = _mm256_add_ps(v16, v18);
        const __m256 v43 = UNLO(v29, v37);
        const __m256 v45 = PAIRLO(v43, v44);
        const __m256 v46 = PAIRHI(v43, v44);
        const __m256 v39 = UNLO(v26, v33);
        _mm_storeu_ps((float *)(run + Q + 16), _mm256_extractf128_ps(v46, 1));
        const __m256 v51 = UNHI(v29, v37);
        _mm_storeu_ps((float *)(run + Q + 48), _mm256_extractf128_ps(v45, 1));
        const __m256 v48 = UNHI(v27, v34);
        const __m256 v40 = UNLO(v27, v34);
        const __m256 v41 = PAIRLO(v39, v40);
        _mm_storeu_ps((float *)(run + Q3 + 32), _mm256_castps256_ps128(v41));
        const __m256 v47 = UNHI(v26, v33);
        const __m256 v42 = PAIRHI(v39, v40);
        _mm_storeu_ps((float *)(run + Q + 0), _mm256_extractf128_ps(v42, 1));
        const __m256 v52 = UNHI(v30, v38);
        const __m256 v49 = PAIRLO(v47, v48);
        _mm_storeu_ps((float *)(run + Q3 + 48), _mm256_castps256_ps128(v45));
        _mm_storeu_ps((float *)(run + Q3 + 16), _mm256_castps256_ps128(v46));
        _mm_storeu_ps((float *)(run + Q3 + 0), _mm256_castps256_ps128(v42));
        _mm_storeu_ps((float *)(run + Q + 32), _mm256_extractf128_ps(v41, 1));
        const __m256 v54 = PAIRHI(v51, v52);
        _mm_storeu_ps((float *)(run + 16), _mm256_castps256_ps128(v54));
        _mm_storeu_ps((float *)(run + 2 * Q + 32), _mm256_extractf128_ps(v49, 1));
        _mm_storeu_ps((float *)(run + 32), _mm256_castps256_ps128(v49));
        const __m256 v53 = PAIRLO(v51, v52);
        _mm_storeu_ps((float *)(run + 2 * Q + 48), _mm256_extractf128_ps(v53, 1));
        const __m256 v50 = PAIRHI(v47, v48);
        _mm_storeu_ps((float *)(run + 2 * Q + 0), _mm256_extractf128_ps(v50, 1));
        _mm_storeu_ps((float *)(run + 2 * Q + 16), _mm256_extractf128_ps(v54, 1));
        _mm_storeu_ps((float *)(run + 48), _mm256_castps256_ps128(v53));
        _mm_storeu_ps((float *)(run + 0), _mm256_castps256_ps128(v50));
        in += step; tab++;
    }
#pragma GCC unroll 1
    for (int n = nb; n > 0; n--) {
        const char *in4 = in + 4 * S;
        char *run = W + *tab;
        const __m256 v3 = _mm256_loadu_ps((const float *)(in + 2 * S - 8));
        const __m256 v7 = _mm256_loadu_ps((const float *)(in4 + 2 * S - 8));
        const __m256 v15 = _mm256_fmsub_ps(v3, c_one, v7);
        const __m256 v2 = _mm256_loadu_ps((const float *)(in + S - 8));
        const __m256 v6 = _mm256_loadu_ps((const float *)(in4 + S - 8));
        const __m256 v11 = _mm256_fmsub_ps(v2, c_one, v6);
        const __m256 v10 = _mm256_fmadd_ps(v2, c_one, v6);
        const __m256 v14 = _mm256_fmadd_ps(v3, c_one, v7);
        const __m256 v1 = _mm256_loadu_ps((const float *)(in - 8));
        const __m256 v5 = _mm256_loadu_ps((const float *)(in4 - 8));
        const __m256 v13 = _mm256_sub_ps(v1, v5);
        const __m256 v12 = _mm256_add_ps(v1, v5);
        const __m256 v20 = SWAP(v11);
        const __m256 v0 = _mm256_loadu_ps((const float *)(in4 + S3 - 8));
        const __m256 v4 = _mm256_loadu_ps((const float *)(in + S3 - 8));
        const __m256 v9 = _mm256_fmsub_ps(v0, c_one, v4);
        const __m256 v23 = SWAP(v15);
        const __m256 v25 = _mm256_fnmadd_ps(v23, c_quarter_turn, v13);
        const __m256 v24 = _mm256_fmadd_ps(v23, c_quarter_turn, v13);
        const __m256 v31 = SWAP(v24);
        const __m256 v22 = _mm256_fnmadd_ps(v20, c_quarter_turn, v9);
        const __m256 v35 = SWAP(v25);
        const __m256 v36 = _mm256_fnmadd_ps(v35, c_quarter_turn, v25);
        const __m256 v38 = _mm256_fmadd_ps(v36, c_sqrt_half, v22);
        const __m256 v21 = _mm256_fmadd_ps(v20, c_quarter_turn, v9);
        const __m256 v19 = _mm256_fmsub_ps(v12, c_one, v14);
        const __m256 v32 = _mm256_fmadd_ps(v31, c_quarter_turn, v24);
        const __m256 v18 = _mm256_add_ps(v12, v14);
        const __m256 v8 = _mm256_fmadd_ps(v0, c_one, v4);
        const __m256 v17 = _mm256_fmsub_ps(v8, c_one, v10);
        const __m256 v28 = SWAP(v19);
        const __m256 v30 = _mm256_fnmadd_ps(v28, c_quarter_turn, v17);
        const __m256 v37 = _mm256_fnmadd_ps(v36, c_sqrt_half, v22);
        const __m256 v16 = _mm256_add_ps(v8, v10);
        const __m256 v33 = _mm256_fmadd_ps(v32, c_sqrt_half, v21);
        const __m256 v34 = _mm256_fnmadd_ps(v32, c_sqrt_half, v21);
        const __m256 v27 = _mm256_fmsub_ps(v16, c_one, v18);
        const __m256 v44 = UNLO(v30, v38);
        const __m256 v29 = _mm256_fmadd_ps(v28, c_quarter_turn, v17);
        const __m256 v26 = _mm256_add_ps(v16, v18);
        const __m256 v43 = UNLO(v29, v37);
        const __m256 v45 = PAIRLO(v43, v44);
        const __m256 v46 = PAIRHI(v43, v44);
        const __m256 v39 = UNLO(v26, v33);
        _mm_storeu_ps((float *)(run + Q + 16), _mm256_extractf128_ps(v46, 1));
        const __m256 v51 = UNHI(v29, v37);
        _mm_storeu_ps((float *)(run + Q + 48), _mm256_extractf128_ps(v45, 1));
        const __m256 v48 = UNHI(v27, v34);
        const __m256 v40 = UNLO(v27, v34);
        const __m256 v41 = PAIRLO(v39, v40);
        _mm_storeu_ps((float *)(run + Q3 + 32), _mm256_castps256_ps128(v41));
        const __m256 v47 = UNHI(v26, v33);
        const __m256 v42 = PAIRHI(v39, v40);
        _mm_storeu_ps((float *)(run + Q + 0), _mm256_extractf128_ps(v42, 1));
        const __m256 v52 = UNHI(v30, v38);
        const __m256 v49 = PAIRLO(v47, v48);
        _mm_storeu_ps((float *)(run + Q3 + 48), _mm256_castps256_ps128(v45));
        _mm_storeu_ps((float *)(run + Q3 + 16), _mm256_castps256_ps128(v46));
        _mm_storeu_ps((float *)(run + Q3 + 0), _mm256_castps256_ps128(v42));
        _mm_storeu_ps((float *)(run + Q + 32), _mm256_extractf128_ps(v41, 1));
        const __m256 v54 = PAIRHI(v51, v52);
        _mm_storeu_ps((float *)(run + 16), _mm256_castps256_ps128(v54));
        _mm_storeu_ps((float *)(run + 2 * Q + 32), _mm256_extractf128_ps(v49, 1));
        _mm_storeu_ps((float *)(run + 32), _mm256_castps256_ps128(v49));
        const __m256 v53 = PAIRLO(v51, v52);
        _mm_storeu_ps((float *)(run + 2 * Q + 48), _mm256_extractf128_ps(v53, 1));
        const __m256 v50 = PAIRHI(v47, v48);
        _mm_storeu_ps((float *)(run + 2 * Q + 0), _mm256_extractf128_ps(v50, 1));
        _mm_storeu_ps((float *)(run + 2 * Q + 16), _mm256_extractf128_ps(v54, 1));
        _mm_storeu_ps((float *)(run + 48), _mm256_castps256_ps128(v53));
        _mm_storeu_ps((float *)(run + 0), _mm256_castps256_ps128(v50));
        in += step; tab++;
    }
}
