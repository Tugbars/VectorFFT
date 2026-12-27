/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* zcp_whole_1024_bwd_avx2_f32 - a transform of 1024 points by ZCP, its stages of radix 8, 8, 4, 4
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
 *   The work plane holds complex values in lines of 64 bytes: the real parts of 8 values, then
 *   their imaginary parts. All strides and distances are in bytes.
 *
 * Figures, the widest vector code of the file, each statement once
 *   register width         256 bits (ymm): 8 floats in a register, 16 registers
 *   arithmetic             238: 57 add/sub, 6 mul, 175 fused multiply-add, 0 sign flips
 *   shuffles               30
 *   loads / stores         96 / 48
 *   values alive at once   20 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_zcp.exe --isa avx2_f32 --kernel zcp_whole_1024_bwd_avx2_f32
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
static const __m256 K_two = { 2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f };

static inline __attribute__((always_inline)) void first(const char *in, char *W, const size_t *tab, size_t S, size_t Q, size_t step, int na, int nb)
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
static inline __attribute__((always_inline)) void middle4(char *io, const char *tw, size_t S, int G)
{
    const size_t S3 = 3 * S;
    __m256 c_one = K_one; __asm__("" : "+x"(c_one));
    for (;;) {
        const char *const t0 = tw;
#pragma GCC unroll 1
        for (size_t i = S / 128; i; i--) {
            const __m256 v5 = _mm256_loadu_ps((const float *)(io + 2 * S + 32));
            const __m256 v10 = _mm256_loadu_ps((const float *)(tw + 64));
            const __m256 v22 = _mm256_mul_ps(v5, v10);
            const __m256 v3 = _mm256_loadu_ps((const float *)(io + S + 32));
            const __m256 v7 = _mm256_loadu_ps((const float *)(io + S3 + 32));
            const __m256 v15 = _mm256_sub_ps(v3, v7);
            const __m256 v2 = _mm256_loadu_ps((const float *)(io + S + 0));
            const __m256 v6 = _mm256_loadu_ps((const float *)(io + S3 + 0));
            const __m256 v12 = _mm256_add_ps(v2, v6);
            const __m256 v4 = _mm256_loadu_ps((const float *)(io + 2 * S + 0));
            const __m256 v20 = _mm256_mul_ps(v4, v10);
            const __m256 v41 = _mm256_loadu_ps((const float *)(io + 2 * S + 96));
            const __m256 v46 = _mm256_loadu_ps((const float *)(tw + 192));
            const __m256 v58 = _mm256_mul_ps(v41, v46);
            const __m256 v14 = _mm256_sub_ps(v2, v6);
            const __m256 v40 = _mm256_loadu_ps((const float *)(io + 2 * S + 64));
            const __m256 v47 = _mm256_loadu_ps((const float *)(tw + 224));
            const __m256 v59 = _mm256_fmadd_ps(v40, v47, v58);
            const __m256 v11 = _mm256_loadu_ps((const float *)(tw + 96));
            const __m256 v21 = _mm256_fnmadd_ps(v5, v11, v20);
            const __m256 v56 = _mm256_mul_ps(v40, v46);
            const __m256 v13 = _mm256_add_ps(v3, v7);
            const __m256 v57 = _mm256_fnmadd_ps(v41, v47, v56);
            const __m256 v23 = _mm256_fmadd_ps(v4, v11, v22);
            const __m256 v0 = _mm256_loadu_ps((const float *)(io + 0));
            const __m256 v26 = _mm256_sub_ps(v21, v0);
            const __m256 v9 = _mm256_loadu_ps((const float *)(tw + 32));
            const __m256 v18 = _mm256_fnmadd_ps(v9, v13, v14);
            const __m256 v17 = _mm256_fmadd_ps(v9, v14, v13);
            const __m256 v19 = _mm256_fmadd_ps(v9, v12, v15);
            const __m256 v8 = _mm256_loadu_ps((const float *)(tw + 0));
            const __m256 v34 = _mm256_fnmsub_ps(v8, v19, v26);
            const __m256 v1 = _mm256_loadu_ps((const float *)(io + 32));
            const __m256 v25 = _mm256_add_ps(v23, v1);
            const __m256 v27 = _mm256_sub_ps(v23, v1);
            const __m256 v16 = _mm256_fnmadd_ps(v9, v15, v12);
            const __m256 v35 = _mm256_fmsub_ps(v8, v18, v27);
            _mm256_storeu_ps((float *)(io + S3 + 32), v35);
            const __m256 v32 = _mm256_fmsub_ps(v8, v19, v26);
            _mm256_storeu_ps((float *)(io + S3 + 0), v34);
            const __m256 v24 = _mm256_add_ps(v21, v0);
            const __m256 v30 = _mm256_fnmadd_ps(v8, v16, v24);
            const __m256 v31 = _mm256_fnmadd_ps(v8, v17, v25);
            const __m256 v28 = _mm256_fmadd_ps(v8, v16, v24);
            const __m256 v36 = _mm256_loadu_ps((const float *)(io + 64));
            const __m256 v60 = _mm256_add_ps(v57, v36);
            _mm256_storeu_ps((float *)(io + 2 * S + 32), v31);
            const __m256 v38 = _mm256_loadu_ps((const float *)(io + S + 64));
            const __m256 v42 = _mm256_loadu_ps((const float *)(io + S3 + 64));
            const __m256 v50 = _mm256_sub_ps(v38, v42);
            const __m256 v29 = _mm256_fmadd_ps(v8, v17, v25);
            const __m256 v39 = _mm256_loadu_ps((const float *)(io + S + 96));
            const __m256 v43 = _mm256_loadu_ps((const float *)(io + S3 + 96));
            const __m256 v51 = _mm256_sub_ps(v39, v43);
            _mm256_storeu_ps((float *)(io + 2 * S + 0), v30);
            _mm256_storeu_ps((float *)(io + 32), v29);
            const __m256 v33 = _mm256_fnmsub_ps(v8, v18, v27);
            _mm256_storeu_ps((float *)(io + 0), v28);
            const __m256 v62 = _mm256_sub_ps(v57, v36);
            const __m256 v48 = _mm256_add_ps(v38, v42);
            const __m256 v45 = _mm256_loadu_ps((const float *)(tw + 160));
            const __m256 v55 = _mm256_fmadd_ps(v45, v48, v51);
            const __m256 v49 = _mm256_fmadd_ps(v39, c_one, v43);
            const __m256 v54 = _mm256_fnmadd_ps(v45, v49, v50);
            const __m256 v53 = _mm256_fmadd_ps(v45, v50, v49);
            const __m256 v37 = _mm256_loadu_ps((const float *)(io + 96));
            const __m256 v61 = _mm256_add_ps(v59, v37);
            const __m256 v44 = _mm256_loadu_ps((const float *)(tw + 128));
            const __m256 v67 = _mm256_fnmadd_ps(v44, v53, v61);
            const __m256 v63 = _mm256_fmsub_ps(v59, c_one, v37);
            _mm256_storeu_ps((float *)(io + S + 32), v33);
            _mm256_storeu_ps((float *)(io + S + 0), v32);
            const __m256 v52 = _mm256_fnmadd_ps(v45, v51, v48);
            const __m256 v66 = _mm256_fnmadd_ps(v44, v52, v60);
            _mm256_storeu_ps((float *)(io + 2 * S + 96), v67);
            _mm256_storeu_ps((float *)(io + 2 * S + 64), v66);
            const __m256 v64 = _mm256_fmadd_ps(v44, v52, v60);
            const __m256 v65 = _mm256_fmadd_ps(v44, v53, v61);
            _mm256_storeu_ps((float *)(io + 64), v64);
            const __m256 v70 = _mm256_fnmsub_ps(v44, v55, v62);
            const __m256 v68 = _mm256_fmsub_ps(v44, v55, v62);
            _mm256_storeu_ps((float *)(io + 96), v65);
            const __m256 v71 = _mm256_fmsub_ps(v44, v54, v63);
            _mm256_storeu_ps((float *)(io + S3 + 96), v71);
            _mm256_storeu_ps((float *)(io + S3 + 64), v70);
            _mm256_storeu_ps((float *)(io + S + 64), v68);
            const __m256 v69 = _mm256_fnmsub_ps(v44, v54, v63);
            _mm256_storeu_ps((float *)(io + S + 96), v69);
            io += 128; tw += 256;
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
        for (size_t i = S / 64; i; i--) {
            const __m256 v6 = _mm256_loadu_ps((const float *)(io + S3 + 0));
            const __m256 v10 = _mm256_loadu_ps((const float *)(io4 + S + 0));
            const __m256 v33 = _mm256_add_ps(v6, v10);
            const __m256 v7 = _mm256_loadu_ps((const float *)(io + S3 + 32));
            const __m256 v11 = _mm256_loadu_ps((const float *)(io4 + S + 32));
            const __m256 v36 = _mm256_sub_ps(v7, v11);
            const __m256 v2 = _mm256_loadu_ps((const float *)(io + S + 0));
            const __m256 v14 = _mm256_loadu_ps((const float *)(io4 + S3 + 0));
            const __m256 v25 = _mm256_add_ps(v2, v14);
            const __m256 v3 = _mm256_loadu_ps((const float *)(io + S + 32));
            const __m256 v15 = _mm256_loadu_ps((const float *)(io4 + S3 + 32));
            const __m256 v28 = _mm256_sub_ps(v3, v15);
            const __m256 v9 = _mm256_loadu_ps((const float *)(io4 + 32));
            const __m256 v23 = _mm256_loadu_ps((const float *)(tw + 224));
            const __m256 v63 = _mm256_mul_ps(v9, v23);
            const __m256 v19 = _mm256_loadu_ps((const float *)(tw + 96));
            const __m256 v40 = _mm256_fmadd_ps(v19, v33, v36);
            const __m256 v35 = _mm256_sub_ps(v6, v10);
            const __m256 v34 = _mm256_add_ps(v7, v11);
            const __m256 v39 = _mm256_fnmadd_ps(v19, v34, v35);
            const __m256 v27 = _mm256_sub_ps(v2, v14);
            const __m256 v17 = _mm256_loadu_ps((const float *)(tw + 32));
            const __m256 v32 = _mm256_fmadd_ps(v17, v25, v28);
            const __m256 v26 = _mm256_add_ps(v3, v15);
            const __m256 v38 = _mm256_fmadd_ps(v19, v35, v34);
            const __m256 v8 = _mm256_loadu_ps((const float *)(io4 + 0));
            const __m256 v24 = _mm256_loadu_ps((const float *)(tw + 256));
            const __m256 v64 = _mm256_fmadd_ps(v8, v24, v63);
            const __m256 v61 = _mm256_mul_ps(v8, v23);
            const __m256 v29 = _mm256_fnmadd_ps(v17, v28, v25);
            const __m256 v37 = _mm256_fnmadd_ps(v19, v36, v33);
            const __m256 v31 = _mm256_fnmadd_ps(v17, v26, v27);
            const __m256 v30 = _mm256_fmadd_ps(v17, v27, v26);
            const __m256 v18 = _mm256_loadu_ps((const float *)(tw + 64));
            const __m256 v48 = _mm256_fnmadd_ps(v18, v40, v32);
            const __m256 v5 = _mm256_loadu_ps((const float *)(io + 2 * S + 32));
            const __m256 v13 = _mm256_loadu_ps((const float *)(io4 + 2 * S + 32));
            const __m256 v54 = _mm256_add_ps(v5, v13);
            const __m256 v43 = _mm256_fnmadd_ps(v18, v37, v29);
            const __m256 v41 = _mm256_fmadd_ps(v18, v37, v29);
            const __m256 v46 = _mm256_fmadd_ps(v18, v40, v32);
            const __m256 v56 = _mm256_sub_ps(v5, v13);
            const __m256 v42 = _mm256_fmadd_ps(v18, v38, v30);
            const __m256 v47 = _mm256_fnmadd_ps(v18, v39, v31);
            const __m256 v4 = _mm256_loadu_ps((const float *)(io + 2 * S + 0));
            const __m256 v12 = _mm256_loadu_ps((const float *)(io4 + 2 * S + 0));
            const __m256 v55 = _mm256_sub_ps(v4, v12);
            const __m256 v53 = _mm256_add_ps(v4, v12);
            const __m256 v45 = _mm256_fmadd_ps(v18, v39, v31);
            const __m256 v44 = _mm256_fnmadd_ps(v18, v38, v30);
            const __m256 v62 = _mm256_fnmadd_ps(v9, v24, v61);
            const __m256 v0 = _mm256_loadu_ps((const float *)(io + 0));
            const __m256 v67 = _mm256_sub_ps(v62, v0);
            const __m256 v22 = _mm256_loadu_ps((const float *)(tw + 192));
            const __m256 v58 = _mm256_fmadd_ps(v22, v55, v54);
            const __m256 v59 = _mm256_fnmadd_ps(v22, v54, v55);
            const __m256 v65 = _mm256_add_ps(v62, v0);
            const __m256 v57 = _mm256_fnmadd_ps(v22, v56, v53);
            const __m256 v60 = _mm256_fmadd_ps(v22, v53, v56);
            const __m256 v21 = _mm256_loadu_ps((const float *)(tw + 160));
            const __m256 v69 = _mm256_fmadd_ps(v21, v57, v65);
            const __m256 v71 = _mm256_fnmadd_ps(v21, v57, v65);
            const __m256 v49 = _mm256_add_ps(v43, v46);
            const __m256 v1 = _mm256_loadu_ps((const float *)(io + 32));
            const __m256 v66 = _mm256_add_ps(v64, v1);
            const __m256 v68 = _mm256_sub_ps(v64, v1);
            const __m256 v52 = _mm256_add_ps(v44, v45);
            const __m256 v50 = _mm256_sub_ps(v44, v45);
            const __m256 v51 = _mm256_sub_ps(v43, v46);
            const __m256 v16 = _mm256_loadu_ps((const float *)(tw + 0));
            const __m256 v79 = _mm256_fnmadd_ps(v16, v41, v69);
            const __m256 v77 = _mm256_fmadd_ps(v16, v41, v69);
            _mm256_storeu_ps((float *)(io4 + 0), v79);
            const __m256 v74 = _mm256_fnmsub_ps(v21, v59, v68);
            const __m256 v70 = _mm256_fmadd_ps(v21, v58, v66);
            const __m256 v72 = _mm256_fnmadd_ps(v21, v58, v66);
            const __m256 v76 = _mm256_fmsub_ps(v21, v59, v68);
            const __m256 v78 = _mm256_fmadd_ps(v16, v42, v70);
            const __m256 v80 = _mm256_fnmadd_ps(v16, v42, v70);
            const __m256 v20 = _mm256_loadu_ps((const float *)(tw + 128));
            const __m256 v88 = _mm256_fnmadd_ps(v20, v50, v74);
            _mm256_storeu_ps((float *)(io4 + 32), v80);
            const __m256 v75 = _mm256_fnmsub_ps(v21, v60, v67);
            _mm256_storeu_ps((float *)(io + 0), v77);
            _mm256_storeu_ps((float *)(io + 32), v78);
            const __m256 v90 = _mm256_fmadd_ps(v20, v52, v76);
            const __m256 v91 = _mm256_fnmadd_ps(v20, v51, v75);
            _mm256_storeu_ps((float *)(io4 + S + 32), v88);
            const __m256 v84 = _mm256_fmadd_ps(v16, v47, v72);
            const __m256 v92 = _mm256_fnmadd_ps(v20, v52, v76);
            const __m256 v89 = _mm256_fmadd_ps(v20, v51, v75);
            const __m256 v73 = _mm256_fmsub_ps(v21, v60, v67);
            const __m256 v83 = _mm256_fnmadd_ps(v16, v48, v71);
            const __m256 v87 = _mm256_fnmadd_ps(v20, v49, v73);
            _mm256_storeu_ps((float *)(io4 + S + 0), v87);
            const __m256 v81 = _mm256_fmadd_ps(v16, v48, v71);
            _mm256_storeu_ps((float *)(io + S3 + 0), v91);
            _mm256_storeu_ps((float *)(io + S3 + 32), v92);
            const __m256 v86 = _mm256_fmadd_ps(v20, v50, v74);
            _mm256_storeu_ps((float *)(io4 + S3 + 0), v89);
            _mm256_storeu_ps((float *)(io4 + S3 + 32), v90);
            const __m256 v82 = _mm256_fnmadd_ps(v16, v47, v72);
            _mm256_storeu_ps((float *)(io4 + 2 * S + 0), v83);
            _mm256_storeu_ps((float *)(io4 + 2 * S + 32), v84);
            _mm256_storeu_ps((float *)(io + 2 * S + 32), v82);
            const __m256 v85 = _mm256_fmadd_ps(v20, v49, v73);
            _mm256_storeu_ps((float *)(io + 2 * S + 0), v81);
            _mm256_storeu_ps((float *)(io + S + 32), v86);
            _mm256_storeu_ps((float *)(io + S + 0), v85);
            io += 64; io4 += 64; tw += 288;
        }
        if (!--G) return;
        io += 7 * S; io4 += 7 * S; tw = t0;
    }
}
static inline __attribute__((always_inline)) void last(char *io, const char *tw, size_t S, int n)
{
    const size_t S3 = 3 * S;
    __m256 c_two = K_two; __asm__("" : "+x"(c_two));
#pragma GCC unroll 1
    for (; n; n--) {
        const __m256 v4 = _mm256_loadu_ps((const float *)(io + 2 * S + 0));
        const __m256 v10 = _mm256_loadu_ps((const float *)(tw + 64));
        const __m256 v0 = _mm256_loadu_ps((const float *)(io + 0));
        const __m256 v20 = _mm256_fmadd_ps(v4, v10, v0);
        const __m256 v5 = _mm256_loadu_ps((const float *)(io + 2 * S + 32));
        const __m256 v11 = _mm256_loadu_ps((const float *)(tw + 96));
        const __m256 v21 = _mm256_fnmadd_ps(v5, v11, v20);
        const __m256 v2 = _mm256_loadu_ps((const float *)(io + S + 0));
        const __m256 v6 = _mm256_loadu_ps((const float *)(io + S3 + 0));
        const __m256 v14 = _mm256_sub_ps(v2, v6);
        const __m256 v1 = _mm256_loadu_ps((const float *)(io + 32));
        const __m256 v22 = _mm256_fmadd_ps(v5, v10, v1);
        const __m256 v23 = _mm256_fmadd_ps(v4, v11, v22);
        const __m256 v3 = _mm256_loadu_ps((const float *)(io + S + 32));
        const __m256 v7 = _mm256_loadu_ps((const float *)(io + S3 + 32));
        const __m256 v13 = _mm256_add_ps(v3, v7);
        const __m256 v15 = _mm256_sub_ps(v3, v7);
        const __m256 v12 = _mm256_add_ps(v2, v6);
        const __m256 v9 = _mm256_loadu_ps((const float *)(tw + 32));
        const __m256 v16 = _mm256_fnmadd_ps(v9, v15, v12);
        const __m256 v17 = _mm256_fmadd_ps(v9, v14, v13);
        const __m256 v8 = _mm256_loadu_ps((const float *)(tw + 0));
        const __m256 v28 = _mm256_fnmadd_ps(v8, v16, v21);
        const __m256 v18 = _mm256_fnmadd_ps(v9, v13, v14);
        const __m256 v29 = _mm256_fnmadd_ps(v8, v17, v23);
        const __m256 v19 = _mm256_fmadd_ps(v9, v12, v15);
        const __m256 v39 = UNHI(v29, v28);
        const __m256 v25 = _mm256_fnmadd_ps(c_two, v1, v23);
        const __m256 v24 = _mm256_fnmadd_ps(c_two, v0, v21);
        const __m256 v30 = _mm256_fmsub_ps(v8, v19, v24);
        const __m256 v27 = _mm256_fmadd_ps(v8, v17, v23);
        const __m256 v38 = UNLO(v29, v28);
        const __m256 v31 = _mm256_fnmsub_ps(v8, v18, v25);
        const __m256 v26 = _mm256_fmadd_ps(v8, v16, v21);
        const __m256 v34 = UNLO(v27, v26);
        const __m256 v37 = UNHI(v31, v30);
        _mm256_storeu_ps((float *)(io + 2 * S + 0), v38);
        _mm256_storeu_ps((float *)(io + 2 * S + 32), v39);
        const __m256 v36 = UNLO(v31, v30);
        const __m256 v35 = UNHI(v27, v26);
        _mm256_storeu_ps((float *)(io + 32), v35);
        const __m256 v32 = _mm256_fnmsub_ps(v8, v19, v24);
        const __m256 v33 = _mm256_fmsub_ps(v8, v18, v25);
        const __m256 v41 = UNHI(v33, v32);
        const __m256 v40 = UNLO(v33, v32);
        _mm256_storeu_ps((float *)(io + 0), v34);
        _mm256_storeu_ps((float *)(io + S3 + 32), v41);
        _mm256_storeu_ps((float *)(io + S3 + 0), v40);
        _mm256_storeu_ps((float *)(io + S + 32), v37);
        _mm256_storeu_ps((float *)(io + S + 0), v36);
        io += 64; tw += 128;
    }
}
static inline __attribute__((always_inline)) void last_out(const char *in, char *out, const char *tw, size_t S)
{
    const size_t S3 = 3 * S;
    __m256 c_two = K_two; __asm__("" : "+x"(c_two));
#pragma GCC unroll 1
    for (size_t i = S / 64; i; i--) {
        const __m256 v4 = _mm256_loadu_ps((const float *)(in + 2 * S + 0));
        const __m256 v10 = _mm256_loadu_ps((const float *)(tw + 64));
        const __m256 v0 = _mm256_loadu_ps((const float *)(in + 0));
        const __m256 v20 = _mm256_fmadd_ps(v4, v10, v0);
        const __m256 v5 = _mm256_loadu_ps((const float *)(in + 2 * S + 32));
        const __m256 v11 = _mm256_loadu_ps((const float *)(tw + 96));
        const __m256 v21 = _mm256_fnmadd_ps(v5, v11, v20);
        const __m256 v2 = _mm256_loadu_ps((const float *)(in + S + 0));
        const __m256 v6 = _mm256_loadu_ps((const float *)(in + S3 + 0));
        const __m256 v14 = _mm256_sub_ps(v2, v6);
        const __m256 v1 = _mm256_loadu_ps((const float *)(in + 32));
        const __m256 v22 = _mm256_fmadd_ps(v5, v10, v1);
        const __m256 v23 = _mm256_fmadd_ps(v4, v11, v22);
        const __m256 v3 = _mm256_loadu_ps((const float *)(in + S + 32));
        const __m256 v7 = _mm256_loadu_ps((const float *)(in + S3 + 32));
        const __m256 v13 = _mm256_add_ps(v3, v7);
        const __m256 v15 = _mm256_sub_ps(v3, v7);
        const __m256 v12 = _mm256_add_ps(v2, v6);
        const __m256 v9 = _mm256_loadu_ps((const float *)(tw + 32));
        const __m256 v16 = _mm256_fnmadd_ps(v9, v15, v12);
        const __m256 v17 = _mm256_fmadd_ps(v9, v14, v13);
        const __m256 v8 = _mm256_loadu_ps((const float *)(tw + 0));
        const __m256 v28 = _mm256_fnmadd_ps(v8, v16, v21);
        const __m256 v18 = _mm256_fnmadd_ps(v9, v13, v14);
        const __m256 v29 = _mm256_fnmadd_ps(v8, v17, v23);
        const __m256 v19 = _mm256_fmadd_ps(v9, v12, v15);
        const __m256 v39 = UNHI(v29, v28);
        const __m256 v25 = _mm256_fnmadd_ps(c_two, v1, v23);
        const __m256 v24 = _mm256_fnmadd_ps(c_two, v0, v21);
        const __m256 v30 = _mm256_fmsub_ps(v8, v19, v24);
        const __m256 v27 = _mm256_fmadd_ps(v8, v17, v23);
        const __m256 v38 = UNLO(v29, v28);
        const __m256 v31 = _mm256_fnmsub_ps(v8, v18, v25);
        const __m256 v26 = _mm256_fmadd_ps(v8, v16, v21);
        const __m256 v34 = UNLO(v27, v26);
        const __m256 v37 = UNHI(v31, v30);
        _mm256_storeu_ps((float *)(out + 2 * S + 0), v38);
        _mm256_storeu_ps((float *)(out + 2 * S + 32), v39);
        const __m256 v36 = UNLO(v31, v30);
        const __m256 v35 = UNHI(v27, v26);
        _mm256_storeu_ps((float *)(out + 32), v35);
        const __m256 v32 = _mm256_fnmsub_ps(v8, v19, v24);
        const __m256 v33 = _mm256_fmsub_ps(v8, v18, v25);
        const __m256 v41 = UNHI(v33, v32);
        const __m256 v40 = UNLO(v33, v32);
        _mm256_storeu_ps((float *)(out + 0), v34);
        _mm256_storeu_ps((float *)(out + S3 + 32), v41);
        _mm256_storeu_ps((float *)(out + S3 + 0), v40);
        _mm256_storeu_ps((float *)(out + S + 32), v37);
        _mm256_storeu_ps((float *)(out + S + 0), v36);
        in += 64; out += 64; tw += 128;
    }
}

void zcp_whole_1024_bwd_avx2_f32(const char *in, char *W, char *out, const size_t *tab, int na, int nb, const char *tw)
{
    first(in, W, tab, 1024, 2048, 32, na, nb);
    middle8(W, tw, 64, 16);
    middle4(W, tw + 288, 512, 4);
    if (W == out) last(W, tw + 1312, 2048, 32);
    else last_out(W, out, tw + 1312, 2048);
}
