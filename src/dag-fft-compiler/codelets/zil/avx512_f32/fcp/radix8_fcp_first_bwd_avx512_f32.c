/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix8_fcp_first_bwd_avx512_f32 - the first stage of FCP, of radix 8.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   The backward DFTs of columns of the caller's array, without twiddles: 8 elements each, S
 *   apart. A turn takes 4 neighbouring columns, and the next turn the 4 after them. in points to
 *   element 1 of the first column and in0 to its element 0, which stands apart where the number
 *   of the column is negative.
 *   The results of a column are one run in the plane W, 8 values. place holds where the runs
 *   begin, 4 for each turn.
 *   The values are interleaved, 4 in a vector. All distances are in bytes.
 *
 * Figures, one turn of the loop: 4 columns
 *   register width         256 bits (ymm): 8 floats in a register, 32 registers
 *   arithmetic             26: 7 add/sub, 0 mul, 19 fused multiply-add, 0 sign flips
 *   shuffles               19
 *   loads / stores         8 / 8
 *   values alive at once   12 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_fcp.exe --isa avx512_f32 --kernel radix8_fcp_first_bwd_avx512_f32
 */
#include <immintrin.h>
#include <stddef.h>
/* The order of the statements decides which operations the core finds ready at one time. GCC's
 * scheduling after the register allocation would change it. */
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize("no-schedule-insns2")
#endif
/* shuffles, those within the 16-byte lanes in the forms that run on two ports */
#define PAIRLO(a, b) \
    _mm256_castsi256_ps(_mm256_unpacklo_epi64(_mm256_castps_si256(a), _mm256_castps_si256(b)))
#define PAIRHI(a, b) \
    _mm256_castsi256_ps(_mm256_unpackhi_epi64(_mm256_castps_si256(a), _mm256_castps_si256(b)))
#define SWAP(a) _mm256_castsi256_ps(_mm256_shuffle_epi32(_mm256_castps_si256(a), 0xB1))
#define LANES_LOW(a, b) _mm256_permute2f128_ps(a, b, 0x20)
#define LANES_HIGH(a, b) _mm256_permute2f128_ps(a, b, 0x31)
/* one, by reference: a multiply-add by it stays one */
extern const float fcp_one_avx512_f32[8];
#define K_one (*(const __m256 *)fcp_one_avx512_f32)
static const __m256 K_sqrt_half = { 0.70710678f, 0.70710678f, 0.70710678f, 0.70710678f, 0.70710678f, 0.70710678f, 0.70710678f, 0.70710678f };
static const __m256 K_turn = { -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix8_fcp_first_bwd_avx512_f32(const char *in0, const char *in, size_t S, const unsigned *place, size_t n, char *W)
{
    const size_t S3 = 3 * S;
    const char *in4 = in + 4 * S;
#pragma GCC unroll 1
    for (; n; n--) {
        char *const run0 = W + place[0];
        char *const run1 = W + place[1];
        char *const run2 = W + place[2];
        char *const run3 = W + place[3];
        const __m256 v13 = _mm256_loadu_ps((const float *)in);
        const __m256 v14 = _mm256_loadu_ps((const float *)(in4 + 2 * S));
        const __m256 v16 = _mm256_fmsub_ps(v13, K_one, v14);
        const __m256 v17 = SWAP(v16);
        const __m256 v18 = _mm256_loadu_ps((const float *)(in + 2 * S));
        const __m256 v19 = _mm256_loadu_ps((const float *)in4);
        const __m256 v21 = _mm256_fmsub_ps(v18, K_one, v19);
        const __m256 v4 = _mm256_loadu_ps((const float *)(in + S));
        const __m256 v5 = _mm256_loadu_ps((const float *)(in4 + S));
        const __m256 v7 = _mm256_sub_ps(v4, v5);
        const __m256 v20 = _mm256_fmadd_ps(v18, K_one, v19);
        const __m256 v22 = SWAP(v21);
        const __m256 v26 = _mm256_fmadd_ps(v17, K_one, v22);
        const __m256 v8 = SWAP(v7);
        const __m256 v25 = _mm256_sub_ps(v17, v22);
        const __m256 v15 = _mm256_fmadd_ps(v13, K_one, v14);
        const __m256 v6 = _mm256_add_ps(v4, v5);
        const __m256 v23 = _mm256_fmadd_ps(v15, K_one, v20);
        const __m256 v24 = _mm256_fmsub_ps(v15, K_one, v20);
        const __m256 v0 = _mm256_loadu_ps((const float *)in0);
        const __m256 v1 = _mm256_loadu_ps((const float *)(in + S3));
        const __m256 v2 = _mm256_fmadd_ps(v0, K_one, v1);
        const __m256 v31 = _mm256_fmadd_ps(K_turn, v26, v24);
        const __m256 v10 = _mm256_sub_ps(v2, v6);
        const __m256 v3 = _mm256_fmsub_ps(v0, K_one, v1);
        const __m256 v9 = _mm256_add_ps(v2, v6);
        const __m256 v11 = _mm256_fmadd_ps(K_turn, v8, v3);
        const __m256 v34 = _mm256_fmadd_ps(K_sqrt_half, v31, v11);
        const __m256 v30 = _mm256_fnmadd_ps(K_turn, v25, v10);
        const __m256 v33 = _mm256_fnmadd_ps(K_sqrt_half, v31, v11);
        const __m256 v12 = _mm256_fnmadd_ps(K_turn, v8, v3);
        const __m256 v32 = _mm256_fnmadd_ps(K_turn, v26, v24);
        const __m256 v36 = _mm256_fmadd_ps(K_sqrt_half, v32, v12);
        const __m256 v29 = _mm256_fmadd_ps(K_turn, v25, v10);
        const __m256 v47 = PAIRLO(v30, v36);
        const __m256 v28 = _mm256_sub_ps(v9, v23);
        const __m256 v46 = PAIRHI(v28, v33);
        const __m256 v45 = PAIRLO(v28, v33);
        const __m256 v27 = _mm256_add_ps(v9, v23);
        const __m256 v48 = PAIRHI(v30, v36);
        const __m256 v37 = PAIRLO(v27, v34);
        const __m256 v49 = LANES_LOW(v45, v47);
        const __m256 v35 = _mm256_fnmadd_ps(K_sqrt_half, v32, v12);
        const __m256 v39 = PAIRLO(v29, v35);
        const __m256 v41 = LANES_LOW(v37, v39);
        const __m256 v40 = PAIRHI(v29, v35);
        const __m256 v51 = LANES_HIGH(v45, v47);
        const __m256 v50 = LANES_LOW(v46, v48);
        const __m256 v38 = PAIRHI(v27, v34);
        const __m256 v52 = LANES_HIGH(v46, v48);
        _mm256_storeu_ps((float *)(run2 + 32), v51);
        const __m256 v43 = LANES_HIGH(v37, v39);
        _mm256_storeu_ps((float *)run0, v41);
        const __m256 v44 = LANES_HIGH(v38, v40);
        _mm256_storeu_ps((float *)(run1 + 32), v50);
        _mm256_storeu_ps((float *)(run3 + 32), v52);
        const __m256 v42 = LANES_LOW(v38, v40);
        _mm256_storeu_ps((float *)run3, v44);
        _mm256_storeu_ps((float *)run1, v42);
        _mm256_storeu_ps((float *)run2, v43);
        _mm256_storeu_ps((float *)(run0 + 32), v49);
        in0 += 32; in += 32; in4 += 32; place += 4;
    }
}
