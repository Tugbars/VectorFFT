/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix5_fcp_first_bwd_avx512_f32 - the first stage of FCP, of radix 5.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   The backward DFTs of columns of the caller's array, without twiddles: 5 elements each, S
 *   apart. A turn takes 4 neighbouring columns, and the next turn the 4 after them. in points to
 *   element 1 of the first column and in0 to its element 0, which stands apart where the number
 *   of the column is negative.
 *   The results of a column are one run in the plane W, 8 values, of which the last 3 are results
 *   of other columns and count for nothing. place holds where the runs begin, 4 for each turn.
 *   The values are interleaved, 4 in a vector. All distances are in bytes.
 *
 * Figures, one turn of the loop: 4 columns
 *   register width         256 bits (ymm): 8 floats in a register, 32 registers
 *   arithmetic             16: 3 add/sub, 0 mul, 13 fused multiply-add, 0 sign flips
 *   shuffles               13
 *   loads / stores         5 / 8
 *   values alive at once   10 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_fcp.exe --isa avx512_f32 --kernel radix5_fcp_first_bwd_avx512_f32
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
#define LANES_SWAP(a) _mm256_permute2f128_ps(a, a, 0x01)
/* one, by reference: a multiply-add by it stays one */
extern const float fcp_one_avx512_f32[8];
#define K_one (*(const __m256 *)fcp_one_avx512_f32)
static const __m256 K_quarter = { 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f };
static const __m256 K_ratio_5 = { 0.618034f, 0.618034f, 0.618034f, 0.618034f, 0.618034f, 0.618034f, 0.618034f, 0.618034f };
static const __m256 K_root_5 = { 0.559017f, 0.559017f, 0.559017f, 0.559017f, 0.559017f, 0.559017f, 0.559017f, 0.559017f };
static const __m256 K_sin_5 = { -0.95105652f, 0.95105652f, -0.95105652f, 0.95105652f, -0.95105652f, 0.95105652f, -0.95105652f, 0.95105652f };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix5_fcp_first_bwd_avx512_f32(const char *in0, const char *in, size_t S, const unsigned *place, size_t n, char *W)
{
    const size_t S3 = 3 * S;
#pragma GCC unroll 1
    for (; n; n--) {
        char *const run0 = W + place[0];
        char *const run1 = W + place[1];
        char *const run2 = W + place[2];
        char *const run3 = W + place[3];
        const __m256 v6 = _mm256_loadu_ps((const float *)(in + S));
        const __m256 v7 = _mm256_loadu_ps((const float *)(in + 2 * S));
        const __m256 v8 = _mm256_fmadd_ps(v6, K_one, v7);
        const __m256 v1 = _mm256_loadu_ps((const float *)in);
        const __m256 v2 = _mm256_loadu_ps((const float *)(in + S3));
        const __m256 v3 = _mm256_fmadd_ps(v1, K_one, v2);
        const __m256 v4 = _mm256_sub_ps(v1, v2);
        const __m256 v11 = _mm256_add_ps(v3, v8);
        const __m256 v0 = _mm256_loadu_ps((const float *)in0);
        const __m256 v14 = _mm256_fnmadd_ps(K_quarter, v11, v0);
        const __m256 v5 = SWAP(v4);
        const __m256 v9 = _mm256_fmsub_ps(v6, K_one, v7);
        const __m256 v10 = SWAP(v9);
        const __m256 v12 = _mm256_fmsub_ps(v3, K_one, v8);
        const __m256 v15 = _mm256_fmadd_ps(K_root_5, v12, v14);
        const __m256 v17 = _mm256_fmadd_ps(K_ratio_5, v10, v5);
        const __m256 v16 = _mm256_fnmadd_ps(K_root_5, v12, v14);
        const __m256 v18 = _mm256_fmsub_ps(K_ratio_5, v5, v10);
        const __m256 v20 = _mm256_fnmadd_ps(K_sin_5, v17, v15);
        const __m256 v32 = LANES_SWAP(v20);
        const __m256 v21 = _mm256_fmadd_ps(K_sin_5, v18, v16);
        const __m256 v31 = PAIRHI(v20, v20);
        const __m256 v13 = _mm256_add_ps(v0, v11);
        const __m256 v33 = LANES_SWAP(v31);
        const __m256 v19 = _mm256_fmadd_ps(K_sin_5, v17, v15);
        _mm256_storeu_ps((float *)(run1 + 32), v31);
        _mm256_storeu_ps((float *)(run0 + 32), v20);
        const __m256 v22 = _mm256_fnmadd_ps(K_sin_5, v18, v16);
        _mm256_storeu_ps((float *)(run3 + 32), v33);
        const __m256 v23 = PAIRLO(v13, v19);
        _mm256_storeu_ps((float *)(run2 + 32), v32);
        const __m256 v26 = PAIRHI(v21, v22);
        const __m256 v24 = PAIRHI(v13, v19);
        const __m256 v25 = PAIRLO(v21, v22);
        const __m256 v30 = LANES_HIGH(v24, v26);
        const __m256 v28 = LANES_LOW(v24, v26);
        _mm256_storeu_ps((float *)run3, v30);
        _mm256_storeu_ps((float *)run1, v28);
        const __m256 v27 = LANES_LOW(v23, v25);
        const __m256 v29 = LANES_HIGH(v23, v25);
        _mm256_storeu_ps((float *)run2, v29);
        _mm256_storeu_ps((float *)run0, v27);
        in0 += 32; in += 32; place += 4;
    }
}
