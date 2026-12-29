/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix4_fcp_first_bwd_avx512_f32 - the first stage of FCP, of radix 4.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   The backward DFTs of columns of the caller's array, without twiddles: 4 elements each, S
 *   apart. A turn takes 4 neighbouring columns, and the next turn the 4 after them. in points to
 *   element 1 of the first column and in0 to its element 0, which stands apart where the number
 *   of the column is negative.
 *   The results of a column are one run in the plane W, 4 values. place holds where the runs
 *   begin, 4 for each turn.
 *   The values are interleaved, 4 in a vector. All distances are in bytes.
 *
 * Figures, one turn of the loop: 4 columns
 *   register width         256 bits (ymm): 8 floats in a register, 32 registers
 *   arithmetic             8: 2 add/sub, 0 mul, 6 fused multiply-add, 0 sign flips
 *   shuffles               9
 *   loads / stores         4 / 4
 *   values alive at once   7 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_fcp.exe --isa avx512_f32 --kernel radix4_fcp_first_bwd_avx512_f32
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
static const __m256 K_turn = { -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix4_fcp_first_bwd_avx512_f32(const char *in0, const char *in, size_t S, const unsigned *place, size_t n, char *W)
{
#pragma GCC unroll 1
    for (; n; n--) {
        char *const run0 = W + place[0];
        char *const run1 = W + place[1];
        char *const run2 = W + place[2];
        char *const run3 = W + place[3];
        const __m256 v0 = _mm256_loadu_ps((const float *)in0);
        const __m256 v1 = _mm256_loadu_ps((const float *)(in + S));
        const __m256 v2 = _mm256_fmadd_ps(v0, K_one, v1);
        const __m256 v4 = _mm256_loadu_ps((const float *)in);
        const __m256 v5 = _mm256_loadu_ps((const float *)(in + 2 * S));
        const __m256 v6 = _mm256_fmadd_ps(v4, K_one, v5);
        const __m256 v9 = _mm256_add_ps(v2, v6);
        const __m256 v7 = _mm256_fmsub_ps(v4, K_one, v5);
        const __m256 v10 = _mm256_sub_ps(v2, v6);
        const __m256 v3 = _mm256_fmsub_ps(v0, K_one, v1);
        const __m256 v8 = SWAP(v7);
        const __m256 v12 = _mm256_fnmadd_ps(K_turn, v8, v3);
        const __m256 v15 = PAIRLO(v10, v12);
        const __m256 v11 = _mm256_fmadd_ps(K_turn, v8, v3);
        const __m256 v13 = PAIRLO(v9, v11);
        const __m256 v17 = LANES_LOW(v13, v15);
        const __m256 v16 = PAIRHI(v10, v12);
        const __m256 v14 = PAIRHI(v9, v11);
        _mm256_storeu_ps((float *)run0, v17);
        const __m256 v20 = LANES_HIGH(v14, v16);
        const __m256 v19 = LANES_HIGH(v13, v15);
        _mm256_storeu_ps((float *)run2, v19);
        const __m256 v18 = LANES_LOW(v14, v16);
        _mm256_storeu_ps((float *)run3, v20);
        _mm256_storeu_ps((float *)run1, v18);
        in0 += 32; in += 32; place += 4;
    }
}
