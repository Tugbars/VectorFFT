/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix3_fcp_last_bwd_avx512_f32 - the last stage of FCP, of radix 3.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   z holds 3 runs, L bytes apart, and out receives the result in natural order, its legs S bytes
 *   apart. The two may be one array where nothing is left out.
 *   A run is a sequence of pieces, each of so many vectors. Where the first radix is no multiple
 *   of 4, the last vector of a piece holds only tail values that count: the next piece is then
 *   written over the others, skip bytes from the end of the vector, and the last vector of the
 *   last piece writes no more than tail values. Else tail is 0 and the pieces are whole vectors:
 *   one of them for the chain on one thread, and one for each row, skip bytes apart, in the form
 *   for several (il_flatcp_mt.h).
 *   The values are interleaved, 4 in a vector. All distances are in bytes.
 *   tw holds a record of 4 vectors for every 4 columns, the constants of the butterfly with its
 *   twiddles in them: _fcp_record in src/core/il/rank1/il_flatcp.h writes it.
 *   The digits are signed: leg 3 - k stands for the digit -k, and its twiddle is the conjugate of
 *   leg k's. The two are added and subtracted first, and the cosine that this leaves as a factor
 *   is in the constants of the next operations.
 *   The backward transform reads the same table as the forward one: the signs of the imaginary
 *   parts are in the operations.
 *
 * Figures, one turn of the loop: 4 columns
 *   register width         256 bits (ymm): 8 floats in a register, 32 registers
 *   arithmetic             8: 2 add/sub, 0 mul, 6 fused multiply-add, 0 sign flips
 *   shuffles               1
 *   loads / stores         7 / 3
 *   values alive at once   4 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_fcp.exe --isa avx512_f32 --kernel radix3_fcp_last_bwd_avx512_f32
 */
#include <immintrin.h>
#include <stddef.h>
/* shuffles, those within the 16-byte lanes in the forms that run on two ports */
#define SWAP(a) _mm256_castsi256_ps(_mm256_shuffle_epi32(_mm256_castps_si256(a), 0xB1))
/* the first n values of v to p, n = 1, 2 or 3; nothing behind them is written */
static inline __attribute__((always_inline)) void store_first(float *p, __m256 v, int n)
{
    const __m128 low = _mm256_castps256_ps128(v);
    if (n == 1) { _mm_storel_pi((__m64 *)p, low); return; }
    _mm_storeu_ps(p, low);
    if (n == 3) _mm_storel_pi((__m64 *)(p + 4), _mm256_extractf128_ps(v, 1));
}

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix3_fcp_last_bwd_avx512_f32(const char *z, char *out, const char *tw, size_t L, size_t S, size_t pieces, size_t vectors, ptrdiff_t skip, int tail)
{
    for (;;) {
#pragma GCC unroll 1
        for (size_t i = pieces == 1 && tail ? vectors - 1 : vectors; i; i--) {
            const __m256 v1 = _mm256_loadu_ps((const float *)(z + L));
            const __m256 v2 = _mm256_loadu_ps((const float *)(z + 2 * L));
            const __m256 v4 = _mm256_add_ps(v1, v2);
            const __m256 v5 = _mm256_sub_ps(v1, v2);
            const __m256 v6 = SWAP(v5);
            const __m256 v3 = _mm256_loadu_ps((const float *)tw);
            const __m256 v7 = _mm256_fnmadd_ps(v3, v6, v4);
            const __m256 v8 = _mm256_fmadd_ps(v3, v4, v6);
            const __m256 v9 = _mm256_loadu_ps((const float *)(tw + 32));
            const __m256 v0 = _mm256_loadu_ps((const float *)z);
            const __m256 v10 = _mm256_fmadd_ps(v9, v7, v0);
            _mm256_storeu_ps((float *)out, v10);
            const __m256 v11 = _mm256_loadu_ps((const float *)(tw + 64));
            const __m256 v12 = _mm256_fnmadd_ps(v11, v7, v0);
            const __m256 v13 = _mm256_loadu_ps((const float *)(tw + 96));
            const __m256 v14 = _mm256_fmadd_ps(v13, v8, v12);
            const __m256 v15 = _mm256_fnmadd_ps(v13, v8, v12);
            _mm256_storeu_ps((float *)(out + S), v14);
            _mm256_storeu_ps((float *)(out + 2 * S), v15);
            z += 32; out += 32; tw += 128;
        }
        if (!--pieces) break;
        out += skip;
    }
    if (tail) {
        const __m256 v1 = _mm256_loadu_ps((const float *)(z + L));
        const __m256 v2 = _mm256_loadu_ps((const float *)(z + 2 * L));
        const __m256 v4 = _mm256_add_ps(v1, v2);
        const __m256 v5 = _mm256_sub_ps(v1, v2);
        const __m256 v6 = SWAP(v5);
        const __m256 v3 = _mm256_loadu_ps((const float *)tw);
        const __m256 v7 = _mm256_fnmadd_ps(v3, v6, v4);
        const __m256 v8 = _mm256_fmadd_ps(v3, v4, v6);
        const __m256 v9 = _mm256_loadu_ps((const float *)(tw + 32));
        const __m256 v0 = _mm256_loadu_ps((const float *)z);
        const __m256 v10 = _mm256_fmadd_ps(v9, v7, v0);
        store_first((float *)out, v10, tail);
        const __m256 v11 = _mm256_loadu_ps((const float *)(tw + 64));
        const __m256 v12 = _mm256_fnmadd_ps(v11, v7, v0);
        const __m256 v13 = _mm256_loadu_ps((const float *)(tw + 96));
        const __m256 v14 = _mm256_fmadd_ps(v13, v8, v12);
        const __m256 v15 = _mm256_fnmadd_ps(v13, v8, v12);
        store_first((float *)(out + S), v14, tail);
        store_first((float *)(out + 2 * S), v15, tail);
    }
}
