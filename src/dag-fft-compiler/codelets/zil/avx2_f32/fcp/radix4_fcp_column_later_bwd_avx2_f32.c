/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix4_fcp_column_later_bwd_avx2_f32 - a later stage of FCP over the columns of a plane, of
 * radix 4.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   The butterflies of OGs digits, Gs complex values apart: 4 rows each, of count columns, which
 *   are neighbours in the rows. Ls and OLs are the distances of the legs in the input and in the
 *   output, in complex values. The two may be one array where the distances are the same.
 *   table holds a record of 5 constants for every digit, 8 bytes each, the constants of the
 *   butterfly with its twiddles in them: vfft_fcp_column_table in src/core/il/rank1/il_flatcp.h
 *   writes it. All columns of a row have the same twiddles.
 *   The digits are signed: leg 4 - k stands for the digit -k, and its twiddle is the conjugate of
 *   leg k's. The two are added and subtracted first, and the cosine that this leaves as a factor
 *   is in the constants of the next operations.
 *   The backward transform reads the same table as the forward one: the signs of the imaginary
 *   parts are in the operations.
 *
 * Figures, one turn of the loop: 4 columns
 *   register width         256 bits (ymm): 8 floats in a register, 16 registers
 *   arithmetic             11: 2 add/sub, 0 mul, 9 fused multiply-add, 0 sign flips
 *   shuffles               2
 *   loads / stores         4 / 4
 *   values alive at once   5 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_fcp.exe --isa avx2_f32 --kernel radix4_fcp_column_later_bwd_avx2_f32
 */
#include <immintrin.h>
#include <stddef.h>
/* shuffles, those within the 16-byte lanes in the forms that run on two ports */
#define SWAP(a) _mm256_castsi256_ps(_mm256_shuffle_epi32(_mm256_castps_si256(a), 0xB1))
/* the first n values at p, n = 1, 2 or 3; nothing behind them is read, and the others are 0 */
static inline __attribute__((always_inline)) __m256 load_first(const float *p, int n)
{
    if (n == 1) return _mm256_zextps128_ps256(_mm_castsi128_ps(_mm_loadl_epi64((const __m128i *)p)));
    const __m256 two = _mm256_zextps128_ps256(_mm_loadu_ps(p));
    return n == 2 ? two : _mm256_insertf128_ps(two, _mm_castsi128_ps(_mm_loadl_epi64((const __m128i *)(p + 4))), 1);
}
/* the first n values of v to p, n = 1, 2 or 3; nothing behind them is written */
static inline __attribute__((always_inline)) void store_first(float *p, __m256 v, int n)
{
    const __m128 low = _mm256_castps256_ps128(v);
    if (n == 1) { _mm_storel_pi((__m64 *)p, low); return; }
    _mm_storeu_ps(p, low);
    if (n == 3) _mm_storel_pi((__m64 *)(p + 4), _mm256_extractf128_ps(v, 1));
}
/* the value at p in all four places of the vector */
static inline __attribute__((always_inline)) __m256 every_lane(const char *p)
{
    return _mm256_castsi256_ps(_mm256_broadcastq_epi64(_mm_loadl_epi64((const __m128i *)p)));
}

void radix4_fcp_column_later_bwd_avx2_f32(const float *from, const float *no_from, float *to, float *no_to, const float *table, const float *no_table, size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    const char *z = (const char *)from;
    char *out = (char *)to;
    const size_t L = 8 * Ls, S = 8 * OLs;
    const int tail = (int)(count % 4);
    (void)no_to; (void)no_table;
    (void)no_from;
    const char *tw = (const char *)table;
    const size_t next = 8 * Gs - 32 * (count / 4);
    const size_t L3 = 3 * L;
    const size_t S3 = 3 * S;
    for (; OGs; OGs--) {
        const __m256 c0 = every_lane(tw + 0);
        const __m256 c1 = every_lane(tw + 8);
        const __m256 c2 = every_lane(tw + 16);
        const __m256 c3 = every_lane(tw + 24);
        const __m256 c4 = every_lane(tw + 32);
        for (size_t i = count / 4; i; i--) {
            const __m256 v1 = _mm256_loadu_ps((const float *)(z + 2 * L));
            const __m256 v2 = SWAP(v1);
            const __m256 v3 = _mm256_fnmadd_ps(c0, v2, v1);
            const __m256 v0 = _mm256_loadu_ps((const float *)z);
            const __m256 v4 = _mm256_fnmadd_ps(c1, v3, v0);
            const __m256 v5 = _mm256_fmadd_ps(c1, v3, v0);
            const __m256 v6 = _mm256_loadu_ps((const float *)(z + L));
            const __m256 v7 = _mm256_loadu_ps((const float *)(z + L3));
            const __m256 v8 = _mm256_add_ps(v6, v7);
            const __m256 v9 = _mm256_sub_ps(v6, v7);
            const __m256 v10 = SWAP(v9);
            const __m256 v11 = _mm256_fnmadd_ps(c2, v10, v8);
            const __m256 v12 = _mm256_fmadd_ps(c2, v8, v10);
            const __m256 v13 = _mm256_fnmadd_ps(c3, v11, v5);
            const __m256 v14 = _mm256_fmadd_ps(c3, v11, v5);
            _mm256_storeu_ps((float *)out, v14);
            _mm256_storeu_ps((float *)(out + 2 * S), v13);
            const __m256 v15 = _mm256_fmadd_ps(c4, v12, v4);
            const __m256 v16 = _mm256_fnmadd_ps(c4, v12, v4);
            _mm256_storeu_ps((float *)(out + S), v15);
            _mm256_storeu_ps((float *)(out + S3), v16);
            z += 32; out += 32;
        }
        if (tail) {
            const __m256 v1 = load_first((const float *)(z + 2 * L), tail);
            const __m256 v2 = SWAP(v1);
            const __m256 v3 = _mm256_fnmadd_ps(c0, v2, v1);
            const __m256 v0 = load_first((const float *)z, tail);
            const __m256 v4 = _mm256_fnmadd_ps(c1, v3, v0);
            const __m256 v5 = _mm256_fmadd_ps(c1, v3, v0);
            const __m256 v6 = load_first((const float *)(z + L), tail);
            const __m256 v7 = load_first((const float *)(z + L3), tail);
            const __m256 v8 = _mm256_add_ps(v6, v7);
            const __m256 v9 = _mm256_sub_ps(v6, v7);
            const __m256 v10 = SWAP(v9);
            const __m256 v11 = _mm256_fnmadd_ps(c2, v10, v8);
            const __m256 v12 = _mm256_fmadd_ps(c2, v8, v10);
            const __m256 v13 = _mm256_fnmadd_ps(c3, v11, v5);
            const __m256 v14 = _mm256_fmadd_ps(c3, v11, v5);
            store_first((float *)out, v14, tail);
            store_first((float *)(out + 2 * S), v13, tail);
            const __m256 v15 = _mm256_fmadd_ps(c4, v12, v4);
            const __m256 v16 = _mm256_fnmadd_ps(c4, v12, v4);
            store_first((float *)(out + S), v15, tail);
            store_first((float *)(out + S3), v16, tail);
        }
        z += next; out += next; tw += 40;
    }
}
