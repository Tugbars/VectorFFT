/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix5_fcp_column_first_bwd_avx2_f32 - the first stage of FCP over the columns of a plane, of
 * radix 5.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   The backward DFTs of 5 rows, without twiddles: count columns, which are neighbours in the
 *   rows. Ls and OLs are the distances of the legs in the input and in the output, in complex
 *   values. The two may be one array where the distances are the same.
 *   from0 is the address of the first row where that row does not stand at from, before the
 *   others; else it is NULL.
 *
 * Figures, one turn of the loop: 4 columns
 *   register width         256 bits (ymm): 8 floats in a register, 16 registers
 *   arithmetic             16: 7 add/sub, 0 mul, 9 fused multiply-add, 0 sign flips
 *   shuffles               2
 *   loads / stores         5 / 5
 *   values alive at once   6 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_fcp.exe --isa avx2_f32 --kernel radix5_fcp_column_first_bwd_avx2_f32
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
static const __m256 K_quarter = { 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f };
static const __m256 K_ratio_5 = { 0.618034f, 0.618034f, 0.618034f, 0.618034f, 0.618034f, 0.618034f, 0.618034f, 0.618034f };
static const __m256 K_root_5 = { 0.559017f, 0.559017f, 0.559017f, 0.559017f, 0.559017f, 0.559017f, 0.559017f, 0.559017f };
static const __m256 K_sin_5 = { -0.95105652f, 0.95105652f, -0.95105652f, 0.95105652f, -0.95105652f, 0.95105652f, -0.95105652f, 0.95105652f };

void radix5_fcp_column_first_bwd_avx2_f32(const float *from, const float *from0, float *to, float *no_to, const float *table, const float *no_table, size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    const char *z = (const char *)from;
    char *out = (char *)to;
    const size_t L = 8 * Ls, S = 8 * OLs;
    const int tail = (int)(count % 4);
    (void)no_to; (void)no_table;
    (void)table; (void)Gs; (void)OGs;
    const char *z0 = from0 ? (const char *)from0 : z;
    const size_t L3 = 3 * L;
    const size_t S3 = 3 * S;
    const char *z4 = z + 4 * L;
    char *out4 = out + 4 * S;
    for (size_t i = count / 4; i; i--) {
        const __m256 v1 = _mm256_loadu_ps((const float *)(z + L));
        const __m256 v2 = _mm256_loadu_ps((const float *)z4);
        const __m256 v3 = _mm256_add_ps(v1, v2);
        const __m256 v4 = _mm256_sub_ps(v1, v2);
        const __m256 v5 = SWAP(v4);
        const __m256 v6 = _mm256_loadu_ps((const float *)(z + 2 * L));
        const __m256 v7 = _mm256_loadu_ps((const float *)(z + L3));
        const __m256 v8 = _mm256_add_ps(v6, v7);
        const __m256 v9 = _mm256_sub_ps(v6, v7);
        const __m256 v10 = SWAP(v9);
        const __m256 v11 = _mm256_add_ps(v3, v8);
        const __m256 v12 = _mm256_sub_ps(v3, v8);
        const __m256 v0 = _mm256_loadu_ps((const float *)z0);
        const __m256 v13 = _mm256_add_ps(v0, v11);
        _mm256_storeu_ps((float *)out, v13);
        const __m256 v14 = _mm256_fnmadd_ps(K_quarter, v11, v0);
        const __m256 v15 = _mm256_fmadd_ps(K_root_5, v12, v14);
        const __m256 v16 = _mm256_fnmadd_ps(K_root_5, v12, v14);
        const __m256 v17 = _mm256_fmadd_ps(K_ratio_5, v10, v5);
        const __m256 v18 = _mm256_fmsub_ps(K_ratio_5, v5, v10);
        const __m256 v19 = _mm256_fmadd_ps(K_sin_5, v17, v15);
        const __m256 v20 = _mm256_fnmadd_ps(K_sin_5, v17, v15);
        _mm256_storeu_ps((float *)(out + S), v19);
        _mm256_storeu_ps((float *)out4, v20);
        const __m256 v21 = _mm256_fmadd_ps(K_sin_5, v18, v16);
        const __m256 v22 = _mm256_fnmadd_ps(K_sin_5, v18, v16);
        _mm256_storeu_ps((float *)(out + 2 * S), v21);
        _mm256_storeu_ps((float *)(out + S3), v22);
        z0 += 32; z += 32; z4 += 32; out += 32; out4 += 32;
    }
    if (tail) {
        const __m256 v1 = load_first((const float *)(z + L), tail);
        const __m256 v2 = load_first((const float *)z4, tail);
        const __m256 v3 = _mm256_add_ps(v1, v2);
        const __m256 v4 = _mm256_sub_ps(v1, v2);
        const __m256 v5 = SWAP(v4);
        const __m256 v6 = load_first((const float *)(z + 2 * L), tail);
        const __m256 v7 = load_first((const float *)(z + L3), tail);
        const __m256 v8 = _mm256_add_ps(v6, v7);
        const __m256 v9 = _mm256_sub_ps(v6, v7);
        const __m256 v10 = SWAP(v9);
        const __m256 v11 = _mm256_add_ps(v3, v8);
        const __m256 v12 = _mm256_sub_ps(v3, v8);
        const __m256 v0 = load_first((const float *)z0, tail);
        const __m256 v13 = _mm256_add_ps(v0, v11);
        store_first((float *)out, v13, tail);
        const __m256 v14 = _mm256_fnmadd_ps(K_quarter, v11, v0);
        const __m256 v15 = _mm256_fmadd_ps(K_root_5, v12, v14);
        const __m256 v16 = _mm256_fnmadd_ps(K_root_5, v12, v14);
        const __m256 v17 = _mm256_fmadd_ps(K_ratio_5, v10, v5);
        const __m256 v18 = _mm256_fmsub_ps(K_ratio_5, v5, v10);
        const __m256 v19 = _mm256_fmadd_ps(K_sin_5, v17, v15);
        const __m256 v20 = _mm256_fnmadd_ps(K_sin_5, v17, v15);
        store_first((float *)(out + S), v19, tail);
        store_first((float *)out4, v20, tail);
        const __m256 v21 = _mm256_fmadd_ps(K_sin_5, v18, v16);
        const __m256 v22 = _mm256_fnmadd_ps(K_sin_5, v18, v16);
        store_first((float *)(out + 2 * S), v21, tail);
        store_first((float *)(out + S3), v22, tail);
    }
}
