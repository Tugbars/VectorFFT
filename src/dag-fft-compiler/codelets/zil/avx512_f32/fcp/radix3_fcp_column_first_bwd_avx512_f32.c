/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix3_fcp_column_first_bwd_avx512_f32 - the first stage of FCP over the columns of a plane, of
 * radix 3.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   The backward DFTs of 3 rows, without twiddles: count columns, which are neighbours in the
 *   rows. Ls and OLs are the distances of the legs in the input and in the output, in complex
 *   values. The two may be one array where the distances are the same.
 *   from0 is the address of the first row where that row does not stand at from, before the
 *   others; else it is NULL.
 *
 * Figures, one turn of the loop: 8 columns
 *   register width         512 bits (zmm): 16 floats in a register, 32 registers
 *   arithmetic             6: 3 add/sub, 0 mul, 3 fused multiply-add, 0 sign flips
 *   shuffles               1
 *   loads / stores         3 / 3
 *   values alive at once   4 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_fcp.exe --isa avx512_f32 --kernel radix3_fcp_column_first_bwd_avx512_f32
 */
#include <immintrin.h>
#include <stddef.h>
/* a shuffle within the 16-byte lanes */
#define SWAP(a) _mm512_permute_ps(a, 0xB1)
/* the first n values at p, n = 1 to 7; nothing behind them is read, and the others are 0 */
static inline __attribute__((always_inline)) __m512 load_first(const float *p, int n)
{
    return _mm512_maskz_loadu_ps((__mmask16)((1u << 2 * n) - 1), p);
}
/* the first n values of v to p, n = 1 to 7; nothing behind them is written */
static inline __attribute__((always_inline)) void store_first(float *p, __m512 v, int n)
{
    _mm512_mask_storeu_ps(p, (__mmask16)((1u << 2 * n) - 1), v);
}
static const __m512 K_half = { 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f };
static const __m512 K_sin_3 = { -0.8660254f, 0.8660254f, -0.8660254f, 0.8660254f, -0.8660254f, 0.8660254f, -0.8660254f, 0.8660254f, -0.8660254f, 0.8660254f, -0.8660254f, 0.8660254f, -0.8660254f, 0.8660254f, -0.8660254f, 0.8660254f };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix3_fcp_column_first_bwd_avx512_f32(const float *from, const float *from0, float *to, float *no_to, const float *table, const float *no_table, size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    const char *z = (const char *)from;
    char *out = (char *)to;
    const size_t L = 8 * Ls, S = 8 * OLs;
    const int tail = (int)(count % 8);
    (void)no_to; (void)no_table;
    (void)table; (void)Gs; (void)OGs;
    const char *z0 = from0 ? (const char *)from0 : z;
    for (size_t i = count / 8; i; i--) {
        const __m512 v1 = _mm512_loadu_ps((const float *)(z + L));
        const __m512 v2 = _mm512_loadu_ps((const float *)(z + 2 * L));
        const __m512 v3 = _mm512_add_ps(v1, v2);
        const __m512 v4 = _mm512_sub_ps(v1, v2);
        const __m512 v5 = SWAP(v4);
        const __m512 v0 = _mm512_loadu_ps((const float *)z0);
        const __m512 v6 = _mm512_add_ps(v0, v3);
        _mm512_storeu_ps((float *)out, v6);
        const __m512 v7 = _mm512_fnmadd_ps(K_half, v3, v0);
        const __m512 v8 = _mm512_fmadd_ps(K_sin_3, v5, v7);
        const __m512 v9 = _mm512_fnmadd_ps(K_sin_3, v5, v7);
        _mm512_storeu_ps((float *)(out + S), v8);
        _mm512_storeu_ps((float *)(out + 2 * S), v9);
        z0 += 64; z += 64; out += 64;
    }
    if (tail) {
        const __m512 v1 = load_first((const float *)(z + L), tail);
        const __m512 v2 = load_first((const float *)(z + 2 * L), tail);
        const __m512 v3 = _mm512_add_ps(v1, v2);
        const __m512 v4 = _mm512_sub_ps(v1, v2);
        const __m512 v5 = SWAP(v4);
        const __m512 v0 = load_first((const float *)z0, tail);
        const __m512 v6 = _mm512_add_ps(v0, v3);
        store_first((float *)out, v6, tail);
        const __m512 v7 = _mm512_fnmadd_ps(K_half, v3, v0);
        const __m512 v8 = _mm512_fmadd_ps(K_sin_3, v5, v7);
        const __m512 v9 = _mm512_fnmadd_ps(K_sin_3, v5, v7);
        store_first((float *)(out + S), v8, tail);
        store_first((float *)(out + 2 * S), v9, tail);
    }
}
