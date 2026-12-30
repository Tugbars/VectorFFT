/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix8_fcp_column_first_bwd_avx512_f32 - the first stage of FCP over the columns of a plane, of
 * radix 8.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   The backward DFTs of 8 rows, without twiddles: count columns, which are neighbours in the
 *   rows. Ls and OLs are the distances of the legs in the input and in the output, in complex
 *   values. The two may be one array where the distances are the same.
 *   from0 is the address of the first row where that row does not stand at from, before the
 *   others; else it is NULL.
 *
 * Figures, one turn of the loop: 8 columns
 *   register width         512 bits (zmm): 16 floats in a register, 32 registers
 *   arithmetic             26: 16 add/sub, 0 mul, 10 fused multiply-add, 0 sign flips
 *   shuffles               3
 *   loads / stores         8 / 8
 *   values alive at once   9 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_fcp.exe --isa avx512_f32 --kernel radix8_fcp_column_first_bwd_avx512_f32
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
static const __m512 K_sqrt_half = { 0.70710678f, 0.70710678f, 0.70710678f, 0.70710678f, 0.70710678f, 0.70710678f, 0.70710678f, 0.70710678f, 0.70710678f, 0.70710678f, 0.70710678f, 0.70710678f, 0.70710678f, 0.70710678f, 0.70710678f, 0.70710678f };
static const __m512 K_turn = { -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix8_fcp_column_first_bwd_avx512_f32(const float *from, const float *from0, float *to, float *no_to, const float *table, const float *no_table, size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    const char *z = (const char *)from;
    char *out = (char *)to;
    const size_t L = 8 * Ls, S = 8 * OLs;
    const int tail = (int)(count % 8);
    (void)no_to; (void)no_table;
    (void)table; (void)Gs; (void)OGs;
    const char *z0 = from0 ? (const char *)from0 : z;
    const size_t L3 = 3 * L;
    const size_t S3 = 3 * S;
    const char *z4 = z + 4 * L;
    char *out4 = out + 4 * S;
    for (size_t i = count / 8; i; i--) {
        const __m512 v0 = _mm512_loadu_ps((const float *)z0);
        const __m512 v1 = _mm512_loadu_ps((const float *)z4);
        const __m512 v2 = _mm512_add_ps(v0, v1);
        const __m512 v3 = _mm512_sub_ps(v0, v1);
        const __m512 v4 = _mm512_loadu_ps((const float *)(z + 2 * L));
        const __m512 v5 = _mm512_loadu_ps((const float *)(z4 + 2 * L));
        const __m512 v6 = _mm512_add_ps(v4, v5);
        const __m512 v7 = _mm512_sub_ps(v4, v5);
        const __m512 v8 = SWAP(v7);
        const __m512 v9 = _mm512_add_ps(v2, v6);
        const __m512 v10 = _mm512_sub_ps(v2, v6);
        const __m512 v11 = _mm512_fmadd_ps(K_turn, v8, v3);
        const __m512 v12 = _mm512_fnmadd_ps(K_turn, v8, v3);
        const __m512 v13 = _mm512_loadu_ps((const float *)(z + L));
        const __m512 v14 = _mm512_loadu_ps((const float *)(z4 + L3));
        const __m512 v15 = _mm512_add_ps(v13, v14);
        const __m512 v16 = _mm512_sub_ps(v13, v14);
        const __m512 v17 = SWAP(v16);
        const __m512 v18 = _mm512_loadu_ps((const float *)(z + L3));
        const __m512 v19 = _mm512_loadu_ps((const float *)(z4 + L));
        const __m512 v20 = _mm512_add_ps(v18, v19);
        const __m512 v21 = _mm512_sub_ps(v18, v19);
        const __m512 v22 = SWAP(v21);
        const __m512 v23 = _mm512_add_ps(v15, v20);
        const __m512 v24 = _mm512_sub_ps(v15, v20);
        const __m512 v25 = _mm512_sub_ps(v17, v22);
        const __m512 v26 = _mm512_add_ps(v17, v22);
        const __m512 v27 = _mm512_add_ps(v9, v23);
        _mm512_storeu_ps((float *)out, v27);
        const __m512 v28 = _mm512_sub_ps(v9, v23);
        _mm512_storeu_ps((float *)out4, v28);
        const __m512 v29 = _mm512_fmadd_ps(K_turn, v25, v10);
        const __m512 v30 = _mm512_fnmadd_ps(K_turn, v25, v10);
        _mm512_storeu_ps((float *)(out + 2 * S), v29);
        _mm512_storeu_ps((float *)(out4 + 2 * S), v30);
        const __m512 v31 = _mm512_fmadd_ps(K_turn, v26, v24);
        const __m512 v32 = _mm512_fnmadd_ps(K_turn, v26, v24);
        const __m512 v33 = _mm512_fnmadd_ps(K_sqrt_half, v31, v11);
        const __m512 v34 = _mm512_fmadd_ps(K_sqrt_half, v31, v11);
        _mm512_storeu_ps((float *)(out + S), v34);
        _mm512_storeu_ps((float *)(out4 + S), v33);
        const __m512 v35 = _mm512_fnmadd_ps(K_sqrt_half, v32, v12);
        const __m512 v36 = _mm512_fmadd_ps(K_sqrt_half, v32, v12);
        _mm512_storeu_ps((float *)(out + S3), v35);
        _mm512_storeu_ps((float *)(out4 + S3), v36);
        z0 += 64; z += 64; z4 += 64; out += 64; out4 += 64;
    }
    if (tail) {
        const __m512 v0 = load_first((const float *)z0, tail);
        const __m512 v1 = load_first((const float *)z4, tail);
        const __m512 v2 = _mm512_add_ps(v0, v1);
        const __m512 v3 = _mm512_sub_ps(v0, v1);
        const __m512 v4 = load_first((const float *)(z + 2 * L), tail);
        const __m512 v5 = load_first((const float *)(z4 + 2 * L), tail);
        const __m512 v6 = _mm512_add_ps(v4, v5);
        const __m512 v7 = _mm512_sub_ps(v4, v5);
        const __m512 v8 = SWAP(v7);
        const __m512 v9 = _mm512_add_ps(v2, v6);
        const __m512 v10 = _mm512_sub_ps(v2, v6);
        const __m512 v11 = _mm512_fmadd_ps(K_turn, v8, v3);
        const __m512 v12 = _mm512_fnmadd_ps(K_turn, v8, v3);
        const __m512 v13 = load_first((const float *)(z + L), tail);
        const __m512 v14 = load_first((const float *)(z4 + L3), tail);
        const __m512 v15 = _mm512_add_ps(v13, v14);
        const __m512 v16 = _mm512_sub_ps(v13, v14);
        const __m512 v17 = SWAP(v16);
        const __m512 v18 = load_first((const float *)(z + L3), tail);
        const __m512 v19 = load_first((const float *)(z4 + L), tail);
        const __m512 v20 = _mm512_add_ps(v18, v19);
        const __m512 v21 = _mm512_sub_ps(v18, v19);
        const __m512 v22 = SWAP(v21);
        const __m512 v23 = _mm512_add_ps(v15, v20);
        const __m512 v24 = _mm512_sub_ps(v15, v20);
        const __m512 v25 = _mm512_sub_ps(v17, v22);
        const __m512 v26 = _mm512_add_ps(v17, v22);
        const __m512 v27 = _mm512_add_ps(v9, v23);
        store_first((float *)out, v27, tail);
        const __m512 v28 = _mm512_sub_ps(v9, v23);
        store_first((float *)out4, v28, tail);
        const __m512 v29 = _mm512_fmadd_ps(K_turn, v25, v10);
        const __m512 v30 = _mm512_fnmadd_ps(K_turn, v25, v10);
        store_first((float *)(out + 2 * S), v29, tail);
        store_first((float *)(out4 + 2 * S), v30, tail);
        const __m512 v31 = _mm512_fmadd_ps(K_turn, v26, v24);
        const __m512 v32 = _mm512_fnmadd_ps(K_turn, v26, v24);
        const __m512 v33 = _mm512_fnmadd_ps(K_sqrt_half, v31, v11);
        const __m512 v34 = _mm512_fmadd_ps(K_sqrt_half, v31, v11);
        store_first((float *)(out + S), v34, tail);
        store_first((float *)(out4 + S), v33, tail);
        const __m512 v35 = _mm512_fnmadd_ps(K_sqrt_half, v32, v12);
        const __m512 v36 = _mm512_fmadd_ps(K_sqrt_half, v32, v12);
        store_first((float *)(out + S3), v35, tail);
        store_first((float *)(out4 + S3), v36, tail);
    }
}
