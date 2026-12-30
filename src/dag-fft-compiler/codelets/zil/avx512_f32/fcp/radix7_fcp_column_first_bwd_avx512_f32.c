/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix7_fcp_column_first_bwd_avx512_f32 - the first stage of FCP over the columns of a plane, of
 * radix 7.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   The backward DFTs of 7 rows, without twiddles: count columns, which are neighbours in the
 *   rows. Ls and OLs are the distances of the legs in the input and in the output, in complex
 *   values. The two may be one array where the distances are the same.
 *   from0 is the address of the first row where that row does not stand at from, before the
 *   others; else it is NULL.
 *
 * Figures, one turn of the loop: 8 columns
 *   register width         512 bits (zmm): 16 floats in a register, 32 registers
 *   arithmetic             30: 9 add/sub, 0 mul, 21 fused multiply-add, 0 sign flips
 *   shuffles               3
 *   loads / stores         7 / 7
 *   values alive at once   10 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_fcp.exe --isa avx512_f32 --kernel radix7_fcp_column_first_bwd_avx512_f32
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
static const __m512 K_cos_7_1 = { 0.6234898f, 0.6234898f, 0.6234898f, 0.6234898f, 0.6234898f, 0.6234898f, 0.6234898f, 0.6234898f, 0.6234898f, 0.6234898f, 0.6234898f, 0.6234898f, 0.6234898f, 0.6234898f, 0.6234898f, 0.6234898f };
static const __m512 K_cos_7_2 = { -0.22252093f, -0.22252093f, -0.22252093f, -0.22252093f, -0.22252093f, -0.22252093f, -0.22252093f, -0.22252093f, -0.22252093f, -0.22252093f, -0.22252093f, -0.22252093f, -0.22252093f, -0.22252093f, -0.22252093f, -0.22252093f };
static const __m512 K_cos_7_3 = { -0.90096887f, -0.90096887f, -0.90096887f, -0.90096887f, -0.90096887f, -0.90096887f, -0.90096887f, -0.90096887f, -0.90096887f, -0.90096887f, -0.90096887f, -0.90096887f, -0.90096887f, -0.90096887f, -0.90096887f, -0.90096887f };
static const __m512 K_ratio_7_1_2 = { 1.2469796f, 1.2469796f, 1.2469796f, 1.2469796f, 1.2469796f, 1.2469796f, 1.2469796f, 1.2469796f, 1.2469796f, 1.2469796f, 1.2469796f, 1.2469796f, 1.2469796f, 1.2469796f, 1.2469796f, 1.2469796f };
static const __m512 K_ratio_7_1_3 = { 0.5549581f, 0.5549581f, 0.5549581f, 0.5549581f, 0.5549581f, 0.5549581f, 0.5549581f, 0.5549581f, 0.5549581f, 0.5549581f, 0.5549581f, 0.5549581f, 0.5549581f, 0.5549581f, 0.5549581f, 0.5549581f };
static const __m512 K_ratio_7_2_2 = { -0.44504187f, -0.44504187f, -0.44504187f, -0.44504187f, -0.44504187f, -0.44504187f, -0.44504187f, -0.44504187f, -0.44504187f, -0.44504187f, -0.44504187f, -0.44504187f, -0.44504187f, -0.44504187f, -0.44504187f, -0.44504187f };
static const __m512 K_ratio_7_2_3 = { -0.80193774f, -0.80193774f, -0.80193774f, -0.80193774f, -0.80193774f, -0.80193774f, -0.80193774f, -0.80193774f, -0.80193774f, -0.80193774f, -0.80193774f, -0.80193774f, -0.80193774f, -0.80193774f, -0.80193774f, -0.80193774f };
static const __m512 K_ratio_7_3_2 = { -1.8019377f, -1.8019377f, -1.8019377f, -1.8019377f, -1.8019377f, -1.8019377f, -1.8019377f, -1.8019377f, -1.8019377f, -1.8019377f, -1.8019377f, -1.8019377f, -1.8019377f, -1.8019377f, -1.8019377f, -1.8019377f };
static const __m512 K_ratio_7_3_3 = { 2.2469796f, 2.2469796f, 2.2469796f, 2.2469796f, 2.2469796f, 2.2469796f, 2.2469796f, 2.2469796f, 2.2469796f, 2.2469796f, 2.2469796f, 2.2469796f, 2.2469796f, 2.2469796f, 2.2469796f, 2.2469796f };
static const __m512 K_sin_7_1 = { -0.7818315f, 0.7818315f, -0.7818315f, 0.7818315f, -0.7818315f, 0.7818315f, -0.7818315f, 0.7818315f, -0.7818315f, 0.7818315f, -0.7818315f, 0.7818315f, -0.7818315f, 0.7818315f, -0.7818315f, 0.7818315f };
static const __m512 K_sin_7_2 = { -0.9749279f, 0.9749279f, -0.9749279f, 0.9749279f, -0.9749279f, 0.9749279f, -0.9749279f, 0.9749279f, -0.9749279f, 0.9749279f, -0.9749279f, 0.9749279f, -0.9749279f, 0.9749279f, -0.9749279f, 0.9749279f };
static const __m512 K_sin_7_3 = { -0.43388374f, 0.43388374f, -0.43388374f, 0.43388374f, -0.43388374f, 0.43388374f, -0.43388374f, 0.43388374f, -0.43388374f, 0.43388374f, -0.43388374f, 0.43388374f, -0.43388374f, 0.43388374f, -0.43388374f, 0.43388374f };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix7_fcp_column_first_bwd_avx512_f32(const float *from, const float *from0, float *to, float *no_to, const float *table, const float *no_table, size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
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
        const __m512 v1 = _mm512_loadu_ps((const float *)(z + L));
        const __m512 v2 = _mm512_loadu_ps((const float *)(z4 + 2 * L));
        const __m512 v3 = _mm512_add_ps(v1, v2);
        const __m512 v4 = _mm512_sub_ps(v1, v2);
        const __m512 v5 = SWAP(v4);
        const __m512 v6 = _mm512_loadu_ps((const float *)(z + 2 * L));
        const __m512 v7 = _mm512_loadu_ps((const float *)(z4 + L));
        const __m512 v8 = _mm512_add_ps(v6, v7);
        const __m512 v9 = _mm512_sub_ps(v6, v7);
        const __m512 v10 = SWAP(v9);
        const __m512 v11 = _mm512_loadu_ps((const float *)(z + L3));
        const __m512 v12 = _mm512_loadu_ps((const float *)z4);
        const __m512 v13 = _mm512_add_ps(v11, v12);
        const __m512 v14 = _mm512_sub_ps(v11, v12);
        const __m512 v15 = SWAP(v14);
        const __m512 v16 = _mm512_add_ps(v8, v13);
        const __m512 v17 = _mm512_add_ps(v3, v16);
        const __m512 v0 = _mm512_loadu_ps((const float *)z0);
        const __m512 v18 = _mm512_add_ps(v0, v17);
        _mm512_storeu_ps((float *)out, v18);
        const __m512 v19 = _mm512_fmadd_ps(K_cos_7_1, v3, v0);
        const __m512 v20 = _mm512_fmadd_ps(K_cos_7_2, v8, v19);
        const __m512 v21 = _mm512_fmadd_ps(K_cos_7_3, v13, v20);
        const __m512 v22 = _mm512_fmadd_ps(K_ratio_7_1_2, v10, v5);
        const __m512 v23 = _mm512_fmadd_ps(K_ratio_7_1_3, v15, v22);
        const __m512 v24 = _mm512_fmadd_ps(K_sin_7_1, v23, v21);
        const __m512 v25 = _mm512_fnmadd_ps(K_sin_7_1, v23, v21);
        _mm512_storeu_ps((float *)(out + S), v24);
        _mm512_storeu_ps((float *)(out4 + 2 * S), v25);
        const __m512 v26 = _mm512_fmadd_ps(K_cos_7_2, v3, v0);
        const __m512 v27 = _mm512_fmadd_ps(K_cos_7_3, v8, v26);
        const __m512 v28 = _mm512_fmadd_ps(K_cos_7_1, v13, v27);
        const __m512 v29 = _mm512_fmadd_ps(K_ratio_7_2_2, v10, v5);
        const __m512 v30 = _mm512_fmadd_ps(K_ratio_7_2_3, v15, v29);
        const __m512 v31 = _mm512_fmadd_ps(K_sin_7_2, v30, v28);
        const __m512 v32 = _mm512_fnmadd_ps(K_sin_7_2, v30, v28);
        _mm512_storeu_ps((float *)(out + 2 * S), v31);
        _mm512_storeu_ps((float *)(out4 + S), v32);
        const __m512 v33 = _mm512_fmadd_ps(K_cos_7_3, v3, v0);
        const __m512 v34 = _mm512_fmadd_ps(K_cos_7_1, v8, v33);
        const __m512 v35 = _mm512_fmadd_ps(K_cos_7_2, v13, v34);
        const __m512 v36 = _mm512_fmadd_ps(K_ratio_7_3_2, v10, v5);
        const __m512 v37 = _mm512_fmadd_ps(K_ratio_7_3_3, v15, v36);
        const __m512 v38 = _mm512_fmadd_ps(K_sin_7_3, v37, v35);
        const __m512 v39 = _mm512_fnmadd_ps(K_sin_7_3, v37, v35);
        _mm512_storeu_ps((float *)(out + S3), v38);
        _mm512_storeu_ps((float *)out4, v39);
        z0 += 64; z += 64; z4 += 64; out += 64; out4 += 64;
    }
    if (tail) {
        const __m512 v1 = load_first((const float *)(z + L), tail);
        const __m512 v2 = load_first((const float *)(z4 + 2 * L), tail);
        const __m512 v3 = _mm512_add_ps(v1, v2);
        const __m512 v4 = _mm512_sub_ps(v1, v2);
        const __m512 v5 = SWAP(v4);
        const __m512 v6 = load_first((const float *)(z + 2 * L), tail);
        const __m512 v7 = load_first((const float *)(z4 + L), tail);
        const __m512 v8 = _mm512_add_ps(v6, v7);
        const __m512 v9 = _mm512_sub_ps(v6, v7);
        const __m512 v10 = SWAP(v9);
        const __m512 v11 = load_first((const float *)(z + L3), tail);
        const __m512 v12 = load_first((const float *)z4, tail);
        const __m512 v13 = _mm512_add_ps(v11, v12);
        const __m512 v14 = _mm512_sub_ps(v11, v12);
        const __m512 v15 = SWAP(v14);
        const __m512 v16 = _mm512_add_ps(v8, v13);
        const __m512 v17 = _mm512_add_ps(v3, v16);
        const __m512 v0 = load_first((const float *)z0, tail);
        const __m512 v18 = _mm512_add_ps(v0, v17);
        store_first((float *)out, v18, tail);
        const __m512 v19 = _mm512_fmadd_ps(K_cos_7_1, v3, v0);
        const __m512 v20 = _mm512_fmadd_ps(K_cos_7_2, v8, v19);
        const __m512 v21 = _mm512_fmadd_ps(K_cos_7_3, v13, v20);
        const __m512 v22 = _mm512_fmadd_ps(K_ratio_7_1_2, v10, v5);
        const __m512 v23 = _mm512_fmadd_ps(K_ratio_7_1_3, v15, v22);
        const __m512 v24 = _mm512_fmadd_ps(K_sin_7_1, v23, v21);
        const __m512 v25 = _mm512_fnmadd_ps(K_sin_7_1, v23, v21);
        store_first((float *)(out + S), v24, tail);
        store_first((float *)(out4 + 2 * S), v25, tail);
        const __m512 v26 = _mm512_fmadd_ps(K_cos_7_2, v3, v0);
        const __m512 v27 = _mm512_fmadd_ps(K_cos_7_3, v8, v26);
        const __m512 v28 = _mm512_fmadd_ps(K_cos_7_1, v13, v27);
        const __m512 v29 = _mm512_fmadd_ps(K_ratio_7_2_2, v10, v5);
        const __m512 v30 = _mm512_fmadd_ps(K_ratio_7_2_3, v15, v29);
        const __m512 v31 = _mm512_fmadd_ps(K_sin_7_2, v30, v28);
        const __m512 v32 = _mm512_fnmadd_ps(K_sin_7_2, v30, v28);
        store_first((float *)(out + 2 * S), v31, tail);
        store_first((float *)(out4 + S), v32, tail);
        const __m512 v33 = _mm512_fmadd_ps(K_cos_7_3, v3, v0);
        const __m512 v34 = _mm512_fmadd_ps(K_cos_7_1, v8, v33);
        const __m512 v35 = _mm512_fmadd_ps(K_cos_7_2, v13, v34);
        const __m512 v36 = _mm512_fmadd_ps(K_ratio_7_3_2, v10, v5);
        const __m512 v37 = _mm512_fmadd_ps(K_ratio_7_3_3, v15, v36);
        const __m512 v38 = _mm512_fmadd_ps(K_sin_7_3, v37, v35);
        const __m512 v39 = _mm512_fnmadd_ps(K_sin_7_3, v37, v35);
        store_first((float *)(out + S3), v38, tail);
        store_first((float *)out4, v39, tail);
    }
}
