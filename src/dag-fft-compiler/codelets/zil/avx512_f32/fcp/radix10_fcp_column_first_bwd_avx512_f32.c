/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix10_fcp_column_first_bwd_avx512_f32 - the first stage of FCP over the columns of a plane,
 * of radix 10.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   The backward DFTs of 10 rows, without twiddles: count columns, which are neighbours in the
 *   rows. Ls and OLs are the distances of the legs in the input and in the output, in complex
 *   values. The two may be one array where the distances are the same.
 *   from0 is the address of the first row where that row does not stand at from, before the
 *   others; else it is NULL.
 *   The transform is one of 2 x 5 points. The two numbers are coprime, so there are no twiddles
 *   between the two steps.
 *
 * Figures, one turn of the loop: 8 columns
 *   register width         512 bits (zmm): 16 floats in a register, 32 registers
 *   arithmetic             42: 24 add/sub, 0 mul, 18 fused multiply-add, 0 sign flips
 *   shuffles               4
 *   loads / stores         10 / 10
 *   values alive at once   11 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_fcp.exe --isa avx512_f32 --kernel radix10_fcp_column_first_bwd_avx512_f32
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
static const __m512 K_quarter = { 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f };
static const __m512 K_ratio_5 = { 0.618034f, 0.618034f, 0.618034f, 0.618034f, 0.618034f, 0.618034f, 0.618034f, 0.618034f, 0.618034f, 0.618034f, 0.618034f, 0.618034f, 0.618034f, 0.618034f, 0.618034f, 0.618034f };
static const __m512 K_root_5 = { 0.559017f, 0.559017f, 0.559017f, 0.559017f, 0.559017f, 0.559017f, 0.559017f, 0.559017f, 0.559017f, 0.559017f, 0.559017f, 0.559017f, 0.559017f, 0.559017f, 0.559017f, 0.559017f };
static const __m512 K_sin_5 = { -0.95105652f, 0.95105652f, -0.95105652f, 0.95105652f, -0.95105652f, 0.95105652f, -0.95105652f, 0.95105652f, -0.95105652f, 0.95105652f, -0.95105652f, 0.95105652f, -0.95105652f, 0.95105652f, -0.95105652f, 0.95105652f };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix10_fcp_column_first_bwd_avx512_f32(const float *from, const float *from0, float *to, float *no_to, const float *table, const float *no_table, size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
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
    const char *z8 = z + 8 * L;
    char *out4 = out + 4 * S;
    char *out8 = out + 8 * S;
    for (size_t i = count / 8; i; i--) {
        const __m512 v0 = _mm512_loadu_ps((const float *)z0);
        const __m512 v1 = _mm512_loadu_ps((const float *)(z4 + L));
        const __m512 v2 = _mm512_add_ps(v0, v1);
        const __m512 v3 = _mm512_sub_ps(v0, v1);
        const __m512 v4 = _mm512_loadu_ps((const float *)(z + 2 * L));
        const __m512 v5 = _mm512_loadu_ps((const float *)(z4 + L3));
        const __m512 v6 = _mm512_add_ps(v4, v5);
        const __m512 v7 = _mm512_sub_ps(v4, v5);
        const __m512 v8 = _mm512_loadu_ps((const float *)z4);
        const __m512 v9 = _mm512_loadu_ps((const float *)(z8 + L));
        const __m512 v10 = _mm512_add_ps(v8, v9);
        const __m512 v11 = _mm512_sub_ps(v8, v9);
        const __m512 v12 = _mm512_loadu_ps((const float *)(z4 + 2 * L));
        const __m512 v13 = _mm512_loadu_ps((const float *)(z + L));
        const __m512 v14 = _mm512_add_ps(v12, v13);
        const __m512 v15 = _mm512_sub_ps(v12, v13);
        const __m512 v16 = _mm512_loadu_ps((const float *)z8);
        const __m512 v17 = _mm512_loadu_ps((const float *)(z + L3));
        const __m512 v18 = _mm512_add_ps(v16, v17);
        const __m512 v19 = _mm512_sub_ps(v16, v17);
        const __m512 v20 = _mm512_add_ps(v6, v18);
        const __m512 v21 = _mm512_sub_ps(v6, v18);
        const __m512 v22 = SWAP(v21);
        const __m512 v23 = _mm512_add_ps(v10, v14);
        const __m512 v24 = _mm512_sub_ps(v10, v14);
        const __m512 v25 = SWAP(v24);
        const __m512 v26 = _mm512_add_ps(v20, v23);
        const __m512 v27 = _mm512_sub_ps(v20, v23);
        const __m512 v28 = _mm512_add_ps(v2, v26);
        _mm512_storeu_ps((float *)out, v28);
        const __m512 v29 = _mm512_fnmadd_ps(K_quarter, v26, v2);
        const __m512 v30 = _mm512_fmadd_ps(K_root_5, v27, v29);
        const __m512 v31 = _mm512_fnmadd_ps(K_root_5, v27, v29);
        const __m512 v32 = _mm512_fmadd_ps(K_ratio_5, v25, v22);
        const __m512 v33 = _mm512_fmsub_ps(K_ratio_5, v22, v25);
        const __m512 v34 = _mm512_fmadd_ps(K_sin_5, v32, v30);
        const __m512 v35 = _mm512_fnmadd_ps(K_sin_5, v32, v30);
        _mm512_storeu_ps((float *)(out4 + 2 * S), v34);
        _mm512_storeu_ps((float *)out4, v35);
        const __m512 v36 = _mm512_fmadd_ps(K_sin_5, v33, v31);
        const __m512 v37 = _mm512_fnmadd_ps(K_sin_5, v33, v31);
        _mm512_storeu_ps((float *)(out + 2 * S), v36);
        _mm512_storeu_ps((float *)out8, v37);
        const __m512 v38 = _mm512_add_ps(v7, v19);
        const __m512 v39 = _mm512_sub_ps(v7, v19);
        const __m512 v40 = SWAP(v39);
        const __m512 v41 = _mm512_add_ps(v11, v15);
        const __m512 v42 = _mm512_sub_ps(v11, v15);
        const __m512 v43 = SWAP(v42);
        const __m512 v44 = _mm512_add_ps(v38, v41);
        const __m512 v45 = _mm512_sub_ps(v38, v41);
        const __m512 v46 = _mm512_add_ps(v3, v44);
        _mm512_storeu_ps((float *)(out4 + S), v46);
        const __m512 v47 = _mm512_fnmadd_ps(K_quarter, v44, v3);
        const __m512 v48 = _mm512_fmadd_ps(K_root_5, v45, v47);
        const __m512 v49 = _mm512_fnmadd_ps(K_root_5, v45, v47);
        const __m512 v50 = _mm512_fmadd_ps(K_ratio_5, v43, v40);
        const __m512 v51 = _mm512_fmsub_ps(K_ratio_5, v40, v43);
        const __m512 v52 = _mm512_fmadd_ps(K_sin_5, v50, v48);
        const __m512 v53 = _mm512_fnmadd_ps(K_sin_5, v50, v48);
        _mm512_storeu_ps((float *)(out + S), v52);
        _mm512_storeu_ps((float *)(out8 + S), v53);
        const __m512 v54 = _mm512_fmadd_ps(K_sin_5, v51, v49);
        const __m512 v55 = _mm512_fnmadd_ps(K_sin_5, v51, v49);
        _mm512_storeu_ps((float *)(out4 + S3), v54);
        _mm512_storeu_ps((float *)(out + S3), v55);
        z0 += 64; z += 64; z4 += 64; z8 += 64; out += 64; out4 += 64; out8 += 64;
    }
    if (tail) {
        const __m512 v0 = load_first((const float *)z0, tail);
        const __m512 v1 = load_first((const float *)(z4 + L), tail);
        const __m512 v2 = _mm512_add_ps(v0, v1);
        const __m512 v3 = _mm512_sub_ps(v0, v1);
        const __m512 v4 = load_first((const float *)(z + 2 * L), tail);
        const __m512 v5 = load_first((const float *)(z4 + L3), tail);
        const __m512 v6 = _mm512_add_ps(v4, v5);
        const __m512 v7 = _mm512_sub_ps(v4, v5);
        const __m512 v8 = load_first((const float *)z4, tail);
        const __m512 v9 = load_first((const float *)(z8 + L), tail);
        const __m512 v10 = _mm512_add_ps(v8, v9);
        const __m512 v11 = _mm512_sub_ps(v8, v9);
        const __m512 v12 = load_first((const float *)(z4 + 2 * L), tail);
        const __m512 v13 = load_first((const float *)(z + L), tail);
        const __m512 v14 = _mm512_add_ps(v12, v13);
        const __m512 v15 = _mm512_sub_ps(v12, v13);
        const __m512 v16 = load_first((const float *)z8, tail);
        const __m512 v17 = load_first((const float *)(z + L3), tail);
        const __m512 v18 = _mm512_add_ps(v16, v17);
        const __m512 v19 = _mm512_sub_ps(v16, v17);
        const __m512 v20 = _mm512_add_ps(v6, v18);
        const __m512 v21 = _mm512_sub_ps(v6, v18);
        const __m512 v22 = SWAP(v21);
        const __m512 v23 = _mm512_add_ps(v10, v14);
        const __m512 v24 = _mm512_sub_ps(v10, v14);
        const __m512 v25 = SWAP(v24);
        const __m512 v26 = _mm512_add_ps(v20, v23);
        const __m512 v27 = _mm512_sub_ps(v20, v23);
        const __m512 v28 = _mm512_add_ps(v2, v26);
        store_first((float *)out, v28, tail);
        const __m512 v29 = _mm512_fnmadd_ps(K_quarter, v26, v2);
        const __m512 v30 = _mm512_fmadd_ps(K_root_5, v27, v29);
        const __m512 v31 = _mm512_fnmadd_ps(K_root_5, v27, v29);
        const __m512 v32 = _mm512_fmadd_ps(K_ratio_5, v25, v22);
        const __m512 v33 = _mm512_fmsub_ps(K_ratio_5, v22, v25);
        const __m512 v34 = _mm512_fmadd_ps(K_sin_5, v32, v30);
        const __m512 v35 = _mm512_fnmadd_ps(K_sin_5, v32, v30);
        store_first((float *)(out4 + 2 * S), v34, tail);
        store_first((float *)out4, v35, tail);
        const __m512 v36 = _mm512_fmadd_ps(K_sin_5, v33, v31);
        const __m512 v37 = _mm512_fnmadd_ps(K_sin_5, v33, v31);
        store_first((float *)(out + 2 * S), v36, tail);
        store_first((float *)out8, v37, tail);
        const __m512 v38 = _mm512_add_ps(v7, v19);
        const __m512 v39 = _mm512_sub_ps(v7, v19);
        const __m512 v40 = SWAP(v39);
        const __m512 v41 = _mm512_add_ps(v11, v15);
        const __m512 v42 = _mm512_sub_ps(v11, v15);
        const __m512 v43 = SWAP(v42);
        const __m512 v44 = _mm512_add_ps(v38, v41);
        const __m512 v45 = _mm512_sub_ps(v38, v41);
        const __m512 v46 = _mm512_add_ps(v3, v44);
        store_first((float *)(out4 + S), v46, tail);
        const __m512 v47 = _mm512_fnmadd_ps(K_quarter, v44, v3);
        const __m512 v48 = _mm512_fmadd_ps(K_root_5, v45, v47);
        const __m512 v49 = _mm512_fnmadd_ps(K_root_5, v45, v47);
        const __m512 v50 = _mm512_fmadd_ps(K_ratio_5, v43, v40);
        const __m512 v51 = _mm512_fmsub_ps(K_ratio_5, v40, v43);
        const __m512 v52 = _mm512_fmadd_ps(K_sin_5, v50, v48);
        const __m512 v53 = _mm512_fnmadd_ps(K_sin_5, v50, v48);
        store_first((float *)(out + S), v52, tail);
        store_first((float *)(out8 + S), v53, tail);
        const __m512 v54 = _mm512_fmadd_ps(K_sin_5, v51, v49);
        const __m512 v55 = _mm512_fnmadd_ps(K_sin_5, v51, v49);
        store_first((float *)(out4 + S3), v54, tail);
        store_first((float *)(out + S3), v55, tail);
    }
}
