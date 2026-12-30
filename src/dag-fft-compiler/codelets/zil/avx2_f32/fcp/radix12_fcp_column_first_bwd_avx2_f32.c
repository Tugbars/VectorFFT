/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix12_fcp_column_first_bwd_avx2_f32 - the first stage of FCP over the columns of a plane, of
 * radix 12.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   The backward DFTs of 12 rows, without twiddles: count columns, which are neighbours in the
 *   rows. Ls and OLs are the distances of the legs in the input and in the output, in complex
 *   values. The two may be one array where the distances are the same.
 *   from0 is the address of the first row where that row does not stand at from, before the
 *   others; else it is NULL.
 *   The transform is one of 4 x 3 points. The two numbers are coprime, so there are no twiddles
 *   between the two steps.
 *
 * Figures, one turn of the loop: 4 columns
 *   register width         256 bits (ymm): 8 floats in a register, 16 registers
 *   arithmetic             48: 30 add/sub, 0 mul, 18 fused multiply-add, 0 sign flips
 *   shuffles               7
 *   loads / stores         12 / 12
 *   values alive at once   13 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_fcp.exe --isa avx2_f32 --kernel radix12_fcp_column_first_bwd_avx2_f32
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
static const __m256 K_half = { 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f };
static const __m256 K_sin_3 = { -0.8660254f, 0.8660254f, -0.8660254f, 0.8660254f, -0.8660254f, 0.8660254f, -0.8660254f, 0.8660254f };
static const __m256 K_turn = { -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f };

void radix12_fcp_column_first_bwd_avx2_f32(const float *from, const float *from0, float *to, float *no_to, const float *table, const float *no_table, size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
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
    const char *z8 = z + 8 * L;
    char *out4 = out + 4 * S;
    char *out8 = out + 8 * S;
    for (size_t i = count / 4; i; i--) {
        const __m256 v0 = _mm256_loadu_ps((const float *)z0);
        const __m256 v1 = _mm256_loadu_ps((const float *)(z4 + 2 * L));
        const __m256 v2 = _mm256_add_ps(v0, v1);
        const __m256 v3 = _mm256_sub_ps(v0, v1);
        const __m256 v4 = _mm256_loadu_ps((const float *)(z + L3));
        const __m256 v5 = _mm256_loadu_ps((const float *)(z8 + L));
        const __m256 v6 = _mm256_add_ps(v4, v5);
        const __m256 v7 = _mm256_sub_ps(v4, v5);
        const __m256 v8 = SWAP(v7);
        const __m256 v9 = _mm256_add_ps(v2, v6);
        const __m256 v10 = _mm256_sub_ps(v2, v6);
        const __m256 v11 = _mm256_fmadd_ps(K_turn, v8, v3);
        const __m256 v12 = _mm256_fnmadd_ps(K_turn, v8, v3);
        const __m256 v13 = _mm256_loadu_ps((const float *)z4);
        const __m256 v14 = _mm256_loadu_ps((const float *)(z8 + 2 * L));
        const __m256 v15 = _mm256_add_ps(v13, v14);
        const __m256 v16 = _mm256_sub_ps(v13, v14);
        const __m256 v17 = _mm256_loadu_ps((const float *)(z4 + L3));
        const __m256 v18 = _mm256_loadu_ps((const float *)(z + L));
        const __m256 v19 = _mm256_add_ps(v17, v18);
        const __m256 v20 = _mm256_sub_ps(v17, v18);
        const __m256 v21 = SWAP(v20);
        const __m256 v22 = _mm256_add_ps(v15, v19);
        const __m256 v23 = _mm256_sub_ps(v15, v19);
        const __m256 v24 = _mm256_fmadd_ps(K_turn, v21, v16);
        const __m256 v25 = _mm256_fnmadd_ps(K_turn, v21, v16);
        const __m256 v26 = _mm256_loadu_ps((const float *)z8);
        const __m256 v27 = _mm256_loadu_ps((const float *)(z + 2 * L));
        const __m256 v28 = _mm256_add_ps(v26, v27);
        const __m256 v29 = _mm256_sub_ps(v26, v27);
        const __m256 v30 = _mm256_loadu_ps((const float *)(z8 + L3));
        const __m256 v31 = _mm256_loadu_ps((const float *)(z4 + L));
        const __m256 v32 = _mm256_add_ps(v30, v31);
        const __m256 v33 = _mm256_sub_ps(v30, v31);
        const __m256 v34 = SWAP(v33);
        const __m256 v35 = _mm256_add_ps(v28, v32);
        const __m256 v36 = _mm256_sub_ps(v28, v32);
        const __m256 v37 = _mm256_fmadd_ps(K_turn, v34, v29);
        const __m256 v38 = _mm256_fnmadd_ps(K_turn, v34, v29);
        const __m256 v39 = _mm256_add_ps(v22, v35);
        const __m256 v40 = _mm256_sub_ps(v22, v35);
        const __m256 v41 = SWAP(v40);
        const __m256 v42 = _mm256_add_ps(v9, v39);
        _mm256_storeu_ps((float *)out, v42);
        const __m256 v43 = _mm256_fnmadd_ps(K_half, v39, v9);
        const __m256 v44 = _mm256_fmadd_ps(K_sin_3, v41, v43);
        const __m256 v45 = _mm256_fnmadd_ps(K_sin_3, v41, v43);
        _mm256_storeu_ps((float *)out4, v44);
        _mm256_storeu_ps((float *)out8, v45);
        const __m256 v46 = _mm256_add_ps(v24, v37);
        const __m256 v47 = _mm256_sub_ps(v24, v37);
        const __m256 v48 = SWAP(v47);
        const __m256 v49 = _mm256_add_ps(v11, v46);
        _mm256_storeu_ps((float *)(out8 + S), v49);
        const __m256 v50 = _mm256_fnmadd_ps(K_half, v46, v11);
        const __m256 v51 = _mm256_fmadd_ps(K_sin_3, v48, v50);
        const __m256 v52 = _mm256_fnmadd_ps(K_sin_3, v48, v50);
        _mm256_storeu_ps((float *)(out + S), v51);
        _mm256_storeu_ps((float *)(out4 + S), v52);
        const __m256 v53 = _mm256_add_ps(v23, v36);
        const __m256 v54 = _mm256_sub_ps(v23, v36);
        const __m256 v55 = SWAP(v54);
        const __m256 v56 = _mm256_add_ps(v10, v53);
        _mm256_storeu_ps((float *)(out4 + 2 * S), v56);
        const __m256 v57 = _mm256_fnmadd_ps(K_half, v53, v10);
        const __m256 v58 = _mm256_fmadd_ps(K_sin_3, v55, v57);
        const __m256 v59 = _mm256_fnmadd_ps(K_sin_3, v55, v57);
        _mm256_storeu_ps((float *)(out8 + 2 * S), v58);
        _mm256_storeu_ps((float *)(out + 2 * S), v59);
        const __m256 v60 = _mm256_add_ps(v25, v38);
        const __m256 v61 = _mm256_sub_ps(v25, v38);
        const __m256 v62 = SWAP(v61);
        const __m256 v63 = _mm256_add_ps(v12, v60);
        _mm256_storeu_ps((float *)(out + S3), v63);
        const __m256 v64 = _mm256_fnmadd_ps(K_half, v60, v12);
        const __m256 v65 = _mm256_fmadd_ps(K_sin_3, v62, v64);
        const __m256 v66 = _mm256_fnmadd_ps(K_sin_3, v62, v64);
        _mm256_storeu_ps((float *)(out4 + S3), v65);
        _mm256_storeu_ps((float *)(out8 + S3), v66);
        z0 += 32; z += 32; z4 += 32; z8 += 32; out += 32; out4 += 32; out8 += 32;
    }
    if (tail) {
        const __m256 v0 = load_first((const float *)z0, tail);
        const __m256 v1 = load_first((const float *)(z4 + 2 * L), tail);
        const __m256 v2 = _mm256_add_ps(v0, v1);
        const __m256 v3 = _mm256_sub_ps(v0, v1);
        const __m256 v4 = load_first((const float *)(z + L3), tail);
        const __m256 v5 = load_first((const float *)(z8 + L), tail);
        const __m256 v6 = _mm256_add_ps(v4, v5);
        const __m256 v7 = _mm256_sub_ps(v4, v5);
        const __m256 v8 = SWAP(v7);
        const __m256 v9 = _mm256_add_ps(v2, v6);
        const __m256 v10 = _mm256_sub_ps(v2, v6);
        const __m256 v11 = _mm256_fmadd_ps(K_turn, v8, v3);
        const __m256 v12 = _mm256_fnmadd_ps(K_turn, v8, v3);
        const __m256 v13 = load_first((const float *)z4, tail);
        const __m256 v14 = load_first((const float *)(z8 + 2 * L), tail);
        const __m256 v15 = _mm256_add_ps(v13, v14);
        const __m256 v16 = _mm256_sub_ps(v13, v14);
        const __m256 v17 = load_first((const float *)(z4 + L3), tail);
        const __m256 v18 = load_first((const float *)(z + L), tail);
        const __m256 v19 = _mm256_add_ps(v17, v18);
        const __m256 v20 = _mm256_sub_ps(v17, v18);
        const __m256 v21 = SWAP(v20);
        const __m256 v22 = _mm256_add_ps(v15, v19);
        const __m256 v23 = _mm256_sub_ps(v15, v19);
        const __m256 v24 = _mm256_fmadd_ps(K_turn, v21, v16);
        const __m256 v25 = _mm256_fnmadd_ps(K_turn, v21, v16);
        const __m256 v26 = load_first((const float *)z8, tail);
        const __m256 v27 = load_first((const float *)(z + 2 * L), tail);
        const __m256 v28 = _mm256_add_ps(v26, v27);
        const __m256 v29 = _mm256_sub_ps(v26, v27);
        const __m256 v30 = load_first((const float *)(z8 + L3), tail);
        const __m256 v31 = load_first((const float *)(z4 + L), tail);
        const __m256 v32 = _mm256_add_ps(v30, v31);
        const __m256 v33 = _mm256_sub_ps(v30, v31);
        const __m256 v34 = SWAP(v33);
        const __m256 v35 = _mm256_add_ps(v28, v32);
        const __m256 v36 = _mm256_sub_ps(v28, v32);
        const __m256 v37 = _mm256_fmadd_ps(K_turn, v34, v29);
        const __m256 v38 = _mm256_fnmadd_ps(K_turn, v34, v29);
        const __m256 v39 = _mm256_add_ps(v22, v35);
        const __m256 v40 = _mm256_sub_ps(v22, v35);
        const __m256 v41 = SWAP(v40);
        const __m256 v42 = _mm256_add_ps(v9, v39);
        store_first((float *)out, v42, tail);
        const __m256 v43 = _mm256_fnmadd_ps(K_half, v39, v9);
        const __m256 v44 = _mm256_fmadd_ps(K_sin_3, v41, v43);
        const __m256 v45 = _mm256_fnmadd_ps(K_sin_3, v41, v43);
        store_first((float *)out4, v44, tail);
        store_first((float *)out8, v45, tail);
        const __m256 v46 = _mm256_add_ps(v24, v37);
        const __m256 v47 = _mm256_sub_ps(v24, v37);
        const __m256 v48 = SWAP(v47);
        const __m256 v49 = _mm256_add_ps(v11, v46);
        store_first((float *)(out8 + S), v49, tail);
        const __m256 v50 = _mm256_fnmadd_ps(K_half, v46, v11);
        const __m256 v51 = _mm256_fmadd_ps(K_sin_3, v48, v50);
        const __m256 v52 = _mm256_fnmadd_ps(K_sin_3, v48, v50);
        store_first((float *)(out + S), v51, tail);
        store_first((float *)(out4 + S), v52, tail);
        const __m256 v53 = _mm256_add_ps(v23, v36);
        const __m256 v54 = _mm256_sub_ps(v23, v36);
        const __m256 v55 = SWAP(v54);
        const __m256 v56 = _mm256_add_ps(v10, v53);
        store_first((float *)(out4 + 2 * S), v56, tail);
        const __m256 v57 = _mm256_fnmadd_ps(K_half, v53, v10);
        const __m256 v58 = _mm256_fmadd_ps(K_sin_3, v55, v57);
        const __m256 v59 = _mm256_fnmadd_ps(K_sin_3, v55, v57);
        store_first((float *)(out8 + 2 * S), v58, tail);
        store_first((float *)(out + 2 * S), v59, tail);
        const __m256 v60 = _mm256_add_ps(v25, v38);
        const __m256 v61 = _mm256_sub_ps(v25, v38);
        const __m256 v62 = SWAP(v61);
        const __m256 v63 = _mm256_add_ps(v12, v60);
        store_first((float *)(out + S3), v63, tail);
        const __m256 v64 = _mm256_fnmadd_ps(K_half, v60, v12);
        const __m256 v65 = _mm256_fmadd_ps(K_sin_3, v62, v64);
        const __m256 v66 = _mm256_fnmadd_ps(K_sin_3, v62, v64);
        store_first((float *)(out4 + S3), v65, tail);
        store_first((float *)(out8 + S3), v66, tail);
    }
}
