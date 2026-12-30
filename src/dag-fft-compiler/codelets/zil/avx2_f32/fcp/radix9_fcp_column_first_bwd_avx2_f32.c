/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix9_fcp_column_first_bwd_avx2_f32 - the first stage of FCP over the columns of a plane, of
 * radix 9.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   The backward DFTs of 9 rows, without twiddles: count columns, which are neighbours in the
 *   rows. Ls and OLs are the distances of the legs in the input and in the output, in complex
 *   values. The two may be one array where the distances are the same.
 *   from0 is the address of the first row where that row does not stand at from, before the
 *   others; else it is NULL.
 *   The transform is one of 3 x 3 points, with the twiddles between the two steps inside the
 *   constants of the second one.
 *
 * Figures, one turn of the loop: 4 columns
 *   register width         256 bits (ymm): 8 floats in a register, 16 registers
 *   arithmetic             40: 16 add/sub, 0 mul, 24 fused multiply-add, 0 sign flips
 *   shuffles               6
 *   loads / stores         9 / 9
 *   values alive at once   10 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_fcp.exe --isa avx2_f32 --kernel radix9_fcp_column_first_bwd_avx2_f32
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
static const __m256 K_w9_1_0 = { 0.83909963f, -0.83909963f, 0.83909963f, -0.83909963f, 0.83909963f, -0.83909963f, 0.83909963f, -0.83909963f };
static const __m256 K_w9_1_1 = { 0.76604444f, 0.76604444f, 0.76604444f, 0.76604444f, 0.76604444f, 0.76604444f, 0.76604444f, 0.76604444f };
static const __m256 K_w9_1_2 = { 0.38302222f, 0.38302222f, 0.38302222f, 0.38302222f, 0.38302222f, 0.38302222f, 0.38302222f, 0.38302222f };
static const __m256 K_w9_1_3 = { -0.66341395f, 0.66341395f, -0.66341395f, 0.66341395f, -0.66341395f, 0.66341395f, -0.66341395f, 0.66341395f };
static const __m256 K_w9_2_0 = { -0.83909963f, 0.83909963f, -0.83909963f, 0.83909963f, -0.83909963f, 0.83909963f, -0.83909963f, 0.83909963f };
static const __m256 K_w9_2_1 = { 0.76604444f, 0.76604444f, 0.76604444f, 0.76604444f, 0.76604444f, 0.76604444f, 0.76604444f, 0.76604444f };
static const __m256 K_w9_2_2 = { 0.38302222f, 0.38302222f, 0.38302222f, 0.38302222f, 0.38302222f, 0.38302222f, 0.38302222f, 0.38302222f };
static const __m256 K_w9_2_3 = { -0.66341395f, 0.66341395f, -0.66341395f, 0.66341395f, -0.66341395f, 0.66341395f, -0.66341395f, 0.66341395f };

void radix9_fcp_column_first_bwd_avx2_f32(const float *from, const float *from0, float *to, float *no_to, const float *table, const float *no_table, size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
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
        const __m256 v1 = _mm256_loadu_ps((const float *)(z + L3));
        const __m256 v2 = _mm256_loadu_ps((const float *)(z4 + 2 * L));
        const __m256 v3 = _mm256_add_ps(v1, v2);
        const __m256 v4 = _mm256_sub_ps(v1, v2);
        const __m256 v5 = SWAP(v4);
        const __m256 v0 = _mm256_loadu_ps((const float *)z0);
        const __m256 v6 = _mm256_add_ps(v0, v3);
        const __m256 v7 = _mm256_fnmadd_ps(K_half, v3, v0);
        const __m256 v8 = _mm256_fmadd_ps(K_sin_3, v5, v7);
        const __m256 v9 = _mm256_fnmadd_ps(K_sin_3, v5, v7);
        const __m256 v11 = _mm256_loadu_ps((const float *)z4);
        const __m256 v12 = _mm256_loadu_ps((const float *)(z4 + L3));
        const __m256 v13 = _mm256_add_ps(v11, v12);
        const __m256 v14 = _mm256_sub_ps(v11, v12);
        const __m256 v15 = SWAP(v14);
        const __m256 v10 = _mm256_loadu_ps((const float *)(z + L));
        const __m256 v16 = _mm256_add_ps(v10, v13);
        const __m256 v17 = _mm256_fnmadd_ps(K_half, v13, v10);
        const __m256 v18 = _mm256_fmadd_ps(K_sin_3, v15, v17);
        const __m256 v19 = _mm256_fnmadd_ps(K_sin_3, v15, v17);
        const __m256 v21 = _mm256_loadu_ps((const float *)(z + 2 * L));
        const __m256 v22 = _mm256_loadu_ps((const float *)(z4 + L));
        const __m256 v23 = _mm256_add_ps(v21, v22);
        const __m256 v24 = _mm256_sub_ps(v21, v22);
        const __m256 v25 = SWAP(v24);
        const __m256 v20 = _mm256_loadu_ps((const float *)z8);
        const __m256 v26 = _mm256_add_ps(v20, v23);
        const __m256 v27 = _mm256_fnmadd_ps(K_half, v23, v20);
        const __m256 v28 = _mm256_fmadd_ps(K_sin_3, v25, v27);
        const __m256 v29 = _mm256_fnmadd_ps(K_sin_3, v25, v27);
        const __m256 v30 = _mm256_add_ps(v16, v26);
        const __m256 v31 = _mm256_sub_ps(v16, v26);
        const __m256 v32 = SWAP(v31);
        const __m256 v33 = _mm256_add_ps(v6, v30);
        _mm256_storeu_ps((float *)out, v33);
        const __m256 v34 = _mm256_fnmadd_ps(K_half, v30, v6);
        const __m256 v35 = _mm256_fmadd_ps(K_sin_3, v32, v34);
        const __m256 v36 = _mm256_fnmadd_ps(K_sin_3, v32, v34);
        _mm256_storeu_ps((float *)(out + S3), v35);
        _mm256_storeu_ps((float *)(out4 + 2 * S), v36);
        const __m256 v37 = _mm256_add_ps(v18, v28);
        const __m256 v38 = _mm256_sub_ps(v18, v28);
        const __m256 v39 = SWAP(v38);
        const __m256 v40 = _mm256_fnmadd_ps(K_w9_1_0, v39, v37);
        const __m256 v41 = _mm256_fmadd_ps(K_w9_1_0, v37, v39);
        const __m256 v42 = _mm256_fmadd_ps(K_w9_1_1, v40, v8);
        _mm256_storeu_ps((float *)(out + S), v42);
        const __m256 v43 = _mm256_fnmadd_ps(K_w9_1_2, v40, v8);
        const __m256 v44 = _mm256_fmadd_ps(K_w9_1_3, v41, v43);
        const __m256 v45 = _mm256_fnmadd_ps(K_w9_1_3, v41, v43);
        _mm256_storeu_ps((float *)out4, v44);
        _mm256_storeu_ps((float *)(out4 + S3), v45);
        const __m256 v46 = _mm256_add_ps(v19, v29);
        const __m256 v47 = _mm256_sub_ps(v19, v29);
        const __m256 v48 = SWAP(v47);
        const __m256 v49 = _mm256_fnmadd_ps(K_w9_2_0, v48, v46);
        const __m256 v50 = _mm256_fmadd_ps(K_w9_2_0, v46, v48);
        const __m256 v51 = _mm256_fmadd_ps(K_w9_2_1, v49, v9);
        _mm256_storeu_ps((float *)out8, v51);
        const __m256 v52 = _mm256_fnmadd_ps(K_w9_2_2, v49, v9);
        const __m256 v53 = _mm256_fmadd_ps(K_w9_2_3, v50, v52);
        const __m256 v54 = _mm256_fnmadd_ps(K_w9_2_3, v50, v52);
        _mm256_storeu_ps((float *)(out + 2 * S), v53);
        _mm256_storeu_ps((float *)(out4 + S), v54);
        z0 += 32; z += 32; z4 += 32; z8 += 32; out += 32; out4 += 32; out8 += 32;
    }
    if (tail) {
        const __m256 v1 = load_first((const float *)(z + L3), tail);
        const __m256 v2 = load_first((const float *)(z4 + 2 * L), tail);
        const __m256 v3 = _mm256_add_ps(v1, v2);
        const __m256 v4 = _mm256_sub_ps(v1, v2);
        const __m256 v5 = SWAP(v4);
        const __m256 v0 = load_first((const float *)z0, tail);
        const __m256 v6 = _mm256_add_ps(v0, v3);
        const __m256 v7 = _mm256_fnmadd_ps(K_half, v3, v0);
        const __m256 v8 = _mm256_fmadd_ps(K_sin_3, v5, v7);
        const __m256 v9 = _mm256_fnmadd_ps(K_sin_3, v5, v7);
        const __m256 v11 = load_first((const float *)z4, tail);
        const __m256 v12 = load_first((const float *)(z4 + L3), tail);
        const __m256 v13 = _mm256_add_ps(v11, v12);
        const __m256 v14 = _mm256_sub_ps(v11, v12);
        const __m256 v15 = SWAP(v14);
        const __m256 v10 = load_first((const float *)(z + L), tail);
        const __m256 v16 = _mm256_add_ps(v10, v13);
        const __m256 v17 = _mm256_fnmadd_ps(K_half, v13, v10);
        const __m256 v18 = _mm256_fmadd_ps(K_sin_3, v15, v17);
        const __m256 v19 = _mm256_fnmadd_ps(K_sin_3, v15, v17);
        const __m256 v21 = load_first((const float *)(z + 2 * L), tail);
        const __m256 v22 = load_first((const float *)(z4 + L), tail);
        const __m256 v23 = _mm256_add_ps(v21, v22);
        const __m256 v24 = _mm256_sub_ps(v21, v22);
        const __m256 v25 = SWAP(v24);
        const __m256 v20 = load_first((const float *)z8, tail);
        const __m256 v26 = _mm256_add_ps(v20, v23);
        const __m256 v27 = _mm256_fnmadd_ps(K_half, v23, v20);
        const __m256 v28 = _mm256_fmadd_ps(K_sin_3, v25, v27);
        const __m256 v29 = _mm256_fnmadd_ps(K_sin_3, v25, v27);
        const __m256 v30 = _mm256_add_ps(v16, v26);
        const __m256 v31 = _mm256_sub_ps(v16, v26);
        const __m256 v32 = SWAP(v31);
        const __m256 v33 = _mm256_add_ps(v6, v30);
        store_first((float *)out, v33, tail);
        const __m256 v34 = _mm256_fnmadd_ps(K_half, v30, v6);
        const __m256 v35 = _mm256_fmadd_ps(K_sin_3, v32, v34);
        const __m256 v36 = _mm256_fnmadd_ps(K_sin_3, v32, v34);
        store_first((float *)(out + S3), v35, tail);
        store_first((float *)(out4 + 2 * S), v36, tail);
        const __m256 v37 = _mm256_add_ps(v18, v28);
        const __m256 v38 = _mm256_sub_ps(v18, v28);
        const __m256 v39 = SWAP(v38);
        const __m256 v40 = _mm256_fnmadd_ps(K_w9_1_0, v39, v37);
        const __m256 v41 = _mm256_fmadd_ps(K_w9_1_0, v37, v39);
        const __m256 v42 = _mm256_fmadd_ps(K_w9_1_1, v40, v8);
        store_first((float *)(out + S), v42, tail);
        const __m256 v43 = _mm256_fnmadd_ps(K_w9_1_2, v40, v8);
        const __m256 v44 = _mm256_fmadd_ps(K_w9_1_3, v41, v43);
        const __m256 v45 = _mm256_fnmadd_ps(K_w9_1_3, v41, v43);
        store_first((float *)out4, v44, tail);
        store_first((float *)(out4 + S3), v45, tail);
        const __m256 v46 = _mm256_add_ps(v19, v29);
        const __m256 v47 = _mm256_sub_ps(v19, v29);
        const __m256 v48 = SWAP(v47);
        const __m256 v49 = _mm256_fnmadd_ps(K_w9_2_0, v48, v46);
        const __m256 v50 = _mm256_fmadd_ps(K_w9_2_0, v46, v48);
        const __m256 v51 = _mm256_fmadd_ps(K_w9_2_1, v49, v9);
        store_first((float *)out8, v51, tail);
        const __m256 v52 = _mm256_fnmadd_ps(K_w9_2_2, v49, v9);
        const __m256 v53 = _mm256_fmadd_ps(K_w9_2_3, v50, v52);
        const __m256 v54 = _mm256_fnmadd_ps(K_w9_2_3, v50, v52);
        store_first((float *)(out + 2 * S), v53, tail);
        store_first((float *)(out4 + S), v54, tail);
    }
}
