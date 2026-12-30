/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix11_fcp_column_first_bwd_avx2_f32 - the first stage of FCP over the columns of a plane, of
 * radix 11.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   The backward DFTs of 11 rows, without twiddles: count columns, which are neighbours in the
 *   rows. Ls and OLs are the distances of the legs in the input and in the output, in complex
 *   values. The two may be one array where the distances are the same.
 *   from0 is the address of the first row where that row does not stand at from, before the
 *   others; else it is NULL.
 *
 * Figures, one turn of the loop: 4 columns
 *   register width         256 bits (ymm): 8 floats in a register, 16 registers
 *   arithmetic             75: 25 add/sub, 5 mul, 45 fused multiply-add, 0 sign flips
 *   shuffles               5
 *   loads / stores         11 / 11
 *   values alive at once   15 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_fcp.exe --isa avx2_f32 --kernel radix11_fcp_column_first_bwd_avx2_f32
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
static const __m256 J_10 = { -0.909631995f, 0.909631995f, -0.909631995f, 0.909631995f, -0.909631995f, 0.909631995f, -0.909631995f, 0.909631995f };
static const __m256 J_5 = { -0.54064082f, 0.54064082f, -0.54064082f, 0.54064082f, -0.54064082f, 0.54064082f, -0.54064082f, 0.54064082f };
static const __m256 J_6 = { -0.98982144f, 0.98982144f, -0.98982144f, 0.98982144f, -0.98982144f, 0.98982144f, -0.98982144f, 0.98982144f };
static const __m256 J_7 = { 0.909631995f, -0.909631995f, 0.909631995f, -0.909631995f, 0.909631995f, -0.909631995f, 0.909631995f, -0.909631995f };
static const __m256 J_8 = { -0.28173256f, 0.28173256f, -0.28173256f, 0.28173256f, -0.28173256f, 0.28173256f, -0.28173256f, 0.28173256f };
static const __m256 J_9 = { -0.7557496f, 0.7557496f, -0.7557496f, 0.7557496f, -0.7557496f, 0.7557496f, -0.7557496f, 0.7557496f };
static const __m256 K_0 = { 0.8412535f, 0.8412535f, 0.8412535f, 0.8412535f, 0.8412535f, 0.8412535f, 0.8412535f, 0.8412535f };
static const __m256 K_1 = { 0.14231484f, 0.14231484f, 0.14231484f, 0.14231484f, 0.14231484f, 0.14231484f, 0.14231484f, 0.14231484f };
static const __m256 K_2 = { 0.41541501f, 0.41541501f, 0.41541501f, 0.41541501f, 0.41541501f, 0.41541501f, 0.41541501f, 0.41541501f };
static const __m256 K_3 = { 0.959493f, 0.959493f, 0.959493f, 0.959493f, 0.959493f, 0.959493f, 0.959493f, 0.959493f };
static const __m256 K_4 = { 0.65486073f, 0.65486073f, 0.65486073f, 0.65486073f, 0.65486073f, 0.65486073f, 0.65486073f, 0.65486073f };

void radix11_fcp_column_first_bwd_avx2_f32(const float *from, const float *from0, float *to, float *no_to, const float *table, const float *no_table, size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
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
        const __m256 v1 = _mm256_loadu_ps((const float *)(z + L));
        const __m256 v2 = _mm256_loadu_ps((const float *)(z8 + 2 * L));
        const __m256 v3 = _mm256_add_ps(v1, v2);
        const __m256 v4 = _mm256_sub_ps(v1, v2);
        const __m256 v5 = SWAP(v4);
        const __m256 v6 = _mm256_loadu_ps((const float *)z4);
        const __m256 v7 = _mm256_loadu_ps((const float *)(z4 + L3));
        const __m256 v8 = _mm256_add_ps(v6, v7);
        const __m256 v9 = _mm256_sub_ps(v6, v7);
        const __m256 v10 = SWAP(v9);
        const __m256 v11 = _mm256_loadu_ps((const float *)(z4 + L));
        const __m256 v12 = _mm256_loadu_ps((const float *)(z4 + 2 * L));
        const __m256 v13 = _mm256_add_ps(v11, v12);
        const __m256 v14 = _mm256_sub_ps(v11, v12);
        const __m256 v15 = SWAP(v14);
        const __m256 v16 = _mm256_loadu_ps((const float *)(z8 + L));
        const __m256 v17 = _mm256_loadu_ps((const float *)(z + 2 * L));
        const __m256 v18 = _mm256_add_ps(v16, v17);
        const __m256 v19 = _mm256_sub_ps(v16, v17);
        const __m256 v20 = SWAP(v19);
        const __m256 v21 = _mm256_loadu_ps((const float *)(z + L3));
        const __m256 v22 = _mm256_loadu_ps((const float *)z8);
        const __m256 v23 = _mm256_add_ps(v21, v22);
        const __m256 v24 = _mm256_sub_ps(v21, v22);
        const __m256 v25 = SWAP(v24);
        const __m256 v0 = _mm256_loadu_ps((const float *)z0);
        const __m256 v26 = _mm256_add_ps(v0, v3);
        const __m256 v27 = _mm256_add_ps(v26, v8);
        const __m256 v28 = _mm256_add_ps(v27, v13);
        const __m256 v29 = _mm256_add_ps(v28, v18);
        const __m256 v30 = _mm256_add_ps(v29, v23);
        _mm256_storeu_ps((float *)out, v30);
        const __m256 v31 = _mm256_fmadd_ps(K_0, v3, v0);
        const __m256 v32 = _mm256_fnmadd_ps(K_1, v3, v0);
        const __m256 v33 = _mm256_fmadd_ps(K_2, v3, v0);
        const __m256 v34 = _mm256_fnmadd_ps(K_3, v3, v0);
        const __m256 v35 = _mm256_fnmadd_ps(K_4, v3, v0);
        const __m256 v36 = _mm256_fnmadd_ps(K_4, v8, v31);
        const __m256 v37 = _mm256_fmadd_ps(K_0, v8, v32);
        const __m256 v38 = _mm256_fnmadd_ps(K_1, v8, v33);
        const __m256 v39 = _mm256_fmadd_ps(K_2, v8, v34);
        const __m256 v40 = _mm256_fnmadd_ps(K_3, v8, v35);
        const __m256 v41 = _mm256_fnmadd_ps(K_3, v13, v36);
        const __m256 v42 = _mm256_fnmadd_ps(K_4, v13, v37);
        const __m256 v43 = _mm256_fmadd_ps(K_0, v13, v38);
        const __m256 v44 = _mm256_fnmadd_ps(K_1, v13, v39);
        const __m256 v45 = _mm256_fmadd_ps(K_2, v13, v40);
        const __m256 v46 = _mm256_fmadd_ps(K_2, v18, v41);
        const __m256 v47 = _mm256_fnmadd_ps(K_3, v18, v42);
        const __m256 v48 = _mm256_fnmadd_ps(K_4, v18, v43);
        const __m256 v49 = _mm256_fmadd_ps(K_0, v18, v44);
        const __m256 v50 = _mm256_fnmadd_ps(K_1, v18, v45);
        const __m256 v51 = _mm256_fnmadd_ps(K_1, v23, v46);
        const __m256 v52 = _mm256_fmadd_ps(K_2, v23, v47);
        const __m256 v53 = _mm256_fnmadd_ps(K_3, v23, v48);
        const __m256 v54 = _mm256_fnmadd_ps(K_4, v23, v49);
        const __m256 v55 = _mm256_fmadd_ps(K_0, v23, v50);
        const __m256 v56 = _mm256_mul_ps(J_5, v5);
        const __m256 v57 = _mm256_mul_ps(J_6, v5);
        const __m256 v58 = _mm256_mul_ps(J_7, v5);
        const __m256 v59 = _mm256_mul_ps(J_8, v5);
        const __m256 v60 = _mm256_mul_ps(J_9, v5);
        const __m256 v61 = _mm256_fmadd_ps(J_9, v10, v56);
        const __m256 v62 = _mm256_fmadd_ps(J_5, v10, v57);
        const __m256 v63 = _mm256_fmadd_ps(J_6, v10, v58);
        const __m256 v64 = _mm256_fnmadd_ps(J_10, v10, v59);
        const __m256 v65 = _mm256_fmadd_ps(J_8, v10, v60);
        const __m256 v66 = _mm256_fmadd_ps(J_8, v15, v61);
        const __m256 v67 = _mm256_fmadd_ps(J_9, v15, v62);
        const __m256 v68 = _mm256_fmadd_ps(J_5, v15, v63);
        const __m256 v69 = _mm256_fmadd_ps(J_6, v15, v64);
        const __m256 v70 = _mm256_fnmadd_ps(J_10, v15, v65);
        const __m256 v71 = _mm256_fnmadd_ps(J_10, v20, v66);
        const __m256 v72 = _mm256_fmadd_ps(J_8, v20, v67);
        const __m256 v73 = _mm256_fmadd_ps(J_9, v20, v68);
        const __m256 v74 = _mm256_fmadd_ps(J_5, v20, v69);
        const __m256 v75 = _mm256_fmadd_ps(J_6, v20, v70);
        const __m256 v76 = _mm256_fmadd_ps(J_6, v25, v71);
        const __m256 v77 = _mm256_fnmadd_ps(J_10, v25, v72);
        const __m256 v78 = _mm256_fmadd_ps(J_8, v25, v73);
        const __m256 v79 = _mm256_fmadd_ps(J_9, v25, v74);
        const __m256 v80 = _mm256_fmadd_ps(J_5, v25, v75);
        const __m256 v81 = _mm256_add_ps(v51, v76);
        const __m256 v82 = _mm256_sub_ps(v51, v76);
        _mm256_storeu_ps((float *)(out + S), v81);
        _mm256_storeu_ps((float *)(out8 + 2 * S), v82);
        const __m256 v83 = _mm256_add_ps(v52, v77);
        const __m256 v84 = _mm256_sub_ps(v52, v77);
        _mm256_storeu_ps((float *)(out + S3), v83);
        _mm256_storeu_ps((float *)out8, v84);
        const __m256 v85 = _mm256_add_ps(v53, v78);
        const __m256 v86 = _mm256_sub_ps(v53, v78);
        _mm256_storeu_ps((float *)(out8 + S), v85);
        _mm256_storeu_ps((float *)(out + 2 * S), v86);
        const __m256 v87 = _mm256_add_ps(v54, v79);
        const __m256 v88 = _mm256_sub_ps(v54, v79);
        _mm256_storeu_ps((float *)(out4 + S), v87);
        _mm256_storeu_ps((float *)(out4 + 2 * S), v88);
        const __m256 v89 = _mm256_add_ps(v55, v80);
        const __m256 v90 = _mm256_sub_ps(v55, v80);
        _mm256_storeu_ps((float *)out4, v89);
        _mm256_storeu_ps((float *)(out4 + S3), v90);
        z0 += 32; z += 32; z4 += 32; z8 += 32; out += 32; out4 += 32; out8 += 32;
    }
    if (tail) {
        const __m256 v1 = load_first((const float *)(z + L), tail);
        const __m256 v2 = load_first((const float *)(z8 + 2 * L), tail);
        const __m256 v3 = _mm256_add_ps(v1, v2);
        const __m256 v4 = _mm256_sub_ps(v1, v2);
        const __m256 v5 = SWAP(v4);
        const __m256 v6 = load_first((const float *)z4, tail);
        const __m256 v7 = load_first((const float *)(z4 + L3), tail);
        const __m256 v8 = _mm256_add_ps(v6, v7);
        const __m256 v9 = _mm256_sub_ps(v6, v7);
        const __m256 v10 = SWAP(v9);
        const __m256 v11 = load_first((const float *)(z4 + L), tail);
        const __m256 v12 = load_first((const float *)(z4 + 2 * L), tail);
        const __m256 v13 = _mm256_add_ps(v11, v12);
        const __m256 v14 = _mm256_sub_ps(v11, v12);
        const __m256 v15 = SWAP(v14);
        const __m256 v16 = load_first((const float *)(z8 + L), tail);
        const __m256 v17 = load_first((const float *)(z + 2 * L), tail);
        const __m256 v18 = _mm256_add_ps(v16, v17);
        const __m256 v19 = _mm256_sub_ps(v16, v17);
        const __m256 v20 = SWAP(v19);
        const __m256 v21 = load_first((const float *)(z + L3), tail);
        const __m256 v22 = load_first((const float *)z8, tail);
        const __m256 v23 = _mm256_add_ps(v21, v22);
        const __m256 v24 = _mm256_sub_ps(v21, v22);
        const __m256 v25 = SWAP(v24);
        const __m256 v0 = load_first((const float *)z0, tail);
        const __m256 v26 = _mm256_add_ps(v0, v3);
        const __m256 v27 = _mm256_add_ps(v26, v8);
        const __m256 v28 = _mm256_add_ps(v27, v13);
        const __m256 v29 = _mm256_add_ps(v28, v18);
        const __m256 v30 = _mm256_add_ps(v29, v23);
        store_first((float *)out, v30, tail);
        const __m256 v31 = _mm256_fmadd_ps(K_0, v3, v0);
        const __m256 v32 = _mm256_fnmadd_ps(K_1, v3, v0);
        const __m256 v33 = _mm256_fmadd_ps(K_2, v3, v0);
        const __m256 v34 = _mm256_fnmadd_ps(K_3, v3, v0);
        const __m256 v35 = _mm256_fnmadd_ps(K_4, v3, v0);
        const __m256 v36 = _mm256_fnmadd_ps(K_4, v8, v31);
        const __m256 v37 = _mm256_fmadd_ps(K_0, v8, v32);
        const __m256 v38 = _mm256_fnmadd_ps(K_1, v8, v33);
        const __m256 v39 = _mm256_fmadd_ps(K_2, v8, v34);
        const __m256 v40 = _mm256_fnmadd_ps(K_3, v8, v35);
        const __m256 v41 = _mm256_fnmadd_ps(K_3, v13, v36);
        const __m256 v42 = _mm256_fnmadd_ps(K_4, v13, v37);
        const __m256 v43 = _mm256_fmadd_ps(K_0, v13, v38);
        const __m256 v44 = _mm256_fnmadd_ps(K_1, v13, v39);
        const __m256 v45 = _mm256_fmadd_ps(K_2, v13, v40);
        const __m256 v46 = _mm256_fmadd_ps(K_2, v18, v41);
        const __m256 v47 = _mm256_fnmadd_ps(K_3, v18, v42);
        const __m256 v48 = _mm256_fnmadd_ps(K_4, v18, v43);
        const __m256 v49 = _mm256_fmadd_ps(K_0, v18, v44);
        const __m256 v50 = _mm256_fnmadd_ps(K_1, v18, v45);
        const __m256 v51 = _mm256_fnmadd_ps(K_1, v23, v46);
        const __m256 v52 = _mm256_fmadd_ps(K_2, v23, v47);
        const __m256 v53 = _mm256_fnmadd_ps(K_3, v23, v48);
        const __m256 v54 = _mm256_fnmadd_ps(K_4, v23, v49);
        const __m256 v55 = _mm256_fmadd_ps(K_0, v23, v50);
        const __m256 v56 = _mm256_mul_ps(J_5, v5);
        const __m256 v57 = _mm256_mul_ps(J_6, v5);
        const __m256 v58 = _mm256_mul_ps(J_7, v5);
        const __m256 v59 = _mm256_mul_ps(J_8, v5);
        const __m256 v60 = _mm256_mul_ps(J_9, v5);
        const __m256 v61 = _mm256_fmadd_ps(J_9, v10, v56);
        const __m256 v62 = _mm256_fmadd_ps(J_5, v10, v57);
        const __m256 v63 = _mm256_fmadd_ps(J_6, v10, v58);
        const __m256 v64 = _mm256_fnmadd_ps(J_10, v10, v59);
        const __m256 v65 = _mm256_fmadd_ps(J_8, v10, v60);
        const __m256 v66 = _mm256_fmadd_ps(J_8, v15, v61);
        const __m256 v67 = _mm256_fmadd_ps(J_9, v15, v62);
        const __m256 v68 = _mm256_fmadd_ps(J_5, v15, v63);
        const __m256 v69 = _mm256_fmadd_ps(J_6, v15, v64);
        const __m256 v70 = _mm256_fnmadd_ps(J_10, v15, v65);
        const __m256 v71 = _mm256_fnmadd_ps(J_10, v20, v66);
        const __m256 v72 = _mm256_fmadd_ps(J_8, v20, v67);
        const __m256 v73 = _mm256_fmadd_ps(J_9, v20, v68);
        const __m256 v74 = _mm256_fmadd_ps(J_5, v20, v69);
        const __m256 v75 = _mm256_fmadd_ps(J_6, v20, v70);
        const __m256 v76 = _mm256_fmadd_ps(J_6, v25, v71);
        const __m256 v77 = _mm256_fnmadd_ps(J_10, v25, v72);
        const __m256 v78 = _mm256_fmadd_ps(J_8, v25, v73);
        const __m256 v79 = _mm256_fmadd_ps(J_9, v25, v74);
        const __m256 v80 = _mm256_fmadd_ps(J_5, v25, v75);
        const __m256 v81 = _mm256_add_ps(v51, v76);
        const __m256 v82 = _mm256_sub_ps(v51, v76);
        store_first((float *)(out + S), v81, tail);
        store_first((float *)(out8 + 2 * S), v82, tail);
        const __m256 v83 = _mm256_add_ps(v52, v77);
        const __m256 v84 = _mm256_sub_ps(v52, v77);
        store_first((float *)(out + S3), v83, tail);
        store_first((float *)out8, v84, tail);
        const __m256 v85 = _mm256_add_ps(v53, v78);
        const __m256 v86 = _mm256_sub_ps(v53, v78);
        store_first((float *)(out8 + S), v85, tail);
        store_first((float *)(out + 2 * S), v86, tail);
        const __m256 v87 = _mm256_add_ps(v54, v79);
        const __m256 v88 = _mm256_sub_ps(v54, v79);
        store_first((float *)(out4 + S), v87, tail);
        store_first((float *)(out4 + 2 * S), v88, tail);
        const __m256 v89 = _mm256_add_ps(v55, v80);
        const __m256 v90 = _mm256_sub_ps(v55, v80);
        store_first((float *)out4, v89, tail);
        store_first((float *)(out4 + S3), v90, tail);
    }
}
