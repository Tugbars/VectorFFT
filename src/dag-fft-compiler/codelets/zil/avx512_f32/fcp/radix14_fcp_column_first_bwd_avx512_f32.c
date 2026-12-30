/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix14_fcp_column_first_bwd_avx512_f32 - the first stage of FCP over the columns of a plane,
 * of radix 14.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   The backward DFTs of 14 rows, without twiddles: count columns, which are neighbours in the
 *   rows. Ls and OLs are the distances of the legs in the input and in the output, in complex
 *   values. The two may be one array where the distances are the same.
 *   from0 is the address of the first row where that row does not stand at from, before the
 *   others; else it is NULL.
 *   The transform is one of 2 x 7 points. The two numbers are coprime, so there are no twiddles
 *   between the two steps.
 *
 * Figures, one turn of the loop: 8 columns
 *   register width         512 bits (zmm): 16 floats in a register, 32 registers
 *   arithmetic             74: 32 add/sub, 0 mul, 42 fused multiply-add, 0 sign flips
 *   shuffles               6
 *   loads / stores         14 / 14
 *   values alive at once   17 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_fcp.exe --isa avx512_f32 --kernel radix14_fcp_column_first_bwd_avx512_f32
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
void radix14_fcp_column_first_bwd_avx512_f32(const float *from, const float *from0, float *to, float *no_to, const float *table, const float *no_table, size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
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
    const char *z12 = z + 12 * L;
    char *out4 = out + 4 * S;
    char *out8 = out + 8 * S;
    char *out12 = out + 12 * S;
    for (size_t i = count / 8; i; i--) {
        const __m512 v0 = _mm512_loadu_ps((const float *)z0);
        const __m512 v1 = _mm512_loadu_ps((const float *)(z4 + L3));
        const __m512 v2 = _mm512_add_ps(v0, v1);
        const __m512 v3 = _mm512_sub_ps(v0, v1);
        const __m512 v4 = _mm512_loadu_ps((const float *)(z + 2 * L));
        const __m512 v5 = _mm512_loadu_ps((const float *)(z8 + L));
        const __m512 v6 = _mm512_add_ps(v4, v5);
        const __m512 v7 = _mm512_sub_ps(v4, v5);
        const __m512 v8 = _mm512_loadu_ps((const float *)z4);
        const __m512 v9 = _mm512_loadu_ps((const float *)(z8 + L3));
        const __m512 v10 = _mm512_add_ps(v8, v9);
        const __m512 v11 = _mm512_sub_ps(v8, v9);
        const __m512 v12 = _mm512_loadu_ps((const float *)(z4 + 2 * L));
        const __m512 v13 = _mm512_loadu_ps((const float *)(z12 + L));
        const __m512 v14 = _mm512_add_ps(v12, v13);
        const __m512 v15 = _mm512_sub_ps(v12, v13);
        const __m512 v16 = _mm512_loadu_ps((const float *)z8);
        const __m512 v17 = _mm512_loadu_ps((const float *)(z + L));
        const __m512 v18 = _mm512_add_ps(v16, v17);
        const __m512 v19 = _mm512_sub_ps(v16, v17);
        const __m512 v20 = _mm512_loadu_ps((const float *)(z8 + 2 * L));
        const __m512 v21 = _mm512_loadu_ps((const float *)(z + L3));
        const __m512 v22 = _mm512_add_ps(v20, v21);
        const __m512 v23 = _mm512_sub_ps(v20, v21);
        const __m512 v24 = _mm512_loadu_ps((const float *)z12);
        const __m512 v25 = _mm512_loadu_ps((const float *)(z4 + L));
        const __m512 v26 = _mm512_add_ps(v24, v25);
        const __m512 v27 = _mm512_sub_ps(v24, v25);
        const __m512 v28 = _mm512_add_ps(v6, v26);
        const __m512 v29 = _mm512_sub_ps(v6, v26);
        const __m512 v30 = SWAP(v29);
        const __m512 v31 = _mm512_add_ps(v10, v22);
        const __m512 v32 = _mm512_sub_ps(v10, v22);
        const __m512 v33 = SWAP(v32);
        const __m512 v34 = _mm512_add_ps(v14, v18);
        const __m512 v35 = _mm512_sub_ps(v14, v18);
        const __m512 v36 = SWAP(v35);
        const __m512 v37 = _mm512_add_ps(v31, v34);
        const __m512 v38 = _mm512_add_ps(v28, v37);
        const __m512 v39 = _mm512_add_ps(v2, v38);
        _mm512_storeu_ps((float *)out, v39);
        const __m512 v40 = _mm512_fmadd_ps(K_cos_7_1, v28, v2);
        const __m512 v41 = _mm512_fmadd_ps(K_cos_7_2, v31, v40);
        const __m512 v42 = _mm512_fmadd_ps(K_cos_7_3, v34, v41);
        const __m512 v43 = _mm512_fmadd_ps(K_ratio_7_1_2, v33, v30);
        const __m512 v44 = _mm512_fmadd_ps(K_ratio_7_1_3, v36, v43);
        const __m512 v45 = _mm512_fmadd_ps(K_sin_7_1, v44, v42);
        const __m512 v46 = _mm512_fnmadd_ps(K_sin_7_1, v44, v42);
        _mm512_storeu_ps((float *)out8, v45);
        _mm512_storeu_ps((float *)(out4 + 2 * S), v46);
        const __m512 v47 = _mm512_fmadd_ps(K_cos_7_2, v28, v2);
        const __m512 v48 = _mm512_fmadd_ps(K_cos_7_3, v31, v47);
        const __m512 v49 = _mm512_fmadd_ps(K_cos_7_1, v34, v48);
        const __m512 v50 = _mm512_fmadd_ps(K_ratio_7_2_2, v33, v30);
        const __m512 v51 = _mm512_fmadd_ps(K_ratio_7_2_3, v36, v50);
        const __m512 v52 = _mm512_fmadd_ps(K_sin_7_2, v51, v49);
        const __m512 v53 = _mm512_fnmadd_ps(K_sin_7_2, v51, v49);
        _mm512_storeu_ps((float *)(out + 2 * S), v52);
        _mm512_storeu_ps((float *)out12, v53);
        const __m512 v54 = _mm512_fmadd_ps(K_cos_7_3, v28, v2);
        const __m512 v55 = _mm512_fmadd_ps(K_cos_7_1, v31, v54);
        const __m512 v56 = _mm512_fmadd_ps(K_cos_7_2, v34, v55);
        const __m512 v57 = _mm512_fmadd_ps(K_ratio_7_3_2, v33, v30);
        const __m512 v58 = _mm512_fmadd_ps(K_ratio_7_3_3, v36, v57);
        const __m512 v59 = _mm512_fmadd_ps(K_sin_7_3, v58, v56);
        const __m512 v60 = _mm512_fnmadd_ps(K_sin_7_3, v58, v56);
        _mm512_storeu_ps((float *)(out8 + 2 * S), v59);
        _mm512_storeu_ps((float *)out4, v60);
        const __m512 v61 = _mm512_add_ps(v7, v27);
        const __m512 v62 = _mm512_sub_ps(v7, v27);
        const __m512 v63 = SWAP(v62);
        const __m512 v64 = _mm512_add_ps(v11, v23);
        const __m512 v65 = _mm512_sub_ps(v11, v23);
        const __m512 v66 = SWAP(v65);
        const __m512 v67 = _mm512_add_ps(v15, v19);
        const __m512 v68 = _mm512_sub_ps(v15, v19);
        const __m512 v69 = SWAP(v68);
        const __m512 v70 = _mm512_add_ps(v64, v67);
        const __m512 v71 = _mm512_add_ps(v61, v70);
        const __m512 v72 = _mm512_add_ps(v3, v71);
        _mm512_storeu_ps((float *)(out4 + S3), v72);
        const __m512 v73 = _mm512_fmadd_ps(K_cos_7_1, v61, v3);
        const __m512 v74 = _mm512_fmadd_ps(K_cos_7_2, v64, v73);
        const __m512 v75 = _mm512_fmadd_ps(K_cos_7_3, v67, v74);
        const __m512 v76 = _mm512_fmadd_ps(K_ratio_7_1_2, v66, v63);
        const __m512 v77 = _mm512_fmadd_ps(K_ratio_7_1_3, v69, v76);
        const __m512 v78 = _mm512_fmadd_ps(K_sin_7_1, v77, v75);
        const __m512 v79 = _mm512_fnmadd_ps(K_sin_7_1, v77, v75);
        _mm512_storeu_ps((float *)(out + S), v78);
        _mm512_storeu_ps((float *)(out12 + S), v79);
        const __m512 v80 = _mm512_fmadd_ps(K_cos_7_2, v61, v3);
        const __m512 v81 = _mm512_fmadd_ps(K_cos_7_3, v64, v80);
        const __m512 v82 = _mm512_fmadd_ps(K_cos_7_1, v67, v81);
        const __m512 v83 = _mm512_fmadd_ps(K_ratio_7_2_2, v66, v63);
        const __m512 v84 = _mm512_fmadd_ps(K_ratio_7_2_3, v69, v83);
        const __m512 v85 = _mm512_fmadd_ps(K_sin_7_2, v84, v82);
        const __m512 v86 = _mm512_fnmadd_ps(K_sin_7_2, v84, v82);
        _mm512_storeu_ps((float *)(out8 + S), v85);
        _mm512_storeu_ps((float *)(out4 + S), v86);
        const __m512 v87 = _mm512_fmadd_ps(K_cos_7_3, v61, v3);
        const __m512 v88 = _mm512_fmadd_ps(K_cos_7_1, v64, v87);
        const __m512 v89 = _mm512_fmadd_ps(K_cos_7_2, v67, v88);
        const __m512 v90 = _mm512_fmadd_ps(K_ratio_7_3_2, v66, v63);
        const __m512 v91 = _mm512_fmadd_ps(K_ratio_7_3_3, v69, v90);
        const __m512 v92 = _mm512_fmadd_ps(K_sin_7_3, v91, v89);
        const __m512 v93 = _mm512_fnmadd_ps(K_sin_7_3, v91, v89);
        _mm512_storeu_ps((float *)(out + S3), v92);
        _mm512_storeu_ps((float *)(out8 + S3), v93);
        z0 += 64; z += 64; z4 += 64; z8 += 64; z12 += 64; out += 64; out4 += 64; out8 += 64; out12 += 64;
    }
    if (tail) {
        const __m512 v0 = load_first((const float *)z0, tail);
        const __m512 v1 = load_first((const float *)(z4 + L3), tail);
        const __m512 v2 = _mm512_add_ps(v0, v1);
        const __m512 v3 = _mm512_sub_ps(v0, v1);
        const __m512 v4 = load_first((const float *)(z + 2 * L), tail);
        const __m512 v5 = load_first((const float *)(z8 + L), tail);
        const __m512 v6 = _mm512_add_ps(v4, v5);
        const __m512 v7 = _mm512_sub_ps(v4, v5);
        const __m512 v8 = load_first((const float *)z4, tail);
        const __m512 v9 = load_first((const float *)(z8 + L3), tail);
        const __m512 v10 = _mm512_add_ps(v8, v9);
        const __m512 v11 = _mm512_sub_ps(v8, v9);
        const __m512 v12 = load_first((const float *)(z4 + 2 * L), tail);
        const __m512 v13 = load_first((const float *)(z12 + L), tail);
        const __m512 v14 = _mm512_add_ps(v12, v13);
        const __m512 v15 = _mm512_sub_ps(v12, v13);
        const __m512 v16 = load_first((const float *)z8, tail);
        const __m512 v17 = load_first((const float *)(z + L), tail);
        const __m512 v18 = _mm512_add_ps(v16, v17);
        const __m512 v19 = _mm512_sub_ps(v16, v17);
        const __m512 v20 = load_first((const float *)(z8 + 2 * L), tail);
        const __m512 v21 = load_first((const float *)(z + L3), tail);
        const __m512 v22 = _mm512_add_ps(v20, v21);
        const __m512 v23 = _mm512_sub_ps(v20, v21);
        const __m512 v24 = load_first((const float *)z12, tail);
        const __m512 v25 = load_first((const float *)(z4 + L), tail);
        const __m512 v26 = _mm512_add_ps(v24, v25);
        const __m512 v27 = _mm512_sub_ps(v24, v25);
        const __m512 v28 = _mm512_add_ps(v6, v26);
        const __m512 v29 = _mm512_sub_ps(v6, v26);
        const __m512 v30 = SWAP(v29);
        const __m512 v31 = _mm512_add_ps(v10, v22);
        const __m512 v32 = _mm512_sub_ps(v10, v22);
        const __m512 v33 = SWAP(v32);
        const __m512 v34 = _mm512_add_ps(v14, v18);
        const __m512 v35 = _mm512_sub_ps(v14, v18);
        const __m512 v36 = SWAP(v35);
        const __m512 v37 = _mm512_add_ps(v31, v34);
        const __m512 v38 = _mm512_add_ps(v28, v37);
        const __m512 v39 = _mm512_add_ps(v2, v38);
        store_first((float *)out, v39, tail);
        const __m512 v40 = _mm512_fmadd_ps(K_cos_7_1, v28, v2);
        const __m512 v41 = _mm512_fmadd_ps(K_cos_7_2, v31, v40);
        const __m512 v42 = _mm512_fmadd_ps(K_cos_7_3, v34, v41);
        const __m512 v43 = _mm512_fmadd_ps(K_ratio_7_1_2, v33, v30);
        const __m512 v44 = _mm512_fmadd_ps(K_ratio_7_1_3, v36, v43);
        const __m512 v45 = _mm512_fmadd_ps(K_sin_7_1, v44, v42);
        const __m512 v46 = _mm512_fnmadd_ps(K_sin_7_1, v44, v42);
        store_first((float *)out8, v45, tail);
        store_first((float *)(out4 + 2 * S), v46, tail);
        const __m512 v47 = _mm512_fmadd_ps(K_cos_7_2, v28, v2);
        const __m512 v48 = _mm512_fmadd_ps(K_cos_7_3, v31, v47);
        const __m512 v49 = _mm512_fmadd_ps(K_cos_7_1, v34, v48);
        const __m512 v50 = _mm512_fmadd_ps(K_ratio_7_2_2, v33, v30);
        const __m512 v51 = _mm512_fmadd_ps(K_ratio_7_2_3, v36, v50);
        const __m512 v52 = _mm512_fmadd_ps(K_sin_7_2, v51, v49);
        const __m512 v53 = _mm512_fnmadd_ps(K_sin_7_2, v51, v49);
        store_first((float *)(out + 2 * S), v52, tail);
        store_first((float *)out12, v53, tail);
        const __m512 v54 = _mm512_fmadd_ps(K_cos_7_3, v28, v2);
        const __m512 v55 = _mm512_fmadd_ps(K_cos_7_1, v31, v54);
        const __m512 v56 = _mm512_fmadd_ps(K_cos_7_2, v34, v55);
        const __m512 v57 = _mm512_fmadd_ps(K_ratio_7_3_2, v33, v30);
        const __m512 v58 = _mm512_fmadd_ps(K_ratio_7_3_3, v36, v57);
        const __m512 v59 = _mm512_fmadd_ps(K_sin_7_3, v58, v56);
        const __m512 v60 = _mm512_fnmadd_ps(K_sin_7_3, v58, v56);
        store_first((float *)(out8 + 2 * S), v59, tail);
        store_first((float *)out4, v60, tail);
        const __m512 v61 = _mm512_add_ps(v7, v27);
        const __m512 v62 = _mm512_sub_ps(v7, v27);
        const __m512 v63 = SWAP(v62);
        const __m512 v64 = _mm512_add_ps(v11, v23);
        const __m512 v65 = _mm512_sub_ps(v11, v23);
        const __m512 v66 = SWAP(v65);
        const __m512 v67 = _mm512_add_ps(v15, v19);
        const __m512 v68 = _mm512_sub_ps(v15, v19);
        const __m512 v69 = SWAP(v68);
        const __m512 v70 = _mm512_add_ps(v64, v67);
        const __m512 v71 = _mm512_add_ps(v61, v70);
        const __m512 v72 = _mm512_add_ps(v3, v71);
        store_first((float *)(out4 + S3), v72, tail);
        const __m512 v73 = _mm512_fmadd_ps(K_cos_7_1, v61, v3);
        const __m512 v74 = _mm512_fmadd_ps(K_cos_7_2, v64, v73);
        const __m512 v75 = _mm512_fmadd_ps(K_cos_7_3, v67, v74);
        const __m512 v76 = _mm512_fmadd_ps(K_ratio_7_1_2, v66, v63);
        const __m512 v77 = _mm512_fmadd_ps(K_ratio_7_1_3, v69, v76);
        const __m512 v78 = _mm512_fmadd_ps(K_sin_7_1, v77, v75);
        const __m512 v79 = _mm512_fnmadd_ps(K_sin_7_1, v77, v75);
        store_first((float *)(out + S), v78, tail);
        store_first((float *)(out12 + S), v79, tail);
        const __m512 v80 = _mm512_fmadd_ps(K_cos_7_2, v61, v3);
        const __m512 v81 = _mm512_fmadd_ps(K_cos_7_3, v64, v80);
        const __m512 v82 = _mm512_fmadd_ps(K_cos_7_1, v67, v81);
        const __m512 v83 = _mm512_fmadd_ps(K_ratio_7_2_2, v66, v63);
        const __m512 v84 = _mm512_fmadd_ps(K_ratio_7_2_3, v69, v83);
        const __m512 v85 = _mm512_fmadd_ps(K_sin_7_2, v84, v82);
        const __m512 v86 = _mm512_fnmadd_ps(K_sin_7_2, v84, v82);
        store_first((float *)(out8 + S), v85, tail);
        store_first((float *)(out4 + S), v86, tail);
        const __m512 v87 = _mm512_fmadd_ps(K_cos_7_3, v61, v3);
        const __m512 v88 = _mm512_fmadd_ps(K_cos_7_1, v64, v87);
        const __m512 v89 = _mm512_fmadd_ps(K_cos_7_2, v67, v88);
        const __m512 v90 = _mm512_fmadd_ps(K_ratio_7_3_2, v66, v63);
        const __m512 v91 = _mm512_fmadd_ps(K_ratio_7_3_3, v69, v90);
        const __m512 v92 = _mm512_fmadd_ps(K_sin_7_3, v91, v89);
        const __m512 v93 = _mm512_fnmadd_ps(K_sin_7_3, v91, v89);
        store_first((float *)(out + S3), v92, tail);
        store_first((float *)(out8 + S3), v93, tail);
    }
}
