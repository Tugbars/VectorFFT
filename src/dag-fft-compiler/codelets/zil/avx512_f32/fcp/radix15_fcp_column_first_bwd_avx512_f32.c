/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix15_fcp_column_first_bwd_avx512_f32 - the first stage of FCP over the columns of a plane,
 * of radix 15.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   The backward DFTs of 15 rows, without twiddles: count columns, which are neighbours in the
 *   rows. Ls and OLs are the distances of the legs in the input and in the output, in complex
 *   values. The two may be one array where the distances are the same.
 *   from0 is the address of the first row where that row does not stand at from, before the
 *   others; else it is NULL.
 *   The transform is one of 3 x 5 points. The two numbers are coprime, so there are no twiddles
 *   between the two steps.
 *
 * Figures, one turn of the loop: 8 columns
 *   register width         512 bits (zmm): 16 floats in a register, 32 registers
 *   arithmetic             78: 36 add/sub, 0 mul, 42 fused multiply-add, 0 sign flips
 *   shuffles               11
 *   loads / stores         15 / 15
 *   values alive at once   16 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_fcp.exe --isa avx512_f32 --kernel radix15_fcp_column_first_bwd_avx512_f32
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
static const __m512 K_quarter = { 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f };
static const __m512 K_ratio_5 = { 0.618034f, 0.618034f, 0.618034f, 0.618034f, 0.618034f, 0.618034f, 0.618034f, 0.618034f, 0.618034f, 0.618034f, 0.618034f, 0.618034f, 0.618034f, 0.618034f, 0.618034f, 0.618034f };
static const __m512 K_root_5 = { 0.559017f, 0.559017f, 0.559017f, 0.559017f, 0.559017f, 0.559017f, 0.559017f, 0.559017f, 0.559017f, 0.559017f, 0.559017f, 0.559017f, 0.559017f, 0.559017f, 0.559017f, 0.559017f };
static const __m512 K_sin_3 = { -0.8660254f, 0.8660254f, -0.8660254f, 0.8660254f, -0.8660254f, 0.8660254f, -0.8660254f, 0.8660254f, -0.8660254f, 0.8660254f, -0.8660254f, 0.8660254f, -0.8660254f, 0.8660254f, -0.8660254f, 0.8660254f };
static const __m512 K_sin_5 = { -0.95105652f, 0.95105652f, -0.95105652f, 0.95105652f, -0.95105652f, 0.95105652f, -0.95105652f, 0.95105652f, -0.95105652f, 0.95105652f, -0.95105652f, 0.95105652f, -0.95105652f, 0.95105652f, -0.95105652f, 0.95105652f };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix15_fcp_column_first_bwd_avx512_f32(const float *from, const float *from0, float *to, float *no_to, const float *table, const float *no_table, size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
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
        const __m512 v1 = _mm512_loadu_ps((const float *)(z4 + L));
        const __m512 v2 = _mm512_loadu_ps((const float *)(z8 + 2 * L));
        const __m512 v3 = _mm512_add_ps(v1, v2);
        const __m512 v4 = _mm512_sub_ps(v1, v2);
        const __m512 v5 = SWAP(v4);
        const __m512 v0 = _mm512_loadu_ps((const float *)z0);
        const __m512 v6 = _mm512_add_ps(v0, v3);
        const __m512 v7 = _mm512_fnmadd_ps(K_half, v3, v0);
        const __m512 v8 = _mm512_fmadd_ps(K_sin_3, v5, v7);
        const __m512 v9 = _mm512_fnmadd_ps(K_sin_3, v5, v7);
        const __m512 v11 = _mm512_loadu_ps((const float *)z8);
        const __m512 v12 = _mm512_loadu_ps((const float *)(z12 + L));
        const __m512 v13 = _mm512_add_ps(v11, v12);
        const __m512 v14 = _mm512_sub_ps(v11, v12);
        const __m512 v15 = SWAP(v14);
        const __m512 v10 = _mm512_loadu_ps((const float *)(z + L3));
        const __m512 v16 = _mm512_add_ps(v10, v13);
        const __m512 v17 = _mm512_fnmadd_ps(K_half, v13, v10);
        const __m512 v18 = _mm512_fmadd_ps(K_sin_3, v15, v17);
        const __m512 v19 = _mm512_fnmadd_ps(K_sin_3, v15, v17);
        const __m512 v21 = _mm512_loadu_ps((const float *)(z8 + L3));
        const __m512 v22 = _mm512_loadu_ps((const float *)(z + L));
        const __m512 v23 = _mm512_add_ps(v21, v22);
        const __m512 v24 = _mm512_sub_ps(v21, v22);
        const __m512 v25 = SWAP(v24);
        const __m512 v20 = _mm512_loadu_ps((const float *)(z4 + 2 * L));
        const __m512 v26 = _mm512_add_ps(v20, v23);
        const __m512 v27 = _mm512_fnmadd_ps(K_half, v23, v20);
        const __m512 v28 = _mm512_fmadd_ps(K_sin_3, v25, v27);
        const __m512 v29 = _mm512_fnmadd_ps(K_sin_3, v25, v27);
        const __m512 v31 = _mm512_loadu_ps((const float *)(z12 + 2 * L));
        const __m512 v32 = _mm512_loadu_ps((const float *)z4);
        const __m512 v33 = _mm512_add_ps(v31, v32);
        const __m512 v34 = _mm512_sub_ps(v31, v32);
        const __m512 v35 = SWAP(v34);
        const __m512 v30 = _mm512_loadu_ps((const float *)(z8 + L));
        const __m512 v36 = _mm512_add_ps(v30, v33);
        const __m512 v37 = _mm512_fnmadd_ps(K_half, v33, v30);
        const __m512 v38 = _mm512_fmadd_ps(K_sin_3, v35, v37);
        const __m512 v39 = _mm512_fnmadd_ps(K_sin_3, v35, v37);
        const __m512 v41 = _mm512_loadu_ps((const float *)(z + 2 * L));
        const __m512 v42 = _mm512_loadu_ps((const float *)(z4 + L3));
        const __m512 v43 = _mm512_add_ps(v41, v42);
        const __m512 v44 = _mm512_sub_ps(v41, v42);
        const __m512 v45 = SWAP(v44);
        const __m512 v40 = _mm512_loadu_ps((const float *)z12);
        const __m512 v46 = _mm512_add_ps(v40, v43);
        const __m512 v47 = _mm512_fnmadd_ps(K_half, v43, v40);
        const __m512 v48 = _mm512_fmadd_ps(K_sin_3, v45, v47);
        const __m512 v49 = _mm512_fnmadd_ps(K_sin_3, v45, v47);
        const __m512 v50 = _mm512_add_ps(v16, v46);
        const __m512 v51 = _mm512_sub_ps(v16, v46);
        const __m512 v52 = SWAP(v51);
        const __m512 v53 = _mm512_add_ps(v26, v36);
        const __m512 v54 = _mm512_sub_ps(v26, v36);
        const __m512 v55 = SWAP(v54);
        const __m512 v56 = _mm512_add_ps(v50, v53);
        const __m512 v57 = _mm512_sub_ps(v50, v53);
        const __m512 v58 = _mm512_add_ps(v6, v56);
        _mm512_storeu_ps((float *)out, v58);
        const __m512 v59 = _mm512_fnmadd_ps(K_quarter, v56, v6);
        const __m512 v60 = _mm512_fmadd_ps(K_root_5, v57, v59);
        const __m512 v61 = _mm512_fnmadd_ps(K_root_5, v57, v59);
        const __m512 v62 = _mm512_fmadd_ps(K_ratio_5, v55, v52);
        const __m512 v63 = _mm512_fmsub_ps(K_ratio_5, v52, v55);
        const __m512 v64 = _mm512_fmadd_ps(K_sin_5, v62, v60);
        const __m512 v65 = _mm512_fnmadd_ps(K_sin_5, v62, v60);
        _mm512_storeu_ps((float *)(out4 + 2 * S), v64);
        _mm512_storeu_ps((float *)(out8 + S), v65);
        const __m512 v66 = _mm512_fmadd_ps(K_sin_5, v63, v61);
        const __m512 v67 = _mm512_fnmadd_ps(K_sin_5, v63, v61);
        _mm512_storeu_ps((float *)out12, v66);
        _mm512_storeu_ps((float *)(out + S3), v67);
        const __m512 v68 = _mm512_add_ps(v18, v48);
        const __m512 v69 = _mm512_sub_ps(v18, v48);
        const __m512 v70 = SWAP(v69);
        const __m512 v71 = _mm512_add_ps(v28, v38);
        const __m512 v72 = _mm512_sub_ps(v28, v38);
        const __m512 v73 = SWAP(v72);
        const __m512 v74 = _mm512_add_ps(v68, v71);
        const __m512 v75 = _mm512_sub_ps(v68, v71);
        const __m512 v76 = _mm512_add_ps(v8, v74);
        _mm512_storeu_ps((float *)(out8 + 2 * S), v76);
        const __m512 v77 = _mm512_fnmadd_ps(K_quarter, v74, v8);
        const __m512 v78 = _mm512_fmadd_ps(K_root_5, v75, v77);
        const __m512 v79 = _mm512_fnmadd_ps(K_root_5, v75, v77);
        const __m512 v80 = _mm512_fmadd_ps(K_ratio_5, v73, v70);
        const __m512 v81 = _mm512_fmsub_ps(K_ratio_5, v70, v73);
        const __m512 v82 = _mm512_fmadd_ps(K_sin_5, v80, v78);
        const __m512 v83 = _mm512_fnmadd_ps(K_sin_5, v80, v78);
        _mm512_storeu_ps((float *)(out + S), v82);
        _mm512_storeu_ps((float *)out4, v83);
        const __m512 v84 = _mm512_fmadd_ps(K_sin_5, v81, v79);
        const __m512 v85 = _mm512_fnmadd_ps(K_sin_5, v81, v79);
        _mm512_storeu_ps((float *)(out4 + S3), v84);
        _mm512_storeu_ps((float *)(out12 + S), v85);
        const __m512 v86 = _mm512_add_ps(v19, v49);
        const __m512 v87 = _mm512_sub_ps(v19, v49);
        const __m512 v88 = SWAP(v87);
        const __m512 v89 = _mm512_add_ps(v29, v39);
        const __m512 v90 = _mm512_sub_ps(v29, v39);
        const __m512 v91 = SWAP(v90);
        const __m512 v92 = _mm512_add_ps(v86, v89);
        const __m512 v93 = _mm512_sub_ps(v86, v89);
        const __m512 v94 = _mm512_add_ps(v9, v92);
        _mm512_storeu_ps((float *)(out4 + S), v94);
        const __m512 v95 = _mm512_fnmadd_ps(K_quarter, v92, v9);
        const __m512 v96 = _mm512_fmadd_ps(K_root_5, v93, v95);
        const __m512 v97 = _mm512_fnmadd_ps(K_root_5, v93, v95);
        const __m512 v98 = _mm512_fmadd_ps(K_ratio_5, v91, v88);
        const __m512 v99 = _mm512_fmsub_ps(K_ratio_5, v88, v91);
        const __m512 v100 = _mm512_fmadd_ps(K_sin_5, v98, v96);
        const __m512 v101 = _mm512_fnmadd_ps(K_sin_5, v98, v96);
        _mm512_storeu_ps((float *)(out8 + S3), v100);
        _mm512_storeu_ps((float *)(out12 + 2 * S), v101);
        const __m512 v102 = _mm512_fmadd_ps(K_sin_5, v99, v97);
        const __m512 v103 = _mm512_fnmadd_ps(K_sin_5, v99, v97);
        _mm512_storeu_ps((float *)(out + 2 * S), v102);
        _mm512_storeu_ps((float *)out8, v103);
        z0 += 64; z += 64; z4 += 64; z8 += 64; z12 += 64; out += 64; out4 += 64; out8 += 64; out12 += 64;
    }
    if (tail) {
        const __m512 v1 = load_first((const float *)(z4 + L), tail);
        const __m512 v2 = load_first((const float *)(z8 + 2 * L), tail);
        const __m512 v3 = _mm512_add_ps(v1, v2);
        const __m512 v4 = _mm512_sub_ps(v1, v2);
        const __m512 v5 = SWAP(v4);
        const __m512 v0 = load_first((const float *)z0, tail);
        const __m512 v6 = _mm512_add_ps(v0, v3);
        const __m512 v7 = _mm512_fnmadd_ps(K_half, v3, v0);
        const __m512 v8 = _mm512_fmadd_ps(K_sin_3, v5, v7);
        const __m512 v9 = _mm512_fnmadd_ps(K_sin_3, v5, v7);
        const __m512 v11 = load_first((const float *)z8, tail);
        const __m512 v12 = load_first((const float *)(z12 + L), tail);
        const __m512 v13 = _mm512_add_ps(v11, v12);
        const __m512 v14 = _mm512_sub_ps(v11, v12);
        const __m512 v15 = SWAP(v14);
        const __m512 v10 = load_first((const float *)(z + L3), tail);
        const __m512 v16 = _mm512_add_ps(v10, v13);
        const __m512 v17 = _mm512_fnmadd_ps(K_half, v13, v10);
        const __m512 v18 = _mm512_fmadd_ps(K_sin_3, v15, v17);
        const __m512 v19 = _mm512_fnmadd_ps(K_sin_3, v15, v17);
        const __m512 v21 = load_first((const float *)(z8 + L3), tail);
        const __m512 v22 = load_first((const float *)(z + L), tail);
        const __m512 v23 = _mm512_add_ps(v21, v22);
        const __m512 v24 = _mm512_sub_ps(v21, v22);
        const __m512 v25 = SWAP(v24);
        const __m512 v20 = load_first((const float *)(z4 + 2 * L), tail);
        const __m512 v26 = _mm512_add_ps(v20, v23);
        const __m512 v27 = _mm512_fnmadd_ps(K_half, v23, v20);
        const __m512 v28 = _mm512_fmadd_ps(K_sin_3, v25, v27);
        const __m512 v29 = _mm512_fnmadd_ps(K_sin_3, v25, v27);
        const __m512 v31 = load_first((const float *)(z12 + 2 * L), tail);
        const __m512 v32 = load_first((const float *)z4, tail);
        const __m512 v33 = _mm512_add_ps(v31, v32);
        const __m512 v34 = _mm512_sub_ps(v31, v32);
        const __m512 v35 = SWAP(v34);
        const __m512 v30 = load_first((const float *)(z8 + L), tail);
        const __m512 v36 = _mm512_add_ps(v30, v33);
        const __m512 v37 = _mm512_fnmadd_ps(K_half, v33, v30);
        const __m512 v38 = _mm512_fmadd_ps(K_sin_3, v35, v37);
        const __m512 v39 = _mm512_fnmadd_ps(K_sin_3, v35, v37);
        const __m512 v41 = load_first((const float *)(z + 2 * L), tail);
        const __m512 v42 = load_first((const float *)(z4 + L3), tail);
        const __m512 v43 = _mm512_add_ps(v41, v42);
        const __m512 v44 = _mm512_sub_ps(v41, v42);
        const __m512 v45 = SWAP(v44);
        const __m512 v40 = load_first((const float *)z12, tail);
        const __m512 v46 = _mm512_add_ps(v40, v43);
        const __m512 v47 = _mm512_fnmadd_ps(K_half, v43, v40);
        const __m512 v48 = _mm512_fmadd_ps(K_sin_3, v45, v47);
        const __m512 v49 = _mm512_fnmadd_ps(K_sin_3, v45, v47);
        const __m512 v50 = _mm512_add_ps(v16, v46);
        const __m512 v51 = _mm512_sub_ps(v16, v46);
        const __m512 v52 = SWAP(v51);
        const __m512 v53 = _mm512_add_ps(v26, v36);
        const __m512 v54 = _mm512_sub_ps(v26, v36);
        const __m512 v55 = SWAP(v54);
        const __m512 v56 = _mm512_add_ps(v50, v53);
        const __m512 v57 = _mm512_sub_ps(v50, v53);
        const __m512 v58 = _mm512_add_ps(v6, v56);
        store_first((float *)out, v58, tail);
        const __m512 v59 = _mm512_fnmadd_ps(K_quarter, v56, v6);
        const __m512 v60 = _mm512_fmadd_ps(K_root_5, v57, v59);
        const __m512 v61 = _mm512_fnmadd_ps(K_root_5, v57, v59);
        const __m512 v62 = _mm512_fmadd_ps(K_ratio_5, v55, v52);
        const __m512 v63 = _mm512_fmsub_ps(K_ratio_5, v52, v55);
        const __m512 v64 = _mm512_fmadd_ps(K_sin_5, v62, v60);
        const __m512 v65 = _mm512_fnmadd_ps(K_sin_5, v62, v60);
        store_first((float *)(out4 + 2 * S), v64, tail);
        store_first((float *)(out8 + S), v65, tail);
        const __m512 v66 = _mm512_fmadd_ps(K_sin_5, v63, v61);
        const __m512 v67 = _mm512_fnmadd_ps(K_sin_5, v63, v61);
        store_first((float *)out12, v66, tail);
        store_first((float *)(out + S3), v67, tail);
        const __m512 v68 = _mm512_add_ps(v18, v48);
        const __m512 v69 = _mm512_sub_ps(v18, v48);
        const __m512 v70 = SWAP(v69);
        const __m512 v71 = _mm512_add_ps(v28, v38);
        const __m512 v72 = _mm512_sub_ps(v28, v38);
        const __m512 v73 = SWAP(v72);
        const __m512 v74 = _mm512_add_ps(v68, v71);
        const __m512 v75 = _mm512_sub_ps(v68, v71);
        const __m512 v76 = _mm512_add_ps(v8, v74);
        store_first((float *)(out8 + 2 * S), v76, tail);
        const __m512 v77 = _mm512_fnmadd_ps(K_quarter, v74, v8);
        const __m512 v78 = _mm512_fmadd_ps(K_root_5, v75, v77);
        const __m512 v79 = _mm512_fnmadd_ps(K_root_5, v75, v77);
        const __m512 v80 = _mm512_fmadd_ps(K_ratio_5, v73, v70);
        const __m512 v81 = _mm512_fmsub_ps(K_ratio_5, v70, v73);
        const __m512 v82 = _mm512_fmadd_ps(K_sin_5, v80, v78);
        const __m512 v83 = _mm512_fnmadd_ps(K_sin_5, v80, v78);
        store_first((float *)(out + S), v82, tail);
        store_first((float *)out4, v83, tail);
        const __m512 v84 = _mm512_fmadd_ps(K_sin_5, v81, v79);
        const __m512 v85 = _mm512_fnmadd_ps(K_sin_5, v81, v79);
        store_first((float *)(out4 + S3), v84, tail);
        store_first((float *)(out12 + S), v85, tail);
        const __m512 v86 = _mm512_add_ps(v19, v49);
        const __m512 v87 = _mm512_sub_ps(v19, v49);
        const __m512 v88 = SWAP(v87);
        const __m512 v89 = _mm512_add_ps(v29, v39);
        const __m512 v90 = _mm512_sub_ps(v29, v39);
        const __m512 v91 = SWAP(v90);
        const __m512 v92 = _mm512_add_ps(v86, v89);
        const __m512 v93 = _mm512_sub_ps(v86, v89);
        const __m512 v94 = _mm512_add_ps(v9, v92);
        store_first((float *)(out4 + S), v94, tail);
        const __m512 v95 = _mm512_fnmadd_ps(K_quarter, v92, v9);
        const __m512 v96 = _mm512_fmadd_ps(K_root_5, v93, v95);
        const __m512 v97 = _mm512_fnmadd_ps(K_root_5, v93, v95);
        const __m512 v98 = _mm512_fmadd_ps(K_ratio_5, v91, v88);
        const __m512 v99 = _mm512_fmsub_ps(K_ratio_5, v88, v91);
        const __m512 v100 = _mm512_fmadd_ps(K_sin_5, v98, v96);
        const __m512 v101 = _mm512_fnmadd_ps(K_sin_5, v98, v96);
        store_first((float *)(out8 + S3), v100, tail);
        store_first((float *)(out12 + 2 * S), v101, tail);
        const __m512 v102 = _mm512_fmadd_ps(K_sin_5, v99, v97);
        const __m512 v103 = _mm512_fnmadd_ps(K_sin_5, v99, v97);
        store_first((float *)(out + 2 * S), v102, tail);
        store_first((float *)out8, v103, tail);
    }
}
