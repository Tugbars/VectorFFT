/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix13_fcp_column_first_bwd_avx512_f32 - the first stage of FCP over the columns of a plane,
 * of radix 13.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   The backward DFTs of 13 rows, without twiddles: count columns, which are neighbours in the
 *   rows. Ls and OLs are the distances of the legs in the input and in the output, in complex
 *   values. The two may be one array where the distances are the same.
 *   from0 is the address of the first row where that row does not stand at from, before the
 *   others; else it is NULL.
 *
 * Figures, one turn of the loop: 8 columns
 *   register width         512 bits (zmm): 16 floats in a register, 32 registers
 *   arithmetic             102: 30 add/sub, 6 mul, 66 fused multiply-add, 0 sign flips
 *   shuffles               6
 *   loads / stores         13 / 13
 *   values alive at once   18 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_fcp.exe --isa avx512_f32 --kernel radix13_fcp_column_first_bwd_avx512_f32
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
static const __m512 J_10 = { 0.9350162f, -0.9350162f, 0.9350162f, -0.9350162f, 0.9350162f, -0.9350162f, 0.9350162f, -0.9350162f, 0.9350162f, -0.9350162f, 0.9350162f, -0.9350162f, 0.9350162f, -0.9350162f, 0.9350162f, -0.9350162f };
static const __m512 J_11 = { 0.82298387f, -0.82298387f, 0.82298387f, -0.82298387f, 0.82298387f, -0.82298387f, 0.82298387f, -0.82298387f, 0.82298387f, -0.82298387f, 0.82298387f, -0.82298387f, 0.82298387f, -0.82298387f, 0.82298387f, -0.82298387f };
static const __m512 J_12 = { -0.82298387f, 0.82298387f, -0.82298387f, 0.82298387f, -0.82298387f, 0.82298387f, -0.82298387f, 0.82298387f, -0.82298387f, 0.82298387f, -0.82298387f, 0.82298387f, -0.82298387f, 0.82298387f, -0.82298387f, 0.82298387f };
static const __m512 J_13 = { -0.23931566f, 0.23931566f, -0.23931566f, 0.23931566f, -0.23931566f, 0.23931566f, -0.23931566f, 0.23931566f, -0.23931566f, 0.23931566f, -0.23931566f, 0.23931566f, -0.23931566f, 0.23931566f, -0.23931566f, 0.23931566f };
static const __m512 J_14 = { -0.99270887f, 0.99270887f, -0.99270887f, 0.99270887f, -0.99270887f, 0.99270887f, -0.99270887f, 0.99270887f, -0.99270887f, 0.99270887f, -0.99270887f, 0.99270887f, -0.99270887f, 0.99270887f, -0.99270887f, 0.99270887f };
static const __m512 J_15 = { -0.9350162f, 0.9350162f, -0.9350162f, 0.9350162f, -0.9350162f, 0.9350162f, -0.9350162f, 0.9350162f, -0.9350162f, 0.9350162f, -0.9350162f, 0.9350162f, -0.9350162f, 0.9350162f, -0.9350162f, 0.9350162f };
static const __m512 J_6 = { -0.46472317f, 0.46472317f, -0.46472317f, 0.46472317f, -0.46472317f, 0.46472317f, -0.46472317f, 0.46472317f, -0.46472317f, 0.46472317f, -0.46472317f, 0.46472317f, -0.46472317f, 0.46472317f, -0.46472317f, 0.46472317f };
static const __m512 J_7 = { 0.23931566f, -0.23931566f, 0.23931566f, -0.23931566f, 0.23931566f, -0.23931566f, 0.23931566f, -0.23931566f, 0.23931566f, -0.23931566f, 0.23931566f, -0.23931566f, 0.23931566f, -0.23931566f, 0.23931566f, -0.23931566f };
static const __m512 J_8 = { 0.99270887f, -0.99270887f, 0.99270887f, -0.99270887f, 0.99270887f, -0.99270887f, 0.99270887f, -0.99270887f, 0.99270887f, -0.99270887f, 0.99270887f, -0.99270887f, 0.99270887f, -0.99270887f, 0.99270887f, -0.99270887f };
static const __m512 J_9 = { -0.66312266f, 0.66312266f, -0.66312266f, 0.66312266f, -0.66312266f, 0.66312266f, -0.66312266f, 0.66312266f, -0.66312266f, 0.66312266f, -0.66312266f, 0.66312266f, -0.66312266f, 0.66312266f, -0.66312266f, 0.66312266f };
static const __m512 K_0 = { 0.885456f, 0.885456f, 0.885456f, 0.885456f, 0.885456f, 0.885456f, 0.885456f, 0.885456f, 0.885456f, 0.885456f, 0.885456f, 0.885456f, 0.885456f, 0.885456f, 0.885456f, 0.885456f };
static const __m512 K_1 = { 0.97094182f, 0.97094182f, 0.97094182f, 0.97094182f, 0.97094182f, 0.97094182f, 0.97094182f, 0.97094182f, 0.97094182f, 0.97094182f, 0.97094182f, 0.97094182f, 0.97094182f, 0.97094182f, 0.97094182f, 0.97094182f };
static const __m512 K_2 = { 0.12053668f, 0.12053668f, 0.12053668f, 0.12053668f, 0.12053668f, 0.12053668f, 0.12053668f, 0.12053668f, 0.12053668f, 0.12053668f, 0.12053668f, 0.12053668f, 0.12053668f, 0.12053668f, 0.12053668f, 0.12053668f };
static const __m512 K_3 = { 0.74851075f, 0.74851075f, 0.74851075f, 0.74851075f, 0.74851075f, 0.74851075f, 0.74851075f, 0.74851075f, 0.74851075f, 0.74851075f, 0.74851075f, 0.74851075f, 0.74851075f, 0.74851075f, 0.74851075f, 0.74851075f };
static const __m512 K_4 = { 0.3546049f, 0.3546049f, 0.3546049f, 0.3546049f, 0.3546049f, 0.3546049f, 0.3546049f, 0.3546049f, 0.3546049f, 0.3546049f, 0.3546049f, 0.3546049f, 0.3546049f, 0.3546049f, 0.3546049f, 0.3546049f };
static const __m512 K_5 = { 0.56806475f, 0.56806475f, 0.56806475f, 0.56806475f, 0.56806475f, 0.56806475f, 0.56806475f, 0.56806475f, 0.56806475f, 0.56806475f, 0.56806475f, 0.56806475f, 0.56806475f, 0.56806475f, 0.56806475f, 0.56806475f };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix13_fcp_column_first_bwd_avx512_f32(const float *from, const float *from0, float *to, float *no_to, const float *table, const float *no_table, size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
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
        const __m512 v1 = _mm512_loadu_ps((const float *)(z + L));
        const __m512 v2 = _mm512_loadu_ps((const float *)z12);
        const __m512 v3 = _mm512_add_ps(v1, v2);
        const __m512 v4 = _mm512_sub_ps(v1, v2);
        const __m512 v5 = SWAP(v4);
        const __m512 v6 = _mm512_loadu_ps((const float *)(z + 2 * L));
        const __m512 v7 = _mm512_loadu_ps((const float *)(z8 + L3));
        const __m512 v8 = _mm512_add_ps(v6, v7);
        const __m512 v9 = _mm512_sub_ps(v6, v7);
        const __m512 v10 = SWAP(v9);
        const __m512 v11 = _mm512_loadu_ps((const float *)z4);
        const __m512 v12 = _mm512_loadu_ps((const float *)(z8 + L));
        const __m512 v13 = _mm512_add_ps(v11, v12);
        const __m512 v14 = _mm512_sub_ps(v11, v12);
        const __m512 v15 = SWAP(v14);
        const __m512 v16 = _mm512_loadu_ps((const float *)z8);
        const __m512 v17 = _mm512_loadu_ps((const float *)(z4 + L));
        const __m512 v18 = _mm512_add_ps(v16, v17);
        const __m512 v19 = _mm512_sub_ps(v16, v17);
        const __m512 v20 = SWAP(v19);
        const __m512 v21 = _mm512_loadu_ps((const float *)(z + L3));
        const __m512 v22 = _mm512_loadu_ps((const float *)(z8 + 2 * L));
        const __m512 v23 = _mm512_add_ps(v21, v22);
        const __m512 v24 = _mm512_sub_ps(v21, v22);
        const __m512 v25 = SWAP(v24);
        const __m512 v26 = _mm512_loadu_ps((const float *)(z4 + 2 * L));
        const __m512 v27 = _mm512_loadu_ps((const float *)(z4 + L3));
        const __m512 v28 = _mm512_add_ps(v26, v27);
        const __m512 v29 = _mm512_sub_ps(v26, v27);
        const __m512 v30 = SWAP(v29);
        const __m512 v0 = _mm512_loadu_ps((const float *)z0);
        const __m512 v31 = _mm512_add_ps(v0, v3);
        const __m512 v32 = _mm512_add_ps(v31, v8);
        const __m512 v33 = _mm512_add_ps(v32, v13);
        const __m512 v34 = _mm512_add_ps(v33, v18);
        const __m512 v35 = _mm512_add_ps(v34, v23);
        const __m512 v36 = _mm512_add_ps(v35, v28);
        _mm512_storeu_ps((float *)out, v36);
        const __m512 v37 = _mm512_fmadd_ps(K_0, v3, v0);
        const __m512 v38 = _mm512_fnmadd_ps(K_1, v3, v0);
        const __m512 v39 = _mm512_fmadd_ps(K_2, v3, v0);
        const __m512 v40 = _mm512_fnmadd_ps(K_3, v3, v0);
        const __m512 v41 = _mm512_fnmadd_ps(K_4, v3, v0);
        const __m512 v42 = _mm512_fmadd_ps(K_5, v3, v0);
        const __m512 v43 = _mm512_fmadd_ps(K_5, v8, v37);
        const __m512 v44 = _mm512_fmadd_ps(K_0, v8, v38);
        const __m512 v45 = _mm512_fnmadd_ps(K_1, v8, v39);
        const __m512 v46 = _mm512_fmadd_ps(K_2, v8, v40);
        const __m512 v47 = _mm512_fnmadd_ps(K_3, v8, v41);
        const __m512 v48 = _mm512_fnmadd_ps(K_4, v8, v42);
        const __m512 v49 = _mm512_fnmadd_ps(K_4, v13, v43);
        const __m512 v50 = _mm512_fmadd_ps(K_5, v13, v44);
        const __m512 v51 = _mm512_fmadd_ps(K_0, v13, v45);
        const __m512 v52 = _mm512_fnmadd_ps(K_1, v13, v46);
        const __m512 v53 = _mm512_fmadd_ps(K_2, v13, v47);
        const __m512 v54 = _mm512_fnmadd_ps(K_3, v13, v48);
        const __m512 v55 = _mm512_fnmadd_ps(K_3, v18, v49);
        const __m512 v56 = _mm512_fnmadd_ps(K_4, v18, v50);
        const __m512 v57 = _mm512_fmadd_ps(K_5, v18, v51);
        const __m512 v58 = _mm512_fmadd_ps(K_0, v18, v52);
        const __m512 v59 = _mm512_fnmadd_ps(K_1, v18, v53);
        const __m512 v60 = _mm512_fmadd_ps(K_2, v18, v54);
        const __m512 v61 = _mm512_fmadd_ps(K_2, v23, v55);
        const __m512 v62 = _mm512_fnmadd_ps(K_3, v23, v56);
        const __m512 v63 = _mm512_fnmadd_ps(K_4, v23, v57);
        const __m512 v64 = _mm512_fmadd_ps(K_5, v23, v58);
        const __m512 v65 = _mm512_fmadd_ps(K_0, v23, v59);
        const __m512 v66 = _mm512_fnmadd_ps(K_1, v23, v60);
        const __m512 v67 = _mm512_fnmadd_ps(K_1, v28, v61);
        const __m512 v68 = _mm512_fmadd_ps(K_2, v28, v62);
        const __m512 v69 = _mm512_fnmadd_ps(K_3, v28, v63);
        const __m512 v70 = _mm512_fnmadd_ps(K_4, v28, v64);
        const __m512 v71 = _mm512_fmadd_ps(K_5, v28, v65);
        const __m512 v72 = _mm512_fmadd_ps(K_0, v28, v66);
        const __m512 v73 = _mm512_mul_ps(J_6, v5);
        const __m512 v74 = _mm512_mul_ps(J_7, v5);
        const __m512 v75 = _mm512_mul_ps(J_8, v5);
        const __m512 v76 = _mm512_mul_ps(J_9, v5);
        const __m512 v77 = _mm512_mul_ps(J_10, v5);
        const __m512 v78 = _mm512_mul_ps(J_11, v5);
        const __m512 v79 = _mm512_fmadd_ps(J_12, v10, v73);
        const __m512 v80 = _mm512_fmadd_ps(J_6, v10, v74);
        const __m512 v81 = _mm512_fnmadd_ps(J_13, v10, v75);
        const __m512 v82 = _mm512_fnmadd_ps(J_14, v10, v76);
        const __m512 v83 = _mm512_fmadd_ps(J_9, v10, v77);
        const __m512 v84 = _mm512_fnmadd_ps(J_15, v10, v78);
        const __m512 v85 = _mm512_fmadd_ps(J_15, v15, v79);
        const __m512 v86 = _mm512_fmadd_ps(J_12, v15, v80);
        const __m512 v87 = _mm512_fmadd_ps(J_6, v15, v81);
        const __m512 v88 = _mm512_fnmadd_ps(J_13, v15, v82);
        const __m512 v89 = _mm512_fnmadd_ps(J_14, v15, v83);
        const __m512 v90 = _mm512_fmadd_ps(J_9, v15, v84);
        const __m512 v91 = _mm512_fnmadd_ps(J_9, v20, v85);
        const __m512 v92 = _mm512_fmadd_ps(J_15, v20, v86);
        const __m512 v93 = _mm512_fmadd_ps(J_12, v20, v87);
        const __m512 v94 = _mm512_fmadd_ps(J_6, v20, v88);
        const __m512 v95 = _mm512_fnmadd_ps(J_13, v20, v89);
        const __m512 v96 = _mm512_fnmadd_ps(J_14, v20, v90);
        const __m512 v97 = _mm512_fmadd_ps(J_14, v25, v91);
        const __m512 v98 = _mm512_fnmadd_ps(J_9, v25, v92);
        const __m512 v99 = _mm512_fmadd_ps(J_15, v25, v93);
        const __m512 v100 = _mm512_fmadd_ps(J_12, v25, v94);
        const __m512 v101 = _mm512_fmadd_ps(J_6, v25, v95);
        const __m512 v102 = _mm512_fnmadd_ps(J_13, v25, v96);
        const __m512 v103 = _mm512_fmadd_ps(J_13, v30, v97);
        const __m512 v104 = _mm512_fmadd_ps(J_14, v30, v98);
        const __m512 v105 = _mm512_fnmadd_ps(J_9, v30, v99);
        const __m512 v106 = _mm512_fmadd_ps(J_15, v30, v100);
        const __m512 v107 = _mm512_fmadd_ps(J_12, v30, v101);
        const __m512 v108 = _mm512_fmadd_ps(J_6, v30, v102);
        const __m512 v109 = _mm512_add_ps(v67, v103);
        const __m512 v110 = _mm512_sub_ps(v67, v103);
        _mm512_storeu_ps((float *)(out + S), v109);
        _mm512_storeu_ps((float *)out12, v110);
        const __m512 v111 = _mm512_add_ps(v68, v104);
        const __m512 v112 = _mm512_sub_ps(v68, v104);
        _mm512_storeu_ps((float *)(out4 + S3), v111);
        _mm512_storeu_ps((float *)(out4 + 2 * S), v112);
        const __m512 v113 = _mm512_add_ps(v69, v105);
        const __m512 v114 = _mm512_sub_ps(v69, v105);
        _mm512_storeu_ps((float *)(out8 + 2 * S), v113);
        _mm512_storeu_ps((float *)(out + S3), v114);
        const __m512 v115 = _mm512_add_ps(v70, v106);
        const __m512 v116 = _mm512_sub_ps(v70, v106);
        _mm512_storeu_ps((float *)(out4 + S), v115);
        _mm512_storeu_ps((float *)out8, v116);
        const __m512 v117 = _mm512_add_ps(v71, v107);
        const __m512 v118 = _mm512_sub_ps(v71, v107);
        _mm512_storeu_ps((float *)(out8 + S), v117);
        _mm512_storeu_ps((float *)out4, v118);
        const __m512 v119 = _mm512_add_ps(v72, v108);
        const __m512 v120 = _mm512_sub_ps(v72, v108);
        _mm512_storeu_ps((float *)(out8 + S3), v119);
        _mm512_storeu_ps((float *)(out + 2 * S), v120);
        z0 += 64; z += 64; z4 += 64; z8 += 64; z12 += 64; out += 64; out4 += 64; out8 += 64; out12 += 64;
    }
    if (tail) {
        const __m512 v1 = load_first((const float *)(z + L), tail);
        const __m512 v2 = load_first((const float *)z12, tail);
        const __m512 v3 = _mm512_add_ps(v1, v2);
        const __m512 v4 = _mm512_sub_ps(v1, v2);
        const __m512 v5 = SWAP(v4);
        const __m512 v6 = load_first((const float *)(z + 2 * L), tail);
        const __m512 v7 = load_first((const float *)(z8 + L3), tail);
        const __m512 v8 = _mm512_add_ps(v6, v7);
        const __m512 v9 = _mm512_sub_ps(v6, v7);
        const __m512 v10 = SWAP(v9);
        const __m512 v11 = load_first((const float *)z4, tail);
        const __m512 v12 = load_first((const float *)(z8 + L), tail);
        const __m512 v13 = _mm512_add_ps(v11, v12);
        const __m512 v14 = _mm512_sub_ps(v11, v12);
        const __m512 v15 = SWAP(v14);
        const __m512 v16 = load_first((const float *)z8, tail);
        const __m512 v17 = load_first((const float *)(z4 + L), tail);
        const __m512 v18 = _mm512_add_ps(v16, v17);
        const __m512 v19 = _mm512_sub_ps(v16, v17);
        const __m512 v20 = SWAP(v19);
        const __m512 v21 = load_first((const float *)(z + L3), tail);
        const __m512 v22 = load_first((const float *)(z8 + 2 * L), tail);
        const __m512 v23 = _mm512_add_ps(v21, v22);
        const __m512 v24 = _mm512_sub_ps(v21, v22);
        const __m512 v25 = SWAP(v24);
        const __m512 v26 = load_first((const float *)(z4 + 2 * L), tail);
        const __m512 v27 = load_first((const float *)(z4 + L3), tail);
        const __m512 v28 = _mm512_add_ps(v26, v27);
        const __m512 v29 = _mm512_sub_ps(v26, v27);
        const __m512 v30 = SWAP(v29);
        const __m512 v0 = load_first((const float *)z0, tail);
        const __m512 v31 = _mm512_add_ps(v0, v3);
        const __m512 v32 = _mm512_add_ps(v31, v8);
        const __m512 v33 = _mm512_add_ps(v32, v13);
        const __m512 v34 = _mm512_add_ps(v33, v18);
        const __m512 v35 = _mm512_add_ps(v34, v23);
        const __m512 v36 = _mm512_add_ps(v35, v28);
        store_first((float *)out, v36, tail);
        const __m512 v37 = _mm512_fmadd_ps(K_0, v3, v0);
        const __m512 v38 = _mm512_fnmadd_ps(K_1, v3, v0);
        const __m512 v39 = _mm512_fmadd_ps(K_2, v3, v0);
        const __m512 v40 = _mm512_fnmadd_ps(K_3, v3, v0);
        const __m512 v41 = _mm512_fnmadd_ps(K_4, v3, v0);
        const __m512 v42 = _mm512_fmadd_ps(K_5, v3, v0);
        const __m512 v43 = _mm512_fmadd_ps(K_5, v8, v37);
        const __m512 v44 = _mm512_fmadd_ps(K_0, v8, v38);
        const __m512 v45 = _mm512_fnmadd_ps(K_1, v8, v39);
        const __m512 v46 = _mm512_fmadd_ps(K_2, v8, v40);
        const __m512 v47 = _mm512_fnmadd_ps(K_3, v8, v41);
        const __m512 v48 = _mm512_fnmadd_ps(K_4, v8, v42);
        const __m512 v49 = _mm512_fnmadd_ps(K_4, v13, v43);
        const __m512 v50 = _mm512_fmadd_ps(K_5, v13, v44);
        const __m512 v51 = _mm512_fmadd_ps(K_0, v13, v45);
        const __m512 v52 = _mm512_fnmadd_ps(K_1, v13, v46);
        const __m512 v53 = _mm512_fmadd_ps(K_2, v13, v47);
        const __m512 v54 = _mm512_fnmadd_ps(K_3, v13, v48);
        const __m512 v55 = _mm512_fnmadd_ps(K_3, v18, v49);
        const __m512 v56 = _mm512_fnmadd_ps(K_4, v18, v50);
        const __m512 v57 = _mm512_fmadd_ps(K_5, v18, v51);
        const __m512 v58 = _mm512_fmadd_ps(K_0, v18, v52);
        const __m512 v59 = _mm512_fnmadd_ps(K_1, v18, v53);
        const __m512 v60 = _mm512_fmadd_ps(K_2, v18, v54);
        const __m512 v61 = _mm512_fmadd_ps(K_2, v23, v55);
        const __m512 v62 = _mm512_fnmadd_ps(K_3, v23, v56);
        const __m512 v63 = _mm512_fnmadd_ps(K_4, v23, v57);
        const __m512 v64 = _mm512_fmadd_ps(K_5, v23, v58);
        const __m512 v65 = _mm512_fmadd_ps(K_0, v23, v59);
        const __m512 v66 = _mm512_fnmadd_ps(K_1, v23, v60);
        const __m512 v67 = _mm512_fnmadd_ps(K_1, v28, v61);
        const __m512 v68 = _mm512_fmadd_ps(K_2, v28, v62);
        const __m512 v69 = _mm512_fnmadd_ps(K_3, v28, v63);
        const __m512 v70 = _mm512_fnmadd_ps(K_4, v28, v64);
        const __m512 v71 = _mm512_fmadd_ps(K_5, v28, v65);
        const __m512 v72 = _mm512_fmadd_ps(K_0, v28, v66);
        const __m512 v73 = _mm512_mul_ps(J_6, v5);
        const __m512 v74 = _mm512_mul_ps(J_7, v5);
        const __m512 v75 = _mm512_mul_ps(J_8, v5);
        const __m512 v76 = _mm512_mul_ps(J_9, v5);
        const __m512 v77 = _mm512_mul_ps(J_10, v5);
        const __m512 v78 = _mm512_mul_ps(J_11, v5);
        const __m512 v79 = _mm512_fmadd_ps(J_12, v10, v73);
        const __m512 v80 = _mm512_fmadd_ps(J_6, v10, v74);
        const __m512 v81 = _mm512_fnmadd_ps(J_13, v10, v75);
        const __m512 v82 = _mm512_fnmadd_ps(J_14, v10, v76);
        const __m512 v83 = _mm512_fmadd_ps(J_9, v10, v77);
        const __m512 v84 = _mm512_fnmadd_ps(J_15, v10, v78);
        const __m512 v85 = _mm512_fmadd_ps(J_15, v15, v79);
        const __m512 v86 = _mm512_fmadd_ps(J_12, v15, v80);
        const __m512 v87 = _mm512_fmadd_ps(J_6, v15, v81);
        const __m512 v88 = _mm512_fnmadd_ps(J_13, v15, v82);
        const __m512 v89 = _mm512_fnmadd_ps(J_14, v15, v83);
        const __m512 v90 = _mm512_fmadd_ps(J_9, v15, v84);
        const __m512 v91 = _mm512_fnmadd_ps(J_9, v20, v85);
        const __m512 v92 = _mm512_fmadd_ps(J_15, v20, v86);
        const __m512 v93 = _mm512_fmadd_ps(J_12, v20, v87);
        const __m512 v94 = _mm512_fmadd_ps(J_6, v20, v88);
        const __m512 v95 = _mm512_fnmadd_ps(J_13, v20, v89);
        const __m512 v96 = _mm512_fnmadd_ps(J_14, v20, v90);
        const __m512 v97 = _mm512_fmadd_ps(J_14, v25, v91);
        const __m512 v98 = _mm512_fnmadd_ps(J_9, v25, v92);
        const __m512 v99 = _mm512_fmadd_ps(J_15, v25, v93);
        const __m512 v100 = _mm512_fmadd_ps(J_12, v25, v94);
        const __m512 v101 = _mm512_fmadd_ps(J_6, v25, v95);
        const __m512 v102 = _mm512_fnmadd_ps(J_13, v25, v96);
        const __m512 v103 = _mm512_fmadd_ps(J_13, v30, v97);
        const __m512 v104 = _mm512_fmadd_ps(J_14, v30, v98);
        const __m512 v105 = _mm512_fnmadd_ps(J_9, v30, v99);
        const __m512 v106 = _mm512_fmadd_ps(J_15, v30, v100);
        const __m512 v107 = _mm512_fmadd_ps(J_12, v30, v101);
        const __m512 v108 = _mm512_fmadd_ps(J_6, v30, v102);
        const __m512 v109 = _mm512_add_ps(v67, v103);
        const __m512 v110 = _mm512_sub_ps(v67, v103);
        store_first((float *)(out + S), v109, tail);
        store_first((float *)out12, v110, tail);
        const __m512 v111 = _mm512_add_ps(v68, v104);
        const __m512 v112 = _mm512_sub_ps(v68, v104);
        store_first((float *)(out4 + S3), v111, tail);
        store_first((float *)(out4 + 2 * S), v112, tail);
        const __m512 v113 = _mm512_add_ps(v69, v105);
        const __m512 v114 = _mm512_sub_ps(v69, v105);
        store_first((float *)(out8 + 2 * S), v113, tail);
        store_first((float *)(out + S3), v114, tail);
        const __m512 v115 = _mm512_add_ps(v70, v106);
        const __m512 v116 = _mm512_sub_ps(v70, v106);
        store_first((float *)(out4 + S), v115, tail);
        store_first((float *)out8, v116, tail);
        const __m512 v117 = _mm512_add_ps(v71, v107);
        const __m512 v118 = _mm512_sub_ps(v71, v107);
        store_first((float *)(out8 + S), v117, tail);
        store_first((float *)out4, v118, tail);
        const __m512 v119 = _mm512_add_ps(v72, v108);
        const __m512 v120 = _mm512_sub_ps(v72, v108);
        store_first((float *)(out8 + S3), v119, tail);
        store_first((float *)(out + 2 * S), v120, tail);
    }
}
