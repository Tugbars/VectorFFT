/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix20_fcp_column_first_bwd_avx512_f32 - the first stage of FCP over the columns of a plane,
 * of radix 20.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   The backward DFTs of 20 rows, without twiddles: count columns, which are neighbours in the
 *   rows. Ls and OLs are the distances of the legs in the input and in the output, in complex
 *   values. The two may be one array where the distances are the same.
 *   from0 is the address of the first row where that row does not stand at from, before the
 *   others; else it is NULL.
 *   The transform is one of 4 x 5 points. The two numbers are coprime, so there are no twiddles
 *   between the two steps.
 *
 * Figures, one turn of the loop: 8 columns
 *   register width         512 bits (zmm): 16 floats in a register, 32 registers
 *   arithmetic             104: 58 add/sub, 0 mul, 46 fused multiply-add, 0 sign flips
 *   shuffles               13
 *   loads / stores         20 / 20
 *   values alive at once   21 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_fcp.exe --isa avx512_f32 --kernel radix20_fcp_column_first_bwd_avx512_f32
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
static const __m512 K_turn = { -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix20_fcp_column_first_bwd_avx512_f32(const float *from, const float *from0, float *to, float *no_to, const float *table, const float *no_table, size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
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
    const char *z16 = z + 16 * L;
    char *out4 = out + 4 * S;
    char *out8 = out + 8 * S;
    char *out12 = out + 12 * S;
    char *out16 = out + 16 * S;
    for (size_t i = count / 8; i; i--) {
        const __m512 v0 = _mm512_loadu_ps((const float *)z0);
        const __m512 v1 = _mm512_loadu_ps((const float *)(z8 + 2 * L));
        const __m512 v2 = _mm512_add_ps(v0, v1);
        const __m512 v3 = _mm512_sub_ps(v0, v1);
        const __m512 v4 = _mm512_loadu_ps((const float *)(z4 + L));
        const __m512 v5 = _mm512_loadu_ps((const float *)(z12 + L3));
        const __m512 v6 = _mm512_add_ps(v4, v5);
        const __m512 v7 = _mm512_sub_ps(v4, v5);
        const __m512 v8 = SWAP(v7);
        const __m512 v9 = _mm512_add_ps(v2, v6);
        const __m512 v10 = _mm512_sub_ps(v2, v6);
        const __m512 v11 = _mm512_fmadd_ps(K_turn, v8, v3);
        const __m512 v12 = _mm512_fnmadd_ps(K_turn, v8, v3);
        const __m512 v13 = _mm512_loadu_ps((const float *)z4);
        const __m512 v14 = _mm512_loadu_ps((const float *)(z12 + 2 * L));
        const __m512 v15 = _mm512_add_ps(v13, v14);
        const __m512 v16 = _mm512_sub_ps(v13, v14);
        const __m512 v17 = _mm512_loadu_ps((const float *)(z8 + L));
        const __m512 v18 = _mm512_loadu_ps((const float *)(z16 + L3));
        const __m512 v19 = _mm512_add_ps(v17, v18);
        const __m512 v20 = _mm512_sub_ps(v17, v18);
        const __m512 v21 = SWAP(v20);
        const __m512 v22 = _mm512_add_ps(v15, v19);
        const __m512 v23 = _mm512_sub_ps(v15, v19);
        const __m512 v24 = _mm512_fmadd_ps(K_turn, v21, v16);
        const __m512 v25 = _mm512_fnmadd_ps(K_turn, v21, v16);
        const __m512 v26 = _mm512_loadu_ps((const float *)z8);
        const __m512 v27 = _mm512_loadu_ps((const float *)(z16 + 2 * L));
        const __m512 v28 = _mm512_add_ps(v26, v27);
        const __m512 v29 = _mm512_sub_ps(v26, v27);
        const __m512 v30 = _mm512_loadu_ps((const float *)(z12 + L));
        const __m512 v31 = _mm512_loadu_ps((const float *)(z + L3));
        const __m512 v32 = _mm512_add_ps(v30, v31);
        const __m512 v33 = _mm512_sub_ps(v30, v31);
        const __m512 v34 = SWAP(v33);
        const __m512 v35 = _mm512_add_ps(v28, v32);
        const __m512 v36 = _mm512_sub_ps(v28, v32);
        const __m512 v37 = _mm512_fmadd_ps(K_turn, v34, v29);
        const __m512 v38 = _mm512_fnmadd_ps(K_turn, v34, v29);
        const __m512 v39 = _mm512_loadu_ps((const float *)z12);
        const __m512 v40 = _mm512_loadu_ps((const float *)(z + 2 * L));
        const __m512 v41 = _mm512_add_ps(v39, v40);
        const __m512 v42 = _mm512_sub_ps(v39, v40);
        const __m512 v43 = _mm512_loadu_ps((const float *)(z16 + L));
        const __m512 v44 = _mm512_loadu_ps((const float *)(z4 + L3));
        const __m512 v45 = _mm512_add_ps(v43, v44);
        const __m512 v46 = _mm512_sub_ps(v43, v44);
        const __m512 v47 = SWAP(v46);
        const __m512 v48 = _mm512_add_ps(v41, v45);
        const __m512 v49 = _mm512_sub_ps(v41, v45);
        const __m512 v50 = _mm512_fmadd_ps(K_turn, v47, v42);
        const __m512 v51 = _mm512_fnmadd_ps(K_turn, v47, v42);
        const __m512 v52 = _mm512_loadu_ps((const float *)z16);
        const __m512 v53 = _mm512_loadu_ps((const float *)(z4 + 2 * L));
        const __m512 v54 = _mm512_add_ps(v52, v53);
        const __m512 v55 = _mm512_sub_ps(v52, v53);
        const __m512 v56 = _mm512_loadu_ps((const float *)(z + L));
        const __m512 v57 = _mm512_loadu_ps((const float *)(z8 + L3));
        const __m512 v58 = _mm512_add_ps(v56, v57);
        const __m512 v59 = _mm512_sub_ps(v56, v57);
        const __m512 v60 = SWAP(v59);
        const __m512 v61 = _mm512_add_ps(v54, v58);
        const __m512 v62 = _mm512_sub_ps(v54, v58);
        const __m512 v63 = _mm512_fmadd_ps(K_turn, v60, v55);
        const __m512 v64 = _mm512_fnmadd_ps(K_turn, v60, v55);
        const __m512 v65 = _mm512_add_ps(v22, v61);
        const __m512 v66 = _mm512_sub_ps(v22, v61);
        const __m512 v67 = SWAP(v66);
        const __m512 v68 = _mm512_add_ps(v35, v48);
        const __m512 v69 = _mm512_sub_ps(v35, v48);
        const __m512 v70 = SWAP(v69);
        const __m512 v71 = _mm512_add_ps(v65, v68);
        const __m512 v72 = _mm512_sub_ps(v65, v68);
        const __m512 v73 = _mm512_add_ps(v9, v71);
        _mm512_storeu_ps((float *)out, v73);
        const __m512 v74 = _mm512_fnmadd_ps(K_quarter, v71, v9);
        const __m512 v75 = _mm512_fmadd_ps(K_root_5, v72, v74);
        const __m512 v76 = _mm512_fnmadd_ps(K_root_5, v72, v74);
        const __m512 v77 = _mm512_fmadd_ps(K_ratio_5, v70, v67);
        const __m512 v78 = _mm512_fmsub_ps(K_ratio_5, v67, v70);
        const __m512 v79 = _mm512_fmadd_ps(K_sin_5, v77, v75);
        const __m512 v80 = _mm512_fnmadd_ps(K_sin_5, v77, v75);
        _mm512_storeu_ps((float *)out16, v79);
        _mm512_storeu_ps((float *)out4, v80);
        const __m512 v81 = _mm512_fmadd_ps(K_sin_5, v78, v76);
        const __m512 v82 = _mm512_fnmadd_ps(K_sin_5, v78, v76);
        _mm512_storeu_ps((float *)out12, v81);
        _mm512_storeu_ps((float *)out8, v82);
        const __m512 v83 = _mm512_add_ps(v24, v63);
        const __m512 v84 = _mm512_sub_ps(v24, v63);
        const __m512 v85 = SWAP(v84);
        const __m512 v86 = _mm512_add_ps(v37, v50);
        const __m512 v87 = _mm512_sub_ps(v37, v50);
        const __m512 v88 = SWAP(v87);
        const __m512 v89 = _mm512_add_ps(v83, v86);
        const __m512 v90 = _mm512_sub_ps(v83, v86);
        const __m512 v91 = _mm512_add_ps(v11, v89);
        _mm512_storeu_ps((float *)(out4 + S), v91);
        const __m512 v92 = _mm512_fnmadd_ps(K_quarter, v89, v11);
        const __m512 v93 = _mm512_fmadd_ps(K_root_5, v90, v92);
        const __m512 v94 = _mm512_fnmadd_ps(K_root_5, v90, v92);
        const __m512 v95 = _mm512_fmadd_ps(K_ratio_5, v88, v85);
        const __m512 v96 = _mm512_fmsub_ps(K_ratio_5, v85, v88);
        const __m512 v97 = _mm512_fmadd_ps(K_sin_5, v95, v93);
        const __m512 v98 = _mm512_fnmadd_ps(K_sin_5, v95, v93);
        _mm512_storeu_ps((float *)(out + S), v97);
        _mm512_storeu_ps((float *)(out8 + S), v98);
        const __m512 v99 = _mm512_fmadd_ps(K_sin_5, v96, v94);
        const __m512 v100 = _mm512_fnmadd_ps(K_sin_5, v96, v94);
        _mm512_storeu_ps((float *)(out16 + S), v99);
        _mm512_storeu_ps((float *)(out12 + S), v100);
        const __m512 v101 = _mm512_add_ps(v23, v62);
        const __m512 v102 = _mm512_sub_ps(v23, v62);
        const __m512 v103 = SWAP(v102);
        const __m512 v104 = _mm512_add_ps(v36, v49);
        const __m512 v105 = _mm512_sub_ps(v36, v49);
        const __m512 v106 = SWAP(v105);
        const __m512 v107 = _mm512_add_ps(v101, v104);
        const __m512 v108 = _mm512_sub_ps(v101, v104);
        const __m512 v109 = _mm512_add_ps(v10, v107);
        _mm512_storeu_ps((float *)(out8 + 2 * S), v109);
        const __m512 v110 = _mm512_fnmadd_ps(K_quarter, v107, v10);
        const __m512 v111 = _mm512_fmadd_ps(K_root_5, v108, v110);
        const __m512 v112 = _mm512_fnmadd_ps(K_root_5, v108, v110);
        const __m512 v113 = _mm512_fmadd_ps(K_ratio_5, v106, v103);
        const __m512 v114 = _mm512_fmsub_ps(K_ratio_5, v103, v106);
        const __m512 v115 = _mm512_fmadd_ps(K_sin_5, v113, v111);
        const __m512 v116 = _mm512_fnmadd_ps(K_sin_5, v113, v111);
        _mm512_storeu_ps((float *)(out4 + 2 * S), v115);
        _mm512_storeu_ps((float *)(out12 + 2 * S), v116);
        const __m512 v117 = _mm512_fmadd_ps(K_sin_5, v114, v112);
        const __m512 v118 = _mm512_fnmadd_ps(K_sin_5, v114, v112);
        _mm512_storeu_ps((float *)(out + 2 * S), v117);
        _mm512_storeu_ps((float *)(out16 + 2 * S), v118);
        const __m512 v119 = _mm512_add_ps(v25, v64);
        const __m512 v120 = _mm512_sub_ps(v25, v64);
        const __m512 v121 = SWAP(v120);
        const __m512 v122 = _mm512_add_ps(v38, v51);
        const __m512 v123 = _mm512_sub_ps(v38, v51);
        const __m512 v124 = SWAP(v123);
        const __m512 v125 = _mm512_add_ps(v119, v122);
        const __m512 v126 = _mm512_sub_ps(v119, v122);
        const __m512 v127 = _mm512_add_ps(v12, v125);
        _mm512_storeu_ps((float *)(out12 + S3), v127);
        const __m512 v128 = _mm512_fnmadd_ps(K_quarter, v125, v12);
        const __m512 v129 = _mm512_fmadd_ps(K_root_5, v126, v128);
        const __m512 v130 = _mm512_fnmadd_ps(K_root_5, v126, v128);
        const __m512 v131 = _mm512_fmadd_ps(K_ratio_5, v124, v121);
        const __m512 v132 = _mm512_fmsub_ps(K_ratio_5, v121, v124);
        const __m512 v133 = _mm512_fmadd_ps(K_sin_5, v131, v129);
        const __m512 v134 = _mm512_fnmadd_ps(K_sin_5, v131, v129);
        _mm512_storeu_ps((float *)(out8 + S3), v133);
        _mm512_storeu_ps((float *)(out16 + S3), v134);
        const __m512 v135 = _mm512_fmadd_ps(K_sin_5, v132, v130);
        const __m512 v136 = _mm512_fnmadd_ps(K_sin_5, v132, v130);
        _mm512_storeu_ps((float *)(out4 + S3), v135);
        _mm512_storeu_ps((float *)(out + S3), v136);
        z0 += 64; z += 64; z4 += 64; z8 += 64; z12 += 64; z16 += 64; out += 64; out4 += 64; out8 += 64; out12 += 64; out16 += 64;
    }
    if (tail) {
        const __m512 v0 = load_first((const float *)z0, tail);
        const __m512 v1 = load_first((const float *)(z8 + 2 * L), tail);
        const __m512 v2 = _mm512_add_ps(v0, v1);
        const __m512 v3 = _mm512_sub_ps(v0, v1);
        const __m512 v4 = load_first((const float *)(z4 + L), tail);
        const __m512 v5 = load_first((const float *)(z12 + L3), tail);
        const __m512 v6 = _mm512_add_ps(v4, v5);
        const __m512 v7 = _mm512_sub_ps(v4, v5);
        const __m512 v8 = SWAP(v7);
        const __m512 v9 = _mm512_add_ps(v2, v6);
        const __m512 v10 = _mm512_sub_ps(v2, v6);
        const __m512 v11 = _mm512_fmadd_ps(K_turn, v8, v3);
        const __m512 v12 = _mm512_fnmadd_ps(K_turn, v8, v3);
        const __m512 v13 = load_first((const float *)z4, tail);
        const __m512 v14 = load_first((const float *)(z12 + 2 * L), tail);
        const __m512 v15 = _mm512_add_ps(v13, v14);
        const __m512 v16 = _mm512_sub_ps(v13, v14);
        const __m512 v17 = load_first((const float *)(z8 + L), tail);
        const __m512 v18 = load_first((const float *)(z16 + L3), tail);
        const __m512 v19 = _mm512_add_ps(v17, v18);
        const __m512 v20 = _mm512_sub_ps(v17, v18);
        const __m512 v21 = SWAP(v20);
        const __m512 v22 = _mm512_add_ps(v15, v19);
        const __m512 v23 = _mm512_sub_ps(v15, v19);
        const __m512 v24 = _mm512_fmadd_ps(K_turn, v21, v16);
        const __m512 v25 = _mm512_fnmadd_ps(K_turn, v21, v16);
        const __m512 v26 = load_first((const float *)z8, tail);
        const __m512 v27 = load_first((const float *)(z16 + 2 * L), tail);
        const __m512 v28 = _mm512_add_ps(v26, v27);
        const __m512 v29 = _mm512_sub_ps(v26, v27);
        const __m512 v30 = load_first((const float *)(z12 + L), tail);
        const __m512 v31 = load_first((const float *)(z + L3), tail);
        const __m512 v32 = _mm512_add_ps(v30, v31);
        const __m512 v33 = _mm512_sub_ps(v30, v31);
        const __m512 v34 = SWAP(v33);
        const __m512 v35 = _mm512_add_ps(v28, v32);
        const __m512 v36 = _mm512_sub_ps(v28, v32);
        const __m512 v37 = _mm512_fmadd_ps(K_turn, v34, v29);
        const __m512 v38 = _mm512_fnmadd_ps(K_turn, v34, v29);
        const __m512 v39 = load_first((const float *)z12, tail);
        const __m512 v40 = load_first((const float *)(z + 2 * L), tail);
        const __m512 v41 = _mm512_add_ps(v39, v40);
        const __m512 v42 = _mm512_sub_ps(v39, v40);
        const __m512 v43 = load_first((const float *)(z16 + L), tail);
        const __m512 v44 = load_first((const float *)(z4 + L3), tail);
        const __m512 v45 = _mm512_add_ps(v43, v44);
        const __m512 v46 = _mm512_sub_ps(v43, v44);
        const __m512 v47 = SWAP(v46);
        const __m512 v48 = _mm512_add_ps(v41, v45);
        const __m512 v49 = _mm512_sub_ps(v41, v45);
        const __m512 v50 = _mm512_fmadd_ps(K_turn, v47, v42);
        const __m512 v51 = _mm512_fnmadd_ps(K_turn, v47, v42);
        const __m512 v52 = load_first((const float *)z16, tail);
        const __m512 v53 = load_first((const float *)(z4 + 2 * L), tail);
        const __m512 v54 = _mm512_add_ps(v52, v53);
        const __m512 v55 = _mm512_sub_ps(v52, v53);
        const __m512 v56 = load_first((const float *)(z + L), tail);
        const __m512 v57 = load_first((const float *)(z8 + L3), tail);
        const __m512 v58 = _mm512_add_ps(v56, v57);
        const __m512 v59 = _mm512_sub_ps(v56, v57);
        const __m512 v60 = SWAP(v59);
        const __m512 v61 = _mm512_add_ps(v54, v58);
        const __m512 v62 = _mm512_sub_ps(v54, v58);
        const __m512 v63 = _mm512_fmadd_ps(K_turn, v60, v55);
        const __m512 v64 = _mm512_fnmadd_ps(K_turn, v60, v55);
        const __m512 v65 = _mm512_add_ps(v22, v61);
        const __m512 v66 = _mm512_sub_ps(v22, v61);
        const __m512 v67 = SWAP(v66);
        const __m512 v68 = _mm512_add_ps(v35, v48);
        const __m512 v69 = _mm512_sub_ps(v35, v48);
        const __m512 v70 = SWAP(v69);
        const __m512 v71 = _mm512_add_ps(v65, v68);
        const __m512 v72 = _mm512_sub_ps(v65, v68);
        const __m512 v73 = _mm512_add_ps(v9, v71);
        store_first((float *)out, v73, tail);
        const __m512 v74 = _mm512_fnmadd_ps(K_quarter, v71, v9);
        const __m512 v75 = _mm512_fmadd_ps(K_root_5, v72, v74);
        const __m512 v76 = _mm512_fnmadd_ps(K_root_5, v72, v74);
        const __m512 v77 = _mm512_fmadd_ps(K_ratio_5, v70, v67);
        const __m512 v78 = _mm512_fmsub_ps(K_ratio_5, v67, v70);
        const __m512 v79 = _mm512_fmadd_ps(K_sin_5, v77, v75);
        const __m512 v80 = _mm512_fnmadd_ps(K_sin_5, v77, v75);
        store_first((float *)out16, v79, tail);
        store_first((float *)out4, v80, tail);
        const __m512 v81 = _mm512_fmadd_ps(K_sin_5, v78, v76);
        const __m512 v82 = _mm512_fnmadd_ps(K_sin_5, v78, v76);
        store_first((float *)out12, v81, tail);
        store_first((float *)out8, v82, tail);
        const __m512 v83 = _mm512_add_ps(v24, v63);
        const __m512 v84 = _mm512_sub_ps(v24, v63);
        const __m512 v85 = SWAP(v84);
        const __m512 v86 = _mm512_add_ps(v37, v50);
        const __m512 v87 = _mm512_sub_ps(v37, v50);
        const __m512 v88 = SWAP(v87);
        const __m512 v89 = _mm512_add_ps(v83, v86);
        const __m512 v90 = _mm512_sub_ps(v83, v86);
        const __m512 v91 = _mm512_add_ps(v11, v89);
        store_first((float *)(out4 + S), v91, tail);
        const __m512 v92 = _mm512_fnmadd_ps(K_quarter, v89, v11);
        const __m512 v93 = _mm512_fmadd_ps(K_root_5, v90, v92);
        const __m512 v94 = _mm512_fnmadd_ps(K_root_5, v90, v92);
        const __m512 v95 = _mm512_fmadd_ps(K_ratio_5, v88, v85);
        const __m512 v96 = _mm512_fmsub_ps(K_ratio_5, v85, v88);
        const __m512 v97 = _mm512_fmadd_ps(K_sin_5, v95, v93);
        const __m512 v98 = _mm512_fnmadd_ps(K_sin_5, v95, v93);
        store_first((float *)(out + S), v97, tail);
        store_first((float *)(out8 + S), v98, tail);
        const __m512 v99 = _mm512_fmadd_ps(K_sin_5, v96, v94);
        const __m512 v100 = _mm512_fnmadd_ps(K_sin_5, v96, v94);
        store_first((float *)(out16 + S), v99, tail);
        store_first((float *)(out12 + S), v100, tail);
        const __m512 v101 = _mm512_add_ps(v23, v62);
        const __m512 v102 = _mm512_sub_ps(v23, v62);
        const __m512 v103 = SWAP(v102);
        const __m512 v104 = _mm512_add_ps(v36, v49);
        const __m512 v105 = _mm512_sub_ps(v36, v49);
        const __m512 v106 = SWAP(v105);
        const __m512 v107 = _mm512_add_ps(v101, v104);
        const __m512 v108 = _mm512_sub_ps(v101, v104);
        const __m512 v109 = _mm512_add_ps(v10, v107);
        store_first((float *)(out8 + 2 * S), v109, tail);
        const __m512 v110 = _mm512_fnmadd_ps(K_quarter, v107, v10);
        const __m512 v111 = _mm512_fmadd_ps(K_root_5, v108, v110);
        const __m512 v112 = _mm512_fnmadd_ps(K_root_5, v108, v110);
        const __m512 v113 = _mm512_fmadd_ps(K_ratio_5, v106, v103);
        const __m512 v114 = _mm512_fmsub_ps(K_ratio_5, v103, v106);
        const __m512 v115 = _mm512_fmadd_ps(K_sin_5, v113, v111);
        const __m512 v116 = _mm512_fnmadd_ps(K_sin_5, v113, v111);
        store_first((float *)(out4 + 2 * S), v115, tail);
        store_first((float *)(out12 + 2 * S), v116, tail);
        const __m512 v117 = _mm512_fmadd_ps(K_sin_5, v114, v112);
        const __m512 v118 = _mm512_fnmadd_ps(K_sin_5, v114, v112);
        store_first((float *)(out + 2 * S), v117, tail);
        store_first((float *)(out16 + 2 * S), v118, tail);
        const __m512 v119 = _mm512_add_ps(v25, v64);
        const __m512 v120 = _mm512_sub_ps(v25, v64);
        const __m512 v121 = SWAP(v120);
        const __m512 v122 = _mm512_add_ps(v38, v51);
        const __m512 v123 = _mm512_sub_ps(v38, v51);
        const __m512 v124 = SWAP(v123);
        const __m512 v125 = _mm512_add_ps(v119, v122);
        const __m512 v126 = _mm512_sub_ps(v119, v122);
        const __m512 v127 = _mm512_add_ps(v12, v125);
        store_first((float *)(out12 + S3), v127, tail);
        const __m512 v128 = _mm512_fnmadd_ps(K_quarter, v125, v12);
        const __m512 v129 = _mm512_fmadd_ps(K_root_5, v126, v128);
        const __m512 v130 = _mm512_fnmadd_ps(K_root_5, v126, v128);
        const __m512 v131 = _mm512_fmadd_ps(K_ratio_5, v124, v121);
        const __m512 v132 = _mm512_fmsub_ps(K_ratio_5, v121, v124);
        const __m512 v133 = _mm512_fmadd_ps(K_sin_5, v131, v129);
        const __m512 v134 = _mm512_fnmadd_ps(K_sin_5, v131, v129);
        store_first((float *)(out8 + S3), v133, tail);
        store_first((float *)(out16 + S3), v134, tail);
        const __m512 v135 = _mm512_fmadd_ps(K_sin_5, v132, v130);
        const __m512 v136 = _mm512_fnmadd_ps(K_sin_5, v132, v130);
        store_first((float *)(out4 + S3), v135, tail);
        store_first((float *)(out + S3), v136, tail);
    }
}
