/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix24_fcp_column_first_bwd_avx2_f32 - the first stage of FCP over the columns of a plane, of
 * radix 24.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   The backward DFTs of 24 rows, without twiddles: count columns, which are neighbours in the
 *   rows. Ls and OLs are the distances of the legs in the input and in the output, in complex
 *   values. The two may be one array where the distances are the same.
 *   from0 is the address of the first row where that row does not stand at from, before the
 *   others; else it is NULL.
 *   The transform is one of 8 x 3 points. The two numbers are coprime, so there are no twiddles
 *   between the two steps.
 *
 * Figures, one turn of the loop: 4 columns
 *   register width         256 bits (ymm): 8 floats in a register, 16 registers
 *   arithmetic             126: 72 add/sub, 0 mul, 54 fused multiply-add, 0 sign flips
 *   shuffles               17
 *   loads / stores         24 / 24
 *   values alive at once   25 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_fcp.exe --isa avx2_f32 --kernel radix24_fcp_column_first_bwd_avx2_f32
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
static const __m256 K_sqrt_half = { 0.70710678f, 0.70710678f, 0.70710678f, 0.70710678f, 0.70710678f, 0.70710678f, 0.70710678f, 0.70710678f };
static const __m256 K_turn = { -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f };

void radix24_fcp_column_first_bwd_avx2_f32(const float *from, const float *from0, float *to, float *no_to, const float *table, const float *no_table, size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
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
    const char *z12 = z + 12 * L;
    const char *z16 = z + 16 * L;
    const char *z20 = z + 20 * L;
    char *out4 = out + 4 * S;
    char *out8 = out + 8 * S;
    char *out12 = out + 12 * S;
    char *out16 = out + 16 * S;
    char *out20 = out + 20 * S;
    for (size_t i = count / 4; i; i--) {
        const __m256 v0 = _mm256_loadu_ps((const float *)z0);
        const __m256 v1 = _mm256_loadu_ps((const float *)z12);
        const __m256 v2 = _mm256_add_ps(v0, v1);
        const __m256 v3 = _mm256_sub_ps(v0, v1);
        const __m256 v4 = _mm256_loadu_ps((const float *)(z4 + 2 * L));
        const __m256 v5 = _mm256_loadu_ps((const float *)(z16 + 2 * L));
        const __m256 v6 = _mm256_add_ps(v4, v5);
        const __m256 v7 = _mm256_sub_ps(v4, v5);
        const __m256 v8 = SWAP(v7);
        const __m256 v9 = _mm256_add_ps(v2, v6);
        const __m256 v10 = _mm256_sub_ps(v2, v6);
        const __m256 v11 = _mm256_fmadd_ps(K_turn, v8, v3);
        const __m256 v12 = _mm256_fnmadd_ps(K_turn, v8, v3);
        const __m256 v13 = _mm256_loadu_ps((const float *)(z + L3));
        const __m256 v14 = _mm256_loadu_ps((const float *)(z20 + L));
        const __m256 v15 = _mm256_add_ps(v13, v14);
        const __m256 v16 = _mm256_sub_ps(v13, v14);
        const __m256 v17 = SWAP(v16);
        const __m256 v18 = _mm256_loadu_ps((const float *)(z8 + L));
        const __m256 v19 = _mm256_loadu_ps((const float *)(z12 + L3));
        const __m256 v20 = _mm256_add_ps(v18, v19);
        const __m256 v21 = _mm256_sub_ps(v18, v19);
        const __m256 v22 = SWAP(v21);
        const __m256 v23 = _mm256_add_ps(v15, v20);
        const __m256 v24 = _mm256_sub_ps(v15, v20);
        const __m256 v25 = _mm256_sub_ps(v17, v22);
        const __m256 v26 = _mm256_add_ps(v17, v22);
        const __m256 v27 = _mm256_add_ps(v9, v23);
        const __m256 v28 = _mm256_sub_ps(v9, v23);
        const __m256 v29 = _mm256_fmadd_ps(K_turn, v25, v10);
        const __m256 v30 = _mm256_fnmadd_ps(K_turn, v25, v10);
        const __m256 v31 = _mm256_fmadd_ps(K_turn, v26, v24);
        const __m256 v32 = _mm256_fnmadd_ps(K_turn, v26, v24);
        const __m256 v33 = _mm256_fnmadd_ps(K_sqrt_half, v31, v11);
        const __m256 v34 = _mm256_fmadd_ps(K_sqrt_half, v31, v11);
        const __m256 v35 = _mm256_fnmadd_ps(K_sqrt_half, v32, v12);
        const __m256 v36 = _mm256_fmadd_ps(K_sqrt_half, v32, v12);
        const __m256 v37 = _mm256_loadu_ps((const float *)z8);
        const __m256 v38 = _mm256_loadu_ps((const float *)z20);
        const __m256 v39 = _mm256_add_ps(v37, v38);
        const __m256 v40 = _mm256_sub_ps(v37, v38);
        const __m256 v41 = _mm256_loadu_ps((const float *)(z12 + 2 * L));
        const __m256 v42 = _mm256_loadu_ps((const float *)(z + 2 * L));
        const __m256 v43 = _mm256_add_ps(v41, v42);
        const __m256 v44 = _mm256_sub_ps(v41, v42);
        const __m256 v45 = SWAP(v44);
        const __m256 v46 = _mm256_add_ps(v39, v43);
        const __m256 v47 = _mm256_sub_ps(v39, v43);
        const __m256 v48 = _mm256_fmadd_ps(K_turn, v45, v40);
        const __m256 v49 = _mm256_fnmadd_ps(K_turn, v45, v40);
        const __m256 v50 = _mm256_loadu_ps((const float *)(z8 + L3));
        const __m256 v51 = _mm256_loadu_ps((const float *)(z4 + L));
        const __m256 v52 = _mm256_add_ps(v50, v51);
        const __m256 v53 = _mm256_sub_ps(v50, v51);
        const __m256 v54 = SWAP(v53);
        const __m256 v55 = _mm256_loadu_ps((const float *)(z16 + L));
        const __m256 v56 = _mm256_loadu_ps((const float *)(z20 + L3));
        const __m256 v57 = _mm256_add_ps(v55, v56);
        const __m256 v58 = _mm256_sub_ps(v55, v56);
        const __m256 v59 = SWAP(v58);
        const __m256 v60 = _mm256_add_ps(v52, v57);
        const __m256 v61 = _mm256_sub_ps(v52, v57);
        const __m256 v62 = _mm256_sub_ps(v54, v59);
        const __m256 v63 = _mm256_add_ps(v54, v59);
        const __m256 v64 = _mm256_add_ps(v46, v60);
        const __m256 v65 = _mm256_sub_ps(v46, v60);
        const __m256 v66 = _mm256_fmadd_ps(K_turn, v62, v47);
        const __m256 v67 = _mm256_fnmadd_ps(K_turn, v62, v47);
        const __m256 v68 = _mm256_fmadd_ps(K_turn, v63, v61);
        const __m256 v69 = _mm256_fnmadd_ps(K_turn, v63, v61);
        const __m256 v70 = _mm256_fnmadd_ps(K_sqrt_half, v68, v48);
        const __m256 v71 = _mm256_fmadd_ps(K_sqrt_half, v68, v48);
        const __m256 v72 = _mm256_fnmadd_ps(K_sqrt_half, v69, v49);
        const __m256 v73 = _mm256_fmadd_ps(K_sqrt_half, v69, v49);
        const __m256 v74 = _mm256_loadu_ps((const float *)z16);
        const __m256 v75 = _mm256_loadu_ps((const float *)z4);
        const __m256 v76 = _mm256_add_ps(v74, v75);
        const __m256 v77 = _mm256_sub_ps(v74, v75);
        const __m256 v78 = _mm256_loadu_ps((const float *)(z20 + 2 * L));
        const __m256 v79 = _mm256_loadu_ps((const float *)(z8 + 2 * L));
        const __m256 v80 = _mm256_add_ps(v78, v79);
        const __m256 v81 = _mm256_sub_ps(v78, v79);
        const __m256 v82 = SWAP(v81);
        const __m256 v83 = _mm256_add_ps(v76, v80);
        const __m256 v84 = _mm256_sub_ps(v76, v80);
        const __m256 v85 = _mm256_fmadd_ps(K_turn, v82, v77);
        const __m256 v86 = _mm256_fnmadd_ps(K_turn, v82, v77);
        const __m256 v87 = _mm256_loadu_ps((const float *)(z16 + L3));
        const __m256 v88 = _mm256_loadu_ps((const float *)(z12 + L));
        const __m256 v89 = _mm256_add_ps(v87, v88);
        const __m256 v90 = _mm256_sub_ps(v87, v88);
        const __m256 v91 = SWAP(v90);
        const __m256 v92 = _mm256_loadu_ps((const float *)(z + L));
        const __m256 v93 = _mm256_loadu_ps((const float *)(z4 + L3));
        const __m256 v94 = _mm256_add_ps(v92, v93);
        const __m256 v95 = _mm256_sub_ps(v92, v93);
        const __m256 v96 = SWAP(v95);
        const __m256 v97 = _mm256_add_ps(v89, v94);
        const __m256 v98 = _mm256_sub_ps(v89, v94);
        const __m256 v99 = _mm256_sub_ps(v91, v96);
        const __m256 v100 = _mm256_add_ps(v91, v96);
        const __m256 v101 = _mm256_add_ps(v83, v97);
        const __m256 v102 = _mm256_sub_ps(v83, v97);
        const __m256 v103 = _mm256_fmadd_ps(K_turn, v99, v84);
        const __m256 v104 = _mm256_fnmadd_ps(K_turn, v99, v84);
        const __m256 v105 = _mm256_fmadd_ps(K_turn, v100, v98);
        const __m256 v106 = _mm256_fnmadd_ps(K_turn, v100, v98);
        const __m256 v107 = _mm256_fnmadd_ps(K_sqrt_half, v105, v85);
        const __m256 v108 = _mm256_fmadd_ps(K_sqrt_half, v105, v85);
        const __m256 v109 = _mm256_fnmadd_ps(K_sqrt_half, v106, v86);
        const __m256 v110 = _mm256_fmadd_ps(K_sqrt_half, v106, v86);
        const __m256 v111 = _mm256_add_ps(v64, v101);
        const __m256 v112 = _mm256_sub_ps(v64, v101);
        const __m256 v113 = SWAP(v112);
        const __m256 v114 = _mm256_add_ps(v27, v111);
        _mm256_storeu_ps((float *)out, v114);
        const __m256 v115 = _mm256_fnmadd_ps(K_half, v111, v27);
        const __m256 v116 = _mm256_fmadd_ps(K_sin_3, v113, v115);
        const __m256 v117 = _mm256_fnmadd_ps(K_sin_3, v113, v115);
        _mm256_storeu_ps((float *)out16, v116);
        _mm256_storeu_ps((float *)out8, v117);
        const __m256 v118 = _mm256_add_ps(v71, v108);
        const __m256 v119 = _mm256_sub_ps(v71, v108);
        const __m256 v120 = SWAP(v119);
        const __m256 v121 = _mm256_add_ps(v34, v118);
        _mm256_storeu_ps((float *)(out8 + S), v121);
        const __m256 v122 = _mm256_fnmadd_ps(K_half, v118, v34);
        const __m256 v123 = _mm256_fmadd_ps(K_sin_3, v120, v122);
        const __m256 v124 = _mm256_fnmadd_ps(K_sin_3, v120, v122);
        _mm256_storeu_ps((float *)(out + S), v123);
        _mm256_storeu_ps((float *)(out16 + S), v124);
        const __m256 v125 = _mm256_add_ps(v66, v103);
        const __m256 v126 = _mm256_sub_ps(v66, v103);
        const __m256 v127 = SWAP(v126);
        const __m256 v128 = _mm256_add_ps(v29, v125);
        _mm256_storeu_ps((float *)(out16 + 2 * S), v128);
        const __m256 v129 = _mm256_fnmadd_ps(K_half, v125, v29);
        const __m256 v130 = _mm256_fmadd_ps(K_sin_3, v127, v129);
        const __m256 v131 = _mm256_fnmadd_ps(K_sin_3, v127, v129);
        _mm256_storeu_ps((float *)(out8 + 2 * S), v130);
        _mm256_storeu_ps((float *)(out + 2 * S), v131);
        const __m256 v132 = _mm256_add_ps(v72, v109);
        const __m256 v133 = _mm256_sub_ps(v72, v109);
        const __m256 v134 = SWAP(v133);
        const __m256 v135 = _mm256_add_ps(v35, v132);
        _mm256_storeu_ps((float *)(out + S3), v135);
        const __m256 v136 = _mm256_fnmadd_ps(K_half, v132, v35);
        const __m256 v137 = _mm256_fmadd_ps(K_sin_3, v134, v136);
        const __m256 v138 = _mm256_fnmadd_ps(K_sin_3, v134, v136);
        _mm256_storeu_ps((float *)(out16 + S3), v137);
        _mm256_storeu_ps((float *)(out8 + S3), v138);
        const __m256 v139 = _mm256_add_ps(v65, v102);
        const __m256 v140 = _mm256_sub_ps(v65, v102);
        const __m256 v141 = SWAP(v140);
        const __m256 v142 = _mm256_add_ps(v28, v139);
        _mm256_storeu_ps((float *)out12, v142);
        const __m256 v143 = _mm256_fnmadd_ps(K_half, v139, v28);
        const __m256 v144 = _mm256_fmadd_ps(K_sin_3, v141, v143);
        const __m256 v145 = _mm256_fnmadd_ps(K_sin_3, v141, v143);
        _mm256_storeu_ps((float *)out4, v144);
        _mm256_storeu_ps((float *)out20, v145);
        const __m256 v146 = _mm256_add_ps(v70, v107);
        const __m256 v147 = _mm256_sub_ps(v70, v107);
        const __m256 v148 = SWAP(v147);
        const __m256 v149 = _mm256_add_ps(v33, v146);
        _mm256_storeu_ps((float *)(out20 + S), v149);
        const __m256 v150 = _mm256_fnmadd_ps(K_half, v146, v33);
        const __m256 v151 = _mm256_fmadd_ps(K_sin_3, v148, v150);
        const __m256 v152 = _mm256_fnmadd_ps(K_sin_3, v148, v150);
        _mm256_storeu_ps((float *)(out12 + S), v151);
        _mm256_storeu_ps((float *)(out4 + S), v152);
        const __m256 v153 = _mm256_add_ps(v67, v104);
        const __m256 v154 = _mm256_sub_ps(v67, v104);
        const __m256 v155 = SWAP(v154);
        const __m256 v156 = _mm256_add_ps(v30, v153);
        _mm256_storeu_ps((float *)(out4 + 2 * S), v156);
        const __m256 v157 = _mm256_fnmadd_ps(K_half, v153, v30);
        const __m256 v158 = _mm256_fmadd_ps(K_sin_3, v155, v157);
        const __m256 v159 = _mm256_fnmadd_ps(K_sin_3, v155, v157);
        _mm256_storeu_ps((float *)(out20 + 2 * S), v158);
        _mm256_storeu_ps((float *)(out12 + 2 * S), v159);
        const __m256 v160 = _mm256_add_ps(v73, v110);
        const __m256 v161 = _mm256_sub_ps(v73, v110);
        const __m256 v162 = SWAP(v161);
        const __m256 v163 = _mm256_add_ps(v36, v160);
        _mm256_storeu_ps((float *)(out12 + S3), v163);
        const __m256 v164 = _mm256_fnmadd_ps(K_half, v160, v36);
        const __m256 v165 = _mm256_fmadd_ps(K_sin_3, v162, v164);
        const __m256 v166 = _mm256_fnmadd_ps(K_sin_3, v162, v164);
        _mm256_storeu_ps((float *)(out4 + S3), v165);
        _mm256_storeu_ps((float *)(out20 + S3), v166);
        z0 += 32; z += 32; z4 += 32; z8 += 32; z12 += 32; z16 += 32; z20 += 32; out += 32; out4 += 32; out8 += 32; out12 += 32; out16 += 32; out20 += 32;
    }
    if (tail) {
        const __m256 v0 = load_first((const float *)z0, tail);
        const __m256 v1 = load_first((const float *)z12, tail);
        const __m256 v2 = _mm256_add_ps(v0, v1);
        const __m256 v3 = _mm256_sub_ps(v0, v1);
        const __m256 v4 = load_first((const float *)(z4 + 2 * L), tail);
        const __m256 v5 = load_first((const float *)(z16 + 2 * L), tail);
        const __m256 v6 = _mm256_add_ps(v4, v5);
        const __m256 v7 = _mm256_sub_ps(v4, v5);
        const __m256 v8 = SWAP(v7);
        const __m256 v9 = _mm256_add_ps(v2, v6);
        const __m256 v10 = _mm256_sub_ps(v2, v6);
        const __m256 v11 = _mm256_fmadd_ps(K_turn, v8, v3);
        const __m256 v12 = _mm256_fnmadd_ps(K_turn, v8, v3);
        const __m256 v13 = load_first((const float *)(z + L3), tail);
        const __m256 v14 = load_first((const float *)(z20 + L), tail);
        const __m256 v15 = _mm256_add_ps(v13, v14);
        const __m256 v16 = _mm256_sub_ps(v13, v14);
        const __m256 v17 = SWAP(v16);
        const __m256 v18 = load_first((const float *)(z8 + L), tail);
        const __m256 v19 = load_first((const float *)(z12 + L3), tail);
        const __m256 v20 = _mm256_add_ps(v18, v19);
        const __m256 v21 = _mm256_sub_ps(v18, v19);
        const __m256 v22 = SWAP(v21);
        const __m256 v23 = _mm256_add_ps(v15, v20);
        const __m256 v24 = _mm256_sub_ps(v15, v20);
        const __m256 v25 = _mm256_sub_ps(v17, v22);
        const __m256 v26 = _mm256_add_ps(v17, v22);
        const __m256 v27 = _mm256_add_ps(v9, v23);
        const __m256 v28 = _mm256_sub_ps(v9, v23);
        const __m256 v29 = _mm256_fmadd_ps(K_turn, v25, v10);
        const __m256 v30 = _mm256_fnmadd_ps(K_turn, v25, v10);
        const __m256 v31 = _mm256_fmadd_ps(K_turn, v26, v24);
        const __m256 v32 = _mm256_fnmadd_ps(K_turn, v26, v24);
        const __m256 v33 = _mm256_fnmadd_ps(K_sqrt_half, v31, v11);
        const __m256 v34 = _mm256_fmadd_ps(K_sqrt_half, v31, v11);
        const __m256 v35 = _mm256_fnmadd_ps(K_sqrt_half, v32, v12);
        const __m256 v36 = _mm256_fmadd_ps(K_sqrt_half, v32, v12);
        const __m256 v37 = load_first((const float *)z8, tail);
        const __m256 v38 = load_first((const float *)z20, tail);
        const __m256 v39 = _mm256_add_ps(v37, v38);
        const __m256 v40 = _mm256_sub_ps(v37, v38);
        const __m256 v41 = load_first((const float *)(z12 + 2 * L), tail);
        const __m256 v42 = load_first((const float *)(z + 2 * L), tail);
        const __m256 v43 = _mm256_add_ps(v41, v42);
        const __m256 v44 = _mm256_sub_ps(v41, v42);
        const __m256 v45 = SWAP(v44);
        const __m256 v46 = _mm256_add_ps(v39, v43);
        const __m256 v47 = _mm256_sub_ps(v39, v43);
        const __m256 v48 = _mm256_fmadd_ps(K_turn, v45, v40);
        const __m256 v49 = _mm256_fnmadd_ps(K_turn, v45, v40);
        const __m256 v50 = load_first((const float *)(z8 + L3), tail);
        const __m256 v51 = load_first((const float *)(z4 + L), tail);
        const __m256 v52 = _mm256_add_ps(v50, v51);
        const __m256 v53 = _mm256_sub_ps(v50, v51);
        const __m256 v54 = SWAP(v53);
        const __m256 v55 = load_first((const float *)(z16 + L), tail);
        const __m256 v56 = load_first((const float *)(z20 + L3), tail);
        const __m256 v57 = _mm256_add_ps(v55, v56);
        const __m256 v58 = _mm256_sub_ps(v55, v56);
        const __m256 v59 = SWAP(v58);
        const __m256 v60 = _mm256_add_ps(v52, v57);
        const __m256 v61 = _mm256_sub_ps(v52, v57);
        const __m256 v62 = _mm256_sub_ps(v54, v59);
        const __m256 v63 = _mm256_add_ps(v54, v59);
        const __m256 v64 = _mm256_add_ps(v46, v60);
        const __m256 v65 = _mm256_sub_ps(v46, v60);
        const __m256 v66 = _mm256_fmadd_ps(K_turn, v62, v47);
        const __m256 v67 = _mm256_fnmadd_ps(K_turn, v62, v47);
        const __m256 v68 = _mm256_fmadd_ps(K_turn, v63, v61);
        const __m256 v69 = _mm256_fnmadd_ps(K_turn, v63, v61);
        const __m256 v70 = _mm256_fnmadd_ps(K_sqrt_half, v68, v48);
        const __m256 v71 = _mm256_fmadd_ps(K_sqrt_half, v68, v48);
        const __m256 v72 = _mm256_fnmadd_ps(K_sqrt_half, v69, v49);
        const __m256 v73 = _mm256_fmadd_ps(K_sqrt_half, v69, v49);
        const __m256 v74 = load_first((const float *)z16, tail);
        const __m256 v75 = load_first((const float *)z4, tail);
        const __m256 v76 = _mm256_add_ps(v74, v75);
        const __m256 v77 = _mm256_sub_ps(v74, v75);
        const __m256 v78 = load_first((const float *)(z20 + 2 * L), tail);
        const __m256 v79 = load_first((const float *)(z8 + 2 * L), tail);
        const __m256 v80 = _mm256_add_ps(v78, v79);
        const __m256 v81 = _mm256_sub_ps(v78, v79);
        const __m256 v82 = SWAP(v81);
        const __m256 v83 = _mm256_add_ps(v76, v80);
        const __m256 v84 = _mm256_sub_ps(v76, v80);
        const __m256 v85 = _mm256_fmadd_ps(K_turn, v82, v77);
        const __m256 v86 = _mm256_fnmadd_ps(K_turn, v82, v77);
        const __m256 v87 = load_first((const float *)(z16 + L3), tail);
        const __m256 v88 = load_first((const float *)(z12 + L), tail);
        const __m256 v89 = _mm256_add_ps(v87, v88);
        const __m256 v90 = _mm256_sub_ps(v87, v88);
        const __m256 v91 = SWAP(v90);
        const __m256 v92 = load_first((const float *)(z + L), tail);
        const __m256 v93 = load_first((const float *)(z4 + L3), tail);
        const __m256 v94 = _mm256_add_ps(v92, v93);
        const __m256 v95 = _mm256_sub_ps(v92, v93);
        const __m256 v96 = SWAP(v95);
        const __m256 v97 = _mm256_add_ps(v89, v94);
        const __m256 v98 = _mm256_sub_ps(v89, v94);
        const __m256 v99 = _mm256_sub_ps(v91, v96);
        const __m256 v100 = _mm256_add_ps(v91, v96);
        const __m256 v101 = _mm256_add_ps(v83, v97);
        const __m256 v102 = _mm256_sub_ps(v83, v97);
        const __m256 v103 = _mm256_fmadd_ps(K_turn, v99, v84);
        const __m256 v104 = _mm256_fnmadd_ps(K_turn, v99, v84);
        const __m256 v105 = _mm256_fmadd_ps(K_turn, v100, v98);
        const __m256 v106 = _mm256_fnmadd_ps(K_turn, v100, v98);
        const __m256 v107 = _mm256_fnmadd_ps(K_sqrt_half, v105, v85);
        const __m256 v108 = _mm256_fmadd_ps(K_sqrt_half, v105, v85);
        const __m256 v109 = _mm256_fnmadd_ps(K_sqrt_half, v106, v86);
        const __m256 v110 = _mm256_fmadd_ps(K_sqrt_half, v106, v86);
        const __m256 v111 = _mm256_add_ps(v64, v101);
        const __m256 v112 = _mm256_sub_ps(v64, v101);
        const __m256 v113 = SWAP(v112);
        const __m256 v114 = _mm256_add_ps(v27, v111);
        store_first((float *)out, v114, tail);
        const __m256 v115 = _mm256_fnmadd_ps(K_half, v111, v27);
        const __m256 v116 = _mm256_fmadd_ps(K_sin_3, v113, v115);
        const __m256 v117 = _mm256_fnmadd_ps(K_sin_3, v113, v115);
        store_first((float *)out16, v116, tail);
        store_first((float *)out8, v117, tail);
        const __m256 v118 = _mm256_add_ps(v71, v108);
        const __m256 v119 = _mm256_sub_ps(v71, v108);
        const __m256 v120 = SWAP(v119);
        const __m256 v121 = _mm256_add_ps(v34, v118);
        store_first((float *)(out8 + S), v121, tail);
        const __m256 v122 = _mm256_fnmadd_ps(K_half, v118, v34);
        const __m256 v123 = _mm256_fmadd_ps(K_sin_3, v120, v122);
        const __m256 v124 = _mm256_fnmadd_ps(K_sin_3, v120, v122);
        store_first((float *)(out + S), v123, tail);
        store_first((float *)(out16 + S), v124, tail);
        const __m256 v125 = _mm256_add_ps(v66, v103);
        const __m256 v126 = _mm256_sub_ps(v66, v103);
        const __m256 v127 = SWAP(v126);
        const __m256 v128 = _mm256_add_ps(v29, v125);
        store_first((float *)(out16 + 2 * S), v128, tail);
        const __m256 v129 = _mm256_fnmadd_ps(K_half, v125, v29);
        const __m256 v130 = _mm256_fmadd_ps(K_sin_3, v127, v129);
        const __m256 v131 = _mm256_fnmadd_ps(K_sin_3, v127, v129);
        store_first((float *)(out8 + 2 * S), v130, tail);
        store_first((float *)(out + 2 * S), v131, tail);
        const __m256 v132 = _mm256_add_ps(v72, v109);
        const __m256 v133 = _mm256_sub_ps(v72, v109);
        const __m256 v134 = SWAP(v133);
        const __m256 v135 = _mm256_add_ps(v35, v132);
        store_first((float *)(out + S3), v135, tail);
        const __m256 v136 = _mm256_fnmadd_ps(K_half, v132, v35);
        const __m256 v137 = _mm256_fmadd_ps(K_sin_3, v134, v136);
        const __m256 v138 = _mm256_fnmadd_ps(K_sin_3, v134, v136);
        store_first((float *)(out16 + S3), v137, tail);
        store_first((float *)(out8 + S3), v138, tail);
        const __m256 v139 = _mm256_add_ps(v65, v102);
        const __m256 v140 = _mm256_sub_ps(v65, v102);
        const __m256 v141 = SWAP(v140);
        const __m256 v142 = _mm256_add_ps(v28, v139);
        store_first((float *)out12, v142, tail);
        const __m256 v143 = _mm256_fnmadd_ps(K_half, v139, v28);
        const __m256 v144 = _mm256_fmadd_ps(K_sin_3, v141, v143);
        const __m256 v145 = _mm256_fnmadd_ps(K_sin_3, v141, v143);
        store_first((float *)out4, v144, tail);
        store_first((float *)out20, v145, tail);
        const __m256 v146 = _mm256_add_ps(v70, v107);
        const __m256 v147 = _mm256_sub_ps(v70, v107);
        const __m256 v148 = SWAP(v147);
        const __m256 v149 = _mm256_add_ps(v33, v146);
        store_first((float *)(out20 + S), v149, tail);
        const __m256 v150 = _mm256_fnmadd_ps(K_half, v146, v33);
        const __m256 v151 = _mm256_fmadd_ps(K_sin_3, v148, v150);
        const __m256 v152 = _mm256_fnmadd_ps(K_sin_3, v148, v150);
        store_first((float *)(out12 + S), v151, tail);
        store_first((float *)(out4 + S), v152, tail);
        const __m256 v153 = _mm256_add_ps(v67, v104);
        const __m256 v154 = _mm256_sub_ps(v67, v104);
        const __m256 v155 = SWAP(v154);
        const __m256 v156 = _mm256_add_ps(v30, v153);
        store_first((float *)(out4 + 2 * S), v156, tail);
        const __m256 v157 = _mm256_fnmadd_ps(K_half, v153, v30);
        const __m256 v158 = _mm256_fmadd_ps(K_sin_3, v155, v157);
        const __m256 v159 = _mm256_fnmadd_ps(K_sin_3, v155, v157);
        store_first((float *)(out20 + 2 * S), v158, tail);
        store_first((float *)(out12 + 2 * S), v159, tail);
        const __m256 v160 = _mm256_add_ps(v73, v110);
        const __m256 v161 = _mm256_sub_ps(v73, v110);
        const __m256 v162 = SWAP(v161);
        const __m256 v163 = _mm256_add_ps(v36, v160);
        store_first((float *)(out12 + S3), v163, tail);
        const __m256 v164 = _mm256_fnmadd_ps(K_half, v160, v36);
        const __m256 v165 = _mm256_fmadd_ps(K_sin_3, v162, v164);
        const __m256 v166 = _mm256_fnmadd_ps(K_sin_3, v162, v164);
        store_first((float *)(out4 + S3), v165, tail);
        store_first((float *)(out20 + S3), v166, tail);
    }
}
