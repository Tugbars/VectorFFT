/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix21_fcp_column_first_bwd_avx2_f32 - the first stage of FCP over the columns of a plane, of
 * radix 21.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   The backward DFTs of 21 rows, without twiddles: count columns, which are neighbours in the
 *   rows. Ls and OLs are the distances of the legs in the input and in the output, in complex
 *   values. The two may be one array where the distances are the same.
 *   from0 is the address of the first row where that row does not stand at from, before the
 *   others; else it is NULL.
 *   The transform is one of 3 x 7 points. The two numbers are coprime, so there are no twiddles
 *   between the two steps.
 *
 * Figures, one turn of the loop: 4 columns
 *   register width         256 bits (ymm): 8 floats in a register, 16 registers
 *   arithmetic             132: 48 add/sub, 0 mul, 84 fused multiply-add, 0 sign flips
 *   shuffles               16
 *   loads / stores         21 / 21
 *   values alive at once   24 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_fcp.exe --isa avx2_f32 --kernel radix21_fcp_column_first_bwd_avx2_f32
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
static const __m256 K_cos_7_1 = { 0.6234898f, 0.6234898f, 0.6234898f, 0.6234898f, 0.6234898f, 0.6234898f, 0.6234898f, 0.6234898f };
static const __m256 K_cos_7_2 = { -0.22252093f, -0.22252093f, -0.22252093f, -0.22252093f, -0.22252093f, -0.22252093f, -0.22252093f, -0.22252093f };
static const __m256 K_cos_7_3 = { -0.90096887f, -0.90096887f, -0.90096887f, -0.90096887f, -0.90096887f, -0.90096887f, -0.90096887f, -0.90096887f };
static const __m256 K_half = { 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f };
static const __m256 K_ratio_7_1_2 = { 1.2469796f, 1.2469796f, 1.2469796f, 1.2469796f, 1.2469796f, 1.2469796f, 1.2469796f, 1.2469796f };
static const __m256 K_ratio_7_1_3 = { 0.5549581f, 0.5549581f, 0.5549581f, 0.5549581f, 0.5549581f, 0.5549581f, 0.5549581f, 0.5549581f };
static const __m256 K_ratio_7_2_2 = { -0.44504187f, -0.44504187f, -0.44504187f, -0.44504187f, -0.44504187f, -0.44504187f, -0.44504187f, -0.44504187f };
static const __m256 K_ratio_7_2_3 = { -0.80193774f, -0.80193774f, -0.80193774f, -0.80193774f, -0.80193774f, -0.80193774f, -0.80193774f, -0.80193774f };
static const __m256 K_ratio_7_3_2 = { -1.8019377f, -1.8019377f, -1.8019377f, -1.8019377f, -1.8019377f, -1.8019377f, -1.8019377f, -1.8019377f };
static const __m256 K_ratio_7_3_3 = { 2.2469796f, 2.2469796f, 2.2469796f, 2.2469796f, 2.2469796f, 2.2469796f, 2.2469796f, 2.2469796f };
static const __m256 K_sin_3 = { -0.8660254f, 0.8660254f, -0.8660254f, 0.8660254f, -0.8660254f, 0.8660254f, -0.8660254f, 0.8660254f };
static const __m256 K_sin_7_1 = { -0.7818315f, 0.7818315f, -0.7818315f, 0.7818315f, -0.7818315f, 0.7818315f, -0.7818315f, 0.7818315f };
static const __m256 K_sin_7_2 = { -0.9749279f, 0.9749279f, -0.9749279f, 0.9749279f, -0.9749279f, 0.9749279f, -0.9749279f, 0.9749279f };
static const __m256 K_sin_7_3 = { -0.43388374f, 0.43388374f, -0.43388374f, 0.43388374f, -0.43388374f, 0.43388374f, -0.43388374f, 0.43388374f };

void radix21_fcp_column_first_bwd_avx2_f32(const float *from, const float *from0, float *to, float *no_to, const float *table, const float *no_table, size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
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
        const __m256 v1 = _mm256_loadu_ps((const float *)(z4 + L3));
        const __m256 v2 = _mm256_loadu_ps((const float *)(z12 + 2 * L));
        const __m256 v3 = _mm256_add_ps(v1, v2);
        const __m256 v4 = _mm256_sub_ps(v1, v2);
        const __m256 v5 = SWAP(v4);
        const __m256 v0 = _mm256_loadu_ps((const float *)z0);
        const __m256 v6 = _mm256_add_ps(v0, v3);
        const __m256 v7 = _mm256_fnmadd_ps(K_half, v3, v0);
        const __m256 v8 = _mm256_fmadd_ps(K_sin_3, v5, v7);
        const __m256 v9 = _mm256_fnmadd_ps(K_sin_3, v5, v7);
        const __m256 v11 = _mm256_loadu_ps((const float *)(z8 + 2 * L));
        const __m256 v12 = _mm256_loadu_ps((const float *)(z16 + L));
        const __m256 v13 = _mm256_add_ps(v11, v12);
        const __m256 v14 = _mm256_sub_ps(v11, v12);
        const __m256 v15 = SWAP(v14);
        const __m256 v10 = _mm256_loadu_ps((const float *)(z + L3));
        const __m256 v16 = _mm256_add_ps(v10, v13);
        const __m256 v17 = _mm256_fnmadd_ps(K_half, v13, v10);
        const __m256 v18 = _mm256_fmadd_ps(K_sin_3, v15, v17);
        const __m256 v19 = _mm256_fnmadd_ps(K_sin_3, v15, v17);
        const __m256 v21 = _mm256_loadu_ps((const float *)(z12 + L));
        const __m256 v22 = _mm256_loadu_ps((const float *)z20);
        const __m256 v23 = _mm256_add_ps(v21, v22);
        const __m256 v24 = _mm256_sub_ps(v21, v22);
        const __m256 v25 = SWAP(v24);
        const __m256 v20 = _mm256_loadu_ps((const float *)(z4 + 2 * L));
        const __m256 v26 = _mm256_add_ps(v20, v23);
        const __m256 v27 = _mm256_fnmadd_ps(K_half, v23, v20);
        const __m256 v28 = _mm256_fmadd_ps(K_sin_3, v25, v27);
        const __m256 v29 = _mm256_fnmadd_ps(K_sin_3, v25, v27);
        const __m256 v31 = _mm256_loadu_ps((const float *)z16);
        const __m256 v32 = _mm256_loadu_ps((const float *)(z + 2 * L));
        const __m256 v33 = _mm256_add_ps(v31, v32);
        const __m256 v34 = _mm256_sub_ps(v31, v32);
        const __m256 v35 = SWAP(v34);
        const __m256 v30 = _mm256_loadu_ps((const float *)(z8 + L));
        const __m256 v36 = _mm256_add_ps(v30, v33);
        const __m256 v37 = _mm256_fnmadd_ps(K_half, v33, v30);
        const __m256 v38 = _mm256_fmadd_ps(K_sin_3, v35, v37);
        const __m256 v39 = _mm256_fnmadd_ps(K_sin_3, v35, v37);
        const __m256 v41 = _mm256_loadu_ps((const float *)(z16 + L3));
        const __m256 v42 = _mm256_loadu_ps((const float *)(z4 + L));
        const __m256 v43 = _mm256_add_ps(v41, v42);
        const __m256 v44 = _mm256_sub_ps(v41, v42);
        const __m256 v45 = SWAP(v44);
        const __m256 v40 = _mm256_loadu_ps((const float *)z12);
        const __m256 v46 = _mm256_add_ps(v40, v43);
        const __m256 v47 = _mm256_fnmadd_ps(K_half, v43, v40);
        const __m256 v48 = _mm256_fmadd_ps(K_sin_3, v45, v47);
        const __m256 v49 = _mm256_fnmadd_ps(K_sin_3, v45, v47);
        const __m256 v51 = _mm256_loadu_ps((const float *)(z + L));
        const __m256 v52 = _mm256_loadu_ps((const float *)z8);
        const __m256 v53 = _mm256_add_ps(v51, v52);
        const __m256 v54 = _mm256_sub_ps(v51, v52);
        const __m256 v55 = SWAP(v54);
        const __m256 v50 = _mm256_loadu_ps((const float *)(z12 + L3));
        const __m256 v56 = _mm256_add_ps(v50, v53);
        const __m256 v57 = _mm256_fnmadd_ps(K_half, v53, v50);
        const __m256 v58 = _mm256_fmadd_ps(K_sin_3, v55, v57);
        const __m256 v59 = _mm256_fnmadd_ps(K_sin_3, v55, v57);
        const __m256 v61 = _mm256_loadu_ps((const float *)z4);
        const __m256 v62 = _mm256_loadu_ps((const float *)(z8 + L3));
        const __m256 v63 = _mm256_add_ps(v61, v62);
        const __m256 v64 = _mm256_sub_ps(v61, v62);
        const __m256 v65 = SWAP(v64);
        const __m256 v60 = _mm256_loadu_ps((const float *)(z16 + 2 * L));
        const __m256 v66 = _mm256_add_ps(v60, v63);
        const __m256 v67 = _mm256_fnmadd_ps(K_half, v63, v60);
        const __m256 v68 = _mm256_fmadd_ps(K_sin_3, v65, v67);
        const __m256 v69 = _mm256_fnmadd_ps(K_sin_3, v65, v67);
        const __m256 v70 = _mm256_add_ps(v16, v66);
        const __m256 v71 = _mm256_sub_ps(v16, v66);
        const __m256 v72 = SWAP(v71);
        const __m256 v73 = _mm256_add_ps(v26, v56);
        const __m256 v74 = _mm256_sub_ps(v26, v56);
        const __m256 v75 = SWAP(v74);
        const __m256 v76 = _mm256_add_ps(v36, v46);
        const __m256 v77 = _mm256_sub_ps(v36, v46);
        const __m256 v78 = SWAP(v77);
        const __m256 v79 = _mm256_add_ps(v73, v76);
        const __m256 v80 = _mm256_add_ps(v70, v79);
        const __m256 v81 = _mm256_add_ps(v6, v80);
        _mm256_storeu_ps((float *)out, v81);
        const __m256 v82 = _mm256_fmadd_ps(K_cos_7_1, v70, v6);
        const __m256 v83 = _mm256_fmadd_ps(K_cos_7_2, v73, v82);
        const __m256 v84 = _mm256_fmadd_ps(K_cos_7_3, v76, v83);
        const __m256 v85 = _mm256_fmadd_ps(K_ratio_7_1_2, v75, v72);
        const __m256 v86 = _mm256_fmadd_ps(K_ratio_7_1_3, v78, v85);
        const __m256 v87 = _mm256_fmadd_ps(K_sin_7_1, v86, v84);
        const __m256 v88 = _mm256_fnmadd_ps(K_sin_7_1, v86, v84);
        _mm256_storeu_ps((float *)(out12 + S3), v87);
        _mm256_storeu_ps((float *)(out4 + 2 * S), v88);
        const __m256 v89 = _mm256_fmadd_ps(K_cos_7_2, v70, v6);
        const __m256 v90 = _mm256_fmadd_ps(K_cos_7_3, v73, v89);
        const __m256 v91 = _mm256_fmadd_ps(K_cos_7_1, v76, v90);
        const __m256 v92 = _mm256_fmadd_ps(K_ratio_7_2_2, v75, v72);
        const __m256 v93 = _mm256_fmadd_ps(K_ratio_7_2_3, v78, v92);
        const __m256 v94 = _mm256_fmadd_ps(K_sin_7_2, v93, v91);
        const __m256 v95 = _mm256_fnmadd_ps(K_sin_7_2, v93, v91);
        _mm256_storeu_ps((float *)(out8 + S), v94);
        _mm256_storeu_ps((float *)out12, v95);
        const __m256 v96 = _mm256_fmadd_ps(K_cos_7_3, v70, v6);
        const __m256 v97 = _mm256_fmadd_ps(K_cos_7_1, v73, v96);
        const __m256 v98 = _mm256_fmadd_ps(K_cos_7_2, v76, v97);
        const __m256 v99 = _mm256_fmadd_ps(K_ratio_7_3_2, v75, v72);
        const __m256 v100 = _mm256_fmadd_ps(K_ratio_7_3_3, v78, v99);
        const __m256 v101 = _mm256_fmadd_ps(K_sin_7_3, v100, v98);
        const __m256 v102 = _mm256_fnmadd_ps(K_sin_7_3, v100, v98);
        _mm256_storeu_ps((float *)(out + S3), v101);
        _mm256_storeu_ps((float *)(out16 + 2 * S), v102);
        const __m256 v103 = _mm256_add_ps(v18, v68);
        const __m256 v104 = _mm256_sub_ps(v18, v68);
        const __m256 v105 = SWAP(v104);
        const __m256 v106 = _mm256_add_ps(v28, v58);
        const __m256 v107 = _mm256_sub_ps(v28, v58);
        const __m256 v108 = SWAP(v107);
        const __m256 v109 = _mm256_add_ps(v38, v48);
        const __m256 v110 = _mm256_sub_ps(v38, v48);
        const __m256 v111 = SWAP(v110);
        const __m256 v112 = _mm256_add_ps(v106, v109);
        const __m256 v113 = _mm256_add_ps(v103, v112);
        const __m256 v114 = _mm256_add_ps(v8, v113);
        _mm256_storeu_ps((float *)(out4 + S3), v114);
        const __m256 v115 = _mm256_fmadd_ps(K_cos_7_1, v103, v8);
        const __m256 v116 = _mm256_fmadd_ps(K_cos_7_2, v106, v115);
        const __m256 v117 = _mm256_fmadd_ps(K_cos_7_3, v109, v116);
        const __m256 v118 = _mm256_fmadd_ps(K_ratio_7_1_2, v108, v105);
        const __m256 v119 = _mm256_fmadd_ps(K_ratio_7_1_3, v111, v118);
        const __m256 v120 = _mm256_fmadd_ps(K_sin_7_1, v119, v117);
        const __m256 v121 = _mm256_fnmadd_ps(K_sin_7_1, v119, v117);
        _mm256_storeu_ps((float *)(out + S), v120);
        _mm256_storeu_ps((float *)(out12 + S), v121);
        const __m256 v122 = _mm256_fmadd_ps(K_cos_7_2, v103, v8);
        const __m256 v123 = _mm256_fmadd_ps(K_cos_7_3, v106, v122);
        const __m256 v124 = _mm256_fmadd_ps(K_cos_7_1, v109, v123);
        const __m256 v125 = _mm256_fmadd_ps(K_ratio_7_2_2, v108, v105);
        const __m256 v126 = _mm256_fmadd_ps(K_ratio_7_2_3, v111, v125);
        const __m256 v127 = _mm256_fmadd_ps(K_sin_7_2, v126, v124);
        const __m256 v128 = _mm256_fnmadd_ps(K_sin_7_2, v126, v124);
        _mm256_storeu_ps((float *)out16, v127);
        _mm256_storeu_ps((float *)(out16 + S3), v128);
        const __m256 v129 = _mm256_fmadd_ps(K_cos_7_3, v103, v8);
        const __m256 v130 = _mm256_fmadd_ps(K_cos_7_1, v106, v129);
        const __m256 v131 = _mm256_fmadd_ps(K_cos_7_2, v109, v130);
        const __m256 v132 = _mm256_fmadd_ps(K_ratio_7_3_2, v108, v105);
        const __m256 v133 = _mm256_fmadd_ps(K_ratio_7_3_3, v111, v132);
        const __m256 v134 = _mm256_fmadd_ps(K_sin_7_3, v133, v131);
        const __m256 v135 = _mm256_fnmadd_ps(K_sin_7_3, v133, v131);
        _mm256_storeu_ps((float *)(out8 + 2 * S), v134);
        _mm256_storeu_ps((float *)out4, v135);
        const __m256 v136 = _mm256_add_ps(v19, v69);
        const __m256 v137 = _mm256_sub_ps(v19, v69);
        const __m256 v138 = SWAP(v137);
        const __m256 v139 = _mm256_add_ps(v29, v59);
        const __m256 v140 = _mm256_sub_ps(v29, v59);
        const __m256 v141 = SWAP(v140);
        const __m256 v142 = _mm256_add_ps(v39, v49);
        const __m256 v143 = _mm256_sub_ps(v39, v49);
        const __m256 v144 = SWAP(v143);
        const __m256 v145 = _mm256_add_ps(v139, v142);
        const __m256 v146 = _mm256_add_ps(v136, v145);
        const __m256 v147 = _mm256_add_ps(v9, v146);
        _mm256_storeu_ps((float *)(out12 + 2 * S), v147);
        const __m256 v148 = _mm256_fmadd_ps(K_cos_7_1, v136, v9);
        const __m256 v149 = _mm256_fmadd_ps(K_cos_7_2, v139, v148);
        const __m256 v150 = _mm256_fmadd_ps(K_cos_7_3, v142, v149);
        const __m256 v151 = _mm256_fmadd_ps(K_ratio_7_1_2, v141, v138);
        const __m256 v152 = _mm256_fmadd_ps(K_ratio_7_1_3, v144, v151);
        const __m256 v153 = _mm256_fmadd_ps(K_sin_7_1, v152, v150);
        const __m256 v154 = _mm256_fnmadd_ps(K_sin_7_1, v152, v150);
        _mm256_storeu_ps((float *)out8, v153);
        _mm256_storeu_ps((float *)out20, v154);
        const __m256 v155 = _mm256_fmadd_ps(K_cos_7_2, v136, v9);
        const __m256 v156 = _mm256_fmadd_ps(K_cos_7_3, v139, v155);
        const __m256 v157 = _mm256_fmadd_ps(K_cos_7_1, v142, v156);
        const __m256 v158 = _mm256_fmadd_ps(K_ratio_7_2_2, v141, v138);
        const __m256 v159 = _mm256_fmadd_ps(K_ratio_7_2_3, v144, v158);
        const __m256 v160 = _mm256_fmadd_ps(K_sin_7_2, v159, v157);
        const __m256 v161 = _mm256_fnmadd_ps(K_sin_7_2, v159, v157);
        _mm256_storeu_ps((float *)(out + 2 * S), v160);
        _mm256_storeu_ps((float *)(out4 + S), v161);
        const __m256 v162 = _mm256_fmadd_ps(K_cos_7_3, v136, v9);
        const __m256 v163 = _mm256_fmadd_ps(K_cos_7_1, v139, v162);
        const __m256 v164 = _mm256_fmadd_ps(K_cos_7_2, v142, v163);
        const __m256 v165 = _mm256_fmadd_ps(K_ratio_7_3_2, v141, v138);
        const __m256 v166 = _mm256_fmadd_ps(K_ratio_7_3_3, v144, v165);
        const __m256 v167 = _mm256_fmadd_ps(K_sin_7_3, v166, v164);
        const __m256 v168 = _mm256_fnmadd_ps(K_sin_7_3, v166, v164);
        _mm256_storeu_ps((float *)(out16 + S), v167);
        _mm256_storeu_ps((float *)(out8 + S3), v168);
        z0 += 32; z += 32; z4 += 32; z8 += 32; z12 += 32; z16 += 32; z20 += 32; out += 32; out4 += 32; out8 += 32; out12 += 32; out16 += 32; out20 += 32;
    }
    if (tail) {
        const __m256 v1 = load_first((const float *)(z4 + L3), tail);
        const __m256 v2 = load_first((const float *)(z12 + 2 * L), tail);
        const __m256 v3 = _mm256_add_ps(v1, v2);
        const __m256 v4 = _mm256_sub_ps(v1, v2);
        const __m256 v5 = SWAP(v4);
        const __m256 v0 = load_first((const float *)z0, tail);
        const __m256 v6 = _mm256_add_ps(v0, v3);
        const __m256 v7 = _mm256_fnmadd_ps(K_half, v3, v0);
        const __m256 v8 = _mm256_fmadd_ps(K_sin_3, v5, v7);
        const __m256 v9 = _mm256_fnmadd_ps(K_sin_3, v5, v7);
        const __m256 v11 = load_first((const float *)(z8 + 2 * L), tail);
        const __m256 v12 = load_first((const float *)(z16 + L), tail);
        const __m256 v13 = _mm256_add_ps(v11, v12);
        const __m256 v14 = _mm256_sub_ps(v11, v12);
        const __m256 v15 = SWAP(v14);
        const __m256 v10 = load_first((const float *)(z + L3), tail);
        const __m256 v16 = _mm256_add_ps(v10, v13);
        const __m256 v17 = _mm256_fnmadd_ps(K_half, v13, v10);
        const __m256 v18 = _mm256_fmadd_ps(K_sin_3, v15, v17);
        const __m256 v19 = _mm256_fnmadd_ps(K_sin_3, v15, v17);
        const __m256 v21 = load_first((const float *)(z12 + L), tail);
        const __m256 v22 = load_first((const float *)z20, tail);
        const __m256 v23 = _mm256_add_ps(v21, v22);
        const __m256 v24 = _mm256_sub_ps(v21, v22);
        const __m256 v25 = SWAP(v24);
        const __m256 v20 = load_first((const float *)(z4 + 2 * L), tail);
        const __m256 v26 = _mm256_add_ps(v20, v23);
        const __m256 v27 = _mm256_fnmadd_ps(K_half, v23, v20);
        const __m256 v28 = _mm256_fmadd_ps(K_sin_3, v25, v27);
        const __m256 v29 = _mm256_fnmadd_ps(K_sin_3, v25, v27);
        const __m256 v31 = load_first((const float *)z16, tail);
        const __m256 v32 = load_first((const float *)(z + 2 * L), tail);
        const __m256 v33 = _mm256_add_ps(v31, v32);
        const __m256 v34 = _mm256_sub_ps(v31, v32);
        const __m256 v35 = SWAP(v34);
        const __m256 v30 = load_first((const float *)(z8 + L), tail);
        const __m256 v36 = _mm256_add_ps(v30, v33);
        const __m256 v37 = _mm256_fnmadd_ps(K_half, v33, v30);
        const __m256 v38 = _mm256_fmadd_ps(K_sin_3, v35, v37);
        const __m256 v39 = _mm256_fnmadd_ps(K_sin_3, v35, v37);
        const __m256 v41 = load_first((const float *)(z16 + L3), tail);
        const __m256 v42 = load_first((const float *)(z4 + L), tail);
        const __m256 v43 = _mm256_add_ps(v41, v42);
        const __m256 v44 = _mm256_sub_ps(v41, v42);
        const __m256 v45 = SWAP(v44);
        const __m256 v40 = load_first((const float *)z12, tail);
        const __m256 v46 = _mm256_add_ps(v40, v43);
        const __m256 v47 = _mm256_fnmadd_ps(K_half, v43, v40);
        const __m256 v48 = _mm256_fmadd_ps(K_sin_3, v45, v47);
        const __m256 v49 = _mm256_fnmadd_ps(K_sin_3, v45, v47);
        const __m256 v51 = load_first((const float *)(z + L), tail);
        const __m256 v52 = load_first((const float *)z8, tail);
        const __m256 v53 = _mm256_add_ps(v51, v52);
        const __m256 v54 = _mm256_sub_ps(v51, v52);
        const __m256 v55 = SWAP(v54);
        const __m256 v50 = load_first((const float *)(z12 + L3), tail);
        const __m256 v56 = _mm256_add_ps(v50, v53);
        const __m256 v57 = _mm256_fnmadd_ps(K_half, v53, v50);
        const __m256 v58 = _mm256_fmadd_ps(K_sin_3, v55, v57);
        const __m256 v59 = _mm256_fnmadd_ps(K_sin_3, v55, v57);
        const __m256 v61 = load_first((const float *)z4, tail);
        const __m256 v62 = load_first((const float *)(z8 + L3), tail);
        const __m256 v63 = _mm256_add_ps(v61, v62);
        const __m256 v64 = _mm256_sub_ps(v61, v62);
        const __m256 v65 = SWAP(v64);
        const __m256 v60 = load_first((const float *)(z16 + 2 * L), tail);
        const __m256 v66 = _mm256_add_ps(v60, v63);
        const __m256 v67 = _mm256_fnmadd_ps(K_half, v63, v60);
        const __m256 v68 = _mm256_fmadd_ps(K_sin_3, v65, v67);
        const __m256 v69 = _mm256_fnmadd_ps(K_sin_3, v65, v67);
        const __m256 v70 = _mm256_add_ps(v16, v66);
        const __m256 v71 = _mm256_sub_ps(v16, v66);
        const __m256 v72 = SWAP(v71);
        const __m256 v73 = _mm256_add_ps(v26, v56);
        const __m256 v74 = _mm256_sub_ps(v26, v56);
        const __m256 v75 = SWAP(v74);
        const __m256 v76 = _mm256_add_ps(v36, v46);
        const __m256 v77 = _mm256_sub_ps(v36, v46);
        const __m256 v78 = SWAP(v77);
        const __m256 v79 = _mm256_add_ps(v73, v76);
        const __m256 v80 = _mm256_add_ps(v70, v79);
        const __m256 v81 = _mm256_add_ps(v6, v80);
        store_first((float *)out, v81, tail);
        const __m256 v82 = _mm256_fmadd_ps(K_cos_7_1, v70, v6);
        const __m256 v83 = _mm256_fmadd_ps(K_cos_7_2, v73, v82);
        const __m256 v84 = _mm256_fmadd_ps(K_cos_7_3, v76, v83);
        const __m256 v85 = _mm256_fmadd_ps(K_ratio_7_1_2, v75, v72);
        const __m256 v86 = _mm256_fmadd_ps(K_ratio_7_1_3, v78, v85);
        const __m256 v87 = _mm256_fmadd_ps(K_sin_7_1, v86, v84);
        const __m256 v88 = _mm256_fnmadd_ps(K_sin_7_1, v86, v84);
        store_first((float *)(out12 + S3), v87, tail);
        store_first((float *)(out4 + 2 * S), v88, tail);
        const __m256 v89 = _mm256_fmadd_ps(K_cos_7_2, v70, v6);
        const __m256 v90 = _mm256_fmadd_ps(K_cos_7_3, v73, v89);
        const __m256 v91 = _mm256_fmadd_ps(K_cos_7_1, v76, v90);
        const __m256 v92 = _mm256_fmadd_ps(K_ratio_7_2_2, v75, v72);
        const __m256 v93 = _mm256_fmadd_ps(K_ratio_7_2_3, v78, v92);
        const __m256 v94 = _mm256_fmadd_ps(K_sin_7_2, v93, v91);
        const __m256 v95 = _mm256_fnmadd_ps(K_sin_7_2, v93, v91);
        store_first((float *)(out8 + S), v94, tail);
        store_first((float *)out12, v95, tail);
        const __m256 v96 = _mm256_fmadd_ps(K_cos_7_3, v70, v6);
        const __m256 v97 = _mm256_fmadd_ps(K_cos_7_1, v73, v96);
        const __m256 v98 = _mm256_fmadd_ps(K_cos_7_2, v76, v97);
        const __m256 v99 = _mm256_fmadd_ps(K_ratio_7_3_2, v75, v72);
        const __m256 v100 = _mm256_fmadd_ps(K_ratio_7_3_3, v78, v99);
        const __m256 v101 = _mm256_fmadd_ps(K_sin_7_3, v100, v98);
        const __m256 v102 = _mm256_fnmadd_ps(K_sin_7_3, v100, v98);
        store_first((float *)(out + S3), v101, tail);
        store_first((float *)(out16 + 2 * S), v102, tail);
        const __m256 v103 = _mm256_add_ps(v18, v68);
        const __m256 v104 = _mm256_sub_ps(v18, v68);
        const __m256 v105 = SWAP(v104);
        const __m256 v106 = _mm256_add_ps(v28, v58);
        const __m256 v107 = _mm256_sub_ps(v28, v58);
        const __m256 v108 = SWAP(v107);
        const __m256 v109 = _mm256_add_ps(v38, v48);
        const __m256 v110 = _mm256_sub_ps(v38, v48);
        const __m256 v111 = SWAP(v110);
        const __m256 v112 = _mm256_add_ps(v106, v109);
        const __m256 v113 = _mm256_add_ps(v103, v112);
        const __m256 v114 = _mm256_add_ps(v8, v113);
        store_first((float *)(out4 + S3), v114, tail);
        const __m256 v115 = _mm256_fmadd_ps(K_cos_7_1, v103, v8);
        const __m256 v116 = _mm256_fmadd_ps(K_cos_7_2, v106, v115);
        const __m256 v117 = _mm256_fmadd_ps(K_cos_7_3, v109, v116);
        const __m256 v118 = _mm256_fmadd_ps(K_ratio_7_1_2, v108, v105);
        const __m256 v119 = _mm256_fmadd_ps(K_ratio_7_1_3, v111, v118);
        const __m256 v120 = _mm256_fmadd_ps(K_sin_7_1, v119, v117);
        const __m256 v121 = _mm256_fnmadd_ps(K_sin_7_1, v119, v117);
        store_first((float *)(out + S), v120, tail);
        store_first((float *)(out12 + S), v121, tail);
        const __m256 v122 = _mm256_fmadd_ps(K_cos_7_2, v103, v8);
        const __m256 v123 = _mm256_fmadd_ps(K_cos_7_3, v106, v122);
        const __m256 v124 = _mm256_fmadd_ps(K_cos_7_1, v109, v123);
        const __m256 v125 = _mm256_fmadd_ps(K_ratio_7_2_2, v108, v105);
        const __m256 v126 = _mm256_fmadd_ps(K_ratio_7_2_3, v111, v125);
        const __m256 v127 = _mm256_fmadd_ps(K_sin_7_2, v126, v124);
        const __m256 v128 = _mm256_fnmadd_ps(K_sin_7_2, v126, v124);
        store_first((float *)out16, v127, tail);
        store_first((float *)(out16 + S3), v128, tail);
        const __m256 v129 = _mm256_fmadd_ps(K_cos_7_3, v103, v8);
        const __m256 v130 = _mm256_fmadd_ps(K_cos_7_1, v106, v129);
        const __m256 v131 = _mm256_fmadd_ps(K_cos_7_2, v109, v130);
        const __m256 v132 = _mm256_fmadd_ps(K_ratio_7_3_2, v108, v105);
        const __m256 v133 = _mm256_fmadd_ps(K_ratio_7_3_3, v111, v132);
        const __m256 v134 = _mm256_fmadd_ps(K_sin_7_3, v133, v131);
        const __m256 v135 = _mm256_fnmadd_ps(K_sin_7_3, v133, v131);
        store_first((float *)(out8 + 2 * S), v134, tail);
        store_first((float *)out4, v135, tail);
        const __m256 v136 = _mm256_add_ps(v19, v69);
        const __m256 v137 = _mm256_sub_ps(v19, v69);
        const __m256 v138 = SWAP(v137);
        const __m256 v139 = _mm256_add_ps(v29, v59);
        const __m256 v140 = _mm256_sub_ps(v29, v59);
        const __m256 v141 = SWAP(v140);
        const __m256 v142 = _mm256_add_ps(v39, v49);
        const __m256 v143 = _mm256_sub_ps(v39, v49);
        const __m256 v144 = SWAP(v143);
        const __m256 v145 = _mm256_add_ps(v139, v142);
        const __m256 v146 = _mm256_add_ps(v136, v145);
        const __m256 v147 = _mm256_add_ps(v9, v146);
        store_first((float *)(out12 + 2 * S), v147, tail);
        const __m256 v148 = _mm256_fmadd_ps(K_cos_7_1, v136, v9);
        const __m256 v149 = _mm256_fmadd_ps(K_cos_7_2, v139, v148);
        const __m256 v150 = _mm256_fmadd_ps(K_cos_7_3, v142, v149);
        const __m256 v151 = _mm256_fmadd_ps(K_ratio_7_1_2, v141, v138);
        const __m256 v152 = _mm256_fmadd_ps(K_ratio_7_1_3, v144, v151);
        const __m256 v153 = _mm256_fmadd_ps(K_sin_7_1, v152, v150);
        const __m256 v154 = _mm256_fnmadd_ps(K_sin_7_1, v152, v150);
        store_first((float *)out8, v153, tail);
        store_first((float *)out20, v154, tail);
        const __m256 v155 = _mm256_fmadd_ps(K_cos_7_2, v136, v9);
        const __m256 v156 = _mm256_fmadd_ps(K_cos_7_3, v139, v155);
        const __m256 v157 = _mm256_fmadd_ps(K_cos_7_1, v142, v156);
        const __m256 v158 = _mm256_fmadd_ps(K_ratio_7_2_2, v141, v138);
        const __m256 v159 = _mm256_fmadd_ps(K_ratio_7_2_3, v144, v158);
        const __m256 v160 = _mm256_fmadd_ps(K_sin_7_2, v159, v157);
        const __m256 v161 = _mm256_fnmadd_ps(K_sin_7_2, v159, v157);
        store_first((float *)(out + 2 * S), v160, tail);
        store_first((float *)(out4 + S), v161, tail);
        const __m256 v162 = _mm256_fmadd_ps(K_cos_7_3, v136, v9);
        const __m256 v163 = _mm256_fmadd_ps(K_cos_7_1, v139, v162);
        const __m256 v164 = _mm256_fmadd_ps(K_cos_7_2, v142, v163);
        const __m256 v165 = _mm256_fmadd_ps(K_ratio_7_3_2, v141, v138);
        const __m256 v166 = _mm256_fmadd_ps(K_ratio_7_3_3, v144, v165);
        const __m256 v167 = _mm256_fmadd_ps(K_sin_7_3, v166, v164);
        const __m256 v168 = _mm256_fnmadd_ps(K_sin_7_3, v166, v164);
        store_first((float *)(out16 + S), v167, tail);
        store_first((float *)(out8 + S3), v168, tail);
    }
}
