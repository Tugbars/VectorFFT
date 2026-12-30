/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix19_fcp_column_later_bwd_avx2_f32 - a later stage of FCP over the columns of a plane, of
 * radix 19.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   The butterflies of OGs digits, Gs complex values apart: 19 rows each, of count columns, which
 *   are neighbours in the rows. Ls and OLs are the distances of the legs in the input and in the
 *   output, in complex values. The two may be one array where the distances are the same.
 *   table holds a record of 18 constants for every digit, 8 bytes each, the cosine and the sine
 *   of the twiddle of each pair of legs: vfft_fcp_column_table in src/core/il/rank1/il_flatcp.h
 *   writes it. All columns of a row have the same twiddles.
 *   The digits are signed: leg 19 - k stands for the digit -k, and its twiddle is the conjugate
 *   of leg k's. The two are added and subtracted first, and then the sum and the difference are
 *   each multiplied by the cosine and by the sine of the twiddle. Every result is a sum over the
 *   pairs. The sums are split into smaller ones over sums and differences of the pairs, so that
 *   additions stand in the place of products.
 *   The backward transform reads the same table as the forward one: the signs of the imaginary
 *   parts are in the operations.
 *
 * Figures, one turn of the loop: 4 columns
 *   register width         256 bits (ymm): 8 floats in a register, 16 registers
 *   arithmetic             189: 61 add/sub, 21 mul, 107 fused multiply-add, 0 sign flips
 *   shuffles               9
 *   loads / stores         19 / 19, and 18 broadcasts of a scalar
 *   values alive at once   28 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_fcp.exe --isa avx2_f32 --kernel radix19_fcp_column_later_bwd_avx2_f32
 */
#include <immintrin.h>
#include <stddef.h>
/* The order of the statements decides which operations the core finds ready at one time. GCC's
 * scheduling after the register allocation would change it, and so would computing a value that is
 * used once at the place of that use. */
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize("no-schedule-insns2", "no-tree-ter")
#endif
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
/* the value at p in all four places of the vector */
static inline __attribute__((always_inline)) __m256 every_lane(const char *p)
{
    return _mm256_castsi256_ps(_mm256_broadcastq_epi64(_mm_loadl_epi64((const __m128i *)p)));
}
/* one, by reference: a multiply-add by it stays one */
extern const float fcp_one_avx2_f32[8];
#define K_one (*(const __m256 *)fcp_one_avx2_f32)
static const __m256 J_17 = { -0.19482533f, 0.19482533f, -0.19482533f, 0.19482533f, -0.19482533f, 0.19482533f, -0.19482533f, 0.19482533f };
static const __m256 J_18 = { -0.15159823f, 0.15159823f, -0.15159823f, 0.15159823f, -0.15159823f, 0.15159823f, -0.15159823f, 0.15159823f };
static const __m256 J_19 = { -0.6832561f, 0.6832561f, -0.6832561f, 0.6832561f, -0.6832561f, 0.6832561f, -0.6832561f, 0.6832561f };
static const __m256 J_20 = { 0.15159823f, -0.15159823f, 0.15159823f, -0.15159823f, 0.15159823f, -0.15159823f, 0.15159823f, -0.15159823f };
static const __m256 J_21 = { -0.12987414f, 0.12987414f, -0.12987414f, 0.12987414f, -0.12987414f, 0.12987414f, -0.12987414f, 0.12987414f };
static const __m256 J_22 = { -0.68556825f, 0.68556825f, -0.68556825f, 0.68556825f, -0.68556825f, 0.68556825f, -0.68556825f, 0.68556825f };
static const __m256 J_23 = { -0.5186615f, 0.5186615f, -0.5186615f, 0.5186615f, -0.5186615f, 0.5186615f, -0.5186615f, 0.5186615f };
static const __m256 J_24 = { -0.80064686f, 0.80064686f, -0.80064686f, 0.80064686f, -0.80064686f, 0.80064686f, -0.80064686f, 0.80064686f };
static const __m256 J_25 = { -1.833751f, 1.833751f, -1.833751f, 1.833751f, -1.833751f, 1.833751f, -1.833751f, 1.833751f };
static const __m256 J_26 = { -0.8048057f, 0.8048057f, -0.8048057f, 0.8048057f, -0.8048057f, 0.8048057f, -0.8048057f, 0.8048057f };
static const __m256 J_27 = { -0.41102444f, 0.41102444f, -0.41102444f, 0.41102444f, -0.41102444f, 0.41102444f, -0.41102444f, 0.41102444f };
static const __m256 J_28 = { -0.22295377f, 0.22295377f, -0.22295377f, 0.22295377f, -0.22295377f, 0.22295377f, -0.22295377f, 0.22295377f };
static const __m256 J_29 = { -0.75117874f, 0.75117874f, -0.75117874f, 0.75117874f, -0.75117874f, 0.75117874f, -0.75117874f, 0.75117874f };
static const __m256 J_30 = { -0.23251727f, 0.23251727f, -0.23251727f, 0.23251727f, -0.23251727f, 0.23251727f, -0.23251727f, 0.23251727f };
static const __m256 J_31 = { -0.05362694f, 0.05362694f, -0.05362694f, 0.05362694f, -0.05362694f, 0.05362694f, -0.05362694f, 0.05362694f };
static const __m256 J_32 = { -0.46261448f, 0.46261448f, -0.46261448f, 0.46261448f, -0.46261448f, 0.46261448f, -0.46261448f, 0.46261448f };
static const __m256 J_33 = { -1.6107972f, 1.6107972f, -1.6107972f, 1.6107972f, -1.6107972f, 1.6107972f, -1.6107972f, 1.6107972f };
static const __m256 K_0 = { 0.20364603f, 0.20364603f, 0.20364603f, 0.20364603f, 0.20364603f, 0.20364603f, 0.20364603f, 0.20364603f };
static const __m256 K_1 = { 0.41783644f, 0.41783644f, 0.41783644f, 0.41783644f, 0.41783644f, 0.41783644f, 0.41783644f, 0.41783644f };
static const __m256 K_10 = { 0.6295275f, 0.6295275f, 0.6295275f, 0.6295275f, 0.6295275f, 0.6295275f, 0.6295275f, 0.6295275f };
static const __m256 K_11 = { 0.5846659f, 0.5846659f, 0.5846659f, 0.5846659f, 0.5846659f, 0.5846659f, 0.5846659f, 0.5846659f };
static const __m256 K_12 = { 3.0f, 3.0f, 3.0f, 3.0f, 3.0f, 3.0f, 3.0f, 3.0f };
static const __m256 K_13 = { 0.020838344f, 0.020838344f, 0.020838344f, 0.020838344f, 0.020838344f, 0.020838344f, 0.020838344f, 0.020838344f };
static const __m256 K_14 = { 0.6471809f, 0.6471809f, 0.6471809f, 0.6471809f, 0.6471809f, 0.6471809f, 0.6471809f, 0.6471809f };
static const __m256 K_15 = { 0.12911172f, 0.12911172f, 0.12911172f, 0.12911172f, 0.12911172f, 0.12911172f, 0.12911172f, 0.12911172f };
static const __m256 K_16 = { 0.242192351f, 0.242192351f, 0.242192351f, 0.242192351f, 0.242192351f, 0.242192351f, 0.242192351f, 0.242192351f };
static const __m256 K_2 = { 0.38085708f, 0.38085708f, 0.38085708f, 0.38085708f, 0.38085708f, 0.38085708f, 0.38085708f, 0.38085708f };
static const __m256 K_3 = { 0.47363554f, 0.47363554f, 0.47363554f, 0.47363554f, 0.47363554f, 0.47363554f, 0.47363554f, 0.47363554f };
static const __m256 K_4 = { 0.5004158f, 0.5004158f, 0.5004158f, 0.5004158f, 0.5004158f, 0.5004158f, 0.5004158f, 0.5004158f };
static const __m256 K_5 = { 0.6055042f, 0.6055042f, 0.6055042f, 0.6055042f, 0.6055042f, 0.6055042f, 0.6055042f, 0.6055042f };
static const __m256 K_6 = { 1.6230988f, 1.6230988f, 1.6230988f, 1.6230988f, 1.6230988f, 1.6230988f, 1.6230988f, 1.6230988f };
static const __m256 K_7 = { 0.87171985f, 0.87171985f, 0.87171985f, 0.87171985f, 0.87171985f, 0.87171985f, 0.87171985f, 0.87171985f };
static const __m256 K_8 = { 1.2318468f, 1.2318468f, 1.2318468f, 1.2318468f, 1.2318468f, 1.2318468f, 1.2318468f, 1.2318468f };
static const __m256 K_9 = { 0.2021921796f, 0.2021921796f, 0.2021921796f, 0.2021921796f, 0.2021921796f, 0.2021921796f, 0.2021921796f, 0.2021921796f };

void radix19_fcp_column_later_bwd_avx2_f32(const float *from, const float *no_from, float *to, float *no_to, const float *table, const float *no_table, size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    const char *z = (const char *)from;
    char *out = (char *)to;
    const size_t L = 8 * Ls, S = 8 * OLs;
    const int tail = (int)(count % 4);
    (void)no_to; (void)no_table;
    (void)no_from;
    const char *tw = (const char *)table;
    const size_t next = 8 * Gs - 32 * (count / 4);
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
    for (; OGs; OGs--) {
        for (size_t i = count / 4; i; i--) {
            const __m256 v67 = _mm256_loadu_ps((const float *)(z8 + L3));
            const __m256 v68 = _mm256_loadu_ps((const float *)z8);
            const __m256 v72 = _mm256_sub_ps(v67, v68);
            const __m256 v45 = _mm256_loadu_ps((const float *)(z8 + L));
            const __m256 v46 = _mm256_loadu_ps((const float *)(z8 + 2 * L));
            const __m256 v49 = _mm256_fmadd_ps(v45, K_one, v46);
            const __m256 v47 = every_lane(tw + 64);
            const __m256 v52 = _mm256_mul_ps(v47, v49);
            const __m256 v71 = _mm256_add_ps(v67, v68);
            const __m256 v78 = _mm256_loadu_ps((const float *)(z4 + 2 * L));
            const __m256 v79 = _mm256_loadu_ps((const float *)(z12 + L));
            const __m256 v83 = _mm256_sub_ps(v78, v79);
            const __m256 v23 = _mm256_loadu_ps((const float *)z16);
            const __m256 v24 = _mm256_loadu_ps((const float *)(z + L3));
            const __m256 v28 = _mm256_sub_ps(v23, v24);
            const __m256 v50 = _mm256_sub_ps(v45, v46);
            const __m256 v51 = SWAP(v50);
            const __m256 v29 = SWAP(v28);
            const __m256 v82 = _mm256_add_ps(v78, v79);
            const __m256 v73 = SWAP(v72);
            const __m256 v1 = _mm256_loadu_ps((const float *)(z + L));
            const __m256 v2 = _mm256_loadu_ps((const float *)(z16 + 2 * L));
            const __m256 v6 = _mm256_sub_ps(v1, v2);
            const __m256 v84 = SWAP(v83);
            const __m256 v48 = every_lane(tw + 72);
            const __m256 v53 = _mm256_fnmadd_ps(v48, v51, v52);
            const __m256 v69 = every_lane(tw + 96);
            const __m256 v74 = _mm256_mul_ps(v69, v71);
            const __m256 v27 = _mm256_add_ps(v23, v24);
            const __m256 v12 = _mm256_loadu_ps((const float *)z4);
            const __m256 v13 = _mm256_loadu_ps((const float *)(z12 + L3));
            const __m256 v16 = _mm256_add_ps(v12, v13);
            const __m256 v7 = SWAP(v6);
            const __m256 v54 = _mm256_mul_ps(v47, v51);
            const __m256 v80 = every_lane(tw + 112);
            const __m256 v87 = _mm256_mul_ps(v80, v84);
            const __m256 v17 = _mm256_sub_ps(v12, v13);
            const __m256 v85 = _mm256_mul_ps(v80, v82);
            const __m256 v81 = every_lane(tw + 120);
            const __m256 v88 = _mm256_fmadd_ps(v81, v82, v87);
            const __m256 v76 = _mm256_mul_ps(v69, v73);
            const __m256 v34 = _mm256_loadu_ps((const float *)(z4 + L3));
            const __m256 v35 = _mm256_loadu_ps((const float *)z12);
            const __m256 v38 = _mm256_add_ps(v34, v35);
            const __m256 v5 = _mm256_add_ps(v1, v2);
            const __m256 v86 = _mm256_fnmadd_ps(v81, v84, v85);
            const __m256 v55 = _mm256_fmadd_ps(v48, v49, v54);
            const __m256 v3 = every_lane(tw);
            const __m256 v8 = _mm256_mul_ps(v3, v5);
            const __m256 v39 = _mm256_sub_ps(v34, v35);
            const __m256 v18 = SWAP(v17);
            const __m256 v10 = _mm256_mul_ps(v3, v7);
            const __m256 v4 = every_lane(tw + 8);
            const __m256 v9 = _mm256_fnmadd_ps(v4, v7, v8);
            const __m256 v14 = every_lane(tw + 16);
            const __m256 v19 = _mm256_mul_ps(v14, v16);
            const __m256 v21 = _mm256_mul_ps(v14, v18);
            const __m256 v15 = every_lane(tw + 24);
            const __m256 v22 = _mm256_fmadd_ps(v15, v16, v21);
            const __m256 v11 = _mm256_fmadd_ps(v4, v5, v10);
            const __m256 v40 = SWAP(v39);
            const __m256 v70 = every_lane(tw + 104);
            const __m256 v77 = _mm256_fmadd_ps(v70, v71, v76);
            const __m256 v20 = _mm256_fnmadd_ps(v15, v18, v19);
            const __m256 v36 = every_lane(tw + 48);
            const __m256 v43 = _mm256_mul_ps(v36, v40);
            const __m256 v104 = _mm256_add_ps(v53, v20);
            const __m256 v89 = _mm256_loadu_ps((const float *)(z4 + L));
            const __m256 v90 = _mm256_loadu_ps((const float *)(z12 + 2 * L));
            const __m256 v94 = _mm256_sub_ps(v89, v90);
            const __m256 v120 = _mm256_sub_ps(v20, v86);
            const __m256 v93 = _mm256_add_ps(v89, v90);
            const __m256 v75 = _mm256_fnmadd_ps(v70, v73, v74);
            const __m256 v37 = every_lane(tw + 56);
            const __m256 v44 = _mm256_fmadd_ps(v37, v38, v43);
            const __m256 v41 = _mm256_mul_ps(v36, v38);
            const __m256 v160 = _mm256_add_ps(v44, v11);
            const __m256 v161 = _mm256_add_ps(v160, v77);
            const __m256 v56 = _mm256_loadu_ps((const float *)(z16 + L));
            const __m256 v57 = _mm256_loadu_ps((const float *)(z + 2 * L));
            const __m256 v61 = _mm256_sub_ps(v56, v57);
            const __m256 v62 = SWAP(v61);
            const __m256 v60 = _mm256_add_ps(v56, v57);
            const __m256 v175 = _mm256_sub_ps(v44, v77);
            const __m256 v117 = _mm256_sub_ps(v53, v86);
            const __m256 v123 = _mm256_fmadd_ps(v117, K_one, v120);
            const __m256 v91 = every_lane(tw + 128);
            const __m256 v96 = _mm256_mul_ps(v91, v93);
            const __m256 v118 = _mm256_sub_ps(v9, v75);
            const __m256 v178 = _mm256_sub_ps(v11, v77);
            const __m256 v42 = _mm256_fnmadd_ps(v37, v40, v41);
            const __m256 v95 = SWAP(v94);
            const __m256 v100 = _mm256_add_ps(v42, v9);
            const __m256 v181 = _mm256_add_ps(v175, v178);
            const __m256 v101 = _mm256_add_ps(v100, v75);
            const __m256 v58 = every_lane(tw + 80);
            const __m256 v65 = _mm256_mul_ps(v58, v62);
            const __m256 v63 = _mm256_mul_ps(v58, v60);
            const __m256 v59 = every_lane(tw + 88);
            const __m256 v64 = _mm256_fnmadd_ps(v59, v62, v63);
            const __m256 v66 = _mm256_fmadd_ps(v59, v60, v65);
            const __m256 v115 = _mm256_sub_ps(v42, v75);
            const __m256 v25 = every_lane(tw + 32);
            const __m256 v30 = _mm256_mul_ps(v25, v27);
            const __m256 v32 = _mm256_mul_ps(v25, v29);
            const __m256 v98 = _mm256_mul_ps(v91, v95);
            const __m256 v26 = every_lane(tw + 40);
            const __m256 v31 = _mm256_fnmadd_ps(v26, v29, v30);
            const __m256 v92 = every_lane(tw + 136);
            const __m256 v97 = _mm256_fnmadd_ps(v92, v95, v96);
            const __m256 v119 = _mm256_sub_ps(v64, v31);
            const __m256 v0 = _mm256_loadu_ps((const float *)z);
            const __m256 v109 = _mm256_fnmadd_ps(K_2, v101, v0);
            const __m256 v102 = _mm256_add_ps(v97, v64);
            const __m256 v33 = _mm256_fmadd_ps(v26, v27, v32);
            const __m256 v121 = _mm256_fmadd_ps(v115, K_one, v118);
            const __m256 v103 = _mm256_add_ps(v102, v31);
            const __m256 v99 = _mm256_fmadd_ps(v92, v93, v98);
            const __m256 v106 = _mm256_fnmadd_ps(K_0, v101, v0);
            const __m256 v112 = _mm256_fmadd_ps(K_1, v101, v0);
            const __m256 v113 = _mm256_fnmadd_ps(K_2, v103, v112);
            const __m256 v110 = _mm256_fnmadd_ps(K_0, v103, v109);
            const __m256 v157 = _mm256_add_ps(v0, v101);
            const __m256 v116 = _mm256_fmsub_ps(v97, K_one, v31);
            const __m256 v105 = _mm256_fmadd_ps(v104, K_one, v86);
            const __m256 v162 = _mm256_add_ps(v66, v33);
            const __m256 v179 = _mm256_sub_ps(v33, v99);
            const __m256 v107 = _mm256_fmadd_ps(K_1, v103, v106);
            const __m256 v163 = _mm256_add_ps(v162, v99);
            const __m256 v108 = _mm256_fnmadd_ps(K_2, v105, v107);
            const __m256 v158 = _mm256_fmadd_ps(v157, K_one, v103);
            const __m256 v114 = _mm256_fnmadd_ps(K_0, v105, v113);
            const __m256 v146 = _mm256_fmadd_ps(K_15, v121, v114);
            const __m256 v159 = _mm256_add_ps(v158, v105);
            const __m256 v124 = _mm256_fnmadd_ps(K_3, v121, v108);
            const __m256 v176 = _mm256_sub_ps(v66, v99);
            const __m256 v111 = _mm256_fmadd_ps(K_1, v105, v110);
            const __m256 v122 = _mm256_add_ps(v116, v119);
            const __m256 v125 = _mm256_fnmadd_ps(K_4, v122, v124);
            const __m256 v169 = _mm256_mul_ps(J_19, v161);
            const __m256 v182 = _mm256_add_ps(v176, v179);
            const __m256 v135 = _mm256_fnmadd_ps(K_13, v121, v111);
            const __m256 v180 = _mm256_sub_ps(v55, v22);
            const __m256 v147 = _mm256_fnmadd_ps(K_13, v122, v146);
            const __m256 v170 = _mm256_fmadd_ps(J_17, v163, v169);
            const __m256 v164 = _mm256_fmadd_ps(v88, K_one, v55);
            _mm256_storeu_ps((float *)out, v159);
            const __m256 v172 = _mm256_mul_ps(J_20, v161);
            const __m256 v166 = _mm256_mul_ps(J_17, v161);
            const __m256 v165 = _mm256_fmadd_ps(v164, K_one, v22);
            const __m256 v167 = _mm256_fnmadd_ps(J_18, v163, v166);
            const __m256 v173 = _mm256_fmadd_ps(J_19, v163, v172);
            const __m256 v136 = _mm256_fnmadd_ps(K_3, v122, v135);
            const __m256 v174 = _mm256_fmadd_ps(J_17, v165, v173);
            const __m256 v168 = _mm256_fmadd_ps(J_19, v165, v167);
            const __m256 v126 = _mm256_fnmadd_ps(K_5, v123, v125);
            const __m256 v137 = _mm256_fnmadd_ps(K_4, v123, v136);
            const __m256 v148 = _mm256_fnmadd_ps(K_3, v123, v147);
            const __m256 v206 = _mm256_fnmadd_ps(J_32, v181, v174);
            const __m256 v141 = _mm256_fmadd_ps(K_14, v115, v137);
            const __m256 v142 = _mm256_fnmadd_ps(K_9, v116, v141);
            const __m256 v171 = _mm256_fnmadd_ps(J_18, v165, v170);
            const __m256 v138 = _mm256_fnmadd_ps(K_11, v118, v137);
            const __m256 v130 = _mm256_fnmadd_ps(K_9, v115, v126);
            const __m256 v131 = _mm256_fmadd_ps(K_10, v116, v130);
            const __m256 v152 = _mm256_fmadd_ps(K_16, v115, v148);
            const __m256 v184 = _mm256_fmadd_ps(J_21, v181, v168);
            const __m256 v149 = _mm256_fnmadd_ps(K_10, v118, v148);
            const __m256 v185 = _mm256_fnmadd_ps(J_22, v182, v184);
            const __m256 v195 = _mm256_fmadd_ps(J_30, v181, v171);
            const __m256 v153 = _mm256_fmadd_ps(K_14, v116, v152);
            const __m256 v177 = _mm256_sub_ps(v88, v22);
            const __m256 v127 = _mm256_fmadd_ps(K_6, v118, v126);
            const __m256 v196 = _mm256_fmadd_ps(J_21, v182, v195);
            const __m256 v183 = _mm256_add_ps(v177, v180);
            const __m256 v132 = _mm256_fmadd_ps(K_11, v117, v131);
            const __m256 v207 = _mm256_fmadd_ps(J_30, v182, v206);
            const __m256 v150 = _mm256_fnmadd_ps(K_11, v119, v149);
            const __m256 v186 = _mm256_fnmadd_ps(J_23, v183, v185);
            const __m256 v197 = _mm256_fnmadd_ps(J_22, v183, v196);
            const __m256 v143 = _mm256_fmadd_ps(K_10, v117, v142);
            const __m256 v139 = _mm256_fmadd_ps(K_6, v119, v138);
            const __m256 v208 = _mm256_fmadd_ps(J_21, v183, v207);
            const __m256 v128 = _mm256_fmadd_ps(K_7, v119, v127);
            const __m256 v151 = _mm256_fmadd_ps(K_6, v120, v150);
            const __m256 v140 = _mm256_fmadd_ps(K_7, v120, v139);
            const __m256 v129 = _mm256_fmadd_ps(K_8, v120, v128);
            const __m256 v201 = _mm256_fmadd_ps(J_31, v175, v197);
            const __m256 v154 = _mm256_fnmadd_ps(K_9, v117, v153);
            const __m256 v202 = _mm256_fmadd_ps(J_27, v176, v201);
            const __m256 v190 = _mm256_fmadd_ps(J_27, v175, v186);
            const __m256 v155 = _mm256_add_ps(v151, v154);
            const __m256 v191 = _mm256_fmadd_ps(J_28, v176, v190);
            const __m256 v198 = _mm256_fnmadd_ps(J_29, v178, v197);
            const __m256 v212 = _mm256_fmadd_ps(J_33, v175, v208);
            const __m256 v213 = _mm256_fmadd_ps(J_31, v176, v212);
            const __m256 v192 = _mm256_fmadd_ps(J_29, v177, v191);
            const __m256 v203 = _mm256_fmadd_ps(J_28, v177, v202);
            const __m256 v187 = _mm256_fnmadd_ps(J_24, v178, v186);
            const __m256 v214 = _mm256_fmadd_ps(J_27, v177, v213);
            const __m256 v188 = _mm256_fmadd_ps(J_25, v179, v187);
            const __m256 v209 = _mm256_fnmadd_ps(J_28, v178, v208);
            const __m256 v210 = _mm256_fnmadd_ps(J_29, v179, v209);
            const __m256 v218 = _mm256_sub_ps(v129, v192);
            const __m256 v199 = _mm256_fnmadd_ps(J_24, v179, v198);
            const __m256 v211 = _mm256_fnmadd_ps(J_24, v180, v210);
            _mm256_storeu_ps((float *)(out16 + 2 * S), v218);
            const __m256 v133 = _mm256_add_ps(v129, v132);
            const __m256 v200 = _mm256_fmadd_ps(J_25, v180, v199);
            const __m256 v221 = _mm256_add_ps(v143, v203);
            const __m256 v232 = _mm256_sub_ps(v154, v211);
            const __m256 v217 = _mm256_add_ps(v129, v192);
            _mm256_storeu_ps((float *)(out + S), v217);
            const __m256 v231 = _mm256_add_ps(v154, v211);
            _mm256_storeu_ps((float *)(out4 + 2 * S), v221);
            const __m256 v227 = _mm256_add_ps(v140, v200);
            const __m256 v144 = _mm256_add_ps(v140, v143);
            const __m256 v189 = _mm256_fmadd_ps(J_26, v180, v188);
            _mm256_storeu_ps((float *)out16, v231);
            const __m256 v156 = _mm256_fmsub_ps(K_12, v114, v155);
            const __m256 v215 = _mm256_add_ps(v211, v214);
            const __m256 v226 = _mm256_sub_ps(v156, v214);
            const __m256 v216 = _mm256_fmsub_ps(K_12, v174, v215);
            const __m256 v228 = _mm256_sub_ps(v140, v200);
            const __m256 v204 = _mm256_add_ps(v200, v203);
            const __m256 v205 = _mm256_fmsub_ps(K_12, v171, v204);
            const __m256 v145 = _mm256_fmsub_ps(K_12, v111, v144);
            const __m256 v225 = _mm256_fmadd_ps(v156, K_one, v214);
            _mm256_storeu_ps((float *)(out16 + S), v225);
            const __m256 v134 = _mm256_fmsub_ps(K_12, v108, v133);
            const __m256 v224 = _mm256_sub_ps(v134, v189);
            const __m256 v222 = _mm256_sub_ps(v143, v203);
            const __m256 v193 = _mm256_add_ps(v189, v192);
            _mm256_storeu_ps((float *)out8, v224);
            const __m256 v220 = _mm256_sub_ps(v151, v216);
            _mm256_storeu_ps((float *)(out12 + 2 * S), v220);
            _mm256_storeu_ps((float *)(out + S3), v232);
            const __m256 v234 = _mm256_sub_ps(v145, v205);
            const __m256 v233 = _mm256_fmadd_ps(v145, K_one, v205);
            const __m256 v219 = _mm256_fmadd_ps(v151, K_one, v216);
            const __m256 v223 = _mm256_fmadd_ps(v134, K_one, v189);
            _mm256_storeu_ps((float *)(out8 + S3), v223);
            _mm256_storeu_ps((float *)(out12 + S), v222);
            _mm256_storeu_ps((float *)(out + 2 * S), v226);
            const __m256 v194 = _mm256_fmsub_ps(K_12, v168, v193);
            _mm256_storeu_ps((float *)(out8 + 2 * S), v228);
            _mm256_storeu_ps((float *)(out8 + S), v227);
            const __m256 v229 = _mm256_fmadd_ps(v132, K_one, v194);
            _mm256_storeu_ps((float *)(out4 + S), v219);
            const __m256 v230 = _mm256_fmsub_ps(v132, K_one, v194);
            _mm256_storeu_ps((float *)out4, v233);
            _mm256_storeu_ps((float *)(out4 + S3), v229);
            _mm256_storeu_ps((float *)out12, v230);
            _mm256_storeu_ps((float *)(out12 + S3), v234);
            z += 32; z4 += 32; z8 += 32; z12 += 32; z16 += 32; out += 32; out4 += 32; out8 += 32; out12 += 32; out16 += 32;
        }
        if (tail) {
            const __m256 v1 = load_first((const float *)(z + L), tail);
            const __m256 v2 = load_first((const float *)(z16 + 2 * L), tail);
            const __m256 v5 = _mm256_add_ps(v1, v2);
            const __m256 v6 = _mm256_sub_ps(v1, v2);
            const __m256 v7 = SWAP(v6);
            const __m256 v3 = every_lane(tw);
            const __m256 v8 = _mm256_mul_ps(v3, v5);
            const __m256 v4 = every_lane(tw + 8);
            const __m256 v9 = _mm256_fnmadd_ps(v4, v7, v8);
            const __m256 v10 = _mm256_mul_ps(v3, v7);
            const __m256 v11 = _mm256_fmadd_ps(v4, v5, v10);
            const __m256 v12 = load_first((const float *)z4, tail);
            const __m256 v13 = load_first((const float *)(z12 + L3), tail);
            const __m256 v16 = _mm256_add_ps(v12, v13);
            const __m256 v17 = _mm256_sub_ps(v12, v13);
            const __m256 v18 = SWAP(v17);
            const __m256 v14 = every_lane(tw + 16);
            const __m256 v19 = _mm256_mul_ps(v14, v16);
            const __m256 v15 = every_lane(tw + 24);
            const __m256 v20 = _mm256_fnmadd_ps(v15, v18, v19);
            const __m256 v21 = _mm256_mul_ps(v14, v18);
            const __m256 v22 = _mm256_fmadd_ps(v15, v16, v21);
            const __m256 v23 = load_first((const float *)z16, tail);
            const __m256 v24 = load_first((const float *)(z + L3), tail);
            const __m256 v27 = _mm256_add_ps(v23, v24);
            const __m256 v28 = _mm256_sub_ps(v23, v24);
            const __m256 v29 = SWAP(v28);
            const __m256 v25 = every_lane(tw + 32);
            const __m256 v30 = _mm256_mul_ps(v25, v27);
            const __m256 v26 = every_lane(tw + 40);
            const __m256 v31 = _mm256_fnmadd_ps(v26, v29, v30);
            const __m256 v32 = _mm256_mul_ps(v25, v29);
            const __m256 v33 = _mm256_fmadd_ps(v26, v27, v32);
            const __m256 v34 = load_first((const float *)(z4 + L3), tail);
            const __m256 v35 = load_first((const float *)z12, tail);
            const __m256 v38 = _mm256_add_ps(v34, v35);
            const __m256 v39 = _mm256_sub_ps(v34, v35);
            const __m256 v40 = SWAP(v39);
            const __m256 v36 = every_lane(tw + 48);
            const __m256 v41 = _mm256_mul_ps(v36, v38);
            const __m256 v37 = every_lane(tw + 56);
            const __m256 v42 = _mm256_fnmadd_ps(v37, v40, v41);
            const __m256 v43 = _mm256_mul_ps(v36, v40);
            const __m256 v44 = _mm256_fmadd_ps(v37, v38, v43);
            const __m256 v45 = load_first((const float *)(z8 + L), tail);
            const __m256 v46 = load_first((const float *)(z8 + 2 * L), tail);
            const __m256 v49 = _mm256_add_ps(v45, v46);
            const __m256 v50 = _mm256_sub_ps(v45, v46);
            const __m256 v51 = SWAP(v50);
            const __m256 v47 = every_lane(tw + 64);
            const __m256 v52 = _mm256_mul_ps(v47, v49);
            const __m256 v48 = every_lane(tw + 72);
            const __m256 v53 = _mm256_fnmadd_ps(v48, v51, v52);
            const __m256 v54 = _mm256_mul_ps(v47, v51);
            const __m256 v55 = _mm256_fmadd_ps(v48, v49, v54);
            const __m256 v56 = load_first((const float *)(z16 + L), tail);
            const __m256 v57 = load_first((const float *)(z + 2 * L), tail);
            const __m256 v60 = _mm256_add_ps(v56, v57);
            const __m256 v61 = _mm256_sub_ps(v56, v57);
            const __m256 v62 = SWAP(v61);
            const __m256 v58 = every_lane(tw + 80);
            const __m256 v63 = _mm256_mul_ps(v58, v60);
            const __m256 v59 = every_lane(tw + 88);
            const __m256 v64 = _mm256_fnmadd_ps(v59, v62, v63);
            const __m256 v65 = _mm256_mul_ps(v58, v62);
            const __m256 v66 = _mm256_fmadd_ps(v59, v60, v65);
            const __m256 v67 = load_first((const float *)(z8 + L3), tail);
            const __m256 v68 = load_first((const float *)z8, tail);
            const __m256 v71 = _mm256_add_ps(v67, v68);
            const __m256 v72 = _mm256_sub_ps(v67, v68);
            const __m256 v73 = SWAP(v72);
            const __m256 v69 = every_lane(tw + 96);
            const __m256 v74 = _mm256_mul_ps(v69, v71);
            const __m256 v70 = every_lane(tw + 104);
            const __m256 v75 = _mm256_fnmadd_ps(v70, v73, v74);
            const __m256 v76 = _mm256_mul_ps(v69, v73);
            const __m256 v77 = _mm256_fmadd_ps(v70, v71, v76);
            const __m256 v78 = load_first((const float *)(z4 + 2 * L), tail);
            const __m256 v79 = load_first((const float *)(z12 + L), tail);
            const __m256 v82 = _mm256_add_ps(v78, v79);
            const __m256 v83 = _mm256_sub_ps(v78, v79);
            const __m256 v84 = SWAP(v83);
            const __m256 v80 = every_lane(tw + 112);
            const __m256 v85 = _mm256_mul_ps(v80, v82);
            const __m256 v81 = every_lane(tw + 120);
            const __m256 v86 = _mm256_fnmadd_ps(v81, v84, v85);
            const __m256 v87 = _mm256_mul_ps(v80, v84);
            const __m256 v88 = _mm256_fmadd_ps(v81, v82, v87);
            const __m256 v89 = load_first((const float *)(z4 + L), tail);
            const __m256 v90 = load_first((const float *)(z12 + 2 * L), tail);
            const __m256 v93 = _mm256_add_ps(v89, v90);
            const __m256 v94 = _mm256_sub_ps(v89, v90);
            const __m256 v95 = SWAP(v94);
            const __m256 v91 = every_lane(tw + 128);
            const __m256 v96 = _mm256_mul_ps(v91, v93);
            const __m256 v92 = every_lane(tw + 136);
            const __m256 v97 = _mm256_fnmadd_ps(v92, v95, v96);
            const __m256 v98 = _mm256_mul_ps(v91, v95);
            const __m256 v99 = _mm256_fmadd_ps(v92, v93, v98);
            const __m256 v100 = _mm256_add_ps(v42, v9);
            const __m256 v101 = _mm256_add_ps(v100, v75);
            const __m256 v102 = _mm256_add_ps(v97, v64);
            const __m256 v103 = _mm256_add_ps(v102, v31);
            const __m256 v104 = _mm256_add_ps(v53, v20);
            const __m256 v105 = _mm256_add_ps(v104, v86);
            const __m256 v0 = load_first((const float *)z, tail);
            const __m256 v106 = _mm256_fnmadd_ps(K_0, v101, v0);
            const __m256 v107 = _mm256_fmadd_ps(K_1, v103, v106);
            const __m256 v108 = _mm256_fnmadd_ps(K_2, v105, v107);
            const __m256 v109 = _mm256_fnmadd_ps(K_2, v101, v0);
            const __m256 v110 = _mm256_fnmadd_ps(K_0, v103, v109);
            const __m256 v111 = _mm256_fmadd_ps(K_1, v105, v110);
            const __m256 v112 = _mm256_fmadd_ps(K_1, v101, v0);
            const __m256 v113 = _mm256_fnmadd_ps(K_2, v103, v112);
            const __m256 v114 = _mm256_fnmadd_ps(K_0, v105, v113);
            const __m256 v115 = _mm256_sub_ps(v42, v75);
            const __m256 v116 = _mm256_sub_ps(v97, v31);
            const __m256 v117 = _mm256_sub_ps(v53, v86);
            const __m256 v118 = _mm256_sub_ps(v9, v75);
            const __m256 v119 = _mm256_sub_ps(v64, v31);
            const __m256 v120 = _mm256_sub_ps(v20, v86);
            const __m256 v121 = _mm256_add_ps(v115, v118);
            const __m256 v122 = _mm256_add_ps(v116, v119);
            const __m256 v123 = _mm256_add_ps(v117, v120);
            const __m256 v124 = _mm256_fnmadd_ps(K_3, v121, v108);
            const __m256 v125 = _mm256_fnmadd_ps(K_4, v122, v124);
            const __m256 v126 = _mm256_fnmadd_ps(K_5, v123, v125);
            const __m256 v127 = _mm256_fmadd_ps(K_6, v118, v126);
            const __m256 v128 = _mm256_fmadd_ps(K_7, v119, v127);
            const __m256 v129 = _mm256_fmadd_ps(K_8, v120, v128);
            const __m256 v130 = _mm256_fnmadd_ps(K_9, v115, v126);
            const __m256 v131 = _mm256_fmadd_ps(K_10, v116, v130);
            const __m256 v132 = _mm256_fmadd_ps(K_11, v117, v131);
            const __m256 v133 = _mm256_add_ps(v129, v132);
            const __m256 v134 = _mm256_fmsub_ps(K_12, v108, v133);
            const __m256 v135 = _mm256_fnmadd_ps(K_13, v121, v111);
            const __m256 v136 = _mm256_fnmadd_ps(K_3, v122, v135);
            const __m256 v137 = _mm256_fnmadd_ps(K_4, v123, v136);
            const __m256 v138 = _mm256_fnmadd_ps(K_11, v118, v137);
            const __m256 v139 = _mm256_fmadd_ps(K_6, v119, v138);
            const __m256 v140 = _mm256_fmadd_ps(K_7, v120, v139);
            const __m256 v141 = _mm256_fmadd_ps(K_14, v115, v137);
            const __m256 v142 = _mm256_fnmadd_ps(K_9, v116, v141);
            const __m256 v143 = _mm256_fmadd_ps(K_10, v117, v142);
            const __m256 v144 = _mm256_add_ps(v140, v143);
            const __m256 v145 = _mm256_fmsub_ps(K_12, v111, v144);
            const __m256 v146 = _mm256_fmadd_ps(K_15, v121, v114);
            const __m256 v147 = _mm256_fnmadd_ps(K_13, v122, v146);
            const __m256 v148 = _mm256_fnmadd_ps(K_3, v123, v147);
            const __m256 v149 = _mm256_fnmadd_ps(K_10, v118, v148);
            const __m256 v150 = _mm256_fnmadd_ps(K_11, v119, v149);
            const __m256 v151 = _mm256_fmadd_ps(K_6, v120, v150);
            const __m256 v152 = _mm256_fmadd_ps(K_16, v115, v148);
            const __m256 v153 = _mm256_fmadd_ps(K_14, v116, v152);
            const __m256 v154 = _mm256_fnmadd_ps(K_9, v117, v153);
            const __m256 v155 = _mm256_add_ps(v151, v154);
            const __m256 v156 = _mm256_fmsub_ps(K_12, v114, v155);
            const __m256 v157 = _mm256_add_ps(v0, v101);
            const __m256 v158 = _mm256_add_ps(v157, v103);
            const __m256 v159 = _mm256_add_ps(v158, v105);
            store_first((float *)out, v159, tail);
            const __m256 v160 = _mm256_add_ps(v44, v11);
            const __m256 v161 = _mm256_add_ps(v160, v77);
            const __m256 v162 = _mm256_add_ps(v66, v33);
            const __m256 v163 = _mm256_add_ps(v162, v99);
            const __m256 v164 = _mm256_add_ps(v88, v55);
            const __m256 v165 = _mm256_add_ps(v164, v22);
            const __m256 v166 = _mm256_mul_ps(J_17, v161);
            const __m256 v167 = _mm256_fnmadd_ps(J_18, v163, v166);
            const __m256 v168 = _mm256_fmadd_ps(J_19, v165, v167);
            const __m256 v169 = _mm256_mul_ps(J_19, v161);
            const __m256 v170 = _mm256_fmadd_ps(J_17, v163, v169);
            const __m256 v171 = _mm256_fnmadd_ps(J_18, v165, v170);
            const __m256 v172 = _mm256_mul_ps(J_20, v161);
            const __m256 v173 = _mm256_fmadd_ps(J_19, v163, v172);
            const __m256 v174 = _mm256_fmadd_ps(J_17, v165, v173);
            const __m256 v175 = _mm256_sub_ps(v44, v77);
            const __m256 v176 = _mm256_sub_ps(v66, v99);
            const __m256 v177 = _mm256_sub_ps(v88, v22);
            const __m256 v178 = _mm256_sub_ps(v11, v77);
            const __m256 v179 = _mm256_sub_ps(v33, v99);
            const __m256 v180 = _mm256_sub_ps(v55, v22);
            const __m256 v181 = _mm256_add_ps(v175, v178);
            const __m256 v182 = _mm256_add_ps(v176, v179);
            const __m256 v183 = _mm256_add_ps(v177, v180);
            const __m256 v184 = _mm256_fmadd_ps(J_21, v181, v168);
            const __m256 v185 = _mm256_fnmadd_ps(J_22, v182, v184);
            const __m256 v186 = _mm256_fnmadd_ps(J_23, v183, v185);
            const __m256 v187 = _mm256_fnmadd_ps(J_24, v178, v186);
            const __m256 v188 = _mm256_fmadd_ps(J_25, v179, v187);
            const __m256 v189 = _mm256_fmadd_ps(J_26, v180, v188);
            const __m256 v190 = _mm256_fmadd_ps(J_27, v175, v186);
            const __m256 v191 = _mm256_fmadd_ps(J_28, v176, v190);
            const __m256 v192 = _mm256_fmadd_ps(J_29, v177, v191);
            const __m256 v193 = _mm256_add_ps(v189, v192);
            const __m256 v194 = _mm256_fmsub_ps(K_12, v168, v193);
            const __m256 v195 = _mm256_fmadd_ps(J_30, v181, v171);
            const __m256 v196 = _mm256_fmadd_ps(J_21, v182, v195);
            const __m256 v197 = _mm256_fnmadd_ps(J_22, v183, v196);
            const __m256 v198 = _mm256_fnmadd_ps(J_29, v178, v197);
            const __m256 v199 = _mm256_fnmadd_ps(J_24, v179, v198);
            const __m256 v200 = _mm256_fmadd_ps(J_25, v180, v199);
            const __m256 v201 = _mm256_fmadd_ps(J_31, v175, v197);
            const __m256 v202 = _mm256_fmadd_ps(J_27, v176, v201);
            const __m256 v203 = _mm256_fmadd_ps(J_28, v177, v202);
            const __m256 v204 = _mm256_add_ps(v200, v203);
            const __m256 v205 = _mm256_fmsub_ps(K_12, v171, v204);
            const __m256 v206 = _mm256_fnmadd_ps(J_32, v181, v174);
            const __m256 v207 = _mm256_fmadd_ps(J_30, v182, v206);
            const __m256 v208 = _mm256_fmadd_ps(J_21, v183, v207);
            const __m256 v209 = _mm256_fnmadd_ps(J_28, v178, v208);
            const __m256 v210 = _mm256_fnmadd_ps(J_29, v179, v209);
            const __m256 v211 = _mm256_fnmadd_ps(J_24, v180, v210);
            const __m256 v212 = _mm256_fmadd_ps(J_33, v175, v208);
            const __m256 v213 = _mm256_fmadd_ps(J_31, v176, v212);
            const __m256 v214 = _mm256_fmadd_ps(J_27, v177, v213);
            const __m256 v215 = _mm256_add_ps(v211, v214);
            const __m256 v216 = _mm256_fmsub_ps(K_12, v174, v215);
            const __m256 v217 = _mm256_add_ps(v129, v192);
            const __m256 v218 = _mm256_sub_ps(v129, v192);
            store_first((float *)(out + S), v217, tail);
            store_first((float *)(out16 + 2 * S), v218, tail);
            const __m256 v219 = _mm256_add_ps(v151, v216);
            const __m256 v220 = _mm256_sub_ps(v151, v216);
            store_first((float *)(out4 + S), v219, tail);
            store_first((float *)(out12 + 2 * S), v220, tail);
            const __m256 v221 = _mm256_add_ps(v143, v203);
            const __m256 v222 = _mm256_sub_ps(v143, v203);
            store_first((float *)(out4 + 2 * S), v221, tail);
            store_first((float *)(out12 + S), v222, tail);
            const __m256 v223 = _mm256_add_ps(v134, v189);
            const __m256 v224 = _mm256_sub_ps(v134, v189);
            store_first((float *)(out8 + S3), v223, tail);
            store_first((float *)out8, v224, tail);
            const __m256 v225 = _mm256_add_ps(v156, v214);
            const __m256 v226 = _mm256_sub_ps(v156, v214);
            store_first((float *)(out16 + S), v225, tail);
            store_first((float *)(out + 2 * S), v226, tail);
            const __m256 v227 = _mm256_add_ps(v140, v200);
            const __m256 v228 = _mm256_sub_ps(v140, v200);
            store_first((float *)(out8 + S), v227, tail);
            store_first((float *)(out8 + 2 * S), v228, tail);
            const __m256 v229 = _mm256_add_ps(v132, v194);
            const __m256 v230 = _mm256_sub_ps(v132, v194);
            store_first((float *)(out4 + S3), v229, tail);
            store_first((float *)out12, v230, tail);
            const __m256 v231 = _mm256_add_ps(v154, v211);
            const __m256 v232 = _mm256_sub_ps(v154, v211);
            store_first((float *)out16, v231, tail);
            store_first((float *)(out + S3), v232, tail);
            const __m256 v233 = _mm256_add_ps(v145, v205);
            const __m256 v234 = _mm256_sub_ps(v145, v205);
            store_first((float *)out4, v233, tail);
            store_first((float *)(out12 + S3), v234, tail);
        }
        z += next; z4 += next; z8 += next; z12 += next; z16 += next; out += next; out4 += next; out8 += next; out12 += next; out16 += next; tw += 144;
    }
}
