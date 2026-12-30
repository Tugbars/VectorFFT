/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix11_fcp_column_later_bwd_avx512_f32 - a later stage of FCP over the columns of a plane, of
 * radix 11.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   The butterflies of OGs digits, Gs complex values apart: 11 rows each, of count columns, which
 *   are neighbours in the rows. Ls and OLs are the distances of the legs in the input and in the
 *   output, in complex values. The two may be one array where the distances are the same.
 *   table holds a record of 10 constants for every digit, 8 bytes each, the cosine and the sine
 *   of the twiddle of each pair of legs: vfft_fcp_column_table in src/core/il/rank1/il_flatcp.h
 *   writes it. All columns of a row have the same twiddles.
 *   The digits are signed: leg 11 - k stands for the digit -k, and its twiddle is the conjugate
 *   of leg k's. The two are added and subtracted first, and then the sum and the difference are
 *   each multiplied by the cosine and by the sine of the twiddle.
 *   The backward transform reads the same table as the forward one: the signs of the imaginary
 *   parts are in the operations.
 *
 * Figures, one turn of the loop: 8 columns
 *   register width         512 bits (zmm): 16 floats in a register, 32 registers
 *   arithmetic             95: 25 add/sub, 15 mul, 55 fused multiply-add, 0 sign flips
 *   shuffles               5
 *   loads / stores         11 / 11, and 10 broadcasts of a scalar
 *   values alive at once   15 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_fcp.exe --isa avx512_f32 --kernel radix11_fcp_column_later_bwd_avx512_f32
 */
#include <immintrin.h>
#include <stddef.h>
/* a shuffle within the 16-byte lanes */
#define SWAP(a) _mm512_permute_ps(a, 0xB1)
/* the value at p in all eight places of the vector */
static inline __attribute__((always_inline)) __m512 every_lane(const char *p)
{
    return _mm512_castsi512_ps(_mm512_broadcastq_epi64(_mm_loadl_epi64((const __m128i *)p)));
}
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
static const __m512 J_10 = { -0.909631995f, 0.909631995f, -0.909631995f, 0.909631995f, -0.909631995f, 0.909631995f, -0.909631995f, 0.909631995f, -0.909631995f, 0.909631995f, -0.909631995f, 0.909631995f, -0.909631995f, 0.909631995f, -0.909631995f, 0.909631995f };
static const __m512 J_5 = { -0.54064082f, 0.54064082f, -0.54064082f, 0.54064082f, -0.54064082f, 0.54064082f, -0.54064082f, 0.54064082f, -0.54064082f, 0.54064082f, -0.54064082f, 0.54064082f, -0.54064082f, 0.54064082f, -0.54064082f, 0.54064082f };
static const __m512 J_6 = { -0.98982144f, 0.98982144f, -0.98982144f, 0.98982144f, -0.98982144f, 0.98982144f, -0.98982144f, 0.98982144f, -0.98982144f, 0.98982144f, -0.98982144f, 0.98982144f, -0.98982144f, 0.98982144f, -0.98982144f, 0.98982144f };
static const __m512 J_7 = { 0.909631995f, -0.909631995f, 0.909631995f, -0.909631995f, 0.909631995f, -0.909631995f, 0.909631995f, -0.909631995f, 0.909631995f, -0.909631995f, 0.909631995f, -0.909631995f, 0.909631995f, -0.909631995f, 0.909631995f, -0.909631995f };
static const __m512 J_8 = { -0.28173256f, 0.28173256f, -0.28173256f, 0.28173256f, -0.28173256f, 0.28173256f, -0.28173256f, 0.28173256f, -0.28173256f, 0.28173256f, -0.28173256f, 0.28173256f, -0.28173256f, 0.28173256f, -0.28173256f, 0.28173256f };
static const __m512 J_9 = { -0.7557496f, 0.7557496f, -0.7557496f, 0.7557496f, -0.7557496f, 0.7557496f, -0.7557496f, 0.7557496f, -0.7557496f, 0.7557496f, -0.7557496f, 0.7557496f, -0.7557496f, 0.7557496f, -0.7557496f, 0.7557496f };
static const __m512 K_0 = { 0.8412535f, 0.8412535f, 0.8412535f, 0.8412535f, 0.8412535f, 0.8412535f, 0.8412535f, 0.8412535f, 0.8412535f, 0.8412535f, 0.8412535f, 0.8412535f, 0.8412535f, 0.8412535f, 0.8412535f, 0.8412535f };
static const __m512 K_1 = { 0.14231484f, 0.14231484f, 0.14231484f, 0.14231484f, 0.14231484f, 0.14231484f, 0.14231484f, 0.14231484f, 0.14231484f, 0.14231484f, 0.14231484f, 0.14231484f, 0.14231484f, 0.14231484f, 0.14231484f, 0.14231484f };
static const __m512 K_2 = { 0.41541501f, 0.41541501f, 0.41541501f, 0.41541501f, 0.41541501f, 0.41541501f, 0.41541501f, 0.41541501f, 0.41541501f, 0.41541501f, 0.41541501f, 0.41541501f, 0.41541501f, 0.41541501f, 0.41541501f, 0.41541501f };
static const __m512 K_3 = { 0.959493f, 0.959493f, 0.959493f, 0.959493f, 0.959493f, 0.959493f, 0.959493f, 0.959493f, 0.959493f, 0.959493f, 0.959493f, 0.959493f, 0.959493f, 0.959493f, 0.959493f, 0.959493f };
static const __m512 K_4 = { 0.65486073f, 0.65486073f, 0.65486073f, 0.65486073f, 0.65486073f, 0.65486073f, 0.65486073f, 0.65486073f, 0.65486073f, 0.65486073f, 0.65486073f, 0.65486073f, 0.65486073f, 0.65486073f, 0.65486073f, 0.65486073f };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix11_fcp_column_later_bwd_avx512_f32(const float *from, const float *no_from, float *to, float *no_to, const float *table, const float *no_table, size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    const char *z = (const char *)from;
    char *out = (char *)to;
    const size_t L = 8 * Ls, S = 8 * OLs;
    const int tail = (int)(count % 8);
    (void)no_to; (void)no_table;
    (void)no_from;
    const char *tw = (const char *)table;
    const size_t next = 8 * Gs - 64 * (count / 8);
    const size_t L3 = 3 * L;
    const size_t S3 = 3 * S;
    const char *z4 = z + 4 * L;
    const char *z8 = z + 8 * L;
    char *out4 = out + 4 * S;
    char *out8 = out + 8 * S;
    for (; OGs; OGs--) {
        for (size_t i = count / 8; i; i--) {
            const __m512 v1 = _mm512_loadu_ps((const float *)(z + L));
            const __m512 v2 = _mm512_loadu_ps((const float *)(z8 + 2 * L));
            const __m512 v5 = _mm512_add_ps(v1, v2);
            const __m512 v6 = _mm512_sub_ps(v1, v2);
            const __m512 v7 = SWAP(v6);
            const __m512 v3 = every_lane(tw);
            const __m512 v8 = _mm512_mul_ps(v3, v5);
            const __m512 v4 = every_lane(tw + 8);
            const __m512 v9 = _mm512_fnmadd_ps(v4, v7, v8);
            const __m512 v10 = _mm512_mul_ps(v3, v7);
            const __m512 v11 = _mm512_fmadd_ps(v4, v5, v10);
            const __m512 v12 = _mm512_loadu_ps((const float *)z4);
            const __m512 v13 = _mm512_loadu_ps((const float *)(z4 + L3));
            const __m512 v16 = _mm512_add_ps(v12, v13);
            const __m512 v17 = _mm512_sub_ps(v12, v13);
            const __m512 v18 = SWAP(v17);
            const __m512 v14 = every_lane(tw + 16);
            const __m512 v19 = _mm512_mul_ps(v14, v16);
            const __m512 v15 = every_lane(tw + 24);
            const __m512 v20 = _mm512_fnmadd_ps(v15, v18, v19);
            const __m512 v21 = _mm512_mul_ps(v14, v18);
            const __m512 v22 = _mm512_fmadd_ps(v15, v16, v21);
            const __m512 v23 = _mm512_loadu_ps((const float *)(z4 + L));
            const __m512 v24 = _mm512_loadu_ps((const float *)(z4 + 2 * L));
            const __m512 v27 = _mm512_add_ps(v23, v24);
            const __m512 v28 = _mm512_sub_ps(v23, v24);
            const __m512 v29 = SWAP(v28);
            const __m512 v25 = every_lane(tw + 32);
            const __m512 v30 = _mm512_mul_ps(v25, v27);
            const __m512 v26 = every_lane(tw + 40);
            const __m512 v31 = _mm512_fnmadd_ps(v26, v29, v30);
            const __m512 v32 = _mm512_mul_ps(v25, v29);
            const __m512 v33 = _mm512_fmadd_ps(v26, v27, v32);
            const __m512 v34 = _mm512_loadu_ps((const float *)(z8 + L));
            const __m512 v35 = _mm512_loadu_ps((const float *)(z + 2 * L));
            const __m512 v38 = _mm512_add_ps(v34, v35);
            const __m512 v39 = _mm512_sub_ps(v34, v35);
            const __m512 v40 = SWAP(v39);
            const __m512 v36 = every_lane(tw + 48);
            const __m512 v41 = _mm512_mul_ps(v36, v38);
            const __m512 v37 = every_lane(tw + 56);
            const __m512 v42 = _mm512_fnmadd_ps(v37, v40, v41);
            const __m512 v43 = _mm512_mul_ps(v36, v40);
            const __m512 v44 = _mm512_fmadd_ps(v37, v38, v43);
            const __m512 v45 = _mm512_loadu_ps((const float *)(z + L3));
            const __m512 v46 = _mm512_loadu_ps((const float *)z8);
            const __m512 v49 = _mm512_add_ps(v45, v46);
            const __m512 v50 = _mm512_sub_ps(v45, v46);
            const __m512 v51 = SWAP(v50);
            const __m512 v47 = every_lane(tw + 64);
            const __m512 v52 = _mm512_mul_ps(v47, v49);
            const __m512 v48 = every_lane(tw + 72);
            const __m512 v53 = _mm512_fnmadd_ps(v48, v51, v52);
            const __m512 v54 = _mm512_mul_ps(v47, v51);
            const __m512 v55 = _mm512_fmadd_ps(v48, v49, v54);
            const __m512 v0 = _mm512_loadu_ps((const float *)z);
            const __m512 v56 = _mm512_add_ps(v0, v9);
            const __m512 v57 = _mm512_add_ps(v56, v20);
            const __m512 v58 = _mm512_add_ps(v57, v31);
            const __m512 v59 = _mm512_add_ps(v58, v42);
            const __m512 v60 = _mm512_add_ps(v59, v53);
            _mm512_storeu_ps((float *)out, v60);
            const __m512 v61 = _mm512_fmadd_ps(K_0, v9, v0);
            const __m512 v62 = _mm512_fnmadd_ps(K_1, v9, v0);
            const __m512 v63 = _mm512_fmadd_ps(K_2, v9, v0);
            const __m512 v64 = _mm512_fnmadd_ps(K_3, v9, v0);
            const __m512 v65 = _mm512_fnmadd_ps(K_4, v9, v0);
            const __m512 v66 = _mm512_fnmadd_ps(K_4, v20, v61);
            const __m512 v67 = _mm512_fmadd_ps(K_0, v20, v62);
            const __m512 v68 = _mm512_fnmadd_ps(K_1, v20, v63);
            const __m512 v69 = _mm512_fmadd_ps(K_2, v20, v64);
            const __m512 v70 = _mm512_fnmadd_ps(K_3, v20, v65);
            const __m512 v71 = _mm512_fnmadd_ps(K_3, v31, v66);
            const __m512 v72 = _mm512_fnmadd_ps(K_4, v31, v67);
            const __m512 v73 = _mm512_fmadd_ps(K_0, v31, v68);
            const __m512 v74 = _mm512_fnmadd_ps(K_1, v31, v69);
            const __m512 v75 = _mm512_fmadd_ps(K_2, v31, v70);
            const __m512 v76 = _mm512_fmadd_ps(K_2, v42, v71);
            const __m512 v77 = _mm512_fnmadd_ps(K_3, v42, v72);
            const __m512 v78 = _mm512_fnmadd_ps(K_4, v42, v73);
            const __m512 v79 = _mm512_fmadd_ps(K_0, v42, v74);
            const __m512 v80 = _mm512_fnmadd_ps(K_1, v42, v75);
            const __m512 v81 = _mm512_fnmadd_ps(K_1, v53, v76);
            const __m512 v82 = _mm512_fmadd_ps(K_2, v53, v77);
            const __m512 v83 = _mm512_fnmadd_ps(K_3, v53, v78);
            const __m512 v84 = _mm512_fnmadd_ps(K_4, v53, v79);
            const __m512 v85 = _mm512_fmadd_ps(K_0, v53, v80);
            const __m512 v86 = _mm512_mul_ps(J_5, v11);
            const __m512 v87 = _mm512_mul_ps(J_6, v11);
            const __m512 v88 = _mm512_mul_ps(J_7, v11);
            const __m512 v89 = _mm512_mul_ps(J_8, v11);
            const __m512 v90 = _mm512_mul_ps(J_9, v11);
            const __m512 v91 = _mm512_fmadd_ps(J_9, v22, v86);
            const __m512 v92 = _mm512_fmadd_ps(J_5, v22, v87);
            const __m512 v93 = _mm512_fmadd_ps(J_6, v22, v88);
            const __m512 v94 = _mm512_fnmadd_ps(J_10, v22, v89);
            const __m512 v95 = _mm512_fmadd_ps(J_8, v22, v90);
            const __m512 v96 = _mm512_fmadd_ps(J_8, v33, v91);
            const __m512 v97 = _mm512_fmadd_ps(J_9, v33, v92);
            const __m512 v98 = _mm512_fmadd_ps(J_5, v33, v93);
            const __m512 v99 = _mm512_fmadd_ps(J_6, v33, v94);
            const __m512 v100 = _mm512_fnmadd_ps(J_10, v33, v95);
            const __m512 v101 = _mm512_fnmadd_ps(J_10, v44, v96);
            const __m512 v102 = _mm512_fmadd_ps(J_8, v44, v97);
            const __m512 v103 = _mm512_fmadd_ps(J_9, v44, v98);
            const __m512 v104 = _mm512_fmadd_ps(J_5, v44, v99);
            const __m512 v105 = _mm512_fmadd_ps(J_6, v44, v100);
            const __m512 v106 = _mm512_fmadd_ps(J_6, v55, v101);
            const __m512 v107 = _mm512_fnmadd_ps(J_10, v55, v102);
            const __m512 v108 = _mm512_fmadd_ps(J_8, v55, v103);
            const __m512 v109 = _mm512_fmadd_ps(J_9, v55, v104);
            const __m512 v110 = _mm512_fmadd_ps(J_5, v55, v105);
            const __m512 v111 = _mm512_add_ps(v81, v106);
            const __m512 v112 = _mm512_sub_ps(v81, v106);
            _mm512_storeu_ps((float *)(out + S), v111);
            _mm512_storeu_ps((float *)(out8 + 2 * S), v112);
            const __m512 v113 = _mm512_add_ps(v82, v107);
            const __m512 v114 = _mm512_sub_ps(v82, v107);
            _mm512_storeu_ps((float *)(out + S3), v113);
            _mm512_storeu_ps((float *)out8, v114);
            const __m512 v115 = _mm512_add_ps(v83, v108);
            const __m512 v116 = _mm512_sub_ps(v83, v108);
            _mm512_storeu_ps((float *)(out8 + S), v115);
            _mm512_storeu_ps((float *)(out + 2 * S), v116);
            const __m512 v117 = _mm512_add_ps(v84, v109);
            const __m512 v118 = _mm512_sub_ps(v84, v109);
            _mm512_storeu_ps((float *)(out4 + S), v117);
            _mm512_storeu_ps((float *)(out4 + 2 * S), v118);
            const __m512 v119 = _mm512_add_ps(v85, v110);
            const __m512 v120 = _mm512_sub_ps(v85, v110);
            _mm512_storeu_ps((float *)out4, v119);
            _mm512_storeu_ps((float *)(out4 + S3), v120);
            z += 64; z4 += 64; z8 += 64; out += 64; out4 += 64; out8 += 64;
        }
        if (tail) {
            const __m512 v1 = load_first((const float *)(z + L), tail);
            const __m512 v2 = load_first((const float *)(z8 + 2 * L), tail);
            const __m512 v5 = _mm512_add_ps(v1, v2);
            const __m512 v6 = _mm512_sub_ps(v1, v2);
            const __m512 v7 = SWAP(v6);
            const __m512 v3 = every_lane(tw);
            const __m512 v8 = _mm512_mul_ps(v3, v5);
            const __m512 v4 = every_lane(tw + 8);
            const __m512 v9 = _mm512_fnmadd_ps(v4, v7, v8);
            const __m512 v10 = _mm512_mul_ps(v3, v7);
            const __m512 v11 = _mm512_fmadd_ps(v4, v5, v10);
            const __m512 v12 = load_first((const float *)z4, tail);
            const __m512 v13 = load_first((const float *)(z4 + L3), tail);
            const __m512 v16 = _mm512_add_ps(v12, v13);
            const __m512 v17 = _mm512_sub_ps(v12, v13);
            const __m512 v18 = SWAP(v17);
            const __m512 v14 = every_lane(tw + 16);
            const __m512 v19 = _mm512_mul_ps(v14, v16);
            const __m512 v15 = every_lane(tw + 24);
            const __m512 v20 = _mm512_fnmadd_ps(v15, v18, v19);
            const __m512 v21 = _mm512_mul_ps(v14, v18);
            const __m512 v22 = _mm512_fmadd_ps(v15, v16, v21);
            const __m512 v23 = load_first((const float *)(z4 + L), tail);
            const __m512 v24 = load_first((const float *)(z4 + 2 * L), tail);
            const __m512 v27 = _mm512_add_ps(v23, v24);
            const __m512 v28 = _mm512_sub_ps(v23, v24);
            const __m512 v29 = SWAP(v28);
            const __m512 v25 = every_lane(tw + 32);
            const __m512 v30 = _mm512_mul_ps(v25, v27);
            const __m512 v26 = every_lane(tw + 40);
            const __m512 v31 = _mm512_fnmadd_ps(v26, v29, v30);
            const __m512 v32 = _mm512_mul_ps(v25, v29);
            const __m512 v33 = _mm512_fmadd_ps(v26, v27, v32);
            const __m512 v34 = load_first((const float *)(z8 + L), tail);
            const __m512 v35 = load_first((const float *)(z + 2 * L), tail);
            const __m512 v38 = _mm512_add_ps(v34, v35);
            const __m512 v39 = _mm512_sub_ps(v34, v35);
            const __m512 v40 = SWAP(v39);
            const __m512 v36 = every_lane(tw + 48);
            const __m512 v41 = _mm512_mul_ps(v36, v38);
            const __m512 v37 = every_lane(tw + 56);
            const __m512 v42 = _mm512_fnmadd_ps(v37, v40, v41);
            const __m512 v43 = _mm512_mul_ps(v36, v40);
            const __m512 v44 = _mm512_fmadd_ps(v37, v38, v43);
            const __m512 v45 = load_first((const float *)(z + L3), tail);
            const __m512 v46 = load_first((const float *)z8, tail);
            const __m512 v49 = _mm512_add_ps(v45, v46);
            const __m512 v50 = _mm512_sub_ps(v45, v46);
            const __m512 v51 = SWAP(v50);
            const __m512 v47 = every_lane(tw + 64);
            const __m512 v52 = _mm512_mul_ps(v47, v49);
            const __m512 v48 = every_lane(tw + 72);
            const __m512 v53 = _mm512_fnmadd_ps(v48, v51, v52);
            const __m512 v54 = _mm512_mul_ps(v47, v51);
            const __m512 v55 = _mm512_fmadd_ps(v48, v49, v54);
            const __m512 v0 = load_first((const float *)z, tail);
            const __m512 v56 = _mm512_add_ps(v0, v9);
            const __m512 v57 = _mm512_add_ps(v56, v20);
            const __m512 v58 = _mm512_add_ps(v57, v31);
            const __m512 v59 = _mm512_add_ps(v58, v42);
            const __m512 v60 = _mm512_add_ps(v59, v53);
            store_first((float *)out, v60, tail);
            const __m512 v61 = _mm512_fmadd_ps(K_0, v9, v0);
            const __m512 v62 = _mm512_fnmadd_ps(K_1, v9, v0);
            const __m512 v63 = _mm512_fmadd_ps(K_2, v9, v0);
            const __m512 v64 = _mm512_fnmadd_ps(K_3, v9, v0);
            const __m512 v65 = _mm512_fnmadd_ps(K_4, v9, v0);
            const __m512 v66 = _mm512_fnmadd_ps(K_4, v20, v61);
            const __m512 v67 = _mm512_fmadd_ps(K_0, v20, v62);
            const __m512 v68 = _mm512_fnmadd_ps(K_1, v20, v63);
            const __m512 v69 = _mm512_fmadd_ps(K_2, v20, v64);
            const __m512 v70 = _mm512_fnmadd_ps(K_3, v20, v65);
            const __m512 v71 = _mm512_fnmadd_ps(K_3, v31, v66);
            const __m512 v72 = _mm512_fnmadd_ps(K_4, v31, v67);
            const __m512 v73 = _mm512_fmadd_ps(K_0, v31, v68);
            const __m512 v74 = _mm512_fnmadd_ps(K_1, v31, v69);
            const __m512 v75 = _mm512_fmadd_ps(K_2, v31, v70);
            const __m512 v76 = _mm512_fmadd_ps(K_2, v42, v71);
            const __m512 v77 = _mm512_fnmadd_ps(K_3, v42, v72);
            const __m512 v78 = _mm512_fnmadd_ps(K_4, v42, v73);
            const __m512 v79 = _mm512_fmadd_ps(K_0, v42, v74);
            const __m512 v80 = _mm512_fnmadd_ps(K_1, v42, v75);
            const __m512 v81 = _mm512_fnmadd_ps(K_1, v53, v76);
            const __m512 v82 = _mm512_fmadd_ps(K_2, v53, v77);
            const __m512 v83 = _mm512_fnmadd_ps(K_3, v53, v78);
            const __m512 v84 = _mm512_fnmadd_ps(K_4, v53, v79);
            const __m512 v85 = _mm512_fmadd_ps(K_0, v53, v80);
            const __m512 v86 = _mm512_mul_ps(J_5, v11);
            const __m512 v87 = _mm512_mul_ps(J_6, v11);
            const __m512 v88 = _mm512_mul_ps(J_7, v11);
            const __m512 v89 = _mm512_mul_ps(J_8, v11);
            const __m512 v90 = _mm512_mul_ps(J_9, v11);
            const __m512 v91 = _mm512_fmadd_ps(J_9, v22, v86);
            const __m512 v92 = _mm512_fmadd_ps(J_5, v22, v87);
            const __m512 v93 = _mm512_fmadd_ps(J_6, v22, v88);
            const __m512 v94 = _mm512_fnmadd_ps(J_10, v22, v89);
            const __m512 v95 = _mm512_fmadd_ps(J_8, v22, v90);
            const __m512 v96 = _mm512_fmadd_ps(J_8, v33, v91);
            const __m512 v97 = _mm512_fmadd_ps(J_9, v33, v92);
            const __m512 v98 = _mm512_fmadd_ps(J_5, v33, v93);
            const __m512 v99 = _mm512_fmadd_ps(J_6, v33, v94);
            const __m512 v100 = _mm512_fnmadd_ps(J_10, v33, v95);
            const __m512 v101 = _mm512_fnmadd_ps(J_10, v44, v96);
            const __m512 v102 = _mm512_fmadd_ps(J_8, v44, v97);
            const __m512 v103 = _mm512_fmadd_ps(J_9, v44, v98);
            const __m512 v104 = _mm512_fmadd_ps(J_5, v44, v99);
            const __m512 v105 = _mm512_fmadd_ps(J_6, v44, v100);
            const __m512 v106 = _mm512_fmadd_ps(J_6, v55, v101);
            const __m512 v107 = _mm512_fnmadd_ps(J_10, v55, v102);
            const __m512 v108 = _mm512_fmadd_ps(J_8, v55, v103);
            const __m512 v109 = _mm512_fmadd_ps(J_9, v55, v104);
            const __m512 v110 = _mm512_fmadd_ps(J_5, v55, v105);
            const __m512 v111 = _mm512_add_ps(v81, v106);
            const __m512 v112 = _mm512_sub_ps(v81, v106);
            store_first((float *)(out + S), v111, tail);
            store_first((float *)(out8 + 2 * S), v112, tail);
            const __m512 v113 = _mm512_add_ps(v82, v107);
            const __m512 v114 = _mm512_sub_ps(v82, v107);
            store_first((float *)(out + S3), v113, tail);
            store_first((float *)out8, v114, tail);
            const __m512 v115 = _mm512_add_ps(v83, v108);
            const __m512 v116 = _mm512_sub_ps(v83, v108);
            store_first((float *)(out8 + S), v115, tail);
            store_first((float *)(out + 2 * S), v116, tail);
            const __m512 v117 = _mm512_add_ps(v84, v109);
            const __m512 v118 = _mm512_sub_ps(v84, v109);
            store_first((float *)(out4 + S), v117, tail);
            store_first((float *)(out4 + 2 * S), v118, tail);
            const __m512 v119 = _mm512_add_ps(v85, v110);
            const __m512 v120 = _mm512_sub_ps(v85, v110);
            store_first((float *)out4, v119, tail);
            store_first((float *)(out4 + S3), v120, tail);
        }
        z += next; z4 += next; z8 += next; out += next; out4 += next; out8 += next; tw += 80;
    }
}
