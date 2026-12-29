/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix11_fcp_last_bwd_avx512_f32 - the last stage of FCP, of radix 11.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   z holds 11 runs, L bytes apart, and out receives the result in natural order, its legs S
 *   bytes apart. The two may be one array where nothing is left out.
 *   A run is a sequence of pieces, each of so many vectors. Where the first radix is no multiple
 *   of 4, the last vector of a piece holds only tail values that count: the next piece is then
 *   written over the others, skip bytes from the end of the vector, and the last vector of the
 *   last piece writes no more than tail values. Else tail is 0 and the pieces are whole vectors:
 *   one of them for the chain on one thread, and one for each row, skip bytes apart, in the form
 *   for several (il_flatcp_mt.h).
 *   The values are interleaved, 4 in a vector. All distances are in bytes.
 *   tw holds a record of 10 vectors for every 4 columns, the cosine and the sine of the twiddle
 *   of each pair of legs: _fcp_record in src/core/il/rank1/il_flatcp.h writes it.
 *   The digits are signed: leg 11 - k stands for the digit -k, and its twiddle is the conjugate
 *   of leg k's. The two are added and subtracted first, and then the sum and the difference are
 *   each multiplied by the cosine and by the sine of the twiddle.
 *   The backward transform reads the same table as the forward one: the signs of the imaginary
 *   parts are in the operations.
 *
 * Figures, one turn of the loop: 4 columns
 *   register width         256 bits (ymm): 8 floats in a register, 32 registers
 *   arithmetic             95: 25 add/sub, 15 mul, 55 fused multiply-add, 0 sign flips
 *   shuffles               5
 *   loads / stores         21 / 11
 *   values alive at once   15 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_fcp.exe --isa avx512_f32 --kernel radix11_fcp_last_bwd_avx512_f32
 */
#include <immintrin.h>
#include <stddef.h>
/* shuffles, those within the 16-byte lanes in the forms that run on two ports */
#define SWAP(a) _mm256_castsi256_ps(_mm256_shuffle_epi32(_mm256_castps_si256(a), 0xB1))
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

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix11_fcp_last_bwd_avx512_f32(const char *z, char *out, const char *tw, size_t L, size_t S, size_t pieces, size_t vectors, ptrdiff_t skip, int tail)
{
    const size_t L3 = 3 * L;
    const size_t S3 = 3 * S;
    const char *z4 = z + 4 * L;
    const char *z8 = z + 8 * L;
    char *out4 = out + 4 * S;
    char *out8 = out + 8 * S;
    for (;;) {
#pragma GCC unroll 1
        for (size_t i = pieces == 1 && tail ? vectors - 1 : vectors; i; i--) {
            const __m256 v1 = _mm256_loadu_ps((const float *)(z + L));
            const __m256 v2 = _mm256_loadu_ps((const float *)(z8 + 2 * L));
            const __m256 v5 = _mm256_add_ps(v1, v2);
            const __m256 v6 = _mm256_sub_ps(v1, v2);
            const __m256 v7 = SWAP(v6);
            const __m256 v3 = _mm256_loadu_ps((const float *)tw);
            const __m256 v8 = _mm256_mul_ps(v3, v5);
            const __m256 v4 = _mm256_loadu_ps((const float *)(tw + 32));
            const __m256 v9 = _mm256_fnmadd_ps(v4, v7, v8);
            const __m256 v10 = _mm256_mul_ps(v3, v7);
            const __m256 v11 = _mm256_fmadd_ps(v4, v5, v10);
            const __m256 v12 = _mm256_loadu_ps((const float *)z4);
            const __m256 v13 = _mm256_loadu_ps((const float *)(z4 + L3));
            const __m256 v16 = _mm256_add_ps(v12, v13);
            const __m256 v17 = _mm256_sub_ps(v12, v13);
            const __m256 v18 = SWAP(v17);
            const __m256 v14 = _mm256_loadu_ps((const float *)(tw + 64));
            const __m256 v19 = _mm256_mul_ps(v14, v16);
            const __m256 v15 = _mm256_loadu_ps((const float *)(tw + 96));
            const __m256 v20 = _mm256_fnmadd_ps(v15, v18, v19);
            const __m256 v21 = _mm256_mul_ps(v14, v18);
            const __m256 v22 = _mm256_fmadd_ps(v15, v16, v21);
            const __m256 v23 = _mm256_loadu_ps((const float *)(z4 + L));
            const __m256 v24 = _mm256_loadu_ps((const float *)(z4 + 2 * L));
            const __m256 v27 = _mm256_add_ps(v23, v24);
            const __m256 v28 = _mm256_sub_ps(v23, v24);
            const __m256 v29 = SWAP(v28);
            const __m256 v25 = _mm256_loadu_ps((const float *)(tw + 128));
            const __m256 v30 = _mm256_mul_ps(v25, v27);
            const __m256 v26 = _mm256_loadu_ps((const float *)(tw + 160));
            const __m256 v31 = _mm256_fnmadd_ps(v26, v29, v30);
            const __m256 v32 = _mm256_mul_ps(v25, v29);
            const __m256 v33 = _mm256_fmadd_ps(v26, v27, v32);
            const __m256 v34 = _mm256_loadu_ps((const float *)(z8 + L));
            const __m256 v35 = _mm256_loadu_ps((const float *)(z + 2 * L));
            const __m256 v38 = _mm256_add_ps(v34, v35);
            const __m256 v39 = _mm256_sub_ps(v34, v35);
            const __m256 v40 = SWAP(v39);
            const __m256 v36 = _mm256_loadu_ps((const float *)(tw + 192));
            const __m256 v41 = _mm256_mul_ps(v36, v38);
            const __m256 v37 = _mm256_loadu_ps((const float *)(tw + 224));
            const __m256 v42 = _mm256_fnmadd_ps(v37, v40, v41);
            const __m256 v43 = _mm256_mul_ps(v36, v40);
            const __m256 v44 = _mm256_fmadd_ps(v37, v38, v43);
            const __m256 v45 = _mm256_loadu_ps((const float *)(z + L3));
            const __m256 v46 = _mm256_loadu_ps((const float *)z8);
            const __m256 v49 = _mm256_add_ps(v45, v46);
            const __m256 v50 = _mm256_sub_ps(v45, v46);
            const __m256 v51 = SWAP(v50);
            const __m256 v47 = _mm256_loadu_ps((const float *)(tw + 256));
            const __m256 v52 = _mm256_mul_ps(v47, v49);
            const __m256 v48 = _mm256_loadu_ps((const float *)(tw + 288));
            const __m256 v53 = _mm256_fnmadd_ps(v48, v51, v52);
            const __m256 v54 = _mm256_mul_ps(v47, v51);
            const __m256 v55 = _mm256_fmadd_ps(v48, v49, v54);
            const __m256 v0 = _mm256_loadu_ps((const float *)z);
            const __m256 v56 = _mm256_add_ps(v0, v9);
            const __m256 v57 = _mm256_add_ps(v56, v20);
            const __m256 v58 = _mm256_add_ps(v57, v31);
            const __m256 v59 = _mm256_add_ps(v58, v42);
            const __m256 v60 = _mm256_add_ps(v59, v53);
            _mm256_storeu_ps((float *)out, v60);
            const __m256 v61 = _mm256_fmadd_ps(K_0, v9, v0);
            const __m256 v62 = _mm256_fnmadd_ps(K_1, v9, v0);
            const __m256 v63 = _mm256_fmadd_ps(K_2, v9, v0);
            const __m256 v64 = _mm256_fnmadd_ps(K_3, v9, v0);
            const __m256 v65 = _mm256_fnmadd_ps(K_4, v9, v0);
            const __m256 v66 = _mm256_fnmadd_ps(K_4, v20, v61);
            const __m256 v67 = _mm256_fmadd_ps(K_0, v20, v62);
            const __m256 v68 = _mm256_fnmadd_ps(K_1, v20, v63);
            const __m256 v69 = _mm256_fmadd_ps(K_2, v20, v64);
            const __m256 v70 = _mm256_fnmadd_ps(K_3, v20, v65);
            const __m256 v71 = _mm256_fnmadd_ps(K_3, v31, v66);
            const __m256 v72 = _mm256_fnmadd_ps(K_4, v31, v67);
            const __m256 v73 = _mm256_fmadd_ps(K_0, v31, v68);
            const __m256 v74 = _mm256_fnmadd_ps(K_1, v31, v69);
            const __m256 v75 = _mm256_fmadd_ps(K_2, v31, v70);
            const __m256 v76 = _mm256_fmadd_ps(K_2, v42, v71);
            const __m256 v77 = _mm256_fnmadd_ps(K_3, v42, v72);
            const __m256 v78 = _mm256_fnmadd_ps(K_4, v42, v73);
            const __m256 v79 = _mm256_fmadd_ps(K_0, v42, v74);
            const __m256 v80 = _mm256_fnmadd_ps(K_1, v42, v75);
            const __m256 v81 = _mm256_fnmadd_ps(K_1, v53, v76);
            const __m256 v82 = _mm256_fmadd_ps(K_2, v53, v77);
            const __m256 v83 = _mm256_fnmadd_ps(K_3, v53, v78);
            const __m256 v84 = _mm256_fnmadd_ps(K_4, v53, v79);
            const __m256 v85 = _mm256_fmadd_ps(K_0, v53, v80);
            const __m256 v86 = _mm256_mul_ps(J_5, v11);
            const __m256 v87 = _mm256_mul_ps(J_6, v11);
            const __m256 v88 = _mm256_mul_ps(J_7, v11);
            const __m256 v89 = _mm256_mul_ps(J_8, v11);
            const __m256 v90 = _mm256_mul_ps(J_9, v11);
            const __m256 v91 = _mm256_fmadd_ps(J_9, v22, v86);
            const __m256 v92 = _mm256_fmadd_ps(J_5, v22, v87);
            const __m256 v93 = _mm256_fmadd_ps(J_6, v22, v88);
            const __m256 v94 = _mm256_fnmadd_ps(J_10, v22, v89);
            const __m256 v95 = _mm256_fmadd_ps(J_8, v22, v90);
            const __m256 v96 = _mm256_fmadd_ps(J_8, v33, v91);
            const __m256 v97 = _mm256_fmadd_ps(J_9, v33, v92);
            const __m256 v98 = _mm256_fmadd_ps(J_5, v33, v93);
            const __m256 v99 = _mm256_fmadd_ps(J_6, v33, v94);
            const __m256 v100 = _mm256_fnmadd_ps(J_10, v33, v95);
            const __m256 v101 = _mm256_fnmadd_ps(J_10, v44, v96);
            const __m256 v102 = _mm256_fmadd_ps(J_8, v44, v97);
            const __m256 v103 = _mm256_fmadd_ps(J_9, v44, v98);
            const __m256 v104 = _mm256_fmadd_ps(J_5, v44, v99);
            const __m256 v105 = _mm256_fmadd_ps(J_6, v44, v100);
            const __m256 v106 = _mm256_fmadd_ps(J_6, v55, v101);
            const __m256 v107 = _mm256_fnmadd_ps(J_10, v55, v102);
            const __m256 v108 = _mm256_fmadd_ps(J_8, v55, v103);
            const __m256 v109 = _mm256_fmadd_ps(J_9, v55, v104);
            const __m256 v110 = _mm256_fmadd_ps(J_5, v55, v105);
            const __m256 v111 = _mm256_add_ps(v81, v106);
            const __m256 v112 = _mm256_sub_ps(v81, v106);
            _mm256_storeu_ps((float *)(out + S), v111);
            _mm256_storeu_ps((float *)(out8 + 2 * S), v112);
            const __m256 v113 = _mm256_add_ps(v82, v107);
            const __m256 v114 = _mm256_sub_ps(v82, v107);
            _mm256_storeu_ps((float *)(out + S3), v113);
            _mm256_storeu_ps((float *)out8, v114);
            const __m256 v115 = _mm256_add_ps(v83, v108);
            const __m256 v116 = _mm256_sub_ps(v83, v108);
            _mm256_storeu_ps((float *)(out8 + S), v115);
            _mm256_storeu_ps((float *)(out + 2 * S), v116);
            const __m256 v117 = _mm256_add_ps(v84, v109);
            const __m256 v118 = _mm256_sub_ps(v84, v109);
            _mm256_storeu_ps((float *)(out4 + S), v117);
            _mm256_storeu_ps((float *)(out4 + 2 * S), v118);
            const __m256 v119 = _mm256_add_ps(v85, v110);
            const __m256 v120 = _mm256_sub_ps(v85, v110);
            _mm256_storeu_ps((float *)out4, v119);
            _mm256_storeu_ps((float *)(out4 + S3), v120);
            z += 32; z4 += 32; z8 += 32; out += 32; out4 += 32; out8 += 32; tw += 320;
        }
        if (!--pieces) break;
        out += skip; out4 += skip; out8 += skip;
    }
    if (tail) {
        const __m256 v1 = _mm256_loadu_ps((const float *)(z + L));
        const __m256 v2 = _mm256_loadu_ps((const float *)(z8 + 2 * L));
        const __m256 v5 = _mm256_add_ps(v1, v2);
        const __m256 v6 = _mm256_sub_ps(v1, v2);
        const __m256 v7 = SWAP(v6);
        const __m256 v3 = _mm256_loadu_ps((const float *)tw);
        const __m256 v8 = _mm256_mul_ps(v3, v5);
        const __m256 v4 = _mm256_loadu_ps((const float *)(tw + 32));
        const __m256 v9 = _mm256_fnmadd_ps(v4, v7, v8);
        const __m256 v10 = _mm256_mul_ps(v3, v7);
        const __m256 v11 = _mm256_fmadd_ps(v4, v5, v10);
        const __m256 v12 = _mm256_loadu_ps((const float *)z4);
        const __m256 v13 = _mm256_loadu_ps((const float *)(z4 + L3));
        const __m256 v16 = _mm256_add_ps(v12, v13);
        const __m256 v17 = _mm256_sub_ps(v12, v13);
        const __m256 v18 = SWAP(v17);
        const __m256 v14 = _mm256_loadu_ps((const float *)(tw + 64));
        const __m256 v19 = _mm256_mul_ps(v14, v16);
        const __m256 v15 = _mm256_loadu_ps((const float *)(tw + 96));
        const __m256 v20 = _mm256_fnmadd_ps(v15, v18, v19);
        const __m256 v21 = _mm256_mul_ps(v14, v18);
        const __m256 v22 = _mm256_fmadd_ps(v15, v16, v21);
        const __m256 v23 = _mm256_loadu_ps((const float *)(z4 + L));
        const __m256 v24 = _mm256_loadu_ps((const float *)(z4 + 2 * L));
        const __m256 v27 = _mm256_add_ps(v23, v24);
        const __m256 v28 = _mm256_sub_ps(v23, v24);
        const __m256 v29 = SWAP(v28);
        const __m256 v25 = _mm256_loadu_ps((const float *)(tw + 128));
        const __m256 v30 = _mm256_mul_ps(v25, v27);
        const __m256 v26 = _mm256_loadu_ps((const float *)(tw + 160));
        const __m256 v31 = _mm256_fnmadd_ps(v26, v29, v30);
        const __m256 v32 = _mm256_mul_ps(v25, v29);
        const __m256 v33 = _mm256_fmadd_ps(v26, v27, v32);
        const __m256 v34 = _mm256_loadu_ps((const float *)(z8 + L));
        const __m256 v35 = _mm256_loadu_ps((const float *)(z + 2 * L));
        const __m256 v38 = _mm256_add_ps(v34, v35);
        const __m256 v39 = _mm256_sub_ps(v34, v35);
        const __m256 v40 = SWAP(v39);
        const __m256 v36 = _mm256_loadu_ps((const float *)(tw + 192));
        const __m256 v41 = _mm256_mul_ps(v36, v38);
        const __m256 v37 = _mm256_loadu_ps((const float *)(tw + 224));
        const __m256 v42 = _mm256_fnmadd_ps(v37, v40, v41);
        const __m256 v43 = _mm256_mul_ps(v36, v40);
        const __m256 v44 = _mm256_fmadd_ps(v37, v38, v43);
        const __m256 v45 = _mm256_loadu_ps((const float *)(z + L3));
        const __m256 v46 = _mm256_loadu_ps((const float *)z8);
        const __m256 v49 = _mm256_add_ps(v45, v46);
        const __m256 v50 = _mm256_sub_ps(v45, v46);
        const __m256 v51 = SWAP(v50);
        const __m256 v47 = _mm256_loadu_ps((const float *)(tw + 256));
        const __m256 v52 = _mm256_mul_ps(v47, v49);
        const __m256 v48 = _mm256_loadu_ps((const float *)(tw + 288));
        const __m256 v53 = _mm256_fnmadd_ps(v48, v51, v52);
        const __m256 v54 = _mm256_mul_ps(v47, v51);
        const __m256 v55 = _mm256_fmadd_ps(v48, v49, v54);
        const __m256 v0 = _mm256_loadu_ps((const float *)z);
        const __m256 v56 = _mm256_add_ps(v0, v9);
        const __m256 v57 = _mm256_add_ps(v56, v20);
        const __m256 v58 = _mm256_add_ps(v57, v31);
        const __m256 v59 = _mm256_add_ps(v58, v42);
        const __m256 v60 = _mm256_add_ps(v59, v53);
        store_first((float *)out, v60, tail);
        const __m256 v61 = _mm256_fmadd_ps(K_0, v9, v0);
        const __m256 v62 = _mm256_fnmadd_ps(K_1, v9, v0);
        const __m256 v63 = _mm256_fmadd_ps(K_2, v9, v0);
        const __m256 v64 = _mm256_fnmadd_ps(K_3, v9, v0);
        const __m256 v65 = _mm256_fnmadd_ps(K_4, v9, v0);
        const __m256 v66 = _mm256_fnmadd_ps(K_4, v20, v61);
        const __m256 v67 = _mm256_fmadd_ps(K_0, v20, v62);
        const __m256 v68 = _mm256_fnmadd_ps(K_1, v20, v63);
        const __m256 v69 = _mm256_fmadd_ps(K_2, v20, v64);
        const __m256 v70 = _mm256_fnmadd_ps(K_3, v20, v65);
        const __m256 v71 = _mm256_fnmadd_ps(K_3, v31, v66);
        const __m256 v72 = _mm256_fnmadd_ps(K_4, v31, v67);
        const __m256 v73 = _mm256_fmadd_ps(K_0, v31, v68);
        const __m256 v74 = _mm256_fnmadd_ps(K_1, v31, v69);
        const __m256 v75 = _mm256_fmadd_ps(K_2, v31, v70);
        const __m256 v76 = _mm256_fmadd_ps(K_2, v42, v71);
        const __m256 v77 = _mm256_fnmadd_ps(K_3, v42, v72);
        const __m256 v78 = _mm256_fnmadd_ps(K_4, v42, v73);
        const __m256 v79 = _mm256_fmadd_ps(K_0, v42, v74);
        const __m256 v80 = _mm256_fnmadd_ps(K_1, v42, v75);
        const __m256 v81 = _mm256_fnmadd_ps(K_1, v53, v76);
        const __m256 v82 = _mm256_fmadd_ps(K_2, v53, v77);
        const __m256 v83 = _mm256_fnmadd_ps(K_3, v53, v78);
        const __m256 v84 = _mm256_fnmadd_ps(K_4, v53, v79);
        const __m256 v85 = _mm256_fmadd_ps(K_0, v53, v80);
        const __m256 v86 = _mm256_mul_ps(J_5, v11);
        const __m256 v87 = _mm256_mul_ps(J_6, v11);
        const __m256 v88 = _mm256_mul_ps(J_7, v11);
        const __m256 v89 = _mm256_mul_ps(J_8, v11);
        const __m256 v90 = _mm256_mul_ps(J_9, v11);
        const __m256 v91 = _mm256_fmadd_ps(J_9, v22, v86);
        const __m256 v92 = _mm256_fmadd_ps(J_5, v22, v87);
        const __m256 v93 = _mm256_fmadd_ps(J_6, v22, v88);
        const __m256 v94 = _mm256_fnmadd_ps(J_10, v22, v89);
        const __m256 v95 = _mm256_fmadd_ps(J_8, v22, v90);
        const __m256 v96 = _mm256_fmadd_ps(J_8, v33, v91);
        const __m256 v97 = _mm256_fmadd_ps(J_9, v33, v92);
        const __m256 v98 = _mm256_fmadd_ps(J_5, v33, v93);
        const __m256 v99 = _mm256_fmadd_ps(J_6, v33, v94);
        const __m256 v100 = _mm256_fnmadd_ps(J_10, v33, v95);
        const __m256 v101 = _mm256_fnmadd_ps(J_10, v44, v96);
        const __m256 v102 = _mm256_fmadd_ps(J_8, v44, v97);
        const __m256 v103 = _mm256_fmadd_ps(J_9, v44, v98);
        const __m256 v104 = _mm256_fmadd_ps(J_5, v44, v99);
        const __m256 v105 = _mm256_fmadd_ps(J_6, v44, v100);
        const __m256 v106 = _mm256_fmadd_ps(J_6, v55, v101);
        const __m256 v107 = _mm256_fnmadd_ps(J_10, v55, v102);
        const __m256 v108 = _mm256_fmadd_ps(J_8, v55, v103);
        const __m256 v109 = _mm256_fmadd_ps(J_9, v55, v104);
        const __m256 v110 = _mm256_fmadd_ps(J_5, v55, v105);
        const __m256 v111 = _mm256_add_ps(v81, v106);
        const __m256 v112 = _mm256_sub_ps(v81, v106);
        store_first((float *)(out + S), v111, tail);
        store_first((float *)(out8 + 2 * S), v112, tail);
        const __m256 v113 = _mm256_add_ps(v82, v107);
        const __m256 v114 = _mm256_sub_ps(v82, v107);
        store_first((float *)(out + S3), v113, tail);
        store_first((float *)out8, v114, tail);
        const __m256 v115 = _mm256_add_ps(v83, v108);
        const __m256 v116 = _mm256_sub_ps(v83, v108);
        store_first((float *)(out8 + S), v115, tail);
        store_first((float *)(out + 2 * S), v116, tail);
        const __m256 v117 = _mm256_add_ps(v84, v109);
        const __m256 v118 = _mm256_sub_ps(v84, v109);
        store_first((float *)(out4 + S), v117, tail);
        store_first((float *)(out4 + 2 * S), v118, tail);
        const __m256 v119 = _mm256_add_ps(v85, v110);
        const __m256 v120 = _mm256_sub_ps(v85, v110);
        store_first((float *)out4, v119, tail);
        store_first((float *)(out4 + S3), v120, tail);
    }
}
