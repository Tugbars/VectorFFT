/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix11_fcp_first_bwd_avx512_f32 - the first stage of FCP, of radix 11.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   The backward DFTs of columns of the caller's array, without twiddles: 11 elements each, S
 *   apart. A turn takes 4 neighbouring columns, and the next turn the 4 after them. in points to
 *   element 1 of the first column and in0 to its element 0, which stands apart where the number
 *   of the column is negative.
 *   The results of a column are one run in the plane W, 12 values, of which the last 1 are
 *   results of other columns and count for nothing. place holds where the runs begin, 4 for each
 *   turn.
 *   The values are interleaved, 4 in a vector. All distances are in bytes.
 *
 * Figures, one turn of the loop: 4 columns
 *   register width         256 bits (ymm): 8 floats in a register, 32 registers
 *   arithmetic             75: 25 add/sub, 5 mul, 45 fused multiply-add, 0 sign flips
 *   shuffles               28
 *   loads / stores         11 / 12
 *   values alive at once   16 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_fcp.exe --isa avx512_f32 --kernel radix11_fcp_first_bwd_avx512_f32
 */
#include <immintrin.h>
#include <stddef.h>
/* shuffles, those within the 16-byte lanes in the forms that run on two ports */
#define PAIRLO(a, b) \
    _mm256_castsi256_ps(_mm256_unpacklo_epi64(_mm256_castps_si256(a), _mm256_castps_si256(b)))
#define PAIRHI(a, b) \
    _mm256_castsi256_ps(_mm256_unpackhi_epi64(_mm256_castps_si256(a), _mm256_castps_si256(b)))
#define SWAP(a) _mm256_castsi256_ps(_mm256_shuffle_epi32(_mm256_castps_si256(a), 0xB1))
#define LANES_LOW(a, b) _mm256_permute2f128_ps(a, b, 0x20)
#define LANES_HIGH(a, b) _mm256_permute2f128_ps(a, b, 0x31)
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
void radix11_fcp_first_bwd_avx512_f32(const char *in0, const char *in, size_t S, const unsigned *place, size_t n, char *W)
{
    const size_t S3 = 3 * S;
    const char *in4 = in + 4 * S;
    const char *in8 = in + 8 * S;
#pragma GCC unroll 1
    for (; n; n--) {
        char *const run0 = W + place[0];
        char *const run1 = W + place[1];
        char *const run2 = W + place[2];
        char *const run3 = W + place[3];
        const __m256 v1 = _mm256_loadu_ps((const float *)in);
        const __m256 v2 = _mm256_loadu_ps((const float *)(in8 + S));
        const __m256 v3 = _mm256_add_ps(v1, v2);
        const __m256 v4 = _mm256_sub_ps(v1, v2);
        const __m256 v5 = SWAP(v4);
        const __m256 v6 = _mm256_loadu_ps((const float *)(in + S3));
        const __m256 v7 = _mm256_loadu_ps((const float *)(in4 + 2 * S));
        const __m256 v8 = _mm256_add_ps(v6, v7);
        const __m256 v9 = _mm256_sub_ps(v6, v7);
        const __m256 v10 = SWAP(v9);
        const __m256 v11 = _mm256_loadu_ps((const float *)in4);
        const __m256 v12 = _mm256_loadu_ps((const float *)(in4 + S));
        const __m256 v13 = _mm256_add_ps(v11, v12);
        const __m256 v14 = _mm256_sub_ps(v11, v12);
        const __m256 v15 = SWAP(v14);
        const __m256 v16 = _mm256_loadu_ps((const float *)in8);
        const __m256 v17 = _mm256_loadu_ps((const float *)(in + S));
        const __m256 v18 = _mm256_add_ps(v16, v17);
        const __m256 v19 = _mm256_sub_ps(v16, v17);
        const __m256 v20 = SWAP(v19);
        const __m256 v21 = _mm256_loadu_ps((const float *)(in + 2 * S));
        const __m256 v22 = _mm256_loadu_ps((const float *)(in4 + S3));
        const __m256 v23 = _mm256_add_ps(v21, v22);
        const __m256 v24 = _mm256_sub_ps(v21, v22);
        const __m256 v25 = SWAP(v24);
        const __m256 v0 = _mm256_loadu_ps((const float *)in0);
        const __m256 v26 = _mm256_add_ps(v0, v3);
        const __m256 v27 = _mm256_add_ps(v26, v8);
        const __m256 v28 = _mm256_add_ps(v27, v13);
        const __m256 v29 = _mm256_add_ps(v28, v18);
        const __m256 v30 = _mm256_add_ps(v29, v23);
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
        const __m256 v83 = _mm256_add_ps(v52, v77);
        const __m256 v84 = _mm256_sub_ps(v52, v77);
        const __m256 v85 = _mm256_add_ps(v53, v78);
        const __m256 v86 = _mm256_sub_ps(v53, v78);
        const __m256 v87 = _mm256_add_ps(v54, v79);
        const __m256 v88 = _mm256_sub_ps(v54, v79);
        const __m256 v89 = _mm256_add_ps(v55, v80);
        const __m256 v90 = _mm256_sub_ps(v55, v80);
        const __m256 v91 = PAIRLO(v30, v81);
        const __m256 v92 = PAIRHI(v30, v81);
        const __m256 v93 = PAIRLO(v86, v83);
        const __m256 v94 = PAIRHI(v86, v83);
        const __m256 v95 = LANES_LOW(v91, v93);
        _mm256_storeu_ps((float *)run0, v95);
        const __m256 v96 = LANES_LOW(v92, v94);
        _mm256_storeu_ps((float *)run1, v96);
        const __m256 v97 = LANES_HIGH(v91, v93);
        _mm256_storeu_ps((float *)run2, v97);
        const __m256 v98 = LANES_HIGH(v92, v94);
        _mm256_storeu_ps((float *)run3, v98);
        const __m256 v99 = PAIRLO(v89, v87);
        const __m256 v100 = PAIRHI(v89, v87);
        const __m256 v101 = PAIRLO(v88, v90);
        const __m256 v102 = PAIRHI(v88, v90);
        const __m256 v103 = LANES_LOW(v99, v101);
        _mm256_storeu_ps((float *)(run0 + 32), v103);
        const __m256 v104 = LANES_LOW(v100, v102);
        _mm256_storeu_ps((float *)(run1 + 32), v104);
        const __m256 v105 = LANES_HIGH(v99, v101);
        _mm256_storeu_ps((float *)(run2 + 32), v105);
        const __m256 v106 = LANES_HIGH(v100, v102);
        _mm256_storeu_ps((float *)(run3 + 32), v106);
        const __m256 v107 = PAIRLO(v84, v85);
        const __m256 v108 = PAIRHI(v84, v85);
        const __m256 v109 = PAIRHI(v82, v82);
        const __m256 v110 = LANES_LOW(v107, v82);
        _mm256_storeu_ps((float *)(run0 + 64), v110);
        const __m256 v111 = LANES_LOW(v108, v109);
        _mm256_storeu_ps((float *)(run1 + 64), v111);
        const __m256 v112 = LANES_HIGH(v107, v82);
        _mm256_storeu_ps((float *)(run2 + 64), v112);
        const __m256 v113 = LANES_HIGH(v108, v109);
        _mm256_storeu_ps((float *)(run3 + 64), v113);
        in0 += 32; in += 32; in4 += 32; in8 += 32; place += 4;
    }
}
