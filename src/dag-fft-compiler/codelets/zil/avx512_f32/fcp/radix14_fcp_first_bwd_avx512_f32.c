/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix14_fcp_first_bwd_avx512_f32 - the first stage of FCP, of radix 14.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   The backward DFTs of columns of the caller's array, without twiddles: 14 elements each, S
 *   apart. A turn takes 4 neighbouring columns, and the next turn the 4 after them. in points to
 *   element 1 of the first column and in0 to its element 0, which stands apart where the number
 *   of the column is negative.
 *   The results of a column are one run in the plane W, 16 values, of which the last 2 are
 *   results of other columns and count for nothing. place holds where the runs begin, 4 for each
 *   turn.
 *   The values are interleaved, 4 in a vector. All distances are in bytes.
 *   The transform is one of 2 x 7 points. The two numbers are coprime, so there are no twiddles
 *   between the two steps.
 *
 * Figures, one turn of the loop: 4 columns
 *   register width         256 bits (ymm): 8 floats in a register, 32 registers
 *   arithmetic             74: 32 add/sub, 0 mul, 42 fused multiply-add, 0 sign flips
 *   shuffles               34
 *   loads / stores         14 / 16
 *   values alive at once   20 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_fcp.exe --isa avx512_f32 --kernel radix14_fcp_first_bwd_avx512_f32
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
#define LANES_SWAP(a) _mm256_permute2f128_ps(a, a, 0x01)
static const __m256 K_cos_7_1 = { 0.6234898f, 0.6234898f, 0.6234898f, 0.6234898f, 0.6234898f, 0.6234898f, 0.6234898f, 0.6234898f };
static const __m256 K_cos_7_2 = { -0.22252093f, -0.22252093f, -0.22252093f, -0.22252093f, -0.22252093f, -0.22252093f, -0.22252093f, -0.22252093f };
static const __m256 K_cos_7_3 = { -0.90096887f, -0.90096887f, -0.90096887f, -0.90096887f, -0.90096887f, -0.90096887f, -0.90096887f, -0.90096887f };
static const __m256 K_ratio_7_1_2 = { 1.2469796f, 1.2469796f, 1.2469796f, 1.2469796f, 1.2469796f, 1.2469796f, 1.2469796f, 1.2469796f };
static const __m256 K_ratio_7_1_3 = { 0.5549581f, 0.5549581f, 0.5549581f, 0.5549581f, 0.5549581f, 0.5549581f, 0.5549581f, 0.5549581f };
static const __m256 K_ratio_7_2_2 = { -0.44504187f, -0.44504187f, -0.44504187f, -0.44504187f, -0.44504187f, -0.44504187f, -0.44504187f, -0.44504187f };
static const __m256 K_ratio_7_2_3 = { -0.80193774f, -0.80193774f, -0.80193774f, -0.80193774f, -0.80193774f, -0.80193774f, -0.80193774f, -0.80193774f };
static const __m256 K_ratio_7_3_2 = { -1.8019377f, -1.8019377f, -1.8019377f, -1.8019377f, -1.8019377f, -1.8019377f, -1.8019377f, -1.8019377f };
static const __m256 K_ratio_7_3_3 = { 2.2469796f, 2.2469796f, 2.2469796f, 2.2469796f, 2.2469796f, 2.2469796f, 2.2469796f, 2.2469796f };
static const __m256 K_sin_7_1 = { -0.7818315f, 0.7818315f, -0.7818315f, 0.7818315f, -0.7818315f, 0.7818315f, -0.7818315f, 0.7818315f };
static const __m256 K_sin_7_2 = { -0.9749279f, 0.9749279f, -0.9749279f, 0.9749279f, -0.9749279f, 0.9749279f, -0.9749279f, 0.9749279f };
static const __m256 K_sin_7_3 = { -0.43388374f, 0.43388374f, -0.43388374f, 0.43388374f, -0.43388374f, 0.43388374f, -0.43388374f, 0.43388374f };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix14_fcp_first_bwd_avx512_f32(const char *in0, const char *in, size_t S, const unsigned *place, size_t n, char *W)
{
    const size_t S3 = 3 * S;
    const char *in4 = in + 4 * S;
    const char *in8 = in + 8 * S;
    const char *in12 = in + 12 * S;
#pragma GCC unroll 1
    for (; n; n--) {
        char *const run0 = W + place[0];
        char *const run1 = W + place[1];
        char *const run2 = W + place[2];
        char *const run3 = W + place[3];
        const __m256 v0 = _mm256_loadu_ps((const float *)in0);
        const __m256 v1 = _mm256_loadu_ps((const float *)(in4 + 2 * S));
        const __m256 v2 = _mm256_add_ps(v0, v1);
        const __m256 v3 = _mm256_sub_ps(v0, v1);
        const __m256 v4 = _mm256_loadu_ps((const float *)(in + S));
        const __m256 v5 = _mm256_loadu_ps((const float *)in8);
        const __m256 v6 = _mm256_add_ps(v4, v5);
        const __m256 v7 = _mm256_sub_ps(v4, v5);
        const __m256 v8 = _mm256_loadu_ps((const float *)(in + S3));
        const __m256 v9 = _mm256_loadu_ps((const float *)(in8 + 2 * S));
        const __m256 v10 = _mm256_add_ps(v8, v9);
        const __m256 v11 = _mm256_sub_ps(v8, v9);
        const __m256 v12 = _mm256_loadu_ps((const float *)(in4 + S));
        const __m256 v13 = _mm256_loadu_ps((const float *)in12);
        const __m256 v14 = _mm256_add_ps(v12, v13);
        const __m256 v15 = _mm256_sub_ps(v12, v13);
        const __m256 v16 = _mm256_loadu_ps((const float *)(in4 + S3));
        const __m256 v17 = _mm256_loadu_ps((const float *)in);
        const __m256 v18 = _mm256_add_ps(v16, v17);
        const __m256 v19 = _mm256_sub_ps(v16, v17);
        const __m256 v20 = _mm256_loadu_ps((const float *)(in8 + S));
        const __m256 v21 = _mm256_loadu_ps((const float *)(in + 2 * S));
        const __m256 v22 = _mm256_add_ps(v20, v21);
        const __m256 v23 = _mm256_sub_ps(v20, v21);
        const __m256 v24 = _mm256_loadu_ps((const float *)(in8 + S3));
        const __m256 v25 = _mm256_loadu_ps((const float *)in4);
        const __m256 v26 = _mm256_add_ps(v24, v25);
        const __m256 v27 = _mm256_sub_ps(v24, v25);
        const __m256 v28 = _mm256_add_ps(v6, v26);
        const __m256 v29 = _mm256_sub_ps(v6, v26);
        const __m256 v30 = SWAP(v29);
        const __m256 v31 = _mm256_add_ps(v10, v22);
        const __m256 v32 = _mm256_sub_ps(v10, v22);
        const __m256 v33 = SWAP(v32);
        const __m256 v34 = _mm256_add_ps(v14, v18);
        const __m256 v35 = _mm256_sub_ps(v14, v18);
        const __m256 v36 = SWAP(v35);
        const __m256 v37 = _mm256_add_ps(v31, v34);
        const __m256 v38 = _mm256_add_ps(v28, v37);
        const __m256 v39 = _mm256_add_ps(v2, v38);
        const __m256 v40 = _mm256_fmadd_ps(K_cos_7_1, v28, v2);
        const __m256 v41 = _mm256_fmadd_ps(K_cos_7_2, v31, v40);
        const __m256 v42 = _mm256_fmadd_ps(K_cos_7_3, v34, v41);
        const __m256 v43 = _mm256_fmadd_ps(K_ratio_7_1_2, v33, v30);
        const __m256 v44 = _mm256_fmadd_ps(K_ratio_7_1_3, v36, v43);
        const __m256 v45 = _mm256_fmadd_ps(K_sin_7_1, v44, v42);
        const __m256 v46 = _mm256_fnmadd_ps(K_sin_7_1, v44, v42);
        const __m256 v47 = _mm256_fmadd_ps(K_cos_7_2, v28, v2);
        const __m256 v48 = _mm256_fmadd_ps(K_cos_7_3, v31, v47);
        const __m256 v49 = _mm256_fmadd_ps(K_cos_7_1, v34, v48);
        const __m256 v50 = _mm256_fmadd_ps(K_ratio_7_2_2, v33, v30);
        const __m256 v51 = _mm256_fmadd_ps(K_ratio_7_2_3, v36, v50);
        const __m256 v52 = _mm256_fmadd_ps(K_sin_7_2, v51, v49);
        const __m256 v53 = _mm256_fnmadd_ps(K_sin_7_2, v51, v49);
        const __m256 v54 = _mm256_fmadd_ps(K_cos_7_3, v28, v2);
        const __m256 v55 = _mm256_fmadd_ps(K_cos_7_1, v31, v54);
        const __m256 v56 = _mm256_fmadd_ps(K_cos_7_2, v34, v55);
        const __m256 v57 = _mm256_fmadd_ps(K_ratio_7_3_2, v33, v30);
        const __m256 v58 = _mm256_fmadd_ps(K_ratio_7_3_3, v36, v57);
        const __m256 v59 = _mm256_fmadd_ps(K_sin_7_3, v58, v56);
        const __m256 v60 = _mm256_fnmadd_ps(K_sin_7_3, v58, v56);
        const __m256 v61 = _mm256_add_ps(v7, v27);
        const __m256 v62 = _mm256_sub_ps(v7, v27);
        const __m256 v63 = SWAP(v62);
        const __m256 v64 = _mm256_add_ps(v11, v23);
        const __m256 v65 = _mm256_sub_ps(v11, v23);
        const __m256 v66 = SWAP(v65);
        const __m256 v67 = _mm256_add_ps(v15, v19);
        const __m256 v68 = _mm256_sub_ps(v15, v19);
        const __m256 v69 = SWAP(v68);
        const __m256 v70 = _mm256_add_ps(v64, v67);
        const __m256 v71 = _mm256_add_ps(v61, v70);
        const __m256 v72 = _mm256_add_ps(v3, v71);
        const __m256 v73 = _mm256_fmadd_ps(K_cos_7_1, v61, v3);
        const __m256 v74 = _mm256_fmadd_ps(K_cos_7_2, v64, v73);
        const __m256 v75 = _mm256_fmadd_ps(K_cos_7_3, v67, v74);
        const __m256 v76 = _mm256_fmadd_ps(K_ratio_7_1_2, v66, v63);
        const __m256 v77 = _mm256_fmadd_ps(K_ratio_7_1_3, v69, v76);
        const __m256 v78 = _mm256_fmadd_ps(K_sin_7_1, v77, v75);
        const __m256 v79 = _mm256_fnmadd_ps(K_sin_7_1, v77, v75);
        const __m256 v80 = _mm256_fmadd_ps(K_cos_7_2, v61, v3);
        const __m256 v81 = _mm256_fmadd_ps(K_cos_7_3, v64, v80);
        const __m256 v82 = _mm256_fmadd_ps(K_cos_7_1, v67, v81);
        const __m256 v83 = _mm256_fmadd_ps(K_ratio_7_2_2, v66, v63);
        const __m256 v84 = _mm256_fmadd_ps(K_ratio_7_2_3, v69, v83);
        const __m256 v85 = _mm256_fmadd_ps(K_sin_7_2, v84, v82);
        const __m256 v86 = _mm256_fnmadd_ps(K_sin_7_2, v84, v82);
        const __m256 v87 = _mm256_fmadd_ps(K_cos_7_3, v61, v3);
        const __m256 v88 = _mm256_fmadd_ps(K_cos_7_1, v64, v87);
        const __m256 v89 = _mm256_fmadd_ps(K_cos_7_2, v67, v88);
        const __m256 v90 = _mm256_fmadd_ps(K_ratio_7_3_2, v66, v63);
        const __m256 v91 = _mm256_fmadd_ps(K_ratio_7_3_3, v69, v90);
        const __m256 v92 = _mm256_fmadd_ps(K_sin_7_3, v91, v89);
        const __m256 v93 = _mm256_fnmadd_ps(K_sin_7_3, v91, v89);
        const __m256 v94 = PAIRLO(v39, v78);
        const __m256 v95 = PAIRHI(v39, v78);
        const __m256 v96 = PAIRLO(v52, v92);
        const __m256 v97 = PAIRHI(v52, v92);
        const __m256 v98 = LANES_LOW(v94, v96);
        _mm256_storeu_ps((float *)run0, v98);
        const __m256 v99 = LANES_LOW(v95, v97);
        _mm256_storeu_ps((float *)run1, v99);
        const __m256 v100 = LANES_HIGH(v94, v96);
        _mm256_storeu_ps((float *)run2, v100);
        const __m256 v101 = LANES_HIGH(v95, v97);
        _mm256_storeu_ps((float *)run3, v101);
        const __m256 v102 = PAIRLO(v60, v86);
        const __m256 v103 = PAIRHI(v60, v86);
        const __m256 v104 = PAIRLO(v46, v72);
        const __m256 v105 = PAIRHI(v46, v72);
        const __m256 v106 = LANES_LOW(v102, v104);
        _mm256_storeu_ps((float *)(run0 + 32), v106);
        const __m256 v107 = LANES_LOW(v103, v105);
        _mm256_storeu_ps((float *)(run1 + 32), v107);
        const __m256 v108 = LANES_HIGH(v102, v104);
        _mm256_storeu_ps((float *)(run2 + 32), v108);
        const __m256 v109 = LANES_HIGH(v103, v105);
        _mm256_storeu_ps((float *)(run3 + 32), v109);
        const __m256 v110 = PAIRLO(v45, v85);
        const __m256 v111 = PAIRHI(v45, v85);
        const __m256 v112 = PAIRLO(v59, v93);
        const __m256 v113 = PAIRHI(v59, v93);
        const __m256 v114 = LANES_LOW(v110, v112);
        _mm256_storeu_ps((float *)(run0 + 64), v114);
        const __m256 v115 = LANES_LOW(v111, v113);
        _mm256_storeu_ps((float *)(run1 + 64), v115);
        const __m256 v116 = LANES_HIGH(v110, v112);
        _mm256_storeu_ps((float *)(run2 + 64), v116);
        const __m256 v117 = LANES_HIGH(v111, v113);
        _mm256_storeu_ps((float *)(run3 + 64), v117);
        const __m256 v118 = PAIRLO(v53, v79);
        _mm256_storeu_ps((float *)(run0 + 96), v118);
        const __m256 v119 = PAIRHI(v53, v79);
        _mm256_storeu_ps((float *)(run1 + 96), v119);
        const __m256 v120 = LANES_SWAP(v118);
        _mm256_storeu_ps((float *)(run2 + 96), v120);
        const __m256 v121 = LANES_SWAP(v119);
        _mm256_storeu_ps((float *)(run3 + 96), v121);
        in0 += 32; in += 32; in4 += 32; in8 += 32; in12 += 32; place += 4;
    }
}
