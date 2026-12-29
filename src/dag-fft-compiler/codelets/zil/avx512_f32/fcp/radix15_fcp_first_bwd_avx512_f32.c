/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix15_fcp_first_bwd_avx512_f32 - the first stage of FCP, of radix 15.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   The backward DFTs of columns of the caller's array, without twiddles: 15 elements each, S
 *   apart. A turn takes 4 neighbouring columns, and the next turn the 4 after them. in points to
 *   element 1 of the first column and in0 to its element 0, which stands apart where the number
 *   of the column is negative.
 *   The results of a column are one run in the plane W, 16 values, of which the last 1 are
 *   results of other columns and count for nothing. place holds where the runs begin, 4 for each
 *   turn.
 *   The values are interleaved, 4 in a vector. All distances are in bytes.
 *   The transform is one of 3 x 5 points. The two numbers are coprime, so there are no twiddles
 *   between the two steps.
 *
 * Figures, one turn of the loop: 4 columns
 *   register width         256 bits (ymm): 8 floats in a register, 32 registers
 *   arithmetic             78: 36 add/sub, 0 mul, 42 fused multiply-add, 0 sign flips
 *   shuffles               42
 *   loads / stores         15 / 16
 *   values alive at once   16 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_fcp.exe --isa avx512_f32 --kernel radix15_fcp_first_bwd_avx512_f32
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
static const __m256 K_half = { 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f };
static const __m256 K_quarter = { 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f };
static const __m256 K_ratio_5 = { 0.618034f, 0.618034f, 0.618034f, 0.618034f, 0.618034f, 0.618034f, 0.618034f, 0.618034f };
static const __m256 K_root_5 = { 0.559017f, 0.559017f, 0.559017f, 0.559017f, 0.559017f, 0.559017f, 0.559017f, 0.559017f };
static const __m256 K_sin_3 = { -0.8660254f, 0.8660254f, -0.8660254f, 0.8660254f, -0.8660254f, 0.8660254f, -0.8660254f, 0.8660254f };
static const __m256 K_sin_5 = { -0.95105652f, 0.95105652f, -0.95105652f, 0.95105652f, -0.95105652f, 0.95105652f, -0.95105652f, 0.95105652f };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix15_fcp_first_bwd_avx512_f32(const char *in0, const char *in, size_t S, const unsigned *place, size_t n, char *W)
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
        const __m256 v1 = _mm256_loadu_ps((const float *)in4);
        const __m256 v2 = _mm256_loadu_ps((const float *)(in8 + S));
        const __m256 v3 = _mm256_add_ps(v1, v2);
        const __m256 v4 = _mm256_sub_ps(v1, v2);
        const __m256 v5 = SWAP(v4);
        const __m256 v0 = _mm256_loadu_ps((const float *)in0);
        const __m256 v6 = _mm256_add_ps(v0, v3);
        const __m256 v7 = _mm256_fnmadd_ps(K_half, v3, v0);
        const __m256 v8 = _mm256_fmadd_ps(K_sin_3, v5, v7);
        const __m256 v9 = _mm256_fnmadd_ps(K_sin_3, v5, v7);
        const __m256 v11 = _mm256_loadu_ps((const float *)(in4 + S3));
        const __m256 v12 = _mm256_loadu_ps((const float *)in12);
        const __m256 v13 = _mm256_add_ps(v11, v12);
        const __m256 v14 = _mm256_sub_ps(v11, v12);
        const __m256 v15 = SWAP(v14);
        const __m256 v10 = _mm256_loadu_ps((const float *)(in + 2 * S));
        const __m256 v16 = _mm256_add_ps(v10, v13);
        const __m256 v17 = _mm256_fnmadd_ps(K_half, v13, v10);
        const __m256 v18 = _mm256_fmadd_ps(K_sin_3, v15, v17);
        const __m256 v19 = _mm256_fnmadd_ps(K_sin_3, v15, v17);
        const __m256 v21 = _mm256_loadu_ps((const float *)(in8 + 2 * S));
        const __m256 v22 = _mm256_loadu_ps((const float *)in);
        const __m256 v23 = _mm256_add_ps(v21, v22);
        const __m256 v24 = _mm256_sub_ps(v21, v22);
        const __m256 v25 = SWAP(v24);
        const __m256 v20 = _mm256_loadu_ps((const float *)(in4 + S));
        const __m256 v26 = _mm256_add_ps(v20, v23);
        const __m256 v27 = _mm256_fnmadd_ps(K_half, v23, v20);
        const __m256 v28 = _mm256_fmadd_ps(K_sin_3, v25, v27);
        const __m256 v29 = _mm256_fnmadd_ps(K_sin_3, v25, v27);
        const __m256 v31 = _mm256_loadu_ps((const float *)(in12 + S));
        const __m256 v32 = _mm256_loadu_ps((const float *)(in + S3));
        const __m256 v33 = _mm256_add_ps(v31, v32);
        const __m256 v34 = _mm256_sub_ps(v31, v32);
        const __m256 v35 = SWAP(v34);
        const __m256 v30 = _mm256_loadu_ps((const float *)in8);
        const __m256 v36 = _mm256_add_ps(v30, v33);
        const __m256 v37 = _mm256_fnmadd_ps(K_half, v33, v30);
        const __m256 v38 = _mm256_fmadd_ps(K_sin_3, v35, v37);
        const __m256 v39 = _mm256_fnmadd_ps(K_sin_3, v35, v37);
        const __m256 v41 = _mm256_loadu_ps((const float *)(in + S));
        const __m256 v42 = _mm256_loadu_ps((const float *)(in4 + 2 * S));
        const __m256 v43 = _mm256_add_ps(v41, v42);
        const __m256 v44 = _mm256_sub_ps(v41, v42);
        const __m256 v45 = SWAP(v44);
        const __m256 v40 = _mm256_loadu_ps((const float *)(in8 + S3));
        const __m256 v46 = _mm256_add_ps(v40, v43);
        const __m256 v47 = _mm256_fnmadd_ps(K_half, v43, v40);
        const __m256 v48 = _mm256_fmadd_ps(K_sin_3, v45, v47);
        const __m256 v49 = _mm256_fnmadd_ps(K_sin_3, v45, v47);
        const __m256 v50 = _mm256_add_ps(v16, v46);
        const __m256 v51 = _mm256_sub_ps(v16, v46);
        const __m256 v52 = SWAP(v51);
        const __m256 v53 = _mm256_add_ps(v26, v36);
        const __m256 v54 = _mm256_sub_ps(v26, v36);
        const __m256 v55 = SWAP(v54);
        const __m256 v56 = _mm256_add_ps(v50, v53);
        const __m256 v57 = _mm256_sub_ps(v50, v53);
        const __m256 v58 = _mm256_add_ps(v6, v56);
        const __m256 v59 = _mm256_fnmadd_ps(K_quarter, v56, v6);
        const __m256 v60 = _mm256_fmadd_ps(K_root_5, v57, v59);
        const __m256 v61 = _mm256_fnmadd_ps(K_root_5, v57, v59);
        const __m256 v62 = _mm256_fmadd_ps(K_ratio_5, v55, v52);
        const __m256 v63 = _mm256_fmsub_ps(K_ratio_5, v52, v55);
        const __m256 v64 = _mm256_fmadd_ps(K_sin_5, v62, v60);
        const __m256 v65 = _mm256_fnmadd_ps(K_sin_5, v62, v60);
        const __m256 v66 = _mm256_fmadd_ps(K_sin_5, v63, v61);
        const __m256 v67 = _mm256_fnmadd_ps(K_sin_5, v63, v61);
        const __m256 v68 = _mm256_add_ps(v18, v48);
        const __m256 v69 = _mm256_sub_ps(v18, v48);
        const __m256 v70 = SWAP(v69);
        const __m256 v71 = _mm256_add_ps(v28, v38);
        const __m256 v72 = _mm256_sub_ps(v28, v38);
        const __m256 v73 = SWAP(v72);
        const __m256 v74 = _mm256_add_ps(v68, v71);
        const __m256 v75 = _mm256_sub_ps(v68, v71);
        const __m256 v76 = _mm256_add_ps(v8, v74);
        const __m256 v77 = _mm256_fnmadd_ps(K_quarter, v74, v8);
        const __m256 v78 = _mm256_fmadd_ps(K_root_5, v75, v77);
        const __m256 v79 = _mm256_fnmadd_ps(K_root_5, v75, v77);
        const __m256 v80 = _mm256_fmadd_ps(K_ratio_5, v73, v70);
        const __m256 v81 = _mm256_fmsub_ps(K_ratio_5, v70, v73);
        const __m256 v82 = _mm256_fmadd_ps(K_sin_5, v80, v78);
        const __m256 v83 = _mm256_fnmadd_ps(K_sin_5, v80, v78);
        const __m256 v84 = _mm256_fmadd_ps(K_sin_5, v81, v79);
        const __m256 v85 = _mm256_fnmadd_ps(K_sin_5, v81, v79);
        const __m256 v86 = _mm256_add_ps(v19, v49);
        const __m256 v87 = _mm256_sub_ps(v19, v49);
        const __m256 v88 = SWAP(v87);
        const __m256 v89 = _mm256_add_ps(v29, v39);
        const __m256 v90 = _mm256_sub_ps(v29, v39);
        const __m256 v91 = SWAP(v90);
        const __m256 v92 = _mm256_add_ps(v86, v89);
        const __m256 v93 = _mm256_sub_ps(v86, v89);
        const __m256 v94 = _mm256_add_ps(v9, v92);
        const __m256 v95 = _mm256_fnmadd_ps(K_quarter, v92, v9);
        const __m256 v96 = _mm256_fmadd_ps(K_root_5, v93, v95);
        const __m256 v97 = _mm256_fnmadd_ps(K_root_5, v93, v95);
        const __m256 v98 = _mm256_fmadd_ps(K_ratio_5, v91, v88);
        const __m256 v99 = _mm256_fmsub_ps(K_ratio_5, v88, v91);
        const __m256 v100 = _mm256_fmadd_ps(K_sin_5, v98, v96);
        const __m256 v101 = _mm256_fnmadd_ps(K_sin_5, v98, v96);
        const __m256 v102 = _mm256_fmadd_ps(K_sin_5, v99, v97);
        const __m256 v103 = _mm256_fnmadd_ps(K_sin_5, v99, v97);
        const __m256 v104 = PAIRLO(v58, v82);
        const __m256 v105 = PAIRHI(v58, v82);
        const __m256 v106 = PAIRLO(v102, v67);
        const __m256 v107 = PAIRHI(v102, v67);
        const __m256 v108 = LANES_LOW(v104, v106);
        _mm256_storeu_ps((float *)run0, v108);
        const __m256 v109 = LANES_LOW(v105, v107);
        _mm256_storeu_ps((float *)run1, v109);
        const __m256 v110 = LANES_HIGH(v104, v106);
        _mm256_storeu_ps((float *)run2, v110);
        const __m256 v111 = LANES_HIGH(v105, v107);
        _mm256_storeu_ps((float *)run3, v111);
        const __m256 v112 = PAIRLO(v83, v94);
        const __m256 v113 = PAIRHI(v83, v94);
        const __m256 v114 = PAIRLO(v64, v84);
        const __m256 v115 = PAIRHI(v64, v84);
        const __m256 v116 = LANES_LOW(v112, v114);
        _mm256_storeu_ps((float *)(run0 + 32), v116);
        const __m256 v117 = LANES_LOW(v113, v115);
        _mm256_storeu_ps((float *)(run1 + 32), v117);
        const __m256 v118 = LANES_HIGH(v112, v114);
        _mm256_storeu_ps((float *)(run2 + 32), v118);
        const __m256 v119 = LANES_HIGH(v113, v115);
        _mm256_storeu_ps((float *)(run3 + 32), v119);
        const __m256 v120 = PAIRLO(v103, v65);
        const __m256 v121 = PAIRHI(v103, v65);
        const __m256 v122 = PAIRLO(v76, v100);
        const __m256 v123 = PAIRHI(v76, v100);
        const __m256 v124 = LANES_LOW(v120, v122);
        _mm256_storeu_ps((float *)(run0 + 64), v124);
        const __m256 v125 = LANES_LOW(v121, v123);
        _mm256_storeu_ps((float *)(run1 + 64), v125);
        const __m256 v126 = LANES_HIGH(v120, v122);
        _mm256_storeu_ps((float *)(run2 + 64), v126);
        const __m256 v127 = LANES_HIGH(v121, v123);
        _mm256_storeu_ps((float *)(run3 + 64), v127);
        const __m256 v128 = PAIRLO(v66, v85);
        const __m256 v129 = PAIRHI(v66, v85);
        const __m256 v130 = PAIRHI(v101, v101);
        const __m256 v131 = LANES_LOW(v128, v101);
        _mm256_storeu_ps((float *)(run0 + 96), v131);
        const __m256 v132 = LANES_LOW(v129, v130);
        _mm256_storeu_ps((float *)(run1 + 96), v132);
        const __m256 v133 = LANES_HIGH(v128, v101);
        _mm256_storeu_ps((float *)(run2 + 96), v133);
        const __m256 v134 = LANES_HIGH(v129, v130);
        _mm256_storeu_ps((float *)(run3 + 96), v134);
        in0 += 32; in += 32; in4 += 32; in8 += 32; in12 += 32; place += 4;
    }
}
