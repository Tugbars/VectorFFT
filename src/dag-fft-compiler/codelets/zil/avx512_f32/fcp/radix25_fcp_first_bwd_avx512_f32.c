/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix25_fcp_first_bwd_avx512_f32 - the first stage of FCP, of radix 25.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   The backward DFTs of columns of the caller's array, without twiddles: 25 elements each, S
 *   apart. A turn takes 4 neighbouring columns, and the next turn the 4 after them. in points to
 *   element 1 of the first column and in0 to its element 0, which stands apart where the number
 *   of the column is negative.
 *   The results of a column are one run in the plane W, 28 values, of which the last 3 are
 *   results of other columns and count for nothing. place holds where the runs begin, 4 for each
 *   turn.
 *   The values are interleaved, 4 in a vector. All distances are in bytes.
 *   The transform is one of 5 x 5 points, with the twiddles between the two steps inside the
 *   constants of the second one.
 *
 * Figures, one turn of the loop: 4 columns
 *   register width         256 bits (ymm): 8 floats in a register, 32 registers
 *   arithmetic             176: 32 add/sub, 0 mul, 144 fused multiply-add, 0 sign flips
 *   shuffles               71
 *   loads / stores         25 / 28
 *   values alive at once   26 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_fcp.exe --isa avx512_f32 --kernel radix25_fcp_first_bwd_avx512_f32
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
/* one, by reference: a multiply-add by it stays one */
extern const float fcp_one_avx512_f32[8];
#define K_one (*(const __m256 *)fcp_one_avx512_f32)
static const __m256 K_quarter = { 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f };
static const __m256 K_ratio_5 = { 0.618034f, 0.618034f, 0.618034f, 0.618034f, 0.618034f, 0.618034f, 0.618034f, 0.618034f };
static const __m256 K_root_5 = { 0.559017f, 0.559017f, 0.559017f, 0.559017f, 0.559017f, 0.559017f, 0.559017f, 0.559017f };
static const __m256 K_sin_5 = { -0.95105652f, 0.95105652f, -0.95105652f, 0.95105652f, -0.95105652f, 0.95105652f, -0.95105652f, 0.95105652f };
static const __m256 K_w25_1_0 = { 0.25675636f, -0.25675636f, 0.25675636f, -0.25675636f, 0.25675636f, -0.25675636f, 0.25675636f, -0.25675636f };
static const __m256 K_w25_1_1 = { 0.5497547f, -0.5497547f, 0.5497547f, -0.5497547f, 0.5497547f, -0.5497547f, 0.5497547f, -0.5497547f };
static const __m256 K_w25_1_2 = { 0.90473045f, 0.90473045f, 0.90473045f, 0.90473045f, 0.90473045f, 0.90473045f, 0.90473045f, 0.90473045f };
static const __m256 K_w25_1_3 = { 0.96858316f, 0.96858316f, 0.96858316f, 0.96858316f, 0.96858316f, 0.96858316f, 0.96858316f, 0.96858316f };
static const __m256 K_w25_1_4 = { 0.24214579f, 0.24214579f, 0.24214579f, 0.24214579f, 0.24214579f, 0.24214579f, 0.24214579f, 0.24214579f };
static const __m256 K_w25_1_5 = { 0.54145445f, 0.54145445f, 0.54145445f, 0.54145445f, 0.54145445f, 0.54145445f, 0.54145445f, 0.54145445f };
static const __m256 K_w25_1_6 = { 0.55915417f, 0.55915417f, 0.55915417f, 0.55915417f, 0.55915417f, 0.55915417f, 0.55915417f, 0.55915417f };
static const __m256 K_w25_1_7 = { -0.9211773f, 0.9211773f, -0.9211773f, 0.9211773f, -0.9211773f, 0.9211773f, -0.9211773f, 0.9211773f };
static const __m256 K_w25_1_8 = { 1.4638846f, 1.4638846f, 1.4638846f, 1.4638846f, 1.4638846f, 1.4638846f, 1.4638846f, 1.4638846f };
static const __m256 K_w25_1_9 = { -0.5693189f, 0.5693189f, -0.5693189f, 0.5693189f, -0.5693189f, 0.5693189f, -0.5693189f, 0.5693189f };
static const __m256 K_w25_2_0 = { 0.5497547f, -0.5497547f, 0.5497547f, -0.5497547f, 0.5497547f, -0.5497547f, 0.5497547f, -0.5497547f };
static const __m256 K_w25_2_1 = { 1.5757479f, -1.5757479f, 1.5757479f, -1.5757479f, 1.5757479f, -1.5757479f, 1.5757479f, -1.5757479f };
static const __m256 K_w25_2_2 = { 0.611460356f, 0.611460356f, 0.611460356f, 0.611460356f, 0.611460356f, 0.611460356f, 0.611460356f, 0.611460356f };
static const __m256 K_w25_2_3 = { 0.87630668f, 0.87630668f, 0.87630668f, 0.87630668f, 0.87630668f, 0.87630668f, 0.87630668f, 0.87630668f };
static const __m256 K_w25_2_4 = { 0.21907667f, 0.21907667f, 0.21907667f, 0.21907667f, 0.21907667f, 0.21907667f, 0.21907667f, 0.21907667f };
static const __m256 K_w25_2_5 = { 0.48987033f, 0.48987033f, 0.48987033f, 0.48987033f, 0.48987033f, 0.48987033f, 0.48987033f, 0.48987033f };
static const __m256 K_w25_2_6 = { 0.37790328f, 0.37790328f, 0.37790328f, 0.37790328f, 0.37790328f, 0.37790328f, 0.37790328f, 0.37790328f };
static const __m256 K_w25_2_7 = { -0.8334172f, 0.8334172f, -0.8334172f, 0.8334172f, -0.8334172f, 0.8334172f, -0.8334172f, 0.8334172f };
static const __m256 K_w25_2_8 = { 0.9893636f, 0.9893636f, 0.9893636f, 0.9893636f, 0.9893636f, 0.9893636f, 0.9893636f, 0.9893636f };
static const __m256 K_w25_2_9 = { -0.51508014f, 0.51508014f, -0.51508014f, 0.51508014f, -0.51508014f, 0.51508014f, -0.51508014f, 0.51508014f };
static const __m256 K_w25_3_0 = { -0.5497547f, 0.5497547f, -0.5497547f, 0.5497547f, -0.5497547f, 0.5497547f, -0.5497547f, 0.5497547f };
static const __m256 K_w25_3_1 = { -1.5757479f, 1.5757479f, -1.5757479f, 1.5757479f, -1.5757479f, 1.5757479f, -1.5757479f, 1.5757479f };
static const __m256 K_w25_3_2 = { 0.611460356f, 0.611460356f, 0.611460356f, 0.611460356f, 0.611460356f, 0.611460356f, 0.611460356f, 0.611460356f };
static const __m256 K_w25_3_3 = { 0.87630668f, 0.87630668f, 0.87630668f, 0.87630668f, 0.87630668f, 0.87630668f, 0.87630668f, 0.87630668f };
static const __m256 K_w25_3_4 = { 0.21907667f, 0.21907667f, 0.21907667f, 0.21907667f, 0.21907667f, 0.21907667f, 0.21907667f, 0.21907667f };
static const __m256 K_w25_3_5 = { 0.48987033f, 0.48987033f, 0.48987033f, 0.48987033f, 0.48987033f, 0.48987033f, 0.48987033f, 0.48987033f };
static const __m256 K_w25_3_6 = { 0.37790328f, 0.37790328f, 0.37790328f, 0.37790328f, 0.37790328f, 0.37790328f, 0.37790328f, 0.37790328f };
static const __m256 K_w25_3_7 = { -0.8334172f, 0.8334172f, -0.8334172f, 0.8334172f, -0.8334172f, 0.8334172f, -0.8334172f, 0.8334172f };
static const __m256 K_w25_3_8 = { 0.9893636f, 0.9893636f, 0.9893636f, 0.9893636f, 0.9893636f, 0.9893636f, 0.9893636f, 0.9893636f };
static const __m256 K_w25_3_9 = { -0.51508014f, 0.51508014f, -0.51508014f, 0.51508014f, -0.51508014f, 0.51508014f, -0.51508014f, 0.51508014f };
static const __m256 K_w25_4_0 = { -0.25675636f, 0.25675636f, -0.25675636f, 0.25675636f, -0.25675636f, 0.25675636f, -0.25675636f, 0.25675636f };
static const __m256 K_w25_4_1 = { -0.5497547f, 0.5497547f, -0.5497547f, 0.5497547f, -0.5497547f, 0.5497547f, -0.5497547f, 0.5497547f };
static const __m256 K_w25_4_2 = { 0.90473045f, 0.90473045f, 0.90473045f, 0.90473045f, 0.90473045f, 0.90473045f, 0.90473045f, 0.90473045f };
static const __m256 K_w25_4_3 = { 0.96858316f, 0.96858316f, 0.96858316f, 0.96858316f, 0.96858316f, 0.96858316f, 0.96858316f, 0.96858316f };
static const __m256 K_w25_4_4 = { 0.24214579f, 0.24214579f, 0.24214579f, 0.24214579f, 0.24214579f, 0.24214579f, 0.24214579f, 0.24214579f };
static const __m256 K_w25_4_5 = { 0.54145445f, 0.54145445f, 0.54145445f, 0.54145445f, 0.54145445f, 0.54145445f, 0.54145445f, 0.54145445f };
static const __m256 K_w25_4_6 = { 0.55915417f, 0.55915417f, 0.55915417f, 0.55915417f, 0.55915417f, 0.55915417f, 0.55915417f, 0.55915417f };
static const __m256 K_w25_4_7 = { -0.9211773f, 0.9211773f, -0.9211773f, 0.9211773f, -0.9211773f, 0.9211773f, -0.9211773f, 0.9211773f };
static const __m256 K_w25_4_8 = { 1.4638846f, 1.4638846f, 1.4638846f, 1.4638846f, 1.4638846f, 1.4638846f, 1.4638846f, 1.4638846f };
static const __m256 K_w25_4_9 = { -0.5693189f, 0.5693189f, -0.5693189f, 0.5693189f, -0.5693189f, 0.5693189f, -0.5693189f, 0.5693189f };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix25_fcp_first_bwd_avx512_f32(const char *in0, const char *in, size_t S, const unsigned *place, size_t n, char *W)
{
    const size_t S3 = 3 * S;
    const char *in4 = in + 4 * S;
    const char *in8 = in + 8 * S;
    const char *in12 = in + 12 * S;
    const char *in16 = in + 16 * S;
    const char *in20 = in + 20 * S;
#pragma GCC unroll 1
    for (; n; n--) {
        char *const run0 = W + place[0];
        char *const run1 = W + place[1];
        char *const run2 = W + place[2];
        char *const run3 = W + place[3];
        const __m256 v1 = _mm256_loadu_ps((const float *)in4);
        const __m256 v2 = _mm256_loadu_ps((const float *)(in16 + S3));
        const __m256 v3 = _mm256_fmadd_ps(v1, K_one, v2);
        const __m256 v4 = _mm256_sub_ps(v1, v2);
        const __m256 v5 = SWAP(v4);
        const __m256 v6 = _mm256_loadu_ps((const float *)(in8 + S));
        const __m256 v7 = _mm256_loadu_ps((const float *)(in12 + 2 * S));
        const __m256 v8 = _mm256_fmadd_ps(v6, K_one, v7);
        const __m256 v9 = _mm256_sub_ps(v6, v7);
        const __m256 v10 = SWAP(v9);
        const __m256 v11 = _mm256_fmadd_ps(v3, K_one, v8);
        const __m256 v12 = _mm256_fmsub_ps(v3, K_one, v8);
        const __m256 v0 = _mm256_loadu_ps((const float *)in0);
        const __m256 v13 = _mm256_fmadd_ps(v0, K_one, v11);
        const __m256 v14 = _mm256_fnmadd_ps(K_quarter, v11, v0);
        const __m256 v15 = _mm256_fmadd_ps(K_root_5, v12, v14);
        const __m256 v16 = _mm256_fnmadd_ps(K_root_5, v12, v14);
        const __m256 v17 = _mm256_fmadd_ps(K_ratio_5, v10, v5);
        const __m256 v18 = _mm256_fmsub_ps(K_ratio_5, v5, v10);
        const __m256 v19 = _mm256_fmadd_ps(K_sin_5, v17, v15);
        const __m256 v20 = _mm256_fnmadd_ps(K_sin_5, v17, v15);
        const __m256 v21 = _mm256_fmadd_ps(K_sin_5, v18, v16);
        const __m256 v22 = _mm256_fnmadd_ps(K_sin_5, v18, v16);
        const __m256 v24 = _mm256_loadu_ps((const float *)(in4 + S));
        const __m256 v25 = _mm256_loadu_ps((const float *)in20);
        const __m256 v26 = _mm256_fmadd_ps(v24, K_one, v25);
        const __m256 v27 = _mm256_fmsub_ps(v24, K_one, v25);
        const __m256 v28 = SWAP(v27);
        const __m256 v29 = _mm256_loadu_ps((const float *)(in8 + 2 * S));
        const __m256 v30 = _mm256_loadu_ps((const float *)(in12 + S3));
        const __m256 v31 = _mm256_fmadd_ps(v29, K_one, v30);
        const __m256 v32 = _mm256_sub_ps(v29, v30);
        const __m256 v33 = SWAP(v32);
        const __m256 v34 = _mm256_fmadd_ps(v26, K_one, v31);
        const __m256 v35 = _mm256_sub_ps(v26, v31);
        const __m256 v23 = _mm256_loadu_ps((const float *)in);
        const __m256 v36 = _mm256_add_ps(v23, v34);
        const __m256 v37 = _mm256_fnmadd_ps(K_quarter, v34, v23);
        const __m256 v38 = _mm256_fmadd_ps(K_root_5, v35, v37);
        const __m256 v39 = _mm256_fnmadd_ps(K_root_5, v35, v37);
        const __m256 v40 = _mm256_fmadd_ps(K_ratio_5, v33, v28);
        const __m256 v41 = _mm256_fmsub_ps(K_ratio_5, v28, v33);
        const __m256 v42 = _mm256_fmadd_ps(K_sin_5, v40, v38);
        const __m256 v43 = _mm256_fnmadd_ps(K_sin_5, v40, v38);
        const __m256 v44 = _mm256_fmadd_ps(K_sin_5, v41, v39);
        const __m256 v45 = _mm256_fnmadd_ps(K_sin_5, v41, v39);
        const __m256 v47 = _mm256_loadu_ps((const float *)(in4 + 2 * S));
        const __m256 v48 = _mm256_loadu_ps((const float *)(in20 + S));
        const __m256 v49 = _mm256_fmadd_ps(v47, K_one, v48);
        const __m256 v50 = _mm256_sub_ps(v47, v48);
        const __m256 v51 = SWAP(v50);
        const __m256 v52 = _mm256_loadu_ps((const float *)(in8 + S3));
        const __m256 v53 = _mm256_loadu_ps((const float *)in16);
        const __m256 v54 = _mm256_fmadd_ps(v52, K_one, v53);
        const __m256 v55 = _mm256_sub_ps(v52, v53);
        const __m256 v56 = SWAP(v55);
        const __m256 v57 = _mm256_fmadd_ps(v49, K_one, v54);
        const __m256 v58 = _mm256_fmsub_ps(v49, K_one, v54);
        const __m256 v46 = _mm256_loadu_ps((const float *)(in + S));
        const __m256 v59 = _mm256_fmadd_ps(v46, K_one, v57);
        const __m256 v60 = _mm256_fnmadd_ps(K_quarter, v57, v46);
        const __m256 v61 = _mm256_fmadd_ps(K_root_5, v58, v60);
        const __m256 v62 = _mm256_fnmadd_ps(K_root_5, v58, v60);
        const __m256 v63 = _mm256_fmadd_ps(K_ratio_5, v56, v51);
        const __m256 v64 = _mm256_fmsub_ps(K_ratio_5, v51, v56);
        const __m256 v65 = _mm256_fmadd_ps(K_sin_5, v63, v61);
        const __m256 v66 = _mm256_fnmadd_ps(K_sin_5, v63, v61);
        const __m256 v67 = _mm256_fmadd_ps(K_sin_5, v64, v62);
        const __m256 v68 = _mm256_fnmadd_ps(K_sin_5, v64, v62);
        const __m256 v70 = _mm256_loadu_ps((const float *)(in + 2 * S));
        const __m256 v71 = _mm256_loadu_ps((const float *)(in16 + S));
        const __m256 v72 = _mm256_fmadd_ps(v70, K_one, v71);
        const __m256 v73 = _mm256_sub_ps(v70, v71);
        const __m256 v74 = SWAP(v73);
        const __m256 v75 = _mm256_loadu_ps((const float *)(in4 + S3));
        const __m256 v76 = _mm256_loadu_ps((const float *)in12);
        const __m256 v77 = _mm256_add_ps(v75, v76);
        const __m256 v78 = _mm256_sub_ps(v75, v76);
        const __m256 v79 = SWAP(v78);
        const __m256 v80 = _mm256_add_ps(v72, v77);
        const __m256 v81 = _mm256_fmsub_ps(v72, K_one, v77);
        const __m256 v69 = _mm256_loadu_ps((const float *)(in20 + 2 * S));
        const __m256 v82 = _mm256_add_ps(v69, v80);
        const __m256 v83 = _mm256_fnmadd_ps(K_quarter, v80, v69);
        const __m256 v84 = _mm256_fmadd_ps(K_root_5, v81, v83);
        const __m256 v85 = _mm256_fnmadd_ps(K_root_5, v81, v83);
        const __m256 v86 = _mm256_fmadd_ps(K_ratio_5, v79, v74);
        const __m256 v87 = _mm256_fmsub_ps(K_ratio_5, v74, v79);
        const __m256 v88 = _mm256_fmadd_ps(K_sin_5, v86, v84);
        const __m256 v89 = _mm256_fnmadd_ps(K_sin_5, v86, v84);
        const __m256 v90 = _mm256_fmadd_ps(K_sin_5, v87, v85);
        const __m256 v91 = _mm256_fnmadd_ps(K_sin_5, v87, v85);
        const __m256 v93 = _mm256_loadu_ps((const float *)(in + S3));
        const __m256 v94 = _mm256_loadu_ps((const float *)(in16 + 2 * S));
        const __m256 v95 = _mm256_add_ps(v93, v94);
        const __m256 v96 = _mm256_sub_ps(v93, v94);
        const __m256 v97 = SWAP(v96);
        const __m256 v98 = _mm256_loadu_ps((const float *)in8);
        const __m256 v99 = _mm256_loadu_ps((const float *)(in12 + S));
        const __m256 v100 = _mm256_fmadd_ps(v98, K_one, v99);
        const __m256 v101 = _mm256_sub_ps(v98, v99);
        const __m256 v102 = SWAP(v101);
        const __m256 v103 = _mm256_add_ps(v95, v100);
        const __m256 v104 = _mm256_fmsub_ps(v95, K_one, v100);
        const __m256 v92 = _mm256_loadu_ps((const float *)(in20 + S3));
        const __m256 v105 = _mm256_fmadd_ps(v92, K_one, v103);
        const __m256 v106 = _mm256_fnmadd_ps(K_quarter, v103, v92);
        const __m256 v107 = _mm256_fmadd_ps(K_root_5, v104, v106);
        const __m256 v108 = _mm256_fnmadd_ps(K_root_5, v104, v106);
        const __m256 v109 = _mm256_fmadd_ps(K_ratio_5, v102, v97);
        const __m256 v110 = _mm256_fmsub_ps(K_ratio_5, v97, v102);
        const __m256 v111 = _mm256_fmadd_ps(K_sin_5, v109, v107);
        const __m256 v112 = _mm256_fnmadd_ps(K_sin_5, v109, v107);
        const __m256 v113 = _mm256_fmadd_ps(K_sin_5, v110, v108);
        const __m256 v114 = _mm256_fnmadd_ps(K_sin_5, v110, v108);
        const __m256 v115 = _mm256_add_ps(v36, v105);
        const __m256 v116 = _mm256_sub_ps(v36, v105);
        const __m256 v117 = SWAP(v116);
        const __m256 v118 = _mm256_fmadd_ps(v59, K_one, v82);
        const __m256 v119 = _mm256_fmsub_ps(v59, K_one, v82);
        const __m256 v120 = SWAP(v119);
        const __m256 v121 = _mm256_add_ps(v115, v118);
        const __m256 v122 = _mm256_sub_ps(v115, v118);
        const __m256 v123 = _mm256_add_ps(v13, v121);
        const __m256 v124 = _mm256_fnmadd_ps(K_quarter, v121, v13);
        const __m256 v125 = _mm256_fmadd_ps(K_root_5, v122, v124);
        const __m256 v126 = _mm256_fnmadd_ps(K_root_5, v122, v124);
        const __m256 v127 = _mm256_fmadd_ps(K_ratio_5, v120, v117);
        const __m256 v128 = _mm256_fmsub_ps(K_ratio_5, v117, v120);
        const __m256 v129 = _mm256_fmadd_ps(K_sin_5, v127, v125);
        const __m256 v130 = _mm256_fnmadd_ps(K_sin_5, v127, v125);
        const __m256 v131 = _mm256_fmadd_ps(K_sin_5, v128, v126);
        const __m256 v132 = _mm256_fnmadd_ps(K_sin_5, v128, v126);
        const __m256 v133 = _mm256_fmadd_ps(v42, K_one, v111);
        const __m256 v134 = _mm256_sub_ps(v42, v111);
        const __m256 v135 = SWAP(v134);
        const __m256 v136 = _mm256_fnmadd_ps(K_w25_1_0, v135, v133);
        const __m256 v137 = _mm256_fmadd_ps(K_w25_1_0, v133, v135);
        const __m256 v138 = _mm256_add_ps(v65, v88);
        const __m256 v139 = _mm256_sub_ps(v65, v88);
        const __m256 v140 = SWAP(v139);
        const __m256 v141 = _mm256_fnmadd_ps(K_w25_1_1, v140, v138);
        const __m256 v142 = _mm256_fmadd_ps(K_w25_1_1, v138, v140);
        const __m256 v143 = _mm256_fnmadd_ps(K_w25_1_2, v141, v136);
        const __m256 v144 = _mm256_fmadd_ps(K_w25_1_2, v141, v136);
        const __m256 v145 = _mm256_fmadd_ps(K_w25_1_3, v144, v19);
        const __m256 v146 = _mm256_fnmadd_ps(K_w25_1_4, v144, v19);
        const __m256 v147 = _mm256_fnmadd_ps(K_w25_1_5, v143, v146);
        const __m256 v148 = _mm256_fmadd_ps(K_w25_1_5, v143, v146);
        const __m256 v149 = _mm256_fmadd_ps(K_w25_1_6, v142, v137);
        const __m256 v150 = _mm256_fnmadd_ps(K_w25_1_8, v142, v137);
        const __m256 v151 = _mm256_fmadd_ps(K_w25_1_7, v149, v148);
        const __m256 v152 = _mm256_fnmadd_ps(K_w25_1_7, v149, v148);
        const __m256 v153 = _mm256_fmadd_ps(K_w25_1_9, v150, v147);
        const __m256 v154 = _mm256_fnmadd_ps(K_w25_1_9, v150, v147);
        const __m256 v155 = _mm256_add_ps(v44, v113);
        const __m256 v156 = _mm256_sub_ps(v44, v113);
        const __m256 v157 = SWAP(v156);
        const __m256 v158 = _mm256_fnmadd_ps(K_w25_2_0, v157, v155);
        const __m256 v159 = _mm256_fmadd_ps(K_w25_2_0, v155, v157);
        const __m256 v160 = _mm256_fmadd_ps(v67, K_one, v90);
        const __m256 v161 = _mm256_sub_ps(v67, v90);
        const __m256 v162 = SWAP(v161);
        const __m256 v163 = _mm256_fnmadd_ps(K_w25_2_1, v162, v160);
        const __m256 v164 = _mm256_fmadd_ps(K_w25_2_1, v160, v162);
        const __m256 v165 = _mm256_fnmadd_ps(K_w25_2_2, v163, v158);
        const __m256 v166 = _mm256_fmadd_ps(K_w25_2_2, v163, v158);
        const __m256 v167 = _mm256_fmadd_ps(K_w25_2_3, v166, v21);
        const __m256 v168 = _mm256_fnmadd_ps(K_w25_2_4, v166, v21);
        const __m256 v169 = _mm256_fnmadd_ps(K_w25_2_5, v165, v168);
        const __m256 v170 = _mm256_fmadd_ps(K_w25_2_5, v165, v168);
        const __m256 v171 = _mm256_fmadd_ps(K_w25_2_6, v164, v159);
        const __m256 v172 = _mm256_fnmadd_ps(K_w25_2_8, v164, v159);
        const __m256 v173 = _mm256_fmadd_ps(K_w25_2_7, v171, v170);
        const __m256 v174 = _mm256_fnmadd_ps(K_w25_2_7, v171, v170);
        const __m256 v175 = _mm256_fmadd_ps(K_w25_2_9, v172, v169);
        const __m256 v176 = _mm256_fnmadd_ps(K_w25_2_9, v172, v169);
        const __m256 v177 = _mm256_fmadd_ps(v45, K_one, v114);
        const __m256 v178 = _mm256_fmsub_ps(v45, K_one, v114);
        const __m256 v179 = SWAP(v178);
        const __m256 v180 = _mm256_fnmadd_ps(K_w25_3_0, v179, v177);
        const __m256 v181 = _mm256_fmadd_ps(K_w25_3_0, v177, v179);
        const __m256 v182 = _mm256_add_ps(v68, v91);
        const __m256 v183 = _mm256_sub_ps(v68, v91);
        const __m256 v184 = SWAP(v183);
        const __m256 v185 = _mm256_fnmadd_ps(K_w25_3_1, v184, v182);
        const __m256 v186 = _mm256_fmadd_ps(K_w25_3_1, v182, v184);
        const __m256 v187 = _mm256_fnmadd_ps(K_w25_3_2, v185, v180);
        const __m256 v188 = _mm256_fmadd_ps(K_w25_3_2, v185, v180);
        const __m256 v189 = _mm256_fmadd_ps(K_w25_3_3, v188, v22);
        const __m256 v190 = _mm256_fnmadd_ps(K_w25_3_4, v188, v22);
        const __m256 v191 = _mm256_fnmadd_ps(K_w25_3_5, v187, v190);
        const __m256 v192 = _mm256_fmadd_ps(K_w25_3_5, v187, v190);
        const __m256 v193 = _mm256_fmadd_ps(K_w25_3_6, v186, v181);
        const __m256 v194 = _mm256_fnmadd_ps(K_w25_3_8, v186, v181);
        const __m256 v195 = _mm256_fmadd_ps(K_w25_3_7, v193, v192);
        const __m256 v196 = _mm256_fnmadd_ps(K_w25_3_7, v193, v192);
        const __m256 v197 = _mm256_fmadd_ps(K_w25_3_9, v194, v191);
        const __m256 v198 = _mm256_fnmadd_ps(K_w25_3_9, v194, v191);
        const __m256 v199 = _mm256_add_ps(v43, v112);
        const __m256 v200 = _mm256_sub_ps(v43, v112);
        const __m256 v201 = SWAP(v200);
        const __m256 v202 = _mm256_fnmadd_ps(K_w25_4_0, v201, v199);
        const __m256 v203 = _mm256_fmadd_ps(K_w25_4_0, v199, v201);
        const __m256 v204 = _mm256_add_ps(v66, v89);
        const __m256 v205 = _mm256_fmsub_ps(v66, K_one, v89);
        const __m256 v206 = SWAP(v205);
        const __m256 v207 = _mm256_fnmadd_ps(K_w25_4_1, v206, v204);
        const __m256 v208 = _mm256_fmadd_ps(K_w25_4_1, v204, v206);
        const __m256 v209 = _mm256_fnmadd_ps(K_w25_4_2, v207, v202);
        const __m256 v210 = _mm256_fmadd_ps(K_w25_4_2, v207, v202);
        const __m256 v211 = _mm256_fmadd_ps(K_w25_4_3, v210, v20);
        const __m256 v212 = _mm256_fnmadd_ps(K_w25_4_4, v210, v20);
        const __m256 v213 = _mm256_fnmadd_ps(K_w25_4_5, v209, v212);
        const __m256 v214 = _mm256_fmadd_ps(K_w25_4_5, v209, v212);
        const __m256 v215 = _mm256_fmadd_ps(K_w25_4_6, v208, v203);
        const __m256 v216 = _mm256_fnmadd_ps(K_w25_4_8, v208, v203);
        const __m256 v217 = _mm256_fmadd_ps(K_w25_4_7, v215, v214);
        const __m256 v218 = _mm256_fnmadd_ps(K_w25_4_7, v215, v214);
        const __m256 v219 = _mm256_fmadd_ps(K_w25_4_9, v216, v213);
        const __m256 v220 = _mm256_fnmadd_ps(K_w25_4_9, v216, v213);
        const __m256 v221 = PAIRLO(v123, v145);
        const __m256 v222 = PAIRHI(v123, v145);
        const __m256 v223 = PAIRLO(v167, v195);
        const __m256 v224 = PAIRHI(v167, v195);
        const __m256 v225 = LANES_LOW(v221, v223);
        _mm256_storeu_ps((float *)run0, v225);
        const __m256 v226 = LANES_LOW(v222, v224);
        _mm256_storeu_ps((float *)run1, v226);
        const __m256 v227 = LANES_HIGH(v221, v223);
        _mm256_storeu_ps((float *)run2, v227);
        const __m256 v228 = LANES_HIGH(v222, v224);
        _mm256_storeu_ps((float *)run3, v228);
        const __m256 v229 = PAIRLO(v217, v129);
        const __m256 v230 = PAIRHI(v217, v129);
        const __m256 v231 = PAIRLO(v151, v173);
        const __m256 v232 = PAIRHI(v151, v173);
        const __m256 v233 = LANES_LOW(v229, v231);
        _mm256_storeu_ps((float *)(run0 + 32), v233);
        const __m256 v234 = LANES_LOW(v230, v232);
        _mm256_storeu_ps((float *)(run1 + 32), v234);
        const __m256 v235 = LANES_HIGH(v229, v231);
        _mm256_storeu_ps((float *)(run2 + 32), v235);
        const __m256 v236 = LANES_HIGH(v230, v232);
        _mm256_storeu_ps((float *)(run3 + 32), v236);
        const __m256 v237 = PAIRLO(v197, v219);
        const __m256 v238 = PAIRHI(v197, v219);
        const __m256 v239 = PAIRLO(v131, v153);
        const __m256 v240 = PAIRHI(v131, v153);
        const __m256 v241 = LANES_LOW(v237, v239);
        _mm256_storeu_ps((float *)(run0 + 64), v241);
        const __m256 v242 = LANES_LOW(v238, v240);
        _mm256_storeu_ps((float *)(run1 + 64), v242);
        const __m256 v243 = LANES_HIGH(v237, v239);
        _mm256_storeu_ps((float *)(run2 + 64), v243);
        const __m256 v244 = LANES_HIGH(v238, v240);
        _mm256_storeu_ps((float *)(run3 + 64), v244);
        const __m256 v245 = PAIRLO(v175, v198);
        const __m256 v246 = PAIRHI(v175, v198);
        const __m256 v247 = PAIRLO(v220, v132);
        const __m256 v248 = PAIRHI(v220, v132);
        const __m256 v249 = LANES_LOW(v245, v247);
        _mm256_storeu_ps((float *)(run0 + 96), v249);
        const __m256 v250 = LANES_LOW(v246, v248);
        _mm256_storeu_ps((float *)(run1 + 96), v250);
        const __m256 v251 = LANES_HIGH(v245, v247);
        _mm256_storeu_ps((float *)(run2 + 96), v251);
        const __m256 v252 = LANES_HIGH(v246, v248);
        _mm256_storeu_ps((float *)(run3 + 96), v252);
        const __m256 v253 = PAIRLO(v154, v176);
        const __m256 v254 = PAIRHI(v154, v176);
        const __m256 v255 = PAIRLO(v196, v218);
        const __m256 v256 = PAIRHI(v196, v218);
        const __m256 v257 = LANES_LOW(v253, v255);
        _mm256_storeu_ps((float *)(run0 + 128), v257);
        const __m256 v258 = LANES_LOW(v254, v256);
        _mm256_storeu_ps((float *)(run1 + 128), v258);
        const __m256 v259 = LANES_HIGH(v253, v255);
        _mm256_storeu_ps((float *)(run2 + 128), v259);
        const __m256 v260 = LANES_HIGH(v254, v256);
        _mm256_storeu_ps((float *)(run3 + 128), v260);
        const __m256 v261 = PAIRLO(v130, v152);
        const __m256 v262 = PAIRHI(v130, v152);
        const __m256 v263 = PAIRLO(v174, v189);
        const __m256 v264 = PAIRHI(v174, v189);
        const __m256 v265 = LANES_LOW(v261, v263);
        _mm256_storeu_ps((float *)(run0 + 160), v265);
        const __m256 v266 = LANES_LOW(v262, v264);
        _mm256_storeu_ps((float *)(run1 + 160), v266);
        const __m256 v267 = LANES_HIGH(v261, v263);
        _mm256_storeu_ps((float *)(run2 + 160), v267);
        const __m256 v268 = LANES_HIGH(v262, v264);
        _mm256_storeu_ps((float *)(run3 + 160), v268);
        _mm256_storeu_ps((float *)(run0 + 192), v211);
        const __m256 v269 = PAIRHI(v211, v211);
        _mm256_storeu_ps((float *)(run1 + 192), v269);
        const __m256 v270 = LANES_SWAP(v211);
        _mm256_storeu_ps((float *)(run2 + 192), v270);
        const __m256 v271 = LANES_SWAP(v269);
        _mm256_storeu_ps((float *)(run3 + 192), v271);
        in0 += 32; in += 32; in4 += 32; in8 += 32; in12 += 32; in16 += 32; in20 += 32; place += 4;
    }
}
