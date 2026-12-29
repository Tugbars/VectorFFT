/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix10_fcp_first_bwd_avx512_f32 - the first stage of FCP, of radix 10.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   The backward DFTs of columns of the caller's array, without twiddles: 10 elements each, S
 *   apart. A turn takes 4 neighbouring columns, and the next turn the 4 after them. in points to
 *   element 1 of the first column and in0 to its element 0, which stands apart where the number
 *   of the column is negative.
 *   The results of a column are one run in the plane W, 12 values, of which the last 2 are
 *   results of other columns and count for nothing. place holds where the runs begin, 4 for each
 *   turn.
 *   The values are interleaved, 4 in a vector. All distances are in bytes.
 *   The transform is one of 2 x 5 points. The two numbers are coprime, so there are no twiddles
 *   between the two steps.
 *
 * Figures, one turn of the loop: 4 columns
 *   register width         256 bits (ymm): 8 floats in a register, 32 registers
 *   arithmetic             42: 9 add/sub, 0 mul, 33 fused multiply-add, 0 sign flips
 *   shuffles               24
 *   loads / stores         10 / 12
 *   values alive at once   15 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_fcp.exe --isa avx512_f32 --kernel radix10_fcp_first_bwd_avx512_f32
 */
#include <immintrin.h>
#include <stddef.h>
/* The order of the statements decides which operations the core finds ready at one time. GCC's
 * scheduling after the register allocation would change it. */
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize("no-schedule-insns2")
#endif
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

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix10_fcp_first_bwd_avx512_f32(const char *in0, const char *in, size_t S, const unsigned *place, size_t n, char *W)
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
        const __m256 v12 = _mm256_loadu_ps((const float *)(in4 + S));
        const __m256 v13 = _mm256_loadu_ps((const float *)in);
        const __m256 v15 = _mm256_sub_ps(v12, v13);
        const __m256 v8 = _mm256_loadu_ps((const float *)(in + S3));
        const __m256 v9 = _mm256_loadu_ps((const float *)in8);
        const __m256 v11 = _mm256_fmsub_ps(v8, K_one, v9);
        const __m256 v16 = _mm256_loadu_ps((const float *)(in4 + S3));
        const __m256 v17 = _mm256_loadu_ps((const float *)(in + 2 * S));
        const __m256 v19 = _mm256_sub_ps(v16, v17);
        const __m256 v4 = _mm256_loadu_ps((const float *)(in + S));
        const __m256 v5 = _mm256_loadu_ps((const float *)(in4 + 2 * S));
        const __m256 v6 = _mm256_fmadd_ps(v4, K_one, v5);
        const __m256 v14 = _mm256_add_ps(v12, v13);
        const __m256 v18 = _mm256_fmadd_ps(v16, K_one, v17);
        const __m256 v41 = _mm256_fmadd_ps(v11, K_one, v15);
        const __m256 v7 = _mm256_fmsub_ps(v4, K_one, v5);
        const __m256 v10 = _mm256_fmadd_ps(v8, K_one, v9);
        const __m256 v20 = _mm256_fmadd_ps(v6, K_one, v18);
        const __m256 v38 = _mm256_add_ps(v7, v19);
        const __m256 v23 = _mm256_fmadd_ps(v10, K_one, v14);
        const __m256 v24 = _mm256_sub_ps(v10, v14);
        const __m256 v42 = _mm256_fmsub_ps(v11, K_one, v15);
        const __m256 v21 = _mm256_fmsub_ps(v6, K_one, v18);
        const __m256 v22 = SWAP(v21);
        const __m256 v44 = _mm256_fmadd_ps(v38, K_one, v41);
        const __m256 v0 = _mm256_loadu_ps((const float *)in0);
        const __m256 v1 = _mm256_loadu_ps((const float *)in4);
        const __m256 v3 = _mm256_sub_ps(v0, v1);
        const __m256 v47 = _mm256_fnmadd_ps(K_quarter, v44, v3);
        const __m256 v26 = _mm256_fmadd_ps(v20, K_one, v23);
        const __m256 v45 = _mm256_sub_ps(v38, v41);
        const __m256 v25 = SWAP(v24);
        const __m256 v49 = _mm256_fnmadd_ps(K_root_5, v45, v47);
        const __m256 v39 = _mm256_fmsub_ps(v7, K_one, v19);
        const __m256 v40 = SWAP(v39);
        const __m256 v43 = SWAP(v42);
        const __m256 v51 = _mm256_fmsub_ps(K_ratio_5, v40, v43);
        const __m256 v27 = _mm256_fmsub_ps(v20, K_one, v23);
        const __m256 v2 = _mm256_fmadd_ps(v0, K_one, v1);
        const __m256 v50 = _mm256_fmadd_ps(K_ratio_5, v43, v40);
        const __m256 v54 = _mm256_fmadd_ps(K_sin_5, v51, v49);
        const __m256 v29 = _mm256_fnmadd_ps(K_quarter, v26, v2);
        const __m256 v32 = _mm256_fmadd_ps(K_ratio_5, v25, v22);
        const __m256 v48 = _mm256_fmadd_ps(K_root_5, v45, v47);
        const __m256 v30 = _mm256_fmadd_ps(K_root_5, v27, v29);
        const __m256 v33 = _mm256_fmsub_ps(K_ratio_5, v22, v25);
        const __m256 v52 = _mm256_fmadd_ps(K_sin_5, v50, v48);
        const __m256 v31 = _mm256_fnmadd_ps(K_root_5, v27, v29);
        const __m256 v28 = _mm256_add_ps(v2, v26);
        const __m256 v35 = _mm256_fnmadd_ps(K_sin_5, v32, v30);
        const __m256 v53 = _mm256_fnmadd_ps(K_sin_5, v50, v48);
        const __m256 v34 = _mm256_fmadd_ps(K_sin_5, v32, v30);
        const __m256 v57 = PAIRHI(v28, v52);
        const __m256 v55 = _mm256_fnmadd_ps(K_sin_5, v51, v49);
        const __m256 v36 = _mm256_fmadd_ps(K_sin_5, v33, v31);
        const __m256 v59 = PAIRHI(v36, v55);
        const __m256 v37 = _mm256_fnmadd_ps(K_sin_5, v33, v31);
        const __m256 v56 = PAIRLO(v28, v52);
        const __m256 v72 = PAIRLO(v37, v53);
        const __m256 v58 = PAIRLO(v36, v55);
        const __m256 v61 = LANES_LOW(v57, v59);
        const __m256 v74 = LANES_SWAP(v72);
        const __m256 v46 = _mm256_add_ps(v3, v44);
        const __m256 v73 = PAIRHI(v37, v53);
        _mm256_storeu_ps((float *)(run2 + 64), v74);
        const __m256 v62 = LANES_HIGH(v56, v58);
        const __m256 v67 = PAIRHI(v34, v54);
        const __m256 v75 = LANES_SWAP(v73);
        const __m256 v65 = PAIRHI(v35, v46);
        _mm256_storeu_ps((float *)(run3 + 64), v75);
        const __m256 v69 = LANES_LOW(v65, v67);
        _mm256_storeu_ps((float *)(run1 + 64), v73);
        const __m256 v63 = LANES_HIGH(v57, v59);
        const __m256 v66 = PAIRLO(v34, v54);
        const __m256 v64 = PAIRLO(v35, v46);
        const __m256 v60 = LANES_LOW(v56, v58);
        const __m256 v70 = LANES_HIGH(v64, v66);
        _mm256_storeu_ps((float *)run0, v60);
        const __m256 v71 = LANES_HIGH(v65, v67);
        const __m256 v68 = LANES_LOW(v64, v66);
        _mm256_storeu_ps((float *)(run1 + 32), v69);
        _mm256_storeu_ps((float *)run2, v62);
        _mm256_storeu_ps((float *)run3, v63);
        _mm256_storeu_ps((float *)(run2 + 32), v70);
        _mm256_storeu_ps((float *)(run0 + 64), v72);
        _mm256_storeu_ps((float *)(run3 + 32), v71);
        _mm256_storeu_ps((float *)run1, v61);
        _mm256_storeu_ps((float *)(run0 + 32), v68);
        in0 += 32; in += 32; in4 += 32; in8 += 32; place += 4;
    }
}
