/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix12_fcp_first_bwd_avx512_f32 - the first stage of FCP, of radix 12.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   The backward DFTs of columns of the caller's array, without twiddles: 12 elements each, S
 *   apart. A turn takes 4 neighbouring columns, and the next turn the 4 after them. in points to
 *   element 1 of the first column and in0 to its element 0, which stands apart where the number
 *   of the column is negative.
 *   The results of a column are one run in the plane W, 12 values. place holds where the runs
 *   begin, 4 for each turn.
 *   The values are interleaved, 4 in a vector. All distances are in bytes.
 *   The transform is one of 4 x 3 points. The two numbers are coprime, so there are no twiddles
 *   between the two steps.
 *
 * Figures, one turn of the loop: 4 columns
 *   register width         256 bits (ymm): 8 floats in a register, 32 registers
 *   arithmetic             48: 11 add/sub, 0 mul, 37 fused multiply-add, 0 sign flips
 *   shuffles               31
 *   loads / stores         12 / 12
 *   values alive at once   16 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_fcp.exe --isa avx512_f32 --kernel radix12_fcp_first_bwd_avx512_f32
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
/* one, by reference: a multiply-add by it stays one */
extern const float fcp_one_avx512_f32[8];
#define K_one (*(const __m256 *)fcp_one_avx512_f32)
static const __m256 K_half = { 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f };
static const __m256 K_sin_3 = { -0.8660254f, 0.8660254f, -0.8660254f, 0.8660254f, -0.8660254f, 0.8660254f, -0.8660254f, 0.8660254f };
static const __m256 K_turn = { -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix12_fcp_first_bwd_avx512_f32(const char *in0, const char *in, size_t S, const unsigned *place, size_t n, char *W)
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
        const __m256 v30 = _mm256_loadu_ps((const float *)(in8 + 2 * S));
        const __m256 v31 = _mm256_loadu_ps((const float *)in4);
        const __m256 v33 = _mm256_sub_ps(v30, v31);
        const __m256 v34 = SWAP(v33);
        const __m256 v13 = _mm256_loadu_ps((const float *)(in + S3));
        const __m256 v14 = _mm256_loadu_ps((const float *)(in8 + S));
        const __m256 v15 = _mm256_add_ps(v13, v14);
        const __m256 v4 = _mm256_loadu_ps((const float *)(in + 2 * S));
        const __m256 v5 = _mm256_loadu_ps((const float *)in8);
        const __m256 v6 = _mm256_fmadd_ps(v4, K_one, v5);
        const __m256 v17 = _mm256_loadu_ps((const float *)(in4 + 2 * S));
        const __m256 v18 = _mm256_loadu_ps((const float *)in);
        const __m256 v19 = _mm256_add_ps(v17, v18);
        const __m256 v7 = _mm256_fmsub_ps(v4, K_one, v5);
        const __m256 v32 = _mm256_fmadd_ps(v30, K_one, v31);
        const __m256 v23 = _mm256_sub_ps(v15, v19);
        const __m256 v20 = _mm256_fmsub_ps(v17, K_one, v18);
        const __m256 v21 = SWAP(v20);
        const __m256 v22 = _mm256_add_ps(v15, v19);
        const __m256 v26 = _mm256_loadu_ps((const float *)(in4 + S3));
        const __m256 v27 = _mm256_loadu_ps((const float *)(in + S));
        const __m256 v28 = _mm256_fmadd_ps(v26, K_one, v27);
        const __m256 v0 = _mm256_loadu_ps((const float *)in0);
        const __m256 v1 = _mm256_loadu_ps((const float *)(in4 + S));
        const __m256 v3 = _mm256_fmsub_ps(v0, K_one, v1);
        const __m256 v35 = _mm256_fmadd_ps(v28, K_one, v32);
        const __m256 v29 = _mm256_fmsub_ps(v26, K_one, v27);
        const __m256 v8 = SWAP(v7);
        const __m256 v16 = _mm256_fmsub_ps(v13, K_one, v14);
        const __m256 v2 = _mm256_fmadd_ps(v0, K_one, v1);
        const __m256 v36 = _mm256_fmsub_ps(v28, K_one, v32);
        const __m256 v25 = _mm256_fnmadd_ps(K_turn, v21, v16);
        const __m256 v53 = _mm256_add_ps(v23, v36);
        const __m256 v54 = _mm256_fmsub_ps(v23, K_one, v36);
        const __m256 v39 = _mm256_fmadd_ps(v22, K_one, v35);
        const __m256 v10 = _mm256_fmsub_ps(v2, K_one, v6);
        const __m256 v40 = _mm256_fmsub_ps(v22, K_one, v35);
        const __m256 v9 = _mm256_fmadd_ps(v2, K_one, v6);
        const __m256 v41 = SWAP(v40);
        const __m256 v38 = _mm256_fnmadd_ps(K_turn, v34, v29);
        const __m256 v42 = _mm256_fmadd_ps(v9, K_one, v39);
        const __m256 v24 = _mm256_fmadd_ps(K_turn, v21, v16);
        const __m256 v43 = _mm256_fnmadd_ps(K_half, v39, v9);
        const __m256 v60 = _mm256_add_ps(v25, v38);
        const __m256 v37 = _mm256_fmadd_ps(K_turn, v34, v29);
        const __m256 v12 = _mm256_fnmadd_ps(K_turn, v8, v3);
        const __m256 v11 = _mm256_fmadd_ps(K_turn, v8, v3);
        const __m256 v46 = _mm256_add_ps(v24, v37);
        const __m256 v55 = SWAP(v54);
        const __m256 v49 = _mm256_add_ps(v11, v46);
        const __m256 v56 = _mm256_add_ps(v10, v53);
        const __m256 v57 = _mm256_fnmadd_ps(K_half, v53, v10);
        const __m256 v50 = _mm256_fnmadd_ps(K_half, v46, v11);
        const __m256 v47 = _mm256_fmsub_ps(v24, K_one, v37);
        const __m256 v48 = SWAP(v47);
        const __m256 v52 = _mm256_fnmadd_ps(K_sin_3, v48, v50);
        const __m256 v61 = _mm256_fmsub_ps(v25, K_one, v38);
        const __m256 v62 = SWAP(v61);
        const __m256 v58 = _mm256_fmadd_ps(K_sin_3, v55, v57);
        const __m256 v64 = _mm256_fnmadd_ps(K_half, v60, v12);
        const __m256 v51 = _mm256_fmadd_ps(K_sin_3, v48, v50);
        const __m256 v59 = _mm256_fnmadd_ps(K_sin_3, v55, v57);
        const __m256 v65 = _mm256_fmadd_ps(K_sin_3, v62, v64);
        const __m256 v63 = _mm256_add_ps(v12, v60);
        const __m256 v66 = _mm256_fnmadd_ps(K_sin_3, v62, v64);
        const __m256 v44 = _mm256_fmadd_ps(K_sin_3, v41, v43);
        const __m256 v69 = PAIRLO(v59, v63);
        const __m256 v67 = PAIRLO(v42, v51);
        const __m256 v75 = PAIRLO(v44, v52);
        const __m256 v45 = _mm256_fnmadd_ps(K_sin_3, v41, v43);
        const __m256 v84 = PAIRHI(v45, v49);
        const __m256 v70 = PAIRHI(v59, v63);
        const __m256 v68 = PAIRHI(v42, v51);
        const __m256 v77 = PAIRLO(v56, v65);
        const __m256 v83 = PAIRLO(v45, v49);
        const __m256 v78 = PAIRHI(v56, v65);
        const __m256 v86 = PAIRHI(v58, v66);
        const __m256 v90 = LANES_HIGH(v84, v86);
        const __m256 v76 = PAIRHI(v44, v52);
        const __m256 v85 = PAIRLO(v58, v66);
        const __m256 v71 = LANES_LOW(v67, v69);
        const __m256 v81 = LANES_HIGH(v75, v77);
        const __m256 v73 = LANES_HIGH(v67, v69);
        const __m256 v72 = LANES_LOW(v68, v70);
        const __m256 v80 = LANES_LOW(v76, v78);
        const __m256 v79 = LANES_LOW(v75, v77);
        _mm256_storeu_ps((float *)run1, v72);
        const __m256 v82 = LANES_HIGH(v76, v78);
        _mm256_storeu_ps((float *)run2, v73);
        _mm256_storeu_ps((float *)(run0 + 32), v79);
        const __m256 v87 = LANES_LOW(v83, v85);
        _mm256_storeu_ps((float *)(run3 + 32), v82);
        _mm256_storeu_ps((float *)(run3 + 64), v90);
        const __m256 v89 = LANES_HIGH(v83, v85);
        const __m256 v88 = LANES_LOW(v84, v86);
        _mm256_storeu_ps((float *)run0, v71);
        _mm256_storeu_ps((float *)(run1 + 32), v80);
        _mm256_storeu_ps((float *)(run0 + 64), v87);
        _mm256_storeu_ps((float *)(run2 + 64), v89);
        _mm256_storeu_ps((float *)(run1 + 64), v88);
        const __m256 v74 = LANES_HIGH(v68, v70);
        _mm256_storeu_ps((float *)run3, v74);
        _mm256_storeu_ps((float *)(run2 + 32), v81);
        in0 += 32; in += 32; in4 += 32; in8 += 32; place += 4;
    }
}
