/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix7_fcp_first_bwd_avx512_f32 - the first stage of FCP, of radix 7.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   The backward DFTs of columns of the caller's array, without twiddles: 7 elements each, S
 *   apart. A turn takes 4 neighbouring columns, and the next turn the 4 after them. in points to
 *   element 1 of the first column and in0 to its element 0, which stands apart where the number
 *   of the column is negative.
 *   The results of a column are one run in the plane W, 8 values, of which the last 1 are results
 *   of other columns and count for nothing. place holds where the runs begin, 4 for each turn.
 *   The values are interleaved, 4 in a vector. All distances are in bytes.
 *
 * Figures, one turn of the loop: 4 columns
 *   register width         256 bits (ymm): 8 floats in a register, 32 registers
 *   arithmetic             30: 6 add/sub, 0 mul, 24 fused multiply-add, 0 sign flips
 *   shuffles               18
 *   loads / stores         7 / 8
 *   values alive at once   12 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_fcp.exe --isa avx512_f32 --kernel radix7_fcp_first_bwd_avx512_f32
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
void radix7_fcp_first_bwd_avx512_f32(const char *in0, const char *in, size_t S, const unsigned *place, size_t n, char *W)
{
    const size_t S3 = 3 * S;
    const char *in4 = in + 4 * S;
#pragma GCC unroll 1
    for (; n; n--) {
        char *const run0 = W + place[0];
        char *const run1 = W + place[1];
        char *const run2 = W + place[2];
        char *const run3 = W + place[3];
        const __m256 v1 = _mm256_loadu_ps((const float *)in);
        const __m256 v2 = _mm256_loadu_ps((const float *)(in4 + S));
        const __m256 v3 = _mm256_add_ps(v1, v2);
        const __m256 v0 = _mm256_loadu_ps((const float *)in0);
        const __m256 v33 = _mm256_fmadd_ps(K_cos_7_3, v3, v0);
        const __m256 v4 = _mm256_sub_ps(v1, v2);
        const __m256 v6 = _mm256_loadu_ps((const float *)(in + S));
        const __m256 v7 = _mm256_loadu_ps((const float *)in4);
        const __m256 v9 = _mm256_sub_ps(v6, v7);
        const __m256 v10 = SWAP(v9);
        const __m256 v11 = _mm256_loadu_ps((const float *)(in + 2 * S));
        const __m256 v12 = _mm256_loadu_ps((const float *)(in + S3));
        const __m256 v13 = _mm256_fmadd_ps(v11, K_one, v12);
        const __m256 v5 = SWAP(v4);
        const __m256 v8 = _mm256_fmadd_ps(v6, K_one, v7);
        const __m256 v34 = _mm256_fmadd_ps(K_cos_7_1, v8, v33);
        const __m256 v36 = _mm256_fmadd_ps(K_ratio_7_3_2, v10, v5);
        const __m256 v14 = _mm256_fmsub_ps(v11, K_one, v12);
        const __m256 v15 = SWAP(v14);
        const __m256 v22 = _mm256_fmadd_ps(K_ratio_7_1_2, v10, v5);
        const __m256 v26 = _mm256_fmadd_ps(K_cos_7_2, v3, v0);
        const __m256 v29 = _mm256_fmadd_ps(K_ratio_7_2_2, v10, v5);
        const __m256 v30 = _mm256_fmadd_ps(K_ratio_7_2_3, v15, v29);
        const __m256 v19 = _mm256_fmadd_ps(K_cos_7_1, v3, v0);
        const __m256 v16 = _mm256_add_ps(v8, v13);
        const __m256 v35 = _mm256_fmadd_ps(K_cos_7_2, v13, v34);
        const __m256 v20 = _mm256_fmadd_ps(K_cos_7_2, v8, v19);
        const __m256 v21 = _mm256_fmadd_ps(K_cos_7_3, v13, v20);
        const __m256 v27 = _mm256_fmadd_ps(K_cos_7_3, v8, v26);
        const __m256 v28 = _mm256_fmadd_ps(K_cos_7_1, v13, v27);
        const __m256 v31 = _mm256_fmadd_ps(K_sin_7_2, v30, v28);
        const __m256 v32 = _mm256_fnmadd_ps(K_sin_7_2, v30, v28);
        const __m256 v37 = _mm256_fmadd_ps(K_ratio_7_3_3, v15, v36);
        const __m256 v23 = _mm256_fmadd_ps(K_ratio_7_1_3, v15, v22);
        const __m256 v25 = _mm256_fnmadd_ps(K_sin_7_1, v23, v21);
        const __m256 v38 = _mm256_fmadd_ps(K_sin_7_3, v37, v35);
        const __m256 v24 = _mm256_fmadd_ps(K_sin_7_1, v23, v21);
        const __m256 v42 = PAIRLO(v31, v38);
        const __m256 v39 = _mm256_fnmadd_ps(K_sin_7_3, v37, v35);
        const __m256 v48 = PAIRLO(v39, v32);
        const __m256 v49 = PAIRHI(v39, v32);
        const __m256 v17 = _mm256_add_ps(v3, v16);
        const __m256 v43 = PAIRHI(v31, v38);
        const __m256 v18 = _mm256_add_ps(v0, v17);
        const __m256 v50 = PAIRHI(v25, v25);
        const __m256 v53 = LANES_HIGH(v48, v25);
        _mm256_storeu_ps((float *)(run2 + 32), v53);
        const __m256 v41 = PAIRHI(v18, v24);
        const __m256 v51 = LANES_LOW(v48, v25);
        const __m256 v52 = LANES_LOW(v49, v50);
        const __m256 v47 = LANES_HIGH(v41, v43);
        const __m256 v45 = LANES_LOW(v41, v43);
        _mm256_storeu_ps((float *)run1, v45);
        const __m256 v54 = LANES_HIGH(v49, v50);
        _mm256_storeu_ps((float *)(run3 + 32), v54);
        const __m256 v40 = PAIRLO(v18, v24);
        const __m256 v46 = LANES_HIGH(v40, v42);
        _mm256_storeu_ps((float *)(run0 + 32), v51);
        _mm256_storeu_ps((float *)(run1 + 32), v52);
        _mm256_storeu_ps((float *)run2, v46);
        const __m256 v44 = LANES_LOW(v40, v42);
        _mm256_storeu_ps((float *)run0, v44);
        _mm256_storeu_ps((float *)run3, v47);
        in0 += 32; in += 32; in4 += 32; place += 4;
    }
}
