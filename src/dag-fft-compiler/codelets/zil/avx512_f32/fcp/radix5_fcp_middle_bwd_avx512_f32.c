/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix5_fcp_middle_bwd_avx512_f32 - a middle stage of FCP, of radix 5, in place.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   z is a block of the plane: 5 runs of L bytes side by side become one run. G blocks follow one
 *   another, all under the same twiddles.
 *   The values are interleaved, 4 in a vector. All distances are in bytes.
 *   tw holds a record of 10 vectors for every 4 columns, the constants of the butterfly with its
 *   twiddles in them: _fcp_record in src/core/il/rank1/il_flatcp.h writes it.
 *   The digits are signed: leg 5 - k stands for the digit -k, and its twiddle is the conjugate of
 *   leg k's. The two are added and subtracted first, and the cosine that this leaves as a factor
 *   is in the constants of the next operations.
 *   Where a run has at most 4 vectors, the blocks are the inner loop, and the constants stay the
 *   same from turn to turn.
 *   The backward transform reads the same table as the forward one: the signs of the imaginary
 *   parts are in the operations.
 *
 * Figures, one turn of the loop: 4 columns
 *   register width         256 bits (ymm): 8 floats in a register, 32 registers
 *   arithmetic             20: 4 add/sub, 0 mul, 16 fused multiply-add, 0 sign flips
 *   shuffles               2
 *   loads / stores         15 / 5
 *   values alive at once   6 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_fcp.exe --isa avx512_f32 --kernel radix5_fcp_middle_bwd_avx512_f32
 */
#include <immintrin.h>
#include <stddef.h>
/* shuffles, those within the 16-byte lanes in the forms that run on two ports */
#define SWAP(a) _mm256_castsi256_ps(_mm256_shuffle_epi32(_mm256_castps_si256(a), 0xB1))

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix5_fcp_middle_bwd_avx512_f32(char *z, const char *tw, size_t L, size_t G)
{
    const size_t L3 = 3 * L;
    if (L <= 128) {
        const size_t block = 5 * L, back = G * block - 32;
#pragma GCC unroll 1
        for (size_t i = L / 32; i; i--) {
            const __m256 c0 = _mm256_loadu_ps((const float *)(tw + 0));
            const __m256 c1 = _mm256_loadu_ps((const float *)(tw + 32));
            const __m256 c2 = _mm256_loadu_ps((const float *)(tw + 64));
            const __m256 c3 = _mm256_loadu_ps((const float *)(tw + 96));
            const __m256 c4 = _mm256_loadu_ps((const float *)(tw + 128));
            const __m256 c5 = _mm256_loadu_ps((const float *)(tw + 160));
            const __m256 c6 = _mm256_loadu_ps((const float *)(tw + 192));
            const __m256 c7 = _mm256_loadu_ps((const float *)(tw + 224));
            const __m256 c8 = _mm256_loadu_ps((const float *)(tw + 256));
            const __m256 c9 = _mm256_loadu_ps((const float *)(tw + 288));
#pragma GCC unroll 1
            for (size_t g = G; g; g--) {
                char *z4 = z + 4 * L;
                const __m256 v1 = _mm256_loadu_ps((const float *)(z + L));
                const __m256 v2 = _mm256_loadu_ps((const float *)z4);
                const __m256 v3 = _mm256_add_ps(v1, v2);
                const __m256 v4 = _mm256_sub_ps(v1, v2);
                const __m256 v5 = SWAP(v4);
                const __m256 v6 = _mm256_fnmadd_ps(c0, v5, v3);
                const __m256 v7 = _mm256_fmadd_ps(c0, v3, v5);
                const __m256 v8 = _mm256_loadu_ps((const float *)(z + 2 * L));
                const __m256 v9 = _mm256_loadu_ps((const float *)(z + L3));
                const __m256 v10 = _mm256_add_ps(v8, v9);
                const __m256 v11 = _mm256_sub_ps(v8, v9);
                const __m256 v12 = SWAP(v11);
                const __m256 v13 = _mm256_fnmadd_ps(c1, v12, v10);
                const __m256 v14 = _mm256_fmadd_ps(c1, v10, v12);
                const __m256 v15 = _mm256_fnmadd_ps(c2, v13, v6);
                const __m256 v16 = _mm256_fmadd_ps(c2, v13, v6);
                const __m256 v0 = _mm256_loadu_ps((const float *)z);
                const __m256 v17 = _mm256_fmadd_ps(c3, v16, v0);
                _mm256_storeu_ps((float *)z, v17);
                const __m256 v18 = _mm256_fnmadd_ps(c4, v16, v0);
                const __m256 v19 = _mm256_fnmadd_ps(c5, v15, v18);
                const __m256 v20 = _mm256_fmadd_ps(c5, v15, v18);
                const __m256 v21 = _mm256_fmadd_ps(c6, v14, v7);
                const __m256 v22 = _mm256_fnmadd_ps(c8, v14, v7);
                const __m256 v23 = _mm256_fmadd_ps(c7, v21, v20);
                const __m256 v24 = _mm256_fnmadd_ps(c7, v21, v20);
                _mm256_storeu_ps((float *)(z + L), v23);
                _mm256_storeu_ps((float *)z4, v24);
                const __m256 v25 = _mm256_fmadd_ps(c9, v22, v19);
                const __m256 v26 = _mm256_fnmadd_ps(c9, v22, v19);
                _mm256_storeu_ps((float *)(z + 2 * L), v25);
                _mm256_storeu_ps((float *)(z + L3), v26);
                z += block;
            }
            z -= back; tw += 320;
        }
        return;
    }
    char *z4 = z + 4 * L;
    for (;;) {
        const char *const table = tw;
#pragma GCC unroll 1
        for (size_t i = L / 32; i; i--) {
            const __m256 v1 = _mm256_loadu_ps((const float *)(z + L));
            const __m256 v2 = _mm256_loadu_ps((const float *)z4);
            const __m256 v4 = _mm256_add_ps(v1, v2);
            const __m256 v5 = _mm256_sub_ps(v1, v2);
            const __m256 v6 = SWAP(v5);
            const __m256 v3 = _mm256_loadu_ps((const float *)tw);
            const __m256 v7 = _mm256_fnmadd_ps(v3, v6, v4);
            const __m256 v8 = _mm256_fmadd_ps(v3, v4, v6);
            const __m256 v9 = _mm256_loadu_ps((const float *)(z + 2 * L));
            const __m256 v10 = _mm256_loadu_ps((const float *)(z + L3));
            const __m256 v12 = _mm256_add_ps(v9, v10);
            const __m256 v13 = _mm256_sub_ps(v9, v10);
            const __m256 v14 = SWAP(v13);
            const __m256 v11 = _mm256_loadu_ps((const float *)(tw + 32));
            const __m256 v15 = _mm256_fnmadd_ps(v11, v14, v12);
            const __m256 v16 = _mm256_fmadd_ps(v11, v12, v14);
            const __m256 v17 = _mm256_loadu_ps((const float *)(tw + 64));
            const __m256 v18 = _mm256_fnmadd_ps(v17, v15, v7);
            const __m256 v19 = _mm256_fmadd_ps(v17, v15, v7);
            const __m256 v20 = _mm256_loadu_ps((const float *)(tw + 96));
            const __m256 v0 = _mm256_loadu_ps((const float *)z);
            const __m256 v21 = _mm256_fmadd_ps(v20, v19, v0);
            _mm256_storeu_ps((float *)z, v21);
            const __m256 v22 = _mm256_loadu_ps((const float *)(tw + 128));
            const __m256 v23 = _mm256_fnmadd_ps(v22, v19, v0);
            const __m256 v24 = _mm256_loadu_ps((const float *)(tw + 160));
            const __m256 v25 = _mm256_fnmadd_ps(v24, v18, v23);
            const __m256 v26 = _mm256_fmadd_ps(v24, v18, v23);
            const __m256 v27 = _mm256_loadu_ps((const float *)(tw + 192));
            const __m256 v28 = _mm256_fmadd_ps(v27, v16, v8);
            const __m256 v29 = _mm256_loadu_ps((const float *)(tw + 256));
            const __m256 v30 = _mm256_fnmadd_ps(v29, v16, v8);
            const __m256 v31 = _mm256_loadu_ps((const float *)(tw + 224));
            const __m256 v32 = _mm256_fmadd_ps(v31, v28, v26);
            const __m256 v33 = _mm256_fnmadd_ps(v31, v28, v26);
            _mm256_storeu_ps((float *)(z + L), v32);
            _mm256_storeu_ps((float *)z4, v33);
            const __m256 v34 = _mm256_loadu_ps((const float *)(tw + 288));
            const __m256 v35 = _mm256_fmadd_ps(v34, v30, v25);
            const __m256 v36 = _mm256_fnmadd_ps(v34, v30, v25);
            _mm256_storeu_ps((float *)(z + 2 * L), v35);
            _mm256_storeu_ps((float *)(z + L3), v36);
            z += 32; z4 += 32; tw += 320;
        }
        if (!--G) return;
        z += 4 * L; z4 += 4 * L; tw = table;
    }
}
