/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix4_fcp_middle_bwd_avx512_f32 - a middle stage of FCP, of radix 4, in place.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   z is a block of the plane: 4 runs of L bytes side by side become one run. G blocks follow one
 *   another, all under the same twiddles.
 *   The values are interleaved, 4 in a vector. All distances are in bytes.
 *   tw holds a record of 5 vectors for every 4 columns, the constants of the butterfly with its
 *   twiddles in them: _fcp_record in src/core/il/rank1/il_flatcp.h writes it.
 *   The digits are signed: leg 4 - k stands for the digit -k, and its twiddle is the conjugate of
 *   leg k's. The two are added and subtracted first, and the cosine that this leaves as a factor
 *   is in the constants of the next operations.
 *   Where a run has at most 4 vectors, the blocks are the inner loop, and the constants stay the
 *   same from turn to turn.
 *   The backward transform reads the same table as the forward one: the signs of the imaginary
 *   parts are in the operations.
 *
 * Figures, one turn of the loop: 4 columns
 *   register width         256 bits (ymm): 8 floats in a register, 32 registers
 *   arithmetic             11: 2 add/sub, 0 mul, 9 fused multiply-add, 0 sign flips
 *   shuffles               2
 *   loads / stores         9 / 4
 *   values alive at once   6 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_fcp.exe --isa avx512_f32 --kernel radix4_fcp_middle_bwd_avx512_f32
 */
#include <immintrin.h>
#include <stddef.h>
/* shuffles, those within the 16-byte lanes in the forms that run on two ports */
#define SWAP(a) _mm256_castsi256_ps(_mm256_shuffle_epi32(_mm256_castps_si256(a), 0xB1))

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix4_fcp_middle_bwd_avx512_f32(char *z, const char *tw, size_t L, size_t G)
{
    const size_t L3 = 3 * L;
    if (L <= 128) {
        const size_t block = 4 * L, back = G * block - 32;
#pragma GCC unroll 1
        for (size_t i = L / 32; i; i--) {
            const __m256 c0 = _mm256_loadu_ps((const float *)(tw + 0));
            const __m256 c1 = _mm256_loadu_ps((const float *)(tw + 32));
            const __m256 c2 = _mm256_loadu_ps((const float *)(tw + 64));
            const __m256 c3 = _mm256_loadu_ps((const float *)(tw + 96));
            const __m256 c4 = _mm256_loadu_ps((const float *)(tw + 128));
#pragma GCC unroll 1
            for (size_t g = G; g; g--) {
                const __m256 v1 = _mm256_loadu_ps((const float *)(z + 2 * L));
                const __m256 v2 = SWAP(v1);
                const __m256 v3 = _mm256_fnmadd_ps(c0, v2, v1);
                const __m256 v0 = _mm256_loadu_ps((const float *)z);
                const __m256 v4 = _mm256_fnmadd_ps(c1, v3, v0);
                const __m256 v5 = _mm256_fmadd_ps(c1, v3, v0);
                const __m256 v6 = _mm256_loadu_ps((const float *)(z + L));
                const __m256 v7 = _mm256_loadu_ps((const float *)(z + L3));
                const __m256 v8 = _mm256_add_ps(v6, v7);
                const __m256 v9 = _mm256_sub_ps(v6, v7);
                const __m256 v10 = SWAP(v9);
                const __m256 v11 = _mm256_fnmadd_ps(c2, v10, v8);
                const __m256 v12 = _mm256_fmadd_ps(c2, v8, v10);
                const __m256 v13 = _mm256_fnmadd_ps(c3, v11, v5);
                const __m256 v14 = _mm256_fmadd_ps(c3, v11, v5);
                _mm256_storeu_ps((float *)z, v14);
                _mm256_storeu_ps((float *)(z + 2 * L), v13);
                const __m256 v15 = _mm256_fmadd_ps(c4, v12, v4);
                const __m256 v16 = _mm256_fnmadd_ps(c4, v12, v4);
                _mm256_storeu_ps((float *)(z + L), v15);
                _mm256_storeu_ps((float *)(z + L3), v16);
                z += block;
            }
            z -= back; tw += 160;
        }
        return;
    }
    for (;;) {
        const char *const table = tw;
#pragma GCC unroll 1
        for (size_t i = L / 32; i; i--) {
            const __m256 v1 = _mm256_loadu_ps((const float *)(z + 2 * L));
            const __m256 v3 = SWAP(v1);
            const __m256 v2 = _mm256_loadu_ps((const float *)tw);
            const __m256 v4 = _mm256_fnmadd_ps(v2, v3, v1);
            const __m256 v5 = _mm256_loadu_ps((const float *)(tw + 32));
            const __m256 v0 = _mm256_loadu_ps((const float *)z);
            const __m256 v6 = _mm256_fnmadd_ps(v5, v4, v0);
            const __m256 v7 = _mm256_fmadd_ps(v5, v4, v0);
            const __m256 v8 = _mm256_loadu_ps((const float *)(z + L));
            const __m256 v9 = _mm256_loadu_ps((const float *)(z + L3));
            const __m256 v11 = _mm256_add_ps(v8, v9);
            const __m256 v12 = _mm256_sub_ps(v8, v9);
            const __m256 v13 = SWAP(v12);
            const __m256 v10 = _mm256_loadu_ps((const float *)(tw + 64));
            const __m256 v14 = _mm256_fnmadd_ps(v10, v13, v11);
            const __m256 v15 = _mm256_fmadd_ps(v10, v11, v13);
            const __m256 v16 = _mm256_loadu_ps((const float *)(tw + 96));
            const __m256 v17 = _mm256_fnmadd_ps(v16, v14, v7);
            const __m256 v18 = _mm256_fmadd_ps(v16, v14, v7);
            _mm256_storeu_ps((float *)z, v18);
            _mm256_storeu_ps((float *)(z + 2 * L), v17);
            const __m256 v19 = _mm256_loadu_ps((const float *)(tw + 128));
            const __m256 v20 = _mm256_fmadd_ps(v19, v15, v6);
            const __m256 v21 = _mm256_fnmadd_ps(v19, v15, v6);
            _mm256_storeu_ps((float *)(z + L), v20);
            _mm256_storeu_ps((float *)(z + L3), v21);
            z += 32; tw += 160;
        }
        if (!--G) return;
        z += 3 * L; tw = table;
    }
}
