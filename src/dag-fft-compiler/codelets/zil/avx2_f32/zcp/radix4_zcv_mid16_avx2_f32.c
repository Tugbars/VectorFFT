/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix4_zcv_mid16_avx2_f32 - a middle stage of ZCP for 16 transforms side by side, of radix 4,
 * in place.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   io is a block of the work plane: 4 runs of S bytes side by side become one run. G blocks
 *   follow one another, all under the same twiddles.
 *   16 transforms stand side by side: an element of the work plane is two lines of 64 bytes, each
 *   with the real parts of 8 transforms and then their imaginary parts, in the order 0, 1, 4, 5,
 *   2, 3, 6, 7. All strides and distances are in bytes.
 *   tw holds one record for each column: the vectors c1, t1/c1, c2, t2, each one number 8 times,
 *   where ck + i tk is the twiddle of leg k.
 *   The digits are signed: leg 4 - k stands for the digit -k, and its twiddle is the conjugate of
 *   leg k's. The two are added and subtracted first; the factor ck that this leaves goes into the
 *   fused operations of the next butterfly.
 *   It serves both directions of the transform. For 8 transforms side by side the kernels of one
 *   transform do this stage.
 *
 * Figures, one turn of the loop: 8 transforms
 *   register width         256 bits (ymm): 8 floats in a register, 16 registers
 *   arithmetic             24: 8 add/sub, 2 mul, 14 fused multiply-add, 0 sign flips
 *   shuffles               0
 *   loads / stores         12 / 8
 *   values alive at once   11 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_zcp.exe --isa avx2_f32 --kernel radix4_zcv_mid16_avx2_f32
 */
#include <immintrin.h>
#include <stddef.h>
/* The order of the statements decides which operations the core finds ready at one time. GCC's
 * scheduling after the register allocation would change it. */
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize("no-schedule-insns2")
#endif

void radix4_zcv_mid16_avx2_f32(char *io, const char *tw, size_t S, int G)
{
    const size_t S3 = 3 * S;
    for (;;) {
        const char *const t0 = tw;
#pragma GCC unroll 1
        for (size_t i = S / 128; i; i--) {
#pragma GCC unroll 2
        for (int g = 0; g < 2; g++, io += 64) {
            const __m256 v2 = _mm256_loadu_ps((const float *)(io + S + 0));
            const __m256 v6 = _mm256_loadu_ps((const float *)(io + S3 + 0));
            const __m256 v12 = _mm256_add_ps(v2, v6);
            const __m256 v3 = _mm256_loadu_ps((const float *)(io + S + 32));
            const __m256 v7 = _mm256_loadu_ps((const float *)(io + S3 + 32));
            const __m256 v13 = _mm256_add_ps(v3, v7);
            const __m256 v14 = _mm256_sub_ps(v2, v6);
            const __m256 v15 = _mm256_sub_ps(v3, v7);
            const __m256 v9 = _mm256_loadu_ps((const float *)(tw + 32));
            const __m256 v16 = _mm256_fnmadd_ps(v9, v15, v12);
            const __m256 v17 = _mm256_fmadd_ps(v9, v14, v13);
            const __m256 v18 = _mm256_fnmadd_ps(v9, v13, v14);
            const __m256 v19 = _mm256_fmadd_ps(v9, v12, v15);
            const __m256 v4 = _mm256_loadu_ps((const float *)(io + 2 * S + 0));
            const __m256 v10 = _mm256_loadu_ps((const float *)(tw + 64));
            const __m256 v20 = _mm256_mul_ps(v4, v10);
            const __m256 v5 = _mm256_loadu_ps((const float *)(io + 2 * S + 32));
            const __m256 v11 = _mm256_loadu_ps((const float *)(tw + 96));
            const __m256 v21 = _mm256_fnmadd_ps(v5, v11, v20);
            const __m256 v22 = _mm256_mul_ps(v5, v10);
            const __m256 v23 = _mm256_fmadd_ps(v4, v11, v22);
            const __m256 v0 = _mm256_loadu_ps((const float *)(io + 0));
            const __m256 v24 = _mm256_add_ps(v21, v0);
            const __m256 v1 = _mm256_loadu_ps((const float *)(io + 32));
            const __m256 v25 = _mm256_add_ps(v23, v1);
            const __m256 v26 = _mm256_sub_ps(v21, v0);
            const __m256 v27 = _mm256_sub_ps(v23, v1);
            const __m256 v8 = _mm256_loadu_ps((const float *)(tw + 0));
            const __m256 v28 = _mm256_fmadd_ps(v8, v16, v24);
            const __m256 v29 = _mm256_fmadd_ps(v8, v17, v25);
            const __m256 v30 = _mm256_fnmadd_ps(v8, v16, v24);
            const __m256 v31 = _mm256_fnmadd_ps(v8, v17, v25);
            const __m256 v32 = _mm256_fmsub_ps(v8, v19, v26);
            const __m256 v33 = _mm256_fnmsub_ps(v8, v18, v27);
            const __m256 v34 = _mm256_fnmsub_ps(v8, v19, v26);
            const __m256 v35 = _mm256_fmsub_ps(v8, v18, v27);
            _mm256_storeu_ps((float *)(io + 0), v28);
            _mm256_storeu_ps((float *)(io + 32), v29);
            _mm256_storeu_ps((float *)(io + S + 0), v32);
            _mm256_storeu_ps((float *)(io + S + 32), v33);
            _mm256_storeu_ps((float *)(io + 2 * S + 0), v30);
            _mm256_storeu_ps((float *)(io + 2 * S + 32), v31);
            _mm256_storeu_ps((float *)(io + S3 + 0), v34);
            _mm256_storeu_ps((float *)(io + S3 + 32), v35);
        }
        tw += 128;
        }
        if (!--G) return;
        io += 3 * S; tw = t0;
    }
}
