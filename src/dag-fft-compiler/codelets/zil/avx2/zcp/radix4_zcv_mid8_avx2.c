/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix4_zcv_mid8_avx2 - a middle stage of ZCP for 8 transforms side by side, of radix 4, in
 * place.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   io is a block of the work plane: 4 runs of S bytes side by side become one run. G blocks
 *   follow one another, all under the same twiddles.
 *   8 transforms stand side by side: an element of the work plane is two lines of 64 bytes, each
 *   with the real parts of 4 transforms and then their imaginary parts, in the order 0, 2, 1, 3.
 *   All strides and distances are in bytes.
 *   tw holds one record for each column: the vectors c1, t1/c1, c2, t2, each one number 4 times,
 *   where ck + i tk is the twiddle of leg k.
 *   The digits are signed: leg 4 - k stands for the digit -k, and its twiddle is the conjugate of
 *   leg k's. The two are added and subtracted first; the factor ck that this leaves goes into the
 *   fused operations of the next butterfly.
 *   It serves both directions of the transform. For 4 transforms side by side the kernels of one
 *   transform do this stage.
 *
 * Figures, one turn of the loop: 4 transforms
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             24: 8 add/sub, 2 mul, 14 fused multiply-add, 0 sign flips
 *   shuffles               0
 *   loads / stores         12 / 8
 *   values alive at once   11 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   emit_zcp.exe --isa avx2 --kernel radix4_zcv_mid8_avx2
 */
#include <immintrin.h>
#include <stddef.h>
/* The order of the statements decides which operations the core finds ready at one time. GCC's
 * scheduling after the register allocation would change it. */
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize("no-schedule-insns2")
#endif

void radix4_zcv_mid8_avx2(char *io, const char *tw, size_t S, int G)
{
    const size_t S3 = 3 * S;
    for (;;) {
        const char *const t0 = tw;
#pragma GCC unroll 1
        for (size_t i = S / 128; i; i--) {
#pragma GCC unroll 2
        for (int g = 0; g < 2; g++, io += 64) {
            const __m256d v2 = _mm256_loadu_pd((const double *)(io + S + 0));
            const __m256d v6 = _mm256_loadu_pd((const double *)(io + S3 + 0));
            const __m256d v12 = _mm256_add_pd(v2, v6);
            const __m256d v3 = _mm256_loadu_pd((const double *)(io + S + 32));
            const __m256d v7 = _mm256_loadu_pd((const double *)(io + S3 + 32));
            const __m256d v13 = _mm256_add_pd(v3, v7);
            const __m256d v14 = _mm256_sub_pd(v2, v6);
            const __m256d v15 = _mm256_sub_pd(v3, v7);
            const __m256d v9 = _mm256_loadu_pd((const double *)(tw + 32));
            const __m256d v16 = _mm256_fnmadd_pd(v9, v15, v12);
            const __m256d v17 = _mm256_fmadd_pd(v9, v14, v13);
            const __m256d v18 = _mm256_fnmadd_pd(v9, v13, v14);
            const __m256d v19 = _mm256_fmadd_pd(v9, v12, v15);
            const __m256d v4 = _mm256_loadu_pd((const double *)(io + 2 * S + 0));
            const __m256d v10 = _mm256_loadu_pd((const double *)(tw + 64));
            const __m256d v20 = _mm256_mul_pd(v4, v10);
            const __m256d v5 = _mm256_loadu_pd((const double *)(io + 2 * S + 32));
            const __m256d v11 = _mm256_loadu_pd((const double *)(tw + 96));
            const __m256d v21 = _mm256_fnmadd_pd(v5, v11, v20);
            const __m256d v22 = _mm256_mul_pd(v5, v10);
            const __m256d v23 = _mm256_fmadd_pd(v4, v11, v22);
            const __m256d v0 = _mm256_loadu_pd((const double *)(io + 0));
            const __m256d v24 = _mm256_add_pd(v21, v0);
            const __m256d v1 = _mm256_loadu_pd((const double *)(io + 32));
            const __m256d v25 = _mm256_add_pd(v23, v1);
            const __m256d v26 = _mm256_sub_pd(v21, v0);
            const __m256d v27 = _mm256_sub_pd(v23, v1);
            const __m256d v8 = _mm256_loadu_pd((const double *)(tw + 0));
            const __m256d v28 = _mm256_fmadd_pd(v8, v16, v24);
            const __m256d v29 = _mm256_fmadd_pd(v8, v17, v25);
            const __m256d v30 = _mm256_fnmadd_pd(v8, v16, v24);
            const __m256d v31 = _mm256_fnmadd_pd(v8, v17, v25);
            const __m256d v32 = _mm256_fmsub_pd(v8, v19, v26);
            const __m256d v33 = _mm256_fnmsub_pd(v8, v18, v27);
            const __m256d v34 = _mm256_fnmsub_pd(v8, v19, v26);
            const __m256d v35 = _mm256_fmsub_pd(v8, v18, v27);
            _mm256_storeu_pd((double *)(io + 0), v28);
            _mm256_storeu_pd((double *)(io + 32), v29);
            _mm256_storeu_pd((double *)(io + S + 0), v32);
            _mm256_storeu_pd((double *)(io + S + 32), v33);
            _mm256_storeu_pd((double *)(io + 2 * S + 0), v30);
            _mm256_storeu_pd((double *)(io + 2 * S + 32), v31);
            _mm256_storeu_pd((double *)(io + S3 + 0), v34);
            _mm256_storeu_pd((double *)(io + S3 + 32), v35);
        }
        tw += 128;
        }
        if (!--G) return;
        io += 3 * S; tw = t0;
    }
}
