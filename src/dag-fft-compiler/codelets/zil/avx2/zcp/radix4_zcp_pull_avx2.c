/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix4_zcp_pull_avx2 - a middle stage of ZCP, of radix 4, on 8 rows of the work plane.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   in is a strip of the work plane, 128 bytes wide, whose rows are S apart. Each of the G
 *   butterflies takes 4 rows; its results go to the buffer out, OS apart, where a strip stands in
 *   lines side by side. All G have the same twiddles, two records.
 *   The work plane holds complex values in lines of 64 bytes: the real parts of 4 values, then
 *   their imaginary parts. All strides and distances are in bytes.
 *   tw holds one record for every 4 columns: the vectors c1, t1/c1, c2, t2, where ck + i tk is
 *   the twiddle of leg k.
 *   The digits are signed: leg 4 - k stands for the digit -k, and its twiddle is the conjugate of
 *   leg k's. The two are added and subtracted first; the factor ck that this leaves goes into the
 *   fused operations of the next butterfly.
 *   It serves both directions of the transform.
 *
 * Figures, one turn of the loop: 4 columns
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             24: 8 add/sub, 2 mul, 14 fused multiply-add, 0 sign flips
 *   shuffles               0
 *   loads / stores         12 / 8
 *   values alive at once   11 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   emit_zcp.exe --isa avx2 --kernel radix4_zcp_pull_avx2
 */
#include <immintrin.h>
#include <stddef.h>
/* The order of the statements decides which operations the core finds ready at one time. GCC's
 * scheduling after the register allocation would change it. */
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize("no-schedule-insns2")
#endif

void radix4_zcp_pull_avx2(const char *in, char *out, const char *tw, size_t S, size_t OS, int G)
{
    const size_t S3 = 3 * S;
    const size_t OS3 = 3 * OS;
#pragma GCC unroll 1
    for (; G; G--) {
        const char *const t0 = tw;
#pragma GCC unroll 2
        for (int i = 0; i < 2; i++) {
            const __m256d v2 = _mm256_loadu_pd((const double *)(in + S + 0));
            const __m256d v6 = _mm256_loadu_pd((const double *)(in + S3 + 0));
            const __m256d v12 = _mm256_add_pd(v2, v6);
            const __m256d v3 = _mm256_loadu_pd((const double *)(in + S + 32));
            const __m256d v7 = _mm256_loadu_pd((const double *)(in + S3 + 32));
            const __m256d v13 = _mm256_add_pd(v3, v7);
            const __m256d v14 = _mm256_sub_pd(v2, v6);
            const __m256d v15 = _mm256_sub_pd(v3, v7);
            const __m256d v9 = _mm256_loadu_pd((const double *)(tw + 32));
            const __m256d v16 = _mm256_fnmadd_pd(v9, v15, v12);
            const __m256d v17 = _mm256_fmadd_pd(v9, v14, v13);
            const __m256d v18 = _mm256_fnmadd_pd(v9, v13, v14);
            const __m256d v19 = _mm256_fmadd_pd(v9, v12, v15);
            const __m256d v4 = _mm256_loadu_pd((const double *)(in + 2 * S + 0));
            const __m256d v10 = _mm256_loadu_pd((const double *)(tw + 64));
            const __m256d v20 = _mm256_mul_pd(v4, v10);
            const __m256d v5 = _mm256_loadu_pd((const double *)(in + 2 * S + 32));
            const __m256d v11 = _mm256_loadu_pd((const double *)(tw + 96));
            const __m256d v21 = _mm256_fnmadd_pd(v5, v11, v20);
            const __m256d v22 = _mm256_mul_pd(v5, v10);
            const __m256d v23 = _mm256_fmadd_pd(v4, v11, v22);
            const __m256d v0 = _mm256_loadu_pd((const double *)(in + 0));
            const __m256d v24 = _mm256_add_pd(v21, v0);
            const __m256d v1 = _mm256_loadu_pd((const double *)(in + 32));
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
            _mm256_storeu_pd((double *)(out + 0), v28);
            _mm256_storeu_pd((double *)(out + 32), v29);
            _mm256_storeu_pd((double *)(out + OS + 0), v32);
            _mm256_storeu_pd((double *)(out + OS + 32), v33);
            _mm256_storeu_pd((double *)(out + 2 * OS + 0), v30);
            _mm256_storeu_pd((double *)(out + 2 * OS + 32), v31);
            _mm256_storeu_pd((double *)(out + OS3 + 0), v34);
            _mm256_storeu_pd((double *)(out + OS3 + 32), v35);
            in += 64; out += 64; tw += 128;
        }
        in += 4 * S - 128; out += 4 * OS - 128; tw = t0;
    }
}
