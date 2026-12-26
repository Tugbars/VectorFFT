/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix4_zcp_push_bwd_avx2 - the last stage of ZCP, of radix 4, on 8 rows out of a buffer to the
 * output.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   in is the buffer that the pull stage fills: 4 runs, S bytes apart. J butterflies of 8
 *   columns; the interleaved results go to out, the legs OS apart and the butterflies pitch
 *   apart.
 *   The work plane holds complex values in lines of 64 bytes: the real parts of 4 values, then
 *   their imaginary parts. All strides and distances are in bytes.
 *   The 4 values of a line are the elements 0, 2, 1, 3 of a group of 4, so the conversion from
 *   and to interleaved values takes only shuffles within the 16-byte lanes.
 *   tw holds one record for every 4 columns: the vectors c1, t1/c1, c2, t2, where ck + i tk is
 *   the twiddle of leg k.
 *   The digits are signed: leg 4 - k stands for the digit -k, and its twiddle is the conjugate of
 *   leg k's. The two are added and subtracted first; the factor ck that this leaves goes into the
 *   fused operations of the next butterfly.
 *   The stages between the first and the last one serve both directions: the backward transform
 *   is the forward one with the real and the imaginary parts exchanged at both ends, and this
 *   kernel does the exchange at its end.
 *
 * Figures, one turn of the loop: 4 columns
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             22: 4 add/sub, 0 mul, 18 fused multiply-add, 0 sign flips
 *   shuffles               8
 *   loads / stores         12 / 8
 *   values alive at once   13 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   emit_zcp.exe --isa avx2 --kernel radix4_zcp_push_bwd_avx2
 */
#include <immintrin.h>
#include <stddef.h>
/* The order of the statements decides which operations the core finds ready at one time. GCC's
 * scheduling after the register allocation would change it. */
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize("no-schedule-insns2")
#endif
/* shuffles within the 16-byte lanes, in the forms that run on two ports */
#define UNLO(a, b) \
    _mm256_castsi256_pd(_mm256_unpacklo_epi64(_mm256_castpd_si256(a), _mm256_castpd_si256(b)))
#define UNHI(a, b) \
    _mm256_castsi256_pd(_mm256_unpackhi_epi64(_mm256_castpd_si256(a), _mm256_castpd_si256(b)))
static const __m256d K_two = { 2.0, 2.0, 2.0, 2.0 };

void radix4_zcp_push_bwd_avx2(const char *in, char *out, const char *tw, size_t S, size_t OS, size_t pitch, int J)
{
    const size_t S3 = 3 * S;
    const size_t OS3 = 3 * OS;
    __m256d c_two = K_two; __asm__("" : "+x"(c_two));
#pragma GCC unroll 1
    for (; J; J--) {
#pragma GCC unroll 2
        for (int i = 0; i < 2; i++) {
            const __m256d v4 = _mm256_loadu_pd((const double *)(in + 2 * S + 0));
            const __m256d v10 = _mm256_loadu_pd((const double *)(tw + 64));
            const __m256d v0 = _mm256_loadu_pd((const double *)(in + 0));
            const __m256d v20 = _mm256_fmadd_pd(v4, v10, v0);
            const __m256d v5 = _mm256_loadu_pd((const double *)(in + 2 * S + 32));
            const __m256d v11 = _mm256_loadu_pd((const double *)(tw + 96));
            const __m256d v21 = _mm256_fnmadd_pd(v5, v11, v20);
            const __m256d v2 = _mm256_loadu_pd((const double *)(in + S + 0));
            const __m256d v6 = _mm256_loadu_pd((const double *)(in + S3 + 0));
            const __m256d v14 = _mm256_sub_pd(v2, v6);
            const __m256d v1 = _mm256_loadu_pd((const double *)(in + 32));
            const __m256d v22 = _mm256_fmadd_pd(v5, v10, v1);
            const __m256d v23 = _mm256_fmadd_pd(v4, v11, v22);
            const __m256d v3 = _mm256_loadu_pd((const double *)(in + S + 32));
            const __m256d v7 = _mm256_loadu_pd((const double *)(in + S3 + 32));
            const __m256d v13 = _mm256_add_pd(v3, v7);
            const __m256d v15 = _mm256_sub_pd(v3, v7);
            const __m256d v12 = _mm256_add_pd(v2, v6);
            const __m256d v9 = _mm256_loadu_pd((const double *)(tw + 32));
            const __m256d v16 = _mm256_fnmadd_pd(v9, v15, v12);
            const __m256d v17 = _mm256_fmadd_pd(v9, v14, v13);
            const __m256d v8 = _mm256_loadu_pd((const double *)(tw + 0));
            const __m256d v28 = _mm256_fnmadd_pd(v8, v16, v21);
            const __m256d v18 = _mm256_fnmadd_pd(v9, v13, v14);
            const __m256d v29 = _mm256_fnmadd_pd(v8, v17, v23);
            const __m256d v19 = _mm256_fmadd_pd(v9, v12, v15);
            const __m256d v39 = UNHI(v29, v28);
            const __m256d v25 = _mm256_fnmadd_pd(c_two, v1, v23);
            const __m256d v24 = _mm256_fnmadd_pd(c_two, v0, v21);
            const __m256d v30 = _mm256_fmsub_pd(v8, v19, v24);
            const __m256d v27 = _mm256_fmadd_pd(v8, v17, v23);
            const __m256d v38 = UNLO(v29, v28);
            const __m256d v31 = _mm256_fnmsub_pd(v8, v18, v25);
            const __m256d v26 = _mm256_fmadd_pd(v8, v16, v21);
            const __m256d v34 = UNLO(v27, v26);
            const __m256d v37 = UNHI(v31, v30);
            _mm256_storeu_pd((double *)(out + 2 * OS + 0), v38);
            _mm256_storeu_pd((double *)(out + 2 * OS + 32), v39);
            const __m256d v36 = UNLO(v31, v30);
            const __m256d v35 = UNHI(v27, v26);
            _mm256_storeu_pd((double *)(out + 32), v35);
            const __m256d v32 = _mm256_fnmsub_pd(v8, v19, v24);
            const __m256d v33 = _mm256_fmsub_pd(v8, v18, v25);
            const __m256d v41 = UNHI(v33, v32);
            const __m256d v40 = UNLO(v33, v32);
            _mm256_storeu_pd((double *)(out + 0), v34);
            _mm256_storeu_pd((double *)(out + OS3 + 32), v41);
            _mm256_storeu_pd((double *)(out + OS3 + 0), v40);
            _mm256_storeu_pd((double *)(out + OS + 32), v37);
            _mm256_storeu_pd((double *)(out + OS + 0), v36);
            in += 64; out += 64; tw += 128;
        }
        out += pitch - 128;
    }
}
