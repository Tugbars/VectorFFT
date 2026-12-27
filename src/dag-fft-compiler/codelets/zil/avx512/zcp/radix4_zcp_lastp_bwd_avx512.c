/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix4_zcp_lastp_bwd_avx512 - the last stage of ZCP, of radix 4, from the work plane to the
 * output.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   in holds 4 runs of the work plane, S bytes apart; the interleaved result goes to out. S / 128
 *   butterflies of 8 columns.
 *   Each run of the output is asked for 4 lines ahead: the runs are longer than what the core's
 *   own prefetcher follows from the start.
 *   The work plane holds complex values in lines of 128 bytes: the real parts of 8 values, then
 *   their imaginary parts. All strides and distances are in bytes.
 *   The 8 values of a line are the elements 0, 4, 1, 5, 2, 6, 3, 7 of a group of 8, so the
 *   conversion from and to interleaved values takes only shuffles within the 16-byte lanes.
 *   tw holds one record for every 8 columns: the vectors c1, t1/c1, c2, t2, where ck + i tk is
 *   the twiddle of leg k.
 *   The digits are signed: leg 4 - k stands for the digit -k, and its twiddle is the conjugate of
 *   leg k's. The two are added and subtracted first; the factor ck that this leaves goes into the
 *   fused operations of the next butterfly.
 *   The stages between the first and the last one serve both directions: the backward transform
 *   is the forward one with the real and the imaginary parts exchanged at both ends, and this
 *   kernel does the exchange at its end.
 *
 * Figures, one turn of the loop: 8 columns
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             22: 4 add/sub, 0 mul, 18 fused multiply-add, 0 sign flips
 *   shuffles               8
 *   loads / stores         12 / 8
 *   values alive at once   11 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_zcp.exe --isa avx512 --kernel radix4_zcp_lastp_bwd_avx512
 */
#include <immintrin.h>
#include <stddef.h>
/* The order of the statements decides which operations the core finds ready at one time. GCC's
 * scheduling after the register allocation would change it. */
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize("no-schedule-insns2")
#endif
/* shuffles within the 16-byte lanes, and of whole lanes */
#define UNLO(a, b) _mm512_unpacklo_pd(a, b)
#define UNHI(a, b) _mm512_unpackhi_pd(a, b)
static const __m512d K_two = { 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0 };

void radix4_zcp_lastp_bwd_avx512(const char *in, char *out, const char *tw, size_t S)
{
    const size_t S3 = 3 * S;
    __m512d c_two = K_two; __asm__("" : "+v"(c_two));
#pragma GCC unroll 1
    for (size_t i = S / 128; i; i--) {
        const __m512d v2 = _mm512_loadu_pd((const double *)(in + S + 0));
        const __m512d v6 = _mm512_loadu_pd((const double *)(in + S3 + 0));
        const __m512d v12 = _mm512_add_pd(v2, v6);
        const __m512d v3 = _mm512_loadu_pd((const double *)(in + S + 64));
        const __m512d v7 = _mm512_loadu_pd((const double *)(in + S3 + 64));
        const __m512d v13 = _mm512_add_pd(v3, v7);
        const __m512d v14 = _mm512_sub_pd(v2, v6);
        _m_prefetchw((void *)(out + 512));
        const __m512d v15 = _mm512_sub_pd(v3, v7);
        const __m512d v9 = _mm512_loadu_pd((const double *)(tw + 64));
        const __m512d v16 = _mm512_fnmadd_pd(v9, v15, v12);
        const __m512d v17 = _mm512_fmadd_pd(v9, v14, v13);
        const __m512d v18 = _mm512_fnmadd_pd(v9, v13, v14);
        _m_prefetchw((void *)(out + 576));
        const __m512d v19 = _mm512_fmadd_pd(v9, v12, v15);
        const __m512d v4 = _mm512_loadu_pd((const double *)(in + 2 * S + 0));
        const __m512d v10 = _mm512_loadu_pd((const double *)(tw + 128));
        const __m512d v0 = _mm512_loadu_pd((const double *)(in + 0));
        const __m512d v20 = _mm512_fmadd_pd(v4, v10, v0);
        const __m512d v5 = _mm512_loadu_pd((const double *)(in + 2 * S + 64));
        const __m512d v11 = _mm512_loadu_pd((const double *)(tw + 192));
        const __m512d v21 = _mm512_fnmadd_pd(v5, v11, v20);
        const __m512d v1 = _mm512_loadu_pd((const double *)(in + 64));
        const __m512d v22 = _mm512_fmadd_pd(v5, v10, v1);
        _m_prefetchw((void *)(out + S + 512));
        const __m512d v23 = _mm512_fmadd_pd(v4, v11, v22);
        const __m512d v24 = _mm512_fnmadd_pd(c_two, v0, v21);
        const __m512d v25 = _mm512_fnmadd_pd(c_two, v1, v23);
        const __m512d v8 = _mm512_loadu_pd((const double *)(tw + 0));
        const __m512d v26 = _mm512_fmadd_pd(v8, v16, v21);
        _m_prefetchw((void *)(out + S + 576));
        const __m512d v27 = _mm512_fmadd_pd(v8, v17, v23);
        const __m512d v28 = _mm512_fnmadd_pd(v8, v16, v21);
        const __m512d v29 = _mm512_fnmadd_pd(v8, v17, v23);
        const __m512d v30 = _mm512_fmsub_pd(v8, v19, v24);
        _m_prefetchw((void *)(out + 2 * S + 512));
        const __m512d v31 = _mm512_fnmsub_pd(v8, v18, v25);
        const __m512d v32 = _mm512_fnmsub_pd(v8, v19, v24);
        const __m512d v33 = _mm512_fmsub_pd(v8, v18, v25);
        const __m512d v34 = UNLO(v27, v26);
        _m_prefetchw((void *)(out + 2 * S + 576));
        const __m512d v35 = UNHI(v27, v26);
        _mm512_storeu_pd((double *)(out + 0), v34);
        _mm512_storeu_pd((double *)(out + 64), v35);
        const __m512d v36 = UNLO(v31, v30);
        _m_prefetchw((void *)(out + S3 + 512));
        const __m512d v37 = UNHI(v31, v30);
        _mm512_storeu_pd((double *)(out + S + 0), v36);
        _mm512_storeu_pd((double *)(out + S + 64), v37);
        const __m512d v38 = UNLO(v29, v28);
        _m_prefetchw((void *)(out + S3 + 576));
        const __m512d v39 = UNHI(v29, v28);
        _mm512_storeu_pd((double *)(out + 2 * S + 0), v38);
        _mm512_storeu_pd((double *)(out + 2 * S + 64), v39);
        const __m512d v40 = UNLO(v33, v32);
        const __m512d v41 = UNHI(v33, v32);
        _mm512_storeu_pd((double *)(out + S3 + 0), v40);
        _mm512_storeu_pd((double *)(out + S3 + 64), v41);
        in += 128; out += 128; tw += 256;
    }
}
