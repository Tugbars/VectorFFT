/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix4_zcv_first8_bwd_avx2 - the first stage of ZCP for 8 transforms side by side, of radix 4.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   zi is the caller's interleaved array, with its elements S bytes apart. Each of the n
 *   butterflies takes the backward DFT of 4 elements, leg bytes apart; tab gives, for each, the
 *   element of the legs 1, 2, .., which may be a negative number, and that of leg 0. The results
 *   follow one another in out, the work plane.
 *   8 transforms stand side by side: an element of the work plane is two lines of 64 bytes, each
 *   with the real parts of 4 transforms and then their imaginary parts, in the order 0, 2, 1, 3.
 *   All strides and distances are in bytes.
 *   The stages between the first and the last one serve both directions: the backward transform
 *   is the forward one with the real and the imaginary parts exchanged at both ends, and this
 *   kernel does the exchange at its end.
 *
 * Figures, one turn of the loop: 4 transforms
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             16: 7 add/sub, 0 mul, 9 fused multiply-add, 0 sign flips
 *   shuffles               8
 *   loads / stores         8 / 8
 *   values alive at once   13 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   emit_zcp.exe --isa avx2 --kernel radix4_zcv_first8_bwd_avx2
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
/* one, by reference: a multiply-add by it stays one */
extern const double zcp_one_avx2[4];
#define K_one (*(const __m256d *)zcp_one_avx2)

void radix4_zcv_first8_bwd_avx2(const char *zi, char *out, const int *tab, int n, size_t S, size_t leg)
{
    const size_t leg3 = 3 * leg;
    __m256d c_one = K_one; __asm__("" : "+x"(c_one));
#pragma GCC unroll 1
    for (; n; n--) {
        const char *in = zi + (ptrdiff_t)tab[0] * (ptrdiff_t)S;
        const char *in0 = zi + (ptrdiff_t)tab[1] * (ptrdiff_t)S;
#pragma GCC unroll 2
        for (int g = 0; g < 2; g++, in += 64, in0 += 64, out += 64) {
            const __m256d v0 = _mm256_loadu_pd((const double *)(in0 + 0));
            const __m256d v1 = _mm256_loadu_pd((const double *)(in0 + 32));
            const __m256d v2 = UNHI(v0, v1);
            const __m256d v12 = _mm256_loadu_pd((const double *)(in + leg3 + 0));
            const __m256d v13 = _mm256_loadu_pd((const double *)(in + leg3 + 32));
            const __m256d v14 = UNHI(v12, v13);
            const __m256d v4 = _mm256_loadu_pd((const double *)(in + leg + 0));
            const __m256d v5 = _mm256_loadu_pd((const double *)(in + leg + 32));
            const __m256d v6 = UNHI(v4, v5);
            const __m256d v22 = _mm256_sub_pd(v6, v14);
            const __m256d v15 = UNLO(v12, v13);
            const __m256d v3 = UNLO(v0, v1);
            const __m256d v8 = _mm256_loadu_pd((const double *)(in + 2 * leg + 0));
            const __m256d v9 = _mm256_loadu_pd((const double *)(in + 2 * leg + 32));
            const __m256d v11 = UNLO(v8, v9);
            const __m256d v10 = UNHI(v8, v9);
            const __m256d v16 = _mm256_add_pd(v2, v10);
            const __m256d v7 = UNLO(v4, v5);
            const __m256d v23 = _mm256_sub_pd(v7, v15);
            const __m256d v20 = _mm256_fmadd_pd(v6, c_one, v14);
            const __m256d v19 = _mm256_sub_pd(v3, v11);
            const __m256d v24 = _mm256_add_pd(v16, v20);
            const __m256d v31 = _mm256_fmadd_pd(v19, c_one, v22);
            _mm256_storeu_pd((double *)(out + 416), v31);
            const __m256d v18 = _mm256_fmsub_pd(v2, c_one, v10);
            const __m256d v30 = _mm256_sub_pd(v18, v23);
            const __m256d v21 = _mm256_fmadd_pd(v7, c_one, v15);
            _mm256_storeu_pd((double *)(out + 384), v30);
            const __m256d v29 = _mm256_fmsub_pd(v19, c_one, v22);
            const __m256d v17 = _mm256_fmadd_pd(v3, c_one, v11);
            const __m256d v26 = _mm256_fmsub_pd(v16, c_one, v20);
            _mm256_storeu_pd((double *)(out + 256), v26);
            const __m256d v28 = _mm256_fmadd_pd(v18, c_one, v23);
            const __m256d v27 = _mm256_fmsub_pd(v17, c_one, v21);
            _mm256_storeu_pd((double *)(out + 288), v27);
            _mm256_storeu_pd((double *)(out + 0), v24);
            const __m256d v25 = _mm256_add_pd(v17, v21);
            _mm256_storeu_pd((double *)(out + 32), v25);
            _mm256_storeu_pd((double *)(out + 128), v28);
            _mm256_storeu_pd((double *)(out + 160), v29);
        }
        tab += 2; out += 384;
    }
}
