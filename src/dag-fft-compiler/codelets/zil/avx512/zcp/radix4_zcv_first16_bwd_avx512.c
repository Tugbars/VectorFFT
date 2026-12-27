/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix4_zcv_first16_bwd_avx512 - the first stage of ZCP for 16 transforms side by side, of radix
 * 4.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   zi is the caller's interleaved array, with its elements S bytes apart. Each of the n
 *   butterflies takes the backward DFT of 4 elements, leg bytes apart; tab gives, for each, the
 *   element of the legs 1, 2, .., which may be a negative number, and that of leg 0. The results
 *   follow one another in out, the work plane.
 *   16 transforms stand side by side: an element of the work plane is two lines of 128 bytes,
 *   each with the real parts of 8 transforms and then their imaginary parts, in the order 0, 4,
 *   1, 5, 2, 6, 3, 7. All strides and distances are in bytes.
 *   The stages between the first and the last one serve both directions: the backward transform
 *   is the forward one with the real and the imaginary parts exchanged at both ends, and this
 *   kernel does the exchange at its end.
 *
 * Figures, one turn of the loop: 8 transforms
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             16: 16 add/sub, 0 mul, 0 fused multiply-add, 0 sign flips
 *   shuffles               8
 *   loads / stores         8 / 8
 *   values alive at once   10 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_zcp.exe --isa avx512 --kernel radix4_zcv_first16_bwd_avx512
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

void radix4_zcv_first16_bwd_avx512(const char *zi, char *out, const int *tab, int n, size_t S, size_t leg)
{
    const size_t leg3 = 3 * leg;
#pragma GCC unroll 1
    for (; n; n--) {
        const char *in = zi + (ptrdiff_t)tab[0] * (ptrdiff_t)S;
        const char *in0 = zi + (ptrdiff_t)tab[1] * (ptrdiff_t)S;
#pragma GCC unroll 2
        for (int g = 0; g < 2; g++, in += 128, in0 += 128, out += 128) {
            const __m512d v0 = _mm512_loadu_pd((const double *)(in0 + 0));
            const __m512d v1 = _mm512_loadu_pd((const double *)(in0 + 64));
            const __m512d v2 = UNHI(v0, v1);
            const __m512d v3 = UNLO(v0, v1);
            const __m512d v4 = _mm512_loadu_pd((const double *)(in + leg + 0));
            const __m512d v5 = _mm512_loadu_pd((const double *)(in + leg + 64));
            const __m512d v6 = UNHI(v4, v5);
            const __m512d v7 = UNLO(v4, v5);
            const __m512d v8 = _mm512_loadu_pd((const double *)(in + 2 * leg + 0));
            const __m512d v9 = _mm512_loadu_pd((const double *)(in + 2 * leg + 64));
            const __m512d v10 = UNHI(v8, v9);
            const __m512d v11 = UNLO(v8, v9);
            const __m512d v12 = _mm512_loadu_pd((const double *)(in + leg3 + 0));
            const __m512d v13 = _mm512_loadu_pd((const double *)(in + leg3 + 64));
            const __m512d v14 = UNHI(v12, v13);
            const __m512d v15 = UNLO(v12, v13);
            const __m512d v16 = _mm512_add_pd(v2, v10);
            const __m512d v17 = _mm512_add_pd(v3, v11);
            const __m512d v18 = _mm512_sub_pd(v2, v10);
            const __m512d v19 = _mm512_sub_pd(v3, v11);
            const __m512d v20 = _mm512_add_pd(v6, v14);
            const __m512d v21 = _mm512_add_pd(v7, v15);
            const __m512d v22 = _mm512_sub_pd(v6, v14);
            const __m512d v23 = _mm512_sub_pd(v7, v15);
            const __m512d v24 = _mm512_add_pd(v16, v20);
            const __m512d v25 = _mm512_add_pd(v17, v21);
            const __m512d v26 = _mm512_sub_pd(v16, v20);
            const __m512d v27 = _mm512_sub_pd(v17, v21);
            const __m512d v28 = _mm512_add_pd(v18, v23);
            const __m512d v29 = _mm512_sub_pd(v19, v22);
            const __m512d v30 = _mm512_sub_pd(v18, v23);
            const __m512d v31 = _mm512_add_pd(v19, v22);
            _mm512_storeu_pd((double *)(out + 0), v24);
            _mm512_storeu_pd((double *)(out + 64), v25);
            _mm512_storeu_pd((double *)(out + 256), v28);
            _mm512_storeu_pd((double *)(out + 320), v29);
            _mm512_storeu_pd((double *)(out + 512), v26);
            _mm512_storeu_pd((double *)(out + 576), v27);
            _mm512_storeu_pd((double *)(out + 768), v30);
            _mm512_storeu_pd((double *)(out + 832), v31);
        }
        tab += 2; out += 768;
    }
}
