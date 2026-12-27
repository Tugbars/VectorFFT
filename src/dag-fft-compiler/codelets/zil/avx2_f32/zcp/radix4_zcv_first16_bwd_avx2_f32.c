/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix4_zcv_first16_bwd_avx2_f32 - the first stage of ZCP for 16 transforms side by side, of
 * radix 4.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   zi is the caller's interleaved array, with its elements S bytes apart. Each of the n
 *   butterflies takes the backward DFT of 4 elements, leg bytes apart; tab gives, for each, the
 *   element of the legs 1, 2, .., which may be a negative number, and that of leg 0. The results
 *   follow one another in out, the work plane.
 *   16 transforms stand side by side: an element of the work plane is two lines of 64 bytes, each
 *   with the real parts of 8 transforms and then their imaginary parts, in the order 0, 1, 4, 5,
 *   2, 3, 6, 7. All strides and distances are in bytes.
 *   The stages between the first and the last one serve both directions: the backward transform
 *   is the forward one with the real and the imaginary parts exchanged at both ends, and this
 *   kernel does the exchange at its end.
 *
 * Figures, one turn of the loop: 8 transforms
 *   register width         256 bits (ymm): 8 floats in a register, 16 registers
 *   arithmetic             16: 7 add/sub, 0 mul, 9 fused multiply-add, 0 sign flips
 *   shuffles               8
 *   loads / stores         8 / 8
 *   values alive at once   13 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_zcp.exe --isa avx2_f32 --kernel radix4_zcv_first16_bwd_avx2_f32
 */
#include <immintrin.h>
#include <stddef.h>
/* The order of the statements decides which operations the core finds ready at one time. GCC's
 * scheduling after the register allocation would change it. */
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize("no-schedule-insns2")
#endif
/* shuffles, those within the 16-byte lanes in the forms that run on two ports */
#define EVEN(a, b) _mm256_shuffle_ps(a, b, 0x88)
#define ODD(a, b) _mm256_shuffle_ps(a, b, 0xDD)
/* one, by reference: a multiply-add by it stays one */
extern const float zcp_one_avx2_f32[8];
#define K_one (*(const __m256 *)zcp_one_avx2_f32)

void radix4_zcv_first16_bwd_avx2_f32(const char *zi, char *out, const int *tab, int n, size_t S, size_t leg)
{
    const size_t leg3 = 3 * leg;
    __m256 c_one = K_one; __asm__("" : "+x"(c_one));
#pragma GCC unroll 1
    for (; n; n--) {
        const char *in = zi + (ptrdiff_t)tab[0] * (ptrdiff_t)S;
        const char *in0 = zi + (ptrdiff_t)tab[1] * (ptrdiff_t)S;
#pragma GCC unroll 2
        for (int g = 0; g < 2; g++, in += 64, in0 += 64, out += 64) {
            const __m256 v0 = _mm256_loadu_ps((const float *)(in0 + 0));
            const __m256 v1 = _mm256_loadu_ps((const float *)(in0 + 32));
            const __m256 v2 = ODD(v0, v1);
            const __m256 v12 = _mm256_loadu_ps((const float *)(in + leg3 + 0));
            const __m256 v13 = _mm256_loadu_ps((const float *)(in + leg3 + 32));
            const __m256 v14 = ODD(v12, v13);
            const __m256 v4 = _mm256_loadu_ps((const float *)(in + leg + 0));
            const __m256 v5 = _mm256_loadu_ps((const float *)(in + leg + 32));
            const __m256 v6 = ODD(v4, v5);
            const __m256 v22 = _mm256_sub_ps(v6, v14);
            const __m256 v15 = EVEN(v12, v13);
            const __m256 v3 = EVEN(v0, v1);
            const __m256 v8 = _mm256_loadu_ps((const float *)(in + 2 * leg + 0));
            const __m256 v9 = _mm256_loadu_ps((const float *)(in + 2 * leg + 32));
            const __m256 v11 = EVEN(v8, v9);
            const __m256 v10 = ODD(v8, v9);
            const __m256 v16 = _mm256_add_ps(v2, v10);
            const __m256 v7 = EVEN(v4, v5);
            const __m256 v23 = _mm256_sub_ps(v7, v15);
            const __m256 v20 = _mm256_fmadd_ps(v6, c_one, v14);
            const __m256 v19 = _mm256_sub_ps(v3, v11);
            const __m256 v24 = _mm256_add_ps(v16, v20);
            const __m256 v31 = _mm256_fmadd_ps(v19, c_one, v22);
            _mm256_storeu_ps((float *)(out + 416), v31);
            const __m256 v18 = _mm256_fmsub_ps(v2, c_one, v10);
            const __m256 v30 = _mm256_sub_ps(v18, v23);
            const __m256 v21 = _mm256_fmadd_ps(v7, c_one, v15);
            _mm256_storeu_ps((float *)(out + 384), v30);
            const __m256 v29 = _mm256_fmsub_ps(v19, c_one, v22);
            const __m256 v17 = _mm256_fmadd_ps(v3, c_one, v11);
            const __m256 v26 = _mm256_fmsub_ps(v16, c_one, v20);
            _mm256_storeu_ps((float *)(out + 256), v26);
            const __m256 v28 = _mm256_fmadd_ps(v18, c_one, v23);
            const __m256 v27 = _mm256_fmsub_ps(v17, c_one, v21);
            _mm256_storeu_ps((float *)(out + 288), v27);
            _mm256_storeu_ps((float *)(out + 0), v24);
            const __m256 v25 = _mm256_add_ps(v17, v21);
            _mm256_storeu_ps((float *)(out + 32), v25);
            _mm256_storeu_ps((float *)(out + 128), v28);
            _mm256_storeu_ps((float *)(out + 160), v29);
        }
        tab += 2; out += 384;
    }
}
