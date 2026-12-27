/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix8_zcv_first16_bwd_avx512 - the first stage of ZCP for 16 transforms side by side, of radix
 * 8.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   zi is the caller's interleaved array, with its elements S bytes apart. Each of the n
 *   butterflies takes the backward DFT of 8 elements, leg bytes apart; tab gives, for each, the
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
 *   arithmetic             52: 44 add/sub, 0 mul, 8 fused multiply-add, 0 sign flips
 *   shuffles               16
 *   loads / stores         16 / 16
 *   values alive at once   18 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_zcp.exe --isa avx512 --kernel radix8_zcv_first16_bwd_avx512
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
static const __m512d K_sqrt_half = { 0.7071067811865476, 0.7071067811865476, 0.7071067811865476, 0.7071067811865476, 0.7071067811865476, 0.7071067811865476, 0.7071067811865476, 0.7071067811865476 };

void radix8_zcv_first16_bwd_avx512(const char *zi, char *out, const int *tab, int n, size_t S, size_t leg)
{
    const size_t leg3 = 3 * leg;
    __m512d c_sqrt_half = K_sqrt_half; __asm__("" : "+v"(c_sqrt_half));
#pragma GCC unroll 1
    for (; n; n--) {
        const char *in = zi + (ptrdiff_t)tab[0] * (ptrdiff_t)S;
        const char *in0 = zi + (ptrdiff_t)tab[1] * (ptrdiff_t)S;
        const char *in4 = in + 4 * leg;
#pragma GCC unroll 2
        for (int g = 0; g < 2; g++, in += 128, in4 += 128, in0 += 128, out += 128) {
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
            const __m512d v16 = _mm512_loadu_pd((const double *)(in4 + 0));
            const __m512d v17 = _mm512_loadu_pd((const double *)(in4 + 64));
            const __m512d v18 = UNHI(v16, v17);
            const __m512d v19 = UNLO(v16, v17);
            const __m512d v20 = _mm512_loadu_pd((const double *)(in4 + leg + 0));
            const __m512d v21 = _mm512_loadu_pd((const double *)(in4 + leg + 64));
            const __m512d v22 = UNHI(v20, v21);
            const __m512d v23 = UNLO(v20, v21);
            const __m512d v24 = _mm512_loadu_pd((const double *)(in4 + 2 * leg + 0));
            const __m512d v25 = _mm512_loadu_pd((const double *)(in4 + 2 * leg + 64));
            const __m512d v26 = UNHI(v24, v25);
            const __m512d v27 = UNLO(v24, v25);
            const __m512d v28 = _mm512_loadu_pd((const double *)(in4 + leg3 + 0));
            const __m512d v29 = _mm512_loadu_pd((const double *)(in4 + leg3 + 64));
            const __m512d v30 = UNHI(v28, v29);
            const __m512d v31 = UNLO(v28, v29);
            const __m512d v32 = _mm512_add_pd(v2, v18);
            const __m512d v33 = _mm512_add_pd(v3, v19);
            const __m512d v34 = _mm512_sub_pd(v2, v18);
            const __m512d v35 = _mm512_sub_pd(v3, v19);
            const __m512d v36 = _mm512_add_pd(v10, v26);
            const __m512d v37 = _mm512_add_pd(v11, v27);
            const __m512d v38 = _mm512_sub_pd(v10, v26);
            const __m512d v39 = _mm512_sub_pd(v11, v27);
            const __m512d v40 = _mm512_add_pd(v6, v22);
            const __m512d v41 = _mm512_add_pd(v7, v23);
            const __m512d v42 = _mm512_sub_pd(v6, v22);
            const __m512d v43 = _mm512_sub_pd(v7, v23);
            const __m512d v44 = _mm512_add_pd(v14, v30);
            const __m512d v45 = _mm512_add_pd(v15, v31);
            const __m512d v46 = _mm512_sub_pd(v14, v30);
            const __m512d v47 = _mm512_sub_pd(v15, v31);
            const __m512d v48 = _mm512_add_pd(v32, v36);
            const __m512d v49 = _mm512_add_pd(v33, v37);
            const __m512d v50 = _mm512_sub_pd(v32, v36);
            const __m512d v51 = _mm512_sub_pd(v33, v37);
            const __m512d v52 = _mm512_add_pd(v40, v44);
            const __m512d v53 = _mm512_add_pd(v41, v45);
            const __m512d v54 = _mm512_sub_pd(v40, v44);
            const __m512d v55 = _mm512_sub_pd(v41, v45);
            const __m512d v56 = _mm512_add_pd(v34, v39);
            const __m512d v57 = _mm512_sub_pd(v35, v38);
            const __m512d v58 = _mm512_sub_pd(v34, v39);
            const __m512d v59 = _mm512_add_pd(v35, v38);
            const __m512d v60 = _mm512_add_pd(v42, v47);
            const __m512d v61 = _mm512_sub_pd(v43, v46);
            const __m512d v62 = _mm512_sub_pd(v42, v47);
            const __m512d v63 = _mm512_add_pd(v43, v46);
            const __m512d v64 = _mm512_add_pd(v48, v52);
            const __m512d v65 = _mm512_add_pd(v49, v53);
            const __m512d v66 = _mm512_sub_pd(v48, v52);
            const __m512d v67 = _mm512_sub_pd(v49, v53);
            const __m512d v68 = _mm512_add_pd(v50, v55);
            const __m512d v69 = _mm512_sub_pd(v51, v54);
            const __m512d v70 = _mm512_sub_pd(v50, v55);
            const __m512d v71 = _mm512_add_pd(v51, v54);
            const __m512d v72 = _mm512_add_pd(v60, v61);
            const __m512d v73 = _mm512_sub_pd(v61, v60);
            const __m512d v74 = _mm512_fmadd_pd(v72, c_sqrt_half, v56);
            const __m512d v75 = _mm512_fmadd_pd(v73, c_sqrt_half, v57);
            const __m512d v76 = _mm512_fnmadd_pd(v72, c_sqrt_half, v56);
            const __m512d v77 = _mm512_fnmadd_pd(v73, c_sqrt_half, v57);
            const __m512d v78 = _mm512_sub_pd(v63, v62);
            const __m512d v79 = _mm512_add_pd(v62, v63);
            const __m512d v80 = _mm512_fmadd_pd(v78, c_sqrt_half, v58);
            const __m512d v81 = _mm512_fnmadd_pd(v79, c_sqrt_half, v59);
            const __m512d v82 = _mm512_fnmadd_pd(v78, c_sqrt_half, v58);
            const __m512d v83 = _mm512_fmadd_pd(v79, c_sqrt_half, v59);
            _mm512_storeu_pd((double *)(out + 0), v64);
            _mm512_storeu_pd((double *)(out + 64), v65);
            _mm512_storeu_pd((double *)(out + 256), v74);
            _mm512_storeu_pd((double *)(out + 320), v75);
            _mm512_storeu_pd((double *)(out + 512), v68);
            _mm512_storeu_pd((double *)(out + 576), v69);
            _mm512_storeu_pd((double *)(out + 768), v80);
            _mm512_storeu_pd((double *)(out + 832), v81);
            _mm512_storeu_pd((double *)(out + 1024), v66);
            _mm512_storeu_pd((double *)(out + 1088), v67);
            _mm512_storeu_pd((double *)(out + 1280), v76);
            _mm512_storeu_pd((double *)(out + 1344), v77);
            _mm512_storeu_pd((double *)(out + 1536), v70);
            _mm512_storeu_pd((double *)(out + 1600), v71);
            _mm512_storeu_pd((double *)(out + 1792), v82);
            _mm512_storeu_pd((double *)(out + 1856), v83);
        }
        tab += 2; out += 1792;
    }
}
