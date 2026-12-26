/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix8_zcv_first8_bwd_avx2 - the first stage of ZCP for 8 transforms side by side, of radix 8.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   zi is the caller's interleaved array, with its elements S bytes apart. Each of the n
 *   butterflies takes the backward DFT of 8 elements, leg bytes apart; tab gives, for each, the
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
 *   arithmetic             52: 19 add/sub, 0 mul, 33 fused multiply-add, 0 sign flips
 *   shuffles               16
 *   loads / stores         16 / 16
 *   values alive at once   19 at most, in the order written
 *   stack, GCC 16.2 -O3    15 stores, 22 reads (whole function, widest registers)
 *
 * Made by
 *   emit_zcp.exe --isa avx2 --kernel radix8_zcv_first8_bwd_avx2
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
static const __m256d K_sqrt_half = { 0.7071067811865476, 0.7071067811865476, 0.7071067811865476, 0.7071067811865476 };

void radix8_zcv_first8_bwd_avx2(const char *zi, char *out, const int *tab, int n, size_t S, size_t leg)
{
    const size_t leg3 = 3 * leg;
#pragma GCC unroll 1
    for (; n; n--) {
        const char *in = zi + (ptrdiff_t)tab[0] * (ptrdiff_t)S;
        const char *in0 = zi + (ptrdiff_t)tab[1] * (ptrdiff_t)S;
        const char *in4 = in + 4 * leg;
#pragma GCC unroll 2
        for (int g = 0; g < 2; g++, in += 64, in4 += 64, in0 += 64, out += 64) {
            const __m256d v16 = _mm256_loadu_pd((const double *)(in4 + 0));
            const __m256d v17 = _mm256_loadu_pd((const double *)(in4 + 32));
            const __m256d v19 = UNLO(v16, v17);
            const __m256d v0 = _mm256_loadu_pd((const double *)(in0 + 0));
            const __m256d v1 = _mm256_loadu_pd((const double *)(in0 + 32));
            const __m256d v3 = UNLO(v0, v1);
            const __m256d v12 = _mm256_loadu_pd((const double *)(in + leg3 + 0));
            const __m256d v13 = _mm256_loadu_pd((const double *)(in + leg3 + 32));
            const __m256d v14 = UNHI(v12, v13);
            const __m256d v28 = _mm256_loadu_pd((const double *)(in4 + leg3 + 0));
            const __m256d v29 = _mm256_loadu_pd((const double *)(in4 + leg3 + 32));
            const __m256d v30 = UNHI(v28, v29);
            const __m256d v18 = UNHI(v16, v17);
            const __m256d v31 = UNLO(v28, v29);
            const __m256d v15 = UNLO(v12, v13);
            const __m256d v4 = _mm256_loadu_pd((const double *)(in + leg + 0));
            const __m256d v5 = _mm256_loadu_pd((const double *)(in + leg + 32));
            const __m256d v6 = UNHI(v4, v5);
            const __m256d v24 = _mm256_loadu_pd((const double *)(in4 + 2 * leg + 0));
            const __m256d v25 = _mm256_loadu_pd((const double *)(in4 + 2 * leg + 32));
            const __m256d v27 = UNLO(v24, v25);
            const __m256d v8 = _mm256_loadu_pd((const double *)(in + 2 * leg + 0));
            const __m256d v9 = _mm256_loadu_pd((const double *)(in + 2 * leg + 32));
            const __m256d v11 = UNLO(v8, v9);
            const __m256d v37 = _mm256_fmadd_pd(v11, K_one, v27);
            const __m256d v39 = _mm256_fmsub_pd(v11, K_one, v27);
            const __m256d v2 = UNHI(v0, v1);
            const __m256d v26 = UNHI(v24, v25);
            const __m256d v10 = UNHI(v8, v9);
            const __m256d v38 = _mm256_sub_pd(v10, v26);
            const __m256d v35 = _mm256_fmsub_pd(v3, K_one, v19);
            const __m256d v45 = _mm256_fmadd_pd(v15, K_one, v31);
            const __m256d v7 = UNLO(v4, v5);
            const __m256d v36 = _mm256_fmadd_pd(v10, K_one, v26);
            const __m256d v47 = _mm256_fmsub_pd(v15, K_one, v31);
            const __m256d v32 = _mm256_add_pd(v2, v18);
            const __m256d v34 = _mm256_fmsub_pd(v2, K_one, v18);
            const __m256d v56 = _mm256_fmadd_pd(v34, K_one, v39);
            const __m256d v58 = _mm256_fmsub_pd(v34, K_one, v39);
            const __m256d v20 = _mm256_loadu_pd((const double *)(in4 + leg + 0));
            const __m256d v21 = _mm256_loadu_pd((const double *)(in4 + leg + 32));
            const __m256d v23 = UNLO(v20, v21);
            const __m256d v44 = _mm256_fmadd_pd(v14, K_one, v30);
            const __m256d v33 = _mm256_fmadd_pd(v3, K_one, v19);
            const __m256d v50 = _mm256_sub_pd(v32, v36);
            const __m256d v48 = _mm256_fmadd_pd(v32, K_one, v36);
            const __m256d v22 = UNHI(v20, v21);
            const __m256d v43 = _mm256_fmsub_pd(v7, K_one, v23);
            const __m256d v42 = _mm256_sub_pd(v6, v22);
            const __m256d v46 = _mm256_fmsub_pd(v14, K_one, v30);
            const __m256d v41 = _mm256_add_pd(v7, v23);
            const __m256d v40 = _mm256_fmadd_pd(v6, K_one, v22);
            const __m256d v53 = _mm256_fmadd_pd(v41, K_one, v45);
            const __m256d v61 = _mm256_sub_pd(v43, v46);
            const __m256d v52 = _mm256_add_pd(v40, v44);
            const __m256d v55 = _mm256_fmsub_pd(v41, K_one, v45);
            const __m256d v63 = _mm256_add_pd(v43, v46);
            const __m256d v51 = _mm256_sub_pd(v33, v37);
            const __m256d v54 = _mm256_sub_pd(v40, v44);
            const __m256d v69 = _mm256_fmsub_pd(v51, K_one, v54);
            const __m256d v70 = _mm256_sub_pd(v50, v55);
            const __m256d v68 = _mm256_fmadd_pd(v50, K_one, v55);
            const __m256d v71 = _mm256_fmadd_pd(v51, K_one, v54);
            _mm256_storeu_pd((double *)(out + 800), v71);
            _mm256_storeu_pd((double *)(out + 768), v70);
            const __m256d v64 = _mm256_add_pd(v48, v52);
            _mm256_storeu_pd((double *)(out + 0), v64);
            const __m256d v60 = _mm256_add_pd(v42, v47);
            const __m256d v49 = _mm256_add_pd(v33, v37);
            const __m256d v65 = _mm256_add_pd(v49, v53);
            _mm256_storeu_pd((double *)(out + 32), v65);
            const __m256d v72 = _mm256_add_pd(v60, v61);
            _mm256_storeu_pd((double *)(out + 288), v69);
            const __m256d v62 = _mm256_fmsub_pd(v42, K_one, v47);
            const __m256d v78 = _mm256_fmsub_pd(v63, K_one, v62);
            const __m256d v74 = _mm256_fmadd_pd(v72, K_sqrt_half, v56);
            const __m256d v66 = _mm256_fmsub_pd(v48, K_one, v52);
            const __m256d v57 = _mm256_sub_pd(v35, v38);
            const __m256d v73 = _mm256_fmsub_pd(v61, K_one, v60);
            const __m256d v59 = _mm256_fmadd_pd(v35, K_one, v38);
            const __m256d v67 = _mm256_sub_pd(v49, v53);
            _mm256_storeu_pd((double *)(out + 256), v68);
            const __m256d v75 = _mm256_fmadd_pd(v73, K_sqrt_half, v57);
            const __m256d v79 = _mm256_add_pd(v62, v63);
            const __m256d v80 = _mm256_fmadd_pd(v78, K_sqrt_half, v58);
            _mm256_storeu_pd((double *)(out + 160), v75);
            _mm256_storeu_pd((double *)(out + 128), v74);
            const __m256d v83 = _mm256_fmadd_pd(v79, K_sqrt_half, v59);
            _mm256_storeu_pd((double *)(out + 384), v80);
            const __m256d v81 = _mm256_fnmadd_pd(v79, K_sqrt_half, v59);
            _mm256_storeu_pd((double *)(out + 416), v81);
            _mm256_storeu_pd((double *)(out + 544), v67);
            _mm256_storeu_pd((double *)(out + 512), v66);
            const __m256d v76 = _mm256_fnmadd_pd(v72, K_sqrt_half, v56);
            _mm256_storeu_pd((double *)(out + 928), v83);
            const __m256d v82 = _mm256_fnmadd_pd(v78, K_sqrt_half, v58);
            _mm256_storeu_pd((double *)(out + 896), v82);
            _mm256_storeu_pd((double *)(out + 640), v76);
            const __m256d v77 = _mm256_fnmadd_pd(v73, K_sqrt_half, v57);
            _mm256_storeu_pd((double *)(out + 672), v77);
        }
        tab += 2; out += 896;
    }
}
