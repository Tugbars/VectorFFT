/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix8_zcv_first16_bwd_avx2_f32 - the first stage of ZCP for 16 transforms side by side, of
 * radix 8.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   zi is the caller's interleaved array, with its elements S bytes apart. Each of the n
 *   butterflies takes the backward DFT of 8 elements, leg bytes apart; tab gives, for each, the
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
 *   arithmetic             52: 19 add/sub, 0 mul, 33 fused multiply-add, 0 sign flips
 *   shuffles               16
 *   loads / stores         16 / 16
 *   values alive at once   19 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_zcp.exe --isa avx2_f32 --kernel radix8_zcv_first16_bwd_avx2_f32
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
static const __m256 K_sqrt_half = { 0.70710678f, 0.70710678f, 0.70710678f, 0.70710678f, 0.70710678f, 0.70710678f, 0.70710678f, 0.70710678f };

void radix8_zcv_first16_bwd_avx2_f32(const char *zi, char *out, const int *tab, int n, size_t S, size_t leg)
{
    const size_t leg3 = 3 * leg;
#pragma GCC unroll 1
    for (; n; n--) {
        const char *in = zi + (ptrdiff_t)tab[0] * (ptrdiff_t)S;
        const char *in0 = zi + (ptrdiff_t)tab[1] * (ptrdiff_t)S;
        const char *in4 = in + 4 * leg;
#pragma GCC unroll 2
        for (int g = 0; g < 2; g++, in += 64, in4 += 64, in0 += 64, out += 64) {
            const __m256 v16 = _mm256_loadu_ps((const float *)(in4 + 0));
            const __m256 v17 = _mm256_loadu_ps((const float *)(in4 + 32));
            const __m256 v19 = EVEN(v16, v17);
            const __m256 v0 = _mm256_loadu_ps((const float *)(in0 + 0));
            const __m256 v1 = _mm256_loadu_ps((const float *)(in0 + 32));
            const __m256 v3 = EVEN(v0, v1);
            const __m256 v12 = _mm256_loadu_ps((const float *)(in + leg3 + 0));
            const __m256 v13 = _mm256_loadu_ps((const float *)(in + leg3 + 32));
            const __m256 v14 = ODD(v12, v13);
            const __m256 v28 = _mm256_loadu_ps((const float *)(in4 + leg3 + 0));
            const __m256 v29 = _mm256_loadu_ps((const float *)(in4 + leg3 + 32));
            const __m256 v30 = ODD(v28, v29);
            const __m256 v18 = ODD(v16, v17);
            const __m256 v31 = EVEN(v28, v29);
            const __m256 v15 = EVEN(v12, v13);
            const __m256 v4 = _mm256_loadu_ps((const float *)(in + leg + 0));
            const __m256 v5 = _mm256_loadu_ps((const float *)(in + leg + 32));
            const __m256 v6 = ODD(v4, v5);
            const __m256 v24 = _mm256_loadu_ps((const float *)(in4 + 2 * leg + 0));
            const __m256 v25 = _mm256_loadu_ps((const float *)(in4 + 2 * leg + 32));
            const __m256 v27 = EVEN(v24, v25);
            const __m256 v8 = _mm256_loadu_ps((const float *)(in + 2 * leg + 0));
            const __m256 v9 = _mm256_loadu_ps((const float *)(in + 2 * leg + 32));
            const __m256 v11 = EVEN(v8, v9);
            const __m256 v37 = _mm256_fmadd_ps(v11, K_one, v27);
            const __m256 v39 = _mm256_fmsub_ps(v11, K_one, v27);
            const __m256 v2 = ODD(v0, v1);
            const __m256 v26 = ODD(v24, v25);
            const __m256 v10 = ODD(v8, v9);
            const __m256 v38 = _mm256_sub_ps(v10, v26);
            const __m256 v35 = _mm256_fmsub_ps(v3, K_one, v19);
            const __m256 v45 = _mm256_fmadd_ps(v15, K_one, v31);
            const __m256 v7 = EVEN(v4, v5);
            const __m256 v36 = _mm256_fmadd_ps(v10, K_one, v26);
            const __m256 v47 = _mm256_fmsub_ps(v15, K_one, v31);
            const __m256 v32 = _mm256_add_ps(v2, v18);
            const __m256 v34 = _mm256_fmsub_ps(v2, K_one, v18);
            const __m256 v56 = _mm256_fmadd_ps(v34, K_one, v39);
            const __m256 v58 = _mm256_fmsub_ps(v34, K_one, v39);
            const __m256 v20 = _mm256_loadu_ps((const float *)(in4 + leg + 0));
            const __m256 v21 = _mm256_loadu_ps((const float *)(in4 + leg + 32));
            const __m256 v23 = EVEN(v20, v21);
            const __m256 v44 = _mm256_fmadd_ps(v14, K_one, v30);
            const __m256 v33 = _mm256_fmadd_ps(v3, K_one, v19);
            const __m256 v50 = _mm256_sub_ps(v32, v36);
            const __m256 v48 = _mm256_fmadd_ps(v32, K_one, v36);
            const __m256 v22 = ODD(v20, v21);
            const __m256 v43 = _mm256_fmsub_ps(v7, K_one, v23);
            const __m256 v42 = _mm256_sub_ps(v6, v22);
            const __m256 v46 = _mm256_fmsub_ps(v14, K_one, v30);
            const __m256 v41 = _mm256_add_ps(v7, v23);
            const __m256 v40 = _mm256_fmadd_ps(v6, K_one, v22);
            const __m256 v53 = _mm256_fmadd_ps(v41, K_one, v45);
            const __m256 v61 = _mm256_sub_ps(v43, v46);
            const __m256 v52 = _mm256_add_ps(v40, v44);
            const __m256 v55 = _mm256_fmsub_ps(v41, K_one, v45);
            const __m256 v63 = _mm256_add_ps(v43, v46);
            const __m256 v51 = _mm256_sub_ps(v33, v37);
            const __m256 v54 = _mm256_sub_ps(v40, v44);
            const __m256 v69 = _mm256_fmsub_ps(v51, K_one, v54);
            const __m256 v70 = _mm256_sub_ps(v50, v55);
            const __m256 v68 = _mm256_fmadd_ps(v50, K_one, v55);
            const __m256 v71 = _mm256_fmadd_ps(v51, K_one, v54);
            _mm256_storeu_ps((float *)(out + 800), v71);
            _mm256_storeu_ps((float *)(out + 768), v70);
            const __m256 v64 = _mm256_add_ps(v48, v52);
            _mm256_storeu_ps((float *)(out + 0), v64);
            const __m256 v60 = _mm256_add_ps(v42, v47);
            const __m256 v49 = _mm256_add_ps(v33, v37);
            const __m256 v65 = _mm256_add_ps(v49, v53);
            _mm256_storeu_ps((float *)(out + 32), v65);
            const __m256 v72 = _mm256_add_ps(v60, v61);
            _mm256_storeu_ps((float *)(out + 288), v69);
            const __m256 v62 = _mm256_fmsub_ps(v42, K_one, v47);
            const __m256 v78 = _mm256_fmsub_ps(v63, K_one, v62);
            const __m256 v74 = _mm256_fmadd_ps(v72, K_sqrt_half, v56);
            const __m256 v66 = _mm256_fmsub_ps(v48, K_one, v52);
            const __m256 v57 = _mm256_sub_ps(v35, v38);
            const __m256 v73 = _mm256_fmsub_ps(v61, K_one, v60);
            const __m256 v59 = _mm256_fmadd_ps(v35, K_one, v38);
            const __m256 v67 = _mm256_sub_ps(v49, v53);
            _mm256_storeu_ps((float *)(out + 256), v68);
            const __m256 v75 = _mm256_fmadd_ps(v73, K_sqrt_half, v57);
            const __m256 v79 = _mm256_add_ps(v62, v63);
            const __m256 v80 = _mm256_fmadd_ps(v78, K_sqrt_half, v58);
            _mm256_storeu_ps((float *)(out + 160), v75);
            _mm256_storeu_ps((float *)(out + 128), v74);
            const __m256 v83 = _mm256_fmadd_ps(v79, K_sqrt_half, v59);
            _mm256_storeu_ps((float *)(out + 384), v80);
            const __m256 v81 = _mm256_fnmadd_ps(v79, K_sqrt_half, v59);
            _mm256_storeu_ps((float *)(out + 416), v81);
            _mm256_storeu_ps((float *)(out + 544), v67);
            _mm256_storeu_ps((float *)(out + 512), v66);
            const __m256 v76 = _mm256_fnmadd_ps(v72, K_sqrt_half, v56);
            _mm256_storeu_ps((float *)(out + 928), v83);
            const __m256 v82 = _mm256_fnmadd_ps(v78, K_sqrt_half, v58);
            _mm256_storeu_ps((float *)(out + 896), v82);
            _mm256_storeu_ps((float *)(out + 640), v76);
            const __m256 v77 = _mm256_fnmadd_ps(v73, K_sqrt_half, v57);
            _mm256_storeu_ps((float *)(out + 672), v77);
        }
        tab += 2; out += 896;
    }
}
