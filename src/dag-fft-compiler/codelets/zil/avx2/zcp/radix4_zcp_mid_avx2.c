/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix4_zcp_mid_avx2 - a middle stage of ZCP, of radix 4, in place.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   io is a block of the work plane: 4 runs of S bytes side by side become one run. G blocks
 *   follow one another, all under the same twiddles.
 *   The work plane holds complex values in lines of 64 bytes: the real parts of 4 values, then
 *   their imaginary parts. All strides and distances are in bytes.
 *   tw holds one record for every 4 columns: the vectors c1, t1/c1, c2, t2, where ck + i tk is
 *   the twiddle of leg k.
 *   The digits are signed: leg 4 - k stands for the digit -k, and its twiddle is the conjugate of
 *   leg k's. The two are added and subtracted first; the factor ck that this leaves goes into the
 *   fused operations of the next butterfly.
 *   It serves both directions of the transform. S is a multiple of 128.
 *
 * Figures, one turn of the loop: 8 columns
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             48: 14 add/sub, 4 mul, 30 fused multiply-add, 0 sign flips
 *   shuffles               0
 *   loads / stores         24 / 16
 *   values alive at once   17 at most, in the order written
 *   stack, GCC 16.2 -O3    2 stores, 2 reads (whole function, widest registers)
 *
 * Made by
 *   emit_zcp.exe --isa avx2 --kernel radix4_zcp_mid_avx2
 */
#include <immintrin.h>
#include <stddef.h>
/* The order of the statements decides which operations the core finds ready at one time. GCC's
 * scheduling after the register allocation would change it. */
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize("no-schedule-insns2")
#endif
/* one, by reference: a multiply-add by it stays one */
extern const double zcp_one_avx2[4];
#define K_one (*(const __m256d *)zcp_one_avx2)

void radix4_zcp_mid_avx2(char *io, const char *tw, size_t S, int G)
{
    const size_t S3 = 3 * S;
    __m256d c_one = K_one; __asm__("" : "+x"(c_one));
    for (;;) {
        const char *const t0 = tw;
#pragma GCC unroll 1
        for (size_t i = S / 128; i; i--) {
            const __m256d v5 = _mm256_loadu_pd((const double *)(io + 2 * S + 32));
            const __m256d v10 = _mm256_loadu_pd((const double *)(tw + 64));
            const __m256d v22 = _mm256_mul_pd(v5, v10);
            const __m256d v3 = _mm256_loadu_pd((const double *)(io + S + 32));
            const __m256d v7 = _mm256_loadu_pd((const double *)(io + S3 + 32));
            const __m256d v15 = _mm256_sub_pd(v3, v7);
            const __m256d v2 = _mm256_loadu_pd((const double *)(io + S + 0));
            const __m256d v6 = _mm256_loadu_pd((const double *)(io + S3 + 0));
            const __m256d v12 = _mm256_add_pd(v2, v6);
            const __m256d v4 = _mm256_loadu_pd((const double *)(io + 2 * S + 0));
            const __m256d v20 = _mm256_mul_pd(v4, v10);
            const __m256d v41 = _mm256_loadu_pd((const double *)(io + 2 * S + 96));
            const __m256d v46 = _mm256_loadu_pd((const double *)(tw + 192));
            const __m256d v58 = _mm256_mul_pd(v41, v46);
            const __m256d v14 = _mm256_sub_pd(v2, v6);
            const __m256d v40 = _mm256_loadu_pd((const double *)(io + 2 * S + 64));
            const __m256d v47 = _mm256_loadu_pd((const double *)(tw + 224));
            const __m256d v59 = _mm256_fmadd_pd(v40, v47, v58);
            const __m256d v11 = _mm256_loadu_pd((const double *)(tw + 96));
            const __m256d v21 = _mm256_fnmadd_pd(v5, v11, v20);
            const __m256d v56 = _mm256_mul_pd(v40, v46);
            const __m256d v13 = _mm256_add_pd(v3, v7);
            const __m256d v57 = _mm256_fnmadd_pd(v41, v47, v56);
            const __m256d v23 = _mm256_fmadd_pd(v4, v11, v22);
            const __m256d v0 = _mm256_loadu_pd((const double *)(io + 0));
            const __m256d v26 = _mm256_sub_pd(v21, v0);
            const __m256d v9 = _mm256_loadu_pd((const double *)(tw + 32));
            const __m256d v18 = _mm256_fnmadd_pd(v9, v13, v14);
            const __m256d v17 = _mm256_fmadd_pd(v9, v14, v13);
            const __m256d v19 = _mm256_fmadd_pd(v9, v12, v15);
            const __m256d v8 = _mm256_loadu_pd((const double *)(tw + 0));
            const __m256d v34 = _mm256_fnmsub_pd(v8, v19, v26);
            const __m256d v1 = _mm256_loadu_pd((const double *)(io + 32));
            const __m256d v25 = _mm256_add_pd(v23, v1);
            const __m256d v27 = _mm256_sub_pd(v23, v1);
            const __m256d v16 = _mm256_fnmadd_pd(v9, v15, v12);
            const __m256d v35 = _mm256_fmsub_pd(v8, v18, v27);
            _mm256_storeu_pd((double *)(io + S3 + 32), v35);
            const __m256d v32 = _mm256_fmsub_pd(v8, v19, v26);
            _mm256_storeu_pd((double *)(io + S3 + 0), v34);
            const __m256d v24 = _mm256_add_pd(v21, v0);
            const __m256d v30 = _mm256_fnmadd_pd(v8, v16, v24);
            const __m256d v31 = _mm256_fnmadd_pd(v8, v17, v25);
            const __m256d v28 = _mm256_fmadd_pd(v8, v16, v24);
            const __m256d v36 = _mm256_loadu_pd((const double *)(io + 64));
            const __m256d v60 = _mm256_add_pd(v57, v36);
            _mm256_storeu_pd((double *)(io + 2 * S + 32), v31);
            const __m256d v38 = _mm256_loadu_pd((const double *)(io + S + 64));
            const __m256d v42 = _mm256_loadu_pd((const double *)(io + S3 + 64));
            const __m256d v50 = _mm256_sub_pd(v38, v42);
            const __m256d v29 = _mm256_fmadd_pd(v8, v17, v25);
            const __m256d v39 = _mm256_loadu_pd((const double *)(io + S + 96));
            const __m256d v43 = _mm256_loadu_pd((const double *)(io + S3 + 96));
            const __m256d v51 = _mm256_sub_pd(v39, v43);
            _mm256_storeu_pd((double *)(io + 2 * S + 0), v30);
            _mm256_storeu_pd((double *)(io + 32), v29);
            const __m256d v33 = _mm256_fnmsub_pd(v8, v18, v27);
            _mm256_storeu_pd((double *)(io + 0), v28);
            const __m256d v62 = _mm256_sub_pd(v57, v36);
            const __m256d v48 = _mm256_add_pd(v38, v42);
            const __m256d v45 = _mm256_loadu_pd((const double *)(tw + 160));
            const __m256d v55 = _mm256_fmadd_pd(v45, v48, v51);
            const __m256d v49 = _mm256_fmadd_pd(v39, c_one, v43);
            const __m256d v54 = _mm256_fnmadd_pd(v45, v49, v50);
            const __m256d v53 = _mm256_fmadd_pd(v45, v50, v49);
            const __m256d v37 = _mm256_loadu_pd((const double *)(io + 96));
            const __m256d v61 = _mm256_add_pd(v59, v37);
            const __m256d v44 = _mm256_loadu_pd((const double *)(tw + 128));
            const __m256d v67 = _mm256_fnmadd_pd(v44, v53, v61);
            const __m256d v63 = _mm256_fmsub_pd(v59, c_one, v37);
            _mm256_storeu_pd((double *)(io + S + 32), v33);
            _mm256_storeu_pd((double *)(io + S + 0), v32);
            const __m256d v52 = _mm256_fnmadd_pd(v45, v51, v48);
            const __m256d v66 = _mm256_fnmadd_pd(v44, v52, v60);
            _mm256_storeu_pd((double *)(io + 2 * S + 96), v67);
            _mm256_storeu_pd((double *)(io + 2 * S + 64), v66);
            const __m256d v64 = _mm256_fmadd_pd(v44, v52, v60);
            const __m256d v65 = _mm256_fmadd_pd(v44, v53, v61);
            _mm256_storeu_pd((double *)(io + 64), v64);
            const __m256d v70 = _mm256_fnmsub_pd(v44, v55, v62);
            const __m256d v68 = _mm256_fmsub_pd(v44, v55, v62);
            _mm256_storeu_pd((double *)(io + 96), v65);
            const __m256d v71 = _mm256_fmsub_pd(v44, v54, v63);
            _mm256_storeu_pd((double *)(io + S3 + 96), v71);
            _mm256_storeu_pd((double *)(io + S3 + 64), v70);
            _mm256_storeu_pd((double *)(io + S + 64), v68);
            const __m256d v69 = _mm256_fnmsub_pd(v44, v54, v63);
            _mm256_storeu_pd((double *)(io + S + 96), v69);
            io += 128; tw += 256;
        }
        if (!--G) return;
        io += 3 * S; tw = t0;
    }
}
