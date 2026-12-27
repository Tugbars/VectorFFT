/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix4_zcp_mid_avx512 - a middle stage of ZCP, of radix 4, in place.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   io is a block of the work plane: 4 runs of S bytes side by side become one run. G blocks
 *   follow one another, all under the same twiddles.
 *   The work plane holds complex values in lines of 128 bytes: the real parts of 8 values, then
 *   their imaginary parts. All strides and distances are in bytes.
 *   tw holds one record for every 8 columns: the vectors c1, t1/c1, c2, t2, where ck + i tk is
 *   the twiddle of leg k.
 *   The digits are signed: leg 4 - k stands for the digit -k, and its twiddle is the conjugate of
 *   leg k's. The two are added and subtracted first; the factor ck that this leaves goes into the
 *   fused operations of the next butterfly.
 *   It serves both directions of the transform. S is a multiple of 256.
 *
 * Figures, one turn of the loop: 16 columns
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             48: 16 add/sub, 4 mul, 28 fused multiply-add, 0 sign flips
 *   shuffles               0
 *   loads / stores         24 / 16
 *   values alive at once   11 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_zcp.exe --isa avx512 --kernel radix4_zcp_mid_avx512
 */
#include <immintrin.h>
#include <stddef.h>
/* The order of the statements decides which operations the core finds ready at one time. GCC's
 * scheduling after the register allocation would change it. */
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize("no-schedule-insns2")
#endif

void radix4_zcp_mid_avx512(char *io, const char *tw, size_t S, int G)
{
    const size_t S3 = 3 * S;
    for (;;) {
        const char *const t0 = tw;
#pragma GCC unroll 1
        for (size_t i = S / 256; i; i--) {
            const __m512d v2 = _mm512_loadu_pd((const double *)(io + S + 0));
            const __m512d v6 = _mm512_loadu_pd((const double *)(io + S3 + 0));
            const __m512d v12 = _mm512_add_pd(v2, v6);
            const __m512d v3 = _mm512_loadu_pd((const double *)(io + S + 64));
            const __m512d v7 = _mm512_loadu_pd((const double *)(io + S3 + 64));
            const __m512d v13 = _mm512_add_pd(v3, v7);
            const __m512d v14 = _mm512_sub_pd(v2, v6);
            const __m512d v15 = _mm512_sub_pd(v3, v7);
            const __m512d v9 = _mm512_loadu_pd((const double *)(tw + 64));
            const __m512d v16 = _mm512_fnmadd_pd(v9, v15, v12);
            const __m512d v17 = _mm512_fmadd_pd(v9, v14, v13);
            const __m512d v18 = _mm512_fnmadd_pd(v9, v13, v14);
            const __m512d v19 = _mm512_fmadd_pd(v9, v12, v15);
            const __m512d v4 = _mm512_loadu_pd((const double *)(io + 2 * S + 0));
            const __m512d v10 = _mm512_loadu_pd((const double *)(tw + 128));
            const __m512d v20 = _mm512_mul_pd(v4, v10);
            const __m512d v5 = _mm512_loadu_pd((const double *)(io + 2 * S + 64));
            const __m512d v11 = _mm512_loadu_pd((const double *)(tw + 192));
            const __m512d v21 = _mm512_fnmadd_pd(v5, v11, v20);
            const __m512d v22 = _mm512_mul_pd(v5, v10);
            const __m512d v23 = _mm512_fmadd_pd(v4, v11, v22);
            const __m512d v0 = _mm512_loadu_pd((const double *)(io + 0));
            const __m512d v24 = _mm512_add_pd(v21, v0);
            const __m512d v1 = _mm512_loadu_pd((const double *)(io + 64));
            const __m512d v25 = _mm512_add_pd(v23, v1);
            const __m512d v26 = _mm512_sub_pd(v21, v0);
            const __m512d v27 = _mm512_sub_pd(v23, v1);
            const __m512d v8 = _mm512_loadu_pd((const double *)(tw + 0));
            const __m512d v28 = _mm512_fmadd_pd(v8, v16, v24);
            const __m512d v29 = _mm512_fmadd_pd(v8, v17, v25);
            const __m512d v30 = _mm512_fnmadd_pd(v8, v16, v24);
            const __m512d v31 = _mm512_fnmadd_pd(v8, v17, v25);
            const __m512d v32 = _mm512_fmsub_pd(v8, v19, v26);
            const __m512d v33 = _mm512_fnmsub_pd(v8, v18, v27);
            const __m512d v34 = _mm512_fnmsub_pd(v8, v19, v26);
            const __m512d v35 = _mm512_fmsub_pd(v8, v18, v27);
            _mm512_storeu_pd((double *)(io + 0), v28);
            _mm512_storeu_pd((double *)(io + 64), v29);
            _mm512_storeu_pd((double *)(io + S + 0), v32);
            _mm512_storeu_pd((double *)(io + S + 64), v33);
            _mm512_storeu_pd((double *)(io + 2 * S + 0), v30);
            _mm512_storeu_pd((double *)(io + 2 * S + 64), v31);
            _mm512_storeu_pd((double *)(io + S3 + 0), v34);
            _mm512_storeu_pd((double *)(io + S3 + 64), v35);
            const __m512d v38 = _mm512_loadu_pd((const double *)(io + S + 128));
            const __m512d v42 = _mm512_loadu_pd((const double *)(io + S3 + 128));
            const __m512d v48 = _mm512_add_pd(v38, v42);
            const __m512d v39 = _mm512_loadu_pd((const double *)(io + S + 192));
            const __m512d v43 = _mm512_loadu_pd((const double *)(io + S3 + 192));
            const __m512d v49 = _mm512_add_pd(v39, v43);
            const __m512d v50 = _mm512_sub_pd(v38, v42);
            const __m512d v51 = _mm512_sub_pd(v39, v43);
            const __m512d v45 = _mm512_loadu_pd((const double *)(tw + 320));
            const __m512d v52 = _mm512_fnmadd_pd(v45, v51, v48);
            const __m512d v53 = _mm512_fmadd_pd(v45, v50, v49);
            const __m512d v54 = _mm512_fnmadd_pd(v45, v49, v50);
            const __m512d v55 = _mm512_fmadd_pd(v45, v48, v51);
            const __m512d v40 = _mm512_loadu_pd((const double *)(io + 2 * S + 128));
            const __m512d v46 = _mm512_loadu_pd((const double *)(tw + 384));
            const __m512d v56 = _mm512_mul_pd(v40, v46);
            const __m512d v41 = _mm512_loadu_pd((const double *)(io + 2 * S + 192));
            const __m512d v47 = _mm512_loadu_pd((const double *)(tw + 448));
            const __m512d v57 = _mm512_fnmadd_pd(v41, v47, v56);
            const __m512d v58 = _mm512_mul_pd(v41, v46);
            const __m512d v59 = _mm512_fmadd_pd(v40, v47, v58);
            const __m512d v36 = _mm512_loadu_pd((const double *)(io + 128));
            const __m512d v60 = _mm512_add_pd(v57, v36);
            const __m512d v37 = _mm512_loadu_pd((const double *)(io + 192));
            const __m512d v61 = _mm512_add_pd(v59, v37);
            const __m512d v62 = _mm512_sub_pd(v57, v36);
            const __m512d v63 = _mm512_sub_pd(v59, v37);
            const __m512d v44 = _mm512_loadu_pd((const double *)(tw + 256));
            const __m512d v64 = _mm512_fmadd_pd(v44, v52, v60);
            const __m512d v65 = _mm512_fmadd_pd(v44, v53, v61);
            const __m512d v66 = _mm512_fnmadd_pd(v44, v52, v60);
            const __m512d v67 = _mm512_fnmadd_pd(v44, v53, v61);
            const __m512d v68 = _mm512_fmsub_pd(v44, v55, v62);
            const __m512d v69 = _mm512_fnmsub_pd(v44, v54, v63);
            const __m512d v70 = _mm512_fnmsub_pd(v44, v55, v62);
            const __m512d v71 = _mm512_fmsub_pd(v44, v54, v63);
            _mm512_storeu_pd((double *)(io + 128), v64);
            _mm512_storeu_pd((double *)(io + 192), v65);
            _mm512_storeu_pd((double *)(io + S + 128), v68);
            _mm512_storeu_pd((double *)(io + S + 192), v69);
            _mm512_storeu_pd((double *)(io + 2 * S + 128), v66);
            _mm512_storeu_pd((double *)(io + 2 * S + 192), v67);
            _mm512_storeu_pd((double *)(io + S3 + 128), v70);
            _mm512_storeu_pd((double *)(io + S3 + 192), v71);
            io += 256; tw += 512;
        }
        if (!--G) return;
        io += 3 * S; tw = t0;
    }
}
