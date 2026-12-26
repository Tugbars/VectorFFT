/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix8_zcp_push_bwd_avx2 - the last stage of ZCP, of radix 8, on 8 rows out of a buffer to the
 * output.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   in is the buffer that the pull stage fills: 8 runs, S bytes apart. J butterflies of 8
 *   columns; the interleaved results go to out, the legs OS apart and the butterflies pitch
 *   apart.
 *   The work plane holds complex values in lines of 64 bytes: the real parts of 4 values, then
 *   their imaginary parts. All strides and distances are in bytes.
 *   The 4 values of a line are the elements 0, 2, 1, 3 of a group of 4, so the conversion from
 *   and to interleaved values takes only shuffles within the 16-byte lanes.
 *   tw holds one record for every 4 columns: the vectors c1, t1/c1, c3/c1, t3/c3, sqrt(1/2) c1,
 *   c2, t2/c2, c4, t4, where ck + i tk is the twiddle of leg k.
 *   The digits are signed: leg 8 - k stands for the digit -k, and its twiddle is the conjugate of
 *   leg k's. The two are added and subtracted first; the factor ck that this leaves goes into the
 *   fused operations of the next butterfly.
 *   The stages between the first and the last one serve both directions: the backward transform
 *   is the forward one with the real and the imaginary parts exchanged at both ends, and this
 *   kernel does the exchange at its end.
 *
 * Figures, one turn of the loop: 4 columns
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             66: 16 add/sub, 0 mul, 50 fused multiply-add, 0 sign flips
 *   shuffles               16
 *   loads / stores         25 / 16
 *   values alive at once   23 at most, in the order written
 *   stack, GCC 16.2 -O3    12 stores, 14 reads (whole function, widest registers)
 *
 * Made by
 *   emit_zcp.exe --isa avx2 --kernel radix8_zcp_push_bwd_avx2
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

void radix8_zcp_push_bwd_avx2(const char *in, char *out, const char *tw, size_t S, size_t OS, size_t pitch, int J)
{
    const char *in4 = in + 4 * S;
    char *out4 = out + 4 * OS;
    const size_t S3 = 3 * S;
    const size_t OS3 = 3 * OS;
#pragma GCC unroll 1
    for (; J; J--) {
#pragma GCC unroll 2
        for (int i = 0; i < 2; i++) {
            const __m256d v2 = _mm256_loadu_pd((const double *)(in + S + 0));
            const __m256d v14 = _mm256_loadu_pd((const double *)(in4 + S3 + 0));
            const __m256d v27 = _mm256_sub_pd(v2, v14);
            const __m256d v6 = _mm256_loadu_pd((const double *)(in + S3 + 0));
            const __m256d v10 = _mm256_loadu_pd((const double *)(in4 + S + 0));
            const __m256d v35 = _mm256_sub_pd(v6, v10);
            const __m256d v7 = _mm256_loadu_pd((const double *)(in + S3 + 32));
            const __m256d v11 = _mm256_loadu_pd((const double *)(in4 + S + 32));
            const __m256d v36 = _mm256_sub_pd(v7, v11);
            const __m256d v34 = _mm256_add_pd(v7, v11);
            const __m256d v9 = _mm256_loadu_pd((const double *)(in4 + 32));
            const __m256d v23 = _mm256_loadu_pd((const double *)(tw + 224));
            const __m256d v1 = _mm256_loadu_pd((const double *)(in + 32));
            const __m256d v63 = _mm256_fmadd_pd(v9, v23, v1);
            const __m256d v3 = _mm256_loadu_pd((const double *)(in + S + 32));
            const __m256d v15 = _mm256_loadu_pd((const double *)(in4 + S3 + 32));
            const __m256d v28 = _mm256_sub_pd(v3, v15);
            const __m256d v19 = _mm256_loadu_pd((const double *)(tw + 96));
            const __m256d v39 = _mm256_fnmadd_pd(v19, v34, v35);
            const __m256d v33 = _mm256_add_pd(v6, v10);
            const __m256d v26 = _mm256_add_pd(v3, v15);
            const __m256d v17 = _mm256_loadu_pd((const double *)(tw + 32));
            const __m256d v30 = _mm256_fmadd_pd(v17, v27, v26);
            const __m256d v25 = _mm256_add_pd(v2, v14);
            const __m256d v37 = _mm256_fnmadd_pd(v19, v36, v33);
            const __m256d v32 = _mm256_fmadd_pd(v17, v25, v28);
            const __m256d v31 = _mm256_fnmadd_pd(v17, v26, v27);
            const __m256d v8 = _mm256_loadu_pd((const double *)(in4 + 0));
            const __m256d v0 = _mm256_loadu_pd((const double *)(in + 0));
            const __m256d v61 = _mm256_fmadd_pd(v8, v23, v0);
            const __m256d v29 = _mm256_fnmadd_pd(v17, v28, v25);
            const __m256d v38 = _mm256_fmadd_pd(v19, v35, v34);
            const __m256d v18 = _mm256_loadu_pd((const double *)(tw + 64));
            const __m256d v47 = _mm256_fnmadd_pd(v18, v39, v31);
            const __m256d v40 = _mm256_fmadd_pd(v19, v33, v36);
            const __m256d v43 = _mm256_fnmadd_pd(v18, v37, v29);
            const __m256d v46 = _mm256_fmadd_pd(v18, v40, v32);
            const __m256d v45 = _mm256_fmadd_pd(v18, v39, v31);
            const __m256d v48 = _mm256_fnmadd_pd(v18, v40, v32);
            const __m256d v51 = _mm256_sub_pd(v43, v46);
            const __m256d v5 = _mm256_loadu_pd((const double *)(in + 2 * S + 32));
            const __m256d v13 = _mm256_loadu_pd((const double *)(in4 + 2 * S + 32));
            const __m256d v54 = _mm256_add_pd(v5, v13);
            const __m256d v44 = _mm256_fnmadd_pd(v18, v38, v30);
            const __m256d v49 = _mm256_add_pd(v43, v46);
            const __m256d v4 = _mm256_loadu_pd((const double *)(in + 2 * S + 0));
            const __m256d v12 = _mm256_loadu_pd((const double *)(in4 + 2 * S + 0));
            const __m256d v55 = _mm256_sub_pd(v4, v12);
            const __m256d v41 = _mm256_fmadd_pd(v18, v37, v29);
            const __m256d v53 = _mm256_add_pd(v4, v12);
            const __m256d v24 = _mm256_loadu_pd((const double *)(tw + 256));
            const __m256d v64 = _mm256_fmadd_pd(v8, v24, v63);
            const __m256d v56 = _mm256_sub_pd(v5, v13);
            const __m256d v62 = _mm256_fnmadd_pd(v9, v24, v61);
            const __m256d v22 = _mm256_loadu_pd((const double *)(tw + 192));
            const __m256d v58 = _mm256_fmadd_pd(v22, v55, v54);
            const __m256d v21 = _mm256_loadu_pd((const double *)(tw + 160));
            const __m256d v70 = _mm256_fnmadd_pd(v21, v58, v64);
            const __m256d v59 = _mm256_fnmadd_pd(v22, v54, v55);
            const __m256d v42 = _mm256_fmadd_pd(v18, v38, v30);
            const __m256d v60 = _mm256_fmadd_pd(v22, v53, v56);
            const __m256d v57 = _mm256_fnmadd_pd(v22, v56, v53);
            const __m256d v69 = _mm256_fnmadd_pd(v21, v57, v62);
            const __m256d v16 = _mm256_loadu_pd((const double *)(tw + 0));
            const __m256d v80 = _mm256_fnmadd_pd(v16, v47, v70);
            const __m256d v81 = _mm256_fnmadd_pd(v16, v48, v69);
            const __m256d v79 = _mm256_fmadd_pd(v16, v48, v69);
            const __m256d v66 = _mm256_fnmadd_pd(K_two, v1, v64);
            const __m256d v96 = UNHI(v80, v79);
            _mm256_storeu_pd((double *)(out + 2 * OS + 32), v96);
            const __m256d v95 = UNLO(v80, v79);
            const __m256d v65 = _mm256_fnmadd_pd(K_two, v0, v62);
            const __m256d v82 = _mm256_fmadd_pd(v16, v47, v70);
            const __m256d v67 = _mm256_fmadd_pd(v21, v57, v62);
            const __m256d v68 = _mm256_fmadd_pd(v21, v58, v64);
            const __m256d v76 = _mm256_fmadd_pd(v16, v42, v68);
            const __m256d v75 = _mm256_fmadd_pd(v16, v41, v67);
            const __m256d v78 = _mm256_fnmadd_pd(v16, v42, v68);
            const __m256d v77 = _mm256_fnmadd_pd(v16, v41, v67);
            _mm256_storeu_pd((double *)(out + 2 * OS + 0), v95);
            const __m256d v91 = UNLO(v76, v75);
            _mm256_storeu_pd((double *)(out + 0), v91);
            const __m256d v72 = _mm256_fnmsub_pd(v21, v59, v66);
            const __m256d v93 = UNLO(v78, v77);
            const __m256d v74 = _mm256_fmsub_pd(v21, v59, v66);
            const __m256d v98 = UNHI(v82, v81);
            const __m256d v71 = _mm256_fmsub_pd(v21, v60, v65);
            const __m256d v94 = UNHI(v78, v77);
            const __m256d v92 = UNHI(v76, v75);
            const __m256d v50 = _mm256_sub_pd(v44, v45);
            const __m256d v52 = _mm256_add_pd(v44, v45);
            const __m256d v20 = _mm256_loadu_pd((const double *)(tw + 128));
            const __m256d v86 = _mm256_fnmadd_pd(v20, v50, v72);
            _mm256_storeu_pd((double *)(out + 32), v92);
            _mm256_storeu_pd((double *)(out4 + 0), v93);
            const __m256d v83 = _mm256_fmadd_pd(v20, v49, v71);
            _mm256_storeu_pd((double *)(out4 + 32), v94);
            const __m256d v84 = _mm256_fmadd_pd(v20, v50, v72);
            const __m256d v100 = UNHI(v84, v83);
            const __m256d v73 = _mm256_fnmsub_pd(v21, v60, v65);
            const __m256d v85 = _mm256_fnmadd_pd(v20, v49, v71);
            const __m256d v102 = UNHI(v86, v85);
            const __m256d v99 = UNLO(v84, v83);
            _mm256_storeu_pd((double *)(out + OS + 0), v99);
            _mm256_storeu_pd((double *)(out + OS + 32), v100);
            const __m256d v97 = UNLO(v82, v81);
            _mm256_storeu_pd((double *)(out4 + 2 * OS + 0), v97);
            _mm256_storeu_pd((double *)(out4 + 2 * OS + 32), v98);
            const __m256d v87 = _mm256_fmadd_pd(v20, v51, v73);
            const __m256d v88 = _mm256_fmadd_pd(v20, v52, v74);
            const __m256d v101 = UNLO(v86, v85);
            const __m256d v105 = UNLO(v88, v87);
            _mm256_storeu_pd((double *)(out4 + OS3 + 0), v105);
            const __m256d v90 = _mm256_fnmadd_pd(v20, v52, v74);
            const __m256d v89 = _mm256_fnmadd_pd(v20, v51, v73);
            const __m256d v106 = UNHI(v88, v87);
            _mm256_storeu_pd((double *)(out4 + OS3 + 32), v106);
            const __m256d v104 = UNHI(v90, v89);
            _mm256_storeu_pd((double *)(out4 + OS + 0), v101);
            _mm256_storeu_pd((double *)(out4 + OS + 32), v102);
            _mm256_storeu_pd((double *)(out + OS3 + 32), v104);
            const __m256d v103 = UNLO(v90, v89);
            _mm256_storeu_pd((double *)(out + OS3 + 0), v103);
            in += 64; in4 += 64; out += 64; out4 += 64; tw += 288;
        }
        out += pitch - 128; out4 += pitch - 128;
    }
}
