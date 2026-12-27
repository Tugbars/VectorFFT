/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix8_zcp_lastp_bwd_avx512 - the last stage of ZCP, of radix 8, from the work plane to the
 * output.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   in holds 8 runs of the work plane, S bytes apart; the interleaved result goes to out. S / 128
 *   butterflies of 8 columns.
 *   Each run of the output is asked for 4 lines ahead: the runs are longer than what the core's
 *   own prefetcher follows from the start.
 *   The work plane holds complex values in lines of 128 bytes: the real parts of 8 values, then
 *   their imaginary parts. All strides and distances are in bytes.
 *   The 8 values of a line are the elements 0, 4, 1, 5, 2, 6, 3, 7 of a group of 8, so the
 *   conversion from and to interleaved values takes only shuffles within the 16-byte lanes.
 *   tw holds one record for every 8 columns: the vectors c1, t1/c1, c3/c1, t3/c3, sqrt(1/2) c1,
 *   c2, t2/c2, c4, t4, where ck + i tk is the twiddle of leg k.
 *   The digits are signed: leg 8 - k stands for the digit -k, and its twiddle is the conjugate of
 *   leg k's. The two are added and subtracted first; the factor ck that this leaves goes into the
 *   fused operations of the next butterfly.
 *   The stages between the first and the last one serve both directions: the backward transform
 *   is the forward one with the real and the imaginary parts exchanged at both ends, and this
 *   kernel does the exchange at its end.
 *
 * Figures, one turn of the loop: 8 columns
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             66: 16 add/sub, 0 mul, 50 fused multiply-add, 0 sign flips
 *   shuffles               16
 *   loads / stores         25 / 16
 *   values alive at once   19 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_zcp.exe --isa avx512 --kernel radix8_zcp_lastp_bwd_avx512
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

void radix8_zcp_lastp_bwd_avx512(const char *in, char *out, const char *tw, size_t S)
{
    const char *in4 = in + 4 * S;
    char *out4 = out + 4 * S;
    const size_t S3 = 3 * S;
    __m512d c_two = K_two; __asm__("" : "+v"(c_two));
#pragma GCC unroll 1
    for (size_t i = S / 128; i; i--) {
        const __m512d v2 = _mm512_loadu_pd((const double *)(in + S + 0));
        const __m512d v14 = _mm512_loadu_pd((const double *)(in4 + S3 + 0));
        const __m512d v25 = _mm512_add_pd(v2, v14);
        const __m512d v3 = _mm512_loadu_pd((const double *)(in + S + 64));
        const __m512d v15 = _mm512_loadu_pd((const double *)(in4 + S3 + 64));
        const __m512d v26 = _mm512_add_pd(v3, v15);
        const __m512d v27 = _mm512_sub_pd(v2, v14);
        const __m512d v28 = _mm512_sub_pd(v3, v15);
        _m_prefetchw((void *)(out + 512));
        const __m512d v17 = _mm512_loadu_pd((const double *)(tw + 64));
        const __m512d v29 = _mm512_fnmadd_pd(v17, v28, v25);
        const __m512d v30 = _mm512_fmadd_pd(v17, v27, v26);
        const __m512d v31 = _mm512_fnmadd_pd(v17, v26, v27);
        const __m512d v32 = _mm512_fmadd_pd(v17, v25, v28);
        const __m512d v6 = _mm512_loadu_pd((const double *)(in + S3 + 0));
        const __m512d v10 = _mm512_loadu_pd((const double *)(in4 + S + 0));
        const __m512d v33 = _mm512_add_pd(v6, v10);
        _m_prefetchw((void *)(out + 576));
        const __m512d v7 = _mm512_loadu_pd((const double *)(in + S3 + 64));
        const __m512d v11 = _mm512_loadu_pd((const double *)(in4 + S + 64));
        const __m512d v34 = _mm512_add_pd(v7, v11);
        const __m512d v35 = _mm512_sub_pd(v6, v10);
        const __m512d v36 = _mm512_sub_pd(v7, v11);
        const __m512d v19 = _mm512_loadu_pd((const double *)(tw + 192));
        const __m512d v37 = _mm512_fnmadd_pd(v19, v36, v33);
        const __m512d v38 = _mm512_fmadd_pd(v19, v35, v34);
        _m_prefetchw((void *)(out + S + 512));
        const __m512d v39 = _mm512_fnmadd_pd(v19, v34, v35);
        const __m512d v40 = _mm512_fmadd_pd(v19, v33, v36);
        const __m512d v18 = _mm512_loadu_pd((const double *)(tw + 128));
        const __m512d v41 = _mm512_fmadd_pd(v18, v37, v29);
        const __m512d v42 = _mm512_fmadd_pd(v18, v38, v30);
        const __m512d v43 = _mm512_fnmadd_pd(v18, v37, v29);
        _m_prefetchw((void *)(out + S + 576));
        const __m512d v44 = _mm512_fnmadd_pd(v18, v38, v30);
        const __m512d v45 = _mm512_fmadd_pd(v18, v39, v31);
        const __m512d v46 = _mm512_fmadd_pd(v18, v40, v32);
        const __m512d v47 = _mm512_fnmadd_pd(v18, v39, v31);
        const __m512d v48 = _mm512_fnmadd_pd(v18, v40, v32);
        _m_prefetchw((void *)(out + 2 * S + 512));
        const __m512d v49 = _mm512_add_pd(v43, v46);
        const __m512d v50 = _mm512_sub_pd(v44, v45);
        const __m512d v51 = _mm512_sub_pd(v43, v46);
        const __m512d v52 = _mm512_add_pd(v44, v45);
        const __m512d v4 = _mm512_loadu_pd((const double *)(in + 2 * S + 0));
        const __m512d v12 = _mm512_loadu_pd((const double *)(in4 + 2 * S + 0));
        const __m512d v53 = _mm512_add_pd(v4, v12);
        _m_prefetchw((void *)(out + 2 * S + 576));
        const __m512d v5 = _mm512_loadu_pd((const double *)(in + 2 * S + 64));
        const __m512d v13 = _mm512_loadu_pd((const double *)(in4 + 2 * S + 64));
        const __m512d v54 = _mm512_add_pd(v5, v13);
        const __m512d v55 = _mm512_sub_pd(v4, v12);
        const __m512d v56 = _mm512_sub_pd(v5, v13);
        const __m512d v22 = _mm512_loadu_pd((const double *)(tw + 384));
        const __m512d v57 = _mm512_fnmadd_pd(v22, v56, v53);
        const __m512d v58 = _mm512_fmadd_pd(v22, v55, v54);
        _m_prefetchw((void *)(out + S3 + 512));
        const __m512d v59 = _mm512_fnmadd_pd(v22, v54, v55);
        const __m512d v60 = _mm512_fmadd_pd(v22, v53, v56);
        const __m512d v8 = _mm512_loadu_pd((const double *)(in4 + 0));
        const __m512d v23 = _mm512_loadu_pd((const double *)(tw + 448));
        const __m512d v0 = _mm512_loadu_pd((const double *)(in + 0));
        const __m512d v61 = _mm512_fmadd_pd(v8, v23, v0);
        const __m512d v9 = _mm512_loadu_pd((const double *)(in4 + 64));
        const __m512d v24 = _mm512_loadu_pd((const double *)(tw + 512));
        const __m512d v62 = _mm512_fnmadd_pd(v9, v24, v61);
        const __m512d v1 = _mm512_loadu_pd((const double *)(in + 64));
        const __m512d v63 = _mm512_fmadd_pd(v9, v23, v1);
        _m_prefetchw((void *)(out + S3 + 576));
        const __m512d v64 = _mm512_fmadd_pd(v8, v24, v63);
        const __m512d v65 = _mm512_fnmadd_pd(c_two, v0, v62);
        const __m512d v66 = _mm512_fnmadd_pd(c_two, v1, v64);
        const __m512d v21 = _mm512_loadu_pd((const double *)(tw + 320));
        const __m512d v67 = _mm512_fmadd_pd(v21, v57, v62);
        const __m512d v68 = _mm512_fmadd_pd(v21, v58, v64);
        _m_prefetchw((void *)(out4 + 512));
        const __m512d v69 = _mm512_fnmadd_pd(v21, v57, v62);
        const __m512d v70 = _mm512_fnmadd_pd(v21, v58, v64);
        const __m512d v71 = _mm512_fmsub_pd(v21, v60, v65);
        const __m512d v72 = _mm512_fnmsub_pd(v21, v59, v66);
        const __m512d v73 = _mm512_fnmsub_pd(v21, v60, v65);
        _m_prefetchw((void *)(out4 + 576));
        const __m512d v74 = _mm512_fmsub_pd(v21, v59, v66);
        const __m512d v16 = _mm512_loadu_pd((const double *)(tw + 0));
        const __m512d v75 = _mm512_fmadd_pd(v16, v41, v67);
        const __m512d v76 = _mm512_fmadd_pd(v16, v42, v68);
        const __m512d v77 = _mm512_fnmadd_pd(v16, v41, v67);
        const __m512d v78 = _mm512_fnmadd_pd(v16, v42, v68);
        _m_prefetchw((void *)(out4 + S + 512));
        const __m512d v79 = _mm512_fmadd_pd(v16, v48, v69);
        const __m512d v80 = _mm512_fnmadd_pd(v16, v47, v70);
        const __m512d v81 = _mm512_fnmadd_pd(v16, v48, v69);
        const __m512d v82 = _mm512_fmadd_pd(v16, v47, v70);
        const __m512d v20 = _mm512_loadu_pd((const double *)(tw + 256));
        const __m512d v83 = _mm512_fmadd_pd(v20, v49, v71);
        _m_prefetchw((void *)(out4 + S + 576));
        const __m512d v84 = _mm512_fmadd_pd(v20, v50, v72);
        const __m512d v85 = _mm512_fnmadd_pd(v20, v49, v71);
        const __m512d v86 = _mm512_fnmadd_pd(v20, v50, v72);
        const __m512d v87 = _mm512_fmadd_pd(v20, v51, v73);
        const __m512d v88 = _mm512_fmadd_pd(v20, v52, v74);
        _m_prefetchw((void *)(out4 + 2 * S + 512));
        const __m512d v89 = _mm512_fnmadd_pd(v20, v51, v73);
        const __m512d v90 = _mm512_fnmadd_pd(v20, v52, v74);
        const __m512d v91 = UNLO(v76, v75);
        const __m512d v92 = UNHI(v76, v75);
        _mm512_storeu_pd((double *)(out + 0), v91);
        _m_prefetchw((void *)(out4 + 2 * S + 576));
        _mm512_storeu_pd((double *)(out + 64), v92);
        const __m512d v93 = UNLO(v78, v77);
        const __m512d v94 = UNHI(v78, v77);
        _mm512_storeu_pd((double *)(out4 + 0), v93);
        _mm512_storeu_pd((double *)(out4 + 64), v94);
        _m_prefetchw((void *)(out4 + S3 + 512));
        const __m512d v95 = UNLO(v80, v79);
        const __m512d v96 = UNHI(v80, v79);
        _mm512_storeu_pd((double *)(out + 2 * S + 0), v95);
        _mm512_storeu_pd((double *)(out + 2 * S + 64), v96);
        const __m512d v97 = UNLO(v82, v81);
        _m_prefetchw((void *)(out4 + S3 + 576));
        const __m512d v98 = UNHI(v82, v81);
        _mm512_storeu_pd((double *)(out4 + 2 * S + 0), v97);
        _mm512_storeu_pd((double *)(out4 + 2 * S + 64), v98);
        const __m512d v99 = UNLO(v84, v83);
        const __m512d v100 = UNHI(v84, v83);
        _mm512_storeu_pd((double *)(out + S + 0), v99);
        _mm512_storeu_pd((double *)(out + S + 64), v100);
        const __m512d v101 = UNLO(v86, v85);
        const __m512d v102 = UNHI(v86, v85);
        _mm512_storeu_pd((double *)(out4 + S + 0), v101);
        _mm512_storeu_pd((double *)(out4 + S + 64), v102);
        const __m512d v103 = UNLO(v90, v89);
        const __m512d v104 = UNHI(v90, v89);
        _mm512_storeu_pd((double *)(out + S3 + 0), v103);
        _mm512_storeu_pd((double *)(out + S3 + 64), v104);
        const __m512d v105 = UNLO(v88, v87);
        const __m512d v106 = UNHI(v88, v87);
        _mm512_storeu_pd((double *)(out4 + S3 + 0), v105);
        _mm512_storeu_pd((double *)(out4 + S3 + 64), v106);
        in += 128; in4 += 128; out += 128; out4 += 128; tw += 576;
    }
}
