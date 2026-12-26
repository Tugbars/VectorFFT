/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* zcp_whole_256_bwd_avx2 - a transform of 256 points by ZCP, its stages of radix 4, 8, 8 in one
 * function.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   The backward DFT of the 256 interleaved values at in, in natural order. W is the work plane:
 *   out itself, or, where out is also the input, a plane of its own from which the last stage
 *   writes the output.
 *   tab holds the places of the runs of the first stage in the plane: one for the columns around
 *   number 0, na for positive numbers and nb for negative ones. tw holds the records of the later
 *   stages.
 *   The work plane holds complex values in lines of 64 bytes: the real parts of 4 values, then
 *   their imaginary parts. All strides and distances are in bytes.
 *
 * Figures, the widest vector code of the file, each statement once
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             296: 52 add/sub, 2 mul, 242 fused multiply-add, 0 sign flips
 *   shuffles               2
 *   loads / stores         75 / 96, and 96 broadcasts of 16 bytes
 *   values alive at once   23 at most, in the order written
 *   stack, GCC 16.2 -O3    15 stores, 22 reads (whole function, widest registers)
 *
 * Made by
 *   emit_zcp.exe --isa avx2 --kernel zcp_whole_256_bwd_avx2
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
#define SHUF(a, b, imm)                                                                    \
    __extension__({                                                                        \
        __m256d r_;                                                                        \
        __asm__("vshufpd %3, %2, %1, %0" : "=x"(r_) : "x"(a), "x"(b), "i"(imm));         \
        r_;                                                                                \
    })
static const __m256d K_quarter_turn = { 1.0, 1.0, -1.0, 1.0 };
static const __m256d K_sum_difference = { 1.0, 1.0, -1.0, -1.0 };
static const __m256d K_two = { 2.0, 2.0, 2.0, 2.0 };

static inline __attribute__((always_inline)) void first(const char *in, char *W, const size_t *tab, size_t S, size_t Q, size_t step, int na, int nb)
{
    const size_t S3 = 3 * S;
    const size_t Q3 = 3 * Q;
    __m256d c_quarter_turn = K_quarter_turn; __asm__("" : "+x"(c_quarter_turn));
    __m256d c_sum_difference = K_sum_difference; __asm__("" : "+x"(c_sum_difference));
#pragma GCC unroll 1
    for (int n = 1; n > 0; n--) {
        const char *in4 = in + 4 * S;
        char *run = W + *tab;
        char *run4 = run + 4 * Q;
        const __m256d v69 = _mm256_broadcast_pd((const __m128d *)(in + S3 - 32));
        const __m256d v67 = _mm256_broadcast_pd((const __m128d *)(in + S - 32));
        const __m256d v71 = _mm256_fmadd_pd(v69, c_sum_difference, v67);
        const __m256d v24 = _mm256_broadcast_pd((const __m128d *)(in + 2 * S + 32));
        const __m256d v22 = _mm256_broadcast_pd((const __m128d *)(in + 32));
        const __m256d v26 = _mm256_fmadd_pd(v24, c_sum_difference, v22);
        const __m256d v36 = _mm256_broadcast_pd((const __m128d *)(in + S3 + 48));
        const __m256d v34 = _mm256_broadcast_pd((const __m128d *)(in + S + 48));
        const __m256d v38 = _mm256_fmadd_pd(v36, c_sum_difference, v34);
        const __m256d v39 = SHUF(v38, v38, 6);
        const __m256d v25 = _mm256_broadcast_pd((const __m128d *)(in + S3 + 32));
        const __m256d v23 = _mm256_broadcast_pd((const __m128d *)(in + S + 32));
        const __m256d v27 = _mm256_fmadd_pd(v25, c_sum_difference, v23);
        const __m256d v58 = _mm256_broadcast_pd((const __m128d *)(in + S3 - 48));
        const __m256d v56 = _mm256_broadcast_pd((const __m128d *)(in + S - 48));
        const __m256d v60 = _mm256_fmadd_pd(v58, c_sum_difference, v56);
        const __m256d v28 = SHUF(v27, v27, 6);
        const __m256d v29 = _mm256_fmadd_pd(v28, c_quarter_turn, v26);
        const __m256d v61 = SHUF(v60, v60, 6);
        const __m256d v3 = _mm256_broadcast_pd((const __m128d *)(in + S3 + 0));
        const __m256d v1 = _mm256_broadcast_pd((const __m128d *)(in + S + 0));
        const __m256d v5 = _mm256_fmadd_pd(v3, c_sum_difference, v1);
        const __m256d v57 = _mm256_broadcast_pd((const __m128d *)(in + 2 * S - 48));
        const __m256d v55 = _mm256_broadcast_pd((const __m128d *)(in4 - 48));
        const __m256d v59 = _mm256_fmadd_pd(v57, c_sum_difference, v55);
        const __m256d v35 = _mm256_broadcast_pd((const __m128d *)(in + 2 * S + 48));
        const __m256d v33 = _mm256_broadcast_pd((const __m128d *)(in + 48));
        const __m256d v37 = _mm256_fmadd_pd(v35, c_sum_difference, v33);
        const __m256d v80 = _mm256_broadcast_pd((const __m128d *)(in + S3 - 16));
        const __m256d v78 = _mm256_broadcast_pd((const __m128d *)(in + S - 16));
        const __m256d v82 = _mm256_fmadd_pd(v80, c_sum_difference, v78);
        const __m256d v2 = _mm256_broadcast_pd((const __m128d *)(in + 2 * S + 0));
        const __m256d v0 = _mm256_broadcast_pd((const __m128d *)(in + 0));
        const __m256d v4 = _mm256_fmadd_pd(v2, c_sum_difference, v0);
        const __m256d v30 = _mm256_fnmadd_pd(v28, c_quarter_turn, v26);
        const __m256d v63 = _mm256_fnmadd_pd(v61, c_quarter_turn, v59);
        const __m256d v31 = UNLO(v29, v30);
        const __m256d v32 = UNHI(v29, v30);
        const __m256d v72 = SHUF(v71, v71, 6);
        const __m256d v62 = _mm256_fmadd_pd(v61, c_quarter_turn, v59);
        const __m256d v40 = _mm256_fmadd_pd(v39, c_quarter_turn, v37);
        _mm256_storeu_pd((double *)(run + 2 * Q + 32), v31);
        const __m256d v46 = _mm256_broadcast_pd((const __m128d *)(in + 2 * S + 64));
        const __m256d v44 = _mm256_broadcast_pd((const __m128d *)(in + 64));
        const __m256d v48 = _mm256_fmadd_pd(v46, c_sum_difference, v44);
        const __m256d v47 = _mm256_broadcast_pd((const __m128d *)(in + S3 + 64));
        const __m256d v45 = _mm256_broadcast_pd((const __m128d *)(in + S + 64));
        const __m256d v49 = _mm256_fmadd_pd(v47, c_sum_difference, v45);
        const __m256d v64 = UNLO(v62, v63);
        const __m256d v6 = SHUF(v5, v5, 6);
        _mm256_storeu_pd((double *)(run + 2 * Q + 0), v32);
        const __m256d v50 = SHUF(v49, v49, 6);
        const __m256d v52 = _mm256_fnmadd_pd(v50, c_quarter_turn, v48);
        const __m256d v51 = _mm256_fmadd_pd(v50, c_quarter_turn, v48);
        const __m256d v13 = _mm256_broadcast_pd((const __m128d *)(in + 2 * S + 16));
        const __m256d v11 = _mm256_broadcast_pd((const __m128d *)(in + 16));
        const __m256d v15 = _mm256_fmadd_pd(v13, c_sum_difference, v11);
        const __m256d v65 = UNHI(v62, v63);
        const __m256d v54 = UNHI(v51, v52);
        _mm256_storeu_pd((double *)(run4 + Q + 32), v64);
        const __m256d v14 = _mm256_broadcast_pd((const __m128d *)(in + S3 + 16));
        const __m256d v12 = _mm256_broadcast_pd((const __m128d *)(in + S + 16));
        const __m256d v16 = _mm256_fmadd_pd(v14, c_sum_difference, v12);
        const __m256d v41 = _mm256_fnmadd_pd(v39, c_quarter_turn, v37);
        const __m256d v8 = _mm256_fnmadd_pd(v6, c_quarter_turn, v4);
        const __m256d v43 = UNHI(v40, v41);
        _mm256_storeu_pd((double *)(run4 + Q + 0), v65);
        const __m256d v53 = UNLO(v51, v52);
        _mm256_storeu_pd((double *)(run4 + 0), v54);
        const __m256d v7 = _mm256_fmadd_pd(v6, c_quarter_turn, v4);
        const __m256d v68 = _mm256_broadcast_pd((const __m128d *)(in + 2 * S - 32));
        const __m256d v66 = _mm256_broadcast_pd((const __m128d *)(in4 - 32));
        const __m256d v70 = _mm256_fmadd_pd(v68, c_sum_difference, v66);
        const __m256d v73 = _mm256_fmadd_pd(v72, c_quarter_turn, v70);
        const __m256d v83 = SHUF(v82, v82, 6);
        const __m256d v17 = SHUF(v16, v16, 6);
        const __m256d v18 = _mm256_fmadd_pd(v17, c_quarter_turn, v15);
        const __m256d v19 = _mm256_fnmadd_pd(v17, c_quarter_turn, v15);
        const __m256d v74 = _mm256_fnmadd_pd(v72, c_quarter_turn, v70);
        const __m256d v79 = _mm256_broadcast_pd((const __m128d *)(in + 2 * S - 16));
        const __m256d v77 = _mm256_broadcast_pd((const __m128d *)(in4 - 16));
        const __m256d v81 = _mm256_fmadd_pd(v79, c_sum_difference, v77);
        _mm256_storeu_pd((double *)(run4 + 32), v53);
        const __m256d v10 = UNHI(v7, v8);
        const __m256d v84 = _mm256_fmadd_pd(v83, c_quarter_turn, v81);
        const __m256d v9 = UNLO(v7, v8);
        _mm256_storeu_pd((double *)(run + 0), v10);
        const __m256d v85 = _mm256_fnmadd_pd(v83, c_quarter_turn, v81);
        _mm256_storeu_pd((double *)(run + 32), v9);
        const __m256d v76 = UNHI(v73, v74);
        const __m256d v75 = UNLO(v73, v74);
        const __m256d v87 = UNHI(v84, v85);
        _mm256_storeu_pd((double *)(run4 + 2 * Q + 0), v76);
        const __m256d v20 = UNLO(v18, v19);
        _mm256_storeu_pd((double *)(run4 + 2 * Q + 32), v75);
        _mm256_storeu_pd((double *)(run + Q3 + 0), v43);
        const __m256d v42 = UNLO(v40, v41);
        _mm256_storeu_pd((double *)(run + Q3 + 32), v42);
        const __m256d v86 = UNLO(v84, v85);
        _mm256_storeu_pd((double *)(run4 + Q3 + 0), v87);
        _mm256_storeu_pd((double *)(run4 + Q3 + 32), v86);
        const __m256d v21 = UNHI(v18, v19);
        _mm256_storeu_pd((double *)(run + Q + 0), v21);
        _mm256_storeu_pd((double *)(run + Q + 32), v20);
        in += step; tab++;
    }
#pragma GCC unroll 1
    for (int n = na; n > 0; n--) {
        char *run = W + *tab;
        char *run4 = run + 4 * Q;
        const __m256d v69 = _mm256_broadcast_pd((const __m128d *)(in + S3 - 32));
        const __m256d v67 = _mm256_broadcast_pd((const __m128d *)(in + S - 32));
        const __m256d v71 = _mm256_fmadd_pd(v69, c_sum_difference, v67);
        const __m256d v24 = _mm256_broadcast_pd((const __m128d *)(in + 2 * S + 32));
        const __m256d v22 = _mm256_broadcast_pd((const __m128d *)(in + 32));
        const __m256d v26 = _mm256_fmadd_pd(v24, c_sum_difference, v22);
        const __m256d v36 = _mm256_broadcast_pd((const __m128d *)(in + S3 + 48));
        const __m256d v34 = _mm256_broadcast_pd((const __m128d *)(in + S + 48));
        const __m256d v38 = _mm256_fmadd_pd(v36, c_sum_difference, v34);
        const __m256d v39 = SHUF(v38, v38, 6);
        const __m256d v25 = _mm256_broadcast_pd((const __m128d *)(in + S3 + 32));
        const __m256d v23 = _mm256_broadcast_pd((const __m128d *)(in + S + 32));
        const __m256d v27 = _mm256_fmadd_pd(v25, c_sum_difference, v23);
        const __m256d v58 = _mm256_broadcast_pd((const __m128d *)(in + S3 - 48));
        const __m256d v56 = _mm256_broadcast_pd((const __m128d *)(in + S - 48));
        const __m256d v60 = _mm256_fmadd_pd(v58, c_sum_difference, v56);
        const __m256d v28 = SHUF(v27, v27, 6);
        const __m256d v29 = _mm256_fmadd_pd(v28, c_quarter_turn, v26);
        const __m256d v61 = SHUF(v60, v60, 6);
        const __m256d v3 = _mm256_broadcast_pd((const __m128d *)(in + S3 + 0));
        const __m256d v1 = _mm256_broadcast_pd((const __m128d *)(in + S + 0));
        const __m256d v5 = _mm256_fmadd_pd(v3, c_sum_difference, v1);
        const __m256d v57 = _mm256_broadcast_pd((const __m128d *)(in + 2 * S - 48));
        const __m256d v55 = _mm256_broadcast_pd((const __m128d *)(in - 48));
        const __m256d v59 = _mm256_fmadd_pd(v57, c_sum_difference, v55);
        const __m256d v35 = _mm256_broadcast_pd((const __m128d *)(in + 2 * S + 48));
        const __m256d v33 = _mm256_broadcast_pd((const __m128d *)(in + 48));
        const __m256d v37 = _mm256_fmadd_pd(v35, c_sum_difference, v33);
        const __m256d v80 = _mm256_broadcast_pd((const __m128d *)(in + S3 - 16));
        const __m256d v78 = _mm256_broadcast_pd((const __m128d *)(in + S - 16));
        const __m256d v82 = _mm256_fmadd_pd(v80, c_sum_difference, v78);
        const __m256d v2 = _mm256_broadcast_pd((const __m128d *)(in + 2 * S + 0));
        const __m256d v0 = _mm256_broadcast_pd((const __m128d *)(in + 0));
        const __m256d v4 = _mm256_fmadd_pd(v2, c_sum_difference, v0);
        const __m256d v30 = _mm256_fnmadd_pd(v28, c_quarter_turn, v26);
        const __m256d v63 = _mm256_fnmadd_pd(v61, c_quarter_turn, v59);
        const __m256d v31 = UNLO(v29, v30);
        const __m256d v32 = UNHI(v29, v30);
        const __m256d v72 = SHUF(v71, v71, 6);
        const __m256d v62 = _mm256_fmadd_pd(v61, c_quarter_turn, v59);
        const __m256d v40 = _mm256_fmadd_pd(v39, c_quarter_turn, v37);
        _mm256_storeu_pd((double *)(run + 2 * Q + 32), v31);
        const __m256d v46 = _mm256_broadcast_pd((const __m128d *)(in + 2 * S + 64));
        const __m256d v44 = _mm256_broadcast_pd((const __m128d *)(in + 64));
        const __m256d v48 = _mm256_fmadd_pd(v46, c_sum_difference, v44);
        const __m256d v47 = _mm256_broadcast_pd((const __m128d *)(in + S3 + 64));
        const __m256d v45 = _mm256_broadcast_pd((const __m128d *)(in + S + 64));
        const __m256d v49 = _mm256_fmadd_pd(v47, c_sum_difference, v45);
        const __m256d v64 = UNLO(v62, v63);
        const __m256d v6 = SHUF(v5, v5, 6);
        _mm256_storeu_pd((double *)(run + 2 * Q + 0), v32);
        const __m256d v50 = SHUF(v49, v49, 6);
        const __m256d v52 = _mm256_fnmadd_pd(v50, c_quarter_turn, v48);
        const __m256d v51 = _mm256_fmadd_pd(v50, c_quarter_turn, v48);
        const __m256d v13 = _mm256_broadcast_pd((const __m128d *)(in + 2 * S + 16));
        const __m256d v11 = _mm256_broadcast_pd((const __m128d *)(in + 16));
        const __m256d v15 = _mm256_fmadd_pd(v13, c_sum_difference, v11);
        const __m256d v65 = UNHI(v62, v63);
        const __m256d v54 = UNHI(v51, v52);
        _mm256_storeu_pd((double *)(run4 + Q + 32), v64);
        const __m256d v14 = _mm256_broadcast_pd((const __m128d *)(in + S3 + 16));
        const __m256d v12 = _mm256_broadcast_pd((const __m128d *)(in + S + 16));
        const __m256d v16 = _mm256_fmadd_pd(v14, c_sum_difference, v12);
        const __m256d v41 = _mm256_fnmadd_pd(v39, c_quarter_turn, v37);
        const __m256d v8 = _mm256_fnmadd_pd(v6, c_quarter_turn, v4);
        const __m256d v43 = UNHI(v40, v41);
        _mm256_storeu_pd((double *)(run4 + Q + 0), v65);
        const __m256d v53 = UNLO(v51, v52);
        _mm256_storeu_pd((double *)(run4 + 0), v54);
        const __m256d v7 = _mm256_fmadd_pd(v6, c_quarter_turn, v4);
        const __m256d v68 = _mm256_broadcast_pd((const __m128d *)(in + 2 * S - 32));
        const __m256d v66 = _mm256_broadcast_pd((const __m128d *)(in - 32));
        const __m256d v70 = _mm256_fmadd_pd(v68, c_sum_difference, v66);
        const __m256d v73 = _mm256_fmadd_pd(v72, c_quarter_turn, v70);
        const __m256d v83 = SHUF(v82, v82, 6);
        const __m256d v17 = SHUF(v16, v16, 6);
        const __m256d v18 = _mm256_fmadd_pd(v17, c_quarter_turn, v15);
        const __m256d v19 = _mm256_fnmadd_pd(v17, c_quarter_turn, v15);
        const __m256d v74 = _mm256_fnmadd_pd(v72, c_quarter_turn, v70);
        const __m256d v79 = _mm256_broadcast_pd((const __m128d *)(in + 2 * S - 16));
        const __m256d v77 = _mm256_broadcast_pd((const __m128d *)(in - 16));
        const __m256d v81 = _mm256_fmadd_pd(v79, c_sum_difference, v77);
        _mm256_storeu_pd((double *)(run4 + 32), v53);
        const __m256d v10 = UNHI(v7, v8);
        const __m256d v84 = _mm256_fmadd_pd(v83, c_quarter_turn, v81);
        const __m256d v9 = UNLO(v7, v8);
        _mm256_storeu_pd((double *)(run + 0), v10);
        const __m256d v85 = _mm256_fnmadd_pd(v83, c_quarter_turn, v81);
        _mm256_storeu_pd((double *)(run + 32), v9);
        const __m256d v76 = UNHI(v73, v74);
        const __m256d v75 = UNLO(v73, v74);
        const __m256d v87 = UNHI(v84, v85);
        _mm256_storeu_pd((double *)(run4 + 2 * Q + 0), v76);
        const __m256d v20 = UNLO(v18, v19);
        _mm256_storeu_pd((double *)(run4 + 2 * Q + 32), v75);
        _mm256_storeu_pd((double *)(run + Q3 + 0), v43);
        const __m256d v42 = UNLO(v40, v41);
        _mm256_storeu_pd((double *)(run + Q3 + 32), v42);
        const __m256d v86 = UNLO(v84, v85);
        _mm256_storeu_pd((double *)(run4 + Q3 + 0), v87);
        _mm256_storeu_pd((double *)(run4 + Q3 + 32), v86);
        const __m256d v21 = UNHI(v18, v19);
        _mm256_storeu_pd((double *)(run + Q + 0), v21);
        _mm256_storeu_pd((double *)(run + Q + 32), v20);
        in += step; tab++;
    }
#pragma GCC unroll 1
    for (int n = nb; n > 0; n--) {
        char *run = W + *tab;
        char *run4 = run + 4 * Q;
        const __m256d v69 = _mm256_broadcast_pd((const __m128d *)(in + 2 * S - 32));
        const __m256d v67 = _mm256_broadcast_pd((const __m128d *)(in - 32));
        const __m256d v71 = _mm256_fmadd_pd(v69, c_sum_difference, v67);
        const __m256d v24 = _mm256_broadcast_pd((const __m128d *)(in + S + 32));
        const __m256d v22 = _mm256_broadcast_pd((const __m128d *)(in + S3 + 32));
        const __m256d v26 = _mm256_fmadd_pd(v24, c_sum_difference, v22);
        const __m256d v36 = _mm256_broadcast_pd((const __m128d *)(in + 2 * S + 48));
        const __m256d v34 = _mm256_broadcast_pd((const __m128d *)(in + 48));
        const __m256d v38 = _mm256_fmadd_pd(v36, c_sum_difference, v34);
        const __m256d v39 = SHUF(v38, v38, 6);
        const __m256d v25 = _mm256_broadcast_pd((const __m128d *)(in + 2 * S + 32));
        const __m256d v23 = _mm256_broadcast_pd((const __m128d *)(in + 32));
        const __m256d v27 = _mm256_fmadd_pd(v25, c_sum_difference, v23);
        const __m256d v58 = _mm256_broadcast_pd((const __m128d *)(in + 2 * S - 48));
        const __m256d v56 = _mm256_broadcast_pd((const __m128d *)(in - 48));
        const __m256d v60 = _mm256_fmadd_pd(v58, c_sum_difference, v56);
        const __m256d v28 = SHUF(v27, v27, 6);
        const __m256d v29 = _mm256_fmadd_pd(v28, c_quarter_turn, v26);
        const __m256d v61 = SHUF(v60, v60, 6);
        const __m256d v3 = _mm256_broadcast_pd((const __m128d *)(in + 2 * S + 0));
        const __m256d v1 = _mm256_broadcast_pd((const __m128d *)(in + 0));
        const __m256d v5 = _mm256_fmadd_pd(v3, c_sum_difference, v1);
        const __m256d v57 = _mm256_broadcast_pd((const __m128d *)(in + S - 48));
        const __m256d v55 = _mm256_broadcast_pd((const __m128d *)(in + S3 - 48));
        const __m256d v59 = _mm256_fmadd_pd(v57, c_sum_difference, v55);
        const __m256d v35 = _mm256_broadcast_pd((const __m128d *)(in + S + 48));
        const __m256d v33 = _mm256_broadcast_pd((const __m128d *)(in + S3 + 48));
        const __m256d v37 = _mm256_fmadd_pd(v35, c_sum_difference, v33);
        const __m256d v80 = _mm256_broadcast_pd((const __m128d *)(in + 2 * S - 16));
        const __m256d v78 = _mm256_broadcast_pd((const __m128d *)(in - 16));
        const __m256d v82 = _mm256_fmadd_pd(v80, c_sum_difference, v78);
        const __m256d v2 = _mm256_broadcast_pd((const __m128d *)(in + S + 0));
        const __m256d v0 = _mm256_broadcast_pd((const __m128d *)(in + S3 + 0));
        const __m256d v4 = _mm256_fmadd_pd(v2, c_sum_difference, v0);
        const __m256d v30 = _mm256_fnmadd_pd(v28, c_quarter_turn, v26);
        const __m256d v63 = _mm256_fnmadd_pd(v61, c_quarter_turn, v59);
        const __m256d v31 = UNLO(v29, v30);
        const __m256d v32 = UNHI(v29, v30);
        const __m256d v72 = SHUF(v71, v71, 6);
        const __m256d v62 = _mm256_fmadd_pd(v61, c_quarter_turn, v59);
        const __m256d v40 = _mm256_fmadd_pd(v39, c_quarter_turn, v37);
        _mm256_storeu_pd((double *)(run + 2 * Q + 32), v31);
        const __m256d v46 = _mm256_broadcast_pd((const __m128d *)(in + S + 64));
        const __m256d v44 = _mm256_broadcast_pd((const __m128d *)(in + S3 + 64));
        const __m256d v48 = _mm256_fmadd_pd(v46, c_sum_difference, v44);
        const __m256d v47 = _mm256_broadcast_pd((const __m128d *)(in + 2 * S + 64));
        const __m256d v45 = _mm256_broadcast_pd((const __m128d *)(in + 64));
        const __m256d v49 = _mm256_fmadd_pd(v47, c_sum_difference, v45);
        const __m256d v64 = UNLO(v62, v63);
        const __m256d v6 = SHUF(v5, v5, 6);
        _mm256_storeu_pd((double *)(run + 2 * Q + 0), v32);
        const __m256d v50 = SHUF(v49, v49, 6);
        const __m256d v52 = _mm256_fnmadd_pd(v50, c_quarter_turn, v48);
        const __m256d v51 = _mm256_fmadd_pd(v50, c_quarter_turn, v48);
        const __m256d v13 = _mm256_broadcast_pd((const __m128d *)(in + S + 16));
        const __m256d v11 = _mm256_broadcast_pd((const __m128d *)(in + S3 + 16));
        const __m256d v15 = _mm256_fmadd_pd(v13, c_sum_difference, v11);
        const __m256d v65 = UNHI(v62, v63);
        const __m256d v54 = UNHI(v51, v52);
        _mm256_storeu_pd((double *)(run4 + Q + 32), v64);
        const __m256d v14 = _mm256_broadcast_pd((const __m128d *)(in + 2 * S + 16));
        const __m256d v12 = _mm256_broadcast_pd((const __m128d *)(in + 16));
        const __m256d v16 = _mm256_fmadd_pd(v14, c_sum_difference, v12);
        const __m256d v41 = _mm256_fnmadd_pd(v39, c_quarter_turn, v37);
        const __m256d v8 = _mm256_fnmadd_pd(v6, c_quarter_turn, v4);
        const __m256d v43 = UNHI(v40, v41);
        _mm256_storeu_pd((double *)(run4 + Q + 0), v65);
        const __m256d v53 = UNLO(v51, v52);
        _mm256_storeu_pd((double *)(run4 + 0), v54);
        const __m256d v7 = _mm256_fmadd_pd(v6, c_quarter_turn, v4);
        const __m256d v68 = _mm256_broadcast_pd((const __m128d *)(in + S - 32));
        const __m256d v66 = _mm256_broadcast_pd((const __m128d *)(in + S3 - 32));
        const __m256d v70 = _mm256_fmadd_pd(v68, c_sum_difference, v66);
        const __m256d v73 = _mm256_fmadd_pd(v72, c_quarter_turn, v70);
        const __m256d v83 = SHUF(v82, v82, 6);
        const __m256d v17 = SHUF(v16, v16, 6);
        const __m256d v18 = _mm256_fmadd_pd(v17, c_quarter_turn, v15);
        const __m256d v19 = _mm256_fnmadd_pd(v17, c_quarter_turn, v15);
        const __m256d v74 = _mm256_fnmadd_pd(v72, c_quarter_turn, v70);
        const __m256d v79 = _mm256_broadcast_pd((const __m128d *)(in + S - 16));
        const __m256d v77 = _mm256_broadcast_pd((const __m128d *)(in + S3 - 16));
        const __m256d v81 = _mm256_fmadd_pd(v79, c_sum_difference, v77);
        _mm256_storeu_pd((double *)(run4 + 32), v53);
        const __m256d v10 = UNHI(v7, v8);
        const __m256d v84 = _mm256_fmadd_pd(v83, c_quarter_turn, v81);
        const __m256d v9 = UNLO(v7, v8);
        _mm256_storeu_pd((double *)(run + 0), v10);
        const __m256d v85 = _mm256_fnmadd_pd(v83, c_quarter_turn, v81);
        _mm256_storeu_pd((double *)(run + 32), v9);
        const __m256d v76 = UNHI(v73, v74);
        const __m256d v75 = UNLO(v73, v74);
        const __m256d v87 = UNHI(v84, v85);
        _mm256_storeu_pd((double *)(run4 + 2 * Q + 0), v76);
        const __m256d v20 = UNLO(v18, v19);
        _mm256_storeu_pd((double *)(run4 + 2 * Q + 32), v75);
        _mm256_storeu_pd((double *)(run + Q3 + 0), v43);
        const __m256d v42 = UNLO(v40, v41);
        _mm256_storeu_pd((double *)(run + Q3 + 32), v42);
        const __m256d v86 = UNLO(v84, v85);
        _mm256_storeu_pd((double *)(run4 + Q3 + 0), v87);
        _mm256_storeu_pd((double *)(run4 + Q3 + 32), v86);
        const __m256d v21 = UNHI(v18, v19);
        _mm256_storeu_pd((double *)(run + Q + 0), v21);
        _mm256_storeu_pd((double *)(run + Q + 32), v20);
        in += step; tab++;
    }
}
static inline __attribute__((always_inline)) void middle8(char *io, const char *tw, size_t S, int G)
{
    char *io4 = io + 4 * S;
    const size_t S3 = 3 * S;
    for (;;) {
        const char *const t0 = tw;
#pragma GCC unroll 1
        for (size_t i = S / 64; i; i--) {
            const __m256d v6 = _mm256_loadu_pd((const double *)(io + S3 + 0));
            const __m256d v10 = _mm256_loadu_pd((const double *)(io4 + S + 0));
            const __m256d v33 = _mm256_add_pd(v6, v10);
            const __m256d v7 = _mm256_loadu_pd((const double *)(io + S3 + 32));
            const __m256d v11 = _mm256_loadu_pd((const double *)(io4 + S + 32));
            const __m256d v36 = _mm256_sub_pd(v7, v11);
            const __m256d v2 = _mm256_loadu_pd((const double *)(io + S + 0));
            const __m256d v14 = _mm256_loadu_pd((const double *)(io4 + S3 + 0));
            const __m256d v25 = _mm256_add_pd(v2, v14);
            const __m256d v3 = _mm256_loadu_pd((const double *)(io + S + 32));
            const __m256d v15 = _mm256_loadu_pd((const double *)(io4 + S3 + 32));
            const __m256d v28 = _mm256_sub_pd(v3, v15);
            const __m256d v9 = _mm256_loadu_pd((const double *)(io4 + 32));
            const __m256d v23 = _mm256_loadu_pd((const double *)(tw + 224));
            const __m256d v63 = _mm256_mul_pd(v9, v23);
            const __m256d v19 = _mm256_loadu_pd((const double *)(tw + 96));
            const __m256d v40 = _mm256_fmadd_pd(v19, v33, v36);
            const __m256d v35 = _mm256_sub_pd(v6, v10);
            const __m256d v34 = _mm256_add_pd(v7, v11);
            const __m256d v39 = _mm256_fnmadd_pd(v19, v34, v35);
            const __m256d v27 = _mm256_sub_pd(v2, v14);
            const __m256d v17 = _mm256_loadu_pd((const double *)(tw + 32));
            const __m256d v32 = _mm256_fmadd_pd(v17, v25, v28);
            const __m256d v26 = _mm256_add_pd(v3, v15);
            const __m256d v38 = _mm256_fmadd_pd(v19, v35, v34);
            const __m256d v8 = _mm256_loadu_pd((const double *)(io4 + 0));
            const __m256d v24 = _mm256_loadu_pd((const double *)(tw + 256));
            const __m256d v64 = _mm256_fmadd_pd(v8, v24, v63);
            const __m256d v61 = _mm256_mul_pd(v8, v23);
            const __m256d v29 = _mm256_fnmadd_pd(v17, v28, v25);
            const __m256d v37 = _mm256_fnmadd_pd(v19, v36, v33);
            const __m256d v31 = _mm256_fnmadd_pd(v17, v26, v27);
            const __m256d v30 = _mm256_fmadd_pd(v17, v27, v26);
            const __m256d v18 = _mm256_loadu_pd((const double *)(tw + 64));
            const __m256d v48 = _mm256_fnmadd_pd(v18, v40, v32);
            const __m256d v5 = _mm256_loadu_pd((const double *)(io + 2 * S + 32));
            const __m256d v13 = _mm256_loadu_pd((const double *)(io4 + 2 * S + 32));
            const __m256d v54 = _mm256_add_pd(v5, v13);
            const __m256d v43 = _mm256_fnmadd_pd(v18, v37, v29);
            const __m256d v41 = _mm256_fmadd_pd(v18, v37, v29);
            const __m256d v46 = _mm256_fmadd_pd(v18, v40, v32);
            const __m256d v56 = _mm256_sub_pd(v5, v13);
            const __m256d v42 = _mm256_fmadd_pd(v18, v38, v30);
            const __m256d v47 = _mm256_fnmadd_pd(v18, v39, v31);
            const __m256d v4 = _mm256_loadu_pd((const double *)(io + 2 * S + 0));
            const __m256d v12 = _mm256_loadu_pd((const double *)(io4 + 2 * S + 0));
            const __m256d v55 = _mm256_sub_pd(v4, v12);
            const __m256d v53 = _mm256_add_pd(v4, v12);
            const __m256d v45 = _mm256_fmadd_pd(v18, v39, v31);
            const __m256d v44 = _mm256_fnmadd_pd(v18, v38, v30);
            const __m256d v62 = _mm256_fnmadd_pd(v9, v24, v61);
            const __m256d v0 = _mm256_loadu_pd((const double *)(io + 0));
            const __m256d v67 = _mm256_sub_pd(v62, v0);
            const __m256d v22 = _mm256_loadu_pd((const double *)(tw + 192));
            const __m256d v58 = _mm256_fmadd_pd(v22, v55, v54);
            const __m256d v59 = _mm256_fnmadd_pd(v22, v54, v55);
            const __m256d v65 = _mm256_add_pd(v62, v0);
            const __m256d v57 = _mm256_fnmadd_pd(v22, v56, v53);
            const __m256d v60 = _mm256_fmadd_pd(v22, v53, v56);
            const __m256d v21 = _mm256_loadu_pd((const double *)(tw + 160));
            const __m256d v69 = _mm256_fmadd_pd(v21, v57, v65);
            const __m256d v71 = _mm256_fnmadd_pd(v21, v57, v65);
            const __m256d v49 = _mm256_add_pd(v43, v46);
            const __m256d v1 = _mm256_loadu_pd((const double *)(io + 32));
            const __m256d v66 = _mm256_add_pd(v64, v1);
            const __m256d v68 = _mm256_sub_pd(v64, v1);
            const __m256d v52 = _mm256_add_pd(v44, v45);
            const __m256d v50 = _mm256_sub_pd(v44, v45);
            const __m256d v51 = _mm256_sub_pd(v43, v46);
            const __m256d v16 = _mm256_loadu_pd((const double *)(tw + 0));
            const __m256d v79 = _mm256_fnmadd_pd(v16, v41, v69);
            const __m256d v77 = _mm256_fmadd_pd(v16, v41, v69);
            _mm256_storeu_pd((double *)(io4 + 0), v79);
            const __m256d v74 = _mm256_fnmsub_pd(v21, v59, v68);
            const __m256d v70 = _mm256_fmadd_pd(v21, v58, v66);
            const __m256d v72 = _mm256_fnmadd_pd(v21, v58, v66);
            const __m256d v76 = _mm256_fmsub_pd(v21, v59, v68);
            const __m256d v78 = _mm256_fmadd_pd(v16, v42, v70);
            const __m256d v80 = _mm256_fnmadd_pd(v16, v42, v70);
            const __m256d v20 = _mm256_loadu_pd((const double *)(tw + 128));
            const __m256d v88 = _mm256_fnmadd_pd(v20, v50, v74);
            _mm256_storeu_pd((double *)(io4 + 32), v80);
            const __m256d v75 = _mm256_fnmsub_pd(v21, v60, v67);
            _mm256_storeu_pd((double *)(io + 0), v77);
            _mm256_storeu_pd((double *)(io + 32), v78);
            const __m256d v90 = _mm256_fmadd_pd(v20, v52, v76);
            const __m256d v91 = _mm256_fnmadd_pd(v20, v51, v75);
            _mm256_storeu_pd((double *)(io4 + S + 32), v88);
            const __m256d v84 = _mm256_fmadd_pd(v16, v47, v72);
            const __m256d v92 = _mm256_fnmadd_pd(v20, v52, v76);
            const __m256d v89 = _mm256_fmadd_pd(v20, v51, v75);
            const __m256d v73 = _mm256_fmsub_pd(v21, v60, v67);
            const __m256d v83 = _mm256_fnmadd_pd(v16, v48, v71);
            const __m256d v87 = _mm256_fnmadd_pd(v20, v49, v73);
            _mm256_storeu_pd((double *)(io4 + S + 0), v87);
            const __m256d v81 = _mm256_fmadd_pd(v16, v48, v71);
            _mm256_storeu_pd((double *)(io + S3 + 0), v91);
            _mm256_storeu_pd((double *)(io + S3 + 32), v92);
            const __m256d v86 = _mm256_fmadd_pd(v20, v50, v74);
            _mm256_storeu_pd((double *)(io4 + S3 + 0), v89);
            _mm256_storeu_pd((double *)(io4 + S3 + 32), v90);
            const __m256d v82 = _mm256_fnmadd_pd(v16, v47, v72);
            _mm256_storeu_pd((double *)(io4 + 2 * S + 0), v83);
            _mm256_storeu_pd((double *)(io4 + 2 * S + 32), v84);
            _mm256_storeu_pd((double *)(io + 2 * S + 32), v82);
            const __m256d v85 = _mm256_fmadd_pd(v20, v49, v73);
            _mm256_storeu_pd((double *)(io + 2 * S + 0), v81);
            _mm256_storeu_pd((double *)(io + S + 32), v86);
            _mm256_storeu_pd((double *)(io + S + 0), v85);
            io += 64; io4 += 64; tw += 288;
        }
        if (!--G) return;
        io += 7 * S; io4 += 7 * S; tw = t0;
    }
}
static inline __attribute__((always_inline)) void last(char *io, const char *tw, size_t S, int n)
{
    char *io4 = io + 4 * S;
    const size_t S3 = 3 * S;
#pragma GCC unroll 1
    for (; n; n--) {
        const __m256d v2 = _mm256_loadu_pd((const double *)(io + S + 0));
        const __m256d v14 = _mm256_loadu_pd((const double *)(io4 + S3 + 0));
        const __m256d v27 = _mm256_sub_pd(v2, v14);
        const __m256d v6 = _mm256_loadu_pd((const double *)(io + S3 + 0));
        const __m256d v10 = _mm256_loadu_pd((const double *)(io4 + S + 0));
        const __m256d v35 = _mm256_sub_pd(v6, v10);
        const __m256d v7 = _mm256_loadu_pd((const double *)(io + S3 + 32));
        const __m256d v11 = _mm256_loadu_pd((const double *)(io4 + S + 32));
        const __m256d v36 = _mm256_sub_pd(v7, v11);
        const __m256d v34 = _mm256_add_pd(v7, v11);
        const __m256d v9 = _mm256_loadu_pd((const double *)(io4 + 32));
        const __m256d v23 = _mm256_loadu_pd((const double *)(tw + 224));
        const __m256d v1 = _mm256_loadu_pd((const double *)(io + 32));
        const __m256d v63 = _mm256_fmadd_pd(v9, v23, v1);
        const __m256d v3 = _mm256_loadu_pd((const double *)(io + S + 32));
        const __m256d v15 = _mm256_loadu_pd((const double *)(io4 + S3 + 32));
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
        const __m256d v8 = _mm256_loadu_pd((const double *)(io4 + 0));
        const __m256d v0 = _mm256_loadu_pd((const double *)(io + 0));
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
        const __m256d v5 = _mm256_loadu_pd((const double *)(io + 2 * S + 32));
        const __m256d v13 = _mm256_loadu_pd((const double *)(io4 + 2 * S + 32));
        const __m256d v54 = _mm256_add_pd(v5, v13);
        const __m256d v44 = _mm256_fnmadd_pd(v18, v38, v30);
        const __m256d v49 = _mm256_add_pd(v43, v46);
        const __m256d v4 = _mm256_loadu_pd((const double *)(io + 2 * S + 0));
        const __m256d v12 = _mm256_loadu_pd((const double *)(io4 + 2 * S + 0));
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
        _mm256_storeu_pd((double *)(io + 2 * S + 32), v96);
        const __m256d v95 = UNLO(v80, v79);
        const __m256d v65 = _mm256_fnmadd_pd(K_two, v0, v62);
        const __m256d v82 = _mm256_fmadd_pd(v16, v47, v70);
        const __m256d v67 = _mm256_fmadd_pd(v21, v57, v62);
        const __m256d v68 = _mm256_fmadd_pd(v21, v58, v64);
        const __m256d v76 = _mm256_fmadd_pd(v16, v42, v68);
        const __m256d v75 = _mm256_fmadd_pd(v16, v41, v67);
        const __m256d v78 = _mm256_fnmadd_pd(v16, v42, v68);
        const __m256d v77 = _mm256_fnmadd_pd(v16, v41, v67);
        _mm256_storeu_pd((double *)(io + 2 * S + 0), v95);
        const __m256d v91 = UNLO(v76, v75);
        _mm256_storeu_pd((double *)(io + 0), v91);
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
        _mm256_storeu_pd((double *)(io + 32), v92);
        _mm256_storeu_pd((double *)(io4 + 0), v93);
        const __m256d v83 = _mm256_fmadd_pd(v20, v49, v71);
        _mm256_storeu_pd((double *)(io4 + 32), v94);
        const __m256d v84 = _mm256_fmadd_pd(v20, v50, v72);
        const __m256d v100 = UNHI(v84, v83);
        const __m256d v73 = _mm256_fnmsub_pd(v21, v60, v65);
        const __m256d v85 = _mm256_fnmadd_pd(v20, v49, v71);
        const __m256d v102 = UNHI(v86, v85);
        const __m256d v99 = UNLO(v84, v83);
        _mm256_storeu_pd((double *)(io + S + 0), v99);
        _mm256_storeu_pd((double *)(io + S + 32), v100);
        const __m256d v97 = UNLO(v82, v81);
        _mm256_storeu_pd((double *)(io4 + 2 * S + 0), v97);
        _mm256_storeu_pd((double *)(io4 + 2 * S + 32), v98);
        const __m256d v87 = _mm256_fmadd_pd(v20, v51, v73);
        const __m256d v88 = _mm256_fmadd_pd(v20, v52, v74);
        const __m256d v101 = UNLO(v86, v85);
        const __m256d v105 = UNLO(v88, v87);
        _mm256_storeu_pd((double *)(io4 + S3 + 0), v105);
        const __m256d v90 = _mm256_fnmadd_pd(v20, v52, v74);
        const __m256d v89 = _mm256_fnmadd_pd(v20, v51, v73);
        const __m256d v106 = UNHI(v88, v87);
        _mm256_storeu_pd((double *)(io4 + S3 + 32), v106);
        const __m256d v104 = UNHI(v90, v89);
        _mm256_storeu_pd((double *)(io4 + S + 0), v101);
        _mm256_storeu_pd((double *)(io4 + S + 32), v102);
        _mm256_storeu_pd((double *)(io + S3 + 32), v104);
        const __m256d v103 = UNLO(v90, v89);
        _mm256_storeu_pd((double *)(io + S3 + 0), v103);
        io += 64; io4 += 64; tw += 288;
    }
}
static inline __attribute__((always_inline)) void last_out(const char *in, char *out, const char *tw, size_t S)
{
    const char *in4 = in + 4 * S;
    char *out4 = out + 4 * S;
    const size_t S3 = 3 * S;
#pragma GCC unroll 1
    for (size_t i = S / 64; i; i--) {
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
        _mm256_storeu_pd((double *)(out + 2 * S + 32), v96);
        const __m256d v95 = UNLO(v80, v79);
        const __m256d v65 = _mm256_fnmadd_pd(K_two, v0, v62);
        const __m256d v82 = _mm256_fmadd_pd(v16, v47, v70);
        const __m256d v67 = _mm256_fmadd_pd(v21, v57, v62);
        const __m256d v68 = _mm256_fmadd_pd(v21, v58, v64);
        const __m256d v76 = _mm256_fmadd_pd(v16, v42, v68);
        const __m256d v75 = _mm256_fmadd_pd(v16, v41, v67);
        const __m256d v78 = _mm256_fnmadd_pd(v16, v42, v68);
        const __m256d v77 = _mm256_fnmadd_pd(v16, v41, v67);
        _mm256_storeu_pd((double *)(out + 2 * S + 0), v95);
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
        _mm256_storeu_pd((double *)(out + S + 0), v99);
        _mm256_storeu_pd((double *)(out + S + 32), v100);
        const __m256d v97 = UNLO(v82, v81);
        _mm256_storeu_pd((double *)(out4 + 2 * S + 0), v97);
        _mm256_storeu_pd((double *)(out4 + 2 * S + 32), v98);
        const __m256d v87 = _mm256_fmadd_pd(v20, v51, v73);
        const __m256d v88 = _mm256_fmadd_pd(v20, v52, v74);
        const __m256d v101 = UNLO(v86, v85);
        const __m256d v105 = UNLO(v88, v87);
        _mm256_storeu_pd((double *)(out4 + S3 + 0), v105);
        const __m256d v90 = _mm256_fnmadd_pd(v20, v52, v74);
        const __m256d v89 = _mm256_fnmadd_pd(v20, v51, v73);
        const __m256d v106 = UNHI(v88, v87);
        _mm256_storeu_pd((double *)(out4 + S3 + 32), v106);
        const __m256d v104 = UNHI(v90, v89);
        _mm256_storeu_pd((double *)(out4 + S + 0), v101);
        _mm256_storeu_pd((double *)(out4 + S + 32), v102);
        _mm256_storeu_pd((double *)(out + S3 + 32), v104);
        const __m256d v103 = UNLO(v90, v89);
        _mm256_storeu_pd((double *)(out + S3 + 0), v103);
        in += 64; in4 += 64; out += 64; out4 += 64; tw += 288;
    }
}

void zcp_whole_256_bwd_avx2(const char *in, char *W, char *out, const size_t *tab, int na, int nb, const char *tw)
{
    first(in, W, tab, 1024, 512, 128, na, nb);
    middle8(W, tw, 64, 8);
    if (W == out) last(W, tw + 288, 512, 8);
    else last_out(W, out, tw + 288, 512);
}
