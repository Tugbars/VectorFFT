/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix8_zcp_first4_bwd_avx2 - the first stage of ZCP, of radix 8, for a transform whose last
 * stage has radix 4.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   in is the caller's interleaved array, W the work plane. For each column of the array the
 *   backward DFT of its 8 elements, S apart, is taken; its results are one short run of the
 *   plane.
 *   One turn takes 4 columns, the signed digits of the last stage: those at in and up to 1 before
 *   it. *tab is the place of their runs, Q apart, in the plane. The first turn holds column 0,
 *   then come na turns of positive numbers and nb turns of negative ones, whose legs stand one
 *   row earlier; from turn to turn in moves by step.
 *   The work plane holds complex values in lines of 64 bytes: the real parts of 4 values, then
 *   their imaginary parts. All strides and distances are in bytes.
 *   The 4 values of a line are the elements 0, 2, 1, 3 of a group of 4, so the conversion from
 *   and to interleaved values takes only shuffles within the 16-byte lanes.
 *   The stages between the first and the last one serve both directions: the backward transform
 *   is the forward one with the real and the imaginary parts exchanged at both ends, and this
 *   kernel does the exchange at its end.
 *
 * Figures, one turn of the loop: 4 columns
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             56: 0 add/sub, 0 mul, 56 fused multiply-add, 0 sign flips
 *   shuffles               32
 *   loads / stores         0 / 16, and 32 broadcasts of 16 bytes
 *   values alive at once   14 at most, in the order written
 *   stack, GCC 16.2 -O3    8 stores, 10 reads (whole function, widest registers)
 *
 * Made by
 *   emit_zcp.exe --isa avx2 --kernel radix8_zcp_first4_bwd_avx2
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
#define SWAP(a) _mm256_castsi256_pd(_mm256_shuffle_epi32(_mm256_castpd_si256(a), 0x4E))
#define SHUF(a, b, imm)                                                                    \
    __extension__({                                                                        \
        __m256d r_;                                                                        \
        __asm__("vshufpd %3, %2, %1, %0" : "=x"(r_) : "x"(a), "x"(b), "i"(imm));         \
        r_;                                                                                \
    })
static const __m256d K_eighth_turn_1 = { 0.0, 0.0, -1.0, 1.0 };
static const __m256d K_eighth_turn_3 = { 0.0, 0.0, 1.0, -1.0 };
static const __m256d K_quarter_turn = { 1.0, 1.0, -1.0, 1.0 };
static const __m256d K_sqrt_half_1 = { 1.0, 1.0, 0.7071067811865476, 0.7071067811865476 };
static const __m256d K_sqrt_half_3 = { -1.0, 1.0, -0.7071067811865476, 0.7071067811865476 };
static const __m256d K_sum_difference = { 1.0, 1.0, -1.0, -1.0 };

void radix8_zcp_first4_bwd_avx2(const char *in, char *W, const size_t *tab, size_t S, size_t Q, size_t step, int na, int nb)
{
    const size_t S3 = 3 * S;
    const size_t Q3 = 3 * Q;
#pragma GCC unroll 1
    for (int n = 1; n > 0; n--) {
        const char *in4 = in + 4 * S;
        const char *in8 = in + 8 * S;
        char *run = W + *tab;
        const __m256d v67 = _mm256_broadcast_pd((const __m128d *)(in4 + S3 + 32));
        const __m256d v63 = _mm256_broadcast_pd((const __m128d *)(in + S3 + 32));
        const __m256d v71 = _mm256_fmadd_pd(v67, K_sum_difference, v63);
        const __m256d v7 = _mm256_broadcast_pd((const __m128d *)(in4 + S3 + 0));
        const __m256d v3 = _mm256_broadcast_pd((const __m128d *)(in + S3 + 0));
        const __m256d v11 = _mm256_fmadd_pd(v7, K_sum_difference, v3);
        const __m256d v4 = _mm256_broadcast_pd((const __m128d *)(in4 + 0));
        const __m256d v0 = _mm256_broadcast_pd((const __m128d *)(in + 0));
        const __m256d v8 = _mm256_fmadd_pd(v4, K_sum_difference, v0);
        const __m256d v5 = _mm256_broadcast_pd((const __m128d *)(in4 + S + 0));
        const __m256d v1 = _mm256_broadcast_pd((const __m128d *)(in + S + 0));
        const __m256d v10 = _mm256_fmadd_pd(v5, K_sum_difference, v1);
        const __m256d v66 = _mm256_broadcast_pd((const __m128d *)(in4 + 2 * S + 32));
        const __m256d v62 = _mm256_broadcast_pd((const __m128d *)(in + 2 * S + 32));
        const __m256d v69 = _mm256_fmadd_pd(v66, K_sum_difference, v62);
        const __m256d v6 = _mm256_broadcast_pd((const __m128d *)(in4 + 2 * S + 0));
        const __m256d v2 = _mm256_broadcast_pd((const __m128d *)(in + 2 * S + 0));
        const __m256d v9 = _mm256_fmadd_pd(v6, K_sum_difference, v2);
        const __m256d v65 = _mm256_broadcast_pd((const __m128d *)(in4 + S + 32));
        const __m256d v61 = _mm256_broadcast_pd((const __m128d *)(in + S + 32));
        const __m256d v70 = _mm256_fmadd_pd(v65, K_sum_difference, v61);
        const __m256d v75 = SHUF(v71, v71, 6);
        const __m256d v15 = SHUF(v11, v11, 6);
        const __m256d v16 = _mm256_fmadd_pd(v15, K_quarter_turn, v10);
        const __m256d v12 = SHUF(v9, v9, 6);
        const __m256d v35 = _mm256_broadcast_pd((const __m128d *)(in4 + S + 16));
        const __m256d v31 = _mm256_broadcast_pd((const __m128d *)(in + S + 16));
        const __m256d v40 = _mm256_fmadd_pd(v35, K_sum_difference, v31);
        const __m256d v72 = SHUF(v69, v69, 6);
        const __m256d v76 = _mm256_fmadd_pd(v75, K_quarter_turn, v70);
        const __m256d v77 = _mm256_fnmadd_pd(v75, K_quarter_turn, v70);
        const __m256d v78 = SHUF(v76, v76, 6);
        const __m256d v79 = _mm256_fmadd_pd(v78, K_eighth_turn_1, v76);
        const __m256d v18 = SHUF(v16, v16, 6);
        const __m256d v64 = _mm256_broadcast_pd((const __m128d *)(in4 + 32));
        const __m256d v60 = _mm256_broadcast_pd((const __m128d *)(in + 32));
        const __m256d v68 = _mm256_fmadd_pd(v64, K_sum_difference, v60);
        const __m256d v74 = _mm256_fnmadd_pd(v72, K_quarter_turn, v68);
        const __m256d v73 = _mm256_fmadd_pd(v72, K_quarter_turn, v68);
        const __m256d v19 = _mm256_fmadd_pd(v18, K_eighth_turn_1, v16);
        const __m256d v17 = _mm256_fnmadd_pd(v15, K_quarter_turn, v10);
        const __m256d v80 = _mm256_fmadd_pd(v79, K_sqrt_half_1, v73);
        const __m256d v22 = SWAP(v17);
        const __m256d v23 = _mm256_fmadd_pd(v17, K_eighth_turn_3, v22);
        const __m256d v82 = SWAP(v77);
        const __m256d v83 = _mm256_fmadd_pd(v77, K_eighth_turn_3, v82);
        const __m256d v81 = _mm256_fnmadd_pd(v79, K_sqrt_half_1, v73);
        const __m256d v85 = _mm256_fnmadd_pd(v83, K_sqrt_half_3, v74);
        const __m256d v36 = _mm256_broadcast_pd((const __m128d *)(in4 + 2 * S + 16));
        const __m256d v32 = _mm256_broadcast_pd((const __m128d *)(in + 2 * S + 16));
        const __m256d v39 = _mm256_fmadd_pd(v36, K_sum_difference, v32);
        const __m256d v13 = _mm256_fmadd_pd(v12, K_quarter_turn, v8);
        const __m256d v88 = UNLO(v81, v85);
        const __m256d v14 = _mm256_fnmadd_pd(v12, K_quarter_turn, v8);
        const __m256d v20 = _mm256_fmadd_pd(v19, K_sqrt_half_1, v13);
        const __m256d v89 = UNHI(v81, v85);
        const __m256d v21 = _mm256_fnmadd_pd(v19, K_sqrt_half_1, v13);
        const __m256d v25 = _mm256_fnmadd_pd(v23, K_sqrt_half_3, v14);
        _mm256_storeu_pd((double *)(run + 2 * Q + 96), v88);
        const __m256d v84 = _mm256_fmadd_pd(v83, K_sqrt_half_3, v74);
        const __m256d v37 = _mm256_broadcast_pd((const __m128d *)(in4 + S3 + 16));
        const __m256d v33 = _mm256_broadcast_pd((const __m128d *)(in + S3 + 16));
        const __m256d v41 = _mm256_fmadd_pd(v37, K_sum_difference, v33);
        const __m256d v45 = SHUF(v41, v41, 6);
        const __m256d v47 = _mm256_fnmadd_pd(v45, K_quarter_turn, v40);
        const __m256d v42 = SHUF(v39, v39, 6);
        const __m256d v46 = _mm256_fmadd_pd(v45, K_quarter_turn, v40);
        const __m256d v34 = _mm256_broadcast_pd((const __m128d *)(in4 + 16));
        const __m256d v30 = _mm256_broadcast_pd((const __m128d *)(in + 16));
        const __m256d v38 = _mm256_fmadd_pd(v34, K_sum_difference, v30);
        const __m256d v29 = UNHI(v21, v25);
        const __m256d v87 = UNHI(v80, v84);
        _mm256_storeu_pd((double *)(run + 2 * Q + 64), v89);
        const __m256d v28 = UNLO(v21, v25);
        _mm256_storeu_pd((double *)(run + 64), v29);
        const __m256d v97 = _mm256_broadcast_pd((const __m128d *)(in4 + S3 - 16));
        const __m256d v93 = _mm256_broadcast_pd((const __m128d *)(in + S3 - 16));
        const __m256d v101 = _mm256_fmadd_pd(v97, K_sum_difference, v93);
        const __m256d v52 = SWAP(v47);
        const __m256d v53 = _mm256_fmadd_pd(v47, K_eighth_turn_3, v52);
        const __m256d v48 = SHUF(v46, v46, 6);
        const __m256d v86 = UNLO(v80, v84);
        _mm256_storeu_pd((double *)(run + 96), v28);
        const __m256d v24 = _mm256_fmadd_pd(v23, K_sqrt_half_3, v14);
        const __m256d v95 = _mm256_broadcast_pd((const __m128d *)(in4 + S - 16));
        const __m256d v91 = _mm256_broadcast_pd((const __m128d *)(in + S - 16));
        const __m256d v100 = _mm256_fmadd_pd(v95, K_sum_difference, v91);
        _mm256_storeu_pd((double *)(run + 2 * Q + 0), v87);
        const __m256d v43 = _mm256_fmadd_pd(v42, K_quarter_turn, v38);
        const __m256d v26 = UNLO(v20, v24);
        const __m256d v44 = _mm256_fnmadd_pd(v42, K_quarter_turn, v38);
        const __m256d v49 = _mm256_fmadd_pd(v48, K_eighth_turn_1, v46);
        const __m256d v51 = _mm256_fnmadd_pd(v49, K_sqrt_half_1, v43);
        const __m256d v105 = SHUF(v101, v101, 6);
        const __m256d v27 = UNHI(v20, v24);
        const __m256d v106 = _mm256_fmadd_pd(v105, K_quarter_turn, v100);
        const __m256d v107 = _mm256_fnmadd_pd(v105, K_quarter_turn, v100);
        const __m256d v55 = _mm256_fnmadd_pd(v53, K_sqrt_half_3, v44);
        const __m256d v54 = _mm256_fmadd_pd(v53, K_sqrt_half_3, v44);
        const __m256d v112 = SWAP(v107);
        const __m256d v50 = _mm256_fmadd_pd(v49, K_sqrt_half_1, v43);
        const __m256d v113 = _mm256_fmadd_pd(v107, K_eighth_turn_3, v112);
        _mm256_storeu_pd((double *)(run + 2 * Q + 32), v86);
        const __m256d v96 = _mm256_broadcast_pd((const __m128d *)(in4 + 2 * S - 16));
        const __m256d v92 = _mm256_broadcast_pd((const __m128d *)(in + 2 * S - 16));
        const __m256d v99 = _mm256_fmadd_pd(v96, K_sum_difference, v92);
        const __m256d v102 = SHUF(v99, v99, 6);
        const __m256d v94 = _mm256_broadcast_pd((const __m128d *)(in4 - 16));
        const __m256d v90 = _mm256_broadcast_pd((const __m128d *)(in8 - 16));
        const __m256d v98 = _mm256_fmadd_pd(v94, K_sum_difference, v90);
        const __m256d v108 = SHUF(v106, v106, 6);
        const __m256d v56 = UNLO(v50, v54);
        const __m256d v59 = UNHI(v51, v55);
        const __m256d v104 = _mm256_fnmadd_pd(v102, K_quarter_turn, v98);
        const __m256d v109 = _mm256_fmadd_pd(v108, K_eighth_turn_1, v106);
        const __m256d v115 = _mm256_fnmadd_pd(v113, K_sqrt_half_3, v104);
        const __m256d v103 = _mm256_fmadd_pd(v102, K_quarter_turn, v98);
        const __m256d v58 = UNLO(v51, v55);
        _mm256_storeu_pd((double *)(run + Q + 64), v59);
        _mm256_storeu_pd((double *)(run + Q + 96), v58);
        _mm256_storeu_pd((double *)(run + 0), v27);
        const __m256d v111 = _mm256_fnmadd_pd(v109, K_sqrt_half_1, v103);
        const __m256d v119 = UNHI(v111, v115);
        _mm256_storeu_pd((double *)(run + 32), v26);
        const __m256d v118 = UNLO(v111, v115);
        _mm256_storeu_pd((double *)(run + Q3 + 96), v118);
        const __m256d v57 = UNHI(v50, v54);
        const __m256d v114 = _mm256_fmadd_pd(v113, K_sqrt_half_3, v104);
        _mm256_storeu_pd((double *)(run + Q3 + 64), v119);
        _mm256_storeu_pd((double *)(run + Q + 0), v57);
        _mm256_storeu_pd((double *)(run + Q + 32), v56);
        const __m256d v110 = _mm256_fmadd_pd(v109, K_sqrt_half_1, v103);
        const __m256d v116 = UNLO(v110, v114);
        const __m256d v117 = UNHI(v110, v114);
        _mm256_storeu_pd((double *)(run + Q3 + 32), v116);
        _mm256_storeu_pd((double *)(run + Q3 + 0), v117);
        in += step; tab++;
    }
#pragma GCC unroll 1
    for (int n = na; n > 0; n--) {
        const char *in4 = in + 4 * S;
        char *run = W + *tab;
        const __m256d v67 = _mm256_broadcast_pd((const __m128d *)(in4 + S3 + 32));
        const __m256d v63 = _mm256_broadcast_pd((const __m128d *)(in + S3 + 32));
        const __m256d v71 = _mm256_fmadd_pd(v67, K_sum_difference, v63);
        const __m256d v7 = _mm256_broadcast_pd((const __m128d *)(in4 + S3 + 0));
        const __m256d v3 = _mm256_broadcast_pd((const __m128d *)(in + S3 + 0));
        const __m256d v11 = _mm256_fmadd_pd(v7, K_sum_difference, v3);
        const __m256d v4 = _mm256_broadcast_pd((const __m128d *)(in4 + 0));
        const __m256d v0 = _mm256_broadcast_pd((const __m128d *)(in + 0));
        const __m256d v8 = _mm256_fmadd_pd(v4, K_sum_difference, v0);
        const __m256d v5 = _mm256_broadcast_pd((const __m128d *)(in4 + S + 0));
        const __m256d v1 = _mm256_broadcast_pd((const __m128d *)(in + S + 0));
        const __m256d v10 = _mm256_fmadd_pd(v5, K_sum_difference, v1);
        const __m256d v66 = _mm256_broadcast_pd((const __m128d *)(in4 + 2 * S + 32));
        const __m256d v62 = _mm256_broadcast_pd((const __m128d *)(in + 2 * S + 32));
        const __m256d v69 = _mm256_fmadd_pd(v66, K_sum_difference, v62);
        const __m256d v6 = _mm256_broadcast_pd((const __m128d *)(in4 + 2 * S + 0));
        const __m256d v2 = _mm256_broadcast_pd((const __m128d *)(in + 2 * S + 0));
        const __m256d v9 = _mm256_fmadd_pd(v6, K_sum_difference, v2);
        const __m256d v65 = _mm256_broadcast_pd((const __m128d *)(in4 + S + 32));
        const __m256d v61 = _mm256_broadcast_pd((const __m128d *)(in + S + 32));
        const __m256d v70 = _mm256_fmadd_pd(v65, K_sum_difference, v61);
        const __m256d v75 = SHUF(v71, v71, 6);
        const __m256d v15 = SHUF(v11, v11, 6);
        const __m256d v16 = _mm256_fmadd_pd(v15, K_quarter_turn, v10);
        const __m256d v12 = SHUF(v9, v9, 6);
        const __m256d v35 = _mm256_broadcast_pd((const __m128d *)(in4 + S + 16));
        const __m256d v31 = _mm256_broadcast_pd((const __m128d *)(in + S + 16));
        const __m256d v40 = _mm256_fmadd_pd(v35, K_sum_difference, v31);
        const __m256d v72 = SHUF(v69, v69, 6);
        const __m256d v76 = _mm256_fmadd_pd(v75, K_quarter_turn, v70);
        const __m256d v77 = _mm256_fnmadd_pd(v75, K_quarter_turn, v70);
        const __m256d v78 = SHUF(v76, v76, 6);
        const __m256d v79 = _mm256_fmadd_pd(v78, K_eighth_turn_1, v76);
        const __m256d v18 = SHUF(v16, v16, 6);
        const __m256d v64 = _mm256_broadcast_pd((const __m128d *)(in4 + 32));
        const __m256d v60 = _mm256_broadcast_pd((const __m128d *)(in + 32));
        const __m256d v68 = _mm256_fmadd_pd(v64, K_sum_difference, v60);
        const __m256d v74 = _mm256_fnmadd_pd(v72, K_quarter_turn, v68);
        const __m256d v73 = _mm256_fmadd_pd(v72, K_quarter_turn, v68);
        const __m256d v19 = _mm256_fmadd_pd(v18, K_eighth_turn_1, v16);
        const __m256d v17 = _mm256_fnmadd_pd(v15, K_quarter_turn, v10);
        const __m256d v80 = _mm256_fmadd_pd(v79, K_sqrt_half_1, v73);
        const __m256d v22 = SWAP(v17);
        const __m256d v23 = _mm256_fmadd_pd(v17, K_eighth_turn_3, v22);
        const __m256d v82 = SWAP(v77);
        const __m256d v83 = _mm256_fmadd_pd(v77, K_eighth_turn_3, v82);
        const __m256d v81 = _mm256_fnmadd_pd(v79, K_sqrt_half_1, v73);
        const __m256d v85 = _mm256_fnmadd_pd(v83, K_sqrt_half_3, v74);
        const __m256d v36 = _mm256_broadcast_pd((const __m128d *)(in4 + 2 * S + 16));
        const __m256d v32 = _mm256_broadcast_pd((const __m128d *)(in + 2 * S + 16));
        const __m256d v39 = _mm256_fmadd_pd(v36, K_sum_difference, v32);
        const __m256d v13 = _mm256_fmadd_pd(v12, K_quarter_turn, v8);
        const __m256d v88 = UNLO(v81, v85);
        const __m256d v14 = _mm256_fnmadd_pd(v12, K_quarter_turn, v8);
        const __m256d v20 = _mm256_fmadd_pd(v19, K_sqrt_half_1, v13);
        const __m256d v89 = UNHI(v81, v85);
        const __m256d v21 = _mm256_fnmadd_pd(v19, K_sqrt_half_1, v13);
        const __m256d v25 = _mm256_fnmadd_pd(v23, K_sqrt_half_3, v14);
        _mm256_storeu_pd((double *)(run + 2 * Q + 96), v88);
        const __m256d v84 = _mm256_fmadd_pd(v83, K_sqrt_half_3, v74);
        const __m256d v37 = _mm256_broadcast_pd((const __m128d *)(in4 + S3 + 16));
        const __m256d v33 = _mm256_broadcast_pd((const __m128d *)(in + S3 + 16));
        const __m256d v41 = _mm256_fmadd_pd(v37, K_sum_difference, v33);
        const __m256d v45 = SHUF(v41, v41, 6);
        const __m256d v47 = _mm256_fnmadd_pd(v45, K_quarter_turn, v40);
        const __m256d v42 = SHUF(v39, v39, 6);
        const __m256d v46 = _mm256_fmadd_pd(v45, K_quarter_turn, v40);
        const __m256d v34 = _mm256_broadcast_pd((const __m128d *)(in4 + 16));
        const __m256d v30 = _mm256_broadcast_pd((const __m128d *)(in + 16));
        const __m256d v38 = _mm256_fmadd_pd(v34, K_sum_difference, v30);
        const __m256d v29 = UNHI(v21, v25);
        const __m256d v87 = UNHI(v80, v84);
        _mm256_storeu_pd((double *)(run + 2 * Q + 64), v89);
        const __m256d v28 = UNLO(v21, v25);
        _mm256_storeu_pd((double *)(run + 64), v29);
        const __m256d v97 = _mm256_broadcast_pd((const __m128d *)(in4 + S3 - 16));
        const __m256d v93 = _mm256_broadcast_pd((const __m128d *)(in + S3 - 16));
        const __m256d v101 = _mm256_fmadd_pd(v97, K_sum_difference, v93);
        const __m256d v52 = SWAP(v47);
        const __m256d v53 = _mm256_fmadd_pd(v47, K_eighth_turn_3, v52);
        const __m256d v48 = SHUF(v46, v46, 6);
        const __m256d v86 = UNLO(v80, v84);
        _mm256_storeu_pd((double *)(run + 96), v28);
        const __m256d v24 = _mm256_fmadd_pd(v23, K_sqrt_half_3, v14);
        const __m256d v95 = _mm256_broadcast_pd((const __m128d *)(in4 + S - 16));
        const __m256d v91 = _mm256_broadcast_pd((const __m128d *)(in + S - 16));
        const __m256d v100 = _mm256_fmadd_pd(v95, K_sum_difference, v91);
        _mm256_storeu_pd((double *)(run + 2 * Q + 0), v87);
        const __m256d v43 = _mm256_fmadd_pd(v42, K_quarter_turn, v38);
        const __m256d v26 = UNLO(v20, v24);
        const __m256d v44 = _mm256_fnmadd_pd(v42, K_quarter_turn, v38);
        const __m256d v49 = _mm256_fmadd_pd(v48, K_eighth_turn_1, v46);
        const __m256d v51 = _mm256_fnmadd_pd(v49, K_sqrt_half_1, v43);
        const __m256d v105 = SHUF(v101, v101, 6);
        const __m256d v27 = UNHI(v20, v24);
        const __m256d v106 = _mm256_fmadd_pd(v105, K_quarter_turn, v100);
        const __m256d v107 = _mm256_fnmadd_pd(v105, K_quarter_turn, v100);
        const __m256d v55 = _mm256_fnmadd_pd(v53, K_sqrt_half_3, v44);
        const __m256d v54 = _mm256_fmadd_pd(v53, K_sqrt_half_3, v44);
        const __m256d v112 = SWAP(v107);
        const __m256d v50 = _mm256_fmadd_pd(v49, K_sqrt_half_1, v43);
        const __m256d v113 = _mm256_fmadd_pd(v107, K_eighth_turn_3, v112);
        _mm256_storeu_pd((double *)(run + 2 * Q + 32), v86);
        const __m256d v96 = _mm256_broadcast_pd((const __m128d *)(in4 + 2 * S - 16));
        const __m256d v92 = _mm256_broadcast_pd((const __m128d *)(in + 2 * S - 16));
        const __m256d v99 = _mm256_fmadd_pd(v96, K_sum_difference, v92);
        const __m256d v102 = SHUF(v99, v99, 6);
        const __m256d v94 = _mm256_broadcast_pd((const __m128d *)(in4 - 16));
        const __m256d v90 = _mm256_broadcast_pd((const __m128d *)(in - 16));
        const __m256d v98 = _mm256_fmadd_pd(v94, K_sum_difference, v90);
        const __m256d v108 = SHUF(v106, v106, 6);
        const __m256d v56 = UNLO(v50, v54);
        const __m256d v59 = UNHI(v51, v55);
        const __m256d v104 = _mm256_fnmadd_pd(v102, K_quarter_turn, v98);
        const __m256d v109 = _mm256_fmadd_pd(v108, K_eighth_turn_1, v106);
        const __m256d v115 = _mm256_fnmadd_pd(v113, K_sqrt_half_3, v104);
        const __m256d v103 = _mm256_fmadd_pd(v102, K_quarter_turn, v98);
        const __m256d v58 = UNLO(v51, v55);
        _mm256_storeu_pd((double *)(run + Q + 64), v59);
        _mm256_storeu_pd((double *)(run + Q + 96), v58);
        _mm256_storeu_pd((double *)(run + 0), v27);
        const __m256d v111 = _mm256_fnmadd_pd(v109, K_sqrt_half_1, v103);
        const __m256d v119 = UNHI(v111, v115);
        _mm256_storeu_pd((double *)(run + 32), v26);
        const __m256d v118 = UNLO(v111, v115);
        _mm256_storeu_pd((double *)(run + Q3 + 96), v118);
        const __m256d v57 = UNHI(v50, v54);
        const __m256d v114 = _mm256_fmadd_pd(v113, K_sqrt_half_3, v104);
        _mm256_storeu_pd((double *)(run + Q3 + 64), v119);
        _mm256_storeu_pd((double *)(run + Q + 0), v57);
        _mm256_storeu_pd((double *)(run + Q + 32), v56);
        const __m256d v110 = _mm256_fmadd_pd(v109, K_sqrt_half_1, v103);
        const __m256d v116 = UNLO(v110, v114);
        const __m256d v117 = UNHI(v110, v114);
        _mm256_storeu_pd((double *)(run + Q3 + 32), v116);
        _mm256_storeu_pd((double *)(run + Q3 + 0), v117);
        in += step; tab++;
    }
#pragma GCC unroll 1
    for (int n = nb; n > 0; n--) {
        const char *in4 = in + 4 * S;
        char *run = W + *tab;
        const __m256d v67 = _mm256_broadcast_pd((const __m128d *)(in4 + 2 * S + 32));
        const __m256d v63 = _mm256_broadcast_pd((const __m128d *)(in + 2 * S + 32));
        const __m256d v71 = _mm256_fmadd_pd(v67, K_sum_difference, v63);
        const __m256d v7 = _mm256_broadcast_pd((const __m128d *)(in4 + 2 * S + 0));
        const __m256d v3 = _mm256_broadcast_pd((const __m128d *)(in + 2 * S + 0));
        const __m256d v11 = _mm256_fmadd_pd(v7, K_sum_difference, v3);
        const __m256d v4 = _mm256_broadcast_pd((const __m128d *)(in + S3 + 0));
        const __m256d v0 = _mm256_broadcast_pd((const __m128d *)(in4 + S3 + 0));
        const __m256d v8 = _mm256_fmadd_pd(v4, K_sum_difference, v0);
        const __m256d v5 = _mm256_broadcast_pd((const __m128d *)(in4 + 0));
        const __m256d v1 = _mm256_broadcast_pd((const __m128d *)(in + 0));
        const __m256d v10 = _mm256_fmadd_pd(v5, K_sum_difference, v1);
        const __m256d v66 = _mm256_broadcast_pd((const __m128d *)(in4 + S + 32));
        const __m256d v62 = _mm256_broadcast_pd((const __m128d *)(in + S + 32));
        const __m256d v69 = _mm256_fmadd_pd(v66, K_sum_difference, v62);
        const __m256d v6 = _mm256_broadcast_pd((const __m128d *)(in4 + S + 0));
        const __m256d v2 = _mm256_broadcast_pd((const __m128d *)(in + S + 0));
        const __m256d v9 = _mm256_fmadd_pd(v6, K_sum_difference, v2);
        const __m256d v65 = _mm256_broadcast_pd((const __m128d *)(in4 + 32));
        const __m256d v61 = _mm256_broadcast_pd((const __m128d *)(in + 32));
        const __m256d v70 = _mm256_fmadd_pd(v65, K_sum_difference, v61);
        const __m256d v75 = SHUF(v71, v71, 6);
        const __m256d v15 = SHUF(v11, v11, 6);
        const __m256d v16 = _mm256_fmadd_pd(v15, K_quarter_turn, v10);
        const __m256d v12 = SHUF(v9, v9, 6);
        const __m256d v35 = _mm256_broadcast_pd((const __m128d *)(in4 + 16));
        const __m256d v31 = _mm256_broadcast_pd((const __m128d *)(in + 16));
        const __m256d v40 = _mm256_fmadd_pd(v35, K_sum_difference, v31);
        const __m256d v72 = SHUF(v69, v69, 6);
        const __m256d v76 = _mm256_fmadd_pd(v75, K_quarter_turn, v70);
        const __m256d v77 = _mm256_fnmadd_pd(v75, K_quarter_turn, v70);
        const __m256d v78 = SHUF(v76, v76, 6);
        const __m256d v79 = _mm256_fmadd_pd(v78, K_eighth_turn_1, v76);
        const __m256d v18 = SHUF(v16, v16, 6);
        const __m256d v64 = _mm256_broadcast_pd((const __m128d *)(in + S3 + 32));
        const __m256d v60 = _mm256_broadcast_pd((const __m128d *)(in4 + S3 + 32));
        const __m256d v68 = _mm256_fmadd_pd(v64, K_sum_difference, v60);
        const __m256d v74 = _mm256_fnmadd_pd(v72, K_quarter_turn, v68);
        const __m256d v73 = _mm256_fmadd_pd(v72, K_quarter_turn, v68);
        const __m256d v19 = _mm256_fmadd_pd(v18, K_eighth_turn_1, v16);
        const __m256d v17 = _mm256_fnmadd_pd(v15, K_quarter_turn, v10);
        const __m256d v80 = _mm256_fmadd_pd(v79, K_sqrt_half_1, v73);
        const __m256d v22 = SWAP(v17);
        const __m256d v23 = _mm256_fmadd_pd(v17, K_eighth_turn_3, v22);
        const __m256d v82 = SWAP(v77);
        const __m256d v83 = _mm256_fmadd_pd(v77, K_eighth_turn_3, v82);
        const __m256d v81 = _mm256_fnmadd_pd(v79, K_sqrt_half_1, v73);
        const __m256d v85 = _mm256_fnmadd_pd(v83, K_sqrt_half_3, v74);
        const __m256d v36 = _mm256_broadcast_pd((const __m128d *)(in4 + S + 16));
        const __m256d v32 = _mm256_broadcast_pd((const __m128d *)(in + S + 16));
        const __m256d v39 = _mm256_fmadd_pd(v36, K_sum_difference, v32);
        const __m256d v13 = _mm256_fmadd_pd(v12, K_quarter_turn, v8);
        const __m256d v88 = UNLO(v81, v85);
        const __m256d v14 = _mm256_fnmadd_pd(v12, K_quarter_turn, v8);
        const __m256d v20 = _mm256_fmadd_pd(v19, K_sqrt_half_1, v13);
        const __m256d v89 = UNHI(v81, v85);
        const __m256d v21 = _mm256_fnmadd_pd(v19, K_sqrt_half_1, v13);
        const __m256d v25 = _mm256_fnmadd_pd(v23, K_sqrt_half_3, v14);
        _mm256_storeu_pd((double *)(run + 2 * Q + 96), v88);
        const __m256d v84 = _mm256_fmadd_pd(v83, K_sqrt_half_3, v74);
        const __m256d v37 = _mm256_broadcast_pd((const __m128d *)(in4 + 2 * S + 16));
        const __m256d v33 = _mm256_broadcast_pd((const __m128d *)(in + 2 * S + 16));
        const __m256d v41 = _mm256_fmadd_pd(v37, K_sum_difference, v33);
        const __m256d v45 = SHUF(v41, v41, 6);
        const __m256d v47 = _mm256_fnmadd_pd(v45, K_quarter_turn, v40);
        const __m256d v42 = SHUF(v39, v39, 6);
        const __m256d v46 = _mm256_fmadd_pd(v45, K_quarter_turn, v40);
        const __m256d v34 = _mm256_broadcast_pd((const __m128d *)(in + S3 + 16));
        const __m256d v30 = _mm256_broadcast_pd((const __m128d *)(in4 + S3 + 16));
        const __m256d v38 = _mm256_fmadd_pd(v34, K_sum_difference, v30);
        const __m256d v29 = UNHI(v21, v25);
        const __m256d v87 = UNHI(v80, v84);
        _mm256_storeu_pd((double *)(run + 2 * Q + 64), v89);
        const __m256d v28 = UNLO(v21, v25);
        _mm256_storeu_pd((double *)(run + 64), v29);
        const __m256d v97 = _mm256_broadcast_pd((const __m128d *)(in4 + 2 * S - 16));
        const __m256d v93 = _mm256_broadcast_pd((const __m128d *)(in + 2 * S - 16));
        const __m256d v101 = _mm256_fmadd_pd(v97, K_sum_difference, v93);
        const __m256d v52 = SWAP(v47);
        const __m256d v53 = _mm256_fmadd_pd(v47, K_eighth_turn_3, v52);
        const __m256d v48 = SHUF(v46, v46, 6);
        const __m256d v86 = UNLO(v80, v84);
        _mm256_storeu_pd((double *)(run + 96), v28);
        const __m256d v24 = _mm256_fmadd_pd(v23, K_sqrt_half_3, v14);
        const __m256d v95 = _mm256_broadcast_pd((const __m128d *)(in4 - 16));
        const __m256d v91 = _mm256_broadcast_pd((const __m128d *)(in - 16));
        const __m256d v100 = _mm256_fmadd_pd(v95, K_sum_difference, v91);
        _mm256_storeu_pd((double *)(run + 2 * Q + 0), v87);
        const __m256d v43 = _mm256_fmadd_pd(v42, K_quarter_turn, v38);
        const __m256d v26 = UNLO(v20, v24);
        const __m256d v44 = _mm256_fnmadd_pd(v42, K_quarter_turn, v38);
        const __m256d v49 = _mm256_fmadd_pd(v48, K_eighth_turn_1, v46);
        const __m256d v51 = _mm256_fnmadd_pd(v49, K_sqrt_half_1, v43);
        const __m256d v105 = SHUF(v101, v101, 6);
        const __m256d v27 = UNHI(v20, v24);
        const __m256d v106 = _mm256_fmadd_pd(v105, K_quarter_turn, v100);
        const __m256d v107 = _mm256_fnmadd_pd(v105, K_quarter_turn, v100);
        const __m256d v55 = _mm256_fnmadd_pd(v53, K_sqrt_half_3, v44);
        const __m256d v54 = _mm256_fmadd_pd(v53, K_sqrt_half_3, v44);
        const __m256d v112 = SWAP(v107);
        const __m256d v50 = _mm256_fmadd_pd(v49, K_sqrt_half_1, v43);
        const __m256d v113 = _mm256_fmadd_pd(v107, K_eighth_turn_3, v112);
        _mm256_storeu_pd((double *)(run + 2 * Q + 32), v86);
        const __m256d v96 = _mm256_broadcast_pd((const __m128d *)(in4 + S - 16));
        const __m256d v92 = _mm256_broadcast_pd((const __m128d *)(in + S - 16));
        const __m256d v99 = _mm256_fmadd_pd(v96, K_sum_difference, v92);
        const __m256d v102 = SHUF(v99, v99, 6);
        const __m256d v94 = _mm256_broadcast_pd((const __m128d *)(in + S3 - 16));
        const __m256d v90 = _mm256_broadcast_pd((const __m128d *)(in4 + S3 - 16));
        const __m256d v98 = _mm256_fmadd_pd(v94, K_sum_difference, v90);
        const __m256d v108 = SHUF(v106, v106, 6);
        const __m256d v56 = UNLO(v50, v54);
        const __m256d v59 = UNHI(v51, v55);
        const __m256d v104 = _mm256_fnmadd_pd(v102, K_quarter_turn, v98);
        const __m256d v109 = _mm256_fmadd_pd(v108, K_eighth_turn_1, v106);
        const __m256d v115 = _mm256_fnmadd_pd(v113, K_sqrt_half_3, v104);
        const __m256d v103 = _mm256_fmadd_pd(v102, K_quarter_turn, v98);
        const __m256d v58 = UNLO(v51, v55);
        _mm256_storeu_pd((double *)(run + Q + 64), v59);
        _mm256_storeu_pd((double *)(run + Q + 96), v58);
        _mm256_storeu_pd((double *)(run + 0), v27);
        const __m256d v111 = _mm256_fnmadd_pd(v109, K_sqrt_half_1, v103);
        const __m256d v119 = UNHI(v111, v115);
        _mm256_storeu_pd((double *)(run + 32), v26);
        const __m256d v118 = UNLO(v111, v115);
        _mm256_storeu_pd((double *)(run + Q3 + 96), v118);
        const __m256d v57 = UNHI(v50, v54);
        const __m256d v114 = _mm256_fmadd_pd(v113, K_sqrt_half_3, v104);
        _mm256_storeu_pd((double *)(run + Q3 + 64), v119);
        _mm256_storeu_pd((double *)(run + Q + 0), v57);
        _mm256_storeu_pd((double *)(run + Q + 32), v56);
        const __m256d v110 = _mm256_fmadd_pd(v109, K_sqrt_half_1, v103);
        const __m256d v116 = UNLO(v110, v114);
        const __m256d v117 = UNHI(v110, v114);
        _mm256_storeu_pd((double *)(run + Q3 + 32), v116);
        _mm256_storeu_pd((double *)(run + Q3 + 0), v117);
        in += step; tab++;
    }
}
