/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix8_zcp_first8_bwd_avx512 - the first stage of ZCP, of radix 8, for a transform whose last
 * stage has radix 8.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   in is the caller's interleaved array, W the work plane. For each column of the array the
 *   backward DFT of its 8 elements, S apart, is taken; its results are one short run of the
 *   plane.
 *   One turn takes 8 columns, the signed digits of the last stage: those at in and up to 3 before
 *   it. *tab is the place of their runs, Q apart, in the plane. The first turn holds column 0,
 *   then come na turns of positive numbers and nb turns of negative ones, whose legs stand one
 *   row earlier; from turn to turn in moves by step.
 *   The work plane holds complex values in lines of 128 bytes: the real parts of 8 values, then
 *   their imaginary parts. All strides and distances are in bytes.
 *   The 8 values of a line are the elements 0, 4, 1, 5, 2, 6, 3, 7 of a group of 8, so the
 *   conversion from and to interleaved values takes only shuffles within the 16-byte lanes.
 *   The stages between the first and the last one serve both directions: the backward transform
 *   is the forward one with the real and the imaginary parts exchanged at both ends, and this
 *   kernel does the exchange at its end.
 *
 * Figures, one turn of the loop: 8 columns
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             52: 28 add/sub, 0 mul, 24 fused multiply-add, 0 sign flips
 *   shuffles               58
 *   loads / stores         16 / 16
 *   values alive at once   14 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_zcp.exe --isa avx512 --kernel radix8_zcp_first8_bwd_avx512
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
#define SWAP(a) _mm512_permute_pd(a, 0x55)
#define LANES_LOW(a, b) _mm512_shuffle_f64x2(a, b, 0x44)
#define LANES_HIGH(a, b) _mm512_shuffle_f64x2(a, b, 0xEE)
#define LANES_EVEN(a, b) _mm512_shuffle_f64x2(a, b, 0x88)
#define LANES_ODD(a, b) _mm512_shuffle_f64x2(a, b, 0xDD)
/* 4 values of a cyclic array: the 3 at last, which are its last ones, and its first one */
static inline __attribute__((always_inline)) __m512d wrapped_3(const char *last, const char *start)
{
    const __m512d two = _mm512_castpd256_pd512(_mm256_loadu_pd((const double *)last));
    const __m512d three = _mm512_insertf64x2(two, _mm_loadu_pd((const double *)(last + 32)), 2);
    return _mm512_insertf64x2(three, _mm_loadu_pd((const double *)start), 3);
}
static const __m512d K_quarter_turn = { -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0 };
static const __m512d K_sqrt_half = { 0.7071067811865476, 0.7071067811865476, 0.7071067811865476, 0.7071067811865476, 0.7071067811865476, 0.7071067811865476, 0.7071067811865476, 0.7071067811865476 };

void radix8_zcp_first8_bwd_avx512(const char *in, char *W, const size_t *tab, size_t S, size_t Q, size_t step, int na, int nb)
{
    const size_t S3 = 3 * S;
    const size_t Q3 = 3 * Q;
    __m512d c_quarter_turn = K_quarter_turn; __asm__("" : "+v"(c_quarter_turn));
    __m512d c_sqrt_half = K_sqrt_half; __asm__("" : "+v"(c_sqrt_half));
#pragma GCC unroll 1
    for (int n = 1; n > 0; n--) {
        const char *in4 = in + 4 * S;
        const char *in8 = in + 8 * S;
        char *run = W + *tab;
        char *run4 = run + 4 * Q;
        const __m512d v0 = wrapped_3(in8 - 48, in + 0);
        const __m512d v4 = _mm512_loadu_pd((const double *)(in4 - 48));
        const __m512d v8 = _mm512_add_pd(v0, v4);
        const __m512d v9 = _mm512_sub_pd(v0, v4);
        const __m512d v2 = _mm512_loadu_pd((const double *)(in + 2 * S - 48));
        const __m512d v6 = _mm512_loadu_pd((const double *)(in4 + 2 * S - 48));
        const __m512d v10 = _mm512_add_pd(v2, v6);
        const __m512d v11 = _mm512_sub_pd(v2, v6);
        const __m512d v1 = _mm512_loadu_pd((const double *)(in + S - 48));
        const __m512d v5 = _mm512_loadu_pd((const double *)(in4 + S - 48));
        const __m512d v12 = _mm512_add_pd(v1, v5);
        const __m512d v13 = _mm512_sub_pd(v1, v5);
        const __m512d v3 = _mm512_loadu_pd((const double *)(in + S3 - 48));
        const __m512d v7 = _mm512_loadu_pd((const double *)(in4 + S3 - 48));
        const __m512d v14 = _mm512_add_pd(v3, v7);
        const __m512d v15 = _mm512_sub_pd(v3, v7);
        const __m512d v16 = _mm512_add_pd(v8, v10);
        const __m512d v17 = _mm512_sub_pd(v8, v10);
        const __m512d v18 = _mm512_add_pd(v12, v14);
        const __m512d v19 = _mm512_sub_pd(v12, v14);
        const __m512d v20 = SWAP(v11);
        const __m512d v21 = _mm512_fmadd_pd(v20, c_quarter_turn, v9);
        const __m512d v22 = _mm512_fnmadd_pd(v20, c_quarter_turn, v9);
        const __m512d v23 = SWAP(v15);
        const __m512d v24 = _mm512_fmadd_pd(v23, c_quarter_turn, v13);
        const __m512d v25 = _mm512_fnmadd_pd(v23, c_quarter_turn, v13);
        const __m512d v26 = _mm512_add_pd(v16, v18);
        const __m512d v27 = _mm512_sub_pd(v16, v18);
        const __m512d v28 = SWAP(v19);
        const __m512d v29 = _mm512_fmadd_pd(v28, c_quarter_turn, v17);
        const __m512d v30 = _mm512_fnmadd_pd(v28, c_quarter_turn, v17);
        const __m512d v31 = SWAP(v24);
        const __m512d v32 = _mm512_fmadd_pd(v31, c_quarter_turn, v24);
        const __m512d v33 = _mm512_fmadd_pd(v32, c_sqrt_half, v21);
        const __m512d v34 = _mm512_fnmadd_pd(v32, c_sqrt_half, v21);
        const __m512d v35 = SWAP(v25);
        const __m512d v36 = _mm512_fnmadd_pd(v35, c_quarter_turn, v25);
        const __m512d v37 = _mm512_fnmadd_pd(v36, c_sqrt_half, v22);
        const __m512d v38 = _mm512_fmadd_pd(v36, c_sqrt_half, v22);
        const __m512d v39 = UNLO(v26, v27);
        const __m512d v40 = UNLO(v33, v34);
        const __m512d v41 = UNLO(v29, v30);
        const __m512d v42 = UNLO(v37, v38);
        const __m512d v43 = LANES_LOW(v39, v40);
        const __m512d v44 = LANES_LOW(v41, v42);
        const __m512d v45 = LANES_HIGH(v39, v40);
        const __m512d v46 = LANES_HIGH(v41, v42);
        const __m512d v47 = LANES_EVEN(v43, v44);
        _mm512_storeu_pd((double *)(run4 + Q + 64), v47);
        const __m512d v48 = LANES_ODD(v43, v44);
        _mm512_storeu_pd((double *)(run4 + 2 * Q + 64), v48);
        const __m512d v49 = LANES_EVEN(v45, v46);
        _mm512_storeu_pd((double *)(run4 + Q3 + 64), v49);
        const __m512d v50 = LANES_ODD(v45, v46);
        _mm512_storeu_pd((double *)(run + 64), v50);
        const __m512d v51 = UNHI(v26, v27);
        const __m512d v52 = UNHI(v33, v34);
        const __m512d v53 = UNHI(v29, v30);
        const __m512d v54 = UNHI(v37, v38);
        const __m512d v55 = LANES_LOW(v51, v52);
        const __m512d v56 = LANES_LOW(v53, v54);
        const __m512d v57 = LANES_HIGH(v51, v52);
        const __m512d v58 = LANES_HIGH(v53, v54);
        const __m512d v59 = LANES_EVEN(v55, v56);
        _mm512_storeu_pd((double *)(run4 + Q + 0), v59);
        const __m512d v60 = LANES_ODD(v55, v56);
        _mm512_storeu_pd((double *)(run4 + 2 * Q + 0), v60);
        const __m512d v61 = LANES_EVEN(v57, v58);
        _mm512_storeu_pd((double *)(run4 + Q3 + 0), v61);
        const __m512d v62 = LANES_ODD(v57, v58);
        _mm512_storeu_pd((double *)(run + 0), v62);
        const __m512d v63 = _mm512_loadu_pd((const double *)(in + 16));
        const __m512d v67 = _mm512_loadu_pd((const double *)(in4 + 16));
        const __m512d v71 = _mm512_add_pd(v63, v67);
        const __m512d v72 = _mm512_sub_pd(v63, v67);
        const __m512d v65 = _mm512_loadu_pd((const double *)(in + 2 * S + 16));
        const __m512d v69 = _mm512_loadu_pd((const double *)(in4 + 2 * S + 16));
        const __m512d v73 = _mm512_add_pd(v65, v69);
        const __m512d v74 = _mm512_sub_pd(v65, v69);
        const __m512d v64 = _mm512_loadu_pd((const double *)(in + S + 16));
        const __m512d v68 = _mm512_loadu_pd((const double *)(in4 + S + 16));
        const __m512d v75 = _mm512_add_pd(v64, v68);
        const __m512d v76 = _mm512_sub_pd(v64, v68);
        const __m512d v66 = _mm512_loadu_pd((const double *)(in + S3 + 16));
        const __m512d v70 = _mm512_loadu_pd((const double *)(in4 + S3 + 16));
        const __m512d v77 = _mm512_add_pd(v66, v70);
        const __m512d v78 = _mm512_sub_pd(v66, v70);
        const __m512d v79 = _mm512_add_pd(v71, v73);
        const __m512d v80 = _mm512_sub_pd(v71, v73);
        const __m512d v81 = _mm512_add_pd(v75, v77);
        const __m512d v82 = _mm512_sub_pd(v75, v77);
        const __m512d v83 = SWAP(v74);
        const __m512d v84 = _mm512_fmadd_pd(v83, c_quarter_turn, v72);
        const __m512d v85 = _mm512_fnmadd_pd(v83, c_quarter_turn, v72);
        const __m512d v86 = SWAP(v78);
        const __m512d v87 = _mm512_fmadd_pd(v86, c_quarter_turn, v76);
        const __m512d v88 = _mm512_fnmadd_pd(v86, c_quarter_turn, v76);
        const __m512d v89 = _mm512_add_pd(v79, v81);
        const __m512d v90 = _mm512_sub_pd(v79, v81);
        const __m512d v91 = SWAP(v82);
        const __m512d v92 = _mm512_fmadd_pd(v91, c_quarter_turn, v80);
        const __m512d v93 = _mm512_fnmadd_pd(v91, c_quarter_turn, v80);
        const __m512d v94 = SWAP(v87);
        const __m512d v95 = _mm512_fmadd_pd(v94, c_quarter_turn, v87);
        const __m512d v96 = _mm512_fmadd_pd(v95, c_sqrt_half, v84);
        const __m512d v97 = _mm512_fnmadd_pd(v95, c_sqrt_half, v84);
        const __m512d v98 = SWAP(v88);
        const __m512d v99 = _mm512_fnmadd_pd(v98, c_quarter_turn, v88);
        const __m512d v100 = _mm512_fnmadd_pd(v99, c_sqrt_half, v85);
        const __m512d v101 = _mm512_fmadd_pd(v99, c_sqrt_half, v85);
        const __m512d v102 = UNLO(v89, v90);
        const __m512d v103 = UNLO(v96, v97);
        const __m512d v104 = UNLO(v92, v93);
        const __m512d v105 = UNLO(v100, v101);
        const __m512d v106 = LANES_LOW(v102, v103);
        const __m512d v107 = LANES_LOW(v104, v105);
        const __m512d v108 = LANES_HIGH(v102, v103);
        const __m512d v109 = LANES_HIGH(v104, v105);
        const __m512d v110 = LANES_EVEN(v106, v107);
        _mm512_storeu_pd((double *)(run + Q + 64), v110);
        const __m512d v111 = LANES_ODD(v106, v107);
        _mm512_storeu_pd((double *)(run + 2 * Q + 64), v111);
        const __m512d v112 = LANES_EVEN(v108, v109);
        _mm512_storeu_pd((double *)(run + Q3 + 64), v112);
        const __m512d v113 = LANES_ODD(v108, v109);
        _mm512_storeu_pd((double *)(run4 + 64), v113);
        const __m512d v114 = UNHI(v89, v90);
        const __m512d v115 = UNHI(v96, v97);
        const __m512d v116 = UNHI(v92, v93);
        const __m512d v117 = UNHI(v100, v101);
        const __m512d v118 = LANES_LOW(v114, v115);
        const __m512d v119 = LANES_LOW(v116, v117);
        const __m512d v120 = LANES_HIGH(v114, v115);
        const __m512d v121 = LANES_HIGH(v116, v117);
        const __m512d v122 = LANES_EVEN(v118, v119);
        _mm512_storeu_pd((double *)(run + Q + 0), v122);
        const __m512d v123 = LANES_ODD(v118, v119);
        _mm512_storeu_pd((double *)(run + 2 * Q + 0), v123);
        const __m512d v124 = LANES_EVEN(v120, v121);
        _mm512_storeu_pd((double *)(run + Q3 + 0), v124);
        const __m512d v125 = LANES_ODD(v120, v121);
        _mm512_storeu_pd((double *)(run4 + 0), v125);
        in += step; tab++;
    }
#pragma GCC unroll 1
    for (int n = na; n > 0; n--) {
        const char *in4 = in + 4 * S;
        char *run = W + *tab;
        char *run4 = run + 4 * Q;
        const __m512d v0 = _mm512_loadu_pd((const double *)(in - 48));
        const __m512d v4 = _mm512_loadu_pd((const double *)(in4 - 48));
        const __m512d v8 = _mm512_add_pd(v0, v4);
        const __m512d v9 = _mm512_sub_pd(v0, v4);
        const __m512d v2 = _mm512_loadu_pd((const double *)(in + 2 * S - 48));
        const __m512d v6 = _mm512_loadu_pd((const double *)(in4 + 2 * S - 48));
        const __m512d v10 = _mm512_add_pd(v2, v6);
        const __m512d v11 = _mm512_sub_pd(v2, v6);
        const __m512d v1 = _mm512_loadu_pd((const double *)(in + S - 48));
        const __m512d v5 = _mm512_loadu_pd((const double *)(in4 + S - 48));
        const __m512d v12 = _mm512_add_pd(v1, v5);
        const __m512d v13 = _mm512_sub_pd(v1, v5);
        const __m512d v3 = _mm512_loadu_pd((const double *)(in + S3 - 48));
        const __m512d v7 = _mm512_loadu_pd((const double *)(in4 + S3 - 48));
        const __m512d v14 = _mm512_add_pd(v3, v7);
        const __m512d v15 = _mm512_sub_pd(v3, v7);
        const __m512d v16 = _mm512_add_pd(v8, v10);
        const __m512d v17 = _mm512_sub_pd(v8, v10);
        const __m512d v18 = _mm512_add_pd(v12, v14);
        const __m512d v19 = _mm512_sub_pd(v12, v14);
        const __m512d v20 = SWAP(v11);
        const __m512d v21 = _mm512_fmadd_pd(v20, c_quarter_turn, v9);
        const __m512d v22 = _mm512_fnmadd_pd(v20, c_quarter_turn, v9);
        const __m512d v23 = SWAP(v15);
        const __m512d v24 = _mm512_fmadd_pd(v23, c_quarter_turn, v13);
        const __m512d v25 = _mm512_fnmadd_pd(v23, c_quarter_turn, v13);
        const __m512d v26 = _mm512_add_pd(v16, v18);
        const __m512d v27 = _mm512_sub_pd(v16, v18);
        const __m512d v28 = SWAP(v19);
        const __m512d v29 = _mm512_fmadd_pd(v28, c_quarter_turn, v17);
        const __m512d v30 = _mm512_fnmadd_pd(v28, c_quarter_turn, v17);
        const __m512d v31 = SWAP(v24);
        const __m512d v32 = _mm512_fmadd_pd(v31, c_quarter_turn, v24);
        const __m512d v33 = _mm512_fmadd_pd(v32, c_sqrt_half, v21);
        const __m512d v34 = _mm512_fnmadd_pd(v32, c_sqrt_half, v21);
        const __m512d v35 = SWAP(v25);
        const __m512d v36 = _mm512_fnmadd_pd(v35, c_quarter_turn, v25);
        const __m512d v37 = _mm512_fnmadd_pd(v36, c_sqrt_half, v22);
        const __m512d v38 = _mm512_fmadd_pd(v36, c_sqrt_half, v22);
        const __m512d v39 = UNLO(v26, v27);
        const __m512d v40 = UNLO(v33, v34);
        const __m512d v41 = UNLO(v29, v30);
        const __m512d v42 = UNLO(v37, v38);
        const __m512d v43 = LANES_LOW(v39, v40);
        const __m512d v44 = LANES_LOW(v41, v42);
        const __m512d v45 = LANES_HIGH(v39, v40);
        const __m512d v46 = LANES_HIGH(v41, v42);
        const __m512d v47 = LANES_EVEN(v43, v44);
        _mm512_storeu_pd((double *)(run4 + Q + 64), v47);
        const __m512d v48 = LANES_ODD(v43, v44);
        _mm512_storeu_pd((double *)(run4 + 2 * Q + 64), v48);
        const __m512d v49 = LANES_EVEN(v45, v46);
        _mm512_storeu_pd((double *)(run4 + Q3 + 64), v49);
        const __m512d v50 = LANES_ODD(v45, v46);
        _mm512_storeu_pd((double *)(run + 64), v50);
        const __m512d v51 = UNHI(v26, v27);
        const __m512d v52 = UNHI(v33, v34);
        const __m512d v53 = UNHI(v29, v30);
        const __m512d v54 = UNHI(v37, v38);
        const __m512d v55 = LANES_LOW(v51, v52);
        const __m512d v56 = LANES_LOW(v53, v54);
        const __m512d v57 = LANES_HIGH(v51, v52);
        const __m512d v58 = LANES_HIGH(v53, v54);
        const __m512d v59 = LANES_EVEN(v55, v56);
        _mm512_storeu_pd((double *)(run4 + Q + 0), v59);
        const __m512d v60 = LANES_ODD(v55, v56);
        _mm512_storeu_pd((double *)(run4 + 2 * Q + 0), v60);
        const __m512d v61 = LANES_EVEN(v57, v58);
        _mm512_storeu_pd((double *)(run4 + Q3 + 0), v61);
        const __m512d v62 = LANES_ODD(v57, v58);
        _mm512_storeu_pd((double *)(run + 0), v62);
        const __m512d v63 = _mm512_loadu_pd((const double *)(in + 16));
        const __m512d v67 = _mm512_loadu_pd((const double *)(in4 + 16));
        const __m512d v71 = _mm512_add_pd(v63, v67);
        const __m512d v72 = _mm512_sub_pd(v63, v67);
        const __m512d v65 = _mm512_loadu_pd((const double *)(in + 2 * S + 16));
        const __m512d v69 = _mm512_loadu_pd((const double *)(in4 + 2 * S + 16));
        const __m512d v73 = _mm512_add_pd(v65, v69);
        const __m512d v74 = _mm512_sub_pd(v65, v69);
        const __m512d v64 = _mm512_loadu_pd((const double *)(in + S + 16));
        const __m512d v68 = _mm512_loadu_pd((const double *)(in4 + S + 16));
        const __m512d v75 = _mm512_add_pd(v64, v68);
        const __m512d v76 = _mm512_sub_pd(v64, v68);
        const __m512d v66 = _mm512_loadu_pd((const double *)(in + S3 + 16));
        const __m512d v70 = _mm512_loadu_pd((const double *)(in4 + S3 + 16));
        const __m512d v77 = _mm512_add_pd(v66, v70);
        const __m512d v78 = _mm512_sub_pd(v66, v70);
        const __m512d v79 = _mm512_add_pd(v71, v73);
        const __m512d v80 = _mm512_sub_pd(v71, v73);
        const __m512d v81 = _mm512_add_pd(v75, v77);
        const __m512d v82 = _mm512_sub_pd(v75, v77);
        const __m512d v83 = SWAP(v74);
        const __m512d v84 = _mm512_fmadd_pd(v83, c_quarter_turn, v72);
        const __m512d v85 = _mm512_fnmadd_pd(v83, c_quarter_turn, v72);
        const __m512d v86 = SWAP(v78);
        const __m512d v87 = _mm512_fmadd_pd(v86, c_quarter_turn, v76);
        const __m512d v88 = _mm512_fnmadd_pd(v86, c_quarter_turn, v76);
        const __m512d v89 = _mm512_add_pd(v79, v81);
        const __m512d v90 = _mm512_sub_pd(v79, v81);
        const __m512d v91 = SWAP(v82);
        const __m512d v92 = _mm512_fmadd_pd(v91, c_quarter_turn, v80);
        const __m512d v93 = _mm512_fnmadd_pd(v91, c_quarter_turn, v80);
        const __m512d v94 = SWAP(v87);
        const __m512d v95 = _mm512_fmadd_pd(v94, c_quarter_turn, v87);
        const __m512d v96 = _mm512_fmadd_pd(v95, c_sqrt_half, v84);
        const __m512d v97 = _mm512_fnmadd_pd(v95, c_sqrt_half, v84);
        const __m512d v98 = SWAP(v88);
        const __m512d v99 = _mm512_fnmadd_pd(v98, c_quarter_turn, v88);
        const __m512d v100 = _mm512_fnmadd_pd(v99, c_sqrt_half, v85);
        const __m512d v101 = _mm512_fmadd_pd(v99, c_sqrt_half, v85);
        const __m512d v102 = UNLO(v89, v90);
        const __m512d v103 = UNLO(v96, v97);
        const __m512d v104 = UNLO(v92, v93);
        const __m512d v105 = UNLO(v100, v101);
        const __m512d v106 = LANES_LOW(v102, v103);
        const __m512d v107 = LANES_LOW(v104, v105);
        const __m512d v108 = LANES_HIGH(v102, v103);
        const __m512d v109 = LANES_HIGH(v104, v105);
        const __m512d v110 = LANES_EVEN(v106, v107);
        _mm512_storeu_pd((double *)(run + Q + 64), v110);
        const __m512d v111 = LANES_ODD(v106, v107);
        _mm512_storeu_pd((double *)(run + 2 * Q + 64), v111);
        const __m512d v112 = LANES_EVEN(v108, v109);
        _mm512_storeu_pd((double *)(run + Q3 + 64), v112);
        const __m512d v113 = LANES_ODD(v108, v109);
        _mm512_storeu_pd((double *)(run4 + 64), v113);
        const __m512d v114 = UNHI(v89, v90);
        const __m512d v115 = UNHI(v96, v97);
        const __m512d v116 = UNHI(v92, v93);
        const __m512d v117 = UNHI(v100, v101);
        const __m512d v118 = LANES_LOW(v114, v115);
        const __m512d v119 = LANES_LOW(v116, v117);
        const __m512d v120 = LANES_HIGH(v114, v115);
        const __m512d v121 = LANES_HIGH(v116, v117);
        const __m512d v122 = LANES_EVEN(v118, v119);
        _mm512_storeu_pd((double *)(run + Q + 0), v122);
        const __m512d v123 = LANES_ODD(v118, v119);
        _mm512_storeu_pd((double *)(run + 2 * Q + 0), v123);
        const __m512d v124 = LANES_EVEN(v120, v121);
        _mm512_storeu_pd((double *)(run + Q3 + 0), v124);
        const __m512d v125 = LANES_ODD(v120, v121);
        _mm512_storeu_pd((double *)(run4 + 0), v125);
        in += step; tab++;
    }
#pragma GCC unroll 1
    for (int n = nb; n > 0; n--) {
        const char *in4 = in + 4 * S;
        char *run = W + *tab;
        char *run4 = run + 4 * Q;
        const __m512d v0 = _mm512_loadu_pd((const double *)(in4 + S3 - 48));
        const __m512d v4 = _mm512_loadu_pd((const double *)(in + S3 - 48));
        const __m512d v8 = _mm512_add_pd(v0, v4);
        const __m512d v9 = _mm512_sub_pd(v0, v4);
        const __m512d v2 = _mm512_loadu_pd((const double *)(in + S - 48));
        const __m512d v6 = _mm512_loadu_pd((const double *)(in4 + S - 48));
        const __m512d v10 = _mm512_add_pd(v2, v6);
        const __m512d v11 = _mm512_sub_pd(v2, v6);
        const __m512d v1 = _mm512_loadu_pd((const double *)(in - 48));
        const __m512d v5 = _mm512_loadu_pd((const double *)(in4 - 48));
        const __m512d v12 = _mm512_add_pd(v1, v5);
        const __m512d v13 = _mm512_sub_pd(v1, v5);
        const __m512d v3 = _mm512_loadu_pd((const double *)(in + 2 * S - 48));
        const __m512d v7 = _mm512_loadu_pd((const double *)(in4 + 2 * S - 48));
        const __m512d v14 = _mm512_add_pd(v3, v7);
        const __m512d v15 = _mm512_sub_pd(v3, v7);
        const __m512d v16 = _mm512_add_pd(v8, v10);
        const __m512d v17 = _mm512_sub_pd(v8, v10);
        const __m512d v18 = _mm512_add_pd(v12, v14);
        const __m512d v19 = _mm512_sub_pd(v12, v14);
        const __m512d v20 = SWAP(v11);
        const __m512d v21 = _mm512_fmadd_pd(v20, c_quarter_turn, v9);
        const __m512d v22 = _mm512_fnmadd_pd(v20, c_quarter_turn, v9);
        const __m512d v23 = SWAP(v15);
        const __m512d v24 = _mm512_fmadd_pd(v23, c_quarter_turn, v13);
        const __m512d v25 = _mm512_fnmadd_pd(v23, c_quarter_turn, v13);
        const __m512d v26 = _mm512_add_pd(v16, v18);
        const __m512d v27 = _mm512_sub_pd(v16, v18);
        const __m512d v28 = SWAP(v19);
        const __m512d v29 = _mm512_fmadd_pd(v28, c_quarter_turn, v17);
        const __m512d v30 = _mm512_fnmadd_pd(v28, c_quarter_turn, v17);
        const __m512d v31 = SWAP(v24);
        const __m512d v32 = _mm512_fmadd_pd(v31, c_quarter_turn, v24);
        const __m512d v33 = _mm512_fmadd_pd(v32, c_sqrt_half, v21);
        const __m512d v34 = _mm512_fnmadd_pd(v32, c_sqrt_half, v21);
        const __m512d v35 = SWAP(v25);
        const __m512d v36 = _mm512_fnmadd_pd(v35, c_quarter_turn, v25);
        const __m512d v37 = _mm512_fnmadd_pd(v36, c_sqrt_half, v22);
        const __m512d v38 = _mm512_fmadd_pd(v36, c_sqrt_half, v22);
        const __m512d v39 = UNLO(v26, v27);
        const __m512d v40 = UNLO(v33, v34);
        const __m512d v41 = UNLO(v29, v30);
        const __m512d v42 = UNLO(v37, v38);
        const __m512d v43 = LANES_LOW(v39, v40);
        const __m512d v44 = LANES_LOW(v41, v42);
        const __m512d v45 = LANES_HIGH(v39, v40);
        const __m512d v46 = LANES_HIGH(v41, v42);
        const __m512d v47 = LANES_EVEN(v43, v44);
        _mm512_storeu_pd((double *)(run4 + Q + 64), v47);
        const __m512d v48 = LANES_ODD(v43, v44);
        _mm512_storeu_pd((double *)(run4 + 2 * Q + 64), v48);
        const __m512d v49 = LANES_EVEN(v45, v46);
        _mm512_storeu_pd((double *)(run4 + Q3 + 64), v49);
        const __m512d v50 = LANES_ODD(v45, v46);
        _mm512_storeu_pd((double *)(run + 64), v50);
        const __m512d v51 = UNHI(v26, v27);
        const __m512d v52 = UNHI(v33, v34);
        const __m512d v53 = UNHI(v29, v30);
        const __m512d v54 = UNHI(v37, v38);
        const __m512d v55 = LANES_LOW(v51, v52);
        const __m512d v56 = LANES_LOW(v53, v54);
        const __m512d v57 = LANES_HIGH(v51, v52);
        const __m512d v58 = LANES_HIGH(v53, v54);
        const __m512d v59 = LANES_EVEN(v55, v56);
        _mm512_storeu_pd((double *)(run4 + Q + 0), v59);
        const __m512d v60 = LANES_ODD(v55, v56);
        _mm512_storeu_pd((double *)(run4 + 2 * Q + 0), v60);
        const __m512d v61 = LANES_EVEN(v57, v58);
        _mm512_storeu_pd((double *)(run4 + Q3 + 0), v61);
        const __m512d v62 = LANES_ODD(v57, v58);
        _mm512_storeu_pd((double *)(run + 0), v62);
        const __m512d v63 = _mm512_loadu_pd((const double *)(in4 + S3 + 16));
        const __m512d v67 = _mm512_loadu_pd((const double *)(in + S3 + 16));
        const __m512d v71 = _mm512_add_pd(v63, v67);
        const __m512d v72 = _mm512_sub_pd(v63, v67);
        const __m512d v65 = _mm512_loadu_pd((const double *)(in + S + 16));
        const __m512d v69 = _mm512_loadu_pd((const double *)(in4 + S + 16));
        const __m512d v73 = _mm512_add_pd(v65, v69);
        const __m512d v74 = _mm512_sub_pd(v65, v69);
        const __m512d v64 = _mm512_loadu_pd((const double *)(in + 16));
        const __m512d v68 = _mm512_loadu_pd((const double *)(in4 + 16));
        const __m512d v75 = _mm512_add_pd(v64, v68);
        const __m512d v76 = _mm512_sub_pd(v64, v68);
        const __m512d v66 = _mm512_loadu_pd((const double *)(in + 2 * S + 16));
        const __m512d v70 = _mm512_loadu_pd((const double *)(in4 + 2 * S + 16));
        const __m512d v77 = _mm512_add_pd(v66, v70);
        const __m512d v78 = _mm512_sub_pd(v66, v70);
        const __m512d v79 = _mm512_add_pd(v71, v73);
        const __m512d v80 = _mm512_sub_pd(v71, v73);
        const __m512d v81 = _mm512_add_pd(v75, v77);
        const __m512d v82 = _mm512_sub_pd(v75, v77);
        const __m512d v83 = SWAP(v74);
        const __m512d v84 = _mm512_fmadd_pd(v83, c_quarter_turn, v72);
        const __m512d v85 = _mm512_fnmadd_pd(v83, c_quarter_turn, v72);
        const __m512d v86 = SWAP(v78);
        const __m512d v87 = _mm512_fmadd_pd(v86, c_quarter_turn, v76);
        const __m512d v88 = _mm512_fnmadd_pd(v86, c_quarter_turn, v76);
        const __m512d v89 = _mm512_add_pd(v79, v81);
        const __m512d v90 = _mm512_sub_pd(v79, v81);
        const __m512d v91 = SWAP(v82);
        const __m512d v92 = _mm512_fmadd_pd(v91, c_quarter_turn, v80);
        const __m512d v93 = _mm512_fnmadd_pd(v91, c_quarter_turn, v80);
        const __m512d v94 = SWAP(v87);
        const __m512d v95 = _mm512_fmadd_pd(v94, c_quarter_turn, v87);
        const __m512d v96 = _mm512_fmadd_pd(v95, c_sqrt_half, v84);
        const __m512d v97 = _mm512_fnmadd_pd(v95, c_sqrt_half, v84);
        const __m512d v98 = SWAP(v88);
        const __m512d v99 = _mm512_fnmadd_pd(v98, c_quarter_turn, v88);
        const __m512d v100 = _mm512_fnmadd_pd(v99, c_sqrt_half, v85);
        const __m512d v101 = _mm512_fmadd_pd(v99, c_sqrt_half, v85);
        const __m512d v102 = UNLO(v89, v90);
        const __m512d v103 = UNLO(v96, v97);
        const __m512d v104 = UNLO(v92, v93);
        const __m512d v105 = UNLO(v100, v101);
        const __m512d v106 = LANES_LOW(v102, v103);
        const __m512d v107 = LANES_LOW(v104, v105);
        const __m512d v108 = LANES_HIGH(v102, v103);
        const __m512d v109 = LANES_HIGH(v104, v105);
        const __m512d v110 = LANES_EVEN(v106, v107);
        _mm512_storeu_pd((double *)(run + Q + 64), v110);
        const __m512d v111 = LANES_ODD(v106, v107);
        _mm512_storeu_pd((double *)(run + 2 * Q + 64), v111);
        const __m512d v112 = LANES_EVEN(v108, v109);
        _mm512_storeu_pd((double *)(run + Q3 + 64), v112);
        const __m512d v113 = LANES_ODD(v108, v109);
        _mm512_storeu_pd((double *)(run4 + 64), v113);
        const __m512d v114 = UNHI(v89, v90);
        const __m512d v115 = UNHI(v96, v97);
        const __m512d v116 = UNHI(v92, v93);
        const __m512d v117 = UNHI(v100, v101);
        const __m512d v118 = LANES_LOW(v114, v115);
        const __m512d v119 = LANES_LOW(v116, v117);
        const __m512d v120 = LANES_HIGH(v114, v115);
        const __m512d v121 = LANES_HIGH(v116, v117);
        const __m512d v122 = LANES_EVEN(v118, v119);
        _mm512_storeu_pd((double *)(run + Q + 0), v122);
        const __m512d v123 = LANES_ODD(v118, v119);
        _mm512_storeu_pd((double *)(run + 2 * Q + 0), v123);
        const __m512d v124 = LANES_EVEN(v120, v121);
        _mm512_storeu_pd((double *)(run + Q3 + 0), v124);
        const __m512d v125 = LANES_ODD(v120, v121);
        _mm512_storeu_pd((double *)(run4 + 0), v125);
        in += step; tab++;
    }
}
