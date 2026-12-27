/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* zcp_block_8x4x4_bwd_avx512 - the first 3 stages of ZCP on line blocks of 128 points, of radix
 * 8, 4, 4.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   in is the caller's interleaved array: 128 rows of N / 128 elements, in the order of the first
 *   radix (its legs S bytes apart) and the later ones (step bytes apart). A block is 8
 *   neighbouring columns, two cache lines of every row: they go through the 3 stages in the
 *   buffer B, 16384 bytes, and the last stage writes each column to its place in the work plane
 *   W.
 *   The blocks b .. end - 1 say which line of the input they take, whether their columns stand
 *   for negative numbers (their legs then stand one row earlier), and from where in the buffer to
 *   where in the plane each column goes. tab holds the places of the 16 runs of the first stage
 *   in the buffer, for the two kinds of columns; na of them have positive numbers (one less for a
 *   turned block).
 *   The work plane holds complex values in lines of 128 bytes: the real parts of 8 values, then
 *   their imaginary parts. All strides and distances are in bytes.
 *   tw holds the records of the stages after the first one, for every 8 columns one.
 *   Every line of the plane is asked for one line ahead while it is written.
 *   The stages between the first and the last one serve both directions: the backward transform
 *   is the forward one with the real and the imaginary parts exchanged at both ends, and this
 *   kernel does the exchange at its end.
 *
 * Figures, the widest vector code of the file, each statement once
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             152: 72 add/sub, 4 mul, 76 fused multiply-add, 0 sign flips
 *   shuffles               7
 *   loads / stores         56 / 48
 *   values alive at once   16 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_zcp.exe --isa avx512 --kernel zcp_block_8x4x4_bwd_avx512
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
static const __m512d K_quarter_turn = { -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0 };
static const __m512d K_sqrt_half = { 0.7071067811865476, 0.7071067811865476, 0.7071067811865476, 0.7071067811865476, 0.7071067811865476, 0.7071067811865476, 0.7071067811865476, 0.7071067811865476 };

/* 8 neighbouring columns of the input: where they stand and where they go, in bytes */
typedef struct zcp_block
{
    size_t line;    /* of the input */
    int turned;     /* the columns stand for negative numbers */
    int n;          /* columns of this kind, at most 8 */
    size_t from[8]; /* in the buffer */
    size_t to[8];   /* in the work plane */
} zcp_block_t;

static inline __attribute__((always_inline)) void first(const char *in, char *W, const size_t *tab, size_t S, size_t Q, size_t step, int na, int nb)
{
    const size_t S3 = 3 * S;
    const size_t Q3 = 3 * Q;
    __m512d c_quarter_turn = K_quarter_turn; __asm__("" : "+v"(c_quarter_turn));
    __m512d c_sqrt_half = K_sqrt_half; __asm__("" : "+v"(c_sqrt_half));
#pragma GCC unroll 1
    for (int n = na; n > 0; n--) {
        const char *in4 = in + 4 * S;
        char *run = W + *tab;
        char *run4 = run + 4 * Q;
        const __m512d v0 = _mm512_loadu_pd((const double *)(in + 0));
        const __m512d v4 = _mm512_loadu_pd((const double *)(in4 + 0));
        const __m512d v8 = _mm512_add_pd(v0, v4);
        const __m512d v9 = _mm512_sub_pd(v0, v4);
        const __m512d v2 = _mm512_loadu_pd((const double *)(in + 2 * S + 0));
        const __m512d v6 = _mm512_loadu_pd((const double *)(in4 + 2 * S + 0));
        const __m512d v10 = _mm512_add_pd(v2, v6);
        const __m512d v11 = _mm512_sub_pd(v2, v6);
        const __m512d v1 = _mm512_loadu_pd((const double *)(in + S + 0));
        const __m512d v5 = _mm512_loadu_pd((const double *)(in4 + S + 0));
        const __m512d v12 = _mm512_add_pd(v1, v5);
        const __m512d v13 = _mm512_sub_pd(v1, v5);
        const __m512d v3 = _mm512_loadu_pd((const double *)(in + S3 + 0));
        const __m512d v7 = _mm512_loadu_pd((const double *)(in4 + S3 + 0));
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
        _mm512_storeu_pd((double *)(run + 64), v47);
        const __m512d v48 = LANES_ODD(v43, v44);
        _mm512_storeu_pd((double *)(run + Q + 64), v48);
        const __m512d v49 = LANES_EVEN(v45, v46);
        _mm512_storeu_pd((double *)(run + 2 * Q + 64), v49);
        const __m512d v50 = LANES_ODD(v45, v46);
        _mm512_storeu_pd((double *)(run + Q3 + 64), v50);
        const __m512d v51 = UNHI(v26, v27);
        const __m512d v52 = UNHI(v33, v34);
        const __m512d v53 = UNHI(v29, v30);
        const __m512d v54 = UNHI(v37, v38);
        const __m512d v55 = LANES_LOW(v51, v52);
        const __m512d v56 = LANES_LOW(v53, v54);
        const __m512d v57 = LANES_HIGH(v51, v52);
        const __m512d v58 = LANES_HIGH(v53, v54);
        const __m512d v59 = LANES_EVEN(v55, v56);
        _mm512_storeu_pd((double *)(run + 0), v59);
        const __m512d v60 = LANES_ODD(v55, v56);
        _mm512_storeu_pd((double *)(run + Q + 0), v60);
        const __m512d v61 = LANES_EVEN(v57, v58);
        _mm512_storeu_pd((double *)(run + 2 * Q + 0), v61);
        const __m512d v62 = LANES_ODD(v57, v58);
        _mm512_storeu_pd((double *)(run + Q3 + 0), v62);
        const __m512d v63 = _mm512_loadu_pd((const double *)(in + 64));
        const __m512d v67 = _mm512_loadu_pd((const double *)(in4 + 64));
        const __m512d v71 = _mm512_add_pd(v63, v67);
        const __m512d v72 = _mm512_sub_pd(v63, v67);
        const __m512d v65 = _mm512_loadu_pd((const double *)(in + 2 * S + 64));
        const __m512d v69 = _mm512_loadu_pd((const double *)(in4 + 2 * S + 64));
        const __m512d v73 = _mm512_add_pd(v65, v69);
        const __m512d v74 = _mm512_sub_pd(v65, v69);
        const __m512d v64 = _mm512_loadu_pd((const double *)(in + S + 64));
        const __m512d v68 = _mm512_loadu_pd((const double *)(in4 + S + 64));
        const __m512d v75 = _mm512_add_pd(v64, v68);
        const __m512d v76 = _mm512_sub_pd(v64, v68);
        const __m512d v66 = _mm512_loadu_pd((const double *)(in + S3 + 64));
        const __m512d v70 = _mm512_loadu_pd((const double *)(in4 + S3 + 64));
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
        _mm512_storeu_pd((double *)(run4 + 64), v110);
        const __m512d v111 = LANES_ODD(v106, v107);
        _mm512_storeu_pd((double *)(run4 + Q + 64), v111);
        const __m512d v112 = LANES_EVEN(v108, v109);
        _mm512_storeu_pd((double *)(run4 + 2 * Q + 64), v112);
        const __m512d v113 = LANES_ODD(v108, v109);
        _mm512_storeu_pd((double *)(run4 + Q3 + 64), v113);
        const __m512d v114 = UNHI(v89, v90);
        const __m512d v115 = UNHI(v96, v97);
        const __m512d v116 = UNHI(v92, v93);
        const __m512d v117 = UNHI(v100, v101);
        const __m512d v118 = LANES_LOW(v114, v115);
        const __m512d v119 = LANES_LOW(v116, v117);
        const __m512d v120 = LANES_HIGH(v114, v115);
        const __m512d v121 = LANES_HIGH(v116, v117);
        const __m512d v122 = LANES_EVEN(v118, v119);
        _mm512_storeu_pd((double *)(run4 + 0), v122);
        const __m512d v123 = LANES_ODD(v118, v119);
        _mm512_storeu_pd((double *)(run4 + Q + 0), v123);
        const __m512d v124 = LANES_EVEN(v120, v121);
        _mm512_storeu_pd((double *)(run4 + 2 * Q + 0), v124);
        const __m512d v125 = LANES_ODD(v120, v121);
        _mm512_storeu_pd((double *)(run4 + Q3 + 0), v125);
        in += step; tab++;
    }
#pragma GCC unroll 1
    for (int n = nb; n > 0; n--) {
        const char *in4 = in + 4 * S;
        char *run = W + *tab;
        char *run4 = run + 4 * Q;
        const __m512d v0 = _mm512_loadu_pd((const double *)(in4 + S3 + 0));
        const __m512d v4 = _mm512_loadu_pd((const double *)(in + S3 + 0));
        const __m512d v8 = _mm512_add_pd(v0, v4);
        const __m512d v9 = _mm512_sub_pd(v0, v4);
        const __m512d v2 = _mm512_loadu_pd((const double *)(in + S + 0));
        const __m512d v6 = _mm512_loadu_pd((const double *)(in4 + S + 0));
        const __m512d v10 = _mm512_add_pd(v2, v6);
        const __m512d v11 = _mm512_sub_pd(v2, v6);
        const __m512d v1 = _mm512_loadu_pd((const double *)(in + 0));
        const __m512d v5 = _mm512_loadu_pd((const double *)(in4 + 0));
        const __m512d v12 = _mm512_add_pd(v1, v5);
        const __m512d v13 = _mm512_sub_pd(v1, v5);
        const __m512d v3 = _mm512_loadu_pd((const double *)(in + 2 * S + 0));
        const __m512d v7 = _mm512_loadu_pd((const double *)(in4 + 2 * S + 0));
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
        _mm512_storeu_pd((double *)(run + 64), v47);
        const __m512d v48 = LANES_ODD(v43, v44);
        _mm512_storeu_pd((double *)(run + Q + 64), v48);
        const __m512d v49 = LANES_EVEN(v45, v46);
        _mm512_storeu_pd((double *)(run + 2 * Q + 64), v49);
        const __m512d v50 = LANES_ODD(v45, v46);
        _mm512_storeu_pd((double *)(run + Q3 + 64), v50);
        const __m512d v51 = UNHI(v26, v27);
        const __m512d v52 = UNHI(v33, v34);
        const __m512d v53 = UNHI(v29, v30);
        const __m512d v54 = UNHI(v37, v38);
        const __m512d v55 = LANES_LOW(v51, v52);
        const __m512d v56 = LANES_LOW(v53, v54);
        const __m512d v57 = LANES_HIGH(v51, v52);
        const __m512d v58 = LANES_HIGH(v53, v54);
        const __m512d v59 = LANES_EVEN(v55, v56);
        _mm512_storeu_pd((double *)(run + 0), v59);
        const __m512d v60 = LANES_ODD(v55, v56);
        _mm512_storeu_pd((double *)(run + Q + 0), v60);
        const __m512d v61 = LANES_EVEN(v57, v58);
        _mm512_storeu_pd((double *)(run + 2 * Q + 0), v61);
        const __m512d v62 = LANES_ODD(v57, v58);
        _mm512_storeu_pd((double *)(run + Q3 + 0), v62);
        const __m512d v63 = _mm512_loadu_pd((const double *)(in4 + S3 + 64));
        const __m512d v67 = _mm512_loadu_pd((const double *)(in + S3 + 64));
        const __m512d v71 = _mm512_add_pd(v63, v67);
        const __m512d v72 = _mm512_sub_pd(v63, v67);
        const __m512d v65 = _mm512_loadu_pd((const double *)(in + S + 64));
        const __m512d v69 = _mm512_loadu_pd((const double *)(in4 + S + 64));
        const __m512d v73 = _mm512_add_pd(v65, v69);
        const __m512d v74 = _mm512_sub_pd(v65, v69);
        const __m512d v64 = _mm512_loadu_pd((const double *)(in + 64));
        const __m512d v68 = _mm512_loadu_pd((const double *)(in4 + 64));
        const __m512d v75 = _mm512_add_pd(v64, v68);
        const __m512d v76 = _mm512_sub_pd(v64, v68);
        const __m512d v66 = _mm512_loadu_pd((const double *)(in + 2 * S + 64));
        const __m512d v70 = _mm512_loadu_pd((const double *)(in4 + 2 * S + 64));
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
        _mm512_storeu_pd((double *)(run4 + 64), v110);
        const __m512d v111 = LANES_ODD(v106, v107);
        _mm512_storeu_pd((double *)(run4 + Q + 64), v111);
        const __m512d v112 = LANES_EVEN(v108, v109);
        _mm512_storeu_pd((double *)(run4 + 2 * Q + 64), v112);
        const __m512d v113 = LANES_ODD(v108, v109);
        _mm512_storeu_pd((double *)(run4 + Q3 + 64), v113);
        const __m512d v114 = UNHI(v89, v90);
        const __m512d v115 = UNHI(v96, v97);
        const __m512d v116 = UNHI(v92, v93);
        const __m512d v117 = UNHI(v100, v101);
        const __m512d v118 = LANES_LOW(v114, v115);
        const __m512d v119 = LANES_LOW(v116, v117);
        const __m512d v120 = LANES_HIGH(v114, v115);
        const __m512d v121 = LANES_HIGH(v116, v117);
        const __m512d v122 = LANES_EVEN(v118, v119);
        _mm512_storeu_pd((double *)(run4 + 0), v122);
        const __m512d v123 = LANES_ODD(v118, v119);
        _mm512_storeu_pd((double *)(run4 + Q + 0), v123);
        const __m512d v124 = LANES_EVEN(v120, v121);
        _mm512_storeu_pd((double *)(run4 + 2 * Q + 0), v124);
        const __m512d v125 = LANES_ODD(v120, v121);
        _mm512_storeu_pd((double *)(run4 + Q3 + 0), v125);
        in += step; tab++;
    }
}
static inline __attribute__((always_inline)) void middle4(char *io, const char *tw, size_t S, int G)
{
    const size_t S3 = 3 * S;
    for (;;) {
        const char *const t0 = tw;
#pragma GCC unroll 1
        for (size_t i = S / 128; i; i--) {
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
            io += 128; tw += 256;
        }
        if (!--G) return;
        io += 3 * S; tw = t0;
    }
}
static inline __attribute__((always_inline)) void last(const char *in, char *out, const char *tw, size_t S)
{
    const size_t S3 = 3 * S;
#pragma GCC unroll 1
    for (size_t i = S / 128; i; i--) {
        const __m512d v2 = _mm512_loadu_pd((const double *)(in + S + 0));
        const __m512d v6 = _mm512_loadu_pd((const double *)(in + S3 + 0));
        const __m512d v12 = _mm512_add_pd(v2, v6);
        const __m512d v3 = _mm512_loadu_pd((const double *)(in + S + 64));
        const __m512d v7 = _mm512_loadu_pd((const double *)(in + S3 + 64));
        const __m512d v13 = _mm512_add_pd(v3, v7);
        _m_prefetchw((void *)(out + 128));
        const __m512d v14 = _mm512_sub_pd(v2, v6);
        const __m512d v15 = _mm512_sub_pd(v3, v7);
        const __m512d v9 = _mm512_loadu_pd((const double *)(tw + 64));
        const __m512d v16 = _mm512_fnmadd_pd(v9, v15, v12);
        _m_prefetchw((void *)(out + 192));
        const __m512d v17 = _mm512_fmadd_pd(v9, v14, v13);
        const __m512d v18 = _mm512_fnmadd_pd(v9, v13, v14);
        const __m512d v19 = _mm512_fmadd_pd(v9, v12, v15);
        _m_prefetchw((void *)(out + S + 128));
        const __m512d v4 = _mm512_loadu_pd((const double *)(in + 2 * S + 0));
        const __m512d v10 = _mm512_loadu_pd((const double *)(tw + 128));
        const __m512d v20 = _mm512_mul_pd(v4, v10);
        const __m512d v5 = _mm512_loadu_pd((const double *)(in + 2 * S + 64));
        const __m512d v11 = _mm512_loadu_pd((const double *)(tw + 192));
        const __m512d v21 = _mm512_fnmadd_pd(v5, v11, v20);
        const __m512d v22 = _mm512_mul_pd(v5, v10);
        _m_prefetchw((void *)(out + S + 192));
        const __m512d v23 = _mm512_fmadd_pd(v4, v11, v22);
        const __m512d v0 = _mm512_loadu_pd((const double *)(in + 0));
        const __m512d v24 = _mm512_add_pd(v21, v0);
        const __m512d v1 = _mm512_loadu_pd((const double *)(in + 64));
        const __m512d v25 = _mm512_add_pd(v23, v1);
        _m_prefetchw((void *)(out + 2 * S + 128));
        const __m512d v26 = _mm512_sub_pd(v21, v0);
        const __m512d v27 = _mm512_sub_pd(v23, v1);
        const __m512d v8 = _mm512_loadu_pd((const double *)(tw + 0));
        const __m512d v28 = _mm512_fmadd_pd(v8, v16, v24);
        _m_prefetchw((void *)(out + 2 * S + 192));
        const __m512d v29 = _mm512_fmadd_pd(v8, v17, v25);
        const __m512d v30 = _mm512_fnmadd_pd(v8, v16, v24);
        const __m512d v31 = _mm512_fnmadd_pd(v8, v17, v25);
        _m_prefetchw((void *)(out + S3 + 128));
        const __m512d v32 = _mm512_fmsub_pd(v8, v19, v26);
        const __m512d v33 = _mm512_fnmsub_pd(v8, v18, v27);
        const __m512d v34 = _mm512_fnmsub_pd(v8, v19, v26);
        _m_prefetchw((void *)(out + S3 + 192));
        const __m512d v35 = _mm512_fmsub_pd(v8, v18, v27);
        _mm512_storeu_pd((double *)(out + 0), v28);
        _mm512_storeu_pd((double *)(out + 64), v29);
        _mm512_storeu_pd((double *)(out + S + 0), v32);
        _mm512_storeu_pd((double *)(out + S + 64), v33);
        _mm512_storeu_pd((double *)(out + 2 * S + 0), v30);
        _mm512_storeu_pd((double *)(out + 2 * S + 64), v31);
        _mm512_storeu_pd((double *)(out + S3 + 0), v34);
        _mm512_storeu_pd((double *)(out + S3 + 64), v35);
        in += 128; out += 128; tw += 256;
    }
}

void zcp_block_8x4x4_bwd_avx512(const char *in, char *B, const size_t *tab, size_t S, size_t step, int na, int rows, const zcp_block_t *b, const zcp_block_t *end, char *W, const char *tw)
{
    for (; b < end; b++) {
        const int t = b->turned;
        first(in + b->line, B, tab + t * rows, S, 2048, step, na - t, rows - na + t);
        middle4(B, tw, 128, 32);
        for (int u = 0; u < b->n; u++) last(B + b->from[u], W + b->to[u], tw + 256, 512);
    }
}
