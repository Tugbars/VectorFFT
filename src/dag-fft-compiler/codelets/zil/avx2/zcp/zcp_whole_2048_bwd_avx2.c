/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* zcp_whole_2048_bwd_avx2 - a transform of 2048 points by ZCP, its stages of radix 8, 8, 8, 4 in
 * one function.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   The backward DFT of the 2048 interleaved values at in, in natural order. W is the work plane:
 *   out itself.
 *   tab holds the places of the runs of the first stage in the plane: one for the columns around
 *   number 0, na for positive numbers and nb for negative ones. tw holds the records of the later
 *   stages.
 *   The work plane holds complex values in lines of 64 bytes: the real parts of 4 values, then
 *   their imaginary parts. All strides and distances are in bytes.
 *
 * Figures, the widest vector code of the file, each statement once
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             258: 24 add/sub, 2 mul, 232 fused multiply-add, 0 sign flips
 *   shuffles               3
 *   loads / stores         37 / 72, and 96 broadcasts of 16 bytes
 *   values alive at once   20 at most, in the order written
 *   stack, GCC 16.2 -O3    16 stores, 25 reads (whole function, widest registers)
 *
 * Made by
 *   emit_zcp.exe --isa avx2 --kernel zcp_whole_2048_bwd_avx2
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
static const __m256d K_two = { 2.0, 2.0, 2.0, 2.0 };

static inline __attribute__((always_inline)) void first(const char *in, char *W, const size_t *tab, size_t S, size_t Q, size_t step, int na, int nb)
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
    const size_t S3 = 3 * S;
    __m256d c_two = K_two; __asm__("" : "+x"(c_two));
#pragma GCC unroll 1
    for (; n; n--) {
        const __m256d v4 = _mm256_loadu_pd((const double *)(io + 2 * S + 0));
        const __m256d v10 = _mm256_loadu_pd((const double *)(tw + 64));
        const __m256d v0 = _mm256_loadu_pd((const double *)(io + 0));
        const __m256d v20 = _mm256_fmadd_pd(v4, v10, v0);
        const __m256d v5 = _mm256_loadu_pd((const double *)(io + 2 * S + 32));
        const __m256d v11 = _mm256_loadu_pd((const double *)(tw + 96));
        const __m256d v21 = _mm256_fnmadd_pd(v5, v11, v20);
        const __m256d v2 = _mm256_loadu_pd((const double *)(io + S + 0));
        const __m256d v6 = _mm256_loadu_pd((const double *)(io + S3 + 0));
        const __m256d v14 = _mm256_sub_pd(v2, v6);
        const __m256d v1 = _mm256_loadu_pd((const double *)(io + 32));
        const __m256d v22 = _mm256_fmadd_pd(v5, v10, v1);
        const __m256d v23 = _mm256_fmadd_pd(v4, v11, v22);
        const __m256d v3 = _mm256_loadu_pd((const double *)(io + S + 32));
        const __m256d v7 = _mm256_loadu_pd((const double *)(io + S3 + 32));
        const __m256d v13 = _mm256_add_pd(v3, v7);
        const __m256d v15 = _mm256_sub_pd(v3, v7);
        const __m256d v12 = _mm256_add_pd(v2, v6);
        const __m256d v9 = _mm256_loadu_pd((const double *)(tw + 32));
        const __m256d v16 = _mm256_fnmadd_pd(v9, v15, v12);
        const __m256d v17 = _mm256_fmadd_pd(v9, v14, v13);
        const __m256d v8 = _mm256_loadu_pd((const double *)(tw + 0));
        const __m256d v28 = _mm256_fnmadd_pd(v8, v16, v21);
        const __m256d v18 = _mm256_fnmadd_pd(v9, v13, v14);
        const __m256d v29 = _mm256_fnmadd_pd(v8, v17, v23);
        const __m256d v19 = _mm256_fmadd_pd(v9, v12, v15);
        const __m256d v39 = UNHI(v29, v28);
        const __m256d v25 = _mm256_fnmadd_pd(c_two, v1, v23);
        const __m256d v24 = _mm256_fnmadd_pd(c_two, v0, v21);
        const __m256d v30 = _mm256_fmsub_pd(v8, v19, v24);
        const __m256d v27 = _mm256_fmadd_pd(v8, v17, v23);
        const __m256d v38 = UNLO(v29, v28);
        const __m256d v31 = _mm256_fnmsub_pd(v8, v18, v25);
        const __m256d v26 = _mm256_fmadd_pd(v8, v16, v21);
        const __m256d v34 = UNLO(v27, v26);
        const __m256d v37 = UNHI(v31, v30);
        _mm256_storeu_pd((double *)(io + 2 * S + 0), v38);
        _mm256_storeu_pd((double *)(io + 2 * S + 32), v39);
        const __m256d v36 = UNLO(v31, v30);
        const __m256d v35 = UNHI(v27, v26);
        _mm256_storeu_pd((double *)(io + 32), v35);
        const __m256d v32 = _mm256_fnmsub_pd(v8, v19, v24);
        const __m256d v33 = _mm256_fmsub_pd(v8, v18, v25);
        const __m256d v41 = UNHI(v33, v32);
        const __m256d v40 = UNLO(v33, v32);
        _mm256_storeu_pd((double *)(io + 0), v34);
        _mm256_storeu_pd((double *)(io + S3 + 32), v41);
        _mm256_storeu_pd((double *)(io + S3 + 0), v40);
        _mm256_storeu_pd((double *)(io + S + 32), v37);
        _mm256_storeu_pd((double *)(io + S + 0), v36);
        io += 64; tw += 128;
    }
}

void zcp_whole_2048_bwd_avx2(const char *in, char *W, char *out, const size_t *tab, int na, int nb, const char *tw)
{
    first(in, W, tab, 4096, 8192, 64, na, nb);
    for (char *P = W; P < W + 32768; P += 8192) {
        middle8(P, tw, 128, 8);
        middle8(P, tw + 576, 1024, 1);
    }
    last(W, tw + 5184, 8192, 128);
    (void)out;
}
