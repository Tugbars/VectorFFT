/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* zcp_block_8x8x8_bwd_avx2_f32 - the first 3 stages of ZCP on line blocks of 512 points, of radix
 * 8, 8, 8.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   in is the caller's interleaved array: 512 rows of N / 512 elements, in the order of the first
 *   radix (its legs S bytes apart) and the later ones (step bytes apart). A block is 8
 *   neighbouring columns, one cache line of every row: they go through the 3 stages in the buffer
 *   B, 32768 bytes, and the last stage writes each column to its place in the work plane W.
 *   The blocks b .. end - 1 say which line of the input they take, whether their columns stand
 *   for negative numbers (their legs then stand one row earlier), and from where in the buffer to
 *   where in the plane each column goes. tab holds the places of the 64 runs of the first stage
 *   in the buffer, for the two kinds of columns; na of them have positive numbers (one less for a
 *   turned block).
 *   The work plane holds complex values in lines of 64 bytes: the real parts of 8 values, then
 *   their imaginary parts. All strides and distances are in bytes.
 *   tw holds the records of the stages after the first one, for every 8 columns one.
 *   Every line of the plane is asked for one line ahead while it is written.
 *   The stages between the first and the last one serve both directions: the backward transform
 *   is the forward one with the real and the imaginary parts exchanged at both ends, and this
 *   kernel does the exchange at its end.
 *
 * Figures, the widest vector code of the file, each statement once
 *   register width         256 bits (ymm): 8 floats in a register, 16 registers
 *   arithmetic             240: 96 add/sub, 4 mul, 140 fused multiply-add, 0 sign flips
 *   shuffles               37
 *   loads / stores         82 / 32
 *   values alive at once   21 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_zcp.exe --isa avx2_f32 --kernel zcp_block_8x8x8_bwd_avx2_f32
 */
#include <immintrin.h>
#include <stddef.h>
/* The order of the statements decides which operations the core finds ready at one time. GCC's
 * scheduling after the register allocation would change it. */
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize("no-schedule-insns2")
#endif
/* shuffles, those within the 16-byte lanes in the forms that run on two ports */
#define UNLO(a, b) \
    _mm256_castsi256_ps(_mm256_unpacklo_epi32(_mm256_castps_si256(a), _mm256_castps_si256(b)))
#define UNHI(a, b) \
    _mm256_castsi256_ps(_mm256_unpackhi_epi32(_mm256_castps_si256(a), _mm256_castps_si256(b)))
#define PAIRLO(a, b) \
    _mm256_castsi256_ps(_mm256_unpacklo_epi64(_mm256_castps_si256(a), _mm256_castps_si256(b)))
#define PAIRHI(a, b) \
    _mm256_castsi256_ps(_mm256_unpackhi_epi64(_mm256_castps_si256(a), _mm256_castps_si256(b)))
#define SWAP(a) _mm256_castsi256_ps(_mm256_shuffle_epi32(_mm256_castps_si256(a), 0xB1))
static const __m256 K_quarter_turn = { -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f };
static const __m256 K_sqrt_half = { 0.70710678f, 0.70710678f, 0.70710678f, 0.70710678f, 0.70710678f, 0.70710678f, 0.70710678f, 0.70710678f };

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
    __m256 c_quarter_turn = K_quarter_turn; __asm__("" : "+x"(c_quarter_turn));
    __m256 c_sqrt_half = K_sqrt_half; __asm__("" : "+x"(c_sqrt_half));
#pragma GCC unroll 1
    for (int n = na; n > 0; n--) {
        const char *in4 = in + 4 * S;
        char *run = W + *tab;
        char *run4 = run + 4 * Q;
        const __m256 v1 = _mm256_loadu_ps((const float *)(in + S + 0));
        const __m256 v5 = _mm256_loadu_ps((const float *)(in4 + S + 0));
        const __m256 v13 = _mm256_sub_ps(v1, v5);
        const __m256 v58 = _mm256_loadu_ps((const float *)(in + S3 + 32));
        const __m256 v62 = _mm256_loadu_ps((const float *)(in4 + S3 + 32));
        const __m256 v70 = _mm256_sub_ps(v58, v62);
        const __m256 v78 = SWAP(v70);
        const __m256 v3 = _mm256_loadu_ps((const float *)(in + S3 + 0));
        const __m256 v7 = _mm256_loadu_ps((const float *)(in4 + S3 + 0));
        const __m256 v15 = _mm256_sub_ps(v3, v7);
        const __m256 v56 = _mm256_loadu_ps((const float *)(in + S + 32));
        const __m256 v60 = _mm256_loadu_ps((const float *)(in4 + S + 32));
        const __m256 v68 = _mm256_sub_ps(v56, v60);
        const __m256 v23 = SWAP(v15);
        const __m256 v24 = _mm256_fmadd_ps(v23, c_quarter_turn, v13);
        const __m256 v80 = _mm256_fnmadd_ps(v78, c_quarter_turn, v68);
        const __m256 v2 = _mm256_loadu_ps((const float *)(in + 2 * S + 0));
        const __m256 v6 = _mm256_loadu_ps((const float *)(in4 + 2 * S + 0));
        const __m256 v11 = _mm256_sub_ps(v2, v6);
        const __m256 v25 = _mm256_fnmadd_ps(v23, c_quarter_turn, v13);
        const __m256 v12 = _mm256_add_ps(v1, v5);
        const __m256 v20 = SWAP(v11);
        const __m256 v14 = _mm256_add_ps(v3, v7);
        const __m256 v90 = SWAP(v80);
        const __m256 v31 = SWAP(v24);
        const __m256 v10 = _mm256_add_ps(v2, v6);
        const __m256 v0 = _mm256_loadu_ps((const float *)(in + 0));
        const __m256 v4 = _mm256_loadu_ps((const float *)(in4 + 0));
        const __m256 v8 = _mm256_add_ps(v0, v4);
        const __m256 v32 = _mm256_fmadd_ps(v31, c_quarter_turn, v24);
        const __m256 v9 = _mm256_sub_ps(v0, v4);
        const __m256 v22 = _mm256_fnmadd_ps(v20, c_quarter_turn, v9);
        const __m256 v79 = _mm256_fmadd_ps(v78, c_quarter_turn, v68);
        const __m256 v21 = _mm256_fmadd_ps(v20, c_quarter_turn, v9);
        const __m256 v18 = _mm256_add_ps(v12, v14);
        const __m256 v16 = _mm256_add_ps(v8, v10);
        const __m256 v34 = _mm256_fnmadd_ps(v32, c_sqrt_half, v21);
        const __m256 v33 = _mm256_fmadd_ps(v32, c_sqrt_half, v21);
        const __m256 v19 = _mm256_sub_ps(v12, v14);
        const __m256 v26 = _mm256_add_ps(v16, v18);
        const __m256 v28 = SWAP(v19);
        const __m256 v35 = SWAP(v25);
        const __m256 v39 = UNLO(v26, v33);
        const __m256 v47 = UNHI(v26, v33);
        const __m256 v27 = _mm256_sub_ps(v16, v18);
        const __m256 v17 = _mm256_sub_ps(v8, v10);
        const __m256 v29 = _mm256_fmadd_ps(v28, c_quarter_turn, v17);
        const __m256 v67 = _mm256_add_ps(v56, v60);
        const __m256 v30 = _mm256_fnmadd_ps(v28, c_quarter_turn, v17);
        const __m256 v36 = _mm256_fnmadd_ps(v35, c_quarter_turn, v25);
        const __m256 v37 = _mm256_fnmadd_ps(v36, c_sqrt_half, v22);
        const __m256 v38 = _mm256_fmadd_ps(v36, c_sqrt_half, v22);
        const __m256 v43 = UNLO(v29, v37);
        const __m256 v44 = UNLO(v30, v38);
        const __m256 v48 = UNHI(v27, v34);
        const __m256 v40 = UNLO(v27, v34);
        const __m256 v51 = UNHI(v29, v37);
        const __m256 v42 = PAIRHI(v39, v40);
        const __m256 v52 = UNHI(v30, v38);
        const __m256 v41 = PAIRLO(v39, v40);
        const __m256 v46 = PAIRHI(v43, v44);
        const __m256 v49 = PAIRLO(v47, v48);
        _mm_storeu_ps((float *)(run + 2 * Q + 32), _mm256_extractf128_ps(v41, 1));
        _mm_storeu_ps((float *)(run + 2 * Q + 16), _mm256_extractf128_ps(v46, 1));
        const __m256 v53 = PAIRLO(v51, v52);
        _mm_storeu_ps((float *)(run + 0), _mm256_castps256_ps128(v42));
        const __m256 v50 = PAIRHI(v47, v48);
        _mm_storeu_ps((float *)(run + 32), _mm256_castps256_ps128(v41));
        const __m256 v45 = PAIRLO(v43, v44);
        const __m256 v69 = _mm256_add_ps(v58, v62);
        _mm_storeu_ps((float *)(run + 2 * Q + 48), _mm256_extractf128_ps(v45, 1));
        _mm_storeu_ps((float *)(run + 2 * Q + 0), _mm256_extractf128_ps(v42, 1));
        _mm_storeu_ps((float *)(run + 16), _mm256_castps256_ps128(v46));
        const __m256 v57 = _mm256_loadu_ps((const float *)(in + 2 * S + 32));
        const __m256 v61 = _mm256_loadu_ps((const float *)(in4 + 2 * S + 32));
        const __m256 v65 = _mm256_add_ps(v57, v61);
        const __m256 v54 = PAIRHI(v51, v52);
        _mm_storeu_ps((float *)(run + 48), _mm256_castps256_ps128(v45));
        _mm_storeu_ps((float *)(run + Q + 32), _mm256_castps256_ps128(v49));
        const __m256 v66 = _mm256_sub_ps(v57, v61);
        _mm_storeu_ps((float *)(run + Q3 + 48), _mm256_extractf128_ps(v53, 1));
        const __m256 v74 = _mm256_sub_ps(v67, v69);
        const __m256 v55 = _mm256_loadu_ps((const float *)(in + 32));
        const __m256 v59 = _mm256_loadu_ps((const float *)(in4 + 32));
        const __m256 v63 = _mm256_add_ps(v55, v59);
        _mm_storeu_ps((float *)(run + Q + 0), _mm256_castps256_ps128(v50));
        _mm_storeu_ps((float *)(run + Q3 + 32), _mm256_extractf128_ps(v49, 1));
        const __m256 v73 = _mm256_add_ps(v67, v69);
        _mm_storeu_ps((float *)(run + Q + 48), _mm256_castps256_ps128(v53));
        const __m256 v64 = _mm256_sub_ps(v55, v59);
        const __m256 v75 = SWAP(v66);
        const __m256 v91 = _mm256_fnmadd_ps(v90, c_quarter_turn, v80);
        const __m256 v71 = _mm256_add_ps(v63, v65);
        const __m256 v77 = _mm256_fnmadd_ps(v75, c_quarter_turn, v64);
        const __m256 v83 = SWAP(v74);
        _mm_storeu_ps((float *)(run + Q3 + 0), _mm256_extractf128_ps(v50, 1));
        const __m256 v72 = _mm256_sub_ps(v63, v65);
        const __m256 v93 = _mm256_fmadd_ps(v91, c_sqrt_half, v77);
        const __m256 v84 = _mm256_fmadd_ps(v83, c_quarter_turn, v72);
        const __m256 v85 = _mm256_fnmadd_ps(v83, c_quarter_turn, v72);
        const __m256 v92 = _mm256_fnmadd_ps(v91, c_sqrt_half, v77);
        const __m256 v76 = _mm256_fmadd_ps(v75, c_quarter_turn, v64);
        const __m256 v107 = UNHI(v85, v93);
        _mm_storeu_ps((float *)(run + Q + 16), _mm256_castps256_ps128(v54));
        const __m256 v99 = UNLO(v85, v93);
        const __m256 v82 = _mm256_sub_ps(v71, v73);
        const __m256 v86 = SWAP(v79);
        const __m256 v98 = UNLO(v84, v92);
        const __m256 v87 = _mm256_fmadd_ps(v86, c_quarter_turn, v79);
        const __m256 v100 = PAIRLO(v98, v99);
        _mm_storeu_ps((float *)(run + Q3 + 16), _mm256_extractf128_ps(v54, 1));
        const __m256 v88 = _mm256_fmadd_ps(v87, c_sqrt_half, v76);
        const __m256 v106 = UNHI(v84, v92);
        const __m256 v109 = PAIRHI(v106, v107);
        const __m256 v81 = _mm256_add_ps(v71, v73);
        const __m256 v94 = UNLO(v81, v88);
        _mm_storeu_ps((float *)(run4 + 48), _mm256_castps256_ps128(v100));
        const __m256 v101 = PAIRHI(v98, v99);
        const __m256 v108 = PAIRLO(v106, v107);
        const __m256 v89 = _mm256_fnmadd_ps(v87, c_sqrt_half, v76);
        const __m256 v95 = UNLO(v82, v89);
        _mm_storeu_ps((float *)(run4 + 16), _mm256_castps256_ps128(v101));
        const __m256 v96 = PAIRLO(v94, v95);
        _mm_storeu_ps((float *)(run4 + 2 * Q + 16), _mm256_extractf128_ps(v101, 1));
        const __m256 v103 = UNHI(v82, v89);
        const __m256 v97 = PAIRHI(v94, v95);
        _mm_storeu_ps((float *)(run4 + 2 * Q + 0), _mm256_extractf128_ps(v97, 1));
        _mm_storeu_ps((float *)(run4 + 32), _mm256_castps256_ps128(v96));
        _mm_storeu_ps((float *)(run4 + 2 * Q + 32), _mm256_extractf128_ps(v96, 1));
        _mm_storeu_ps((float *)(run4 + 2 * Q + 48), _mm256_extractf128_ps(v100, 1));
        const __m256 v102 = UNHI(v81, v88);
        const __m256 v104 = PAIRLO(v102, v103);
        _mm_storeu_ps((float *)(run4 + 0), _mm256_castps256_ps128(v97));
        _mm_storeu_ps((float *)(run4 + Q + 32), _mm256_castps256_ps128(v104));
        _mm_storeu_ps((float *)(run4 + Q3 + 48), _mm256_extractf128_ps(v108, 1));
        _mm_storeu_ps((float *)(run4 + Q + 48), _mm256_castps256_ps128(v108));
        _mm_storeu_ps((float *)(run4 + Q3 + 32), _mm256_extractf128_ps(v104, 1));
        const __m256 v105 = PAIRHI(v102, v103);
        _mm_storeu_ps((float *)(run4 + Q3 + 16), _mm256_extractf128_ps(v109, 1));
        _mm_storeu_ps((float *)(run4 + Q + 0), _mm256_castps256_ps128(v105));
        _mm_storeu_ps((float *)(run4 + Q3 + 0), _mm256_extractf128_ps(v105, 1));
        _mm_storeu_ps((float *)(run4 + Q + 16), _mm256_castps256_ps128(v109));
        in += step; tab++;
    }
#pragma GCC unroll 1
    for (int n = nb; n > 0; n--) {
        const char *in4 = in + 4 * S;
        char *run = W + *tab;
        char *run4 = run + 4 * Q;
        const __m256 v1 = _mm256_loadu_ps((const float *)(in + 0));
        const __m256 v5 = _mm256_loadu_ps((const float *)(in4 + 0));
        const __m256 v13 = _mm256_sub_ps(v1, v5);
        const __m256 v58 = _mm256_loadu_ps((const float *)(in + 2 * S + 32));
        const __m256 v62 = _mm256_loadu_ps((const float *)(in4 + 2 * S + 32));
        const __m256 v70 = _mm256_sub_ps(v58, v62);
        const __m256 v78 = SWAP(v70);
        const __m256 v3 = _mm256_loadu_ps((const float *)(in + 2 * S + 0));
        const __m256 v7 = _mm256_loadu_ps((const float *)(in4 + 2 * S + 0));
        const __m256 v15 = _mm256_sub_ps(v3, v7);
        const __m256 v56 = _mm256_loadu_ps((const float *)(in + 32));
        const __m256 v60 = _mm256_loadu_ps((const float *)(in4 + 32));
        const __m256 v68 = _mm256_sub_ps(v56, v60);
        const __m256 v23 = SWAP(v15);
        const __m256 v24 = _mm256_fmadd_ps(v23, c_quarter_turn, v13);
        const __m256 v80 = _mm256_fnmadd_ps(v78, c_quarter_turn, v68);
        const __m256 v2 = _mm256_loadu_ps((const float *)(in + S + 0));
        const __m256 v6 = _mm256_loadu_ps((const float *)(in4 + S + 0));
        const __m256 v11 = _mm256_sub_ps(v2, v6);
        const __m256 v25 = _mm256_fnmadd_ps(v23, c_quarter_turn, v13);
        const __m256 v12 = _mm256_add_ps(v1, v5);
        const __m256 v20 = SWAP(v11);
        const __m256 v14 = _mm256_add_ps(v3, v7);
        const __m256 v90 = SWAP(v80);
        const __m256 v31 = SWAP(v24);
        const __m256 v10 = _mm256_add_ps(v2, v6);
        const __m256 v0 = _mm256_loadu_ps((const float *)(in4 + S3 + 0));
        const __m256 v4 = _mm256_loadu_ps((const float *)(in + S3 + 0));
        const __m256 v8 = _mm256_add_ps(v0, v4);
        const __m256 v32 = _mm256_fmadd_ps(v31, c_quarter_turn, v24);
        const __m256 v9 = _mm256_sub_ps(v0, v4);
        const __m256 v22 = _mm256_fnmadd_ps(v20, c_quarter_turn, v9);
        const __m256 v79 = _mm256_fmadd_ps(v78, c_quarter_turn, v68);
        const __m256 v21 = _mm256_fmadd_ps(v20, c_quarter_turn, v9);
        const __m256 v18 = _mm256_add_ps(v12, v14);
        const __m256 v16 = _mm256_add_ps(v8, v10);
        const __m256 v34 = _mm256_fnmadd_ps(v32, c_sqrt_half, v21);
        const __m256 v33 = _mm256_fmadd_ps(v32, c_sqrt_half, v21);
        const __m256 v19 = _mm256_sub_ps(v12, v14);
        const __m256 v26 = _mm256_add_ps(v16, v18);
        const __m256 v28 = SWAP(v19);
        const __m256 v35 = SWAP(v25);
        const __m256 v39 = UNLO(v26, v33);
        const __m256 v47 = UNHI(v26, v33);
        const __m256 v27 = _mm256_sub_ps(v16, v18);
        const __m256 v17 = _mm256_sub_ps(v8, v10);
        const __m256 v29 = _mm256_fmadd_ps(v28, c_quarter_turn, v17);
        const __m256 v67 = _mm256_add_ps(v56, v60);
        const __m256 v30 = _mm256_fnmadd_ps(v28, c_quarter_turn, v17);
        const __m256 v36 = _mm256_fnmadd_ps(v35, c_quarter_turn, v25);
        const __m256 v37 = _mm256_fnmadd_ps(v36, c_sqrt_half, v22);
        const __m256 v38 = _mm256_fmadd_ps(v36, c_sqrt_half, v22);
        const __m256 v43 = UNLO(v29, v37);
        const __m256 v44 = UNLO(v30, v38);
        const __m256 v48 = UNHI(v27, v34);
        const __m256 v40 = UNLO(v27, v34);
        const __m256 v51 = UNHI(v29, v37);
        const __m256 v42 = PAIRHI(v39, v40);
        const __m256 v52 = UNHI(v30, v38);
        const __m256 v41 = PAIRLO(v39, v40);
        const __m256 v46 = PAIRHI(v43, v44);
        const __m256 v49 = PAIRLO(v47, v48);
        _mm_storeu_ps((float *)(run + 2 * Q + 32), _mm256_extractf128_ps(v41, 1));
        _mm_storeu_ps((float *)(run + 2 * Q + 16), _mm256_extractf128_ps(v46, 1));
        const __m256 v53 = PAIRLO(v51, v52);
        _mm_storeu_ps((float *)(run + 0), _mm256_castps256_ps128(v42));
        const __m256 v50 = PAIRHI(v47, v48);
        _mm_storeu_ps((float *)(run + 32), _mm256_castps256_ps128(v41));
        const __m256 v45 = PAIRLO(v43, v44);
        const __m256 v69 = _mm256_add_ps(v58, v62);
        _mm_storeu_ps((float *)(run + 2 * Q + 48), _mm256_extractf128_ps(v45, 1));
        _mm_storeu_ps((float *)(run + 2 * Q + 0), _mm256_extractf128_ps(v42, 1));
        _mm_storeu_ps((float *)(run + 16), _mm256_castps256_ps128(v46));
        const __m256 v57 = _mm256_loadu_ps((const float *)(in + S + 32));
        const __m256 v61 = _mm256_loadu_ps((const float *)(in4 + S + 32));
        const __m256 v65 = _mm256_add_ps(v57, v61);
        const __m256 v54 = PAIRHI(v51, v52);
        _mm_storeu_ps((float *)(run + 48), _mm256_castps256_ps128(v45));
        _mm_storeu_ps((float *)(run + Q + 32), _mm256_castps256_ps128(v49));
        const __m256 v66 = _mm256_sub_ps(v57, v61);
        _mm_storeu_ps((float *)(run + Q3 + 48), _mm256_extractf128_ps(v53, 1));
        const __m256 v74 = _mm256_sub_ps(v67, v69);
        const __m256 v55 = _mm256_loadu_ps((const float *)(in4 + S3 + 32));
        const __m256 v59 = _mm256_loadu_ps((const float *)(in + S3 + 32));
        const __m256 v63 = _mm256_add_ps(v55, v59);
        _mm_storeu_ps((float *)(run + Q + 0), _mm256_castps256_ps128(v50));
        _mm_storeu_ps((float *)(run + Q3 + 32), _mm256_extractf128_ps(v49, 1));
        const __m256 v73 = _mm256_add_ps(v67, v69);
        _mm_storeu_ps((float *)(run + Q + 48), _mm256_castps256_ps128(v53));
        const __m256 v64 = _mm256_sub_ps(v55, v59);
        const __m256 v75 = SWAP(v66);
        const __m256 v91 = _mm256_fnmadd_ps(v90, c_quarter_turn, v80);
        const __m256 v71 = _mm256_add_ps(v63, v65);
        const __m256 v77 = _mm256_fnmadd_ps(v75, c_quarter_turn, v64);
        const __m256 v83 = SWAP(v74);
        _mm_storeu_ps((float *)(run + Q3 + 0), _mm256_extractf128_ps(v50, 1));
        const __m256 v72 = _mm256_sub_ps(v63, v65);
        const __m256 v93 = _mm256_fmadd_ps(v91, c_sqrt_half, v77);
        const __m256 v84 = _mm256_fmadd_ps(v83, c_quarter_turn, v72);
        const __m256 v85 = _mm256_fnmadd_ps(v83, c_quarter_turn, v72);
        const __m256 v92 = _mm256_fnmadd_ps(v91, c_sqrt_half, v77);
        const __m256 v76 = _mm256_fmadd_ps(v75, c_quarter_turn, v64);
        const __m256 v107 = UNHI(v85, v93);
        _mm_storeu_ps((float *)(run + Q + 16), _mm256_castps256_ps128(v54));
        const __m256 v99 = UNLO(v85, v93);
        const __m256 v82 = _mm256_sub_ps(v71, v73);
        const __m256 v86 = SWAP(v79);
        const __m256 v98 = UNLO(v84, v92);
        const __m256 v87 = _mm256_fmadd_ps(v86, c_quarter_turn, v79);
        const __m256 v100 = PAIRLO(v98, v99);
        _mm_storeu_ps((float *)(run + Q3 + 16), _mm256_extractf128_ps(v54, 1));
        const __m256 v88 = _mm256_fmadd_ps(v87, c_sqrt_half, v76);
        const __m256 v106 = UNHI(v84, v92);
        const __m256 v109 = PAIRHI(v106, v107);
        const __m256 v81 = _mm256_add_ps(v71, v73);
        const __m256 v94 = UNLO(v81, v88);
        _mm_storeu_ps((float *)(run4 + 48), _mm256_castps256_ps128(v100));
        const __m256 v101 = PAIRHI(v98, v99);
        const __m256 v108 = PAIRLO(v106, v107);
        const __m256 v89 = _mm256_fnmadd_ps(v87, c_sqrt_half, v76);
        const __m256 v95 = UNLO(v82, v89);
        _mm_storeu_ps((float *)(run4 + 16), _mm256_castps256_ps128(v101));
        const __m256 v96 = PAIRLO(v94, v95);
        _mm_storeu_ps((float *)(run4 + 2 * Q + 16), _mm256_extractf128_ps(v101, 1));
        const __m256 v103 = UNHI(v82, v89);
        const __m256 v97 = PAIRHI(v94, v95);
        _mm_storeu_ps((float *)(run4 + 2 * Q + 0), _mm256_extractf128_ps(v97, 1));
        _mm_storeu_ps((float *)(run4 + 32), _mm256_castps256_ps128(v96));
        _mm_storeu_ps((float *)(run4 + 2 * Q + 32), _mm256_extractf128_ps(v96, 1));
        _mm_storeu_ps((float *)(run4 + 2 * Q + 48), _mm256_extractf128_ps(v100, 1));
        const __m256 v102 = UNHI(v81, v88);
        const __m256 v104 = PAIRLO(v102, v103);
        _mm_storeu_ps((float *)(run4 + 0), _mm256_castps256_ps128(v97));
        _mm_storeu_ps((float *)(run4 + Q + 32), _mm256_castps256_ps128(v104));
        _mm_storeu_ps((float *)(run4 + Q3 + 48), _mm256_extractf128_ps(v108, 1));
        _mm_storeu_ps((float *)(run4 + Q + 48), _mm256_castps256_ps128(v108));
        _mm_storeu_ps((float *)(run4 + Q3 + 32), _mm256_extractf128_ps(v104, 1));
        const __m256 v105 = PAIRHI(v102, v103);
        _mm_storeu_ps((float *)(run4 + Q3 + 16), _mm256_extractf128_ps(v109, 1));
        _mm_storeu_ps((float *)(run4 + Q + 0), _mm256_castps256_ps128(v105));
        _mm_storeu_ps((float *)(run4 + Q3 + 0), _mm256_extractf128_ps(v105, 1));
        _mm_storeu_ps((float *)(run4 + Q + 16), _mm256_castps256_ps128(v109));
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
            const __m256 v6 = _mm256_loadu_ps((const float *)(io + S3 + 0));
            const __m256 v10 = _mm256_loadu_ps((const float *)(io4 + S + 0));
            const __m256 v33 = _mm256_add_ps(v6, v10);
            const __m256 v7 = _mm256_loadu_ps((const float *)(io + S3 + 32));
            const __m256 v11 = _mm256_loadu_ps((const float *)(io4 + S + 32));
            const __m256 v36 = _mm256_sub_ps(v7, v11);
            const __m256 v2 = _mm256_loadu_ps((const float *)(io + S + 0));
            const __m256 v14 = _mm256_loadu_ps((const float *)(io4 + S3 + 0));
            const __m256 v25 = _mm256_add_ps(v2, v14);
            const __m256 v3 = _mm256_loadu_ps((const float *)(io + S + 32));
            const __m256 v15 = _mm256_loadu_ps((const float *)(io4 + S3 + 32));
            const __m256 v28 = _mm256_sub_ps(v3, v15);
            const __m256 v9 = _mm256_loadu_ps((const float *)(io4 + 32));
            const __m256 v23 = _mm256_loadu_ps((const float *)(tw + 224));
            const __m256 v63 = _mm256_mul_ps(v9, v23);
            const __m256 v19 = _mm256_loadu_ps((const float *)(tw + 96));
            const __m256 v40 = _mm256_fmadd_ps(v19, v33, v36);
            const __m256 v35 = _mm256_sub_ps(v6, v10);
            const __m256 v34 = _mm256_add_ps(v7, v11);
            const __m256 v39 = _mm256_fnmadd_ps(v19, v34, v35);
            const __m256 v27 = _mm256_sub_ps(v2, v14);
            const __m256 v17 = _mm256_loadu_ps((const float *)(tw + 32));
            const __m256 v32 = _mm256_fmadd_ps(v17, v25, v28);
            const __m256 v26 = _mm256_add_ps(v3, v15);
            const __m256 v38 = _mm256_fmadd_ps(v19, v35, v34);
            const __m256 v8 = _mm256_loadu_ps((const float *)(io4 + 0));
            const __m256 v24 = _mm256_loadu_ps((const float *)(tw + 256));
            const __m256 v64 = _mm256_fmadd_ps(v8, v24, v63);
            const __m256 v61 = _mm256_mul_ps(v8, v23);
            const __m256 v29 = _mm256_fnmadd_ps(v17, v28, v25);
            const __m256 v37 = _mm256_fnmadd_ps(v19, v36, v33);
            const __m256 v31 = _mm256_fnmadd_ps(v17, v26, v27);
            const __m256 v30 = _mm256_fmadd_ps(v17, v27, v26);
            const __m256 v18 = _mm256_loadu_ps((const float *)(tw + 64));
            const __m256 v48 = _mm256_fnmadd_ps(v18, v40, v32);
            const __m256 v5 = _mm256_loadu_ps((const float *)(io + 2 * S + 32));
            const __m256 v13 = _mm256_loadu_ps((const float *)(io4 + 2 * S + 32));
            const __m256 v54 = _mm256_add_ps(v5, v13);
            const __m256 v43 = _mm256_fnmadd_ps(v18, v37, v29);
            const __m256 v41 = _mm256_fmadd_ps(v18, v37, v29);
            const __m256 v46 = _mm256_fmadd_ps(v18, v40, v32);
            const __m256 v56 = _mm256_sub_ps(v5, v13);
            const __m256 v42 = _mm256_fmadd_ps(v18, v38, v30);
            const __m256 v47 = _mm256_fnmadd_ps(v18, v39, v31);
            const __m256 v4 = _mm256_loadu_ps((const float *)(io + 2 * S + 0));
            const __m256 v12 = _mm256_loadu_ps((const float *)(io4 + 2 * S + 0));
            const __m256 v55 = _mm256_sub_ps(v4, v12);
            const __m256 v53 = _mm256_add_ps(v4, v12);
            const __m256 v45 = _mm256_fmadd_ps(v18, v39, v31);
            const __m256 v44 = _mm256_fnmadd_ps(v18, v38, v30);
            const __m256 v62 = _mm256_fnmadd_ps(v9, v24, v61);
            const __m256 v0 = _mm256_loadu_ps((const float *)(io + 0));
            const __m256 v67 = _mm256_sub_ps(v62, v0);
            const __m256 v22 = _mm256_loadu_ps((const float *)(tw + 192));
            const __m256 v58 = _mm256_fmadd_ps(v22, v55, v54);
            const __m256 v59 = _mm256_fnmadd_ps(v22, v54, v55);
            const __m256 v65 = _mm256_add_ps(v62, v0);
            const __m256 v57 = _mm256_fnmadd_ps(v22, v56, v53);
            const __m256 v60 = _mm256_fmadd_ps(v22, v53, v56);
            const __m256 v21 = _mm256_loadu_ps((const float *)(tw + 160));
            const __m256 v69 = _mm256_fmadd_ps(v21, v57, v65);
            const __m256 v71 = _mm256_fnmadd_ps(v21, v57, v65);
            const __m256 v49 = _mm256_add_ps(v43, v46);
            const __m256 v1 = _mm256_loadu_ps((const float *)(io + 32));
            const __m256 v66 = _mm256_add_ps(v64, v1);
            const __m256 v68 = _mm256_sub_ps(v64, v1);
            const __m256 v52 = _mm256_add_ps(v44, v45);
            const __m256 v50 = _mm256_sub_ps(v44, v45);
            const __m256 v51 = _mm256_sub_ps(v43, v46);
            const __m256 v16 = _mm256_loadu_ps((const float *)(tw + 0));
            const __m256 v79 = _mm256_fnmadd_ps(v16, v41, v69);
            const __m256 v77 = _mm256_fmadd_ps(v16, v41, v69);
            _mm256_storeu_ps((float *)(io4 + 0), v79);
            const __m256 v74 = _mm256_fnmsub_ps(v21, v59, v68);
            const __m256 v70 = _mm256_fmadd_ps(v21, v58, v66);
            const __m256 v72 = _mm256_fnmadd_ps(v21, v58, v66);
            const __m256 v76 = _mm256_fmsub_ps(v21, v59, v68);
            const __m256 v78 = _mm256_fmadd_ps(v16, v42, v70);
            const __m256 v80 = _mm256_fnmadd_ps(v16, v42, v70);
            const __m256 v20 = _mm256_loadu_ps((const float *)(tw + 128));
            const __m256 v88 = _mm256_fnmadd_ps(v20, v50, v74);
            _mm256_storeu_ps((float *)(io4 + 32), v80);
            const __m256 v75 = _mm256_fnmsub_ps(v21, v60, v67);
            _mm256_storeu_ps((float *)(io + 0), v77);
            _mm256_storeu_ps((float *)(io + 32), v78);
            const __m256 v90 = _mm256_fmadd_ps(v20, v52, v76);
            const __m256 v91 = _mm256_fnmadd_ps(v20, v51, v75);
            _mm256_storeu_ps((float *)(io4 + S + 32), v88);
            const __m256 v84 = _mm256_fmadd_ps(v16, v47, v72);
            const __m256 v92 = _mm256_fnmadd_ps(v20, v52, v76);
            const __m256 v89 = _mm256_fmadd_ps(v20, v51, v75);
            const __m256 v73 = _mm256_fmsub_ps(v21, v60, v67);
            const __m256 v83 = _mm256_fnmadd_ps(v16, v48, v71);
            const __m256 v87 = _mm256_fnmadd_ps(v20, v49, v73);
            _mm256_storeu_ps((float *)(io4 + S + 0), v87);
            const __m256 v81 = _mm256_fmadd_ps(v16, v48, v71);
            _mm256_storeu_ps((float *)(io + S3 + 0), v91);
            _mm256_storeu_ps((float *)(io + S3 + 32), v92);
            const __m256 v86 = _mm256_fmadd_ps(v20, v50, v74);
            _mm256_storeu_ps((float *)(io4 + S3 + 0), v89);
            _mm256_storeu_ps((float *)(io4 + S3 + 32), v90);
            const __m256 v82 = _mm256_fnmadd_ps(v16, v47, v72);
            _mm256_storeu_ps((float *)(io4 + 2 * S + 0), v83);
            _mm256_storeu_ps((float *)(io4 + 2 * S + 32), v84);
            _mm256_storeu_ps((float *)(io + 2 * S + 32), v82);
            const __m256 v85 = _mm256_fmadd_ps(v20, v49, v73);
            _mm256_storeu_ps((float *)(io + 2 * S + 0), v81);
            _mm256_storeu_ps((float *)(io + S + 32), v86);
            _mm256_storeu_ps((float *)(io + S + 0), v85);
            io += 64; io4 += 64; tw += 288;
        }
        if (!--G) return;
        io += 7 * S; io4 += 7 * S; tw = t0;
    }
}
static inline __attribute__((always_inline)) void last(const char *in, char *out, const char *tw, size_t S)
{
    const char *in4 = in + 4 * S;
    char *out4 = out + 4 * S;
    const size_t S3 = 3 * S;
#pragma GCC unroll 1
    for (size_t i = S / 64; i; i--) {
        const __m256 v6 = _mm256_loadu_ps((const float *)(in + S3 + 0));
        const __m256 v10 = _mm256_loadu_ps((const float *)(in4 + S + 0));
        const __m256 v33 = _mm256_add_ps(v6, v10);
        const __m256 v7 = _mm256_loadu_ps((const float *)(in + S3 + 32));
        const __m256 v11 = _mm256_loadu_ps((const float *)(in4 + S + 32));
        const __m256 v36 = _mm256_sub_ps(v7, v11);
        const __m256 v2 = _mm256_loadu_ps((const float *)(in + S + 0));
        const __m256 v14 = _mm256_loadu_ps((const float *)(in4 + S3 + 0));
        const __m256 v25 = _mm256_add_ps(v2, v14);
        const __m256 v3 = _mm256_loadu_ps((const float *)(in + S + 32));
        const __m256 v15 = _mm256_loadu_ps((const float *)(in4 + S3 + 32));
        const __m256 v28 = _mm256_sub_ps(v3, v15);
        const __m256 v9 = _mm256_loadu_ps((const float *)(in4 + 32));
        const __m256 v23 = _mm256_loadu_ps((const float *)(tw + 224));
        const __m256 v63 = _mm256_mul_ps(v9, v23);
        const __m256 v19 = _mm256_loadu_ps((const float *)(tw + 96));
        const __m256 v40 = _mm256_fmadd_ps(v19, v33, v36);
        const __m256 v35 = _mm256_sub_ps(v6, v10);
        const __m256 v34 = _mm256_add_ps(v7, v11);
        _m_prefetchw((void *)(out + 64));
        const __m256 v39 = _mm256_fnmadd_ps(v19, v34, v35);
        const __m256 v27 = _mm256_sub_ps(v2, v14);
        const __m256 v17 = _mm256_loadu_ps((const float *)(tw + 32));
        const __m256 v32 = _mm256_fmadd_ps(v17, v25, v28);
        const __m256 v26 = _mm256_add_ps(v3, v15);
        const __m256 v38 = _mm256_fmadd_ps(v19, v35, v34);
        const __m256 v8 = _mm256_loadu_ps((const float *)(in4 + 0));
        const __m256 v24 = _mm256_loadu_ps((const float *)(tw + 256));
        const __m256 v64 = _mm256_fmadd_ps(v8, v24, v63);
        const __m256 v61 = _mm256_mul_ps(v8, v23);
        const __m256 v29 = _mm256_fnmadd_ps(v17, v28, v25);
        const __m256 v37 = _mm256_fnmadd_ps(v19, v36, v33);
        _m_prefetchw((void *)(out + S + 64));
        const __m256 v31 = _mm256_fnmadd_ps(v17, v26, v27);
        const __m256 v30 = _mm256_fmadd_ps(v17, v27, v26);
        const __m256 v18 = _mm256_loadu_ps((const float *)(tw + 64));
        const __m256 v48 = _mm256_fnmadd_ps(v18, v40, v32);
        const __m256 v5 = _mm256_loadu_ps((const float *)(in + 2 * S + 32));
        const __m256 v13 = _mm256_loadu_ps((const float *)(in4 + 2 * S + 32));
        const __m256 v54 = _mm256_add_ps(v5, v13);
        const __m256 v43 = _mm256_fnmadd_ps(v18, v37, v29);
        const __m256 v41 = _mm256_fmadd_ps(v18, v37, v29);
        const __m256 v46 = _mm256_fmadd_ps(v18, v40, v32);
        const __m256 v56 = _mm256_sub_ps(v5, v13);
        const __m256 v42 = _mm256_fmadd_ps(v18, v38, v30);
        _m_prefetchw((void *)(out + 2 * S + 64));
        const __m256 v47 = _mm256_fnmadd_ps(v18, v39, v31);
        const __m256 v4 = _mm256_loadu_ps((const float *)(in + 2 * S + 0));
        const __m256 v12 = _mm256_loadu_ps((const float *)(in4 + 2 * S + 0));
        const __m256 v55 = _mm256_sub_ps(v4, v12);
        const __m256 v53 = _mm256_add_ps(v4, v12);
        const __m256 v45 = _mm256_fmadd_ps(v18, v39, v31);
        const __m256 v44 = _mm256_fnmadd_ps(v18, v38, v30);
        const __m256 v62 = _mm256_fnmadd_ps(v9, v24, v61);
        const __m256 v0 = _mm256_loadu_ps((const float *)(in + 0));
        const __m256 v67 = _mm256_sub_ps(v62, v0);
        const __m256 v22 = _mm256_loadu_ps((const float *)(tw + 192));
        const __m256 v58 = _mm256_fmadd_ps(v22, v55, v54);
        const __m256 v59 = _mm256_fnmadd_ps(v22, v54, v55);
        _m_prefetchw((void *)(out + S3 + 64));
        const __m256 v65 = _mm256_add_ps(v62, v0);
        const __m256 v57 = _mm256_fnmadd_ps(v22, v56, v53);
        const __m256 v60 = _mm256_fmadd_ps(v22, v53, v56);
        const __m256 v21 = _mm256_loadu_ps((const float *)(tw + 160));
        const __m256 v69 = _mm256_fmadd_ps(v21, v57, v65);
        const __m256 v71 = _mm256_fnmadd_ps(v21, v57, v65);
        const __m256 v49 = _mm256_add_ps(v43, v46);
        const __m256 v1 = _mm256_loadu_ps((const float *)(in + 32));
        const __m256 v66 = _mm256_add_ps(v64, v1);
        const __m256 v68 = _mm256_sub_ps(v64, v1);
        const __m256 v52 = _mm256_add_ps(v44, v45);
        _m_prefetchw((void *)(out4 + 64));
        const __m256 v50 = _mm256_sub_ps(v44, v45);
        const __m256 v51 = _mm256_sub_ps(v43, v46);
        const __m256 v16 = _mm256_loadu_ps((const float *)(tw + 0));
        const __m256 v79 = _mm256_fnmadd_ps(v16, v41, v69);
        const __m256 v77 = _mm256_fmadd_ps(v16, v41, v69);
        _mm256_storeu_ps((float *)(out4 + 0), v79);
        const __m256 v74 = _mm256_fnmsub_ps(v21, v59, v68);
        const __m256 v70 = _mm256_fmadd_ps(v21, v58, v66);
        const __m256 v72 = _mm256_fnmadd_ps(v21, v58, v66);
        const __m256 v76 = _mm256_fmsub_ps(v21, v59, v68);
        _m_prefetchw((void *)(out4 + S + 64));
        const __m256 v78 = _mm256_fmadd_ps(v16, v42, v70);
        const __m256 v80 = _mm256_fnmadd_ps(v16, v42, v70);
        const __m256 v20 = _mm256_loadu_ps((const float *)(tw + 128));
        const __m256 v88 = _mm256_fnmadd_ps(v20, v50, v74);
        _mm256_storeu_ps((float *)(out4 + 32), v80);
        const __m256 v75 = _mm256_fnmsub_ps(v21, v60, v67);
        _mm256_storeu_ps((float *)(out + 0), v77);
        _mm256_storeu_ps((float *)(out + 32), v78);
        const __m256 v90 = _mm256_fmadd_ps(v20, v52, v76);
        const __m256 v91 = _mm256_fnmadd_ps(v20, v51, v75);
        _m_prefetchw((void *)(out4 + 2 * S + 64));
        _mm256_storeu_ps((float *)(out4 + S + 32), v88);
        const __m256 v84 = _mm256_fmadd_ps(v16, v47, v72);
        const __m256 v92 = _mm256_fnmadd_ps(v20, v52, v76);
        const __m256 v89 = _mm256_fmadd_ps(v20, v51, v75);
        const __m256 v73 = _mm256_fmsub_ps(v21, v60, v67);
        const __m256 v83 = _mm256_fnmadd_ps(v16, v48, v71);
        const __m256 v87 = _mm256_fnmadd_ps(v20, v49, v73);
        _mm256_storeu_ps((float *)(out4 + S + 0), v87);
        const __m256 v81 = _mm256_fmadd_ps(v16, v48, v71);
        _m_prefetchw((void *)(out4 + S3 + 64));
        _mm256_storeu_ps((float *)(out + S3 + 0), v91);
        _mm256_storeu_ps((float *)(out + S3 + 32), v92);
        const __m256 v86 = _mm256_fmadd_ps(v20, v50, v74);
        _mm256_storeu_ps((float *)(out4 + S3 + 0), v89);
        _mm256_storeu_ps((float *)(out4 + S3 + 32), v90);
        const __m256 v82 = _mm256_fnmadd_ps(v16, v47, v72);
        _mm256_storeu_ps((float *)(out4 + 2 * S + 0), v83);
        _mm256_storeu_ps((float *)(out4 + 2 * S + 32), v84);
        _mm256_storeu_ps((float *)(out + 2 * S + 32), v82);
        const __m256 v85 = _mm256_fmadd_ps(v20, v49, v73);
        _mm256_storeu_ps((float *)(out + 2 * S + 0), v81);
        _mm256_storeu_ps((float *)(out + S + 32), v86);
        _mm256_storeu_ps((float *)(out + S + 0), v85);
        in += 64; in4 += 64; out += 64; out4 += 64; tw += 288;
    }
}

void zcp_block_8x8x8_bwd_avx2_f32(const char *in, char *B, const size_t *tab, size_t S, size_t step, int na, int rows, const zcp_block_t *b, const zcp_block_t *end, char *W, const char *tw)
{
    for (; b < end; b++) {
        const int t = b->turned;
        first(in + b->line, B, tab + t * rows, S, 4096, step, na - t, rows - na + t);
        middle8(B, tw, 64, 64);
        for (int u = 0; u < b->n; u++) last(B + b->from[u], W + b->to[u], tw + 288, 512);
    }
}
