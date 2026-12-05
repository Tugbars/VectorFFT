/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix3_z_tmg_bwd_avx2 - a middle stage of ZTURN-T, of radix 3: combines 3 adjacent runs of the
 * work plane into one, in place.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   The plane holds runs of Ls complex elements side by side. One call runs Gs groups: in each, 3
 *   adjacent runs become one run of 3 x Ls elements, in place. For each of the `count` columns of
 *   a run, leg l, for l = 1..2, is multiplied by its twiddle, and then the backward DFT of the 3
 *   legs is taken. Not normalized.
 *   tw_re is one stream for the stage: for each group of 4 columns, 2 records of 4 cosines and
 *   then 4 sines. The twiddle varies along a run and is the same in every group, so the stream
 *   starts again for each group. The caller passes the table conjugated. tw_im is not used.
 *   A kernel of the interleaved library: the caller's data is interleaved complex, and the work
 *   plane of ZTURN-T is in blocks of 4 real parts and then 4 imaginary parts.
 *   count must be a multiple of 4: the loop takes 4 columns for each iteration.
 *
 * Figures, one iteration of the column loop: 4 columns
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             20: 6 add/sub, 4 mul, 10 fused multiply-add, 0 sign flips
 *   shuffles               0
 *   loads / stores         10 / 6
 *   values alive at once   11 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 3 --zp-tmgb --isa avx2 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static __attribute__((always_inline)) inline void _ztmg3b_body(
    const double * zin, double * zout,
    const double *tw_re, size_t Ls, size_t count)
{
    for (size_t k = 0; k + 4 <= count; k += 4) {
        /* ZBlockSplit load edge */
        const __m256d lane_re_0 = _mm256_loadu_pd(&zin[2*(size_t)k]);
        const __m256d lane_im_0 = _mm256_loadu_pd(&zin[2*(size_t)k + 4]);
        const __m256d lane_re_1 = _mm256_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m256d lane_im_1 = _mm256_loadu_pd(&zin[2*((size_t)1*Ls + k) + 4]);
        const __m256d lane_re_2 = _mm256_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m256d lane_im_2 = _mm256_loadu_pd(&zin[2*((size_t)2*Ls + k) + 4]);
        /* SU-scheduled body (pipeline) */
        const __m256d t16 = _mm256_set1_pd(0.49999999999999978);
        const __m256d t0 = _mm256_set1_pd(0.86602540378443871);
        const __m256d t1 = lane_re_2;
        const __m256d t2 = _mm256_loadu_pd(&tw_re[4*(size_t)k + 12]);
        const __m256d t3 = lane_im_2;
        const __m256d t4 = _mm256_loadu_pd(&tw_re[4*(size_t)k + 8]);
        const __m256d t5 = _mm256_fnmadd_pd(t3, t2, _mm256_mul_pd(t1, t4));
        const __m256d t6 = _mm256_fmadd_pd(t1, t2, _mm256_mul_pd(t3, t4));
        const __m256d t7 = lane_re_1;
        const __m256d t8 = _mm256_loadu_pd(&tw_re[4*(size_t)k + 4]);
        const __m256d t9 = lane_im_1;
        const __m256d t10 = _mm256_loadu_pd(&tw_re[4*(size_t)k + 0]);
        const __m256d t11 = _mm256_fnmadd_pd(t9, t8, _mm256_mul_pd(t7, t10));
        const __m256d t12 = _mm256_fmadd_pd(t7, t8, _mm256_mul_pd(t9, t10));
        const __m256d t17 = _mm256_add_pd(t5, t11);
        const __m256d t25 = _mm256_add_pd(t6, t12);
        const __m256d t13 = _mm256_sub_pd(t12, t6);
        const __m256d t22 = _mm256_sub_pd(t11, t5);
        const __m256d t19 = lane_re_0;
        const __m256d t32 = _mm256_add_pd(t17, t19);
        const __m256d t34 = _mm256_fnmadd_pd(t16, t17, t19);
        const __m256d t40 = _mm256_fmadd_pd(t0, t13, t34);
        const __m256d t42 = _mm256_fnmadd_pd(t0, t13, t34);
        const __m256d t27 = lane_im_0;
        const __m256d t33 = _mm256_add_pd(t25, t27);
        const __m256d t36 = _mm256_fnmadd_pd(t16, t25, t27);
        const __m256d t41 = _mm256_fnmadd_pd(t0, t22, t36);
        const __m256d t43 = _mm256_fmadd_pd(t0, t22, t36);
        /* ZBlockSplit store edge */
        _mm256_storeu_pd(&zout[2*(size_t)k], t32);
        _mm256_storeu_pd(&zout[2*(size_t)k + 4], t33);
        _mm256_storeu_pd(&zout[2*((size_t)1*Ls + k)], t42);
        _mm256_storeu_pd(&zout[2*((size_t)1*Ls + k) + 4], t43);
        _mm256_storeu_pd(&zout[2*((size_t)2*Ls + k)], t40);
        _mm256_storeu_pd(&zout[2*((size_t)2*Ls + k) + 4], t41);
    }
}

__attribute__((target("avx2,fma")))
void radix3_z_tmg_bwd_avx2(
    const double *            zin,
    const double *            zin_unused,
    double       *            zout,
    double       *            zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin; (void)zin_unused; (void)zout_unused; (void)tw_im;
    (void)OLs; (void)OGs;
    double *bp = zout;
    const double *twg = tw_re;
    for (size_t g = 0; g < Gs; g++) {
        _ztmg3b_body(bp, bp, twg, Ls, count);
        bp += 2 * (size_t)3 * Ls;
        /* ZTURN-T: the cursor RESETS per group (CONTRACT.md 3) */
    }
}
