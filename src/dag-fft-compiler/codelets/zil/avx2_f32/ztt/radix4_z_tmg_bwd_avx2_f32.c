/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix4_z_tmg_bwd_avx2_f32 - a middle stage of ZTURN-T, of radix 4: combines 4 adjacent runs of
 * the work plane into one, in place.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   The plane holds runs of Ls complex elements side by side. One call runs Gs groups: in each, 4
 *   adjacent runs become one run of 4 x Ls elements, in place. For each of the `count` columns of
 *   a run, leg l, for l = 1..3, is multiplied by its twiddle, and then the backward DFT of the 4
 *   legs is taken. Not normalized.
 *   tw_re is one stream for the stage: for each group of 8 columns, 3 records of 8 cosines and
 *   then 8 sines. The twiddle varies along a run and is the same in every group, so the stream
 *   starts again for each group. The caller passes the table conjugated. tw_im is not used.
 *   A kernel of the interleaved library: the caller's data is interleaved complex, and the work
 *   plane of ZTURN-T is in blocks of 8 real parts and then 8 imaginary parts.
 *   count must be a multiple of 8: the loop takes 8 columns for each iteration.
 *
 * Figures, one iteration of the column loop: 8 columns
 *   register width         256 bits (ymm): 8 floats in a register, 16 registers
 *   arithmetic             28: 16 add/sub, 6 mul, 6 fused multiply-add, 0 sign flips
 *   shuffles               0
 *   loads / stores         14 / 8
 *   values alive at once   11 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 4 --zp-tmgb --isa avx2_f32 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static __attribute__((always_inline)) inline void _ztmg4b_body(
    const float * zin, float * zout,
    const float *tw_re, size_t Ls, size_t count)
{
    for (size_t k = 0; k + 8 <= count; k += 8) {
        /* ZBlockSplit load edge */
        const __m256 lane_re_0 = _mm256_loadu_ps(&zin[2*(size_t)k]);
        const __m256 lane_im_0 = _mm256_loadu_ps(&zin[2*(size_t)k + 8]);
        const __m256 lane_re_1 = _mm256_loadu_ps(&zin[2*((size_t)1*Ls + k)]);
        const __m256 lane_im_1 = _mm256_loadu_ps(&zin[2*((size_t)1*Ls + k) + 8]);
        const __m256 lane_re_2 = _mm256_loadu_ps(&zin[2*((size_t)2*Ls + k)]);
        const __m256 lane_im_2 = _mm256_loadu_ps(&zin[2*((size_t)2*Ls + k) + 8]);
        const __m256 lane_re_3 = _mm256_loadu_ps(&zin[2*((size_t)3*Ls + k)]);
        const __m256 lane_im_3 = _mm256_loadu_ps(&zin[2*((size_t)3*Ls + k) + 8]);
        /* SU-scheduled body (pipeline) */
        const __m256 t0 = lane_re_3;
        const __m256 t1 = _mm256_loadu_ps(&tw_re[6*(size_t)k + 32]);
        const __m256 t2 = lane_im_3;
        const __m256 t3 = _mm256_loadu_ps(&tw_re[6*(size_t)k + 40]);
        const __m256 t4 = _mm256_fnmadd_ps(t2, t3, _mm256_mul_ps(t0, t1));
        const __m256 t5 = _mm256_fmadd_ps(t0, t3, _mm256_mul_ps(t2, t1));
        const __m256 t9 = lane_re_1;
        const __m256 t10 = _mm256_loadu_ps(&tw_re[6*(size_t)k + 0]);
        const __m256 t11 = lane_im_1;
        const __m256 t12 = _mm256_loadu_ps(&tw_re[6*(size_t)k + 8]);
        const __m256 t13 = _mm256_fnmadd_ps(t11, t12, _mm256_mul_ps(t9, t10));
        const __m256 t14 = _mm256_fmadd_ps(t9, t12, _mm256_mul_ps(t11, t10));
        const __m256 t16 = _mm256_sub_ps(t14, t5);
        const __m256 t18 = _mm256_sub_ps(t13, t4);
        const __m256 t35 = _mm256_add_ps(t5, t14);
        const __m256 t36 = _mm256_add_ps(t4, t13);
        const __m256 t20 = lane_re_2;
        const __m256 t21 = _mm256_loadu_ps(&tw_re[6*(size_t)k + 16]);
        const __m256 t22 = lane_im_2;
        const __m256 t23 = _mm256_loadu_ps(&tw_re[6*(size_t)k + 24]);
        const __m256 t24 = _mm256_fnmadd_ps(t22, t23, _mm256_mul_ps(t20, t21));
        const __m256 t25 = _mm256_fmadd_ps(t20, t23, _mm256_mul_ps(t22, t21));
        const __m256 t27 = lane_re_0;
        const __m256 t31 = _mm256_sub_ps(t27, t24);
        const __m256 t32 = _mm256_add_ps(t16, t31);
        const __m256 t43 = _mm256_sub_ps(t31, t16);
        const __m256 t39 = _mm256_add_ps(t24, t27);
        const __m256 t40 = _mm256_sub_ps(t39, t36);
        const __m256 t45 = _mm256_add_ps(t36, t39);
        const __m256 t28 = lane_im_0;
        const __m256 t29 = _mm256_sub_ps(t28, t25);
        const __m256 t34 = _mm256_sub_ps(t29, t18);
        const __m256 t44 = _mm256_add_ps(t18, t29);
        const __m256 t38 = _mm256_add_ps(t25, t28);
        const __m256 t42 = _mm256_sub_ps(t38, t35);
        const __m256 t46 = _mm256_add_ps(t35, t38);
        /* ZBlockSplit store edge */
        _mm256_storeu_ps(&zout[2*(size_t)k], t45);
        _mm256_storeu_ps(&zout[2*(size_t)k + 8], t46);
        _mm256_storeu_ps(&zout[2*((size_t)1*Ls + k)], t43);
        _mm256_storeu_ps(&zout[2*((size_t)1*Ls + k) + 8], t44);
        _mm256_storeu_ps(&zout[2*((size_t)2*Ls + k)], t40);
        _mm256_storeu_ps(&zout[2*((size_t)2*Ls + k) + 8], t42);
        _mm256_storeu_ps(&zout[2*((size_t)3*Ls + k)], t32);
        _mm256_storeu_ps(&zout[2*((size_t)3*Ls + k) + 8], t34);
    }
}

__attribute__((target("avx2,fma")))
void radix4_z_tmg_bwd_avx2_f32(
    const float *            zin,
    const float *            zin_unused,
    float       *            zout,
    float       *            zout_unused,
    const float * tw_re, const float * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin; (void)zin_unused; (void)zout_unused; (void)tw_im;
    (void)OLs; (void)OGs;
    float *bp = zout;
    const float *twg = tw_re;
    for (size_t g = 0; g < Gs; g++) {
        _ztmg4b_body(bp, bp, twg, Ls, count);
        bp += 2 * (size_t)4 * Ls;
        /* ZTURN-T: the cursor RESETS per group (CONTRACT.md 3) */
    }
}
