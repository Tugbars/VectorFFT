/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix4_z_t0d_fwd_avx2_f32 - the first stage of the plain schedule of ZTURN-T, of radix 4.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   The plain schedule gives its output in scrambled order. For each of `count` columns k: the
 *   forward DFT of the 4 legs zin[2*(l*Ls + k)], Ls = N / 4, is taken, and then output p, for p =
 *   1..3, is multiplied by its twiddle. Output p goes to the place of leg p, in the block format
 *   of the plane: the stage writes 4 sequential streams and needs no table of positions. In place
 *   when zout is zin.
 *   tw_re is one stream for the stage: for each group of 8 columns, 3 records of 8 cosines and
 *   then 8 sines. The twiddle varies along a run and is the same in every group, so the stream
 *   starts again for each group. tw_im is not used.
 *   A kernel of the interleaved library: the caller's data is interleaved complex, and the work
 *   plane of ZTURN-T is in blocks of 8 real parts and then 8 imaginary parts.
 *   count must be a multiple of 8: the loop takes 8 columns for each iteration.
 *
 * Figures, one iteration of the column loop: 8 columns
 *   register width         256 bits (ymm): 8 floats in a register, 16 registers
 *   arithmetic             28: 16 add/sub, 6 mul, 6 fused multiply-add, 0 sign flips
 *   shuffles               16
 *   loads / stores         14 / 8
 *   values alive at once   11 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 4 --zp-t0d --isa avx2_f32 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static __attribute__((always_inline)) inline void _zt0d4f_body(
    const float * zin, float * zout,
    const float *tw_re, size_t Ls, size_t count)
{
    for (size_t k = 0; k + 8 <= count; k += 8) {
        /* Z load edge (DEINT) */
        const __m256 _zl_0 = _mm256_loadu_ps(&zin[2*(size_t)k]);
        const __m256 _zh_0 = _mm256_loadu_ps(&zin[2*(size_t)k + 8]);
        const __m256 lane_re_0 = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(_mm256_shuffle_ps(_zl_0, _zh_0, 0x88)), 0xD8));
        const __m256 lane_im_0 = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(_mm256_shuffle_ps(_zl_0, _zh_0, 0xDD)), 0xD8));
        const __m256 _zl_1 = _mm256_loadu_ps(&zin[2*((size_t)1*Ls + k)]);
        const __m256 _zh_1 = _mm256_loadu_ps(&zin[2*((size_t)1*Ls + k) + 8]);
        const __m256 lane_re_1 = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(_mm256_shuffle_ps(_zl_1, _zh_1, 0x88)), 0xD8));
        const __m256 lane_im_1 = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(_mm256_shuffle_ps(_zl_1, _zh_1, 0xDD)), 0xD8));
        const __m256 _zl_2 = _mm256_loadu_ps(&zin[2*((size_t)2*Ls + k)]);
        const __m256 _zh_2 = _mm256_loadu_ps(&zin[2*((size_t)2*Ls + k) + 8]);
        const __m256 lane_re_2 = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(_mm256_shuffle_ps(_zl_2, _zh_2, 0x88)), 0xD8));
        const __m256 lane_im_2 = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(_mm256_shuffle_ps(_zl_2, _zh_2, 0xDD)), 0xD8));
        const __m256 _zl_3 = _mm256_loadu_ps(&zin[2*((size_t)3*Ls + k)]);
        const __m256 _zh_3 = _mm256_loadu_ps(&zin[2*((size_t)3*Ls + k) + 8]);
        const __m256 lane_re_3 = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(_mm256_shuffle_ps(_zl_3, _zh_3, 0x88)), 0xD8));
        const __m256 lane_im_3 = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(_mm256_shuffle_ps(_zl_3, _zh_3, 0xDD)), 0xD8));
        /* SU-scheduled body (pipeline) */
        const __m256 t0 = lane_re_3;
        const __m256 t2 = lane_im_3;
        const __m256 t4 = lane_re_1;
        const __m256 t7 = _mm256_add_ps(t0, t4);
        const __m256 t20 = _mm256_sub_ps(t4, t0);
        const __m256 t5 = lane_im_1;
        const __m256 t6 = _mm256_add_ps(t2, t5);
        const __m256 t18 = _mm256_sub_ps(t5, t2);
        const __m256 t8 = lane_re_2;
        const __m256 t9 = lane_im_2;
        const __m256 t10 = lane_re_0;
        const __m256 t13 = _mm256_add_ps(t8, t10);
        const __m256 t14 = _mm256_add_ps(t7, t13);
        const __m256 t26 = _mm256_sub_ps(t10, t8);
        const __m256 t27 = _mm256_add_ps(t18, t26);
        const __m256 t34 = _mm256_sub_ps(t13, t7);
        const __m256 t41 = _mm256_sub_ps(t26, t18);
        const __m256 t11 = lane_im_0;
        const __m256 t12 = _mm256_add_ps(t9, t11);
        const __m256 t15 = _mm256_add_ps(t6, t12);
        const __m256 t24 = _mm256_sub_ps(t11, t9);
        const __m256 t29 = _mm256_sub_ps(t24, t20);
        const __m256 t37 = _mm256_sub_ps(t12, t6);
        const __m256 t43 = _mm256_add_ps(t20, t24);
        const __m256 t28 = _mm256_loadu_ps(&tw_re[6*(size_t)k + 0]);
        const __m256 t30 = _mm256_loadu_ps(&tw_re[6*(size_t)k + 8]);
        const __m256 t31 = _mm256_fnmadd_ps(t29, t30, _mm256_mul_ps(t27, t28));
        const __m256 t32 = _mm256_fmadd_ps(t27, t30, _mm256_mul_ps(t29, t28));
        const __m256 t35 = _mm256_loadu_ps(&tw_re[6*(size_t)k + 16]);
        const __m256 t38 = _mm256_loadu_ps(&tw_re[6*(size_t)k + 24]);
        const __m256 t39 = _mm256_fnmadd_ps(t37, t38, _mm256_mul_ps(t34, t35));
        const __m256 t40 = _mm256_fmadd_ps(t34, t38, _mm256_mul_ps(t37, t35));
        const __m256 t42 = _mm256_loadu_ps(&tw_re[6*(size_t)k + 32]);
        const __m256 t44 = _mm256_loadu_ps(&tw_re[6*(size_t)k + 40]);
        const __m256 t45 = _mm256_fnmadd_ps(t43, t44, _mm256_mul_ps(t41, t42));
        const __m256 t46 = _mm256_fmadd_ps(t41, t44, _mm256_mul_ps(t43, t42));
        /* ZBlockSplit store edge */
        _mm256_storeu_ps(&zout[2*(size_t)k], t14);
        _mm256_storeu_ps(&zout[2*(size_t)k + 8], t15);
        _mm256_storeu_ps(&zout[2*((size_t)1*Ls + k)], t31);
        _mm256_storeu_ps(&zout[2*((size_t)1*Ls + k) + 8], t32);
        _mm256_storeu_ps(&zout[2*((size_t)2*Ls + k)], t39);
        _mm256_storeu_ps(&zout[2*((size_t)2*Ls + k) + 8], t40);
        _mm256_storeu_ps(&zout[2*((size_t)3*Ls + k)], t45);
        _mm256_storeu_ps(&zout[2*((size_t)3*Ls + k) + 8], t46);
    }
}

__attribute__((target("avx2,fma")))
void radix4_z_t0d_fwd_avx2_f32(
    const float *            zin,
    const float *            zin_unused,
    float       *            zout,
    float       *            zout_unused,
    const float * tw_re, const float * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im; (void)OLs; (void)OGs;
    const float *ip = zin;
    float *op = zout;
    for (size_t g = 0; g < Gs; g++) {
        _zt0d4f_body(ip, op, tw_re, Ls, count);
        ip += 2 * (size_t)4 * Ls;
        op += 2 * (size_t)4 * Ls;
    }
}
