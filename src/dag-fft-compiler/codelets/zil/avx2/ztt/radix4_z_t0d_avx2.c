/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix4_z_t0d_fwd_avx2 - the first stage of the plain schedule of ZTURN-T, of radix 4.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   The plain schedule gives its output in scrambled order. For each of `count` columns k: the
 *   forward DFT of the 4 legs zin[2*(l*Ls + k)], Ls = N / 4, is taken, and then output p, for p =
 *   1..3, is multiplied by its twiddle. Output p goes to the place of leg p, in the block format
 *   of the plane: the stage writes 4 sequential streams and needs no table of positions. In place
 *   when zout is zin.
 *   tw_re is one stream for the stage: for each group of 4 columns, 3 records of 4 cosines and
 *   then 4 sines. The twiddle varies along a run and is the same in every group, so the stream
 *   starts again for each group. tw_im is not used.
 *   A kernel of the interleaved library: the caller's data is interleaved complex, and the work
 *   plane of ZTURN-T is in blocks of 4 real parts and then 4 imaginary parts.
 *   count must be a multiple of 4: the loop takes 4 columns for each iteration.
 *
 * Figures, one iteration of the column loop: 4 columns
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             28: 16 add/sub, 6 mul, 6 fused multiply-add, 0 sign flips
 *   shuffles               16
 *   loads / stores         14 / 8
 *   values alive at once   11 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 4 --zp-t0d --isa avx2 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static __attribute__((always_inline)) inline void _zt0d4f_body(
    const double * zin, double * zout,
    const double *tw_re, size_t Ls, size_t count)
{
    for (size_t k = 0; k + 4 <= count; k += 4) {
        /* Z load edge (DEINT) */
        const __m256d _zl_0 = _mm256_loadu_pd(&zin[2*(size_t)k]);
        const __m256d _zh_0 = _mm256_loadu_pd(&zin[2*(size_t)k + 4]);
        const __m256d lane_re_0 = _mm256_permute4x64_pd(_mm256_unpacklo_pd(_zl_0, _zh_0), 0xD8);
        const __m256d lane_im_0 = _mm256_permute4x64_pd(_mm256_unpackhi_pd(_zl_0, _zh_0), 0xD8);
        const __m256d _zl_1 = _mm256_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m256d _zh_1 = _mm256_loadu_pd(&zin[2*((size_t)1*Ls + k) + 4]);
        const __m256d lane_re_1 = _mm256_permute4x64_pd(_mm256_unpacklo_pd(_zl_1, _zh_1), 0xD8);
        const __m256d lane_im_1 = _mm256_permute4x64_pd(_mm256_unpackhi_pd(_zl_1, _zh_1), 0xD8);
        const __m256d _zl_2 = _mm256_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m256d _zh_2 = _mm256_loadu_pd(&zin[2*((size_t)2*Ls + k) + 4]);
        const __m256d lane_re_2 = _mm256_permute4x64_pd(_mm256_unpacklo_pd(_zl_2, _zh_2), 0xD8);
        const __m256d lane_im_2 = _mm256_permute4x64_pd(_mm256_unpackhi_pd(_zl_2, _zh_2), 0xD8);
        const __m256d _zl_3 = _mm256_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m256d _zh_3 = _mm256_loadu_pd(&zin[2*((size_t)3*Ls + k) + 4]);
        const __m256d lane_re_3 = _mm256_permute4x64_pd(_mm256_unpacklo_pd(_zl_3, _zh_3), 0xD8);
        const __m256d lane_im_3 = _mm256_permute4x64_pd(_mm256_unpackhi_pd(_zl_3, _zh_3), 0xD8);
        /* SU-scheduled body (pipeline) */
        const __m256d t0 = lane_re_3;
        const __m256d t2 = lane_im_3;
        const __m256d t4 = lane_re_1;
        const __m256d t7 = _mm256_add_pd(t0, t4);
        const __m256d t20 = _mm256_sub_pd(t4, t0);
        const __m256d t5 = lane_im_1;
        const __m256d t6 = _mm256_add_pd(t2, t5);
        const __m256d t18 = _mm256_sub_pd(t5, t2);
        const __m256d t8 = lane_re_2;
        const __m256d t9 = lane_im_2;
        const __m256d t10 = lane_re_0;
        const __m256d t13 = _mm256_add_pd(t8, t10);
        const __m256d t14 = _mm256_add_pd(t7, t13);
        const __m256d t26 = _mm256_sub_pd(t10, t8);
        const __m256d t27 = _mm256_add_pd(t18, t26);
        const __m256d t34 = _mm256_sub_pd(t13, t7);
        const __m256d t41 = _mm256_sub_pd(t26, t18);
        const __m256d t11 = lane_im_0;
        const __m256d t12 = _mm256_add_pd(t9, t11);
        const __m256d t15 = _mm256_add_pd(t6, t12);
        const __m256d t24 = _mm256_sub_pd(t11, t9);
        const __m256d t29 = _mm256_sub_pd(t24, t20);
        const __m256d t37 = _mm256_sub_pd(t12, t6);
        const __m256d t43 = _mm256_add_pd(t20, t24);
        const __m256d t28 = _mm256_loadu_pd(&tw_re[6*(size_t)k + 0]);
        const __m256d t30 = _mm256_loadu_pd(&tw_re[6*(size_t)k + 4]);
        const __m256d t31 = _mm256_fnmadd_pd(t29, t30, _mm256_mul_pd(t27, t28));
        const __m256d t32 = _mm256_fmadd_pd(t27, t30, _mm256_mul_pd(t29, t28));
        const __m256d t35 = _mm256_loadu_pd(&tw_re[6*(size_t)k + 8]);
        const __m256d t38 = _mm256_loadu_pd(&tw_re[6*(size_t)k + 12]);
        const __m256d t39 = _mm256_fnmadd_pd(t37, t38, _mm256_mul_pd(t34, t35));
        const __m256d t40 = _mm256_fmadd_pd(t34, t38, _mm256_mul_pd(t37, t35));
        const __m256d t42 = _mm256_loadu_pd(&tw_re[6*(size_t)k + 16]);
        const __m256d t44 = _mm256_loadu_pd(&tw_re[6*(size_t)k + 20]);
        const __m256d t45 = _mm256_fnmadd_pd(t43, t44, _mm256_mul_pd(t41, t42));
        const __m256d t46 = _mm256_fmadd_pd(t41, t44, _mm256_mul_pd(t43, t42));
        /* ZBlockSplit store edge */
        _mm256_storeu_pd(&zout[2*(size_t)k], t14);
        _mm256_storeu_pd(&zout[2*(size_t)k + 4], t15);
        _mm256_storeu_pd(&zout[2*((size_t)1*Ls + k)], t31);
        _mm256_storeu_pd(&zout[2*((size_t)1*Ls + k) + 4], t32);
        _mm256_storeu_pd(&zout[2*((size_t)2*Ls + k)], t39);
        _mm256_storeu_pd(&zout[2*((size_t)2*Ls + k) + 4], t40);
        _mm256_storeu_pd(&zout[2*((size_t)3*Ls + k)], t45);
        _mm256_storeu_pd(&zout[2*((size_t)3*Ls + k) + 4], t46);
    }
}

__attribute__((target("avx2,fma")))
void radix4_z_t0d_fwd_avx2(
    const double *            zin,
    const double *            zin_unused,
    double       *            zout,
    double       *            zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im; (void)OLs; (void)OGs;
    const double *ip = zin;
    double *op = zout;
    for (size_t g = 0; g < Gs; g++) {
        _zt0d4f_body(ip, op, tw_re, Ls, count);
        ip += 2 * (size_t)4 * Ls;
        op += 2 * (size_t)4 * Ls;
    }
}
