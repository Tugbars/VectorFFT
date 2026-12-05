/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix4_zts_t0tp_bwd_avx2 - the first stage of ZTURN-T, of radix 4: a 4-point backward DFT
 * without twiddles, into runs of the work plane.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns c: the backward DFT of the 4 legs of the column, which stand Ls =
 *   N / 4 apart in the caller's input. The 4 outputs of a column are stored as one contiguous run
 *   of the work plane, at the position 4*rb[c] in complex elements: rb is a table with one size_t
 *   for each column. From here on every stage finds the data of a partial transform side by side,
 *   and no pass reorders. No twiddles: tw_re is not used. Not normalized.
 *   A kernel of the split library, for one transform: the caller's data is two arrays, the real
 *   and the imaginary parts, and the work plane is in blocks of 4 real parts and then 4 imaginary
 *   parts.
 *   count must be a multiple of 4: the loop takes 4 columns for each iteration.
 *
 * Figures, one iteration of the column loop: 4 columns
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             16: 16 add/sub, 0 mul, 0 fused multiply-add, 0 sign flips
 *   shuffles               16
 *   loads / stores         8 / 8
 *   values alive at once   10 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 4 --zp-ts0tpb --isa avx2 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static __attribute__((always_inline)) inline void _ztst0tp4b_body(
    const double *in_re, const double *in_im, double *zout,
    const size_t *rb, size_t Ls, size_t count)
{
    for (size_t k = 0; k + 4 <= count; k += 4) {
        /* zturn-ts split-plane load edge */
        const __m256d lane_re_0 = _mm256_loadu_pd(&in_re[(size_t)k]);
        const __m256d lane_im_0 = _mm256_loadu_pd(&in_im[(size_t)k]);
        const __m256d lane_re_1 = _mm256_loadu_pd(&in_re[(size_t)1*Ls + k]);
        const __m256d lane_im_1 = _mm256_loadu_pd(&in_im[(size_t)1*Ls + k]);
        const __m256d lane_re_2 = _mm256_loadu_pd(&in_re[(size_t)2*Ls + k]);
        const __m256d lane_im_2 = _mm256_loadu_pd(&in_im[(size_t)2*Ls + k]);
        const __m256d lane_re_3 = _mm256_loadu_pd(&in_re[(size_t)3*Ls + k]);
        const __m256d lane_im_3 = _mm256_loadu_pd(&in_im[(size_t)3*Ls + k]);
        /* zturn-ts block-run store edge (TR4 per plane through rb[]) */
        const size_t _rbi_0 = (size_t)8 * rb[k + 0];
        const size_t _rbi_1 = (size_t)8 * rb[k + 1];
        const size_t _rbi_2 = (size_t)8 * rb[k + 2];
        const size_t _rbi_3 = (size_t)8 * rb[k + 3];
        /* SU-scheduled body (pipeline) */
        const __m256d t0 = lane_re_3;
        const __m256d t2 = lane_im_3;
        const __m256d t5 = lane_re_1;
        const __m256d t10 = _mm256_sub_pd(t5, t0);
        const __m256d t24 = _mm256_add_pd(t0, t5);
        const __m256d t6 = lane_im_1;
        const __m256d t8 = _mm256_sub_pd(t6, t2);
        const __m256d t23 = _mm256_add_pd(t2, t6);
        const __m256d t12 = lane_re_2;
        const __m256d t13 = lane_im_2;
        const __m256d t15 = lane_re_0;
        const __m256d t19 = _mm256_sub_pd(t15, t12);
        const __m256d t20 = _mm256_add_pd(t8, t19);
        const __m256d t31 = _mm256_sub_pd(t19, t8);
        const __m256d t27 = _mm256_add_pd(t12, t15);
        const __m256d t28 = _mm256_sub_pd(t27, t24);
        const __m256d t33 = _mm256_add_pd(t24, t27);
        const __m256d t16 = lane_im_0;
        const __m256d t17 = _mm256_sub_pd(t16, t13);
        const __m256d t22 = _mm256_sub_pd(t17, t10);
        const __m256d t32 = _mm256_add_pd(t10, t17);
        const __m256d t26 = _mm256_add_pd(t13, t16);
        const __m256d t30 = _mm256_sub_pd(t26, t23);
        const __m256d t34 = _mm256_add_pd(t23, t26);
        const __m256d _u0_sr0 = _mm256_unpacklo_pd(t33, t31);
        const __m256d _u1_sr0 = _mm256_unpackhi_pd(t33, t31);
        const __m256d _u2_sr0 = _mm256_unpacklo_pd(t28, t20);
        const __m256d _u3_sr0 = _mm256_unpackhi_pd(t28, t20);
        const __m256d _cr0_0 = _mm256_permute2f128_pd(_u0_sr0, _u2_sr0, 0x20);
        const __m256d _cr0_1 = _mm256_permute2f128_pd(_u1_sr0, _u3_sr0, 0x20);
        const __m256d _cr0_2 = _mm256_permute2f128_pd(_u0_sr0, _u2_sr0, 0x31);
        const __m256d _cr0_3 = _mm256_permute2f128_pd(_u1_sr0, _u3_sr0, 0x31);
        const __m256d _u0_si0 = _mm256_unpacklo_pd(t34, t32);
        const __m256d _u1_si0 = _mm256_unpackhi_pd(t34, t32);
        const __m256d _u2_si0 = _mm256_unpacklo_pd(t30, t22);
        const __m256d _u3_si0 = _mm256_unpackhi_pd(t30, t22);
        const __m256d _ci0_0 = _mm256_permute2f128_pd(_u0_si0, _u2_si0, 0x20);
        const __m256d _ci0_1 = _mm256_permute2f128_pd(_u1_si0, _u3_si0, 0x20);
        const __m256d _ci0_2 = _mm256_permute2f128_pd(_u0_si0, _u2_si0, 0x31);
        const __m256d _ci0_3 = _mm256_permute2f128_pd(_u1_si0, _u3_si0, 0x31);
        _mm256_storeu_pd(&zout[_rbi_0], _cr0_0);
        _mm256_storeu_pd(&zout[_rbi_0 + 4], _ci0_0);
        _mm256_storeu_pd(&zout[_rbi_1], _cr0_1);
        _mm256_storeu_pd(&zout[_rbi_1 + 4], _ci0_1);
        _mm256_storeu_pd(&zout[_rbi_2], _cr0_2);
        _mm256_storeu_pd(&zout[_rbi_2 + 4], _ci0_2);
        _mm256_storeu_pd(&zout[_rbi_3], _cr0_3);
        _mm256_storeu_pd(&zout[_rbi_3 + 4], _ci0_3);
    }
}

__attribute__((target("avx2,fma")))
void radix4_zts_t0tp_bwd_avx2(
    const double *in_re, const double *in_im, double *zout,
    const double *tw_re, const size_t *rb, size_t Ls, size_t Gs, size_t OLs, size_t count)
{
    (void)tw_re; (void)Gs; (void)OLs;
    _ztst0tp4b_body(in_re, in_im, zout, rb, Ls, count);
}
