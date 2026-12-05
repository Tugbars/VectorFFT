/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix4_z_tld_bwd_avx2 - the first backward stage of the plain schedule of ZTURN-T, of radix 4,
 * in place.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   The mirror of the forward last stage. For each of `count` columns: the 4 adjacent complex
 *   values of the column, the interleaved input in scrambled order, are loaded, their backward
 *   DFT is taken, and the results are stored into the same span in the block format of the plane.
 *   No twiddles: tw_re and tw_im are not used. Not normalized.
 *   A kernel of the interleaved library: the caller's data is interleaved complex, and the work
 *   plane of ZTURN-T is in blocks of 4 real parts and then 4 imaginary parts.
 *   count must be a multiple of 4: the loop takes 4 columns for each iteration.
 *
 * Figures, one iteration of the column loop: 4 columns
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             16: 16 add/sub, 0 mul, 0 fused multiply-add, 0 sign flips
 *   shuffles               24
 *   loads / stores         8 / 8
 *   values alive at once   10 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 4 --zp-tldb --isa avx2 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static __attribute__((always_inline)) inline void _ztld4b_body(
    const double * zin, double * zout,
    const double *tw_re, size_t Ls, size_t count)
{
    (void)tw_re;
    for (size_t k = 0; k + 4 <= count; k += 4) {
        /* Column-run z load edge (leg-pair unpack, no permute) */
        const __m256d _zl_0 = _mm256_loadu_pd(&zin[8*(size_t)k + 0]);
        const __m256d _zh_0 = _mm256_loadu_pd(&zin[8*(size_t)k + 4]);
        const __m256d lane_re_0 = _mm256_unpacklo_pd(_zl_0, _zh_0);
        const __m256d lane_im_0 = _mm256_unpackhi_pd(_zl_0, _zh_0);
        const __m256d _zl_1 = _mm256_loadu_pd(&zin[8*(size_t)k + 8]);
        const __m256d _zh_1 = _mm256_loadu_pd(&zin[8*(size_t)k + 12]);
        const __m256d lane_re_1 = _mm256_unpacklo_pd(_zl_1, _zh_1);
        const __m256d lane_im_1 = _mm256_unpackhi_pd(_zl_1, _zh_1);
        const __m256d _zl_2 = _mm256_loadu_pd(&zin[8*(size_t)k + 16]);
        const __m256d _zh_2 = _mm256_loadu_pd(&zin[8*(size_t)k + 20]);
        const __m256d lane_re_2 = _mm256_unpacklo_pd(_zl_2, _zh_2);
        const __m256d lane_im_2 = _mm256_unpackhi_pd(_zl_2, _zh_2);
        const __m256d _zl_3 = _mm256_loadu_pd(&zin[8*(size_t)k + 24]);
        const __m256d _zh_3 = _mm256_loadu_pd(&zin[8*(size_t)k + 28]);
        const __m256d lane_re_3 = _mm256_unpacklo_pd(_zl_3, _zh_3);
        const __m256d lane_im_3 = _mm256_unpackhi_pd(_zl_3, _zh_3);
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
        /* Block store edge (TR4) */
        const __m256d _u0_sr0_0 = _mm256_unpacklo_pd(t33, t31);
        const __m256d _u1_sr0_0 = _mm256_unpackhi_pd(t33, t31);
        const __m256d _u2_sr0_0 = _mm256_unpacklo_pd(t28, t20);
        const __m256d _u3_sr0_0 = _mm256_unpackhi_pd(t28, t20);
        const __m256d _cr0_0 = _mm256_permute2f128_pd(_u0_sr0_0, _u2_sr0_0, 0x20);
        const __m256d _cr0_1 = _mm256_permute2f128_pd(_u1_sr0_0, _u3_sr0_0, 0x20);
        const __m256d _cr0_2 = _mm256_permute2f128_pd(_u0_sr0_0, _u2_sr0_0, 0x31);
        const __m256d _cr0_3 = _mm256_permute2f128_pd(_u1_sr0_0, _u3_sr0_0, 0x31);
        const __m256d _u0_si0_0 = _mm256_unpacklo_pd(t34, t32);
        const __m256d _u1_si0_0 = _mm256_unpackhi_pd(t34, t32);
        const __m256d _u2_si0_0 = _mm256_unpacklo_pd(t30, t22);
        const __m256d _u3_si0_0 = _mm256_unpackhi_pd(t30, t22);
        const __m256d _ci0_0 = _mm256_permute2f128_pd(_u0_si0_0, _u2_si0_0, 0x20);
        const __m256d _ci0_1 = _mm256_permute2f128_pd(_u1_si0_0, _u3_si0_0, 0x20);
        const __m256d _ci0_2 = _mm256_permute2f128_pd(_u0_si0_0, _u2_si0_0, 0x31);
        const __m256d _ci0_3 = _mm256_permute2f128_pd(_u1_si0_0, _u3_si0_0, 0x31);
        _mm256_storeu_pd(&zout[8*(size_t)k + 0], _cr0_0);
        _mm256_storeu_pd(&zout[8*(size_t)k + 4], _ci0_0);
        _mm256_storeu_pd(&zout[8*((size_t)k + 1) + 0], _cr0_1);
        _mm256_storeu_pd(&zout[8*((size_t)k + 1) + 4], _ci0_1);
        _mm256_storeu_pd(&zout[8*((size_t)k + 2) + 0], _cr0_2);
        _mm256_storeu_pd(&zout[8*((size_t)k + 2) + 4], _ci0_2);
        _mm256_storeu_pd(&zout[8*((size_t)k + 3) + 0], _cr0_3);
        _mm256_storeu_pd(&zout[8*((size_t)k + 3) + 4], _ci0_3);
    }
}

__attribute__((target("avx2,fma")))
void radix4_z_tld_bwd_avx2(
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
        _ztld4b_body(ip, op, tw_re, Ls, count);
        ip += 2 * (size_t)4 * count;
        op += 2 * (size_t)4 * count;
    }
}
