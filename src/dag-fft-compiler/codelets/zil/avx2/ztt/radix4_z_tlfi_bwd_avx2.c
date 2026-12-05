/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix4_z_tlfi_bwd_avx2 - the last stage of ZTURN-T, of radix 4: combines 4 runs of the work
 * plane and stores the output in natural order, with a prefetch of the destination.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   The combination is that of a middle stage: for each of the `count` columns of a run of Ls
 *   elements, leg l, for l = 1..3, is multiplied by its twiddle, and then the backward DFT of the
 *   4 legs is taken. But the output leaves the plane: output p of column k goes to the caller's
 *   output, with the outputs OLs apart, which is natural order. Not normalized.
 *   tw_re is one stream for the stage: for each group of 4 columns, 3 records of 4 cosines and
 *   then 4 sines. The twiddle varies along a run and is the same in every group, so the stream
 *   starts again for each group. The caller passes the table conjugated. tw_im is not used.
 *   This is the kernel for a transform in place. The destination is then the caller's array,
 *   which left the cache while the plane was worked on, and a store into it would wait for its
 *   line. So before each group of columns the kernel prefetches the lines that it will write 4
 *   groups later. The arithmetic is that of tlf, bit for bit.
 *   A kernel of the interleaved library: the caller's data is interleaved complex, and the work
 *   plane of ZTURN-T is in blocks of 4 real parts and then 4 imaginary parts.
 *   count must be a multiple of 4: the loop takes 4 columns for each iteration.
 *
 * Figures, one iteration of the column loop: 4 columns
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             28: 16 add/sub, 6 mul, 6 fused multiply-add, 0 sign flips
 *   shuffles               16
 *   loads / stores         14 / 8
 *   prefetches             4
 *   values alive at once   11 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 4 --zp-tlfib --isa avx2 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static __attribute__((always_inline)) inline void _ztlfi4b_body(
    const double * zin, double * zout,
    const double *tw_re, size_t Ls, size_t OLs, size_t count)
{
    for (size_t k = 0; k + 4 <= count; k += 4) {
        _mm_prefetch((const char *)&zout[2*((size_t)0*OLs + k + 16)], _MM_HINT_T0);
        _mm_prefetch((const char *)&zout[2*((size_t)1*OLs + k + 16)], _MM_HINT_T0);
        _mm_prefetch((const char *)&zout[2*((size_t)2*OLs + k + 16)], _MM_HINT_T0);
        _mm_prefetch((const char *)&zout[2*((size_t)3*OLs + k + 16)], _MM_HINT_T0);
        /* ZBlockSplit load edge */
        const __m256d lane_re_0 = _mm256_loadu_pd(&zin[2*(size_t)k]);
        const __m256d lane_im_0 = _mm256_loadu_pd(&zin[2*(size_t)k + 4]);
        const __m256d lane_re_1 = _mm256_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m256d lane_im_1 = _mm256_loadu_pd(&zin[2*((size_t)1*Ls + k) + 4]);
        const __m256d lane_re_2 = _mm256_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m256d lane_im_2 = _mm256_loadu_pd(&zin[2*((size_t)2*Ls + k) + 4]);
        const __m256d lane_re_3 = _mm256_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m256d lane_im_3 = _mm256_loadu_pd(&zin[2*((size_t)3*Ls + k) + 4]);
        /* SU-scheduled body (pipeline) */
        const __m256d t0 = lane_re_3;
        const __m256d t1 = _mm256_loadu_pd(&tw_re[6*(size_t)k + 16]);
        const __m256d t2 = lane_im_3;
        const __m256d t3 = _mm256_loadu_pd(&tw_re[6*(size_t)k + 20]);
        const __m256d t4 = _mm256_fnmadd_pd(t2, t3, _mm256_mul_pd(t0, t1));
        const __m256d t5 = _mm256_fmadd_pd(t0, t3, _mm256_mul_pd(t2, t1));
        const __m256d t9 = lane_re_1;
        const __m256d t10 = _mm256_loadu_pd(&tw_re[6*(size_t)k + 0]);
        const __m256d t11 = lane_im_1;
        const __m256d t12 = _mm256_loadu_pd(&tw_re[6*(size_t)k + 4]);
        const __m256d t13 = _mm256_fnmadd_pd(t11, t12, _mm256_mul_pd(t9, t10));
        const __m256d t14 = _mm256_fmadd_pd(t9, t12, _mm256_mul_pd(t11, t10));
        const __m256d t16 = _mm256_sub_pd(t14, t5);
        const __m256d t18 = _mm256_sub_pd(t13, t4);
        const __m256d t35 = _mm256_add_pd(t5, t14);
        const __m256d t36 = _mm256_add_pd(t4, t13);
        const __m256d t20 = lane_re_2;
        const __m256d t21 = _mm256_loadu_pd(&tw_re[6*(size_t)k + 8]);
        const __m256d t22 = lane_im_2;
        const __m256d t23 = _mm256_loadu_pd(&tw_re[6*(size_t)k + 12]);
        const __m256d t24 = _mm256_fnmadd_pd(t22, t23, _mm256_mul_pd(t20, t21));
        const __m256d t25 = _mm256_fmadd_pd(t20, t23, _mm256_mul_pd(t22, t21));
        const __m256d t27 = lane_re_0;
        const __m256d t31 = _mm256_sub_pd(t27, t24);
        const __m256d t32 = _mm256_add_pd(t16, t31);
        const __m256d t43 = _mm256_sub_pd(t31, t16);
        const __m256d t39 = _mm256_add_pd(t24, t27);
        const __m256d t40 = _mm256_sub_pd(t39, t36);
        const __m256d t45 = _mm256_add_pd(t36, t39);
        const __m256d t28 = lane_im_0;
        const __m256d t29 = _mm256_sub_pd(t28, t25);
        const __m256d t34 = _mm256_sub_pd(t29, t18);
        const __m256d t44 = _mm256_add_pd(t18, t29);
        const __m256d t38 = _mm256_add_pd(t25, t28);
        const __m256d t42 = _mm256_sub_pd(t38, t35);
        const __m256d t46 = _mm256_add_pd(t35, t38);
        /* Z store edge (REINT) */
        const __m256d _pr_0 = _mm256_permute4x64_pd(t45, 0xD8);
        const __m256d _qi_0 = _mm256_permute4x64_pd(t46, 0xD8);
        _mm256_storeu_pd(&zout[2*(size_t)k], _mm256_unpacklo_pd(_pr_0, _qi_0));
        _mm256_storeu_pd(&zout[2*(size_t)k + 4], _mm256_unpackhi_pd(_pr_0, _qi_0));
        const __m256d _pr_1 = _mm256_permute4x64_pd(t43, 0xD8);
        const __m256d _qi_1 = _mm256_permute4x64_pd(t44, 0xD8);
        _mm256_storeu_pd(&zout[2*((size_t)1*OLs + k)], _mm256_unpacklo_pd(_pr_1, _qi_1));
        _mm256_storeu_pd(&zout[2*((size_t)1*OLs + k) + 4], _mm256_unpackhi_pd(_pr_1, _qi_1));
        const __m256d _pr_2 = _mm256_permute4x64_pd(t40, 0xD8);
        const __m256d _qi_2 = _mm256_permute4x64_pd(t42, 0xD8);
        _mm256_storeu_pd(&zout[2*((size_t)2*OLs + k)], _mm256_unpacklo_pd(_pr_2, _qi_2));
        _mm256_storeu_pd(&zout[2*((size_t)2*OLs + k) + 4], _mm256_unpackhi_pd(_pr_2, _qi_2));
        const __m256d _pr_3 = _mm256_permute4x64_pd(t32, 0xD8);
        const __m256d _qi_3 = _mm256_permute4x64_pd(t34, 0xD8);
        _mm256_storeu_pd(&zout[2*((size_t)3*OLs + k)], _mm256_unpacklo_pd(_pr_3, _qi_3));
        _mm256_storeu_pd(&zout[2*((size_t)3*OLs + k) + 4], _mm256_unpackhi_pd(_pr_3, _qi_3));
    }
}

__attribute__((target("avx2,fma")))
void radix4_z_tlfi_bwd_avx2(
    const double *            zin,
    const double *            zin_unused,
    double       *            zout,
    double       *            zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im; (void)OGs;
    const double *ip = zin;
    double *op = zout;
    for (size_t g = 0; g < Gs; g++) {
        _ztlfi4b_body(ip, op, tw_re, Ls, OLs, count);
        ip += 2 * (size_t)4 * Ls;
        op += 2 * (size_t)4 * OLs;
    }
}
