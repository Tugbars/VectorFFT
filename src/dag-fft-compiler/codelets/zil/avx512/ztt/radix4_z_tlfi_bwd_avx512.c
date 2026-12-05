/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix4_z_tlfi_bwd_avx512 - the last stage of ZTURN-T, of radix 4: combines 4 runs of the work
 * plane and stores the output in natural order, with a prefetch of the destination.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   The combination is that of a middle stage: for each of the `count` columns of a run of Ls
 *   elements, leg l, for l = 1..3, is multiplied by its twiddle, and then the backward DFT of the
 *   4 legs is taken. But the output leaves the plane: output p of column k goes to the caller's
 *   output, with the outputs OLs apart, which is natural order. Not normalized.
 *   tw_re is one stream for the stage: for each group of 8 columns, 3 records of 8 cosines and
 *   then 8 sines. The twiddle varies along a run and is the same in every group, so the stream
 *   starts again for each group. The caller passes the table conjugated. tw_im is not used.
 *   This is the kernel for a transform in place. The destination is then the caller's array,
 *   which left the cache while the plane was worked on, and a store into it would wait for its
 *   line. So before each group of columns the kernel prefetches the lines that it will write 4
 *   groups later. The arithmetic is that of tlf, bit for bit.
 *   A kernel of the interleaved library: the caller's data is interleaved complex, and the work
 *   plane of ZTURN-T is in blocks of 8 real parts and then 8 imaginary parts.
 *   count must be a multiple of 8: the loop takes 8 columns for each iteration.
 *
 * Figures, one iteration of the column loop: 8 columns
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             28: 16 add/sub, 6 mul, 6 fused multiply-add, 0 sign flips
 *   shuffles               8
 *   loads / stores         14 / 8
 *   prefetches             8
 *   values alive at once   11 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 4 --zp-tlfib --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static __attribute__((always_inline)) inline void _ztlfi4b_body(
    const double * zin, double * zout,
    const double *tw_re, size_t Ls, size_t OLs, size_t count)
{
    const __m512i _zs_pe = _mm512_setr_epi64(0,8,1,9,2,10,3,11);
    const __m512i _zs_po = _mm512_setr_epi64(4,12,5,13,6,14,7,15);
    for (size_t k = 0; k + 8 <= count; k += 8) {
        _mm_prefetch((const char *)&zout[2*((size_t)0*OLs + k + 32)], _MM_HINT_T0);
        _mm_prefetch((const char *)&zout[2*((size_t)0*OLs + k + 32) + 8], _MM_HINT_T0);
        _mm_prefetch((const char *)&zout[2*((size_t)1*OLs + k + 32)], _MM_HINT_T0);
        _mm_prefetch((const char *)&zout[2*((size_t)1*OLs + k + 32) + 8], _MM_HINT_T0);
        _mm_prefetch((const char *)&zout[2*((size_t)2*OLs + k + 32)], _MM_HINT_T0);
        _mm_prefetch((const char *)&zout[2*((size_t)2*OLs + k + 32) + 8], _MM_HINT_T0);
        _mm_prefetch((const char *)&zout[2*((size_t)3*OLs + k + 32)], _MM_HINT_T0);
        _mm_prefetch((const char *)&zout[2*((size_t)3*OLs + k + 32) + 8], _MM_HINT_T0);
        /* ZBlockSplit load edge */
        const __m512d lane_re_0 = _mm512_loadu_pd(&zin[2*(size_t)k]);
        const __m512d lane_im_0 = _mm512_loadu_pd(&zin[2*(size_t)k + 8]);
        const __m512d lane_re_1 = _mm512_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m512d lane_im_1 = _mm512_loadu_pd(&zin[2*((size_t)1*Ls + k) + 8]);
        const __m512d lane_re_2 = _mm512_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m512d lane_im_2 = _mm512_loadu_pd(&zin[2*((size_t)2*Ls + k) + 8]);
        const __m512d lane_re_3 = _mm512_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m512d lane_im_3 = _mm512_loadu_pd(&zin[2*((size_t)3*Ls + k) + 8]);
        /* SU-scheduled body (pipeline) */
        const __m512d t0 = lane_re_3;
        const __m512d t1 = _mm512_loadu_pd(&tw_re[6*(size_t)k + 32]);
        const __m512d t2 = lane_im_3;
        const __m512d t3 = _mm512_loadu_pd(&tw_re[6*(size_t)k + 40]);
        const __m512d t4 = _mm512_fnmadd_pd(t2, t3, _mm512_mul_pd(t0, t1));
        const __m512d t5 = _mm512_fmadd_pd(t0, t3, _mm512_mul_pd(t2, t1));
        const __m512d t9 = lane_re_1;
        const __m512d t10 = _mm512_loadu_pd(&tw_re[6*(size_t)k + 0]);
        const __m512d t11 = lane_im_1;
        const __m512d t12 = _mm512_loadu_pd(&tw_re[6*(size_t)k + 8]);
        const __m512d t13 = _mm512_fnmadd_pd(t11, t12, _mm512_mul_pd(t9, t10));
        const __m512d t14 = _mm512_fmadd_pd(t9, t12, _mm512_mul_pd(t11, t10));
        const __m512d t16 = _mm512_sub_pd(t14, t5);
        const __m512d t18 = _mm512_sub_pd(t13, t4);
        const __m512d t35 = _mm512_add_pd(t5, t14);
        const __m512d t36 = _mm512_add_pd(t4, t13);
        const __m512d t20 = lane_re_2;
        const __m512d t21 = _mm512_loadu_pd(&tw_re[6*(size_t)k + 16]);
        const __m512d t22 = lane_im_2;
        const __m512d t23 = _mm512_loadu_pd(&tw_re[6*(size_t)k + 24]);
        const __m512d t24 = _mm512_fnmadd_pd(t22, t23, _mm512_mul_pd(t20, t21));
        const __m512d t25 = _mm512_fmadd_pd(t20, t23, _mm512_mul_pd(t22, t21));
        const __m512d t27 = lane_re_0;
        const __m512d t31 = _mm512_sub_pd(t27, t24);
        const __m512d t32 = _mm512_add_pd(t16, t31);
        const __m512d t43 = _mm512_sub_pd(t31, t16);
        const __m512d t39 = _mm512_add_pd(t24, t27);
        const __m512d t40 = _mm512_sub_pd(t39, t36);
        const __m512d t45 = _mm512_add_pd(t36, t39);
        const __m512d t28 = lane_im_0;
        const __m512d t29 = _mm512_sub_pd(t28, t25);
        const __m512d t34 = _mm512_sub_pd(t29, t18);
        const __m512d t44 = _mm512_add_pd(t18, t29);
        const __m512d t38 = _mm512_add_pd(t25, t28);
        const __m512d t42 = _mm512_sub_pd(t38, t35);
        const __m512d t46 = _mm512_add_pd(t35, t38);
        /* Z store edge (REINT) */
        const __m512d _pr_0 = t45;
        const __m512d _qi_0 = t46;
        _mm512_storeu_pd(&zout[2*(size_t)k], _mm512_permutex2var_pd(_pr_0, _zs_pe, _qi_0));
        _mm512_storeu_pd(&zout[2*(size_t)k + 8], _mm512_permutex2var_pd(_pr_0, _zs_po, _qi_0));
        const __m512d _pr_1 = t43;
        const __m512d _qi_1 = t44;
        _mm512_storeu_pd(&zout[2*((size_t)1*OLs + k)], _mm512_permutex2var_pd(_pr_1, _zs_pe, _qi_1));
        _mm512_storeu_pd(&zout[2*((size_t)1*OLs + k) + 8], _mm512_permutex2var_pd(_pr_1, _zs_po, _qi_1));
        const __m512d _pr_2 = t40;
        const __m512d _qi_2 = t42;
        _mm512_storeu_pd(&zout[2*((size_t)2*OLs + k)], _mm512_permutex2var_pd(_pr_2, _zs_pe, _qi_2));
        _mm512_storeu_pd(&zout[2*((size_t)2*OLs + k) + 8], _mm512_permutex2var_pd(_pr_2, _zs_po, _qi_2));
        const __m512d _pr_3 = t32;
        const __m512d _qi_3 = t34;
        _mm512_storeu_pd(&zout[2*((size_t)3*OLs + k)], _mm512_permutex2var_pd(_pr_3, _zs_pe, _qi_3));
        _mm512_storeu_pd(&zout[2*((size_t)3*OLs + k) + 8], _mm512_permutex2var_pd(_pr_3, _zs_po, _qi_3));
    }
}

__attribute__((target("avx512f")))
void radix4_z_tlfi_bwd_avx512(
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
