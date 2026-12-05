/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix4_z_tlfi_bwd_avx512_f32 - the last stage of ZTURN-T, of radix 4: combines 4 runs of the
 * work plane and stores the output in natural order, with a prefetch of the destination.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   The combination is that of a middle stage: for each of the `count` columns of a run of Ls
 *   elements, leg l, for l = 1..3, is multiplied by its twiddle, and then the backward DFT of the
 *   4 legs is taken. But the output leaves the plane: output p of column k goes to the caller's
 *   output, with the outputs OLs apart, which is natural order. Not normalized.
 *   tw_re is one stream for the stage: for each group of 16 columns, 3 records of 16 cosines and
 *   then 16 sines. The twiddle varies along a run and is the same in every group, so the stream
 *   starts again for each group. The caller passes the table conjugated. tw_im is not used.
 *   This is the kernel for a transform in place. The destination is then the caller's array,
 *   which left the cache while the plane was worked on, and a store into it would wait for its
 *   line. So before each group of columns the kernel prefetches the lines that it will write 4
 *   groups later. The arithmetic is that of tlf, bit for bit.
 *   A kernel of the interleaved library: the caller's data is interleaved complex, and the work
 *   plane of ZTURN-T is in blocks of 16 real parts and then 16 imaginary parts.
 *   count must be a multiple of 16: the loop takes 16 columns for each iteration.
 *
 * Figures, one iteration of the column loop: 16 columns
 *   register width         512 bits (zmm): 16 floats in a register, 32 registers
 *   arithmetic             28: 16 add/sub, 6 mul, 6 fused multiply-add, 0 sign flips
 *   shuffles               8
 *   loads / stores         14 / 8
 *   prefetches             8
 *   values alive at once   11 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 4 --zp-tlfib --isa avx512_f32 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static __attribute__((always_inline)) inline void _ztlfi4b_body(
    const float * zin, float * zout,
    const float *tw_re, size_t Ls, size_t OLs, size_t count)
{
    const __m512i _zs_pe = _mm512_setr_epi32(0,16,1,17,2,18,3,19,4,20,5,21,6,22,7,23);
    const __m512i _zs_po = _mm512_setr_epi32(8,24,9,25,10,26,11,27,12,28,13,29,14,30,15,31);
    for (size_t k = 0; k + 16 <= count; k += 16) {
        _mm_prefetch((const char *)&zout[2*((size_t)0*OLs + k + 64)], _MM_HINT_T0);
        _mm_prefetch((const char *)&zout[2*((size_t)0*OLs + k + 64) + 16], _MM_HINT_T0);
        _mm_prefetch((const char *)&zout[2*((size_t)1*OLs + k + 64)], _MM_HINT_T0);
        _mm_prefetch((const char *)&zout[2*((size_t)1*OLs + k + 64) + 16], _MM_HINT_T0);
        _mm_prefetch((const char *)&zout[2*((size_t)2*OLs + k + 64)], _MM_HINT_T0);
        _mm_prefetch((const char *)&zout[2*((size_t)2*OLs + k + 64) + 16], _MM_HINT_T0);
        _mm_prefetch((const char *)&zout[2*((size_t)3*OLs + k + 64)], _MM_HINT_T0);
        _mm_prefetch((const char *)&zout[2*((size_t)3*OLs + k + 64) + 16], _MM_HINT_T0);
        /* ZBlockSplit load edge */
        const __m512 lane_re_0 = _mm512_loadu_ps(&zin[2*(size_t)k]);
        const __m512 lane_im_0 = _mm512_loadu_ps(&zin[2*(size_t)k + 16]);
        const __m512 lane_re_1 = _mm512_loadu_ps(&zin[2*((size_t)1*Ls + k)]);
        const __m512 lane_im_1 = _mm512_loadu_ps(&zin[2*((size_t)1*Ls + k) + 16]);
        const __m512 lane_re_2 = _mm512_loadu_ps(&zin[2*((size_t)2*Ls + k)]);
        const __m512 lane_im_2 = _mm512_loadu_ps(&zin[2*((size_t)2*Ls + k) + 16]);
        const __m512 lane_re_3 = _mm512_loadu_ps(&zin[2*((size_t)3*Ls + k)]);
        const __m512 lane_im_3 = _mm512_loadu_ps(&zin[2*((size_t)3*Ls + k) + 16]);
        /* SU-scheduled body (pipeline) */
        const __m512 t0 = lane_re_3;
        const __m512 t1 = _mm512_loadu_ps(&tw_re[6*(size_t)k + 64]);
        const __m512 t2 = lane_im_3;
        const __m512 t3 = _mm512_loadu_ps(&tw_re[6*(size_t)k + 80]);
        const __m512 t4 = _mm512_fnmadd_ps(t2, t3, _mm512_mul_ps(t0, t1));
        const __m512 t5 = _mm512_fmadd_ps(t0, t3, _mm512_mul_ps(t2, t1));
        const __m512 t9 = lane_re_1;
        const __m512 t10 = _mm512_loadu_ps(&tw_re[6*(size_t)k + 0]);
        const __m512 t11 = lane_im_1;
        const __m512 t12 = _mm512_loadu_ps(&tw_re[6*(size_t)k + 16]);
        const __m512 t13 = _mm512_fnmadd_ps(t11, t12, _mm512_mul_ps(t9, t10));
        const __m512 t14 = _mm512_fmadd_ps(t9, t12, _mm512_mul_ps(t11, t10));
        const __m512 t16 = _mm512_sub_ps(t14, t5);
        const __m512 t18 = _mm512_sub_ps(t13, t4);
        const __m512 t35 = _mm512_add_ps(t5, t14);
        const __m512 t36 = _mm512_add_ps(t4, t13);
        const __m512 t20 = lane_re_2;
        const __m512 t21 = _mm512_loadu_ps(&tw_re[6*(size_t)k + 32]);
        const __m512 t22 = lane_im_2;
        const __m512 t23 = _mm512_loadu_ps(&tw_re[6*(size_t)k + 48]);
        const __m512 t24 = _mm512_fnmadd_ps(t22, t23, _mm512_mul_ps(t20, t21));
        const __m512 t25 = _mm512_fmadd_ps(t20, t23, _mm512_mul_ps(t22, t21));
        const __m512 t27 = lane_re_0;
        const __m512 t31 = _mm512_sub_ps(t27, t24);
        const __m512 t32 = _mm512_add_ps(t16, t31);
        const __m512 t43 = _mm512_sub_ps(t31, t16);
        const __m512 t39 = _mm512_add_ps(t24, t27);
        const __m512 t40 = _mm512_sub_ps(t39, t36);
        const __m512 t45 = _mm512_add_ps(t36, t39);
        const __m512 t28 = lane_im_0;
        const __m512 t29 = _mm512_sub_ps(t28, t25);
        const __m512 t34 = _mm512_sub_ps(t29, t18);
        const __m512 t44 = _mm512_add_ps(t18, t29);
        const __m512 t38 = _mm512_add_ps(t25, t28);
        const __m512 t42 = _mm512_sub_ps(t38, t35);
        const __m512 t46 = _mm512_add_ps(t35, t38);
        /* Z store edge (REINT) */
        const __m512 _pr_0 = t45;
        const __m512 _qi_0 = t46;
        _mm512_storeu_ps(&zout[2*(size_t)k], _mm512_permutex2var_ps(_pr_0, _zs_pe, _qi_0));
        _mm512_storeu_ps(&zout[2*(size_t)k + 16], _mm512_permutex2var_ps(_pr_0, _zs_po, _qi_0));
        const __m512 _pr_1 = t43;
        const __m512 _qi_1 = t44;
        _mm512_storeu_ps(&zout[2*((size_t)1*OLs + k)], _mm512_permutex2var_ps(_pr_1, _zs_pe, _qi_1));
        _mm512_storeu_ps(&zout[2*((size_t)1*OLs + k) + 16], _mm512_permutex2var_ps(_pr_1, _zs_po, _qi_1));
        const __m512 _pr_2 = t40;
        const __m512 _qi_2 = t42;
        _mm512_storeu_ps(&zout[2*((size_t)2*OLs + k)], _mm512_permutex2var_ps(_pr_2, _zs_pe, _qi_2));
        _mm512_storeu_ps(&zout[2*((size_t)2*OLs + k) + 16], _mm512_permutex2var_ps(_pr_2, _zs_po, _qi_2));
        const __m512 _pr_3 = t32;
        const __m512 _qi_3 = t34;
        _mm512_storeu_ps(&zout[2*((size_t)3*OLs + k)], _mm512_permutex2var_ps(_pr_3, _zs_pe, _qi_3));
        _mm512_storeu_ps(&zout[2*((size_t)3*OLs + k) + 16], _mm512_permutex2var_ps(_pr_3, _zs_po, _qi_3));
    }
}

__attribute__((target("avx512f,avx512dq")))
void radix4_z_tlfi_bwd_avx512_f32(
    const float *            zin,
    const float *            zin_unused,
    float       *            zout,
    float       *            zout_unused,
    const float * tw_re, const float * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im; (void)OGs;
    const float *ip = zin;
    float *op = zout;
    for (size_t g = 0; g < Gs; g++) {
        _ztlfi4b_body(ip, op, tw_re, Ls, OLs, count);
        ip += 2 * (size_t)4 * Ls;
        op += 2 * (size_t)4 * OLs;
    }
}
