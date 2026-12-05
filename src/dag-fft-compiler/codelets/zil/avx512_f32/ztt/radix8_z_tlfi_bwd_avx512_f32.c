/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix8_z_tlfi_bwd_avx512_f32 - the last stage of ZTURN-T, of radix 8: combines 8 runs of the
 * work plane and stores the output in natural order, with a prefetch of the destination.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   The combination is that of a middle stage: for each of the `count` columns of a run of Ls
 *   elements, leg l, for l = 1..7, is multiplied by its twiddle, and then the backward DFT of the
 *   8 legs is taken. But the output leaves the plane: output p of column k goes to the caller's
 *   output, with the outputs OLs apart, which is natural order. Not normalized.
 *   tw_re is one stream for the stage: for each group of 16 columns, 7 records of 16 cosines and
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
 *   arithmetic             81: 44 add/sub, 14 mul, 22 fused multiply-add, 1 sign flip
 *   shuffles               16
 *   loads / stores         30 / 16
 *   prefetches             16
 *   values alive at once   20 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 8 --zp-tlfib --isa avx512_f32 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static __attribute__((always_inline)) inline void _ztlfi8b_body(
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
        _mm_prefetch((const char *)&zout[2*((size_t)4*OLs + k + 64)], _MM_HINT_T0);
        _mm_prefetch((const char *)&zout[2*((size_t)4*OLs + k + 64) + 16], _MM_HINT_T0);
        _mm_prefetch((const char *)&zout[2*((size_t)5*OLs + k + 64)], _MM_HINT_T0);
        _mm_prefetch((const char *)&zout[2*((size_t)5*OLs + k + 64) + 16], _MM_HINT_T0);
        _mm_prefetch((const char *)&zout[2*((size_t)6*OLs + k + 64)], _MM_HINT_T0);
        _mm_prefetch((const char *)&zout[2*((size_t)6*OLs + k + 64) + 16], _MM_HINT_T0);
        _mm_prefetch((const char *)&zout[2*((size_t)7*OLs + k + 64)], _MM_HINT_T0);
        _mm_prefetch((const char *)&zout[2*((size_t)7*OLs + k + 64) + 16], _MM_HINT_T0);
        /* ZBlockSplit load edge */
        const __m512 lane_re_0 = _mm512_loadu_ps(&zin[2*(size_t)k]);
        const __m512 lane_im_0 = _mm512_loadu_ps(&zin[2*(size_t)k + 16]);
        const __m512 lane_re_1 = _mm512_loadu_ps(&zin[2*((size_t)1*Ls + k)]);
        const __m512 lane_im_1 = _mm512_loadu_ps(&zin[2*((size_t)1*Ls + k) + 16]);
        const __m512 lane_re_2 = _mm512_loadu_ps(&zin[2*((size_t)2*Ls + k)]);
        const __m512 lane_im_2 = _mm512_loadu_ps(&zin[2*((size_t)2*Ls + k) + 16]);
        const __m512 lane_re_3 = _mm512_loadu_ps(&zin[2*((size_t)3*Ls + k)]);
        const __m512 lane_im_3 = _mm512_loadu_ps(&zin[2*((size_t)3*Ls + k) + 16]);
        const __m512 lane_re_4 = _mm512_loadu_ps(&zin[2*((size_t)4*Ls + k)]);
        const __m512 lane_im_4 = _mm512_loadu_ps(&zin[2*((size_t)4*Ls + k) + 16]);
        const __m512 lane_re_5 = _mm512_loadu_ps(&zin[2*((size_t)5*Ls + k)]);
        const __m512 lane_im_5 = _mm512_loadu_ps(&zin[2*((size_t)5*Ls + k) + 16]);
        const __m512 lane_re_6 = _mm512_loadu_ps(&zin[2*((size_t)6*Ls + k)]);
        const __m512 lane_im_6 = _mm512_loadu_ps(&zin[2*((size_t)6*Ls + k) + 16]);
        const __m512 lane_re_7 = _mm512_loadu_ps(&zin[2*((size_t)7*Ls + k)]);
        const __m512 lane_im_7 = _mm512_loadu_ps(&zin[2*((size_t)7*Ls + k) + 16]);
        /* SU-scheduled body (pipeline) */
        const __m512 t41 = _mm512_set1_ps(0.707106769f);
        const __m512 t0 = lane_re_7;
        const __m512 t1 = _mm512_loadu_ps(&tw_re[14*(size_t)k + 192]);
        const __m512 t2 = lane_im_7;
        const __m512 t3 = _mm512_loadu_ps(&tw_re[14*(size_t)k + 208]);
        const __m512 t5 = _mm512_fmadd_ps(t0, t3, _mm512_mul_ps(t2, t1));
        const __m512 t4 = _mm512_fnmadd_ps(t2, t3, _mm512_mul_ps(t0, t1));
        const __m512 t9 = lane_re_3;
        const __m512 t10 = _mm512_loadu_ps(&tw_re[14*(size_t)k + 64]);
        const __m512 t11 = lane_im_3;
        const __m512 t12 = _mm512_loadu_ps(&tw_re[14*(size_t)k + 80]);
        const __m512 t14 = _mm512_fmadd_ps(t9, t12, _mm512_mul_ps(t11, t10));
        const __m512 t13 = _mm512_fnmadd_ps(t11, t12, _mm512_mul_ps(t9, t10));
        const __m512 t16 = _mm512_sub_ps(t14, t5);
        const __m512 t18 = _mm512_sub_ps(t13, t4);
        const __m512 t82 = _mm512_add_ps(t5, t14);
        const __m512 t83 = _mm512_add_ps(t4, t13);
        const __m512 t21 = lane_re_5;
        const __m512 t22 = _mm512_loadu_ps(&tw_re[14*(size_t)k + 128]);
        const __m512 t23 = lane_im_5;
        const __m512 t24 = _mm512_loadu_ps(&tw_re[14*(size_t)k + 144]);
        const __m512 t25 = _mm512_fnmadd_ps(t23, t24, _mm512_mul_ps(t21, t22));
        const __m512 t26 = _mm512_fmadd_ps(t21, t24, _mm512_mul_ps(t23, t22));
        const __m512 t28 = lane_re_1;
        const __m512 t29 = _mm512_loadu_ps(&tw_re[14*(size_t)k + 0]);
        const __m512 t30 = lane_im_1;
        const __m512 t31 = _mm512_loadu_ps(&tw_re[14*(size_t)k + 16]);
        const __m512 t32 = _mm512_fnmadd_ps(t30, t31, _mm512_mul_ps(t28, t29));
        const __m512 t33 = _mm512_fmadd_ps(t28, t31, _mm512_mul_ps(t30, t29));
        const __m512 t36 = _mm512_sub_ps(t32, t25);
        const __m512 t34 = _mm512_sub_ps(t33, t26);
        const __m512 t38 = _mm512_add_ps(t16, t36);
        const __m512 t85 = _mm512_add_ps(t26, t33);
        const __m512 t86 = _mm512_add_ps(t25, t32);
        const __m512 t37 = _mm512_sub_ps(t34, t18);
        const __m512 t102 = _mm512_add_ps(t18, t34);
        const __m512 t103 = _mm512_sub_ps(t36, t16);
        const __m512 t87 = _mm512_sub_ps(t85, t82);
        const __m512 t89 = _mm512_sub_ps(t86, t83);
        const __m512 t114 = _mm512_add_ps(t82, t85);
        const __m512 t115 = _mm512_add_ps(t83, t86);
        const __m512 t40 = _mm512_sub_ps(_mm512_xor_ps(t38, _mm512_set1_ps(-0.0f)), t37);
        const __m512 t44 = _mm512_sub_ps(t38, t37);
        const __m512 t104 = _mm512_sub_ps(t103, t102);
        const __m512 t106 = _mm512_add_ps(t102, t103);
        const __m512 t47 = lane_re_6;
        const __m512 t48 = _mm512_loadu_ps(&tw_re[14*(size_t)k + 160]);
        const __m512 t49 = lane_im_6;
        const __m512 t50 = _mm512_loadu_ps(&tw_re[14*(size_t)k + 176]);
        const __m512 t51 = _mm512_fnmadd_ps(t49, t50, _mm512_mul_ps(t47, t48));
        const __m512 t52 = _mm512_fmadd_ps(t47, t50, _mm512_mul_ps(t49, t48));
        const __m512 t54 = lane_re_2;
        const __m512 t55 = _mm512_loadu_ps(&tw_re[14*(size_t)k + 32]);
        const __m512 t56 = lane_im_2;
        const __m512 t57 = _mm512_loadu_ps(&tw_re[14*(size_t)k + 48]);
        const __m512 t58 = _mm512_fnmadd_ps(t56, t57, _mm512_mul_ps(t54, t55));
        const __m512 t59 = _mm512_fmadd_ps(t54, t57, _mm512_mul_ps(t56, t55));
        const __m512 t60 = _mm512_sub_ps(t59, t52);
        const __m512 t62 = _mm512_sub_ps(t58, t51);
        const __m512 t91 = _mm512_add_ps(t52, t59);
        const __m512 t92 = _mm512_add_ps(t51, t58);
        const __m512 t65 = lane_re_4;
        const __m512 t66 = _mm512_loadu_ps(&tw_re[14*(size_t)k + 96]);
        const __m512 t67 = lane_im_4;
        const __m512 t68 = _mm512_loadu_ps(&tw_re[14*(size_t)k + 112]);
        const __m512 t69 = _mm512_fnmadd_ps(t67, t68, _mm512_mul_ps(t65, t66));
        const __m512 t70 = _mm512_fmadd_ps(t65, t68, _mm512_mul_ps(t67, t66));
        const __m512 t72 = lane_re_0;
        const __m512 t76 = _mm512_sub_ps(t72, t69);
        const __m512 t95 = _mm512_add_ps(t69, t72);
        const __m512 t78 = _mm512_add_ps(t60, t76);
        const __m512 t130 = _mm512_fnmadd_ps(t40, t41, t78);
        const __m512 t134 = _mm512_fmadd_ps(t40, t41, t78);
        const __m512 t98 = _mm512_sub_ps(t95, t92);
        const __m512 t99 = _mm512_add_ps(t87, t98);
        const __m512 t124 = _mm512_sub_ps(t98, t87);
        const __m512 t110 = _mm512_sub_ps(t76, t60);
        const __m512 t132 = _mm512_fnmadd_ps(t41, t104, t110);
        const __m512 t136 = _mm512_fmadd_ps(t41, t104, t110);
        const __m512 t118 = _mm512_add_ps(t92, t95);
        const __m512 t119 = _mm512_sub_ps(t118, t115);
        const __m512 t128 = _mm512_add_ps(t115, t118);
        const __m512 t73 = lane_im_0;
        const __m512 t74 = _mm512_sub_ps(t73, t70);
        const __m512 t94 = _mm512_add_ps(t70, t73);
        const __m512 t77 = _mm512_sub_ps(t74, t62);
        const __m512 t131 = _mm512_fnmadd_ps(t41, t44, t77);
        const __m512 t135 = _mm512_fmadd_ps(t41, t44, t77);
        const __m512 t96 = _mm512_sub_ps(t94, t91);
        const __m512 t101 = _mm512_sub_ps(t96, t89);
        const __m512 t125 = _mm512_add_ps(t89, t96);
        const __m512 t109 = _mm512_add_ps(t62, t74);
        const __m512 t133 = _mm512_fnmadd_ps(t41, t106, t109);
        const __m512 t137 = _mm512_fmadd_ps(t41, t106, t109);
        const __m512 t117 = _mm512_add_ps(t91, t94);
        const __m512 t121 = _mm512_sub_ps(t117, t114);
        const __m512 t129 = _mm512_add_ps(t114, t117);
        /* Z store edge (REINT) */
        const __m512 _pr_0 = t128;
        const __m512 _qi_0 = t129;
        _mm512_storeu_ps(&zout[2*(size_t)k], _mm512_permutex2var_ps(_pr_0, _zs_pe, _qi_0));
        _mm512_storeu_ps(&zout[2*(size_t)k + 16], _mm512_permutex2var_ps(_pr_0, _zs_po, _qi_0));
        const __m512 _pr_1 = t136;
        const __m512 _qi_1 = t137;
        _mm512_storeu_ps(&zout[2*((size_t)1*OLs + k)], _mm512_permutex2var_ps(_pr_1, _zs_pe, _qi_1));
        _mm512_storeu_ps(&zout[2*((size_t)1*OLs + k) + 16], _mm512_permutex2var_ps(_pr_1, _zs_po, _qi_1));
        const __m512 _pr_2 = t124;
        const __m512 _qi_2 = t125;
        _mm512_storeu_ps(&zout[2*((size_t)2*OLs + k)], _mm512_permutex2var_ps(_pr_2, _zs_pe, _qi_2));
        _mm512_storeu_ps(&zout[2*((size_t)2*OLs + k) + 16], _mm512_permutex2var_ps(_pr_2, _zs_po, _qi_2));
        const __m512 _pr_3 = t134;
        const __m512 _qi_3 = t135;
        _mm512_storeu_ps(&zout[2*((size_t)3*OLs + k)], _mm512_permutex2var_ps(_pr_3, _zs_pe, _qi_3));
        _mm512_storeu_ps(&zout[2*((size_t)3*OLs + k) + 16], _mm512_permutex2var_ps(_pr_3, _zs_po, _qi_3));
        const __m512 _pr_4 = t119;
        const __m512 _qi_4 = t121;
        _mm512_storeu_ps(&zout[2*((size_t)4*OLs + k)], _mm512_permutex2var_ps(_pr_4, _zs_pe, _qi_4));
        _mm512_storeu_ps(&zout[2*((size_t)4*OLs + k) + 16], _mm512_permutex2var_ps(_pr_4, _zs_po, _qi_4));
        const __m512 _pr_5 = t132;
        const __m512 _qi_5 = t133;
        _mm512_storeu_ps(&zout[2*((size_t)5*OLs + k)], _mm512_permutex2var_ps(_pr_5, _zs_pe, _qi_5));
        _mm512_storeu_ps(&zout[2*((size_t)5*OLs + k) + 16], _mm512_permutex2var_ps(_pr_5, _zs_po, _qi_5));
        const __m512 _pr_6 = t99;
        const __m512 _qi_6 = t101;
        _mm512_storeu_ps(&zout[2*((size_t)6*OLs + k)], _mm512_permutex2var_ps(_pr_6, _zs_pe, _qi_6));
        _mm512_storeu_ps(&zout[2*((size_t)6*OLs + k) + 16], _mm512_permutex2var_ps(_pr_6, _zs_po, _qi_6));
        const __m512 _pr_7 = t130;
        const __m512 _qi_7 = t131;
        _mm512_storeu_ps(&zout[2*((size_t)7*OLs + k)], _mm512_permutex2var_ps(_pr_7, _zs_pe, _qi_7));
        _mm512_storeu_ps(&zout[2*((size_t)7*OLs + k) + 16], _mm512_permutex2var_ps(_pr_7, _zs_po, _qi_7));
    }
}

__attribute__((target("avx512f,avx512dq")))
void radix8_z_tlfi_bwd_avx512_f32(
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
        _ztlfi8b_body(ip, op, tw_re, Ls, OLs, count);
        ip += 2 * (size_t)8 * Ls;
        op += 2 * (size_t)8 * OLs;
    }
}
