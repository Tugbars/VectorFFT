/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix8_z_tlfi_bwd_avx512 - the last stage of ZTURN-T, of radix 8: combines 8 runs of the work
 * plane and stores the output in natural order, with a prefetch of the destination.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   The combination is that of a middle stage: for each of the `count` columns of a run of Ls
 *   elements, leg l, for l = 1..7, is multiplied by its twiddle, and then the backward DFT of the
 *   8 legs is taken. But the output leaves the plane: output p of column k goes to the caller's
 *   output, with the outputs OLs apart, which is natural order. Not normalized.
 *   tw_re is one stream for the stage: for each group of 8 columns, 7 records of 8 cosines and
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
 *   arithmetic             81: 44 add/sub, 14 mul, 22 fused multiply-add, 1 sign flip
 *   shuffles               16
 *   loads / stores         30 / 16
 *   prefetches             16
 *   values alive at once   20 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 8 --zp-tlfib --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static __attribute__((always_inline)) inline void _ztlfi8b_body(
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
        _mm_prefetch((const char *)&zout[2*((size_t)4*OLs + k + 32)], _MM_HINT_T0);
        _mm_prefetch((const char *)&zout[2*((size_t)4*OLs + k + 32) + 8], _MM_HINT_T0);
        _mm_prefetch((const char *)&zout[2*((size_t)5*OLs + k + 32)], _MM_HINT_T0);
        _mm_prefetch((const char *)&zout[2*((size_t)5*OLs + k + 32) + 8], _MM_HINT_T0);
        _mm_prefetch((const char *)&zout[2*((size_t)6*OLs + k + 32)], _MM_HINT_T0);
        _mm_prefetch((const char *)&zout[2*((size_t)6*OLs + k + 32) + 8], _MM_HINT_T0);
        _mm_prefetch((const char *)&zout[2*((size_t)7*OLs + k + 32)], _MM_HINT_T0);
        _mm_prefetch((const char *)&zout[2*((size_t)7*OLs + k + 32) + 8], _MM_HINT_T0);
        /* ZBlockSplit load edge */
        const __m512d lane_re_0 = _mm512_loadu_pd(&zin[2*(size_t)k]);
        const __m512d lane_im_0 = _mm512_loadu_pd(&zin[2*(size_t)k + 8]);
        const __m512d lane_re_1 = _mm512_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m512d lane_im_1 = _mm512_loadu_pd(&zin[2*((size_t)1*Ls + k) + 8]);
        const __m512d lane_re_2 = _mm512_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m512d lane_im_2 = _mm512_loadu_pd(&zin[2*((size_t)2*Ls + k) + 8]);
        const __m512d lane_re_3 = _mm512_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m512d lane_im_3 = _mm512_loadu_pd(&zin[2*((size_t)3*Ls + k) + 8]);
        const __m512d lane_re_4 = _mm512_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m512d lane_im_4 = _mm512_loadu_pd(&zin[2*((size_t)4*Ls + k) + 8]);
        const __m512d lane_re_5 = _mm512_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m512d lane_im_5 = _mm512_loadu_pd(&zin[2*((size_t)5*Ls + k) + 8]);
        const __m512d lane_re_6 = _mm512_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m512d lane_im_6 = _mm512_loadu_pd(&zin[2*((size_t)6*Ls + k) + 8]);
        const __m512d lane_re_7 = _mm512_loadu_pd(&zin[2*((size_t)7*Ls + k)]);
        const __m512d lane_im_7 = _mm512_loadu_pd(&zin[2*((size_t)7*Ls + k) + 8]);
        /* SU-scheduled body (pipeline) */
        const __m512d t41 = _mm512_set1_pd(0.70710678118654757);
        const __m512d t0 = lane_re_7;
        const __m512d t1 = _mm512_loadu_pd(&tw_re[14*(size_t)k + 96]);
        const __m512d t2 = lane_im_7;
        const __m512d t3 = _mm512_loadu_pd(&tw_re[14*(size_t)k + 104]);
        const __m512d t5 = _mm512_fmadd_pd(t0, t3, _mm512_mul_pd(t2, t1));
        const __m512d t4 = _mm512_fnmadd_pd(t2, t3, _mm512_mul_pd(t0, t1));
        const __m512d t9 = lane_re_3;
        const __m512d t10 = _mm512_loadu_pd(&tw_re[14*(size_t)k + 32]);
        const __m512d t11 = lane_im_3;
        const __m512d t12 = _mm512_loadu_pd(&tw_re[14*(size_t)k + 40]);
        const __m512d t14 = _mm512_fmadd_pd(t9, t12, _mm512_mul_pd(t11, t10));
        const __m512d t13 = _mm512_fnmadd_pd(t11, t12, _mm512_mul_pd(t9, t10));
        const __m512d t16 = _mm512_sub_pd(t14, t5);
        const __m512d t18 = _mm512_sub_pd(t13, t4);
        const __m512d t82 = _mm512_add_pd(t5, t14);
        const __m512d t83 = _mm512_add_pd(t4, t13);
        const __m512d t21 = lane_re_5;
        const __m512d t22 = _mm512_loadu_pd(&tw_re[14*(size_t)k + 64]);
        const __m512d t23 = lane_im_5;
        const __m512d t24 = _mm512_loadu_pd(&tw_re[14*(size_t)k + 72]);
        const __m512d t25 = _mm512_fnmadd_pd(t23, t24, _mm512_mul_pd(t21, t22));
        const __m512d t26 = _mm512_fmadd_pd(t21, t24, _mm512_mul_pd(t23, t22));
        const __m512d t28 = lane_re_1;
        const __m512d t29 = _mm512_loadu_pd(&tw_re[14*(size_t)k + 0]);
        const __m512d t30 = lane_im_1;
        const __m512d t31 = _mm512_loadu_pd(&tw_re[14*(size_t)k + 8]);
        const __m512d t32 = _mm512_fnmadd_pd(t30, t31, _mm512_mul_pd(t28, t29));
        const __m512d t33 = _mm512_fmadd_pd(t28, t31, _mm512_mul_pd(t30, t29));
        const __m512d t36 = _mm512_sub_pd(t32, t25);
        const __m512d t34 = _mm512_sub_pd(t33, t26);
        const __m512d t38 = _mm512_add_pd(t16, t36);
        const __m512d t85 = _mm512_add_pd(t26, t33);
        const __m512d t86 = _mm512_add_pd(t25, t32);
        const __m512d t37 = _mm512_sub_pd(t34, t18);
        const __m512d t102 = _mm512_add_pd(t18, t34);
        const __m512d t103 = _mm512_sub_pd(t36, t16);
        const __m512d t87 = _mm512_sub_pd(t85, t82);
        const __m512d t89 = _mm512_sub_pd(t86, t83);
        const __m512d t114 = _mm512_add_pd(t82, t85);
        const __m512d t115 = _mm512_add_pd(t83, t86);
        const __m512d t40 = _mm512_sub_pd(_mm512_xor_pd(t38, _mm512_set1_pd(-0.0)), t37);
        const __m512d t44 = _mm512_sub_pd(t38, t37);
        const __m512d t104 = _mm512_sub_pd(t103, t102);
        const __m512d t106 = _mm512_add_pd(t102, t103);
        const __m512d t47 = lane_re_6;
        const __m512d t48 = _mm512_loadu_pd(&tw_re[14*(size_t)k + 80]);
        const __m512d t49 = lane_im_6;
        const __m512d t50 = _mm512_loadu_pd(&tw_re[14*(size_t)k + 88]);
        const __m512d t51 = _mm512_fnmadd_pd(t49, t50, _mm512_mul_pd(t47, t48));
        const __m512d t52 = _mm512_fmadd_pd(t47, t50, _mm512_mul_pd(t49, t48));
        const __m512d t54 = lane_re_2;
        const __m512d t55 = _mm512_loadu_pd(&tw_re[14*(size_t)k + 16]);
        const __m512d t56 = lane_im_2;
        const __m512d t57 = _mm512_loadu_pd(&tw_re[14*(size_t)k + 24]);
        const __m512d t58 = _mm512_fnmadd_pd(t56, t57, _mm512_mul_pd(t54, t55));
        const __m512d t59 = _mm512_fmadd_pd(t54, t57, _mm512_mul_pd(t56, t55));
        const __m512d t60 = _mm512_sub_pd(t59, t52);
        const __m512d t62 = _mm512_sub_pd(t58, t51);
        const __m512d t91 = _mm512_add_pd(t52, t59);
        const __m512d t92 = _mm512_add_pd(t51, t58);
        const __m512d t65 = lane_re_4;
        const __m512d t66 = _mm512_loadu_pd(&tw_re[14*(size_t)k + 48]);
        const __m512d t67 = lane_im_4;
        const __m512d t68 = _mm512_loadu_pd(&tw_re[14*(size_t)k + 56]);
        const __m512d t69 = _mm512_fnmadd_pd(t67, t68, _mm512_mul_pd(t65, t66));
        const __m512d t70 = _mm512_fmadd_pd(t65, t68, _mm512_mul_pd(t67, t66));
        const __m512d t72 = lane_re_0;
        const __m512d t76 = _mm512_sub_pd(t72, t69);
        const __m512d t95 = _mm512_add_pd(t69, t72);
        const __m512d t78 = _mm512_add_pd(t60, t76);
        const __m512d t130 = _mm512_fnmadd_pd(t40, t41, t78);
        const __m512d t134 = _mm512_fmadd_pd(t40, t41, t78);
        const __m512d t98 = _mm512_sub_pd(t95, t92);
        const __m512d t99 = _mm512_add_pd(t87, t98);
        const __m512d t124 = _mm512_sub_pd(t98, t87);
        const __m512d t110 = _mm512_sub_pd(t76, t60);
        const __m512d t132 = _mm512_fnmadd_pd(t41, t104, t110);
        const __m512d t136 = _mm512_fmadd_pd(t41, t104, t110);
        const __m512d t118 = _mm512_add_pd(t92, t95);
        const __m512d t119 = _mm512_sub_pd(t118, t115);
        const __m512d t128 = _mm512_add_pd(t115, t118);
        const __m512d t73 = lane_im_0;
        const __m512d t74 = _mm512_sub_pd(t73, t70);
        const __m512d t94 = _mm512_add_pd(t70, t73);
        const __m512d t77 = _mm512_sub_pd(t74, t62);
        const __m512d t131 = _mm512_fnmadd_pd(t41, t44, t77);
        const __m512d t135 = _mm512_fmadd_pd(t41, t44, t77);
        const __m512d t96 = _mm512_sub_pd(t94, t91);
        const __m512d t101 = _mm512_sub_pd(t96, t89);
        const __m512d t125 = _mm512_add_pd(t89, t96);
        const __m512d t109 = _mm512_add_pd(t62, t74);
        const __m512d t133 = _mm512_fnmadd_pd(t41, t106, t109);
        const __m512d t137 = _mm512_fmadd_pd(t41, t106, t109);
        const __m512d t117 = _mm512_add_pd(t91, t94);
        const __m512d t121 = _mm512_sub_pd(t117, t114);
        const __m512d t129 = _mm512_add_pd(t114, t117);
        /* Z store edge (REINT) */
        const __m512d _pr_0 = t128;
        const __m512d _qi_0 = t129;
        _mm512_storeu_pd(&zout[2*(size_t)k], _mm512_permutex2var_pd(_pr_0, _zs_pe, _qi_0));
        _mm512_storeu_pd(&zout[2*(size_t)k + 8], _mm512_permutex2var_pd(_pr_0, _zs_po, _qi_0));
        const __m512d _pr_1 = t136;
        const __m512d _qi_1 = t137;
        _mm512_storeu_pd(&zout[2*((size_t)1*OLs + k)], _mm512_permutex2var_pd(_pr_1, _zs_pe, _qi_1));
        _mm512_storeu_pd(&zout[2*((size_t)1*OLs + k) + 8], _mm512_permutex2var_pd(_pr_1, _zs_po, _qi_1));
        const __m512d _pr_2 = t124;
        const __m512d _qi_2 = t125;
        _mm512_storeu_pd(&zout[2*((size_t)2*OLs + k)], _mm512_permutex2var_pd(_pr_2, _zs_pe, _qi_2));
        _mm512_storeu_pd(&zout[2*((size_t)2*OLs + k) + 8], _mm512_permutex2var_pd(_pr_2, _zs_po, _qi_2));
        const __m512d _pr_3 = t134;
        const __m512d _qi_3 = t135;
        _mm512_storeu_pd(&zout[2*((size_t)3*OLs + k)], _mm512_permutex2var_pd(_pr_3, _zs_pe, _qi_3));
        _mm512_storeu_pd(&zout[2*((size_t)3*OLs + k) + 8], _mm512_permutex2var_pd(_pr_3, _zs_po, _qi_3));
        const __m512d _pr_4 = t119;
        const __m512d _qi_4 = t121;
        _mm512_storeu_pd(&zout[2*((size_t)4*OLs + k)], _mm512_permutex2var_pd(_pr_4, _zs_pe, _qi_4));
        _mm512_storeu_pd(&zout[2*((size_t)4*OLs + k) + 8], _mm512_permutex2var_pd(_pr_4, _zs_po, _qi_4));
        const __m512d _pr_5 = t132;
        const __m512d _qi_5 = t133;
        _mm512_storeu_pd(&zout[2*((size_t)5*OLs + k)], _mm512_permutex2var_pd(_pr_5, _zs_pe, _qi_5));
        _mm512_storeu_pd(&zout[2*((size_t)5*OLs + k) + 8], _mm512_permutex2var_pd(_pr_5, _zs_po, _qi_5));
        const __m512d _pr_6 = t99;
        const __m512d _qi_6 = t101;
        _mm512_storeu_pd(&zout[2*((size_t)6*OLs + k)], _mm512_permutex2var_pd(_pr_6, _zs_pe, _qi_6));
        _mm512_storeu_pd(&zout[2*((size_t)6*OLs + k) + 8], _mm512_permutex2var_pd(_pr_6, _zs_po, _qi_6));
        const __m512d _pr_7 = t130;
        const __m512d _qi_7 = t131;
        _mm512_storeu_pd(&zout[2*((size_t)7*OLs + k)], _mm512_permutex2var_pd(_pr_7, _zs_pe, _qi_7));
        _mm512_storeu_pd(&zout[2*((size_t)7*OLs + k) + 8], _mm512_permutex2var_pd(_pr_7, _zs_po, _qi_7));
    }
}

__attribute__((target("avx512f")))
void radix8_z_tlfi_bwd_avx512(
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
        _ztlfi8b_body(ip, op, tw_re, Ls, OLs, count);
        ip += 2 * (size_t)8 * Ls;
        op += 2 * (size_t)8 * OLs;
    }
}
