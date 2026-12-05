/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix8_z_tlfi_bwd_avx2_f32 - the last stage of ZTURN-T, of radix 8: combines 8 runs of the work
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
 *   register width         256 bits (ymm): 8 floats in a register, 16 registers
 *   arithmetic             81: 44 add/sub, 14 mul, 22 fused multiply-add, 1 sign flip
 *   shuffles               32
 *   loads / stores         30 / 16
 *   prefetches             8
 *   values alive at once   20 at most, in the order written
 *   stack, GCC 16.2 -O3    4 stores, 6 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 8 --zp-tlfib --isa avx2_f32 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static __attribute__((always_inline)) inline void _ztlfi8b_body(
    const float * zin, float * zout,
    const float *tw_re, size_t Ls, size_t OLs, size_t count)
{
    for (size_t k = 0; k + 8 <= count; k += 8) {
        _mm_prefetch((const char *)&zout[2*((size_t)0*OLs + k + 32)], _MM_HINT_T0);
        _mm_prefetch((const char *)&zout[2*((size_t)1*OLs + k + 32)], _MM_HINT_T0);
        _mm_prefetch((const char *)&zout[2*((size_t)2*OLs + k + 32)], _MM_HINT_T0);
        _mm_prefetch((const char *)&zout[2*((size_t)3*OLs + k + 32)], _MM_HINT_T0);
        _mm_prefetch((const char *)&zout[2*((size_t)4*OLs + k + 32)], _MM_HINT_T0);
        _mm_prefetch((const char *)&zout[2*((size_t)5*OLs + k + 32)], _MM_HINT_T0);
        _mm_prefetch((const char *)&zout[2*((size_t)6*OLs + k + 32)], _MM_HINT_T0);
        _mm_prefetch((const char *)&zout[2*((size_t)7*OLs + k + 32)], _MM_HINT_T0);
        /* ZBlockSplit load edge */
        const __m256 lane_re_0 = _mm256_loadu_ps(&zin[2*(size_t)k]);
        const __m256 lane_im_0 = _mm256_loadu_ps(&zin[2*(size_t)k + 8]);
        const __m256 lane_re_1 = _mm256_loadu_ps(&zin[2*((size_t)1*Ls + k)]);
        const __m256 lane_im_1 = _mm256_loadu_ps(&zin[2*((size_t)1*Ls + k) + 8]);
        const __m256 lane_re_2 = _mm256_loadu_ps(&zin[2*((size_t)2*Ls + k)]);
        const __m256 lane_im_2 = _mm256_loadu_ps(&zin[2*((size_t)2*Ls + k) + 8]);
        const __m256 lane_re_3 = _mm256_loadu_ps(&zin[2*((size_t)3*Ls + k)]);
        const __m256 lane_im_3 = _mm256_loadu_ps(&zin[2*((size_t)3*Ls + k) + 8]);
        const __m256 lane_re_4 = _mm256_loadu_ps(&zin[2*((size_t)4*Ls + k)]);
        const __m256 lane_im_4 = _mm256_loadu_ps(&zin[2*((size_t)4*Ls + k) + 8]);
        const __m256 lane_re_5 = _mm256_loadu_ps(&zin[2*((size_t)5*Ls + k)]);
        const __m256 lane_im_5 = _mm256_loadu_ps(&zin[2*((size_t)5*Ls + k) + 8]);
        const __m256 lane_re_6 = _mm256_loadu_ps(&zin[2*((size_t)6*Ls + k)]);
        const __m256 lane_im_6 = _mm256_loadu_ps(&zin[2*((size_t)6*Ls + k) + 8]);
        const __m256 lane_re_7 = _mm256_loadu_ps(&zin[2*((size_t)7*Ls + k)]);
        const __m256 lane_im_7 = _mm256_loadu_ps(&zin[2*((size_t)7*Ls + k) + 8]);
        /* SU-scheduled body (pipeline) */
        const __m256 t41 = _mm256_set1_ps(0.707106769f);
        const __m256 t0 = lane_re_7;
        const __m256 t1 = _mm256_loadu_ps(&tw_re[14*(size_t)k + 96]);
        const __m256 t2 = lane_im_7;
        const __m256 t3 = _mm256_loadu_ps(&tw_re[14*(size_t)k + 104]);
        const __m256 t5 = _mm256_fmadd_ps(t0, t3, _mm256_mul_ps(t2, t1));
        const __m256 t4 = _mm256_fnmadd_ps(t2, t3, _mm256_mul_ps(t0, t1));
        const __m256 t9 = lane_re_3;
        const __m256 t10 = _mm256_loadu_ps(&tw_re[14*(size_t)k + 32]);
        const __m256 t11 = lane_im_3;
        const __m256 t12 = _mm256_loadu_ps(&tw_re[14*(size_t)k + 40]);
        const __m256 t14 = _mm256_fmadd_ps(t9, t12, _mm256_mul_ps(t11, t10));
        const __m256 t13 = _mm256_fnmadd_ps(t11, t12, _mm256_mul_ps(t9, t10));
        const __m256 t16 = _mm256_sub_ps(t14, t5);
        const __m256 t18 = _mm256_sub_ps(t13, t4);
        const __m256 t82 = _mm256_add_ps(t5, t14);
        const __m256 t83 = _mm256_add_ps(t4, t13);
        const __m256 t21 = lane_re_5;
        const __m256 t22 = _mm256_loadu_ps(&tw_re[14*(size_t)k + 64]);
        const __m256 t23 = lane_im_5;
        const __m256 t24 = _mm256_loadu_ps(&tw_re[14*(size_t)k + 72]);
        const __m256 t25 = _mm256_fnmadd_ps(t23, t24, _mm256_mul_ps(t21, t22));
        const __m256 t26 = _mm256_fmadd_ps(t21, t24, _mm256_mul_ps(t23, t22));
        const __m256 t28 = lane_re_1;
        const __m256 t29 = _mm256_loadu_ps(&tw_re[14*(size_t)k + 0]);
        const __m256 t30 = lane_im_1;
        const __m256 t31 = _mm256_loadu_ps(&tw_re[14*(size_t)k + 8]);
        const __m256 t32 = _mm256_fnmadd_ps(t30, t31, _mm256_mul_ps(t28, t29));
        const __m256 t33 = _mm256_fmadd_ps(t28, t31, _mm256_mul_ps(t30, t29));
        const __m256 t36 = _mm256_sub_ps(t32, t25);
        const __m256 t34 = _mm256_sub_ps(t33, t26);
        const __m256 t38 = _mm256_add_ps(t16, t36);
        const __m256 t85 = _mm256_add_ps(t26, t33);
        const __m256 t86 = _mm256_add_ps(t25, t32);
        const __m256 t37 = _mm256_sub_ps(t34, t18);
        const __m256 t102 = _mm256_add_ps(t18, t34);
        const __m256 t103 = _mm256_sub_ps(t36, t16);
        const __m256 t87 = _mm256_sub_ps(t85, t82);
        const __m256 t89 = _mm256_sub_ps(t86, t83);
        const __m256 t114 = _mm256_add_ps(t82, t85);
        const __m256 t115 = _mm256_add_ps(t83, t86);
        const __m256 t40 = _mm256_sub_ps(_mm256_xor_ps(t38, _mm256_set1_ps(-0.0f)), t37);
        const __m256 t44 = _mm256_sub_ps(t38, t37);
        const __m256 t104 = _mm256_sub_ps(t103, t102);
        const __m256 t106 = _mm256_add_ps(t102, t103);
        const __m256 t47 = lane_re_6;
        const __m256 t48 = _mm256_loadu_ps(&tw_re[14*(size_t)k + 80]);
        const __m256 t49 = lane_im_6;
        const __m256 t50 = _mm256_loadu_ps(&tw_re[14*(size_t)k + 88]);
        const __m256 t51 = _mm256_fnmadd_ps(t49, t50, _mm256_mul_ps(t47, t48));
        const __m256 t52 = _mm256_fmadd_ps(t47, t50, _mm256_mul_ps(t49, t48));
        const __m256 t54 = lane_re_2;
        const __m256 t55 = _mm256_loadu_ps(&tw_re[14*(size_t)k + 16]);
        const __m256 t56 = lane_im_2;
        const __m256 t57 = _mm256_loadu_ps(&tw_re[14*(size_t)k + 24]);
        const __m256 t58 = _mm256_fnmadd_ps(t56, t57, _mm256_mul_ps(t54, t55));
        const __m256 t59 = _mm256_fmadd_ps(t54, t57, _mm256_mul_ps(t56, t55));
        const __m256 t60 = _mm256_sub_ps(t59, t52);
        const __m256 t62 = _mm256_sub_ps(t58, t51);
        const __m256 t91 = _mm256_add_ps(t52, t59);
        const __m256 t92 = _mm256_add_ps(t51, t58);
        const __m256 t65 = lane_re_4;
        const __m256 t66 = _mm256_loadu_ps(&tw_re[14*(size_t)k + 48]);
        const __m256 t67 = lane_im_4;
        const __m256 t68 = _mm256_loadu_ps(&tw_re[14*(size_t)k + 56]);
        const __m256 t69 = _mm256_fnmadd_ps(t67, t68, _mm256_mul_ps(t65, t66));
        const __m256 t70 = _mm256_fmadd_ps(t65, t68, _mm256_mul_ps(t67, t66));
        const __m256 t72 = lane_re_0;
        const __m256 t76 = _mm256_sub_ps(t72, t69);
        const __m256 t95 = _mm256_add_ps(t69, t72);
        const __m256 t78 = _mm256_add_ps(t60, t76);
        const __m256 t130 = _mm256_fnmadd_ps(t40, t41, t78);
        const __m256 t134 = _mm256_fmadd_ps(t40, t41, t78);
        const __m256 t98 = _mm256_sub_ps(t95, t92);
        const __m256 t99 = _mm256_add_ps(t87, t98);
        const __m256 t124 = _mm256_sub_ps(t98, t87);
        const __m256 t110 = _mm256_sub_ps(t76, t60);
        const __m256 t132 = _mm256_fnmadd_ps(t41, t104, t110);
        const __m256 t136 = _mm256_fmadd_ps(t41, t104, t110);
        const __m256 t118 = _mm256_add_ps(t92, t95);
        const __m256 t119 = _mm256_sub_ps(t118, t115);
        const __m256 t128 = _mm256_add_ps(t115, t118);
        const __m256 t73 = lane_im_0;
        const __m256 t74 = _mm256_sub_ps(t73, t70);
        const __m256 t94 = _mm256_add_ps(t70, t73);
        const __m256 t77 = _mm256_sub_ps(t74, t62);
        const __m256 t131 = _mm256_fnmadd_ps(t41, t44, t77);
        const __m256 t135 = _mm256_fmadd_ps(t41, t44, t77);
        const __m256 t96 = _mm256_sub_ps(t94, t91);
        const __m256 t101 = _mm256_sub_ps(t96, t89);
        const __m256 t125 = _mm256_add_ps(t89, t96);
        const __m256 t109 = _mm256_add_ps(t62, t74);
        const __m256 t133 = _mm256_fnmadd_ps(t41, t106, t109);
        const __m256 t137 = _mm256_fmadd_ps(t41, t106, t109);
        const __m256 t117 = _mm256_add_ps(t91, t94);
        const __m256 t121 = _mm256_sub_ps(t117, t114);
        const __m256 t129 = _mm256_add_ps(t114, t117);
        /* Z store edge (REINT) */
        const __m256 _pr_0 = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(t128), 0xD8));
        const __m256 _qi_0 = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(t129), 0xD8));
        _mm256_storeu_ps(&zout[2*(size_t)k], _mm256_unpacklo_ps(_pr_0, _qi_0));
        _mm256_storeu_ps(&zout[2*(size_t)k + 8], _mm256_unpackhi_ps(_pr_0, _qi_0));
        const __m256 _pr_1 = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(t136), 0xD8));
        const __m256 _qi_1 = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(t137), 0xD8));
        _mm256_storeu_ps(&zout[2*((size_t)1*OLs + k)], _mm256_unpacklo_ps(_pr_1, _qi_1));
        _mm256_storeu_ps(&zout[2*((size_t)1*OLs + k) + 8], _mm256_unpackhi_ps(_pr_1, _qi_1));
        const __m256 _pr_2 = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(t124), 0xD8));
        const __m256 _qi_2 = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(t125), 0xD8));
        _mm256_storeu_ps(&zout[2*((size_t)2*OLs + k)], _mm256_unpacklo_ps(_pr_2, _qi_2));
        _mm256_storeu_ps(&zout[2*((size_t)2*OLs + k) + 8], _mm256_unpackhi_ps(_pr_2, _qi_2));
        const __m256 _pr_3 = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(t134), 0xD8));
        const __m256 _qi_3 = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(t135), 0xD8));
        _mm256_storeu_ps(&zout[2*((size_t)3*OLs + k)], _mm256_unpacklo_ps(_pr_3, _qi_3));
        _mm256_storeu_ps(&zout[2*((size_t)3*OLs + k) + 8], _mm256_unpackhi_ps(_pr_3, _qi_3));
        const __m256 _pr_4 = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(t119), 0xD8));
        const __m256 _qi_4 = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(t121), 0xD8));
        _mm256_storeu_ps(&zout[2*((size_t)4*OLs + k)], _mm256_unpacklo_ps(_pr_4, _qi_4));
        _mm256_storeu_ps(&zout[2*((size_t)4*OLs + k) + 8], _mm256_unpackhi_ps(_pr_4, _qi_4));
        const __m256 _pr_5 = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(t132), 0xD8));
        const __m256 _qi_5 = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(t133), 0xD8));
        _mm256_storeu_ps(&zout[2*((size_t)5*OLs + k)], _mm256_unpacklo_ps(_pr_5, _qi_5));
        _mm256_storeu_ps(&zout[2*((size_t)5*OLs + k) + 8], _mm256_unpackhi_ps(_pr_5, _qi_5));
        const __m256 _pr_6 = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(t99), 0xD8));
        const __m256 _qi_6 = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(t101), 0xD8));
        _mm256_storeu_ps(&zout[2*((size_t)6*OLs + k)], _mm256_unpacklo_ps(_pr_6, _qi_6));
        _mm256_storeu_ps(&zout[2*((size_t)6*OLs + k) + 8], _mm256_unpackhi_ps(_pr_6, _qi_6));
        const __m256 _pr_7 = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(t130), 0xD8));
        const __m256 _qi_7 = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(t131), 0xD8));
        _mm256_storeu_ps(&zout[2*((size_t)7*OLs + k)], _mm256_unpacklo_ps(_pr_7, _qi_7));
        _mm256_storeu_ps(&zout[2*((size_t)7*OLs + k) + 8], _mm256_unpackhi_ps(_pr_7, _qi_7));
    }
}

__attribute__((target("avx2,fma")))
void radix8_z_tlfi_bwd_avx2_f32(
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
