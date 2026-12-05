/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix8_z_t0d_fwd_avx2_f32 - the first stage of the plain schedule of ZTURN-T, of radix 8.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   The plain schedule gives its output in scrambled order. For each of `count` columns k: the
 *   forward DFT of the 8 legs zin[2*(l*Ls + k)], Ls = N / 8, is taken, and then output p, for p =
 *   1..7, is multiplied by its twiddle. Output p goes to the place of leg p, in the block format
 *   of the plane: the stage writes 8 sequential streams and needs no table of positions. In place
 *   when zout is zin.
 *   tw_re is one stream for the stage: for each group of 8 columns, 7 records of 8 cosines and
 *   then 8 sines. The twiddle varies along a run and is the same in every group, so the stream
 *   starts again for each group. tw_im is not used.
 *   A kernel of the interleaved library: the caller's data is interleaved complex, and the work
 *   plane of ZTURN-T is in blocks of 8 real parts and then 8 imaginary parts.
 *   count must be a multiple of 8: the loop takes 8 columns for each iteration.
 *
 * Figures, one iteration of the column loop: 8 columns
 *   register width         256 bits (ymm): 8 floats in a register, 16 registers
 *   arithmetic             80: 44 add/sub, 14 mul, 22 fused multiply-add, 0 sign flips
 *   shuffles               32
 *   loads / stores         30 / 16
 *   values alive at once   20 at most, in the order written
 *   stack, GCC 16.2 -O3    7 stores, 10 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 8 --zp-t0d --isa avx2_f32 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static __attribute__((always_inline)) inline void _zt0d8f_body(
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
        const __m256 _zl_4 = _mm256_loadu_ps(&zin[2*((size_t)4*Ls + k)]);
        const __m256 _zh_4 = _mm256_loadu_ps(&zin[2*((size_t)4*Ls + k) + 8]);
        const __m256 lane_re_4 = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(_mm256_shuffle_ps(_zl_4, _zh_4, 0x88)), 0xD8));
        const __m256 lane_im_4 = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(_mm256_shuffle_ps(_zl_4, _zh_4, 0xDD)), 0xD8));
        const __m256 _zl_5 = _mm256_loadu_ps(&zin[2*((size_t)5*Ls + k)]);
        const __m256 _zh_5 = _mm256_loadu_ps(&zin[2*((size_t)5*Ls + k) + 8]);
        const __m256 lane_re_5 = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(_mm256_shuffle_ps(_zl_5, _zh_5, 0x88)), 0xD8));
        const __m256 lane_im_5 = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(_mm256_shuffle_ps(_zl_5, _zh_5, 0xDD)), 0xD8));
        const __m256 _zl_6 = _mm256_loadu_ps(&zin[2*((size_t)6*Ls + k)]);
        const __m256 _zh_6 = _mm256_loadu_ps(&zin[2*((size_t)6*Ls + k) + 8]);
        const __m256 lane_re_6 = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(_mm256_shuffle_ps(_zl_6, _zh_6, 0x88)), 0xD8));
        const __m256 lane_im_6 = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(_mm256_shuffle_ps(_zl_6, _zh_6, 0xDD)), 0xD8));
        const __m256 _zl_7 = _mm256_loadu_ps(&zin[2*((size_t)7*Ls + k)]);
        const __m256 _zh_7 = _mm256_loadu_ps(&zin[2*((size_t)7*Ls + k) + 8]);
        const __m256 lane_re_7 = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(_mm256_shuffle_ps(_zl_7, _zh_7, 0x88)), 0xD8));
        const __m256 lane_im_7 = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(_mm256_shuffle_ps(_zl_7, _zh_7, 0xDD)), 0xD8));
        /* SU-scheduled body (pipeline) */
        const __m256 t47 = _mm256_set1_ps(0.707106769f);
        const __m256 t0 = lane_re_7;
        const __m256 t2 = lane_im_7;
        const __m256 t4 = lane_re_3;
        const __m256 t36 = _mm256_sub_ps(t4, t0);
        const __m256 t7 = _mm256_add_ps(t0, t4);
        const __m256 t5 = lane_im_3;
        const __m256 t34 = _mm256_sub_ps(t5, t2);
        const __m256 t6 = _mm256_add_ps(t2, t5);
        const __m256 t8 = lane_re_5;
        const __m256 t9 = lane_im_5;
        const __m256 t10 = lane_re_1;
        const __m256 t42 = _mm256_sub_ps(t10, t8);
        const __m256 t13 = _mm256_add_ps(t8, t10);
        const __m256 t45 = _mm256_add_ps(t34, t42);
        const __m256 t87 = _mm256_sub_ps(t42, t34);
        const __m256 t15 = _mm256_add_ps(t7, t13);
        const __m256 t73 = _mm256_sub_ps(t13, t7);
        const __m256 t11 = lane_im_1;
        const __m256 t40 = _mm256_sub_ps(t11, t9);
        const __m256 t12 = _mm256_add_ps(t9, t11);
        const __m256 t43 = _mm256_sub_ps(t40, t36);
        const __m256 t86 = _mm256_add_ps(t36, t40);
        const __m256 t14 = _mm256_add_ps(t6, t12);
        const __m256 t71 = _mm256_sub_ps(t12, t6);
        const __m256 t46 = _mm256_add_ps(t43, t45);
        const __m256 t50 = _mm256_sub_ps(t43, t45);
        const __m256 t88 = _mm256_sub_ps(t87, t86);
        const __m256 t92 = _mm256_add_ps(t86, t87);
        const __m256 t16 = lane_re_6;
        const __m256 t17 = lane_im_6;
        const __m256 t18 = lane_re_2;
        const __m256 t21 = _mm256_add_ps(t16, t18);
        const __m256 t55 = _mm256_sub_ps(t18, t16);
        const __m256 t19 = lane_im_2;
        const __m256 t20 = _mm256_add_ps(t17, t19);
        const __m256 t53 = _mm256_sub_ps(t19, t17);
        const __m256 t22 = lane_re_4;
        const __m256 t23 = lane_im_4;
        const __m256 t24 = lane_re_0;
        const __m256 t27 = _mm256_add_ps(t22, t24);
        const __m256 t61 = _mm256_sub_ps(t24, t22);
        const __m256 t29 = _mm256_add_ps(t21, t27);
        const __m256 t30 = _mm256_add_ps(t15, t29);
        const __m256 t63 = _mm256_add_ps(t53, t61);
        const __m256 t79 = _mm256_sub_ps(t27, t21);
        const __m256 t96 = _mm256_sub_ps(t61, t53);
        const __m256 t80 = _mm256_add_ps(t71, t79);
        const __m256 t104 = _mm256_sub_ps(t29, t15);
        const __m256 t119 = _mm256_sub_ps(t79, t71);
        const __m256 t131 = _mm256_fmadd_ps(t46, t47, t63);
        const __m256 t135 = _mm256_fnmadd_ps(t47, t88, t96);
        const __m256 t139 = _mm256_fnmadd_ps(t46, t47, t63);
        const __m256 t143 = _mm256_fmadd_ps(t47, t88, t96);
        const __m256 t25 = lane_im_0;
        const __m256 t26 = _mm256_add_ps(t23, t25);
        const __m256 t59 = _mm256_sub_ps(t25, t23);
        const __m256 t28 = _mm256_add_ps(t20, t26);
        const __m256 t31 = _mm256_add_ps(t14, t28);
        const __m256 t62 = _mm256_sub_ps(t59, t55);
        const __m256 t77 = _mm256_sub_ps(t26, t20);
        const __m256 t95 = _mm256_add_ps(t55, t59);
        const __m256 t82 = _mm256_sub_ps(t77, t73);
        const __m256 t107 = _mm256_sub_ps(t28, t14);
        const __m256 t121 = _mm256_add_ps(t73, t77);
        const __m256 t132 = _mm256_fmadd_ps(t47, t50, t62);
        const __m256 t136 = _mm256_fnmadd_ps(t47, t92, t95);
        const __m256 t140 = _mm256_fnmadd_ps(t47, t50, t62);
        const __m256 t144 = _mm256_fmadd_ps(t47, t92, t95);
        const __m256 t65 = _mm256_loadu_ps(&tw_re[14*(size_t)k + 0]);
        const __m256 t67 = _mm256_loadu_ps(&tw_re[14*(size_t)k + 8]);
        const __m256 t133 = _mm256_fnmadd_ps(t132, t67, _mm256_mul_ps(t131, t65));
        const __m256 t134 = _mm256_fmadd_ps(t131, t67, _mm256_mul_ps(t132, t65));
        const __m256 t81 = _mm256_loadu_ps(&tw_re[14*(size_t)k + 16]);
        const __m256 t83 = _mm256_loadu_ps(&tw_re[14*(size_t)k + 24]);
        const __m256 t84 = _mm256_fnmadd_ps(t82, t83, _mm256_mul_ps(t80, t81));
        const __m256 t85 = _mm256_fmadd_ps(t80, t83, _mm256_mul_ps(t82, t81));
        const __m256 t98 = _mm256_loadu_ps(&tw_re[14*(size_t)k + 32]);
        const __m256 t100 = _mm256_loadu_ps(&tw_re[14*(size_t)k + 40]);
        const __m256 t137 = _mm256_fnmadd_ps(t136, t100, _mm256_mul_ps(t135, t98));
        const __m256 t138 = _mm256_fmadd_ps(t135, t100, _mm256_mul_ps(t136, t98));
        const __m256 t105 = _mm256_loadu_ps(&tw_re[14*(size_t)k + 48]);
        const __m256 t108 = _mm256_loadu_ps(&tw_re[14*(size_t)k + 56]);
        const __m256 t109 = _mm256_fnmadd_ps(t107, t108, _mm256_mul_ps(t104, t105));
        const __m256 t110 = _mm256_fmadd_ps(t104, t108, _mm256_mul_ps(t107, t105));
        const __m256 t113 = _mm256_loadu_ps(&tw_re[14*(size_t)k + 64]);
        const __m256 t116 = _mm256_loadu_ps(&tw_re[14*(size_t)k + 72]);
        const __m256 t141 = _mm256_fnmadd_ps(t140, t116, _mm256_mul_ps(t139, t113));
        const __m256 t142 = _mm256_fmadd_ps(t139, t116, _mm256_mul_ps(t140, t113));
        const __m256 t120 = _mm256_loadu_ps(&tw_re[14*(size_t)k + 80]);
        const __m256 t122 = _mm256_loadu_ps(&tw_re[14*(size_t)k + 88]);
        const __m256 t123 = _mm256_fnmadd_ps(t121, t122, _mm256_mul_ps(t119, t120));
        const __m256 t124 = _mm256_fmadd_ps(t119, t122, _mm256_mul_ps(t121, t120));
        const __m256 t126 = _mm256_loadu_ps(&tw_re[14*(size_t)k + 96]);
        const __m256 t128 = _mm256_loadu_ps(&tw_re[14*(size_t)k + 104]);
        const __m256 t145 = _mm256_fnmadd_ps(t144, t128, _mm256_mul_ps(t143, t126));
        const __m256 t146 = _mm256_fmadd_ps(t143, t128, _mm256_mul_ps(t144, t126));
        /* ZBlockSplit store edge */
        _mm256_storeu_ps(&zout[2*(size_t)k], t30);
        _mm256_storeu_ps(&zout[2*(size_t)k + 8], t31);
        _mm256_storeu_ps(&zout[2*((size_t)1*Ls + k)], t133);
        _mm256_storeu_ps(&zout[2*((size_t)1*Ls + k) + 8], t134);
        _mm256_storeu_ps(&zout[2*((size_t)2*Ls + k)], t84);
        _mm256_storeu_ps(&zout[2*((size_t)2*Ls + k) + 8], t85);
        _mm256_storeu_ps(&zout[2*((size_t)3*Ls + k)], t137);
        _mm256_storeu_ps(&zout[2*((size_t)3*Ls + k) + 8], t138);
        _mm256_storeu_ps(&zout[2*((size_t)4*Ls + k)], t109);
        _mm256_storeu_ps(&zout[2*((size_t)4*Ls + k) + 8], t110);
        _mm256_storeu_ps(&zout[2*((size_t)5*Ls + k)], t141);
        _mm256_storeu_ps(&zout[2*((size_t)5*Ls + k) + 8], t142);
        _mm256_storeu_ps(&zout[2*((size_t)6*Ls + k)], t123);
        _mm256_storeu_ps(&zout[2*((size_t)6*Ls + k) + 8], t124);
        _mm256_storeu_ps(&zout[2*((size_t)7*Ls + k)], t145);
        _mm256_storeu_ps(&zout[2*((size_t)7*Ls + k) + 8], t146);
    }
}

__attribute__((target("avx2,fma")))
void radix8_z_t0d_fwd_avx2_f32(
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
        _zt0d8f_body(ip, op, tw_re, Ls, count);
        ip += 2 * (size_t)8 * Ls;
        op += 2 * (size_t)8 * Ls;
    }
}
