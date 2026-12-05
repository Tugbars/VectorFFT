/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix8_z_tld_fwd_avx2_f32 - the last stage of the plain schedule of ZTURN-T, of radix 8, in
 * place.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns: the 8 adjacent complex values of the column are loaded from the
 *   blocks of the plane, their forward DFT is taken, and the results are stored back into the
 *   same span in the caller's interleaved format. That is the output, in scrambled order. No
 *   twiddles: tw_re and tw_im are not used.
 *   A kernel of the interleaved library: the caller's data is interleaved complex, and the work
 *   plane of ZTURN-T is in blocks of 8 real parts and then 8 imaginary parts.
 *   count must be a multiple of 8: the loop takes 8 columns for each iteration.
 *
 * Figures, one iteration of the column loop: 8 columns
 *   register width         256 bits (ymm): 8 floats in a register, 16 registers
 *   arithmetic             52: 44 add/sub, 0 mul, 8 fused multiply-add, 0 sign flips
 *   shuffles               64
 *   loads / stores         16 / 16
 *   values alive at once   20 at most, in the order written
 *   stack, GCC 16.2 -O3    7 stores, 8 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 8 --zp-tld --isa avx2_f32 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static __attribute__((always_inline)) inline void _ztld8f_body(
    const float * zin, float * zout,
    const float *tw_re, size_t Ls, size_t count)
{
    (void)tw_re;
    for (size_t k = 0; k + 8 <= count; k += 8) {
        /* Block load edge (TR4) */
        const __m256 _br0_0 = _mm256_loadu_ps(&zin[16*(size_t)k + 0]);
        const __m256 _bi0_0 = _mm256_loadu_ps(&zin[16*(size_t)k + 8]);
        const __m256 _br0_1 = _mm256_loadu_ps(&zin[16*((size_t)k + 1) + 0]);
        const __m256 _bi0_1 = _mm256_loadu_ps(&zin[16*((size_t)k + 1) + 8]);
        const __m256 _br0_2 = _mm256_loadu_ps(&zin[16*((size_t)k + 2) + 0]);
        const __m256 _bi0_2 = _mm256_loadu_ps(&zin[16*((size_t)k + 2) + 8]);
        const __m256 _br0_3 = _mm256_loadu_ps(&zin[16*((size_t)k + 3) + 0]);
        const __m256 _bi0_3 = _mm256_loadu_ps(&zin[16*((size_t)k + 3) + 8]);
        const __m256 _br0_4 = _mm256_loadu_ps(&zin[16*((size_t)k + 4) + 0]);
        const __m256 _bi0_4 = _mm256_loadu_ps(&zin[16*((size_t)k + 4) + 8]);
        const __m256 _br0_5 = _mm256_loadu_ps(&zin[16*((size_t)k + 5) + 0]);
        const __m256 _bi0_5 = _mm256_loadu_ps(&zin[16*((size_t)k + 5) + 8]);
        const __m256 _br0_6 = _mm256_loadu_ps(&zin[16*((size_t)k + 6) + 0]);
        const __m256 _bi0_6 = _mm256_loadu_ps(&zin[16*((size_t)k + 6) + 8]);
        const __m256 _br0_7 = _mm256_loadu_ps(&zin[16*((size_t)k + 7) + 0]);
        const __m256 _bi0_7 = _mm256_loadu_ps(&zin[16*((size_t)k + 7) + 8]);
        const __m256 _t0_lr0_0 = _mm256_unpacklo_ps(_br0_0, _br0_1);
        const __m256 _t1_lr0_0 = _mm256_unpackhi_ps(_br0_0, _br0_1);
        const __m256 _t2_lr0_0 = _mm256_unpacklo_ps(_br0_2, _br0_3);
        const __m256 _t3_lr0_0 = _mm256_unpackhi_ps(_br0_2, _br0_3);
        const __m256 _t4_lr0_0 = _mm256_unpacklo_ps(_br0_4, _br0_5);
        const __m256 _t5_lr0_0 = _mm256_unpackhi_ps(_br0_4, _br0_5);
        const __m256 _t6_lr0_0 = _mm256_unpacklo_ps(_br0_6, _br0_7);
        const __m256 _t7_lr0_0 = _mm256_unpackhi_ps(_br0_6, _br0_7);
        const __m256 _x0_lr0_0 = _mm256_shuffle_ps(_t0_lr0_0, _t2_lr0_0, 0x44);
        const __m256 _x1_lr0_0 = _mm256_shuffle_ps(_t0_lr0_0, _t2_lr0_0, 0xEE);
        const __m256 _x2_lr0_0 = _mm256_shuffle_ps(_t1_lr0_0, _t3_lr0_0, 0x44);
        const __m256 _x3_lr0_0 = _mm256_shuffle_ps(_t1_lr0_0, _t3_lr0_0, 0xEE);
        const __m256 _x4_lr0_0 = _mm256_shuffle_ps(_t4_lr0_0, _t6_lr0_0, 0x44);
        const __m256 _x5_lr0_0 = _mm256_shuffle_ps(_t4_lr0_0, _t6_lr0_0, 0xEE);
        const __m256 _x6_lr0_0 = _mm256_shuffle_ps(_t5_lr0_0, _t7_lr0_0, 0x44);
        const __m256 _x7_lr0_0 = _mm256_shuffle_ps(_t5_lr0_0, _t7_lr0_0, 0xEE);
        const __m256 lane_re_0 = _mm256_permute2f128_ps(_x0_lr0_0, _x4_lr0_0, 0x20);
        const __m256 lane_re_1 = _mm256_permute2f128_ps(_x1_lr0_0, _x5_lr0_0, 0x20);
        const __m256 lane_re_2 = _mm256_permute2f128_ps(_x2_lr0_0, _x6_lr0_0, 0x20);
        const __m256 lane_re_3 = _mm256_permute2f128_ps(_x3_lr0_0, _x7_lr0_0, 0x20);
        const __m256 lane_re_4 = _mm256_permute2f128_ps(_x0_lr0_0, _x4_lr0_0, 0x31);
        const __m256 lane_re_5 = _mm256_permute2f128_ps(_x1_lr0_0, _x5_lr0_0, 0x31);
        const __m256 lane_re_6 = _mm256_permute2f128_ps(_x2_lr0_0, _x6_lr0_0, 0x31);
        const __m256 lane_re_7 = _mm256_permute2f128_ps(_x3_lr0_0, _x7_lr0_0, 0x31);
        const __m256 _t0_li0_0 = _mm256_unpacklo_ps(_bi0_0, _bi0_1);
        const __m256 _t1_li0_0 = _mm256_unpackhi_ps(_bi0_0, _bi0_1);
        const __m256 _t2_li0_0 = _mm256_unpacklo_ps(_bi0_2, _bi0_3);
        const __m256 _t3_li0_0 = _mm256_unpackhi_ps(_bi0_2, _bi0_3);
        const __m256 _t4_li0_0 = _mm256_unpacklo_ps(_bi0_4, _bi0_5);
        const __m256 _t5_li0_0 = _mm256_unpackhi_ps(_bi0_4, _bi0_5);
        const __m256 _t6_li0_0 = _mm256_unpacklo_ps(_bi0_6, _bi0_7);
        const __m256 _t7_li0_0 = _mm256_unpackhi_ps(_bi0_6, _bi0_7);
        const __m256 _x0_li0_0 = _mm256_shuffle_ps(_t0_li0_0, _t2_li0_0, 0x44);
        const __m256 _x1_li0_0 = _mm256_shuffle_ps(_t0_li0_0, _t2_li0_0, 0xEE);
        const __m256 _x2_li0_0 = _mm256_shuffle_ps(_t1_li0_0, _t3_li0_0, 0x44);
        const __m256 _x3_li0_0 = _mm256_shuffle_ps(_t1_li0_0, _t3_li0_0, 0xEE);
        const __m256 _x4_li0_0 = _mm256_shuffle_ps(_t4_li0_0, _t6_li0_0, 0x44);
        const __m256 _x5_li0_0 = _mm256_shuffle_ps(_t4_li0_0, _t6_li0_0, 0xEE);
        const __m256 _x6_li0_0 = _mm256_shuffle_ps(_t5_li0_0, _t7_li0_0, 0x44);
        const __m256 _x7_li0_0 = _mm256_shuffle_ps(_t5_li0_0, _t7_li0_0, 0xEE);
        const __m256 lane_im_0 = _mm256_permute2f128_ps(_x0_li0_0, _x4_li0_0, 0x20);
        const __m256 lane_im_1 = _mm256_permute2f128_ps(_x1_li0_0, _x5_li0_0, 0x20);
        const __m256 lane_im_2 = _mm256_permute2f128_ps(_x2_li0_0, _x6_li0_0, 0x20);
        const __m256 lane_im_3 = _mm256_permute2f128_ps(_x3_li0_0, _x7_li0_0, 0x20);
        const __m256 lane_im_4 = _mm256_permute2f128_ps(_x0_li0_0, _x4_li0_0, 0x31);
        const __m256 lane_im_5 = _mm256_permute2f128_ps(_x1_li0_0, _x5_li0_0, 0x31);
        const __m256 lane_im_6 = _mm256_permute2f128_ps(_x2_li0_0, _x6_li0_0, 0x31);
        const __m256 lane_im_7 = _mm256_permute2f128_ps(_x3_li0_0, _x7_li0_0, 0x31);
        /* SU-scheduled body (pipeline) */
        const __m256 t24 = _mm256_set1_ps(0.707106769f);
        const __m256 t0 = lane_re_7;
        const __m256 t2 = lane_im_7;
        const __m256 t5 = lane_re_3;
        const __m256 t10 = _mm256_sub_ps(t5, t0);
        const __m256 t54 = _mm256_add_ps(t0, t5);
        const __m256 t6 = lane_im_3;
        const __m256 t8 = _mm256_sub_ps(t6, t2);
        const __m256 t53 = _mm256_add_ps(t2, t6);
        const __m256 t13 = lane_re_5;
        const __m256 t14 = lane_im_5;
        const __m256 t16 = lane_re_1;
        const __m256 t20 = _mm256_sub_ps(t16, t13);
        const __m256 t57 = _mm256_add_ps(t13, t16);
        const __m256 t22 = _mm256_sub_ps(t20, t8);
        const __m256 t75 = _mm256_add_ps(t8, t20);
        const __m256 t60 = _mm256_sub_ps(t57, t54);
        const __m256 t88 = _mm256_add_ps(t54, t57);
        const __m256 t17 = lane_im_1;
        const __m256 t18 = _mm256_sub_ps(t17, t14);
        const __m256 t56 = _mm256_add_ps(t14, t17);
        const __m256 t21 = _mm256_add_ps(t10, t18);
        const __m256 t73 = _mm256_sub_ps(t18, t10);
        const __m256 t58 = _mm256_sub_ps(t56, t53);
        const __m256 t87 = _mm256_add_ps(t53, t56);
        const __m256 t23 = _mm256_sub_ps(t22, t21);
        const __m256 t28 = _mm256_add_ps(t21, t22);
        const __m256 t76 = _mm256_add_ps(t73, t75);
        const __m256 t79 = _mm256_sub_ps(t73, t75);
        const __m256 t31 = lane_re_6;
        const __m256 t32 = lane_im_6;
        const __m256 t34 = lane_re_2;
        const __m256 t38 = _mm256_sub_ps(t34, t31);
        const __m256 t64 = _mm256_add_ps(t31, t34);
        const __m256 t35 = lane_im_2;
        const __m256 t36 = _mm256_sub_ps(t35, t32);
        const __m256 t63 = _mm256_add_ps(t32, t35);
        const __m256 t41 = lane_re_4;
        const __m256 t42 = lane_im_4;
        const __m256 t44 = lane_re_0;
        const __m256 t48 = _mm256_sub_ps(t44, t41);
        const __m256 t67 = _mm256_add_ps(t41, t44);
        const __m256 t50 = _mm256_sub_ps(t48, t36);
        const __m256 t103 = _mm256_fmadd_ps(t23, t24, t50);
        const __m256 t107 = _mm256_fnmadd_ps(t23, t24, t50);
        const __m256 t70 = _mm256_sub_ps(t67, t64);
        const __m256 t71 = _mm256_sub_ps(t70, t58);
        const __m256 t97 = _mm256_add_ps(t58, t70);
        const __m256 t83 = _mm256_add_ps(t36, t48);
        const __m256 t105 = _mm256_fnmadd_ps(t24, t76, t83);
        const __m256 t109 = _mm256_fmadd_ps(t24, t76, t83);
        const __m256 t91 = _mm256_add_ps(t64, t67);
        const __m256 t92 = _mm256_sub_ps(t91, t88);
        const __m256 t101 = _mm256_add_ps(t88, t91);
        const __m256 t45 = lane_im_0;
        const __m256 t46 = _mm256_sub_ps(t45, t42);
        const __m256 t66 = _mm256_add_ps(t42, t45);
        const __m256 t49 = _mm256_add_ps(t38, t46);
        const __m256 t104 = _mm256_fmadd_ps(t24, t28, t49);
        const __m256 t108 = _mm256_fnmadd_ps(t24, t28, t49);
        const __m256 t68 = _mm256_sub_ps(t66, t63);
        const __m256 t72 = _mm256_add_ps(t60, t68);
        const __m256 t98 = _mm256_sub_ps(t68, t60);
        const __m256 t82 = _mm256_sub_ps(t46, t38);
        const __m256 t106 = _mm256_fnmadd_ps(t24, t79, t82);
        const __m256 t110 = _mm256_fmadd_ps(t24, t79, t82);
        const __m256 t90 = _mm256_add_ps(t63, t66);
        const __m256 t94 = _mm256_sub_ps(t90, t87);
        const __m256 t102 = _mm256_add_ps(t87, t90);
        /* Column-run z store edge (leg-pair unpack, in place, no permute) */
        _mm256_storeu_ps(&zout[16*(size_t)k + 0], _mm256_unpacklo_ps(t101, t102));
        _mm256_storeu_ps(&zout[16*(size_t)k + 8], _mm256_unpackhi_ps(t101, t102));
        _mm256_storeu_ps(&zout[16*(size_t)k + 16], _mm256_unpacklo_ps(t109, t110));
        _mm256_storeu_ps(&zout[16*(size_t)k + 24], _mm256_unpackhi_ps(t109, t110));
        _mm256_storeu_ps(&zout[16*(size_t)k + 32], _mm256_unpacklo_ps(t97, t98));
        _mm256_storeu_ps(&zout[16*(size_t)k + 40], _mm256_unpackhi_ps(t97, t98));
        _mm256_storeu_ps(&zout[16*(size_t)k + 48], _mm256_unpacklo_ps(t107, t108));
        _mm256_storeu_ps(&zout[16*(size_t)k + 56], _mm256_unpackhi_ps(t107, t108));
        _mm256_storeu_ps(&zout[16*(size_t)k + 64], _mm256_unpacklo_ps(t92, t94));
        _mm256_storeu_ps(&zout[16*(size_t)k + 72], _mm256_unpackhi_ps(t92, t94));
        _mm256_storeu_ps(&zout[16*(size_t)k + 80], _mm256_unpacklo_ps(t105, t106));
        _mm256_storeu_ps(&zout[16*(size_t)k + 88], _mm256_unpackhi_ps(t105, t106));
        _mm256_storeu_ps(&zout[16*(size_t)k + 96], _mm256_unpacklo_ps(t71, t72));
        _mm256_storeu_ps(&zout[16*(size_t)k + 104], _mm256_unpackhi_ps(t71, t72));
        _mm256_storeu_ps(&zout[16*(size_t)k + 112], _mm256_unpacklo_ps(t103, t104));
        _mm256_storeu_ps(&zout[16*(size_t)k + 120], _mm256_unpackhi_ps(t103, t104));
    }
}

__attribute__((target("avx2,fma")))
void radix8_z_tld_fwd_avx2_f32(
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
        _ztld8f_body(ip, op, tw_re, Ls, count);
        ip += 2 * (size_t)8 * count;
        op += 2 * (size_t)8 * count;
    }
}
