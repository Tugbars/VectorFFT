/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix8_z_tld_bwd_avx2_f32 - the first backward stage of the plain schedule of ZTURN-T, of radix
 * 8, in place.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   The mirror of the forward last stage. For each of `count` columns: the 8 adjacent complex
 *   values of the column, the interleaved input in scrambled order, are loaded, their backward
 *   DFT is taken, and the results are stored into the same span in the block format of the plane.
 *   No twiddles: tw_re and tw_im are not used. Not normalized.
 *   A kernel of the interleaved library: the caller's data is interleaved complex, and the work
 *   plane of ZTURN-T is in blocks of 8 real parts and then 8 imaginary parts.
 *   count must be a multiple of 8: the loop takes 8 columns for each iteration.
 *
 * Figures, one iteration of the column loop: 8 columns
 *   register width         256 bits (ymm): 8 floats in a register, 16 registers
 *   arithmetic             53: 44 add/sub, 0 mul, 8 fused multiply-add, 1 sign flip
 *   shuffles               64
 *   loads / stores         16 / 16
 *   values alive at once   20 at most, in the order written
 *   stack, GCC 16.2 -O3    6 stores, 9 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 8 --zp-tldb --isa avx2_f32 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static __attribute__((always_inline)) inline void _ztld8b_body(
    const float * zin, float * zout,
    const float *tw_re, size_t Ls, size_t count)
{
    (void)tw_re;
    for (size_t k = 0; k + 8 <= count; k += 8) {
        /* Column-run z load edge (leg-pair unpack, no permute) */
        const __m256 _zl_0 = _mm256_loadu_ps(&zin[16*(size_t)k + 0]);
        const __m256 _zh_0 = _mm256_loadu_ps(&zin[16*(size_t)k + 8]);
        const __m256 lane_re_0 = _mm256_shuffle_ps(_zl_0, _zh_0, 0x88);
        const __m256 lane_im_0 = _mm256_shuffle_ps(_zl_0, _zh_0, 0xDD);
        const __m256 _zl_1 = _mm256_loadu_ps(&zin[16*(size_t)k + 16]);
        const __m256 _zh_1 = _mm256_loadu_ps(&zin[16*(size_t)k + 24]);
        const __m256 lane_re_1 = _mm256_shuffle_ps(_zl_1, _zh_1, 0x88);
        const __m256 lane_im_1 = _mm256_shuffle_ps(_zl_1, _zh_1, 0xDD);
        const __m256 _zl_2 = _mm256_loadu_ps(&zin[16*(size_t)k + 32]);
        const __m256 _zh_2 = _mm256_loadu_ps(&zin[16*(size_t)k + 40]);
        const __m256 lane_re_2 = _mm256_shuffle_ps(_zl_2, _zh_2, 0x88);
        const __m256 lane_im_2 = _mm256_shuffle_ps(_zl_2, _zh_2, 0xDD);
        const __m256 _zl_3 = _mm256_loadu_ps(&zin[16*(size_t)k + 48]);
        const __m256 _zh_3 = _mm256_loadu_ps(&zin[16*(size_t)k + 56]);
        const __m256 lane_re_3 = _mm256_shuffle_ps(_zl_3, _zh_3, 0x88);
        const __m256 lane_im_3 = _mm256_shuffle_ps(_zl_3, _zh_3, 0xDD);
        const __m256 _zl_4 = _mm256_loadu_ps(&zin[16*(size_t)k + 64]);
        const __m256 _zh_4 = _mm256_loadu_ps(&zin[16*(size_t)k + 72]);
        const __m256 lane_re_4 = _mm256_shuffle_ps(_zl_4, _zh_4, 0x88);
        const __m256 lane_im_4 = _mm256_shuffle_ps(_zl_4, _zh_4, 0xDD);
        const __m256 _zl_5 = _mm256_loadu_ps(&zin[16*(size_t)k + 80]);
        const __m256 _zh_5 = _mm256_loadu_ps(&zin[16*(size_t)k + 88]);
        const __m256 lane_re_5 = _mm256_shuffle_ps(_zl_5, _zh_5, 0x88);
        const __m256 lane_im_5 = _mm256_shuffle_ps(_zl_5, _zh_5, 0xDD);
        const __m256 _zl_6 = _mm256_loadu_ps(&zin[16*(size_t)k + 96]);
        const __m256 _zh_6 = _mm256_loadu_ps(&zin[16*(size_t)k + 104]);
        const __m256 lane_re_6 = _mm256_shuffle_ps(_zl_6, _zh_6, 0x88);
        const __m256 lane_im_6 = _mm256_shuffle_ps(_zl_6, _zh_6, 0xDD);
        const __m256 _zl_7 = _mm256_loadu_ps(&zin[16*(size_t)k + 112]);
        const __m256 _zh_7 = _mm256_loadu_ps(&zin[16*(size_t)k + 120]);
        const __m256 lane_re_7 = _mm256_shuffle_ps(_zl_7, _zh_7, 0x88);
        const __m256 lane_im_7 = _mm256_shuffle_ps(_zl_7, _zh_7, 0xDD);
        /* SU-scheduled body (pipeline) */
        const __m256 t25 = _mm256_set1_ps(0.707106769f);
        const __m256 t0 = lane_re_7;
        const __m256 t2 = lane_im_7;
        const __m256 t5 = lane_re_3;
        const __m256 t10 = _mm256_sub_ps(t5, t0);
        const __m256 t55 = _mm256_add_ps(t0, t5);
        const __m256 t6 = lane_im_3;
        const __m256 t8 = _mm256_sub_ps(t6, t2);
        const __m256 t54 = _mm256_add_ps(t2, t6);
        const __m256 t13 = lane_re_5;
        const __m256 t14 = lane_im_5;
        const __m256 t16 = lane_re_1;
        const __m256 t20 = _mm256_sub_ps(t16, t13);
        const __m256 t22 = _mm256_add_ps(t8, t20);
        const __m256 t58 = _mm256_add_ps(t13, t16);
        const __m256 t75 = _mm256_sub_ps(t20, t8);
        const __m256 t61 = _mm256_sub_ps(t58, t55);
        const __m256 t87 = _mm256_add_ps(t55, t58);
        const __m256 t17 = lane_im_1;
        const __m256 t18 = _mm256_sub_ps(t17, t14);
        const __m256 t57 = _mm256_add_ps(t14, t17);
        const __m256 t21 = _mm256_sub_ps(t18, t10);
        const __m256 t74 = _mm256_add_ps(t10, t18);
        const __m256 t59 = _mm256_sub_ps(t57, t54);
        const __m256 t86 = _mm256_add_ps(t54, t57);
        const __m256 t24 = _mm256_sub_ps(_mm256_xor_ps(t22, _mm256_set1_ps(-0.0f)), t21);
        const __m256 t28 = _mm256_sub_ps(t22, t21);
        const __m256 t76 = _mm256_sub_ps(t75, t74);
        const __m256 t78 = _mm256_add_ps(t74, t75);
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
        const __m256 t50 = _mm256_add_ps(t36, t48);
        const __m256 t102 = _mm256_fnmadd_ps(t24, t25, t50);
        const __m256 t106 = _mm256_fmadd_ps(t24, t25, t50);
        const __m256 t70 = _mm256_sub_ps(t67, t64);
        const __m256 t71 = _mm256_add_ps(t59, t70);
        const __m256 t96 = _mm256_sub_ps(t70, t59);
        const __m256 t82 = _mm256_sub_ps(t48, t36);
        const __m256 t104 = _mm256_fnmadd_ps(t25, t76, t82);
        const __m256 t108 = _mm256_fmadd_ps(t25, t76, t82);
        const __m256 t90 = _mm256_add_ps(t64, t67);
        const __m256 t91 = _mm256_sub_ps(t90, t87);
        const __m256 t100 = _mm256_add_ps(t87, t90);
        const __m256 t45 = lane_im_0;
        const __m256 t46 = _mm256_sub_ps(t45, t42);
        const __m256 t66 = _mm256_add_ps(t42, t45);
        const __m256 t49 = _mm256_sub_ps(t46, t38);
        const __m256 t103 = _mm256_fnmadd_ps(t25, t28, t49);
        const __m256 t107 = _mm256_fmadd_ps(t25, t28, t49);
        const __m256 t68 = _mm256_sub_ps(t66, t63);
        const __m256 t73 = _mm256_sub_ps(t68, t61);
        const __m256 t97 = _mm256_add_ps(t61, t68);
        const __m256 t81 = _mm256_add_ps(t38, t46);
        const __m256 t105 = _mm256_fnmadd_ps(t25, t78, t81);
        const __m256 t109 = _mm256_fmadd_ps(t25, t78, t81);
        const __m256 t89 = _mm256_add_ps(t63, t66);
        const __m256 t93 = _mm256_sub_ps(t89, t86);
        const __m256 t101 = _mm256_add_ps(t86, t89);
        /* Block store edge (TR4) */
        const __m256 _t0_sr0_0 = _mm256_unpacklo_ps(t100, t108);
        const __m256 _t1_sr0_0 = _mm256_unpackhi_ps(t100, t108);
        const __m256 _t2_sr0_0 = _mm256_unpacklo_ps(t96, t106);
        const __m256 _t3_sr0_0 = _mm256_unpackhi_ps(t96, t106);
        const __m256 _t4_sr0_0 = _mm256_unpacklo_ps(t91, t104);
        const __m256 _t5_sr0_0 = _mm256_unpackhi_ps(t91, t104);
        const __m256 _t6_sr0_0 = _mm256_unpacklo_ps(t71, t102);
        const __m256 _t7_sr0_0 = _mm256_unpackhi_ps(t71, t102);
        const __m256 _x0_sr0_0 = _mm256_shuffle_ps(_t0_sr0_0, _t2_sr0_0, 0x44);
        const __m256 _x1_sr0_0 = _mm256_shuffle_ps(_t0_sr0_0, _t2_sr0_0, 0xEE);
        const __m256 _x2_sr0_0 = _mm256_shuffle_ps(_t1_sr0_0, _t3_sr0_0, 0x44);
        const __m256 _x3_sr0_0 = _mm256_shuffle_ps(_t1_sr0_0, _t3_sr0_0, 0xEE);
        const __m256 _x4_sr0_0 = _mm256_shuffle_ps(_t4_sr0_0, _t6_sr0_0, 0x44);
        const __m256 _x5_sr0_0 = _mm256_shuffle_ps(_t4_sr0_0, _t6_sr0_0, 0xEE);
        const __m256 _x6_sr0_0 = _mm256_shuffle_ps(_t5_sr0_0, _t7_sr0_0, 0x44);
        const __m256 _x7_sr0_0 = _mm256_shuffle_ps(_t5_sr0_0, _t7_sr0_0, 0xEE);
        const __m256 _cr0_0 = _mm256_permute2f128_ps(_x0_sr0_0, _x4_sr0_0, 0x20);
        const __m256 _cr0_1 = _mm256_permute2f128_ps(_x1_sr0_0, _x5_sr0_0, 0x20);
        const __m256 _cr0_2 = _mm256_permute2f128_ps(_x2_sr0_0, _x6_sr0_0, 0x20);
        const __m256 _cr0_3 = _mm256_permute2f128_ps(_x3_sr0_0, _x7_sr0_0, 0x20);
        const __m256 _cr0_4 = _mm256_permute2f128_ps(_x0_sr0_0, _x4_sr0_0, 0x31);
        const __m256 _cr0_5 = _mm256_permute2f128_ps(_x1_sr0_0, _x5_sr0_0, 0x31);
        const __m256 _cr0_6 = _mm256_permute2f128_ps(_x2_sr0_0, _x6_sr0_0, 0x31);
        const __m256 _cr0_7 = _mm256_permute2f128_ps(_x3_sr0_0, _x7_sr0_0, 0x31);
        const __m256 _t0_si0_0 = _mm256_unpacklo_ps(t101, t109);
        const __m256 _t1_si0_0 = _mm256_unpackhi_ps(t101, t109);
        const __m256 _t2_si0_0 = _mm256_unpacklo_ps(t97, t107);
        const __m256 _t3_si0_0 = _mm256_unpackhi_ps(t97, t107);
        const __m256 _t4_si0_0 = _mm256_unpacklo_ps(t93, t105);
        const __m256 _t5_si0_0 = _mm256_unpackhi_ps(t93, t105);
        const __m256 _t6_si0_0 = _mm256_unpacklo_ps(t73, t103);
        const __m256 _t7_si0_0 = _mm256_unpackhi_ps(t73, t103);
        const __m256 _x0_si0_0 = _mm256_shuffle_ps(_t0_si0_0, _t2_si0_0, 0x44);
        const __m256 _x1_si0_0 = _mm256_shuffle_ps(_t0_si0_0, _t2_si0_0, 0xEE);
        const __m256 _x2_si0_0 = _mm256_shuffle_ps(_t1_si0_0, _t3_si0_0, 0x44);
        const __m256 _x3_si0_0 = _mm256_shuffle_ps(_t1_si0_0, _t3_si0_0, 0xEE);
        const __m256 _x4_si0_0 = _mm256_shuffle_ps(_t4_si0_0, _t6_si0_0, 0x44);
        const __m256 _x5_si0_0 = _mm256_shuffle_ps(_t4_si0_0, _t6_si0_0, 0xEE);
        const __m256 _x6_si0_0 = _mm256_shuffle_ps(_t5_si0_0, _t7_si0_0, 0x44);
        const __m256 _x7_si0_0 = _mm256_shuffle_ps(_t5_si0_0, _t7_si0_0, 0xEE);
        const __m256 _ci0_0 = _mm256_permute2f128_ps(_x0_si0_0, _x4_si0_0, 0x20);
        const __m256 _ci0_1 = _mm256_permute2f128_ps(_x1_si0_0, _x5_si0_0, 0x20);
        const __m256 _ci0_2 = _mm256_permute2f128_ps(_x2_si0_0, _x6_si0_0, 0x20);
        const __m256 _ci0_3 = _mm256_permute2f128_ps(_x3_si0_0, _x7_si0_0, 0x20);
        const __m256 _ci0_4 = _mm256_permute2f128_ps(_x0_si0_0, _x4_si0_0, 0x31);
        const __m256 _ci0_5 = _mm256_permute2f128_ps(_x1_si0_0, _x5_si0_0, 0x31);
        const __m256 _ci0_6 = _mm256_permute2f128_ps(_x2_si0_0, _x6_si0_0, 0x31);
        const __m256 _ci0_7 = _mm256_permute2f128_ps(_x3_si0_0, _x7_si0_0, 0x31);
        _mm256_storeu_ps(&zout[16*(size_t)k + 0], _cr0_0);
        _mm256_storeu_ps(&zout[16*(size_t)k + 8], _ci0_0);
        _mm256_storeu_ps(&zout[16*((size_t)k + 1) + 0], _cr0_1);
        _mm256_storeu_ps(&zout[16*((size_t)k + 1) + 8], _ci0_1);
        _mm256_storeu_ps(&zout[16*((size_t)k + 2) + 0], _cr0_2);
        _mm256_storeu_ps(&zout[16*((size_t)k + 2) + 8], _ci0_2);
        _mm256_storeu_ps(&zout[16*((size_t)k + 3) + 0], _cr0_3);
        _mm256_storeu_ps(&zout[16*((size_t)k + 3) + 8], _ci0_3);
        _mm256_storeu_ps(&zout[16*((size_t)k + 4) + 0], _cr0_4);
        _mm256_storeu_ps(&zout[16*((size_t)k + 4) + 8], _ci0_4);
        _mm256_storeu_ps(&zout[16*((size_t)k + 5) + 0], _cr0_5);
        _mm256_storeu_ps(&zout[16*((size_t)k + 5) + 8], _ci0_5);
        _mm256_storeu_ps(&zout[16*((size_t)k + 6) + 0], _cr0_6);
        _mm256_storeu_ps(&zout[16*((size_t)k + 6) + 8], _ci0_6);
        _mm256_storeu_ps(&zout[16*((size_t)k + 7) + 0], _cr0_7);
        _mm256_storeu_ps(&zout[16*((size_t)k + 7) + 8], _ci0_7);
    }
}

__attribute__((target("avx2,fma")))
void radix8_z_tld_bwd_avx2_f32(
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
        _ztld8b_body(ip, op, tw_re, Ls, count);
        ip += 2 * (size_t)8 * count;
        op += 2 * (size_t)8 * count;
    }
}
