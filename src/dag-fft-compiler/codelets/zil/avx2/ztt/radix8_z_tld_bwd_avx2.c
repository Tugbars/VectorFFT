/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix8_z_tld_bwd_avx2 - the first backward stage of the plain schedule of ZTURN-T, of radix 8,
 * in place.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   The mirror of the forward last stage. For each of `count` columns: the 8 adjacent complex
 *   values of the column, the interleaved input in scrambled order, are loaded, their backward
 *   DFT is taken, and the results are stored into the same span in the block format of the plane.
 *   No twiddles: tw_re and tw_im are not used. Not normalized.
 *   A kernel of the interleaved library: the caller's data is interleaved complex, and the work
 *   plane of ZTURN-T is in blocks of 4 real parts and then 4 imaginary parts.
 *   count must be a multiple of 4: the loop takes 4 columns for each iteration.
 *
 * Figures, one iteration of the column loop: 4 columns
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             53: 44 add/sub, 0 mul, 8 fused multiply-add, 1 sign flip
 *   shuffles               48
 *   loads / stores         16 / 16
 *   values alive at once   20 at most, in the order written
 *   stack, GCC 16.2 -O3    5 stores, 7 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 8 --zp-tldb --isa avx2 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static __attribute__((always_inline)) inline void _ztld8b_body(
    const double * zin, double * zout,
    const double *tw_re, size_t Ls, size_t count)
{
    (void)tw_re;
    for (size_t k = 0; k + 4 <= count; k += 4) {
        /* Column-run z load edge (leg-pair unpack, no permute) */
        const __m256d _zl_0 = _mm256_loadu_pd(&zin[16*(size_t)k + 0]);
        const __m256d _zh_0 = _mm256_loadu_pd(&zin[16*(size_t)k + 4]);
        const __m256d lane_re_0 = _mm256_unpacklo_pd(_zl_0, _zh_0);
        const __m256d lane_im_0 = _mm256_unpackhi_pd(_zl_0, _zh_0);
        const __m256d _zl_1 = _mm256_loadu_pd(&zin[16*(size_t)k + 8]);
        const __m256d _zh_1 = _mm256_loadu_pd(&zin[16*(size_t)k + 12]);
        const __m256d lane_re_1 = _mm256_unpacklo_pd(_zl_1, _zh_1);
        const __m256d lane_im_1 = _mm256_unpackhi_pd(_zl_1, _zh_1);
        const __m256d _zl_2 = _mm256_loadu_pd(&zin[16*(size_t)k + 16]);
        const __m256d _zh_2 = _mm256_loadu_pd(&zin[16*(size_t)k + 20]);
        const __m256d lane_re_2 = _mm256_unpacklo_pd(_zl_2, _zh_2);
        const __m256d lane_im_2 = _mm256_unpackhi_pd(_zl_2, _zh_2);
        const __m256d _zl_3 = _mm256_loadu_pd(&zin[16*(size_t)k + 24]);
        const __m256d _zh_3 = _mm256_loadu_pd(&zin[16*(size_t)k + 28]);
        const __m256d lane_re_3 = _mm256_unpacklo_pd(_zl_3, _zh_3);
        const __m256d lane_im_3 = _mm256_unpackhi_pd(_zl_3, _zh_3);
        const __m256d _zl_4 = _mm256_loadu_pd(&zin[16*(size_t)k + 32]);
        const __m256d _zh_4 = _mm256_loadu_pd(&zin[16*(size_t)k + 36]);
        const __m256d lane_re_4 = _mm256_unpacklo_pd(_zl_4, _zh_4);
        const __m256d lane_im_4 = _mm256_unpackhi_pd(_zl_4, _zh_4);
        const __m256d _zl_5 = _mm256_loadu_pd(&zin[16*(size_t)k + 40]);
        const __m256d _zh_5 = _mm256_loadu_pd(&zin[16*(size_t)k + 44]);
        const __m256d lane_re_5 = _mm256_unpacklo_pd(_zl_5, _zh_5);
        const __m256d lane_im_5 = _mm256_unpackhi_pd(_zl_5, _zh_5);
        const __m256d _zl_6 = _mm256_loadu_pd(&zin[16*(size_t)k + 48]);
        const __m256d _zh_6 = _mm256_loadu_pd(&zin[16*(size_t)k + 52]);
        const __m256d lane_re_6 = _mm256_unpacklo_pd(_zl_6, _zh_6);
        const __m256d lane_im_6 = _mm256_unpackhi_pd(_zl_6, _zh_6);
        const __m256d _zl_7 = _mm256_loadu_pd(&zin[16*(size_t)k + 56]);
        const __m256d _zh_7 = _mm256_loadu_pd(&zin[16*(size_t)k + 60]);
        const __m256d lane_re_7 = _mm256_unpacklo_pd(_zl_7, _zh_7);
        const __m256d lane_im_7 = _mm256_unpackhi_pd(_zl_7, _zh_7);
        /* SU-scheduled body (pipeline) */
        const __m256d t25 = _mm256_set1_pd(0.70710678118654757);
        const __m256d t0 = lane_re_7;
        const __m256d t2 = lane_im_7;
        const __m256d t5 = lane_re_3;
        const __m256d t10 = _mm256_sub_pd(t5, t0);
        const __m256d t55 = _mm256_add_pd(t0, t5);
        const __m256d t6 = lane_im_3;
        const __m256d t8 = _mm256_sub_pd(t6, t2);
        const __m256d t54 = _mm256_add_pd(t2, t6);
        const __m256d t13 = lane_re_5;
        const __m256d t14 = lane_im_5;
        const __m256d t16 = lane_re_1;
        const __m256d t20 = _mm256_sub_pd(t16, t13);
        const __m256d t22 = _mm256_add_pd(t8, t20);
        const __m256d t58 = _mm256_add_pd(t13, t16);
        const __m256d t75 = _mm256_sub_pd(t20, t8);
        const __m256d t61 = _mm256_sub_pd(t58, t55);
        const __m256d t87 = _mm256_add_pd(t55, t58);
        const __m256d t17 = lane_im_1;
        const __m256d t18 = _mm256_sub_pd(t17, t14);
        const __m256d t57 = _mm256_add_pd(t14, t17);
        const __m256d t21 = _mm256_sub_pd(t18, t10);
        const __m256d t74 = _mm256_add_pd(t10, t18);
        const __m256d t59 = _mm256_sub_pd(t57, t54);
        const __m256d t86 = _mm256_add_pd(t54, t57);
        const __m256d t24 = _mm256_sub_pd(_mm256_xor_pd(t22, _mm256_set1_pd(-0.0)), t21);
        const __m256d t28 = _mm256_sub_pd(t22, t21);
        const __m256d t76 = _mm256_sub_pd(t75, t74);
        const __m256d t78 = _mm256_add_pd(t74, t75);
        const __m256d t31 = lane_re_6;
        const __m256d t32 = lane_im_6;
        const __m256d t34 = lane_re_2;
        const __m256d t38 = _mm256_sub_pd(t34, t31);
        const __m256d t64 = _mm256_add_pd(t31, t34);
        const __m256d t35 = lane_im_2;
        const __m256d t36 = _mm256_sub_pd(t35, t32);
        const __m256d t63 = _mm256_add_pd(t32, t35);
        const __m256d t41 = lane_re_4;
        const __m256d t42 = lane_im_4;
        const __m256d t44 = lane_re_0;
        const __m256d t48 = _mm256_sub_pd(t44, t41);
        const __m256d t67 = _mm256_add_pd(t41, t44);
        const __m256d t50 = _mm256_add_pd(t36, t48);
        const __m256d t102 = _mm256_fnmadd_pd(t24, t25, t50);
        const __m256d t106 = _mm256_fmadd_pd(t24, t25, t50);
        const __m256d t70 = _mm256_sub_pd(t67, t64);
        const __m256d t71 = _mm256_add_pd(t59, t70);
        const __m256d t96 = _mm256_sub_pd(t70, t59);
        const __m256d t82 = _mm256_sub_pd(t48, t36);
        const __m256d t104 = _mm256_fnmadd_pd(t25, t76, t82);
        const __m256d t108 = _mm256_fmadd_pd(t25, t76, t82);
        const __m256d t90 = _mm256_add_pd(t64, t67);
        const __m256d t91 = _mm256_sub_pd(t90, t87);
        const __m256d t100 = _mm256_add_pd(t87, t90);
        const __m256d t45 = lane_im_0;
        const __m256d t46 = _mm256_sub_pd(t45, t42);
        const __m256d t66 = _mm256_add_pd(t42, t45);
        const __m256d t49 = _mm256_sub_pd(t46, t38);
        const __m256d t103 = _mm256_fnmadd_pd(t25, t28, t49);
        const __m256d t107 = _mm256_fmadd_pd(t25, t28, t49);
        const __m256d t68 = _mm256_sub_pd(t66, t63);
        const __m256d t73 = _mm256_sub_pd(t68, t61);
        const __m256d t97 = _mm256_add_pd(t61, t68);
        const __m256d t81 = _mm256_add_pd(t38, t46);
        const __m256d t105 = _mm256_fnmadd_pd(t25, t78, t81);
        const __m256d t109 = _mm256_fmadd_pd(t25, t78, t81);
        const __m256d t89 = _mm256_add_pd(t63, t66);
        const __m256d t93 = _mm256_sub_pd(t89, t86);
        const __m256d t101 = _mm256_add_pd(t86, t89);
        /* Block store edge (TR4) */
        const __m256d _u0_sr0_0 = _mm256_unpacklo_pd(t100, t108);
        const __m256d _u1_sr0_0 = _mm256_unpackhi_pd(t100, t108);
        const __m256d _u2_sr0_0 = _mm256_unpacklo_pd(t96, t106);
        const __m256d _u3_sr0_0 = _mm256_unpackhi_pd(t96, t106);
        const __m256d _cr0_0 = _mm256_permute2f128_pd(_u0_sr0_0, _u2_sr0_0, 0x20);
        const __m256d _cr0_1 = _mm256_permute2f128_pd(_u1_sr0_0, _u3_sr0_0, 0x20);
        const __m256d _cr0_2 = _mm256_permute2f128_pd(_u0_sr0_0, _u2_sr0_0, 0x31);
        const __m256d _cr0_3 = _mm256_permute2f128_pd(_u1_sr0_0, _u3_sr0_0, 0x31);
        const __m256d _u0_si0_0 = _mm256_unpacklo_pd(t101, t109);
        const __m256d _u1_si0_0 = _mm256_unpackhi_pd(t101, t109);
        const __m256d _u2_si0_0 = _mm256_unpacklo_pd(t97, t107);
        const __m256d _u3_si0_0 = _mm256_unpackhi_pd(t97, t107);
        const __m256d _ci0_0 = _mm256_permute2f128_pd(_u0_si0_0, _u2_si0_0, 0x20);
        const __m256d _ci0_1 = _mm256_permute2f128_pd(_u1_si0_0, _u3_si0_0, 0x20);
        const __m256d _ci0_2 = _mm256_permute2f128_pd(_u0_si0_0, _u2_si0_0, 0x31);
        const __m256d _ci0_3 = _mm256_permute2f128_pd(_u1_si0_0, _u3_si0_0, 0x31);
        _mm256_storeu_pd(&zout[16*(size_t)k + 0], _cr0_0);
        _mm256_storeu_pd(&zout[16*(size_t)k + 4], _ci0_0);
        _mm256_storeu_pd(&zout[16*((size_t)k + 1) + 0], _cr0_1);
        _mm256_storeu_pd(&zout[16*((size_t)k + 1) + 4], _ci0_1);
        _mm256_storeu_pd(&zout[16*((size_t)k + 2) + 0], _cr0_2);
        _mm256_storeu_pd(&zout[16*((size_t)k + 2) + 4], _ci0_2);
        _mm256_storeu_pd(&zout[16*((size_t)k + 3) + 0], _cr0_3);
        _mm256_storeu_pd(&zout[16*((size_t)k + 3) + 4], _ci0_3);
        const __m256d _u0_sr1_0 = _mm256_unpacklo_pd(t91, t104);
        const __m256d _u1_sr1_0 = _mm256_unpackhi_pd(t91, t104);
        const __m256d _u2_sr1_0 = _mm256_unpacklo_pd(t71, t102);
        const __m256d _u3_sr1_0 = _mm256_unpackhi_pd(t71, t102);
        const __m256d _cr1_0 = _mm256_permute2f128_pd(_u0_sr1_0, _u2_sr1_0, 0x20);
        const __m256d _cr1_1 = _mm256_permute2f128_pd(_u1_sr1_0, _u3_sr1_0, 0x20);
        const __m256d _cr1_2 = _mm256_permute2f128_pd(_u0_sr1_0, _u2_sr1_0, 0x31);
        const __m256d _cr1_3 = _mm256_permute2f128_pd(_u1_sr1_0, _u3_sr1_0, 0x31);
        const __m256d _u0_si1_0 = _mm256_unpacklo_pd(t93, t105);
        const __m256d _u1_si1_0 = _mm256_unpackhi_pd(t93, t105);
        const __m256d _u2_si1_0 = _mm256_unpacklo_pd(t73, t103);
        const __m256d _u3_si1_0 = _mm256_unpackhi_pd(t73, t103);
        const __m256d _ci1_0 = _mm256_permute2f128_pd(_u0_si1_0, _u2_si1_0, 0x20);
        const __m256d _ci1_1 = _mm256_permute2f128_pd(_u1_si1_0, _u3_si1_0, 0x20);
        const __m256d _ci1_2 = _mm256_permute2f128_pd(_u0_si1_0, _u2_si1_0, 0x31);
        const __m256d _ci1_3 = _mm256_permute2f128_pd(_u1_si1_0, _u3_si1_0, 0x31);
        _mm256_storeu_pd(&zout[16*(size_t)k + 8], _cr1_0);
        _mm256_storeu_pd(&zout[16*(size_t)k + 12], _ci1_0);
        _mm256_storeu_pd(&zout[16*((size_t)k + 1) + 8], _cr1_1);
        _mm256_storeu_pd(&zout[16*((size_t)k + 1) + 12], _ci1_1);
        _mm256_storeu_pd(&zout[16*((size_t)k + 2) + 8], _cr1_2);
        _mm256_storeu_pd(&zout[16*((size_t)k + 2) + 12], _ci1_2);
        _mm256_storeu_pd(&zout[16*((size_t)k + 3) + 8], _cr1_3);
        _mm256_storeu_pd(&zout[16*((size_t)k + 3) + 12], _ci1_3);
    }
}

__attribute__((target("avx2,fma")))
void radix8_z_tld_bwd_avx2(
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
        _ztld8b_body(ip, op, tw_re, Ls, count);
        ip += 2 * (size_t)8 * count;
        op += 2 * (size_t)8 * count;
    }
}
