/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix8_z_tld_fwd_avx2 - the last stage of the plain schedule of ZTURN-T, of radix 8, in place.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns: the 8 adjacent complex values of the column are loaded from the
 *   blocks of the plane, their forward DFT is taken, and the results are stored back into the
 *   same span in the caller's interleaved format. That is the output, in scrambled order. No
 *   twiddles: tw_re and tw_im are not used.
 *   A kernel of the interleaved library: the caller's data is interleaved complex, and the work
 *   plane of ZTURN-T is in blocks of 4 real parts and then 4 imaginary parts.
 *   count must be a multiple of 4: the loop takes 4 columns for each iteration.
 *
 * Figures, one iteration of the column loop: 4 columns
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             52: 44 add/sub, 0 mul, 8 fused multiply-add, 0 sign flips
 *   shuffles               48
 *   loads / stores         16 / 16
 *   values alive at once   20 at most, in the order written
 *   stack, GCC 16.2 -O3    5 stores, 6 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 8 --zp-tld --isa avx2 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static __attribute__((always_inline)) inline void _ztld8f_body(
    const double * zin, double * zout,
    const double *tw_re, size_t Ls, size_t count)
{
    (void)tw_re;
    for (size_t k = 0; k + 4 <= count; k += 4) {
        /* Block load edge (TR4) */
        const __m256d _br0_0 = _mm256_loadu_pd(&zin[16*(size_t)k + 0]);
        const __m256d _bi0_0 = _mm256_loadu_pd(&zin[16*(size_t)k + 4]);
        const __m256d _br1_0 = _mm256_loadu_pd(&zin[16*(size_t)k + 8]);
        const __m256d _bi1_0 = _mm256_loadu_pd(&zin[16*(size_t)k + 12]);
        const __m256d _br0_1 = _mm256_loadu_pd(&zin[16*((size_t)k + 1) + 0]);
        const __m256d _bi0_1 = _mm256_loadu_pd(&zin[16*((size_t)k + 1) + 4]);
        const __m256d _br1_1 = _mm256_loadu_pd(&zin[16*((size_t)k + 1) + 8]);
        const __m256d _bi1_1 = _mm256_loadu_pd(&zin[16*((size_t)k + 1) + 12]);
        const __m256d _br0_2 = _mm256_loadu_pd(&zin[16*((size_t)k + 2) + 0]);
        const __m256d _bi0_2 = _mm256_loadu_pd(&zin[16*((size_t)k + 2) + 4]);
        const __m256d _br1_2 = _mm256_loadu_pd(&zin[16*((size_t)k + 2) + 8]);
        const __m256d _bi1_2 = _mm256_loadu_pd(&zin[16*((size_t)k + 2) + 12]);
        const __m256d _br0_3 = _mm256_loadu_pd(&zin[16*((size_t)k + 3) + 0]);
        const __m256d _bi0_3 = _mm256_loadu_pd(&zin[16*((size_t)k + 3) + 4]);
        const __m256d _br1_3 = _mm256_loadu_pd(&zin[16*((size_t)k + 3) + 8]);
        const __m256d _bi1_3 = _mm256_loadu_pd(&zin[16*((size_t)k + 3) + 12]);
        const __m256d _u0_lr0_0 = _mm256_unpacklo_pd(_br0_0, _br0_1);
        const __m256d _u1_lr0_0 = _mm256_unpackhi_pd(_br0_0, _br0_1);
        const __m256d _u2_lr0_0 = _mm256_unpacklo_pd(_br0_2, _br0_3);
        const __m256d _u3_lr0_0 = _mm256_unpackhi_pd(_br0_2, _br0_3);
        const __m256d lane_re_0 = _mm256_permute2f128_pd(_u0_lr0_0, _u2_lr0_0, 0x20);
        const __m256d lane_re_1 = _mm256_permute2f128_pd(_u1_lr0_0, _u3_lr0_0, 0x20);
        const __m256d lane_re_2 = _mm256_permute2f128_pd(_u0_lr0_0, _u2_lr0_0, 0x31);
        const __m256d lane_re_3 = _mm256_permute2f128_pd(_u1_lr0_0, _u3_lr0_0, 0x31);
        const __m256d _u0_li0_0 = _mm256_unpacklo_pd(_bi0_0, _bi0_1);
        const __m256d _u1_li0_0 = _mm256_unpackhi_pd(_bi0_0, _bi0_1);
        const __m256d _u2_li0_0 = _mm256_unpacklo_pd(_bi0_2, _bi0_3);
        const __m256d _u3_li0_0 = _mm256_unpackhi_pd(_bi0_2, _bi0_3);
        const __m256d lane_im_0 = _mm256_permute2f128_pd(_u0_li0_0, _u2_li0_0, 0x20);
        const __m256d lane_im_1 = _mm256_permute2f128_pd(_u1_li0_0, _u3_li0_0, 0x20);
        const __m256d lane_im_2 = _mm256_permute2f128_pd(_u0_li0_0, _u2_li0_0, 0x31);
        const __m256d lane_im_3 = _mm256_permute2f128_pd(_u1_li0_0, _u3_li0_0, 0x31);
        const __m256d _u0_lr1_0 = _mm256_unpacklo_pd(_br1_0, _br1_1);
        const __m256d _u1_lr1_0 = _mm256_unpackhi_pd(_br1_0, _br1_1);
        const __m256d _u2_lr1_0 = _mm256_unpacklo_pd(_br1_2, _br1_3);
        const __m256d _u3_lr1_0 = _mm256_unpackhi_pd(_br1_2, _br1_3);
        const __m256d lane_re_4 = _mm256_permute2f128_pd(_u0_lr1_0, _u2_lr1_0, 0x20);
        const __m256d lane_re_5 = _mm256_permute2f128_pd(_u1_lr1_0, _u3_lr1_0, 0x20);
        const __m256d lane_re_6 = _mm256_permute2f128_pd(_u0_lr1_0, _u2_lr1_0, 0x31);
        const __m256d lane_re_7 = _mm256_permute2f128_pd(_u1_lr1_0, _u3_lr1_0, 0x31);
        const __m256d _u0_li1_0 = _mm256_unpacklo_pd(_bi1_0, _bi1_1);
        const __m256d _u1_li1_0 = _mm256_unpackhi_pd(_bi1_0, _bi1_1);
        const __m256d _u2_li1_0 = _mm256_unpacklo_pd(_bi1_2, _bi1_3);
        const __m256d _u3_li1_0 = _mm256_unpackhi_pd(_bi1_2, _bi1_3);
        const __m256d lane_im_4 = _mm256_permute2f128_pd(_u0_li1_0, _u2_li1_0, 0x20);
        const __m256d lane_im_5 = _mm256_permute2f128_pd(_u1_li1_0, _u3_li1_0, 0x20);
        const __m256d lane_im_6 = _mm256_permute2f128_pd(_u0_li1_0, _u2_li1_0, 0x31);
        const __m256d lane_im_7 = _mm256_permute2f128_pd(_u1_li1_0, _u3_li1_0, 0x31);
        /* SU-scheduled body (pipeline) */
        const __m256d t24 = _mm256_set1_pd(0.70710678118654757);
        const __m256d t0 = lane_re_7;
        const __m256d t2 = lane_im_7;
        const __m256d t5 = lane_re_3;
        const __m256d t10 = _mm256_sub_pd(t5, t0);
        const __m256d t54 = _mm256_add_pd(t0, t5);
        const __m256d t6 = lane_im_3;
        const __m256d t8 = _mm256_sub_pd(t6, t2);
        const __m256d t53 = _mm256_add_pd(t2, t6);
        const __m256d t13 = lane_re_5;
        const __m256d t14 = lane_im_5;
        const __m256d t16 = lane_re_1;
        const __m256d t20 = _mm256_sub_pd(t16, t13);
        const __m256d t57 = _mm256_add_pd(t13, t16);
        const __m256d t22 = _mm256_sub_pd(t20, t8);
        const __m256d t75 = _mm256_add_pd(t8, t20);
        const __m256d t60 = _mm256_sub_pd(t57, t54);
        const __m256d t88 = _mm256_add_pd(t54, t57);
        const __m256d t17 = lane_im_1;
        const __m256d t18 = _mm256_sub_pd(t17, t14);
        const __m256d t56 = _mm256_add_pd(t14, t17);
        const __m256d t21 = _mm256_add_pd(t10, t18);
        const __m256d t73 = _mm256_sub_pd(t18, t10);
        const __m256d t58 = _mm256_sub_pd(t56, t53);
        const __m256d t87 = _mm256_add_pd(t53, t56);
        const __m256d t23 = _mm256_sub_pd(t22, t21);
        const __m256d t28 = _mm256_add_pd(t21, t22);
        const __m256d t76 = _mm256_add_pd(t73, t75);
        const __m256d t79 = _mm256_sub_pd(t73, t75);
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
        const __m256d t50 = _mm256_sub_pd(t48, t36);
        const __m256d t103 = _mm256_fmadd_pd(t23, t24, t50);
        const __m256d t107 = _mm256_fnmadd_pd(t23, t24, t50);
        const __m256d t70 = _mm256_sub_pd(t67, t64);
        const __m256d t71 = _mm256_sub_pd(t70, t58);
        const __m256d t97 = _mm256_add_pd(t58, t70);
        const __m256d t83 = _mm256_add_pd(t36, t48);
        const __m256d t105 = _mm256_fnmadd_pd(t24, t76, t83);
        const __m256d t109 = _mm256_fmadd_pd(t24, t76, t83);
        const __m256d t91 = _mm256_add_pd(t64, t67);
        const __m256d t92 = _mm256_sub_pd(t91, t88);
        const __m256d t101 = _mm256_add_pd(t88, t91);
        const __m256d t45 = lane_im_0;
        const __m256d t46 = _mm256_sub_pd(t45, t42);
        const __m256d t66 = _mm256_add_pd(t42, t45);
        const __m256d t49 = _mm256_add_pd(t38, t46);
        const __m256d t104 = _mm256_fmadd_pd(t24, t28, t49);
        const __m256d t108 = _mm256_fnmadd_pd(t24, t28, t49);
        const __m256d t68 = _mm256_sub_pd(t66, t63);
        const __m256d t72 = _mm256_add_pd(t60, t68);
        const __m256d t98 = _mm256_sub_pd(t68, t60);
        const __m256d t82 = _mm256_sub_pd(t46, t38);
        const __m256d t106 = _mm256_fnmadd_pd(t24, t79, t82);
        const __m256d t110 = _mm256_fmadd_pd(t24, t79, t82);
        const __m256d t90 = _mm256_add_pd(t63, t66);
        const __m256d t94 = _mm256_sub_pd(t90, t87);
        const __m256d t102 = _mm256_add_pd(t87, t90);
        /* Column-run z store edge (leg-pair unpack, in place, no permute) */
        _mm256_storeu_pd(&zout[16*(size_t)k + 0], _mm256_unpacklo_pd(t101, t102));
        _mm256_storeu_pd(&zout[16*(size_t)k + 4], _mm256_unpackhi_pd(t101, t102));
        _mm256_storeu_pd(&zout[16*(size_t)k + 8], _mm256_unpacklo_pd(t109, t110));
        _mm256_storeu_pd(&zout[16*(size_t)k + 12], _mm256_unpackhi_pd(t109, t110));
        _mm256_storeu_pd(&zout[16*(size_t)k + 16], _mm256_unpacklo_pd(t97, t98));
        _mm256_storeu_pd(&zout[16*(size_t)k + 20], _mm256_unpackhi_pd(t97, t98));
        _mm256_storeu_pd(&zout[16*(size_t)k + 24], _mm256_unpacklo_pd(t107, t108));
        _mm256_storeu_pd(&zout[16*(size_t)k + 28], _mm256_unpackhi_pd(t107, t108));
        _mm256_storeu_pd(&zout[16*(size_t)k + 32], _mm256_unpacklo_pd(t92, t94));
        _mm256_storeu_pd(&zout[16*(size_t)k + 36], _mm256_unpackhi_pd(t92, t94));
        _mm256_storeu_pd(&zout[16*(size_t)k + 40], _mm256_unpacklo_pd(t105, t106));
        _mm256_storeu_pd(&zout[16*(size_t)k + 44], _mm256_unpackhi_pd(t105, t106));
        _mm256_storeu_pd(&zout[16*(size_t)k + 48], _mm256_unpacklo_pd(t71, t72));
        _mm256_storeu_pd(&zout[16*(size_t)k + 52], _mm256_unpackhi_pd(t71, t72));
        _mm256_storeu_pd(&zout[16*(size_t)k + 56], _mm256_unpacklo_pd(t103, t104));
        _mm256_storeu_pd(&zout[16*(size_t)k + 60], _mm256_unpackhi_pd(t103, t104));
    }
}

__attribute__((target("avx2,fma")))
void radix8_z_tld_fwd_avx2(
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
        _ztld8f_body(ip, op, tw_re, Ls, count);
        ip += 2 * (size_t)8 * count;
        op += 2 * (size_t)8 * count;
    }
}
