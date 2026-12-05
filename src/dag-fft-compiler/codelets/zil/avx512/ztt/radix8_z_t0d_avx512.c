/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix8_z_t0d_fwd_avx512 - the first stage of the plain schedule of ZTURN-T, of radix 8.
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
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             80: 44 add/sub, 14 mul, 22 fused multiply-add, 0 sign flips
 *   shuffles               16
 *   loads / stores         30 / 16
 *   values alive at once   20 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 8 --zp-t0d --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static __attribute__((always_inline)) inline void _zt0d8f_body(
    const double * zin, double * zout,
    const double *tw_re, size_t Ls, size_t count)
{
    const __m512i _zs_de = _mm512_setr_epi64(0,2,4,6,8,10,12,14);
    const __m512i _zs_do = _mm512_setr_epi64(1,3,5,7,9,11,13,15);
    for (size_t k = 0; k + 8 <= count; k += 8) {
        /* Z load edge (DEINT) */
        const __m512d _zl_0 = _mm512_loadu_pd(&zin[2*(size_t)k]);
        const __m512d _zh_0 = _mm512_loadu_pd(&zin[2*(size_t)k + 8]);
        const __m512d lane_re_0 = _mm512_permutex2var_pd(_zl_0, _zs_de, _zh_0);
        const __m512d lane_im_0 = _mm512_permutex2var_pd(_zl_0, _zs_do, _zh_0);
        const __m512d _zl_1 = _mm512_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m512d _zh_1 = _mm512_loadu_pd(&zin[2*((size_t)1*Ls + k) + 8]);
        const __m512d lane_re_1 = _mm512_permutex2var_pd(_zl_1, _zs_de, _zh_1);
        const __m512d lane_im_1 = _mm512_permutex2var_pd(_zl_1, _zs_do, _zh_1);
        const __m512d _zl_2 = _mm512_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m512d _zh_2 = _mm512_loadu_pd(&zin[2*((size_t)2*Ls + k) + 8]);
        const __m512d lane_re_2 = _mm512_permutex2var_pd(_zl_2, _zs_de, _zh_2);
        const __m512d lane_im_2 = _mm512_permutex2var_pd(_zl_2, _zs_do, _zh_2);
        const __m512d _zl_3 = _mm512_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m512d _zh_3 = _mm512_loadu_pd(&zin[2*((size_t)3*Ls + k) + 8]);
        const __m512d lane_re_3 = _mm512_permutex2var_pd(_zl_3, _zs_de, _zh_3);
        const __m512d lane_im_3 = _mm512_permutex2var_pd(_zl_3, _zs_do, _zh_3);
        const __m512d _zl_4 = _mm512_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m512d _zh_4 = _mm512_loadu_pd(&zin[2*((size_t)4*Ls + k) + 8]);
        const __m512d lane_re_4 = _mm512_permutex2var_pd(_zl_4, _zs_de, _zh_4);
        const __m512d lane_im_4 = _mm512_permutex2var_pd(_zl_4, _zs_do, _zh_4);
        const __m512d _zl_5 = _mm512_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m512d _zh_5 = _mm512_loadu_pd(&zin[2*((size_t)5*Ls + k) + 8]);
        const __m512d lane_re_5 = _mm512_permutex2var_pd(_zl_5, _zs_de, _zh_5);
        const __m512d lane_im_5 = _mm512_permutex2var_pd(_zl_5, _zs_do, _zh_5);
        const __m512d _zl_6 = _mm512_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m512d _zh_6 = _mm512_loadu_pd(&zin[2*((size_t)6*Ls + k) + 8]);
        const __m512d lane_re_6 = _mm512_permutex2var_pd(_zl_6, _zs_de, _zh_6);
        const __m512d lane_im_6 = _mm512_permutex2var_pd(_zl_6, _zs_do, _zh_6);
        const __m512d _zl_7 = _mm512_loadu_pd(&zin[2*((size_t)7*Ls + k)]);
        const __m512d _zh_7 = _mm512_loadu_pd(&zin[2*((size_t)7*Ls + k) + 8]);
        const __m512d lane_re_7 = _mm512_permutex2var_pd(_zl_7, _zs_de, _zh_7);
        const __m512d lane_im_7 = _mm512_permutex2var_pd(_zl_7, _zs_do, _zh_7);
        /* SU-scheduled body (pipeline) */
        const __m512d t47 = _mm512_set1_pd(0.70710678118654757);
        const __m512d t0 = lane_re_7;
        const __m512d t2 = lane_im_7;
        const __m512d t4 = lane_re_3;
        const __m512d t36 = _mm512_sub_pd(t4, t0);
        const __m512d t7 = _mm512_add_pd(t0, t4);
        const __m512d t5 = lane_im_3;
        const __m512d t34 = _mm512_sub_pd(t5, t2);
        const __m512d t6 = _mm512_add_pd(t2, t5);
        const __m512d t8 = lane_re_5;
        const __m512d t9 = lane_im_5;
        const __m512d t10 = lane_re_1;
        const __m512d t42 = _mm512_sub_pd(t10, t8);
        const __m512d t13 = _mm512_add_pd(t8, t10);
        const __m512d t45 = _mm512_add_pd(t34, t42);
        const __m512d t87 = _mm512_sub_pd(t42, t34);
        const __m512d t15 = _mm512_add_pd(t7, t13);
        const __m512d t73 = _mm512_sub_pd(t13, t7);
        const __m512d t11 = lane_im_1;
        const __m512d t40 = _mm512_sub_pd(t11, t9);
        const __m512d t12 = _mm512_add_pd(t9, t11);
        const __m512d t43 = _mm512_sub_pd(t40, t36);
        const __m512d t86 = _mm512_add_pd(t36, t40);
        const __m512d t14 = _mm512_add_pd(t6, t12);
        const __m512d t71 = _mm512_sub_pd(t12, t6);
        const __m512d t46 = _mm512_add_pd(t43, t45);
        const __m512d t50 = _mm512_sub_pd(t43, t45);
        const __m512d t88 = _mm512_sub_pd(t87, t86);
        const __m512d t92 = _mm512_add_pd(t86, t87);
        const __m512d t16 = lane_re_6;
        const __m512d t17 = lane_im_6;
        const __m512d t18 = lane_re_2;
        const __m512d t21 = _mm512_add_pd(t16, t18);
        const __m512d t55 = _mm512_sub_pd(t18, t16);
        const __m512d t19 = lane_im_2;
        const __m512d t20 = _mm512_add_pd(t17, t19);
        const __m512d t53 = _mm512_sub_pd(t19, t17);
        const __m512d t22 = lane_re_4;
        const __m512d t23 = lane_im_4;
        const __m512d t24 = lane_re_0;
        const __m512d t27 = _mm512_add_pd(t22, t24);
        const __m512d t61 = _mm512_sub_pd(t24, t22);
        const __m512d t29 = _mm512_add_pd(t21, t27);
        const __m512d t30 = _mm512_add_pd(t15, t29);
        const __m512d t63 = _mm512_add_pd(t53, t61);
        const __m512d t79 = _mm512_sub_pd(t27, t21);
        const __m512d t96 = _mm512_sub_pd(t61, t53);
        const __m512d t80 = _mm512_add_pd(t71, t79);
        const __m512d t104 = _mm512_sub_pd(t29, t15);
        const __m512d t119 = _mm512_sub_pd(t79, t71);
        const __m512d t131 = _mm512_fmadd_pd(t46, t47, t63);
        const __m512d t135 = _mm512_fnmadd_pd(t47, t88, t96);
        const __m512d t139 = _mm512_fnmadd_pd(t46, t47, t63);
        const __m512d t143 = _mm512_fmadd_pd(t47, t88, t96);
        const __m512d t25 = lane_im_0;
        const __m512d t26 = _mm512_add_pd(t23, t25);
        const __m512d t59 = _mm512_sub_pd(t25, t23);
        const __m512d t28 = _mm512_add_pd(t20, t26);
        const __m512d t31 = _mm512_add_pd(t14, t28);
        const __m512d t62 = _mm512_sub_pd(t59, t55);
        const __m512d t77 = _mm512_sub_pd(t26, t20);
        const __m512d t95 = _mm512_add_pd(t55, t59);
        const __m512d t82 = _mm512_sub_pd(t77, t73);
        const __m512d t107 = _mm512_sub_pd(t28, t14);
        const __m512d t121 = _mm512_add_pd(t73, t77);
        const __m512d t132 = _mm512_fmadd_pd(t47, t50, t62);
        const __m512d t136 = _mm512_fnmadd_pd(t47, t92, t95);
        const __m512d t140 = _mm512_fnmadd_pd(t47, t50, t62);
        const __m512d t144 = _mm512_fmadd_pd(t47, t92, t95);
        const __m512d t65 = _mm512_loadu_pd(&tw_re[14*(size_t)k + 0]);
        const __m512d t67 = _mm512_loadu_pd(&tw_re[14*(size_t)k + 8]);
        const __m512d t133 = _mm512_fnmadd_pd(t132, t67, _mm512_mul_pd(t131, t65));
        const __m512d t134 = _mm512_fmadd_pd(t131, t67, _mm512_mul_pd(t132, t65));
        const __m512d t81 = _mm512_loadu_pd(&tw_re[14*(size_t)k + 16]);
        const __m512d t83 = _mm512_loadu_pd(&tw_re[14*(size_t)k + 24]);
        const __m512d t84 = _mm512_fnmadd_pd(t82, t83, _mm512_mul_pd(t80, t81));
        const __m512d t85 = _mm512_fmadd_pd(t80, t83, _mm512_mul_pd(t82, t81));
        const __m512d t98 = _mm512_loadu_pd(&tw_re[14*(size_t)k + 32]);
        const __m512d t100 = _mm512_loadu_pd(&tw_re[14*(size_t)k + 40]);
        const __m512d t137 = _mm512_fnmadd_pd(t136, t100, _mm512_mul_pd(t135, t98));
        const __m512d t138 = _mm512_fmadd_pd(t135, t100, _mm512_mul_pd(t136, t98));
        const __m512d t105 = _mm512_loadu_pd(&tw_re[14*(size_t)k + 48]);
        const __m512d t108 = _mm512_loadu_pd(&tw_re[14*(size_t)k + 56]);
        const __m512d t109 = _mm512_fnmadd_pd(t107, t108, _mm512_mul_pd(t104, t105));
        const __m512d t110 = _mm512_fmadd_pd(t104, t108, _mm512_mul_pd(t107, t105));
        const __m512d t113 = _mm512_loadu_pd(&tw_re[14*(size_t)k + 64]);
        const __m512d t116 = _mm512_loadu_pd(&tw_re[14*(size_t)k + 72]);
        const __m512d t141 = _mm512_fnmadd_pd(t140, t116, _mm512_mul_pd(t139, t113));
        const __m512d t142 = _mm512_fmadd_pd(t139, t116, _mm512_mul_pd(t140, t113));
        const __m512d t120 = _mm512_loadu_pd(&tw_re[14*(size_t)k + 80]);
        const __m512d t122 = _mm512_loadu_pd(&tw_re[14*(size_t)k + 88]);
        const __m512d t123 = _mm512_fnmadd_pd(t121, t122, _mm512_mul_pd(t119, t120));
        const __m512d t124 = _mm512_fmadd_pd(t119, t122, _mm512_mul_pd(t121, t120));
        const __m512d t126 = _mm512_loadu_pd(&tw_re[14*(size_t)k + 96]);
        const __m512d t128 = _mm512_loadu_pd(&tw_re[14*(size_t)k + 104]);
        const __m512d t145 = _mm512_fnmadd_pd(t144, t128, _mm512_mul_pd(t143, t126));
        const __m512d t146 = _mm512_fmadd_pd(t143, t128, _mm512_mul_pd(t144, t126));
        /* ZBlockSplit store edge */
        _mm512_storeu_pd(&zout[2*(size_t)k], t30);
        _mm512_storeu_pd(&zout[2*(size_t)k + 8], t31);
        _mm512_storeu_pd(&zout[2*((size_t)1*Ls + k)], t133);
        _mm512_storeu_pd(&zout[2*((size_t)1*Ls + k) + 8], t134);
        _mm512_storeu_pd(&zout[2*((size_t)2*Ls + k)], t84);
        _mm512_storeu_pd(&zout[2*((size_t)2*Ls + k) + 8], t85);
        _mm512_storeu_pd(&zout[2*((size_t)3*Ls + k)], t137);
        _mm512_storeu_pd(&zout[2*((size_t)3*Ls + k) + 8], t138);
        _mm512_storeu_pd(&zout[2*((size_t)4*Ls + k)], t109);
        _mm512_storeu_pd(&zout[2*((size_t)4*Ls + k) + 8], t110);
        _mm512_storeu_pd(&zout[2*((size_t)5*Ls + k)], t141);
        _mm512_storeu_pd(&zout[2*((size_t)5*Ls + k) + 8], t142);
        _mm512_storeu_pd(&zout[2*((size_t)6*Ls + k)], t123);
        _mm512_storeu_pd(&zout[2*((size_t)6*Ls + k) + 8], t124);
        _mm512_storeu_pd(&zout[2*((size_t)7*Ls + k)], t145);
        _mm512_storeu_pd(&zout[2*((size_t)7*Ls + k) + 8], t146);
    }
}

__attribute__((target("avx512f")))
void radix8_z_t0d_fwd_avx512(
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
        _zt0d8f_body(ip, op, tw_re, Ls, count);
        ip += 2 * (size_t)8 * Ls;
        op += 2 * (size_t)8 * Ls;
    }
}
