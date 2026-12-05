/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix8_zts_t0tp_bwd_avx512 - the first stage of ZTURN-T, of radix 8: an 8-point backward DFT
 * without twiddles, into runs of the work plane.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns c: the backward DFT of the 8 legs of the column, which stand Ls =
 *   N / 8 apart in the caller's input. The 8 outputs of a column are stored as one contiguous run
 *   of the work plane, at the position 8*rb[c] in complex elements: rb is a table with one size_t
 *   for each column. From here on every stage finds the data of a partial transform side by side,
 *   and no pass reorders. No twiddles: tw_re is not used. Not normalized.
 *   A kernel of the split library, for one transform: the caller's data is two arrays, the real
 *   and the imaginary parts, and the work plane is in blocks of 8 real parts and then 8 imaginary
 *   parts.
 *   Any count of at least 1: 8 columns for each iteration of the main loop, then one masked pass
 *   for the 1 to 7 columns that are left.
 *
 * Figures, one iteration of the column loop: 8 columns
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             53: 44 add/sub, 0 mul, 8 fused multiply-add, 1 sign flip
 *   shuffles               48
 *   loads / stores         16 / 16
 *   values alive at once   20 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 8 --zp-ts0tpb --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static __attribute__((always_inline)) inline void _ztst0tp8b_body(
    const double *in_re, const double *in_im, double *zout,
    const size_t *rb, size_t Ls, size_t count)
{
    const __m512i _zs_tlo = _mm512_set_epi64(13, 12, 5, 4, 9, 8, 1, 0);
    const __m512i _zs_thi = _mm512_set_epi64(15, 14, 7, 6, 11, 10, 3, 2);
    size_t k = 0;
    for (; k + 8 <= count; k += 8) {
        /* zturn-ts split-plane load edge */
        const __m512d lane_re_0 = _mm512_loadu_pd(&in_re[(size_t)k]);
        const __m512d lane_im_0 = _mm512_loadu_pd(&in_im[(size_t)k]);
        const __m512d lane_re_1 = _mm512_loadu_pd(&in_re[(size_t)1*Ls + k]);
        const __m512d lane_im_1 = _mm512_loadu_pd(&in_im[(size_t)1*Ls + k]);
        const __m512d lane_re_2 = _mm512_loadu_pd(&in_re[(size_t)2*Ls + k]);
        const __m512d lane_im_2 = _mm512_loadu_pd(&in_im[(size_t)2*Ls + k]);
        const __m512d lane_re_3 = _mm512_loadu_pd(&in_re[(size_t)3*Ls + k]);
        const __m512d lane_im_3 = _mm512_loadu_pd(&in_im[(size_t)3*Ls + k]);
        const __m512d lane_re_4 = _mm512_loadu_pd(&in_re[(size_t)4*Ls + k]);
        const __m512d lane_im_4 = _mm512_loadu_pd(&in_im[(size_t)4*Ls + k]);
        const __m512d lane_re_5 = _mm512_loadu_pd(&in_re[(size_t)5*Ls + k]);
        const __m512d lane_im_5 = _mm512_loadu_pd(&in_im[(size_t)5*Ls + k]);
        const __m512d lane_re_6 = _mm512_loadu_pd(&in_re[(size_t)6*Ls + k]);
        const __m512d lane_im_6 = _mm512_loadu_pd(&in_im[(size_t)6*Ls + k]);
        const __m512d lane_re_7 = _mm512_loadu_pd(&in_re[(size_t)7*Ls + k]);
        const __m512d lane_im_7 = _mm512_loadu_pd(&in_im[(size_t)7*Ls + k]);
        /* zturn-ts block-run store edge (TR4 per plane through rb[]) */
        const size_t _rbi_0 = (size_t)16 * rb[k + 0];
        const size_t _rbi_1 = (size_t)16 * rb[k + 1];
        const size_t _rbi_2 = (size_t)16 * rb[k + 2];
        const size_t _rbi_3 = (size_t)16 * rb[k + 3];
        const size_t _rbi_4 = (size_t)16 * rb[k + 4];
        const size_t _rbi_5 = (size_t)16 * rb[k + 5];
        const size_t _rbi_6 = (size_t)16 * rb[k + 6];
        const size_t _rbi_7 = (size_t)16 * rb[k + 7];
        /* SU-scheduled body (pipeline) */
        const __m512d t25 = _mm512_set1_pd(0.70710678118654757);
        const __m512d t0 = lane_re_7;
        const __m512d t2 = lane_im_7;
        const __m512d t5 = lane_re_3;
        const __m512d t10 = _mm512_sub_pd(t5, t0);
        const __m512d t55 = _mm512_add_pd(t0, t5);
        const __m512d t6 = lane_im_3;
        const __m512d t8 = _mm512_sub_pd(t6, t2);
        const __m512d t54 = _mm512_add_pd(t2, t6);
        const __m512d t13 = lane_re_5;
        const __m512d t14 = lane_im_5;
        const __m512d t16 = lane_re_1;
        const __m512d t20 = _mm512_sub_pd(t16, t13);
        const __m512d t22 = _mm512_add_pd(t8, t20);
        const __m512d t58 = _mm512_add_pd(t13, t16);
        const __m512d t75 = _mm512_sub_pd(t20, t8);
        const __m512d t61 = _mm512_sub_pd(t58, t55);
        const __m512d t87 = _mm512_add_pd(t55, t58);
        const __m512d t17 = lane_im_1;
        const __m512d t18 = _mm512_sub_pd(t17, t14);
        const __m512d t57 = _mm512_add_pd(t14, t17);
        const __m512d t21 = _mm512_sub_pd(t18, t10);
        const __m512d t74 = _mm512_add_pd(t10, t18);
        const __m512d t59 = _mm512_sub_pd(t57, t54);
        const __m512d t86 = _mm512_add_pd(t54, t57);
        const __m512d t24 = _mm512_sub_pd(_mm512_xor_pd(t22, _mm512_set1_pd(-0.0)), t21);
        const __m512d t28 = _mm512_sub_pd(t22, t21);
        const __m512d t76 = _mm512_sub_pd(t75, t74);
        const __m512d t78 = _mm512_add_pd(t74, t75);
        const __m512d t31 = lane_re_6;
        const __m512d t32 = lane_im_6;
        const __m512d t34 = lane_re_2;
        const __m512d t38 = _mm512_sub_pd(t34, t31);
        const __m512d t64 = _mm512_add_pd(t31, t34);
        const __m512d t35 = lane_im_2;
        const __m512d t36 = _mm512_sub_pd(t35, t32);
        const __m512d t63 = _mm512_add_pd(t32, t35);
        const __m512d t41 = lane_re_4;
        const __m512d t42 = lane_im_4;
        const __m512d t44 = lane_re_0;
        const __m512d t48 = _mm512_sub_pd(t44, t41);
        const __m512d t67 = _mm512_add_pd(t41, t44);
        const __m512d t50 = _mm512_add_pd(t36, t48);
        const __m512d t102 = _mm512_fnmadd_pd(t24, t25, t50);
        const __m512d t106 = _mm512_fmadd_pd(t24, t25, t50);
        const __m512d t70 = _mm512_sub_pd(t67, t64);
        const __m512d t71 = _mm512_add_pd(t59, t70);
        const __m512d t96 = _mm512_sub_pd(t70, t59);
        const __m512d t82 = _mm512_sub_pd(t48, t36);
        const __m512d t104 = _mm512_fnmadd_pd(t25, t76, t82);
        const __m512d t108 = _mm512_fmadd_pd(t25, t76, t82);
        const __m512d t90 = _mm512_add_pd(t64, t67);
        const __m512d t91 = _mm512_sub_pd(t90, t87);
        const __m512d t100 = _mm512_add_pd(t87, t90);
        const __m512d t45 = lane_im_0;
        const __m512d t46 = _mm512_sub_pd(t45, t42);
        const __m512d t66 = _mm512_add_pd(t42, t45);
        const __m512d t49 = _mm512_sub_pd(t46, t38);
        const __m512d t103 = _mm512_fnmadd_pd(t25, t28, t49);
        const __m512d t107 = _mm512_fmadd_pd(t25, t28, t49);
        const __m512d t68 = _mm512_sub_pd(t66, t63);
        const __m512d t73 = _mm512_sub_pd(t68, t61);
        const __m512d t97 = _mm512_add_pd(t61, t68);
        const __m512d t81 = _mm512_add_pd(t38, t46);
        const __m512d t105 = _mm512_fnmadd_pd(t25, t78, t81);
        const __m512d t109 = _mm512_fmadd_pd(t25, t78, t81);
        const __m512d t89 = _mm512_add_pd(t63, t66);
        const __m512d t93 = _mm512_sub_pd(t89, t86);
        const __m512d t101 = _mm512_add_pd(t86, t89);
        const __m512d _t0_sr0 = _mm512_unpacklo_pd(t100, t108);
        const __m512d _t1_sr0 = _mm512_unpackhi_pd(t100, t108);
        const __m512d _t2_sr0 = _mm512_unpacklo_pd(t96, t106);
        const __m512d _t3_sr0 = _mm512_unpackhi_pd(t96, t106);
        const __m512d _t4_sr0 = _mm512_unpacklo_pd(t91, t104);
        const __m512d _t5_sr0 = _mm512_unpackhi_pd(t91, t104);
        const __m512d _t6_sr0 = _mm512_unpacklo_pd(t71, t102);
        const __m512d _t7_sr0 = _mm512_unpackhi_pd(t71, t102);
        const __m512d _x0_sr0 = _mm512_permutex2var_pd(_t0_sr0, _zs_tlo, _t2_sr0);
        const __m512d _x1_sr0 = _mm512_permutex2var_pd(_t1_sr0, _zs_tlo, _t3_sr0);
        const __m512d _x2_sr0 = _mm512_permutex2var_pd(_t0_sr0, _zs_thi, _t2_sr0);
        const __m512d _x3_sr0 = _mm512_permutex2var_pd(_t1_sr0, _zs_thi, _t3_sr0);
        const __m512d _x4_sr0 = _mm512_permutex2var_pd(_t4_sr0, _zs_tlo, _t6_sr0);
        const __m512d _x5_sr0 = _mm512_permutex2var_pd(_t5_sr0, _zs_tlo, _t7_sr0);
        const __m512d _x6_sr0 = _mm512_permutex2var_pd(_t4_sr0, _zs_thi, _t6_sr0);
        const __m512d _x7_sr0 = _mm512_permutex2var_pd(_t5_sr0, _zs_thi, _t7_sr0);
        const __m512d _cr0_0 = _mm512_shuffle_f64x2(_x0_sr0, _x4_sr0, 0x44);
        const __m512d _cr0_1 = _mm512_shuffle_f64x2(_x1_sr0, _x5_sr0, 0x44);
        const __m512d _cr0_2 = _mm512_shuffle_f64x2(_x2_sr0, _x6_sr0, 0x44);
        const __m512d _cr0_3 = _mm512_shuffle_f64x2(_x3_sr0, _x7_sr0, 0x44);
        const __m512d _cr0_4 = _mm512_shuffle_f64x2(_x0_sr0, _x4_sr0, 0xEE);
        const __m512d _cr0_5 = _mm512_shuffle_f64x2(_x1_sr0, _x5_sr0, 0xEE);
        const __m512d _cr0_6 = _mm512_shuffle_f64x2(_x2_sr0, _x6_sr0, 0xEE);
        const __m512d _cr0_7 = _mm512_shuffle_f64x2(_x3_sr0, _x7_sr0, 0xEE);
        const __m512d _t0_si0 = _mm512_unpacklo_pd(t101, t109);
        const __m512d _t1_si0 = _mm512_unpackhi_pd(t101, t109);
        const __m512d _t2_si0 = _mm512_unpacklo_pd(t97, t107);
        const __m512d _t3_si0 = _mm512_unpackhi_pd(t97, t107);
        const __m512d _t4_si0 = _mm512_unpacklo_pd(t93, t105);
        const __m512d _t5_si0 = _mm512_unpackhi_pd(t93, t105);
        const __m512d _t6_si0 = _mm512_unpacklo_pd(t73, t103);
        const __m512d _t7_si0 = _mm512_unpackhi_pd(t73, t103);
        const __m512d _x0_si0 = _mm512_permutex2var_pd(_t0_si0, _zs_tlo, _t2_si0);
        const __m512d _x1_si0 = _mm512_permutex2var_pd(_t1_si0, _zs_tlo, _t3_si0);
        const __m512d _x2_si0 = _mm512_permutex2var_pd(_t0_si0, _zs_thi, _t2_si0);
        const __m512d _x3_si0 = _mm512_permutex2var_pd(_t1_si0, _zs_thi, _t3_si0);
        const __m512d _x4_si0 = _mm512_permutex2var_pd(_t4_si0, _zs_tlo, _t6_si0);
        const __m512d _x5_si0 = _mm512_permutex2var_pd(_t5_si0, _zs_tlo, _t7_si0);
        const __m512d _x6_si0 = _mm512_permutex2var_pd(_t4_si0, _zs_thi, _t6_si0);
        const __m512d _x7_si0 = _mm512_permutex2var_pd(_t5_si0, _zs_thi, _t7_si0);
        const __m512d _ci0_0 = _mm512_shuffle_f64x2(_x0_si0, _x4_si0, 0x44);
        const __m512d _ci0_1 = _mm512_shuffle_f64x2(_x1_si0, _x5_si0, 0x44);
        const __m512d _ci0_2 = _mm512_shuffle_f64x2(_x2_si0, _x6_si0, 0x44);
        const __m512d _ci0_3 = _mm512_shuffle_f64x2(_x3_si0, _x7_si0, 0x44);
        const __m512d _ci0_4 = _mm512_shuffle_f64x2(_x0_si0, _x4_si0, 0xEE);
        const __m512d _ci0_5 = _mm512_shuffle_f64x2(_x1_si0, _x5_si0, 0xEE);
        const __m512d _ci0_6 = _mm512_shuffle_f64x2(_x2_si0, _x6_si0, 0xEE);
        const __m512d _ci0_7 = _mm512_shuffle_f64x2(_x3_si0, _x7_si0, 0xEE);
        _mm512_storeu_pd(&zout[_rbi_0], _cr0_0);
        _mm512_storeu_pd(&zout[_rbi_0 + 8], _ci0_0);
        _mm512_storeu_pd(&zout[_rbi_1], _cr0_1);
        _mm512_storeu_pd(&zout[_rbi_1 + 8], _ci0_1);
        _mm512_storeu_pd(&zout[_rbi_2], _cr0_2);
        _mm512_storeu_pd(&zout[_rbi_2 + 8], _ci0_2);
        _mm512_storeu_pd(&zout[_rbi_3], _cr0_3);
        _mm512_storeu_pd(&zout[_rbi_3 + 8], _ci0_3);
        _mm512_storeu_pd(&zout[_rbi_4], _cr0_4);
        _mm512_storeu_pd(&zout[_rbi_4 + 8], _ci0_4);
        _mm512_storeu_pd(&zout[_rbi_5], _cr0_5);
        _mm512_storeu_pd(&zout[_rbi_5 + 8], _ci0_5);
        _mm512_storeu_pd(&zout[_rbi_6], _cr0_6);
        _mm512_storeu_pd(&zout[_rbi_6 + 8], _ci0_6);
        _mm512_storeu_pd(&zout[_rbi_7], _cr0_7);
        _mm512_storeu_pd(&zout[_rbi_7 + 8], _ci0_7);
    }
    if (k < count) {   /* THE COLUMN TAIL: 1..7 leftover columns, k-masked */
        const size_t _rem = count - k;
        const __mmask8 _tm = (__mmask8)((1u << (unsigned)_rem) - 1u);
        /* zturn-ts split-plane load edge */
        const __m512d lane_re_0 = _mm512_maskz_loadu_pd(_tm, &in_re[(size_t)k]);
        const __m512d lane_im_0 = _mm512_maskz_loadu_pd(_tm, &in_im[(size_t)k]);
        const __m512d lane_re_1 = _mm512_maskz_loadu_pd(_tm, &in_re[(size_t)1*Ls + k]);
        const __m512d lane_im_1 = _mm512_maskz_loadu_pd(_tm, &in_im[(size_t)1*Ls + k]);
        const __m512d lane_re_2 = _mm512_maskz_loadu_pd(_tm, &in_re[(size_t)2*Ls + k]);
        const __m512d lane_im_2 = _mm512_maskz_loadu_pd(_tm, &in_im[(size_t)2*Ls + k]);
        const __m512d lane_re_3 = _mm512_maskz_loadu_pd(_tm, &in_re[(size_t)3*Ls + k]);
        const __m512d lane_im_3 = _mm512_maskz_loadu_pd(_tm, &in_im[(size_t)3*Ls + k]);
        const __m512d lane_re_4 = _mm512_maskz_loadu_pd(_tm, &in_re[(size_t)4*Ls + k]);
        const __m512d lane_im_4 = _mm512_maskz_loadu_pd(_tm, &in_im[(size_t)4*Ls + k]);
        const __m512d lane_re_5 = _mm512_maskz_loadu_pd(_tm, &in_re[(size_t)5*Ls + k]);
        const __m512d lane_im_5 = _mm512_maskz_loadu_pd(_tm, &in_im[(size_t)5*Ls + k]);
        const __m512d lane_re_6 = _mm512_maskz_loadu_pd(_tm, &in_re[(size_t)6*Ls + k]);
        const __m512d lane_im_6 = _mm512_maskz_loadu_pd(_tm, &in_im[(size_t)6*Ls + k]);
        const __m512d lane_re_7 = _mm512_maskz_loadu_pd(_tm, &in_re[(size_t)7*Ls + k]);
        const __m512d lane_im_7 = _mm512_maskz_loadu_pd(_tm, &in_im[(size_t)7*Ls + k]);
        /* zturn-ts block-run store edge (TR4 per plane through rb[]) */
        const size_t _rbi_0 = _rem > 0 ? (size_t)16 * rb[k + 0] : 0;
        const size_t _rbi_1 = _rem > 1 ? (size_t)16 * rb[k + 1] : 0;
        const size_t _rbi_2 = _rem > 2 ? (size_t)16 * rb[k + 2] : 0;
        const size_t _rbi_3 = _rem > 3 ? (size_t)16 * rb[k + 3] : 0;
        const size_t _rbi_4 = _rem > 4 ? (size_t)16 * rb[k + 4] : 0;
        const size_t _rbi_5 = _rem > 5 ? (size_t)16 * rb[k + 5] : 0;
        const size_t _rbi_6 = _rem > 6 ? (size_t)16 * rb[k + 6] : 0;
        const size_t _rbi_7 = _rem > 7 ? (size_t)16 * rb[k + 7] : 0;
        /* SU-scheduled body (pipeline) */
        const __m512d t25 = _mm512_set1_pd(0.70710678118654757);
        const __m512d t0 = lane_re_7;
        const __m512d t2 = lane_im_7;
        const __m512d t5 = lane_re_3;
        const __m512d t10 = _mm512_sub_pd(t5, t0);
        const __m512d t55 = _mm512_add_pd(t0, t5);
        const __m512d t6 = lane_im_3;
        const __m512d t8 = _mm512_sub_pd(t6, t2);
        const __m512d t54 = _mm512_add_pd(t2, t6);
        const __m512d t13 = lane_re_5;
        const __m512d t14 = lane_im_5;
        const __m512d t16 = lane_re_1;
        const __m512d t20 = _mm512_sub_pd(t16, t13);
        const __m512d t22 = _mm512_add_pd(t8, t20);
        const __m512d t58 = _mm512_add_pd(t13, t16);
        const __m512d t75 = _mm512_sub_pd(t20, t8);
        const __m512d t61 = _mm512_sub_pd(t58, t55);
        const __m512d t87 = _mm512_add_pd(t55, t58);
        const __m512d t17 = lane_im_1;
        const __m512d t18 = _mm512_sub_pd(t17, t14);
        const __m512d t57 = _mm512_add_pd(t14, t17);
        const __m512d t21 = _mm512_sub_pd(t18, t10);
        const __m512d t74 = _mm512_add_pd(t10, t18);
        const __m512d t59 = _mm512_sub_pd(t57, t54);
        const __m512d t86 = _mm512_add_pd(t54, t57);
        const __m512d t24 = _mm512_sub_pd(_mm512_xor_pd(t22, _mm512_set1_pd(-0.0)), t21);
        const __m512d t28 = _mm512_sub_pd(t22, t21);
        const __m512d t76 = _mm512_sub_pd(t75, t74);
        const __m512d t78 = _mm512_add_pd(t74, t75);
        const __m512d t31 = lane_re_6;
        const __m512d t32 = lane_im_6;
        const __m512d t34 = lane_re_2;
        const __m512d t38 = _mm512_sub_pd(t34, t31);
        const __m512d t64 = _mm512_add_pd(t31, t34);
        const __m512d t35 = lane_im_2;
        const __m512d t36 = _mm512_sub_pd(t35, t32);
        const __m512d t63 = _mm512_add_pd(t32, t35);
        const __m512d t41 = lane_re_4;
        const __m512d t42 = lane_im_4;
        const __m512d t44 = lane_re_0;
        const __m512d t48 = _mm512_sub_pd(t44, t41);
        const __m512d t67 = _mm512_add_pd(t41, t44);
        const __m512d t50 = _mm512_add_pd(t36, t48);
        const __m512d t102 = _mm512_fnmadd_pd(t24, t25, t50);
        const __m512d t106 = _mm512_fmadd_pd(t24, t25, t50);
        const __m512d t70 = _mm512_sub_pd(t67, t64);
        const __m512d t71 = _mm512_add_pd(t59, t70);
        const __m512d t96 = _mm512_sub_pd(t70, t59);
        const __m512d t82 = _mm512_sub_pd(t48, t36);
        const __m512d t104 = _mm512_fnmadd_pd(t25, t76, t82);
        const __m512d t108 = _mm512_fmadd_pd(t25, t76, t82);
        const __m512d t90 = _mm512_add_pd(t64, t67);
        const __m512d t91 = _mm512_sub_pd(t90, t87);
        const __m512d t100 = _mm512_add_pd(t87, t90);
        const __m512d t45 = lane_im_0;
        const __m512d t46 = _mm512_sub_pd(t45, t42);
        const __m512d t66 = _mm512_add_pd(t42, t45);
        const __m512d t49 = _mm512_sub_pd(t46, t38);
        const __m512d t103 = _mm512_fnmadd_pd(t25, t28, t49);
        const __m512d t107 = _mm512_fmadd_pd(t25, t28, t49);
        const __m512d t68 = _mm512_sub_pd(t66, t63);
        const __m512d t73 = _mm512_sub_pd(t68, t61);
        const __m512d t97 = _mm512_add_pd(t61, t68);
        const __m512d t81 = _mm512_add_pd(t38, t46);
        const __m512d t105 = _mm512_fnmadd_pd(t25, t78, t81);
        const __m512d t109 = _mm512_fmadd_pd(t25, t78, t81);
        const __m512d t89 = _mm512_add_pd(t63, t66);
        const __m512d t93 = _mm512_sub_pd(t89, t86);
        const __m512d t101 = _mm512_add_pd(t86, t89);
        const __m512d _t0_sr0 = _mm512_unpacklo_pd(t100, t108);
        const __m512d _t1_sr0 = _mm512_unpackhi_pd(t100, t108);
        const __m512d _t2_sr0 = _mm512_unpacklo_pd(t96, t106);
        const __m512d _t3_sr0 = _mm512_unpackhi_pd(t96, t106);
        const __m512d _t4_sr0 = _mm512_unpacklo_pd(t91, t104);
        const __m512d _t5_sr0 = _mm512_unpackhi_pd(t91, t104);
        const __m512d _t6_sr0 = _mm512_unpacklo_pd(t71, t102);
        const __m512d _t7_sr0 = _mm512_unpackhi_pd(t71, t102);
        const __m512d _x0_sr0 = _mm512_permutex2var_pd(_t0_sr0, _zs_tlo, _t2_sr0);
        const __m512d _x1_sr0 = _mm512_permutex2var_pd(_t1_sr0, _zs_tlo, _t3_sr0);
        const __m512d _x2_sr0 = _mm512_permutex2var_pd(_t0_sr0, _zs_thi, _t2_sr0);
        const __m512d _x3_sr0 = _mm512_permutex2var_pd(_t1_sr0, _zs_thi, _t3_sr0);
        const __m512d _x4_sr0 = _mm512_permutex2var_pd(_t4_sr0, _zs_tlo, _t6_sr0);
        const __m512d _x5_sr0 = _mm512_permutex2var_pd(_t5_sr0, _zs_tlo, _t7_sr0);
        const __m512d _x6_sr0 = _mm512_permutex2var_pd(_t4_sr0, _zs_thi, _t6_sr0);
        const __m512d _x7_sr0 = _mm512_permutex2var_pd(_t5_sr0, _zs_thi, _t7_sr0);
        const __m512d _cr0_0 = _mm512_shuffle_f64x2(_x0_sr0, _x4_sr0, 0x44);
        const __m512d _cr0_1 = _mm512_shuffle_f64x2(_x1_sr0, _x5_sr0, 0x44);
        const __m512d _cr0_2 = _mm512_shuffle_f64x2(_x2_sr0, _x6_sr0, 0x44);
        const __m512d _cr0_3 = _mm512_shuffle_f64x2(_x3_sr0, _x7_sr0, 0x44);
        const __m512d _cr0_4 = _mm512_shuffle_f64x2(_x0_sr0, _x4_sr0, 0xEE);
        const __m512d _cr0_5 = _mm512_shuffle_f64x2(_x1_sr0, _x5_sr0, 0xEE);
        const __m512d _cr0_6 = _mm512_shuffle_f64x2(_x2_sr0, _x6_sr0, 0xEE);
        const __m512d _cr0_7 = _mm512_shuffle_f64x2(_x3_sr0, _x7_sr0, 0xEE);
        const __m512d _t0_si0 = _mm512_unpacklo_pd(t101, t109);
        const __m512d _t1_si0 = _mm512_unpackhi_pd(t101, t109);
        const __m512d _t2_si0 = _mm512_unpacklo_pd(t97, t107);
        const __m512d _t3_si0 = _mm512_unpackhi_pd(t97, t107);
        const __m512d _t4_si0 = _mm512_unpacklo_pd(t93, t105);
        const __m512d _t5_si0 = _mm512_unpackhi_pd(t93, t105);
        const __m512d _t6_si0 = _mm512_unpacklo_pd(t73, t103);
        const __m512d _t7_si0 = _mm512_unpackhi_pd(t73, t103);
        const __m512d _x0_si0 = _mm512_permutex2var_pd(_t0_si0, _zs_tlo, _t2_si0);
        const __m512d _x1_si0 = _mm512_permutex2var_pd(_t1_si0, _zs_tlo, _t3_si0);
        const __m512d _x2_si0 = _mm512_permutex2var_pd(_t0_si0, _zs_thi, _t2_si0);
        const __m512d _x3_si0 = _mm512_permutex2var_pd(_t1_si0, _zs_thi, _t3_si0);
        const __m512d _x4_si0 = _mm512_permutex2var_pd(_t4_si0, _zs_tlo, _t6_si0);
        const __m512d _x5_si0 = _mm512_permutex2var_pd(_t5_si0, _zs_tlo, _t7_si0);
        const __m512d _x6_si0 = _mm512_permutex2var_pd(_t4_si0, _zs_thi, _t6_si0);
        const __m512d _x7_si0 = _mm512_permutex2var_pd(_t5_si0, _zs_thi, _t7_si0);
        const __m512d _ci0_0 = _mm512_shuffle_f64x2(_x0_si0, _x4_si0, 0x44);
        const __m512d _ci0_1 = _mm512_shuffle_f64x2(_x1_si0, _x5_si0, 0x44);
        const __m512d _ci0_2 = _mm512_shuffle_f64x2(_x2_si0, _x6_si0, 0x44);
        const __m512d _ci0_3 = _mm512_shuffle_f64x2(_x3_si0, _x7_si0, 0x44);
        const __m512d _ci0_4 = _mm512_shuffle_f64x2(_x0_si0, _x4_si0, 0xEE);
        const __m512d _ci0_5 = _mm512_shuffle_f64x2(_x1_si0, _x5_si0, 0xEE);
        const __m512d _ci0_6 = _mm512_shuffle_f64x2(_x2_si0, _x6_si0, 0xEE);
        const __m512d _ci0_7 = _mm512_shuffle_f64x2(_x3_si0, _x7_si0, 0xEE);
        if (_rem > 0) {
        _mm512_storeu_pd(&zout[_rbi_0], _cr0_0);
        _mm512_storeu_pd(&zout[_rbi_0 + 8], _ci0_0);
        }
        if (_rem > 1) {
        _mm512_storeu_pd(&zout[_rbi_1], _cr0_1);
        _mm512_storeu_pd(&zout[_rbi_1 + 8], _ci0_1);
        }
        if (_rem > 2) {
        _mm512_storeu_pd(&zout[_rbi_2], _cr0_2);
        _mm512_storeu_pd(&zout[_rbi_2 + 8], _ci0_2);
        }
        if (_rem > 3) {
        _mm512_storeu_pd(&zout[_rbi_3], _cr0_3);
        _mm512_storeu_pd(&zout[_rbi_3 + 8], _ci0_3);
        }
        if (_rem > 4) {
        _mm512_storeu_pd(&zout[_rbi_4], _cr0_4);
        _mm512_storeu_pd(&zout[_rbi_4 + 8], _ci0_4);
        }
        if (_rem > 5) {
        _mm512_storeu_pd(&zout[_rbi_5], _cr0_5);
        _mm512_storeu_pd(&zout[_rbi_5 + 8], _ci0_5);
        }
        if (_rem > 6) {
        _mm512_storeu_pd(&zout[_rbi_6], _cr0_6);
        _mm512_storeu_pd(&zout[_rbi_6 + 8], _ci0_6);
        }
        if (_rem > 7) {
        _mm512_storeu_pd(&zout[_rbi_7], _cr0_7);
        _mm512_storeu_pd(&zout[_rbi_7 + 8], _ci0_7);
        }
    }
}

__attribute__((target("avx512f")))
void radix8_zts_t0tp_bwd_avx512(
    const double *in_re, const double *in_im, double *zout,
    const double *tw_re, const size_t *rb, size_t Ls, size_t Gs, size_t OLs, size_t count)
{
    (void)tw_re; (void)Gs; (void)OLs;
    _ztst0tp8b_body(in_re, in_im, zout, rb, Ls, count);
}
