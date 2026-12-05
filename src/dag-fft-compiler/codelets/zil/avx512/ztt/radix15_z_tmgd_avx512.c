/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix15_z_tmgd_fwd_avx512 - a middle stage of the plain schedule of ZTURN-T, of radix 15:
 * combines 15 adjacent runs of the work plane into one, in place.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   The plane holds runs of Ls complex elements side by side. One call runs Gs groups: in each,
 *   15 adjacent runs become one run of 15 x Ls elements, in place. For each of the `count`
 *   columns of a run, the forward DFT of the 15 legs is taken, and then output p, for p = 1..14,
 *   is multiplied by its twiddle.
 *   tw_re is one stream for the stage: for each group of 8 columns, 14 records of 8 cosines and
 *   then 8 sines. The twiddle varies along a run and is the same in every group, so the stream
 *   starts again for each group. tw_im is not used.
 *   A kernel of the interleaved library: the caller's data is interleaved complex, and the work
 *   plane of ZTURN-T is in blocks of 8 real parts and then 8 imaginary parts.
 *   count must be a multiple of 8: the loop takes 8 columns for each iteration.
 *
 * Figures, one iteration of the column loop: 8 columns
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             236: 56 add/sub, 36 mul, 144 fused multiply-add, 0 sign flips
 *   shuffles               0
 *   loads / stores         58 / 30
 *   values alive at once   50 at most, in the order written
 *   stack, GCC 16.2 -O3    9 stores, 12 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 15 --zp-tmgd --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static __attribute__((always_inline)) inline void _ztmgd15f_body(
    const double * zin, double * zout,
    const double *tw_re, size_t Ls, size_t count)
{
    for (size_t k = 0; k + 8 <= count; k += 8) {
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
        const __m512d lane_re_8 = _mm512_loadu_pd(&zin[2*((size_t)8*Ls + k)]);
        const __m512d lane_im_8 = _mm512_loadu_pd(&zin[2*((size_t)8*Ls + k) + 8]);
        const __m512d lane_re_9 = _mm512_loadu_pd(&zin[2*((size_t)9*Ls + k)]);
        const __m512d lane_im_9 = _mm512_loadu_pd(&zin[2*((size_t)9*Ls + k) + 8]);
        const __m512d lane_re_10 = _mm512_loadu_pd(&zin[2*((size_t)10*Ls + k)]);
        const __m512d lane_im_10 = _mm512_loadu_pd(&zin[2*((size_t)10*Ls + k) + 8]);
        const __m512d lane_re_11 = _mm512_loadu_pd(&zin[2*((size_t)11*Ls + k)]);
        const __m512d lane_im_11 = _mm512_loadu_pd(&zin[2*((size_t)11*Ls + k) + 8]);
        const __m512d lane_re_12 = _mm512_loadu_pd(&zin[2*((size_t)12*Ls + k)]);
        const __m512d lane_im_12 = _mm512_loadu_pd(&zin[2*((size_t)12*Ls + k) + 8]);
        const __m512d lane_re_13 = _mm512_loadu_pd(&zin[2*((size_t)13*Ls + k)]);
        const __m512d lane_im_13 = _mm512_loadu_pd(&zin[2*((size_t)13*Ls + k) + 8]);
        const __m512d lane_re_14 = _mm512_loadu_pd(&zin[2*((size_t)14*Ls + k)]);
        const __m512d lane_im_14 = _mm512_loadu_pd(&zin[2*((size_t)14*Ls + k) + 8]);
        /* SU-scheduled body (pipeline) */
        const __m512d t71 = _mm512_set1_pd(0.25);
        const __m512d t62 = _mm512_set1_pd(0.6180339887498949);
        const __m512d t69 = _mm512_set1_pd(0.55901699437494745);
        const __m512d t66 = _mm512_set1_pd(0.95105651629515353);
        const __m512d t76 = _mm512_set1_pd(0.4452286853085361);
        const __m512d t116 = _mm512_set1_pd(0.90040404429784016);
        const __m512d t188 = _mm512_set1_pd(0.10510423526567632);
        const __m512d t233 = _mm512_set1_pd(0.72654252800536112);
        const __m512d t267 = _mm512_set1_pd(0.21255656167002185);
        const __m512d t60 = _mm512_set1_pd(0.91354545764260087);
        const __m512d t92 = _mm512_set1_pd(0.74314482547739413);
        const __m512d t176 = _mm512_set1_pd(0.9945218953682734);
        const __m512d t225 = _mm512_set1_pd(0.32491969623290634);
        const __m512d t230 = _mm512_set1_pd(0.80901699437494734);
        const __m512d t264 = _mm512_set1_pd(0.97814760073380569);
        const __m512d t299 = _mm512_set1_pd(0.49999999999999978);
        const __m512d t296 = _mm512_set1_pd(0.86602540378443871);
        const __m512d t1 = lane_im_10;
        const __m512d t2 = lane_im_7;
        const __m512d t3 = _mm512_add_pd(t1, t2);
        const __m512d t80 = _mm512_sub_pd(t2, t1);
        const __m512d t4 = lane_im_13;
        const __m512d t5 = lane_im_4;
        const __m512d t6 = _mm512_add_pd(t4, t5);
        const __m512d t7 = _mm512_add_pd(t3, t6);
        const __m512d t82 = _mm512_sub_pd(t5, t4);
        const __m512d t68 = _mm512_sub_pd(t6, t3);
        const __m512d t404 = _mm512_fmadd_pd(t62, t80, t82);
        const __m512d t446 = _mm512_fnmadd_pd(t62, t82, t80);
        const __m512d t8 = lane_im_1;
        const __m512d t398 = _mm512_fnmadd_pd(t7, t71, t8);
        const __m512d t607 = _mm512_fmadd_pd(t68, t69, t398);
        const __m512d t638 = _mm512_fnmadd_pd(t68, t69, t398);
        const __m512d t9 = _mm512_add_pd(t7, t8);
        const __m512d t11 = lane_re_10;
        const __m512d t12 = lane_re_7;
        const __m512d t13 = _mm512_add_pd(t11, t12);
        const __m512d t61 = _mm512_sub_pd(t12, t11);
        const __m512d t14 = lane_re_13;
        const __m512d t15 = lane_re_4;
        const __m512d t16 = _mm512_add_pd(t14, t15);
        const __m512d t17 = _mm512_add_pd(t13, t16);
        const __m512d t64 = _mm512_sub_pd(t15, t14);
        const __m512d t85 = _mm512_sub_pd(t16, t13);
        const __m512d t400 = _mm512_fmadd_pd(t61, t62, t64);
        const __m512d t449 = _mm512_fnmadd_pd(t62, t64, t61);
        const __m512d t608 = _mm512_fnmadd_pd(t66, t400, t607);
        const __m512d t639 = _mm512_fmadd_pd(t66, t449, t638);
        const __m512d t664 = _mm512_fnmadd_pd(t66, t449, t638);
        const __m512d t686 = _mm512_fmadd_pd(t66, t400, t607);
        const __m512d t18 = lane_re_1;
        const __m512d t406 = _mm512_fnmadd_pd(t17, t71, t18);
        const __m512d t610 = _mm512_fmadd_pd(t69, t85, t406);
        const __m512d t611 = _mm512_fmadd_pd(t66, t404, t610);
        const __m512d t636 = _mm512_fnmadd_pd(t69, t85, t406);
        const __m512d t637 = _mm512_fnmadd_pd(t66, t446, t636);
        const __m512d t663 = _mm512_fmadd_pd(t66, t446, t636);
        const __m512d t684 = _mm512_fnmadd_pd(t66, t404, t610);
        const __m512d t19 = _mm512_add_pd(t17, t18);
        const __m512d t640 = _mm512_fnmsub_pd(t116, t637, t639);
        const __m512d t665 = _mm512_fnmsub_pd(t663, t225, t664);
        const __m512d t785 = _mm512_mul_pd(t60, _mm512_fmadd_pd(t76, t608, t611));
        const __m512d t788 = _mm512_fnmadd_pd(t76, t611, t608);
        const __m512d t800 = _mm512_fnmadd_pd(t116, t639, t637);
        const __m512d t811 = _mm512_fnmadd_pd(t225, t664, t663);
        const __m512d t818 = _mm512_fmsub_pd(t188, t684, t686);
        const __m512d t823 = _mm512_fmadd_pd(t188, t686, t684);
        const __m512d t20 = lane_im_11;
        const __m512d t21 = lane_im_8;
        const __m512d t22 = _mm512_add_pd(t20, t21);
        const __m512d t105 = _mm512_sub_pd(t21, t20);
        const __m512d t23 = lane_im_14;
        const __m512d t24 = lane_im_5;
        const __m512d t25 = _mm512_add_pd(t23, t24);
        const __m512d t26 = _mm512_add_pd(t22, t25);
        const __m512d t107 = _mm512_sub_pd(t24, t23);
        const __m512d t99 = _mm512_sub_pd(t25, t22);
        const __m512d t411 = _mm512_fmadd_pd(t62, t105, t107);
        const __m512d t455 = _mm512_fnmadd_pd(t62, t107, t105);
        const __m512d t27 = lane_im_2;
        const __m512d t416 = _mm512_fnmadd_pd(t26, t71, t27);
        const __m512d t616 = _mm512_fmadd_pd(t69, t99, t416);
        const __m512d t644 = _mm512_fnmadd_pd(t69, t99, t416);
        const __m512d t28 = _mm512_add_pd(t26, t27);
        const __m512d t58 = _mm512_add_pd(t9, t28);
        const __m512d t297 = _mm512_sub_pd(t9, t28);
        const __m512d t29 = lane_re_11;
        const __m512d t30 = lane_re_8;
        const __m512d t31 = _mm512_add_pd(t29, t30);
        const __m512d t94 = _mm512_sub_pd(t30, t29);
        const __m512d t32 = lane_re_14;
        const __m512d t33 = lane_re_5;
        const __m512d t34 = _mm512_add_pd(t32, t33);
        const __m512d t35 = _mm512_add_pd(t31, t34);
        const __m512d t96 = _mm512_sub_pd(t33, t32);
        const __m512d t110 = _mm512_sub_pd(t34, t31);
        const __m512d t418 = _mm512_fmadd_pd(t62, t94, t96);
        const __m512d t459 = _mm512_fnmadd_pd(t62, t96, t94);
        const __m512d t617 = _mm512_fnmadd_pd(t66, t418, t616);
        const __m512d t645 = _mm512_fmadd_pd(t66, t459, t644);
        const __m512d t667 = _mm512_fnmadd_pd(t66, t459, t644);
        const __m512d t688 = _mm512_fmadd_pd(t66, t418, t616);
        const __m512d t36 = lane_re_2;
        const __m512d t413 = _mm512_fnmadd_pd(t35, t71, t36);
        const __m512d t614 = _mm512_fmadd_pd(t69, t110, t413);
        const __m512d t641 = _mm512_fnmadd_pd(t69, t110, t413);
        const __m512d t615 = _mm512_fmadd_pd(t66, t411, t614);
        const __m512d t642 = _mm512_fnmadd_pd(t66, t455, t641);
        const __m512d t666 = _mm512_fmadd_pd(t66, t455, t641);
        const __m512d t690 = _mm512_fnmadd_pd(t66, t411, t614);
        const __m512d t37 = _mm512_add_pd(t35, t36);
        const __m512d t618 = _mm512_fnmsub_pd(t615, t116, t617);
        const __m512d t791 = _mm512_mul_pd(t92, _mm512_fnmadd_pd(t116, t617, t615));
        const __m512d t797 = _mm512_mul_pd(t176, _mm512_fmsub_pd(t188, t642, t645));
        const __m512d t802 = _mm512_mul_pd(t176, _mm512_fmadd_pd(t188, t645, t642));
        const __m512d t808 = _mm512_mul_pd(t230, _mm512_fnmadd_pd(t233, t667, t666));
        const __m512d t813 = _mm512_mul_pd(t230, _mm512_fmadd_pd(t233, t666, t667));
        const __m512d t820 = _mm512_mul_pd(t264, _mm512_fmadd_pd(t267, t688, t690));
        const __m512d t825 = _mm512_mul_pd(t264, _mm512_fnmadd_pd(t267, t690, t688));
        const __m512d t38 = _mm512_add_pd(t19, t37);
        const __m512d t786 = _mm512_fnmadd_pd(t92, t618, t785);
        const __m512d t798 = _mm512_fnmsub_pd(t92, t640, t797);
        const __m512d t803 = _mm512_fnmsub_pd(t92, t800, t802);
        const __m512d t809 = _mm512_fnmsub_pd(t66, t665, t808);
        const __m512d t814 = _mm512_fnmsub_pd(t66, t811, t813);
        const __m512d t821 = _mm512_fnmsub_pd(t176, t818, t820);
        const __m512d t826 = _mm512_fnmsub_pd(t176, t823, t825);
        const __m512d t898 = _mm512_fmsub_pd(t60, t788, t791);
        const __m512d t304 = _mm512_sub_pd(t19, t37);
        const __m512d t837 = _mm512_fmadd_pd(t92, t618, t785);
        const __m512d t850 = _mm512_fnmadd_pd(t92, t640, t797);
        const __m512d t863 = _mm512_fnmadd_pd(t66, t665, t808);
        const __m512d t902 = _mm512_fmadd_pd(t60, t788, t791);
        const __m512d t911 = _mm512_fnmadd_pd(t92, t800, t802);
        const __m512d t919 = _mm512_fnmadd_pd(t66, t811, t813);
        const __m512d t927 = _mm512_fnmadd_pd(t176, t823, t825);
        const __m512d t932 = _mm512_fnmadd_pd(t176, t818, t820);
        const __m512d t39 = lane_im_9;
        const __m512d t40 = lane_im_6;
        const __m512d t41 = _mm512_add_pd(t39, t40);
        const __m512d t136 = _mm512_sub_pd(t40, t39);
        const __m512d t42 = lane_im_12;
        const __m512d t43 = lane_im_3;
        const __m512d t44 = _mm512_add_pd(t42, t43);
        const __m512d t45 = _mm512_add_pd(t41, t44);
        const __m512d t138 = _mm512_sub_pd(t43, t42);
        const __m512d t130 = _mm512_sub_pd(t44, t41);
        const __m512d t424 = _mm512_fmadd_pd(t62, t136, t138);
        const __m512d t467 = _mm512_fnmadd_pd(t62, t138, t136);
        const __m512d t46 = lane_im_0;
        const __m512d t430 = _mm512_fnmadd_pd(t45, t71, t46);
        const __m512d t624 = _mm512_fmadd_pd(t69, t130, t430);
        const __m512d t652 = _mm512_fnmadd_pd(t69, t130, t430);
        const __m512d t47 = _mm512_add_pd(t45, t46);
        const __m512d t59 = _mm512_add_pd(t47, t58);
        const __m512d t529 = _mm512_fnmadd_pd(t58, t299, t47);
        const __m512d t707 = _mm512_fnmadd_pd(t296, t304, t529);
        const __m512d t765 = _mm512_fmadd_pd(t296, t304, t529);
        const __m512d t48 = lane_re_9;
        const __m512d t49 = lane_re_6;
        const __m512d t50 = _mm512_add_pd(t48, t49);
        const __m512d t125 = _mm512_sub_pd(t49, t48);
        const __m512d t51 = lane_re_12;
        const __m512d t52 = lane_re_3;
        const __m512d t53 = _mm512_add_pd(t51, t52);
        const __m512d t54 = _mm512_add_pd(t50, t53);
        const __m512d t127 = _mm512_sub_pd(t52, t51);
        const __m512d t141 = _mm512_sub_pd(t53, t50);
        const __m512d t432 = _mm512_fmadd_pd(t62, t125, t127);
        const __m512d t471 = _mm512_fnmadd_pd(t62, t127, t125);
        const __m512d t625 = _mm512_fnmadd_pd(t66, t432, t624);
        const __m512d t653 = _mm512_fmadd_pd(t66, t471, t652);
        const __m512d t674 = _mm512_fnmadd_pd(t66, t471, t652);
        const __m512d t696 = _mm512_fmadd_pd(t66, t432, t624);
        const __m512d t915 = _mm512_fnmadd_pd(t299, t803, t653);
        const __m512d t923 = _mm512_fnmadd_pd(t299, t814, t674);
        const __m512d t931 = _mm512_fnmadd_pd(t299, t826, t696);
        const __m512d t954 = _mm512_fnmadd_pd(t299, t898, t625);
        const __m512d t804 = _mm512_add_pd(t653, t803);
        const __m512d t815 = _mm512_add_pd(t674, t814);
        const __m512d t827 = _mm512_add_pd(t696, t826);
        const __m512d t899 = _mm512_add_pd(t625, t898);
        const __m512d t916 = _mm512_fnmadd_pd(t296, t850, t915);
        const __m512d t924 = _mm512_fnmadd_pd(t296, t863, t923);
        const __m512d t942 = _mm512_fmadd_pd(t296, t850, t915);
        const __m512d t946 = _mm512_fmadd_pd(t296, t863, t923);
        const __m512d t955 = _mm512_fnmadd_pd(t296, t837, t954);
        const __m512d t965 = _mm512_fnmadd_pd(t296, t932, t931);
        const __m512d t969 = _mm512_fmadd_pd(t296, t837, t954);
        const __m512d t979 = _mm512_fmadd_pd(t296, t932, t931);
        const __m512d t55 = lane_re_0;
        const __m512d t426 = _mm512_fnmadd_pd(t54, t71, t55);
        const __m512d t621 = _mm512_fmadd_pd(t69, t141, t426);
        const __m512d t649 = _mm512_fnmadd_pd(t69, t141, t426);
        const __m512d t56 = _mm512_add_pd(t54, t55);
        const __m512d t57 = _mm512_add_pd(t38, t56);
        const __m512d t622 = _mm512_fmadd_pd(t66, t424, t621);
        const __m512d t650 = _mm512_fnmadd_pd(t66, t467, t649);
        const __m512d t672 = _mm512_fmadd_pd(t66, t467, t649);
        const __m512d t694 = _mm512_fnmadd_pd(t66, t424, t621);
        const __m512d t527 = _mm512_fnmadd_pd(t38, t299, t56);
        const __m512d t904 = _mm512_fnmadd_pd(t299, t786, t622);
        const __m512d t913 = _mm512_fnmadd_pd(t299, t798, t650);
        const __m512d t921 = _mm512_fnmadd_pd(t299, t809, t672);
        const __m512d t929 = _mm512_fnmadd_pd(t299, t821, t694);
        const __m512d t706 = _mm512_fmadd_pd(t296, t297, t527);
        const __m512d t764 = _mm512_fnmadd_pd(t296, t297, t527);
        const __m512d t787 = _mm512_add_pd(t622, t786);
        const __m512d t799 = _mm512_add_pd(t650, t798);
        const __m512d t810 = _mm512_add_pd(t672, t809);
        const __m512d t822 = _mm512_add_pd(t694, t821);
        const __m512d t953 = _mm512_fmadd_pd(t296, t902, t904);
        const __m512d t958 = _mm512_fmadd_pd(t296, t911, t913);
        const __m512d t961 = _mm512_fmadd_pd(t296, t919, t921);
        const __m512d t964 = _mm512_fmadd_pd(t296, t927, t929);
        const __m512d t968 = _mm512_fnmadd_pd(t296, t902, t904);
        const __m512d t972 = _mm512_fnmadd_pd(t296, t911, t913);
        const __m512d t975 = _mm512_fnmadd_pd(t296, t919, t921);
        const __m512d t978 = _mm512_fnmadd_pd(t296, t927, t929);
        const __m512d t148 = _mm512_loadu_pd(&tw_re[28*(size_t)k + 0]);
        const __m512d t160 = _mm512_loadu_pd(&tw_re[28*(size_t)k + 8]);
        const __m512d t900 = _mm512_fnmadd_pd(t899, t160, _mm512_mul_pd(t787, t148));
        const __m512d t901 = _mm512_fmadd_pd(t787, t160, _mm512_mul_pd(t899, t148));
        const __m512d t207 = _mm512_loadu_pd(&tw_re[28*(size_t)k + 16]);
        const __m512d t219 = _mm512_loadu_pd(&tw_re[28*(size_t)k + 24]);
        const __m512d t805 = _mm512_fnmadd_pd(t804, t219, _mm512_mul_pd(t799, t207));
        const __m512d t806 = _mm512_fmadd_pd(t799, t219, _mm512_mul_pd(t804, t207));
        const __m512d t245 = _mm512_loadu_pd(&tw_re[28*(size_t)k + 32]);
        const __m512d t257 = _mm512_loadu_pd(&tw_re[28*(size_t)k + 40]);
        const __m512d t816 = _mm512_fnmadd_pd(t815, t257, _mm512_mul_pd(t810, t245));
        const __m512d t817 = _mm512_fmadd_pd(t810, t257, _mm512_mul_pd(t815, t245));
        const __m512d t281 = _mm512_loadu_pd(&tw_re[28*(size_t)k + 48]);
        const __m512d t293 = _mm512_loadu_pd(&tw_re[28*(size_t)k + 56]);
        const __m512d t828 = _mm512_fnmadd_pd(t827, t293, _mm512_mul_pd(t822, t281));
        const __m512d t829 = _mm512_fmadd_pd(t822, t293, _mm512_mul_pd(t827, t281));
        const __m512d t303 = _mm512_loadu_pd(&tw_re[28*(size_t)k + 64]);
        const __m512d t309 = _mm512_loadu_pd(&tw_re[28*(size_t)k + 72]);
        const __m512d t708 = _mm512_fnmadd_pd(t707, t309, _mm512_mul_pd(t706, t303));
        const __m512d t709 = _mm512_fmadd_pd(t706, t309, _mm512_mul_pd(t707, t303));
        const __m512d t317 = _mm512_loadu_pd(&tw_re[28*(size_t)k + 80]);
        const __m512d t323 = _mm512_loadu_pd(&tw_re[28*(size_t)k + 88]);
        const __m512d t956 = _mm512_fnmadd_pd(t955, t323, _mm512_mul_pd(t953, t317));
        const __m512d t957 = _mm512_fmadd_pd(t953, t323, _mm512_mul_pd(t955, t317));
        const __m512d t331 = _mm512_loadu_pd(&tw_re[28*(size_t)k + 96]);
        const __m512d t337 = _mm512_loadu_pd(&tw_re[28*(size_t)k + 104]);
        const __m512d t959 = _mm512_fnmadd_pd(t916, t337, _mm512_mul_pd(t958, t331));
        const __m512d t960 = _mm512_fmadd_pd(t958, t337, _mm512_mul_pd(t916, t331));
        const __m512d t345 = _mm512_loadu_pd(&tw_re[28*(size_t)k + 112]);
        const __m512d t351 = _mm512_loadu_pd(&tw_re[28*(size_t)k + 120]);
        const __m512d t962 = _mm512_fnmadd_pd(t924, t351, _mm512_mul_pd(t961, t345));
        const __m512d t963 = _mm512_fmadd_pd(t961, t351, _mm512_mul_pd(t924, t345));
        const __m512d t359 = _mm512_loadu_pd(&tw_re[28*(size_t)k + 128]);
        const __m512d t365 = _mm512_loadu_pd(&tw_re[28*(size_t)k + 136]);
        const __m512d t966 = _mm512_fnmadd_pd(t965, t365, _mm512_mul_pd(t964, t359));
        const __m512d t967 = _mm512_fmadd_pd(t964, t365, _mm512_mul_pd(t965, t359));
        const __m512d t369 = _mm512_loadu_pd(&tw_re[28*(size_t)k + 144]);
        const __m512d t371 = _mm512_loadu_pd(&tw_re[28*(size_t)k + 152]);
        const __m512d t766 = _mm512_fnmadd_pd(t765, t371, _mm512_mul_pd(t764, t369));
        const __m512d t767 = _mm512_fmadd_pd(t764, t371, _mm512_mul_pd(t765, t369));
        const __m512d t375 = _mm512_loadu_pd(&tw_re[28*(size_t)k + 160]);
        const __m512d t377 = _mm512_loadu_pd(&tw_re[28*(size_t)k + 168]);
        const __m512d t970 = _mm512_fnmadd_pd(t969, t377, _mm512_mul_pd(t968, t375));
        const __m512d t971 = _mm512_fmadd_pd(t968, t377, _mm512_mul_pd(t969, t375));
        const __m512d t381 = _mm512_loadu_pd(&tw_re[28*(size_t)k + 176]);
        const __m512d t383 = _mm512_loadu_pd(&tw_re[28*(size_t)k + 184]);
        const __m512d t973 = _mm512_fnmadd_pd(t942, t383, _mm512_mul_pd(t972, t381));
        const __m512d t974 = _mm512_fmadd_pd(t972, t383, _mm512_mul_pd(t942, t381));
        const __m512d t387 = _mm512_loadu_pd(&tw_re[28*(size_t)k + 192]);
        const __m512d t389 = _mm512_loadu_pd(&tw_re[28*(size_t)k + 200]);
        const __m512d t976 = _mm512_fnmadd_pd(t946, t389, _mm512_mul_pd(t975, t387));
        const __m512d t977 = _mm512_fmadd_pd(t975, t389, _mm512_mul_pd(t946, t387));
        const __m512d t393 = _mm512_loadu_pd(&tw_re[28*(size_t)k + 208]);
        const __m512d t395 = _mm512_loadu_pd(&tw_re[28*(size_t)k + 216]);
        const __m512d t980 = _mm512_fnmadd_pd(t979, t395, _mm512_mul_pd(t978, t393));
        const __m512d t981 = _mm512_fmadd_pd(t978, t395, _mm512_mul_pd(t979, t393));
        /* ZBlockSplit store edge */
        _mm512_storeu_pd(&zout[2*(size_t)k], t57);
        _mm512_storeu_pd(&zout[2*(size_t)k + 8], t59);
        _mm512_storeu_pd(&zout[2*((size_t)1*Ls + k)], t900);
        _mm512_storeu_pd(&zout[2*((size_t)1*Ls + k) + 8], t901);
        _mm512_storeu_pd(&zout[2*((size_t)2*Ls + k)], t805);
        _mm512_storeu_pd(&zout[2*((size_t)2*Ls + k) + 8], t806);
        _mm512_storeu_pd(&zout[2*((size_t)3*Ls + k)], t816);
        _mm512_storeu_pd(&zout[2*((size_t)3*Ls + k) + 8], t817);
        _mm512_storeu_pd(&zout[2*((size_t)4*Ls + k)], t828);
        _mm512_storeu_pd(&zout[2*((size_t)4*Ls + k) + 8], t829);
        _mm512_storeu_pd(&zout[2*((size_t)5*Ls + k)], t708);
        _mm512_storeu_pd(&zout[2*((size_t)5*Ls + k) + 8], t709);
        _mm512_storeu_pd(&zout[2*((size_t)6*Ls + k)], t956);
        _mm512_storeu_pd(&zout[2*((size_t)6*Ls + k) + 8], t957);
        _mm512_storeu_pd(&zout[2*((size_t)7*Ls + k)], t959);
        _mm512_storeu_pd(&zout[2*((size_t)7*Ls + k) + 8], t960);
        _mm512_storeu_pd(&zout[2*((size_t)8*Ls + k)], t962);
        _mm512_storeu_pd(&zout[2*((size_t)8*Ls + k) + 8], t963);
        _mm512_storeu_pd(&zout[2*((size_t)9*Ls + k)], t966);
        _mm512_storeu_pd(&zout[2*((size_t)9*Ls + k) + 8], t967);
        _mm512_storeu_pd(&zout[2*((size_t)10*Ls + k)], t766);
        _mm512_storeu_pd(&zout[2*((size_t)10*Ls + k) + 8], t767);
        _mm512_storeu_pd(&zout[2*((size_t)11*Ls + k)], t970);
        _mm512_storeu_pd(&zout[2*((size_t)11*Ls + k) + 8], t971);
        _mm512_storeu_pd(&zout[2*((size_t)12*Ls + k)], t973);
        _mm512_storeu_pd(&zout[2*((size_t)12*Ls + k) + 8], t974);
        _mm512_storeu_pd(&zout[2*((size_t)13*Ls + k)], t976);
        _mm512_storeu_pd(&zout[2*((size_t)13*Ls + k) + 8], t977);
        _mm512_storeu_pd(&zout[2*((size_t)14*Ls + k)], t980);
        _mm512_storeu_pd(&zout[2*((size_t)14*Ls + k) + 8], t981);
    }
}

__attribute__((target("avx512f")))
void radix15_z_tmgd_fwd_avx512(
    const double *            zin,
    const double *            zin_unused,
    double       *            zout,
    double       *            zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin; (void)zin_unused; (void)zout_unused; (void)tw_im;
    (void)OLs; (void)OGs;
    double *bp = zout;
    const double *twg = tw_re;
    for (size_t g = 0; g < Gs; g++) {
        _ztmgd15f_body(bp, bp, twg, Ls, count);
        bp += 2 * (size_t)15 * Ls;
        /* ZTURN-T: the cursor RESETS per group (CONTRACT.md 3) */
    }
}
