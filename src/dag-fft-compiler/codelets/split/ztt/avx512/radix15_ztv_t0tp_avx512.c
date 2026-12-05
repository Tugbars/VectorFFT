/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix15_ztv_t0tp_fwd_avx512 - the first stage of ZTURN-T, of radix 15: a 15-point forward DFT
 * without twiddles, into runs of the work plane.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns c: the forward DFT of the 15 legs of the column, which stand Ls =
 *   N / 15 apart in the caller's input. The 15 outputs of a column are stored as one contiguous
 *   run of the work plane, at the position 15*rb[c] in complex elements: rb is a table with one
 *   size_t for each column. From here on every stage finds the data of a partial transform side
 *   by side, and no pass reorders. No twiddles: tw_re is not used.
 *   A kernel of the split library, for a batch of 8 transforms side by side: one vector holds one
 *   element of all the transforms, so nothing is turned and the twiddles are broadcast. An
 *   element of the caller's arrays is a number of values that the caller passes; in the work
 *   plane it is 8.
 *   count must be a multiple of 8: the loop takes 8 columns for each iteration.
 *
 * Figures, one iteration of the column loop: 8 columns
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             181: 56 add/sub, 9 mul, 116 fused multiply-add, 0 sign flips
 *   shuffles               0
 *   loads / stores         30 / 30
 *   values alive at once   50 at most, in the order written
 *   stack, GCC 16.2 -O3    13 stores, 14 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 15 --zp-tv0tp --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static __attribute__((always_inline)) inline void _ztvt0tp15f_body(
    const double *in_re, const double *in_im, double *out_re, double *out_im,
    const size_t *rb, size_t Ls, size_t ep, size_t nb, size_t gp, size_t count)
{
    const double *const in_re0 = in_re, *const in_im0 = in_im;
    double *const out_re0 = out_re, *const out_im0 = out_im;
    for (size_t k = 0; k + 1 <= count; k += 1) {
    for (size_t g = 0; g < nb; g++) {
        const double *in_re = in_re0 + g * 8, *in_im = in_im0 + g * 8;
        double *out_re = out_re0 + g * gp, *out_im = out_im0 + g * gp;
        /* zturn-ts lane-major load edge (element pitch ep) */
        const __m512d lane_re_0 = _mm512_loadu_pd(&in_re[ep*(size_t)k]);
        const __m512d lane_im_0 = _mm512_loadu_pd(&in_im[ep*(size_t)k]);
        const __m512d lane_re_1 = _mm512_loadu_pd(&in_re[ep*((size_t)1*Ls + k)]);
        const __m512d lane_im_1 = _mm512_loadu_pd(&in_im[ep*((size_t)1*Ls + k)]);
        const __m512d lane_re_2 = _mm512_loadu_pd(&in_re[ep*((size_t)2*Ls + k)]);
        const __m512d lane_im_2 = _mm512_loadu_pd(&in_im[ep*((size_t)2*Ls + k)]);
        const __m512d lane_re_3 = _mm512_loadu_pd(&in_re[ep*((size_t)3*Ls + k)]);
        const __m512d lane_im_3 = _mm512_loadu_pd(&in_im[ep*((size_t)3*Ls + k)]);
        const __m512d lane_re_4 = _mm512_loadu_pd(&in_re[ep*((size_t)4*Ls + k)]);
        const __m512d lane_im_4 = _mm512_loadu_pd(&in_im[ep*((size_t)4*Ls + k)]);
        const __m512d lane_re_5 = _mm512_loadu_pd(&in_re[ep*((size_t)5*Ls + k)]);
        const __m512d lane_im_5 = _mm512_loadu_pd(&in_im[ep*((size_t)5*Ls + k)]);
        const __m512d lane_re_6 = _mm512_loadu_pd(&in_re[ep*((size_t)6*Ls + k)]);
        const __m512d lane_im_6 = _mm512_loadu_pd(&in_im[ep*((size_t)6*Ls + k)]);
        const __m512d lane_re_7 = _mm512_loadu_pd(&in_re[ep*((size_t)7*Ls + k)]);
        const __m512d lane_im_7 = _mm512_loadu_pd(&in_im[ep*((size_t)7*Ls + k)]);
        const __m512d lane_re_8 = _mm512_loadu_pd(&in_re[ep*((size_t)8*Ls + k)]);
        const __m512d lane_im_8 = _mm512_loadu_pd(&in_im[ep*((size_t)8*Ls + k)]);
        const __m512d lane_re_9 = _mm512_loadu_pd(&in_re[ep*((size_t)9*Ls + k)]);
        const __m512d lane_im_9 = _mm512_loadu_pd(&in_im[ep*((size_t)9*Ls + k)]);
        const __m512d lane_re_10 = _mm512_loadu_pd(&in_re[ep*((size_t)10*Ls + k)]);
        const __m512d lane_im_10 = _mm512_loadu_pd(&in_im[ep*((size_t)10*Ls + k)]);
        const __m512d lane_re_11 = _mm512_loadu_pd(&in_re[ep*((size_t)11*Ls + k)]);
        const __m512d lane_im_11 = _mm512_loadu_pd(&in_im[ep*((size_t)11*Ls + k)]);
        const __m512d lane_re_12 = _mm512_loadu_pd(&in_re[ep*((size_t)12*Ls + k)]);
        const __m512d lane_im_12 = _mm512_loadu_pd(&in_im[ep*((size_t)12*Ls + k)]);
        const __m512d lane_re_13 = _mm512_loadu_pd(&in_re[ep*((size_t)13*Ls + k)]);
        const __m512d lane_im_13 = _mm512_loadu_pd(&in_im[ep*((size_t)13*Ls + k)]);
        const __m512d lane_re_14 = _mm512_loadu_pd(&in_re[ep*((size_t)14*Ls + k)]);
        const __m512d lane_im_14 = _mm512_loadu_pd(&in_im[ep*((size_t)14*Ls + k)]);
        /* zturn-ts lane-batched run store (rb[]) */
        const size_t _rbi = (size_t)120 * rb[k];
        /* SU-scheduled body (pipeline) */
        const __m512d t24 = _mm512_set1_pd(0.25);
        const __m512d t6 = _mm512_set1_pd(0.6180339887498949);
        const __m512d t21 = _mm512_set1_pd(0.55901699437494745);
        const __m512d t12 = _mm512_set1_pd(0.95105651629515353);
        const __m512d t30 = _mm512_set1_pd(0.10510423526567632);
        const __m512d t73 = _mm512_set1_pd(0.21255656167002185);
        const __m512d t182 = _mm512_set1_pd(0.72654252800536112);
        const __m512d t228 = _mm512_set1_pd(0.90040404429784016);
        const __m512d t267 = _mm512_set1_pd(0.4452286853085361);
        const __m512d t1 = _mm512_set1_pd(0.9945218953682734);
        const __m512d t48 = _mm512_set1_pd(0.97814760073380569);
        const __m512d t165 = _mm512_set1_pd(0.32491969623290634);
        const __m512d t175 = _mm512_set1_pd(0.80901699437494734);
        const __m512d t225 = _mm512_set1_pd(0.74314482547739413);
        const __m512d t265 = _mm512_set1_pd(0.91354545764260087);
        const __m512d t149 = _mm512_set1_pd(0.49999999999999978);
        const __m512d t0 = _mm512_set1_pd(0.86602540378443871);
        const __m512d t3 = lane_re_10;
        const __m512d t4 = lane_re_7;
        const __m512d t37 = _mm512_add_pd(t3, t4);
        const __m512d t5 = _mm512_sub_pd(t4, t3);
        const __m512d t8 = lane_re_13;
        const __m512d t9 = lane_re_4;
        const __m512d t38 = _mm512_add_pd(t8, t9);
        const __m512d t41 = _mm512_add_pd(t37, t38);
        const __m512d t10 = _mm512_sub_pd(t9, t8);
        const __m512d t39 = _mm512_sub_pd(t38, t37);
        const __m512d t353 = _mm512_fmadd_pd(t5, t6, t10);
        const __m512d t405 = _mm512_fnmadd_pd(t6, t10, t5);
        const __m512d t14 = lane_im_10;
        const __m512d t15 = lane_im_7;
        const __m512d t16 = _mm512_add_pd(t14, t15);
        const __m512d t32 = _mm512_sub_pd(t15, t14);
        const __m512d t17 = lane_im_13;
        const __m512d t18 = lane_im_4;
        const __m512d t19 = _mm512_add_pd(t17, t18);
        const __m512d t23 = _mm512_add_pd(t16, t19);
        const __m512d t34 = _mm512_sub_pd(t18, t17);
        const __m512d t20 = _mm512_sub_pd(t19, t16);
        const __m512d t349 = _mm512_fmadd_pd(t6, t32, t34);
        const __m512d t400 = _mm512_fnmadd_pd(t6, t34, t32);
        const __m512d t26 = lane_im_1;
        const __m512d t355 = _mm512_fnmadd_pd(t23, t24, t26);
        const __m512d t528 = _mm512_fmadd_pd(t20, t21, t355);
        const __m512d t563 = _mm512_fnmadd_pd(t20, t21, t355);
        const __m512d t625 = _mm512_fnmadd_pd(t12, t353, t528);
        const __m512d t529 = _mm512_fmadd_pd(t12, t353, t528);
        const __m512d t564 = _mm512_fnmadd_pd(t12, t405, t563);
        const __m512d t596 = _mm512_fmadd_pd(t12, t405, t563);
        const __m512d t305 = _mm512_add_pd(t23, t26);
        const __m512d t43 = lane_re_1;
        const __m512d t347 = _mm512_fnmadd_pd(t24, t41, t43);
        const __m512d t525 = _mm512_fmadd_pd(t21, t39, t347);
        const __m512d t561 = _mm512_fnmadd_pd(t21, t39, t347);
        const __m512d t624 = _mm512_fmadd_pd(t12, t349, t525);
        const __m512d t526 = _mm512_fnmadd_pd(t12, t349, t525);
        const __m512d t562 = _mm512_fmadd_pd(t12, t400, t561);
        const __m512d t595 = _mm512_fnmadd_pd(t12, t400, t561);
        const __m512d t304 = _mm512_add_pd(t41, t43);
        const __m512d t565 = _mm512_fnmsub_pd(t165, t562, t564);
        const __m512d t597 = _mm512_fnmsub_pd(t228, t595, t596);
        const __m512d t672 = _mm512_fmsub_pd(t30, t526, t529);
        const __m512d t680 = _mm512_fmadd_pd(t30, t529, t526);
        const __m512d t699 = _mm512_fnmadd_pd(t165, t564, t562);
        const __m512d t717 = _mm512_fnmadd_pd(t228, t596, t595);
        const __m512d t729 = _mm512_mul_pd(t265, _mm512_fmadd_pd(t267, t625, t624));
        const __m512d t735 = _mm512_fnmadd_pd(t267, t624, t625);
        const __m512d t50 = lane_im_11;
        const __m512d t51 = lane_im_8;
        const __m512d t82 = _mm512_add_pd(t50, t51);
        const __m512d t52 = _mm512_sub_pd(t51, t50);
        const __m512d t54 = lane_im_14;
        const __m512d t55 = lane_im_5;
        const __m512d t83 = _mm512_add_pd(t54, t55);
        const __m512d t86 = _mm512_add_pd(t82, t83);
        const __m512d t56 = _mm512_sub_pd(t55, t54);
        const __m512d t84 = _mm512_sub_pd(t83, t82);
        const __m512d t361 = _mm512_fmadd_pd(t6, t52, t56);
        const __m512d t409 = _mm512_fnmadd_pd(t6, t56, t52);
        const __m512d t59 = lane_re_11;
        const __m512d t60 = lane_re_8;
        const __m512d t61 = _mm512_add_pd(t59, t60);
        const __m512d t77 = _mm512_sub_pd(t60, t59);
        const __m512d t62 = lane_re_14;
        const __m512d t63 = lane_re_5;
        const __m512d t64 = _mm512_add_pd(t62, t63);
        const __m512d t67 = _mm512_add_pd(t61, t64);
        const __m512d t79 = _mm512_sub_pd(t63, t62);
        const __m512d t65 = _mm512_sub_pd(t64, t61);
        const __m512d t364 = _mm512_fmadd_pd(t6, t77, t79);
        const __m512d t414 = _mm512_fnmadd_pd(t6, t79, t77);
        const __m512d t69 = lane_re_2;
        const __m512d t359 = _mm512_fnmadd_pd(t24, t67, t69);
        const __m512d t531 = _mm512_fmadd_pd(t21, t65, t359);
        const __m512d t566 = _mm512_fnmadd_pd(t21, t65, t359);
        const __m512d t532 = _mm512_fnmadd_pd(t12, t361, t531);
        const __m512d t567 = _mm512_fmadd_pd(t12, t409, t566);
        const __m512d t598 = _mm512_fnmadd_pd(t12, t409, t566);
        const __m512d t629 = _mm512_fmadd_pd(t12, t361, t531);
        const __m512d t306 = _mm512_add_pd(t67, t69);
        const __m512d t312 = _mm512_add_pd(t304, t306);
        const __m512d t316 = _mm512_sub_pd(t304, t306);
        const __m512d t88 = lane_im_2;
        const __m512d t366 = _mm512_fnmadd_pd(t24, t86, t88);
        const __m512d t533 = _mm512_fmadd_pd(t21, t84, t366);
        const __m512d t568 = _mm512_fnmadd_pd(t21, t84, t366);
        const __m512d t534 = _mm512_fmadd_pd(t12, t364, t533);
        const __m512d t569 = _mm512_fnmadd_pd(t12, t414, t568);
        const __m512d t600 = _mm512_fmadd_pd(t12, t414, t568);
        const __m512d t630 = _mm512_fnmadd_pd(t12, t364, t533);
        const __m512d t733 = _mm512_fnmadd_pd(t228, t630, t629);
        const __m512d t307 = _mm512_add_pd(t86, t88);
        const __m512d t631 = _mm512_fnmsub_pd(t228, t629, t630);
        const __m512d t674 = _mm512_mul_pd(t48, _mm512_fmadd_pd(t73, t534, t532));
        const __m512d t679 = _mm512_mul_pd(t48, _mm512_fnmadd_pd(t73, t532, t534));
        const __m512d t693 = _mm512_mul_pd(t175, _mm512_fnmadd_pd(t182, t569, t567));
        const __m512d t698 = _mm512_mul_pd(t175, _mm512_fmadd_pd(t182, t567, t569));
        const __m512d t711 = _mm512_mul_pd(t1, _mm512_fmsub_pd(t30, t598, t600));
        const __m512d t716 = _mm512_mul_pd(t1, _mm512_fmadd_pd(t30, t600, t598));
        const __m512d t318 = _mm512_add_pd(t305, t307);
        const __m512d t675 = _mm512_fnmsub_pd(t1, t672, t674);
        const __m512d t688 = _mm512_fnmsub_pd(t1, t680, t679);
        const __m512d t694 = _mm512_fnmsub_pd(t12, t565, t693);
        const __m512d t706 = _mm512_fnmsub_pd(t12, t699, t698);
        const __m512d t712 = _mm512_fnmsub_pd(t225, t597, t711);
        const __m512d t724 = _mm512_fnmsub_pd(t225, t717, t716);
        const __m512d t730 = _mm512_fnmadd_pd(t225, t631, t729);
        const __m512d t786 = _mm512_fmsub_pd(t265, t735, _mm512_mul_pd(t225, t733));
        const __m512d t308 = _mm512_sub_pd(t305, t307);
        const __m512d t704 = _mm512_fnmadd_pd(t12, t565, t693);
        const __m512d t722 = _mm512_fnmadd_pd(t225, t597, t711);
        const __m512d t740 = _mm512_fmadd_pd(t225, t631, t729);
        const __m512d t763 = _mm512_fnmadd_pd(t1, t680, t679);
        const __m512d t766 = _mm512_fnmadd_pd(t1, t672, t674);
        const __m512d t771 = _mm512_fnmadd_pd(t12, t699, t698);
        const __m512d t777 = _mm512_fnmadd_pd(t225, t717, t716);
        const __m512d t783 = _mm512_fmadd_pd(t225, t733, _mm512_mul_pd(t265, t735));
        const __m512d t100 = lane_re_9;
        const __m512d t101 = lane_re_6;
        const __m512d t129 = _mm512_add_pd(t100, t101);
        const __m512d t102 = _mm512_sub_pd(t101, t100);
        const __m512d t104 = lane_re_12;
        const __m512d t105 = lane_re_3;
        const __m512d t130 = _mm512_add_pd(t104, t105);
        const __m512d t133 = _mm512_add_pd(t129, t130);
        const __m512d t106 = _mm512_sub_pd(t105, t104);
        const __m512d t131 = _mm512_sub_pd(t130, t129);
        const __m512d t387 = _mm512_fmadd_pd(t6, t102, t106);
        const __m512d t436 = _mm512_fnmadd_pd(t6, t106, t102);
        const __m512d t109 = lane_im_9;
        const __m512d t110 = lane_im_6;
        const __m512d t111 = _mm512_add_pd(t109, t110);
        const __m512d t124 = _mm512_sub_pd(t110, t109);
        const __m512d t112 = lane_im_12;
        const __m512d t113 = lane_im_3;
        const __m512d t114 = _mm512_add_pd(t112, t113);
        const __m512d t117 = _mm512_add_pd(t111, t114);
        const __m512d t126 = _mm512_sub_pd(t113, t112);
        const __m512d t115 = _mm512_sub_pd(t114, t111);
        const __m512d t344 = _mm512_fmadd_pd(t6, t124, t126);
        const __m512d t396 = _mm512_fnmadd_pd(t6, t126, t124);
        const __m512d t119 = lane_im_0;
        const __m512d t389 = _mm512_fnmadd_pd(t24, t117, t119);
        const __m512d t553 = _mm512_fmadd_pd(t21, t115, t389);
        const __m512d t588 = _mm512_fnmadd_pd(t21, t115, t389);
        const __m512d t310 = _mm512_add_pd(t117, t119);
        const __m512d t341 = _mm512_add_pd(t310, t318);
        const __m512d t554 = _mm512_fmadd_pd(t12, t387, t553);
        const __m512d t755 = _mm512_add_pd(t554, t688);
        const __m512d t589 = _mm512_fnmadd_pd(t12, t436, t588);
        const __m512d t757 = _mm512_add_pd(t589, t706);
        const __m512d t618 = _mm512_fmadd_pd(t12, t436, t588);
        const __m512d t759 = _mm512_add_pd(t618, t724);
        const __m512d t647 = _mm512_fnmadd_pd(t12, t387, t553);
        const __m512d t798 = _mm512_add_pd(t647, t786);
        const __m512d t503 = _mm512_fnmadd_pd(t149, t318, t310);
        const __m512d t653 = _mm512_fmadd_pd(t0, t316, t503);
        const __m512d t663 = _mm512_fnmadd_pd(t0, t316, t503);
        const __m512d t768 = _mm512_fnmadd_pd(t149, t688, t554);
        const __m512d t800 = _mm512_fmadd_pd(t0, t766, t768);
        const __m512d t807 = _mm512_fnmadd_pd(t0, t766, t768);
        const __m512d t774 = _mm512_fnmadd_pd(t149, t706, t589);
        const __m512d t775 = _mm512_fmadd_pd(t0, t704, t774);
        const __m512d t793 = _mm512_fnmadd_pd(t0, t704, t774);
        const __m512d t780 = _mm512_fnmadd_pd(t149, t724, t618);
        const __m512d t781 = _mm512_fmadd_pd(t0, t722, t780);
        const __m512d t795 = _mm512_fnmadd_pd(t0, t722, t780);
        const __m512d t804 = _mm512_fnmadd_pd(t149, t786, t647);
        const __m512d t805 = _mm512_fmadd_pd(t0, t740, t804);
        const __m512d t811 = _mm512_fnmadd_pd(t0, t740, t804);
        const __m512d t135 = lane_re_0;
        const __m512d t342 = _mm512_fnmadd_pd(t24, t133, t135);
        const __m512d t523 = _mm512_fmadd_pd(t21, t131, t342);
        const __m512d t559 = _mm512_fnmadd_pd(t21, t131, t342);
        const __m512d t311 = _mm512_add_pd(t133, t135);
        const __m512d t340 = _mm512_add_pd(t311, t312);
        _mm512_storeu_pd(&out_re[_rbi], t340);
        _mm512_storeu_pd(&out_im[_rbi], t341);
        const __m512d t524 = _mm512_fnmadd_pd(t12, t344, t523);
        const __m512d t754 = _mm512_add_pd(t524, t675);
        _mm512_storeu_pd(&out_re[_rbi + 32], t754);
        _mm512_storeu_pd(&out_im[_rbi + 32], t755);
        const __m512d t560 = _mm512_fmadd_pd(t12, t396, t559);
        const __m512d t756 = _mm512_add_pd(t560, t694);
        _mm512_storeu_pd(&out_re[_rbi + 24], t756);
        _mm512_storeu_pd(&out_im[_rbi + 24], t757);
        const __m512d t594 = _mm512_fnmadd_pd(t12, t396, t559);
        const __m512d t758 = _mm512_add_pd(t594, t712);
        _mm512_storeu_pd(&out_re[_rbi + 16], t758);
        _mm512_storeu_pd(&out_im[_rbi + 16], t759);
        const __m512d t623 = _mm512_fmadd_pd(t12, t344, t523);
        const __m512d t760 = _mm512_add_pd(t623, t730);
        _mm512_storeu_pd(&out_re[_rbi + 8], t760);
        _mm512_storeu_pd(&out_im[_rbi + 8], t798);
        const __m512d t501 = _mm512_fnmadd_pd(t149, t312, t311);
        const __m512d t652 = _mm512_fnmadd_pd(t0, t308, t501);
        _mm512_storeu_pd(&out_re[_rbi + 80], t652);
        _mm512_storeu_pd(&out_im[_rbi + 80], t653);
        const __m512d t662 = _mm512_fmadd_pd(t0, t308, t501);
        _mm512_storeu_pd(&out_re[_rbi + 40], t662);
        _mm512_storeu_pd(&out_im[_rbi + 40], t663);
        const __m512d t762 = _mm512_fnmadd_pd(t149, t675, t524);
        const __m512d t799 = _mm512_fnmadd_pd(t0, t763, t762);
        _mm512_storeu_pd(&out_re[_rbi + 112], t799);
        _mm512_storeu_pd(&out_im[_rbi + 112], t800);
        const __m512d t806 = _mm512_fmadd_pd(t0, t763, t762);
        _mm512_storeu_pd(&out_re[_rbi + 72], t806);
        _mm512_storeu_pd(&out_im[_rbi + 72], t807);
        const __m512d t770 = _mm512_fnmadd_pd(t149, t694, t560);
        const __m512d t801 = _mm512_fnmadd_pd(t0, t771, t770);
        _mm512_storeu_pd(&out_re[_rbi + 104], t801);
        _mm512_storeu_pd(&out_im[_rbi + 104], t775);
        const __m512d t808 = _mm512_fmadd_pd(t0, t771, t770);
        _mm512_storeu_pd(&out_re[_rbi + 64], t808);
        _mm512_storeu_pd(&out_im[_rbi + 64], t793);
        const __m512d t776 = _mm512_fnmadd_pd(t149, t712, t594);
        const __m512d t802 = _mm512_fnmadd_pd(t0, t777, t776);
        _mm512_storeu_pd(&out_re[_rbi + 96], t802);
        _mm512_storeu_pd(&out_im[_rbi + 96], t781);
        const __m512d t809 = _mm512_fmadd_pd(t0, t777, t776);
        _mm512_storeu_pd(&out_re[_rbi + 56], t809);
        _mm512_storeu_pd(&out_im[_rbi + 56], t795);
        const __m512d t782 = _mm512_fnmadd_pd(t149, t730, t623);
        const __m512d t803 = _mm512_fnmadd_pd(t0, t783, t782);
        _mm512_storeu_pd(&out_re[_rbi + 88], t803);
        _mm512_storeu_pd(&out_im[_rbi + 88], t805);
        const __m512d t810 = _mm512_fmadd_pd(t0, t783, t782);
        _mm512_storeu_pd(&out_re[_rbi + 48], t810);
        _mm512_storeu_pd(&out_im[_rbi + 48], t811);
    }
    }
}

__attribute__((target("avx512f")))
void radix15_ztv_t0tp_fwd_avx512(
    const double *in_re, const double *in_im, double *out_re, double *out_im,
    const double *tw_re, const size_t *rb, size_t Ls, size_t Gs, size_t OLs, size_t count, size_t ep, size_t nb, size_t gp)
{
    (void)tw_re; (void)Gs; (void)OLs;
    _ztvt0tp15f_body(in_re, in_im, out_re, out_im, rb, Ls, ep, nb, gp, count);
}
