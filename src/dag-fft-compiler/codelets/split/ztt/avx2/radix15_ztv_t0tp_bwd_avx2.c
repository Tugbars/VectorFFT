/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix15_ztv_t0tp_bwd_avx2 - the first stage of ZTURN-T, of radix 15: a 15-point backward DFT
 * without twiddles, into runs of the work plane.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns c: the backward DFT of the 15 legs of the column, which stand Ls
 *   = N / 15 apart in the caller's input. The 15 outputs of a column are stored as one contiguous
 *   run of the work plane, at the position 15*rb[c] in complex elements: rb is a table with one
 *   size_t for each column. From here on every stage finds the data of a partial transform side
 *   by side, and no pass reorders. No twiddles: tw_re is not used. Not normalized.
 *   A kernel of the split library, for a batch of 4 transforms side by side: one vector holds one
 *   element of all the transforms, so nothing is turned and the twiddles are broadcast. An
 *   element of the caller's arrays is a number of values that the caller passes; in the work
 *   plane it is 4.
 *   count must be a multiple of 4: the loop takes 4 columns for each iteration.
 *
 * Figures, one iteration of the column loop: 4 columns
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             183: 56 add/sub, 11 mul, 116 fused multiply-add, 0 sign flips
 *   shuffles               0
 *   loads / stores         30 / 30
 *   values alive at once   50 at most, in the order written
 *   stack, GCC 16.2 -O3    45 stores, 63 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 15 --zp-tv0tpb --isa avx2 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static __attribute__((always_inline)) inline void _ztvt0tp15b_body(
    const double *in_re, const double *in_im, double *out_re, double *out_im,
    const size_t *rb, size_t Ls, size_t ep, size_t nb, size_t gp, size_t count)
{
    const double *const in_re0 = in_re, *const in_im0 = in_im;
    double *const out_re0 = out_re, *const out_im0 = out_im;
    for (size_t k = 0; k + 1 <= count; k += 1) {
    for (size_t g = 0; g < nb; g++) {
        const double *in_re = in_re0 + g * 4, *in_im = in_im0 + g * 4;
        double *out_re = out_re0 + g * gp, *out_im = out_im0 + g * gp;
        /* zturn-ts lane-major load edge (element pitch ep) */
        const __m256d lane_re_0 = _mm256_loadu_pd(&in_re[ep*(size_t)k]);
        const __m256d lane_im_0 = _mm256_loadu_pd(&in_im[ep*(size_t)k]);
        const __m256d lane_re_1 = _mm256_loadu_pd(&in_re[ep*((size_t)1*Ls + k)]);
        const __m256d lane_im_1 = _mm256_loadu_pd(&in_im[ep*((size_t)1*Ls + k)]);
        const __m256d lane_re_2 = _mm256_loadu_pd(&in_re[ep*((size_t)2*Ls + k)]);
        const __m256d lane_im_2 = _mm256_loadu_pd(&in_im[ep*((size_t)2*Ls + k)]);
        const __m256d lane_re_3 = _mm256_loadu_pd(&in_re[ep*((size_t)3*Ls + k)]);
        const __m256d lane_im_3 = _mm256_loadu_pd(&in_im[ep*((size_t)3*Ls + k)]);
        const __m256d lane_re_4 = _mm256_loadu_pd(&in_re[ep*((size_t)4*Ls + k)]);
        const __m256d lane_im_4 = _mm256_loadu_pd(&in_im[ep*((size_t)4*Ls + k)]);
        const __m256d lane_re_5 = _mm256_loadu_pd(&in_re[ep*((size_t)5*Ls + k)]);
        const __m256d lane_im_5 = _mm256_loadu_pd(&in_im[ep*((size_t)5*Ls + k)]);
        const __m256d lane_re_6 = _mm256_loadu_pd(&in_re[ep*((size_t)6*Ls + k)]);
        const __m256d lane_im_6 = _mm256_loadu_pd(&in_im[ep*((size_t)6*Ls + k)]);
        const __m256d lane_re_7 = _mm256_loadu_pd(&in_re[ep*((size_t)7*Ls + k)]);
        const __m256d lane_im_7 = _mm256_loadu_pd(&in_im[ep*((size_t)7*Ls + k)]);
        const __m256d lane_re_8 = _mm256_loadu_pd(&in_re[ep*((size_t)8*Ls + k)]);
        const __m256d lane_im_8 = _mm256_loadu_pd(&in_im[ep*((size_t)8*Ls + k)]);
        const __m256d lane_re_9 = _mm256_loadu_pd(&in_re[ep*((size_t)9*Ls + k)]);
        const __m256d lane_im_9 = _mm256_loadu_pd(&in_im[ep*((size_t)9*Ls + k)]);
        const __m256d lane_re_10 = _mm256_loadu_pd(&in_re[ep*((size_t)10*Ls + k)]);
        const __m256d lane_im_10 = _mm256_loadu_pd(&in_im[ep*((size_t)10*Ls + k)]);
        const __m256d lane_re_11 = _mm256_loadu_pd(&in_re[ep*((size_t)11*Ls + k)]);
        const __m256d lane_im_11 = _mm256_loadu_pd(&in_im[ep*((size_t)11*Ls + k)]);
        const __m256d lane_re_12 = _mm256_loadu_pd(&in_re[ep*((size_t)12*Ls + k)]);
        const __m256d lane_im_12 = _mm256_loadu_pd(&in_im[ep*((size_t)12*Ls + k)]);
        const __m256d lane_re_13 = _mm256_loadu_pd(&in_re[ep*((size_t)13*Ls + k)]);
        const __m256d lane_im_13 = _mm256_loadu_pd(&in_im[ep*((size_t)13*Ls + k)]);
        const __m256d lane_re_14 = _mm256_loadu_pd(&in_re[ep*((size_t)14*Ls + k)]);
        const __m256d lane_im_14 = _mm256_loadu_pd(&in_im[ep*((size_t)14*Ls + k)]);
        /* zturn-ts lane-batched run store (rb[]) */
        const size_t _rbi = (size_t)60 * rb[k];
        /* SU-scheduled body (pipeline) */
        const __m256d t25 = _mm256_set1_pd(0.25);
        const __m256d t5 = _mm256_set1_pd(0.6180339887498949);
        const __m256d t22 = _mm256_set1_pd(0.55901699437494745);
        const __m256d t11 = _mm256_set1_pd(0.95105651629515353);
        const __m256d t31 = _mm256_set1_pd(0.10510423526567632);
        const __m256d t78 = _mm256_set1_pd(0.21255656167002185);
        const __m256d t188 = _mm256_set1_pd(0.72654252800536112);
        const __m256d t238 = _mm256_set1_pd(0.90040404429784016);
        const __m256d t274 = _mm256_set1_pd(0.4452286853085361);
        const __m256d t1 = _mm256_set1_pd(0.9945218953682734);
        const __m256d t52 = _mm256_set1_pd(0.97814760073380569);
        const __m256d t171 = _mm256_set1_pd(0.32491969623290634);
        const __m256d t180 = _mm256_set1_pd(0.80901699437494734);
        const __m256d t236 = _mm256_set1_pd(0.74314482547739413);
        const __m256d t272 = _mm256_set1_pd(0.91354545764260087);
        const __m256d t154 = _mm256_set1_pd(0.49999999999999978);
        const __m256d t0 = _mm256_set1_pd(0.86602540378443871);
        const __m256d t2 = lane_re_10;
        const __m256d t3 = lane_re_7;
        const __m256d t41 = _mm256_add_pd(t2, t3);
        const __m256d t4 = _mm256_sub_pd(t3, t2);
        const __m256d t7 = lane_re_13;
        const __m256d t8 = lane_re_4;
        const __m256d t42 = _mm256_add_pd(t7, t8);
        const __m256d t45 = _mm256_add_pd(t41, t42);
        const __m256d t9 = _mm256_sub_pd(t8, t7);
        const __m256d t43 = _mm256_sub_pd(t42, t41);
        const __m256d t366 = _mm256_fmadd_pd(t4, t5, t9);
        const __m256d t410 = _mm256_fnmadd_pd(t5, t9, t4);
        const __m256d t15 = lane_im_10;
        const __m256d t16 = lane_im_7;
        const __m256d t17 = _mm256_add_pd(t15, t16);
        const __m256d t35 = _mm256_sub_pd(t16, t15);
        const __m256d t18 = lane_im_13;
        const __m256d t19 = lane_im_4;
        const __m256d t20 = _mm256_add_pd(t18, t19);
        const __m256d t24 = _mm256_add_pd(t17, t20);
        const __m256d t37 = _mm256_sub_pd(t19, t18);
        const __m256d t21 = _mm256_sub_pd(t20, t17);
        const __m256d t359 = _mm256_fmadd_pd(t5, t35, t37);
        const __m256d t416 = _mm256_fnmadd_pd(t5, t37, t35);
        const __m256d t27 = lane_im_1;
        const __m256d t364 = _mm256_fnmadd_pd(t24, t25, t27);
        const __m256d t537 = _mm256_fmadd_pd(t21, t22, t364);
        const __m256d t570 = _mm256_fnmadd_pd(t21, t22, t364);
        const __m256d t599 = _mm256_fnmadd_pd(t11, t410, t570);
        const __m256d t630 = _mm256_fmadd_pd(t11, t366, t537);
        const __m256d t538 = _mm256_fnmadd_pd(t11, t366, t537);
        const __m256d t571 = _mm256_fmadd_pd(t11, t410, t570);
        const __m256d t307 = _mm256_add_pd(t24, t27);
        const __m256d t47 = lane_re_1;
        const __m256d t361 = _mm256_fnmadd_pd(t25, t45, t47);
        const __m256d t535 = _mm256_fmadd_pd(t22, t43, t361);
        const __m256d t573 = _mm256_fnmadd_pd(t22, t43, t361);
        const __m256d t601 = _mm256_fmadd_pd(t11, t416, t573);
        const __m256d t628 = _mm256_fnmadd_pd(t11, t359, t535);
        const __m256d t536 = _mm256_fmadd_pd(t11, t359, t535);
        const __m256d t574 = _mm256_fnmadd_pd(t11, t416, t573);
        const __m256d t742 = _mm256_fnmadd_pd(t274, t630, t628);
        const __m256d t306 = _mm256_add_pd(t45, t47);
        const __m256d t546 = _mm256_fnmsub_pd(t31, t536, t538);
        const __m256d t680 = _mm256_fnmadd_pd(t31, t538, t536);
        const __m256d t698 = _mm256_fmadd_pd(t171, t571, t574);
        const __m256d t702 = _mm256_fmsub_pd(t171, t574, t571);
        const __m256d t716 = _mm256_fmadd_pd(t238, t599, t601);
        const __m256d t723 = _mm256_mul_pd(t236, _mm256_fmsub_pd(t238, t601, t599));
        const __m256d t734 = _mm256_fmadd_pd(t274, t628, t630);
        const __m256d t54 = lane_im_11;
        const __m256d t55 = lane_im_8;
        const __m256d t86 = _mm256_add_pd(t54, t55);
        const __m256d t56 = _mm256_sub_pd(t55, t54);
        const __m256d t58 = lane_im_14;
        const __m256d t59 = lane_im_5;
        const __m256d t87 = _mm256_add_pd(t58, t59);
        const __m256d t90 = _mm256_add_pd(t86, t87);
        const __m256d t60 = _mm256_sub_pd(t59, t58);
        const __m256d t88 = _mm256_sub_pd(t87, t86);
        const __m256d t346 = _mm256_fmadd_pd(t5, t56, t60);
        const __m256d t404 = _mm256_fnmadd_pd(t5, t60, t56);
        const __m256d t64 = lane_re_11;
        const __m256d t65 = lane_re_8;
        const __m256d t66 = _mm256_add_pd(t64, t65);
        const __m256d t80 = _mm256_sub_pd(t65, t64);
        const __m256d t67 = lane_re_14;
        const __m256d t68 = lane_re_5;
        const __m256d t69 = _mm256_add_pd(t67, t68);
        const __m256d t72 = _mm256_add_pd(t66, t69);
        const __m256d t82 = _mm256_sub_pd(t68, t67);
        const __m256d t70 = _mm256_sub_pd(t69, t66);
        const __m256d t354 = _mm256_fmadd_pd(t5, t80, t82);
        const __m256d t399 = _mm256_fnmadd_pd(t5, t82, t80);
        const __m256d t74 = lane_re_2;
        const __m256d t348 = _mm256_fnmadd_pd(t25, t72, t74);
        const __m256d t528 = _mm256_fmadd_pd(t22, t70, t348);
        const __m256d t565 = _mm256_fnmadd_pd(t22, t70, t348);
        const __m256d t529 = _mm256_fmadd_pd(t11, t346, t528);
        const __m256d t566 = _mm256_fnmadd_pd(t11, t404, t565);
        const __m256d t604 = _mm256_fmadd_pd(t11, t404, t565);
        const __m256d t635 = _mm256_fnmadd_pd(t11, t346, t528);
        const __m256d t308 = _mm256_add_pd(t72, t74);
        const __m256d t315 = _mm256_add_pd(t306, t308);
        const __m256d t319 = _mm256_sub_pd(t306, t308);
        const __m256d t92 = lane_im_2;
        const __m256d t352 = _mm256_fnmadd_pd(t25, t90, t92);
        const __m256d t531 = _mm256_fmadd_pd(t22, t88, t352);
        const __m256d t563 = _mm256_fnmadd_pd(t22, t88, t352);
        const __m256d t532 = _mm256_fnmadd_pd(t11, t354, t531);
        const __m256d t564 = _mm256_fmadd_pd(t11, t399, t563);
        const __m256d t605 = _mm256_fnmadd_pd(t11, t399, t563);
        const __m256d t633 = _mm256_fmadd_pd(t11, t354, t531);
        const __m256d t678 = _mm256_fmadd_pd(t78, t529, t532);
        const __m256d t696 = _mm256_fnmadd_pd(t188, t566, t564);
        const __m256d t309 = _mm256_add_pd(t90, t92);
        const __m256d t612 = _mm256_fnmsub_pd(t31, t604, t605);
        const __m256d t685 = _mm256_mul_pd(t52, _mm256_fnmadd_pd(t78, t532, t529));
        const __m256d t705 = _mm256_mul_pd(t180, _mm256_fmadd_pd(t188, t564, t566));
        const __m256d t719 = _mm256_mul_pd(t1, _mm256_fnmadd_pd(t31, t605, t604));
        const __m256d t737 = _mm256_mul_pd(t236, _mm256_fmadd_pd(t238, t633, t635));
        const __m256d t740 = _mm256_fmsub_pd(t238, t635, t633);
        const __m256d t322 = _mm256_add_pd(t307, t309);
        const __m256d t686 = _mm256_fmsub_pd(t1, t546, t685);
        const __m256d t724 = _mm256_fmadd_pd(t1, t612, t723);
        const __m256d t774 = _mm256_fmsub_pd(t1, t680, _mm256_mul_pd(t52, t678));
        const __m256d t780 = _mm256_fmsub_pd(t11, t702, t705);
        const __m256d t784 = _mm256_fmsub_pd(t11, t698, _mm256_mul_pd(t180, t696));
        const __m256d t794 = _mm256_fmadd_pd(t236, t716, t719);
        const __m256d t800 = _mm256_fmadd_pd(t236, t740, _mm256_mul_pd(t272, t742));
        const __m256d t804 = _mm256_fmadd_pd(t272, t734, t737);
        const __m256d t310 = _mm256_sub_pd(t307, t309);
        const __m256d t693 = _mm256_fmadd_pd(t1, t546, t685);
        const __m256d t731 = _mm256_fnmadd_pd(t1, t612, t723);
        const __m256d t770 = _mm256_fmadd_pd(t52, t678, _mm256_mul_pd(t1, t680));
        const __m256d t778 = _mm256_fmadd_pd(t180, t696, _mm256_mul_pd(t11, t698));
        const __m256d t787 = _mm256_fmadd_pd(t11, t702, t705);
        const __m256d t790 = _mm256_fmsub_pd(t236, t716, t719);
        const __m256d t798 = _mm256_fmsub_pd(t272, t734, t737);
        const __m256d t807 = _mm256_fmsub_pd(t272, t742, _mm256_mul_pd(t236, t740));
        const __m256d t104 = lane_re_9;
        const __m256d t105 = lane_re_6;
        const __m256d t135 = _mm256_add_pd(t104, t105);
        const __m256d t106 = _mm256_sub_pd(t105, t104);
        const __m256d t108 = lane_re_12;
        const __m256d t109 = lane_re_3;
        const __m256d t136 = _mm256_add_pd(t108, t109);
        const __m256d t139 = _mm256_add_pd(t135, t136);
        const __m256d t110 = _mm256_sub_pd(t109, t108);
        const __m256d t137 = _mm256_sub_pd(t136, t135);
        const __m256d t390 = _mm256_fmadd_pd(t5, t106, t110);
        const __m256d t437 = _mm256_fnmadd_pd(t5, t110, t106);
        const __m256d t114 = lane_im_9;
        const __m256d t115 = lane_im_6;
        const __m256d t116 = _mm256_add_pd(t114, t115);
        const __m256d t129 = _mm256_sub_pd(t115, t114);
        const __m256d t117 = lane_im_12;
        const __m256d t118 = lane_im_3;
        const __m256d t119 = _mm256_add_pd(t117, t118);
        const __m256d t122 = _mm256_add_pd(t116, t119);
        const __m256d t131 = _mm256_sub_pd(t118, t117);
        const __m256d t120 = _mm256_sub_pd(t119, t116);
        const __m256d t374 = _mm256_fmadd_pd(t5, t129, t131);
        const __m256d t424 = _mm256_fnmadd_pd(t5, t131, t129);
        const __m256d t124 = lane_im_0;
        const __m256d t388 = _mm256_fnmadd_pd(t25, t122, t124);
        const __m256d t555 = _mm256_fmadd_pd(t22, t120, t388);
        const __m256d t591 = _mm256_fnmadd_pd(t22, t120, t388);
        const __m256d t313 = _mm256_add_pd(t122, t124);
        const __m256d t345 = _mm256_add_pd(t313, t322);
        const __m256d t556 = _mm256_fnmadd_pd(t11, t390, t555);
        const __m256d t818 = _mm256_add_pd(t556, t774);
        const __m256d t592 = _mm256_fmadd_pd(t11, t437, t591);
        const __m256d t820 = _mm256_add_pd(t592, t784);
        const __m256d t621 = _mm256_fnmadd_pd(t11, t437, t591);
        const __m256d t821 = _mm256_add_pd(t621, t794);
        const __m256d t651 = _mm256_fmadd_pd(t11, t390, t555);
        const __m256d t823 = _mm256_add_pd(t651, t804);
        const __m256d t508 = _mm256_fnmadd_pd(t154, t322, t313);
        const __m256d t659 = _mm256_fnmadd_pd(t0, t319, t508);
        const __m256d t669 = _mm256_fmadd_pd(t0, t319, t508);
        const __m256d t825 = _mm256_fnmadd_pd(t154, t774, t556);
        const __m256d t826 = _mm256_fnmadd_pd(t0, t693, t825);
        const __m256d t839 = _mm256_fmadd_pd(t0, t693, t825);
        const __m256d t829 = _mm256_fnmadd_pd(t154, t784, t592);
        const __m256d t830 = _mm256_fnmadd_pd(t0, t787, t829);
        const __m256d t841 = _mm256_fmadd_pd(t0, t787, t829);
        const __m256d t832 = _mm256_fnmadd_pd(t154, t794, t621);
        const __m256d t833 = _mm256_fnmadd_pd(t0, t731, t832);
        const __m256d t843 = _mm256_fmadd_pd(t0, t731, t832);
        const __m256d t836 = _mm256_fnmadd_pd(t154, t804, t651);
        const __m256d t837 = _mm256_fnmadd_pd(t0, t807, t836);
        const __m256d t845 = _mm256_fmadd_pd(t0, t807, t836);
        const __m256d t141 = lane_re_0;
        const __m256d t376 = _mm256_fnmadd_pd(t25, t139, t141);
        const __m256d t544 = _mm256_fmadd_pd(t22, t137, t376);
        const __m256d t579 = _mm256_fnmadd_pd(t22, t137, t376);
        const __m256d t314 = _mm256_add_pd(t139, t141);
        const __m256d t344 = _mm256_add_pd(t314, t315);
        _mm256_storeu_pd(&out_re[_rbi], t344);
        _mm256_storeu_pd(&out_im[_rbi], t345);
        const __m256d t545 = _mm256_fmadd_pd(t11, t374, t544);
        const __m256d t762 = _mm256_add_pd(t545, t686);
        _mm256_storeu_pd(&out_re[_rbi + 16], t762);
        _mm256_storeu_pd(&out_im[_rbi + 16], t818);
        const __m256d t580 = _mm256_fnmadd_pd(t11, t424, t579);
        const __m256d t819 = _mm256_add_pd(t580, t780);
        _mm256_storeu_pd(&out_re[_rbi + 12], t819);
        _mm256_storeu_pd(&out_im[_rbi + 12], t820);
        const __m256d t611 = _mm256_fmadd_pd(t11, t424, t579);
        const __m256d t766 = _mm256_add_pd(t611, t724);
        _mm256_storeu_pd(&out_re[_rbi + 8], t766);
        _mm256_storeu_pd(&out_im[_rbi + 8], t821);
        const __m256d t640 = _mm256_fnmadd_pd(t11, t374, t544);
        const __m256d t822 = _mm256_add_pd(t640, t800);
        _mm256_storeu_pd(&out_re[_rbi + 4], t822);
        _mm256_storeu_pd(&out_im[_rbi + 4], t823);
        const __m256d t506 = _mm256_fnmadd_pd(t154, t315, t314);
        const __m256d t658 = _mm256_fmadd_pd(t0, t310, t506);
        _mm256_storeu_pd(&out_re[_rbi + 40], t658);
        _mm256_storeu_pd(&out_im[_rbi + 40], t659);
        const __m256d t668 = _mm256_fnmadd_pd(t0, t310, t506);
        _mm256_storeu_pd(&out_re[_rbi + 20], t668);
        _mm256_storeu_pd(&out_im[_rbi + 20], t669);
        const __m256d t772 = _mm256_fnmadd_pd(t154, t686, t545);
        const __m256d t824 = _mm256_fmadd_pd(t0, t770, t772);
        _mm256_storeu_pd(&out_re[_rbi + 56], t824);
        _mm256_storeu_pd(&out_im[_rbi + 56], t826);
        const __m256d t838 = _mm256_fnmadd_pd(t0, t770, t772);
        _mm256_storeu_pd(&out_re[_rbi + 36], t838);
        _mm256_storeu_pd(&out_im[_rbi + 36], t839);
        const __m256d t792 = _mm256_fnmadd_pd(t154, t724, t611);
        const __m256d t831 = _mm256_fmadd_pd(t0, t790, t792);
        _mm256_storeu_pd(&out_re[_rbi + 48], t831);
        _mm256_storeu_pd(&out_im[_rbi + 48], t833);
        const __m256d t842 = _mm256_fnmadd_pd(t0, t790, t792);
        _mm256_storeu_pd(&out_re[_rbi + 28], t842);
        _mm256_storeu_pd(&out_im[_rbi + 28], t843);
        const __m256d t827 = _mm256_fnmadd_pd(t154, t780, t580);
        const __m256d t828 = _mm256_fmadd_pd(t0, t778, t827);
        _mm256_storeu_pd(&out_re[_rbi + 52], t828);
        _mm256_storeu_pd(&out_im[_rbi + 52], t830);
        const __m256d t840 = _mm256_fnmadd_pd(t0, t778, t827);
        _mm256_storeu_pd(&out_re[_rbi + 32], t840);
        _mm256_storeu_pd(&out_im[_rbi + 32], t841);
        const __m256d t834 = _mm256_fnmadd_pd(t154, t800, t640);
        const __m256d t835 = _mm256_fmadd_pd(t0, t798, t834);
        _mm256_storeu_pd(&out_re[_rbi + 44], t835);
        _mm256_storeu_pd(&out_im[_rbi + 44], t837);
        const __m256d t844 = _mm256_fnmadd_pd(t0, t798, t834);
        _mm256_storeu_pd(&out_re[_rbi + 24], t844);
        _mm256_storeu_pd(&out_im[_rbi + 24], t845);
    }
    }
}

__attribute__((target("avx2,fma")))
void radix15_ztv_t0tp_bwd_avx2(
    const double *in_re, const double *in_im, double *out_re, double *out_im,
    const double *tw_re, const size_t *rb, size_t Ls, size_t Gs, size_t OLs, size_t count, size_t ep, size_t nb, size_t gp)
{
    (void)tw_re; (void)Gs; (void)OLs;
    _ztvt0tp15b_body(in_re, in_im, out_re, out_im, rb, Ls, ep, nb, gp, count);
}
