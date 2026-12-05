/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix15_ztv_tlfi_fwd_avx512 - the last stage of ZTURN-T, of radix 15: combines 15 runs of the
 * work plane and stores the output in natural order, with a prefetch of the destination.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   The combination is that of a middle stage: for each of the `count` columns of a run of Ls
 *   elements, leg l, for l = 1..14, is multiplied by its twiddle, and then the forward DFT of the
 *   15 legs is taken. But the output leaves the plane: output p of column k goes to the caller's
 *   output, with the outputs OLs apart, which is natural order.
 *   tw_re is one stream for the stage: for each group of 8 columns, 14 records of 8 cosines and
 *   then 8 sines. The twiddle varies along a run and is the same in every group, so the stream
 *   starts again for each group. tw_im is not used.
 *   This is the kernel for a transform in place. The destination is then the caller's array,
 *   which left the cache while the plane was worked on, and a store into it would wait for its
 *   line. So before each group of columns the kernel prefetches the lines that it will write 4
 *   groups later. The arithmetic is that of tlf, bit for bit.
 *   A kernel of the split library, for a batch of 8 transforms side by side: one vector holds one
 *   element of all the transforms, so nothing is turned and the twiddles are broadcast. An
 *   element of the caller's arrays is a number of values that the caller passes; in the work
 *   plane it is 8.
 *   count must be a multiple of 8: the loop takes 8 columns for each iteration.
 *
 * Figures, one iteration of the column loop: 8 columns
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             237: 56 add/sub, 37 mul, 144 fused multiply-add, 0 sign flips
 *   shuffles               0
 *   loads / stores         30 / 30, and 28 broadcasts of a scalar
 *   prefetches             30
 *   values alive at once   51 at most, in the order written
 *   stack, GCC 16.2 -O3    15 stores, 17 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 15 --zp-tvlfi --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static __attribute__((always_inline)) inline void _ztvtlfi15f_body(
    const double *in_re, const double *in_im, double *out_re, double *out_im,
    const double *tw_re, size_t Ls, size_t OLs, size_t ep, size_t nb, size_t gp, size_t count)
{
    const double *const in_re0 = in_re, *const in_im0 = in_im;
    double *const out_re0 = out_re, *const out_im0 = out_im;
    for (size_t k = 0; k + 1 <= count; k += 1) {
    for (size_t g = 0; g < nb; g++) {
        const double *in_re = in_re0 + g * gp, *in_im = in_im0 + g * gp;
        double *out_re = out_re0 + g * 8, *out_im = out_im0 + g * 8;
        _mm_prefetch((const char *)&out_re[ep*((size_t)0*OLs + k + 8)], _MM_HINT_T0);
        _mm_prefetch((const char *)&out_im[ep*((size_t)0*OLs + k + 8)], _MM_HINT_T0);
        _mm_prefetch((const char *)&out_re[ep*((size_t)1*OLs + k + 8)], _MM_HINT_T0);
        _mm_prefetch((const char *)&out_im[ep*((size_t)1*OLs + k + 8)], _MM_HINT_T0);
        _mm_prefetch((const char *)&out_re[ep*((size_t)2*OLs + k + 8)], _MM_HINT_T0);
        _mm_prefetch((const char *)&out_im[ep*((size_t)2*OLs + k + 8)], _MM_HINT_T0);
        _mm_prefetch((const char *)&out_re[ep*((size_t)3*OLs + k + 8)], _MM_HINT_T0);
        _mm_prefetch((const char *)&out_im[ep*((size_t)3*OLs + k + 8)], _MM_HINT_T0);
        _mm_prefetch((const char *)&out_re[ep*((size_t)4*OLs + k + 8)], _MM_HINT_T0);
        _mm_prefetch((const char *)&out_im[ep*((size_t)4*OLs + k + 8)], _MM_HINT_T0);
        _mm_prefetch((const char *)&out_re[ep*((size_t)5*OLs + k + 8)], _MM_HINT_T0);
        _mm_prefetch((const char *)&out_im[ep*((size_t)5*OLs + k + 8)], _MM_HINT_T0);
        _mm_prefetch((const char *)&out_re[ep*((size_t)6*OLs + k + 8)], _MM_HINT_T0);
        _mm_prefetch((const char *)&out_im[ep*((size_t)6*OLs + k + 8)], _MM_HINT_T0);
        _mm_prefetch((const char *)&out_re[ep*((size_t)7*OLs + k + 8)], _MM_HINT_T0);
        _mm_prefetch((const char *)&out_im[ep*((size_t)7*OLs + k + 8)], _MM_HINT_T0);
        _mm_prefetch((const char *)&out_re[ep*((size_t)8*OLs + k + 8)], _MM_HINT_T0);
        _mm_prefetch((const char *)&out_im[ep*((size_t)8*OLs + k + 8)], _MM_HINT_T0);
        _mm_prefetch((const char *)&out_re[ep*((size_t)9*OLs + k + 8)], _MM_HINT_T0);
        _mm_prefetch((const char *)&out_im[ep*((size_t)9*OLs + k + 8)], _MM_HINT_T0);
        _mm_prefetch((const char *)&out_re[ep*((size_t)10*OLs + k + 8)], _MM_HINT_T0);
        _mm_prefetch((const char *)&out_im[ep*((size_t)10*OLs + k + 8)], _MM_HINT_T0);
        _mm_prefetch((const char *)&out_re[ep*((size_t)11*OLs + k + 8)], _MM_HINT_T0);
        _mm_prefetch((const char *)&out_im[ep*((size_t)11*OLs + k + 8)], _MM_HINT_T0);
        _mm_prefetch((const char *)&out_re[ep*((size_t)12*OLs + k + 8)], _MM_HINT_T0);
        _mm_prefetch((const char *)&out_im[ep*((size_t)12*OLs + k + 8)], _MM_HINT_T0);
        _mm_prefetch((const char *)&out_re[ep*((size_t)13*OLs + k + 8)], _MM_HINT_T0);
        _mm_prefetch((const char *)&out_im[ep*((size_t)13*OLs + k + 8)], _MM_HINT_T0);
        _mm_prefetch((const char *)&out_re[ep*((size_t)14*OLs + k + 8)], _MM_HINT_T0);
        _mm_prefetch((const char *)&out_im[ep*((size_t)14*OLs + k + 8)], _MM_HINT_T0);
        /* zturn-ts lane-batched load edge */
        const __m512d lane_re_0 = _mm512_loadu_pd(&in_re[8*(size_t)k]);
        const __m512d lane_im_0 = _mm512_loadu_pd(&in_im[8*(size_t)k]);
        const __m512d lane_re_1 = _mm512_loadu_pd(&in_re[8*((size_t)1*Ls + k)]);
        const __m512d lane_im_1 = _mm512_loadu_pd(&in_im[8*((size_t)1*Ls + k)]);
        const __m512d lane_re_2 = _mm512_loadu_pd(&in_re[8*((size_t)2*Ls + k)]);
        const __m512d lane_im_2 = _mm512_loadu_pd(&in_im[8*((size_t)2*Ls + k)]);
        const __m512d lane_re_3 = _mm512_loadu_pd(&in_re[8*((size_t)3*Ls + k)]);
        const __m512d lane_im_3 = _mm512_loadu_pd(&in_im[8*((size_t)3*Ls + k)]);
        const __m512d lane_re_4 = _mm512_loadu_pd(&in_re[8*((size_t)4*Ls + k)]);
        const __m512d lane_im_4 = _mm512_loadu_pd(&in_im[8*((size_t)4*Ls + k)]);
        const __m512d lane_re_5 = _mm512_loadu_pd(&in_re[8*((size_t)5*Ls + k)]);
        const __m512d lane_im_5 = _mm512_loadu_pd(&in_im[8*((size_t)5*Ls + k)]);
        const __m512d lane_re_6 = _mm512_loadu_pd(&in_re[8*((size_t)6*Ls + k)]);
        const __m512d lane_im_6 = _mm512_loadu_pd(&in_im[8*((size_t)6*Ls + k)]);
        const __m512d lane_re_7 = _mm512_loadu_pd(&in_re[8*((size_t)7*Ls + k)]);
        const __m512d lane_im_7 = _mm512_loadu_pd(&in_im[8*((size_t)7*Ls + k)]);
        const __m512d lane_re_8 = _mm512_loadu_pd(&in_re[8*((size_t)8*Ls + k)]);
        const __m512d lane_im_8 = _mm512_loadu_pd(&in_im[8*((size_t)8*Ls + k)]);
        const __m512d lane_re_9 = _mm512_loadu_pd(&in_re[8*((size_t)9*Ls + k)]);
        const __m512d lane_im_9 = _mm512_loadu_pd(&in_im[8*((size_t)9*Ls + k)]);
        const __m512d lane_re_10 = _mm512_loadu_pd(&in_re[8*((size_t)10*Ls + k)]);
        const __m512d lane_im_10 = _mm512_loadu_pd(&in_im[8*((size_t)10*Ls + k)]);
        const __m512d lane_re_11 = _mm512_loadu_pd(&in_re[8*((size_t)11*Ls + k)]);
        const __m512d lane_im_11 = _mm512_loadu_pd(&in_im[8*((size_t)11*Ls + k)]);
        const __m512d lane_re_12 = _mm512_loadu_pd(&in_re[8*((size_t)12*Ls + k)]);
        const __m512d lane_im_12 = _mm512_loadu_pd(&in_im[8*((size_t)12*Ls + k)]);
        const __m512d lane_re_13 = _mm512_loadu_pd(&in_re[8*((size_t)13*Ls + k)]);
        const __m512d lane_im_13 = _mm512_loadu_pd(&in_im[8*((size_t)13*Ls + k)]);
        const __m512d lane_re_14 = _mm512_loadu_pd(&in_re[8*((size_t)14*Ls + k)]);
        const __m512d lane_im_14 = _mm512_loadu_pd(&in_im[8*((size_t)14*Ls + k)]);
        /* zturn-ts lane-major store edge (element pitch ep) */
        /* SU-scheduled body (pipeline) */
        const __m512d t40 = _mm512_set1_pd(0.25);
        const __m512d t16 = _mm512_set1_pd(0.6180339887498949);
        const __m512d t37 = _mm512_set1_pd(0.55901699437494745);
        const __m512d t32 = _mm512_set1_pd(0.95105651629515353);
        const __m512d t51 = _mm512_set1_pd(0.10510423526567632);
        const __m512d t114 = _mm512_set1_pd(0.21255656167002185);
        const __m512d t238 = _mm512_set1_pd(0.72654252800536112);
        const __m512d t284 = _mm512_set1_pd(0.90040404429784016);
        const __m512d t323 = _mm512_set1_pd(0.4452286853085361);
        const __m512d t1 = _mm512_set1_pd(0.9945218953682734);
        const __m512d t68 = _mm512_set1_pd(0.97814760073380569);
        const __m512d t221 = _mm512_set1_pd(0.32491969623290634);
        const __m512d t231 = _mm512_set1_pd(0.80901699437494734);
        const __m512d t281 = _mm512_set1_pd(0.74314482547739413);
        const __m512d t321 = _mm512_set1_pd(0.91354545764260087);
        const __m512d t205 = _mm512_set1_pd(0.49999999999999978);
        const __m512d t0 = _mm512_set1_pd(0.86602540378443871);
        const __m512d t3 = lane_re_10;
        const __m512d t4 = _mm512_set1_pd(tw_re[28*(size_t)k + 18]);
        const __m512d t5 = lane_im_10;
        const __m512d t6 = _mm512_set1_pd(tw_re[28*(size_t)k + 19]);
        const __m512d t7 = _mm512_fnmadd_pd(t5, t6, _mm512_mul_pd(t3, t4));
        const __m512d t8 = _mm512_fmadd_pd(t3, t6, _mm512_mul_pd(t5, t4));
        const __m512d t9 = lane_re_7;
        const __m512d t10 = _mm512_set1_pd(tw_re[28*(size_t)k + 12]);
        const __m512d t11 = lane_im_7;
        const __m512d t12 = _mm512_set1_pd(tw_re[28*(size_t)k + 13]);
        const __m512d t13 = _mm512_fnmadd_pd(t11, t12, _mm512_mul_pd(t9, t10));
        const __m512d t14 = _mm512_fmadd_pd(t9, t12, _mm512_mul_pd(t11, t10));
        const __m512d t34 = _mm512_add_pd(t8, t14);
        const __m512d t58 = _mm512_add_pd(t7, t13);
        const __m512d t15 = _mm512_sub_pd(t13, t7);
        const __m512d t53 = _mm512_sub_pd(t14, t8);
        const __m512d t18 = lane_re_13;
        const __m512d t19 = _mm512_set1_pd(tw_re[28*(size_t)k + 24]);
        const __m512d t20 = lane_im_13;
        const __m512d t21 = _mm512_set1_pd(tw_re[28*(size_t)k + 25]);
        const __m512d t22 = _mm512_fnmadd_pd(t20, t21, _mm512_mul_pd(t18, t19));
        const __m512d t23 = _mm512_fmadd_pd(t18, t21, _mm512_mul_pd(t20, t19));
        const __m512d t24 = lane_re_4;
        const __m512d t25 = _mm512_set1_pd(tw_re[28*(size_t)k + 6]);
        const __m512d t26 = lane_im_4;
        const __m512d t27 = _mm512_set1_pd(tw_re[28*(size_t)k + 7]);
        const __m512d t28 = _mm512_fnmadd_pd(t26, t27, _mm512_mul_pd(t24, t25));
        const __m512d t29 = _mm512_fmadd_pd(t24, t27, _mm512_mul_pd(t26, t25));
        const __m512d t35 = _mm512_add_pd(t23, t29);
        const __m512d t59 = _mm512_add_pd(t22, t28);
        const __m512d t39 = _mm512_add_pd(t34, t35);
        const __m512d t62 = _mm512_add_pd(t58, t59);
        const __m512d t30 = _mm512_sub_pd(t28, t22);
        const __m512d t55 = _mm512_sub_pd(t29, t23);
        const __m512d t36 = _mm512_sub_pd(t35, t34);
        const __m512d t60 = _mm512_sub_pd(t59, t58);
        const __m512d t405 = _mm512_fmadd_pd(t16, t53, t55);
        const __m512d t409 = _mm512_fmadd_pd(t15, t16, t30);
        const __m512d t456 = _mm512_fnmadd_pd(t16, t55, t53);
        const __m512d t461 = _mm512_fnmadd_pd(t16, t30, t15);
        const __m512d t42 = lane_re_1;
        const __m512d t43 = _mm512_set1_pd(tw_re[28*(size_t)k + 1]);
        const __m512d t44 = lane_im_1;
        const __m512d t45 = _mm512_set1_pd(tw_re[28*(size_t)k + 0]);
        const __m512d t46 = _mm512_fnmadd_pd(t44, t43, _mm512_mul_pd(t42, t45));
        const __m512d t47 = _mm512_fmadd_pd(t42, t43, _mm512_mul_pd(t44, t45));
        const __m512d t403 = _mm512_fnmadd_pd(t40, t62, t46);
        const __m512d t411 = _mm512_fnmadd_pd(t39, t40, t47);
        const __m512d t581 = _mm512_fmadd_pd(t37, t60, t403);
        const __m512d t584 = _mm512_fmadd_pd(t36, t37, t411);
        const __m512d t617 = _mm512_fnmadd_pd(t37, t60, t403);
        const __m512d t619 = _mm512_fnmadd_pd(t36, t37, t411);
        const __m512d t680 = _mm512_fmadd_pd(t32, t405, t581);
        const __m512d t681 = _mm512_fnmadd_pd(t32, t409, t584);
        const __m512d t582 = _mm512_fnmadd_pd(t32, t405, t581);
        const __m512d t585 = _mm512_fmadd_pd(t32, t409, t584);
        const __m512d t618 = _mm512_fmadd_pd(t32, t456, t617);
        const __m512d t620 = _mm512_fnmadd_pd(t32, t461, t619);
        const __m512d t651 = _mm512_fnmadd_pd(t32, t456, t617);
        const __m512d t652 = _mm512_fmadd_pd(t32, t461, t619);
        const __m512d t360 = _mm512_add_pd(t46, t62);
        const __m512d t361 = _mm512_add_pd(t39, t47);
        const __m512d t621 = _mm512_fnmsub_pd(t221, t618, t620);
        const __m512d t653 = _mm512_fnmsub_pd(t284, t651, t652);
        const __m512d t728 = _mm512_fmsub_pd(t51, t582, t585);
        const __m512d t736 = _mm512_fmadd_pd(t51, t585, t582);
        const __m512d t755 = _mm512_fnmadd_pd(t221, t620, t618);
        const __m512d t773 = _mm512_fnmadd_pd(t284, t652, t651);
        const __m512d t785 = _mm512_mul_pd(t321, _mm512_fmadd_pd(t323, t681, t680));
        const __m512d t791 = _mm512_fnmadd_pd(t323, t680, t681);
        const __m512d t70 = lane_re_11;
        const __m512d t71 = _mm512_set1_pd(tw_re[28*(size_t)k + 21]);
        const __m512d t72 = lane_im_11;
        const __m512d t73 = _mm512_set1_pd(tw_re[28*(size_t)k + 20]);
        const __m512d t74 = _mm512_fnmadd_pd(t72, t71, _mm512_mul_pd(t70, t73));
        const __m512d t75 = _mm512_fmadd_pd(t70, t71, _mm512_mul_pd(t72, t73));
        const __m512d t76 = lane_re_8;
        const __m512d t77 = _mm512_set1_pd(tw_re[28*(size_t)k + 15]);
        const __m512d t78 = lane_im_8;
        const __m512d t79 = _mm512_set1_pd(tw_re[28*(size_t)k + 14]);
        const __m512d t80 = _mm512_fnmadd_pd(t78, t77, _mm512_mul_pd(t76, t79));
        const __m512d t81 = _mm512_fmadd_pd(t76, t77, _mm512_mul_pd(t78, t79));
        const __m512d t99 = _mm512_add_pd(t74, t80);
        const __m512d t123 = _mm512_add_pd(t75, t81);
        const __m512d t82 = _mm512_sub_pd(t81, t75);
        const __m512d t118 = _mm512_sub_pd(t80, t74);
        const __m512d t84 = lane_re_14;
        const __m512d t85 = _mm512_set1_pd(tw_re[28*(size_t)k + 27]);
        const __m512d t86 = lane_im_14;
        const __m512d t87 = _mm512_set1_pd(tw_re[28*(size_t)k + 26]);
        const __m512d t88 = _mm512_fnmadd_pd(t86, t85, _mm512_mul_pd(t84, t87));
        const __m512d t89 = _mm512_fmadd_pd(t84, t85, _mm512_mul_pd(t86, t87));
        const __m512d t90 = lane_re_5;
        const __m512d t91 = _mm512_set1_pd(tw_re[28*(size_t)k + 9]);
        const __m512d t92 = lane_im_5;
        const __m512d t93 = _mm512_set1_pd(tw_re[28*(size_t)k + 8]);
        const __m512d t94 = _mm512_fnmadd_pd(t92, t91, _mm512_mul_pd(t90, t93));
        const __m512d t95 = _mm512_fmadd_pd(t90, t91, _mm512_mul_pd(t92, t93));
        const __m512d t100 = _mm512_add_pd(t88, t94);
        const __m512d t124 = _mm512_add_pd(t89, t95);
        const __m512d t103 = _mm512_add_pd(t99, t100);
        const __m512d t127 = _mm512_add_pd(t123, t124);
        const __m512d t96 = _mm512_sub_pd(t95, t89);
        const __m512d t120 = _mm512_sub_pd(t94, t88);
        const __m512d t101 = _mm512_sub_pd(t100, t99);
        const __m512d t125 = _mm512_sub_pd(t124, t123);
        const __m512d t417 = _mm512_fmadd_pd(t16, t82, t96);
        const __m512d t420 = _mm512_fmadd_pd(t16, t118, t120);
        const __m512d t465 = _mm512_fnmadd_pd(t16, t96, t82);
        const __m512d t470 = _mm512_fnmadd_pd(t16, t120, t118);
        const __m512d t105 = lane_re_2;
        const __m512d t106 = _mm512_set1_pd(tw_re[28*(size_t)k + 2]);
        const __m512d t107 = lane_im_2;
        const __m512d t108 = _mm512_set1_pd(tw_re[28*(size_t)k + 3]);
        const __m512d t109 = _mm512_fnmadd_pd(t107, t108, _mm512_mul_pd(t105, t106));
        const __m512d t110 = _mm512_fmadd_pd(t105, t108, _mm512_mul_pd(t107, t106));
        const __m512d t415 = _mm512_fnmadd_pd(t40, t103, t109);
        const __m512d t422 = _mm512_fnmadd_pd(t40, t127, t110);
        const __m512d t587 = _mm512_fmadd_pd(t37, t101, t415);
        const __m512d t589 = _mm512_fmadd_pd(t37, t125, t422);
        const __m512d t622 = _mm512_fnmadd_pd(t37, t101, t415);
        const __m512d t624 = _mm512_fnmadd_pd(t37, t125, t422);
        const __m512d t588 = _mm512_fnmadd_pd(t32, t417, t587);
        const __m512d t590 = _mm512_fmadd_pd(t32, t420, t589);
        const __m512d t623 = _mm512_fmadd_pd(t32, t465, t622);
        const __m512d t625 = _mm512_fnmadd_pd(t32, t470, t624);
        const __m512d t654 = _mm512_fnmadd_pd(t32, t465, t622);
        const __m512d t656 = _mm512_fmadd_pd(t32, t470, t624);
        const __m512d t685 = _mm512_fmadd_pd(t32, t417, t587);
        const __m512d t686 = _mm512_fnmadd_pd(t32, t420, t589);
        const __m512d t789 = _mm512_fnmadd_pd(t284, t686, t685);
        const __m512d t362 = _mm512_add_pd(t103, t109);
        const __m512d t363 = _mm512_add_pd(t110, t127);
        const __m512d t687 = _mm512_fnmsub_pd(t284, t685, t686);
        const __m512d t730 = _mm512_mul_pd(t68, _mm512_fmadd_pd(t114, t590, t588));
        const __m512d t735 = _mm512_mul_pd(t68, _mm512_fnmadd_pd(t114, t588, t590));
        const __m512d t749 = _mm512_mul_pd(t231, _mm512_fnmadd_pd(t238, t625, t623));
        const __m512d t754 = _mm512_mul_pd(t231, _mm512_fmadd_pd(t238, t623, t625));
        const __m512d t767 = _mm512_mul_pd(t1, _mm512_fmsub_pd(t51, t654, t656));
        const __m512d t772 = _mm512_mul_pd(t1, _mm512_fmadd_pd(t51, t656, t654));
        const __m512d t368 = _mm512_add_pd(t360, t362);
        const __m512d t374 = _mm512_add_pd(t361, t363);
        const __m512d t731 = _mm512_fnmsub_pd(t1, t728, t730);
        const __m512d t744 = _mm512_fnmsub_pd(t1, t736, t735);
        const __m512d t750 = _mm512_fnmsub_pd(t32, t621, t749);
        const __m512d t762 = _mm512_fnmsub_pd(t32, t755, t754);
        const __m512d t768 = _mm512_fnmsub_pd(t281, t653, t767);
        const __m512d t780 = _mm512_fnmsub_pd(t281, t773, t772);
        const __m512d t786 = _mm512_fnmadd_pd(t281, t687, t785);
        const __m512d t842 = _mm512_fmsub_pd(t321, t791, _mm512_mul_pd(t281, t789));
        const __m512d t364 = _mm512_sub_pd(t361, t363);
        const __m512d t372 = _mm512_sub_pd(t360, t362);
        const __m512d t760 = _mm512_fnmadd_pd(t32, t621, t749);
        const __m512d t778 = _mm512_fnmadd_pd(t281, t653, t767);
        const __m512d t796 = _mm512_fmadd_pd(t281, t687, t785);
        const __m512d t819 = _mm512_fnmadd_pd(t1, t736, t735);
        const __m512d t822 = _mm512_fnmadd_pd(t1, t728, t730);
        const __m512d t827 = _mm512_fnmadd_pd(t32, t755, t754);
        const __m512d t833 = _mm512_fnmadd_pd(t281, t773, t772);
        const __m512d t839 = _mm512_fmadd_pd(t281, t789, _mm512_mul_pd(t321, t791));
        const __m512d t140 = lane_re_9;
        const __m512d t141 = _mm512_set1_pd(tw_re[28*(size_t)k + 16]);
        const __m512d t142 = lane_im_9;
        const __m512d t143 = _mm512_set1_pd(tw_re[28*(size_t)k + 17]);
        const __m512d t144 = _mm512_fnmadd_pd(t142, t143, _mm512_mul_pd(t140, t141));
        const __m512d t145 = _mm512_fmadd_pd(t140, t143, _mm512_mul_pd(t142, t141));
        const __m512d t146 = lane_re_6;
        const __m512d t147 = _mm512_set1_pd(tw_re[28*(size_t)k + 10]);
        const __m512d t148 = lane_im_6;
        const __m512d t149 = _mm512_set1_pd(tw_re[28*(size_t)k + 11]);
        const __m512d t150 = _mm512_fnmadd_pd(t148, t149, _mm512_mul_pd(t146, t147));
        const __m512d t151 = _mm512_fmadd_pd(t146, t149, _mm512_mul_pd(t148, t147));
        const __m512d t169 = _mm512_add_pd(t145, t151);
        const __m512d t185 = _mm512_add_pd(t144, t150);
        const __m512d t152 = _mm512_sub_pd(t150, t144);
        const __m512d t180 = _mm512_sub_pd(t151, t145);
        const __m512d t154 = lane_re_12;
        const __m512d t155 = _mm512_set1_pd(tw_re[28*(size_t)k + 22]);
        const __m512d t156 = lane_im_12;
        const __m512d t157 = _mm512_set1_pd(tw_re[28*(size_t)k + 23]);
        const __m512d t158 = _mm512_fnmadd_pd(t156, t157, _mm512_mul_pd(t154, t155));
        const __m512d t159 = _mm512_fmadd_pd(t154, t157, _mm512_mul_pd(t156, t155));
        const __m512d t160 = lane_re_3;
        const __m512d t161 = _mm512_set1_pd(tw_re[28*(size_t)k + 4]);
        const __m512d t162 = lane_im_3;
        const __m512d t163 = _mm512_set1_pd(tw_re[28*(size_t)k + 5]);
        const __m512d t164 = _mm512_fnmadd_pd(t162, t163, _mm512_mul_pd(t160, t161));
        const __m512d t165 = _mm512_fmadd_pd(t160, t163, _mm512_mul_pd(t162, t161));
        const __m512d t170 = _mm512_add_pd(t159, t165);
        const __m512d t186 = _mm512_add_pd(t158, t164);
        const __m512d t173 = _mm512_add_pd(t169, t170);
        const __m512d t189 = _mm512_add_pd(t185, t186);
        const __m512d t166 = _mm512_sub_pd(t164, t158);
        const __m512d t182 = _mm512_sub_pd(t165, t159);
        const __m512d t171 = _mm512_sub_pd(t170, t169);
        const __m512d t187 = _mm512_sub_pd(t186, t185);
        const __m512d t400 = _mm512_fmadd_pd(t16, t180, t182);
        const __m512d t443 = _mm512_fmadd_pd(t16, t152, t166);
        const __m512d t452 = _mm512_fnmadd_pd(t16, t182, t180);
        const __m512d t492 = _mm512_fnmadd_pd(t16, t166, t152);
        const __m512d t175 = lane_im_0;
        const __m512d t445 = _mm512_fnmadd_pd(t40, t173, t175);
        const __m512d t609 = _mm512_fmadd_pd(t37, t171, t445);
        const __m512d t644 = _mm512_fnmadd_pd(t37, t171, t445);
        const __m512d t366 = _mm512_add_pd(t173, t175);
        const __m512d t397 = _mm512_add_pd(t366, t374);
        const __m512d t610 = _mm512_fmadd_pd(t32, t443, t609);
        const __m512d t811 = _mm512_add_pd(t610, t744);
        const __m512d t645 = _mm512_fnmadd_pd(t32, t492, t644);
        const __m512d t813 = _mm512_add_pd(t645, t762);
        const __m512d t674 = _mm512_fmadd_pd(t32, t492, t644);
        const __m512d t815 = _mm512_add_pd(t674, t780);
        const __m512d t703 = _mm512_fnmadd_pd(t32, t443, t609);
        const __m512d t854 = _mm512_add_pd(t703, t842);
        const __m512d t559 = _mm512_fnmadd_pd(t205, t374, t366);
        const __m512d t709 = _mm512_fmadd_pd(t0, t372, t559);
        const __m512d t719 = _mm512_fnmadd_pd(t0, t372, t559);
        const __m512d t824 = _mm512_fnmadd_pd(t205, t744, t610);
        const __m512d t856 = _mm512_fmadd_pd(t0, t822, t824);
        const __m512d t863 = _mm512_fnmadd_pd(t0, t822, t824);
        const __m512d t830 = _mm512_fnmadd_pd(t205, t762, t645);
        const __m512d t831 = _mm512_fmadd_pd(t0, t760, t830);
        const __m512d t849 = _mm512_fnmadd_pd(t0, t760, t830);
        const __m512d t836 = _mm512_fnmadd_pd(t205, t780, t674);
        const __m512d t837 = _mm512_fmadd_pd(t0, t778, t836);
        const __m512d t851 = _mm512_fnmadd_pd(t0, t778, t836);
        const __m512d t860 = _mm512_fnmadd_pd(t205, t842, t703);
        const __m512d t861 = _mm512_fmadd_pd(t0, t796, t860);
        const __m512d t867 = _mm512_fnmadd_pd(t0, t796, t860);
        const __m512d t191 = lane_re_0;
        const __m512d t398 = _mm512_fnmadd_pd(t40, t189, t191);
        const __m512d t579 = _mm512_fmadd_pd(t37, t187, t398);
        const __m512d t615 = _mm512_fnmadd_pd(t37, t187, t398);
        const __m512d t367 = _mm512_add_pd(t189, t191);
        const __m512d t396 = _mm512_add_pd(t367, t368);
        _mm512_storeu_pd(&out_re[ep*(size_t)k], t396);
        _mm512_storeu_pd(&out_im[ep*(size_t)k], t397);
        const __m512d t580 = _mm512_fnmadd_pd(t32, t400, t579);
        const __m512d t810 = _mm512_add_pd(t580, t731);
        _mm512_storeu_pd(&out_re[ep*((size_t)4*OLs + k)], t810);
        _mm512_storeu_pd(&out_im[ep*((size_t)4*OLs + k)], t811);
        const __m512d t616 = _mm512_fmadd_pd(t32, t452, t615);
        const __m512d t812 = _mm512_add_pd(t616, t750);
        _mm512_storeu_pd(&out_re[ep*((size_t)3*OLs + k)], t812);
        _mm512_storeu_pd(&out_im[ep*((size_t)3*OLs + k)], t813);
        const __m512d t650 = _mm512_fnmadd_pd(t32, t452, t615);
        const __m512d t814 = _mm512_add_pd(t650, t768);
        _mm512_storeu_pd(&out_re[ep*((size_t)2*OLs + k)], t814);
        _mm512_storeu_pd(&out_im[ep*((size_t)2*OLs + k)], t815);
        const __m512d t679 = _mm512_fmadd_pd(t32, t400, t579);
        const __m512d t816 = _mm512_add_pd(t679, t786);
        _mm512_storeu_pd(&out_re[ep*((size_t)1*OLs + k)], t816);
        _mm512_storeu_pd(&out_im[ep*((size_t)1*OLs + k)], t854);
        const __m512d t557 = _mm512_fnmadd_pd(t205, t368, t367);
        const __m512d t708 = _mm512_fnmadd_pd(t0, t364, t557);
        _mm512_storeu_pd(&out_re[ep*((size_t)10*OLs + k)], t708);
        _mm512_storeu_pd(&out_im[ep*((size_t)10*OLs + k)], t709);
        const __m512d t718 = _mm512_fmadd_pd(t0, t364, t557);
        _mm512_storeu_pd(&out_re[ep*((size_t)5*OLs + k)], t718);
        _mm512_storeu_pd(&out_im[ep*((size_t)5*OLs + k)], t719);
        const __m512d t818 = _mm512_fnmadd_pd(t205, t731, t580);
        const __m512d t855 = _mm512_fnmadd_pd(t0, t819, t818);
        _mm512_storeu_pd(&out_re[ep*((size_t)14*OLs + k)], t855);
        _mm512_storeu_pd(&out_im[ep*((size_t)14*OLs + k)], t856);
        const __m512d t862 = _mm512_fmadd_pd(t0, t819, t818);
        _mm512_storeu_pd(&out_re[ep*((size_t)9*OLs + k)], t862);
        _mm512_storeu_pd(&out_im[ep*((size_t)9*OLs + k)], t863);
        const __m512d t826 = _mm512_fnmadd_pd(t205, t750, t616);
        const __m512d t857 = _mm512_fnmadd_pd(t0, t827, t826);
        _mm512_storeu_pd(&out_re[ep*((size_t)13*OLs + k)], t857);
        _mm512_storeu_pd(&out_im[ep*((size_t)13*OLs + k)], t831);
        const __m512d t864 = _mm512_fmadd_pd(t0, t827, t826);
        _mm512_storeu_pd(&out_re[ep*((size_t)8*OLs + k)], t864);
        _mm512_storeu_pd(&out_im[ep*((size_t)8*OLs + k)], t849);
        const __m512d t832 = _mm512_fnmadd_pd(t205, t768, t650);
        const __m512d t858 = _mm512_fnmadd_pd(t0, t833, t832);
        _mm512_storeu_pd(&out_re[ep*((size_t)12*OLs + k)], t858);
        _mm512_storeu_pd(&out_im[ep*((size_t)12*OLs + k)], t837);
        const __m512d t865 = _mm512_fmadd_pd(t0, t833, t832);
        _mm512_storeu_pd(&out_re[ep*((size_t)7*OLs + k)], t865);
        _mm512_storeu_pd(&out_im[ep*((size_t)7*OLs + k)], t851);
        const __m512d t838 = _mm512_fnmadd_pd(t205, t786, t679);
        const __m512d t859 = _mm512_fnmadd_pd(t0, t839, t838);
        _mm512_storeu_pd(&out_re[ep*((size_t)11*OLs + k)], t859);
        _mm512_storeu_pd(&out_im[ep*((size_t)11*OLs + k)], t861);
        const __m512d t866 = _mm512_fmadd_pd(t0, t839, t838);
        _mm512_storeu_pd(&out_re[ep*((size_t)6*OLs + k)], t866);
        _mm512_storeu_pd(&out_im[ep*((size_t)6*OLs + k)], t867);
    }
    }
}

__attribute__((target("avx512f")))
void radix15_ztv_tlfi_fwd_avx512(
    const double *in_re, const double *in_im, double *out_re, double *out_im,
    const double *tw_re, const size_t *rb, size_t Ls, size_t Gs, size_t OLs, size_t count, size_t ep, size_t nb, size_t gp)
{
    (void)rb;
    for (size_t g = 0; g < Gs; g++)
        _ztvtlfi15f_body(in_re + g * 120 * Ls, in_im + g * 120 * Ls, out_re + g * ep * 15 * OLs, out_im + g * ep * 15 * OLs, tw_re, Ls, OLs, ep, nb, gp, count);
}
