/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix15_ztv_tlfi_bwd_avx512 - the last stage of ZTURN-T, of radix 15: combines 15 runs of the
 * work plane and stores the output in natural order, with a prefetch of the destination.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   The combination is that of a middle stage: for each of the `count` columns of a run of Ls
 *   elements, leg l, for l = 1..14, is multiplied by its twiddle, and then the backward DFT of
 *   the 15 legs is taken. But the output leaves the plane: output p of column k goes to the
 *   caller's output, with the outputs OLs apart, which is natural order. Not normalized.
 *   tw_re is one stream for the stage: for each group of 8 columns, 14 records of 8 cosines and
 *   then 8 sines. The twiddle varies along a run and is the same in every group, so the stream
 *   starts again for each group. The caller passes the table conjugated. tw_im is not used.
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
 *   arithmetic             239: 56 add/sub, 39 mul, 144 fused multiply-add, 0 sign flips
 *   shuffles               0
 *   loads / stores         30 / 30, and 28 broadcasts of a scalar
 *   prefetches             30
 *   values alive at once   53 at most, in the order written
 *   stack, GCC 16.2 -O3    16 stores, 18 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 15 --zp-tvlfib --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static __attribute__((always_inline)) inline void _ztvtlfi15b_body(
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
        const __m512d t41 = _mm512_set1_pd(0.25);
        const __m512d t15 = _mm512_set1_pd(0.6180339887498949);
        const __m512d t38 = _mm512_set1_pd(0.55901699437494745);
        const __m512d t31 = _mm512_set1_pd(0.95105651629515353);
        const __m512d t52 = _mm512_set1_pd(0.10510423526567632);
        const __m512d t119 = _mm512_set1_pd(0.21255656167002185);
        const __m512d t244 = _mm512_set1_pd(0.72654252800536112);
        const __m512d t294 = _mm512_set1_pd(0.90040404429784016);
        const __m512d t330 = _mm512_set1_pd(0.4452286853085361);
        const __m512d t1 = _mm512_set1_pd(0.9945218953682734);
        const __m512d t72 = _mm512_set1_pd(0.97814760073380569);
        const __m512d t227 = _mm512_set1_pd(0.32491969623290634);
        const __m512d t236 = _mm512_set1_pd(0.80901699437494734);
        const __m512d t292 = _mm512_set1_pd(0.74314482547739413);
        const __m512d t328 = _mm512_set1_pd(0.91354545764260087);
        const __m512d t210 = _mm512_set1_pd(0.49999999999999978);
        const __m512d t0 = _mm512_set1_pd(0.86602540378443871);
        const __m512d t2 = lane_re_10;
        const __m512d t3 = _mm512_set1_pd(tw_re[28*(size_t)k + 18]);
        const __m512d t4 = lane_im_10;
        const __m512d t5 = _mm512_set1_pd(tw_re[28*(size_t)k + 19]);
        const __m512d t6 = _mm512_fnmadd_pd(t4, t5, _mm512_mul_pd(t2, t3));
        const __m512d t7 = _mm512_fmadd_pd(t2, t5, _mm512_mul_pd(t4, t3));
        const __m512d t8 = lane_re_7;
        const __m512d t9 = _mm512_set1_pd(tw_re[28*(size_t)k + 12]);
        const __m512d t10 = lane_im_7;
        const __m512d t11 = _mm512_set1_pd(tw_re[28*(size_t)k + 13]);
        const __m512d t12 = _mm512_fnmadd_pd(t10, t11, _mm512_mul_pd(t8, t9));
        const __m512d t13 = _mm512_fmadd_pd(t8, t11, _mm512_mul_pd(t10, t9));
        const __m512d t35 = _mm512_add_pd(t7, t13);
        const __m512d t62 = _mm512_add_pd(t6, t12);
        const __m512d t14 = _mm512_sub_pd(t12, t6);
        const __m512d t56 = _mm512_sub_pd(t13, t7);
        const __m512d t17 = lane_re_13;
        const __m512d t18 = _mm512_set1_pd(tw_re[28*(size_t)k + 24]);
        const __m512d t19 = lane_im_13;
        const __m512d t20 = _mm512_set1_pd(tw_re[28*(size_t)k + 25]);
        const __m512d t21 = _mm512_fnmadd_pd(t19, t20, _mm512_mul_pd(t17, t18));
        const __m512d t22 = _mm512_fmadd_pd(t17, t20, _mm512_mul_pd(t19, t18));
        const __m512d t23 = lane_re_4;
        const __m512d t24 = _mm512_set1_pd(tw_re[28*(size_t)k + 6]);
        const __m512d t25 = lane_im_4;
        const __m512d t26 = _mm512_set1_pd(tw_re[28*(size_t)k + 7]);
        const __m512d t27 = _mm512_fnmadd_pd(t25, t26, _mm512_mul_pd(t23, t24));
        const __m512d t28 = _mm512_fmadd_pd(t23, t26, _mm512_mul_pd(t25, t24));
        const __m512d t36 = _mm512_add_pd(t22, t28);
        const __m512d t63 = _mm512_add_pd(t21, t27);
        const __m512d t40 = _mm512_add_pd(t35, t36);
        const __m512d t66 = _mm512_add_pd(t62, t63);
        const __m512d t29 = _mm512_sub_pd(t27, t21);
        const __m512d t58 = _mm512_sub_pd(t28, t22);
        const __m512d t37 = _mm512_sub_pd(t36, t35);
        const __m512d t64 = _mm512_sub_pd(t63, t62);
        const __m512d t415 = _mm512_fmadd_pd(t15, t56, t58);
        const __m512d t422 = _mm512_fmadd_pd(t14, t15, t29);
        const __m512d t466 = _mm512_fnmadd_pd(t15, t29, t14);
        const __m512d t472 = _mm512_fnmadd_pd(t15, t58, t56);
        const __m512d t43 = lane_re_1;
        const __m512d t44 = _mm512_set1_pd(tw_re[28*(size_t)k + 1]);
        const __m512d t45 = lane_im_1;
        const __m512d t46 = _mm512_set1_pd(tw_re[28*(size_t)k + 0]);
        const __m512d t47 = _mm512_fnmadd_pd(t45, t44, _mm512_mul_pd(t43, t46));
        const __m512d t48 = _mm512_fmadd_pd(t43, t44, _mm512_mul_pd(t45, t46));
        const __m512d t417 = _mm512_fnmadd_pd(t41, t66, t47);
        const __m512d t420 = _mm512_fnmadd_pd(t40, t41, t48);
        const __m512d t591 = _mm512_fmadd_pd(t38, t64, t417);
        const __m512d t593 = _mm512_fmadd_pd(t37, t38, t420);
        const __m512d t626 = _mm512_fnmadd_pd(t37, t38, t420);
        const __m512d t629 = _mm512_fnmadd_pd(t38, t64, t417);
        const __m512d t655 = _mm512_fnmadd_pd(t31, t466, t626);
        const __m512d t657 = _mm512_fmadd_pd(t31, t472, t629);
        const __m512d t684 = _mm512_fnmadd_pd(t31, t415, t591);
        const __m512d t686 = _mm512_fmadd_pd(t31, t422, t593);
        const __m512d t592 = _mm512_fmadd_pd(t31, t415, t591);
        const __m512d t594 = _mm512_fnmadd_pd(t31, t422, t593);
        const __m512d t627 = _mm512_fmadd_pd(t31, t466, t626);
        const __m512d t630 = _mm512_fnmadd_pd(t31, t472, t629);
        const __m512d t798 = _mm512_fnmadd_pd(t330, t686, t684);
        const __m512d t362 = _mm512_add_pd(t47, t66);
        const __m512d t363 = _mm512_add_pd(t40, t48);
        const __m512d t602 = _mm512_fnmsub_pd(t52, t592, t594);
        const __m512d t736 = _mm512_fnmadd_pd(t52, t594, t592);
        const __m512d t754 = _mm512_fmadd_pd(t227, t627, t630);
        const __m512d t758 = _mm512_fmsub_pd(t227, t630, t627);
        const __m512d t772 = _mm512_fmadd_pd(t294, t655, t657);
        const __m512d t779 = _mm512_mul_pd(t292, _mm512_fmsub_pd(t294, t657, t655));
        const __m512d t790 = _mm512_fmadd_pd(t330, t684, t686);
        const __m512d t74 = lane_re_11;
        const __m512d t75 = _mm512_set1_pd(tw_re[28*(size_t)k + 21]);
        const __m512d t76 = lane_im_11;
        const __m512d t77 = _mm512_set1_pd(tw_re[28*(size_t)k + 20]);
        const __m512d t78 = _mm512_fnmadd_pd(t76, t75, _mm512_mul_pd(t74, t77));
        const __m512d t79 = _mm512_fmadd_pd(t74, t75, _mm512_mul_pd(t76, t77));
        const __m512d t80 = lane_re_8;
        const __m512d t81 = _mm512_set1_pd(tw_re[28*(size_t)k + 15]);
        const __m512d t82 = lane_im_8;
        const __m512d t83 = _mm512_set1_pd(tw_re[28*(size_t)k + 14]);
        const __m512d t84 = _mm512_fnmadd_pd(t82, t81, _mm512_mul_pd(t80, t83));
        const __m512d t85 = _mm512_fmadd_pd(t80, t81, _mm512_mul_pd(t82, t83));
        const __m512d t104 = _mm512_add_pd(t78, t84);
        const __m512d t127 = _mm512_add_pd(t79, t85);
        const __m512d t86 = _mm512_sub_pd(t85, t79);
        const __m512d t121 = _mm512_sub_pd(t84, t78);
        const __m512d t88 = lane_re_14;
        const __m512d t89 = _mm512_set1_pd(tw_re[28*(size_t)k + 27]);
        const __m512d t90 = lane_im_14;
        const __m512d t91 = _mm512_set1_pd(tw_re[28*(size_t)k + 26]);
        const __m512d t92 = _mm512_fnmadd_pd(t90, t89, _mm512_mul_pd(t88, t91));
        const __m512d t93 = _mm512_fmadd_pd(t88, t89, _mm512_mul_pd(t90, t91));
        const __m512d t94 = lane_re_5;
        const __m512d t95 = _mm512_set1_pd(tw_re[28*(size_t)k + 9]);
        const __m512d t96 = lane_im_5;
        const __m512d t97 = _mm512_set1_pd(tw_re[28*(size_t)k + 8]);
        const __m512d t98 = _mm512_fnmadd_pd(t96, t95, _mm512_mul_pd(t94, t97));
        const __m512d t99 = _mm512_fmadd_pd(t94, t95, _mm512_mul_pd(t96, t97));
        const __m512d t105 = _mm512_add_pd(t92, t98);
        const __m512d t128 = _mm512_add_pd(t93, t99);
        const __m512d t108 = _mm512_add_pd(t104, t105);
        const __m512d t131 = _mm512_add_pd(t127, t128);
        const __m512d t100 = _mm512_sub_pd(t99, t93);
        const __m512d t123 = _mm512_sub_pd(t98, t92);
        const __m512d t106 = _mm512_sub_pd(t105, t104);
        const __m512d t129 = _mm512_sub_pd(t128, t127);
        const __m512d t402 = _mm512_fmadd_pd(t15, t86, t100);
        const __m512d t410 = _mm512_fmadd_pd(t15, t121, t123);
        const __m512d t455 = _mm512_fnmadd_pd(t15, t123, t121);
        const __m512d t460 = _mm512_fnmadd_pd(t15, t100, t86);
        const __m512d t110 = lane_re_2;
        const __m512d t111 = _mm512_set1_pd(tw_re[28*(size_t)k + 2]);
        const __m512d t112 = lane_im_2;
        const __m512d t113 = _mm512_set1_pd(tw_re[28*(size_t)k + 3]);
        const __m512d t114 = _mm512_fnmadd_pd(t112, t113, _mm512_mul_pd(t110, t111));
        const __m512d t115 = _mm512_fmadd_pd(t110, t113, _mm512_mul_pd(t112, t111));
        const __m512d t404 = _mm512_fnmadd_pd(t41, t108, t114);
        const __m512d t408 = _mm512_fnmadd_pd(t41, t131, t115);
        const __m512d t584 = _mm512_fmadd_pd(t38, t106, t404);
        const __m512d t587 = _mm512_fmadd_pd(t38, t129, t408);
        const __m512d t619 = _mm512_fnmadd_pd(t38, t129, t408);
        const __m512d t621 = _mm512_fnmadd_pd(t38, t106, t404);
        const __m512d t585 = _mm512_fmadd_pd(t31, t402, t584);
        const __m512d t588 = _mm512_fnmadd_pd(t31, t410, t587);
        const __m512d t620 = _mm512_fmadd_pd(t31, t455, t619);
        const __m512d t622 = _mm512_fnmadd_pd(t31, t460, t621);
        const __m512d t660 = _mm512_fmadd_pd(t31, t460, t621);
        const __m512d t661 = _mm512_fnmadd_pd(t31, t455, t619);
        const __m512d t689 = _mm512_fmadd_pd(t31, t410, t587);
        const __m512d t691 = _mm512_fnmadd_pd(t31, t402, t584);
        const __m512d t734 = _mm512_fmadd_pd(t119, t585, t588);
        const __m512d t752 = _mm512_fnmadd_pd(t244, t622, t620);
        const __m512d t364 = _mm512_add_pd(t108, t114);
        const __m512d t365 = _mm512_add_pd(t115, t131);
        const __m512d t668 = _mm512_fnmsub_pd(t52, t660, t661);
        const __m512d t741 = _mm512_mul_pd(t72, _mm512_fnmadd_pd(t119, t588, t585));
        const __m512d t761 = _mm512_mul_pd(t236, _mm512_fmadd_pd(t244, t620, t622));
        const __m512d t775 = _mm512_mul_pd(t1, _mm512_fnmadd_pd(t52, t661, t660));
        const __m512d t793 = _mm512_mul_pd(t292, _mm512_fmadd_pd(t294, t689, t691));
        const __m512d t796 = _mm512_fmsub_pd(t294, t691, t689);
        const __m512d t371 = _mm512_add_pd(t362, t364);
        const __m512d t378 = _mm512_add_pd(t363, t365);
        const __m512d t742 = _mm512_fmsub_pd(t1, t602, t741);
        const __m512d t780 = _mm512_fmadd_pd(t1, t668, t779);
        const __m512d t830 = _mm512_fmsub_pd(t1, t736, _mm512_mul_pd(t72, t734));
        const __m512d t836 = _mm512_fmsub_pd(t31, t758, t761);
        const __m512d t840 = _mm512_fmsub_pd(t31, t754, _mm512_mul_pd(t236, t752));
        const __m512d t850 = _mm512_fmadd_pd(t292, t772, t775);
        const __m512d t856 = _mm512_fmadd_pd(t292, t796, _mm512_mul_pd(t328, t798));
        const __m512d t860 = _mm512_fmadd_pd(t328, t790, t793);
        const __m512d t366 = _mm512_sub_pd(t363, t365);
        const __m512d t375 = _mm512_sub_pd(t362, t364);
        const __m512d t749 = _mm512_fmadd_pd(t1, t602, t741);
        const __m512d t787 = _mm512_fnmadd_pd(t1, t668, t779);
        const __m512d t826 = _mm512_fmadd_pd(t72, t734, _mm512_mul_pd(t1, t736));
        const __m512d t834 = _mm512_fmadd_pd(t236, t752, _mm512_mul_pd(t31, t754));
        const __m512d t843 = _mm512_fmadd_pd(t31, t758, t761);
        const __m512d t846 = _mm512_fmsub_pd(t292, t772, t775);
        const __m512d t854 = _mm512_fmsub_pd(t328, t790, t793);
        const __m512d t863 = _mm512_fmsub_pd(t328, t798, _mm512_mul_pd(t292, t796));
        const __m512d t144 = lane_re_9;
        const __m512d t145 = _mm512_set1_pd(tw_re[28*(size_t)k + 16]);
        const __m512d t146 = lane_im_9;
        const __m512d t147 = _mm512_set1_pd(tw_re[28*(size_t)k + 17]);
        const __m512d t148 = _mm512_fnmadd_pd(t146, t147, _mm512_mul_pd(t144, t145));
        const __m512d t149 = _mm512_fmadd_pd(t144, t147, _mm512_mul_pd(t146, t145));
        const __m512d t150 = lane_re_6;
        const __m512d t151 = _mm512_set1_pd(tw_re[28*(size_t)k + 10]);
        const __m512d t152 = lane_im_6;
        const __m512d t153 = _mm512_set1_pd(tw_re[28*(size_t)k + 11]);
        const __m512d t154 = _mm512_fnmadd_pd(t152, t153, _mm512_mul_pd(t150, t151));
        const __m512d t155 = _mm512_fmadd_pd(t150, t153, _mm512_mul_pd(t152, t151));
        const __m512d t174 = _mm512_add_pd(t149, t155);
        const __m512d t191 = _mm512_add_pd(t148, t154);
        const __m512d t156 = _mm512_sub_pd(t154, t148);
        const __m512d t185 = _mm512_sub_pd(t155, t149);
        const __m512d t158 = lane_re_12;
        const __m512d t159 = _mm512_set1_pd(tw_re[28*(size_t)k + 22]);
        const __m512d t160 = lane_im_12;
        const __m512d t161 = _mm512_set1_pd(tw_re[28*(size_t)k + 23]);
        const __m512d t162 = _mm512_fnmadd_pd(t160, t161, _mm512_mul_pd(t158, t159));
        const __m512d t163 = _mm512_fmadd_pd(t158, t161, _mm512_mul_pd(t160, t159));
        const __m512d t164 = lane_re_3;
        const __m512d t165 = _mm512_set1_pd(tw_re[28*(size_t)k + 4]);
        const __m512d t166 = lane_im_3;
        const __m512d t167 = _mm512_set1_pd(tw_re[28*(size_t)k + 5]);
        const __m512d t168 = _mm512_fnmadd_pd(t166, t167, _mm512_mul_pd(t164, t165));
        const __m512d t169 = _mm512_fmadd_pd(t164, t167, _mm512_mul_pd(t166, t165));
        const __m512d t175 = _mm512_add_pd(t163, t169);
        const __m512d t192 = _mm512_add_pd(t162, t168);
        const __m512d t178 = _mm512_add_pd(t174, t175);
        const __m512d t195 = _mm512_add_pd(t191, t192);
        const __m512d t170 = _mm512_sub_pd(t168, t162);
        const __m512d t187 = _mm512_sub_pd(t169, t163);
        const __m512d t176 = _mm512_sub_pd(t175, t174);
        const __m512d t193 = _mm512_sub_pd(t192, t191);
        const __m512d t430 = _mm512_fmadd_pd(t15, t185, t187);
        const __m512d t446 = _mm512_fmadd_pd(t15, t156, t170);
        const __m512d t480 = _mm512_fnmadd_pd(t15, t187, t185);
        const __m512d t493 = _mm512_fnmadd_pd(t15, t170, t156);
        const __m512d t180 = lane_im_0;
        const __m512d t444 = _mm512_fnmadd_pd(t41, t178, t180);
        const __m512d t611 = _mm512_fmadd_pd(t38, t176, t444);
        const __m512d t647 = _mm512_fnmadd_pd(t38, t176, t444);
        const __m512d t369 = _mm512_add_pd(t178, t180);
        const __m512d t401 = _mm512_add_pd(t369, t378);
        const __m512d t612 = _mm512_fnmadd_pd(t31, t446, t611);
        const __m512d t874 = _mm512_add_pd(t612, t830);
        const __m512d t648 = _mm512_fmadd_pd(t31, t493, t647);
        const __m512d t876 = _mm512_add_pd(t648, t840);
        const __m512d t677 = _mm512_fnmadd_pd(t31, t493, t647);
        const __m512d t877 = _mm512_add_pd(t677, t850);
        const __m512d t707 = _mm512_fmadd_pd(t31, t446, t611);
        const __m512d t879 = _mm512_add_pd(t707, t860);
        const __m512d t564 = _mm512_fnmadd_pd(t210, t378, t369);
        const __m512d t715 = _mm512_fnmadd_pd(t0, t375, t564);
        const __m512d t725 = _mm512_fmadd_pd(t0, t375, t564);
        const __m512d t881 = _mm512_fnmadd_pd(t210, t830, t612);
        const __m512d t882 = _mm512_fnmadd_pd(t0, t749, t881);
        const __m512d t895 = _mm512_fmadd_pd(t0, t749, t881);
        const __m512d t885 = _mm512_fnmadd_pd(t210, t840, t648);
        const __m512d t886 = _mm512_fnmadd_pd(t0, t843, t885);
        const __m512d t897 = _mm512_fmadd_pd(t0, t843, t885);
        const __m512d t888 = _mm512_fnmadd_pd(t210, t850, t677);
        const __m512d t889 = _mm512_fnmadd_pd(t0, t787, t888);
        const __m512d t899 = _mm512_fmadd_pd(t0, t787, t888);
        const __m512d t892 = _mm512_fnmadd_pd(t210, t860, t707);
        const __m512d t893 = _mm512_fnmadd_pd(t0, t863, t892);
        const __m512d t901 = _mm512_fmadd_pd(t0, t863, t892);
        const __m512d t197 = lane_re_0;
        const __m512d t432 = _mm512_fnmadd_pd(t41, t195, t197);
        const __m512d t600 = _mm512_fmadd_pd(t38, t193, t432);
        const __m512d t635 = _mm512_fnmadd_pd(t38, t193, t432);
        const __m512d t370 = _mm512_add_pd(t195, t197);
        const __m512d t400 = _mm512_add_pd(t370, t371);
        _mm512_storeu_pd(&out_re[ep*(size_t)k], t400);
        _mm512_storeu_pd(&out_im[ep*(size_t)k], t401);
        const __m512d t601 = _mm512_fmadd_pd(t31, t430, t600);
        const __m512d t818 = _mm512_add_pd(t601, t742);
        _mm512_storeu_pd(&out_re[ep*((size_t)4*OLs + k)], t818);
        _mm512_storeu_pd(&out_im[ep*((size_t)4*OLs + k)], t874);
        const __m512d t636 = _mm512_fnmadd_pd(t31, t480, t635);
        const __m512d t875 = _mm512_add_pd(t636, t836);
        _mm512_storeu_pd(&out_re[ep*((size_t)3*OLs + k)], t875);
        _mm512_storeu_pd(&out_im[ep*((size_t)3*OLs + k)], t876);
        const __m512d t667 = _mm512_fmadd_pd(t31, t480, t635);
        const __m512d t822 = _mm512_add_pd(t667, t780);
        _mm512_storeu_pd(&out_re[ep*((size_t)2*OLs + k)], t822);
        _mm512_storeu_pd(&out_im[ep*((size_t)2*OLs + k)], t877);
        const __m512d t696 = _mm512_fnmadd_pd(t31, t430, t600);
        const __m512d t878 = _mm512_add_pd(t696, t856);
        _mm512_storeu_pd(&out_re[ep*((size_t)1*OLs + k)], t878);
        _mm512_storeu_pd(&out_im[ep*((size_t)1*OLs + k)], t879);
        const __m512d t562 = _mm512_fnmadd_pd(t210, t371, t370);
        const __m512d t714 = _mm512_fmadd_pd(t0, t366, t562);
        _mm512_storeu_pd(&out_re[ep*((size_t)10*OLs + k)], t714);
        _mm512_storeu_pd(&out_im[ep*((size_t)10*OLs + k)], t715);
        const __m512d t724 = _mm512_fnmadd_pd(t0, t366, t562);
        _mm512_storeu_pd(&out_re[ep*((size_t)5*OLs + k)], t724);
        _mm512_storeu_pd(&out_im[ep*((size_t)5*OLs + k)], t725);
        const __m512d t828 = _mm512_fnmadd_pd(t210, t742, t601);
        const __m512d t880 = _mm512_fmadd_pd(t0, t826, t828);
        _mm512_storeu_pd(&out_re[ep*((size_t)14*OLs + k)], t880);
        _mm512_storeu_pd(&out_im[ep*((size_t)14*OLs + k)], t882);
        const __m512d t894 = _mm512_fnmadd_pd(t0, t826, t828);
        _mm512_storeu_pd(&out_re[ep*((size_t)9*OLs + k)], t894);
        _mm512_storeu_pd(&out_im[ep*((size_t)9*OLs + k)], t895);
        const __m512d t848 = _mm512_fnmadd_pd(t210, t780, t667);
        const __m512d t887 = _mm512_fmadd_pd(t0, t846, t848);
        _mm512_storeu_pd(&out_re[ep*((size_t)12*OLs + k)], t887);
        _mm512_storeu_pd(&out_im[ep*((size_t)12*OLs + k)], t889);
        const __m512d t898 = _mm512_fnmadd_pd(t0, t846, t848);
        _mm512_storeu_pd(&out_re[ep*((size_t)7*OLs + k)], t898);
        _mm512_storeu_pd(&out_im[ep*((size_t)7*OLs + k)], t899);
        const __m512d t883 = _mm512_fnmadd_pd(t210, t836, t636);
        const __m512d t884 = _mm512_fmadd_pd(t0, t834, t883);
        _mm512_storeu_pd(&out_re[ep*((size_t)13*OLs + k)], t884);
        _mm512_storeu_pd(&out_im[ep*((size_t)13*OLs + k)], t886);
        const __m512d t896 = _mm512_fnmadd_pd(t0, t834, t883);
        _mm512_storeu_pd(&out_re[ep*((size_t)8*OLs + k)], t896);
        _mm512_storeu_pd(&out_im[ep*((size_t)8*OLs + k)], t897);
        const __m512d t890 = _mm512_fnmadd_pd(t210, t856, t696);
        const __m512d t891 = _mm512_fmadd_pd(t0, t854, t890);
        _mm512_storeu_pd(&out_re[ep*((size_t)11*OLs + k)], t891);
        _mm512_storeu_pd(&out_im[ep*((size_t)11*OLs + k)], t893);
        const __m512d t900 = _mm512_fnmadd_pd(t0, t854, t890);
        _mm512_storeu_pd(&out_re[ep*((size_t)6*OLs + k)], t900);
        _mm512_storeu_pd(&out_im[ep*((size_t)6*OLs + k)], t901);
    }
    }
}

__attribute__((target("avx512f")))
void radix15_ztv_tlfi_bwd_avx512(
    const double *in_re, const double *in_im, double *out_re, double *out_im,
    const double *tw_re, const size_t *rb, size_t Ls, size_t Gs, size_t OLs, size_t count, size_t ep, size_t nb, size_t gp)
{
    (void)rb;
    for (size_t g = 0; g < Gs; g++)
        _ztvtlfi15b_body(in_re + g * 120 * Ls, in_im + g * 120 * Ls, out_re + g * ep * 15 * OLs, out_im + g * ep * 15 * OLs, tw_re, Ls, OLs, ep, nb, gp, count);
}
