/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix15_ztv_tlfi_bwd_avx2 - the last stage of ZTURN-T, of radix 15: combines 15 runs of the
 * work plane and stores the output in natural order, with a prefetch of the destination.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   The combination is that of a middle stage: for each of the `count` columns of a run of Ls
 *   elements, leg l, for l = 1..14, is multiplied by its twiddle, and then the backward DFT of
 *   the 15 legs is taken. But the output leaves the plane: output p of column k goes to the
 *   caller's output, with the outputs OLs apart, which is natural order. Not normalized.
 *   tw_re is one stream for the stage: for each group of 4 columns, 14 records of 4 cosines and
 *   then 4 sines. The twiddle varies along a run and is the same in every group, so the stream
 *   starts again for each group. The caller passes the table conjugated. tw_im is not used.
 *   This is the kernel for a transform in place. The destination is then the caller's array,
 *   which left the cache while the plane was worked on, and a store into it would wait for its
 *   line. So before each group of columns the kernel prefetches the lines that it will write 4
 *   groups later. The arithmetic is that of tlf, bit for bit.
 *   A kernel of the split library, for a batch of 4 transforms side by side: one vector holds one
 *   element of all the transforms, so nothing is turned and the twiddles are broadcast. An
 *   element of the caller's arrays is a number of values that the caller passes; in the work
 *   plane it is 4.
 *   count must be a multiple of 4: the loop takes 4 columns for each iteration.
 *
 * Figures, one iteration of the column loop: 4 columns
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             239: 56 add/sub, 39 mul, 144 fused multiply-add, 0 sign flips
 *   shuffles               0
 *   loads / stores         30 / 30, and 28 broadcasts of a scalar
 *   prefetches             30
 *   values alive at once   53 at most, in the order written
 *   stack, GCC 16.2 -O3    52 stores, 69 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 15 --zp-tvlfib --isa avx2 --uarch raptor_lake_avx2 --emit-c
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
        double *out_re = out_re0 + g * 4, *out_im = out_im0 + g * 4;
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
        const __m256d lane_re_0 = _mm256_loadu_pd(&in_re[4*(size_t)k]);
        const __m256d lane_im_0 = _mm256_loadu_pd(&in_im[4*(size_t)k]);
        const __m256d lane_re_1 = _mm256_loadu_pd(&in_re[4*((size_t)1*Ls + k)]);
        const __m256d lane_im_1 = _mm256_loadu_pd(&in_im[4*((size_t)1*Ls + k)]);
        const __m256d lane_re_2 = _mm256_loadu_pd(&in_re[4*((size_t)2*Ls + k)]);
        const __m256d lane_im_2 = _mm256_loadu_pd(&in_im[4*((size_t)2*Ls + k)]);
        const __m256d lane_re_3 = _mm256_loadu_pd(&in_re[4*((size_t)3*Ls + k)]);
        const __m256d lane_im_3 = _mm256_loadu_pd(&in_im[4*((size_t)3*Ls + k)]);
        const __m256d lane_re_4 = _mm256_loadu_pd(&in_re[4*((size_t)4*Ls + k)]);
        const __m256d lane_im_4 = _mm256_loadu_pd(&in_im[4*((size_t)4*Ls + k)]);
        const __m256d lane_re_5 = _mm256_loadu_pd(&in_re[4*((size_t)5*Ls + k)]);
        const __m256d lane_im_5 = _mm256_loadu_pd(&in_im[4*((size_t)5*Ls + k)]);
        const __m256d lane_re_6 = _mm256_loadu_pd(&in_re[4*((size_t)6*Ls + k)]);
        const __m256d lane_im_6 = _mm256_loadu_pd(&in_im[4*((size_t)6*Ls + k)]);
        const __m256d lane_re_7 = _mm256_loadu_pd(&in_re[4*((size_t)7*Ls + k)]);
        const __m256d lane_im_7 = _mm256_loadu_pd(&in_im[4*((size_t)7*Ls + k)]);
        const __m256d lane_re_8 = _mm256_loadu_pd(&in_re[4*((size_t)8*Ls + k)]);
        const __m256d lane_im_8 = _mm256_loadu_pd(&in_im[4*((size_t)8*Ls + k)]);
        const __m256d lane_re_9 = _mm256_loadu_pd(&in_re[4*((size_t)9*Ls + k)]);
        const __m256d lane_im_9 = _mm256_loadu_pd(&in_im[4*((size_t)9*Ls + k)]);
        const __m256d lane_re_10 = _mm256_loadu_pd(&in_re[4*((size_t)10*Ls + k)]);
        const __m256d lane_im_10 = _mm256_loadu_pd(&in_im[4*((size_t)10*Ls + k)]);
        const __m256d lane_re_11 = _mm256_loadu_pd(&in_re[4*((size_t)11*Ls + k)]);
        const __m256d lane_im_11 = _mm256_loadu_pd(&in_im[4*((size_t)11*Ls + k)]);
        const __m256d lane_re_12 = _mm256_loadu_pd(&in_re[4*((size_t)12*Ls + k)]);
        const __m256d lane_im_12 = _mm256_loadu_pd(&in_im[4*((size_t)12*Ls + k)]);
        const __m256d lane_re_13 = _mm256_loadu_pd(&in_re[4*((size_t)13*Ls + k)]);
        const __m256d lane_im_13 = _mm256_loadu_pd(&in_im[4*((size_t)13*Ls + k)]);
        const __m256d lane_re_14 = _mm256_loadu_pd(&in_re[4*((size_t)14*Ls + k)]);
        const __m256d lane_im_14 = _mm256_loadu_pd(&in_im[4*((size_t)14*Ls + k)]);
        /* zturn-ts lane-major store edge (element pitch ep) */
        /* SU-scheduled body (pipeline) */
        const __m256d t41 = _mm256_set1_pd(0.25);
        const __m256d t15 = _mm256_set1_pd(0.6180339887498949);
        const __m256d t38 = _mm256_set1_pd(0.55901699437494745);
        const __m256d t31 = _mm256_set1_pd(0.95105651629515353);
        const __m256d t52 = _mm256_set1_pd(0.10510423526567632);
        const __m256d t119 = _mm256_set1_pd(0.21255656167002185);
        const __m256d t244 = _mm256_set1_pd(0.72654252800536112);
        const __m256d t294 = _mm256_set1_pd(0.90040404429784016);
        const __m256d t330 = _mm256_set1_pd(0.4452286853085361);
        const __m256d t1 = _mm256_set1_pd(0.9945218953682734);
        const __m256d t72 = _mm256_set1_pd(0.97814760073380569);
        const __m256d t227 = _mm256_set1_pd(0.32491969623290634);
        const __m256d t236 = _mm256_set1_pd(0.80901699437494734);
        const __m256d t292 = _mm256_set1_pd(0.74314482547739413);
        const __m256d t328 = _mm256_set1_pd(0.91354545764260087);
        const __m256d t210 = _mm256_set1_pd(0.49999999999999978);
        const __m256d t0 = _mm256_set1_pd(0.86602540378443871);
        const __m256d t2 = lane_re_10;
        const __m256d t3 = _mm256_set1_pd(tw_re[28*(size_t)k + 18]);
        const __m256d t4 = lane_im_10;
        const __m256d t5 = _mm256_set1_pd(tw_re[28*(size_t)k + 19]);
        const __m256d t6 = _mm256_fnmadd_pd(t4, t5, _mm256_mul_pd(t2, t3));
        const __m256d t7 = _mm256_fmadd_pd(t2, t5, _mm256_mul_pd(t4, t3));
        const __m256d t8 = lane_re_7;
        const __m256d t9 = _mm256_set1_pd(tw_re[28*(size_t)k + 12]);
        const __m256d t10 = lane_im_7;
        const __m256d t11 = _mm256_set1_pd(tw_re[28*(size_t)k + 13]);
        const __m256d t12 = _mm256_fnmadd_pd(t10, t11, _mm256_mul_pd(t8, t9));
        const __m256d t13 = _mm256_fmadd_pd(t8, t11, _mm256_mul_pd(t10, t9));
        const __m256d t35 = _mm256_add_pd(t7, t13);
        const __m256d t62 = _mm256_add_pd(t6, t12);
        const __m256d t14 = _mm256_sub_pd(t12, t6);
        const __m256d t56 = _mm256_sub_pd(t13, t7);
        const __m256d t17 = lane_re_13;
        const __m256d t18 = _mm256_set1_pd(tw_re[28*(size_t)k + 24]);
        const __m256d t19 = lane_im_13;
        const __m256d t20 = _mm256_set1_pd(tw_re[28*(size_t)k + 25]);
        const __m256d t21 = _mm256_fnmadd_pd(t19, t20, _mm256_mul_pd(t17, t18));
        const __m256d t22 = _mm256_fmadd_pd(t17, t20, _mm256_mul_pd(t19, t18));
        const __m256d t23 = lane_re_4;
        const __m256d t24 = _mm256_set1_pd(tw_re[28*(size_t)k + 6]);
        const __m256d t25 = lane_im_4;
        const __m256d t26 = _mm256_set1_pd(tw_re[28*(size_t)k + 7]);
        const __m256d t27 = _mm256_fnmadd_pd(t25, t26, _mm256_mul_pd(t23, t24));
        const __m256d t28 = _mm256_fmadd_pd(t23, t26, _mm256_mul_pd(t25, t24));
        const __m256d t36 = _mm256_add_pd(t22, t28);
        const __m256d t63 = _mm256_add_pd(t21, t27);
        const __m256d t40 = _mm256_add_pd(t35, t36);
        const __m256d t66 = _mm256_add_pd(t62, t63);
        const __m256d t29 = _mm256_sub_pd(t27, t21);
        const __m256d t58 = _mm256_sub_pd(t28, t22);
        const __m256d t37 = _mm256_sub_pd(t36, t35);
        const __m256d t64 = _mm256_sub_pd(t63, t62);
        const __m256d t415 = _mm256_fmadd_pd(t15, t56, t58);
        const __m256d t422 = _mm256_fmadd_pd(t14, t15, t29);
        const __m256d t466 = _mm256_fnmadd_pd(t15, t29, t14);
        const __m256d t472 = _mm256_fnmadd_pd(t15, t58, t56);
        const __m256d t43 = lane_re_1;
        const __m256d t44 = _mm256_set1_pd(tw_re[28*(size_t)k + 1]);
        const __m256d t45 = lane_im_1;
        const __m256d t46 = _mm256_set1_pd(tw_re[28*(size_t)k + 0]);
        const __m256d t47 = _mm256_fnmadd_pd(t45, t44, _mm256_mul_pd(t43, t46));
        const __m256d t48 = _mm256_fmadd_pd(t43, t44, _mm256_mul_pd(t45, t46));
        const __m256d t417 = _mm256_fnmadd_pd(t41, t66, t47);
        const __m256d t420 = _mm256_fnmadd_pd(t40, t41, t48);
        const __m256d t591 = _mm256_fmadd_pd(t38, t64, t417);
        const __m256d t593 = _mm256_fmadd_pd(t37, t38, t420);
        const __m256d t626 = _mm256_fnmadd_pd(t37, t38, t420);
        const __m256d t629 = _mm256_fnmadd_pd(t38, t64, t417);
        const __m256d t655 = _mm256_fnmadd_pd(t31, t466, t626);
        const __m256d t657 = _mm256_fmadd_pd(t31, t472, t629);
        const __m256d t684 = _mm256_fnmadd_pd(t31, t415, t591);
        const __m256d t686 = _mm256_fmadd_pd(t31, t422, t593);
        const __m256d t592 = _mm256_fmadd_pd(t31, t415, t591);
        const __m256d t594 = _mm256_fnmadd_pd(t31, t422, t593);
        const __m256d t627 = _mm256_fmadd_pd(t31, t466, t626);
        const __m256d t630 = _mm256_fnmadd_pd(t31, t472, t629);
        const __m256d t798 = _mm256_fnmadd_pd(t330, t686, t684);
        const __m256d t362 = _mm256_add_pd(t47, t66);
        const __m256d t363 = _mm256_add_pd(t40, t48);
        const __m256d t602 = _mm256_fnmsub_pd(t52, t592, t594);
        const __m256d t736 = _mm256_fnmadd_pd(t52, t594, t592);
        const __m256d t754 = _mm256_fmadd_pd(t227, t627, t630);
        const __m256d t758 = _mm256_fmsub_pd(t227, t630, t627);
        const __m256d t772 = _mm256_fmadd_pd(t294, t655, t657);
        const __m256d t779 = _mm256_mul_pd(t292, _mm256_fmsub_pd(t294, t657, t655));
        const __m256d t790 = _mm256_fmadd_pd(t330, t684, t686);
        const __m256d t74 = lane_re_11;
        const __m256d t75 = _mm256_set1_pd(tw_re[28*(size_t)k + 21]);
        const __m256d t76 = lane_im_11;
        const __m256d t77 = _mm256_set1_pd(tw_re[28*(size_t)k + 20]);
        const __m256d t78 = _mm256_fnmadd_pd(t76, t75, _mm256_mul_pd(t74, t77));
        const __m256d t79 = _mm256_fmadd_pd(t74, t75, _mm256_mul_pd(t76, t77));
        const __m256d t80 = lane_re_8;
        const __m256d t81 = _mm256_set1_pd(tw_re[28*(size_t)k + 15]);
        const __m256d t82 = lane_im_8;
        const __m256d t83 = _mm256_set1_pd(tw_re[28*(size_t)k + 14]);
        const __m256d t84 = _mm256_fnmadd_pd(t82, t81, _mm256_mul_pd(t80, t83));
        const __m256d t85 = _mm256_fmadd_pd(t80, t81, _mm256_mul_pd(t82, t83));
        const __m256d t104 = _mm256_add_pd(t78, t84);
        const __m256d t127 = _mm256_add_pd(t79, t85);
        const __m256d t86 = _mm256_sub_pd(t85, t79);
        const __m256d t121 = _mm256_sub_pd(t84, t78);
        const __m256d t88 = lane_re_14;
        const __m256d t89 = _mm256_set1_pd(tw_re[28*(size_t)k + 27]);
        const __m256d t90 = lane_im_14;
        const __m256d t91 = _mm256_set1_pd(tw_re[28*(size_t)k + 26]);
        const __m256d t92 = _mm256_fnmadd_pd(t90, t89, _mm256_mul_pd(t88, t91));
        const __m256d t93 = _mm256_fmadd_pd(t88, t89, _mm256_mul_pd(t90, t91));
        const __m256d t94 = lane_re_5;
        const __m256d t95 = _mm256_set1_pd(tw_re[28*(size_t)k + 9]);
        const __m256d t96 = lane_im_5;
        const __m256d t97 = _mm256_set1_pd(tw_re[28*(size_t)k + 8]);
        const __m256d t98 = _mm256_fnmadd_pd(t96, t95, _mm256_mul_pd(t94, t97));
        const __m256d t99 = _mm256_fmadd_pd(t94, t95, _mm256_mul_pd(t96, t97));
        const __m256d t105 = _mm256_add_pd(t92, t98);
        const __m256d t128 = _mm256_add_pd(t93, t99);
        const __m256d t108 = _mm256_add_pd(t104, t105);
        const __m256d t131 = _mm256_add_pd(t127, t128);
        const __m256d t100 = _mm256_sub_pd(t99, t93);
        const __m256d t123 = _mm256_sub_pd(t98, t92);
        const __m256d t106 = _mm256_sub_pd(t105, t104);
        const __m256d t129 = _mm256_sub_pd(t128, t127);
        const __m256d t402 = _mm256_fmadd_pd(t15, t86, t100);
        const __m256d t410 = _mm256_fmadd_pd(t15, t121, t123);
        const __m256d t455 = _mm256_fnmadd_pd(t15, t123, t121);
        const __m256d t460 = _mm256_fnmadd_pd(t15, t100, t86);
        const __m256d t110 = lane_re_2;
        const __m256d t111 = _mm256_set1_pd(tw_re[28*(size_t)k + 2]);
        const __m256d t112 = lane_im_2;
        const __m256d t113 = _mm256_set1_pd(tw_re[28*(size_t)k + 3]);
        const __m256d t114 = _mm256_fnmadd_pd(t112, t113, _mm256_mul_pd(t110, t111));
        const __m256d t115 = _mm256_fmadd_pd(t110, t113, _mm256_mul_pd(t112, t111));
        const __m256d t404 = _mm256_fnmadd_pd(t41, t108, t114);
        const __m256d t408 = _mm256_fnmadd_pd(t41, t131, t115);
        const __m256d t584 = _mm256_fmadd_pd(t38, t106, t404);
        const __m256d t587 = _mm256_fmadd_pd(t38, t129, t408);
        const __m256d t619 = _mm256_fnmadd_pd(t38, t129, t408);
        const __m256d t621 = _mm256_fnmadd_pd(t38, t106, t404);
        const __m256d t585 = _mm256_fmadd_pd(t31, t402, t584);
        const __m256d t588 = _mm256_fnmadd_pd(t31, t410, t587);
        const __m256d t620 = _mm256_fmadd_pd(t31, t455, t619);
        const __m256d t622 = _mm256_fnmadd_pd(t31, t460, t621);
        const __m256d t660 = _mm256_fmadd_pd(t31, t460, t621);
        const __m256d t661 = _mm256_fnmadd_pd(t31, t455, t619);
        const __m256d t689 = _mm256_fmadd_pd(t31, t410, t587);
        const __m256d t691 = _mm256_fnmadd_pd(t31, t402, t584);
        const __m256d t734 = _mm256_fmadd_pd(t119, t585, t588);
        const __m256d t752 = _mm256_fnmadd_pd(t244, t622, t620);
        const __m256d t364 = _mm256_add_pd(t108, t114);
        const __m256d t365 = _mm256_add_pd(t115, t131);
        const __m256d t668 = _mm256_fnmsub_pd(t52, t660, t661);
        const __m256d t741 = _mm256_mul_pd(t72, _mm256_fnmadd_pd(t119, t588, t585));
        const __m256d t761 = _mm256_mul_pd(t236, _mm256_fmadd_pd(t244, t620, t622));
        const __m256d t775 = _mm256_mul_pd(t1, _mm256_fnmadd_pd(t52, t661, t660));
        const __m256d t793 = _mm256_mul_pd(t292, _mm256_fmadd_pd(t294, t689, t691));
        const __m256d t796 = _mm256_fmsub_pd(t294, t691, t689);
        const __m256d t371 = _mm256_add_pd(t362, t364);
        const __m256d t378 = _mm256_add_pd(t363, t365);
        const __m256d t742 = _mm256_fmsub_pd(t1, t602, t741);
        const __m256d t780 = _mm256_fmadd_pd(t1, t668, t779);
        const __m256d t830 = _mm256_fmsub_pd(t1, t736, _mm256_mul_pd(t72, t734));
        const __m256d t836 = _mm256_fmsub_pd(t31, t758, t761);
        const __m256d t840 = _mm256_fmsub_pd(t31, t754, _mm256_mul_pd(t236, t752));
        const __m256d t850 = _mm256_fmadd_pd(t292, t772, t775);
        const __m256d t856 = _mm256_fmadd_pd(t292, t796, _mm256_mul_pd(t328, t798));
        const __m256d t860 = _mm256_fmadd_pd(t328, t790, t793);
        const __m256d t366 = _mm256_sub_pd(t363, t365);
        const __m256d t375 = _mm256_sub_pd(t362, t364);
        const __m256d t749 = _mm256_fmadd_pd(t1, t602, t741);
        const __m256d t787 = _mm256_fnmadd_pd(t1, t668, t779);
        const __m256d t826 = _mm256_fmadd_pd(t72, t734, _mm256_mul_pd(t1, t736));
        const __m256d t834 = _mm256_fmadd_pd(t236, t752, _mm256_mul_pd(t31, t754));
        const __m256d t843 = _mm256_fmadd_pd(t31, t758, t761);
        const __m256d t846 = _mm256_fmsub_pd(t292, t772, t775);
        const __m256d t854 = _mm256_fmsub_pd(t328, t790, t793);
        const __m256d t863 = _mm256_fmsub_pd(t328, t798, _mm256_mul_pd(t292, t796));
        const __m256d t144 = lane_re_9;
        const __m256d t145 = _mm256_set1_pd(tw_re[28*(size_t)k + 16]);
        const __m256d t146 = lane_im_9;
        const __m256d t147 = _mm256_set1_pd(tw_re[28*(size_t)k + 17]);
        const __m256d t148 = _mm256_fnmadd_pd(t146, t147, _mm256_mul_pd(t144, t145));
        const __m256d t149 = _mm256_fmadd_pd(t144, t147, _mm256_mul_pd(t146, t145));
        const __m256d t150 = lane_re_6;
        const __m256d t151 = _mm256_set1_pd(tw_re[28*(size_t)k + 10]);
        const __m256d t152 = lane_im_6;
        const __m256d t153 = _mm256_set1_pd(tw_re[28*(size_t)k + 11]);
        const __m256d t154 = _mm256_fnmadd_pd(t152, t153, _mm256_mul_pd(t150, t151));
        const __m256d t155 = _mm256_fmadd_pd(t150, t153, _mm256_mul_pd(t152, t151));
        const __m256d t174 = _mm256_add_pd(t149, t155);
        const __m256d t191 = _mm256_add_pd(t148, t154);
        const __m256d t156 = _mm256_sub_pd(t154, t148);
        const __m256d t185 = _mm256_sub_pd(t155, t149);
        const __m256d t158 = lane_re_12;
        const __m256d t159 = _mm256_set1_pd(tw_re[28*(size_t)k + 22]);
        const __m256d t160 = lane_im_12;
        const __m256d t161 = _mm256_set1_pd(tw_re[28*(size_t)k + 23]);
        const __m256d t162 = _mm256_fnmadd_pd(t160, t161, _mm256_mul_pd(t158, t159));
        const __m256d t163 = _mm256_fmadd_pd(t158, t161, _mm256_mul_pd(t160, t159));
        const __m256d t164 = lane_re_3;
        const __m256d t165 = _mm256_set1_pd(tw_re[28*(size_t)k + 4]);
        const __m256d t166 = lane_im_3;
        const __m256d t167 = _mm256_set1_pd(tw_re[28*(size_t)k + 5]);
        const __m256d t168 = _mm256_fnmadd_pd(t166, t167, _mm256_mul_pd(t164, t165));
        const __m256d t169 = _mm256_fmadd_pd(t164, t167, _mm256_mul_pd(t166, t165));
        const __m256d t175 = _mm256_add_pd(t163, t169);
        const __m256d t192 = _mm256_add_pd(t162, t168);
        const __m256d t178 = _mm256_add_pd(t174, t175);
        const __m256d t195 = _mm256_add_pd(t191, t192);
        const __m256d t170 = _mm256_sub_pd(t168, t162);
        const __m256d t187 = _mm256_sub_pd(t169, t163);
        const __m256d t176 = _mm256_sub_pd(t175, t174);
        const __m256d t193 = _mm256_sub_pd(t192, t191);
        const __m256d t430 = _mm256_fmadd_pd(t15, t185, t187);
        const __m256d t446 = _mm256_fmadd_pd(t15, t156, t170);
        const __m256d t480 = _mm256_fnmadd_pd(t15, t187, t185);
        const __m256d t493 = _mm256_fnmadd_pd(t15, t170, t156);
        const __m256d t180 = lane_im_0;
        const __m256d t444 = _mm256_fnmadd_pd(t41, t178, t180);
        const __m256d t611 = _mm256_fmadd_pd(t38, t176, t444);
        const __m256d t647 = _mm256_fnmadd_pd(t38, t176, t444);
        const __m256d t369 = _mm256_add_pd(t178, t180);
        const __m256d t401 = _mm256_add_pd(t369, t378);
        const __m256d t612 = _mm256_fnmadd_pd(t31, t446, t611);
        const __m256d t874 = _mm256_add_pd(t612, t830);
        const __m256d t648 = _mm256_fmadd_pd(t31, t493, t647);
        const __m256d t876 = _mm256_add_pd(t648, t840);
        const __m256d t677 = _mm256_fnmadd_pd(t31, t493, t647);
        const __m256d t877 = _mm256_add_pd(t677, t850);
        const __m256d t707 = _mm256_fmadd_pd(t31, t446, t611);
        const __m256d t879 = _mm256_add_pd(t707, t860);
        const __m256d t564 = _mm256_fnmadd_pd(t210, t378, t369);
        const __m256d t715 = _mm256_fnmadd_pd(t0, t375, t564);
        const __m256d t725 = _mm256_fmadd_pd(t0, t375, t564);
        const __m256d t881 = _mm256_fnmadd_pd(t210, t830, t612);
        const __m256d t882 = _mm256_fnmadd_pd(t0, t749, t881);
        const __m256d t895 = _mm256_fmadd_pd(t0, t749, t881);
        const __m256d t885 = _mm256_fnmadd_pd(t210, t840, t648);
        const __m256d t886 = _mm256_fnmadd_pd(t0, t843, t885);
        const __m256d t897 = _mm256_fmadd_pd(t0, t843, t885);
        const __m256d t888 = _mm256_fnmadd_pd(t210, t850, t677);
        const __m256d t889 = _mm256_fnmadd_pd(t0, t787, t888);
        const __m256d t899 = _mm256_fmadd_pd(t0, t787, t888);
        const __m256d t892 = _mm256_fnmadd_pd(t210, t860, t707);
        const __m256d t893 = _mm256_fnmadd_pd(t0, t863, t892);
        const __m256d t901 = _mm256_fmadd_pd(t0, t863, t892);
        const __m256d t197 = lane_re_0;
        const __m256d t432 = _mm256_fnmadd_pd(t41, t195, t197);
        const __m256d t600 = _mm256_fmadd_pd(t38, t193, t432);
        const __m256d t635 = _mm256_fnmadd_pd(t38, t193, t432);
        const __m256d t370 = _mm256_add_pd(t195, t197);
        const __m256d t400 = _mm256_add_pd(t370, t371);
        _mm256_storeu_pd(&out_re[ep*(size_t)k], t400);
        _mm256_storeu_pd(&out_im[ep*(size_t)k], t401);
        const __m256d t601 = _mm256_fmadd_pd(t31, t430, t600);
        const __m256d t818 = _mm256_add_pd(t601, t742);
        _mm256_storeu_pd(&out_re[ep*((size_t)4*OLs + k)], t818);
        _mm256_storeu_pd(&out_im[ep*((size_t)4*OLs + k)], t874);
        const __m256d t636 = _mm256_fnmadd_pd(t31, t480, t635);
        const __m256d t875 = _mm256_add_pd(t636, t836);
        _mm256_storeu_pd(&out_re[ep*((size_t)3*OLs + k)], t875);
        _mm256_storeu_pd(&out_im[ep*((size_t)3*OLs + k)], t876);
        const __m256d t667 = _mm256_fmadd_pd(t31, t480, t635);
        const __m256d t822 = _mm256_add_pd(t667, t780);
        _mm256_storeu_pd(&out_re[ep*((size_t)2*OLs + k)], t822);
        _mm256_storeu_pd(&out_im[ep*((size_t)2*OLs + k)], t877);
        const __m256d t696 = _mm256_fnmadd_pd(t31, t430, t600);
        const __m256d t878 = _mm256_add_pd(t696, t856);
        _mm256_storeu_pd(&out_re[ep*((size_t)1*OLs + k)], t878);
        _mm256_storeu_pd(&out_im[ep*((size_t)1*OLs + k)], t879);
        const __m256d t562 = _mm256_fnmadd_pd(t210, t371, t370);
        const __m256d t714 = _mm256_fmadd_pd(t0, t366, t562);
        _mm256_storeu_pd(&out_re[ep*((size_t)10*OLs + k)], t714);
        _mm256_storeu_pd(&out_im[ep*((size_t)10*OLs + k)], t715);
        const __m256d t724 = _mm256_fnmadd_pd(t0, t366, t562);
        _mm256_storeu_pd(&out_re[ep*((size_t)5*OLs + k)], t724);
        _mm256_storeu_pd(&out_im[ep*((size_t)5*OLs + k)], t725);
        const __m256d t828 = _mm256_fnmadd_pd(t210, t742, t601);
        const __m256d t880 = _mm256_fmadd_pd(t0, t826, t828);
        _mm256_storeu_pd(&out_re[ep*((size_t)14*OLs + k)], t880);
        _mm256_storeu_pd(&out_im[ep*((size_t)14*OLs + k)], t882);
        const __m256d t894 = _mm256_fnmadd_pd(t0, t826, t828);
        _mm256_storeu_pd(&out_re[ep*((size_t)9*OLs + k)], t894);
        _mm256_storeu_pd(&out_im[ep*((size_t)9*OLs + k)], t895);
        const __m256d t848 = _mm256_fnmadd_pd(t210, t780, t667);
        const __m256d t887 = _mm256_fmadd_pd(t0, t846, t848);
        _mm256_storeu_pd(&out_re[ep*((size_t)12*OLs + k)], t887);
        _mm256_storeu_pd(&out_im[ep*((size_t)12*OLs + k)], t889);
        const __m256d t898 = _mm256_fnmadd_pd(t0, t846, t848);
        _mm256_storeu_pd(&out_re[ep*((size_t)7*OLs + k)], t898);
        _mm256_storeu_pd(&out_im[ep*((size_t)7*OLs + k)], t899);
        const __m256d t883 = _mm256_fnmadd_pd(t210, t836, t636);
        const __m256d t884 = _mm256_fmadd_pd(t0, t834, t883);
        _mm256_storeu_pd(&out_re[ep*((size_t)13*OLs + k)], t884);
        _mm256_storeu_pd(&out_im[ep*((size_t)13*OLs + k)], t886);
        const __m256d t896 = _mm256_fnmadd_pd(t0, t834, t883);
        _mm256_storeu_pd(&out_re[ep*((size_t)8*OLs + k)], t896);
        _mm256_storeu_pd(&out_im[ep*((size_t)8*OLs + k)], t897);
        const __m256d t890 = _mm256_fnmadd_pd(t210, t856, t696);
        const __m256d t891 = _mm256_fmadd_pd(t0, t854, t890);
        _mm256_storeu_pd(&out_re[ep*((size_t)11*OLs + k)], t891);
        _mm256_storeu_pd(&out_im[ep*((size_t)11*OLs + k)], t893);
        const __m256d t900 = _mm256_fnmadd_pd(t0, t854, t890);
        _mm256_storeu_pd(&out_re[ep*((size_t)6*OLs + k)], t900);
        _mm256_storeu_pd(&out_im[ep*((size_t)6*OLs + k)], t901);
    }
    }
}

__attribute__((target("avx2,fma")))
void radix15_ztv_tlfi_bwd_avx2(
    const double *in_re, const double *in_im, double *out_re, double *out_im,
    const double *tw_re, const size_t *rb, size_t Ls, size_t Gs, size_t OLs, size_t count, size_t ep, size_t nb, size_t gp)
{
    (void)rb;
    for (size_t g = 0; g < Gs; g++)
        _ztvtlfi15b_body(in_re + g * 60 * Ls, in_im + g * 60 * Ls, out_re + g * ep * 15 * OLs, out_im + g * ep * 15 * OLs, tw_re, Ls, OLs, ep, nb, gp, count);
}
