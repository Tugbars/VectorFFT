/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix9_ztv_tlfi_bwd_avx2 - the last stage of ZTURN-T, of radix 9: combines 9 runs of the work
 * plane and stores the output in natural order, with a prefetch of the destination.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   The combination is that of a middle stage: for each of the `count` columns of a run of Ls
 *   elements, leg l, for l = 1..8, is multiplied by its twiddle, and then the backward DFT of the
 *   9 legs is taken. But the output leaves the plane: output p of column k goes to the caller's
 *   output, with the outputs OLs apart, which is natural order. Not normalized.
 *   tw_re is one stream for the stage: for each group of 4 columns, 8 records of 4 cosines and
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
 *   arithmetic             132: 42 add/sub, 22 mul, 68 fused multiply-add, 0 sign flips
 *   shuffles               0
 *   loads / stores         18 / 18, and 16 broadcasts of a scalar
 *   prefetches             18
 *   values alive at once   30 at most, in the order written
 *   stack, GCC 16.2 -O3    16 stores, 18 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 9 --zp-tvlfib --isa avx2 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static __attribute__((always_inline)) inline void _ztvtlfi9b_body(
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
        /* zturn-ts lane-major store edge (element pitch ep) */
        /* SU-scheduled body (pipeline) */
        const __m256d t0 = _mm256_set1_pd(0.34202014332566888);
        const __m256d t30 = _mm256_set1_pd(0.98480775301220802);
        const __m256d t64 = _mm256_set1_pd(0.93969262078590832);
        const __m256d t67 = _mm256_set1_pd(0.49999999999999978);
        const __m256d t70 = _mm256_set1_pd(0.17364817766693041);
        const __m256d t73 = _mm256_set1_pd(0.76604444311897801);
        const __m256d t45 = _mm256_set1_pd(0.64278760968653925);
        const __m256d t15 = _mm256_set1_pd(0.86602540378443871);
        const __m256d t1 = lane_re_5;
        const __m256d t2 = _mm256_set1_pd(tw_re[16*(size_t)k + 9]);
        const __m256d t3 = lane_im_5;
        const __m256d t4 = _mm256_set1_pd(tw_re[16*(size_t)k + 8]);
        const __m256d t5 = _mm256_fnmadd_pd(t3, t2, _mm256_mul_pd(t1, t4));
        const __m256d t6 = _mm256_fmadd_pd(t1, t2, _mm256_mul_pd(t3, t4));
        const __m256d t7 = lane_re_4;
        const __m256d t8 = _mm256_set1_pd(tw_re[16*(size_t)k + 7]);
        const __m256d t9 = lane_im_4;
        const __m256d t10 = _mm256_set1_pd(tw_re[16*(size_t)k + 6]);
        const __m256d t11 = _mm256_fnmadd_pd(t9, t8, _mm256_mul_pd(t7, t10));
        const __m256d t12 = _mm256_fmadd_pd(t7, t8, _mm256_mul_pd(t9, t10));
        const __m256d t13 = _mm256_sub_pd(t12, t6);
        const __m256d t65 = _mm256_add_pd(t5, t11);
        const __m256d t82 = _mm256_sub_pd(t11, t5);
        const __m256d t94 = _mm256_add_pd(t6, t12);
        const __m256d t16 = lane_re_6;
        const __m256d t17 = _mm256_set1_pd(tw_re[16*(size_t)k + 11]);
        const __m256d t18 = lane_im_6;
        const __m256d t19 = _mm256_set1_pd(tw_re[16*(size_t)k + 10]);
        const __m256d t20 = _mm256_fnmadd_pd(t18, t17, _mm256_mul_pd(t16, t19));
        const __m256d t21 = _mm256_fmadd_pd(t16, t17, _mm256_mul_pd(t18, t19));
        const __m256d t22 = lane_re_3;
        const __m256d t23 = _mm256_set1_pd(tw_re[16*(size_t)k + 5]);
        const __m256d t24 = lane_im_3;
        const __m256d t25 = _mm256_set1_pd(tw_re[16*(size_t)k + 4]);
        const __m256d t26 = _mm256_fnmadd_pd(t24, t23, _mm256_mul_pd(t22, t25));
        const __m256d t27 = _mm256_fmadd_pd(t22, t23, _mm256_mul_pd(t24, t25));
        const __m256d t28 = _mm256_sub_pd(t27, t21);
        const __m256d t68 = _mm256_add_pd(t20, t26);
        const __m256d t84 = _mm256_sub_pd(t26, t20);
        const __m256d t96 = _mm256_add_pd(t21, t27);
        const __m256d t31 = lane_re_7;
        const __m256d t32 = _mm256_set1_pd(tw_re[16*(size_t)k + 13]);
        const __m256d t33 = lane_im_7;
        const __m256d t34 = _mm256_set1_pd(tw_re[16*(size_t)k + 12]);
        const __m256d t35 = _mm256_fnmadd_pd(t33, t32, _mm256_mul_pd(t31, t34));
        const __m256d t36 = _mm256_fmadd_pd(t31, t32, _mm256_mul_pd(t33, t34));
        const __m256d t37 = lane_re_2;
        const __m256d t38 = _mm256_set1_pd(tw_re[16*(size_t)k + 3]);
        const __m256d t39 = lane_im_2;
        const __m256d t40 = _mm256_set1_pd(tw_re[16*(size_t)k + 2]);
        const __m256d t41 = _mm256_fnmadd_pd(t39, t38, _mm256_mul_pd(t37, t40));
        const __m256d t42 = _mm256_fmadd_pd(t37, t38, _mm256_mul_pd(t39, t40));
        const __m256d t43 = _mm256_sub_pd(t42, t36);
        const __m256d t86 = _mm256_sub_pd(t41, t35);
        const __m256d t71 = _mm256_add_pd(t35, t41);
        const __m256d t98 = _mm256_add_pd(t36, t42);
        const __m256d t46 = lane_re_8;
        const __m256d t47 = _mm256_set1_pd(tw_re[16*(size_t)k + 15]);
        const __m256d t48 = lane_im_8;
        const __m256d t49 = _mm256_set1_pd(tw_re[16*(size_t)k + 14]);
        const __m256d t50 = _mm256_fnmadd_pd(t48, t47, _mm256_mul_pd(t46, t49));
        const __m256d t51 = _mm256_fmadd_pd(t46, t47, _mm256_mul_pd(t48, t49));
        const __m256d t52 = lane_re_1;
        const __m256d t53 = _mm256_set1_pd(tw_re[16*(size_t)k + 1]);
        const __m256d t54 = lane_im_1;
        const __m256d t55 = _mm256_set1_pd(tw_re[16*(size_t)k + 0]);
        const __m256d t56 = _mm256_fnmadd_pd(t54, t53, _mm256_mul_pd(t52, t55));
        const __m256d t57 = _mm256_fmadd_pd(t52, t53, _mm256_mul_pd(t54, t55));
        const __m256d t58 = _mm256_sub_pd(t57, t51);
        const __m256d t74 = _mm256_add_pd(t50, t56);
        const __m256d t88 = _mm256_sub_pd(t56, t50);
        const __m256d t100 = _mm256_add_pd(t51, t57);
        const __m256d t279 = _mm256_fnmadd_pd(t0, t13, _mm256_fnmadd_pd(t15, t28, _mm256_fnmsub_pd(t45, t58, _mm256_mul_pd(t30, t43))));
        const __m256d t282 = _mm256_fnmadd_pd(t0, t82, _mm256_fnmadd_pd(t15, t84, _mm256_fnmsub_pd(t45, t88, _mm256_mul_pd(t30, t86))));
        const __m256d t289 = _mm256_fmadd_pd(t13, t45, _mm256_fmadd_pd(t15, t28, _mm256_fnmsub_pd(t30, t58, _mm256_mul_pd(t0, t43))));
        const __m256d t292 = _mm256_fmadd_pd(t45, t82, _mm256_fmadd_pd(t15, t84, _mm256_fnmsub_pd(t30, t88, _mm256_mul_pd(t0, t86))));
        const __m256d t299 = _mm256_fmadd_pd(t13, t30, _mm256_fnmadd_pd(t15, t28, _mm256_fmsub_pd(t43, t45, _mm256_mul_pd(t0, t58))));
        const __m256d t302 = _mm256_fmadd_pd(t30, t82, _mm256_fnmadd_pd(t15, t84, _mm256_fmsub_pd(t45, t86, _mm256_mul_pd(t0, t88))));
        const __m256d t322 = _mm256_sub_pd(_mm256_sub_pd(t43, t58), t13);
        const __m256d t325 = _mm256_sub_pd(_mm256_sub_pd(t86, t88), t82);
        const __m256d t76 = lane_re_0;
        const __m256d t209 = _mm256_add_pd(t65, _mm256_add_pd(t68, _mm256_add_pd(t71, _mm256_add_pd(t74, t76))));
        const __m256d t241 = _mm256_fnmadd_pd(t65, t67, _mm256_add_pd(t68, _mm256_fnmadd_pd(t67, t71, _mm256_fnmadd_pd(t67, t74, t76))));
        const __m256d t330 = _mm256_fnmadd_pd(t15, t322, t241);
        const __m256d t332 = _mm256_fmadd_pd(t15, t322, t241);
        const __m256d t277 = _mm256_fnmadd_pd(t64, t65, _mm256_fnmadd_pd(t67, t68, _mm256_fmadd_pd(t70, t71, _mm256_fmadd_pd(t73, t74, t76))));
        const __m256d t280 = _mm256_sub_pd(t277, t279);
        const __m256d t310 = _mm256_add_pd(t277, t279);
        const __m256d t287 = _mm256_fmadd_pd(t65, t73, _mm256_fnmadd_pd(t67, t68, _mm256_fnmadd_pd(t64, t71, _mm256_fmadd_pd(t70, t74, t76))));
        const __m256d t290 = _mm256_sub_pd(t287, t289);
        const __m256d t308 = _mm256_add_pd(t287, t289);
        const __m256d t297 = _mm256_fmadd_pd(t65, t70, _mm256_fnmadd_pd(t67, t68, _mm256_fmadd_pd(t71, t73, _mm256_fnmadd_pd(t64, t74, t76))));
        const __m256d t300 = _mm256_sub_pd(t297, t299);
        const __m256d t306 = _mm256_add_pd(t297, t299);
        const __m256d t102 = lane_im_0;
        const __m256d t213 = _mm256_add_pd(t94, _mm256_add_pd(t96, _mm256_add_pd(t98, _mm256_add_pd(t100, t102))));
        _mm256_storeu_pd(&out_re[ep*(size_t)k], t209);
        _mm256_storeu_pd(&out_im[ep*(size_t)k], t213);
        const __m256d t250 = _mm256_fnmadd_pd(t67, t94, _mm256_add_pd(t96, _mm256_fnmadd_pd(t67, t98, _mm256_fnmadd_pd(t67, t100, t102))));
        const __m256d t331 = _mm256_fmadd_pd(t15, t325, t250);
        _mm256_storeu_pd(&out_re[ep*((size_t)6*OLs + k)], t330);
        _mm256_storeu_pd(&out_im[ep*((size_t)6*OLs + k)], t331);
        const __m256d t333 = _mm256_fnmadd_pd(t15, t325, t250);
        _mm256_storeu_pd(&out_re[ep*((size_t)3*OLs + k)], t332);
        _mm256_storeu_pd(&out_im[ep*((size_t)3*OLs + k)], t333);
        const __m256d t284 = _mm256_fnmadd_pd(t64, t94, _mm256_fnmadd_pd(t67, t96, _mm256_fmadd_pd(t70, t98, _mm256_fmadd_pd(t73, t100, t102))));
        const __m256d t285 = _mm256_add_pd(t282, t284);
        _mm256_storeu_pd(&out_re[ep*((size_t)8*OLs + k)], t280);
        _mm256_storeu_pd(&out_im[ep*((size_t)8*OLs + k)], t285);
        const __m256d t311 = _mm256_sub_pd(t284, t282);
        _mm256_storeu_pd(&out_re[ep*((size_t)1*OLs + k)], t310);
        _mm256_storeu_pd(&out_im[ep*((size_t)1*OLs + k)], t311);
        const __m256d t294 = _mm256_fmadd_pd(t73, t94, _mm256_fnmadd_pd(t67, t96, _mm256_fnmadd_pd(t64, t98, _mm256_fmadd_pd(t70, t100, t102))));
        const __m256d t295 = _mm256_add_pd(t292, t294);
        _mm256_storeu_pd(&out_re[ep*((size_t)7*OLs + k)], t290);
        _mm256_storeu_pd(&out_im[ep*((size_t)7*OLs + k)], t295);
        const __m256d t309 = _mm256_sub_pd(t294, t292);
        _mm256_storeu_pd(&out_re[ep*((size_t)2*OLs + k)], t308);
        _mm256_storeu_pd(&out_im[ep*((size_t)2*OLs + k)], t309);
        const __m256d t304 = _mm256_fmadd_pd(t70, t94, _mm256_fnmadd_pd(t67, t96, _mm256_fmadd_pd(t73, t98, _mm256_fnmadd_pd(t64, t100, t102))));
        const __m256d t305 = _mm256_add_pd(t302, t304);
        _mm256_storeu_pd(&out_re[ep*((size_t)5*OLs + k)], t300);
        _mm256_storeu_pd(&out_im[ep*((size_t)5*OLs + k)], t305);
        const __m256d t307 = _mm256_sub_pd(t304, t302);
        _mm256_storeu_pd(&out_re[ep*((size_t)4*OLs + k)], t306);
        _mm256_storeu_pd(&out_im[ep*((size_t)4*OLs + k)], t307);
    }
    }
}

__attribute__((target("avx2,fma")))
void radix9_ztv_tlfi_bwd_avx2(
    const double *in_re, const double *in_im, double *out_re, double *out_im,
    const double *tw_re, const size_t *rb, size_t Ls, size_t Gs, size_t OLs, size_t count, size_t ep, size_t nb, size_t gp)
{
    (void)rb;
    for (size_t g = 0; g < Gs; g++)
        _ztvtlfi9b_body(in_re + g * 36 * Ls, in_im + g * 36 * Ls, out_re + g * ep * 9 * OLs, out_im + g * ep * 9 * OLs, tw_re, Ls, OLs, ep, nb, gp, count);
}
