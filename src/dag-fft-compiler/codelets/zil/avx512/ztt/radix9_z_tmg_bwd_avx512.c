/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix9_z_tmg_bwd_avx512 - a middle stage of ZTURN-T, of radix 9: combines 9 adjacent runs of
 * the work plane into one, in place.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   The plane holds runs of Ls complex elements side by side. One call runs Gs groups: in each, 9
 *   adjacent runs become one run of 9 x Ls elements, in place. For each of the `count` columns of
 *   a run, leg l, for l = 1..8, is multiplied by its twiddle, and then the backward DFT of the 9
 *   legs is taken. Not normalized.
 *   tw_re is one stream for the stage: for each group of 8 columns, 8 records of 8 cosines and
 *   then 8 sines. The twiddle varies along a run and is the same in every group, so the stream
 *   starts again for each group. The caller passes the table conjugated. tw_im is not used.
 *   A kernel of the interleaved library: the caller's data is interleaved complex, and the work
 *   plane of ZTURN-T is in blocks of 8 real parts and then 8 imaginary parts.
 *   count must be a multiple of 8: the loop takes 8 columns for each iteration.
 *
 * Figures, one iteration of the column loop: 8 columns
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             132: 42 add/sub, 22 mul, 68 fused multiply-add, 0 sign flips
 *   shuffles               0
 *   loads / stores         34 / 18
 *   values alive at once   30 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 9 --zp-tmgb --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static __attribute__((always_inline)) inline void _ztmg9b_body(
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
        /* SU-scheduled body (pipeline) */
        const __m512d t0 = _mm512_set1_pd(0.34202014332566888);
        const __m512d t30 = _mm512_set1_pd(0.98480775301220802);
        const __m512d t64 = _mm512_set1_pd(0.93969262078590832);
        const __m512d t67 = _mm512_set1_pd(0.49999999999999978);
        const __m512d t70 = _mm512_set1_pd(0.17364817766693041);
        const __m512d t73 = _mm512_set1_pd(0.76604444311897801);
        const __m512d t45 = _mm512_set1_pd(0.64278760968653925);
        const __m512d t15 = _mm512_set1_pd(0.86602540378443871);
        const __m512d t1 = lane_re_5;
        const __m512d t2 = _mm512_loadu_pd(&tw_re[16*(size_t)k + 72]);
        const __m512d t3 = lane_im_5;
        const __m512d t4 = _mm512_loadu_pd(&tw_re[16*(size_t)k + 64]);
        const __m512d t5 = _mm512_fnmadd_pd(t3, t2, _mm512_mul_pd(t1, t4));
        const __m512d t6 = _mm512_fmadd_pd(t1, t2, _mm512_mul_pd(t3, t4));
        const __m512d t7 = lane_re_4;
        const __m512d t8 = _mm512_loadu_pd(&tw_re[16*(size_t)k + 56]);
        const __m512d t9 = lane_im_4;
        const __m512d t10 = _mm512_loadu_pd(&tw_re[16*(size_t)k + 48]);
        const __m512d t11 = _mm512_fnmadd_pd(t9, t8, _mm512_mul_pd(t7, t10));
        const __m512d t12 = _mm512_fmadd_pd(t7, t8, _mm512_mul_pd(t9, t10));
        const __m512d t13 = _mm512_sub_pd(t12, t6);
        const __m512d t65 = _mm512_add_pd(t5, t11);
        const __m512d t82 = _mm512_sub_pd(t11, t5);
        const __m512d t94 = _mm512_add_pd(t6, t12);
        const __m512d t16 = lane_re_6;
        const __m512d t17 = _mm512_loadu_pd(&tw_re[16*(size_t)k + 88]);
        const __m512d t18 = lane_im_6;
        const __m512d t19 = _mm512_loadu_pd(&tw_re[16*(size_t)k + 80]);
        const __m512d t20 = _mm512_fnmadd_pd(t18, t17, _mm512_mul_pd(t16, t19));
        const __m512d t21 = _mm512_fmadd_pd(t16, t17, _mm512_mul_pd(t18, t19));
        const __m512d t22 = lane_re_3;
        const __m512d t23 = _mm512_loadu_pd(&tw_re[16*(size_t)k + 40]);
        const __m512d t24 = lane_im_3;
        const __m512d t25 = _mm512_loadu_pd(&tw_re[16*(size_t)k + 32]);
        const __m512d t26 = _mm512_fnmadd_pd(t24, t23, _mm512_mul_pd(t22, t25));
        const __m512d t27 = _mm512_fmadd_pd(t22, t23, _mm512_mul_pd(t24, t25));
        const __m512d t28 = _mm512_sub_pd(t27, t21);
        const __m512d t68 = _mm512_add_pd(t20, t26);
        const __m512d t84 = _mm512_sub_pd(t26, t20);
        const __m512d t96 = _mm512_add_pd(t21, t27);
        const __m512d t31 = lane_re_7;
        const __m512d t32 = _mm512_loadu_pd(&tw_re[16*(size_t)k + 104]);
        const __m512d t33 = lane_im_7;
        const __m512d t34 = _mm512_loadu_pd(&tw_re[16*(size_t)k + 96]);
        const __m512d t35 = _mm512_fnmadd_pd(t33, t32, _mm512_mul_pd(t31, t34));
        const __m512d t36 = _mm512_fmadd_pd(t31, t32, _mm512_mul_pd(t33, t34));
        const __m512d t37 = lane_re_2;
        const __m512d t38 = _mm512_loadu_pd(&tw_re[16*(size_t)k + 24]);
        const __m512d t39 = lane_im_2;
        const __m512d t40 = _mm512_loadu_pd(&tw_re[16*(size_t)k + 16]);
        const __m512d t41 = _mm512_fnmadd_pd(t39, t38, _mm512_mul_pd(t37, t40));
        const __m512d t42 = _mm512_fmadd_pd(t37, t38, _mm512_mul_pd(t39, t40));
        const __m512d t43 = _mm512_sub_pd(t42, t36);
        const __m512d t86 = _mm512_sub_pd(t41, t35);
        const __m512d t71 = _mm512_add_pd(t35, t41);
        const __m512d t98 = _mm512_add_pd(t36, t42);
        const __m512d t46 = lane_re_8;
        const __m512d t47 = _mm512_loadu_pd(&tw_re[16*(size_t)k + 120]);
        const __m512d t48 = lane_im_8;
        const __m512d t49 = _mm512_loadu_pd(&tw_re[16*(size_t)k + 112]);
        const __m512d t50 = _mm512_fnmadd_pd(t48, t47, _mm512_mul_pd(t46, t49));
        const __m512d t51 = _mm512_fmadd_pd(t46, t47, _mm512_mul_pd(t48, t49));
        const __m512d t52 = lane_re_1;
        const __m512d t53 = _mm512_loadu_pd(&tw_re[16*(size_t)k + 8]);
        const __m512d t54 = lane_im_1;
        const __m512d t55 = _mm512_loadu_pd(&tw_re[16*(size_t)k + 0]);
        const __m512d t56 = _mm512_fnmadd_pd(t54, t53, _mm512_mul_pd(t52, t55));
        const __m512d t57 = _mm512_fmadd_pd(t52, t53, _mm512_mul_pd(t54, t55));
        const __m512d t58 = _mm512_sub_pd(t57, t51);
        const __m512d t74 = _mm512_add_pd(t50, t56);
        const __m512d t88 = _mm512_sub_pd(t56, t50);
        const __m512d t100 = _mm512_add_pd(t51, t57);
        const __m512d t279 = _mm512_fnmadd_pd(t0, t13, _mm512_fnmadd_pd(t15, t28, _mm512_fnmsub_pd(t45, t58, _mm512_mul_pd(t30, t43))));
        const __m512d t282 = _mm512_fnmadd_pd(t0, t82, _mm512_fnmadd_pd(t15, t84, _mm512_fnmsub_pd(t45, t88, _mm512_mul_pd(t30, t86))));
        const __m512d t289 = _mm512_fmadd_pd(t13, t45, _mm512_fmadd_pd(t15, t28, _mm512_fnmsub_pd(t30, t58, _mm512_mul_pd(t0, t43))));
        const __m512d t292 = _mm512_fmadd_pd(t45, t82, _mm512_fmadd_pd(t15, t84, _mm512_fnmsub_pd(t30, t88, _mm512_mul_pd(t0, t86))));
        const __m512d t299 = _mm512_fmadd_pd(t13, t30, _mm512_fnmadd_pd(t15, t28, _mm512_fmsub_pd(t43, t45, _mm512_mul_pd(t0, t58))));
        const __m512d t302 = _mm512_fmadd_pd(t30, t82, _mm512_fnmadd_pd(t15, t84, _mm512_fmsub_pd(t45, t86, _mm512_mul_pd(t0, t88))));
        const __m512d t322 = _mm512_sub_pd(_mm512_sub_pd(t43, t58), t13);
        const __m512d t325 = _mm512_sub_pd(_mm512_sub_pd(t86, t88), t82);
        const __m512d t76 = lane_re_0;
        const __m512d t209 = _mm512_add_pd(t65, _mm512_add_pd(t68, _mm512_add_pd(t71, _mm512_add_pd(t74, t76))));
        const __m512d t241 = _mm512_fnmadd_pd(t65, t67, _mm512_add_pd(t68, _mm512_fnmadd_pd(t67, t71, _mm512_fnmadd_pd(t67, t74, t76))));
        const __m512d t330 = _mm512_fnmadd_pd(t15, t322, t241);
        const __m512d t332 = _mm512_fmadd_pd(t15, t322, t241);
        const __m512d t277 = _mm512_fnmadd_pd(t64, t65, _mm512_fnmadd_pd(t67, t68, _mm512_fmadd_pd(t70, t71, _mm512_fmadd_pd(t73, t74, t76))));
        const __m512d t280 = _mm512_sub_pd(t277, t279);
        const __m512d t310 = _mm512_add_pd(t277, t279);
        const __m512d t287 = _mm512_fmadd_pd(t65, t73, _mm512_fnmadd_pd(t67, t68, _mm512_fnmadd_pd(t64, t71, _mm512_fmadd_pd(t70, t74, t76))));
        const __m512d t290 = _mm512_sub_pd(t287, t289);
        const __m512d t308 = _mm512_add_pd(t287, t289);
        const __m512d t297 = _mm512_fmadd_pd(t65, t70, _mm512_fnmadd_pd(t67, t68, _mm512_fmadd_pd(t71, t73, _mm512_fnmadd_pd(t64, t74, t76))));
        const __m512d t300 = _mm512_sub_pd(t297, t299);
        const __m512d t306 = _mm512_add_pd(t297, t299);
        const __m512d t102 = lane_im_0;
        const __m512d t213 = _mm512_add_pd(t94, _mm512_add_pd(t96, _mm512_add_pd(t98, _mm512_add_pd(t100, t102))));
        const __m512d t250 = _mm512_fnmadd_pd(t67, t94, _mm512_add_pd(t96, _mm512_fnmadd_pd(t67, t98, _mm512_fnmadd_pd(t67, t100, t102))));
        const __m512d t331 = _mm512_fmadd_pd(t15, t325, t250);
        const __m512d t333 = _mm512_fnmadd_pd(t15, t325, t250);
        const __m512d t284 = _mm512_fnmadd_pd(t64, t94, _mm512_fnmadd_pd(t67, t96, _mm512_fmadd_pd(t70, t98, _mm512_fmadd_pd(t73, t100, t102))));
        const __m512d t285 = _mm512_add_pd(t282, t284);
        const __m512d t311 = _mm512_sub_pd(t284, t282);
        const __m512d t294 = _mm512_fmadd_pd(t73, t94, _mm512_fnmadd_pd(t67, t96, _mm512_fnmadd_pd(t64, t98, _mm512_fmadd_pd(t70, t100, t102))));
        const __m512d t295 = _mm512_add_pd(t292, t294);
        const __m512d t309 = _mm512_sub_pd(t294, t292);
        const __m512d t304 = _mm512_fmadd_pd(t70, t94, _mm512_fnmadd_pd(t67, t96, _mm512_fmadd_pd(t73, t98, _mm512_fnmadd_pd(t64, t100, t102))));
        const __m512d t305 = _mm512_add_pd(t302, t304);
        const __m512d t307 = _mm512_sub_pd(t304, t302);
        /* ZBlockSplit store edge */
        _mm512_storeu_pd(&zout[2*(size_t)k], t209);
        _mm512_storeu_pd(&zout[2*(size_t)k + 8], t213);
        _mm512_storeu_pd(&zout[2*((size_t)1*Ls + k)], t310);
        _mm512_storeu_pd(&zout[2*((size_t)1*Ls + k) + 8], t311);
        _mm512_storeu_pd(&zout[2*((size_t)2*Ls + k)], t308);
        _mm512_storeu_pd(&zout[2*((size_t)2*Ls + k) + 8], t309);
        _mm512_storeu_pd(&zout[2*((size_t)3*Ls + k)], t332);
        _mm512_storeu_pd(&zout[2*((size_t)3*Ls + k) + 8], t333);
        _mm512_storeu_pd(&zout[2*((size_t)4*Ls + k)], t306);
        _mm512_storeu_pd(&zout[2*((size_t)4*Ls + k) + 8], t307);
        _mm512_storeu_pd(&zout[2*((size_t)5*Ls + k)], t300);
        _mm512_storeu_pd(&zout[2*((size_t)5*Ls + k) + 8], t305);
        _mm512_storeu_pd(&zout[2*((size_t)6*Ls + k)], t330);
        _mm512_storeu_pd(&zout[2*((size_t)6*Ls + k) + 8], t331);
        _mm512_storeu_pd(&zout[2*((size_t)7*Ls + k)], t290);
        _mm512_storeu_pd(&zout[2*((size_t)7*Ls + k) + 8], t295);
        _mm512_storeu_pd(&zout[2*((size_t)8*Ls + k)], t280);
        _mm512_storeu_pd(&zout[2*((size_t)8*Ls + k) + 8], t285);
    }
}

__attribute__((target("avx512f")))
void radix9_z_tmg_bwd_avx512(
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
        _ztmg9b_body(bp, bp, twg, Ls, count);
        bp += 2 * (size_t)9 * Ls;
        /* ZTURN-T: the cursor RESETS per group (CONTRACT.md 3) */
    }
}
