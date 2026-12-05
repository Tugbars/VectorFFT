/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix9_z_tmgd_fwd_avx512 - a middle stage of the plain schedule of ZTURN-T, of radix 9:
 * combines 9 adjacent runs of the work plane into one, in place.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   The plane holds runs of Ls complex elements side by side. One call runs Gs groups: in each, 9
 *   adjacent runs become one run of 9 x Ls elements, in place. For each of the `count` columns of
 *   a run, the forward DFT of the 9 legs is taken, and then output p, for p = 1..8, is multiplied
 *   by its twiddle.
 *   tw_re is one stream for the stage: for each group of 8 columns, 8 records of 8 cosines and
 *   then 8 sines. The twiddle varies along a run and is the same in every group, so the stream
 *   starts again for each group. tw_im is not used.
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
 *   gen_radix.exe 9 --zp-tmgd --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static __attribute__((always_inline)) inline void _ztmgd9f_body(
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
        const __m512d t41 = _mm512_set1_pd(0.64278760968653925);
        const __m512d t43 = _mm512_set1_pd(0.98480775301220802);
        const __m512d t49 = _mm512_set1_pd(0.93969262078590832);
        const __m512d t51 = _mm512_set1_pd(0.49999999999999978);
        const __m512d t53 = _mm512_set1_pd(0.17364817766693041);
        const __m512d t55 = _mm512_set1_pd(0.76604444311897801);
        const __m512d t34 = _mm512_set1_pd(0.34202014332566888);
        const __m512d t37 = _mm512_set1_pd(0.86602540378443871);
        const __m512d t0 = lane_re_5;
        const __m512d t1 = lane_re_4;
        const __m512d t2 = _mm512_add_pd(t0, t1);
        const __m512d t63 = _mm512_sub_pd(t1, t0);
        const __m512d t3 = lane_re_6;
        const __m512d t4 = lane_re_3;
        const __m512d t5 = _mm512_add_pd(t3, t4);
        const __m512d t65 = _mm512_sub_pd(t4, t3);
        const __m512d t6 = lane_re_7;
        const __m512d t7 = lane_re_2;
        const __m512d t68 = _mm512_sub_pd(t7, t6);
        const __m512d t8 = _mm512_add_pd(t6, t7);
        const __m512d t9 = lane_re_8;
        const __m512d t10 = lane_re_1;
        const __m512d t11 = _mm512_add_pd(t9, t10);
        const __m512d t67 = _mm512_sub_pd(t10, t9);
        const __m512d t300 = _mm512_fmadd_pd(t34, t63, _mm512_fmadd_pd(t37, t65, _mm512_fmadd_pd(t43, t68, _mm512_mul_pd(t41, t67))));
        const __m512d t312 = _mm512_fnmadd_pd(t41, t63, _mm512_fnmadd_pd(t37, t65, _mm512_fmadd_pd(t34, t68, _mm512_mul_pd(t43, t67))));
        const __m512d t324 = _mm512_fnmadd_pd(t43, t63, _mm512_fmadd_pd(t37, t65, _mm512_fmsub_pd(t34, t67, _mm512_mul_pd(t41, t68))));
        const __m512d t357 = _mm512_add_pd(t63, _mm512_sub_pd(t67, t68));
        const __m512d t12 = lane_re_0;
        const __m512d t247 = _mm512_fnmadd_pd(t2, t51, _mm512_add_pd(t5, _mm512_fnmadd_pd(t8, t51, _mm512_fnmadd_pd(t11, t51, t12))));
        const __m512d t295 = _mm512_fnmadd_pd(t2, t49, _mm512_fnmadd_pd(t5, t51, _mm512_fmadd_pd(t8, t53, _mm512_fmadd_pd(t11, t55, t12))));
        const __m512d t307 = _mm512_fmadd_pd(t2, t55, _mm512_fnmadd_pd(t5, t51, _mm512_fnmadd_pd(t8, t49, _mm512_fmadd_pd(t11, t53, t12))));
        const __m512d t319 = _mm512_fmadd_pd(t2, t53, _mm512_fnmadd_pd(t5, t51, _mm512_fmadd_pd(t8, t55, _mm512_fnmadd_pd(t11, t49, t12))));
        const __m512d t16 = _mm512_add_pd(t2, _mm512_add_pd(t5, _mm512_add_pd(t8, _mm512_add_pd(t11, t12))));
        const __m512d t17 = lane_im_5;
        const __m512d t18 = lane_im_4;
        const __m512d t19 = _mm512_add_pd(t17, t18);
        const __m512d t35 = _mm512_sub_pd(t18, t17);
        const __m512d t20 = lane_im_6;
        const __m512d t21 = lane_im_3;
        const __m512d t22 = _mm512_add_pd(t20, t21);
        const __m512d t38 = _mm512_sub_pd(t21, t20);
        const __m512d t23 = lane_im_7;
        const __m512d t24 = lane_im_2;
        const __m512d t42 = _mm512_sub_pd(t24, t23);
        const __m512d t25 = _mm512_add_pd(t23, t24);
        const __m512d t26 = lane_im_8;
        const __m512d t27 = lane_im_1;
        const __m512d t28 = _mm512_add_pd(t26, t27);
        const __m512d t40 = _mm512_sub_pd(t27, t26);
        const __m512d t293 = _mm512_fmadd_pd(t34, t35, _mm512_fmadd_pd(t37, t38, _mm512_fmadd_pd(t42, t43, _mm512_mul_pd(t40, t41))));
        const __m512d t305 = _mm512_fnmadd_pd(t35, t41, _mm512_fnmadd_pd(t37, t38, _mm512_fmadd_pd(t34, t42, _mm512_mul_pd(t40, t43))));
        const __m512d t317 = _mm512_fnmadd_pd(t35, t43, _mm512_fmadd_pd(t37, t38, _mm512_fmsub_pd(t34, t40, _mm512_mul_pd(t41, t42))));
        const __m512d t354 = _mm512_add_pd(t35, _mm512_sub_pd(t40, t42));
        const __m512d t296 = _mm512_add_pd(t293, t295);
        const __m512d t308 = _mm512_add_pd(t305, t307);
        const __m512d t320 = _mm512_add_pd(t317, t319);
        const __m512d t328 = _mm512_sub_pd(t319, t317);
        const __m512d t332 = _mm512_sub_pd(t307, t305);
        const __m512d t336 = _mm512_sub_pd(t295, t293);
        const __m512d t366 = _mm512_fmadd_pd(t37, t354, t247);
        const __m512d t370 = _mm512_fnmadd_pd(t37, t354, t247);
        const __m512d t29 = lane_im_0;
        const __m512d t252 = _mm512_fnmadd_pd(t19, t51, _mm512_add_pd(t22, _mm512_fnmadd_pd(t25, t51, _mm512_fnmadd_pd(t28, t51, t29))));
        const __m512d t298 = _mm512_fnmadd_pd(t19, t49, _mm512_fnmadd_pd(t22, t51, _mm512_fmadd_pd(t25, t53, _mm512_fmadd_pd(t28, t55, t29))));
        const __m512d t310 = _mm512_fmadd_pd(t19, t55, _mm512_fnmadd_pd(t22, t51, _mm512_fnmadd_pd(t25, t49, _mm512_fmadd_pd(t28, t53, t29))));
        const __m512d t322 = _mm512_fmadd_pd(t19, t53, _mm512_fnmadd_pd(t22, t51, _mm512_fmadd_pd(t25, t55, _mm512_fnmadd_pd(t28, t49, t29))));
        const __m512d t33 = _mm512_add_pd(t19, _mm512_add_pd(t22, _mm512_add_pd(t25, _mm512_add_pd(t28, t29))));
        const __m512d t301 = _mm512_sub_pd(t298, t300);
        const __m512d t313 = _mm512_sub_pd(t310, t312);
        const __m512d t325 = _mm512_sub_pd(t322, t324);
        const __m512d t329 = _mm512_add_pd(t322, t324);
        const __m512d t333 = _mm512_add_pd(t310, t312);
        const __m512d t337 = _mm512_add_pd(t298, t300);
        const __m512d t367 = _mm512_fnmadd_pd(t37, t357, t252);
        const __m512d t371 = _mm512_fmadd_pd(t37, t357, t252);
        const __m512d t62 = _mm512_loadu_pd(&tw_re[16*(size_t)k + 0]);
        const __m512d t83 = _mm512_loadu_pd(&tw_re[16*(size_t)k + 8]);
        const __m512d t302 = _mm512_fnmadd_pd(t301, t83, _mm512_mul_pd(t296, t62));
        const __m512d t303 = _mm512_fmadd_pd(t296, t83, _mm512_mul_pd(t301, t62));
        const __m512d t100 = _mm512_loadu_pd(&tw_re[16*(size_t)k + 16]);
        const __m512d t115 = _mm512_loadu_pd(&tw_re[16*(size_t)k + 24]);
        const __m512d t314 = _mm512_fnmadd_pd(t313, t115, _mm512_mul_pd(t308, t100));
        const __m512d t315 = _mm512_fmadd_pd(t308, t115, _mm512_mul_pd(t313, t100));
        const __m512d t133 = _mm512_loadu_pd(&tw_re[16*(size_t)k + 32]);
        const __m512d t147 = _mm512_loadu_pd(&tw_re[16*(size_t)k + 40]);
        const __m512d t368 = _mm512_fnmadd_pd(t367, t147, _mm512_mul_pd(t366, t133));
        const __m512d t369 = _mm512_fmadd_pd(t366, t147, _mm512_mul_pd(t367, t133));
        const __m512d t164 = _mm512_loadu_pd(&tw_re[16*(size_t)k + 48]);
        const __m512d t179 = _mm512_loadu_pd(&tw_re[16*(size_t)k + 56]);
        const __m512d t326 = _mm512_fnmadd_pd(t325, t179, _mm512_mul_pd(t320, t164));
        const __m512d t327 = _mm512_fmadd_pd(t320, t179, _mm512_mul_pd(t325, t164));
        const __m512d t183 = _mm512_loadu_pd(&tw_re[16*(size_t)k + 64]);
        const __m512d t185 = _mm512_loadu_pd(&tw_re[16*(size_t)k + 72]);
        const __m512d t330 = _mm512_fnmadd_pd(t329, t185, _mm512_mul_pd(t328, t183));
        const __m512d t331 = _mm512_fmadd_pd(t328, t185, _mm512_mul_pd(t329, t183));
        const __m512d t189 = _mm512_loadu_pd(&tw_re[16*(size_t)k + 80]);
        const __m512d t191 = _mm512_loadu_pd(&tw_re[16*(size_t)k + 88]);
        const __m512d t372 = _mm512_fnmadd_pd(t371, t191, _mm512_mul_pd(t370, t189));
        const __m512d t373 = _mm512_fmadd_pd(t370, t191, _mm512_mul_pd(t371, t189));
        const __m512d t195 = _mm512_loadu_pd(&tw_re[16*(size_t)k + 96]);
        const __m512d t197 = _mm512_loadu_pd(&tw_re[16*(size_t)k + 104]);
        const __m512d t334 = _mm512_fnmadd_pd(t333, t197, _mm512_mul_pd(t332, t195));
        const __m512d t335 = _mm512_fmadd_pd(t332, t197, _mm512_mul_pd(t333, t195));
        const __m512d t201 = _mm512_loadu_pd(&tw_re[16*(size_t)k + 112]);
        const __m512d t203 = _mm512_loadu_pd(&tw_re[16*(size_t)k + 120]);
        const __m512d t338 = _mm512_fnmadd_pd(t337, t203, _mm512_mul_pd(t336, t201));
        const __m512d t339 = _mm512_fmadd_pd(t336, t203, _mm512_mul_pd(t337, t201));
        /* ZBlockSplit store edge */
        _mm512_storeu_pd(&zout[2*(size_t)k], t16);
        _mm512_storeu_pd(&zout[2*(size_t)k + 8], t33);
        _mm512_storeu_pd(&zout[2*((size_t)1*Ls + k)], t302);
        _mm512_storeu_pd(&zout[2*((size_t)1*Ls + k) + 8], t303);
        _mm512_storeu_pd(&zout[2*((size_t)2*Ls + k)], t314);
        _mm512_storeu_pd(&zout[2*((size_t)2*Ls + k) + 8], t315);
        _mm512_storeu_pd(&zout[2*((size_t)3*Ls + k)], t368);
        _mm512_storeu_pd(&zout[2*((size_t)3*Ls + k) + 8], t369);
        _mm512_storeu_pd(&zout[2*((size_t)4*Ls + k)], t326);
        _mm512_storeu_pd(&zout[2*((size_t)4*Ls + k) + 8], t327);
        _mm512_storeu_pd(&zout[2*((size_t)5*Ls + k)], t330);
        _mm512_storeu_pd(&zout[2*((size_t)5*Ls + k) + 8], t331);
        _mm512_storeu_pd(&zout[2*((size_t)6*Ls + k)], t372);
        _mm512_storeu_pd(&zout[2*((size_t)6*Ls + k) + 8], t373);
        _mm512_storeu_pd(&zout[2*((size_t)7*Ls + k)], t334);
        _mm512_storeu_pd(&zout[2*((size_t)7*Ls + k) + 8], t335);
        _mm512_storeu_pd(&zout[2*((size_t)8*Ls + k)], t338);
        _mm512_storeu_pd(&zout[2*((size_t)8*Ls + k) + 8], t339);
    }
}

__attribute__((target("avx512f")))
void radix9_z_tmgd_fwd_avx512(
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
        _ztmgd9f_body(bp, bp, twg, Ls, count);
        bp += 2 * (size_t)9 * Ls;
        /* ZTURN-T: the cursor RESETS per group (CONTRACT.md 3) */
    }
}
