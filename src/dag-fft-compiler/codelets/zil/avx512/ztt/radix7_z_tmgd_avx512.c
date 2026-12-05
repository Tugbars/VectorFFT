/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix7_z_tmgd_fwd_avx512 - a middle stage of the plain schedule of ZTURN-T, of radix 7:
 * combines 7 adjacent runs of the work plane into one, in place.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   The plane holds runs of Ls complex elements side by side. One call runs Gs groups: in each, 7
 *   adjacent runs become one run of 7 x Ls elements, in place. For each of the `count` columns of
 *   a run, the forward DFT of the 7 legs is taken, and then output p, for p = 1..6, is multiplied
 *   by its twiddle.
 *   tw_re is one stream for the stage: for each group of 8 columns, 6 records of 8 cosines and
 *   then 8 sines. The twiddle varies along a run and is the same in every group, so the stream
 *   starts again for each group. tw_im is not used.
 *   A kernel of the interleaved library: the caller's data is interleaved complex, and the work
 *   plane of ZTURN-T is in blocks of 8 real parts and then 8 imaginary parts.
 *   count must be a multiple of 8: the loop takes 8 columns for each iteration.
 *
 * Figures, one iteration of the column loop: 8 columns
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             84: 18 add/sub, 12 mul, 54 fused multiply-add, 0 sign flips
 *   shuffles               0
 *   loads / stores         26 / 14
 *   values alive at once   23 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 7 --zp-tmgd --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static __attribute__((always_inline)) inline void _ztmgd7f_body(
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
        /* SU-scheduled body (pipeline) */
        const __m512d t37 = _mm512_set1_pd(0.35689586789220945);
        const __m512d t27 = _mm512_set1_pd(0.55495813208737121);
        const __m512d t40 = _mm512_set1_pd(0.69202147163009586);
        const __m512d t31 = _mm512_set1_pd(0.80193773580483829);
        const __m512d t43 = _mm512_set1_pd(0.90096886790241915);
        const __m512d t35 = _mm512_set1_pd(0.97492791218182362);
        const __m512d t0 = lane_re_4;
        const __m512d t1 = lane_re_3;
        const __m512d t2 = _mm512_add_pd(t0, t1);
        const __m512d t48 = _mm512_sub_pd(t0, t1);
        const __m512d t3 = lane_re_5;
        const __m512d t4 = lane_re_2;
        const __m512d t5 = _mm512_add_pd(t3, t4);
        const __m512d t53 = _mm512_sub_pd(t3, t4);
        const __m512d t6 = lane_re_6;
        const __m512d t7 = lane_re_1;
        const __m512d t8 = _mm512_add_pd(t6, t7);
        const __m512d t50 = _mm512_sub_pd(t6, t7);
        const __m512d t224 = _mm512_fmadd_pd(t31, _mm512_fmadd_pd(t27, t48, t50), t53);
        const __m512d t238 = _mm512_fnmadd_pd(t31, _mm512_fmadd_pd(t27, t53, t48), t50);
        const __m512d t252 = _mm512_fnmadd_pd(t31, _mm512_fnmadd_pd(t27, t50, t53), t48);
        const __m512d t9 = lane_re_0;
        const __m512d t272 = _mm512_fnmadd_pd(t43, _mm512_fnmadd_pd(t40, _mm512_fnmadd_pd(t5, t37, t8), t2), t9);
        const __m512d t278 = _mm512_fnmadd_pd(t43, _mm512_fnmadd_pd(t40, _mm512_fnmadd_pd(t8, t37, t2), t5), t9);
        const __m512d t284 = _mm512_fnmadd_pd(t43, _mm512_fnmadd_pd(t40, _mm512_fnmadd_pd(t2, t37, t5), t8), t9);
        const __m512d t12 = _mm512_add_pd(t2, _mm512_add_pd(t5, _mm512_add_pd(t8, t9)));
        const __m512d t13 = lane_im_4;
        const __m512d t14 = lane_im_3;
        const __m512d t15 = _mm512_add_pd(t13, t14);
        const __m512d t26 = _mm512_sub_pd(t14, t13);
        const __m512d t16 = lane_im_5;
        const __m512d t17 = lane_im_2;
        const __m512d t18 = _mm512_add_pd(t16, t17);
        const __m512d t33 = _mm512_sub_pd(t17, t16);
        const __m512d t19 = lane_im_6;
        const __m512d t20 = lane_im_1;
        const __m512d t21 = _mm512_add_pd(t19, t20);
        const __m512d t29 = _mm512_sub_pd(t20, t19);
        const __m512d t218 = _mm512_fmadd_pd(t31, _mm512_fmadd_pd(t26, t27, t29), t33);
        const __m512d t232 = _mm512_fnmadd_pd(t31, _mm512_fmadd_pd(t27, t33, t26), t29);
        const __m512d t246 = _mm512_fnmadd_pd(t31, _mm512_fnmadd_pd(t27, t29, t33), t26);
        const __m512d t273 = _mm512_fmadd_pd(t35, t218, t272);
        const __m512d t279 = _mm512_fmadd_pd(t35, t232, t278);
        const __m512d t285 = _mm512_fmadd_pd(t35, t246, t284);
        const __m512d t290 = _mm512_fnmadd_pd(t35, t246, t284);
        const __m512d t294 = _mm512_fnmadd_pd(t35, t232, t278);
        const __m512d t298 = _mm512_fnmadd_pd(t35, t218, t272);
        const __m512d t22 = lane_im_0;
        const __m512d t274 = _mm512_fnmadd_pd(t43, _mm512_fnmadd_pd(t40, _mm512_fnmadd_pd(t18, t37, t21), t15), t22);
        const __m512d t280 = _mm512_fnmadd_pd(t43, _mm512_fnmadd_pd(t40, _mm512_fnmadd_pd(t21, t37, t15), t18), t22);
        const __m512d t286 = _mm512_fnmadd_pd(t43, _mm512_fnmadd_pd(t40, _mm512_fnmadd_pd(t15, t37, t18), t21), t22);
        const __m512d t25 = _mm512_add_pd(t15, _mm512_add_pd(t18, _mm512_add_pd(t21, t22)));
        const __m512d t275 = _mm512_fmadd_pd(t35, t224, t274);
        const __m512d t281 = _mm512_fmadd_pd(t35, t238, t280);
        const __m512d t287 = _mm512_fmadd_pd(t35, t252, t286);
        const __m512d t291 = _mm512_fnmadd_pd(t35, t252, t286);
        const __m512d t295 = _mm512_fnmadd_pd(t35, t238, t280);
        const __m512d t299 = _mm512_fnmadd_pd(t35, t224, t274);
        const __m512d t47 = _mm512_loadu_pd(&tw_re[12*(size_t)k + 0]);
        const __m512d t63 = _mm512_loadu_pd(&tw_re[12*(size_t)k + 8]);
        const __m512d t276 = _mm512_fnmadd_pd(t275, t63, _mm512_mul_pd(t273, t47));
        const __m512d t277 = _mm512_fmadd_pd(t273, t63, _mm512_mul_pd(t275, t47));
        const __m512d t78 = _mm512_loadu_pd(&tw_re[12*(size_t)k + 16]);
        const __m512d t91 = _mm512_loadu_pd(&tw_re[12*(size_t)k + 24]);
        const __m512d t282 = _mm512_fnmadd_pd(t281, t91, _mm512_mul_pd(t279, t78));
        const __m512d t283 = _mm512_fmadd_pd(t279, t91, _mm512_mul_pd(t281, t78));
        const __m512d t106 = _mm512_loadu_pd(&tw_re[12*(size_t)k + 32]);
        const __m512d t119 = _mm512_loadu_pd(&tw_re[12*(size_t)k + 40]);
        const __m512d t288 = _mm512_fnmadd_pd(t287, t119, _mm512_mul_pd(t285, t106));
        const __m512d t289 = _mm512_fmadd_pd(t285, t119, _mm512_mul_pd(t287, t106));
        const __m512d t123 = _mm512_loadu_pd(&tw_re[12*(size_t)k + 48]);
        const __m512d t125 = _mm512_loadu_pd(&tw_re[12*(size_t)k + 56]);
        const __m512d t292 = _mm512_fnmadd_pd(t291, t125, _mm512_mul_pd(t290, t123));
        const __m512d t293 = _mm512_fmadd_pd(t290, t125, _mm512_mul_pd(t291, t123));
        const __m512d t129 = _mm512_loadu_pd(&tw_re[12*(size_t)k + 64]);
        const __m512d t131 = _mm512_loadu_pd(&tw_re[12*(size_t)k + 72]);
        const __m512d t296 = _mm512_fnmadd_pd(t295, t131, _mm512_mul_pd(t294, t129));
        const __m512d t297 = _mm512_fmadd_pd(t294, t131, _mm512_mul_pd(t295, t129));
        const __m512d t135 = _mm512_loadu_pd(&tw_re[12*(size_t)k + 80]);
        const __m512d t137 = _mm512_loadu_pd(&tw_re[12*(size_t)k + 88]);
        const __m512d t300 = _mm512_fnmadd_pd(t299, t137, _mm512_mul_pd(t298, t135));
        const __m512d t301 = _mm512_fmadd_pd(t298, t137, _mm512_mul_pd(t299, t135));
        /* ZBlockSplit store edge */
        _mm512_storeu_pd(&zout[2*(size_t)k], t12);
        _mm512_storeu_pd(&zout[2*(size_t)k + 8], t25);
        _mm512_storeu_pd(&zout[2*((size_t)1*Ls + k)], t276);
        _mm512_storeu_pd(&zout[2*((size_t)1*Ls + k) + 8], t277);
        _mm512_storeu_pd(&zout[2*((size_t)2*Ls + k)], t282);
        _mm512_storeu_pd(&zout[2*((size_t)2*Ls + k) + 8], t283);
        _mm512_storeu_pd(&zout[2*((size_t)3*Ls + k)], t288);
        _mm512_storeu_pd(&zout[2*((size_t)3*Ls + k) + 8], t289);
        _mm512_storeu_pd(&zout[2*((size_t)4*Ls + k)], t292);
        _mm512_storeu_pd(&zout[2*((size_t)4*Ls + k) + 8], t293);
        _mm512_storeu_pd(&zout[2*((size_t)5*Ls + k)], t296);
        _mm512_storeu_pd(&zout[2*((size_t)5*Ls + k) + 8], t297);
        _mm512_storeu_pd(&zout[2*((size_t)6*Ls + k)], t300);
        _mm512_storeu_pd(&zout[2*((size_t)6*Ls + k) + 8], t301);
    }
}

__attribute__((target("avx512f")))
void radix7_z_tmgd_fwd_avx512(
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
        _ztmgd7f_body(bp, bp, twg, Ls, count);
        bp += 2 * (size_t)7 * Ls;
        /* ZTURN-T: the cursor RESETS per group (CONTRACT.md 3) */
    }
}
