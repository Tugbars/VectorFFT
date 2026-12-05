/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix7_z_tmg_fwd_avx512 - a middle stage of ZTURN-T, of radix 7: combines 7 adjacent runs of
 * the work plane into one, in place.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   The plane holds runs of Ls complex elements side by side. One call runs Gs groups: in each, 7
 *   adjacent runs become one run of 7 x Ls elements, in place. For each of the `count` columns of
 *   a run, leg l, for l = 1..6, is multiplied by its twiddle, and then the forward DFT of the 7
 *   legs is taken.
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
 *   values alive at once   24 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 7 --zp-tmg --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static __attribute__((always_inline)) inline void _ztmg7f_body(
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
        const __m512d t48 = _mm512_set1_pd(0.35689586789220945);
        const __m512d t13 = _mm512_set1_pd(0.55495813208737121);
        const __m512d t52 = _mm512_set1_pd(0.69202147163009586);
        const __m512d t29 = _mm512_set1_pd(0.80193773580483829);
        const __m512d t56 = _mm512_set1_pd(0.90096886790241915);
        const __m512d t45 = _mm512_set1_pd(0.97492791218182362);
        const __m512d t0 = lane_re_4;
        const __m512d t1 = _mm512_loadu_pd(&tw_re[12*(size_t)k + 56]);
        const __m512d t2 = lane_im_4;
        const __m512d t3 = _mm512_loadu_pd(&tw_re[12*(size_t)k + 48]);
        const __m512d t4 = _mm512_fnmadd_pd(t2, t1, _mm512_mul_pd(t0, t3));
        const __m512d t5 = _mm512_fmadd_pd(t0, t1, _mm512_mul_pd(t2, t3));
        const __m512d t6 = lane_re_3;
        const __m512d t7 = _mm512_loadu_pd(&tw_re[12*(size_t)k + 40]);
        const __m512d t8 = lane_im_3;
        const __m512d t9 = _mm512_loadu_pd(&tw_re[12*(size_t)k + 32]);
        const __m512d t10 = _mm512_fnmadd_pd(t8, t7, _mm512_mul_pd(t6, t9));
        const __m512d t11 = _mm512_fmadd_pd(t6, t7, _mm512_mul_pd(t8, t9));
        const __m512d t54 = _mm512_add_pd(t4, t10);
        const __m512d t74 = _mm512_add_pd(t5, t11);
        const __m512d t12 = _mm512_sub_pd(t11, t5);
        const __m512d t61 = _mm512_sub_pd(t4, t10);
        const __m512d t15 = lane_re_6;
        const __m512d t16 = _mm512_loadu_pd(&tw_re[12*(size_t)k + 88]);
        const __m512d t17 = lane_im_6;
        const __m512d t18 = _mm512_loadu_pd(&tw_re[12*(size_t)k + 80]);
        const __m512d t19 = _mm512_fnmadd_pd(t17, t16, _mm512_mul_pd(t15, t18));
        const __m512d t20 = _mm512_fmadd_pd(t15, t16, _mm512_mul_pd(t17, t18));
        const __m512d t21 = lane_re_1;
        const __m512d t22 = _mm512_loadu_pd(&tw_re[12*(size_t)k + 8]);
        const __m512d t23 = lane_im_1;
        const __m512d t24 = _mm512_loadu_pd(&tw_re[12*(size_t)k + 0]);
        const __m512d t25 = _mm512_fnmadd_pd(t23, t22, _mm512_mul_pd(t21, t24));
        const __m512d t26 = _mm512_fmadd_pd(t21, t22, _mm512_mul_pd(t23, t24));
        const __m512d t50 = _mm512_add_pd(t19, t25);
        const __m512d t71 = _mm512_add_pd(t20, t26);
        const __m512d t27 = _mm512_sub_pd(t26, t20);
        const __m512d t63 = _mm512_sub_pd(t19, t25);
        const __m512d t31 = lane_re_5;
        const __m512d t32 = _mm512_loadu_pd(&tw_re[12*(size_t)k + 72]);
        const __m512d t33 = lane_im_5;
        const __m512d t34 = _mm512_loadu_pd(&tw_re[12*(size_t)k + 64]);
        const __m512d t35 = _mm512_fnmadd_pd(t33, t32, _mm512_mul_pd(t31, t34));
        const __m512d t36 = _mm512_fmadd_pd(t31, t32, _mm512_mul_pd(t33, t34));
        const __m512d t37 = lane_re_2;
        const __m512d t38 = _mm512_loadu_pd(&tw_re[12*(size_t)k + 24]);
        const __m512d t39 = lane_im_2;
        const __m512d t40 = _mm512_loadu_pd(&tw_re[12*(size_t)k + 16]);
        const __m512d t41 = _mm512_fnmadd_pd(t39, t38, _mm512_mul_pd(t37, t40));
        const __m512d t42 = _mm512_fmadd_pd(t37, t38, _mm512_mul_pd(t39, t40));
        const __m512d t47 = _mm512_add_pd(t35, t41);
        const __m512d t69 = _mm512_add_pd(t36, t42);
        const __m512d t43 = _mm512_sub_pd(t42, t36);
        const __m512d t66 = _mm512_sub_pd(t35, t41);
        const __m512d t209 = _mm512_fmadd_pd(t29, _mm512_fmadd_pd(t12, t13, t27), t43);
        const __m512d t215 = _mm512_fmadd_pd(t29, _mm512_fmadd_pd(t13, t61, t63), t66);
        const __m512d t221 = _mm512_fnmadd_pd(t29, _mm512_fmadd_pd(t13, t43, t12), t27);
        const __m512d t227 = _mm512_fnmadd_pd(t29, _mm512_fmadd_pd(t13, t66, t61), t63);
        const __m512d t233 = _mm512_fnmadd_pd(t29, _mm512_fnmadd_pd(t13, t27, t43), t12);
        const __m512d t239 = _mm512_fnmadd_pd(t29, _mm512_fnmadd_pd(t13, t63, t66), t61);
        const __m512d t58 = lane_re_0;
        const __m512d t136 = _mm512_add_pd(t54, _mm512_add_pd(t47, _mm512_add_pd(t50, t58)));
        const __m512d t248 = _mm512_fnmadd_pd(t56, _mm512_fnmadd_pd(t52, _mm512_fnmadd_pd(t47, t48, t50), t54), t58);
        const __m512d t249 = _mm512_fnmadd_pd(t45, t209, t248);
        const __m512d t264 = _mm512_fmadd_pd(t45, t209, t248);
        const __m512d t252 = _mm512_fnmadd_pd(t56, _mm512_fnmadd_pd(t52, _mm512_fnmadd_pd(t48, t50, t54), t47), t58);
        const __m512d t253 = _mm512_fnmadd_pd(t45, t221, t252);
        const __m512d t262 = _mm512_fmadd_pd(t45, t221, t252);
        const __m512d t256 = _mm512_fnmadd_pd(t56, _mm512_fnmadd_pd(t52, _mm512_fnmadd_pd(t48, t54, t47), t50), t58);
        const __m512d t257 = _mm512_fnmadd_pd(t45, t233, t256);
        const __m512d t260 = _mm512_fmadd_pd(t45, t233, t256);
        const __m512d t77 = lane_im_0;
        const __m512d t139 = _mm512_add_pd(t74, _mm512_add_pd(t69, _mm512_add_pd(t71, t77)));
        const __m512d t250 = _mm512_fnmadd_pd(t56, _mm512_fnmadd_pd(t52, _mm512_fnmadd_pd(t48, t69, t71), t74), t77);
        const __m512d t251 = _mm512_fnmadd_pd(t45, t215, t250);
        const __m512d t265 = _mm512_fmadd_pd(t45, t215, t250);
        const __m512d t254 = _mm512_fnmadd_pd(t56, _mm512_fnmadd_pd(t52, _mm512_fnmadd_pd(t48, t71, t74), t69), t77);
        const __m512d t255 = _mm512_fnmadd_pd(t45, t227, t254);
        const __m512d t263 = _mm512_fmadd_pd(t45, t227, t254);
        const __m512d t258 = _mm512_fnmadd_pd(t56, _mm512_fnmadd_pd(t52, _mm512_fnmadd_pd(t48, t74, t69), t71), t77);
        const __m512d t259 = _mm512_fnmadd_pd(t45, t239, t258);
        const __m512d t261 = _mm512_fmadd_pd(t45, t239, t258);
        /* ZBlockSplit store edge */
        _mm512_storeu_pd(&zout[2*(size_t)k], t136);
        _mm512_storeu_pd(&zout[2*(size_t)k + 8], t139);
        _mm512_storeu_pd(&zout[2*((size_t)1*Ls + k)], t264);
        _mm512_storeu_pd(&zout[2*((size_t)1*Ls + k) + 8], t265);
        _mm512_storeu_pd(&zout[2*((size_t)2*Ls + k)], t262);
        _mm512_storeu_pd(&zout[2*((size_t)2*Ls + k) + 8], t263);
        _mm512_storeu_pd(&zout[2*((size_t)3*Ls + k)], t260);
        _mm512_storeu_pd(&zout[2*((size_t)3*Ls + k) + 8], t261);
        _mm512_storeu_pd(&zout[2*((size_t)4*Ls + k)], t257);
        _mm512_storeu_pd(&zout[2*((size_t)4*Ls + k) + 8], t259);
        _mm512_storeu_pd(&zout[2*((size_t)5*Ls + k)], t253);
        _mm512_storeu_pd(&zout[2*((size_t)5*Ls + k) + 8], t255);
        _mm512_storeu_pd(&zout[2*((size_t)6*Ls + k)], t249);
        _mm512_storeu_pd(&zout[2*((size_t)6*Ls + k) + 8], t251);
    }
}

__attribute__((target("avx512f")))
void radix7_z_tmg_fwd_avx512(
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
        _ztmg7f_body(bp, bp, twg, Ls, count);
        bp += 2 * (size_t)7 * Ls;
        /* ZTURN-T: the cursor RESETS per group (CONTRACT.md 3) */
    }
}
