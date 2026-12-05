/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix7_z_tmg_bwd_avx2 - a middle stage of ZTURN-T, of radix 7: combines 7 adjacent runs of the
 * work plane into one, in place.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   The plane holds runs of Ls complex elements side by side. One call runs Gs groups: in each, 7
 *   adjacent runs become one run of 7 x Ls elements, in place. For each of the `count` columns of
 *   a run, leg l, for l = 1..6, is multiplied by its twiddle, and then the backward DFT of the 7
 *   legs is taken. Not normalized.
 *   tw_re is one stream for the stage: for each group of 4 columns, 6 records of 4 cosines and
 *   then 4 sines. The twiddle varies along a run and is the same in every group, so the stream
 *   starts again for each group. The caller passes the table conjugated. tw_im is not used.
 *   A kernel of the interleaved library: the caller's data is interleaved complex, and the work
 *   plane of ZTURN-T is in blocks of 4 real parts and then 4 imaginary parts.
 *   count must be a multiple of 4: the loop takes 4 columns for each iteration.
 *
 * Figures, one iteration of the column loop: 4 columns
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             84: 18 add/sub, 12 mul, 54 fused multiply-add, 0 sign flips
 *   shuffles               0
 *   loads / stores         26 / 14
 *   values alive at once   24 at most, in the order written
 *   stack, GCC 16.2 -O3    5 stores, 6 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 7 --zp-tmgb --isa avx2 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static __attribute__((always_inline)) inline void _ztmg7b_body(
    const double * zin, double * zout,
    const double *tw_re, size_t Ls, size_t count)
{
    for (size_t k = 0; k + 4 <= count; k += 4) {
        /* ZBlockSplit load edge */
        const __m256d lane_re_0 = _mm256_loadu_pd(&zin[2*(size_t)k]);
        const __m256d lane_im_0 = _mm256_loadu_pd(&zin[2*(size_t)k + 4]);
        const __m256d lane_re_1 = _mm256_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m256d lane_im_1 = _mm256_loadu_pd(&zin[2*((size_t)1*Ls + k) + 4]);
        const __m256d lane_re_2 = _mm256_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m256d lane_im_2 = _mm256_loadu_pd(&zin[2*((size_t)2*Ls + k) + 4]);
        const __m256d lane_re_3 = _mm256_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m256d lane_im_3 = _mm256_loadu_pd(&zin[2*((size_t)3*Ls + k) + 4]);
        const __m256d lane_re_4 = _mm256_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m256d lane_im_4 = _mm256_loadu_pd(&zin[2*((size_t)4*Ls + k) + 4]);
        const __m256d lane_re_5 = _mm256_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m256d lane_im_5 = _mm256_loadu_pd(&zin[2*((size_t)5*Ls + k) + 4]);
        const __m256d lane_re_6 = _mm256_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m256d lane_im_6 = _mm256_loadu_pd(&zin[2*((size_t)6*Ls + k) + 4]);
        /* SU-scheduled body (pipeline) */
        const __m256d t50 = _mm256_set1_pd(0.35689586789220945);
        const __m256d t13 = _mm256_set1_pd(0.55495813208737121);
        const __m256d t54 = _mm256_set1_pd(0.69202147163009586);
        const __m256d t29 = _mm256_set1_pd(0.80193773580483829);
        const __m256d t58 = _mm256_set1_pd(0.90096886790241915);
        const __m256d t45 = _mm256_set1_pd(0.97492791218182362);
        const __m256d t0 = lane_re_4;
        const __m256d t1 = _mm256_loadu_pd(&tw_re[12*(size_t)k + 28]);
        const __m256d t2 = lane_im_4;
        const __m256d t3 = _mm256_loadu_pd(&tw_re[12*(size_t)k + 24]);
        const __m256d t4 = _mm256_fnmadd_pd(t2, t1, _mm256_mul_pd(t0, t3));
        const __m256d t5 = _mm256_fmadd_pd(t0, t1, _mm256_mul_pd(t2, t3));
        const __m256d t6 = lane_re_3;
        const __m256d t7 = _mm256_loadu_pd(&tw_re[12*(size_t)k + 20]);
        const __m256d t8 = lane_im_3;
        const __m256d t9 = _mm256_loadu_pd(&tw_re[12*(size_t)k + 16]);
        const __m256d t10 = _mm256_fnmadd_pd(t8, t7, _mm256_mul_pd(t6, t9));
        const __m256d t11 = _mm256_fmadd_pd(t6, t7, _mm256_mul_pd(t8, t9));
        const __m256d t56 = _mm256_add_pd(t4, t10);
        const __m256d t77 = _mm256_add_pd(t5, t11);
        const __m256d t12 = _mm256_sub_pd(t11, t5);
        const __m256d t63 = _mm256_sub_pd(t4, t10);
        const __m256d t15 = lane_re_6;
        const __m256d t16 = _mm256_loadu_pd(&tw_re[12*(size_t)k + 44]);
        const __m256d t17 = lane_im_6;
        const __m256d t18 = _mm256_loadu_pd(&tw_re[12*(size_t)k + 40]);
        const __m256d t19 = _mm256_fnmadd_pd(t17, t16, _mm256_mul_pd(t15, t18));
        const __m256d t20 = _mm256_fmadd_pd(t15, t16, _mm256_mul_pd(t17, t18));
        const __m256d t21 = lane_re_1;
        const __m256d t22 = _mm256_loadu_pd(&tw_re[12*(size_t)k + 4]);
        const __m256d t23 = lane_im_1;
        const __m256d t24 = _mm256_loadu_pd(&tw_re[12*(size_t)k + 0]);
        const __m256d t25 = _mm256_fnmadd_pd(t23, t22, _mm256_mul_pd(t21, t24));
        const __m256d t26 = _mm256_fmadd_pd(t21, t22, _mm256_mul_pd(t23, t24));
        const __m256d t52 = _mm256_add_pd(t19, t25);
        const __m256d t74 = _mm256_add_pd(t20, t26);
        const __m256d t27 = _mm256_sub_pd(t26, t20);
        const __m256d t65 = _mm256_sub_pd(t19, t25);
        const __m256d t31 = lane_re_5;
        const __m256d t32 = _mm256_loadu_pd(&tw_re[12*(size_t)k + 36]);
        const __m256d t33 = lane_im_5;
        const __m256d t34 = _mm256_loadu_pd(&tw_re[12*(size_t)k + 32]);
        const __m256d t35 = _mm256_fnmadd_pd(t33, t32, _mm256_mul_pd(t31, t34));
        const __m256d t36 = _mm256_fmadd_pd(t31, t32, _mm256_mul_pd(t33, t34));
        const __m256d t37 = lane_re_2;
        const __m256d t38 = _mm256_loadu_pd(&tw_re[12*(size_t)k + 12]);
        const __m256d t39 = lane_im_2;
        const __m256d t40 = _mm256_loadu_pd(&tw_re[12*(size_t)k + 8]);
        const __m256d t41 = _mm256_fnmadd_pd(t39, t38, _mm256_mul_pd(t37, t40));
        const __m256d t42 = _mm256_fmadd_pd(t37, t38, _mm256_mul_pd(t39, t40));
        const __m256d t49 = _mm256_add_pd(t35, t41);
        const __m256d t72 = _mm256_add_pd(t36, t42);
        const __m256d t43 = _mm256_sub_pd(t42, t36);
        const __m256d t68 = _mm256_sub_pd(t35, t41);
        const __m256d t213 = _mm256_fmadd_pd(t29, _mm256_fmadd_pd(t12, t13, t27), t43);
        const __m256d t219 = _mm256_fmadd_pd(t29, _mm256_fmadd_pd(t13, t63, t65), t68);
        const __m256d t225 = _mm256_fnmadd_pd(t29, _mm256_fmadd_pd(t13, t43, t12), t27);
        const __m256d t231 = _mm256_fnmadd_pd(t29, _mm256_fmadd_pd(t13, t68, t63), t65);
        const __m256d t237 = _mm256_fnmadd_pd(t29, _mm256_fnmadd_pd(t13, t27, t43), t12);
        const __m256d t243 = _mm256_fnmadd_pd(t29, _mm256_fnmadd_pd(t13, t65, t68), t63);
        const __m256d t60 = lane_re_0;
        const __m256d t143 = _mm256_add_pd(t56, _mm256_add_pd(t49, _mm256_add_pd(t52, t60)));
        const __m256d t255 = _mm256_fnmadd_pd(t58, _mm256_fnmadd_pd(t54, _mm256_fnmadd_pd(t49, t50, t52), t56), t60);
        const __m256d t256 = _mm256_fmadd_pd(t45, t213, t255);
        const __m256d t271 = _mm256_fnmadd_pd(t45, t213, t255);
        const __m256d t259 = _mm256_fnmadd_pd(t58, _mm256_fnmadd_pd(t54, _mm256_fnmadd_pd(t50, t52, t56), t49), t60);
        const __m256d t260 = _mm256_fmadd_pd(t45, t225, t259);
        const __m256d t269 = _mm256_fnmadd_pd(t45, t225, t259);
        const __m256d t263 = _mm256_fnmadd_pd(t58, _mm256_fnmadd_pd(t54, _mm256_fnmadd_pd(t50, t56, t49), t52), t60);
        const __m256d t264 = _mm256_fmadd_pd(t45, t237, t263);
        const __m256d t267 = _mm256_fnmadd_pd(t45, t237, t263);
        const __m256d t80 = lane_im_0;
        const __m256d t146 = _mm256_add_pd(t77, _mm256_add_pd(t72, _mm256_add_pd(t74, t80)));
        const __m256d t257 = _mm256_fnmadd_pd(t58, _mm256_fnmadd_pd(t54, _mm256_fnmadd_pd(t50, t72, t74), t77), t80);
        const __m256d t258 = _mm256_fmadd_pd(t45, t219, t257);
        const __m256d t272 = _mm256_fnmadd_pd(t45, t219, t257);
        const __m256d t261 = _mm256_fnmadd_pd(t58, _mm256_fnmadd_pd(t54, _mm256_fnmadd_pd(t50, t74, t77), t72), t80);
        const __m256d t262 = _mm256_fmadd_pd(t45, t231, t261);
        const __m256d t270 = _mm256_fnmadd_pd(t45, t231, t261);
        const __m256d t265 = _mm256_fnmadd_pd(t58, _mm256_fnmadd_pd(t54, _mm256_fnmadd_pd(t50, t77, t72), t74), t80);
        const __m256d t266 = _mm256_fmadd_pd(t45, t243, t265);
        const __m256d t268 = _mm256_fnmadd_pd(t45, t243, t265);
        /* ZBlockSplit store edge */
        _mm256_storeu_pd(&zout[2*(size_t)k], t143);
        _mm256_storeu_pd(&zout[2*(size_t)k + 4], t146);
        _mm256_storeu_pd(&zout[2*((size_t)1*Ls + k)], t271);
        _mm256_storeu_pd(&zout[2*((size_t)1*Ls + k) + 4], t272);
        _mm256_storeu_pd(&zout[2*((size_t)2*Ls + k)], t269);
        _mm256_storeu_pd(&zout[2*((size_t)2*Ls + k) + 4], t270);
        _mm256_storeu_pd(&zout[2*((size_t)3*Ls + k)], t267);
        _mm256_storeu_pd(&zout[2*((size_t)3*Ls + k) + 4], t268);
        _mm256_storeu_pd(&zout[2*((size_t)4*Ls + k)], t264);
        _mm256_storeu_pd(&zout[2*((size_t)4*Ls + k) + 4], t266);
        _mm256_storeu_pd(&zout[2*((size_t)5*Ls + k)], t260);
        _mm256_storeu_pd(&zout[2*((size_t)5*Ls + k) + 4], t262);
        _mm256_storeu_pd(&zout[2*((size_t)6*Ls + k)], t256);
        _mm256_storeu_pd(&zout[2*((size_t)6*Ls + k) + 4], t258);
    }
}

__attribute__((target("avx2,fma")))
void radix7_z_tmg_bwd_avx2(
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
        _ztmg7b_body(bp, bp, twg, Ls, count);
        bp += 2 * (size_t)7 * Ls;
        /* ZTURN-T: the cursor RESETS per group (CONTRACT.md 3) */
    }
}
