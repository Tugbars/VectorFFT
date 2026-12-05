/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix5_z_tmgd_fwd_avx512 - a middle stage of the plain schedule of ZTURN-T, of radix 5:
 * combines 5 adjacent runs of the work plane into one, in place.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   The plane holds runs of Ls complex elements side by side. One call runs Gs groups: in each, 5
 *   adjacent runs become one run of 5 x Ls elements, in place. For each of the `count` columns of
 *   a run, the forward DFT of the 5 legs is taken, and then output p, for p = 1..4, is multiplied
 *   by its twiddle.
 *   tw_re is one stream for the stage: for each group of 8 columns, 4 records of 8 cosines and
 *   then 8 sines. The twiddle varies along a run and is the same in every group, so the stream
 *   starts again for each group. tw_im is not used.
 *   A kernel of the interleaved library: the caller's data is interleaved complex, and the work
 *   plane of ZTURN-T is in blocks of 8 real parts and then 8 imaginary parts.
 *   count must be a multiple of 8: the loop takes 8 columns for each iteration.
 *
 * Figures, one iteration of the column loop: 8 columns
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             48: 14 add/sub, 8 mul, 26 fused multiply-add, 0 sign flips
 *   shuffles               0
 *   loads / stores         18 / 10
 *   values alive at once   16 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 5 --zp-tmgd --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static __attribute__((always_inline)) inline void _ztmgd5f_body(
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
        /* SU-scheduled body (pipeline) */
        const __m512d t28 = _mm512_set1_pd(0.25);
        const __m512d t19 = _mm512_set1_pd(0.6180339887498949);
        const __m512d t26 = _mm512_set1_pd(0.55901699437494745);
        const __m512d t23 = _mm512_set1_pd(0.95105651629515353);
        const __m512d t0 = lane_re_3;
        const __m512d t1 = lane_re_2;
        const __m512d t2 = _mm512_add_pd(t0, t1);
        const __m512d t34 = _mm512_sub_pd(t1, t0);
        const __m512d t3 = lane_re_4;
        const __m512d t4 = lane_re_1;
        const __m512d t5 = _mm512_add_pd(t3, t4);
        const __m512d t6 = _mm512_add_pd(t2, t5);
        const __m512d t36 = _mm512_sub_pd(t4, t3);
        const __m512d t25 = _mm512_sub_pd(t5, t2);
        const __m512d t81 = _mm512_fmadd_pd(t19, t34, t36);
        const __m512d t90 = _mm512_fnmadd_pd(t19, t36, t34);
        const __m512d t7 = lane_re_0;
        const __m512d t8 = _mm512_add_pd(t6, t7);
        const __m512d t76 = _mm512_fnmadd_pd(t6, t28, t7);
        const __m512d t104 = _mm512_fmadd_pd(t25, t26, t76);
        const __m512d t110 = _mm512_fnmadd_pd(t25, t26, t76);
        const __m512d t9 = lane_im_3;
        const __m512d t10 = lane_im_2;
        const __m512d t11 = _mm512_add_pd(t9, t10);
        const __m512d t18 = _mm512_sub_pd(t10, t9);
        const __m512d t12 = lane_im_4;
        const __m512d t13 = lane_im_1;
        const __m512d t14 = _mm512_add_pd(t12, t13);
        const __m512d t15 = _mm512_add_pd(t11, t14);
        const __m512d t21 = _mm512_sub_pd(t13, t12);
        const __m512d t39 = _mm512_sub_pd(t14, t11);
        const __m512d t74 = _mm512_fmadd_pd(t18, t19, t21);
        const __m512d t87 = _mm512_fnmadd_pd(t19, t21, t18);
        const __m512d t105 = _mm512_fmadd_pd(t23, t74, t104);
        const __m512d t111 = _mm512_fnmadd_pd(t23, t87, t110);
        const __m512d t116 = _mm512_fmadd_pd(t23, t87, t110);
        const __m512d t120 = _mm512_fnmadd_pd(t23, t74, t104);
        const __m512d t16 = lane_im_0;
        const __m512d t17 = _mm512_add_pd(t15, t16);
        const __m512d t79 = _mm512_fnmadd_pd(t15, t28, t16);
        const __m512d t106 = _mm512_fmadd_pd(t26, t39, t79);
        const __m512d t112 = _mm512_fnmadd_pd(t26, t39, t79);
        const __m512d t107 = _mm512_fnmadd_pd(t23, t81, t106);
        const __m512d t113 = _mm512_fmadd_pd(t23, t90, t112);
        const __m512d t117 = _mm512_fnmadd_pd(t23, t90, t112);
        const __m512d t121 = _mm512_fmadd_pd(t23, t81, t106);
        const __m512d t33 = _mm512_loadu_pd(&tw_re[8*(size_t)k + 0]);
        const __m512d t45 = _mm512_loadu_pd(&tw_re[8*(size_t)k + 8]);
        const __m512d t108 = _mm512_fnmadd_pd(t107, t45, _mm512_mul_pd(t105, t33));
        const __m512d t109 = _mm512_fmadd_pd(t105, t45, _mm512_mul_pd(t107, t33));
        const __m512d t53 = _mm512_loadu_pd(&tw_re[8*(size_t)k + 16]);
        const __m512d t59 = _mm512_loadu_pd(&tw_re[8*(size_t)k + 24]);
        const __m512d t114 = _mm512_fnmadd_pd(t113, t59, _mm512_mul_pd(t111, t53));
        const __m512d t115 = _mm512_fmadd_pd(t111, t59, _mm512_mul_pd(t113, t53));
        const __m512d t63 = _mm512_loadu_pd(&tw_re[8*(size_t)k + 32]);
        const __m512d t65 = _mm512_loadu_pd(&tw_re[8*(size_t)k + 40]);
        const __m512d t118 = _mm512_fnmadd_pd(t117, t65, _mm512_mul_pd(t116, t63));
        const __m512d t119 = _mm512_fmadd_pd(t116, t65, _mm512_mul_pd(t117, t63));
        const __m512d t69 = _mm512_loadu_pd(&tw_re[8*(size_t)k + 48]);
        const __m512d t71 = _mm512_loadu_pd(&tw_re[8*(size_t)k + 56]);
        const __m512d t122 = _mm512_fnmadd_pd(t121, t71, _mm512_mul_pd(t120, t69));
        const __m512d t123 = _mm512_fmadd_pd(t120, t71, _mm512_mul_pd(t121, t69));
        /* ZBlockSplit store edge */
        _mm512_storeu_pd(&zout[2*(size_t)k], t8);
        _mm512_storeu_pd(&zout[2*(size_t)k + 8], t17);
        _mm512_storeu_pd(&zout[2*((size_t)1*Ls + k)], t108);
        _mm512_storeu_pd(&zout[2*((size_t)1*Ls + k) + 8], t109);
        _mm512_storeu_pd(&zout[2*((size_t)2*Ls + k)], t114);
        _mm512_storeu_pd(&zout[2*((size_t)2*Ls + k) + 8], t115);
        _mm512_storeu_pd(&zout[2*((size_t)3*Ls + k)], t118);
        _mm512_storeu_pd(&zout[2*((size_t)3*Ls + k) + 8], t119);
        _mm512_storeu_pd(&zout[2*((size_t)4*Ls + k)], t122);
        _mm512_storeu_pd(&zout[2*((size_t)4*Ls + k) + 8], t123);
    }
}

__attribute__((target("avx512f")))
void radix5_z_tmgd_fwd_avx512(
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
        _ztmgd5f_body(bp, bp, twg, Ls, count);
        bp += 2 * (size_t)5 * Ls;
        /* ZTURN-T: the cursor RESETS per group (CONTRACT.md 3) */
    }
}
