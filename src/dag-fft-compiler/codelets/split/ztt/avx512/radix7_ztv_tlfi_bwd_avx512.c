/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix7_ztv_tlfi_bwd_avx512 - the last stage of ZTURN-T, of radix 7: combines 7 runs of the work
 * plane and stores the output in natural order, with a prefetch of the destination.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   The combination is that of a middle stage: for each of the `count` columns of a run of Ls
 *   elements, leg l, for l = 1..6, is multiplied by its twiddle, and then the backward DFT of the
 *   7 legs is taken. But the output leaves the plane: output p of column k goes to the caller's
 *   output, with the outputs OLs apart, which is natural order. Not normalized.
 *   tw_re is one stream for the stage: for each group of 8 columns, 6 records of 8 cosines and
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
 *   arithmetic             84: 18 add/sub, 12 mul, 54 fused multiply-add, 0 sign flips
 *   shuffles               0
 *   loads / stores         14 / 14, and 12 broadcasts of a scalar
 *   prefetches             14
 *   values alive at once   24 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 7 --zp-tvlfib --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static __attribute__((always_inline)) inline void _ztvtlfi7b_body(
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
        /* zturn-ts lane-major store edge (element pitch ep) */
        /* SU-scheduled body (pipeline) */
        const __m512d t50 = _mm512_set1_pd(0.35689586789220945);
        const __m512d t13 = _mm512_set1_pd(0.55495813208737121);
        const __m512d t54 = _mm512_set1_pd(0.69202147163009586);
        const __m512d t29 = _mm512_set1_pd(0.80193773580483829);
        const __m512d t58 = _mm512_set1_pd(0.90096886790241915);
        const __m512d t45 = _mm512_set1_pd(0.97492791218182362);
        const __m512d t0 = lane_re_4;
        const __m512d t1 = _mm512_set1_pd(tw_re[12*(size_t)k + 7]);
        const __m512d t2 = lane_im_4;
        const __m512d t3 = _mm512_set1_pd(tw_re[12*(size_t)k + 6]);
        const __m512d t4 = _mm512_fnmadd_pd(t2, t1, _mm512_mul_pd(t0, t3));
        const __m512d t5 = _mm512_fmadd_pd(t0, t1, _mm512_mul_pd(t2, t3));
        const __m512d t6 = lane_re_3;
        const __m512d t7 = _mm512_set1_pd(tw_re[12*(size_t)k + 5]);
        const __m512d t8 = lane_im_3;
        const __m512d t9 = _mm512_set1_pd(tw_re[12*(size_t)k + 4]);
        const __m512d t10 = _mm512_fnmadd_pd(t8, t7, _mm512_mul_pd(t6, t9));
        const __m512d t11 = _mm512_fmadd_pd(t6, t7, _mm512_mul_pd(t8, t9));
        const __m512d t56 = _mm512_add_pd(t4, t10);
        const __m512d t77 = _mm512_add_pd(t5, t11);
        const __m512d t12 = _mm512_sub_pd(t11, t5);
        const __m512d t63 = _mm512_sub_pd(t4, t10);
        const __m512d t15 = lane_re_6;
        const __m512d t16 = _mm512_set1_pd(tw_re[12*(size_t)k + 11]);
        const __m512d t17 = lane_im_6;
        const __m512d t18 = _mm512_set1_pd(tw_re[12*(size_t)k + 10]);
        const __m512d t19 = _mm512_fnmadd_pd(t17, t16, _mm512_mul_pd(t15, t18));
        const __m512d t20 = _mm512_fmadd_pd(t15, t16, _mm512_mul_pd(t17, t18));
        const __m512d t21 = lane_re_1;
        const __m512d t22 = _mm512_set1_pd(tw_re[12*(size_t)k + 1]);
        const __m512d t23 = lane_im_1;
        const __m512d t24 = _mm512_set1_pd(tw_re[12*(size_t)k + 0]);
        const __m512d t25 = _mm512_fnmadd_pd(t23, t22, _mm512_mul_pd(t21, t24));
        const __m512d t26 = _mm512_fmadd_pd(t21, t22, _mm512_mul_pd(t23, t24));
        const __m512d t52 = _mm512_add_pd(t19, t25);
        const __m512d t74 = _mm512_add_pd(t20, t26);
        const __m512d t27 = _mm512_sub_pd(t26, t20);
        const __m512d t65 = _mm512_sub_pd(t19, t25);
        const __m512d t31 = lane_re_5;
        const __m512d t32 = _mm512_set1_pd(tw_re[12*(size_t)k + 9]);
        const __m512d t33 = lane_im_5;
        const __m512d t34 = _mm512_set1_pd(tw_re[12*(size_t)k + 8]);
        const __m512d t35 = _mm512_fnmadd_pd(t33, t32, _mm512_mul_pd(t31, t34));
        const __m512d t36 = _mm512_fmadd_pd(t31, t32, _mm512_mul_pd(t33, t34));
        const __m512d t37 = lane_re_2;
        const __m512d t38 = _mm512_set1_pd(tw_re[12*(size_t)k + 3]);
        const __m512d t39 = lane_im_2;
        const __m512d t40 = _mm512_set1_pd(tw_re[12*(size_t)k + 2]);
        const __m512d t41 = _mm512_fnmadd_pd(t39, t38, _mm512_mul_pd(t37, t40));
        const __m512d t42 = _mm512_fmadd_pd(t37, t38, _mm512_mul_pd(t39, t40));
        const __m512d t49 = _mm512_add_pd(t35, t41);
        const __m512d t72 = _mm512_add_pd(t36, t42);
        const __m512d t43 = _mm512_sub_pd(t42, t36);
        const __m512d t68 = _mm512_sub_pd(t35, t41);
        const __m512d t213 = _mm512_fmadd_pd(t29, _mm512_fmadd_pd(t12, t13, t27), t43);
        const __m512d t219 = _mm512_fmadd_pd(t29, _mm512_fmadd_pd(t13, t63, t65), t68);
        const __m512d t225 = _mm512_fnmadd_pd(t29, _mm512_fmadd_pd(t13, t43, t12), t27);
        const __m512d t231 = _mm512_fnmadd_pd(t29, _mm512_fmadd_pd(t13, t68, t63), t65);
        const __m512d t237 = _mm512_fnmadd_pd(t29, _mm512_fnmadd_pd(t13, t27, t43), t12);
        const __m512d t243 = _mm512_fnmadd_pd(t29, _mm512_fnmadd_pd(t13, t65, t68), t63);
        const __m512d t60 = lane_re_0;
        const __m512d t143 = _mm512_add_pd(t56, _mm512_add_pd(t49, _mm512_add_pd(t52, t60)));
        const __m512d t255 = _mm512_fnmadd_pd(t58, _mm512_fnmadd_pd(t54, _mm512_fnmadd_pd(t49, t50, t52), t56), t60);
        const __m512d t256 = _mm512_fmadd_pd(t45, t213, t255);
        const __m512d t271 = _mm512_fnmadd_pd(t45, t213, t255);
        const __m512d t259 = _mm512_fnmadd_pd(t58, _mm512_fnmadd_pd(t54, _mm512_fnmadd_pd(t50, t52, t56), t49), t60);
        const __m512d t260 = _mm512_fmadd_pd(t45, t225, t259);
        const __m512d t269 = _mm512_fnmadd_pd(t45, t225, t259);
        const __m512d t263 = _mm512_fnmadd_pd(t58, _mm512_fnmadd_pd(t54, _mm512_fnmadd_pd(t50, t56, t49), t52), t60);
        const __m512d t264 = _mm512_fmadd_pd(t45, t237, t263);
        const __m512d t267 = _mm512_fnmadd_pd(t45, t237, t263);
        const __m512d t80 = lane_im_0;
        const __m512d t146 = _mm512_add_pd(t77, _mm512_add_pd(t72, _mm512_add_pd(t74, t80)));
        _mm512_storeu_pd(&out_re[ep*(size_t)k], t143);
        _mm512_storeu_pd(&out_im[ep*(size_t)k], t146);
        const __m512d t257 = _mm512_fnmadd_pd(t58, _mm512_fnmadd_pd(t54, _mm512_fnmadd_pd(t50, t72, t74), t77), t80);
        const __m512d t258 = _mm512_fmadd_pd(t45, t219, t257);
        _mm512_storeu_pd(&out_re[ep*((size_t)6*OLs + k)], t256);
        _mm512_storeu_pd(&out_im[ep*((size_t)6*OLs + k)], t258);
        const __m512d t272 = _mm512_fnmadd_pd(t45, t219, t257);
        _mm512_storeu_pd(&out_re[ep*((size_t)1*OLs + k)], t271);
        _mm512_storeu_pd(&out_im[ep*((size_t)1*OLs + k)], t272);
        const __m512d t261 = _mm512_fnmadd_pd(t58, _mm512_fnmadd_pd(t54, _mm512_fnmadd_pd(t50, t74, t77), t72), t80);
        const __m512d t262 = _mm512_fmadd_pd(t45, t231, t261);
        _mm512_storeu_pd(&out_re[ep*((size_t)5*OLs + k)], t260);
        _mm512_storeu_pd(&out_im[ep*((size_t)5*OLs + k)], t262);
        const __m512d t270 = _mm512_fnmadd_pd(t45, t231, t261);
        _mm512_storeu_pd(&out_re[ep*((size_t)2*OLs + k)], t269);
        _mm512_storeu_pd(&out_im[ep*((size_t)2*OLs + k)], t270);
        const __m512d t265 = _mm512_fnmadd_pd(t58, _mm512_fnmadd_pd(t54, _mm512_fnmadd_pd(t50, t77, t72), t74), t80);
        const __m512d t266 = _mm512_fmadd_pd(t45, t243, t265);
        _mm512_storeu_pd(&out_re[ep*((size_t)4*OLs + k)], t264);
        _mm512_storeu_pd(&out_im[ep*((size_t)4*OLs + k)], t266);
        const __m512d t268 = _mm512_fnmadd_pd(t45, t243, t265);
        _mm512_storeu_pd(&out_re[ep*((size_t)3*OLs + k)], t267);
        _mm512_storeu_pd(&out_im[ep*((size_t)3*OLs + k)], t268);
    }
    }
}

__attribute__((target("avx512f")))
void radix7_ztv_tlfi_bwd_avx512(
    const double *in_re, const double *in_im, double *out_re, double *out_im,
    const double *tw_re, const size_t *rb, size_t Ls, size_t Gs, size_t OLs, size_t count, size_t ep, size_t nb, size_t gp)
{
    (void)rb;
    for (size_t g = 0; g < Gs; g++)
        _ztvtlfi7b_body(in_re + g * 56 * Ls, in_im + g * 56 * Ls, out_re + g * ep * 7 * OLs, out_im + g * ep * 7 * OLs, tw_re, Ls, OLs, ep, nb, gp, count);
}
