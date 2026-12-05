/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix7_ztv_tlfi_fwd_avx2 - the last stage of ZTURN-T, of radix 7: combines 7 runs of the work
 * plane and stores the output in natural order, with a prefetch of the destination.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   The combination is that of a middle stage: for each of the `count` columns of a run of Ls
 *   elements, leg l, for l = 1..6, is multiplied by its twiddle, and then the forward DFT of the
 *   7 legs is taken. But the output leaves the plane: output p of column k goes to the caller's
 *   output, with the outputs OLs apart, which is natural order.
 *   tw_re is one stream for the stage: for each group of 4 columns, 6 records of 4 cosines and
 *   then 4 sines. The twiddle varies along a run and is the same in every group, so the stream
 *   starts again for each group. tw_im is not used.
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
 *   arithmetic             84: 18 add/sub, 12 mul, 54 fused multiply-add, 0 sign flips
 *   shuffles               0
 *   loads / stores         14 / 14, and 12 broadcasts of a scalar
 *   prefetches             14
 *   values alive at once   24 at most, in the order written
 *   stack, GCC 16.2 -O3    3 stores, 4 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 7 --zp-tvlfi --isa avx2 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static __attribute__((always_inline)) inline void _ztvtlfi7f_body(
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
        /* zturn-ts lane-major store edge (element pitch ep) */
        /* SU-scheduled body (pipeline) */
        const __m256d t48 = _mm256_set1_pd(0.35689586789220945);
        const __m256d t13 = _mm256_set1_pd(0.55495813208737121);
        const __m256d t52 = _mm256_set1_pd(0.69202147163009586);
        const __m256d t29 = _mm256_set1_pd(0.80193773580483829);
        const __m256d t56 = _mm256_set1_pd(0.90096886790241915);
        const __m256d t45 = _mm256_set1_pd(0.97492791218182362);
        const __m256d t0 = lane_re_4;
        const __m256d t1 = _mm256_set1_pd(tw_re[12*(size_t)k + 7]);
        const __m256d t2 = lane_im_4;
        const __m256d t3 = _mm256_set1_pd(tw_re[12*(size_t)k + 6]);
        const __m256d t4 = _mm256_fnmadd_pd(t2, t1, _mm256_mul_pd(t0, t3));
        const __m256d t5 = _mm256_fmadd_pd(t0, t1, _mm256_mul_pd(t2, t3));
        const __m256d t6 = lane_re_3;
        const __m256d t7 = _mm256_set1_pd(tw_re[12*(size_t)k + 5]);
        const __m256d t8 = lane_im_3;
        const __m256d t9 = _mm256_set1_pd(tw_re[12*(size_t)k + 4]);
        const __m256d t10 = _mm256_fnmadd_pd(t8, t7, _mm256_mul_pd(t6, t9));
        const __m256d t11 = _mm256_fmadd_pd(t6, t7, _mm256_mul_pd(t8, t9));
        const __m256d t54 = _mm256_add_pd(t4, t10);
        const __m256d t74 = _mm256_add_pd(t5, t11);
        const __m256d t12 = _mm256_sub_pd(t11, t5);
        const __m256d t61 = _mm256_sub_pd(t4, t10);
        const __m256d t15 = lane_re_6;
        const __m256d t16 = _mm256_set1_pd(tw_re[12*(size_t)k + 11]);
        const __m256d t17 = lane_im_6;
        const __m256d t18 = _mm256_set1_pd(tw_re[12*(size_t)k + 10]);
        const __m256d t19 = _mm256_fnmadd_pd(t17, t16, _mm256_mul_pd(t15, t18));
        const __m256d t20 = _mm256_fmadd_pd(t15, t16, _mm256_mul_pd(t17, t18));
        const __m256d t21 = lane_re_1;
        const __m256d t22 = _mm256_set1_pd(tw_re[12*(size_t)k + 1]);
        const __m256d t23 = lane_im_1;
        const __m256d t24 = _mm256_set1_pd(tw_re[12*(size_t)k + 0]);
        const __m256d t25 = _mm256_fnmadd_pd(t23, t22, _mm256_mul_pd(t21, t24));
        const __m256d t26 = _mm256_fmadd_pd(t21, t22, _mm256_mul_pd(t23, t24));
        const __m256d t50 = _mm256_add_pd(t19, t25);
        const __m256d t71 = _mm256_add_pd(t20, t26);
        const __m256d t27 = _mm256_sub_pd(t26, t20);
        const __m256d t63 = _mm256_sub_pd(t19, t25);
        const __m256d t31 = lane_re_5;
        const __m256d t32 = _mm256_set1_pd(tw_re[12*(size_t)k + 9]);
        const __m256d t33 = lane_im_5;
        const __m256d t34 = _mm256_set1_pd(tw_re[12*(size_t)k + 8]);
        const __m256d t35 = _mm256_fnmadd_pd(t33, t32, _mm256_mul_pd(t31, t34));
        const __m256d t36 = _mm256_fmadd_pd(t31, t32, _mm256_mul_pd(t33, t34));
        const __m256d t37 = lane_re_2;
        const __m256d t38 = _mm256_set1_pd(tw_re[12*(size_t)k + 3]);
        const __m256d t39 = lane_im_2;
        const __m256d t40 = _mm256_set1_pd(tw_re[12*(size_t)k + 2]);
        const __m256d t41 = _mm256_fnmadd_pd(t39, t38, _mm256_mul_pd(t37, t40));
        const __m256d t42 = _mm256_fmadd_pd(t37, t38, _mm256_mul_pd(t39, t40));
        const __m256d t47 = _mm256_add_pd(t35, t41);
        const __m256d t69 = _mm256_add_pd(t36, t42);
        const __m256d t43 = _mm256_sub_pd(t42, t36);
        const __m256d t66 = _mm256_sub_pd(t35, t41);
        const __m256d t209 = _mm256_fmadd_pd(t29, _mm256_fmadd_pd(t12, t13, t27), t43);
        const __m256d t215 = _mm256_fmadd_pd(t29, _mm256_fmadd_pd(t13, t61, t63), t66);
        const __m256d t221 = _mm256_fnmadd_pd(t29, _mm256_fmadd_pd(t13, t43, t12), t27);
        const __m256d t227 = _mm256_fnmadd_pd(t29, _mm256_fmadd_pd(t13, t66, t61), t63);
        const __m256d t233 = _mm256_fnmadd_pd(t29, _mm256_fnmadd_pd(t13, t27, t43), t12);
        const __m256d t239 = _mm256_fnmadd_pd(t29, _mm256_fnmadd_pd(t13, t63, t66), t61);
        const __m256d t58 = lane_re_0;
        const __m256d t136 = _mm256_add_pd(t54, _mm256_add_pd(t47, _mm256_add_pd(t50, t58)));
        const __m256d t248 = _mm256_fnmadd_pd(t56, _mm256_fnmadd_pd(t52, _mm256_fnmadd_pd(t47, t48, t50), t54), t58);
        const __m256d t249 = _mm256_fnmadd_pd(t45, t209, t248);
        const __m256d t264 = _mm256_fmadd_pd(t45, t209, t248);
        const __m256d t252 = _mm256_fnmadd_pd(t56, _mm256_fnmadd_pd(t52, _mm256_fnmadd_pd(t48, t50, t54), t47), t58);
        const __m256d t253 = _mm256_fnmadd_pd(t45, t221, t252);
        const __m256d t262 = _mm256_fmadd_pd(t45, t221, t252);
        const __m256d t256 = _mm256_fnmadd_pd(t56, _mm256_fnmadd_pd(t52, _mm256_fnmadd_pd(t48, t54, t47), t50), t58);
        const __m256d t257 = _mm256_fnmadd_pd(t45, t233, t256);
        const __m256d t260 = _mm256_fmadd_pd(t45, t233, t256);
        const __m256d t77 = lane_im_0;
        const __m256d t139 = _mm256_add_pd(t74, _mm256_add_pd(t69, _mm256_add_pd(t71, t77)));
        _mm256_storeu_pd(&out_re[ep*(size_t)k], t136);
        _mm256_storeu_pd(&out_im[ep*(size_t)k], t139);
        const __m256d t250 = _mm256_fnmadd_pd(t56, _mm256_fnmadd_pd(t52, _mm256_fnmadd_pd(t48, t69, t71), t74), t77);
        const __m256d t251 = _mm256_fnmadd_pd(t45, t215, t250);
        _mm256_storeu_pd(&out_re[ep*((size_t)6*OLs + k)], t249);
        _mm256_storeu_pd(&out_im[ep*((size_t)6*OLs + k)], t251);
        const __m256d t265 = _mm256_fmadd_pd(t45, t215, t250);
        _mm256_storeu_pd(&out_re[ep*((size_t)1*OLs + k)], t264);
        _mm256_storeu_pd(&out_im[ep*((size_t)1*OLs + k)], t265);
        const __m256d t254 = _mm256_fnmadd_pd(t56, _mm256_fnmadd_pd(t52, _mm256_fnmadd_pd(t48, t71, t74), t69), t77);
        const __m256d t255 = _mm256_fnmadd_pd(t45, t227, t254);
        _mm256_storeu_pd(&out_re[ep*((size_t)5*OLs + k)], t253);
        _mm256_storeu_pd(&out_im[ep*((size_t)5*OLs + k)], t255);
        const __m256d t263 = _mm256_fmadd_pd(t45, t227, t254);
        _mm256_storeu_pd(&out_re[ep*((size_t)2*OLs + k)], t262);
        _mm256_storeu_pd(&out_im[ep*((size_t)2*OLs + k)], t263);
        const __m256d t258 = _mm256_fnmadd_pd(t56, _mm256_fnmadd_pd(t52, _mm256_fnmadd_pd(t48, t74, t69), t71), t77);
        const __m256d t259 = _mm256_fnmadd_pd(t45, t239, t258);
        _mm256_storeu_pd(&out_re[ep*((size_t)4*OLs + k)], t257);
        _mm256_storeu_pd(&out_im[ep*((size_t)4*OLs + k)], t259);
        const __m256d t261 = _mm256_fmadd_pd(t45, t239, t258);
        _mm256_storeu_pd(&out_re[ep*((size_t)3*OLs + k)], t260);
        _mm256_storeu_pd(&out_im[ep*((size_t)3*OLs + k)], t261);
    }
    }
}

__attribute__((target("avx2,fma")))
void radix7_ztv_tlfi_fwd_avx2(
    const double *in_re, const double *in_im, double *out_re, double *out_im,
    const double *tw_re, const size_t *rb, size_t Ls, size_t Gs, size_t OLs, size_t count, size_t ep, size_t nb, size_t gp)
{
    (void)rb;
    for (size_t g = 0; g < Gs; g++)
        _ztvtlfi7f_body(in_re + g * 28 * Ls, in_im + g * 28 * Ls, out_re + g * ep * 7 * OLs, out_im + g * ep * 7 * OLs, tw_re, Ls, OLs, ep, nb, gp, count);
}
