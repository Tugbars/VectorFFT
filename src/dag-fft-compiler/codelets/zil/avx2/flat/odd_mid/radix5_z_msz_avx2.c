/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix5_z_msz_fwd_avx2 - a forward stage of the flat chain, of radix 5, in place, with the real
 * and the imaginary parts apart in the registers.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   The data is interleaved in memory on both sides: the kernel takes the real and the imaginary
 *   parts apart as it loads, works on them without a shuffle, and joins them as it stores. One
 *   call runs Gs blocks. For each of the `count` columns k of a block, leg l, for l = 1..4, is
 *   multiplied by its twiddle, and then the forward DFT of the 5 legs zin[2*(l*Ls + k)] is taken.
 *   Output p goes to the place of leg p.
 *   tw_re holds, for each block, 4 records of 8 values: one cosine and then one sine, each
 *   broadcast to all the lanes. The kernel moves on by one set for each block. tw_im is not used.
 *   A kernel of the interleaved library: the caller's data is interleaved complex, and the work
 *   plane of ZTURN-T is in blocks of 4 real parts and then 4 imaginary parts.
 *   Any count of at least 1: 4 columns for each iteration of the main loop, then two columns in
 *   128-bit vectors, and then one column in scalar code.
 *
 * Figures, one iteration of the column loop: 4 columns
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             48: 14 add/sub, 8 mul, 26 fused multiply-add, 0 sign flips
 *   shuffles               20
 *   loads / stores         18 / 10
 *   values alive at once   18 at most, in the order written
 *   stack, GCC 16.2 -O3    11 stores, 9 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 5 --zp-msz --isa avx2 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static __attribute__((always_inline)) inline void _zsg5f_body(
    const double * __restrict__ zin, double * __restrict__ zout,
    const double *tw_re, size_t Ls, size_t count)
{
    size_t k = 0;
    for (; k + 4 <= count; k += 4) {
        /* Z load edge (DEINT) */
        const __m256d _zl_0 = _mm256_loadu_pd(&zin[2*(size_t)k]);
        const __m256d _zh_0 = _mm256_loadu_pd(&zin[2*(size_t)k + 4]);
        const __m256d lane_re_0 = _mm256_unpacklo_pd(_zl_0, _zh_0);
        const __m256d lane_im_0 = _mm256_unpackhi_pd(_zl_0, _zh_0);
        const __m256d _zl_1 = _mm256_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m256d _zh_1 = _mm256_loadu_pd(&zin[2*((size_t)1*Ls + k) + 4]);
        const __m256d lane_re_1 = _mm256_unpacklo_pd(_zl_1, _zh_1);
        const __m256d lane_im_1 = _mm256_unpackhi_pd(_zl_1, _zh_1);
        const __m256d _zl_2 = _mm256_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m256d _zh_2 = _mm256_loadu_pd(&zin[2*((size_t)2*Ls + k) + 4]);
        const __m256d lane_re_2 = _mm256_unpacklo_pd(_zl_2, _zh_2);
        const __m256d lane_im_2 = _mm256_unpackhi_pd(_zl_2, _zh_2);
        const __m256d _zl_3 = _mm256_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m256d _zh_3 = _mm256_loadu_pd(&zin[2*((size_t)3*Ls + k) + 4]);
        const __m256d lane_re_3 = _mm256_unpacklo_pd(_zl_3, _zh_3);
        const __m256d lane_im_3 = _mm256_unpackhi_pd(_zl_3, _zh_3);
        const __m256d _zl_4 = _mm256_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m256d _zh_4 = _mm256_loadu_pd(&zin[2*((size_t)4*Ls + k) + 4]);
        const __m256d lane_re_4 = _mm256_unpacklo_pd(_zl_4, _zh_4);
        const __m256d lane_im_4 = _mm256_unpackhi_pd(_zl_4, _zh_4);
        /* SU-scheduled body (pipeline) */
        const __m256d t37 = _mm256_set1_pd(0.25);
        const __m256d t13 = _mm256_set1_pd(0.6180339887498949);
        const __m256d t34 = _mm256_set1_pd(0.55901699437494745);
        const __m256d t29 = _mm256_set1_pd(0.95105651629515353);
        const __m256d t0 = lane_re_3;
        const __m256d t1 = _mm256_loadu_pd(&tw_re[20]);
        const __m256d t2 = lane_im_3;
        const __m256d t3 = _mm256_loadu_pd(&tw_re[16]);
        const __m256d t4 = _mm256_fnmadd_pd(t2, t1, _mm256_mul_pd(t0, t3));
        const __m256d t5 = _mm256_fmadd_pd(t0, t1, _mm256_mul_pd(t2, t3));
        const __m256d t6 = lane_re_2;
        const __m256d t7 = _mm256_loadu_pd(&tw_re[12]);
        const __m256d t8 = lane_im_2;
        const __m256d t9 = _mm256_loadu_pd(&tw_re[8]);
        const __m256d t10 = _mm256_fnmadd_pd(t8, t7, _mm256_mul_pd(t6, t9));
        const __m256d t11 = _mm256_fmadd_pd(t6, t7, _mm256_mul_pd(t8, t9));
        const __m256d t31 = _mm256_add_pd(t4, t10);
        const __m256d t48 = _mm256_add_pd(t5, t11);
        const __m256d t12 = _mm256_sub_pd(t11, t5);
        const __m256d t43 = _mm256_sub_pd(t10, t4);
        const __m256d t15 = lane_re_4;
        const __m256d t16 = _mm256_loadu_pd(&tw_re[28]);
        const __m256d t17 = lane_im_4;
        const __m256d t18 = _mm256_loadu_pd(&tw_re[24]);
        const __m256d t19 = _mm256_fnmadd_pd(t17, t16, _mm256_mul_pd(t15, t18));
        const __m256d t20 = _mm256_fmadd_pd(t15, t16, _mm256_mul_pd(t17, t18));
        const __m256d t21 = lane_re_1;
        const __m256d t22 = _mm256_loadu_pd(&tw_re[4]);
        const __m256d t23 = lane_im_1;
        const __m256d t24 = _mm256_loadu_pd(&tw_re[0]);
        const __m256d t25 = _mm256_fnmadd_pd(t23, t22, _mm256_mul_pd(t21, t24));
        const __m256d t26 = _mm256_fmadd_pd(t21, t22, _mm256_mul_pd(t23, t24));
        const __m256d t32 = _mm256_add_pd(t19, t25);
        const __m256d t49 = _mm256_add_pd(t20, t26);
        const __m256d t36 = _mm256_add_pd(t31, t32);
        const __m256d t52 = _mm256_add_pd(t48, t49);
        const __m256d t27 = _mm256_sub_pd(t26, t20);
        const __m256d t45 = _mm256_sub_pd(t25, t19);
        const __m256d t33 = _mm256_sub_pd(t32, t31);
        const __m256d t50 = _mm256_sub_pd(t49, t48);
        const __m256d t76 = _mm256_fmadd_pd(t12, t13, t27);
        const __m256d t79 = _mm256_fmadd_pd(t13, t43, t45);
        const __m256d t84 = _mm256_fnmadd_pd(t13, t27, t12);
        const __m256d t89 = _mm256_fnmadd_pd(t13, t45, t43);
        const __m256d t39 = lane_re_0;
        const __m256d t72 = _mm256_add_pd(t36, t39);
        const __m256d t74 = _mm256_fnmadd_pd(t36, t37, t39);
        const __m256d t96 = _mm256_fmadd_pd(t33, t34, t74);
        const __m256d t97 = _mm256_fnmadd_pd(t29, t76, t96);
        const __m256d t106 = _mm256_fmadd_pd(t29, t76, t96);
        const __m256d t100 = _mm256_fnmadd_pd(t33, t34, t74);
        const __m256d t101 = _mm256_fmadd_pd(t29, t84, t100);
        const __m256d t104 = _mm256_fnmadd_pd(t29, t84, t100);
        const __m256d t54 = lane_im_0;
        const __m256d t73 = _mm256_add_pd(t52, t54);
        const __m256d t81 = _mm256_fnmadd_pd(t37, t52, t54);
        const __m256d t98 = _mm256_fmadd_pd(t34, t50, t81);
        const __m256d t99 = _mm256_fmadd_pd(t29, t79, t98);
        const __m256d t107 = _mm256_fnmadd_pd(t29, t79, t98);
        const __m256d t102 = _mm256_fnmadd_pd(t34, t50, t81);
        const __m256d t103 = _mm256_fnmadd_pd(t29, t89, t102);
        const __m256d t105 = _mm256_fmadd_pd(t29, t89, t102);
        /* Z store edge (REINT) */
        const __m256d _pr_0 = t72;
        const __m256d _qi_0 = t73;
        _mm256_storeu_pd(&zout[2*(size_t)k], _mm256_unpacklo_pd(_pr_0, _qi_0));
        _mm256_storeu_pd(&zout[2*(size_t)k + 4], _mm256_unpackhi_pd(_pr_0, _qi_0));
        const __m256d _pr_1 = t106;
        const __m256d _qi_1 = t107;
        _mm256_storeu_pd(&zout[2*((size_t)1*Ls + k)], _mm256_unpacklo_pd(_pr_1, _qi_1));
        _mm256_storeu_pd(&zout[2*((size_t)1*Ls + k) + 4], _mm256_unpackhi_pd(_pr_1, _qi_1));
        const __m256d _pr_2 = t104;
        const __m256d _qi_2 = t105;
        _mm256_storeu_pd(&zout[2*((size_t)2*Ls + k)], _mm256_unpacklo_pd(_pr_2, _qi_2));
        _mm256_storeu_pd(&zout[2*((size_t)2*Ls + k) + 4], _mm256_unpackhi_pd(_pr_2, _qi_2));
        const __m256d _pr_3 = t101;
        const __m256d _qi_3 = t103;
        _mm256_storeu_pd(&zout[2*((size_t)3*Ls + k)], _mm256_unpacklo_pd(_pr_3, _qi_3));
        _mm256_storeu_pd(&zout[2*((size_t)3*Ls + k) + 4], _mm256_unpackhi_pd(_pr_3, _qi_3));
        const __m256d _pr_4 = t97;
        const __m256d _qi_4 = t99;
        _mm256_storeu_pd(&zout[2*((size_t)4*Ls + k)], _mm256_unpacklo_pd(_pr_4, _qi_4));
        _mm256_storeu_pd(&zout[2*((size_t)4*Ls + k) + 4], _mm256_unpackhi_pd(_pr_4, _qi_4));
    }
    /* odd-count arms (il_odd_count_tail.md §3): 2 columns at VEX-128, then 1 column scalar */
    for (; k + 2 <= count; k += 2) {
        /* Z load edge (DEINT) */
        const __m128d _zl_0 = _mm_loadu_pd(&zin[2*(size_t)k]);
        const __m128d _zh_0 = _mm_loadu_pd(&zin[2*(size_t)k + 2]);
        const __m128d lane_re_0 = _mm_unpacklo_pd(_zl_0, _zh_0);
        const __m128d lane_im_0 = _mm_unpackhi_pd(_zl_0, _zh_0);
        const __m128d _zl_1 = _mm_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m128d _zh_1 = _mm_loadu_pd(&zin[2*((size_t)1*Ls + k) + 2]);
        const __m128d lane_re_1 = _mm_unpacklo_pd(_zl_1, _zh_1);
        const __m128d lane_im_1 = _mm_unpackhi_pd(_zl_1, _zh_1);
        const __m128d _zl_2 = _mm_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m128d _zh_2 = _mm_loadu_pd(&zin[2*((size_t)2*Ls + k) + 2]);
        const __m128d lane_re_2 = _mm_unpacklo_pd(_zl_2, _zh_2);
        const __m128d lane_im_2 = _mm_unpackhi_pd(_zl_2, _zh_2);
        const __m128d _zl_3 = _mm_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m128d _zh_3 = _mm_loadu_pd(&zin[2*((size_t)3*Ls + k) + 2]);
        const __m128d lane_re_3 = _mm_unpacklo_pd(_zl_3, _zh_3);
        const __m128d lane_im_3 = _mm_unpackhi_pd(_zl_3, _zh_3);
        const __m128d _zl_4 = _mm_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m128d _zh_4 = _mm_loadu_pd(&zin[2*((size_t)4*Ls + k) + 2]);
        const __m128d lane_re_4 = _mm_unpacklo_pd(_zl_4, _zh_4);
        const __m128d lane_im_4 = _mm_unpackhi_pd(_zl_4, _zh_4);
        /* SU-scheduled body (pipeline) */
        const __m128d t37 = _mm_set1_pd(0.25);
        const __m128d t13 = _mm_set1_pd(0.6180339887498949);
        const __m128d t34 = _mm_set1_pd(0.55901699437494745);
        const __m128d t29 = _mm_set1_pd(0.95105651629515353);
        const __m128d t0 = lane_re_3;
        const __m128d t1 = _mm_loadu_pd(&tw_re[20]);
        const __m128d t2 = lane_im_3;
        const __m128d t3 = _mm_loadu_pd(&tw_re[16]);
        const __m128d t4 = _mm_fnmadd_pd(t2, t1, _mm_mul_pd(t0, t3));
        const __m128d t5 = _mm_fmadd_pd(t0, t1, _mm_mul_pd(t2, t3));
        const __m128d t6 = lane_re_2;
        const __m128d t7 = _mm_loadu_pd(&tw_re[12]);
        const __m128d t8 = lane_im_2;
        const __m128d t9 = _mm_loadu_pd(&tw_re[8]);
        const __m128d t10 = _mm_fnmadd_pd(t8, t7, _mm_mul_pd(t6, t9));
        const __m128d t11 = _mm_fmadd_pd(t6, t7, _mm_mul_pd(t8, t9));
        const __m128d t31 = _mm_add_pd(t4, t10);
        const __m128d t48 = _mm_add_pd(t5, t11);
        const __m128d t12 = _mm_sub_pd(t11, t5);
        const __m128d t43 = _mm_sub_pd(t10, t4);
        const __m128d t15 = lane_re_4;
        const __m128d t16 = _mm_loadu_pd(&tw_re[28]);
        const __m128d t17 = lane_im_4;
        const __m128d t18 = _mm_loadu_pd(&tw_re[24]);
        const __m128d t19 = _mm_fnmadd_pd(t17, t16, _mm_mul_pd(t15, t18));
        const __m128d t20 = _mm_fmadd_pd(t15, t16, _mm_mul_pd(t17, t18));
        const __m128d t21 = lane_re_1;
        const __m128d t22 = _mm_loadu_pd(&tw_re[4]);
        const __m128d t23 = lane_im_1;
        const __m128d t24 = _mm_loadu_pd(&tw_re[0]);
        const __m128d t25 = _mm_fnmadd_pd(t23, t22, _mm_mul_pd(t21, t24));
        const __m128d t26 = _mm_fmadd_pd(t21, t22, _mm_mul_pd(t23, t24));
        const __m128d t32 = _mm_add_pd(t19, t25);
        const __m128d t49 = _mm_add_pd(t20, t26);
        const __m128d t36 = _mm_add_pd(t31, t32);
        const __m128d t52 = _mm_add_pd(t48, t49);
        const __m128d t27 = _mm_sub_pd(t26, t20);
        const __m128d t45 = _mm_sub_pd(t25, t19);
        const __m128d t33 = _mm_sub_pd(t32, t31);
        const __m128d t50 = _mm_sub_pd(t49, t48);
        const __m128d t76 = _mm_fmadd_pd(t12, t13, t27);
        const __m128d t79 = _mm_fmadd_pd(t13, t43, t45);
        const __m128d t84 = _mm_fnmadd_pd(t13, t27, t12);
        const __m128d t89 = _mm_fnmadd_pd(t13, t45, t43);
        const __m128d t39 = lane_re_0;
        const __m128d t72 = _mm_add_pd(t36, t39);
        const __m128d t74 = _mm_fnmadd_pd(t36, t37, t39);
        const __m128d t96 = _mm_fmadd_pd(t33, t34, t74);
        const __m128d t97 = _mm_fnmadd_pd(t29, t76, t96);
        const __m128d t106 = _mm_fmadd_pd(t29, t76, t96);
        const __m128d t100 = _mm_fnmadd_pd(t33, t34, t74);
        const __m128d t101 = _mm_fmadd_pd(t29, t84, t100);
        const __m128d t104 = _mm_fnmadd_pd(t29, t84, t100);
        const __m128d t54 = lane_im_0;
        const __m128d t73 = _mm_add_pd(t52, t54);
        const __m128d t81 = _mm_fnmadd_pd(t37, t52, t54);
        const __m128d t98 = _mm_fmadd_pd(t34, t50, t81);
        const __m128d t99 = _mm_fmadd_pd(t29, t79, t98);
        const __m128d t107 = _mm_fnmadd_pd(t29, t79, t98);
        const __m128d t102 = _mm_fnmadd_pd(t34, t50, t81);
        const __m128d t103 = _mm_fnmadd_pd(t29, t89, t102);
        const __m128d t105 = _mm_fmadd_pd(t29, t89, t102);
        /* Z store edge (REINT) */
        const __m128d _pr_0 = t72;
        const __m128d _qi_0 = t73;
        _mm_storeu_pd(&zout[2*(size_t)k], _mm_unpacklo_pd(_pr_0, _qi_0));
        _mm_storeu_pd(&zout[2*(size_t)k + 2], _mm_unpackhi_pd(_pr_0, _qi_0));
        const __m128d _pr_1 = t106;
        const __m128d _qi_1 = t107;
        _mm_storeu_pd(&zout[2*((size_t)1*Ls + k)], _mm_unpacklo_pd(_pr_1, _qi_1));
        _mm_storeu_pd(&zout[2*((size_t)1*Ls + k) + 2], _mm_unpackhi_pd(_pr_1, _qi_1));
        const __m128d _pr_2 = t104;
        const __m128d _qi_2 = t105;
        _mm_storeu_pd(&zout[2*((size_t)2*Ls + k)], _mm_unpacklo_pd(_pr_2, _qi_2));
        _mm_storeu_pd(&zout[2*((size_t)2*Ls + k) + 2], _mm_unpackhi_pd(_pr_2, _qi_2));
        const __m128d _pr_3 = t101;
        const __m128d _qi_3 = t103;
        _mm_storeu_pd(&zout[2*((size_t)3*Ls + k)], _mm_unpacklo_pd(_pr_3, _qi_3));
        _mm_storeu_pd(&zout[2*((size_t)3*Ls + k) + 2], _mm_unpackhi_pd(_pr_3, _qi_3));
        const __m128d _pr_4 = t97;
        const __m128d _qi_4 = t99;
        _mm_storeu_pd(&zout[2*((size_t)4*Ls + k)], _mm_unpacklo_pd(_pr_4, _qi_4));
        _mm_storeu_pd(&zout[2*((size_t)4*Ls + k) + 2], _mm_unpackhi_pd(_pr_4, _qi_4));
    }
    for (; k < count; ++k) {
        /* Z load edge (DEINT) */
        const double _zl_0 = zin[2*(size_t)k];
        const double _zh_0 = zin[2*(size_t)k + 1];
        const double lane_re_0 = _zl_0;
        const double lane_im_0 = _zh_0;
        const double _zl_1 = zin[2*((size_t)1*Ls + k)];
        const double _zh_1 = zin[2*((size_t)1*Ls + k) + 1];
        const double lane_re_1 = _zl_1;
        const double lane_im_1 = _zh_1;
        const double _zl_2 = zin[2*((size_t)2*Ls + k)];
        const double _zh_2 = zin[2*((size_t)2*Ls + k) + 1];
        const double lane_re_2 = _zl_2;
        const double lane_im_2 = _zh_2;
        const double _zl_3 = zin[2*((size_t)3*Ls + k)];
        const double _zh_3 = zin[2*((size_t)3*Ls + k) + 1];
        const double lane_re_3 = _zl_3;
        const double lane_im_3 = _zh_3;
        const double _zl_4 = zin[2*((size_t)4*Ls + k)];
        const double _zh_4 = zin[2*((size_t)4*Ls + k) + 1];
        const double lane_re_4 = _zl_4;
        const double lane_im_4 = _zh_4;
        /* SU-scheduled body (pipeline) */
        const double t37 = (0.25);
        const double t13 = (0.6180339887498949);
        const double t34 = (0.55901699437494745);
        const double t29 = (0.95105651629515353);
        const double t0 = lane_re_3;
        const double t1 = tw_re[20];
        const double t2 = lane_im_3;
        const double t3 = tw_re[16];
        const double t4 = __builtin_fma(-(t2), t1, (t0 * t3));
        const double t5 = __builtin_fma(t0, t1, (t2 * t3));
        const double t6 = lane_re_2;
        const double t7 = tw_re[12];
        const double t8 = lane_im_2;
        const double t9 = tw_re[8];
        const double t10 = __builtin_fma(-(t8), t7, (t6 * t9));
        const double t11 = __builtin_fma(t6, t7, (t8 * t9));
        const double t31 = (t4 + t10);
        const double t48 = (t5 + t11);
        const double t12 = (t11 - t5);
        const double t43 = (t10 - t4);
        const double t15 = lane_re_4;
        const double t16 = tw_re[28];
        const double t17 = lane_im_4;
        const double t18 = tw_re[24];
        const double t19 = __builtin_fma(-(t17), t16, (t15 * t18));
        const double t20 = __builtin_fma(t15, t16, (t17 * t18));
        const double t21 = lane_re_1;
        const double t22 = tw_re[4];
        const double t23 = lane_im_1;
        const double t24 = tw_re[0];
        const double t25 = __builtin_fma(-(t23), t22, (t21 * t24));
        const double t26 = __builtin_fma(t21, t22, (t23 * t24));
        const double t32 = (t19 + t25);
        const double t49 = (t20 + t26);
        const double t36 = (t31 + t32);
        const double t52 = (t48 + t49);
        const double t27 = (t26 - t20);
        const double t45 = (t25 - t19);
        const double t33 = (t32 - t31);
        const double t50 = (t49 - t48);
        const double t76 = __builtin_fma(t12, t13, t27);
        const double t79 = __builtin_fma(t13, t43, t45);
        const double t84 = __builtin_fma(-(t13), t27, t12);
        const double t89 = __builtin_fma(-(t13), t45, t43);
        const double t39 = lane_re_0;
        const double t72 = (t36 + t39);
        const double t74 = __builtin_fma(-(t36), t37, t39);
        const double t96 = __builtin_fma(t33, t34, t74);
        const double t97 = __builtin_fma(-(t29), t76, t96);
        const double t106 = __builtin_fma(t29, t76, t96);
        const double t100 = __builtin_fma(-(t33), t34, t74);
        const double t101 = __builtin_fma(t29, t84, t100);
        const double t104 = __builtin_fma(-(t29), t84, t100);
        const double t54 = lane_im_0;
        const double t73 = (t52 + t54);
        const double t81 = __builtin_fma(-(t37), t52, t54);
        const double t98 = __builtin_fma(t34, t50, t81);
        const double t99 = __builtin_fma(t29, t79, t98);
        const double t107 = __builtin_fma(-(t29), t79, t98);
        const double t102 = __builtin_fma(-(t34), t50, t81);
        const double t103 = __builtin_fma(-(t29), t89, t102);
        const double t105 = __builtin_fma(t29, t89, t102);
        /* Z store edge (REINT) */
        const double _pr_0 = t72;
        const double _qi_0 = t73;
        zout[2*(size_t)k] = _pr_0;
        zout[2*(size_t)k + 1] = _qi_0;
        const double _pr_1 = t106;
        const double _qi_1 = t107;
        zout[2*((size_t)1*Ls + k)] = _pr_1;
        zout[2*((size_t)1*Ls + k) + 1] = _qi_1;
        const double _pr_2 = t104;
        const double _qi_2 = t105;
        zout[2*((size_t)2*Ls + k)] = _pr_2;
        zout[2*((size_t)2*Ls + k) + 1] = _qi_2;
        const double _pr_3 = t101;
        const double _qi_3 = t103;
        zout[2*((size_t)3*Ls + k)] = _pr_3;
        zout[2*((size_t)3*Ls + k) + 1] = _qi_3;
        const double _pr_4 = t97;
        const double _qi_4 = t99;
        zout[2*((size_t)4*Ls + k)] = _pr_4;
        zout[2*((size_t)4*Ls + k) + 1] = _qi_4;
    }
}

__attribute__((target("avx2,fma")))
void radix5_z_msz_fwd_avx2(
    const double * __restrict__ zin,
    const double * __restrict__ zin_unused,
    double       * __restrict__ zout,
    double       * __restrict__ zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin; (void)zin_unused; (void)zout_unused; (void)tw_im;
    (void)OLs; (void)OGs;
    double *bp = zout;
    const double *twg = tw_re;
    for (size_t g = 0; g < Gs; g++) {
        _zsg5f_body(bp, bp, twg, Ls, count);
        bp += 2 * (size_t)5 * Ls;
        twg += 32;
    }
}
