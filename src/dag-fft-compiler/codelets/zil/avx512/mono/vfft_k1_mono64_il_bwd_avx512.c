/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* vfft_k1_mono64_8x8_il_bwd_avx512 - the whole 64-point backward DFT in one function, as 8 x 8,
 * on interleaved data.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   One call is one transform of 64 complex points in natural order, from k1_in_z to k1_out_z,
 *   which are interleaved and must be different arrays. No other argument is used. Inside, the
 *   real and the imaginary parts are apart in the registers: the kernel takes them apart as it
 *   loads, and joins them as it stores.
 *   Stage 1 takes transforms of 8 points. The transpose between the stages is done in the
 *   registers, each value is multiplied by its twiddle, and stage 2 takes transforms of 8 points.
 *   The twiddles are a constant table of the file: nothing is built at run time.
 *   The backward transform is the forward computation with the real and the imaginary parts
 *   exchanged at the loads and at the stores. Not normalized.
 *
 * Figures, the widest vector code of the file, each statement once
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             132: 88 add/sub, 14 mul, 30 fused multiply-add, 0 sign flips
 *   shuffles               80
 *   loads / stores         30 / 16
 *   values alive at once   45 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 64 --k1-mono --k1-il --k1-sw --isa avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const double vfft_k1m64_twr[1][7][8] = {
  {{1,0.99518472667219693,0.98078528040323043,0.95694033573220882,0.92387953251128674,0.88192126434835505,0.83146961230254524,0.77301045336273699,},{1,0.98078528040323043,0.92387953251128674,0.83146961230254524,0.70710678118654757,0.55557023301960229,0.38268343236508984,0.19509032201612833,},{1,0.95694033573220882,0.83146961230254524,0.63439328416364549,0.38268343236508984,0.09801714032956077,-0.19509032201612819,-0.4713967368259977,},{1,0.92387953251128674,0.70710678118654757,0.38268343236508984,6.123233995736766e-17,-0.38268343236508973,-0.70710678118654746,-0.92387953251128674,},{1,0.88192126434835505,0.55557023301960229,0.09801714032956077,-0.38268343236508973,-0.77301045336273699,-0.98078528040323043,-0.95694033573220894,},{1,0.83146961230254524,0.38268343236508984,-0.19509032201612819,-0.70710678118654746,-0.98078528040323043,-0.92387953251128685,-0.55557023301960218,},{1,0.77301045336273699,0.19509032201612833,-0.4713967368259977,-0.92387953251128674,-0.95694033573220894,-0.55557023301960218,0.09801714032956009,},},
};
static const double vfft_k1m64_twi[1][7][8] = {
  {{-0,-0.098017140329560604,-0.19509032201612825,-0.29028467725446233,-0.38268343236508978,-0.47139673682599764,-0.55557023301960218,-0.63439328416364549,},{-0,-0.19509032201612825,-0.38268343236508978,-0.55557023301960218,-0.70710678118654746,-0.83146961230254524,-0.92387953251128674,-0.98078528040323043,},{-0,-0.29028467725446233,-0.55557023301960218,-0.77301045336273699,-0.92387953251128674,-0.99518472667219682,-0.98078528040323043,-0.88192126434835505,},{-0,-0.38268343236508978,-0.70710678118654746,-0.92387953251128674,-1,-0.92387953251128674,-0.70710678118654757,-0.38268343236508989,},{-0,-0.47139673682599764,-0.83146961230254524,-0.99518472667219682,-0.92387953251128674,-0.63439328416364549,-0.19509032201612861,0.29028467725446211,},{-0,-0.55557023301960218,-0.92387953251128674,-0.98078528040323043,-0.70710678118654757,-0.19509032201612861,0.38268343236508967,0.83146961230254524,},{-0,-0.63439328416364549,-0.98078528040323043,-0.88192126434835505,-0.38268343236508989,0.29028467725446211,0.83146961230254524,0.99518472667219693,},},
};

__attribute__((target("avx512f,avx512dq")))
void vfft_k1_mono64_8x8_il_bwd_avx512(
    const double * __restrict__ k1_in_z,          /* interleaved pairs */
    const double * __restrict__ k1_in_unused,
    double       * __restrict__ k1_out_z,         /* interleaved pairs */
    double       * __restrict__ k1_out_unused,
    const double * tw_re, const double * tw_im,
    size_t s0, size_t s1, size_t s2, size_t s3, size_t me)
{
    (void)k1_in_unused; (void)k1_out_unused;
    (void)tw_re; (void)tw_im; (void)s0; (void)s1; (void)s2; (void)s3; (void)me;
    const __m512i _il_de = _mm512_setr_epi64(0,2,4,6,8,10,12,14);
    const __m512i _il_do = _mm512_setr_epi64(1,3,5,7,9,11,13,15);
    const __m512i _il_pe = _mm512_setr_epi64(0,8,1,9,2,10,3,11);
    const __m512i _il_po = _mm512_setr_epi64(4,12,5,13,6,14,7,15);
    const __m512i _tp_lo = _mm512_setr_epi64(0,1,8,9,4,5,12,13);
    const __m512i _tp_hi = _mm512_setr_epi64(2,3,10,11,6,7,14,15);
    __m512d u_re_0_0, u_im_0_0;
    __m512d u_re_0_1, u_im_0_1;
    __m512d u_re_0_2, u_im_0_2;
    __m512d u_re_0_3, u_im_0_3;
    __m512d u_re_0_4, u_im_0_4;
    __m512d u_re_0_5, u_im_0_5;
    __m512d u_re_0_6, u_im_0_6;
    __m512d u_re_0_7, u_im_0_7;
    { /* stage-1 chunk h=0: columns 0..7 (interleaved) */
        const double *in_z = k1_in_z + 0;
        const size_t b = 0;
        const size_t in_leg_stride = 8;
        const size_t in_group_stride = 1;
        (void)b; (void)in_group_stride;
        __m512d lane_re_0, lane_im_0;
        __m512d out_lane_re_0, out_lane_im_0;
        __m512d lane_re_1, lane_im_1;
        __m512d out_lane_re_1, out_lane_im_1;
        __m512d lane_re_2, lane_im_2;
        __m512d out_lane_re_2, out_lane_im_2;
        __m512d lane_re_3, lane_im_3;
        __m512d out_lane_re_3, out_lane_im_3;
        __m512d lane_re_4, lane_im_4;
        __m512d out_lane_re_4, out_lane_im_4;
        __m512d lane_re_5, lane_im_5;
        __m512d out_lane_re_5, out_lane_im_5;
        __m512d lane_re_6, lane_im_6;
        __m512d out_lane_re_6, out_lane_im_6;
        __m512d lane_re_7, lane_im_7;
        __m512d out_lane_re_7, out_lane_im_7;

        /* UnitGroup IL_SW load: interleaved groups read as (im,re) — bwd swap. */
        { const __m512d _ilza = _mm512_loadu_pd(&in_z[2*(b * in_group_stride + 0 * in_leg_stride)]);
          const __m512d _ilzb = _mm512_loadu_pd(&in_z[2*(b * in_group_stride + 0 * in_leg_stride) + 8]);
          lane_re_0 = _mm512_permutex2var_pd(_ilza, _il_do, _ilzb);
          lane_im_0 = _mm512_permutex2var_pd(_ilza, _il_de, _ilzb); }
        { const __m512d _ilza = _mm512_loadu_pd(&in_z[2*(b * in_group_stride + 1 * in_leg_stride)]);
          const __m512d _ilzb = _mm512_loadu_pd(&in_z[2*(b * in_group_stride + 1 * in_leg_stride) + 8]);
          lane_re_1 = _mm512_permutex2var_pd(_ilza, _il_do, _ilzb);
          lane_im_1 = _mm512_permutex2var_pd(_ilza, _il_de, _ilzb); }
        { const __m512d _ilza = _mm512_loadu_pd(&in_z[2*(b * in_group_stride + 2 * in_leg_stride)]);
          const __m512d _ilzb = _mm512_loadu_pd(&in_z[2*(b * in_group_stride + 2 * in_leg_stride) + 8]);
          lane_re_2 = _mm512_permutex2var_pd(_ilza, _il_do, _ilzb);
          lane_im_2 = _mm512_permutex2var_pd(_ilza, _il_de, _ilzb); }
        { const __m512d _ilza = _mm512_loadu_pd(&in_z[2*(b * in_group_stride + 3 * in_leg_stride)]);
          const __m512d _ilzb = _mm512_loadu_pd(&in_z[2*(b * in_group_stride + 3 * in_leg_stride) + 8]);
          lane_re_3 = _mm512_permutex2var_pd(_ilza, _il_do, _ilzb);
          lane_im_3 = _mm512_permutex2var_pd(_ilza, _il_de, _ilzb); }
        { const __m512d _ilza = _mm512_loadu_pd(&in_z[2*(b * in_group_stride + 4 * in_leg_stride)]);
          const __m512d _ilzb = _mm512_loadu_pd(&in_z[2*(b * in_group_stride + 4 * in_leg_stride) + 8]);
          lane_re_4 = _mm512_permutex2var_pd(_ilza, _il_do, _ilzb);
          lane_im_4 = _mm512_permutex2var_pd(_ilza, _il_de, _ilzb); }
        { const __m512d _ilza = _mm512_loadu_pd(&in_z[2*(b * in_group_stride + 5 * in_leg_stride)]);
          const __m512d _ilzb = _mm512_loadu_pd(&in_z[2*(b * in_group_stride + 5 * in_leg_stride) + 8]);
          lane_re_5 = _mm512_permutex2var_pd(_ilza, _il_do, _ilzb);
          lane_im_5 = _mm512_permutex2var_pd(_ilza, _il_de, _ilzb); }
        { const __m512d _ilza = _mm512_loadu_pd(&in_z[2*(b * in_group_stride + 6 * in_leg_stride)]);
          const __m512d _ilzb = _mm512_loadu_pd(&in_z[2*(b * in_group_stride + 6 * in_leg_stride) + 8]);
          lane_re_6 = _mm512_permutex2var_pd(_ilza, _il_do, _ilzb);
          lane_im_6 = _mm512_permutex2var_pd(_ilza, _il_de, _ilzb); }
        { const __m512d _ilza = _mm512_loadu_pd(&in_z[2*(b * in_group_stride + 7 * in_leg_stride)]);
          const __m512d _ilzb = _mm512_loadu_pd(&in_z[2*(b * in_group_stride + 7 * in_leg_stride) + 8]);
          lane_re_7 = _mm512_permutex2var_pd(_ilza, _il_do, _ilzb);
          lane_im_7 = _mm512_permutex2var_pd(_ilza, _il_de, _ilzb); }

        /* === BUTTERFLY BODY (monolithic) ===
           Tier A: algsimp cascade + inline + fence, single scope. */
                const __m512d t0 = lane_re_7;
                const __m512d t2 = lane_im_7;
                const __m512d t5 = lane_re_3;
                const __m512d t6 = lane_im_3;
                const __m512d t8 = _mm512_sub_pd(t6, t2);
                const __m512d t10 = _mm512_sub_pd(t5, t0);
                const __m512d t13 = lane_re_5;
                const __m512d t14 = lane_im_5;
                const __m512d t16 = lane_re_1;
                const __m512d t17 = lane_im_1;
                const __m512d t18 = _mm512_sub_pd(t17, t14);
                const __m512d t20 = _mm512_sub_pd(t16, t13);
                const __m512d t21 = _mm512_add_pd(t10, t18);
                const __m512d t22 = _mm512_sub_pd(t20, t8);
                const __m512d t23 = _mm512_sub_pd(t22, t21);
                const __m512d t24 = _mm512_set1_pd(0.70710678118654757);
                const __m512d t28 = _mm512_add_pd(t21, t22);
                const __m512d t31 = lane_re_6;
                const __m512d t32 = lane_im_6;
                const __m512d t34 = lane_re_2;
                const __m512d t35 = lane_im_2;
                const __m512d t36 = _mm512_sub_pd(t35, t32);
                const __m512d t38 = _mm512_sub_pd(t34, t31);
                const __m512d t41 = lane_re_4;
                const __m512d t42 = lane_im_4;
                const __m512d t44 = lane_re_0;
                const __m512d t45 = lane_im_0;
                const __m512d t46 = _mm512_sub_pd(t45, t42);
                const __m512d t48 = _mm512_sub_pd(t44, t41);
                const __m512d t49 = _mm512_add_pd(t38, t46);
                const __m512d t50 = _mm512_sub_pd(t48, t36);
                const __m512d t53 = _mm512_add_pd(t2, t6);
                const __m512d t54 = _mm512_add_pd(t0, t5);
                const __m512d t56 = _mm512_add_pd(t14, t17);
                const __m512d t57 = _mm512_add_pd(t13, t16);
                const __m512d t58 = _mm512_sub_pd(t56, t53);
                const __m512d t60 = _mm512_sub_pd(t57, t54);
                const __m512d t63 = _mm512_add_pd(t32, t35);
                const __m512d t64 = _mm512_add_pd(t31, t34);
                const __m512d t66 = _mm512_add_pd(t42, t45);
                const __m512d t67 = _mm512_add_pd(t41, t44);
                const __m512d t68 = _mm512_sub_pd(t66, t63);
                const __m512d t70 = _mm512_sub_pd(t67, t64);
                const __m512d t71 = _mm512_sub_pd(t70, t58);
                const __m512d t72 = _mm512_add_pd(t60, t68);
                const __m512d t73 = _mm512_sub_pd(t18, t10);
                const __m512d t75 = _mm512_add_pd(t8, t20);
                const __m512d t76 = _mm512_add_pd(t73, t75);
                const __m512d t79 = _mm512_sub_pd(t73, t75);
                const __m512d t82 = _mm512_sub_pd(t46, t38);
                const __m512d t83 = _mm512_add_pd(t36, t48);
                const __m512d t87 = _mm512_add_pd(t53, t56);
                const __m512d t88 = _mm512_add_pd(t54, t57);
                const __m512d t90 = _mm512_add_pd(t63, t66);
                const __m512d t91 = _mm512_add_pd(t64, t67);
                const __m512d t92 = _mm512_sub_pd(t91, t88);
                const __m512d t94 = _mm512_sub_pd(t90, t87);
                const __m512d t97 = _mm512_add_pd(t58, t70);
                const __m512d t98 = _mm512_sub_pd(t68, t60);
                const __m512d t101 = _mm512_add_pd(t88, t91);
                const __m512d t102 = _mm512_add_pd(t87, t90);
                const __m512d t103 = _mm512_fmadd_pd(t23, t24, t50);
                const __m512d t104 = _mm512_fmadd_pd(t24, t28, t49);
                const __m512d t105 = _mm512_fnmadd_pd(t24, t76, t83);
                const __m512d t106 = _mm512_fnmadd_pd(t24, t79, t82);
                const __m512d t107 = _mm512_fnmadd_pd(t23, t24, t50);
                const __m512d t108 = _mm512_fnmadd_pd(t24, t28, t49);
                const __m512d t109 = _mm512_fmadd_pd(t24, t76, t83);
                const __m512d t110 = _mm512_fmadd_pd(t24, t79, t82);

        out_lane_re_7 = t103;
        out_lane_im_7 = t104;
        out_lane_re_6 = t71;
        out_lane_im_6 = t72;
        out_lane_re_5 = t105;
        out_lane_im_5 = t106;
        out_lane_re_4 = t92;
        out_lane_im_4 = t94;
        out_lane_re_3 = t107;
        out_lane_im_3 = t108;
        out_lane_re_2 = t97;
        out_lane_im_2 = t98;
        out_lane_re_1 = t109;
        out_lane_im_1 = t110;
        out_lane_re_0 = t101;
        out_lane_im_0 = t102;

        u_re_0_0 = out_lane_re_0;
        u_im_0_0 = out_lane_im_0;
        { const __m512d _twr = _mm512_loadu_pd(vfft_k1m64_twr[0][0]);
          const __m512d _twi = _mm512_loadu_pd(vfft_k1m64_twi[0][0]);
          u_re_0_1 = _mm512_fmsub_pd(_twr, out_lane_re_1, _mm512_mul_pd(_twi, out_lane_im_1));
          u_im_0_1 = _mm512_fmadd_pd(_twr, out_lane_im_1, _mm512_mul_pd(_twi, out_lane_re_1)); }
        { const __m512d _twr = _mm512_loadu_pd(vfft_k1m64_twr[0][1]);
          const __m512d _twi = _mm512_loadu_pd(vfft_k1m64_twi[0][1]);
          u_re_0_2 = _mm512_fmsub_pd(_twr, out_lane_re_2, _mm512_mul_pd(_twi, out_lane_im_2));
          u_im_0_2 = _mm512_fmadd_pd(_twr, out_lane_im_2, _mm512_mul_pd(_twi, out_lane_re_2)); }
        { const __m512d _twr = _mm512_loadu_pd(vfft_k1m64_twr[0][2]);
          const __m512d _twi = _mm512_loadu_pd(vfft_k1m64_twi[0][2]);
          u_re_0_3 = _mm512_fmsub_pd(_twr, out_lane_re_3, _mm512_mul_pd(_twi, out_lane_im_3));
          u_im_0_3 = _mm512_fmadd_pd(_twr, out_lane_im_3, _mm512_mul_pd(_twi, out_lane_re_3)); }
        { const __m512d _twr = _mm512_loadu_pd(vfft_k1m64_twr[0][3]);
          const __m512d _twi = _mm512_loadu_pd(vfft_k1m64_twi[0][3]);
          u_re_0_4 = _mm512_fmsub_pd(_twr, out_lane_re_4, _mm512_mul_pd(_twi, out_lane_im_4));
          u_im_0_4 = _mm512_fmadd_pd(_twr, out_lane_im_4, _mm512_mul_pd(_twi, out_lane_re_4)); }
        { const __m512d _twr = _mm512_loadu_pd(vfft_k1m64_twr[0][4]);
          const __m512d _twi = _mm512_loadu_pd(vfft_k1m64_twi[0][4]);
          u_re_0_5 = _mm512_fmsub_pd(_twr, out_lane_re_5, _mm512_mul_pd(_twi, out_lane_im_5));
          u_im_0_5 = _mm512_fmadd_pd(_twr, out_lane_im_5, _mm512_mul_pd(_twi, out_lane_re_5)); }
        { const __m512d _twr = _mm512_loadu_pd(vfft_k1m64_twr[0][5]);
          const __m512d _twi = _mm512_loadu_pd(vfft_k1m64_twi[0][5]);
          u_re_0_6 = _mm512_fmsub_pd(_twr, out_lane_re_6, _mm512_mul_pd(_twi, out_lane_im_6));
          u_im_0_6 = _mm512_fmadd_pd(_twr, out_lane_im_6, _mm512_mul_pd(_twi, out_lane_re_6)); }
        { const __m512d _twr = _mm512_loadu_pd(vfft_k1m64_twr[0][6]);
          const __m512d _twi = _mm512_loadu_pd(vfft_k1m64_twi[0][6]);
          u_re_0_7 = _mm512_fmsub_pd(_twr, out_lane_re_7, _mm512_mul_pd(_twi, out_lane_im_7));
          u_im_0_7 = _mm512_fmadd_pd(_twr, out_lane_im_7, _mm512_mul_pd(_twi, out_lane_re_7)); }
    }
    { /* stage-2 chunk mh=0: rows m=0..7 */
        __m512d lane_re_0, lane_im_0;
        __m512d out_lane_re_0, out_lane_im_0;
        __m512d lane_re_1, lane_im_1;
        __m512d out_lane_re_1, out_lane_im_1;
        __m512d lane_re_2, lane_im_2;
        __m512d out_lane_re_2, out_lane_im_2;
        __m512d lane_re_3, lane_im_3;
        __m512d out_lane_re_3, out_lane_im_3;
        __m512d lane_re_4, lane_im_4;
        __m512d out_lane_re_4, out_lane_im_4;
        __m512d lane_re_5, lane_im_5;
        __m512d out_lane_re_5, out_lane_im_5;
        __m512d lane_re_6, lane_im_6;
        __m512d out_lane_re_6, out_lane_im_6;
        __m512d lane_re_7, lane_im_7;
        __m512d out_lane_re_7, out_lane_im_7;

        { /* 8x8 register transpose (re): unpack, permutex2var, shuffle_f64x2 */
          const __m512d _t0 = _mm512_unpacklo_pd(u_re_0_0, u_re_0_1);
          const __m512d _t1 = _mm512_unpackhi_pd(u_re_0_0, u_re_0_1);
          const __m512d _t2 = _mm512_unpacklo_pd(u_re_0_2, u_re_0_3);
          const __m512d _t3 = _mm512_unpackhi_pd(u_re_0_2, u_re_0_3);
          const __m512d _t4 = _mm512_unpacklo_pd(u_re_0_4, u_re_0_5);
          const __m512d _t5 = _mm512_unpackhi_pd(u_re_0_4, u_re_0_5);
          const __m512d _t6 = _mm512_unpacklo_pd(u_re_0_6, u_re_0_7);
          const __m512d _t7 = _mm512_unpackhi_pd(u_re_0_6, u_re_0_7);
          const __m512d _x0 = _mm512_permutex2var_pd(_t0, _tp_lo, _t2);
          const __m512d _x2 = _mm512_permutex2var_pd(_t0, _tp_hi, _t2);
          const __m512d _x1 = _mm512_permutex2var_pd(_t1, _tp_lo, _t3);
          const __m512d _x3 = _mm512_permutex2var_pd(_t1, _tp_hi, _t3);
          const __m512d _x4 = _mm512_permutex2var_pd(_t4, _tp_lo, _t6);
          const __m512d _x6 = _mm512_permutex2var_pd(_t4, _tp_hi, _t6);
          const __m512d _x5 = _mm512_permutex2var_pd(_t5, _tp_lo, _t7);
          const __m512d _x7 = _mm512_permutex2var_pd(_t5, _tp_hi, _t7);
          lane_re_0 = _mm512_shuffle_f64x2(_x0, _x4, 0x44);
          lane_re_4 = _mm512_shuffle_f64x2(_x0, _x4, 0xEE);
          lane_re_2 = _mm512_shuffle_f64x2(_x2, _x6, 0x44);
          lane_re_6 = _mm512_shuffle_f64x2(_x2, _x6, 0xEE);
          lane_re_1 = _mm512_shuffle_f64x2(_x1, _x5, 0x44);
          lane_re_5 = _mm512_shuffle_f64x2(_x1, _x5, 0xEE);
          lane_re_3 = _mm512_shuffle_f64x2(_x3, _x7, 0x44);
          lane_re_7 = _mm512_shuffle_f64x2(_x3, _x7, 0xEE);
        }
        { /* 8x8 register transpose (im): unpack, permutex2var, shuffle_f64x2 */
          const __m512d _t0 = _mm512_unpacklo_pd(u_im_0_0, u_im_0_1);
          const __m512d _t1 = _mm512_unpackhi_pd(u_im_0_0, u_im_0_1);
          const __m512d _t2 = _mm512_unpacklo_pd(u_im_0_2, u_im_0_3);
          const __m512d _t3 = _mm512_unpackhi_pd(u_im_0_2, u_im_0_3);
          const __m512d _t4 = _mm512_unpacklo_pd(u_im_0_4, u_im_0_5);
          const __m512d _t5 = _mm512_unpackhi_pd(u_im_0_4, u_im_0_5);
          const __m512d _t6 = _mm512_unpacklo_pd(u_im_0_6, u_im_0_7);
          const __m512d _t7 = _mm512_unpackhi_pd(u_im_0_6, u_im_0_7);
          const __m512d _x0 = _mm512_permutex2var_pd(_t0, _tp_lo, _t2);
          const __m512d _x2 = _mm512_permutex2var_pd(_t0, _tp_hi, _t2);
          const __m512d _x1 = _mm512_permutex2var_pd(_t1, _tp_lo, _t3);
          const __m512d _x3 = _mm512_permutex2var_pd(_t1, _tp_hi, _t3);
          const __m512d _x4 = _mm512_permutex2var_pd(_t4, _tp_lo, _t6);
          const __m512d _x6 = _mm512_permutex2var_pd(_t4, _tp_hi, _t6);
          const __m512d _x5 = _mm512_permutex2var_pd(_t5, _tp_lo, _t7);
          const __m512d _x7 = _mm512_permutex2var_pd(_t5, _tp_hi, _t7);
          lane_im_0 = _mm512_shuffle_f64x2(_x0, _x4, 0x44);
          lane_im_4 = _mm512_shuffle_f64x2(_x0, _x4, 0xEE);
          lane_im_2 = _mm512_shuffle_f64x2(_x2, _x6, 0x44);
          lane_im_6 = _mm512_shuffle_f64x2(_x2, _x6, 0xEE);
          lane_im_1 = _mm512_shuffle_f64x2(_x1, _x5, 0x44);
          lane_im_5 = _mm512_shuffle_f64x2(_x1, _x5, 0xEE);
          lane_im_3 = _mm512_shuffle_f64x2(_x3, _x7, 0x44);
          lane_im_7 = _mm512_shuffle_f64x2(_x3, _x7, 0xEE);
        }

        /* === BUTTERFLY BODY (monolithic) ===
           Tier A: algsimp cascade + inline + fence, single scope. */
                const __m512d t0 = lane_re_7;
                const __m512d t2 = lane_im_7;
                const __m512d t5 = lane_re_3;
                const __m512d t6 = lane_im_3;
                const __m512d t8 = _mm512_sub_pd(t6, t2);
                const __m512d t10 = _mm512_sub_pd(t5, t0);
                const __m512d t13 = lane_re_5;
                const __m512d t14 = lane_im_5;
                const __m512d t16 = lane_re_1;
                const __m512d t17 = lane_im_1;
                const __m512d t18 = _mm512_sub_pd(t17, t14);
                const __m512d t20 = _mm512_sub_pd(t16, t13);
                const __m512d t21 = _mm512_add_pd(t10, t18);
                const __m512d t22 = _mm512_sub_pd(t20, t8);
                const __m512d t23 = _mm512_sub_pd(t22, t21);
                const __m512d t24 = _mm512_set1_pd(0.70710678118654757);
                const __m512d t28 = _mm512_add_pd(t21, t22);
                const __m512d t31 = lane_re_6;
                const __m512d t32 = lane_im_6;
                const __m512d t34 = lane_re_2;
                const __m512d t35 = lane_im_2;
                const __m512d t36 = _mm512_sub_pd(t35, t32);
                const __m512d t38 = _mm512_sub_pd(t34, t31);
                const __m512d t41 = lane_re_4;
                const __m512d t42 = lane_im_4;
                const __m512d t44 = lane_re_0;
                const __m512d t45 = lane_im_0;
                const __m512d t46 = _mm512_sub_pd(t45, t42);
                const __m512d t48 = _mm512_sub_pd(t44, t41);
                const __m512d t49 = _mm512_add_pd(t38, t46);
                const __m512d t50 = _mm512_sub_pd(t48, t36);
                const __m512d t53 = _mm512_add_pd(t2, t6);
                const __m512d t54 = _mm512_add_pd(t0, t5);
                const __m512d t56 = _mm512_add_pd(t14, t17);
                const __m512d t57 = _mm512_add_pd(t13, t16);
                const __m512d t58 = _mm512_sub_pd(t56, t53);
                const __m512d t60 = _mm512_sub_pd(t57, t54);
                const __m512d t63 = _mm512_add_pd(t32, t35);
                const __m512d t64 = _mm512_add_pd(t31, t34);
                const __m512d t66 = _mm512_add_pd(t42, t45);
                const __m512d t67 = _mm512_add_pd(t41, t44);
                const __m512d t68 = _mm512_sub_pd(t66, t63);
                const __m512d t70 = _mm512_sub_pd(t67, t64);
                const __m512d t71 = _mm512_sub_pd(t70, t58);
                const __m512d t72 = _mm512_add_pd(t60, t68);
                const __m512d t73 = _mm512_sub_pd(t18, t10);
                const __m512d t75 = _mm512_add_pd(t8, t20);
                const __m512d t76 = _mm512_add_pd(t73, t75);
                const __m512d t79 = _mm512_sub_pd(t73, t75);
                const __m512d t82 = _mm512_sub_pd(t46, t38);
                const __m512d t83 = _mm512_add_pd(t36, t48);
                const __m512d t87 = _mm512_add_pd(t53, t56);
                const __m512d t88 = _mm512_add_pd(t54, t57);
                const __m512d t90 = _mm512_add_pd(t63, t66);
                const __m512d t91 = _mm512_add_pd(t64, t67);
                const __m512d t92 = _mm512_sub_pd(t91, t88);
                const __m512d t94 = _mm512_sub_pd(t90, t87);
                const __m512d t97 = _mm512_add_pd(t58, t70);
                const __m512d t98 = _mm512_sub_pd(t68, t60);
                const __m512d t101 = _mm512_add_pd(t88, t91);
                const __m512d t102 = _mm512_add_pd(t87, t90);
                const __m512d t103 = _mm512_fmadd_pd(t23, t24, t50);
                const __m512d t104 = _mm512_fmadd_pd(t24, t28, t49);
                const __m512d t105 = _mm512_fnmadd_pd(t24, t76, t83);
                const __m512d t106 = _mm512_fnmadd_pd(t24, t79, t82);
                const __m512d t107 = _mm512_fnmadd_pd(t23, t24, t50);
                const __m512d t108 = _mm512_fnmadd_pd(t24, t28, t49);
                const __m512d t109 = _mm512_fmadd_pd(t24, t76, t83);
                const __m512d t110 = _mm512_fmadd_pd(t24, t79, t82);

        out_lane_re_7 = t103;
        out_lane_im_7 = t104;
        out_lane_re_6 = t71;
        out_lane_im_6 = t72;
        out_lane_re_5 = t105;
        out_lane_im_5 = t106;
        out_lane_re_4 = t92;
        out_lane_im_4 = t94;
        out_lane_re_3 = t107;
        out_lane_im_3 = t108;
        out_lane_re_2 = t97;
        out_lane_im_2 = t98;
        out_lane_re_1 = t109;
        out_lane_im_1 = t110;
        out_lane_re_0 = t101;
        out_lane_im_0 = t102;

        double *out_z = k1_out_z + 0;
        const size_t b = 0;
        const size_t out_leg_stride = 8;
        const size_t out_group_stride = 1;
        (void)b; (void)out_group_stride;
        /* UnitGroup IL_SW store: interleave in-register as (im,re) — bwd swap. */
        { _mm512_storeu_pd(&out_z[2*(b * out_group_stride + 0 * out_leg_stride)], _mm512_permutex2var_pd(out_lane_im_0, _il_pe, out_lane_re_0));
          _mm512_storeu_pd(&out_z[2*(b * out_group_stride + 0 * out_leg_stride) + 8], _mm512_permutex2var_pd(out_lane_im_0, _il_po, out_lane_re_0)); }
        { _mm512_storeu_pd(&out_z[2*(b * out_group_stride + 1 * out_leg_stride)], _mm512_permutex2var_pd(out_lane_im_1, _il_pe, out_lane_re_1));
          _mm512_storeu_pd(&out_z[2*(b * out_group_stride + 1 * out_leg_stride) + 8], _mm512_permutex2var_pd(out_lane_im_1, _il_po, out_lane_re_1)); }
        { _mm512_storeu_pd(&out_z[2*(b * out_group_stride + 2 * out_leg_stride)], _mm512_permutex2var_pd(out_lane_im_2, _il_pe, out_lane_re_2));
          _mm512_storeu_pd(&out_z[2*(b * out_group_stride + 2 * out_leg_stride) + 8], _mm512_permutex2var_pd(out_lane_im_2, _il_po, out_lane_re_2)); }
        { _mm512_storeu_pd(&out_z[2*(b * out_group_stride + 3 * out_leg_stride)], _mm512_permutex2var_pd(out_lane_im_3, _il_pe, out_lane_re_3));
          _mm512_storeu_pd(&out_z[2*(b * out_group_stride + 3 * out_leg_stride) + 8], _mm512_permutex2var_pd(out_lane_im_3, _il_po, out_lane_re_3)); }
        { _mm512_storeu_pd(&out_z[2*(b * out_group_stride + 4 * out_leg_stride)], _mm512_permutex2var_pd(out_lane_im_4, _il_pe, out_lane_re_4));
          _mm512_storeu_pd(&out_z[2*(b * out_group_stride + 4 * out_leg_stride) + 8], _mm512_permutex2var_pd(out_lane_im_4, _il_po, out_lane_re_4)); }
        { _mm512_storeu_pd(&out_z[2*(b * out_group_stride + 5 * out_leg_stride)], _mm512_permutex2var_pd(out_lane_im_5, _il_pe, out_lane_re_5));
          _mm512_storeu_pd(&out_z[2*(b * out_group_stride + 5 * out_leg_stride) + 8], _mm512_permutex2var_pd(out_lane_im_5, _il_po, out_lane_re_5)); }
        { _mm512_storeu_pd(&out_z[2*(b * out_group_stride + 6 * out_leg_stride)], _mm512_permutex2var_pd(out_lane_im_6, _il_pe, out_lane_re_6));
          _mm512_storeu_pd(&out_z[2*(b * out_group_stride + 6 * out_leg_stride) + 8], _mm512_permutex2var_pd(out_lane_im_6, _il_po, out_lane_re_6)); }
        { _mm512_storeu_pd(&out_z[2*(b * out_group_stride + 7 * out_leg_stride)], _mm512_permutex2var_pd(out_lane_im_7, _il_pe, out_lane_re_7));
          _mm512_storeu_pd(&out_z[2*(b * out_group_stride + 7 * out_leg_stride) + 8], _mm512_permutex2var_pd(out_lane_im_7, _il_po, out_lane_re_7)); }
    }
}
