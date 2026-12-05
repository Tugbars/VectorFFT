/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix8_z_t0tp_bwd_avx512 - the first stage of ZTURN-T, of radix 8: an 8-point backward DFT
 * without twiddles, into runs of the work plane.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns c: the backward DFT of the 8 legs of the column, which stand Ls =
 *   N / 8 apart in the caller's input. The 8 outputs of a column are stored as one contiguous run
 *   of the work plane, at the position 8*rb[c] in complex elements: rb is a table with one size_t
 *   for each column, passed in the place of tw_im. From here on every stage finds the data of a
 *   partial transform side by side, and no pass reorders. No twiddles: tw_re is not used. Not
 *   normalized.
 *   A kernel of the interleaved library: the caller's data is interleaved complex, and the work
 *   plane of ZTURN-T is in blocks of 8 real parts and then 8 imaginary parts.
 *   Any count of at least 1: 8 columns for each iteration of the main loop, then one masked pass
 *   for the 1 to 7 columns that are left.
 *
 * Figures, one iteration of the column loop: 8 columns
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             66: 52 add/sub, 4 mul, 0 fused multiply-add, 10 sign flips
 *   shuffles               58
 *   loads / stores         16 / 16
 *   values alive at once   12 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 8 --zp-t0tpb --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m512d _zs0t_pim = { -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0 };

static const __m512d _zs0t_rh = { 0.70710678118654752440, 0.70710678118654752440, 0.70710678118654752440, 0.70710678118654752440, 0.70710678118654752440, 0.70710678118654752440, 0.70710678118654752440, 0.70710678118654752440 };  /* 1/sqrt2: |W8^1| */

static __attribute__((always_inline)) inline void _zt0tp8b_body(
    const double * __restrict__ zin, double * __restrict__ zout,
    const size_t * __restrict__ rb, size_t Ls, size_t count)
{
    const __m512i _zs_tlo = _mm512_set_epi64(13, 12, 5, 4, 9, 8, 1, 0);
    const __m512i _zs_thi = _mm512_set_epi64(15, 14, 7, 6, 11, 10, 3, 2);
    size_t k = 0;
    for (; k + 8 <= count; k += 8) {
        /* ---- half A: columns k+0..k+3 -> runs rb[k+0..k+3] (1 block each) ---- */
        const __m512d a0 = _mm512_loadu_pd(&zin[2*(size_t)k]);
        const __m512d a1 = _mm512_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m512d a2 = _mm512_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m512d a3 = _mm512_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m512d a4 = _mm512_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m512d a5 = _mm512_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m512d a6 = _mm512_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m512d a7 = _mm512_loadu_pd(&zin[2*((size_t)7*Ls + k)]);
        const __m512d ab0 = _mm512_add_pd(a0, a4);
        const __m512d ad0 = _mm512_sub_pd(a0, a4);
        const __m512d ab1 = _mm512_add_pd(a1, a5);
        const __m512d ad1 = _mm512_sub_pd(a1, a5);
        const __m512d ab2 = _mm512_add_pd(a2, a6);
        const __m512d ad2 = _mm512_sub_pd(a2, a6);
        const __m512d ab3 = _mm512_add_pd(a3, a7);
        const __m512d ad3 = _mm512_sub_pd(a3, a7);
        const __m512d ac0 = ad0;
        const __m512d ad1i = _mm512_xor_pd(_mm512_permute_pd(ad1, 0x55), _zs0t_pim);
        const __m512d ac1 = _mm512_mul_pd(_mm512_add_pd(ad1, ad1i), _zs0t_rh);
        const __m512d ac2 = _mm512_xor_pd(_mm512_permute_pd(ad2, 0x55), _zs0t_pim);
        const __m512d ad3i = _mm512_xor_pd(_mm512_permute_pd(ad3, 0x55), _zs0t_pim);
        const __m512d ac3 = _mm512_mul_pd(_mm512_sub_pd(ad3i, ad3), _zs0t_rh);
        const __m512d aE0t0 = _mm512_add_pd(ab0, ab2);
        const __m512d aE0t1 = _mm512_sub_pd(ab0, ab2);
        const __m512d aE0t2 = _mm512_add_pd(ab1, ab3);
        const __m512d aE0t3 = _mm512_sub_pd(ab1, ab3);
        const __m512d aE0r = _mm512_xor_pd(_mm512_permute_pd(aE0t3, 0x55), _zs0t_pim);
        const __m512d aE0 = _mm512_add_pd(aE0t0, aE0t2);
        const __m512d aE2 = _mm512_sub_pd(aE0t0, aE0t2);
        const __m512d aE1 = _mm512_add_pd(aE0t1, aE0r);
        const __m512d aE3 = _mm512_sub_pd(aE0t1, aE0r);
        const __m512d aO0t0 = _mm512_add_pd(ac0, ac2);
        const __m512d aO0t1 = _mm512_sub_pd(ac0, ac2);
        const __m512d aO0t2 = _mm512_add_pd(ac1, ac3);
        const __m512d aO0t3 = _mm512_sub_pd(ac1, ac3);
        const __m512d aO0r = _mm512_xor_pd(_mm512_permute_pd(aO0t3, 0x55), _zs0t_pim);
        const __m512d aO0 = _mm512_add_pd(aO0t0, aO0t2);
        const __m512d aO2 = _mm512_sub_pd(aO0t0, aO0t2);
        const __m512d aO1 = _mm512_add_pd(aO0t1, aO0r);
        const __m512d aO3 = _mm512_sub_pd(aO0t1, aO0r);
        const __m512d _t0_a = _mm512_unpacklo_pd(aE0, aO0);
        const __m512d _t1_a = _mm512_unpackhi_pd(aE0, aO0);
        const __m512d _t2_a = _mm512_unpacklo_pd(aE1, aO1);
        const __m512d _t3_a = _mm512_unpackhi_pd(aE1, aO1);
        const __m512d _t4_a = _mm512_unpacklo_pd(aE2, aO2);
        const __m512d _t5_a = _mm512_unpackhi_pd(aE2, aO2);
        const __m512d _t6_a = _mm512_unpacklo_pd(aE3, aO3);
        const __m512d _t7_a = _mm512_unpackhi_pd(aE3, aO3);
        const __m512d _x0_a = _mm512_permutex2var_pd(_t0_a, _zs_tlo, _t2_a);
        const __m512d _x1_a = _mm512_permutex2var_pd(_t1_a, _zs_tlo, _t3_a);
        const __m512d _x2_a = _mm512_permutex2var_pd(_t0_a, _zs_thi, _t2_a);
        const __m512d _x3_a = _mm512_permutex2var_pd(_t1_a, _zs_thi, _t3_a);
        const __m512d _x4_a = _mm512_permutex2var_pd(_t4_a, _zs_tlo, _t6_a);
        const __m512d _x5_a = _mm512_permutex2var_pd(_t5_a, _zs_tlo, _t7_a);
        const __m512d _x6_a = _mm512_permutex2var_pd(_t4_a, _zs_thi, _t6_a);
        const __m512d _x7_a = _mm512_permutex2var_pd(_t5_a, _zs_thi, _t7_a);
        const __m512d aT0 = _mm512_shuffle_f64x2(_x0_a, _x4_a, 0x44);
        const __m512d aT1 = _mm512_shuffle_f64x2(_x1_a, _x5_a, 0x44);
        const __m512d aT2 = _mm512_shuffle_f64x2(_x2_a, _x6_a, 0x44);
        const __m512d aT3 = _mm512_shuffle_f64x2(_x3_a, _x7_a, 0x44);
        const __m512d aT4 = _mm512_shuffle_f64x2(_x0_a, _x4_a, 0xEE);
        const __m512d aT5 = _mm512_shuffle_f64x2(_x1_a, _x5_a, 0xEE);
        const __m512d aT6 = _mm512_shuffle_f64x2(_x2_a, _x6_a, 0xEE);
        const __m512d aT7 = _mm512_shuffle_f64x2(_x3_a, _x7_a, 0xEE);
        double * __restrict__ ap0 = zout + 16*rb[k+0];
        _mm512_storeu_pd(&ap0[0], aT0);
        _mm512_storeu_pd(&ap0[8], aT1);
        double * __restrict__ ap1 = zout + 16*rb[k+1];
        _mm512_storeu_pd(&ap1[0], aT2);
        _mm512_storeu_pd(&ap1[8], aT3);
        double * __restrict__ ap2 = zout + 16*rb[k+2];
        _mm512_storeu_pd(&ap2[0], aT4);
        _mm512_storeu_pd(&ap2[8], aT5);
        double * __restrict__ ap3 = zout + 16*rb[k+3];
        _mm512_storeu_pd(&ap3[0], aT6);
        _mm512_storeu_pd(&ap3[8], aT7);
        /* ---- half B: columns k+4..k+7 -> runs rb[k+4..k+7] (1 block each) ---- */
        const __m512d b0 = _mm512_loadu_pd(&zin[2*(size_t)k + 8]);
        const __m512d b1 = _mm512_loadu_pd(&zin[2*((size_t)1*Ls + k) + 8]);
        const __m512d b2 = _mm512_loadu_pd(&zin[2*((size_t)2*Ls + k) + 8]);
        const __m512d b3 = _mm512_loadu_pd(&zin[2*((size_t)3*Ls + k) + 8]);
        const __m512d b4 = _mm512_loadu_pd(&zin[2*((size_t)4*Ls + k) + 8]);
        const __m512d b5 = _mm512_loadu_pd(&zin[2*((size_t)5*Ls + k) + 8]);
        const __m512d b6 = _mm512_loadu_pd(&zin[2*((size_t)6*Ls + k) + 8]);
        const __m512d b7 = _mm512_loadu_pd(&zin[2*((size_t)7*Ls + k) + 8]);
        const __m512d bb0 = _mm512_add_pd(b0, b4);
        const __m512d bd0 = _mm512_sub_pd(b0, b4);
        const __m512d bb1 = _mm512_add_pd(b1, b5);
        const __m512d bd1 = _mm512_sub_pd(b1, b5);
        const __m512d bb2 = _mm512_add_pd(b2, b6);
        const __m512d bd2 = _mm512_sub_pd(b2, b6);
        const __m512d bb3 = _mm512_add_pd(b3, b7);
        const __m512d bd3 = _mm512_sub_pd(b3, b7);
        const __m512d bc0 = bd0;
        const __m512d bd1i = _mm512_xor_pd(_mm512_permute_pd(bd1, 0x55), _zs0t_pim);
        const __m512d bc1 = _mm512_mul_pd(_mm512_add_pd(bd1, bd1i), _zs0t_rh);
        const __m512d bc2 = _mm512_xor_pd(_mm512_permute_pd(bd2, 0x55), _zs0t_pim);
        const __m512d bd3i = _mm512_xor_pd(_mm512_permute_pd(bd3, 0x55), _zs0t_pim);
        const __m512d bc3 = _mm512_mul_pd(_mm512_sub_pd(bd3i, bd3), _zs0t_rh);
        const __m512d bE0t0 = _mm512_add_pd(bb0, bb2);
        const __m512d bE0t1 = _mm512_sub_pd(bb0, bb2);
        const __m512d bE0t2 = _mm512_add_pd(bb1, bb3);
        const __m512d bE0t3 = _mm512_sub_pd(bb1, bb3);
        const __m512d bE0r = _mm512_xor_pd(_mm512_permute_pd(bE0t3, 0x55), _zs0t_pim);
        const __m512d bE0 = _mm512_add_pd(bE0t0, bE0t2);
        const __m512d bE2 = _mm512_sub_pd(bE0t0, bE0t2);
        const __m512d bE1 = _mm512_add_pd(bE0t1, bE0r);
        const __m512d bE3 = _mm512_sub_pd(bE0t1, bE0r);
        const __m512d bO0t0 = _mm512_add_pd(bc0, bc2);
        const __m512d bO0t1 = _mm512_sub_pd(bc0, bc2);
        const __m512d bO0t2 = _mm512_add_pd(bc1, bc3);
        const __m512d bO0t3 = _mm512_sub_pd(bc1, bc3);
        const __m512d bO0r = _mm512_xor_pd(_mm512_permute_pd(bO0t3, 0x55), _zs0t_pim);
        const __m512d bO0 = _mm512_add_pd(bO0t0, bO0t2);
        const __m512d bO2 = _mm512_sub_pd(bO0t0, bO0t2);
        const __m512d bO1 = _mm512_add_pd(bO0t1, bO0r);
        const __m512d bO3 = _mm512_sub_pd(bO0t1, bO0r);
        const __m512d _t0_b = _mm512_unpacklo_pd(bE0, bO0);
        const __m512d _t1_b = _mm512_unpackhi_pd(bE0, bO0);
        const __m512d _t2_b = _mm512_unpacklo_pd(bE1, bO1);
        const __m512d _t3_b = _mm512_unpackhi_pd(bE1, bO1);
        const __m512d _t4_b = _mm512_unpacklo_pd(bE2, bO2);
        const __m512d _t5_b = _mm512_unpackhi_pd(bE2, bO2);
        const __m512d _t6_b = _mm512_unpacklo_pd(bE3, bO3);
        const __m512d _t7_b = _mm512_unpackhi_pd(bE3, bO3);
        const __m512d _x0_b = _mm512_permutex2var_pd(_t0_b, _zs_tlo, _t2_b);
        const __m512d _x1_b = _mm512_permutex2var_pd(_t1_b, _zs_tlo, _t3_b);
        const __m512d _x2_b = _mm512_permutex2var_pd(_t0_b, _zs_thi, _t2_b);
        const __m512d _x3_b = _mm512_permutex2var_pd(_t1_b, _zs_thi, _t3_b);
        const __m512d _x4_b = _mm512_permutex2var_pd(_t4_b, _zs_tlo, _t6_b);
        const __m512d _x5_b = _mm512_permutex2var_pd(_t5_b, _zs_tlo, _t7_b);
        const __m512d _x6_b = _mm512_permutex2var_pd(_t4_b, _zs_thi, _t6_b);
        const __m512d _x7_b = _mm512_permutex2var_pd(_t5_b, _zs_thi, _t7_b);
        const __m512d bT0 = _mm512_shuffle_f64x2(_x0_b, _x4_b, 0x44);
        const __m512d bT1 = _mm512_shuffle_f64x2(_x1_b, _x5_b, 0x44);
        const __m512d bT2 = _mm512_shuffle_f64x2(_x2_b, _x6_b, 0x44);
        const __m512d bT3 = _mm512_shuffle_f64x2(_x3_b, _x7_b, 0x44);
        const __m512d bT4 = _mm512_shuffle_f64x2(_x0_b, _x4_b, 0xEE);
        const __m512d bT5 = _mm512_shuffle_f64x2(_x1_b, _x5_b, 0xEE);
        const __m512d bT6 = _mm512_shuffle_f64x2(_x2_b, _x6_b, 0xEE);
        const __m512d bT7 = _mm512_shuffle_f64x2(_x3_b, _x7_b, 0xEE);
        double * __restrict__ bp0 = zout + 16*rb[k+4];
        _mm512_storeu_pd(&bp0[0], bT0);
        _mm512_storeu_pd(&bp0[8], bT1);
        double * __restrict__ bp1 = zout + 16*rb[k+5];
        _mm512_storeu_pd(&bp1[0], bT2);
        _mm512_storeu_pd(&bp1[8], bT3);
        double * __restrict__ bp2 = zout + 16*rb[k+6];
        _mm512_storeu_pd(&bp2[0], bT4);
        _mm512_storeu_pd(&bp2[8], bT5);
        double * __restrict__ bp3 = zout + 16*rb[k+7];
        _mm512_storeu_pd(&bp3[0], bT6);
        _mm512_storeu_pd(&bp3[8], bT7);
    }
    if (k < count) {   /* THE COLUMN TAIL: 1..7 leftover columns, k-masked */
        const size_t _rem = count - k;
        const __mmask8 _tmA = _rem >= 4 ? (__mmask8)0xFF : (__mmask8)((1u << (2u * (unsigned)_rem)) - 1u);
        /* ---- half A: columns k+0..k+3 -> runs rb[k+0..k+3] (1 block each), the valid ones of the tail ---- */
        const __m512d a0 = _mm512_maskz_loadu_pd(_tmA, &zin[2*(size_t)k]);
        const __m512d a1 = _mm512_maskz_loadu_pd(_tmA, &zin[2*((size_t)1*Ls + k)]);
        const __m512d a2 = _mm512_maskz_loadu_pd(_tmA, &zin[2*((size_t)2*Ls + k)]);
        const __m512d a3 = _mm512_maskz_loadu_pd(_tmA, &zin[2*((size_t)3*Ls + k)]);
        const __m512d a4 = _mm512_maskz_loadu_pd(_tmA, &zin[2*((size_t)4*Ls + k)]);
        const __m512d a5 = _mm512_maskz_loadu_pd(_tmA, &zin[2*((size_t)5*Ls + k)]);
        const __m512d a6 = _mm512_maskz_loadu_pd(_tmA, &zin[2*((size_t)6*Ls + k)]);
        const __m512d a7 = _mm512_maskz_loadu_pd(_tmA, &zin[2*((size_t)7*Ls + k)]);
        const __m512d ab0 = _mm512_add_pd(a0, a4);
        const __m512d ad0 = _mm512_sub_pd(a0, a4);
        const __m512d ab1 = _mm512_add_pd(a1, a5);
        const __m512d ad1 = _mm512_sub_pd(a1, a5);
        const __m512d ab2 = _mm512_add_pd(a2, a6);
        const __m512d ad2 = _mm512_sub_pd(a2, a6);
        const __m512d ab3 = _mm512_add_pd(a3, a7);
        const __m512d ad3 = _mm512_sub_pd(a3, a7);
        const __m512d ac0 = ad0;
        const __m512d ad1i = _mm512_xor_pd(_mm512_permute_pd(ad1, 0x55), _zs0t_pim);
        const __m512d ac1 = _mm512_mul_pd(_mm512_add_pd(ad1, ad1i), _zs0t_rh);
        const __m512d ac2 = _mm512_xor_pd(_mm512_permute_pd(ad2, 0x55), _zs0t_pim);
        const __m512d ad3i = _mm512_xor_pd(_mm512_permute_pd(ad3, 0x55), _zs0t_pim);
        const __m512d ac3 = _mm512_mul_pd(_mm512_sub_pd(ad3i, ad3), _zs0t_rh);
        const __m512d aE0t0 = _mm512_add_pd(ab0, ab2);
        const __m512d aE0t1 = _mm512_sub_pd(ab0, ab2);
        const __m512d aE0t2 = _mm512_add_pd(ab1, ab3);
        const __m512d aE0t3 = _mm512_sub_pd(ab1, ab3);
        const __m512d aE0r = _mm512_xor_pd(_mm512_permute_pd(aE0t3, 0x55), _zs0t_pim);
        const __m512d aE0 = _mm512_add_pd(aE0t0, aE0t2);
        const __m512d aE2 = _mm512_sub_pd(aE0t0, aE0t2);
        const __m512d aE1 = _mm512_add_pd(aE0t1, aE0r);
        const __m512d aE3 = _mm512_sub_pd(aE0t1, aE0r);
        const __m512d aO0t0 = _mm512_add_pd(ac0, ac2);
        const __m512d aO0t1 = _mm512_sub_pd(ac0, ac2);
        const __m512d aO0t2 = _mm512_add_pd(ac1, ac3);
        const __m512d aO0t3 = _mm512_sub_pd(ac1, ac3);
        const __m512d aO0r = _mm512_xor_pd(_mm512_permute_pd(aO0t3, 0x55), _zs0t_pim);
        const __m512d aO0 = _mm512_add_pd(aO0t0, aO0t2);
        const __m512d aO2 = _mm512_sub_pd(aO0t0, aO0t2);
        const __m512d aO1 = _mm512_add_pd(aO0t1, aO0r);
        const __m512d aO3 = _mm512_sub_pd(aO0t1, aO0r);
        const __m512d _t0_a = _mm512_unpacklo_pd(aE0, aO0);
        const __m512d _t1_a = _mm512_unpackhi_pd(aE0, aO0);
        const __m512d _t2_a = _mm512_unpacklo_pd(aE1, aO1);
        const __m512d _t3_a = _mm512_unpackhi_pd(aE1, aO1);
        const __m512d _t4_a = _mm512_unpacklo_pd(aE2, aO2);
        const __m512d _t5_a = _mm512_unpackhi_pd(aE2, aO2);
        const __m512d _t6_a = _mm512_unpacklo_pd(aE3, aO3);
        const __m512d _t7_a = _mm512_unpackhi_pd(aE3, aO3);
        const __m512d _x0_a = _mm512_permutex2var_pd(_t0_a, _zs_tlo, _t2_a);
        const __m512d _x1_a = _mm512_permutex2var_pd(_t1_a, _zs_tlo, _t3_a);
        const __m512d _x2_a = _mm512_permutex2var_pd(_t0_a, _zs_thi, _t2_a);
        const __m512d _x3_a = _mm512_permutex2var_pd(_t1_a, _zs_thi, _t3_a);
        const __m512d _x4_a = _mm512_permutex2var_pd(_t4_a, _zs_tlo, _t6_a);
        const __m512d _x5_a = _mm512_permutex2var_pd(_t5_a, _zs_tlo, _t7_a);
        const __m512d _x6_a = _mm512_permutex2var_pd(_t4_a, _zs_thi, _t6_a);
        const __m512d _x7_a = _mm512_permutex2var_pd(_t5_a, _zs_thi, _t7_a);
        const __m512d aT0 = _mm512_shuffle_f64x2(_x0_a, _x4_a, 0x44);
        const __m512d aT1 = _mm512_shuffle_f64x2(_x1_a, _x5_a, 0x44);
        const __m512d aT2 = _mm512_shuffle_f64x2(_x2_a, _x6_a, 0x44);
        const __m512d aT3 = _mm512_shuffle_f64x2(_x3_a, _x7_a, 0x44);
        const __m512d aT4 = _mm512_shuffle_f64x2(_x0_a, _x4_a, 0xEE);
        const __m512d aT5 = _mm512_shuffle_f64x2(_x1_a, _x5_a, 0xEE);
        const __m512d aT6 = _mm512_shuffle_f64x2(_x2_a, _x6_a, 0xEE);
        const __m512d aT7 = _mm512_shuffle_f64x2(_x3_a, _x7_a, 0xEE);
        if (_rem > 0) {
        double * __restrict__ ap0 = zout + 16*rb[k+0];
        _mm512_storeu_pd(&ap0[0], aT0);
        _mm512_storeu_pd(&ap0[8], aT1);
        }
        if (_rem > 1) {
        double * __restrict__ ap1 = zout + 16*rb[k+1];
        _mm512_storeu_pd(&ap1[0], aT2);
        _mm512_storeu_pd(&ap1[8], aT3);
        }
        if (_rem > 2) {
        double * __restrict__ ap2 = zout + 16*rb[k+2];
        _mm512_storeu_pd(&ap2[0], aT4);
        _mm512_storeu_pd(&ap2[8], aT5);
        }
        if (_rem > 3) {
        double * __restrict__ ap3 = zout + 16*rb[k+3];
        _mm512_storeu_pd(&ap3[0], aT6);
        _mm512_storeu_pd(&ap3[8], aT7);
        }
        if (_rem > 4) {
        const __mmask8 _tmB = (__mmask8)((1u << (2u * (unsigned)(_rem - 4))) - 1u);
        /* ---- half B: columns k+4..k+7 -> runs rb[k+4..k+7] (1 block each), the valid ones of the tail ---- */
        const __m512d b0 = _mm512_maskz_loadu_pd(_tmB, &zin[2*(size_t)k + 8]);
        const __m512d b1 = _mm512_maskz_loadu_pd(_tmB, &zin[2*((size_t)1*Ls + k) + 8]);
        const __m512d b2 = _mm512_maskz_loadu_pd(_tmB, &zin[2*((size_t)2*Ls + k) + 8]);
        const __m512d b3 = _mm512_maskz_loadu_pd(_tmB, &zin[2*((size_t)3*Ls + k) + 8]);
        const __m512d b4 = _mm512_maskz_loadu_pd(_tmB, &zin[2*((size_t)4*Ls + k) + 8]);
        const __m512d b5 = _mm512_maskz_loadu_pd(_tmB, &zin[2*((size_t)5*Ls + k) + 8]);
        const __m512d b6 = _mm512_maskz_loadu_pd(_tmB, &zin[2*((size_t)6*Ls + k) + 8]);
        const __m512d b7 = _mm512_maskz_loadu_pd(_tmB, &zin[2*((size_t)7*Ls + k) + 8]);
        const __m512d bb0 = _mm512_add_pd(b0, b4);
        const __m512d bd0 = _mm512_sub_pd(b0, b4);
        const __m512d bb1 = _mm512_add_pd(b1, b5);
        const __m512d bd1 = _mm512_sub_pd(b1, b5);
        const __m512d bb2 = _mm512_add_pd(b2, b6);
        const __m512d bd2 = _mm512_sub_pd(b2, b6);
        const __m512d bb3 = _mm512_add_pd(b3, b7);
        const __m512d bd3 = _mm512_sub_pd(b3, b7);
        const __m512d bc0 = bd0;
        const __m512d bd1i = _mm512_xor_pd(_mm512_permute_pd(bd1, 0x55), _zs0t_pim);
        const __m512d bc1 = _mm512_mul_pd(_mm512_add_pd(bd1, bd1i), _zs0t_rh);
        const __m512d bc2 = _mm512_xor_pd(_mm512_permute_pd(bd2, 0x55), _zs0t_pim);
        const __m512d bd3i = _mm512_xor_pd(_mm512_permute_pd(bd3, 0x55), _zs0t_pim);
        const __m512d bc3 = _mm512_mul_pd(_mm512_sub_pd(bd3i, bd3), _zs0t_rh);
        const __m512d bE0t0 = _mm512_add_pd(bb0, bb2);
        const __m512d bE0t1 = _mm512_sub_pd(bb0, bb2);
        const __m512d bE0t2 = _mm512_add_pd(bb1, bb3);
        const __m512d bE0t3 = _mm512_sub_pd(bb1, bb3);
        const __m512d bE0r = _mm512_xor_pd(_mm512_permute_pd(bE0t3, 0x55), _zs0t_pim);
        const __m512d bE0 = _mm512_add_pd(bE0t0, bE0t2);
        const __m512d bE2 = _mm512_sub_pd(bE0t0, bE0t2);
        const __m512d bE1 = _mm512_add_pd(bE0t1, bE0r);
        const __m512d bE3 = _mm512_sub_pd(bE0t1, bE0r);
        const __m512d bO0t0 = _mm512_add_pd(bc0, bc2);
        const __m512d bO0t1 = _mm512_sub_pd(bc0, bc2);
        const __m512d bO0t2 = _mm512_add_pd(bc1, bc3);
        const __m512d bO0t3 = _mm512_sub_pd(bc1, bc3);
        const __m512d bO0r = _mm512_xor_pd(_mm512_permute_pd(bO0t3, 0x55), _zs0t_pim);
        const __m512d bO0 = _mm512_add_pd(bO0t0, bO0t2);
        const __m512d bO2 = _mm512_sub_pd(bO0t0, bO0t2);
        const __m512d bO1 = _mm512_add_pd(bO0t1, bO0r);
        const __m512d bO3 = _mm512_sub_pd(bO0t1, bO0r);
        const __m512d _t0_b = _mm512_unpacklo_pd(bE0, bO0);
        const __m512d _t1_b = _mm512_unpackhi_pd(bE0, bO0);
        const __m512d _t2_b = _mm512_unpacklo_pd(bE1, bO1);
        const __m512d _t3_b = _mm512_unpackhi_pd(bE1, bO1);
        const __m512d _t4_b = _mm512_unpacklo_pd(bE2, bO2);
        const __m512d _t5_b = _mm512_unpackhi_pd(bE2, bO2);
        const __m512d _t6_b = _mm512_unpacklo_pd(bE3, bO3);
        const __m512d _t7_b = _mm512_unpackhi_pd(bE3, bO3);
        const __m512d _x0_b = _mm512_permutex2var_pd(_t0_b, _zs_tlo, _t2_b);
        const __m512d _x1_b = _mm512_permutex2var_pd(_t1_b, _zs_tlo, _t3_b);
        const __m512d _x2_b = _mm512_permutex2var_pd(_t0_b, _zs_thi, _t2_b);
        const __m512d _x3_b = _mm512_permutex2var_pd(_t1_b, _zs_thi, _t3_b);
        const __m512d _x4_b = _mm512_permutex2var_pd(_t4_b, _zs_tlo, _t6_b);
        const __m512d _x5_b = _mm512_permutex2var_pd(_t5_b, _zs_tlo, _t7_b);
        const __m512d _x6_b = _mm512_permutex2var_pd(_t4_b, _zs_thi, _t6_b);
        const __m512d _x7_b = _mm512_permutex2var_pd(_t5_b, _zs_thi, _t7_b);
        const __m512d bT0 = _mm512_shuffle_f64x2(_x0_b, _x4_b, 0x44);
        const __m512d bT1 = _mm512_shuffle_f64x2(_x1_b, _x5_b, 0x44);
        const __m512d bT2 = _mm512_shuffle_f64x2(_x2_b, _x6_b, 0x44);
        const __m512d bT3 = _mm512_shuffle_f64x2(_x3_b, _x7_b, 0x44);
        const __m512d bT4 = _mm512_shuffle_f64x2(_x0_b, _x4_b, 0xEE);
        const __m512d bT5 = _mm512_shuffle_f64x2(_x1_b, _x5_b, 0xEE);
        const __m512d bT6 = _mm512_shuffle_f64x2(_x2_b, _x6_b, 0xEE);
        const __m512d bT7 = _mm512_shuffle_f64x2(_x3_b, _x7_b, 0xEE);
        if (_rem > 4) {
        double * __restrict__ bp0 = zout + 16*rb[k+4];
        _mm512_storeu_pd(&bp0[0], bT0);
        _mm512_storeu_pd(&bp0[8], bT1);
        }
        if (_rem > 5) {
        double * __restrict__ bp1 = zout + 16*rb[k+5];
        _mm512_storeu_pd(&bp1[0], bT2);
        _mm512_storeu_pd(&bp1[8], bT3);
        }
        if (_rem > 6) {
        double * __restrict__ bp2 = zout + 16*rb[k+6];
        _mm512_storeu_pd(&bp2[0], bT4);
        _mm512_storeu_pd(&bp2[8], bT5);
        }
        if (_rem > 7) {
        double * __restrict__ bp3 = zout + 16*rb[k+7];
        _mm512_storeu_pd(&bp3[0], bT6);
        _mm512_storeu_pd(&bp3[8], bT7);
        }
        }
    }
}

__attribute__((target("avx512f")))
void radix8_z_t0tp_bwd_avx512(
    const double * __restrict__ zin,
    const double * __restrict__ zin_unused,
    double       * __restrict__ zout,
    double       * __restrict__ zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)Gs; (void)OLs; (void)OGs; (void)tw_re;
    _zt0tp8b_body(zin, zout, (const size_t *)tw_im, Ls, count);
}
