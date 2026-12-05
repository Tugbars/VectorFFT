/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix8_z_t0tp_bwd_avx2_f32 - the first stage of ZTURN-T, of radix 8: an 8-point backward DFT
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
 *   count must be a multiple of 8: the loop takes 8 columns for each iteration.
 *
 * Figures, one iteration of the column loop: 8 columns
 *   register width         256 bits (ymm): 8 floats in a register, 16 registers
 *   arithmetic             66: 52 add/sub, 4 mul, 0 fused multiply-add, 10 sign flips
 *   shuffles               58
 *   loads / stores         16 / 16
 *   values alive at once   12 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 8 --zp-t0tpb --isa avx2_f32 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m256 _zs0t_pim = { -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f };

static const __m256 _zs0t_rh = { 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f };  /* 1/sqrt2: |W8^1| */

static __attribute__((always_inline)) inline void _zt0tp8b_body(
    const float * __restrict__ zin, float * __restrict__ zout,
    const size_t * __restrict__ rb, size_t Ls, size_t count)
{
    for (size_t k = 0; k + 8 <= count; k += 8) {
        /* ---- half A: columns k+0..k+3 -> runs rb[k+0..k+3] (1 block each) ---- */
        const __m256 a0 = _mm256_loadu_ps(&zin[2*(size_t)k]);
        const __m256 a1 = _mm256_loadu_ps(&zin[2*((size_t)1*Ls + k)]);
        const __m256 a2 = _mm256_loadu_ps(&zin[2*((size_t)2*Ls + k)]);
        const __m256 a3 = _mm256_loadu_ps(&zin[2*((size_t)3*Ls + k)]);
        const __m256 a4 = _mm256_loadu_ps(&zin[2*((size_t)4*Ls + k)]);
        const __m256 a5 = _mm256_loadu_ps(&zin[2*((size_t)5*Ls + k)]);
        const __m256 a6 = _mm256_loadu_ps(&zin[2*((size_t)6*Ls + k)]);
        const __m256 a7 = _mm256_loadu_ps(&zin[2*((size_t)7*Ls + k)]);
        const __m256 ab0 = _mm256_add_ps(a0, a4);
        const __m256 ad0 = _mm256_sub_ps(a0, a4);
        const __m256 ab1 = _mm256_add_ps(a1, a5);
        const __m256 ad1 = _mm256_sub_ps(a1, a5);
        const __m256 ab2 = _mm256_add_ps(a2, a6);
        const __m256 ad2 = _mm256_sub_ps(a2, a6);
        const __m256 ab3 = _mm256_add_ps(a3, a7);
        const __m256 ad3 = _mm256_sub_ps(a3, a7);
        const __m256 ac0 = ad0;
        const __m256 ad1i = _mm256_xor_ps(_mm256_permute_ps(ad1, 0xB1), _zs0t_pim);
        const __m256 ac1 = _mm256_mul_ps(_mm256_add_ps(ad1, ad1i), _zs0t_rh);
        const __m256 ac2 = _mm256_xor_ps(_mm256_permute_ps(ad2, 0xB1), _zs0t_pim);
        const __m256 ad3i = _mm256_xor_ps(_mm256_permute_ps(ad3, 0xB1), _zs0t_pim);
        const __m256 ac3 = _mm256_mul_ps(_mm256_sub_ps(ad3i, ad3), _zs0t_rh);
        const __m256 aE0t0 = _mm256_add_ps(ab0, ab2);
        const __m256 aE0t1 = _mm256_sub_ps(ab0, ab2);
        const __m256 aE0t2 = _mm256_add_ps(ab1, ab3);
        const __m256 aE0t3 = _mm256_sub_ps(ab1, ab3);
        const __m256 aE0r = _mm256_xor_ps(_mm256_permute_ps(aE0t3, 0xB1), _zs0t_pim);
        const __m256 aE0 = _mm256_add_ps(aE0t0, aE0t2);
        const __m256 aE2 = _mm256_sub_ps(aE0t0, aE0t2);
        const __m256 aE1 = _mm256_add_ps(aE0t1, aE0r);
        const __m256 aE3 = _mm256_sub_ps(aE0t1, aE0r);
        const __m256 aO0t0 = _mm256_add_ps(ac0, ac2);
        const __m256 aO0t1 = _mm256_sub_ps(ac0, ac2);
        const __m256 aO0t2 = _mm256_add_ps(ac1, ac3);
        const __m256 aO0t3 = _mm256_sub_ps(ac1, ac3);
        const __m256 aO0r = _mm256_xor_ps(_mm256_permute_ps(aO0t3, 0xB1), _zs0t_pim);
        const __m256 aO0 = _mm256_add_ps(aO0t0, aO0t2);
        const __m256 aO2 = _mm256_sub_ps(aO0t0, aO0t2);
        const __m256 aO1 = _mm256_add_ps(aO0t1, aO0r);
        const __m256 aO3 = _mm256_sub_ps(aO0t1, aO0r);
        const __m256 _t0_a = _mm256_unpacklo_ps(aE0, aO0);
        const __m256 _t1_a = _mm256_unpackhi_ps(aE0, aO0);
        const __m256 _t2_a = _mm256_unpacklo_ps(aE1, aO1);
        const __m256 _t3_a = _mm256_unpackhi_ps(aE1, aO1);
        const __m256 _t4_a = _mm256_unpacklo_ps(aE2, aO2);
        const __m256 _t5_a = _mm256_unpackhi_ps(aE2, aO2);
        const __m256 _t6_a = _mm256_unpacklo_ps(aE3, aO3);
        const __m256 _t7_a = _mm256_unpackhi_ps(aE3, aO3);
        const __m256 _x0_a = _mm256_shuffle_ps(_t0_a, _t2_a, 0x44);
        const __m256 _x1_a = _mm256_shuffle_ps(_t0_a, _t2_a, 0xEE);
        const __m256 _x2_a = _mm256_shuffle_ps(_t1_a, _t3_a, 0x44);
        const __m256 _x3_a = _mm256_shuffle_ps(_t1_a, _t3_a, 0xEE);
        const __m256 _x4_a = _mm256_shuffle_ps(_t4_a, _t6_a, 0x44);
        const __m256 _x5_a = _mm256_shuffle_ps(_t4_a, _t6_a, 0xEE);
        const __m256 _x6_a = _mm256_shuffle_ps(_t5_a, _t7_a, 0x44);
        const __m256 _x7_a = _mm256_shuffle_ps(_t5_a, _t7_a, 0xEE);
        const __m256 aT0 = _mm256_permute2f128_ps(_x0_a, _x4_a, 0x20);
        const __m256 aT1 = _mm256_permute2f128_ps(_x1_a, _x5_a, 0x20);
        const __m256 aT2 = _mm256_permute2f128_ps(_x2_a, _x6_a, 0x20);
        const __m256 aT3 = _mm256_permute2f128_ps(_x3_a, _x7_a, 0x20);
        const __m256 aT4 = _mm256_permute2f128_ps(_x0_a, _x4_a, 0x31);
        const __m256 aT5 = _mm256_permute2f128_ps(_x1_a, _x5_a, 0x31);
        const __m256 aT6 = _mm256_permute2f128_ps(_x2_a, _x6_a, 0x31);
        const __m256 aT7 = _mm256_permute2f128_ps(_x3_a, _x7_a, 0x31);
        float * __restrict__ ap0 = zout + 16*rb[k+0];
        _mm256_storeu_ps(&ap0[0], aT0);
        _mm256_storeu_ps(&ap0[8], aT1);
        float * __restrict__ ap1 = zout + 16*rb[k+1];
        _mm256_storeu_ps(&ap1[0], aT2);
        _mm256_storeu_ps(&ap1[8], aT3);
        float * __restrict__ ap2 = zout + 16*rb[k+2];
        _mm256_storeu_ps(&ap2[0], aT4);
        _mm256_storeu_ps(&ap2[8], aT5);
        float * __restrict__ ap3 = zout + 16*rb[k+3];
        _mm256_storeu_ps(&ap3[0], aT6);
        _mm256_storeu_ps(&ap3[8], aT7);
        /* ---- half B: columns k+4..k+7 -> runs rb[k+4..k+7] (1 block each) ---- */
        const __m256 b0 = _mm256_loadu_ps(&zin[2*(size_t)k + 8]);
        const __m256 b1 = _mm256_loadu_ps(&zin[2*((size_t)1*Ls + k) + 8]);
        const __m256 b2 = _mm256_loadu_ps(&zin[2*((size_t)2*Ls + k) + 8]);
        const __m256 b3 = _mm256_loadu_ps(&zin[2*((size_t)3*Ls + k) + 8]);
        const __m256 b4 = _mm256_loadu_ps(&zin[2*((size_t)4*Ls + k) + 8]);
        const __m256 b5 = _mm256_loadu_ps(&zin[2*((size_t)5*Ls + k) + 8]);
        const __m256 b6 = _mm256_loadu_ps(&zin[2*((size_t)6*Ls + k) + 8]);
        const __m256 b7 = _mm256_loadu_ps(&zin[2*((size_t)7*Ls + k) + 8]);
        const __m256 bb0 = _mm256_add_ps(b0, b4);
        const __m256 bd0 = _mm256_sub_ps(b0, b4);
        const __m256 bb1 = _mm256_add_ps(b1, b5);
        const __m256 bd1 = _mm256_sub_ps(b1, b5);
        const __m256 bb2 = _mm256_add_ps(b2, b6);
        const __m256 bd2 = _mm256_sub_ps(b2, b6);
        const __m256 bb3 = _mm256_add_ps(b3, b7);
        const __m256 bd3 = _mm256_sub_ps(b3, b7);
        const __m256 bc0 = bd0;
        const __m256 bd1i = _mm256_xor_ps(_mm256_permute_ps(bd1, 0xB1), _zs0t_pim);
        const __m256 bc1 = _mm256_mul_ps(_mm256_add_ps(bd1, bd1i), _zs0t_rh);
        const __m256 bc2 = _mm256_xor_ps(_mm256_permute_ps(bd2, 0xB1), _zs0t_pim);
        const __m256 bd3i = _mm256_xor_ps(_mm256_permute_ps(bd3, 0xB1), _zs0t_pim);
        const __m256 bc3 = _mm256_mul_ps(_mm256_sub_ps(bd3i, bd3), _zs0t_rh);
        const __m256 bE0t0 = _mm256_add_ps(bb0, bb2);
        const __m256 bE0t1 = _mm256_sub_ps(bb0, bb2);
        const __m256 bE0t2 = _mm256_add_ps(bb1, bb3);
        const __m256 bE0t3 = _mm256_sub_ps(bb1, bb3);
        const __m256 bE0r = _mm256_xor_ps(_mm256_permute_ps(bE0t3, 0xB1), _zs0t_pim);
        const __m256 bE0 = _mm256_add_ps(bE0t0, bE0t2);
        const __m256 bE2 = _mm256_sub_ps(bE0t0, bE0t2);
        const __m256 bE1 = _mm256_add_ps(bE0t1, bE0r);
        const __m256 bE3 = _mm256_sub_ps(bE0t1, bE0r);
        const __m256 bO0t0 = _mm256_add_ps(bc0, bc2);
        const __m256 bO0t1 = _mm256_sub_ps(bc0, bc2);
        const __m256 bO0t2 = _mm256_add_ps(bc1, bc3);
        const __m256 bO0t3 = _mm256_sub_ps(bc1, bc3);
        const __m256 bO0r = _mm256_xor_ps(_mm256_permute_ps(bO0t3, 0xB1), _zs0t_pim);
        const __m256 bO0 = _mm256_add_ps(bO0t0, bO0t2);
        const __m256 bO2 = _mm256_sub_ps(bO0t0, bO0t2);
        const __m256 bO1 = _mm256_add_ps(bO0t1, bO0r);
        const __m256 bO3 = _mm256_sub_ps(bO0t1, bO0r);
        const __m256 _t0_b = _mm256_unpacklo_ps(bE0, bO0);
        const __m256 _t1_b = _mm256_unpackhi_ps(bE0, bO0);
        const __m256 _t2_b = _mm256_unpacklo_ps(bE1, bO1);
        const __m256 _t3_b = _mm256_unpackhi_ps(bE1, bO1);
        const __m256 _t4_b = _mm256_unpacklo_ps(bE2, bO2);
        const __m256 _t5_b = _mm256_unpackhi_ps(bE2, bO2);
        const __m256 _t6_b = _mm256_unpacklo_ps(bE3, bO3);
        const __m256 _t7_b = _mm256_unpackhi_ps(bE3, bO3);
        const __m256 _x0_b = _mm256_shuffle_ps(_t0_b, _t2_b, 0x44);
        const __m256 _x1_b = _mm256_shuffle_ps(_t0_b, _t2_b, 0xEE);
        const __m256 _x2_b = _mm256_shuffle_ps(_t1_b, _t3_b, 0x44);
        const __m256 _x3_b = _mm256_shuffle_ps(_t1_b, _t3_b, 0xEE);
        const __m256 _x4_b = _mm256_shuffle_ps(_t4_b, _t6_b, 0x44);
        const __m256 _x5_b = _mm256_shuffle_ps(_t4_b, _t6_b, 0xEE);
        const __m256 _x6_b = _mm256_shuffle_ps(_t5_b, _t7_b, 0x44);
        const __m256 _x7_b = _mm256_shuffle_ps(_t5_b, _t7_b, 0xEE);
        const __m256 bT0 = _mm256_permute2f128_ps(_x0_b, _x4_b, 0x20);
        const __m256 bT1 = _mm256_permute2f128_ps(_x1_b, _x5_b, 0x20);
        const __m256 bT2 = _mm256_permute2f128_ps(_x2_b, _x6_b, 0x20);
        const __m256 bT3 = _mm256_permute2f128_ps(_x3_b, _x7_b, 0x20);
        const __m256 bT4 = _mm256_permute2f128_ps(_x0_b, _x4_b, 0x31);
        const __m256 bT5 = _mm256_permute2f128_ps(_x1_b, _x5_b, 0x31);
        const __m256 bT6 = _mm256_permute2f128_ps(_x2_b, _x6_b, 0x31);
        const __m256 bT7 = _mm256_permute2f128_ps(_x3_b, _x7_b, 0x31);
        float * __restrict__ bp0 = zout + 16*rb[k+4];
        _mm256_storeu_ps(&bp0[0], bT0);
        _mm256_storeu_ps(&bp0[8], bT1);
        float * __restrict__ bp1 = zout + 16*rb[k+5];
        _mm256_storeu_ps(&bp1[0], bT2);
        _mm256_storeu_ps(&bp1[8], bT3);
        float * __restrict__ bp2 = zout + 16*rb[k+6];
        _mm256_storeu_ps(&bp2[0], bT4);
        _mm256_storeu_ps(&bp2[8], bT5);
        float * __restrict__ bp3 = zout + 16*rb[k+7];
        _mm256_storeu_ps(&bp3[0], bT6);
        _mm256_storeu_ps(&bp3[8], bT7);
    }
}

__attribute__((target("avx2,fma")))
void radix8_z_t0tp_bwd_avx2_f32(
    const float * __restrict__ zin,
    const float * __restrict__ zin_unused,
    float       * __restrict__ zout,
    float       * __restrict__ zout_unused,
    const float * tw_re, const float * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)Gs; (void)OLs; (void)OGs; (void)tw_re;
    _zt0tp8b_body(zin, zout, (const size_t *)tw_im, Ls, count);
}
