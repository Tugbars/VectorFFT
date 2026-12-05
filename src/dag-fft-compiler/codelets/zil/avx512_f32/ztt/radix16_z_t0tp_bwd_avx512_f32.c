/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix16_z_t0tp_bwd_avx512_f32 - the first stage of ZTURN-T, of radix 16: a 16-point backward
 * DFT without twiddles, into runs of the work plane.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns c: the backward DFT of the 16 legs of the column, which stand Ls
 *   = N / 16 apart in the caller's input. The 16 outputs of a column are stored as one contiguous
 *   run of the work plane, at the position 16*rb[c] in complex elements: rb is a table with one
 *   size_t for each column, passed in the place of tw_im. From here on every stage finds the data
 *   of a partial transform side by side, and no pass reorders. No twiddles: tw_re is not used.
 *   Not normalized.
 *   A kernel of the interleaved library: the caller's data is interleaved complex, and the work
 *   plane of ZTURN-T is in blocks of 16 real parts and then 16 imaginary parts.
 *   count must be a multiple of 16: the loop takes 16 columns for each iteration.
 *
 * Figures, one iteration of the column loop: 16 columns
 *   register width         512 bits (zmm): 16 floats in a register, 32 registers
 *   arithmetic             168: 100 add/sub, 20 mul, 48 fused multiply-add, 0 sign flips
 *   shuffles               162
 *   loads / stores         32 / 32
 *   values alive at once   24 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 16 --zp-t0tpb --isa avx512_f32 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m512 _zs0t_pim = { -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f };

static __attribute__((always_inline)) inline void _zt0tp16b_body(
    const float * __restrict__ zin, float * __restrict__ zout,
    const size_t * __restrict__ rb, size_t Ls, size_t count)
{
    const __m512 _zq = _mm512_setr_ps(-1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f);
    const __m512 _zc1 = _mm512_set1_ps(0.923879504f);
    const __m512 _zs1 = _mm512_setr_ps(-0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f);
    const __m512 _zc2 = _mm512_set1_ps(0.707106769f);
    const __m512 _zs2 = _mm512_setr_ps(-0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f);
    const __m512 _zc3 = _mm512_set1_ps(0.382683426f);
    const __m512 _zs3 = _mm512_setr_ps(-0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f);
    const __m512 _zc5 = _mm512_set1_ps(-0.382683426f);
    const __m512 _zs5 = _mm512_setr_ps(-0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f);
    const __m512 _zc6 = _mm512_set1_ps(-0.707106769f);
    const __m512 _zs6 = _mm512_setr_ps(-0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f);
    const __m512 _zc7 = _mm512_set1_ps(-0.923879504f);
    const __m512 _zs7 = _mm512_setr_ps(-0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f);
    for (size_t k = 0; k + 16 <= count; k += 16) {
        /* ---- half A: columns k+0..k+7 -> runs rb[k+0..k+7] (1 block pair each) ---- */
        const __m512 a0 = _mm512_loadu_ps(&zin[2*(size_t)k]);
        const __m512 a1 = _mm512_loadu_ps(&zin[2*((size_t)1*Ls + k)]);
        const __m512 a2 = _mm512_loadu_ps(&zin[2*((size_t)2*Ls + k)]);
        const __m512 a3 = _mm512_loadu_ps(&zin[2*((size_t)3*Ls + k)]);
        const __m512 a4 = _mm512_loadu_ps(&zin[2*((size_t)4*Ls + k)]);
        const __m512 a5 = _mm512_loadu_ps(&zin[2*((size_t)5*Ls + k)]);
        const __m512 a6 = _mm512_loadu_ps(&zin[2*((size_t)6*Ls + k)]);
        const __m512 a7 = _mm512_loadu_ps(&zin[2*((size_t)7*Ls + k)]);
        const __m512 a8 = _mm512_loadu_ps(&zin[2*((size_t)8*Ls + k)]);
        const __m512 a9 = _mm512_loadu_ps(&zin[2*((size_t)9*Ls + k)]);
        const __m512 a10 = _mm512_loadu_ps(&zin[2*((size_t)10*Ls + k)]);
        const __m512 a11 = _mm512_loadu_ps(&zin[2*((size_t)11*Ls + k)]);
        const __m512 a12 = _mm512_loadu_ps(&zin[2*((size_t)12*Ls + k)]);
        const __m512 a13 = _mm512_loadu_ps(&zin[2*((size_t)13*Ls + k)]);
        const __m512 a14 = _mm512_loadu_ps(&zin[2*((size_t)14*Ls + k)]);
        const __m512 a15 = _mm512_loadu_ps(&zin[2*((size_t)15*Ls + k)]);
        const __m512 ab0 = _mm512_add_ps(a0, a8);
        const __m512 ad0 = _mm512_sub_ps(a0, a8);
        const __m512 ab1 = _mm512_add_ps(a1, a9);
        const __m512 ad1 = _mm512_sub_ps(a1, a9);
        const __m512 ab2 = _mm512_add_ps(a2, a10);
        const __m512 ad2 = _mm512_sub_ps(a2, a10);
        const __m512 ab3 = _mm512_add_ps(a3, a11);
        const __m512 ad3 = _mm512_sub_ps(a3, a11);
        const __m512 ab4 = _mm512_add_ps(a4, a12);
        const __m512 ad4 = _mm512_sub_ps(a4, a12);
        const __m512 ab5 = _mm512_add_ps(a5, a13);
        const __m512 ad5 = _mm512_sub_ps(a5, a13);
        const __m512 ab6 = _mm512_add_ps(a6, a14);
        const __m512 ad6 = _mm512_sub_ps(a6, a14);
        const __m512 ab7 = _mm512_add_ps(a7, a15);
        const __m512 ad7 = _mm512_sub_ps(a7, a15);
        const __m512 ac1f = _mm512_permute_ps(ad1, 0xB1);
        const __m512 ac1 = _mm512_fmadd_ps(ac1f, _zs1, _mm512_mul_ps(ad1, _zc1));
        const __m512 ac2f = _mm512_permute_ps(ad2, 0xB1);
        const __m512 ac2 = _mm512_fmadd_ps(ac2f, _zs2, _mm512_mul_ps(ad2, _zc2));
        const __m512 ac3f = _mm512_permute_ps(ad3, 0xB1);
        const __m512 ac3 = _mm512_fmadd_ps(ac3f, _zs3, _mm512_mul_ps(ad3, _zc3));
        const __m512 ac5f = _mm512_permute_ps(ad5, 0xB1);
        const __m512 ac5 = _mm512_fmadd_ps(ac5f, _zs5, _mm512_mul_ps(ad5, _zc5));
        const __m512 ac6f = _mm512_permute_ps(ad6, 0xB1);
        const __m512 ac6 = _mm512_fmadd_ps(ac6f, _zs6, _mm512_mul_ps(ad6, _zc6));
        const __m512 ac7f = _mm512_permute_ps(ad7, 0xB1);
        const __m512 ac7 = _mm512_fmadd_ps(ac7f, _zs7, _mm512_mul_ps(ad7, _zc7));
        const __m512 ac4 = _mm512_permute_ps(ad4, 0xB1);
        const __m512 aeb0 = _mm512_add_ps(ab0, ab4);
        const __m512 aed0 = _mm512_sub_ps(ab0, ab4);
        const __m512 aeb1 = _mm512_add_ps(ab1, ab5);
        const __m512 aed1 = _mm512_sub_ps(ab1, ab5);
        const __m512 aeb2 = _mm512_add_ps(ab2, ab6);
        const __m512 aed2 = _mm512_sub_ps(ab2, ab6);
        const __m512 aeb3 = _mm512_add_ps(ab3, ab7);
        const __m512 aed3 = _mm512_sub_ps(ab3, ab7);
        const __m512 aec1f = _mm512_permute_ps(aed1, 0xB1);
        const __m512 aec1 = _mm512_fmadd_ps(aec1f, _zs2, _mm512_mul_ps(aed1, _zc2));
        const __m512 aec2 = _mm512_permute_ps(aed2, 0xB1);
        const __m512 aec3f = _mm512_permute_ps(aed3, 0xB1);
        const __m512 aec3 = _mm512_fmadd_ps(aec3f, _zs6, _mm512_mul_ps(aed3, _zc6));
        const __m512 aB0t0 = _mm512_add_ps(aeb0, aeb2);
        const __m512 aB0t1 = _mm512_sub_ps(aeb0, aeb2);
        const __m512 aB0t2 = _mm512_add_ps(aeb1, aeb3);
        const __m512 aB0t3 = _mm512_sub_ps(aeb1, aeb3);
        const __m512 aB0r = _mm512_permute_ps(aB0t3, 0xB1);
        const __m512 aB0 = _mm512_add_ps(aB0t0, aB0t2);
        const __m512 aB4 = _mm512_sub_ps(aB0t0, aB0t2);
        const __m512 aB2 = _mm512_fmadd_ps(aB0r, _zq, aB0t1);
        const __m512 aB6 = _mm512_fnmadd_ps(aB0r, _zq, aB0t1);
        const __m512 aB1t0 = _mm512_fmadd_ps(aec2, _zq, aed0);
        const __m512 aB1t1 = _mm512_fnmadd_ps(aec2, _zq, aed0);
        const __m512 aB1t2 = _mm512_add_ps(aec1, aec3);
        const __m512 aB1t3 = _mm512_sub_ps(aec1, aec3);
        const __m512 aB1r = _mm512_permute_ps(aB1t3, 0xB1);
        const __m512 aB1 = _mm512_add_ps(aB1t0, aB1t2);
        const __m512 aB5 = _mm512_sub_ps(aB1t0, aB1t2);
        const __m512 aB3 = _mm512_fmadd_ps(aB1r, _zq, aB1t1);
        const __m512 aB7 = _mm512_fnmadd_ps(aB1r, _zq, aB1t1);
        const __m512 aob0 = _mm512_fmadd_ps(ac4, _zq, ad0);
        const __m512 aod0 = _mm512_fnmadd_ps(ac4, _zq, ad0);
        const __m512 aob1 = _mm512_add_ps(ac1, ac5);
        const __m512 aod1 = _mm512_sub_ps(ac1, ac5);
        const __m512 aob2 = _mm512_add_ps(ac2, ac6);
        const __m512 aod2 = _mm512_sub_ps(ac2, ac6);
        const __m512 aob3 = _mm512_add_ps(ac3, ac7);
        const __m512 aod3 = _mm512_sub_ps(ac3, ac7);
        const __m512 aoc1f = _mm512_permute_ps(aod1, 0xB1);
        const __m512 aoc1 = _mm512_fmadd_ps(aoc1f, _zs2, _mm512_mul_ps(aod1, _zc2));
        const __m512 aoc2 = _mm512_permute_ps(aod2, 0xB1);
        const __m512 aoc3f = _mm512_permute_ps(aod3, 0xB1);
        const __m512 aoc3 = _mm512_fmadd_ps(aoc3f, _zs6, _mm512_mul_ps(aod3, _zc6));
        const __m512 aC0t0 = _mm512_add_ps(aob0, aob2);
        const __m512 aC0t1 = _mm512_sub_ps(aob0, aob2);
        const __m512 aC0t2 = _mm512_add_ps(aob1, aob3);
        const __m512 aC0t3 = _mm512_sub_ps(aob1, aob3);
        const __m512 aC0r = _mm512_permute_ps(aC0t3, 0xB1);
        const __m512 aC0 = _mm512_add_ps(aC0t0, aC0t2);
        const __m512 aC4 = _mm512_sub_ps(aC0t0, aC0t2);
        const __m512 aC2 = _mm512_fmadd_ps(aC0r, _zq, aC0t1);
        const __m512 aC6 = _mm512_fnmadd_ps(aC0r, _zq, aC0t1);
        const __m512 aC1t0 = _mm512_fmadd_ps(aoc2, _zq, aod0);
        const __m512 aC1t1 = _mm512_fnmadd_ps(aoc2, _zq, aod0);
        const __m512 aC1t2 = _mm512_add_ps(aoc1, aoc3);
        const __m512 aC1t3 = _mm512_sub_ps(aoc1, aoc3);
        const __m512 aC1r = _mm512_permute_ps(aC1t3, 0xB1);
        const __m512 aC1 = _mm512_add_ps(aC1t0, aC1t2);
        const __m512 aC5 = _mm512_sub_ps(aC1t0, aC1t2);
        const __m512 aC3 = _mm512_fmadd_ps(aC1r, _zq, aC1t1);
        const __m512 aC7 = _mm512_fnmadd_ps(aC1r, _zq, aC1t1);
        const __m512 _t0_a = _mm512_unpacklo_ps(aB0, aC0);
        const __m512 _t1_a = _mm512_unpackhi_ps(aB0, aC0);
        const __m512 _t2_a = _mm512_unpacklo_ps(aB1, aC1);
        const __m512 _t3_a = _mm512_unpackhi_ps(aB1, aC1);
        const __m512 _t4_a = _mm512_unpacklo_ps(aB2, aC2);
        const __m512 _t5_a = _mm512_unpackhi_ps(aB2, aC2);
        const __m512 _t6_a = _mm512_unpacklo_ps(aB3, aC3);
        const __m512 _t7_a = _mm512_unpackhi_ps(aB3, aC3);
        const __m512 _t8_a = _mm512_unpacklo_ps(aB4, aC4);
        const __m512 _t9_a = _mm512_unpackhi_ps(aB4, aC4);
        const __m512 _t10_a = _mm512_unpacklo_ps(aB5, aC5);
        const __m512 _t11_a = _mm512_unpackhi_ps(aB5, aC5);
        const __m512 _t12_a = _mm512_unpacklo_ps(aB6, aC6);
        const __m512 _t13_a = _mm512_unpackhi_ps(aB6, aC6);
        const __m512 _t14_a = _mm512_unpacklo_ps(aB7, aC7);
        const __m512 _t15_a = _mm512_unpackhi_ps(aB7, aC7);
        const __m512 _x0_a = _mm512_shuffle_ps(_t0_a, _t2_a, 0x44);
        const __m512 _x1_a = _mm512_shuffle_ps(_t0_a, _t2_a, 0xEE);
        const __m512 _x2_a = _mm512_shuffle_ps(_t1_a, _t3_a, 0x44);
        const __m512 _x3_a = _mm512_shuffle_ps(_t1_a, _t3_a, 0xEE);
        const __m512 _x4_a = _mm512_shuffle_ps(_t4_a, _t6_a, 0x44);
        const __m512 _x5_a = _mm512_shuffle_ps(_t4_a, _t6_a, 0xEE);
        const __m512 _x6_a = _mm512_shuffle_ps(_t5_a, _t7_a, 0x44);
        const __m512 _x7_a = _mm512_shuffle_ps(_t5_a, _t7_a, 0xEE);
        const __m512 _x8_a = _mm512_shuffle_ps(_t8_a, _t10_a, 0x44);
        const __m512 _x9_a = _mm512_shuffle_ps(_t8_a, _t10_a, 0xEE);
        const __m512 _x10_a = _mm512_shuffle_ps(_t9_a, _t11_a, 0x44);
        const __m512 _x11_a = _mm512_shuffle_ps(_t9_a, _t11_a, 0xEE);
        const __m512 _x12_a = _mm512_shuffle_ps(_t12_a, _t14_a, 0x44);
        const __m512 _x13_a = _mm512_shuffle_ps(_t12_a, _t14_a, 0xEE);
        const __m512 _x14_a = _mm512_shuffle_ps(_t13_a, _t15_a, 0x44);
        const __m512 _x15_a = _mm512_shuffle_ps(_t13_a, _t15_a, 0xEE);
        const __m512 _y0_a = _mm512_shuffle_f32x4(_x0_a, _x4_a, 0x88);
        const __m512 _y1_a = _mm512_shuffle_f32x4(_x0_a, _x4_a, 0xDD);
        const __m512 _y2_a = _mm512_shuffle_f32x4(_x1_a, _x5_a, 0x88);
        const __m512 _y3_a = _mm512_shuffle_f32x4(_x1_a, _x5_a, 0xDD);
        const __m512 _y4_a = _mm512_shuffle_f32x4(_x2_a, _x6_a, 0x88);
        const __m512 _y5_a = _mm512_shuffle_f32x4(_x2_a, _x6_a, 0xDD);
        const __m512 _y6_a = _mm512_shuffle_f32x4(_x3_a, _x7_a, 0x88);
        const __m512 _y7_a = _mm512_shuffle_f32x4(_x3_a, _x7_a, 0xDD);
        const __m512 _y8_a = _mm512_shuffle_f32x4(_x8_a, _x12_a, 0x88);
        const __m512 _y9_a = _mm512_shuffle_f32x4(_x8_a, _x12_a, 0xDD);
        const __m512 _y10_a = _mm512_shuffle_f32x4(_x9_a, _x13_a, 0x88);
        const __m512 _y11_a = _mm512_shuffle_f32x4(_x9_a, _x13_a, 0xDD);
        const __m512 _y12_a = _mm512_shuffle_f32x4(_x10_a, _x14_a, 0x88);
        const __m512 _y13_a = _mm512_shuffle_f32x4(_x10_a, _x14_a, 0xDD);
        const __m512 _y14_a = _mm512_shuffle_f32x4(_x11_a, _x15_a, 0x88);
        const __m512 _y15_a = _mm512_shuffle_f32x4(_x11_a, _x15_a, 0xDD);
        const __m512 aT0 = _mm512_shuffle_f32x4(_y0_a, _y8_a, 0x88);
        const __m512 aT1 = _mm512_shuffle_f32x4(_y2_a, _y10_a, 0x88);
        const __m512 aT2 = _mm512_shuffle_f32x4(_y4_a, _y12_a, 0x88);
        const __m512 aT3 = _mm512_shuffle_f32x4(_y6_a, _y14_a, 0x88);
        const __m512 aT4 = _mm512_shuffle_f32x4(_y1_a, _y9_a, 0x88);
        const __m512 aT5 = _mm512_shuffle_f32x4(_y3_a, _y11_a, 0x88);
        const __m512 aT6 = _mm512_shuffle_f32x4(_y5_a, _y13_a, 0x88);
        const __m512 aT7 = _mm512_shuffle_f32x4(_y7_a, _y15_a, 0x88);
        const __m512 aT8 = _mm512_shuffle_f32x4(_y0_a, _y8_a, 0xDD);
        const __m512 aT9 = _mm512_shuffle_f32x4(_y2_a, _y10_a, 0xDD);
        const __m512 aT10 = _mm512_shuffle_f32x4(_y4_a, _y12_a, 0xDD);
        const __m512 aT11 = _mm512_shuffle_f32x4(_y6_a, _y14_a, 0xDD);
        const __m512 aT12 = _mm512_shuffle_f32x4(_y1_a, _y9_a, 0xDD);
        const __m512 aT13 = _mm512_shuffle_f32x4(_y3_a, _y11_a, 0xDD);
        const __m512 aT14 = _mm512_shuffle_f32x4(_y5_a, _y13_a, 0xDD);
        const __m512 aT15 = _mm512_shuffle_f32x4(_y7_a, _y15_a, 0xDD);
        float * __restrict__ ap0 = zout + 32*rb[k+0];
        _mm512_storeu_ps(&ap0[0], aT0);
        _mm512_storeu_ps(&ap0[16], aT1);
        float * __restrict__ ap1 = zout + 32*rb[k+1];
        _mm512_storeu_ps(&ap1[0], aT2);
        _mm512_storeu_ps(&ap1[16], aT3);
        float * __restrict__ ap2 = zout + 32*rb[k+2];
        _mm512_storeu_ps(&ap2[0], aT4);
        _mm512_storeu_ps(&ap2[16], aT5);
        float * __restrict__ ap3 = zout + 32*rb[k+3];
        _mm512_storeu_ps(&ap3[0], aT6);
        _mm512_storeu_ps(&ap3[16], aT7);
        float * __restrict__ ap4 = zout + 32*rb[k+4];
        _mm512_storeu_ps(&ap4[0], aT8);
        _mm512_storeu_ps(&ap4[16], aT9);
        float * __restrict__ ap5 = zout + 32*rb[k+5];
        _mm512_storeu_ps(&ap5[0], aT10);
        _mm512_storeu_ps(&ap5[16], aT11);
        float * __restrict__ ap6 = zout + 32*rb[k+6];
        _mm512_storeu_ps(&ap6[0], aT12);
        _mm512_storeu_ps(&ap6[16], aT13);
        float * __restrict__ ap7 = zout + 32*rb[k+7];
        _mm512_storeu_ps(&ap7[0], aT14);
        _mm512_storeu_ps(&ap7[16], aT15);
        /* ---- half B: columns k+8..k+15 -> runs rb[k+8..k+15] (1 block pair each) ---- */
        const __m512 b0 = _mm512_loadu_ps(&zin[2*(size_t)k + 16]);
        const __m512 b1 = _mm512_loadu_ps(&zin[2*((size_t)1*Ls + k) + 16]);
        const __m512 b2 = _mm512_loadu_ps(&zin[2*((size_t)2*Ls + k) + 16]);
        const __m512 b3 = _mm512_loadu_ps(&zin[2*((size_t)3*Ls + k) + 16]);
        const __m512 b4 = _mm512_loadu_ps(&zin[2*((size_t)4*Ls + k) + 16]);
        const __m512 b5 = _mm512_loadu_ps(&zin[2*((size_t)5*Ls + k) + 16]);
        const __m512 b6 = _mm512_loadu_ps(&zin[2*((size_t)6*Ls + k) + 16]);
        const __m512 b7 = _mm512_loadu_ps(&zin[2*((size_t)7*Ls + k) + 16]);
        const __m512 b8 = _mm512_loadu_ps(&zin[2*((size_t)8*Ls + k) + 16]);
        const __m512 b9 = _mm512_loadu_ps(&zin[2*((size_t)9*Ls + k) + 16]);
        const __m512 b10 = _mm512_loadu_ps(&zin[2*((size_t)10*Ls + k) + 16]);
        const __m512 b11 = _mm512_loadu_ps(&zin[2*((size_t)11*Ls + k) + 16]);
        const __m512 b12 = _mm512_loadu_ps(&zin[2*((size_t)12*Ls + k) + 16]);
        const __m512 b13 = _mm512_loadu_ps(&zin[2*((size_t)13*Ls + k) + 16]);
        const __m512 b14 = _mm512_loadu_ps(&zin[2*((size_t)14*Ls + k) + 16]);
        const __m512 b15 = _mm512_loadu_ps(&zin[2*((size_t)15*Ls + k) + 16]);
        const __m512 bb0 = _mm512_add_ps(b0, b8);
        const __m512 bd0 = _mm512_sub_ps(b0, b8);
        const __m512 bb1 = _mm512_add_ps(b1, b9);
        const __m512 bd1 = _mm512_sub_ps(b1, b9);
        const __m512 bb2 = _mm512_add_ps(b2, b10);
        const __m512 bd2 = _mm512_sub_ps(b2, b10);
        const __m512 bb3 = _mm512_add_ps(b3, b11);
        const __m512 bd3 = _mm512_sub_ps(b3, b11);
        const __m512 bb4 = _mm512_add_ps(b4, b12);
        const __m512 bd4 = _mm512_sub_ps(b4, b12);
        const __m512 bb5 = _mm512_add_ps(b5, b13);
        const __m512 bd5 = _mm512_sub_ps(b5, b13);
        const __m512 bb6 = _mm512_add_ps(b6, b14);
        const __m512 bd6 = _mm512_sub_ps(b6, b14);
        const __m512 bb7 = _mm512_add_ps(b7, b15);
        const __m512 bd7 = _mm512_sub_ps(b7, b15);
        const __m512 bc1f = _mm512_permute_ps(bd1, 0xB1);
        const __m512 bc1 = _mm512_fmadd_ps(bc1f, _zs1, _mm512_mul_ps(bd1, _zc1));
        const __m512 bc2f = _mm512_permute_ps(bd2, 0xB1);
        const __m512 bc2 = _mm512_fmadd_ps(bc2f, _zs2, _mm512_mul_ps(bd2, _zc2));
        const __m512 bc3f = _mm512_permute_ps(bd3, 0xB1);
        const __m512 bc3 = _mm512_fmadd_ps(bc3f, _zs3, _mm512_mul_ps(bd3, _zc3));
        const __m512 bc5f = _mm512_permute_ps(bd5, 0xB1);
        const __m512 bc5 = _mm512_fmadd_ps(bc5f, _zs5, _mm512_mul_ps(bd5, _zc5));
        const __m512 bc6f = _mm512_permute_ps(bd6, 0xB1);
        const __m512 bc6 = _mm512_fmadd_ps(bc6f, _zs6, _mm512_mul_ps(bd6, _zc6));
        const __m512 bc7f = _mm512_permute_ps(bd7, 0xB1);
        const __m512 bc7 = _mm512_fmadd_ps(bc7f, _zs7, _mm512_mul_ps(bd7, _zc7));
        const __m512 bc4 = _mm512_permute_ps(bd4, 0xB1);
        const __m512 beb0 = _mm512_add_ps(bb0, bb4);
        const __m512 bed0 = _mm512_sub_ps(bb0, bb4);
        const __m512 beb1 = _mm512_add_ps(bb1, bb5);
        const __m512 bed1 = _mm512_sub_ps(bb1, bb5);
        const __m512 beb2 = _mm512_add_ps(bb2, bb6);
        const __m512 bed2 = _mm512_sub_ps(bb2, bb6);
        const __m512 beb3 = _mm512_add_ps(bb3, bb7);
        const __m512 bed3 = _mm512_sub_ps(bb3, bb7);
        const __m512 bec1f = _mm512_permute_ps(bed1, 0xB1);
        const __m512 bec1 = _mm512_fmadd_ps(bec1f, _zs2, _mm512_mul_ps(bed1, _zc2));
        const __m512 bec2 = _mm512_permute_ps(bed2, 0xB1);
        const __m512 bec3f = _mm512_permute_ps(bed3, 0xB1);
        const __m512 bec3 = _mm512_fmadd_ps(bec3f, _zs6, _mm512_mul_ps(bed3, _zc6));
        const __m512 bB0t0 = _mm512_add_ps(beb0, beb2);
        const __m512 bB0t1 = _mm512_sub_ps(beb0, beb2);
        const __m512 bB0t2 = _mm512_add_ps(beb1, beb3);
        const __m512 bB0t3 = _mm512_sub_ps(beb1, beb3);
        const __m512 bB0r = _mm512_permute_ps(bB0t3, 0xB1);
        const __m512 bB0 = _mm512_add_ps(bB0t0, bB0t2);
        const __m512 bB4 = _mm512_sub_ps(bB0t0, bB0t2);
        const __m512 bB2 = _mm512_fmadd_ps(bB0r, _zq, bB0t1);
        const __m512 bB6 = _mm512_fnmadd_ps(bB0r, _zq, bB0t1);
        const __m512 bB1t0 = _mm512_fmadd_ps(bec2, _zq, bed0);
        const __m512 bB1t1 = _mm512_fnmadd_ps(bec2, _zq, bed0);
        const __m512 bB1t2 = _mm512_add_ps(bec1, bec3);
        const __m512 bB1t3 = _mm512_sub_ps(bec1, bec3);
        const __m512 bB1r = _mm512_permute_ps(bB1t3, 0xB1);
        const __m512 bB1 = _mm512_add_ps(bB1t0, bB1t2);
        const __m512 bB5 = _mm512_sub_ps(bB1t0, bB1t2);
        const __m512 bB3 = _mm512_fmadd_ps(bB1r, _zq, bB1t1);
        const __m512 bB7 = _mm512_fnmadd_ps(bB1r, _zq, bB1t1);
        const __m512 bob0 = _mm512_fmadd_ps(bc4, _zq, bd0);
        const __m512 bod0 = _mm512_fnmadd_ps(bc4, _zq, bd0);
        const __m512 bob1 = _mm512_add_ps(bc1, bc5);
        const __m512 bod1 = _mm512_sub_ps(bc1, bc5);
        const __m512 bob2 = _mm512_add_ps(bc2, bc6);
        const __m512 bod2 = _mm512_sub_ps(bc2, bc6);
        const __m512 bob3 = _mm512_add_ps(bc3, bc7);
        const __m512 bod3 = _mm512_sub_ps(bc3, bc7);
        const __m512 boc1f = _mm512_permute_ps(bod1, 0xB1);
        const __m512 boc1 = _mm512_fmadd_ps(boc1f, _zs2, _mm512_mul_ps(bod1, _zc2));
        const __m512 boc2 = _mm512_permute_ps(bod2, 0xB1);
        const __m512 boc3f = _mm512_permute_ps(bod3, 0xB1);
        const __m512 boc3 = _mm512_fmadd_ps(boc3f, _zs6, _mm512_mul_ps(bod3, _zc6));
        const __m512 bC0t0 = _mm512_add_ps(bob0, bob2);
        const __m512 bC0t1 = _mm512_sub_ps(bob0, bob2);
        const __m512 bC0t2 = _mm512_add_ps(bob1, bob3);
        const __m512 bC0t3 = _mm512_sub_ps(bob1, bob3);
        const __m512 bC0r = _mm512_permute_ps(bC0t3, 0xB1);
        const __m512 bC0 = _mm512_add_ps(bC0t0, bC0t2);
        const __m512 bC4 = _mm512_sub_ps(bC0t0, bC0t2);
        const __m512 bC2 = _mm512_fmadd_ps(bC0r, _zq, bC0t1);
        const __m512 bC6 = _mm512_fnmadd_ps(bC0r, _zq, bC0t1);
        const __m512 bC1t0 = _mm512_fmadd_ps(boc2, _zq, bod0);
        const __m512 bC1t1 = _mm512_fnmadd_ps(boc2, _zq, bod0);
        const __m512 bC1t2 = _mm512_add_ps(boc1, boc3);
        const __m512 bC1t3 = _mm512_sub_ps(boc1, boc3);
        const __m512 bC1r = _mm512_permute_ps(bC1t3, 0xB1);
        const __m512 bC1 = _mm512_add_ps(bC1t0, bC1t2);
        const __m512 bC5 = _mm512_sub_ps(bC1t0, bC1t2);
        const __m512 bC3 = _mm512_fmadd_ps(bC1r, _zq, bC1t1);
        const __m512 bC7 = _mm512_fnmadd_ps(bC1r, _zq, bC1t1);
        const __m512 _t0_b = _mm512_unpacklo_ps(bB0, bC0);
        const __m512 _t1_b = _mm512_unpackhi_ps(bB0, bC0);
        const __m512 _t2_b = _mm512_unpacklo_ps(bB1, bC1);
        const __m512 _t3_b = _mm512_unpackhi_ps(bB1, bC1);
        const __m512 _t4_b = _mm512_unpacklo_ps(bB2, bC2);
        const __m512 _t5_b = _mm512_unpackhi_ps(bB2, bC2);
        const __m512 _t6_b = _mm512_unpacklo_ps(bB3, bC3);
        const __m512 _t7_b = _mm512_unpackhi_ps(bB3, bC3);
        const __m512 _t8_b = _mm512_unpacklo_ps(bB4, bC4);
        const __m512 _t9_b = _mm512_unpackhi_ps(bB4, bC4);
        const __m512 _t10_b = _mm512_unpacklo_ps(bB5, bC5);
        const __m512 _t11_b = _mm512_unpackhi_ps(bB5, bC5);
        const __m512 _t12_b = _mm512_unpacklo_ps(bB6, bC6);
        const __m512 _t13_b = _mm512_unpackhi_ps(bB6, bC6);
        const __m512 _t14_b = _mm512_unpacklo_ps(bB7, bC7);
        const __m512 _t15_b = _mm512_unpackhi_ps(bB7, bC7);
        const __m512 _x0_b = _mm512_shuffle_ps(_t0_b, _t2_b, 0x44);
        const __m512 _x1_b = _mm512_shuffle_ps(_t0_b, _t2_b, 0xEE);
        const __m512 _x2_b = _mm512_shuffle_ps(_t1_b, _t3_b, 0x44);
        const __m512 _x3_b = _mm512_shuffle_ps(_t1_b, _t3_b, 0xEE);
        const __m512 _x4_b = _mm512_shuffle_ps(_t4_b, _t6_b, 0x44);
        const __m512 _x5_b = _mm512_shuffle_ps(_t4_b, _t6_b, 0xEE);
        const __m512 _x6_b = _mm512_shuffle_ps(_t5_b, _t7_b, 0x44);
        const __m512 _x7_b = _mm512_shuffle_ps(_t5_b, _t7_b, 0xEE);
        const __m512 _x8_b = _mm512_shuffle_ps(_t8_b, _t10_b, 0x44);
        const __m512 _x9_b = _mm512_shuffle_ps(_t8_b, _t10_b, 0xEE);
        const __m512 _x10_b = _mm512_shuffle_ps(_t9_b, _t11_b, 0x44);
        const __m512 _x11_b = _mm512_shuffle_ps(_t9_b, _t11_b, 0xEE);
        const __m512 _x12_b = _mm512_shuffle_ps(_t12_b, _t14_b, 0x44);
        const __m512 _x13_b = _mm512_shuffle_ps(_t12_b, _t14_b, 0xEE);
        const __m512 _x14_b = _mm512_shuffle_ps(_t13_b, _t15_b, 0x44);
        const __m512 _x15_b = _mm512_shuffle_ps(_t13_b, _t15_b, 0xEE);
        const __m512 _y0_b = _mm512_shuffle_f32x4(_x0_b, _x4_b, 0x88);
        const __m512 _y1_b = _mm512_shuffle_f32x4(_x0_b, _x4_b, 0xDD);
        const __m512 _y2_b = _mm512_shuffle_f32x4(_x1_b, _x5_b, 0x88);
        const __m512 _y3_b = _mm512_shuffle_f32x4(_x1_b, _x5_b, 0xDD);
        const __m512 _y4_b = _mm512_shuffle_f32x4(_x2_b, _x6_b, 0x88);
        const __m512 _y5_b = _mm512_shuffle_f32x4(_x2_b, _x6_b, 0xDD);
        const __m512 _y6_b = _mm512_shuffle_f32x4(_x3_b, _x7_b, 0x88);
        const __m512 _y7_b = _mm512_shuffle_f32x4(_x3_b, _x7_b, 0xDD);
        const __m512 _y8_b = _mm512_shuffle_f32x4(_x8_b, _x12_b, 0x88);
        const __m512 _y9_b = _mm512_shuffle_f32x4(_x8_b, _x12_b, 0xDD);
        const __m512 _y10_b = _mm512_shuffle_f32x4(_x9_b, _x13_b, 0x88);
        const __m512 _y11_b = _mm512_shuffle_f32x4(_x9_b, _x13_b, 0xDD);
        const __m512 _y12_b = _mm512_shuffle_f32x4(_x10_b, _x14_b, 0x88);
        const __m512 _y13_b = _mm512_shuffle_f32x4(_x10_b, _x14_b, 0xDD);
        const __m512 _y14_b = _mm512_shuffle_f32x4(_x11_b, _x15_b, 0x88);
        const __m512 _y15_b = _mm512_shuffle_f32x4(_x11_b, _x15_b, 0xDD);
        const __m512 bT0 = _mm512_shuffle_f32x4(_y0_b, _y8_b, 0x88);
        const __m512 bT1 = _mm512_shuffle_f32x4(_y2_b, _y10_b, 0x88);
        const __m512 bT2 = _mm512_shuffle_f32x4(_y4_b, _y12_b, 0x88);
        const __m512 bT3 = _mm512_shuffle_f32x4(_y6_b, _y14_b, 0x88);
        const __m512 bT4 = _mm512_shuffle_f32x4(_y1_b, _y9_b, 0x88);
        const __m512 bT5 = _mm512_shuffle_f32x4(_y3_b, _y11_b, 0x88);
        const __m512 bT6 = _mm512_shuffle_f32x4(_y5_b, _y13_b, 0x88);
        const __m512 bT7 = _mm512_shuffle_f32x4(_y7_b, _y15_b, 0x88);
        const __m512 bT8 = _mm512_shuffle_f32x4(_y0_b, _y8_b, 0xDD);
        const __m512 bT9 = _mm512_shuffle_f32x4(_y2_b, _y10_b, 0xDD);
        const __m512 bT10 = _mm512_shuffle_f32x4(_y4_b, _y12_b, 0xDD);
        const __m512 bT11 = _mm512_shuffle_f32x4(_y6_b, _y14_b, 0xDD);
        const __m512 bT12 = _mm512_shuffle_f32x4(_y1_b, _y9_b, 0xDD);
        const __m512 bT13 = _mm512_shuffle_f32x4(_y3_b, _y11_b, 0xDD);
        const __m512 bT14 = _mm512_shuffle_f32x4(_y5_b, _y13_b, 0xDD);
        const __m512 bT15 = _mm512_shuffle_f32x4(_y7_b, _y15_b, 0xDD);
        float * __restrict__ bp0 = zout + 32*rb[k+8];
        _mm512_storeu_ps(&bp0[0], bT0);
        _mm512_storeu_ps(&bp0[16], bT1);
        float * __restrict__ bp1 = zout + 32*rb[k+9];
        _mm512_storeu_ps(&bp1[0], bT2);
        _mm512_storeu_ps(&bp1[16], bT3);
        float * __restrict__ bp2 = zout + 32*rb[k+10];
        _mm512_storeu_ps(&bp2[0], bT4);
        _mm512_storeu_ps(&bp2[16], bT5);
        float * __restrict__ bp3 = zout + 32*rb[k+11];
        _mm512_storeu_ps(&bp3[0], bT6);
        _mm512_storeu_ps(&bp3[16], bT7);
        float * __restrict__ bp4 = zout + 32*rb[k+12];
        _mm512_storeu_ps(&bp4[0], bT8);
        _mm512_storeu_ps(&bp4[16], bT9);
        float * __restrict__ bp5 = zout + 32*rb[k+13];
        _mm512_storeu_ps(&bp5[0], bT10);
        _mm512_storeu_ps(&bp5[16], bT11);
        float * __restrict__ bp6 = zout + 32*rb[k+14];
        _mm512_storeu_ps(&bp6[0], bT12);
        _mm512_storeu_ps(&bp6[16], bT13);
        float * __restrict__ bp7 = zout + 32*rb[k+15];
        _mm512_storeu_ps(&bp7[0], bT14);
        _mm512_storeu_ps(&bp7[16], bT15);
    }
}

__attribute__((target("avx512f,avx512dq")))
void radix16_z_t0tp_bwd_avx512_f32(
    const float * __restrict__ zin,
    const float * __restrict__ zin_unused,
    float       * __restrict__ zout,
    float       * __restrict__ zout_unused,
    const float * tw_re, const float * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)Gs; (void)OLs; (void)OGs; (void)tw_re;
    _zt0tp16b_body(zin, zout, (const size_t *)tw_im, Ls, count);
}
