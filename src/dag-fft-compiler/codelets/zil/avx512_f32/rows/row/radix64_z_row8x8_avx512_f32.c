/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix64_z_row8x8_fwd_avx512_f32 - the 64-point forward DFT of every row of a plane, as 8 x 8.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   One call transforms count rows of 64 single-precision complex points, each in natural order:
 *   row k is read from zin + 2 k Gs and stored to zout + 2 k OGs, so Gs and OGs are the pitches
 *   of the two planes in complex values. No other argument is used.
 *   Both passes are one straight-line body. Pass 1 takes, for each group of 8 columns, the DFT of
 *   8 points across the registers, multiplies each output by its twiddle, and transposes the
 *   registers. Pass 2 takes the DFT of 8 points across the rows, and stores. Every twiddle is a
 *   constant of the file. Every output depends on every input, so all the loads of a row come
 *   before the first store: zout may be zin, with the same pitch.
 *   The transforms inside it are built on pending scales: a constant twiddle leaves a real scale
 *   on its value, and the fused multiply-add of the next butterfly takes it in. For each size the
 *   construction with the fewest operations is taken: DFT_4 radix 4, DFT_8 radix 4.
 *
 * Figures, one row, each statement once
 *   register width         512 bits (zmm): 16 floats in a register, 32 registers
 *   arithmetic             65: 16 add/sub, 6 mul, 43 fused multiply-add, 0 sign flips
 *   shuffles               47
 *   loads / stores         8 / 8
 *   values alive at once   9 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   gen_radix.exe 64 --cil-k1 --cil-chain 8:8 --cil-rowloop --isa avx512_f32 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m512 _ZW0_c = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW0_s = { -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f };
static const __m512 _ZW1_c = { -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f };
static const __m512 _ZW1_s = { 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f };
static const __m512 _ZW10_c = { 1.0f, 1.0f, 0.773010433f, 0.773010433f, 0.195090324f, 0.195090324f, -0.471396744f, -0.471396744f, -0.923879504f, -0.923879504f, -0.956940353f, -0.956940353f, -0.555570245f, -0.555570245f, 0.0980171412f, 0.0980171412f };
static const __m512 _ZW10_s = { -0.0f, 0.0f, 0.634393275f, -0.634393275f, 0.980785251f, -0.980785251f, 0.881921291f, -0.881921291f, 0.382683426f, -0.382683426f, -0.290284663f, 0.290284663f, -0.831469595f, 0.831469595f, -0.99518472f, 0.99518472f };
static const __m512 _ZW11_c = { 1.0f, 1.0f, 0.923879504f, 0.923879504f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW11_s = { -1.0f, 1.0f, -0.923879504f, 0.923879504f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f };
static const __m512 _ZW12_c = { 1.0f, 1.0f, 0.886188507f, 0.886188507f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW12_s = { -1.0f, 1.0f, -0.886188507f, 0.886188507f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f };
static const __m512 _ZW13_c = { 1.0f, 1.0f, 0.847759068f, 0.847759068f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW13_s = { -1.0f, 1.0f, -0.847759068f, 0.847759068f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f };
static const __m512 _ZW14_c = { 1.0f, 1.0f, 0.807793796f, 0.807793796f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW14_s = { -1.0f, 1.0f, -0.807793796f, 0.807793796f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f };
static const __m512 _ZW15_c = { 1.0f, 1.0f, 0.980785251f, 0.980785251f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW15_s = { -1.0f, 1.0f, -0.980785251f, 0.980785251f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f };
static const __m512 _ZW16_c = { 1.0f, 1.0f, 0.961570561f, 0.961570561f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW16_s = { -1.0f, 1.0f, -0.961570561f, 0.961570561f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f };
static const __m512 _ZW17_c = { 1.0f, 1.0f, 0.99518472f, 0.99518472f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW17_s = { -1.0f, 1.0f, -0.99518472f, 0.99518472f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f };
static const __m512 _ZW18_c = { -1.0f, -1.0f, -0.99518472f, -0.99518472f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f };
static const __m512 _ZW18_s = { 1.0f, -1.0f, 0.99518472f, -0.99518472f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f };
static const __m512 _ZW19_c = { -1.0f, -1.0f, -0.980785251f, -0.980785251f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f };
static const __m512 _ZW19_s = { 1.0f, -1.0f, 0.980785251f, -0.980785251f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f };
static const __m512 _ZW2_c = { -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f };
static const __m512 _ZW2_s = { 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f };
static const __m512 _ZW20_c = { 1.0f, 1.0f, 0.961570561f, 0.961570561f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW20_s = { -1.0f, 1.0f, -0.961570561f, 0.961570561f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f };
static const __m512 _ZW21_c = { -0.707106769f, -0.707106769f, -0.703701854f, -0.703701854f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f };
static const __m512 _ZW21_s = { 0.707106769f, -0.707106769f, 0.703701854f, -0.703701854f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f };
static const __m512 _ZW22_c = { 0.707106769f, 0.707106769f, 0.703701854f, 0.703701854f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f };
static const __m512 _ZW22_s = { -0.707106769f, 0.707106769f, -0.703701854f, 0.703701854f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f };
static const __m512 _ZW3_c = { 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f };
static const __m512 _ZW3_s = { -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f };
static const __m512 _ZW4_c = { 0.0f, 0.0f, -0.0984914005f, -0.0984914005f, -0.198912367f, -0.198912367f, -0.303346694f, -0.303346694f, -0.414213568f, -0.414213568f, -0.534511149f, -0.534511149f, -0.668178618f, -0.668178618f, -0.820678771f, -0.820678771f };
static const __m512 _ZW4_s = { -0.0f, 0.0f, 0.0984914005f, -0.0984914005f, 0.198912367f, -0.198912367f, 0.303346694f, -0.303346694f, 0.414213568f, -0.414213568f, 0.534511149f, -0.534511149f, 0.668178618f, -0.668178618f, 0.820678771f, -0.820678771f };
static const __m512 _ZW5_c = { 1.0f, 1.0f, 0.980785251f, 0.980785251f, 0.923879504f, 0.923879504f, 0.831469595f, 0.831469595f, 0.707106769f, 0.707106769f, 0.555570245f, 0.555570245f, 0.382683426f, 0.382683426f, 0.195090324f, 0.195090324f };
static const __m512 _ZW5_s = { -0.0f, 0.0f, 0.195090324f, -0.195090324f, 0.382683426f, -0.382683426f, 0.555570245f, -0.555570245f, 0.707106769f, -0.707106769f, 0.831469595f, -0.831469595f, 0.923879504f, -0.923879504f, 0.980785251f, -0.980785251f };
static const __m512 _ZW6_c = { 1.0f, 1.0f, 0.956940353f, 0.956940353f, 0.831469595f, 0.831469595f, 0.634393275f, 0.634393275f, 0.382683426f, 0.382683426f, 0.0980171412f, 0.0980171412f, -0.195090324f, -0.195090324f, -0.471396744f, -0.471396744f };
static const __m512 _ZW6_s = { -0.0f, 0.0f, 0.290284663f, -0.290284663f, 0.555570245f, -0.555570245f, 0.773010433f, -0.773010433f, 0.923879504f, -0.923879504f, 0.99518472f, -0.99518472f, 0.980785251f, -0.980785251f, 0.881921291f, -0.881921291f };
static const __m512 _ZW7_c = { 1.0f, 1.0f, 0.923879504f, 0.923879504f, 0.707106769f, 0.707106769f, 0.382683426f, 0.382683426f, 0.0f, 0.0f, -0.382683426f, -0.382683426f, -0.707106769f, -0.707106769f, -0.923879504f, -0.923879504f };
static const __m512 _ZW7_s = { -0.0f, 0.0f, 0.382683426f, -0.382683426f, 0.707106769f, -0.707106769f, 0.923879504f, -0.923879504f, 1.0f, -1.0f, 0.923879504f, -0.923879504f, 0.707106769f, -0.707106769f, 0.382683426f, -0.382683426f };
static const __m512 _ZW8_c = { 1.0f, 1.0f, 0.881921291f, 0.881921291f, 0.555570245f, 0.555570245f, 0.0980171412f, 0.0980171412f, -0.382683426f, -0.382683426f, -0.773010433f, -0.773010433f, -0.980785251f, -0.980785251f, -0.956940353f, -0.956940353f };
static const __m512 _ZW8_s = { -0.0f, 0.0f, 0.471396744f, -0.471396744f, 0.831469595f, -0.831469595f, 0.99518472f, -0.99518472f, 0.923879504f, -0.923879504f, 0.634393275f, -0.634393275f, 0.195090324f, -0.195090324f, -0.290284663f, 0.290284663f };
static const __m512 _ZW9_c = { 1.0f, 1.0f, 0.831469595f, 0.831469595f, 0.382683426f, 0.382683426f, -0.195090324f, -0.195090324f, -0.707106769f, -0.707106769f, -0.980785251f, -0.980785251f, -0.923879504f, -0.923879504f, -0.555570245f, -0.555570245f };
static const __m512 _ZW9_s = { -0.0f, 0.0f, 0.555570245f, -0.555570245f, 0.923879504f, -0.923879504f, 0.980785251f, -0.980785251f, 0.707106769f, -0.707106769f, 0.195090324f, -0.195090324f, -0.382683426f, 0.382683426f, -0.831469595f, 0.831469595f };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix64_z_row8x8_fwd_avx512_f32(
    const float *            zin,
    const float *            zin_unused,
    float       *            zout,
    float       *            zout_unused,
    const float * tw_re, const float * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_re; (void)tw_im;
    (void)Ls; (void)OLs;
    for (size_t k = 0; k < count; ++k, zin += 2 * Gs, zout += 2 * OGs) {
    { /* N = 64 = 8 x 8, fused */
    const __m512 z0 = _mm512_loadu_ps(&zin[0]);
    const __m512 z4 = _mm512_loadu_ps(&zin[64]);
    const __m512 z8 = _mm512_sub_ps(z0, z4);
    const __m512 z9 = _mm512_add_ps(z0, z4);
    const __m512 z1 = _mm512_loadu_ps(&zin[16]);
    const __m512 z5 = _mm512_loadu_ps(&zin[80]);
    const __m512 z10 = _mm512_sub_ps(z1, z5);
    const __m512 z11 = _mm512_add_ps(z1, z5);
    const __m512 z2 = _mm512_loadu_ps(&zin[32]);
    const __m512 z6 = _mm512_loadu_ps(&zin[96]);
    const __m512 z12 = _mm512_sub_ps(z2, z6);
    const __m512 z13 = _mm512_add_ps(z2, z6);
    const __m512 z3 = _mm512_loadu_ps(&zin[48]);
    const __m512 z7 = _mm512_loadu_ps(&zin[112]);
    const __m512 z14 = _mm512_sub_ps(z3, z7);
    const __m512 z15 = _mm512_add_ps(z3, z7);
    const __m512 z16 = _mm512_sub_ps(z9, z13);
    const __m512 z17 = _mm512_add_ps(z9, z13);
    const __m512 z18 = _mm512_sub_ps(z11, z15);
    const __m512 z19 = _mm512_add_ps(z11, z15);
    const __m512 z20 = _mm512_sub_ps(z17, z19);
    const __m512 z21 = _mm512_add_ps(z17, z19);
    const __m512 z22 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z18, 0xB1), z16);
    const __m512 z23 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z18, 0xB1), z16);
    const __m512 z24 = _mm512_fmaddsub_ps(z10, _ZW1_c, _mm512_permute_ps(z10, 0xB1));
    const __m512 z25 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z14, 0xB1), z14);
    const __m512 z26 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z12, 0xB1), z8);
    const __m512 z27 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z12, 0xB1), z8);
    const __m512 z28 = _mm512_sub_ps(z24, z25);
    const __m512 z29 = _mm512_add_ps(z24, z25);
    const __m512 z30 = _mm512_fnmadd_ps(_ZW2_c, z29, z27);
    const __m512 z31 = _mm512_fmadd_ps(_ZW2_c, z29, z27);
    const __m512 z32 = _mm512_fnmadd_ps(_ZW3_s, _mm512_permute_ps(z28, 0xB1), z26);
    const __m512 z33 = _mm512_fmadd_ps(_ZW3_s, _mm512_permute_ps(z28, 0xB1), z26);
    const __m512 z34 = _mm512_fmadd_ps(_ZW4_s, _mm512_permute_ps(z31, 0xB1), z31);
    const __m512 z35 = _mm512_fmadd_ps(_ZW5_c, z23, _mm512_mul_ps(_ZW5_s, _mm512_permute_ps(z23, 0xB1)));
    const __m512 z36 = _mm512_fmadd_ps(_ZW6_c, z33, _mm512_mul_ps(_ZW6_s, _mm512_permute_ps(z33, 0xB1)));
    const __m512 z37 = _mm512_fmadd_ps(_ZW7_c, z20, _mm512_mul_ps(_ZW7_s, _mm512_permute_ps(z20, 0xB1)));
    const __m512 z38 = _mm512_fmadd_ps(_ZW8_c, z30, _mm512_mul_ps(_ZW8_s, _mm512_permute_ps(z30, 0xB1)));
    const __m512 z39 = _mm512_fmadd_ps(_ZW9_c, z22, _mm512_mul_ps(_ZW9_s, _mm512_permute_ps(z22, 0xB1)));
    const __m512 z40 = _mm512_fmadd_ps(_ZW10_c, z32, _mm512_mul_ps(_ZW10_s, _mm512_permute_ps(z32, 0xB1)));
    const __m512 z41 = _mm512_castpd_ps(_mm512_unpacklo_pd(_mm512_castps_pd(z21), _mm512_castps_pd(z34)));
    const __m512 z42 = _mm512_castpd_ps(_mm512_unpackhi_pd(_mm512_castps_pd(z21), _mm512_castps_pd(z34)));
    const __m512 z43 = _mm512_castpd_ps(_mm512_unpacklo_pd(_mm512_castps_pd(z35), _mm512_castps_pd(z36)));
    const __m512 z44 = _mm512_castpd_ps(_mm512_unpackhi_pd(_mm512_castps_pd(z35), _mm512_castps_pd(z36)));
    const __m512 z45 = _mm512_castpd_ps(_mm512_unpacklo_pd(_mm512_castps_pd(z37), _mm512_castps_pd(z38)));
    const __m512 z46 = _mm512_castpd_ps(_mm512_unpackhi_pd(_mm512_castps_pd(z37), _mm512_castps_pd(z38)));
    const __m512 z47 = _mm512_castpd_ps(_mm512_unpacklo_pd(_mm512_castps_pd(z39), _mm512_castps_pd(z40)));
    const __m512 z48 = _mm512_castpd_ps(_mm512_unpackhi_pd(_mm512_castps_pd(z39), _mm512_castps_pd(z40)));
    const __m512 z49 = _mm512_shuffle_f32x4(z41, z43, 0x88);
    const __m512 z50 = _mm512_shuffle_f32x4(z41, z43, 0xDD);
    const __m512 z51 = _mm512_shuffle_f32x4(z42, z44, 0x88);
    const __m512 z52 = _mm512_shuffle_f32x4(z42, z44, 0xDD);
    const __m512 z53 = _mm512_shuffle_f32x4(z45, z47, 0x88);
    const __m512 z54 = _mm512_shuffle_f32x4(z45, z47, 0xDD);
    const __m512 z55 = _mm512_shuffle_f32x4(z46, z48, 0x88);
    const __m512 z56 = _mm512_shuffle_f32x4(z46, z48, 0xDD);
    const __m512 z57 = _mm512_shuffle_f32x4(z49, z53, 0x88);
    const __m512 z58 = _mm512_shuffle_f32x4(z49, z53, 0xDD);
    const __m512 z59 = _mm512_shuffle_f32x4(z50, z54, 0x88);
    const __m512 z60 = _mm512_shuffle_f32x4(z50, z54, 0xDD);
    const __m512 z61 = _mm512_shuffle_f32x4(z51, z55, 0x88);
    const __m512 z62 = _mm512_shuffle_f32x4(z51, z55, 0xDD);
    const __m512 z63 = _mm512_shuffle_f32x4(z52, z56, 0x88);
    const __m512 z64 = _mm512_shuffle_f32x4(z52, z56, 0xDD);
    const __m512 z65 = _mm512_fnmadd_ps(_ZW11_c, z58, z57);
    const __m512 z66 = _mm512_fmadd_ps(_ZW11_c, z58, z57);
    const __m512 z67 = _mm512_fnmadd_ps(_ZW12_c, z62, z61);
    const __m512 z68 = _mm512_fmadd_ps(_ZW12_c, z62, z61);
    const __m512 z69 = _mm512_fnmadd_ps(_ZW13_c, z60, z59);
    const __m512 z70 = _mm512_fmadd_ps(_ZW13_c, z60, z59);
    const __m512 z71 = _mm512_fnmadd_ps(_ZW14_c, z64, z63);
    const __m512 z72 = _mm512_fmadd_ps(_ZW14_c, z64, z63);
    const __m512 z73 = _mm512_fnmadd_ps(_ZW15_c, z70, z66);
    const __m512 z74 = _mm512_fmadd_ps(_ZW15_c, z70, z66);
    const __m512 z75 = _mm512_fnmadd_ps(_ZW16_c, z72, z68);
    const __m512 z76 = _mm512_fmadd_ps(_ZW16_c, z72, z68);
    const __m512 z77 = _mm512_fnmadd_ps(_ZW17_c, z76, z74);
    _mm512_storeu_ps(&zout[64], z77);
    const __m512 z78 = _mm512_fmadd_ps(_ZW17_c, z76, z74);
    _mm512_storeu_ps(&zout[0], z78);
    const __m512 z79 = _mm512_fnmadd_ps(_ZW18_s, _mm512_permute_ps(z75, 0xB1), z73);
    _mm512_storeu_ps(&zout[96], z79);
    const __m512 z80 = _mm512_fmadd_ps(_ZW18_s, _mm512_permute_ps(z75, 0xB1), z73);
    _mm512_storeu_ps(&zout[32], z80);
    const __m512 z81 = _mm512_fmaddsub_ps(z67, _ZW1_c, _mm512_permute_ps(z67, 0xB1));
    const __m512 z82 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z71, 0xB1), z71);
    const __m512 z83 = _mm512_fnmadd_ps(_ZW19_s, _mm512_permute_ps(z69, 0xB1), z65);
    const __m512 z84 = _mm512_fmadd_ps(_ZW19_s, _mm512_permute_ps(z69, 0xB1), z65);
    const __m512 z85 = _mm512_fnmadd_ps(_ZW20_c, z82, z81);
    const __m512 z86 = _mm512_fmadd_ps(_ZW20_c, z82, z81);
    const __m512 z87 = _mm512_fnmadd_ps(_ZW21_c, z86, z84);
    _mm512_storeu_ps(&zout[80], z87);
    const __m512 z88 = _mm512_fmadd_ps(_ZW21_c, z86, z84);
    _mm512_storeu_ps(&zout[16], z88);
    const __m512 z89 = _mm512_fnmadd_ps(_ZW22_s, _mm512_permute_ps(z85, 0xB1), z83);
    _mm512_storeu_ps(&zout[112], z89);
    const __m512 z90 = _mm512_fmadd_ps(_ZW22_s, _mm512_permute_ps(z85, 0xB1), z83);
    _mm512_storeu_ps(&zout[48], z90);
    }
    }
}
