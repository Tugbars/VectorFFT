/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix64_z_mono8x8y_fwd_avx512_f32 - the whole 64-point forward DFT in one call, as 8 x 8.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   One call is one transform of 64 single-precision complex points in natural order: zin is the
 *   input and zout the output, and no other argument is used.
 *   Both passes are one straight-line body. Pass 1 takes, for each group of 4 columns, the DFT of
 *   8 points across the registers, multiplies each output by its twiddle, and transposes the
 *   registers. Pass 2 takes the DFT of 8 points across the rows, and stores. Every twiddle is a
 *   constant of the file. Every output depends on every input, so all the loads come before the
 *   first store: zout may be zin.
 *   The transforms inside it are built on pending scales: a constant twiddle leaves a real scale
 *   on its value, and the fused multiply-add of the next butterfly takes it in. For each size the
 *   construction with the fewest operations is taken: DFT_4 radix 4, DFT_8 radix 4.
 *   This is the 256-bit kernel under the name of the 512-bit build: the same body, with 32
 *   registers to hold its values.
 *   --cil-port 50: that share, in percent, of the plain additions and subtractions of the data is
 *   written as fused multiply-adds by 1, which gives the same bits and runs on the multiplier
 *   ports.
 *
 * Figures, the whole transform, each statement once
 *   register width         256 bits (ymm): 8 floats in a register, 32 registers
 *   arithmetic             121: 24 add/sub, 3 mul, 94 fused multiply-add, 0 sign flips
 *   shuffles               78
 *   loads / stores         16 / 16
 *   values alive at once   18 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 64 --cil-k1 --cil-chain 8:8 --cil-ymm --cil-port 50 --isa avx512_f32 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m256 _ZW0_c = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m256 _ZW0_s = { -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f };
static const __m256 _ZW1_c = { -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f };
static const __m256 _ZW1_s = { 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f };
static const __m256 _ZW10_c = { 1.0f, 1.0f, 0.773010433f, 0.773010433f, 0.195090324f, 0.195090324f, -0.471396744f, -0.471396744f };
static const __m256 _ZW10_s = { -0.0f, 0.0f, 0.634393275f, -0.634393275f, 0.980785251f, -0.980785251f, 0.881921291f, -0.881921291f };
static const __m256 _ZW11_c = { -0.414213568f, -0.414213568f, -0.534511149f, -0.534511149f, -0.668178618f, -0.668178618f, -0.820678771f, -0.820678771f };
static const __m256 _ZW11_s = { 0.414213568f, -0.414213568f, 0.534511149f, -0.534511149f, 0.668178618f, -0.668178618f, 0.820678771f, -0.820678771f };
static const __m256 _ZW12_c = { -1.0f, -1.0f, -0.668178618f, -0.668178618f, -0.414213568f, -0.414213568f, -0.198912367f, -0.198912367f };
static const __m256 _ZW12_s = { 1.0f, -1.0f, 0.668178618f, -0.668178618f, 0.414213568f, -0.414213568f, 0.198912367f, -0.198912367f };
static const __m256 _ZW13_c = { -0.414213568f, -0.414213568f, -0.0984914005f, -0.0984914005f, 0.198912367f, 0.198912367f, 0.534511149f, 0.534511149f };
static const __m256 _ZW13_s = { 0.414213568f, -0.414213568f, 0.0984914005f, -0.0984914005f, -0.198912367f, 0.198912367f, -0.534511149f, 0.534511149f };
static const __m256 _ZW14_c = { -0.0f, -0.0f, 0.414213568f, 0.414213568f, 1.0f, 1.0f, 2.41421366f, 2.41421366f };
static const __m256 _ZW14_s = { 0.0f, -0.0f, -0.414213568f, 0.414213568f, -1.0f, 1.0f, -2.41421366f, 2.41421366f };
static const __m256 _ZW15_c = { 2.41421366f, 2.41421366f, 0.820678771f, 0.820678771f, 0.198912367f, 0.198912367f, -0.303346694f, -0.303346694f };
static const __m256 _ZW15_s = { -2.41421366f, 2.41421366f, -0.820678771f, 0.820678771f, -0.198912367f, 0.198912367f, 0.303346694f, -0.303346694f };
static const __m256 _ZW16_c = { 1.0f, 1.0f, 0.198912367f, 0.198912367f, -0.414213568f, -0.414213568f, -1.49660575f, -1.49660575f };
static const __m256 _ZW16_s = { -1.0f, 1.0f, -0.198912367f, 0.198912367f, 0.414213568f, -0.414213568f, 1.49660575f, -1.49660575f };
static const __m256 _ZW17_c = { 2.41421366f, 2.41421366f, -3.29655814f, -3.29655814f, -0.668178618f, -0.668178618f, 0.0984914005f, 0.0984914005f };
static const __m256 _ZW17_s = { -2.41421366f, 2.41421366f, 3.29655814f, -3.29655814f, 0.668178618f, -0.668178618f, -0.0984914005f, 0.0984914005f };
static const __m256 _ZW18_c = { 1.0f, 1.0f, 0.923879504f, 0.923879504f, -0.707106769f, -0.707106769f, -0.923879504f, -0.923879504f };
static const __m256 _ZW18_s = { -1.0f, 1.0f, -0.923879504f, 0.923879504f, 0.707106769f, -0.707106769f, 0.923879504f, -0.923879504f };
static const __m256 _ZW19_c = { 1.0f, 1.0f, 0.886188507f, 0.886188507f, -0.847759068f, -0.847759068f, -1.03996527f, -1.03996527f };
static const __m256 _ZW19_s = { -1.0f, 1.0f, -0.886188507f, 0.886188507f, 0.847759068f, -0.847759068f, 1.03996527f, -1.03996527f };
static const __m256 _ZW2_c = { -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f };
static const __m256 _ZW2_s = { 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f };
static const __m256 _ZW20_c = { 1.0f, 1.0f, 0.847759068f, 0.847759068f, -1.0f, -1.0f, -1.17958045f, -1.17958045f };
static const __m256 _ZW20_s = { -1.0f, 1.0f, -0.847759068f, 0.847759068f, 1.0f, -1.0f, 1.17958045f, -1.17958045f };
static const __m256 _ZW21_c = { 1.0f, 1.0f, 0.807793796f, 0.807793796f, -1.17958045f, -1.17958045f, -1.39018059f, -1.39018059f };
static const __m256 _ZW21_s = { -1.0f, 1.0f, -0.807793796f, 0.807793796f, 1.17958045f, -1.17958045f, 1.39018059f, -1.39018059f };
static const __m256 _ZW22_c = { 1.0f, 1.0f, 0.980785251f, 0.980785251f, 0.923879504f, 0.923879504f, 0.831469595f, 0.831469595f };
static const __m256 _ZW22_s = { -1.0f, 1.0f, -0.980785251f, 0.980785251f, -0.923879504f, 0.923879504f, -0.831469595f, 0.831469595f };
static const __m256 _ZW23_c = { 1.0f, 1.0f, 0.961570561f, 0.961570561f, 0.847759068f, 0.847759068f, 0.66293925f, 0.66293925f };
static const __m256 _ZW23_s = { -1.0f, 1.0f, -0.961570561f, 0.961570561f, -0.847759068f, 0.847759068f, -0.66293925f, 0.66293925f };
static const __m256 _ZW24_c = { 1.0f, 1.0f, 0.99518472f, 0.99518472f, 0.980785251f, 0.980785251f, 0.956940353f, 0.956940353f };
static const __m256 _ZW24_s = { -1.0f, 1.0f, -0.99518472f, 0.99518472f, -0.980785251f, 0.980785251f, -0.956940353f, 0.956940353f };
static const __m256 _ZW25_c = { -1.0f, -1.0f, -0.99518472f, -0.99518472f, -0.980785251f, -0.980785251f, -0.956940353f, -0.956940353f };
static const __m256 _ZW25_s = { 1.0f, -1.0f, 0.99518472f, -0.99518472f, 0.980785251f, -0.980785251f, 0.956940353f, -0.956940353f };
static const __m256 _ZW26_c = { -1.0f, -1.0f, -0.980785251f, -0.980785251f, -0.923879504f, -0.923879504f, -0.831469595f, -0.831469595f };
static const __m256 _ZW26_s = { 1.0f, -1.0f, 0.980785251f, -0.980785251f, 0.923879504f, -0.923879504f, 0.831469595f, -0.831469595f };
static const __m256 _ZW27_c = { 1.0f, 1.0f, 0.961570561f, 0.961570561f, 0.847759068f, 0.847759068f, 0.66293925f, 0.66293925f };
static const __m256 _ZW27_s = { -1.0f, 1.0f, -0.961570561f, 0.961570561f, -0.847759068f, 0.847759068f, -0.66293925f, 0.66293925f };
static const __m256 _ZW28_c = { -0.707106769f, -0.707106769f, -0.703701854f, -0.703701854f, -0.69351995f, -0.69351995f, -0.676658988f, -0.676658988f };
static const __m256 _ZW28_s = { 0.707106769f, -0.707106769f, 0.703701854f, -0.703701854f, 0.69351995f, -0.69351995f, 0.676658988f, -0.676658988f };
static const __m256 _ZW29_c = { 0.707106769f, 0.707106769f, 0.703701854f, 0.703701854f, 0.69351995f, 0.69351995f, 0.676658988f, 0.676658988f };
static const __m256 _ZW29_s = { -0.707106769f, 0.707106769f, -0.703701854f, 0.703701854f, -0.69351995f, 0.69351995f, -0.676658988f, 0.676658988f };
static const __m256 _ZW3_c = { 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f };
static const __m256 _ZW3_s = { -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f };
static const __m256 _ZW30_c = { -1.0f, -1.0f, -0.382683426f, -0.382683426f, -0.707106769f, -0.707106769f, -0.382683426f, -0.382683426f };
static const __m256 _ZW30_s = { 1.0f, -1.0f, 0.382683426f, -0.382683426f, 0.707106769f, -0.707106769f, 0.382683426f, -0.382683426f };
static const __m256 _ZW31_c = { -1.0f, -1.0f, -0.773010433f, -0.773010433f, -0.980785251f, -0.980785251f, 0.290284663f, 0.290284663f };
static const __m256 _ZW31_s = { 1.0f, -1.0f, 0.773010433f, -0.773010433f, 0.980785251f, -0.980785251f, -0.290284663f, 0.290284663f };
static const __m256 _ZW32_c = { -1.0f, -1.0f, -0.980785251f, -0.980785251f, -0.923879504f, -0.923879504f, 0.831469595f, 0.831469595f };
static const __m256 _ZW32_s = { 1.0f, -1.0f, 0.980785251f, -0.980785251f, 0.923879504f, -0.923879504f, -0.831469595f, 0.831469595f };
static const __m256 _ZW33_c = { -1.0f, -1.0f, -0.956940353f, -0.956940353f, -0.555570245f, -0.555570245f, 0.99518472f, 0.99518472f };
static const __m256 _ZW33_s = { 1.0f, -1.0f, 0.956940353f, -0.956940353f, 0.555570245f, -0.555570245f, -0.99518472f, 0.99518472f };
static const __m256 _ZW34_c = { 0.707106769f, 0.707106769f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m256 _ZW34_s = { -0.707106769f, 0.707106769f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f };
static const __m256 _ZW35_c = { 0.414213568f, 0.414213568f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m256 _ZW35_s = { -0.414213568f, 0.414213568f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f };
static const __m256 _ZW36_c = { 0.923879504f, 0.923879504f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m256 _ZW36_s = { -0.923879504f, 0.923879504f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f };
static const __m256 _ZW37_c = { -0.923879504f, -0.923879504f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f };
static const __m256 _ZW37_s = { 0.923879504f, -0.923879504f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f };
static const __m256 _ZW38_c = { -0.707106769f, -0.707106769f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f };
static const __m256 _ZW38_s = { 0.707106769f, -0.707106769f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f };
static const __m256 _ZW39_c = { 0.414213568f, 0.414213568f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m256 _ZW39_s = { -0.414213568f, 0.414213568f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f };
static const __m256 _ZW4_c = { 0.0f, 0.0f, -0.0984914005f, -0.0984914005f, -0.198912367f, -0.198912367f, -0.303346694f, -0.303346694f };
static const __m256 _ZW4_s = { -0.0f, 0.0f, 0.0984914005f, -0.0984914005f, 0.198912367f, -0.198912367f, 0.303346694f, -0.303346694f };
static const __m256 _ZW40_c = { -0.65328151f, -0.65328151f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f };
static const __m256 _ZW40_s = { 0.65328151f, -0.65328151f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f };
static const __m256 _ZW41_c = { 0.65328151f, 0.65328151f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f };
static const __m256 _ZW41_s = { -0.65328151f, 0.65328151f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f };
static const __m256 _ZW5_c = { 0.0f, 0.0f, -0.198912367f, -0.198912367f, -0.414213568f, -0.414213568f, -0.668178618f, -0.668178618f };
static const __m256 _ZW5_s = { -0.0f, 0.0f, 0.198912367f, -0.198912367f, 0.414213568f, -0.414213568f, 0.668178618f, -0.668178618f };
static const __m256 _ZW6_c = { 0.0f, 0.0f, -0.303346694f, -0.303346694f, -0.668178618f, -0.668178618f, -1.21850348f, -1.21850348f };
static const __m256 _ZW6_s = { -0.0f, 0.0f, 0.303346694f, -0.303346694f, 0.668178618f, -0.668178618f, 1.21850348f, -1.21850348f };
static const __m256 _ZW7_c = { 0.0f, 0.0f, -0.414213568f, -0.414213568f, -1.0f, -1.0f, -2.41421366f, -2.41421366f };
static const __m256 _ZW7_s = { -0.0f, 0.0f, 0.414213568f, -0.414213568f, 1.0f, -1.0f, 2.41421366f, -2.41421366f };
static const __m256 _ZW8_c = { 1.0f, 1.0f, 0.881921291f, 0.881921291f, 0.555570245f, 0.555570245f, 0.0980171412f, 0.0980171412f };
static const __m256 _ZW8_s = { -0.0f, 0.0f, 0.471396744f, -0.471396744f, 0.831469595f, -0.831469595f, 0.99518472f, -0.99518472f };
static const __m256 _ZW9_c = { 1.0f, 1.0f, 0.831469595f, 0.831469595f, 0.382683426f, 0.382683426f, -0.195090324f, -0.195090324f };
static const __m256 _ZW9_s = { -0.0f, 0.0f, 0.555570245f, -0.555570245f, 0.923879504f, -0.923879504f, 0.980785251f, -0.980785251f };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix64_z_mono8x8y_fwd_avx512_f32(
    const float *            zin,
    const float *            zin_unused,
    float       *            zout,
    float       *            zout_unused,
    const float * tw_re, const float * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_re; (void)tw_im;
    (void)Ls; (void)Gs; (void)OLs; (void)OGs; (void)count;
    { /* N = 64 = 8 x 8, fused */
    const __m256 z0 = _mm256_loadu_ps(&zin[0]);
    const __m256 z4 = _mm256_loadu_ps(&zin[64]);
    const __m256 z8 = _mm256_fnmadd_ps(z4, _ZW0_c, z0);
    const __m256 z9 = _mm256_add_ps(z0, z4);
    const __m256 z1 = _mm256_loadu_ps(&zin[16]);
    const __m256 z5 = _mm256_loadu_ps(&zin[80]);
    const __m256 z10 = _mm256_fnmadd_ps(z5, _ZW0_c, z1);
    const __m256 z11 = _mm256_add_ps(z1, z5);
    const __m256 z2 = _mm256_loadu_ps(&zin[32]);
    const __m256 z6 = _mm256_loadu_ps(&zin[96]);
    const __m256 z12 = _mm256_fnmadd_ps(z6, _ZW0_c, z2);
    const __m256 z13 = _mm256_add_ps(z2, z6);
    const __m256 z3 = _mm256_loadu_ps(&zin[48]);
    const __m256 z7 = _mm256_loadu_ps(&zin[112]);
    const __m256 z14 = _mm256_fnmadd_ps(z7, _ZW0_c, z3);
    const __m256 z15 = _mm256_add_ps(z3, z7);
    const __m256 z16 = _mm256_fnmadd_ps(z13, _ZW0_c, z9);
    const __m256 z17 = _mm256_add_ps(z9, z13);
    const __m256 z18 = _mm256_fnmadd_ps(z15, _ZW0_c, z11);
    const __m256 z19 = _mm256_add_ps(z11, z15);
    const __m256 z20 = _mm256_fnmadd_ps(z19, _ZW0_c, z17);
    const __m256 z21 = _mm256_add_ps(z17, z19);
    const __m256 z22 = _mm256_addsub_ps(z16, _mm256_permute_ps(z18, 0xB1));
    const __m256 z23 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z18, 0xB1), z16);
    const __m256 z24 = _mm256_fmaddsub_ps(z10, _ZW1_c, _mm256_permute_ps(z10, 0xB1));
    const __m256 z25 = _mm256_addsub_ps(z14, _mm256_permute_ps(z14, 0xB1));
    const __m256 z26 = _mm256_addsub_ps(z8, _mm256_permute_ps(z12, 0xB1));
    const __m256 z27 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z12, 0xB1), z8);
    const __m256 z28 = _mm256_fnmadd_ps(z25, _ZW0_c, z24);
    const __m256 z29 = _mm256_add_ps(z24, z25);
    const __m256 z30 = _mm256_fnmadd_ps(_ZW2_c, z29, z27);
    const __m256 z31 = _mm256_fmadd_ps(_ZW2_c, z29, z27);
    const __m256 z32 = _mm256_fnmadd_ps(_ZW3_s, _mm256_permute_ps(z28, 0xB1), z26);
    const __m256 z33 = _mm256_fmadd_ps(_ZW3_s, _mm256_permute_ps(z28, 0xB1), z26);
    const __m256 z34 = _mm256_fmadd_ps(_ZW4_s, _mm256_permute_ps(z31, 0xB1), z31);
    const __m256 z35 = _mm256_fmadd_ps(_ZW5_s, _mm256_permute_ps(z23, 0xB1), z23);
    const __m256 z36 = _mm256_fmadd_ps(_ZW6_s, _mm256_permute_ps(z33, 0xB1), z33);
    const __m256 z37 = _mm256_castpd_ps(_mm256_unpacklo_pd(_mm256_castps_pd(z21), _mm256_castps_pd(z34)));
    const __m256 z38 = _mm256_castpd_ps(_mm256_unpackhi_pd(_mm256_castps_pd(z21), _mm256_castps_pd(z34)));
    const __m256 z39 = _mm256_castpd_ps(_mm256_unpacklo_pd(_mm256_castps_pd(z35), _mm256_castps_pd(z36)));
    const __m256 z40 = _mm256_castpd_ps(_mm256_unpackhi_pd(_mm256_castps_pd(z35), _mm256_castps_pd(z36)));
    const __m256 z41 = _mm256_permute2f128_ps(z38, z40, 0x31);
    const __m256 z42 = _mm256_permute2f128_ps(z37, z39, 0x31);
    const __m256 z43 = _mm256_permute2f128_ps(z38, z40, 0x20);
    const __m256 z44 = _mm256_permute2f128_ps(z37, z39, 0x20);
    const __m256 z45 = _mm256_fmadd_ps(_ZW7_s, _mm256_permute_ps(z20, 0xB1), z20);
    const __m256 z46 = _mm256_fmadd_ps(_ZW8_c, z30, _mm256_mul_ps(_ZW8_s, _mm256_permute_ps(z30, 0xB1)));
    const __m256 z47 = _mm256_fmadd_ps(_ZW9_c, z22, _mm256_mul_ps(_ZW9_s, _mm256_permute_ps(z22, 0xB1)));
    const __m256 z48 = _mm256_fmadd_ps(_ZW10_c, z32, _mm256_mul_ps(_ZW10_s, _mm256_permute_ps(z32, 0xB1)));
    const __m256 z49 = _mm256_castpd_ps(_mm256_unpacklo_pd(_mm256_castps_pd(z45), _mm256_castps_pd(z46)));
    const __m256 z50 = _mm256_castpd_ps(_mm256_unpackhi_pd(_mm256_castps_pd(z45), _mm256_castps_pd(z46)));
    const __m256 z51 = _mm256_castpd_ps(_mm256_unpacklo_pd(_mm256_castps_pd(z47), _mm256_castps_pd(z48)));
    const __m256 z52 = _mm256_castpd_ps(_mm256_unpackhi_pd(_mm256_castps_pd(z47), _mm256_castps_pd(z48)));
    const __m256 z53 = _mm256_permute2f128_ps(z50, z52, 0x31);
    const __m256 z54 = _mm256_permute2f128_ps(z49, z51, 0x31);
    const __m256 z55 = _mm256_permute2f128_ps(z50, z52, 0x20);
    const __m256 z56 = _mm256_permute2f128_ps(z49, z51, 0x20);
    const __m256 z57 = _mm256_loadu_ps(&zin[8]);
    const __m256 z61 = _mm256_loadu_ps(&zin[72]);
    const __m256 z65 = _mm256_fnmadd_ps(z61, _ZW0_c, z57);
    const __m256 z66 = _mm256_add_ps(z57, z61);
    const __m256 z58 = _mm256_loadu_ps(&zin[24]);
    const __m256 z62 = _mm256_loadu_ps(&zin[88]);
    const __m256 z67 = _mm256_fnmadd_ps(z62, _ZW0_c, z58);
    const __m256 z68 = _mm256_add_ps(z58, z62);
    const __m256 z59 = _mm256_loadu_ps(&zin[40]);
    const __m256 z63 = _mm256_loadu_ps(&zin[104]);
    const __m256 z69 = _mm256_fnmadd_ps(z63, _ZW0_c, z59);
    const __m256 z70 = _mm256_add_ps(z59, z63);
    const __m256 z60 = _mm256_loadu_ps(&zin[56]);
    const __m256 z64 = _mm256_loadu_ps(&zin[120]);
    const __m256 z71 = _mm256_fnmadd_ps(z64, _ZW0_c, z60);
    const __m256 z72 = _mm256_add_ps(z60, z64);
    const __m256 z73 = _mm256_fnmadd_ps(z70, _ZW0_c, z66);
    const __m256 z74 = _mm256_add_ps(z66, z70);
    const __m256 z75 = _mm256_fnmadd_ps(z72, _ZW0_c, z68);
    const __m256 z76 = _mm256_add_ps(z68, z72);
    const __m256 z77 = _mm256_fnmadd_ps(z76, _ZW0_c, z74);
    const __m256 z78 = _mm256_add_ps(z74, z76);
    const __m256 z79 = _mm256_addsub_ps(z73, _mm256_permute_ps(z75, 0xB1));
    const __m256 z80 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z75, 0xB1), z73);
    const __m256 z81 = _mm256_fmaddsub_ps(z67, _ZW1_c, _mm256_permute_ps(z67, 0xB1));
    const __m256 z82 = _mm256_addsub_ps(z71, _mm256_permute_ps(z71, 0xB1));
    const __m256 z83 = _mm256_addsub_ps(z65, _mm256_permute_ps(z69, 0xB1));
    const __m256 z84 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z69, 0xB1), z65);
    const __m256 z85 = _mm256_fnmadd_ps(z82, _ZW0_c, z81);
    const __m256 z86 = _mm256_add_ps(z81, z82);
    const __m256 z87 = _mm256_fnmadd_ps(_ZW2_c, z86, z84);
    const __m256 z88 = _mm256_fmadd_ps(_ZW2_c, z86, z84);
    const __m256 z89 = _mm256_fnmadd_ps(_ZW3_s, _mm256_permute_ps(z85, 0xB1), z83);
    const __m256 z90 = _mm256_fmadd_ps(_ZW3_s, _mm256_permute_ps(z85, 0xB1), z83);
    const __m256 z91 = _mm256_fmadd_ps(_ZW11_s, _mm256_permute_ps(z88, 0xB1), z88);
    const __m256 z92 = _mm256_fmaddsub_ps(z80, _ZW12_c, _mm256_permute_ps(z80, 0xB1));
    const __m256 z93 = _mm256_fmaddsub_ps(z90, _ZW13_c, _mm256_permute_ps(z90, 0xB1));
    const __m256 z94 = _mm256_castpd_ps(_mm256_unpacklo_pd(_mm256_castps_pd(z78), _mm256_castps_pd(z91)));
    const __m256 z95 = _mm256_castpd_ps(_mm256_unpackhi_pd(_mm256_castps_pd(z78), _mm256_castps_pd(z91)));
    const __m256 z96 = _mm256_castpd_ps(_mm256_unpacklo_pd(_mm256_castps_pd(z92), _mm256_castps_pd(z93)));
    const __m256 z97 = _mm256_castpd_ps(_mm256_unpackhi_pd(_mm256_castps_pd(z92), _mm256_castps_pd(z93)));
    const __m256 z98 = _mm256_permute2f128_ps(z95, z97, 0x31);
    const __m256 z99 = _mm256_permute2f128_ps(z94, z96, 0x31);
    const __m256 z100 = _mm256_permute2f128_ps(z95, z97, 0x20);
    const __m256 z101 = _mm256_permute2f128_ps(z94, z96, 0x20);
    const __m256 z102 = _mm256_fmaddsub_ps(z77, _ZW14_c, _mm256_permute_ps(z77, 0xB1));
    const __m256 z103 = _mm256_fmadd_ps(_ZW15_s, _mm256_permute_ps(z87, 0xB1), z87);
    const __m256 z104 = _mm256_fmadd_ps(_ZW16_s, _mm256_permute_ps(z79, 0xB1), z79);
    const __m256 z105 = _mm256_fmaddsub_ps(z89, _ZW17_c, _mm256_permute_ps(z89, 0xB1));
    const __m256 z106 = _mm256_castpd_ps(_mm256_unpacklo_pd(_mm256_castps_pd(z102), _mm256_castps_pd(z103)));
    const __m256 z107 = _mm256_castpd_ps(_mm256_unpackhi_pd(_mm256_castps_pd(z102), _mm256_castps_pd(z103)));
    const __m256 z108 = _mm256_castpd_ps(_mm256_unpacklo_pd(_mm256_castps_pd(z104), _mm256_castps_pd(z105)));
    const __m256 z109 = _mm256_castpd_ps(_mm256_unpackhi_pd(_mm256_castps_pd(z104), _mm256_castps_pd(z105)));
    const __m256 z110 = _mm256_permute2f128_ps(z107, z109, 0x31);
    const __m256 z111 = _mm256_permute2f128_ps(z106, z108, 0x31);
    const __m256 z112 = _mm256_permute2f128_ps(z107, z109, 0x20);
    const __m256 z113 = _mm256_permute2f128_ps(z106, z108, 0x20);
    const __m256 z114 = _mm256_fnmadd_ps(_ZW18_c, z101, z44);
    const __m256 z115 = _mm256_fmadd_ps(_ZW18_c, z101, z44);
    const __m256 z116 = _mm256_fnmadd_ps(_ZW19_c, z100, z43);
    const __m256 z117 = _mm256_fmadd_ps(_ZW19_c, z100, z43);
    const __m256 z118 = _mm256_fnmadd_ps(_ZW20_c, z99, z42);
    const __m256 z119 = _mm256_fmadd_ps(_ZW20_c, z99, z42);
    const __m256 z120 = _mm256_fnmadd_ps(_ZW21_c, z98, z41);
    const __m256 z121 = _mm256_fmadd_ps(_ZW21_c, z98, z41);
    const __m256 z122 = _mm256_fnmadd_ps(_ZW22_c, z119, z115);
    const __m256 z123 = _mm256_fmadd_ps(_ZW22_c, z119, z115);
    const __m256 z124 = _mm256_fnmadd_ps(_ZW23_c, z121, z117);
    const __m256 z125 = _mm256_fmadd_ps(_ZW23_c, z121, z117);
    const __m256 z126 = _mm256_fnmadd_ps(_ZW24_c, z125, z123);
    _mm256_storeu_ps(&zout[64], z126);
    const __m256 z127 = _mm256_fmadd_ps(_ZW24_c, z125, z123);
    _mm256_storeu_ps(&zout[0], z127);
    const __m256 z128 = _mm256_fnmadd_ps(_ZW25_s, _mm256_permute_ps(z124, 0xB1), z122);
    _mm256_storeu_ps(&zout[96], z128);
    const __m256 z129 = _mm256_fmadd_ps(_ZW25_s, _mm256_permute_ps(z124, 0xB1), z122);
    _mm256_storeu_ps(&zout[32], z129);
    const __m256 z130 = _mm256_fmaddsub_ps(z116, _ZW1_c, _mm256_permute_ps(z116, 0xB1));
    const __m256 z131 = _mm256_addsub_ps(z120, _mm256_permute_ps(z120, 0xB1));
    const __m256 z132 = _mm256_fnmadd_ps(_ZW26_s, _mm256_permute_ps(z118, 0xB1), z114);
    const __m256 z133 = _mm256_fmadd_ps(_ZW26_s, _mm256_permute_ps(z118, 0xB1), z114);
    const __m256 z134 = _mm256_fnmadd_ps(_ZW27_c, z131, z130);
    const __m256 z135 = _mm256_fmadd_ps(_ZW27_c, z131, z130);
    const __m256 z136 = _mm256_fnmadd_ps(_ZW28_c, z135, z133);
    _mm256_storeu_ps(&zout[80], z136);
    const __m256 z137 = _mm256_fmadd_ps(_ZW28_c, z135, z133);
    _mm256_storeu_ps(&zout[16], z137);
    const __m256 z138 = _mm256_fnmadd_ps(_ZW29_s, _mm256_permute_ps(z134, 0xB1), z132);
    _mm256_storeu_ps(&zout[112], z138);
    const __m256 z139 = _mm256_fmadd_ps(_ZW29_s, _mm256_permute_ps(z134, 0xB1), z132);
    _mm256_storeu_ps(&zout[48], z139);
    const __m256 z140 = _mm256_fnmadd_ps(_ZW30_c, z113, z56);
    const __m256 z141 = _mm256_fmadd_ps(_ZW30_c, z113, z56);
    const __m256 z142 = _mm256_fnmadd_ps(_ZW31_c, z112, z55);
    const __m256 z143 = _mm256_fmadd_ps(_ZW31_c, z112, z55);
    const __m256 z144 = _mm256_fnmadd_ps(_ZW32_c, z111, z54);
    const __m256 z145 = _mm256_fmadd_ps(_ZW32_c, z111, z54);
    const __m256 z146 = _mm256_fnmadd_ps(_ZW33_c, z110, z53);
    const __m256 z147 = _mm256_fmadd_ps(_ZW33_c, z110, z53);
    const __m256 z148 = _mm256_fnmadd_ps(_ZW34_c, z145, z141);
    const __m256 z149 = _mm256_fmadd_ps(_ZW34_c, z145, z141);
    const __m256 z150 = _mm256_fnmadd_ps(_ZW35_c, z147, z143);
    const __m256 z151 = _mm256_fmadd_ps(_ZW35_c, z147, z143);
    const __m256 z152 = _mm256_fnmadd_ps(_ZW36_c, z151, z149);
    _mm256_storeu_ps(&zout[72], z152);
    const __m256 z153 = _mm256_fmadd_ps(_ZW36_c, z151, z149);
    _mm256_storeu_ps(&zout[8], z153);
    const __m256 z154 = _mm256_fnmadd_ps(_ZW37_s, _mm256_permute_ps(z150, 0xB1), z148);
    _mm256_storeu_ps(&zout[104], z154);
    const __m256 z155 = _mm256_fmadd_ps(_ZW37_s, _mm256_permute_ps(z150, 0xB1), z148);
    _mm256_storeu_ps(&zout[40], z155);
    const __m256 z156 = _mm256_fmaddsub_ps(z142, _ZW1_c, _mm256_permute_ps(z142, 0xB1));
    const __m256 z157 = _mm256_addsub_ps(z146, _mm256_permute_ps(z146, 0xB1));
    const __m256 z158 = _mm256_fnmadd_ps(_ZW38_s, _mm256_permute_ps(z144, 0xB1), z140);
    const __m256 z159 = _mm256_fmadd_ps(_ZW38_s, _mm256_permute_ps(z144, 0xB1), z140);
    const __m256 z160 = _mm256_fnmadd_ps(_ZW39_c, z157, z156);
    const __m256 z161 = _mm256_fmadd_ps(_ZW39_c, z157, z156);
    const __m256 z162 = _mm256_fnmadd_ps(_ZW40_c, z161, z159);
    _mm256_storeu_ps(&zout[88], z162);
    const __m256 z163 = _mm256_fmadd_ps(_ZW40_c, z161, z159);
    _mm256_storeu_ps(&zout[24], z163);
    const __m256 z164 = _mm256_fnmadd_ps(_ZW41_s, _mm256_permute_ps(z160, 0xB1), z158);
    _mm256_storeu_ps(&zout[120], z164);
    const __m256 z165 = _mm256_fmadd_ps(_ZW41_s, _mm256_permute_ps(z160, 0xB1), z158);
    _mm256_storeu_ps(&zout[56], z165);
    }
}
