/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix32_z_mono8x4y_fwd_avx512_f32 - the whole 32-point forward DFT in one call, as 8 x 4.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   One call is one transform of 32 single-precision complex points in natural order: zin is the
 *   input and zout the output, and no other argument is used.
 *   Both passes are one straight-line body. Pass 1 takes, for each group of 4 columns, the DFT of
 *   8 points across the registers, multiplies each output by its twiddle, and transposes the
 *   registers. Pass 2 takes the DFT of 4 points across the rows, and stores. Every twiddle is a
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
 *   arithmetic             52: 11 add/sub, 3 mul, 38 fused multiply-add, 0 sign flips
 *   shuffles               35
 *   loads / stores         8 / 8
 *   values alive at once   10 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 32 --cil-k1 --cil-chain 8:4 --cil-ymm --cil-port 50 --isa avx512_f32 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m256 _ZW0_c = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m256 _ZW0_s = { -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f };
static const __m256 _ZW1_c = { -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f };
static const __m256 _ZW1_s = { 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f };
static const __m256 _ZW10_c = { -1.0f, -1.0f, -0.980785251f, -0.980785251f, -0.923879504f, -0.923879504f, -1.0f, -1.0f };
static const __m256 _ZW10_s = { 1.0f, -1.0f, 0.980785251f, -0.980785251f, 0.923879504f, -0.923879504f, 1.0f, -1.0f };
static const __m256 _ZW11_c = { 1.0f, 1.0f, 0.707106769f, 0.707106769f, 0.0f, 0.0f, -0.707106769f, -0.707106769f };
static const __m256 _ZW11_s = { -0.0f, 0.0f, 0.707106769f, -0.707106769f, 1.0f, -1.0f, 0.707106769f, -0.707106769f };
static const __m256 _ZW12_c = { 0.0f, 0.0f, -1.49660575f, -1.49660575f, 2.41421366f, 2.41421366f, 0.198912367f, 0.198912367f };
static const __m256 _ZW12_s = { -0.0f, 0.0f, 1.49660575f, -1.49660575f, -2.41421366f, 2.41421366f, -0.198912367f, 0.198912367f };
static const __m256 _ZW13_c = { 0.0f, 0.0f, -2.41421366f, -2.41421366f, 1.0f, 1.0f, -0.414213568f, -0.414213568f };
static const __m256 _ZW13_s = { -0.0f, 0.0f, 2.41421366f, -2.41421366f, -1.0f, 1.0f, 0.414213568f, -0.414213568f };
static const __m256 _ZW14_c = { 1.0f, 1.0f, 0.195090324f, 0.195090324f, -0.923879504f, -0.923879504f, -0.555570245f, -0.555570245f };
static const __m256 _ZW14_s = { -0.0f, 0.0f, 0.980785251f, -0.980785251f, 0.382683426f, -0.382683426f, -0.831469595f, 0.831469595f };
static const __m256 _ZW15_c = { 1.0f, 1.0f, -0.382683426f, -0.382683426f, -0.707106769f, -0.707106769f, 1.0f, 1.0f };
static const __m256 _ZW15_s = { -1.0f, 1.0f, 0.382683426f, -0.382683426f, 0.707106769f, -0.707106769f, -1.0f, 1.0f };
static const __m256 _ZW16_c = { 1.0f, 1.0f, -1.76536691f, -1.76536691f, -2.41421366f, -2.41421366f, 1.0f, 1.0f };
static const __m256 _ZW16_s = { -1.0f, 1.0f, 1.76536691f, -1.76536691f, 2.41421366f, -2.41421366f, -1.0f, 1.0f };
static const __m256 _ZW17_c = { 1.0f, 1.0f, 0.555570245f, 0.555570245f, 0.382683426f, 0.382683426f, 1.0f, 1.0f };
static const __m256 _ZW17_s = { -1.0f, 1.0f, -0.555570245f, 0.555570245f, -0.382683426f, 0.382683426f, -1.0f, 1.0f };
static const __m256 _ZW18_c = { -1.0f, -1.0f, -0.555570245f, -0.555570245f, -0.382683426f, -0.382683426f, -1.0f, -1.0f };
static const __m256 _ZW18_s = { 1.0f, -1.0f, 0.555570245f, -0.555570245f, 0.382683426f, -0.382683426f, 1.0f, -1.0f };
static const __m256 _ZW2_c = { -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f };
static const __m256 _ZW2_s = { 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f };
static const __m256 _ZW3_c = { 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f };
static const __m256 _ZW3_s = { -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f };
static const __m256 _ZW4_c = { 0.0f, 0.0f, -0.198912367f, -0.198912367f, -0.414213568f, -0.414213568f, -0.668178618f, -0.668178618f };
static const __m256 _ZW4_s = { -0.0f, 0.0f, 0.198912367f, -0.198912367f, 0.414213568f, -0.414213568f, 0.668178618f, -0.668178618f };
static const __m256 _ZW5_c = { 0.0f, 0.0f, -0.414213568f, -0.414213568f, -1.0f, -1.0f, -2.41421366f, -2.41421366f };
static const __m256 _ZW5_s = { -0.0f, 0.0f, 0.414213568f, -0.414213568f, 1.0f, -1.0f, 2.41421366f, -2.41421366f };
static const __m256 _ZW6_c = { 1.0f, 1.0f, 0.831469595f, 0.831469595f, 0.382683426f, 0.382683426f, -0.195090324f, -0.195090324f };
static const __m256 _ZW6_s = { -0.0f, 0.0f, 0.555570245f, -0.555570245f, 0.923879504f, -0.923879504f, 0.980785251f, -0.980785251f };
static const __m256 _ZW7_c = { 1.0f, 1.0f, 0.923879504f, 0.923879504f, 0.707106769f, 0.707106769f, 1.0f, 1.0f };
static const __m256 _ZW7_s = { -1.0f, 1.0f, -0.923879504f, 0.923879504f, -0.707106769f, 0.707106769f, -1.0f, 1.0f };
static const __m256 _ZW8_c = { 1.0f, 1.0f, 0.847759068f, 0.847759068f, 0.414213568f, 0.414213568f, 1.0f, 1.0f };
static const __m256 _ZW8_s = { -1.0f, 1.0f, -0.847759068f, 0.847759068f, -0.414213568f, 0.414213568f, -1.0f, 1.0f };
static const __m256 _ZW9_c = { 1.0f, 1.0f, 0.980785251f, 0.980785251f, 0.923879504f, 0.923879504f, 1.0f, 1.0f };
static const __m256 _ZW9_s = { -1.0f, 1.0f, -0.980785251f, 0.980785251f, -0.923879504f, 0.923879504f, -1.0f, 1.0f };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix32_z_mono8x4y_fwd_avx512_f32(
    const float *            zin,
    const float *            zin_unused,
    float       *            zout,
    float       *            zout_unused,
    const float * tw_re, const float * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_re; (void)tw_im;
    (void)Ls; (void)Gs; (void)OLs; (void)OGs; (void)count;
    { /* N = 32 = 8 x 4, fused */
    const __m256 z0 = _mm256_loadu_ps(&zin[0]);
    const __m256 z4 = _mm256_loadu_ps(&zin[32]);
    const __m256 z8 = _mm256_fnmadd_ps(z4, _ZW0_c, z0);
    const __m256 z9 = _mm256_add_ps(z0, z4);
    const __m256 z1 = _mm256_loadu_ps(&zin[8]);
    const __m256 z5 = _mm256_loadu_ps(&zin[40]);
    const __m256 z10 = _mm256_fnmadd_ps(z5, _ZW0_c, z1);
    const __m256 z11 = _mm256_add_ps(z1, z5);
    const __m256 z2 = _mm256_loadu_ps(&zin[16]);
    const __m256 z6 = _mm256_loadu_ps(&zin[48]);
    const __m256 z12 = _mm256_fnmadd_ps(z6, _ZW0_c, z2);
    const __m256 z13 = _mm256_add_ps(z2, z6);
    const __m256 z3 = _mm256_loadu_ps(&zin[24]);
    const __m256 z7 = _mm256_loadu_ps(&zin[56]);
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
    const __m256 z36 = _mm256_fmadd_ps(_ZW6_c, z33, _mm256_mul_ps(_ZW6_s, _mm256_permute_ps(z33, 0xB1)));
    const __m256 z37 = _mm256_castpd_ps(_mm256_unpacklo_pd(_mm256_castps_pd(z21), _mm256_castps_pd(z34)));
    const __m256 z38 = _mm256_castpd_ps(_mm256_unpackhi_pd(_mm256_castps_pd(z21), _mm256_castps_pd(z34)));
    const __m256 z39 = _mm256_castpd_ps(_mm256_unpacklo_pd(_mm256_castps_pd(z35), _mm256_castps_pd(z36)));
    const __m256 z40 = _mm256_castpd_ps(_mm256_unpackhi_pd(_mm256_castps_pd(z35), _mm256_castps_pd(z36)));
    const __m256 z41 = _mm256_permute2f128_ps(z38, z40, 0x31);
    const __m256 z42 = _mm256_permute2f128_ps(z37, z39, 0x31);
    const __m256 z43 = _mm256_permute2f128_ps(z38, z40, 0x20);
    const __m256 z44 = _mm256_permute2f128_ps(z37, z39, 0x20);
    const __m256 z45 = _mm256_fnmadd_ps(_ZW7_c, z42, z44);
    const __m256 z46 = _mm256_fmadd_ps(_ZW7_c, z42, z44);
    const __m256 z47 = _mm256_fnmadd_ps(_ZW8_c, z41, z43);
    const __m256 z48 = _mm256_fmadd_ps(_ZW8_c, z41, z43);
    const __m256 z49 = _mm256_fnmadd_ps(_ZW9_c, z48, z46);
    _mm256_storeu_ps(&zout[32], z49);
    const __m256 z50 = _mm256_fmadd_ps(_ZW9_c, z48, z46);
    _mm256_storeu_ps(&zout[0], z50);
    const __m256 z51 = _mm256_fnmadd_ps(_ZW10_s, _mm256_permute_ps(z47, 0xB1), z45);
    _mm256_storeu_ps(&zout[48], z51);
    const __m256 z52 = _mm256_fmadd_ps(_ZW10_s, _mm256_permute_ps(z47, 0xB1), z45);
    _mm256_storeu_ps(&zout[16], z52);
    const __m256 z53 = _mm256_fmadd_ps(_ZW11_c, z20, _mm256_mul_ps(_ZW11_s, _mm256_permute_ps(z20, 0xB1)));
    const __m256 z54 = _mm256_fmadd_ps(_ZW12_s, _mm256_permute_ps(z30, 0xB1), z30);
    const __m256 z55 = _mm256_fmadd_ps(_ZW13_s, _mm256_permute_ps(z22, 0xB1), z22);
    const __m256 z56 = _mm256_fmadd_ps(_ZW14_c, z32, _mm256_mul_ps(_ZW14_s, _mm256_permute_ps(z32, 0xB1)));
    const __m256 z57 = _mm256_castpd_ps(_mm256_unpacklo_pd(_mm256_castps_pd(z53), _mm256_castps_pd(z54)));
    const __m256 z58 = _mm256_castpd_ps(_mm256_unpackhi_pd(_mm256_castps_pd(z53), _mm256_castps_pd(z54)));
    const __m256 z59 = _mm256_castpd_ps(_mm256_unpacklo_pd(_mm256_castps_pd(z55), _mm256_castps_pd(z56)));
    const __m256 z60 = _mm256_castpd_ps(_mm256_unpackhi_pd(_mm256_castps_pd(z55), _mm256_castps_pd(z56)));
    const __m256 z61 = _mm256_permute2f128_ps(z58, z60, 0x31);
    const __m256 z62 = _mm256_permute2f128_ps(z57, z59, 0x31);
    const __m256 z63 = _mm256_permute2f128_ps(z58, z60, 0x20);
    const __m256 z64 = _mm256_permute2f128_ps(z57, z59, 0x20);
    const __m256 z65 = _mm256_fnmadd_ps(_ZW15_c, z62, z64);
    const __m256 z66 = _mm256_fmadd_ps(_ZW15_c, z62, z64);
    const __m256 z67 = _mm256_fnmadd_ps(_ZW16_c, z61, z63);
    const __m256 z68 = _mm256_fmadd_ps(_ZW16_c, z61, z63);
    const __m256 z69 = _mm256_fnmadd_ps(_ZW17_c, z68, z66);
    _mm256_storeu_ps(&zout[40], z69);
    const __m256 z70 = _mm256_fmadd_ps(_ZW17_c, z68, z66);
    _mm256_storeu_ps(&zout[8], z70);
    const __m256 z71 = _mm256_fnmadd_ps(_ZW18_s, _mm256_permute_ps(z67, 0xB1), z65);
    _mm256_storeu_ps(&zout[56], z71);
    const __m256 z72 = _mm256_fmadd_ps(_ZW18_s, _mm256_permute_ps(z67, 0xB1), z65);
    _mm256_storeu_ps(&zout[24], z72);
    }
}
