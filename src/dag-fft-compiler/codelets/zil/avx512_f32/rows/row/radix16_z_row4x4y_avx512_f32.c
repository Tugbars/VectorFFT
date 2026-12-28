/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix16_z_row4x4y_fwd_avx512_f32 - the 16-point forward DFT of every row of a plane, as 4 x 4.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   One call transforms count rows of 16 single-precision complex points, each in natural order:
 *   row k is read from zin + 2 k Gs and stored to zout + 2 k OGs, so Gs and OGs are the pitches
 *   of the two planes in complex values. No other argument is used.
 *   Both passes are one straight-line body. Pass 1 takes, for each group of 4 columns, the DFT of
 *   4 points across the registers, multiplies each output by its twiddle, and transposes the
 *   registers. Pass 2 takes the DFT of 4 points across the rows, and stores. Every twiddle is a
 *   constant of the file. Every output depends on every input, so all the loads of a row come
 *   before the first store: zout may be zin, with the same pitch.
 *   The transforms inside it are built on pending scales: a constant twiddle leaves a real scale
 *   on its value, and the fused multiply-add of the next butterfly takes it in. For each size the
 *   construction with the fewest operations is taken: DFT_4 radix 4.
 *   This is the 256-bit kernel under the name of the 512-bit build: the same body, with 32
 *   registers to hold its values.
 *
 * Figures, one row, each statement once
 *   register width         256 bits (ymm): 8 floats in a register, 32 registers
 *   arithmetic             20: 7 add/sub, 1 mul, 12 fused multiply-add, 0 sign flips
 *   shuffles               15
 *   loads / stores         4 / 4
 *   values alive at once   6 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   gen_radix.exe 16 --cil-k1 --cil-chain 4:4 --cil-ymm --cil-rowloop --isa avx512_f32 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m256 _ZW0_c = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m256 _ZW0_s = { -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f };
static const __m256 _ZW1_c = { 0.0f, 0.0f, -0.414213568f, -0.414213568f, -1.0f, -1.0f, -2.41421366f, -2.41421366f };
static const __m256 _ZW1_s = { -0.0f, 0.0f, 0.414213568f, -0.414213568f, 1.0f, -1.0f, 2.41421366f, -2.41421366f };
static const __m256 _ZW2_c = { 1.0f, 1.0f, 0.707106769f, 0.707106769f, 0.0f, 0.0f, -0.707106769f, -0.707106769f };
static const __m256 _ZW2_s = { -0.0f, 0.0f, 0.707106769f, -0.707106769f, 1.0f, -1.0f, 0.707106769f, -0.707106769f };
static const __m256 _ZW3_c = { 0.0f, 0.0f, -2.41421366f, -2.41421366f, 1.0f, 1.0f, -0.414213568f, -0.414213568f };
static const __m256 _ZW3_s = { -0.0f, 0.0f, 2.41421366f, -2.41421366f, -1.0f, 1.0f, 0.414213568f, -0.414213568f };
static const __m256 _ZW4_c = { 1.0f, 1.0f, 0.707106769f, 0.707106769f, 1.0f, 1.0f, -0.707106769f, -0.707106769f };
static const __m256 _ZW4_s = { -1.0f, 1.0f, -0.707106769f, 0.707106769f, -1.0f, 1.0f, 0.707106769f, -0.707106769f };
static const __m256 _ZW5_c = { 1.0f, 1.0f, 0.414213568f, 0.414213568f, 1.0f, 1.0f, -2.41421366f, -2.41421366f };
static const __m256 _ZW5_s = { -1.0f, 1.0f, -0.414213568f, 0.414213568f, -1.0f, 1.0f, 2.41421366f, -2.41421366f };
static const __m256 _ZW6_c = { 1.0f, 1.0f, 0.923879504f, 0.923879504f, 1.0f, 1.0f, 0.382683426f, 0.382683426f };
static const __m256 _ZW6_s = { -1.0f, 1.0f, -0.923879504f, 0.923879504f, -1.0f, 1.0f, -0.382683426f, 0.382683426f };
static const __m256 _ZW7_c = { -1.0f, -1.0f, -0.923879504f, -0.923879504f, -1.0f, -1.0f, -0.382683426f, -0.382683426f };
static const __m256 _ZW7_s = { 1.0f, -1.0f, 0.923879504f, -0.923879504f, 1.0f, -1.0f, 0.382683426f, -0.382683426f };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix16_z_row4x4y_fwd_avx512_f32(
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
    { /* N = 16 = 4 x 4, fused */
    const __m256 z0 = _mm256_loadu_ps(&zin[0]);
    const __m256 z2 = _mm256_loadu_ps(&zin[16]);
    const __m256 z4 = _mm256_sub_ps(z0, z2);
    const __m256 z5 = _mm256_add_ps(z0, z2);
    const __m256 z1 = _mm256_loadu_ps(&zin[8]);
    const __m256 z3 = _mm256_loadu_ps(&zin[24]);
    const __m256 z6 = _mm256_sub_ps(z1, z3);
    const __m256 z7 = _mm256_add_ps(z1, z3);
    const __m256 z8 = _mm256_sub_ps(z5, z7);
    const __m256 z9 = _mm256_add_ps(z5, z7);
    const __m256 z10 = _mm256_addsub_ps(z4, _mm256_permute_ps(z6, 0xB1));
    const __m256 z11 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z6, 0xB1), z4);
    const __m256 z12 = _mm256_fmadd_ps(_ZW1_s, _mm256_permute_ps(z11, 0xB1), z11);
    const __m256 z13 = _mm256_fmadd_ps(_ZW2_c, z8, _mm256_mul_ps(_ZW2_s, _mm256_permute_ps(z8, 0xB1)));
    const __m256 z14 = _mm256_fmadd_ps(_ZW3_s, _mm256_permute_ps(z10, 0xB1), z10);
    const __m256 z15 = _mm256_castpd_ps(_mm256_unpacklo_pd(_mm256_castps_pd(z9), _mm256_castps_pd(z12)));
    const __m256 z16 = _mm256_castpd_ps(_mm256_unpackhi_pd(_mm256_castps_pd(z9), _mm256_castps_pd(z12)));
    const __m256 z17 = _mm256_castpd_ps(_mm256_unpacklo_pd(_mm256_castps_pd(z13), _mm256_castps_pd(z14)));
    const __m256 z18 = _mm256_castpd_ps(_mm256_unpackhi_pd(_mm256_castps_pd(z13), _mm256_castps_pd(z14)));
    const __m256 z19 = _mm256_permute2f128_ps(z16, z18, 0x31);
    const __m256 z20 = _mm256_permute2f128_ps(z15, z17, 0x31);
    const __m256 z21 = _mm256_permute2f128_ps(z16, z18, 0x20);
    const __m256 z22 = _mm256_permute2f128_ps(z15, z17, 0x20);
    const __m256 z23 = _mm256_fnmadd_ps(_ZW4_c, z20, z22);
    const __m256 z24 = _mm256_fmadd_ps(_ZW4_c, z20, z22);
    const __m256 z25 = _mm256_fnmadd_ps(_ZW5_c, z19, z21);
    const __m256 z26 = _mm256_fmadd_ps(_ZW5_c, z19, z21);
    const __m256 z27 = _mm256_fnmadd_ps(_ZW6_c, z26, z24);
    _mm256_storeu_ps(&zout[16], z27);
    const __m256 z28 = _mm256_fmadd_ps(_ZW6_c, z26, z24);
    _mm256_storeu_ps(&zout[0], z28);
    const __m256 z29 = _mm256_fnmadd_ps(_ZW7_s, _mm256_permute_ps(z25, 0xB1), z23);
    _mm256_storeu_ps(&zout[24], z29);
    const __m256 z30 = _mm256_fmadd_ps(_ZW7_s, _mm256_permute_ps(z25, 0xB1), z23);
    _mm256_storeu_ps(&zout[8], z30);
    }
    }
}
