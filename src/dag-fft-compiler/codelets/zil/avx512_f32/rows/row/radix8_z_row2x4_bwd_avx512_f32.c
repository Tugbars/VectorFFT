/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix8_z_row2x4_bwd_avx512_f32 - the 8-point backward DFT of every row of a plane, in the lanes
 * of two 256-bit vectors.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   One call transforms count rows of 8 single-precision complex points, each in natural order:
 *   row k is read from zin + 2 k Gs and stored to zout + 2 k OGs, so Gs and OGs are the pitches
 *   of the two planes in complex values. No other argument is used. The backward DFT is not
 *   normalized. There are too few points for a transform across registers, so the stages run
 *   inside the vectors, through exchanges of halves and interleaves, and every sign and quarter
 *   turn is the constant of a fused multiply-add. The loads of a row come before its first store:
 *   zout may be zin, with the same pitch.
 *
 * Figures, the loop over the rows
 *   register width         256 bits (ymm): 8 floats in a register, 32 registers
 *   arithmetic             8: 2 add/sub, 1 mul, 5 fused multiply-add, 0 sign flips
 *   shuffles               6
 *   loads / stores         2 / 2
 *   values alive at once   3 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   gen_radix.exe 8 --cil-k1 --cil-chain 2:4 --cil-rowloop --cil-bwd --isa avx512_f32 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m256 _W8_c = { 1.0f, 1.0f, 0.707106769f, 0.707106769f, 0.0f, 0.0f, -0.707106769f, -0.707106769f };   /* W_8^lane: [c c] per lane */
static const __m256 _W8_s = { -0.0f, 0.0f, -0.707106769f, 0.707106769f, -1.0f, 1.0f, -0.707106769f, 0.707106769f };   /* [-s s] per lane */
static const __m256 _KH = { 1.0f, 1.0f, 1.0f, 1.0f, -1.0f, -1.0f, -1.0f, -1.0f };   /* + on the low half, - on the high */
static const __m256 _KF = { 1.0f, 1.0f, 1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f };   /* the high half's quarter turn: its signs */

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix8_z_row2x4_bwd_avx512_f32(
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
        const __m256 x = _mm256_loadu_ps(zin);           /* x0 .. x3 */
        const __m256 y = _mm256_loadu_ps(zin + 8);       /* x4 .. x7 */
        const __m256 a = _mm256_add_ps(x, y);            /* a_j = x_j + x_j+4: X0 X2 X4 X6 = DFT_4(a) */
        const __m256 e = _mm256_sub_ps(x, y);
        const __m256 b = _mm256_fmadd_ps(e, _W8_c, _mm256_mul_ps(_mm256_permute_ps(e, 0xB1), _W8_s));   /* b_j = e_j W_8^j: X1 X3 X5 X7 = DFT_4(b) */
        const __m256 u0 = _mm256_castpd_ps(_mm256_unpacklo_pd(_mm256_castps_pd(a), _mm256_castps_pd(b)));   /* a0 b0 | a2 b2 */
        const __m256 u1 = _mm256_castpd_ps(_mm256_unpackhi_pd(_mm256_castps_pd(a), _mm256_castps_pd(b)));   /* a1 b1 | a3 b3 */
        const __m256 p = _mm256_fmadd_ps(u0, _KH, _mm256_permute2f128_ps(u0, u0, 0x01));   /* a0+a2 b0+b2 | a0-a2 b0-b2 */
        const __m256 g = _mm256_fmadd_ps(u1, _KH, _mm256_permute2f128_ps(u1, u1, 0x01));   /* a1+a3 b1+b3 | a1-a3 b1-b3 */
        const __m256 h = _mm256_permutevar_ps(g, _mm256_setr_epi32(0, 1, 2, 3, 1, 0, 3, 2));   /* the high half's re and im swapped */
        _mm256_storeu_ps(zout, _mm256_fmadd_ps(h, _KF, p));        /* X0 X1 X2 X3 */
        _mm256_storeu_ps(zout + 8, _mm256_fnmadd_ps(h, _KF, p));   /* X4 X5 X6 X7 */
    }
}
