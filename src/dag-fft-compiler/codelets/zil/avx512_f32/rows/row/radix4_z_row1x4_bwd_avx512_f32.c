/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix4_z_row1x4_bwd_avx512_f32 - the 4-point backward DFT of every row of a plane, in the lanes
 * of two 128-bit vectors.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   One call transforms count rows of 4 single-precision complex points, each in natural order:
 *   row k is read from zin + 2 k Gs and stored to zout + 2 k OGs, so Gs and OGs are the pitches
 *   of the two planes in complex values. No other argument is used. The backward DFT is not
 *   normalized. There are too few points for a transform across registers, so the stages run
 *   inside the vectors, through exchanges of halves and interleaves, and every sign and quarter
 *   turn is the constant of a fused multiply-add. Two rows run together, one in each half of a
 *   vector, and an odd last row alone. The loads of a row come before its first store: zout may
 *   be zin, with the same pitch.
 *
 * Figures, the loop over the rows
 *   register width         256 bits (ymm): 8 floats in a register, 32 registers
 *   arithmetic             8: 4 add/sub, 0 mul, 4 fused multiply-add, 0 sign flips
 *   shuffles               7
 *   loads / stores         6 / 6
 *   other operations       2
 *   values alive at once   3 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   gen_radix.exe 4 --cil-k1 --cil-chain 1:4 --cil-rowloop --cil-bwd --isa avx512_f32 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m128 _K4 = { 1.0f, 1.0f, -1.0f, 1.0f };
static const __m256 _K4w = { 1.0f, 1.0f, -1.0f, 1.0f, 1.0f, 1.0f, -1.0f, 1.0f };   /* the same for two rows */

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix4_z_row1x4_bwd_avx512_f32(
    const float *            zin,
    const float *            zin_unused,
    float       *            zout,
    float       *            zout_unused,
    const float * tw_re, const float * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_re; (void)tw_im;
    (void)Ls; (void)OLs;
    for (; count >= 2; count -= 2, zin += 4 * Gs, zout += 4 * OGs) {
        const __m256 lo = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(zin)), _mm_loadu_ps(zin + 2 * Gs), 1);   /* x0 x1 of both rows */
        const __m256 hi = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(zin + 4)), _mm_loadu_ps(zin + 2 * Gs + 4), 1);   /* x2 x3 of both rows */
        const __m256 s = _mm256_add_ps(lo, hi);
        const __m256 d = _mm256_sub_ps(lo, hi);
        const __m256 p = _mm256_shuffle_ps(s, d, 0x44);   /* s0 d0 */
        const __m256 q = _mm256_shuffle_ps(s, d, 0xBE);   /* s1, d1 with re and im swapped */
        const __m256 y0 = _mm256_fmadd_ps(q, _K4w, p);
        const __m256 y1 = _mm256_fnmadd_ps(q, _K4w, p);
        _mm_storeu_ps(zout, _mm256_castps256_ps128(y0));
        _mm_storeu_ps(zout + 2 * OGs, _mm256_extractf128_ps(y0, 1));
        _mm_storeu_ps(zout + 4, _mm256_castps256_ps128(y1));
        _mm_storeu_ps(zout + 2 * OGs + 4, _mm256_extractf128_ps(y1, 1));
    }
    if (count) {
        const __m128 lo = _mm_loadu_ps(zin);             /* x0 x1 */
        const __m128 hi = _mm_loadu_ps(zin + 4);         /* x2 x3 */
        const __m128 s = _mm_add_ps(lo, hi);             /* s0 = x0 + x2, s1 = x1 + x3 */
        const __m128 d = _mm_sub_ps(lo, hi);             /* d0 = x0 - x2, d1 = x1 - x3 */
        const __m128 p = _mm_movelh_ps(s, d);            /* s0 d0 */
        const __m128 q = _mm_permute_ps(_mm_movehl_ps(d, s), 0xB4);   /* s1, d1 with re and im swapped */
        _mm_storeu_ps(zout, _mm_fmadd_ps(q, _K4, p));        /* X0 = s0 + s1, X1 */
        _mm_storeu_ps(zout + 4, _mm_fnmadd_ps(q, _K4, p));   /* X2 = s0 - s1, X3 */
    }
}
