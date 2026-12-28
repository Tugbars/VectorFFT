/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix2_z_row1x2_bwd_avx512_f32 - the 2-point backward DFT of every row of a plane, in the lanes
 * of one 128-bit vector.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   One call transforms count rows of 2 single-precision complex points, each in natural order:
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
 *   arithmetic             2: 0 add/sub, 0 mul, 2 fused multiply-add, 0 sign flips
 *   shuffles               4
 *   loads / stores         3 / 3
 *   values alive at once   2 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   gen_radix.exe 2 --cil-k1 --cil-chain 1:2 --cil-rowloop --cil-bwd --isa avx512_f32 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m128 _K2 = { 1.0f, 1.0f, -1.0f, -1.0f };
static const __m256 _K2w = { 1.0f, 1.0f, -1.0f, -1.0f, 1.0f, 1.0f, -1.0f, -1.0f };   /* the same for two rows */

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix2_z_row1x2_bwd_avx512_f32(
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
        const __m256 x = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(zin)), _mm_loadu_ps(zin + 2 * Gs), 1);   /* x0 x1 of both rows */
        const __m256 t = _mm256_shuffle_ps(x, x, 0x4E);
        const __m256 y = _mm256_fmadd_ps(x, _K2w, t);
        _mm_storeu_ps(zout, _mm256_castps256_ps128(y));
        _mm_storeu_ps(zout + 2 * OGs, _mm256_extractf128_ps(y, 1));
    }
    if (count) {
        const __m128 x = _mm_loadu_ps(zin);              /* x0 x1 */
        const __m128 t = _mm_shuffle_ps(x, x, 0x4E);     /* x1 x0 */
        _mm_storeu_ps(zout, _mm_fmadd_ps(x, _K2, t));    /* x0 + x1, x0 - x1 */
    }
}
