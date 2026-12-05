/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix2_z_mono1x2_bwd_avx512_f32 - the whole 2-point backward DFT in one call, in the lanes of
 * one 128-bit vector.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   One call is one transform of 2 single-precision complex points in natural order: zin is the
 *   input and zout the output, and no other argument is used. There are too few points for a
 *   transform across registers, so the stages run inside the vectors, through exchanges of halves
 *   and interleaves, and every sign and quarter turn is the constant of a fused multiply-add. All
 *   the loads come before the first store: zout may be zin. The backward DFT is not normalized.
 *
 * Figures, the whole transform
 *   register width         128 bits (xmm): 4 floats in a register, 32 registers
 *   arithmetic             1: 0 add/sub, 0 mul, 1 fused multiply-add, 0 sign flips
 *   shuffles               1
 *   loads / stores         1 / 1
 *   values alive at once   2 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 2 --cil-k1 --cil-chain 1:2 --cil-bwd --isa avx512_f32 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m128 _K2 = { 1.0f, 1.0f, -1.0f, -1.0f };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix2_z_mono1x2_bwd_avx512_f32(
    const float *            zin,
    const float *            zin_unused,
    float       *            zout,
    float       *            zout_unused,
    const float * tw_re, const float * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_re; (void)tw_im;
    (void)Ls; (void)Gs; (void)OLs; (void)OGs; (void)count;
    const __m128 x = _mm_loadu_ps(zin);              /* x0 x1 */
    const __m128 t = _mm_shuffle_ps(x, x, 0x4E);     /* x1 x0 */
    _mm_storeu_ps(zout, _mm_fmadd_ps(x, _K2, t));    /* x0 + x1, x0 - x1 */
}
