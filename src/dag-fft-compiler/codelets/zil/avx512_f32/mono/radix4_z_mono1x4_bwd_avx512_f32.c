/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix4_z_mono1x4_bwd_avx512_f32 - the whole 4-point backward DFT in one call, in the lanes of
 * two 128-bit vectors.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   One call is one transform of 4 single-precision complex points in natural order: zin is the
 *   input and zout the output, and no other argument is used. There are too few points for a
 *   transform across registers, so the stages run inside the vectors, through exchanges of halves
 *   and interleaves, and every sign and quarter turn is the constant of a fused multiply-add. All
 *   the loads come before the first store: zout may be zin. The backward DFT is not normalized.
 *
 * Figures, the whole transform
 *   register width         128 bits (xmm): 4 floats in a register, 32 registers
 *   arithmetic             4: 2 add/sub, 0 mul, 2 fused multiply-add, 0 sign flips
 *   shuffles               1
 *   loads / stores         2 / 2
 *   other operations       2
 *   values alive at once   3 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 4 --cil-k1 --cil-chain 1:4 --cil-bwd --isa avx512_f32 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m128 _K4 = { 1.0f, 1.0f, -1.0f, 1.0f };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix4_z_mono1x4_bwd_avx512_f32(
    const float *            zin,
    const float *            zin_unused,
    float       *            zout,
    float       *            zout_unused,
    const float * tw_re, const float * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_re; (void)tw_im;
    (void)Ls; (void)Gs; (void)OLs; (void)OGs; (void)count;
    const __m128 lo = _mm_loadu_ps(zin);             /* x0 x1 */
    const __m128 hi = _mm_loadu_ps(zin + 4);         /* x2 x3 */
    const __m128 s = _mm_add_ps(lo, hi);             /* s0 = x0 + x2, s1 = x1 + x3 */
    const __m128 d = _mm_sub_ps(lo, hi);             /* d0 = x0 - x2, d1 = x1 - x3 */
    const __m128 p = _mm_movelh_ps(s, d);            /* s0 d0 */
    const __m128 q = _mm_permute_ps(_mm_movehl_ps(d, s), 0xB4);   /* s1, d1 with re and im swapped */
    _mm_storeu_ps(zout, _mm_fmadd_ps(q, _K4, p));        /* X0 = s0 + s1, X1 */
    _mm_storeu_ps(zout + 4, _mm_fnmadd_ps(q, _K4, p));   /* X2 = s0 - s1, X3 */
}
