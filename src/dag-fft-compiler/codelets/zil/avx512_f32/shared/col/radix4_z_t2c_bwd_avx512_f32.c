/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix4_z_t2c_bwd_avx512_f32 - one backward stage of radix 4, in place, with one twiddle for
 * each leg and group.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   One call is one stage, in place, over OGs groups that stand Gs apart. For group d the 4 legs
 *   start at zin + 2*(l*Ls + d*Gs), l = 0..3, and `count` is the number of adjacent columns of a
 *   group. Leg l, for l = 1..3, is multiplied by its twiddle, and then the backward DFT of the
 *   legs is taken. Output p goes to the place of leg p. The backward DFT is not normalized. A
 *   column chain of a 2D plan passes the digits of its stage as the groups, with Gs the distance
 *   between two rows; the flat chain passes its blocks.
 *   tw_re holds, for each group d and each leg 1..3, one record [c, s] of two floats: the twiddle
 *   c + i s, which the kernel broadcasts to all the columns. The caller builds the table,
 *   conjugated, and runs the stages of a chain in reverse. tw_im is not used.
 *   Any count of at least 1, for each group. The main loop takes 8 columns for each iteration;
 *   what it leaves: 1 to 7 columns in one masked 512-bit pass.
 *
 * Figures, one iteration of the main loop: 8 columns
 *   register width         512 bits (zmm): 16 floats in a register, 32 registers
 *   arithmetic             14: 6 add/sub, 3 mul, 5 fused multiply-add, 0 sign flips
 *   shuffles               5
 *   loads / stores         4 / 4, and 6 broadcasts of a scalar
 *   values alive at once   5 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 4 --cil-t2c --cil-bwd --isa avx512_f32 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m512 _M_RE = { -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f };  /* negate re lanes: x*(+i) */
static const __m512 _ZW0_c = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW0_s = { -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix4_z_t2c_bwd_avx512_f32(
    const float *            zin,
    const float *            zin_unused,
    float       *            zout,
    float       *            zout_unused,
    const float * tw_re, const float * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im;
    const float *twp = tw_re;
    for (size_t d = 0; d < OGs; d++) {
    size_t k = 0;
    for (; k + 8 <= count; k += 8) {
        const __m512 z0 = _mm512_loadu_ps(&zin[2*((size_t)0*Ls + k)]);
        const __m512 z1 = _mm512_loadu_ps(&zin[2*((size_t)1*Ls + k)]);
        const __m512 z3 = _mm512_loadu_ps(&zin[2*((size_t)2*Ls + k)]);
        const __m512 z5 = _mm512_loadu_ps(&zin[2*((size_t)3*Ls + k)]);
        const __m512 z2 = _mm512_fmaddsub_ps(z1, _mm512_set1_ps(twp[0]), _mm512_mul_ps(_mm512_set1_ps(twp[1]), _mm512_permute_ps(z1, 0xB1)));
        const __m512 z4 = _mm512_fmaddsub_ps(z3, _mm512_set1_ps(twp[2]), _mm512_mul_ps(_mm512_set1_ps(twp[3]), _mm512_permute_ps(z3, 0xB1)));
        const __m512 z7 = _mm512_sub_ps(z0, z4);
        const __m512 z8 = _mm512_add_ps(z0, z4);
        const __m512 z6 = _mm512_fmaddsub_ps(z5, _mm512_set1_ps(twp[4]), _mm512_mul_ps(_mm512_set1_ps(twp[5]), _mm512_permute_ps(z5, 0xB1)));
        const __m512 z9 = _mm512_sub_ps(z2, z6);
        const __m512 z10 = _mm512_add_ps(z2, z6);
        const __m512 z11 = _mm512_sub_ps(z8, z10);
        const __m512 z12 = _mm512_add_ps(z8, z10);
        const __m512 z14 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z9, 0xB1), z7);
        const __m512 z15 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z9, 0xB1), z7);
        _mm512_storeu_ps(&zout[2*((size_t)0*OLs + k)], z12);
        _mm512_storeu_ps(&zout[2*((size_t)1*OLs + k)], z15);
        _mm512_storeu_ps(&zout[2*((size_t)2*OLs + k)], z11);
        _mm512_storeu_ps(&zout[2*((size_t)3*OLs + k)], z14);
    }
    if (k < count) {  /* FP32 tail: 1..7 leftover complex in ONE k-masked zmm pass */
        const __mmask16 _tm = (__mmask16)((1u << (2u * (unsigned)(count - k))) - 1u);
        const __m512 z0 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)0*Ls + k)]);
        const __m512 z1 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)1*Ls + k)]);
        const __m512 z3 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)2*Ls + k)]);
        const __m512 z5 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)3*Ls + k)]);
        const __m512 z2 = _mm512_fmaddsub_ps(z1, _mm512_set1_ps(twp[0]), _mm512_mul_ps(_mm512_set1_ps(twp[1]), _mm512_permute_ps(z1, 0xB1)));
        const __m512 z4 = _mm512_fmaddsub_ps(z3, _mm512_set1_ps(twp[2]), _mm512_mul_ps(_mm512_set1_ps(twp[3]), _mm512_permute_ps(z3, 0xB1)));
        const __m512 z7 = _mm512_sub_ps(z0, z4);
        const __m512 z8 = _mm512_add_ps(z0, z4);
        const __m512 z6 = _mm512_fmaddsub_ps(z5, _mm512_set1_ps(twp[4]), _mm512_mul_ps(_mm512_set1_ps(twp[5]), _mm512_permute_ps(z5, 0xB1)));
        const __m512 z9 = _mm512_sub_ps(z2, z6);
        const __m512 z10 = _mm512_add_ps(z2, z6);
        const __m512 z11 = _mm512_sub_ps(z8, z10);
        const __m512 z12 = _mm512_add_ps(z8, z10);
        const __m512 z14 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z9, 0xB1), z7);
        const __m512 z15 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z9, 0xB1), z7);
        _mm512_mask_storeu_ps(&zout[2*((size_t)0*OLs + k)], _tm, z12);
        _mm512_mask_storeu_ps(&zout[2*((size_t)1*OLs + k)], _tm, z15);
        _mm512_mask_storeu_ps(&zout[2*((size_t)2*OLs + k)], _tm, z11);
        _mm512_mask_storeu_ps(&zout[2*((size_t)3*OLs + k)], _tm, z14);
    }
    twp += 6;
    zin += 2 * Gs;
    zout += 2 * Gs;
    }
}
