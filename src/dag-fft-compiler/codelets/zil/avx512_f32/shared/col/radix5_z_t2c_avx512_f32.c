/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix5_z_t2c_fwd_avx512_f32 - one forward stage of radix 5, in place, with one twiddle for each
 * leg and group.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   One call is one stage, in place, over OGs groups that stand Gs apart. For group d the 5 legs
 *   start at zin + 2*(l*Ls + d*Gs), l = 0..4, and `count` is the number of adjacent columns of a
 *   group. The forward DFT of the legs is taken, and then output p, for p = 1..4, is multiplied
 *   by its twiddle. Output p goes to the place of leg p. A column chain of a 2D plan passes the
 *   digits of its stage as the groups, with Gs the distance between two rows; the flat chain
 *   passes its blocks.
 *   tw_re holds, for each group d and each leg 1..4, one record [c, s] of two floats: the twiddle
 *   c + i s, which the kernel broadcasts to all the columns. The caller builds the table. tw_im
 *   is not used.
 *   Any count of at least 1, for each group. The main loop takes 8 columns for each iteration;
 *   what it leaves: 1 to 7 columns in one masked 512-bit pass.
 *
 * Figures, one iteration of the main loop: 8 columns
 *   register width         512 bits (zmm): 16 floats in a register, 32 registers
 *   arithmetic             26: 6 add/sub, 4 mul, 14 fused multiply-add, 2 sign flips
 *   shuffles               6
 *   loads / stores         5 / 5, and 8 broadcasts of a scalar
 *   values alive at once   8 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   gen_radix.exe 5 --cil-t2c --isa avx512_f32 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m512 _M_IM = { 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f };  /* negate im lanes: x*(-i) */

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix5_z_t2c_fwd_avx512_f32(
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
        const __m512 z2 = _mm512_loadu_ps(&zin[2*((size_t)2*Ls + k)]);
        const __m512 z3 = _mm512_loadu_ps(&zin[2*((size_t)3*Ls + k)]);
        const __m512 z4 = _mm512_loadu_ps(&zin[2*((size_t)4*Ls + k)]);
        const __m512 z9 = _mm512_sub_ps(z2, z3);
        const __m512 z6 = _mm512_add_ps(z2, z3);
        const __m512 z10 = _mm512_xor_ps(_mm512_permute_ps(z9, 0xB1), _M_IM);
        const __m512 z5 = _mm512_add_ps(z1, z4);
        const __m512 z7 = _mm512_sub_ps(z1, z4);
        const __m512 z8 = _mm512_xor_ps(_mm512_permute_ps(z7, 0xB1), _M_IM);
        const __m512 z13 = _mm512_fmadd_ps(_mm512_set1_ps(0.309017003f), z5, z0);
        const __m512 z18 = _mm512_fnmadd_ps(_mm512_set1_ps(0.809017003f), z5, z0);
        const __m512 z14 = _mm512_fnmadd_ps(_mm512_set1_ps(0.809017003f), z6, z13);
        const __m512 z15 = _mm512_fmadd_ps(_mm512_set1_ps(0.618034005f), z10, z8);
        const __m512 z19 = _mm512_fmadd_ps(_mm512_set1_ps(0.309017003f), z6, z18);
        const __m512 z20 = _mm512_fnmadd_ps(_mm512_set1_ps(0.618034005f), z8, z10);
        const __m512 z11 = _mm512_add_ps(z0, z5);
        const __m512 z12 = _mm512_add_ps(z11, z6);
        const __m512 z16 = _mm512_fnmadd_ps(_mm512_set1_ps(0.95105654f), z15, z14);
        const __m512 z26 = _mm512_fmaddsub_ps(z16, _mm512_set1_ps(twp[6]), _mm512_mul_ps(_mm512_set1_ps(twp[7]), _mm512_permute_ps(z16, 0xB1)));
        const __m512 z17 = _mm512_fmadd_ps(_mm512_set1_ps(0.95105654f), z15, z14);
        const __m512 z23 = _mm512_fmaddsub_ps(z17, _mm512_set1_ps(twp[0]), _mm512_mul_ps(_mm512_set1_ps(twp[1]), _mm512_permute_ps(z17, 0xB1)));
        const __m512 z21 = _mm512_fmadd_ps(_mm512_set1_ps(0.95105654f), z20, z19);
        const __m512 z25 = _mm512_fmaddsub_ps(z21, _mm512_set1_ps(twp[4]), _mm512_mul_ps(_mm512_set1_ps(twp[5]), _mm512_permute_ps(z21, 0xB1)));
        const __m512 z22 = _mm512_fnmadd_ps(_mm512_set1_ps(0.95105654f), z20, z19);
        const __m512 z24 = _mm512_fmaddsub_ps(z22, _mm512_set1_ps(twp[2]), _mm512_mul_ps(_mm512_set1_ps(twp[3]), _mm512_permute_ps(z22, 0xB1)));
        _mm512_storeu_ps(&zout[2*((size_t)0*OLs + k)], z12);
        _mm512_storeu_ps(&zout[2*((size_t)1*OLs + k)], z23);
        _mm512_storeu_ps(&zout[2*((size_t)2*OLs + k)], z24);
        _mm512_storeu_ps(&zout[2*((size_t)3*OLs + k)], z25);
        _mm512_storeu_ps(&zout[2*((size_t)4*OLs + k)], z26);
    }
    if (k < count) {  /* FP32 tail: 1..7 leftover complex in ONE k-masked zmm pass */
        const __mmask16 _tm = (__mmask16)((1u << (2u * (unsigned)(count - k))) - 1u);
        const __m512 z0 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)0*Ls + k)]);
        const __m512 z1 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)1*Ls + k)]);
        const __m512 z2 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)2*Ls + k)]);
        const __m512 z3 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)3*Ls + k)]);
        const __m512 z4 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)4*Ls + k)]);
        const __m512 z9 = _mm512_sub_ps(z2, z3);
        const __m512 z6 = _mm512_add_ps(z2, z3);
        const __m512 z10 = _mm512_xor_ps(_mm512_permute_ps(z9, 0xB1), _M_IM);
        const __m512 z5 = _mm512_add_ps(z1, z4);
        const __m512 z7 = _mm512_sub_ps(z1, z4);
        const __m512 z8 = _mm512_xor_ps(_mm512_permute_ps(z7, 0xB1), _M_IM);
        const __m512 z13 = _mm512_fmadd_ps(_mm512_set1_ps(0.309017003f), z5, z0);
        const __m512 z18 = _mm512_fnmadd_ps(_mm512_set1_ps(0.809017003f), z5, z0);
        const __m512 z14 = _mm512_fnmadd_ps(_mm512_set1_ps(0.809017003f), z6, z13);
        const __m512 z15 = _mm512_fmadd_ps(_mm512_set1_ps(0.618034005f), z10, z8);
        const __m512 z19 = _mm512_fmadd_ps(_mm512_set1_ps(0.309017003f), z6, z18);
        const __m512 z20 = _mm512_fnmadd_ps(_mm512_set1_ps(0.618034005f), z8, z10);
        const __m512 z11 = _mm512_add_ps(z0, z5);
        const __m512 z12 = _mm512_add_ps(z11, z6);
        const __m512 z16 = _mm512_fnmadd_ps(_mm512_set1_ps(0.95105654f), z15, z14);
        const __m512 z26 = _mm512_fmaddsub_ps(z16, _mm512_set1_ps(twp[6]), _mm512_mul_ps(_mm512_set1_ps(twp[7]), _mm512_permute_ps(z16, 0xB1)));
        const __m512 z17 = _mm512_fmadd_ps(_mm512_set1_ps(0.95105654f), z15, z14);
        const __m512 z23 = _mm512_fmaddsub_ps(z17, _mm512_set1_ps(twp[0]), _mm512_mul_ps(_mm512_set1_ps(twp[1]), _mm512_permute_ps(z17, 0xB1)));
        const __m512 z21 = _mm512_fmadd_ps(_mm512_set1_ps(0.95105654f), z20, z19);
        const __m512 z25 = _mm512_fmaddsub_ps(z21, _mm512_set1_ps(twp[4]), _mm512_mul_ps(_mm512_set1_ps(twp[5]), _mm512_permute_ps(z21, 0xB1)));
        const __m512 z22 = _mm512_fnmadd_ps(_mm512_set1_ps(0.95105654f), z20, z19);
        const __m512 z24 = _mm512_fmaddsub_ps(z22, _mm512_set1_ps(twp[2]), _mm512_mul_ps(_mm512_set1_ps(twp[3]), _mm512_permute_ps(z22, 0xB1)));
        _mm512_mask_storeu_ps(&zout[2*((size_t)0*OLs + k)], _tm, z12);
        _mm512_mask_storeu_ps(&zout[2*((size_t)1*OLs + k)], _tm, z23);
        _mm512_mask_storeu_ps(&zout[2*((size_t)2*OLs + k)], _tm, z24);
        _mm512_mask_storeu_ps(&zout[2*((size_t)3*OLs + k)], _tm, z25);
        _mm512_mask_storeu_ps(&zout[2*((size_t)4*OLs + k)], _tm, z26);
    }
    twp += 8;
    zin += 2 * Gs;
    zout += 2 * Gs;
    }
}
