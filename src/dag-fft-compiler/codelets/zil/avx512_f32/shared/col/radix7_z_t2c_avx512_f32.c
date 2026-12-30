/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix7_z_t2c_fwd_avx512_f32 - one forward stage of radix 7, in place, with one twiddle for each
 * leg and group.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   One call is one stage, in place, over OGs groups that stand Gs apart. For group d the 7 legs
 *   start at zin + 2*(l*Ls + d*Gs), l = 0..6, and `count` is the number of adjacent columns of a
 *   group. The forward DFT of the legs is taken, and then output p, for p = 1..6, is multiplied
 *   by its twiddle. Output p goes to the place of leg p. A column chain of a 2D plan passes the
 *   digits of its stage as the groups, with Gs the distance between two rows; the flat chain
 *   passes its blocks.
 *   tw_re holds, for each group d and each leg 1..6, one record [c, s] of two floats: the twiddle
 *   c + i s, which the kernel broadcasts to all the columns. The caller builds the table. tw_im
 *   is not used.
 *   Any count of at least 1, for each group. The main loop takes 8 columns for each iteration;
 *   what it leaves: 1 to 7 columns in one masked 512-bit pass.
 *
 * Figures, one iteration of the main loop: 8 columns
 *   register width         512 bits (zmm): 16 floats in a register, 32 registers
 *   arithmetic             45: 9 add/sub, 6 mul, 27 fused multiply-add, 3 sign flips
 *   shuffles               9
 *   loads / stores         7 / 7, and 12 broadcasts of a scalar
 *   values alive at once   12 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   gen_radix.exe 7 --cil-t2c --isa avx512_f32 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m512 _M_IM = { 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f };  /* negate im lanes: x*(-i) */

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix7_z_t2c_fwd_avx512_f32(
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
        const __m512 z5 = _mm512_loadu_ps(&zin[2*((size_t)5*Ls + k)]);
        const __m512 z6 = _mm512_loadu_ps(&zin[2*((size_t)6*Ls + k)]);
        const __m512 z14 = _mm512_sub_ps(z3, z4);
        const __m512 z15 = _mm512_xor_ps(_mm512_permute_ps(z14, 0xB1), _M_IM);
        const __m512 z9 = _mm512_add_ps(z3, z4);
        const __m512 z12 = _mm512_sub_ps(z2, z5);
        const __m512 z8 = _mm512_add_ps(z2, z5);
        const __m512 z13 = _mm512_xor_ps(_mm512_permute_ps(z12, 0xB1), _M_IM);
        const __m512 z7 = _mm512_add_ps(z1, z6);
        const __m512 z10 = _mm512_sub_ps(z1, z6);
        const __m512 z11 = _mm512_xor_ps(_mm512_permute_ps(z10, 0xB1), _M_IM);
        const __m512 z19 = _mm512_fmadd_ps(_mm512_set1_ps(0.623489797f), z7, z0);
        const __m512 z26 = _mm512_fnmadd_ps(_mm512_set1_ps(0.222520933f), z7, z0);
        const __m512 z33 = _mm512_fnmadd_ps(_mm512_set1_ps(0.90096885f), z7, z0);
        const __m512 z20 = _mm512_fnmadd_ps(_mm512_set1_ps(0.222520933f), z8, z19);
        const __m512 z22 = _mm512_fmadd_ps(_mm512_set1_ps(0.801937759f), z11, z13);
        const __m512 z27 = _mm512_fnmadd_ps(_mm512_set1_ps(0.90096885f), z8, z26);
        const __m512 z29 = _mm512_fnmadd_ps(_mm512_set1_ps(0.445041865f), z13, z11);
        const __m512 z34 = _mm512_fmadd_ps(_mm512_set1_ps(0.623489797f), z8, z33);
        const __m512 z36 = _mm512_fmadd_ps(_mm512_set1_ps(0.445041865f), z11, z15);
        const __m512 z16 = _mm512_add_ps(z0, z7);
        const __m512 z21 = _mm512_fnmadd_ps(_mm512_set1_ps(0.90096885f), z9, z20);
        const __m512 z23 = _mm512_fmadd_ps(_mm512_set1_ps(0.445041865f), z15, z22);
        const __m512 z28 = _mm512_fmadd_ps(_mm512_set1_ps(0.623489797f), z9, z27);
        const __m512 z30 = _mm512_fnmadd_ps(_mm512_set1_ps(0.801937759f), z15, z29);
        const __m512 z35 = _mm512_fnmadd_ps(_mm512_set1_ps(0.222520933f), z9, z34);
        const __m512 z37 = _mm512_fnmadd_ps(_mm512_set1_ps(0.801937759f), z13, z36);
        const __m512 z17 = _mm512_add_ps(z16, z8);
        const __m512 z18 = _mm512_add_ps(z17, z9);
        const __m512 z24 = _mm512_fnmadd_ps(_mm512_set1_ps(0.974927902f), z23, z21);
        const __m512 z45 = _mm512_fmaddsub_ps(z24, _mm512_set1_ps(twp[10]), _mm512_mul_ps(_mm512_set1_ps(twp[11]), _mm512_permute_ps(z24, 0xB1)));
        const __m512 z25 = _mm512_fmadd_ps(_mm512_set1_ps(0.974927902f), z23, z21);
        const __m512 z40 = _mm512_fmaddsub_ps(z25, _mm512_set1_ps(twp[0]), _mm512_mul_ps(_mm512_set1_ps(twp[1]), _mm512_permute_ps(z25, 0xB1)));
        const __m512 z31 = _mm512_fnmadd_ps(_mm512_set1_ps(0.974927902f), z30, z28);
        const __m512 z44 = _mm512_fmaddsub_ps(z31, _mm512_set1_ps(twp[8]), _mm512_mul_ps(_mm512_set1_ps(twp[9]), _mm512_permute_ps(z31, 0xB1)));
        const __m512 z32 = _mm512_fmadd_ps(_mm512_set1_ps(0.974927902f), z30, z28);
        const __m512 z41 = _mm512_fmaddsub_ps(z32, _mm512_set1_ps(twp[2]), _mm512_mul_ps(_mm512_set1_ps(twp[3]), _mm512_permute_ps(z32, 0xB1)));
        const __m512 z38 = _mm512_fnmadd_ps(_mm512_set1_ps(0.974927902f), z37, z35);
        const __m512 z43 = _mm512_fmaddsub_ps(z38, _mm512_set1_ps(twp[6]), _mm512_mul_ps(_mm512_set1_ps(twp[7]), _mm512_permute_ps(z38, 0xB1)));
        const __m512 z39 = _mm512_fmadd_ps(_mm512_set1_ps(0.974927902f), z37, z35);
        const __m512 z42 = _mm512_fmaddsub_ps(z39, _mm512_set1_ps(twp[4]), _mm512_mul_ps(_mm512_set1_ps(twp[5]), _mm512_permute_ps(z39, 0xB1)));
        _mm512_storeu_ps(&zout[2*((size_t)0*OLs + k)], z18);
        _mm512_storeu_ps(&zout[2*((size_t)1*OLs + k)], z40);
        _mm512_storeu_ps(&zout[2*((size_t)2*OLs + k)], z41);
        _mm512_storeu_ps(&zout[2*((size_t)3*OLs + k)], z42);
        _mm512_storeu_ps(&zout[2*((size_t)4*OLs + k)], z43);
        _mm512_storeu_ps(&zout[2*((size_t)5*OLs + k)], z44);
        _mm512_storeu_ps(&zout[2*((size_t)6*OLs + k)], z45);
    }
    if (k < count) {  /* FP32 tail: 1..7 leftover complex in ONE k-masked zmm pass */
        const __mmask16 _tm = (__mmask16)((1u << (2u * (unsigned)(count - k))) - 1u);
        const __m512 z0 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)0*Ls + k)]);
        const __m512 z1 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)1*Ls + k)]);
        const __m512 z2 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)2*Ls + k)]);
        const __m512 z3 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)3*Ls + k)]);
        const __m512 z4 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)4*Ls + k)]);
        const __m512 z5 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)5*Ls + k)]);
        const __m512 z6 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)6*Ls + k)]);
        const __m512 z14 = _mm512_sub_ps(z3, z4);
        const __m512 z15 = _mm512_xor_ps(_mm512_permute_ps(z14, 0xB1), _M_IM);
        const __m512 z9 = _mm512_add_ps(z3, z4);
        const __m512 z12 = _mm512_sub_ps(z2, z5);
        const __m512 z8 = _mm512_add_ps(z2, z5);
        const __m512 z13 = _mm512_xor_ps(_mm512_permute_ps(z12, 0xB1), _M_IM);
        const __m512 z7 = _mm512_add_ps(z1, z6);
        const __m512 z10 = _mm512_sub_ps(z1, z6);
        const __m512 z11 = _mm512_xor_ps(_mm512_permute_ps(z10, 0xB1), _M_IM);
        const __m512 z19 = _mm512_fmadd_ps(_mm512_set1_ps(0.623489797f), z7, z0);
        const __m512 z26 = _mm512_fnmadd_ps(_mm512_set1_ps(0.222520933f), z7, z0);
        const __m512 z33 = _mm512_fnmadd_ps(_mm512_set1_ps(0.90096885f), z7, z0);
        const __m512 z20 = _mm512_fnmadd_ps(_mm512_set1_ps(0.222520933f), z8, z19);
        const __m512 z22 = _mm512_fmadd_ps(_mm512_set1_ps(0.801937759f), z11, z13);
        const __m512 z27 = _mm512_fnmadd_ps(_mm512_set1_ps(0.90096885f), z8, z26);
        const __m512 z29 = _mm512_fnmadd_ps(_mm512_set1_ps(0.445041865f), z13, z11);
        const __m512 z34 = _mm512_fmadd_ps(_mm512_set1_ps(0.623489797f), z8, z33);
        const __m512 z36 = _mm512_fmadd_ps(_mm512_set1_ps(0.445041865f), z11, z15);
        const __m512 z16 = _mm512_add_ps(z0, z7);
        const __m512 z21 = _mm512_fnmadd_ps(_mm512_set1_ps(0.90096885f), z9, z20);
        const __m512 z23 = _mm512_fmadd_ps(_mm512_set1_ps(0.445041865f), z15, z22);
        const __m512 z28 = _mm512_fmadd_ps(_mm512_set1_ps(0.623489797f), z9, z27);
        const __m512 z30 = _mm512_fnmadd_ps(_mm512_set1_ps(0.801937759f), z15, z29);
        const __m512 z35 = _mm512_fnmadd_ps(_mm512_set1_ps(0.222520933f), z9, z34);
        const __m512 z37 = _mm512_fnmadd_ps(_mm512_set1_ps(0.801937759f), z13, z36);
        const __m512 z17 = _mm512_add_ps(z16, z8);
        const __m512 z18 = _mm512_add_ps(z17, z9);
        const __m512 z24 = _mm512_fnmadd_ps(_mm512_set1_ps(0.974927902f), z23, z21);
        const __m512 z45 = _mm512_fmaddsub_ps(z24, _mm512_set1_ps(twp[10]), _mm512_mul_ps(_mm512_set1_ps(twp[11]), _mm512_permute_ps(z24, 0xB1)));
        const __m512 z25 = _mm512_fmadd_ps(_mm512_set1_ps(0.974927902f), z23, z21);
        const __m512 z40 = _mm512_fmaddsub_ps(z25, _mm512_set1_ps(twp[0]), _mm512_mul_ps(_mm512_set1_ps(twp[1]), _mm512_permute_ps(z25, 0xB1)));
        const __m512 z31 = _mm512_fnmadd_ps(_mm512_set1_ps(0.974927902f), z30, z28);
        const __m512 z44 = _mm512_fmaddsub_ps(z31, _mm512_set1_ps(twp[8]), _mm512_mul_ps(_mm512_set1_ps(twp[9]), _mm512_permute_ps(z31, 0xB1)));
        const __m512 z32 = _mm512_fmadd_ps(_mm512_set1_ps(0.974927902f), z30, z28);
        const __m512 z41 = _mm512_fmaddsub_ps(z32, _mm512_set1_ps(twp[2]), _mm512_mul_ps(_mm512_set1_ps(twp[3]), _mm512_permute_ps(z32, 0xB1)));
        const __m512 z38 = _mm512_fnmadd_ps(_mm512_set1_ps(0.974927902f), z37, z35);
        const __m512 z43 = _mm512_fmaddsub_ps(z38, _mm512_set1_ps(twp[6]), _mm512_mul_ps(_mm512_set1_ps(twp[7]), _mm512_permute_ps(z38, 0xB1)));
        const __m512 z39 = _mm512_fmadd_ps(_mm512_set1_ps(0.974927902f), z37, z35);
        const __m512 z42 = _mm512_fmaddsub_ps(z39, _mm512_set1_ps(twp[4]), _mm512_mul_ps(_mm512_set1_ps(twp[5]), _mm512_permute_ps(z39, 0xB1)));
        _mm512_mask_storeu_ps(&zout[2*((size_t)0*OLs + k)], _tm, z18);
        _mm512_mask_storeu_ps(&zout[2*((size_t)1*OLs + k)], _tm, z40);
        _mm512_mask_storeu_ps(&zout[2*((size_t)2*OLs + k)], _tm, z41);
        _mm512_mask_storeu_ps(&zout[2*((size_t)3*OLs + k)], _tm, z42);
        _mm512_mask_storeu_ps(&zout[2*((size_t)4*OLs + k)], _tm, z43);
        _mm512_mask_storeu_ps(&zout[2*((size_t)5*OLs + k)], _tm, z44);
        _mm512_mask_storeu_ps(&zout[2*((size_t)6*OLs + k)], _tm, z45);
    }
    twp += 12;
    zin += 2 * Gs;
    zout += 2 * Gs;
    }
}
