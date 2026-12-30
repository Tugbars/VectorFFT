/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix7_z_t2c_bwd_avx512_f32 - one backward stage of radix 7, in place, with one twiddle for
 * each leg and group.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   One call is one stage, in place, over OGs groups that stand Gs apart. For group d the 7 legs
 *   start at zin + 2*(l*Ls + d*Gs), l = 0..6, and `count` is the number of adjacent columns of a
 *   group. Leg l, for l = 1..6, is multiplied by its twiddle, and then the backward DFT of the
 *   legs is taken. Output p goes to the place of leg p. The backward DFT is not normalized. A
 *   column chain of a 2D plan passes the digits of its stage as the groups, with Gs the distance
 *   between two rows; the flat chain passes its blocks.
 *   tw_re holds, for each group d and each leg 1..6, one record [c, s] of two floats: the twiddle
 *   c + i s, which the kernel broadcasts to all the columns. The caller builds the table,
 *   conjugated, and runs the stages of a chain in reverse. tw_im is not used.
 *   Any count of at least 1, for each group. The main loop takes 8 columns for each iteration;
 *   what it leaves: 1 to 7 columns in one masked 512-bit pass.
 *
 * Figures, one iteration of the main loop: 8 columns
 *   register width         512 bits (zmm): 16 floats in a register, 32 registers
 *   arithmetic             45: 9 add/sub, 6 mul, 27 fused multiply-add, 3 sign flips
 *   shuffles               9
 *   loads / stores         7 / 7, and 12 broadcasts of a scalar
 *   values alive at once   11 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   gen_radix.exe 7 --cil-t2c --cil-bwd --isa avx512_f32 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m512 _M_RE = { -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f };  /* negate re lanes: x*(+i) */

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix7_z_t2c_bwd_avx512_f32(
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
        const __m512 z7 = _mm512_loadu_ps(&zin[2*((size_t)4*Ls + k)]);
        const __m512 z9 = _mm512_loadu_ps(&zin[2*((size_t)5*Ls + k)]);
        const __m512 z11 = _mm512_loadu_ps(&zin[2*((size_t)6*Ls + k)]);
        const __m512 z2 = _mm512_fmaddsub_ps(z1, _mm512_set1_ps(twp[0]), _mm512_mul_ps(_mm512_set1_ps(twp[1]), _mm512_permute_ps(z1, 0xB1)));
        const __m512 z4 = _mm512_fmaddsub_ps(z3, _mm512_set1_ps(twp[2]), _mm512_mul_ps(_mm512_set1_ps(twp[3]), _mm512_permute_ps(z3, 0xB1)));
        const __m512 z6 = _mm512_fmaddsub_ps(z5, _mm512_set1_ps(twp[4]), _mm512_mul_ps(_mm512_set1_ps(twp[5]), _mm512_permute_ps(z5, 0xB1)));
        const __m512 z8 = _mm512_fmaddsub_ps(z7, _mm512_set1_ps(twp[6]), _mm512_mul_ps(_mm512_set1_ps(twp[7]), _mm512_permute_ps(z7, 0xB1)));
        const __m512 z20 = _mm512_sub_ps(z6, z8);
        const __m512 z21 = _mm512_xor_ps(_mm512_permute_ps(z20, 0xB1), _M_RE);
        const __m512 z15 = _mm512_add_ps(z6, z8);
        const __m512 z10 = _mm512_fmaddsub_ps(z9, _mm512_set1_ps(twp[8]), _mm512_mul_ps(_mm512_set1_ps(twp[9]), _mm512_permute_ps(z9, 0xB1)));
        const __m512 z18 = _mm512_sub_ps(z4, z10);
        const __m512 z14 = _mm512_add_ps(z4, z10);
        const __m512 z19 = _mm512_xor_ps(_mm512_permute_ps(z18, 0xB1), _M_RE);
        const __m512 z12 = _mm512_fmaddsub_ps(z11, _mm512_set1_ps(twp[10]), _mm512_mul_ps(_mm512_set1_ps(twp[11]), _mm512_permute_ps(z11, 0xB1)));
        const __m512 z13 = _mm512_add_ps(z2, z12);
        const __m512 z16 = _mm512_sub_ps(z2, z12);
        const __m512 z17 = _mm512_xor_ps(_mm512_permute_ps(z16, 0xB1), _M_RE);
        const __m512 z25 = _mm512_fmadd_ps(_mm512_set1_ps(0.623489797f), z13, z0);
        const __m512 z32 = _mm512_fnmadd_ps(_mm512_set1_ps(0.222520933f), z13, z0);
        const __m512 z39 = _mm512_fnmadd_ps(_mm512_set1_ps(0.90096885f), z13, z0);
        const __m512 z22 = _mm512_add_ps(z0, z13);
        const __m512 z26 = _mm512_fnmadd_ps(_mm512_set1_ps(0.222520933f), z14, z25);
        const __m512 z28 = _mm512_fmadd_ps(_mm512_set1_ps(0.801937759f), z17, z19);
        const __m512 z33 = _mm512_fnmadd_ps(_mm512_set1_ps(0.90096885f), z14, z32);
        const __m512 z35 = _mm512_fnmadd_ps(_mm512_set1_ps(0.445041865f), z19, z17);
        const __m512 z40 = _mm512_fmadd_ps(_mm512_set1_ps(0.623489797f), z14, z39);
        const __m512 z42 = _mm512_fmadd_ps(_mm512_set1_ps(0.445041865f), z17, z21);
        const __m512 z23 = _mm512_add_ps(z22, z14);
        const __m512 z24 = _mm512_add_ps(z23, z15);
        const __m512 z27 = _mm512_fnmadd_ps(_mm512_set1_ps(0.90096885f), z15, z26);
        const __m512 z29 = _mm512_fmadd_ps(_mm512_set1_ps(0.445041865f), z21, z28);
        const __m512 z30 = _mm512_fnmadd_ps(_mm512_set1_ps(0.974927902f), z29, z27);
        const __m512 z31 = _mm512_fmadd_ps(_mm512_set1_ps(0.974927902f), z29, z27);
        const __m512 z34 = _mm512_fmadd_ps(_mm512_set1_ps(0.623489797f), z15, z33);
        const __m512 z36 = _mm512_fnmadd_ps(_mm512_set1_ps(0.801937759f), z21, z35);
        const __m512 z37 = _mm512_fnmadd_ps(_mm512_set1_ps(0.974927902f), z36, z34);
        const __m512 z38 = _mm512_fmadd_ps(_mm512_set1_ps(0.974927902f), z36, z34);
        const __m512 z41 = _mm512_fnmadd_ps(_mm512_set1_ps(0.222520933f), z15, z40);
        const __m512 z43 = _mm512_fnmadd_ps(_mm512_set1_ps(0.801937759f), z19, z42);
        const __m512 z44 = _mm512_fnmadd_ps(_mm512_set1_ps(0.974927902f), z43, z41);
        const __m512 z45 = _mm512_fmadd_ps(_mm512_set1_ps(0.974927902f), z43, z41);
        _mm512_storeu_ps(&zout[2*((size_t)0*OLs + k)], z24);
        _mm512_storeu_ps(&zout[2*((size_t)1*OLs + k)], z31);
        _mm512_storeu_ps(&zout[2*((size_t)2*OLs + k)], z38);
        _mm512_storeu_ps(&zout[2*((size_t)3*OLs + k)], z45);
        _mm512_storeu_ps(&zout[2*((size_t)4*OLs + k)], z44);
        _mm512_storeu_ps(&zout[2*((size_t)5*OLs + k)], z37);
        _mm512_storeu_ps(&zout[2*((size_t)6*OLs + k)], z30);
    }
    if (k < count) {  /* FP32 tail: 1..7 leftover complex in ONE k-masked zmm pass */
        const __mmask16 _tm = (__mmask16)((1u << (2u * (unsigned)(count - k))) - 1u);
        const __m512 z0 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)0*Ls + k)]);
        const __m512 z1 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)1*Ls + k)]);
        const __m512 z3 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)2*Ls + k)]);
        const __m512 z5 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)3*Ls + k)]);
        const __m512 z7 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)4*Ls + k)]);
        const __m512 z9 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)5*Ls + k)]);
        const __m512 z11 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)6*Ls + k)]);
        const __m512 z2 = _mm512_fmaddsub_ps(z1, _mm512_set1_ps(twp[0]), _mm512_mul_ps(_mm512_set1_ps(twp[1]), _mm512_permute_ps(z1, 0xB1)));
        const __m512 z4 = _mm512_fmaddsub_ps(z3, _mm512_set1_ps(twp[2]), _mm512_mul_ps(_mm512_set1_ps(twp[3]), _mm512_permute_ps(z3, 0xB1)));
        const __m512 z6 = _mm512_fmaddsub_ps(z5, _mm512_set1_ps(twp[4]), _mm512_mul_ps(_mm512_set1_ps(twp[5]), _mm512_permute_ps(z5, 0xB1)));
        const __m512 z8 = _mm512_fmaddsub_ps(z7, _mm512_set1_ps(twp[6]), _mm512_mul_ps(_mm512_set1_ps(twp[7]), _mm512_permute_ps(z7, 0xB1)));
        const __m512 z20 = _mm512_sub_ps(z6, z8);
        const __m512 z21 = _mm512_xor_ps(_mm512_permute_ps(z20, 0xB1), _M_RE);
        const __m512 z15 = _mm512_add_ps(z6, z8);
        const __m512 z10 = _mm512_fmaddsub_ps(z9, _mm512_set1_ps(twp[8]), _mm512_mul_ps(_mm512_set1_ps(twp[9]), _mm512_permute_ps(z9, 0xB1)));
        const __m512 z18 = _mm512_sub_ps(z4, z10);
        const __m512 z14 = _mm512_add_ps(z4, z10);
        const __m512 z19 = _mm512_xor_ps(_mm512_permute_ps(z18, 0xB1), _M_RE);
        const __m512 z12 = _mm512_fmaddsub_ps(z11, _mm512_set1_ps(twp[10]), _mm512_mul_ps(_mm512_set1_ps(twp[11]), _mm512_permute_ps(z11, 0xB1)));
        const __m512 z13 = _mm512_add_ps(z2, z12);
        const __m512 z16 = _mm512_sub_ps(z2, z12);
        const __m512 z17 = _mm512_xor_ps(_mm512_permute_ps(z16, 0xB1), _M_RE);
        const __m512 z25 = _mm512_fmadd_ps(_mm512_set1_ps(0.623489797f), z13, z0);
        const __m512 z32 = _mm512_fnmadd_ps(_mm512_set1_ps(0.222520933f), z13, z0);
        const __m512 z39 = _mm512_fnmadd_ps(_mm512_set1_ps(0.90096885f), z13, z0);
        const __m512 z22 = _mm512_add_ps(z0, z13);
        const __m512 z26 = _mm512_fnmadd_ps(_mm512_set1_ps(0.222520933f), z14, z25);
        const __m512 z28 = _mm512_fmadd_ps(_mm512_set1_ps(0.801937759f), z17, z19);
        const __m512 z33 = _mm512_fnmadd_ps(_mm512_set1_ps(0.90096885f), z14, z32);
        const __m512 z35 = _mm512_fnmadd_ps(_mm512_set1_ps(0.445041865f), z19, z17);
        const __m512 z40 = _mm512_fmadd_ps(_mm512_set1_ps(0.623489797f), z14, z39);
        const __m512 z42 = _mm512_fmadd_ps(_mm512_set1_ps(0.445041865f), z17, z21);
        const __m512 z23 = _mm512_add_ps(z22, z14);
        const __m512 z24 = _mm512_add_ps(z23, z15);
        const __m512 z27 = _mm512_fnmadd_ps(_mm512_set1_ps(0.90096885f), z15, z26);
        const __m512 z29 = _mm512_fmadd_ps(_mm512_set1_ps(0.445041865f), z21, z28);
        const __m512 z30 = _mm512_fnmadd_ps(_mm512_set1_ps(0.974927902f), z29, z27);
        const __m512 z31 = _mm512_fmadd_ps(_mm512_set1_ps(0.974927902f), z29, z27);
        const __m512 z34 = _mm512_fmadd_ps(_mm512_set1_ps(0.623489797f), z15, z33);
        const __m512 z36 = _mm512_fnmadd_ps(_mm512_set1_ps(0.801937759f), z21, z35);
        const __m512 z37 = _mm512_fnmadd_ps(_mm512_set1_ps(0.974927902f), z36, z34);
        const __m512 z38 = _mm512_fmadd_ps(_mm512_set1_ps(0.974927902f), z36, z34);
        const __m512 z41 = _mm512_fnmadd_ps(_mm512_set1_ps(0.222520933f), z15, z40);
        const __m512 z43 = _mm512_fnmadd_ps(_mm512_set1_ps(0.801937759f), z19, z42);
        const __m512 z44 = _mm512_fnmadd_ps(_mm512_set1_ps(0.974927902f), z43, z41);
        const __m512 z45 = _mm512_fmadd_ps(_mm512_set1_ps(0.974927902f), z43, z41);
        _mm512_mask_storeu_ps(&zout[2*((size_t)0*OLs + k)], _tm, z24);
        _mm512_mask_storeu_ps(&zout[2*((size_t)1*OLs + k)], _tm, z31);
        _mm512_mask_storeu_ps(&zout[2*((size_t)2*OLs + k)], _tm, z38);
        _mm512_mask_storeu_ps(&zout[2*((size_t)3*OLs + k)], _tm, z45);
        _mm512_mask_storeu_ps(&zout[2*((size_t)4*OLs + k)], _tm, z44);
        _mm512_mask_storeu_ps(&zout[2*((size_t)5*OLs + k)], _tm, z37);
        _mm512_mask_storeu_ps(&zout[2*((size_t)6*OLs + k)], _tm, z30);
    }
    twp += 12;
    zin += 2 * Gs;
    zout += 2 * Gs;
    }
}
