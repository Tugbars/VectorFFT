/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix8_z_t2_fwd_avx512_f32 - an 8-point forward DFT with twiddles.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns k: leg l, for l = 1..7, is multiplied by its twiddle, and then
 *   the forward DFT of the 8 legs zin[2*(l*Ls + k)] is taken. Output p of column k goes to
 *   zout[2*(p*OLs + k)]. zout may be zin: an iteration loads all its inputs before it stores.
 *   tw_re is a stream of twiddle records, one set for each group of 8 columns: for each leg 1..7
 *   one record of 32 values, the cosines of the columns, each twice, and then their sines with
 *   alternating sign, [c c ..][-s +s ..]. A set is 224 values, and the kernel reads the set of
 *   its group of columns. A twiddle costs one fused multiply-add and one swap of the real and the
 *   imaginary parts. tw_im is not used.
 *   Any count of at least 1. The main loop takes 8 columns for each iteration; what it leaves: 1
 *   to 7 columns in one masked 512-bit pass.
 *   --cil-port 50: 16 of the 30 plain additions and subtractions of the data are written as fused
 *   multiply-adds by 1, fmadd(b, 1, a), which gives the same bits and runs on the multiplier
 *   ports.
 *
 * Figures, one iteration of the main loop: 8 columns
 *   register width         512 bits (zmm): 16 floats in a register, 32 registers
 *   arithmetic             41: 7 add/sub, 7 mul, 26 fused multiply-add, 1 sign flip
 *   shuffles               15
 *   loads / stores         22 / 8
 *   values alive at once   10 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 8 --cil-t2 --cil-port 50 --isa avx512_f32 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m512 _M_IM = { 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f };  /* negate im lanes: x*(-i) */
static const __m512 _ZW0_c = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW0_s = { -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix8_z_t2_fwd_avx512_f32(
    const float *            zin,
    const float *            zin_unused,
    float       *            zout,
    float       *            zout_unused,
    const float * tw_re, const float * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im; (void)Gs; (void)OGs;
    size_t k = 0;
    for (; k + 8 <= count; k += 8) {
        const float *twp = tw_re + (k / 8) * (size_t)224;
        const __m512 z0 = _mm512_loadu_ps(&zin[2*((size_t)0*Ls + k)]);
        const __m512 z1 = _mm512_loadu_ps(&zin[2*((size_t)1*Ls + k)]);
        const __m512 z3 = _mm512_loadu_ps(&zin[2*((size_t)2*Ls + k)]);
        const __m512 z5 = _mm512_loadu_ps(&zin[2*((size_t)3*Ls + k)]);
        const __m512 z7 = _mm512_loadu_ps(&zin[2*((size_t)4*Ls + k)]);
        const __m512 z9 = _mm512_loadu_ps(&zin[2*((size_t)5*Ls + k)]);
        const __m512 z11 = _mm512_loadu_ps(&zin[2*((size_t)6*Ls + k)]);
        const __m512 z13 = _mm512_loadu_ps(&zin[2*((size_t)7*Ls + k)]);
        const __m512 z2 = _mm512_fmadd_ps(_mm512_loadu_ps(&twp[0]), z1, _mm512_mul_ps(_mm512_loadu_ps(&twp[16]), _mm512_permute_ps(z1, 0xB1)));
        const __m512 z4 = _mm512_fmadd_ps(_mm512_loadu_ps(&twp[32]), z3, _mm512_mul_ps(_mm512_loadu_ps(&twp[48]), _mm512_permute_ps(z3, 0xB1)));
        const __m512 z6 = _mm512_fmadd_ps(_mm512_loadu_ps(&twp[64]), z5, _mm512_mul_ps(_mm512_loadu_ps(&twp[80]), _mm512_permute_ps(z5, 0xB1)));
        const __m512 z8 = _mm512_fmadd_ps(_mm512_loadu_ps(&twp[96]), z7, _mm512_mul_ps(_mm512_loadu_ps(&twp[112]), _mm512_permute_ps(z7, 0xB1)));
        const __m512 z15 = _mm512_fnmadd_ps(z8, _ZW0_c, z0);
        const __m512 z16 = _mm512_add_ps(z0, z8);
        const __m512 z10 = _mm512_fmadd_ps(_mm512_loadu_ps(&twp[128]), z9, _mm512_mul_ps(_mm512_loadu_ps(&twp[144]), _mm512_permute_ps(z9, 0xB1)));
        const __m512 z24 = _mm512_fnmadd_ps(z10, _ZW0_c, z2);
        const __m512 z25 = _mm512_add_ps(z2, z10);
        const __m512 z12 = _mm512_fmadd_ps(_mm512_loadu_ps(&twp[160]), z11, _mm512_mul_ps(_mm512_loadu_ps(&twp[176]), _mm512_permute_ps(z11, 0xB1)));
        const __m512 z17 = _mm512_fnmadd_ps(z12, _ZW0_c, z4);
        const __m512 z18 = _mm512_add_ps(z4, z12);
        const __m512 z19 = _mm512_fnmadd_ps(z18, _ZW0_c, z16);
        const __m512 z20 = _mm512_add_ps(z16, z18);
        const __m512 z22 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z17, 0xB1), z15);
        const __m512 z23 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z17, 0xB1), z15);
        const __m512 z14 = _mm512_fmadd_ps(_mm512_loadu_ps(&twp[192]), z13, _mm512_mul_ps(_mm512_loadu_ps(&twp[208]), _mm512_permute_ps(z13, 0xB1)));
        const __m512 z26 = _mm512_fnmadd_ps(z14, _ZW0_c, z6);
        const __m512 z27 = _mm512_add_ps(z6, z14);
        const __m512 z31 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z26, 0xB1), z24);
        const __m512 z32 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z26, 0xB1), z24);
        const __m512 z28 = _mm512_fnmadd_ps(z27, _ZW0_c, z25);
        const __m512 z42 = _mm512_xor_ps(_mm512_permute_ps(z31, 0xB1), _M_IM);
        const __m512 z29 = _mm512_add_ps(z25, z27);
        const __m512 z33 = _mm512_fnmadd_ps(z29, _ZW0_c, z20);
        const __m512 z34 = _mm512_add_ps(z20, z29);
        const __m512 z40 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z28, 0xB1), z19);
        const __m512 z41 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z28, 0xB1), z19);
        const __m512 z36 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z32, 0xB1), z32);
        const __m512 z37 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z36, z23);
        const __m512 z38 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z36, z23);
        const __m512 z43 = _mm512_fnmadd_ps(z31, _ZW0_c, z42);
        const __m512 z44 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z43, z22);
        const __m512 z45 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z43, z22);
        _mm512_storeu_ps(&zout[2*((size_t)0*OLs + k)], z34);
        _mm512_storeu_ps(&zout[2*((size_t)1*OLs + k)], z38);
        _mm512_storeu_ps(&zout[2*((size_t)2*OLs + k)], z41);
        _mm512_storeu_ps(&zout[2*((size_t)3*OLs + k)], z45);
        _mm512_storeu_ps(&zout[2*((size_t)4*OLs + k)], z33);
        _mm512_storeu_ps(&zout[2*((size_t)5*OLs + k)], z37);
        _mm512_storeu_ps(&zout[2*((size_t)6*OLs + k)], z40);
        _mm512_storeu_ps(&zout[2*((size_t)7*OLs + k)], z44);
    }
    if (k < count) {  /* FP32 tail: 1..7 leftover complex in ONE k-masked zmm pass */
        const __mmask16 _tm = (__mmask16)((1u << (2u * (unsigned)(count - k))) - 1u);
        const float *twp = tw_re + (k / 8) * (size_t)224;
        const __m512 z0 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)0*Ls + k)]);
        const __m512 z1 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)1*Ls + k)]);
        const __m512 z3 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)2*Ls + k)]);
        const __m512 z5 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)3*Ls + k)]);
        const __m512 z7 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)4*Ls + k)]);
        const __m512 z9 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)5*Ls + k)]);
        const __m512 z11 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)6*Ls + k)]);
        const __m512 z13 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)7*Ls + k)]);
        const __m512 z2 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(_tm, &twp[0]), z1, _mm512_mul_ps(_mm512_maskz_loadu_ps(_tm, &twp[16]), _mm512_permute_ps(z1, 0xB1)));
        const __m512 z4 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(_tm, &twp[32]), z3, _mm512_mul_ps(_mm512_maskz_loadu_ps(_tm, &twp[48]), _mm512_permute_ps(z3, 0xB1)));
        const __m512 z6 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(_tm, &twp[64]), z5, _mm512_mul_ps(_mm512_maskz_loadu_ps(_tm, &twp[80]), _mm512_permute_ps(z5, 0xB1)));
        const __m512 z8 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(_tm, &twp[96]), z7, _mm512_mul_ps(_mm512_maskz_loadu_ps(_tm, &twp[112]), _mm512_permute_ps(z7, 0xB1)));
        const __m512 z15 = _mm512_fnmadd_ps(z8, _ZW0_c, z0);
        const __m512 z16 = _mm512_add_ps(z0, z8);
        const __m512 z10 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(_tm, &twp[128]), z9, _mm512_mul_ps(_mm512_maskz_loadu_ps(_tm, &twp[144]), _mm512_permute_ps(z9, 0xB1)));
        const __m512 z24 = _mm512_fnmadd_ps(z10, _ZW0_c, z2);
        const __m512 z25 = _mm512_add_ps(z2, z10);
        const __m512 z12 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(_tm, &twp[160]), z11, _mm512_mul_ps(_mm512_maskz_loadu_ps(_tm, &twp[176]), _mm512_permute_ps(z11, 0xB1)));
        const __m512 z17 = _mm512_fnmadd_ps(z12, _ZW0_c, z4);
        const __m512 z18 = _mm512_add_ps(z4, z12);
        const __m512 z19 = _mm512_fnmadd_ps(z18, _ZW0_c, z16);
        const __m512 z20 = _mm512_add_ps(z16, z18);
        const __m512 z22 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z17, 0xB1), z15);
        const __m512 z23 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z17, 0xB1), z15);
        const __m512 z14 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(_tm, &twp[192]), z13, _mm512_mul_ps(_mm512_maskz_loadu_ps(_tm, &twp[208]), _mm512_permute_ps(z13, 0xB1)));
        const __m512 z26 = _mm512_fnmadd_ps(z14, _ZW0_c, z6);
        const __m512 z27 = _mm512_add_ps(z6, z14);
        const __m512 z31 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z26, 0xB1), z24);
        const __m512 z32 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z26, 0xB1), z24);
        const __m512 z28 = _mm512_fnmadd_ps(z27, _ZW0_c, z25);
        const __m512 z42 = _mm512_xor_ps(_mm512_permute_ps(z31, 0xB1), _M_IM);
        const __m512 z29 = _mm512_add_ps(z25, z27);
        const __m512 z33 = _mm512_fnmadd_ps(z29, _ZW0_c, z20);
        const __m512 z34 = _mm512_add_ps(z20, z29);
        const __m512 z40 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z28, 0xB1), z19);
        const __m512 z41 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z28, 0xB1), z19);
        const __m512 z36 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z32, 0xB1), z32);
        const __m512 z37 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z36, z23);
        const __m512 z38 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z36, z23);
        const __m512 z43 = _mm512_fnmadd_ps(z31, _ZW0_c, z42);
        const __m512 z44 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z43, z22);
        const __m512 z45 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z43, z22);
        _mm512_mask_storeu_ps(&zout[2*((size_t)0*OLs + k)], _tm, z34);
        _mm512_mask_storeu_ps(&zout[2*((size_t)1*OLs + k)], _tm, z38);
        _mm512_mask_storeu_ps(&zout[2*((size_t)2*OLs + k)], _tm, z41);
        _mm512_mask_storeu_ps(&zout[2*((size_t)3*OLs + k)], _tm, z45);
        _mm512_mask_storeu_ps(&zout[2*((size_t)4*OLs + k)], _tm, z33);
        _mm512_mask_storeu_ps(&zout[2*((size_t)5*OLs + k)], _tm, z37);
        _mm512_mask_storeu_ps(&zout[2*((size_t)6*OLs + k)], _tm, z40);
        _mm512_mask_storeu_ps(&zout[2*((size_t)7*OLs + k)], _tm, z44);
    }
}
