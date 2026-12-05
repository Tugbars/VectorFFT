/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix8_z_t2_bwd_avx512_f32 - an 8-point backward DFT with twiddles.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns k: the backward DFT of the 8 legs zin[2*(l*Ls + k)] is taken, and
 *   then output p, for p = 1..7, is multiplied by its twiddle. Output p of column k goes to
 *   zout[2*(p*OLs + k)]. The backward DFT is not normalized.
 *   tw_re is a stream of twiddle records, one set for each group of 8 columns: for each leg 1..7
 *   one record of 32 values, the cosines of the columns, each twice, and then their sines with
 *   alternating sign, [c c ..][-s +s ..]. A set is 224 values, and the kernel reads the set of
 *   its group of columns. A twiddle costs one fused multiply-add and one swap of the real and the
 *   imaginary parts. The caller passes the conjugated table: the conjugation is in the table, not
 *   in the kernel. tw_im is not used.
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
 *   gen_radix.exe 8 --cil-t2 --cil-port 50 --cil-bwd --isa avx512_f32 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m512 _M_RE = { -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f };  /* negate re lanes: x*(+i) */
static const __m512 _ZW0_c = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW0_s = { -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix8_z_t2_bwd_avx512_f32(
    const float * __restrict__ zin,
    const float * __restrict__ zin_unused,
    float       * __restrict__ zout,
    float       * __restrict__ zout_unused,
    const float * tw_re, const float * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im; (void)Gs; (void)OGs;
    size_t k = 0;
    for (; k + 8 <= count; k += 8) {
        const float *twp = tw_re + (k / 8) * (size_t)224;
        const __m512 z0 = _mm512_loadu_ps(&zin[2*((size_t)0*Ls + k)]);
        const __m512 z1 = _mm512_loadu_ps(&zin[2*((size_t)1*Ls + k)]);
        const __m512 z2 = _mm512_loadu_ps(&zin[2*((size_t)2*Ls + k)]);
        const __m512 z3 = _mm512_loadu_ps(&zin[2*((size_t)3*Ls + k)]);
        const __m512 z4 = _mm512_loadu_ps(&zin[2*((size_t)4*Ls + k)]);
        const __m512 z5 = _mm512_loadu_ps(&zin[2*((size_t)5*Ls + k)]);
        const __m512 z6 = _mm512_loadu_ps(&zin[2*((size_t)6*Ls + k)]);
        const __m512 z7 = _mm512_loadu_ps(&zin[2*((size_t)7*Ls + k)]);
        const __m512 z8 = _mm512_fnmadd_ps(z4, _ZW0_c, z0);
        const __m512 z9 = _mm512_add_ps(z0, z4);
        const __m512 z17 = _mm512_fnmadd_ps(z5, _ZW0_c, z1);
        const __m512 z18 = _mm512_add_ps(z1, z5);
        const __m512 z10 = _mm512_fnmadd_ps(z6, _ZW0_c, z2);
        const __m512 z11 = _mm512_add_ps(z2, z6);
        const __m512 z12 = _mm512_fnmadd_ps(z11, _ZW0_c, z9);
        const __m512 z13 = _mm512_add_ps(z9, z11);
        const __m512 z15 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z10, 0xB1), z8);
        const __m512 z16 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z10, 0xB1), z8);
        const __m512 z19 = _mm512_fnmadd_ps(z7, _ZW0_c, z3);
        const __m512 z20 = _mm512_add_ps(z3, z7);
        const __m512 z24 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z19, 0xB1), z17);
        const __m512 z25 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z19, 0xB1), z17);
        const __m512 z21 = _mm512_fnmadd_ps(z20, _ZW0_c, z18);
        const __m512 z35 = _mm512_xor_ps(_mm512_permute_ps(z24, 0xB1), _M_RE);
        const __m512 z22 = _mm512_add_ps(z18, z20);
        const __m512 z27 = _mm512_fmadd_ps(z22, _ZW0_c, z13);
        const __m512 z29 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z25, 0xB1), z25);
        const __m512 z36 = _mm512_sub_ps(z35, z24);
        const __m512 z26 = _mm512_fnmadd_ps(z22, _ZW0_c, z13);
        const __m512 z42 = _mm512_fmadd_ps(_mm512_loadu_ps(&twp[96]), z26, _mm512_mul_ps(_mm512_loadu_ps(&twp[112]), _mm512_permute_ps(z26, 0xB1)));
        const __m512 z30 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z29, z16);
        const __m512 z43 = _mm512_fmadd_ps(_mm512_loadu_ps(&twp[128]), z30, _mm512_mul_ps(_mm512_loadu_ps(&twp[144]), _mm512_permute_ps(z30, 0xB1)));
        const __m512 z31 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z29, z16);
        const __m512 z39 = _mm512_fmadd_ps(_mm512_loadu_ps(&twp[0]), z31, _mm512_mul_ps(_mm512_loadu_ps(&twp[16]), _mm512_permute_ps(z31, 0xB1)));
        const __m512 z33 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z21, 0xB1), z12);
        const __m512 z44 = _mm512_fmadd_ps(_mm512_loadu_ps(&twp[160]), z33, _mm512_mul_ps(_mm512_loadu_ps(&twp[176]), _mm512_permute_ps(z33, 0xB1)));
        const __m512 z34 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z21, 0xB1), z12);
        const __m512 z40 = _mm512_fmadd_ps(_mm512_loadu_ps(&twp[32]), z34, _mm512_mul_ps(_mm512_loadu_ps(&twp[48]), _mm512_permute_ps(z34, 0xB1)));
        const __m512 z37 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z36, z15);
        const __m512 z45 = _mm512_fmadd_ps(_mm512_loadu_ps(&twp[192]), z37, _mm512_mul_ps(_mm512_loadu_ps(&twp[208]), _mm512_permute_ps(z37, 0xB1)));
        const __m512 z38 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z36, z15);
        const __m512 z41 = _mm512_fmadd_ps(_mm512_loadu_ps(&twp[64]), z38, _mm512_mul_ps(_mm512_loadu_ps(&twp[80]), _mm512_permute_ps(z38, 0xB1)));
        _mm512_storeu_ps(&zout[2*((size_t)0*OLs + k)], z27);
        _mm512_storeu_ps(&zout[2*((size_t)1*OLs + k)], z39);
        _mm512_storeu_ps(&zout[2*((size_t)2*OLs + k)], z40);
        _mm512_storeu_ps(&zout[2*((size_t)3*OLs + k)], z41);
        _mm512_storeu_ps(&zout[2*((size_t)4*OLs + k)], z42);
        _mm512_storeu_ps(&zout[2*((size_t)5*OLs + k)], z43);
        _mm512_storeu_ps(&zout[2*((size_t)6*OLs + k)], z44);
        _mm512_storeu_ps(&zout[2*((size_t)7*OLs + k)], z45);
    }
    if (k < count) {  /* FP32 tail: 1..7 leftover complex in ONE k-masked zmm pass */
        const __mmask16 _tm = (__mmask16)((1u << (2u * (unsigned)(count - k))) - 1u);
        const float *twp = tw_re + (k / 8) * (size_t)224;
        const __m512 z0 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)0*Ls + k)]);
        const __m512 z1 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)1*Ls + k)]);
        const __m512 z2 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)2*Ls + k)]);
        const __m512 z3 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)3*Ls + k)]);
        const __m512 z4 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)4*Ls + k)]);
        const __m512 z5 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)5*Ls + k)]);
        const __m512 z6 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)6*Ls + k)]);
        const __m512 z7 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)7*Ls + k)]);
        const __m512 z8 = _mm512_fnmadd_ps(z4, _ZW0_c, z0);
        const __m512 z9 = _mm512_add_ps(z0, z4);
        const __m512 z17 = _mm512_fnmadd_ps(z5, _ZW0_c, z1);
        const __m512 z18 = _mm512_add_ps(z1, z5);
        const __m512 z10 = _mm512_fnmadd_ps(z6, _ZW0_c, z2);
        const __m512 z11 = _mm512_add_ps(z2, z6);
        const __m512 z12 = _mm512_fnmadd_ps(z11, _ZW0_c, z9);
        const __m512 z13 = _mm512_add_ps(z9, z11);
        const __m512 z15 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z10, 0xB1), z8);
        const __m512 z16 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z10, 0xB1), z8);
        const __m512 z19 = _mm512_fnmadd_ps(z7, _ZW0_c, z3);
        const __m512 z20 = _mm512_add_ps(z3, z7);
        const __m512 z24 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z19, 0xB1), z17);
        const __m512 z25 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z19, 0xB1), z17);
        const __m512 z21 = _mm512_fnmadd_ps(z20, _ZW0_c, z18);
        const __m512 z35 = _mm512_xor_ps(_mm512_permute_ps(z24, 0xB1), _M_RE);
        const __m512 z22 = _mm512_add_ps(z18, z20);
        const __m512 z27 = _mm512_fmadd_ps(z22, _ZW0_c, z13);
        const __m512 z29 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z25, 0xB1), z25);
        const __m512 z36 = _mm512_sub_ps(z35, z24);
        const __m512 z26 = _mm512_fnmadd_ps(z22, _ZW0_c, z13);
        const __m512 z42 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(_tm, &twp[96]), z26, _mm512_mul_ps(_mm512_maskz_loadu_ps(_tm, &twp[112]), _mm512_permute_ps(z26, 0xB1)));
        const __m512 z30 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z29, z16);
        const __m512 z43 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(_tm, &twp[128]), z30, _mm512_mul_ps(_mm512_maskz_loadu_ps(_tm, &twp[144]), _mm512_permute_ps(z30, 0xB1)));
        const __m512 z31 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z29, z16);
        const __m512 z39 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(_tm, &twp[0]), z31, _mm512_mul_ps(_mm512_maskz_loadu_ps(_tm, &twp[16]), _mm512_permute_ps(z31, 0xB1)));
        const __m512 z33 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z21, 0xB1), z12);
        const __m512 z44 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(_tm, &twp[160]), z33, _mm512_mul_ps(_mm512_maskz_loadu_ps(_tm, &twp[176]), _mm512_permute_ps(z33, 0xB1)));
        const __m512 z34 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z21, 0xB1), z12);
        const __m512 z40 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(_tm, &twp[32]), z34, _mm512_mul_ps(_mm512_maskz_loadu_ps(_tm, &twp[48]), _mm512_permute_ps(z34, 0xB1)));
        const __m512 z37 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z36, z15);
        const __m512 z45 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(_tm, &twp[192]), z37, _mm512_mul_ps(_mm512_maskz_loadu_ps(_tm, &twp[208]), _mm512_permute_ps(z37, 0xB1)));
        const __m512 z38 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z36, z15);
        const __m512 z41 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(_tm, &twp[64]), z38, _mm512_mul_ps(_mm512_maskz_loadu_ps(_tm, &twp[80]), _mm512_permute_ps(z38, 0xB1)));
        _mm512_mask_storeu_ps(&zout[2*((size_t)0*OLs + k)], _tm, z27);
        _mm512_mask_storeu_ps(&zout[2*((size_t)1*OLs + k)], _tm, z39);
        _mm512_mask_storeu_ps(&zout[2*((size_t)2*OLs + k)], _tm, z40);
        _mm512_mask_storeu_ps(&zout[2*((size_t)3*OLs + k)], _tm, z41);
        _mm512_mask_storeu_ps(&zout[2*((size_t)4*OLs + k)], _tm, z42);
        _mm512_mask_storeu_ps(&zout[2*((size_t)5*OLs + k)], _tm, z43);
        _mm512_mask_storeu_ps(&zout[2*((size_t)6*OLs + k)], _tm, z44);
        _mm512_mask_storeu_ps(&zout[2*((size_t)7*OLs + k)], _tm, z45);
    }
}
