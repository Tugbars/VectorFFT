/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix16_z_n1c_bwd_avx512_f32 - a 16-point backward DFT down the columns of a plane, without
 * twiddles.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` adjacent columns k of a plane whose rows are Ls apart: the backward DFT
 *   of the 16 values zin[2*(l*Ls + k)], l = 0..15. Output p of column k goes to
 *   zout[2*(p*OLs + k)]. The backward DFT is not normalized. No twiddle table: tw_re and tw_im
 *   are not used. The stage works in place: zout may be zin.
 *   Any count of at least 1. The main loop takes 8 columns for each iteration; what it leaves: 1
 *   to 7 columns in one masked 512-bit pass.
 *
 * Figures, one iteration of the main loop: 8 columns
 *   register width         512 bits (zmm): 16 floats in a register, 32 registers
 *   arithmetic             81: 41 add/sub, 4 mul, 33 fused multiply-add, 3 sign flips
 *   shuffles               24
 *   loads / stores         16 / 16
 *   values alive at once   18 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 16 --cil-n1c --cil-bwd --isa avx512_f32 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m512 _M_RE = { -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f };  /* negate re lanes: x*(+i) */
static const __m512 _ZW0_c = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW0_s = { -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f };
static const __m512 _ZW1_c = { 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f };
static const __m512 _ZW1_s = { -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f };
static const __m512 _ZW2_c = { 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f };
static const __m512 _ZW2_s = { -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f };
static const __m512 _ZW3_c = { -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f };
static const __m512 _ZW3_s = { -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f };
static const __m512 _ZW4_c = { -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f };
static const __m512 _ZW4_s = { -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix16_z_n1c_bwd_avx512_f32(
    const float *            zin,
    const float *            zin_unused,
    float       *            zout,
    float       *            zout_unused,
    const float * tw_re, const float * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im; (void)Gs; (void)OGs; (void)tw_re;
    size_t k = 0;
    for (; k + 8 <= count; k += 8) {
        const __m512 z0 = _mm512_loadu_ps(&zin[2*((size_t)0*Ls + k)]);
        const __m512 z1 = _mm512_loadu_ps(&zin[2*((size_t)1*Ls + k)]);
        const __m512 z2 = _mm512_loadu_ps(&zin[2*((size_t)2*Ls + k)]);
        const __m512 z3 = _mm512_loadu_ps(&zin[2*((size_t)3*Ls + k)]);
        const __m512 z4 = _mm512_loadu_ps(&zin[2*((size_t)4*Ls + k)]);
        const __m512 z5 = _mm512_loadu_ps(&zin[2*((size_t)5*Ls + k)]);
        const __m512 z6 = _mm512_loadu_ps(&zin[2*((size_t)6*Ls + k)]);
        const __m512 z7 = _mm512_loadu_ps(&zin[2*((size_t)7*Ls + k)]);
        const __m512 z8 = _mm512_loadu_ps(&zin[2*((size_t)8*Ls + k)]);
        const __m512 z9 = _mm512_loadu_ps(&zin[2*((size_t)9*Ls + k)]);
        const __m512 z10 = _mm512_loadu_ps(&zin[2*((size_t)10*Ls + k)]);
        const __m512 z11 = _mm512_loadu_ps(&zin[2*((size_t)11*Ls + k)]);
        const __m512 z12 = _mm512_loadu_ps(&zin[2*((size_t)12*Ls + k)]);
        const __m512 z13 = _mm512_loadu_ps(&zin[2*((size_t)13*Ls + k)]);
        const __m512 z14 = _mm512_loadu_ps(&zin[2*((size_t)14*Ls + k)]);
        const __m512 z15 = _mm512_loadu_ps(&zin[2*((size_t)15*Ls + k)]);
        const __m512 z16 = _mm512_sub_ps(z0, z8);
        const __m512 z17 = _mm512_add_ps(z0, z8);
        const __m512 z48 = _mm512_add_ps(z1, z9);
        const __m512 z47 = _mm512_sub_ps(z1, z9);
        const __m512 z25 = _mm512_sub_ps(z2, z10);
        const __m512 z26 = _mm512_add_ps(z2, z10);
        const __m512 z56 = _mm512_sub_ps(z3, z11);
        const __m512 z57 = _mm512_add_ps(z3, z11);
        const __m512 z18 = _mm512_sub_ps(z4, z12);
        const __m512 z19 = _mm512_add_ps(z4, z12);
        const __m512 z20 = _mm512_sub_ps(z17, z19);
        const __m512 z21 = _mm512_add_ps(z17, z19);
        const __m512 z23 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z18, 0xB1), z16);
        const __m512 z24 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z18, 0xB1), z16);
        const __m512 z49 = _mm512_sub_ps(z5, z13);
        const __m512 z50 = _mm512_add_ps(z5, z13);
        const __m512 z51 = _mm512_sub_ps(z48, z50);
        const __m512 z52 = _mm512_add_ps(z48, z50);
        const __m512 z54 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z49, 0xB1), z47);
        const __m512 z55 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z49, 0xB1), z47);
        const __m512 z27 = _mm512_sub_ps(z6, z14);
        const __m512 z28 = _mm512_add_ps(z6, z14);
        const __m512 z32 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z27, 0xB1), z25);
        const __m512 z33 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z27, 0xB1), z25);
        const __m512 z29 = _mm512_sub_ps(z26, z28);
        const __m512 z43 = _mm512_xor_ps(_mm512_permute_ps(z32, 0xB1), _M_RE);
        const __m512 z30 = _mm512_add_ps(z26, z28);
        const __m512 z37 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z33, 0xB1), z33);
        const __m512 z44 = _mm512_sub_ps(z43, z32);
        const __m512 z34 = _mm512_sub_ps(z21, z30);
        const __m512 z35 = _mm512_add_ps(z21, z30);
        const __m512 z38 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z37, z24);
        const __m512 z39 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z37, z24);
        const __m512 z41 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z29, 0xB1), z20);
        const __m512 z42 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z29, 0xB1), z20);
        const __m512 z45 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z44, z23);
        const __m512 z46 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z44, z23);
        const __m512 z58 = _mm512_sub_ps(z7, z15);
        const __m512 z59 = _mm512_add_ps(z7, z15);
        const __m512 z60 = _mm512_sub_ps(z57, z59);
        const __m512 z63 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z58, 0xB1), z56);
        const __m512 z64 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z58, 0xB1), z56);
        const __m512 z74 = _mm512_xor_ps(_mm512_permute_ps(z63, 0xB1), _M_RE);
        const __m512 z61 = _mm512_add_ps(z57, z59);
        const __m512 z68 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z64, 0xB1), z64);
        const __m512 z72 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z60, 0xB1), z51);
        const __m512 z73 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z60, 0xB1), z51);
        const __m512 z75 = _mm512_sub_ps(z74, z63);
        const __m512 z65 = _mm512_sub_ps(z52, z61);
        const __m512 z69 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z68, z55);
        const __m512 z70 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z68, z55);
        const __m512 z76 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z75, z54);
        const __m512 z77 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z75, z54);
        const __m512 z96 = _mm512_xor_ps(_mm512_permute_ps(z72, 0xB1), _M_RE);
        const __m512 z66 = _mm512_add_ps(z52, z61);
        const __m512 z78 = _mm512_sub_ps(z35, z66);
        const __m512 z79 = _mm512_add_ps(z35, z66);
        const __m512 z80 = _mm512_fmadd_ps(_ZW1_c, z70, _mm512_mul_ps(_ZW1_s, _mm512_permute_ps(z70, 0xB1)));
        const __m512 z81 = _mm512_sub_ps(z39, z80);
        const __m512 z82 = _mm512_add_ps(z39, z80);
        const __m512 z87 = _mm512_fmadd_ps(_ZW2_c, z77, _mm512_mul_ps(_ZW2_s, _mm512_permute_ps(z77, 0xB1)));
        const __m512 z88 = _mm512_sub_ps(z46, z87);
        const __m512 z89 = _mm512_add_ps(z46, z87);
        const __m512 z91 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z65, 0xB1), z34);
        const __m512 z92 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z65, 0xB1), z34);
        const __m512 z93 = _mm512_fmadd_ps(_ZW3_c, z69, _mm512_mul_ps(_ZW3_s, _mm512_permute_ps(z69, 0xB1)));
        const __m512 z94 = _mm512_sub_ps(z38, z93);
        const __m512 z95 = _mm512_add_ps(z38, z93);
        const __m512 z100 = _mm512_fmadd_ps(_ZW4_c, z76, _mm512_mul_ps(_ZW4_s, _mm512_permute_ps(z76, 0xB1)));
        const __m512 z101 = _mm512_sub_ps(z45, z100);
        const __m512 z102 = _mm512_add_ps(z45, z100);
        const __m512 z84 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z73, 0xB1), z73);
        const __m512 z85 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z84, z42);
        const __m512 z86 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z84, z42);
        const __m512 z97 = _mm512_sub_ps(z96, z72);
        const __m512 z98 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z97, z41);
        const __m512 z99 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z97, z41);
        _mm512_storeu_ps(&zout[2*((size_t)0*OLs + k)], z79);
        _mm512_storeu_ps(&zout[2*((size_t)1*OLs + k)], z82);
        _mm512_storeu_ps(&zout[2*((size_t)2*OLs + k)], z86);
        _mm512_storeu_ps(&zout[2*((size_t)3*OLs + k)], z89);
        _mm512_storeu_ps(&zout[2*((size_t)4*OLs + k)], z92);
        _mm512_storeu_ps(&zout[2*((size_t)5*OLs + k)], z95);
        _mm512_storeu_ps(&zout[2*((size_t)6*OLs + k)], z99);
        _mm512_storeu_ps(&zout[2*((size_t)7*OLs + k)], z102);
        _mm512_storeu_ps(&zout[2*((size_t)8*OLs + k)], z78);
        _mm512_storeu_ps(&zout[2*((size_t)9*OLs + k)], z81);
        _mm512_storeu_ps(&zout[2*((size_t)10*OLs + k)], z85);
        _mm512_storeu_ps(&zout[2*((size_t)11*OLs + k)], z88);
        _mm512_storeu_ps(&zout[2*((size_t)12*OLs + k)], z91);
        _mm512_storeu_ps(&zout[2*((size_t)13*OLs + k)], z94);
        _mm512_storeu_ps(&zout[2*((size_t)14*OLs + k)], z98);
        _mm512_storeu_ps(&zout[2*((size_t)15*OLs + k)], z101);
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
        const __m512 z7 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)7*Ls + k)]);
        const __m512 z8 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)8*Ls + k)]);
        const __m512 z9 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)9*Ls + k)]);
        const __m512 z10 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)10*Ls + k)]);
        const __m512 z11 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)11*Ls + k)]);
        const __m512 z12 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)12*Ls + k)]);
        const __m512 z13 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)13*Ls + k)]);
        const __m512 z14 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)14*Ls + k)]);
        const __m512 z15 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)15*Ls + k)]);
        const __m512 z16 = _mm512_sub_ps(z0, z8);
        const __m512 z17 = _mm512_add_ps(z0, z8);
        const __m512 z48 = _mm512_add_ps(z1, z9);
        const __m512 z47 = _mm512_sub_ps(z1, z9);
        const __m512 z25 = _mm512_sub_ps(z2, z10);
        const __m512 z26 = _mm512_add_ps(z2, z10);
        const __m512 z56 = _mm512_sub_ps(z3, z11);
        const __m512 z57 = _mm512_add_ps(z3, z11);
        const __m512 z18 = _mm512_sub_ps(z4, z12);
        const __m512 z19 = _mm512_add_ps(z4, z12);
        const __m512 z20 = _mm512_sub_ps(z17, z19);
        const __m512 z21 = _mm512_add_ps(z17, z19);
        const __m512 z23 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z18, 0xB1), z16);
        const __m512 z24 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z18, 0xB1), z16);
        const __m512 z49 = _mm512_sub_ps(z5, z13);
        const __m512 z50 = _mm512_add_ps(z5, z13);
        const __m512 z51 = _mm512_sub_ps(z48, z50);
        const __m512 z52 = _mm512_add_ps(z48, z50);
        const __m512 z54 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z49, 0xB1), z47);
        const __m512 z55 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z49, 0xB1), z47);
        const __m512 z27 = _mm512_sub_ps(z6, z14);
        const __m512 z28 = _mm512_add_ps(z6, z14);
        const __m512 z32 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z27, 0xB1), z25);
        const __m512 z33 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z27, 0xB1), z25);
        const __m512 z29 = _mm512_sub_ps(z26, z28);
        const __m512 z43 = _mm512_xor_ps(_mm512_permute_ps(z32, 0xB1), _M_RE);
        const __m512 z30 = _mm512_add_ps(z26, z28);
        const __m512 z37 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z33, 0xB1), z33);
        const __m512 z44 = _mm512_sub_ps(z43, z32);
        const __m512 z34 = _mm512_sub_ps(z21, z30);
        const __m512 z35 = _mm512_add_ps(z21, z30);
        const __m512 z38 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z37, z24);
        const __m512 z39 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z37, z24);
        const __m512 z41 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z29, 0xB1), z20);
        const __m512 z42 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z29, 0xB1), z20);
        const __m512 z45 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z44, z23);
        const __m512 z46 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z44, z23);
        const __m512 z58 = _mm512_sub_ps(z7, z15);
        const __m512 z59 = _mm512_add_ps(z7, z15);
        const __m512 z60 = _mm512_sub_ps(z57, z59);
        const __m512 z63 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z58, 0xB1), z56);
        const __m512 z64 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z58, 0xB1), z56);
        const __m512 z74 = _mm512_xor_ps(_mm512_permute_ps(z63, 0xB1), _M_RE);
        const __m512 z61 = _mm512_add_ps(z57, z59);
        const __m512 z68 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z64, 0xB1), z64);
        const __m512 z72 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z60, 0xB1), z51);
        const __m512 z73 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z60, 0xB1), z51);
        const __m512 z75 = _mm512_sub_ps(z74, z63);
        const __m512 z65 = _mm512_sub_ps(z52, z61);
        const __m512 z69 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z68, z55);
        const __m512 z70 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z68, z55);
        const __m512 z76 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z75, z54);
        const __m512 z77 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z75, z54);
        const __m512 z96 = _mm512_xor_ps(_mm512_permute_ps(z72, 0xB1), _M_RE);
        const __m512 z66 = _mm512_add_ps(z52, z61);
        const __m512 z78 = _mm512_sub_ps(z35, z66);
        const __m512 z79 = _mm512_add_ps(z35, z66);
        const __m512 z80 = _mm512_fmadd_ps(_ZW1_c, z70, _mm512_mul_ps(_ZW1_s, _mm512_permute_ps(z70, 0xB1)));
        const __m512 z81 = _mm512_sub_ps(z39, z80);
        const __m512 z82 = _mm512_add_ps(z39, z80);
        const __m512 z87 = _mm512_fmadd_ps(_ZW2_c, z77, _mm512_mul_ps(_ZW2_s, _mm512_permute_ps(z77, 0xB1)));
        const __m512 z88 = _mm512_sub_ps(z46, z87);
        const __m512 z89 = _mm512_add_ps(z46, z87);
        const __m512 z91 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z65, 0xB1), z34);
        const __m512 z92 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z65, 0xB1), z34);
        const __m512 z93 = _mm512_fmadd_ps(_ZW3_c, z69, _mm512_mul_ps(_ZW3_s, _mm512_permute_ps(z69, 0xB1)));
        const __m512 z94 = _mm512_sub_ps(z38, z93);
        const __m512 z95 = _mm512_add_ps(z38, z93);
        const __m512 z100 = _mm512_fmadd_ps(_ZW4_c, z76, _mm512_mul_ps(_ZW4_s, _mm512_permute_ps(z76, 0xB1)));
        const __m512 z101 = _mm512_sub_ps(z45, z100);
        const __m512 z102 = _mm512_add_ps(z45, z100);
        const __m512 z84 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z73, 0xB1), z73);
        const __m512 z85 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z84, z42);
        const __m512 z86 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z84, z42);
        const __m512 z97 = _mm512_sub_ps(z96, z72);
        const __m512 z98 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z97, z41);
        const __m512 z99 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z97, z41);
        _mm512_mask_storeu_ps(&zout[2*((size_t)0*OLs + k)], _tm, z79);
        _mm512_mask_storeu_ps(&zout[2*((size_t)1*OLs + k)], _tm, z82);
        _mm512_mask_storeu_ps(&zout[2*((size_t)2*OLs + k)], _tm, z86);
        _mm512_mask_storeu_ps(&zout[2*((size_t)3*OLs + k)], _tm, z89);
        _mm512_mask_storeu_ps(&zout[2*((size_t)4*OLs + k)], _tm, z92);
        _mm512_mask_storeu_ps(&zout[2*((size_t)5*OLs + k)], _tm, z95);
        _mm512_mask_storeu_ps(&zout[2*((size_t)6*OLs + k)], _tm, z99);
        _mm512_mask_storeu_ps(&zout[2*((size_t)7*OLs + k)], _tm, z102);
        _mm512_mask_storeu_ps(&zout[2*((size_t)8*OLs + k)], _tm, z78);
        _mm512_mask_storeu_ps(&zout[2*((size_t)9*OLs + k)], _tm, z81);
        _mm512_mask_storeu_ps(&zout[2*((size_t)10*OLs + k)], _tm, z85);
        _mm512_mask_storeu_ps(&zout[2*((size_t)11*OLs + k)], _tm, z88);
        _mm512_mask_storeu_ps(&zout[2*((size_t)12*OLs + k)], _tm, z91);
        _mm512_mask_storeu_ps(&zout[2*((size_t)13*OLs + k)], _tm, z94);
        _mm512_mask_storeu_ps(&zout[2*((size_t)14*OLs + k)], _tm, z98);
        _mm512_mask_storeu_ps(&zout[2*((size_t)15*OLs + k)], _tm, z101);
    }
}
