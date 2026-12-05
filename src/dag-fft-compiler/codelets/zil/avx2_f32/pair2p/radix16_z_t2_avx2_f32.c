/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix16_z_t2_fwd_avx2_f32 - a 16-point forward DFT with twiddles.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns k: leg l, for l = 1..15, is multiplied by its twiddle, and then
 *   the forward DFT of the 16 legs zin[2*(l*Ls + k)] is taken. Output p of column k goes to
 *   zout[2*(p*OLs + k)]. zout may be zin: an iteration loads all its inputs before it stores.
 *   tw_re is a stream of twiddle records, one set for each group of 4 columns: for each leg 1..15
 *   one record of 16 values, the cosines of the columns, each twice, and then their sines with
 *   alternating sign, [c c ..][-s +s ..]. A set is 240 values, and the kernel reads the set of
 *   its group of columns. A twiddle costs one fused multiply-add and one swap of the real and the
 *   imaginary parts. tw_im is not used.
 *   Any count of at least 1. The main loop takes 4 columns for each iteration; what it leaves:
 *   two columns in one 128-bit pass, and then one in a 64-bit pass.
 *   --cil-port 50: 63 of the 123 plain additions and subtractions of the data are written as
 *   fused multiply-adds by 1, fmadd(b, 1, a), which gives the same bits and runs on the
 *   multiplier ports.
 *
 * Figures, one iteration of the main loop: 4 columns
 *   register width         256 bits (ymm): 8 floats in a register, 16 registers
 *   arithmetic             111: 20 add/sub, 19 mul, 69 fused multiply-add, 3 sign flips
 *   shuffles               39
 *   loads / stores         46 / 16
 *   values alive at once   18 at most, in the order written
 *   stack, GCC 16.2 -O3    20 stores, 19 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 16 --cil-t2 --cil-port 50 --isa avx2_f32 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m256 _M_IM = { 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f };  /* negate im lanes: x*(-i) */
static const __m128 _M_IM_n = { 0.0f, -0.0f, 0.0f, -0.0f };  /* 128-bit tail twin (both narrow arms) */
static const __m256 _ZW0_c = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m256 _ZW0_s = { -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f };
static const __m256 _ZW1_c = { 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f };
static const __m256 _ZW1_s = { 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f };
static const __m128 _ZW10_c = { 1.0f, 1.0f };
static const __m128 _ZW10_s = { -1.0f, 1.0f };
static const __m128 _ZW11_c = { 0.923879504f, 0.923879504f };
static const __m128 _ZW11_s = { 0.382683426f, -0.382683426f };
static const __m128 _ZW12_c = { 0.382683426f, 0.382683426f };
static const __m128 _ZW12_s = { 0.923879504f, -0.923879504f };
static const __m128 _ZW13_c = { -0.382683426f, -0.382683426f };
static const __m128 _ZW13_s = { 0.923879504f, -0.923879504f };
static const __m128 _ZW14_c = { -0.923879504f, -0.923879504f };
static const __m128 _ZW14_s = { 0.382683426f, -0.382683426f };
static const __m256 _ZW2_c = { 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f };
static const __m256 _ZW2_s = { 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f };
static const __m256 _ZW3_c = { -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f };
static const __m256 _ZW3_s = { 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f };
static const __m256 _ZW4_c = { -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f };
static const __m256 _ZW4_s = { 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f };
static const __m128 _ZW5_c = { 1.0f, 1.0f, 1.0f, 1.0f };
static const __m128 _ZW5_s = { -1.0f, 1.0f, -1.0f, 1.0f };
static const __m128 _ZW6_c = { 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f };
static const __m128 _ZW6_s = { 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f };
static const __m128 _ZW7_c = { 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f };
static const __m128 _ZW7_s = { 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f };
static const __m128 _ZW8_c = { -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f };
static const __m128 _ZW8_s = { 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f };
static const __m128 _ZW9_c = { -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f };
static const __m128 _ZW9_s = { 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f };

__attribute__((target("avx2,fma")))
void radix16_z_t2_fwd_avx2_f32(
    const float *            zin,
    const float *            zin_unused,
    float       *            zout,
    float       *            zout_unused,
    const float * tw_re, const float * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im; (void)Gs; (void)OGs;
    size_t k = 0;
    for (; k + 4 <= count; k += 4) {
        const float *twp = tw_re + (k / 4) * (size_t)240;
        const __m256 z0 = _mm256_loadu_ps(&zin[2*((size_t)0*Ls + k)]);
        const __m256 z1 = _mm256_loadu_ps(&zin[2*((size_t)1*Ls + k)]);
        const __m256 z3 = _mm256_loadu_ps(&zin[2*((size_t)2*Ls + k)]);
        const __m256 z5 = _mm256_loadu_ps(&zin[2*((size_t)3*Ls + k)]);
        const __m256 z7 = _mm256_loadu_ps(&zin[2*((size_t)4*Ls + k)]);
        const __m256 z9 = _mm256_loadu_ps(&zin[2*((size_t)5*Ls + k)]);
        const __m256 z11 = _mm256_loadu_ps(&zin[2*((size_t)6*Ls + k)]);
        const __m256 z13 = _mm256_loadu_ps(&zin[2*((size_t)7*Ls + k)]);
        const __m256 z15 = _mm256_loadu_ps(&zin[2*((size_t)8*Ls + k)]);
        const __m256 z17 = _mm256_loadu_ps(&zin[2*((size_t)9*Ls + k)]);
        const __m256 z19 = _mm256_loadu_ps(&zin[2*((size_t)10*Ls + k)]);
        const __m256 z21 = _mm256_loadu_ps(&zin[2*((size_t)11*Ls + k)]);
        const __m256 z23 = _mm256_loadu_ps(&zin[2*((size_t)12*Ls + k)]);
        const __m256 z25 = _mm256_loadu_ps(&zin[2*((size_t)13*Ls + k)]);
        const __m256 z27 = _mm256_loadu_ps(&zin[2*((size_t)14*Ls + k)]);
        const __m256 z29 = _mm256_loadu_ps(&zin[2*((size_t)15*Ls + k)]);
        const __m256 z2 = _mm256_fmadd_ps(_mm256_loadu_ps(&twp[0]), z1, _mm256_mul_ps(_mm256_loadu_ps(&twp[8]), _mm256_permute_ps(z1, 0xB1)));
        const __m256 z4 = _mm256_fmadd_ps(_mm256_loadu_ps(&twp[16]), z3, _mm256_mul_ps(_mm256_loadu_ps(&twp[24]), _mm256_permute_ps(z3, 0xB1)));
        const __m256 z6 = _mm256_fmadd_ps(_mm256_loadu_ps(&twp[32]), z5, _mm256_mul_ps(_mm256_loadu_ps(&twp[40]), _mm256_permute_ps(z5, 0xB1)));
        const __m256 z8 = _mm256_fmadd_ps(_mm256_loadu_ps(&twp[48]), z7, _mm256_mul_ps(_mm256_loadu_ps(&twp[56]), _mm256_permute_ps(z7, 0xB1)));
        const __m256 z10 = _mm256_fmadd_ps(_mm256_loadu_ps(&twp[64]), z9, _mm256_mul_ps(_mm256_loadu_ps(&twp[72]), _mm256_permute_ps(z9, 0xB1)));
        const __m256 z12 = _mm256_fmadd_ps(_mm256_loadu_ps(&twp[80]), z11, _mm256_mul_ps(_mm256_loadu_ps(&twp[88]), _mm256_permute_ps(z11, 0xB1)));
        const __m256 z14 = _mm256_fmadd_ps(_mm256_loadu_ps(&twp[96]), z13, _mm256_mul_ps(_mm256_loadu_ps(&twp[104]), _mm256_permute_ps(z13, 0xB1)));
        const __m256 z16 = _mm256_fmadd_ps(_mm256_loadu_ps(&twp[112]), z15, _mm256_mul_ps(_mm256_loadu_ps(&twp[120]), _mm256_permute_ps(z15, 0xB1)));
        const __m256 z31 = _mm256_fnmadd_ps(z16, _ZW0_c, z0);
        const __m256 z32 = _mm256_add_ps(z0, z16);
        const __m256 z18 = _mm256_fmadd_ps(_mm256_loadu_ps(&twp[128]), z17, _mm256_mul_ps(_mm256_loadu_ps(&twp[136]), _mm256_permute_ps(z17, 0xB1)));
        const __m256 z63 = _mm256_fmadd_ps(z18, _ZW0_c, z2);
        const __m256 z62 = _mm256_sub_ps(z2, z18);
        const __m256 z20 = _mm256_fmadd_ps(_mm256_loadu_ps(&twp[144]), z19, _mm256_mul_ps(_mm256_loadu_ps(&twp[152]), _mm256_permute_ps(z19, 0xB1)));
        const __m256 z40 = _mm256_fnmadd_ps(z20, _ZW0_c, z4);
        const __m256 z41 = _mm256_add_ps(z4, z20);
        const __m256 z22 = _mm256_fmadd_ps(_mm256_loadu_ps(&twp[160]), z21, _mm256_mul_ps(_mm256_loadu_ps(&twp[168]), _mm256_permute_ps(z21, 0xB1)));
        const __m256 z71 = _mm256_fnmadd_ps(z22, _ZW0_c, z6);
        const __m256 z72 = _mm256_add_ps(z6, z22);
        const __m256 z24 = _mm256_fmadd_ps(_mm256_loadu_ps(&twp[176]), z23, _mm256_mul_ps(_mm256_loadu_ps(&twp[184]), _mm256_permute_ps(z23, 0xB1)));
        const __m256 z33 = _mm256_fnmadd_ps(z24, _ZW0_c, z8);
        const __m256 z34 = _mm256_add_ps(z8, z24);
        const __m256 z35 = _mm256_fnmadd_ps(z34, _ZW0_c, z32);
        const __m256 z36 = _mm256_add_ps(z32, z34);
        const __m256 z38 = _mm256_fmadd_ps(_ZW0_s, _mm256_permute_ps(z33, 0xB1), z31);
        const __m256 z39 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z33, 0xB1), z31);
        const __m256 z26 = _mm256_fmadd_ps(_mm256_loadu_ps(&twp[192]), z25, _mm256_mul_ps(_mm256_loadu_ps(&twp[200]), _mm256_permute_ps(z25, 0xB1)));
        const __m256 z64 = _mm256_fnmadd_ps(z26, _ZW0_c, z10);
        const __m256 z65 = _mm256_add_ps(z10, z26);
        const __m256 z66 = _mm256_fnmadd_ps(z65, _ZW0_c, z63);
        const __m256 z67 = _mm256_add_ps(z63, z65);
        const __m256 z69 = _mm256_fmadd_ps(_ZW0_s, _mm256_permute_ps(z64, 0xB1), z62);
        const __m256 z70 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z64, 0xB1), z62);
        const __m256 z28 = _mm256_fmadd_ps(_mm256_loadu_ps(&twp[208]), z27, _mm256_mul_ps(_mm256_loadu_ps(&twp[216]), _mm256_permute_ps(z27, 0xB1)));
        const __m256 z42 = _mm256_fnmadd_ps(z28, _ZW0_c, z12);
        const __m256 z43 = _mm256_add_ps(z12, z28);
        const __m256 z47 = _mm256_fmadd_ps(_ZW0_s, _mm256_permute_ps(z42, 0xB1), z40);
        const __m256 z48 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z42, 0xB1), z40);
        const __m256 z44 = _mm256_fnmadd_ps(z43, _ZW0_c, z41);
        const __m256 z58 = _mm256_xor_ps(_mm256_permute_ps(z47, 0xB1), _M_IM);
        const __m256 z45 = _mm256_add_ps(z41, z43);
        const __m256 z52 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z48, 0xB1), z48);
        const __m256 z59 = _mm256_fnmadd_ps(z47, _ZW0_c, z58);
        const __m256 z49 = _mm256_sub_ps(z36, z45);
        const __m256 z50 = _mm256_fmadd_ps(z45, _ZW0_c, z36);
        const __m256 z53 = _mm256_fnmadd_ps(_mm256_set1_ps(0.707106769f), z52, z39);
        const __m256 z54 = _mm256_fmadd_ps(_mm256_set1_ps(0.707106769f), z52, z39);
        const __m256 z56 = _mm256_fmadd_ps(_ZW0_s, _mm256_permute_ps(z44, 0xB1), z35);
        const __m256 z57 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z44, 0xB1), z35);
        const __m256 z60 = _mm256_fnmadd_ps(_mm256_set1_ps(0.707106769f), z59, z38);
        const __m256 z61 = _mm256_fmadd_ps(_mm256_set1_ps(0.707106769f), z59, z38);
        const __m256 z30 = _mm256_fmadd_ps(_mm256_loadu_ps(&twp[224]), z29, _mm256_mul_ps(_mm256_loadu_ps(&twp[232]), _mm256_permute_ps(z29, 0xB1)));
        const __m256 z73 = _mm256_sub_ps(z14, z30);
        const __m256 z74 = _mm256_fmadd_ps(z30, _ZW0_c, z14);
        const __m256 z75 = _mm256_sub_ps(z72, z74);
        const __m256 z78 = _mm256_fmadd_ps(_ZW0_s, _mm256_permute_ps(z73, 0xB1), z71);
        const __m256 z79 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z73, 0xB1), z71);
        const __m256 z89 = _mm256_xor_ps(_mm256_permute_ps(z78, 0xB1), _M_IM);
        const __m256 z76 = _mm256_fmadd_ps(z74, _ZW0_c, z72);
        const __m256 z83 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z79, 0xB1), z79);
        const __m256 z87 = _mm256_fmadd_ps(_ZW0_s, _mm256_permute_ps(z75, 0xB1), z66);
        const __m256 z88 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z75, 0xB1), z66);
        const __m256 z90 = _mm256_sub_ps(z89, z78);
        const __m256 z80 = _mm256_fnmadd_ps(z76, _ZW0_c, z67);
        const __m256 z84 = _mm256_fnmadd_ps(_mm256_set1_ps(0.707106769f), z83, z70);
        const __m256 z85 = _mm256_fmadd_ps(_mm256_set1_ps(0.707106769f), z83, z70);
        const __m256 z91 = _mm256_fnmadd_ps(_mm256_set1_ps(0.707106769f), z90, z69);
        const __m256 z92 = _mm256_fmadd_ps(_mm256_set1_ps(0.707106769f), z90, z69);
        const __m256 z111 = _mm256_xor_ps(_mm256_permute_ps(z87, 0xB1), _M_IM);
        const __m256 z81 = _mm256_add_ps(z67, z76);
        const __m256 z93 = _mm256_fnmadd_ps(z81, _ZW0_c, z50);
        const __m256 z94 = _mm256_add_ps(z50, z81);
        const __m256 z95 = _mm256_fmadd_ps(_ZW1_c, z85, _mm256_mul_ps(_ZW1_s, _mm256_permute_ps(z85, 0xB1)));
        const __m256 z96 = _mm256_fnmadd_ps(z95, _ZW0_c, z54);
        const __m256 z97 = _mm256_add_ps(z54, z95);
        const __m256 z102 = _mm256_fmadd_ps(_ZW2_c, z92, _mm256_mul_ps(_ZW2_s, _mm256_permute_ps(z92, 0xB1)));
        const __m256 z103 = _mm256_fnmadd_ps(z102, _ZW0_c, z61);
        const __m256 z104 = _mm256_add_ps(z61, z102);
        const __m256 z106 = _mm256_fmadd_ps(_ZW0_s, _mm256_permute_ps(z80, 0xB1), z49);
        const __m256 z107 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z80, 0xB1), z49);
        const __m256 z108 = _mm256_fmadd_ps(_ZW3_c, z84, _mm256_mul_ps(_ZW3_s, _mm256_permute_ps(z84, 0xB1)));
        const __m256 z109 = _mm256_fnmadd_ps(z108, _ZW0_c, z53);
        const __m256 z110 = _mm256_add_ps(z53, z108);
        const __m256 z115 = _mm256_fmadd_ps(_ZW4_c, z91, _mm256_mul_ps(_ZW4_s, _mm256_permute_ps(z91, 0xB1)));
        const __m256 z116 = _mm256_fnmadd_ps(z115, _ZW0_c, z60);
        const __m256 z117 = _mm256_add_ps(z60, z115);
        const __m256 z99 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z88, 0xB1), z88);
        const __m256 z100 = _mm256_fnmadd_ps(_mm256_set1_ps(0.707106769f), z99, z57);
        const __m256 z101 = _mm256_fmadd_ps(_mm256_set1_ps(0.707106769f), z99, z57);
        const __m256 z112 = _mm256_fnmadd_ps(z87, _ZW0_c, z111);
        const __m256 z113 = _mm256_fnmadd_ps(_mm256_set1_ps(0.707106769f), z112, z56);
        const __m256 z114 = _mm256_fmadd_ps(_mm256_set1_ps(0.707106769f), z112, z56);
        _mm256_storeu_ps(&zout[2*((size_t)0*OLs + k)], z94);
        _mm256_storeu_ps(&zout[2*((size_t)1*OLs + k)], z97);
        _mm256_storeu_ps(&zout[2*((size_t)2*OLs + k)], z101);
        _mm256_storeu_ps(&zout[2*((size_t)3*OLs + k)], z104);
        _mm256_storeu_ps(&zout[2*((size_t)4*OLs + k)], z107);
        _mm256_storeu_ps(&zout[2*((size_t)5*OLs + k)], z110);
        _mm256_storeu_ps(&zout[2*((size_t)6*OLs + k)], z114);
        _mm256_storeu_ps(&zout[2*((size_t)7*OLs + k)], z117);
        _mm256_storeu_ps(&zout[2*((size_t)8*OLs + k)], z93);
        _mm256_storeu_ps(&zout[2*((size_t)9*OLs + k)], z96);
        _mm256_storeu_ps(&zout[2*((size_t)10*OLs + k)], z100);
        _mm256_storeu_ps(&zout[2*((size_t)11*OLs + k)], z103);
        _mm256_storeu_ps(&zout[2*((size_t)12*OLs + k)], z106);
        _mm256_storeu_ps(&zout[2*((size_t)13*OLs + k)], z109);
        _mm256_storeu_ps(&zout[2*((size_t)14*OLs + k)], z113);
        _mm256_storeu_ps(&zout[2*((size_t)15*OLs + k)], z116);
    }
    if (k + 2 <= count) {  /* FP32 tail: one 128-bit pass, 2 complex */
        const float *twp = tw_re + (k / 4) * (size_t)240 + 2 * (k % 4);
        const __m128 z0 = _mm_loadu_ps(&zin[2*((size_t)0*Ls + k)]);
        const __m128 z1 = _mm_loadu_ps(&zin[2*((size_t)1*Ls + k)]);
        const __m128 z3 = _mm_loadu_ps(&zin[2*((size_t)2*Ls + k)]);
        const __m128 z5 = _mm_loadu_ps(&zin[2*((size_t)3*Ls + k)]);
        const __m128 z7 = _mm_loadu_ps(&zin[2*((size_t)4*Ls + k)]);
        const __m128 z9 = _mm_loadu_ps(&zin[2*((size_t)5*Ls + k)]);
        const __m128 z11 = _mm_loadu_ps(&zin[2*((size_t)6*Ls + k)]);
        const __m128 z13 = _mm_loadu_ps(&zin[2*((size_t)7*Ls + k)]);
        const __m128 z15 = _mm_loadu_ps(&zin[2*((size_t)8*Ls + k)]);
        const __m128 z17 = _mm_loadu_ps(&zin[2*((size_t)9*Ls + k)]);
        const __m128 z19 = _mm_loadu_ps(&zin[2*((size_t)10*Ls + k)]);
        const __m128 z21 = _mm_loadu_ps(&zin[2*((size_t)11*Ls + k)]);
        const __m128 z23 = _mm_loadu_ps(&zin[2*((size_t)12*Ls + k)]);
        const __m128 z25 = _mm_loadu_ps(&zin[2*((size_t)13*Ls + k)]);
        const __m128 z27 = _mm_loadu_ps(&zin[2*((size_t)14*Ls + k)]);
        const __m128 z29 = _mm_loadu_ps(&zin[2*((size_t)15*Ls + k)]);
        const __m128 z2 = _mm_fmadd_ps(_mm_loadu_ps(&twp[0]), z1, _mm_mul_ps(_mm_loadu_ps(&twp[8]), _mm_permute_ps(z1, 0xB1)));
        const __m128 z4 = _mm_fmadd_ps(_mm_loadu_ps(&twp[16]), z3, _mm_mul_ps(_mm_loadu_ps(&twp[24]), _mm_permute_ps(z3, 0xB1)));
        const __m128 z6 = _mm_fmadd_ps(_mm_loadu_ps(&twp[32]), z5, _mm_mul_ps(_mm_loadu_ps(&twp[40]), _mm_permute_ps(z5, 0xB1)));
        const __m128 z8 = _mm_fmadd_ps(_mm_loadu_ps(&twp[48]), z7, _mm_mul_ps(_mm_loadu_ps(&twp[56]), _mm_permute_ps(z7, 0xB1)));
        const __m128 z10 = _mm_fmadd_ps(_mm_loadu_ps(&twp[64]), z9, _mm_mul_ps(_mm_loadu_ps(&twp[72]), _mm_permute_ps(z9, 0xB1)));
        const __m128 z12 = _mm_fmadd_ps(_mm_loadu_ps(&twp[80]), z11, _mm_mul_ps(_mm_loadu_ps(&twp[88]), _mm_permute_ps(z11, 0xB1)));
        const __m128 z14 = _mm_fmadd_ps(_mm_loadu_ps(&twp[96]), z13, _mm_mul_ps(_mm_loadu_ps(&twp[104]), _mm_permute_ps(z13, 0xB1)));
        const __m128 z16 = _mm_fmadd_ps(_mm_loadu_ps(&twp[112]), z15, _mm_mul_ps(_mm_loadu_ps(&twp[120]), _mm_permute_ps(z15, 0xB1)));
        const __m128 z31 = _mm_fnmadd_ps(z16, _ZW5_c, z0);
        const __m128 z32 = _mm_add_ps(z0, z16);
        const __m128 z18 = _mm_fmadd_ps(_mm_loadu_ps(&twp[128]), z17, _mm_mul_ps(_mm_loadu_ps(&twp[136]), _mm_permute_ps(z17, 0xB1)));
        const __m128 z63 = _mm_fmadd_ps(z18, _ZW5_c, z2);
        const __m128 z62 = _mm_sub_ps(z2, z18);
        const __m128 z20 = _mm_fmadd_ps(_mm_loadu_ps(&twp[144]), z19, _mm_mul_ps(_mm_loadu_ps(&twp[152]), _mm_permute_ps(z19, 0xB1)));
        const __m128 z40 = _mm_fnmadd_ps(z20, _ZW5_c, z4);
        const __m128 z41 = _mm_add_ps(z4, z20);
        const __m128 z22 = _mm_fmadd_ps(_mm_loadu_ps(&twp[160]), z21, _mm_mul_ps(_mm_loadu_ps(&twp[168]), _mm_permute_ps(z21, 0xB1)));
        const __m128 z71 = _mm_fnmadd_ps(z22, _ZW5_c, z6);
        const __m128 z72 = _mm_add_ps(z6, z22);
        const __m128 z24 = _mm_fmadd_ps(_mm_loadu_ps(&twp[176]), z23, _mm_mul_ps(_mm_loadu_ps(&twp[184]), _mm_permute_ps(z23, 0xB1)));
        const __m128 z33 = _mm_fnmadd_ps(z24, _ZW5_c, z8);
        const __m128 z34 = _mm_add_ps(z8, z24);
        const __m128 z35 = _mm_fnmadd_ps(z34, _ZW5_c, z32);
        const __m128 z36 = _mm_add_ps(z32, z34);
        const __m128 z38 = _mm_fmadd_ps(_ZW5_s, _mm_permute_ps(z33, 0xB1), z31);
        const __m128 z39 = _mm_fnmadd_ps(_ZW5_s, _mm_permute_ps(z33, 0xB1), z31);
        const __m128 z26 = _mm_fmadd_ps(_mm_loadu_ps(&twp[192]), z25, _mm_mul_ps(_mm_loadu_ps(&twp[200]), _mm_permute_ps(z25, 0xB1)));
        const __m128 z64 = _mm_fnmadd_ps(z26, _ZW5_c, z10);
        const __m128 z65 = _mm_add_ps(z10, z26);
        const __m128 z66 = _mm_fnmadd_ps(z65, _ZW5_c, z63);
        const __m128 z67 = _mm_add_ps(z63, z65);
        const __m128 z69 = _mm_fmadd_ps(_ZW5_s, _mm_permute_ps(z64, 0xB1), z62);
        const __m128 z70 = _mm_fnmadd_ps(_ZW5_s, _mm_permute_ps(z64, 0xB1), z62);
        const __m128 z28 = _mm_fmadd_ps(_mm_loadu_ps(&twp[208]), z27, _mm_mul_ps(_mm_loadu_ps(&twp[216]), _mm_permute_ps(z27, 0xB1)));
        const __m128 z42 = _mm_fnmadd_ps(z28, _ZW5_c, z12);
        const __m128 z43 = _mm_add_ps(z12, z28);
        const __m128 z47 = _mm_fmadd_ps(_ZW5_s, _mm_permute_ps(z42, 0xB1), z40);
        const __m128 z48 = _mm_fnmadd_ps(_ZW5_s, _mm_permute_ps(z42, 0xB1), z40);
        const __m128 z44 = _mm_fnmadd_ps(z43, _ZW5_c, z41);
        const __m128 z58 = _mm_xor_ps(_mm_permute_ps(z47, 0xB1), _M_IM_n);
        const __m128 z45 = _mm_add_ps(z41, z43);
        const __m128 z52 = _mm_fnmadd_ps(_ZW5_s, _mm_permute_ps(z48, 0xB1), z48);
        const __m128 z59 = _mm_fnmadd_ps(z47, _ZW5_c, z58);
        const __m128 z49 = _mm_sub_ps(z36, z45);
        const __m128 z50 = _mm_fmadd_ps(z45, _ZW5_c, z36);
        const __m128 z53 = _mm_fnmadd_ps(_mm_set1_ps(0.707106769f), z52, z39);
        const __m128 z54 = _mm_fmadd_ps(_mm_set1_ps(0.707106769f), z52, z39);
        const __m128 z56 = _mm_fmadd_ps(_ZW5_s, _mm_permute_ps(z44, 0xB1), z35);
        const __m128 z57 = _mm_fnmadd_ps(_ZW5_s, _mm_permute_ps(z44, 0xB1), z35);
        const __m128 z60 = _mm_fnmadd_ps(_mm_set1_ps(0.707106769f), z59, z38);
        const __m128 z61 = _mm_fmadd_ps(_mm_set1_ps(0.707106769f), z59, z38);
        const __m128 z30 = _mm_fmadd_ps(_mm_loadu_ps(&twp[224]), z29, _mm_mul_ps(_mm_loadu_ps(&twp[232]), _mm_permute_ps(z29, 0xB1)));
        const __m128 z73 = _mm_sub_ps(z14, z30);
        const __m128 z74 = _mm_fmadd_ps(z30, _ZW5_c, z14);
        const __m128 z75 = _mm_sub_ps(z72, z74);
        const __m128 z78 = _mm_fmadd_ps(_ZW5_s, _mm_permute_ps(z73, 0xB1), z71);
        const __m128 z79 = _mm_fnmadd_ps(_ZW5_s, _mm_permute_ps(z73, 0xB1), z71);
        const __m128 z89 = _mm_xor_ps(_mm_permute_ps(z78, 0xB1), _M_IM_n);
        const __m128 z76 = _mm_fmadd_ps(z74, _ZW5_c, z72);
        const __m128 z83 = _mm_fnmadd_ps(_ZW5_s, _mm_permute_ps(z79, 0xB1), z79);
        const __m128 z87 = _mm_fmadd_ps(_ZW5_s, _mm_permute_ps(z75, 0xB1), z66);
        const __m128 z88 = _mm_fnmadd_ps(_ZW5_s, _mm_permute_ps(z75, 0xB1), z66);
        const __m128 z90 = _mm_sub_ps(z89, z78);
        const __m128 z80 = _mm_fnmadd_ps(z76, _ZW5_c, z67);
        const __m128 z84 = _mm_fnmadd_ps(_mm_set1_ps(0.707106769f), z83, z70);
        const __m128 z85 = _mm_fmadd_ps(_mm_set1_ps(0.707106769f), z83, z70);
        const __m128 z91 = _mm_fnmadd_ps(_mm_set1_ps(0.707106769f), z90, z69);
        const __m128 z92 = _mm_fmadd_ps(_mm_set1_ps(0.707106769f), z90, z69);
        const __m128 z111 = _mm_xor_ps(_mm_permute_ps(z87, 0xB1), _M_IM_n);
        const __m128 z81 = _mm_add_ps(z67, z76);
        const __m128 z93 = _mm_fnmadd_ps(z81, _ZW5_c, z50);
        const __m128 z94 = _mm_add_ps(z50, z81);
        const __m128 z95 = _mm_fmadd_ps(_ZW6_c, z85, _mm_mul_ps(_ZW6_s, _mm_permute_ps(z85, 0xB1)));
        const __m128 z96 = _mm_fnmadd_ps(z95, _ZW5_c, z54);
        const __m128 z97 = _mm_add_ps(z54, z95);
        const __m128 z102 = _mm_fmadd_ps(_ZW7_c, z92, _mm_mul_ps(_ZW7_s, _mm_permute_ps(z92, 0xB1)));
        const __m128 z103 = _mm_fnmadd_ps(z102, _ZW5_c, z61);
        const __m128 z104 = _mm_add_ps(z61, z102);
        const __m128 z106 = _mm_fmadd_ps(_ZW5_s, _mm_permute_ps(z80, 0xB1), z49);
        const __m128 z107 = _mm_fnmadd_ps(_ZW5_s, _mm_permute_ps(z80, 0xB1), z49);
        const __m128 z108 = _mm_fmadd_ps(_ZW8_c, z84, _mm_mul_ps(_ZW8_s, _mm_permute_ps(z84, 0xB1)));
        const __m128 z109 = _mm_fnmadd_ps(z108, _ZW5_c, z53);
        const __m128 z110 = _mm_add_ps(z53, z108);
        const __m128 z115 = _mm_fmadd_ps(_ZW9_c, z91, _mm_mul_ps(_ZW9_s, _mm_permute_ps(z91, 0xB1)));
        const __m128 z116 = _mm_fnmadd_ps(z115, _ZW5_c, z60);
        const __m128 z117 = _mm_add_ps(z60, z115);
        const __m128 z99 = _mm_fnmadd_ps(_ZW5_s, _mm_permute_ps(z88, 0xB1), z88);
        const __m128 z100 = _mm_fnmadd_ps(_mm_set1_ps(0.707106769f), z99, z57);
        const __m128 z101 = _mm_fmadd_ps(_mm_set1_ps(0.707106769f), z99, z57);
        const __m128 z112 = _mm_fnmadd_ps(z87, _ZW5_c, z111);
        const __m128 z113 = _mm_fnmadd_ps(_mm_set1_ps(0.707106769f), z112, z56);
        const __m128 z114 = _mm_fmadd_ps(_mm_set1_ps(0.707106769f), z112, z56);
        _mm_storeu_ps(&zout[2*((size_t)0*OLs + k)], z94);
        _mm_storeu_ps(&zout[2*((size_t)1*OLs + k)], z97);
        _mm_storeu_ps(&zout[2*((size_t)2*OLs + k)], z101);
        _mm_storeu_ps(&zout[2*((size_t)3*OLs + k)], z104);
        _mm_storeu_ps(&zout[2*((size_t)4*OLs + k)], z107);
        _mm_storeu_ps(&zout[2*((size_t)5*OLs + k)], z110);
        _mm_storeu_ps(&zout[2*((size_t)6*OLs + k)], z114);
        _mm_storeu_ps(&zout[2*((size_t)7*OLs + k)], z117);
        _mm_storeu_ps(&zout[2*((size_t)8*OLs + k)], z93);
        _mm_storeu_ps(&zout[2*((size_t)9*OLs + k)], z96);
        _mm_storeu_ps(&zout[2*((size_t)10*OLs + k)], z100);
        _mm_storeu_ps(&zout[2*((size_t)11*OLs + k)], z103);
        _mm_storeu_ps(&zout[2*((size_t)12*OLs + k)], z106);
        _mm_storeu_ps(&zout[2*((size_t)13*OLs + k)], z109);
        _mm_storeu_ps(&zout[2*((size_t)14*OLs + k)], z113);
        _mm_storeu_ps(&zout[2*((size_t)15*OLs + k)], z116);
        k += 2;
    }
    if (k < count) {  /* FP32 tail: one 64-bit pass, the last complex */
        const float *twp = tw_re + (k / 4) * (size_t)240 + 2 * (k % 4);
        const __m128 z0 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)0*Ls + k)]));
        const __m128 z1 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)1*Ls + k)]));
        const __m128 z3 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)2*Ls + k)]));
        const __m128 z5 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)3*Ls + k)]));
        const __m128 z7 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)4*Ls + k)]));
        const __m128 z9 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)5*Ls + k)]));
        const __m128 z11 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)6*Ls + k)]));
        const __m128 z13 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)7*Ls + k)]));
        const __m128 z15 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)8*Ls + k)]));
        const __m128 z17 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)9*Ls + k)]));
        const __m128 z19 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)10*Ls + k)]));
        const __m128 z21 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)11*Ls + k)]));
        const __m128 z23 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)12*Ls + k)]));
        const __m128 z25 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)13*Ls + k)]));
        const __m128 z27 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)14*Ls + k)]));
        const __m128 z29 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)15*Ls + k)]));
        const __m128 z2 = _mm_fmadd_ps(_mm_castsi128_ps(_mm_loadu_si64(&twp[0])), z1, _mm_mul_ps(_mm_castsi128_ps(_mm_loadu_si64(&twp[8])), _mm_permute_ps(z1, 0xB1)));
        const __m128 z4 = _mm_fmadd_ps(_mm_castsi128_ps(_mm_loadu_si64(&twp[16])), z3, _mm_mul_ps(_mm_castsi128_ps(_mm_loadu_si64(&twp[24])), _mm_permute_ps(z3, 0xB1)));
        const __m128 z6 = _mm_fmadd_ps(_mm_castsi128_ps(_mm_loadu_si64(&twp[32])), z5, _mm_mul_ps(_mm_castsi128_ps(_mm_loadu_si64(&twp[40])), _mm_permute_ps(z5, 0xB1)));
        const __m128 z8 = _mm_fmadd_ps(_mm_castsi128_ps(_mm_loadu_si64(&twp[48])), z7, _mm_mul_ps(_mm_castsi128_ps(_mm_loadu_si64(&twp[56])), _mm_permute_ps(z7, 0xB1)));
        const __m128 z10 = _mm_fmadd_ps(_mm_castsi128_ps(_mm_loadu_si64(&twp[64])), z9, _mm_mul_ps(_mm_castsi128_ps(_mm_loadu_si64(&twp[72])), _mm_permute_ps(z9, 0xB1)));
        const __m128 z12 = _mm_fmadd_ps(_mm_castsi128_ps(_mm_loadu_si64(&twp[80])), z11, _mm_mul_ps(_mm_castsi128_ps(_mm_loadu_si64(&twp[88])), _mm_permute_ps(z11, 0xB1)));
        const __m128 z14 = _mm_fmadd_ps(_mm_castsi128_ps(_mm_loadu_si64(&twp[96])), z13, _mm_mul_ps(_mm_castsi128_ps(_mm_loadu_si64(&twp[104])), _mm_permute_ps(z13, 0xB1)));
        const __m128 z16 = _mm_fmadd_ps(_mm_castsi128_ps(_mm_loadu_si64(&twp[112])), z15, _mm_mul_ps(_mm_castsi128_ps(_mm_loadu_si64(&twp[120])), _mm_permute_ps(z15, 0xB1)));
        const __m128 z31 = _mm_fnmadd_ps(z16, _ZW10_c, z0);
        const __m128 z32 = _mm_add_ps(z0, z16);
        const __m128 z18 = _mm_fmadd_ps(_mm_castsi128_ps(_mm_loadu_si64(&twp[128])), z17, _mm_mul_ps(_mm_castsi128_ps(_mm_loadu_si64(&twp[136])), _mm_permute_ps(z17, 0xB1)));
        const __m128 z63 = _mm_fmadd_ps(z18, _ZW10_c, z2);
        const __m128 z62 = _mm_sub_ps(z2, z18);
        const __m128 z20 = _mm_fmadd_ps(_mm_castsi128_ps(_mm_loadu_si64(&twp[144])), z19, _mm_mul_ps(_mm_castsi128_ps(_mm_loadu_si64(&twp[152])), _mm_permute_ps(z19, 0xB1)));
        const __m128 z40 = _mm_fnmadd_ps(z20, _ZW10_c, z4);
        const __m128 z41 = _mm_add_ps(z4, z20);
        const __m128 z22 = _mm_fmadd_ps(_mm_castsi128_ps(_mm_loadu_si64(&twp[160])), z21, _mm_mul_ps(_mm_castsi128_ps(_mm_loadu_si64(&twp[168])), _mm_permute_ps(z21, 0xB1)));
        const __m128 z71 = _mm_fnmadd_ps(z22, _ZW10_c, z6);
        const __m128 z72 = _mm_add_ps(z6, z22);
        const __m128 z24 = _mm_fmadd_ps(_mm_castsi128_ps(_mm_loadu_si64(&twp[176])), z23, _mm_mul_ps(_mm_castsi128_ps(_mm_loadu_si64(&twp[184])), _mm_permute_ps(z23, 0xB1)));
        const __m128 z33 = _mm_fnmadd_ps(z24, _ZW10_c, z8);
        const __m128 z34 = _mm_add_ps(z8, z24);
        const __m128 z35 = _mm_fnmadd_ps(z34, _ZW10_c, z32);
        const __m128 z36 = _mm_add_ps(z32, z34);
        const __m128 z38 = _mm_fmadd_ps(_ZW10_s, _mm_permute_ps(z33, 0xB1), z31);
        const __m128 z39 = _mm_fnmadd_ps(_ZW10_s, _mm_permute_ps(z33, 0xB1), z31);
        const __m128 z26 = _mm_fmadd_ps(_mm_castsi128_ps(_mm_loadu_si64(&twp[192])), z25, _mm_mul_ps(_mm_castsi128_ps(_mm_loadu_si64(&twp[200])), _mm_permute_ps(z25, 0xB1)));
        const __m128 z64 = _mm_fnmadd_ps(z26, _ZW10_c, z10);
        const __m128 z65 = _mm_add_ps(z10, z26);
        const __m128 z66 = _mm_fnmadd_ps(z65, _ZW10_c, z63);
        const __m128 z67 = _mm_add_ps(z63, z65);
        const __m128 z69 = _mm_fmadd_ps(_ZW10_s, _mm_permute_ps(z64, 0xB1), z62);
        const __m128 z70 = _mm_fnmadd_ps(_ZW10_s, _mm_permute_ps(z64, 0xB1), z62);
        const __m128 z28 = _mm_fmadd_ps(_mm_castsi128_ps(_mm_loadu_si64(&twp[208])), z27, _mm_mul_ps(_mm_castsi128_ps(_mm_loadu_si64(&twp[216])), _mm_permute_ps(z27, 0xB1)));
        const __m128 z42 = _mm_fnmadd_ps(z28, _ZW10_c, z12);
        const __m128 z43 = _mm_add_ps(z12, z28);
        const __m128 z47 = _mm_fmadd_ps(_ZW10_s, _mm_permute_ps(z42, 0xB1), z40);
        const __m128 z48 = _mm_fnmadd_ps(_ZW10_s, _mm_permute_ps(z42, 0xB1), z40);
        const __m128 z44 = _mm_fnmadd_ps(z43, _ZW10_c, z41);
        const __m128 z58 = _mm_xor_ps(_mm_permute_ps(z47, 0xB1), _M_IM_n);
        const __m128 z45 = _mm_add_ps(z41, z43);
        const __m128 z52 = _mm_fnmadd_ps(_ZW10_s, _mm_permute_ps(z48, 0xB1), z48);
        const __m128 z59 = _mm_fnmadd_ps(z47, _ZW10_c, z58);
        const __m128 z49 = _mm_sub_ps(z36, z45);
        const __m128 z50 = _mm_fmadd_ps(z45, _ZW10_c, z36);
        const __m128 z53 = _mm_fnmadd_ps(_mm_set1_ps(0.707106769f), z52, z39);
        const __m128 z54 = _mm_fmadd_ps(_mm_set1_ps(0.707106769f), z52, z39);
        const __m128 z56 = _mm_fmadd_ps(_ZW10_s, _mm_permute_ps(z44, 0xB1), z35);
        const __m128 z57 = _mm_fnmadd_ps(_ZW10_s, _mm_permute_ps(z44, 0xB1), z35);
        const __m128 z60 = _mm_fnmadd_ps(_mm_set1_ps(0.707106769f), z59, z38);
        const __m128 z61 = _mm_fmadd_ps(_mm_set1_ps(0.707106769f), z59, z38);
        const __m128 z30 = _mm_fmadd_ps(_mm_castsi128_ps(_mm_loadu_si64(&twp[224])), z29, _mm_mul_ps(_mm_castsi128_ps(_mm_loadu_si64(&twp[232])), _mm_permute_ps(z29, 0xB1)));
        const __m128 z73 = _mm_sub_ps(z14, z30);
        const __m128 z74 = _mm_fmadd_ps(z30, _ZW10_c, z14);
        const __m128 z75 = _mm_sub_ps(z72, z74);
        const __m128 z78 = _mm_fmadd_ps(_ZW10_s, _mm_permute_ps(z73, 0xB1), z71);
        const __m128 z79 = _mm_fnmadd_ps(_ZW10_s, _mm_permute_ps(z73, 0xB1), z71);
        const __m128 z89 = _mm_xor_ps(_mm_permute_ps(z78, 0xB1), _M_IM_n);
        const __m128 z76 = _mm_fmadd_ps(z74, _ZW10_c, z72);
        const __m128 z83 = _mm_fnmadd_ps(_ZW10_s, _mm_permute_ps(z79, 0xB1), z79);
        const __m128 z87 = _mm_fmadd_ps(_ZW10_s, _mm_permute_ps(z75, 0xB1), z66);
        const __m128 z88 = _mm_fnmadd_ps(_ZW10_s, _mm_permute_ps(z75, 0xB1), z66);
        const __m128 z90 = _mm_sub_ps(z89, z78);
        const __m128 z80 = _mm_fnmadd_ps(z76, _ZW10_c, z67);
        const __m128 z84 = _mm_fnmadd_ps(_mm_set1_ps(0.707106769f), z83, z70);
        const __m128 z85 = _mm_fmadd_ps(_mm_set1_ps(0.707106769f), z83, z70);
        const __m128 z91 = _mm_fnmadd_ps(_mm_set1_ps(0.707106769f), z90, z69);
        const __m128 z92 = _mm_fmadd_ps(_mm_set1_ps(0.707106769f), z90, z69);
        const __m128 z111 = _mm_xor_ps(_mm_permute_ps(z87, 0xB1), _M_IM_n);
        const __m128 z81 = _mm_add_ps(z67, z76);
        const __m128 z93 = _mm_fnmadd_ps(z81, _ZW10_c, z50);
        const __m128 z94 = _mm_add_ps(z50, z81);
        const __m128 z95 = _mm_fmadd_ps(_ZW11_c, z85, _mm_mul_ps(_ZW11_s, _mm_permute_ps(z85, 0xB1)));
        const __m128 z96 = _mm_fnmadd_ps(z95, _ZW10_c, z54);
        const __m128 z97 = _mm_add_ps(z54, z95);
        const __m128 z102 = _mm_fmadd_ps(_ZW12_c, z92, _mm_mul_ps(_ZW12_s, _mm_permute_ps(z92, 0xB1)));
        const __m128 z103 = _mm_fnmadd_ps(z102, _ZW10_c, z61);
        const __m128 z104 = _mm_add_ps(z61, z102);
        const __m128 z106 = _mm_fmadd_ps(_ZW10_s, _mm_permute_ps(z80, 0xB1), z49);
        const __m128 z107 = _mm_fnmadd_ps(_ZW10_s, _mm_permute_ps(z80, 0xB1), z49);
        const __m128 z108 = _mm_fmadd_ps(_ZW13_c, z84, _mm_mul_ps(_ZW13_s, _mm_permute_ps(z84, 0xB1)));
        const __m128 z109 = _mm_fnmadd_ps(z108, _ZW10_c, z53);
        const __m128 z110 = _mm_add_ps(z53, z108);
        const __m128 z115 = _mm_fmadd_ps(_ZW14_c, z91, _mm_mul_ps(_ZW14_s, _mm_permute_ps(z91, 0xB1)));
        const __m128 z116 = _mm_fnmadd_ps(z115, _ZW10_c, z60);
        const __m128 z117 = _mm_add_ps(z60, z115);
        const __m128 z99 = _mm_fnmadd_ps(_ZW10_s, _mm_permute_ps(z88, 0xB1), z88);
        const __m128 z100 = _mm_fnmadd_ps(_mm_set1_ps(0.707106769f), z99, z57);
        const __m128 z101 = _mm_fmadd_ps(_mm_set1_ps(0.707106769f), z99, z57);
        const __m128 z112 = _mm_fnmadd_ps(z87, _ZW10_c, z111);
        const __m128 z113 = _mm_fnmadd_ps(_mm_set1_ps(0.707106769f), z112, z56);
        const __m128 z114 = _mm_fmadd_ps(_mm_set1_ps(0.707106769f), z112, z56);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)0*OLs + k)], z94);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)1*OLs + k)], z97);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)2*OLs + k)], z101);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)3*OLs + k)], z104);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)4*OLs + k)], z107);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)5*OLs + k)], z110);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)6*OLs + k)], z114);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)7*OLs + k)], z117);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)8*OLs + k)], z93);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)9*OLs + k)], z96);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)10*OLs + k)], z100);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)11*OLs + k)], z103);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)12*OLs + k)], z106);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)13*OLs + k)], z109);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)14*OLs + k)], z113);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)15*OLs + k)], z116);
    }
}
