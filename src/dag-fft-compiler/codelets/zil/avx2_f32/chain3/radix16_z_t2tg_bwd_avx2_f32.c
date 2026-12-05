/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix16_z_t2tg_bwd_avx2_f32 - a 16-point backward DFT with twiddles, stored transposed with its
 * outputs a stride apart.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns k: the backward DFT of the 16 legs zin[2*(l*Ls + k)] is taken,
 *   and then output p, for p = 1..15, is multiplied by its twiddle. Output p of column k goes to
 *   zout[2*(k*OLs + p*OGs)]. The outputs of one column stand OGs apart: this is a middle stage of
 *   a backward chain, and the next stage reads its legs at that stride. The backward DFT is not
 *   normalized.
 *   tw_re is a stream of twiddle records, one set for each group of 4 columns: for each leg 1..15
 *   one record of 16 values, the cosines of the columns, each twice, and then their sines with
 *   alternating sign, [c c ..][-s +s ..]. A set is 240 values, and the kernel reads the set of
 *   its group of columns. A twiddle costs one fused multiply-add and one swap of the real and the
 *   imaginary parts. The caller passes the conjugated table: the conjugation is in the table, not
 *   in the kernel. tw_im is not used.
 *   Any count of at least 1. The main loop takes 4 columns for each iteration; what it leaves:
 *   one column at a time, 64 bits for each leg.
 *
 * Figures, one iteration of the main loop: 4 columns
 *   register width         256 bits (ymm): 8 floats in a register, 16 registers
 *   arithmetic             111: 41 add/sub, 19 mul, 48 fused multiply-add, 3 sign flips
 *   shuffles               71
 *   loads / stores         46 / 0
 *   other operations       64
 *   values alive at once   18 at most, in the order written
 *   stack, GCC 16.2 -O3    10 stores, 12 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 16 --cil-t2 --cil-turnst-gs --cil-bwd --isa avx2_f32 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m256 _M_RE = { -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f };  /* negate re lanes: x*(+i) */
static const __m128 _M_RE_n = { -0.0f, 0.0f, -0.0f, 0.0f };  /* 128-bit tail twin (both narrow arms) */
static const __m256 _ZW0_c = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m256 _ZW0_s = { -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f };
static const __m256 _ZW1_c = { 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f };
static const __m256 _ZW1_s = { -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f };
static const __m256 _ZW2_c = { 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f };
static const __m256 _ZW2_s = { -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f };
static const __m256 _ZW3_c = { -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f };
static const __m256 _ZW3_s = { -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f };
static const __m256 _ZW4_c = { -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f };
static const __m256 _ZW4_s = { -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f };
static const __m128 _ZW5_c = { 1.0f, 1.0f };
static const __m128 _ZW5_s = { -1.0f, 1.0f };
static const __m128 _ZW6_c = { 0.923879504f, 0.923879504f };
static const __m128 _ZW6_s = { -0.382683426f, 0.382683426f };
static const __m128 _ZW7_c = { 0.382683426f, 0.382683426f };
static const __m128 _ZW7_s = { -0.923879504f, 0.923879504f };
static const __m128 _ZW8_c = { -0.382683426f, -0.382683426f };
static const __m128 _ZW8_s = { -0.923879504f, 0.923879504f };
static const __m128 _ZW9_c = { -0.923879504f, -0.923879504f };
static const __m128 _ZW9_s = { -0.382683426f, 0.382683426f };

__attribute__((target("avx2,fma")))
void radix16_z_t2tg_bwd_avx2_f32(
    const float * __restrict__ zin,
    const float * __restrict__ zin_unused,
    float       * __restrict__ zout,
    float       * __restrict__ zout_unused,
    const float * tw_re, const float * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im; (void)Gs;
    size_t k = 0;
    for (; k + 4 <= count; k += 4) {
        const float *twp = tw_re + (k / 4) * (size_t)240;
        const __m256 z0 = _mm256_loadu_ps(&zin[2*((size_t)0*Ls + k)]);
        const __m256 z1 = _mm256_loadu_ps(&zin[2*((size_t)1*Ls + k)]);
        const __m256 z2 = _mm256_loadu_ps(&zin[2*((size_t)2*Ls + k)]);
        const __m256 z3 = _mm256_loadu_ps(&zin[2*((size_t)3*Ls + k)]);
        const __m256 z4 = _mm256_loadu_ps(&zin[2*((size_t)4*Ls + k)]);
        const __m256 z5 = _mm256_loadu_ps(&zin[2*((size_t)5*Ls + k)]);
        const __m256 z6 = _mm256_loadu_ps(&zin[2*((size_t)6*Ls + k)]);
        const __m256 z7 = _mm256_loadu_ps(&zin[2*((size_t)7*Ls + k)]);
        const __m256 z8 = _mm256_loadu_ps(&zin[2*((size_t)8*Ls + k)]);
        const __m256 z9 = _mm256_loadu_ps(&zin[2*((size_t)9*Ls + k)]);
        const __m256 z10 = _mm256_loadu_ps(&zin[2*((size_t)10*Ls + k)]);
        const __m256 z11 = _mm256_loadu_ps(&zin[2*((size_t)11*Ls + k)]);
        const __m256 z12 = _mm256_loadu_ps(&zin[2*((size_t)12*Ls + k)]);
        const __m256 z13 = _mm256_loadu_ps(&zin[2*((size_t)13*Ls + k)]);
        const __m256 z14 = _mm256_loadu_ps(&zin[2*((size_t)14*Ls + k)]);
        const __m256 z15 = _mm256_loadu_ps(&zin[2*((size_t)15*Ls + k)]);
        const __m256 z16 = _mm256_sub_ps(z0, z8);
        const __m256 z17 = _mm256_add_ps(z0, z8);
        const __m256 z48 = _mm256_add_ps(z1, z9);
        const __m256 z47 = _mm256_sub_ps(z1, z9);
        const __m256 z25 = _mm256_sub_ps(z2, z10);
        const __m256 z26 = _mm256_add_ps(z2, z10);
        const __m256 z56 = _mm256_sub_ps(z3, z11);
        const __m256 z57 = _mm256_add_ps(z3, z11);
        const __m256 z18 = _mm256_sub_ps(z4, z12);
        const __m256 z19 = _mm256_add_ps(z4, z12);
        const __m256 z20 = _mm256_sub_ps(z17, z19);
        const __m256 z21 = _mm256_add_ps(z17, z19);
        const __m256 z23 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z18, 0xB1), z16);
        const __m256 z24 = _mm256_fmadd_ps(_ZW0_s, _mm256_permute_ps(z18, 0xB1), z16);
        const __m256 z49 = _mm256_sub_ps(z5, z13);
        const __m256 z50 = _mm256_add_ps(z5, z13);
        const __m256 z51 = _mm256_sub_ps(z48, z50);
        const __m256 z52 = _mm256_add_ps(z48, z50);
        const __m256 z54 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z49, 0xB1), z47);
        const __m256 z55 = _mm256_fmadd_ps(_ZW0_s, _mm256_permute_ps(z49, 0xB1), z47);
        const __m256 z27 = _mm256_sub_ps(z6, z14);
        const __m256 z28 = _mm256_add_ps(z6, z14);
        const __m256 z32 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z27, 0xB1), z25);
        const __m256 z33 = _mm256_fmadd_ps(_ZW0_s, _mm256_permute_ps(z27, 0xB1), z25);
        const __m256 z29 = _mm256_sub_ps(z26, z28);
        const __m256 z43 = _mm256_xor_ps(_mm256_permute_ps(z32, 0xB1), _M_RE);
        const __m256 z30 = _mm256_add_ps(z26, z28);
        const __m256 z37 = _mm256_fmadd_ps(_ZW0_s, _mm256_permute_ps(z33, 0xB1), z33);
        const __m256 z44 = _mm256_sub_ps(z43, z32);
        const __m256 z34 = _mm256_sub_ps(z21, z30);
        const __m256 z35 = _mm256_add_ps(z21, z30);
        const __m256 z38 = _mm256_fnmadd_ps(_mm256_set1_ps(0.707106769f), z37, z24);
        const __m256 z39 = _mm256_fmadd_ps(_mm256_set1_ps(0.707106769f), z37, z24);
        const __m256 z41 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z29, 0xB1), z20);
        const __m256 z42 = _mm256_fmadd_ps(_ZW0_s, _mm256_permute_ps(z29, 0xB1), z20);
        const __m256 z45 = _mm256_fnmadd_ps(_mm256_set1_ps(0.707106769f), z44, z23);
        const __m256 z46 = _mm256_fmadd_ps(_mm256_set1_ps(0.707106769f), z44, z23);
        const __m256 z58 = _mm256_sub_ps(z7, z15);
        const __m256 z59 = _mm256_add_ps(z7, z15);
        const __m256 z60 = _mm256_sub_ps(z57, z59);
        const __m256 z63 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z58, 0xB1), z56);
        const __m256 z64 = _mm256_fmadd_ps(_ZW0_s, _mm256_permute_ps(z58, 0xB1), z56);
        const __m256 z74 = _mm256_xor_ps(_mm256_permute_ps(z63, 0xB1), _M_RE);
        const __m256 z61 = _mm256_add_ps(z57, z59);
        const __m256 z68 = _mm256_fmadd_ps(_ZW0_s, _mm256_permute_ps(z64, 0xB1), z64);
        const __m256 z72 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z60, 0xB1), z51);
        const __m256 z73 = _mm256_fmadd_ps(_ZW0_s, _mm256_permute_ps(z60, 0xB1), z51);
        const __m256 z75 = _mm256_sub_ps(z74, z63);
        const __m256 z65 = _mm256_sub_ps(z52, z61);
        const __m256 z69 = _mm256_fnmadd_ps(_mm256_set1_ps(0.707106769f), z68, z55);
        const __m256 z70 = _mm256_fmadd_ps(_mm256_set1_ps(0.707106769f), z68, z55);
        const __m256 z76 = _mm256_fnmadd_ps(_mm256_set1_ps(0.707106769f), z75, z54);
        const __m256 z77 = _mm256_fmadd_ps(_mm256_set1_ps(0.707106769f), z75, z54);
        const __m256 z96 = _mm256_xor_ps(_mm256_permute_ps(z72, 0xB1), _M_RE);
        const __m256 z66 = _mm256_add_ps(z52, z61);
        const __m256 z79 = _mm256_add_ps(z35, z66);
        const __m256 z80 = _mm256_fmadd_ps(_ZW1_c, z70, _mm256_mul_ps(_ZW1_s, _mm256_permute_ps(z70, 0xB1)));
        const __m256 z87 = _mm256_fmadd_ps(_ZW2_c, z77, _mm256_mul_ps(_ZW2_s, _mm256_permute_ps(z77, 0xB1)));
        const __m256 z93 = _mm256_fmadd_ps(_ZW3_c, z69, _mm256_mul_ps(_ZW3_s, _mm256_permute_ps(z69, 0xB1)));
        const __m256 z100 = _mm256_fmadd_ps(_ZW4_c, z76, _mm256_mul_ps(_ZW4_s, _mm256_permute_ps(z76, 0xB1)));
        const __m256 z84 = _mm256_fmadd_ps(_ZW0_s, _mm256_permute_ps(z73, 0xB1), z73);
        const __m256 z97 = _mm256_sub_ps(z96, z72);
        const __m256 z78 = _mm256_sub_ps(z35, z66);
        const __m256 z110 = _mm256_fmadd_ps(_mm256_loadu_ps(&twp[112]), z78, _mm256_mul_ps(_mm256_loadu_ps(&twp[120]), _mm256_permute_ps(z78, 0xB1)));
        const __m256 z81 = _mm256_sub_ps(z39, z80);
        const __m256 z111 = _mm256_fmadd_ps(_mm256_loadu_ps(&twp[128]), z81, _mm256_mul_ps(_mm256_loadu_ps(&twp[136]), _mm256_permute_ps(z81, 0xB1)));
        const __m256 z82 = _mm256_add_ps(z39, z80);
        const __m256 z103 = _mm256_fmadd_ps(_mm256_loadu_ps(&twp[0]), z82, _mm256_mul_ps(_mm256_loadu_ps(&twp[8]), _mm256_permute_ps(z82, 0xB1)));
        const __m256 z85 = _mm256_fnmadd_ps(_mm256_set1_ps(0.707106769f), z84, z42);
        const __m256 z112 = _mm256_fmadd_ps(_mm256_loadu_ps(&twp[144]), z85, _mm256_mul_ps(_mm256_loadu_ps(&twp[152]), _mm256_permute_ps(z85, 0xB1)));
        const __m256 z86 = _mm256_fmadd_ps(_mm256_set1_ps(0.707106769f), z84, z42);
        const __m256 z104 = _mm256_fmadd_ps(_mm256_loadu_ps(&twp[16]), z86, _mm256_mul_ps(_mm256_loadu_ps(&twp[24]), _mm256_permute_ps(z86, 0xB1)));
        const __m256 z88 = _mm256_sub_ps(z46, z87);
        const __m256 z113 = _mm256_fmadd_ps(_mm256_loadu_ps(&twp[160]), z88, _mm256_mul_ps(_mm256_loadu_ps(&twp[168]), _mm256_permute_ps(z88, 0xB1)));
        const __m256 z89 = _mm256_add_ps(z46, z87);
        const __m256 z105 = _mm256_fmadd_ps(_mm256_loadu_ps(&twp[32]), z89, _mm256_mul_ps(_mm256_loadu_ps(&twp[40]), _mm256_permute_ps(z89, 0xB1)));
        const __m256 z91 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z65, 0xB1), z34);
        const __m256 z114 = _mm256_fmadd_ps(_mm256_loadu_ps(&twp[176]), z91, _mm256_mul_ps(_mm256_loadu_ps(&twp[184]), _mm256_permute_ps(z91, 0xB1)));
        const __m256 z92 = _mm256_fmadd_ps(_ZW0_s, _mm256_permute_ps(z65, 0xB1), z34);
        const __m256 z106 = _mm256_fmadd_ps(_mm256_loadu_ps(&twp[48]), z92, _mm256_mul_ps(_mm256_loadu_ps(&twp[56]), _mm256_permute_ps(z92, 0xB1)));
        const __m256 z94 = _mm256_sub_ps(z38, z93);
        const __m256 z115 = _mm256_fmadd_ps(_mm256_loadu_ps(&twp[192]), z94, _mm256_mul_ps(_mm256_loadu_ps(&twp[200]), _mm256_permute_ps(z94, 0xB1)));
        const __m256 z95 = _mm256_add_ps(z38, z93);
        const __m256 z107 = _mm256_fmadd_ps(_mm256_loadu_ps(&twp[64]), z95, _mm256_mul_ps(_mm256_loadu_ps(&twp[72]), _mm256_permute_ps(z95, 0xB1)));
        const __m256 z98 = _mm256_fnmadd_ps(_mm256_set1_ps(0.707106769f), z97, z41);
        const __m256 z116 = _mm256_fmadd_ps(_mm256_loadu_ps(&twp[208]), z98, _mm256_mul_ps(_mm256_loadu_ps(&twp[216]), _mm256_permute_ps(z98, 0xB1)));
        const __m256 z99 = _mm256_fmadd_ps(_mm256_set1_ps(0.707106769f), z97, z41);
        const __m256 z108 = _mm256_fmadd_ps(_mm256_loadu_ps(&twp[80]), z99, _mm256_mul_ps(_mm256_loadu_ps(&twp[88]), _mm256_permute_ps(z99, 0xB1)));
        const __m256 z101 = _mm256_sub_ps(z45, z100);
        const __m256 z117 = _mm256_fmadd_ps(_mm256_loadu_ps(&twp[224]), z101, _mm256_mul_ps(_mm256_loadu_ps(&twp[232]), _mm256_permute_ps(z101, 0xB1)));
        const __m256 z102 = _mm256_add_ps(z45, z100);
        const __m256 z109 = _mm256_fmadd_ps(_mm256_loadu_ps(&twp[96]), z102, _mm256_mul_ps(_mm256_loadu_ps(&twp[104]), _mm256_permute_ps(z102, 0xB1)));
        _mm_storel_pi((__m64 *)&zout[2*((size_t)k*OLs + (size_t)0*OGs)], _mm256_castps256_ps128(z79));
        _mm_storeh_pi((__m64 *)&zout[2*(((size_t)k + 1)*OLs + (size_t)0*OGs)], _mm256_castps256_ps128(z79));
        _mm_storel_pi((__m64 *)&zout[2*(((size_t)k + 2)*OLs + (size_t)0*OGs)], _mm256_extractf128_ps(z79, 1));
        _mm_storeh_pi((__m64 *)&zout[2*(((size_t)k + 3)*OLs + (size_t)0*OGs)], _mm256_extractf128_ps(z79, 1));
        _mm_storel_pi((__m64 *)&zout[2*((size_t)k*OLs + (size_t)1*OGs)], _mm256_castps256_ps128(z103));
        _mm_storeh_pi((__m64 *)&zout[2*(((size_t)k + 1)*OLs + (size_t)1*OGs)], _mm256_castps256_ps128(z103));
        _mm_storel_pi((__m64 *)&zout[2*(((size_t)k + 2)*OLs + (size_t)1*OGs)], _mm256_extractf128_ps(z103, 1));
        _mm_storeh_pi((__m64 *)&zout[2*(((size_t)k + 3)*OLs + (size_t)1*OGs)], _mm256_extractf128_ps(z103, 1));
        _mm_storel_pi((__m64 *)&zout[2*((size_t)k*OLs + (size_t)2*OGs)], _mm256_castps256_ps128(z104));
        _mm_storeh_pi((__m64 *)&zout[2*(((size_t)k + 1)*OLs + (size_t)2*OGs)], _mm256_castps256_ps128(z104));
        _mm_storel_pi((__m64 *)&zout[2*(((size_t)k + 2)*OLs + (size_t)2*OGs)], _mm256_extractf128_ps(z104, 1));
        _mm_storeh_pi((__m64 *)&zout[2*(((size_t)k + 3)*OLs + (size_t)2*OGs)], _mm256_extractf128_ps(z104, 1));
        _mm_storel_pi((__m64 *)&zout[2*((size_t)k*OLs + (size_t)3*OGs)], _mm256_castps256_ps128(z105));
        _mm_storeh_pi((__m64 *)&zout[2*(((size_t)k + 1)*OLs + (size_t)3*OGs)], _mm256_castps256_ps128(z105));
        _mm_storel_pi((__m64 *)&zout[2*(((size_t)k + 2)*OLs + (size_t)3*OGs)], _mm256_extractf128_ps(z105, 1));
        _mm_storeh_pi((__m64 *)&zout[2*(((size_t)k + 3)*OLs + (size_t)3*OGs)], _mm256_extractf128_ps(z105, 1));
        _mm_storel_pi((__m64 *)&zout[2*((size_t)k*OLs + (size_t)4*OGs)], _mm256_castps256_ps128(z106));
        _mm_storeh_pi((__m64 *)&zout[2*(((size_t)k + 1)*OLs + (size_t)4*OGs)], _mm256_castps256_ps128(z106));
        _mm_storel_pi((__m64 *)&zout[2*(((size_t)k + 2)*OLs + (size_t)4*OGs)], _mm256_extractf128_ps(z106, 1));
        _mm_storeh_pi((__m64 *)&zout[2*(((size_t)k + 3)*OLs + (size_t)4*OGs)], _mm256_extractf128_ps(z106, 1));
        _mm_storel_pi((__m64 *)&zout[2*((size_t)k*OLs + (size_t)5*OGs)], _mm256_castps256_ps128(z107));
        _mm_storeh_pi((__m64 *)&zout[2*(((size_t)k + 1)*OLs + (size_t)5*OGs)], _mm256_castps256_ps128(z107));
        _mm_storel_pi((__m64 *)&zout[2*(((size_t)k + 2)*OLs + (size_t)5*OGs)], _mm256_extractf128_ps(z107, 1));
        _mm_storeh_pi((__m64 *)&zout[2*(((size_t)k + 3)*OLs + (size_t)5*OGs)], _mm256_extractf128_ps(z107, 1));
        _mm_storel_pi((__m64 *)&zout[2*((size_t)k*OLs + (size_t)6*OGs)], _mm256_castps256_ps128(z108));
        _mm_storeh_pi((__m64 *)&zout[2*(((size_t)k + 1)*OLs + (size_t)6*OGs)], _mm256_castps256_ps128(z108));
        _mm_storel_pi((__m64 *)&zout[2*(((size_t)k + 2)*OLs + (size_t)6*OGs)], _mm256_extractf128_ps(z108, 1));
        _mm_storeh_pi((__m64 *)&zout[2*(((size_t)k + 3)*OLs + (size_t)6*OGs)], _mm256_extractf128_ps(z108, 1));
        _mm_storel_pi((__m64 *)&zout[2*((size_t)k*OLs + (size_t)7*OGs)], _mm256_castps256_ps128(z109));
        _mm_storeh_pi((__m64 *)&zout[2*(((size_t)k + 1)*OLs + (size_t)7*OGs)], _mm256_castps256_ps128(z109));
        _mm_storel_pi((__m64 *)&zout[2*(((size_t)k + 2)*OLs + (size_t)7*OGs)], _mm256_extractf128_ps(z109, 1));
        _mm_storeh_pi((__m64 *)&zout[2*(((size_t)k + 3)*OLs + (size_t)7*OGs)], _mm256_extractf128_ps(z109, 1));
        _mm_storel_pi((__m64 *)&zout[2*((size_t)k*OLs + (size_t)8*OGs)], _mm256_castps256_ps128(z110));
        _mm_storeh_pi((__m64 *)&zout[2*(((size_t)k + 1)*OLs + (size_t)8*OGs)], _mm256_castps256_ps128(z110));
        _mm_storel_pi((__m64 *)&zout[2*(((size_t)k + 2)*OLs + (size_t)8*OGs)], _mm256_extractf128_ps(z110, 1));
        _mm_storeh_pi((__m64 *)&zout[2*(((size_t)k + 3)*OLs + (size_t)8*OGs)], _mm256_extractf128_ps(z110, 1));
        _mm_storel_pi((__m64 *)&zout[2*((size_t)k*OLs + (size_t)9*OGs)], _mm256_castps256_ps128(z111));
        _mm_storeh_pi((__m64 *)&zout[2*(((size_t)k + 1)*OLs + (size_t)9*OGs)], _mm256_castps256_ps128(z111));
        _mm_storel_pi((__m64 *)&zout[2*(((size_t)k + 2)*OLs + (size_t)9*OGs)], _mm256_extractf128_ps(z111, 1));
        _mm_storeh_pi((__m64 *)&zout[2*(((size_t)k + 3)*OLs + (size_t)9*OGs)], _mm256_extractf128_ps(z111, 1));
        _mm_storel_pi((__m64 *)&zout[2*((size_t)k*OLs + (size_t)10*OGs)], _mm256_castps256_ps128(z112));
        _mm_storeh_pi((__m64 *)&zout[2*(((size_t)k + 1)*OLs + (size_t)10*OGs)], _mm256_castps256_ps128(z112));
        _mm_storel_pi((__m64 *)&zout[2*(((size_t)k + 2)*OLs + (size_t)10*OGs)], _mm256_extractf128_ps(z112, 1));
        _mm_storeh_pi((__m64 *)&zout[2*(((size_t)k + 3)*OLs + (size_t)10*OGs)], _mm256_extractf128_ps(z112, 1));
        _mm_storel_pi((__m64 *)&zout[2*((size_t)k*OLs + (size_t)11*OGs)], _mm256_castps256_ps128(z113));
        _mm_storeh_pi((__m64 *)&zout[2*(((size_t)k + 1)*OLs + (size_t)11*OGs)], _mm256_castps256_ps128(z113));
        _mm_storel_pi((__m64 *)&zout[2*(((size_t)k + 2)*OLs + (size_t)11*OGs)], _mm256_extractf128_ps(z113, 1));
        _mm_storeh_pi((__m64 *)&zout[2*(((size_t)k + 3)*OLs + (size_t)11*OGs)], _mm256_extractf128_ps(z113, 1));
        _mm_storel_pi((__m64 *)&zout[2*((size_t)k*OLs + (size_t)12*OGs)], _mm256_castps256_ps128(z114));
        _mm_storeh_pi((__m64 *)&zout[2*(((size_t)k + 1)*OLs + (size_t)12*OGs)], _mm256_castps256_ps128(z114));
        _mm_storel_pi((__m64 *)&zout[2*(((size_t)k + 2)*OLs + (size_t)12*OGs)], _mm256_extractf128_ps(z114, 1));
        _mm_storeh_pi((__m64 *)&zout[2*(((size_t)k + 3)*OLs + (size_t)12*OGs)], _mm256_extractf128_ps(z114, 1));
        _mm_storel_pi((__m64 *)&zout[2*((size_t)k*OLs + (size_t)13*OGs)], _mm256_castps256_ps128(z115));
        _mm_storeh_pi((__m64 *)&zout[2*(((size_t)k + 1)*OLs + (size_t)13*OGs)], _mm256_castps256_ps128(z115));
        _mm_storel_pi((__m64 *)&zout[2*(((size_t)k + 2)*OLs + (size_t)13*OGs)], _mm256_extractf128_ps(z115, 1));
        _mm_storeh_pi((__m64 *)&zout[2*(((size_t)k + 3)*OLs + (size_t)13*OGs)], _mm256_extractf128_ps(z115, 1));
        _mm_storel_pi((__m64 *)&zout[2*((size_t)k*OLs + (size_t)14*OGs)], _mm256_castps256_ps128(z116));
        _mm_storeh_pi((__m64 *)&zout[2*(((size_t)k + 1)*OLs + (size_t)14*OGs)], _mm256_castps256_ps128(z116));
        _mm_storel_pi((__m64 *)&zout[2*(((size_t)k + 2)*OLs + (size_t)14*OGs)], _mm256_extractf128_ps(z116, 1));
        _mm_storeh_pi((__m64 *)&zout[2*(((size_t)k + 3)*OLs + (size_t)14*OGs)], _mm256_extractf128_ps(z116, 1));
        _mm_storel_pi((__m64 *)&zout[2*((size_t)k*OLs + (size_t)15*OGs)], _mm256_castps256_ps128(z117));
        _mm_storeh_pi((__m64 *)&zout[2*(((size_t)k + 1)*OLs + (size_t)15*OGs)], _mm256_castps256_ps128(z117));
        _mm_storel_pi((__m64 *)&zout[2*(((size_t)k + 2)*OLs + (size_t)15*OGs)], _mm256_extractf128_ps(z117, 1));
        _mm_storeh_pi((__m64 *)&zout[2*(((size_t)k + 3)*OLs + (size_t)15*OGs)], _mm256_extractf128_ps(z117, 1));
    }
    for (; k < count; ++k) {  /* FP32 tail: the leftover columns one at a time, one complex (64 bits) per leg */
        const float *twp = tw_re + (k / 4) * (size_t)240 + 2 * (k % 4);
        const __m128 z0 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)0*Ls + k)]));
        const __m128 z1 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)1*Ls + k)]));
        const __m128 z2 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)2*Ls + k)]));
        const __m128 z3 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)3*Ls + k)]));
        const __m128 z4 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)4*Ls + k)]));
        const __m128 z5 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)5*Ls + k)]));
        const __m128 z6 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)6*Ls + k)]));
        const __m128 z7 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)7*Ls + k)]));
        const __m128 z8 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)8*Ls + k)]));
        const __m128 z9 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)9*Ls + k)]));
        const __m128 z10 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)10*Ls + k)]));
        const __m128 z11 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)11*Ls + k)]));
        const __m128 z12 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)12*Ls + k)]));
        const __m128 z13 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)13*Ls + k)]));
        const __m128 z14 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)14*Ls + k)]));
        const __m128 z15 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)15*Ls + k)]));
        const __m128 z16 = _mm_sub_ps(z0, z8);
        const __m128 z17 = _mm_add_ps(z0, z8);
        const __m128 z48 = _mm_add_ps(z1, z9);
        const __m128 z47 = _mm_sub_ps(z1, z9);
        const __m128 z25 = _mm_sub_ps(z2, z10);
        const __m128 z26 = _mm_add_ps(z2, z10);
        const __m128 z56 = _mm_sub_ps(z3, z11);
        const __m128 z57 = _mm_add_ps(z3, z11);
        const __m128 z18 = _mm_sub_ps(z4, z12);
        const __m128 z19 = _mm_add_ps(z4, z12);
        const __m128 z20 = _mm_sub_ps(z17, z19);
        const __m128 z21 = _mm_add_ps(z17, z19);
        const __m128 z23 = _mm_fnmadd_ps(_ZW5_s, _mm_permute_ps(z18, 0xB1), z16);
        const __m128 z24 = _mm_fmadd_ps(_ZW5_s, _mm_permute_ps(z18, 0xB1), z16);
        const __m128 z49 = _mm_sub_ps(z5, z13);
        const __m128 z50 = _mm_add_ps(z5, z13);
        const __m128 z51 = _mm_sub_ps(z48, z50);
        const __m128 z52 = _mm_add_ps(z48, z50);
        const __m128 z54 = _mm_fnmadd_ps(_ZW5_s, _mm_permute_ps(z49, 0xB1), z47);
        const __m128 z55 = _mm_fmadd_ps(_ZW5_s, _mm_permute_ps(z49, 0xB1), z47);
        const __m128 z27 = _mm_sub_ps(z6, z14);
        const __m128 z28 = _mm_add_ps(z6, z14);
        const __m128 z32 = _mm_fnmadd_ps(_ZW5_s, _mm_permute_ps(z27, 0xB1), z25);
        const __m128 z33 = _mm_fmadd_ps(_ZW5_s, _mm_permute_ps(z27, 0xB1), z25);
        const __m128 z29 = _mm_sub_ps(z26, z28);
        const __m128 z43 = _mm_xor_ps(_mm_permute_ps(z32, 0xB1), _M_RE_n);
        const __m128 z30 = _mm_add_ps(z26, z28);
        const __m128 z37 = _mm_fmadd_ps(_ZW5_s, _mm_permute_ps(z33, 0xB1), z33);
        const __m128 z44 = _mm_sub_ps(z43, z32);
        const __m128 z34 = _mm_sub_ps(z21, z30);
        const __m128 z35 = _mm_add_ps(z21, z30);
        const __m128 z38 = _mm_fnmadd_ps(_mm_set1_ps(0.707106769f), z37, z24);
        const __m128 z39 = _mm_fmadd_ps(_mm_set1_ps(0.707106769f), z37, z24);
        const __m128 z41 = _mm_fnmadd_ps(_ZW5_s, _mm_permute_ps(z29, 0xB1), z20);
        const __m128 z42 = _mm_fmadd_ps(_ZW5_s, _mm_permute_ps(z29, 0xB1), z20);
        const __m128 z45 = _mm_fnmadd_ps(_mm_set1_ps(0.707106769f), z44, z23);
        const __m128 z46 = _mm_fmadd_ps(_mm_set1_ps(0.707106769f), z44, z23);
        const __m128 z58 = _mm_sub_ps(z7, z15);
        const __m128 z59 = _mm_add_ps(z7, z15);
        const __m128 z60 = _mm_sub_ps(z57, z59);
        const __m128 z63 = _mm_fnmadd_ps(_ZW5_s, _mm_permute_ps(z58, 0xB1), z56);
        const __m128 z64 = _mm_fmadd_ps(_ZW5_s, _mm_permute_ps(z58, 0xB1), z56);
        const __m128 z74 = _mm_xor_ps(_mm_permute_ps(z63, 0xB1), _M_RE_n);
        const __m128 z61 = _mm_add_ps(z57, z59);
        const __m128 z68 = _mm_fmadd_ps(_ZW5_s, _mm_permute_ps(z64, 0xB1), z64);
        const __m128 z72 = _mm_fnmadd_ps(_ZW5_s, _mm_permute_ps(z60, 0xB1), z51);
        const __m128 z73 = _mm_fmadd_ps(_ZW5_s, _mm_permute_ps(z60, 0xB1), z51);
        const __m128 z75 = _mm_sub_ps(z74, z63);
        const __m128 z65 = _mm_sub_ps(z52, z61);
        const __m128 z69 = _mm_fnmadd_ps(_mm_set1_ps(0.707106769f), z68, z55);
        const __m128 z70 = _mm_fmadd_ps(_mm_set1_ps(0.707106769f), z68, z55);
        const __m128 z76 = _mm_fnmadd_ps(_mm_set1_ps(0.707106769f), z75, z54);
        const __m128 z77 = _mm_fmadd_ps(_mm_set1_ps(0.707106769f), z75, z54);
        const __m128 z96 = _mm_xor_ps(_mm_permute_ps(z72, 0xB1), _M_RE_n);
        const __m128 z66 = _mm_add_ps(z52, z61);
        const __m128 z79 = _mm_add_ps(z35, z66);
        const __m128 z80 = _mm_fmadd_ps(_ZW6_c, z70, _mm_mul_ps(_ZW6_s, _mm_permute_ps(z70, 0xB1)));
        const __m128 z87 = _mm_fmadd_ps(_ZW7_c, z77, _mm_mul_ps(_ZW7_s, _mm_permute_ps(z77, 0xB1)));
        const __m128 z93 = _mm_fmadd_ps(_ZW8_c, z69, _mm_mul_ps(_ZW8_s, _mm_permute_ps(z69, 0xB1)));
        const __m128 z100 = _mm_fmadd_ps(_ZW9_c, z76, _mm_mul_ps(_ZW9_s, _mm_permute_ps(z76, 0xB1)));
        const __m128 z84 = _mm_fmadd_ps(_ZW5_s, _mm_permute_ps(z73, 0xB1), z73);
        const __m128 z97 = _mm_sub_ps(z96, z72);
        const __m128 z78 = _mm_sub_ps(z35, z66);
        const __m128 z110 = _mm_fmadd_ps(_mm_castsi128_ps(_mm_loadu_si64(&twp[112])), z78, _mm_mul_ps(_mm_castsi128_ps(_mm_loadu_si64(&twp[120])), _mm_permute_ps(z78, 0xB1)));
        const __m128 z81 = _mm_sub_ps(z39, z80);
        const __m128 z111 = _mm_fmadd_ps(_mm_castsi128_ps(_mm_loadu_si64(&twp[128])), z81, _mm_mul_ps(_mm_castsi128_ps(_mm_loadu_si64(&twp[136])), _mm_permute_ps(z81, 0xB1)));
        const __m128 z82 = _mm_add_ps(z39, z80);
        const __m128 z103 = _mm_fmadd_ps(_mm_castsi128_ps(_mm_loadu_si64(&twp[0])), z82, _mm_mul_ps(_mm_castsi128_ps(_mm_loadu_si64(&twp[8])), _mm_permute_ps(z82, 0xB1)));
        const __m128 z85 = _mm_fnmadd_ps(_mm_set1_ps(0.707106769f), z84, z42);
        const __m128 z112 = _mm_fmadd_ps(_mm_castsi128_ps(_mm_loadu_si64(&twp[144])), z85, _mm_mul_ps(_mm_castsi128_ps(_mm_loadu_si64(&twp[152])), _mm_permute_ps(z85, 0xB1)));
        const __m128 z86 = _mm_fmadd_ps(_mm_set1_ps(0.707106769f), z84, z42);
        const __m128 z104 = _mm_fmadd_ps(_mm_castsi128_ps(_mm_loadu_si64(&twp[16])), z86, _mm_mul_ps(_mm_castsi128_ps(_mm_loadu_si64(&twp[24])), _mm_permute_ps(z86, 0xB1)));
        const __m128 z88 = _mm_sub_ps(z46, z87);
        const __m128 z113 = _mm_fmadd_ps(_mm_castsi128_ps(_mm_loadu_si64(&twp[160])), z88, _mm_mul_ps(_mm_castsi128_ps(_mm_loadu_si64(&twp[168])), _mm_permute_ps(z88, 0xB1)));
        const __m128 z89 = _mm_add_ps(z46, z87);
        const __m128 z105 = _mm_fmadd_ps(_mm_castsi128_ps(_mm_loadu_si64(&twp[32])), z89, _mm_mul_ps(_mm_castsi128_ps(_mm_loadu_si64(&twp[40])), _mm_permute_ps(z89, 0xB1)));
        const __m128 z91 = _mm_fnmadd_ps(_ZW5_s, _mm_permute_ps(z65, 0xB1), z34);
        const __m128 z114 = _mm_fmadd_ps(_mm_castsi128_ps(_mm_loadu_si64(&twp[176])), z91, _mm_mul_ps(_mm_castsi128_ps(_mm_loadu_si64(&twp[184])), _mm_permute_ps(z91, 0xB1)));
        const __m128 z92 = _mm_fmadd_ps(_ZW5_s, _mm_permute_ps(z65, 0xB1), z34);
        const __m128 z106 = _mm_fmadd_ps(_mm_castsi128_ps(_mm_loadu_si64(&twp[48])), z92, _mm_mul_ps(_mm_castsi128_ps(_mm_loadu_si64(&twp[56])), _mm_permute_ps(z92, 0xB1)));
        const __m128 z94 = _mm_sub_ps(z38, z93);
        const __m128 z115 = _mm_fmadd_ps(_mm_castsi128_ps(_mm_loadu_si64(&twp[192])), z94, _mm_mul_ps(_mm_castsi128_ps(_mm_loadu_si64(&twp[200])), _mm_permute_ps(z94, 0xB1)));
        const __m128 z95 = _mm_add_ps(z38, z93);
        const __m128 z107 = _mm_fmadd_ps(_mm_castsi128_ps(_mm_loadu_si64(&twp[64])), z95, _mm_mul_ps(_mm_castsi128_ps(_mm_loadu_si64(&twp[72])), _mm_permute_ps(z95, 0xB1)));
        const __m128 z98 = _mm_fnmadd_ps(_mm_set1_ps(0.707106769f), z97, z41);
        const __m128 z116 = _mm_fmadd_ps(_mm_castsi128_ps(_mm_loadu_si64(&twp[208])), z98, _mm_mul_ps(_mm_castsi128_ps(_mm_loadu_si64(&twp[216])), _mm_permute_ps(z98, 0xB1)));
        const __m128 z99 = _mm_fmadd_ps(_mm_set1_ps(0.707106769f), z97, z41);
        const __m128 z108 = _mm_fmadd_ps(_mm_castsi128_ps(_mm_loadu_si64(&twp[80])), z99, _mm_mul_ps(_mm_castsi128_ps(_mm_loadu_si64(&twp[88])), _mm_permute_ps(z99, 0xB1)));
        const __m128 z101 = _mm_sub_ps(z45, z100);
        const __m128 z117 = _mm_fmadd_ps(_mm_castsi128_ps(_mm_loadu_si64(&twp[224])), z101, _mm_mul_ps(_mm_castsi128_ps(_mm_loadu_si64(&twp[232])), _mm_permute_ps(z101, 0xB1)));
        const __m128 z102 = _mm_add_ps(z45, z100);
        const __m128 z109 = _mm_fmadd_ps(_mm_castsi128_ps(_mm_loadu_si64(&twp[96])), z102, _mm_mul_ps(_mm_castsi128_ps(_mm_loadu_si64(&twp[104])), _mm_permute_ps(z102, 0xB1)));
        _mm_storel_pi((__m64 *)&zout[2*((size_t)k*OLs + (size_t)0*OGs)], z79);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)k*OLs + (size_t)1*OGs)], z103);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)k*OLs + (size_t)2*OGs)], z104);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)k*OLs + (size_t)3*OGs)], z105);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)k*OLs + (size_t)4*OGs)], z106);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)k*OLs + (size_t)5*OGs)], z107);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)k*OLs + (size_t)6*OGs)], z108);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)k*OLs + (size_t)7*OGs)], z109);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)k*OLs + (size_t)8*OGs)], z110);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)k*OLs + (size_t)9*OGs)], z111);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)k*OLs + (size_t)10*OGs)], z112);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)k*OLs + (size_t)11*OGs)], z113);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)k*OLs + (size_t)12*OGs)], z114);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)k*OLs + (size_t)13*OGs)], z115);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)k*OLs + (size_t)14*OGs)], z116);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)k*OLs + (size_t)15*OGs)], z117);
    }
}
