/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix20_z_t2tg_bwd_avx2 - a 20-point backward DFT with twiddles, stored transposed with its
 * outputs a stride apart.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns k: the backward DFT of the 20 legs zin[2*(l*Ls + k)] is taken,
 *   and then output p, for p = 1..19, is multiplied by its twiddle. Output p of column k goes to
 *   zout[2*(k*OLs + p*OGs)]. The outputs of one column stand OGs apart: this is a middle stage of
 *   a backward chain, and the next stage reads its legs at that stride. The backward DFT is not
 *   normalized.
 *   tw_re is a stream of twiddle records, one set for each group of 2 columns: for each leg 1..19
 *   one record of 8 values, the cosines of the columns, each twice, and then their sines with
 *   alternating sign, [c c ..][-s +s ..]. A set is 152 values, and the kernel reads the set of
 *   its group of columns. A twiddle costs one fused multiply-add and one swap of the real and the
 *   imaginary parts. The caller passes the conjugated table: the conjugation is in the table, not
 *   in the kernel. tw_im is not used.
 *   Any count of at least 1. The main loop takes 2 columns for each iteration; what it leaves:
 *   one column at a time in 128-bit vectors.
 *
 * Figures, one iteration of the main loop: 2 columns
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             183: 64 add/sub, 35 mul, 75 fused multiply-add, 9 sign flips
 *   shuffles               64
 *   loads / stores         58 / 40
 *   values alive at once   23 at most, in the order written
 *   stack, GCC 16.2 -O3    32 stores, 20 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 20 --cil-t2 --cil-turnst-gs --cil-bwd --isa avx2 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m256d _M_RE = { -0.0, 0.0, -0.0, 0.0 };  /* negate re lanes: x*(+i) */
static const __m128d _M_RE_n = { -0.0, 0.0 };  /* tail twin */
static const __m256d _ZW0_c = { 0.80901699437494745, 0.80901699437494745, 0.80901699437494745, 0.80901699437494745 };
static const __m256d _ZW0_s = { -0.58778525229247314, 0.58778525229247314, -0.58778525229247314, 0.58778525229247314 };
static const __m256d _ZW1_c = { 0.30901699437494745, 0.30901699437494745, 0.30901699437494745, 0.30901699437494745 };
static const __m256d _ZW1_s = { -0.95105651629515353, 0.95105651629515353, -0.95105651629515353, 0.95105651629515353 };
static const __m128d _ZW10_c = { -0.30901699437494734, -0.30901699437494734 };
static const __m128d _ZW10_s = { -0.95105651629515364, 0.95105651629515364 };
static const __m128d _ZW11_c = { -0.80901699437494734, -0.80901699437494734 };
static const __m128d _ZW11_s = { -0.58778525229247325, 0.58778525229247325 };
static const __m128d _ZW12_c = { 0.95105651629515353, 0.95105651629515353 };
static const __m128d _ZW12_s = { -0.3090169943749474, 0.3090169943749474 };
static const __m128d _ZW13_c = { 0.58778525229247314, 0.58778525229247314 };
static const __m128d _ZW13_s = { -0.80901699437494745, 0.80901699437494745 };
static const __m128d _ZW14_c = { -0.58778525229247303, -0.58778525229247303 };
static const __m128d _ZW14_s = { -0.80901699437494745, 0.80901699437494745 };
static const __m128d _ZW15_c = { -0.95105651629515353, -0.95105651629515353 };
static const __m128d _ZW15_s = { -0.30901699437494751, 0.30901699437494751 };
static const __m256d _ZW2_c = { -0.30901699437494734, -0.30901699437494734, -0.30901699437494734, -0.30901699437494734 };
static const __m256d _ZW2_s = { -0.95105651629515364, 0.95105651629515364, -0.95105651629515364, 0.95105651629515364 };
static const __m256d _ZW3_c = { -0.80901699437494734, -0.80901699437494734, -0.80901699437494734, -0.80901699437494734 };
static const __m256d _ZW3_s = { -0.58778525229247325, 0.58778525229247325, -0.58778525229247325, 0.58778525229247325 };
static const __m256d _ZW4_c = { 0.95105651629515353, 0.95105651629515353, 0.95105651629515353, 0.95105651629515353 };
static const __m256d _ZW4_s = { -0.3090169943749474, 0.3090169943749474, -0.3090169943749474, 0.3090169943749474 };
static const __m256d _ZW5_c = { 0.58778525229247314, 0.58778525229247314, 0.58778525229247314, 0.58778525229247314 };
static const __m256d _ZW5_s = { -0.80901699437494745, 0.80901699437494745, -0.80901699437494745, 0.80901699437494745 };
static const __m256d _ZW6_c = { -0.58778525229247303, -0.58778525229247303, -0.58778525229247303, -0.58778525229247303 };
static const __m256d _ZW6_s = { -0.80901699437494745, 0.80901699437494745, -0.80901699437494745, 0.80901699437494745 };
static const __m256d _ZW7_c = { -0.95105651629515353, -0.95105651629515353, -0.95105651629515353, -0.95105651629515353 };
static const __m256d _ZW7_s = { -0.30901699437494751, 0.30901699437494751, -0.30901699437494751, 0.30901699437494751 };
static const __m128d _ZW8_c = { 0.80901699437494745, 0.80901699437494745 };
static const __m128d _ZW8_s = { -0.58778525229247314, 0.58778525229247314 };
static const __m128d _ZW9_c = { 0.30901699437494745, 0.30901699437494745 };
static const __m128d _ZW9_s = { -0.95105651629515353, 0.95105651629515353 };

__attribute__((target("avx2,fma")))
void radix20_z_t2tg_bwd_avx2(
    const double * __restrict__ zin,
    const double * __restrict__ zin_unused,
    double       * __restrict__ zout,
    double       * __restrict__ zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im; (void)Gs;
    size_t k = 0;
    for (; k + 2 <= count; k += 2) {
        const double *twp = tw_re + (k / 2) * (size_t)152;
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m256d z2 = _mm256_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m256d z3 = _mm256_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m256d z4 = _mm256_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m256d z5 = _mm256_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m256d z6 = _mm256_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m256d z7 = _mm256_loadu_pd(&zin[2*((size_t)7*Ls + k)]);
        const __m256d z8 = _mm256_loadu_pd(&zin[2*((size_t)8*Ls + k)]);
        const __m256d z9 = _mm256_loadu_pd(&zin[2*((size_t)9*Ls + k)]);
        const __m256d z10 = _mm256_loadu_pd(&zin[2*((size_t)10*Ls + k)]);
        const __m256d z11 = _mm256_loadu_pd(&zin[2*((size_t)11*Ls + k)]);
        const __m256d z12 = _mm256_loadu_pd(&zin[2*((size_t)12*Ls + k)]);
        const __m256d z13 = _mm256_loadu_pd(&zin[2*((size_t)13*Ls + k)]);
        const __m256d z14 = _mm256_loadu_pd(&zin[2*((size_t)14*Ls + k)]);
        const __m256d z15 = _mm256_loadu_pd(&zin[2*((size_t)15*Ls + k)]);
        const __m256d z16 = _mm256_loadu_pd(&zin[2*((size_t)16*Ls + k)]);
        const __m256d z17 = _mm256_loadu_pd(&zin[2*((size_t)17*Ls + k)]);
        const __m256d z18 = _mm256_loadu_pd(&zin[2*((size_t)18*Ls + k)]);
        const __m256d z19 = _mm256_loadu_pd(&zin[2*((size_t)19*Ls + k)]);
        const __m256d z24 = _mm256_sub_pd(z8, z12);
        const __m256d z21 = _mm256_add_pd(z8, z12);
        const __m256d z25 = _mm256_xor_pd(_mm256_permute_pd(z24, 0x5), _M_RE);
        const __m256d z74 = _mm256_sub_pd(z9, z13);
        const __m256d z71 = _mm256_add_pd(z9, z13);
        const __m256d z75 = _mm256_xor_pd(_mm256_permute_pd(z74, 0x5), _M_RE);
        const __m256d z42 = _mm256_sub_pd(z10, z14);
        const __m256d z39 = _mm256_add_pd(z10, z14);
        const __m256d z43 = _mm256_xor_pd(_mm256_permute_pd(z42, 0x5), _M_RE);
        const __m256d z92 = _mm256_sub_pd(z11, z15);
        const __m256d z89 = _mm256_add_pd(z11, z15);
        const __m256d z93 = _mm256_xor_pd(_mm256_permute_pd(z92, 0x5), _M_RE);
        const __m256d z20 = _mm256_add_pd(z4, z16);
        const __m256d z22 = _mm256_sub_pd(z4, z16);
        const __m256d z23 = _mm256_xor_pd(_mm256_permute_pd(z22, 0x5), _M_RE);
        const __m256d z28 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494745), z20, z0);
        const __m256d z33 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494734), z20, z0);
        const __m256d z26 = _mm256_add_pd(z0, z20);
        const __m256d z29 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494734), z21, z28);
        const __m256d z30 = _mm256_fmadd_pd(_mm256_set1_pd(0.61803398874989501), z25, z23);
        const __m256d z34 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494723), z21, z33);
        const __m256d z35 = _mm256_fnmadd_pd(_mm256_set1_pd(0.6180339887498949), z23, z25);
        const __m256d z27 = _mm256_add_pd(z26, z21);
        const __m256d z31 = _mm256_fnmadd_pd(_mm256_set1_pd(0.95105651629515353), z30, z29);
        const __m256d z32 = _mm256_fmadd_pd(_mm256_set1_pd(0.95105651629515353), z30, z29);
        const __m256d z36 = _mm256_fmadd_pd(_mm256_set1_pd(0.95105651629515364), z35, z34);
        const __m256d z37 = _mm256_fnmadd_pd(_mm256_set1_pd(0.95105651629515364), z35, z34);
        const __m256d z70 = _mm256_add_pd(z5, z17);
        const __m256d z72 = _mm256_sub_pd(z5, z17);
        const __m256d z73 = _mm256_xor_pd(_mm256_permute_pd(z72, 0x5), _M_RE);
        const __m256d z78 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494745), z70, z1);
        const __m256d z83 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494734), z70, z1);
        const __m256d z76 = _mm256_add_pd(z1, z70);
        const __m256d z79 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494734), z71, z78);
        const __m256d z80 = _mm256_fmadd_pd(_mm256_set1_pd(0.61803398874989501), z75, z73);
        const __m256d z84 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494723), z71, z83);
        const __m256d z85 = _mm256_fnmadd_pd(_mm256_set1_pd(0.6180339887498949), z73, z75);
        const __m256d z77 = _mm256_add_pd(z76, z71);
        const __m256d z81 = _mm256_fnmadd_pd(_mm256_set1_pd(0.95105651629515353), z80, z79);
        const __m256d z82 = _mm256_fmadd_pd(_mm256_set1_pd(0.95105651629515353), z80, z79);
        const __m256d z86 = _mm256_fmadd_pd(_mm256_set1_pd(0.95105651629515364), z85, z84);
        const __m256d z87 = _mm256_fnmadd_pd(_mm256_set1_pd(0.95105651629515364), z85, z84);
        const __m256d z38 = _mm256_add_pd(z6, z18);
        const __m256d z40 = _mm256_sub_pd(z6, z18);
        const __m256d z41 = _mm256_xor_pd(_mm256_permute_pd(z40, 0x5), _M_RE);
        const __m256d z46 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494745), z38, z2);
        const __m256d z51 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494734), z38, z2);
        const __m256d z47 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494734), z39, z46);
        const __m256d z48 = _mm256_fmadd_pd(_mm256_set1_pd(0.61803398874989501), z43, z41);
        const __m256d z52 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494723), z39, z51);
        const __m256d z53 = _mm256_fnmadd_pd(_mm256_set1_pd(0.6180339887498949), z41, z43);
        const __m256d z44 = _mm256_add_pd(z2, z38);
        const __m256d z49 = _mm256_fnmadd_pd(_mm256_set1_pd(0.95105651629515353), z48, z47);
        const __m256d z50 = _mm256_fmadd_pd(_mm256_set1_pd(0.95105651629515353), z48, z47);
        const __m256d z54 = _mm256_fmadd_pd(_mm256_set1_pd(0.95105651629515364), z53, z52);
        const __m256d z55 = _mm256_fnmadd_pd(_mm256_set1_pd(0.95105651629515364), z53, z52);
        const __m256d z45 = _mm256_add_pd(z44, z39);
        const __m256d z58 = _mm256_fmadd_pd(_ZW0_c, z50, _mm256_mul_pd(_ZW0_s, _mm256_permute_pd(z50, 0x5)));
        const __m256d z61 = _mm256_fmadd_pd(_ZW1_c, z55, _mm256_mul_pd(_ZW1_s, _mm256_permute_pd(z55, 0x5)));
        const __m256d z64 = _mm256_fmadd_pd(_ZW2_c, z54, _mm256_mul_pd(_ZW2_s, _mm256_permute_pd(z54, 0x5)));
        const __m256d z67 = _mm256_fmadd_pd(_ZW3_c, z49, _mm256_mul_pd(_ZW3_s, _mm256_permute_pd(z49, 0x5)));
        const __m256d z56 = _mm256_sub_pd(z27, z45);
        const __m256d z57 = _mm256_add_pd(z27, z45);
        const __m256d z59 = _mm256_sub_pd(z32, z58);
        const __m256d z60 = _mm256_add_pd(z32, z58);
        const __m256d z62 = _mm256_sub_pd(z37, z61);
        const __m256d z63 = _mm256_add_pd(z37, z61);
        const __m256d z65 = _mm256_sub_pd(z36, z64);
        const __m256d z66 = _mm256_add_pd(z36, z64);
        const __m256d z68 = _mm256_sub_pd(z31, z67);
        const __m256d z69 = _mm256_add_pd(z31, z67);
        const __m256d z88 = _mm256_add_pd(z7, z19);
        const __m256d z90 = _mm256_sub_pd(z7, z19);
        const __m256d z91 = _mm256_xor_pd(_mm256_permute_pd(z90, 0x5), _M_RE);
        const __m256d z96 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494745), z88, z3);
        const __m256d z101 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494734), z88, z3);
        const __m256d z97 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494734), z89, z96);
        const __m256d z98 = _mm256_fmadd_pd(_mm256_set1_pd(0.61803398874989501), z93, z91);
        const __m256d z102 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494723), z89, z101);
        const __m256d z103 = _mm256_fnmadd_pd(_mm256_set1_pd(0.6180339887498949), z91, z93);
        const __m256d z94 = _mm256_add_pd(z3, z88);
        const __m256d z99 = _mm256_fnmadd_pd(_mm256_set1_pd(0.95105651629515353), z98, z97);
        const __m256d z100 = _mm256_fmadd_pd(_mm256_set1_pd(0.95105651629515353), z98, z97);
        const __m256d z104 = _mm256_fmadd_pd(_mm256_set1_pd(0.95105651629515364), z103, z102);
        const __m256d z105 = _mm256_fnmadd_pd(_mm256_set1_pd(0.95105651629515364), z103, z102);
        const __m256d z95 = _mm256_add_pd(z94, z89);
        const __m256d z108 = _mm256_fmadd_pd(_ZW0_c, z100, _mm256_mul_pd(_ZW0_s, _mm256_permute_pd(z100, 0x5)));
        const __m256d z111 = _mm256_fmadd_pd(_ZW1_c, z105, _mm256_mul_pd(_ZW1_s, _mm256_permute_pd(z105, 0x5)));
        const __m256d z114 = _mm256_fmadd_pd(_ZW2_c, z104, _mm256_mul_pd(_ZW2_s, _mm256_permute_pd(z104, 0x5)));
        const __m256d z117 = _mm256_fmadd_pd(_ZW3_c, z99, _mm256_mul_pd(_ZW3_s, _mm256_permute_pd(z99, 0x5)));
        const __m256d z106 = _mm256_sub_pd(z77, z95);
        const __m256d z109 = _mm256_sub_pd(z82, z108);
        const __m256d z110 = _mm256_add_pd(z82, z108);
        const __m256d z112 = _mm256_sub_pd(z87, z111);
        const __m256d z113 = _mm256_add_pd(z87, z111);
        const __m256d z115 = _mm256_sub_pd(z86, z114);
        const __m256d z116 = _mm256_add_pd(z86, z114);
        const __m256d z118 = _mm256_sub_pd(z81, z117);
        const __m256d z119 = _mm256_add_pd(z81, z117);
        const __m256d z107 = _mm256_add_pd(z77, z95);
        const __m256d z121 = _mm256_add_pd(z57, z107);
        const __m256d z134 = _mm256_xor_pd(_mm256_permute_pd(z106, 0x5), _M_RE);
        const __m256d z122 = _mm256_fmadd_pd(_ZW4_c, z110, _mm256_mul_pd(_ZW4_s, _mm256_permute_pd(z110, 0x5)));
        const __m256d z125 = _mm256_fmadd_pd(_ZW0_c, z113, _mm256_mul_pd(_ZW0_s, _mm256_permute_pd(z113, 0x5)));
        const __m256d z128 = _mm256_fmadd_pd(_ZW5_c, z116, _mm256_mul_pd(_ZW5_s, _mm256_permute_pd(z116, 0x5)));
        const __m256d z131 = _mm256_fmadd_pd(_ZW1_c, z119, _mm256_mul_pd(_ZW1_s, _mm256_permute_pd(z119, 0x5)));
        const __m256d z137 = _mm256_fmadd_pd(_ZW2_c, z109, _mm256_mul_pd(_ZW2_s, _mm256_permute_pd(z109, 0x5)));
        const __m256d z140 = _mm256_fmadd_pd(_ZW6_c, z112, _mm256_mul_pd(_ZW6_s, _mm256_permute_pd(z112, 0x5)));
        const __m256d z143 = _mm256_fmadd_pd(_ZW3_c, z115, _mm256_mul_pd(_ZW3_s, _mm256_permute_pd(z115, 0x5)));
        const __m256d z146 = _mm256_fmadd_pd(_ZW7_c, z118, _mm256_mul_pd(_ZW7_s, _mm256_permute_pd(z118, 0x5)));
        const __m256d z120 = _mm256_sub_pd(z57, z107);
        const __m256d z158 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[72]), z120, _mm256_mul_pd(_mm256_loadu_pd(&twp[76]), _mm256_permute_pd(z120, 0x5)));
        const __m256d z135 = _mm256_sub_pd(z56, z134);
        const __m256d z163 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[112]), z135, _mm256_mul_pd(_mm256_loadu_pd(&twp[116]), _mm256_permute_pd(z135, 0x5)));
        const __m256d z136 = _mm256_add_pd(z56, z134);
        const __m256d z153 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[32]), z136, _mm256_mul_pd(_mm256_loadu_pd(&twp[36]), _mm256_permute_pd(z136, 0x5)));
        const __m256d z123 = _mm256_sub_pd(z60, z122);
        const __m256d z159 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[80]), z123, _mm256_mul_pd(_mm256_loadu_pd(&twp[84]), _mm256_permute_pd(z123, 0x5)));
        const __m256d z124 = _mm256_add_pd(z60, z122);
        const __m256d z149 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[0]), z124, _mm256_mul_pd(_mm256_loadu_pd(&twp[4]), _mm256_permute_pd(z124, 0x5)));
        const __m256d z126 = _mm256_sub_pd(z63, z125);
        const __m256d z160 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[88]), z126, _mm256_mul_pd(_mm256_loadu_pd(&twp[92]), _mm256_permute_pd(z126, 0x5)));
        const __m256d z127 = _mm256_add_pd(z63, z125);
        const __m256d z150 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[8]), z127, _mm256_mul_pd(_mm256_loadu_pd(&twp[12]), _mm256_permute_pd(z127, 0x5)));
        const __m256d z129 = _mm256_sub_pd(z66, z128);
        const __m256d z161 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[96]), z129, _mm256_mul_pd(_mm256_loadu_pd(&twp[100]), _mm256_permute_pd(z129, 0x5)));
        const __m256d z130 = _mm256_add_pd(z66, z128);
        const __m256d z151 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[16]), z130, _mm256_mul_pd(_mm256_loadu_pd(&twp[20]), _mm256_permute_pd(z130, 0x5)));
        const __m256d z132 = _mm256_sub_pd(z69, z131);
        const __m256d z162 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[104]), z132, _mm256_mul_pd(_mm256_loadu_pd(&twp[108]), _mm256_permute_pd(z132, 0x5)));
        const __m256d z133 = _mm256_add_pd(z69, z131);
        const __m256d z152 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[24]), z133, _mm256_mul_pd(_mm256_loadu_pd(&twp[28]), _mm256_permute_pd(z133, 0x5)));
        const __m256d z138 = _mm256_sub_pd(z59, z137);
        const __m256d z164 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[120]), z138, _mm256_mul_pd(_mm256_loadu_pd(&twp[124]), _mm256_permute_pd(z138, 0x5)));
        const __m256d z139 = _mm256_add_pd(z59, z137);
        const __m256d z154 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[40]), z139, _mm256_mul_pd(_mm256_loadu_pd(&twp[44]), _mm256_permute_pd(z139, 0x5)));
        const __m256d z141 = _mm256_sub_pd(z62, z140);
        const __m256d z165 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[128]), z141, _mm256_mul_pd(_mm256_loadu_pd(&twp[132]), _mm256_permute_pd(z141, 0x5)));
        const __m256d z142 = _mm256_add_pd(z62, z140);
        const __m256d z155 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[48]), z142, _mm256_mul_pd(_mm256_loadu_pd(&twp[52]), _mm256_permute_pd(z142, 0x5)));
        const __m256d z144 = _mm256_sub_pd(z65, z143);
        const __m256d z166 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[136]), z144, _mm256_mul_pd(_mm256_loadu_pd(&twp[140]), _mm256_permute_pd(z144, 0x5)));
        const __m256d z145 = _mm256_add_pd(z65, z143);
        const __m256d z156 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[56]), z145, _mm256_mul_pd(_mm256_loadu_pd(&twp[60]), _mm256_permute_pd(z145, 0x5)));
        const __m256d z147 = _mm256_sub_pd(z68, z146);
        const __m256d z167 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[144]), z147, _mm256_mul_pd(_mm256_loadu_pd(&twp[148]), _mm256_permute_pd(z147, 0x5)));
        const __m256d z148 = _mm256_add_pd(z68, z146);
        const __m256d z157 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[64]), z148, _mm256_mul_pd(_mm256_loadu_pd(&twp[68]), _mm256_permute_pd(z148, 0x5)));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)0*OGs)], _mm256_castpd256_pd128(z121));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)0*OGs)], _mm256_extractf128_pd(z121, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)1*OGs)], _mm256_castpd256_pd128(z149));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)1*OGs)], _mm256_extractf128_pd(z149, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)2*OGs)], _mm256_castpd256_pd128(z150));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)2*OGs)], _mm256_extractf128_pd(z150, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)3*OGs)], _mm256_castpd256_pd128(z151));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)3*OGs)], _mm256_extractf128_pd(z151, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)4*OGs)], _mm256_castpd256_pd128(z152));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)4*OGs)], _mm256_extractf128_pd(z152, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)5*OGs)], _mm256_castpd256_pd128(z153));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)5*OGs)], _mm256_extractf128_pd(z153, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)6*OGs)], _mm256_castpd256_pd128(z154));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)6*OGs)], _mm256_extractf128_pd(z154, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)7*OGs)], _mm256_castpd256_pd128(z155));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)7*OGs)], _mm256_extractf128_pd(z155, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)8*OGs)], _mm256_castpd256_pd128(z156));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)8*OGs)], _mm256_extractf128_pd(z156, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)9*OGs)], _mm256_castpd256_pd128(z157));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)9*OGs)], _mm256_extractf128_pd(z157, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)10*OGs)], _mm256_castpd256_pd128(z158));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)10*OGs)], _mm256_extractf128_pd(z158, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)11*OGs)], _mm256_castpd256_pd128(z159));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)11*OGs)], _mm256_extractf128_pd(z159, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)12*OGs)], _mm256_castpd256_pd128(z160));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)12*OGs)], _mm256_extractf128_pd(z160, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)13*OGs)], _mm256_castpd256_pd128(z161));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)13*OGs)], _mm256_extractf128_pd(z161, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)14*OGs)], _mm256_castpd256_pd128(z162));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)14*OGs)], _mm256_extractf128_pd(z162, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)15*OGs)], _mm256_castpd256_pd128(z163));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)15*OGs)], _mm256_extractf128_pd(z163, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)16*OGs)], _mm256_castpd256_pd128(z164));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)16*OGs)], _mm256_extractf128_pd(z164, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)17*OGs)], _mm256_castpd256_pd128(z165));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)17*OGs)], _mm256_extractf128_pd(z165, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)18*OGs)], _mm256_castpd256_pd128(z166));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)18*OGs)], _mm256_extractf128_pd(z166, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)19*OGs)], _mm256_castpd256_pd128(z167));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)19*OGs)], _mm256_extractf128_pd(z167, 1));
    }
    /* odd-count tail: same DAG at VEX-128, one complex per iteration */
    for (; k < count; ++k) {
        const double *twp = tw_re + (k / 2) * (size_t)152;
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m128d z1 = _mm_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m128d z2 = _mm_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m128d z3 = _mm_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m128d z4 = _mm_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m128d z5 = _mm_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m128d z6 = _mm_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m128d z7 = _mm_loadu_pd(&zin[2*((size_t)7*Ls + k)]);
        const __m128d z8 = _mm_loadu_pd(&zin[2*((size_t)8*Ls + k)]);
        const __m128d z9 = _mm_loadu_pd(&zin[2*((size_t)9*Ls + k)]);
        const __m128d z10 = _mm_loadu_pd(&zin[2*((size_t)10*Ls + k)]);
        const __m128d z11 = _mm_loadu_pd(&zin[2*((size_t)11*Ls + k)]);
        const __m128d z12 = _mm_loadu_pd(&zin[2*((size_t)12*Ls + k)]);
        const __m128d z13 = _mm_loadu_pd(&zin[2*((size_t)13*Ls + k)]);
        const __m128d z14 = _mm_loadu_pd(&zin[2*((size_t)14*Ls + k)]);
        const __m128d z15 = _mm_loadu_pd(&zin[2*((size_t)15*Ls + k)]);
        const __m128d z16 = _mm_loadu_pd(&zin[2*((size_t)16*Ls + k)]);
        const __m128d z17 = _mm_loadu_pd(&zin[2*((size_t)17*Ls + k)]);
        const __m128d z18 = _mm_loadu_pd(&zin[2*((size_t)18*Ls + k)]);
        const __m128d z19 = _mm_loadu_pd(&zin[2*((size_t)19*Ls + k)]);
        const __m128d z24 = _mm_sub_pd(z8, z12);
        const __m128d z21 = _mm_add_pd(z8, z12);
        const __m128d z25 = _mm_xor_pd(_mm_permute_pd(z24, 0x1), _M_RE_n);
        const __m128d z74 = _mm_sub_pd(z9, z13);
        const __m128d z71 = _mm_add_pd(z9, z13);
        const __m128d z75 = _mm_xor_pd(_mm_permute_pd(z74, 0x1), _M_RE_n);
        const __m128d z42 = _mm_sub_pd(z10, z14);
        const __m128d z39 = _mm_add_pd(z10, z14);
        const __m128d z43 = _mm_xor_pd(_mm_permute_pd(z42, 0x1), _M_RE_n);
        const __m128d z92 = _mm_sub_pd(z11, z15);
        const __m128d z89 = _mm_add_pd(z11, z15);
        const __m128d z93 = _mm_xor_pd(_mm_permute_pd(z92, 0x1), _M_RE_n);
        const __m128d z20 = _mm_add_pd(z4, z16);
        const __m128d z22 = _mm_sub_pd(z4, z16);
        const __m128d z23 = _mm_xor_pd(_mm_permute_pd(z22, 0x1), _M_RE_n);
        const __m128d z28 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494745), z20, z0);
        const __m128d z33 = _mm_fnmadd_pd(_mm_set1_pd(0.80901699437494734), z20, z0);
        const __m128d z26 = _mm_add_pd(z0, z20);
        const __m128d z29 = _mm_fnmadd_pd(_mm_set1_pd(0.80901699437494734), z21, z28);
        const __m128d z30 = _mm_fmadd_pd(_mm_set1_pd(0.61803398874989501), z25, z23);
        const __m128d z34 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494723), z21, z33);
        const __m128d z35 = _mm_fnmadd_pd(_mm_set1_pd(0.6180339887498949), z23, z25);
        const __m128d z27 = _mm_add_pd(z26, z21);
        const __m128d z31 = _mm_fnmadd_pd(_mm_set1_pd(0.95105651629515353), z30, z29);
        const __m128d z32 = _mm_fmadd_pd(_mm_set1_pd(0.95105651629515353), z30, z29);
        const __m128d z36 = _mm_fmadd_pd(_mm_set1_pd(0.95105651629515364), z35, z34);
        const __m128d z37 = _mm_fnmadd_pd(_mm_set1_pd(0.95105651629515364), z35, z34);
        const __m128d z70 = _mm_add_pd(z5, z17);
        const __m128d z72 = _mm_sub_pd(z5, z17);
        const __m128d z73 = _mm_xor_pd(_mm_permute_pd(z72, 0x1), _M_RE_n);
        const __m128d z78 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494745), z70, z1);
        const __m128d z83 = _mm_fnmadd_pd(_mm_set1_pd(0.80901699437494734), z70, z1);
        const __m128d z76 = _mm_add_pd(z1, z70);
        const __m128d z79 = _mm_fnmadd_pd(_mm_set1_pd(0.80901699437494734), z71, z78);
        const __m128d z80 = _mm_fmadd_pd(_mm_set1_pd(0.61803398874989501), z75, z73);
        const __m128d z84 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494723), z71, z83);
        const __m128d z85 = _mm_fnmadd_pd(_mm_set1_pd(0.6180339887498949), z73, z75);
        const __m128d z77 = _mm_add_pd(z76, z71);
        const __m128d z81 = _mm_fnmadd_pd(_mm_set1_pd(0.95105651629515353), z80, z79);
        const __m128d z82 = _mm_fmadd_pd(_mm_set1_pd(0.95105651629515353), z80, z79);
        const __m128d z86 = _mm_fmadd_pd(_mm_set1_pd(0.95105651629515364), z85, z84);
        const __m128d z87 = _mm_fnmadd_pd(_mm_set1_pd(0.95105651629515364), z85, z84);
        const __m128d z38 = _mm_add_pd(z6, z18);
        const __m128d z40 = _mm_sub_pd(z6, z18);
        const __m128d z41 = _mm_xor_pd(_mm_permute_pd(z40, 0x1), _M_RE_n);
        const __m128d z46 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494745), z38, z2);
        const __m128d z51 = _mm_fnmadd_pd(_mm_set1_pd(0.80901699437494734), z38, z2);
        const __m128d z47 = _mm_fnmadd_pd(_mm_set1_pd(0.80901699437494734), z39, z46);
        const __m128d z48 = _mm_fmadd_pd(_mm_set1_pd(0.61803398874989501), z43, z41);
        const __m128d z52 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494723), z39, z51);
        const __m128d z53 = _mm_fnmadd_pd(_mm_set1_pd(0.6180339887498949), z41, z43);
        const __m128d z44 = _mm_add_pd(z2, z38);
        const __m128d z49 = _mm_fnmadd_pd(_mm_set1_pd(0.95105651629515353), z48, z47);
        const __m128d z50 = _mm_fmadd_pd(_mm_set1_pd(0.95105651629515353), z48, z47);
        const __m128d z54 = _mm_fmadd_pd(_mm_set1_pd(0.95105651629515364), z53, z52);
        const __m128d z55 = _mm_fnmadd_pd(_mm_set1_pd(0.95105651629515364), z53, z52);
        const __m128d z45 = _mm_add_pd(z44, z39);
        const __m128d z58 = _mm_fmadd_pd(_ZW8_c, z50, _mm_mul_pd(_ZW8_s, _mm_permute_pd(z50, 0x1)));
        const __m128d z61 = _mm_fmadd_pd(_ZW9_c, z55, _mm_mul_pd(_ZW9_s, _mm_permute_pd(z55, 0x1)));
        const __m128d z64 = _mm_fmadd_pd(_ZW10_c, z54, _mm_mul_pd(_ZW10_s, _mm_permute_pd(z54, 0x1)));
        const __m128d z67 = _mm_fmadd_pd(_ZW11_c, z49, _mm_mul_pd(_ZW11_s, _mm_permute_pd(z49, 0x1)));
        const __m128d z56 = _mm_sub_pd(z27, z45);
        const __m128d z57 = _mm_add_pd(z27, z45);
        const __m128d z59 = _mm_sub_pd(z32, z58);
        const __m128d z60 = _mm_add_pd(z32, z58);
        const __m128d z62 = _mm_sub_pd(z37, z61);
        const __m128d z63 = _mm_add_pd(z37, z61);
        const __m128d z65 = _mm_sub_pd(z36, z64);
        const __m128d z66 = _mm_add_pd(z36, z64);
        const __m128d z68 = _mm_sub_pd(z31, z67);
        const __m128d z69 = _mm_add_pd(z31, z67);
        const __m128d z88 = _mm_add_pd(z7, z19);
        const __m128d z90 = _mm_sub_pd(z7, z19);
        const __m128d z91 = _mm_xor_pd(_mm_permute_pd(z90, 0x1), _M_RE_n);
        const __m128d z96 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494745), z88, z3);
        const __m128d z101 = _mm_fnmadd_pd(_mm_set1_pd(0.80901699437494734), z88, z3);
        const __m128d z97 = _mm_fnmadd_pd(_mm_set1_pd(0.80901699437494734), z89, z96);
        const __m128d z98 = _mm_fmadd_pd(_mm_set1_pd(0.61803398874989501), z93, z91);
        const __m128d z102 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494723), z89, z101);
        const __m128d z103 = _mm_fnmadd_pd(_mm_set1_pd(0.6180339887498949), z91, z93);
        const __m128d z94 = _mm_add_pd(z3, z88);
        const __m128d z99 = _mm_fnmadd_pd(_mm_set1_pd(0.95105651629515353), z98, z97);
        const __m128d z100 = _mm_fmadd_pd(_mm_set1_pd(0.95105651629515353), z98, z97);
        const __m128d z104 = _mm_fmadd_pd(_mm_set1_pd(0.95105651629515364), z103, z102);
        const __m128d z105 = _mm_fnmadd_pd(_mm_set1_pd(0.95105651629515364), z103, z102);
        const __m128d z95 = _mm_add_pd(z94, z89);
        const __m128d z108 = _mm_fmadd_pd(_ZW8_c, z100, _mm_mul_pd(_ZW8_s, _mm_permute_pd(z100, 0x1)));
        const __m128d z111 = _mm_fmadd_pd(_ZW9_c, z105, _mm_mul_pd(_ZW9_s, _mm_permute_pd(z105, 0x1)));
        const __m128d z114 = _mm_fmadd_pd(_ZW10_c, z104, _mm_mul_pd(_ZW10_s, _mm_permute_pd(z104, 0x1)));
        const __m128d z117 = _mm_fmadd_pd(_ZW11_c, z99, _mm_mul_pd(_ZW11_s, _mm_permute_pd(z99, 0x1)));
        const __m128d z106 = _mm_sub_pd(z77, z95);
        const __m128d z109 = _mm_sub_pd(z82, z108);
        const __m128d z110 = _mm_add_pd(z82, z108);
        const __m128d z112 = _mm_sub_pd(z87, z111);
        const __m128d z113 = _mm_add_pd(z87, z111);
        const __m128d z115 = _mm_sub_pd(z86, z114);
        const __m128d z116 = _mm_add_pd(z86, z114);
        const __m128d z118 = _mm_sub_pd(z81, z117);
        const __m128d z119 = _mm_add_pd(z81, z117);
        const __m128d z107 = _mm_add_pd(z77, z95);
        const __m128d z121 = _mm_add_pd(z57, z107);
        const __m128d z134 = _mm_xor_pd(_mm_permute_pd(z106, 0x1), _M_RE_n);
        const __m128d z122 = _mm_fmadd_pd(_ZW12_c, z110, _mm_mul_pd(_ZW12_s, _mm_permute_pd(z110, 0x1)));
        const __m128d z125 = _mm_fmadd_pd(_ZW8_c, z113, _mm_mul_pd(_ZW8_s, _mm_permute_pd(z113, 0x1)));
        const __m128d z128 = _mm_fmadd_pd(_ZW13_c, z116, _mm_mul_pd(_ZW13_s, _mm_permute_pd(z116, 0x1)));
        const __m128d z131 = _mm_fmadd_pd(_ZW9_c, z119, _mm_mul_pd(_ZW9_s, _mm_permute_pd(z119, 0x1)));
        const __m128d z137 = _mm_fmadd_pd(_ZW10_c, z109, _mm_mul_pd(_ZW10_s, _mm_permute_pd(z109, 0x1)));
        const __m128d z140 = _mm_fmadd_pd(_ZW14_c, z112, _mm_mul_pd(_ZW14_s, _mm_permute_pd(z112, 0x1)));
        const __m128d z143 = _mm_fmadd_pd(_ZW11_c, z115, _mm_mul_pd(_ZW11_s, _mm_permute_pd(z115, 0x1)));
        const __m128d z146 = _mm_fmadd_pd(_ZW15_c, z118, _mm_mul_pd(_ZW15_s, _mm_permute_pd(z118, 0x1)));
        const __m128d z120 = _mm_sub_pd(z57, z107);
        const __m128d z158 = _mm_fmadd_pd(_mm_loadu_pd(&twp[72]), z120, _mm_mul_pd(_mm_loadu_pd(&twp[76]), _mm_permute_pd(z120, 0x1)));
        const __m128d z135 = _mm_sub_pd(z56, z134);
        const __m128d z163 = _mm_fmadd_pd(_mm_loadu_pd(&twp[112]), z135, _mm_mul_pd(_mm_loadu_pd(&twp[116]), _mm_permute_pd(z135, 0x1)));
        const __m128d z136 = _mm_add_pd(z56, z134);
        const __m128d z153 = _mm_fmadd_pd(_mm_loadu_pd(&twp[32]), z136, _mm_mul_pd(_mm_loadu_pd(&twp[36]), _mm_permute_pd(z136, 0x1)));
        const __m128d z123 = _mm_sub_pd(z60, z122);
        const __m128d z159 = _mm_fmadd_pd(_mm_loadu_pd(&twp[80]), z123, _mm_mul_pd(_mm_loadu_pd(&twp[84]), _mm_permute_pd(z123, 0x1)));
        const __m128d z124 = _mm_add_pd(z60, z122);
        const __m128d z149 = _mm_fmadd_pd(_mm_loadu_pd(&twp[0]), z124, _mm_mul_pd(_mm_loadu_pd(&twp[4]), _mm_permute_pd(z124, 0x1)));
        const __m128d z126 = _mm_sub_pd(z63, z125);
        const __m128d z160 = _mm_fmadd_pd(_mm_loadu_pd(&twp[88]), z126, _mm_mul_pd(_mm_loadu_pd(&twp[92]), _mm_permute_pd(z126, 0x1)));
        const __m128d z127 = _mm_add_pd(z63, z125);
        const __m128d z150 = _mm_fmadd_pd(_mm_loadu_pd(&twp[8]), z127, _mm_mul_pd(_mm_loadu_pd(&twp[12]), _mm_permute_pd(z127, 0x1)));
        const __m128d z129 = _mm_sub_pd(z66, z128);
        const __m128d z161 = _mm_fmadd_pd(_mm_loadu_pd(&twp[96]), z129, _mm_mul_pd(_mm_loadu_pd(&twp[100]), _mm_permute_pd(z129, 0x1)));
        const __m128d z130 = _mm_add_pd(z66, z128);
        const __m128d z151 = _mm_fmadd_pd(_mm_loadu_pd(&twp[16]), z130, _mm_mul_pd(_mm_loadu_pd(&twp[20]), _mm_permute_pd(z130, 0x1)));
        const __m128d z132 = _mm_sub_pd(z69, z131);
        const __m128d z162 = _mm_fmadd_pd(_mm_loadu_pd(&twp[104]), z132, _mm_mul_pd(_mm_loadu_pd(&twp[108]), _mm_permute_pd(z132, 0x1)));
        const __m128d z133 = _mm_add_pd(z69, z131);
        const __m128d z152 = _mm_fmadd_pd(_mm_loadu_pd(&twp[24]), z133, _mm_mul_pd(_mm_loadu_pd(&twp[28]), _mm_permute_pd(z133, 0x1)));
        const __m128d z138 = _mm_sub_pd(z59, z137);
        const __m128d z164 = _mm_fmadd_pd(_mm_loadu_pd(&twp[120]), z138, _mm_mul_pd(_mm_loadu_pd(&twp[124]), _mm_permute_pd(z138, 0x1)));
        const __m128d z139 = _mm_add_pd(z59, z137);
        const __m128d z154 = _mm_fmadd_pd(_mm_loadu_pd(&twp[40]), z139, _mm_mul_pd(_mm_loadu_pd(&twp[44]), _mm_permute_pd(z139, 0x1)));
        const __m128d z141 = _mm_sub_pd(z62, z140);
        const __m128d z165 = _mm_fmadd_pd(_mm_loadu_pd(&twp[128]), z141, _mm_mul_pd(_mm_loadu_pd(&twp[132]), _mm_permute_pd(z141, 0x1)));
        const __m128d z142 = _mm_add_pd(z62, z140);
        const __m128d z155 = _mm_fmadd_pd(_mm_loadu_pd(&twp[48]), z142, _mm_mul_pd(_mm_loadu_pd(&twp[52]), _mm_permute_pd(z142, 0x1)));
        const __m128d z144 = _mm_sub_pd(z65, z143);
        const __m128d z166 = _mm_fmadd_pd(_mm_loadu_pd(&twp[136]), z144, _mm_mul_pd(_mm_loadu_pd(&twp[140]), _mm_permute_pd(z144, 0x1)));
        const __m128d z145 = _mm_add_pd(z65, z143);
        const __m128d z156 = _mm_fmadd_pd(_mm_loadu_pd(&twp[56]), z145, _mm_mul_pd(_mm_loadu_pd(&twp[60]), _mm_permute_pd(z145, 0x1)));
        const __m128d z147 = _mm_sub_pd(z68, z146);
        const __m128d z167 = _mm_fmadd_pd(_mm_loadu_pd(&twp[144]), z147, _mm_mul_pd(_mm_loadu_pd(&twp[148]), _mm_permute_pd(z147, 0x1)));
        const __m128d z148 = _mm_add_pd(z68, z146);
        const __m128d z157 = _mm_fmadd_pd(_mm_loadu_pd(&twp[64]), z148, _mm_mul_pd(_mm_loadu_pd(&twp[68]), _mm_permute_pd(z148, 0x1)));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)0*OGs)], z121);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)1*OGs)], z149);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)2*OGs)], z150);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)3*OGs)], z151);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)4*OGs)], z152);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)5*OGs)], z153);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)6*OGs)], z154);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)7*OGs)], z155);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)8*OGs)], z156);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)9*OGs)], z157);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)10*OGs)], z158);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)11*OGs)], z159);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)12*OGs)], z160);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)13*OGs)], z161);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)14*OGs)], z162);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)15*OGs)], z163);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)16*OGs)], z164);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)17*OGs)], z165);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)18*OGs)], z166);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)19*OGs)], z167);
    }
}
