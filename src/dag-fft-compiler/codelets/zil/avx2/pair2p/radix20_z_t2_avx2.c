/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix20_z_t2_fwd_avx2 - a 20-point forward DFT with twiddles.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns k: leg l, for l = 1..19, is multiplied by its twiddle, and then
 *   the forward DFT of the 20 legs zin[2*(l*Ls + k)] is taken. Output p of column k goes to
 *   zout[2*(p*OLs + k)]. zout may be zin: an iteration loads all its inputs before it stores.
 *   tw_re is a stream of twiddle records, one set for each group of 2 columns: for each leg 1..19
 *   one record of 8 values, the cosines of the columns, each twice, and then their sines with
 *   alternating sign, [c c ..][-s +s ..]. A set is 152 values, and the kernel reads the set of
 *   its group of columns. A twiddle costs one fused multiply-add and one swap of the real and the
 *   imaginary parts. tw_im is not used.
 *   Any count of at least 1. The main loop takes 2 columns for each iteration; what it leaves:
 *   one column at a time in 128-bit vectors.
 *
 * Figures, one iteration of the main loop: 2 columns
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             183: 64 add/sub, 35 mul, 75 fused multiply-add, 9 sign flips
 *   shuffles               44
 *   loads / stores         58 / 20
 *   values alive at once   23 at most, in the order written
 *   stack, GCC 16.2 -O3    27 stores, 19 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 20 --cil-t2 --isa avx2 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m256d _M_IM = { 0.0, -0.0, 0.0, -0.0 };  /* negate im lanes: x*(-i) */
static const __m128d _M_IM_n = { 0.0, -0.0 };  /* tail twin */
static const __m256d _ZW0_c = { 0.80901699437494745, 0.80901699437494745, 0.80901699437494745, 0.80901699437494745 };
static const __m256d _ZW0_s = { 0.58778525229247314, -0.58778525229247314, 0.58778525229247314, -0.58778525229247314 };
static const __m256d _ZW1_c = { 0.30901699437494745, 0.30901699437494745, 0.30901699437494745, 0.30901699437494745 };
static const __m256d _ZW1_s = { 0.95105651629515353, -0.95105651629515353, 0.95105651629515353, -0.95105651629515353 };
static const __m128d _ZW10_c = { -0.30901699437494734, -0.30901699437494734 };
static const __m128d _ZW10_s = { 0.95105651629515364, -0.95105651629515364 };
static const __m128d _ZW11_c = { -0.80901699437494734, -0.80901699437494734 };
static const __m128d _ZW11_s = { 0.58778525229247325, -0.58778525229247325 };
static const __m128d _ZW12_c = { 0.95105651629515353, 0.95105651629515353 };
static const __m128d _ZW12_s = { 0.3090169943749474, -0.3090169943749474 };
static const __m128d _ZW13_c = { 0.58778525229247314, 0.58778525229247314 };
static const __m128d _ZW13_s = { 0.80901699437494745, -0.80901699437494745 };
static const __m128d _ZW14_c = { -0.58778525229247303, -0.58778525229247303 };
static const __m128d _ZW14_s = { 0.80901699437494745, -0.80901699437494745 };
static const __m128d _ZW15_c = { -0.95105651629515353, -0.95105651629515353 };
static const __m128d _ZW15_s = { 0.30901699437494751, -0.30901699437494751 };
static const __m256d _ZW2_c = { -0.30901699437494734, -0.30901699437494734, -0.30901699437494734, -0.30901699437494734 };
static const __m256d _ZW2_s = { 0.95105651629515364, -0.95105651629515364, 0.95105651629515364, -0.95105651629515364 };
static const __m256d _ZW3_c = { -0.80901699437494734, -0.80901699437494734, -0.80901699437494734, -0.80901699437494734 };
static const __m256d _ZW3_s = { 0.58778525229247325, -0.58778525229247325, 0.58778525229247325, -0.58778525229247325 };
static const __m256d _ZW4_c = { 0.95105651629515353, 0.95105651629515353, 0.95105651629515353, 0.95105651629515353 };
static const __m256d _ZW4_s = { 0.3090169943749474, -0.3090169943749474, 0.3090169943749474, -0.3090169943749474 };
static const __m256d _ZW5_c = { 0.58778525229247314, 0.58778525229247314, 0.58778525229247314, 0.58778525229247314 };
static const __m256d _ZW5_s = { 0.80901699437494745, -0.80901699437494745, 0.80901699437494745, -0.80901699437494745 };
static const __m256d _ZW6_c = { -0.58778525229247303, -0.58778525229247303, -0.58778525229247303, -0.58778525229247303 };
static const __m256d _ZW6_s = { 0.80901699437494745, -0.80901699437494745, 0.80901699437494745, -0.80901699437494745 };
static const __m256d _ZW7_c = { -0.95105651629515353, -0.95105651629515353, -0.95105651629515353, -0.95105651629515353 };
static const __m256d _ZW7_s = { 0.30901699437494751, -0.30901699437494751, 0.30901699437494751, -0.30901699437494751 };
static const __m128d _ZW8_c = { 0.80901699437494745, 0.80901699437494745 };
static const __m128d _ZW8_s = { 0.58778525229247314, -0.58778525229247314 };
static const __m128d _ZW9_c = { 0.30901699437494745, 0.30901699437494745 };
static const __m128d _ZW9_s = { 0.95105651629515353, -0.95105651629515353 };

__attribute__((target("avx2,fma")))
void radix20_z_t2_fwd_avx2(
    const double *            zin,
    const double *            zin_unused,
    double       *            zout,
    double       *            zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im; (void)Gs; (void)OGs;
    size_t k = 0;
    for (; k + 2 <= count; k += 2) {
        const double *twp = tw_re + (k / 2) * (size_t)152;
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m256d z3 = _mm256_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m256d z5 = _mm256_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m256d z7 = _mm256_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m256d z9 = _mm256_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m256d z11 = _mm256_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m256d z13 = _mm256_loadu_pd(&zin[2*((size_t)7*Ls + k)]);
        const __m256d z15 = _mm256_loadu_pd(&zin[2*((size_t)8*Ls + k)]);
        const __m256d z17 = _mm256_loadu_pd(&zin[2*((size_t)9*Ls + k)]);
        const __m256d z19 = _mm256_loadu_pd(&zin[2*((size_t)10*Ls + k)]);
        const __m256d z21 = _mm256_loadu_pd(&zin[2*((size_t)11*Ls + k)]);
        const __m256d z23 = _mm256_loadu_pd(&zin[2*((size_t)12*Ls + k)]);
        const __m256d z25 = _mm256_loadu_pd(&zin[2*((size_t)13*Ls + k)]);
        const __m256d z27 = _mm256_loadu_pd(&zin[2*((size_t)14*Ls + k)]);
        const __m256d z29 = _mm256_loadu_pd(&zin[2*((size_t)15*Ls + k)]);
        const __m256d z31 = _mm256_loadu_pd(&zin[2*((size_t)16*Ls + k)]);
        const __m256d z33 = _mm256_loadu_pd(&zin[2*((size_t)17*Ls + k)]);
        const __m256d z35 = _mm256_loadu_pd(&zin[2*((size_t)18*Ls + k)]);
        const __m256d z37 = _mm256_loadu_pd(&zin[2*((size_t)19*Ls + k)]);
        const __m256d z2 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[0]), z1, _mm256_mul_pd(_mm256_loadu_pd(&twp[4]), _mm256_permute_pd(z1, 0x5)));
        const __m256d z4 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[8]), z3, _mm256_mul_pd(_mm256_loadu_pd(&twp[12]), _mm256_permute_pd(z3, 0x5)));
        const __m256d z6 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[16]), z5, _mm256_mul_pd(_mm256_loadu_pd(&twp[20]), _mm256_permute_pd(z5, 0x5)));
        const __m256d z8 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[24]), z7, _mm256_mul_pd(_mm256_loadu_pd(&twp[28]), _mm256_permute_pd(z7, 0x5)));
        const __m256d z10 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[32]), z9, _mm256_mul_pd(_mm256_loadu_pd(&twp[36]), _mm256_permute_pd(z9, 0x5)));
        const __m256d z12 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[40]), z11, _mm256_mul_pd(_mm256_loadu_pd(&twp[44]), _mm256_permute_pd(z11, 0x5)));
        const __m256d z14 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[48]), z13, _mm256_mul_pd(_mm256_loadu_pd(&twp[52]), _mm256_permute_pd(z13, 0x5)));
        const __m256d z16 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[56]), z15, _mm256_mul_pd(_mm256_loadu_pd(&twp[60]), _mm256_permute_pd(z15, 0x5)));
        const __m256d z18 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[64]), z17, _mm256_mul_pd(_mm256_loadu_pd(&twp[68]), _mm256_permute_pd(z17, 0x5)));
        const __m256d z20 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[72]), z19, _mm256_mul_pd(_mm256_loadu_pd(&twp[76]), _mm256_permute_pd(z19, 0x5)));
        const __m256d z22 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[80]), z21, _mm256_mul_pd(_mm256_loadu_pd(&twp[84]), _mm256_permute_pd(z21, 0x5)));
        const __m256d z24 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[88]), z23, _mm256_mul_pd(_mm256_loadu_pd(&twp[92]), _mm256_permute_pd(z23, 0x5)));
        const __m256d z43 = _mm256_sub_pd(z16, z24);
        const __m256d z40 = _mm256_add_pd(z16, z24);
        const __m256d z44 = _mm256_xor_pd(_mm256_permute_pd(z43, 0x5), _M_IM);
        const __m256d z26 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[96]), z25, _mm256_mul_pd(_mm256_loadu_pd(&twp[100]), _mm256_permute_pd(z25, 0x5)));
        const __m256d z93 = _mm256_sub_pd(z18, z26);
        const __m256d z90 = _mm256_add_pd(z18, z26);
        const __m256d z94 = _mm256_xor_pd(_mm256_permute_pd(z93, 0x5), _M_IM);
        const __m256d z28 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[104]), z27, _mm256_mul_pd(_mm256_loadu_pd(&twp[108]), _mm256_permute_pd(z27, 0x5)));
        const __m256d z61 = _mm256_sub_pd(z20, z28);
        const __m256d z58 = _mm256_add_pd(z20, z28);
        const __m256d z62 = _mm256_xor_pd(_mm256_permute_pd(z61, 0x5), _M_IM);
        const __m256d z30 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[112]), z29, _mm256_mul_pd(_mm256_loadu_pd(&twp[116]), _mm256_permute_pd(z29, 0x5)));
        const __m256d z111 = _mm256_sub_pd(z22, z30);
        const __m256d z108 = _mm256_add_pd(z22, z30);
        const __m256d z112 = _mm256_xor_pd(_mm256_permute_pd(z111, 0x5), _M_IM);
        const __m256d z32 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[120]), z31, _mm256_mul_pd(_mm256_loadu_pd(&twp[124]), _mm256_permute_pd(z31, 0x5)));
        const __m256d z39 = _mm256_add_pd(z8, z32);
        const __m256d z41 = _mm256_sub_pd(z8, z32);
        const __m256d z42 = _mm256_xor_pd(_mm256_permute_pd(z41, 0x5), _M_IM);
        const __m256d z47 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494745), z39, z0);
        const __m256d z52 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494734), z39, z0);
        const __m256d z45 = _mm256_add_pd(z0, z39);
        const __m256d z48 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494734), z40, z47);
        const __m256d z49 = _mm256_fmadd_pd(_mm256_set1_pd(0.61803398874989501), z44, z42);
        const __m256d z53 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494723), z40, z52);
        const __m256d z54 = _mm256_fnmadd_pd(_mm256_set1_pd(0.6180339887498949), z42, z44);
        const __m256d z46 = _mm256_add_pd(z45, z40);
        const __m256d z50 = _mm256_fnmadd_pd(_mm256_set1_pd(0.95105651629515353), z49, z48);
        const __m256d z51 = _mm256_fmadd_pd(_mm256_set1_pd(0.95105651629515353), z49, z48);
        const __m256d z55 = _mm256_fmadd_pd(_mm256_set1_pd(0.95105651629515364), z54, z53);
        const __m256d z56 = _mm256_fnmadd_pd(_mm256_set1_pd(0.95105651629515364), z54, z53);
        const __m256d z34 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[128]), z33, _mm256_mul_pd(_mm256_loadu_pd(&twp[132]), _mm256_permute_pd(z33, 0x5)));
        const __m256d z89 = _mm256_add_pd(z10, z34);
        const __m256d z91 = _mm256_sub_pd(z10, z34);
        const __m256d z92 = _mm256_xor_pd(_mm256_permute_pd(z91, 0x5), _M_IM);
        const __m256d z97 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494745), z89, z2);
        const __m256d z102 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494734), z89, z2);
        const __m256d z95 = _mm256_add_pd(z2, z89);
        const __m256d z98 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494734), z90, z97);
        const __m256d z99 = _mm256_fmadd_pd(_mm256_set1_pd(0.61803398874989501), z94, z92);
        const __m256d z103 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494723), z90, z102);
        const __m256d z104 = _mm256_fnmadd_pd(_mm256_set1_pd(0.6180339887498949), z92, z94);
        const __m256d z96 = _mm256_add_pd(z95, z90);
        const __m256d z100 = _mm256_fnmadd_pd(_mm256_set1_pd(0.95105651629515353), z99, z98);
        const __m256d z101 = _mm256_fmadd_pd(_mm256_set1_pd(0.95105651629515353), z99, z98);
        const __m256d z105 = _mm256_fmadd_pd(_mm256_set1_pd(0.95105651629515364), z104, z103);
        const __m256d z106 = _mm256_fnmadd_pd(_mm256_set1_pd(0.95105651629515364), z104, z103);
        const __m256d z36 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[136]), z35, _mm256_mul_pd(_mm256_loadu_pd(&twp[140]), _mm256_permute_pd(z35, 0x5)));
        const __m256d z57 = _mm256_add_pd(z12, z36);
        const __m256d z59 = _mm256_sub_pd(z12, z36);
        const __m256d z60 = _mm256_xor_pd(_mm256_permute_pd(z59, 0x5), _M_IM);
        const __m256d z65 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494745), z57, z4);
        const __m256d z70 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494734), z57, z4);
        const __m256d z66 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494734), z58, z65);
        const __m256d z67 = _mm256_fmadd_pd(_mm256_set1_pd(0.61803398874989501), z62, z60);
        const __m256d z71 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494723), z58, z70);
        const __m256d z72 = _mm256_fnmadd_pd(_mm256_set1_pd(0.6180339887498949), z60, z62);
        const __m256d z63 = _mm256_add_pd(z4, z57);
        const __m256d z68 = _mm256_fnmadd_pd(_mm256_set1_pd(0.95105651629515353), z67, z66);
        const __m256d z69 = _mm256_fmadd_pd(_mm256_set1_pd(0.95105651629515353), z67, z66);
        const __m256d z73 = _mm256_fmadd_pd(_mm256_set1_pd(0.95105651629515364), z72, z71);
        const __m256d z74 = _mm256_fnmadd_pd(_mm256_set1_pd(0.95105651629515364), z72, z71);
        const __m256d z64 = _mm256_add_pd(z63, z58);
        const __m256d z77 = _mm256_fmadd_pd(_ZW0_c, z69, _mm256_mul_pd(_ZW0_s, _mm256_permute_pd(z69, 0x5)));
        const __m256d z80 = _mm256_fmadd_pd(_ZW1_c, z74, _mm256_mul_pd(_ZW1_s, _mm256_permute_pd(z74, 0x5)));
        const __m256d z83 = _mm256_fmadd_pd(_ZW2_c, z73, _mm256_mul_pd(_ZW2_s, _mm256_permute_pd(z73, 0x5)));
        const __m256d z86 = _mm256_fmadd_pd(_ZW3_c, z68, _mm256_mul_pd(_ZW3_s, _mm256_permute_pd(z68, 0x5)));
        const __m256d z75 = _mm256_sub_pd(z46, z64);
        const __m256d z76 = _mm256_add_pd(z46, z64);
        const __m256d z78 = _mm256_sub_pd(z51, z77);
        const __m256d z79 = _mm256_add_pd(z51, z77);
        const __m256d z81 = _mm256_sub_pd(z56, z80);
        const __m256d z82 = _mm256_add_pd(z56, z80);
        const __m256d z84 = _mm256_sub_pd(z55, z83);
        const __m256d z85 = _mm256_add_pd(z55, z83);
        const __m256d z87 = _mm256_sub_pd(z50, z86);
        const __m256d z88 = _mm256_add_pd(z50, z86);
        const __m256d z38 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[144]), z37, _mm256_mul_pd(_mm256_loadu_pd(&twp[148]), _mm256_permute_pd(z37, 0x5)));
        const __m256d z107 = _mm256_add_pd(z14, z38);
        const __m256d z109 = _mm256_sub_pd(z14, z38);
        const __m256d z110 = _mm256_xor_pd(_mm256_permute_pd(z109, 0x5), _M_IM);
        const __m256d z115 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494745), z107, z6);
        const __m256d z120 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494734), z107, z6);
        const __m256d z116 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494734), z108, z115);
        const __m256d z117 = _mm256_fmadd_pd(_mm256_set1_pd(0.61803398874989501), z112, z110);
        const __m256d z121 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494723), z108, z120);
        const __m256d z122 = _mm256_fnmadd_pd(_mm256_set1_pd(0.6180339887498949), z110, z112);
        const __m256d z113 = _mm256_add_pd(z6, z107);
        const __m256d z118 = _mm256_fnmadd_pd(_mm256_set1_pd(0.95105651629515353), z117, z116);
        const __m256d z119 = _mm256_fmadd_pd(_mm256_set1_pd(0.95105651629515353), z117, z116);
        const __m256d z123 = _mm256_fmadd_pd(_mm256_set1_pd(0.95105651629515364), z122, z121);
        const __m256d z124 = _mm256_fnmadd_pd(_mm256_set1_pd(0.95105651629515364), z122, z121);
        const __m256d z114 = _mm256_add_pd(z113, z108);
        const __m256d z127 = _mm256_fmadd_pd(_ZW0_c, z119, _mm256_mul_pd(_ZW0_s, _mm256_permute_pd(z119, 0x5)));
        const __m256d z130 = _mm256_fmadd_pd(_ZW1_c, z124, _mm256_mul_pd(_ZW1_s, _mm256_permute_pd(z124, 0x5)));
        const __m256d z133 = _mm256_fmadd_pd(_ZW2_c, z123, _mm256_mul_pd(_ZW2_s, _mm256_permute_pd(z123, 0x5)));
        const __m256d z136 = _mm256_fmadd_pd(_ZW3_c, z118, _mm256_mul_pd(_ZW3_s, _mm256_permute_pd(z118, 0x5)));
        const __m256d z125 = _mm256_sub_pd(z96, z114);
        const __m256d z128 = _mm256_sub_pd(z101, z127);
        const __m256d z129 = _mm256_add_pd(z101, z127);
        const __m256d z131 = _mm256_sub_pd(z106, z130);
        const __m256d z132 = _mm256_add_pd(z106, z130);
        const __m256d z134 = _mm256_sub_pd(z105, z133);
        const __m256d z135 = _mm256_add_pd(z105, z133);
        const __m256d z137 = _mm256_sub_pd(z100, z136);
        const __m256d z138 = _mm256_add_pd(z100, z136);
        const __m256d z126 = _mm256_add_pd(z96, z114);
        const __m256d z139 = _mm256_sub_pd(z76, z126);
        const __m256d z140 = _mm256_add_pd(z76, z126);
        const __m256d z153 = _mm256_xor_pd(_mm256_permute_pd(z125, 0x5), _M_IM);
        const __m256d z154 = _mm256_sub_pd(z75, z153);
        const __m256d z155 = _mm256_add_pd(z75, z153);
        const __m256d z141 = _mm256_fmadd_pd(_ZW4_c, z129, _mm256_mul_pd(_ZW4_s, _mm256_permute_pd(z129, 0x5)));
        const __m256d z142 = _mm256_sub_pd(z79, z141);
        const __m256d z143 = _mm256_add_pd(z79, z141);
        const __m256d z144 = _mm256_fmadd_pd(_ZW0_c, z132, _mm256_mul_pd(_ZW0_s, _mm256_permute_pd(z132, 0x5)));
        const __m256d z145 = _mm256_sub_pd(z82, z144);
        const __m256d z146 = _mm256_add_pd(z82, z144);
        const __m256d z147 = _mm256_fmadd_pd(_ZW5_c, z135, _mm256_mul_pd(_ZW5_s, _mm256_permute_pd(z135, 0x5)));
        const __m256d z148 = _mm256_sub_pd(z85, z147);
        const __m256d z149 = _mm256_add_pd(z85, z147);
        const __m256d z150 = _mm256_fmadd_pd(_ZW1_c, z138, _mm256_mul_pd(_ZW1_s, _mm256_permute_pd(z138, 0x5)));
        const __m256d z151 = _mm256_sub_pd(z88, z150);
        const __m256d z152 = _mm256_add_pd(z88, z150);
        const __m256d z156 = _mm256_fmadd_pd(_ZW2_c, z128, _mm256_mul_pd(_ZW2_s, _mm256_permute_pd(z128, 0x5)));
        const __m256d z157 = _mm256_sub_pd(z78, z156);
        const __m256d z158 = _mm256_add_pd(z78, z156);
        const __m256d z159 = _mm256_fmadd_pd(_ZW6_c, z131, _mm256_mul_pd(_ZW6_s, _mm256_permute_pd(z131, 0x5)));
        const __m256d z160 = _mm256_sub_pd(z81, z159);
        const __m256d z161 = _mm256_add_pd(z81, z159);
        const __m256d z162 = _mm256_fmadd_pd(_ZW3_c, z134, _mm256_mul_pd(_ZW3_s, _mm256_permute_pd(z134, 0x5)));
        const __m256d z163 = _mm256_sub_pd(z84, z162);
        const __m256d z164 = _mm256_add_pd(z84, z162);
        const __m256d z165 = _mm256_fmadd_pd(_ZW7_c, z137, _mm256_mul_pd(_ZW7_s, _mm256_permute_pd(z137, 0x5)));
        const __m256d z166 = _mm256_sub_pd(z87, z165);
        const __m256d z167 = _mm256_add_pd(z87, z165);
        _mm256_storeu_pd(&zout[2*((size_t)0*OLs + k)], z140);
        _mm256_storeu_pd(&zout[2*((size_t)1*OLs + k)], z143);
        _mm256_storeu_pd(&zout[2*((size_t)2*OLs + k)], z146);
        _mm256_storeu_pd(&zout[2*((size_t)3*OLs + k)], z149);
        _mm256_storeu_pd(&zout[2*((size_t)4*OLs + k)], z152);
        _mm256_storeu_pd(&zout[2*((size_t)5*OLs + k)], z155);
        _mm256_storeu_pd(&zout[2*((size_t)6*OLs + k)], z158);
        _mm256_storeu_pd(&zout[2*((size_t)7*OLs + k)], z161);
        _mm256_storeu_pd(&zout[2*((size_t)8*OLs + k)], z164);
        _mm256_storeu_pd(&zout[2*((size_t)9*OLs + k)], z167);
        _mm256_storeu_pd(&zout[2*((size_t)10*OLs + k)], z139);
        _mm256_storeu_pd(&zout[2*((size_t)11*OLs + k)], z142);
        _mm256_storeu_pd(&zout[2*((size_t)12*OLs + k)], z145);
        _mm256_storeu_pd(&zout[2*((size_t)13*OLs + k)], z148);
        _mm256_storeu_pd(&zout[2*((size_t)14*OLs + k)], z151);
        _mm256_storeu_pd(&zout[2*((size_t)15*OLs + k)], z154);
        _mm256_storeu_pd(&zout[2*((size_t)16*OLs + k)], z157);
        _mm256_storeu_pd(&zout[2*((size_t)17*OLs + k)], z160);
        _mm256_storeu_pd(&zout[2*((size_t)18*OLs + k)], z163);
        _mm256_storeu_pd(&zout[2*((size_t)19*OLs + k)], z166);
    }
    /* odd-count tail: same DAG at VEX-128, one complex per iteration */
    for (; k < count; ++k) {
        const double *twp = tw_re + (k / 2) * (size_t)152;
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m128d z1 = _mm_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m128d z3 = _mm_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m128d z5 = _mm_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m128d z7 = _mm_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m128d z9 = _mm_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m128d z11 = _mm_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m128d z13 = _mm_loadu_pd(&zin[2*((size_t)7*Ls + k)]);
        const __m128d z15 = _mm_loadu_pd(&zin[2*((size_t)8*Ls + k)]);
        const __m128d z17 = _mm_loadu_pd(&zin[2*((size_t)9*Ls + k)]);
        const __m128d z19 = _mm_loadu_pd(&zin[2*((size_t)10*Ls + k)]);
        const __m128d z21 = _mm_loadu_pd(&zin[2*((size_t)11*Ls + k)]);
        const __m128d z23 = _mm_loadu_pd(&zin[2*((size_t)12*Ls + k)]);
        const __m128d z25 = _mm_loadu_pd(&zin[2*((size_t)13*Ls + k)]);
        const __m128d z27 = _mm_loadu_pd(&zin[2*((size_t)14*Ls + k)]);
        const __m128d z29 = _mm_loadu_pd(&zin[2*((size_t)15*Ls + k)]);
        const __m128d z31 = _mm_loadu_pd(&zin[2*((size_t)16*Ls + k)]);
        const __m128d z33 = _mm_loadu_pd(&zin[2*((size_t)17*Ls + k)]);
        const __m128d z35 = _mm_loadu_pd(&zin[2*((size_t)18*Ls + k)]);
        const __m128d z37 = _mm_loadu_pd(&zin[2*((size_t)19*Ls + k)]);
        const __m128d z2 = _mm_fmadd_pd(_mm_loadu_pd(&twp[0]), z1, _mm_mul_pd(_mm_loadu_pd(&twp[4]), _mm_permute_pd(z1, 0x1)));
        const __m128d z4 = _mm_fmadd_pd(_mm_loadu_pd(&twp[8]), z3, _mm_mul_pd(_mm_loadu_pd(&twp[12]), _mm_permute_pd(z3, 0x1)));
        const __m128d z6 = _mm_fmadd_pd(_mm_loadu_pd(&twp[16]), z5, _mm_mul_pd(_mm_loadu_pd(&twp[20]), _mm_permute_pd(z5, 0x1)));
        const __m128d z8 = _mm_fmadd_pd(_mm_loadu_pd(&twp[24]), z7, _mm_mul_pd(_mm_loadu_pd(&twp[28]), _mm_permute_pd(z7, 0x1)));
        const __m128d z10 = _mm_fmadd_pd(_mm_loadu_pd(&twp[32]), z9, _mm_mul_pd(_mm_loadu_pd(&twp[36]), _mm_permute_pd(z9, 0x1)));
        const __m128d z12 = _mm_fmadd_pd(_mm_loadu_pd(&twp[40]), z11, _mm_mul_pd(_mm_loadu_pd(&twp[44]), _mm_permute_pd(z11, 0x1)));
        const __m128d z14 = _mm_fmadd_pd(_mm_loadu_pd(&twp[48]), z13, _mm_mul_pd(_mm_loadu_pd(&twp[52]), _mm_permute_pd(z13, 0x1)));
        const __m128d z16 = _mm_fmadd_pd(_mm_loadu_pd(&twp[56]), z15, _mm_mul_pd(_mm_loadu_pd(&twp[60]), _mm_permute_pd(z15, 0x1)));
        const __m128d z18 = _mm_fmadd_pd(_mm_loadu_pd(&twp[64]), z17, _mm_mul_pd(_mm_loadu_pd(&twp[68]), _mm_permute_pd(z17, 0x1)));
        const __m128d z20 = _mm_fmadd_pd(_mm_loadu_pd(&twp[72]), z19, _mm_mul_pd(_mm_loadu_pd(&twp[76]), _mm_permute_pd(z19, 0x1)));
        const __m128d z22 = _mm_fmadd_pd(_mm_loadu_pd(&twp[80]), z21, _mm_mul_pd(_mm_loadu_pd(&twp[84]), _mm_permute_pd(z21, 0x1)));
        const __m128d z24 = _mm_fmadd_pd(_mm_loadu_pd(&twp[88]), z23, _mm_mul_pd(_mm_loadu_pd(&twp[92]), _mm_permute_pd(z23, 0x1)));
        const __m128d z43 = _mm_sub_pd(z16, z24);
        const __m128d z40 = _mm_add_pd(z16, z24);
        const __m128d z44 = _mm_xor_pd(_mm_permute_pd(z43, 0x1), _M_IM_n);
        const __m128d z26 = _mm_fmadd_pd(_mm_loadu_pd(&twp[96]), z25, _mm_mul_pd(_mm_loadu_pd(&twp[100]), _mm_permute_pd(z25, 0x1)));
        const __m128d z93 = _mm_sub_pd(z18, z26);
        const __m128d z90 = _mm_add_pd(z18, z26);
        const __m128d z94 = _mm_xor_pd(_mm_permute_pd(z93, 0x1), _M_IM_n);
        const __m128d z28 = _mm_fmadd_pd(_mm_loadu_pd(&twp[104]), z27, _mm_mul_pd(_mm_loadu_pd(&twp[108]), _mm_permute_pd(z27, 0x1)));
        const __m128d z61 = _mm_sub_pd(z20, z28);
        const __m128d z58 = _mm_add_pd(z20, z28);
        const __m128d z62 = _mm_xor_pd(_mm_permute_pd(z61, 0x1), _M_IM_n);
        const __m128d z30 = _mm_fmadd_pd(_mm_loadu_pd(&twp[112]), z29, _mm_mul_pd(_mm_loadu_pd(&twp[116]), _mm_permute_pd(z29, 0x1)));
        const __m128d z111 = _mm_sub_pd(z22, z30);
        const __m128d z108 = _mm_add_pd(z22, z30);
        const __m128d z112 = _mm_xor_pd(_mm_permute_pd(z111, 0x1), _M_IM_n);
        const __m128d z32 = _mm_fmadd_pd(_mm_loadu_pd(&twp[120]), z31, _mm_mul_pd(_mm_loadu_pd(&twp[124]), _mm_permute_pd(z31, 0x1)));
        const __m128d z39 = _mm_add_pd(z8, z32);
        const __m128d z41 = _mm_sub_pd(z8, z32);
        const __m128d z42 = _mm_xor_pd(_mm_permute_pd(z41, 0x1), _M_IM_n);
        const __m128d z47 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494745), z39, z0);
        const __m128d z52 = _mm_fnmadd_pd(_mm_set1_pd(0.80901699437494734), z39, z0);
        const __m128d z45 = _mm_add_pd(z0, z39);
        const __m128d z48 = _mm_fnmadd_pd(_mm_set1_pd(0.80901699437494734), z40, z47);
        const __m128d z49 = _mm_fmadd_pd(_mm_set1_pd(0.61803398874989501), z44, z42);
        const __m128d z53 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494723), z40, z52);
        const __m128d z54 = _mm_fnmadd_pd(_mm_set1_pd(0.6180339887498949), z42, z44);
        const __m128d z46 = _mm_add_pd(z45, z40);
        const __m128d z50 = _mm_fnmadd_pd(_mm_set1_pd(0.95105651629515353), z49, z48);
        const __m128d z51 = _mm_fmadd_pd(_mm_set1_pd(0.95105651629515353), z49, z48);
        const __m128d z55 = _mm_fmadd_pd(_mm_set1_pd(0.95105651629515364), z54, z53);
        const __m128d z56 = _mm_fnmadd_pd(_mm_set1_pd(0.95105651629515364), z54, z53);
        const __m128d z34 = _mm_fmadd_pd(_mm_loadu_pd(&twp[128]), z33, _mm_mul_pd(_mm_loadu_pd(&twp[132]), _mm_permute_pd(z33, 0x1)));
        const __m128d z89 = _mm_add_pd(z10, z34);
        const __m128d z91 = _mm_sub_pd(z10, z34);
        const __m128d z92 = _mm_xor_pd(_mm_permute_pd(z91, 0x1), _M_IM_n);
        const __m128d z97 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494745), z89, z2);
        const __m128d z102 = _mm_fnmadd_pd(_mm_set1_pd(0.80901699437494734), z89, z2);
        const __m128d z95 = _mm_add_pd(z2, z89);
        const __m128d z98 = _mm_fnmadd_pd(_mm_set1_pd(0.80901699437494734), z90, z97);
        const __m128d z99 = _mm_fmadd_pd(_mm_set1_pd(0.61803398874989501), z94, z92);
        const __m128d z103 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494723), z90, z102);
        const __m128d z104 = _mm_fnmadd_pd(_mm_set1_pd(0.6180339887498949), z92, z94);
        const __m128d z96 = _mm_add_pd(z95, z90);
        const __m128d z100 = _mm_fnmadd_pd(_mm_set1_pd(0.95105651629515353), z99, z98);
        const __m128d z101 = _mm_fmadd_pd(_mm_set1_pd(0.95105651629515353), z99, z98);
        const __m128d z105 = _mm_fmadd_pd(_mm_set1_pd(0.95105651629515364), z104, z103);
        const __m128d z106 = _mm_fnmadd_pd(_mm_set1_pd(0.95105651629515364), z104, z103);
        const __m128d z36 = _mm_fmadd_pd(_mm_loadu_pd(&twp[136]), z35, _mm_mul_pd(_mm_loadu_pd(&twp[140]), _mm_permute_pd(z35, 0x1)));
        const __m128d z57 = _mm_add_pd(z12, z36);
        const __m128d z59 = _mm_sub_pd(z12, z36);
        const __m128d z60 = _mm_xor_pd(_mm_permute_pd(z59, 0x1), _M_IM_n);
        const __m128d z65 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494745), z57, z4);
        const __m128d z70 = _mm_fnmadd_pd(_mm_set1_pd(0.80901699437494734), z57, z4);
        const __m128d z66 = _mm_fnmadd_pd(_mm_set1_pd(0.80901699437494734), z58, z65);
        const __m128d z67 = _mm_fmadd_pd(_mm_set1_pd(0.61803398874989501), z62, z60);
        const __m128d z71 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494723), z58, z70);
        const __m128d z72 = _mm_fnmadd_pd(_mm_set1_pd(0.6180339887498949), z60, z62);
        const __m128d z63 = _mm_add_pd(z4, z57);
        const __m128d z68 = _mm_fnmadd_pd(_mm_set1_pd(0.95105651629515353), z67, z66);
        const __m128d z69 = _mm_fmadd_pd(_mm_set1_pd(0.95105651629515353), z67, z66);
        const __m128d z73 = _mm_fmadd_pd(_mm_set1_pd(0.95105651629515364), z72, z71);
        const __m128d z74 = _mm_fnmadd_pd(_mm_set1_pd(0.95105651629515364), z72, z71);
        const __m128d z64 = _mm_add_pd(z63, z58);
        const __m128d z77 = _mm_fmadd_pd(_ZW8_c, z69, _mm_mul_pd(_ZW8_s, _mm_permute_pd(z69, 0x1)));
        const __m128d z80 = _mm_fmadd_pd(_ZW9_c, z74, _mm_mul_pd(_ZW9_s, _mm_permute_pd(z74, 0x1)));
        const __m128d z83 = _mm_fmadd_pd(_ZW10_c, z73, _mm_mul_pd(_ZW10_s, _mm_permute_pd(z73, 0x1)));
        const __m128d z86 = _mm_fmadd_pd(_ZW11_c, z68, _mm_mul_pd(_ZW11_s, _mm_permute_pd(z68, 0x1)));
        const __m128d z75 = _mm_sub_pd(z46, z64);
        const __m128d z76 = _mm_add_pd(z46, z64);
        const __m128d z78 = _mm_sub_pd(z51, z77);
        const __m128d z79 = _mm_add_pd(z51, z77);
        const __m128d z81 = _mm_sub_pd(z56, z80);
        const __m128d z82 = _mm_add_pd(z56, z80);
        const __m128d z84 = _mm_sub_pd(z55, z83);
        const __m128d z85 = _mm_add_pd(z55, z83);
        const __m128d z87 = _mm_sub_pd(z50, z86);
        const __m128d z88 = _mm_add_pd(z50, z86);
        const __m128d z38 = _mm_fmadd_pd(_mm_loadu_pd(&twp[144]), z37, _mm_mul_pd(_mm_loadu_pd(&twp[148]), _mm_permute_pd(z37, 0x1)));
        const __m128d z107 = _mm_add_pd(z14, z38);
        const __m128d z109 = _mm_sub_pd(z14, z38);
        const __m128d z110 = _mm_xor_pd(_mm_permute_pd(z109, 0x1), _M_IM_n);
        const __m128d z115 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494745), z107, z6);
        const __m128d z120 = _mm_fnmadd_pd(_mm_set1_pd(0.80901699437494734), z107, z6);
        const __m128d z116 = _mm_fnmadd_pd(_mm_set1_pd(0.80901699437494734), z108, z115);
        const __m128d z117 = _mm_fmadd_pd(_mm_set1_pd(0.61803398874989501), z112, z110);
        const __m128d z121 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494723), z108, z120);
        const __m128d z122 = _mm_fnmadd_pd(_mm_set1_pd(0.6180339887498949), z110, z112);
        const __m128d z113 = _mm_add_pd(z6, z107);
        const __m128d z118 = _mm_fnmadd_pd(_mm_set1_pd(0.95105651629515353), z117, z116);
        const __m128d z119 = _mm_fmadd_pd(_mm_set1_pd(0.95105651629515353), z117, z116);
        const __m128d z123 = _mm_fmadd_pd(_mm_set1_pd(0.95105651629515364), z122, z121);
        const __m128d z124 = _mm_fnmadd_pd(_mm_set1_pd(0.95105651629515364), z122, z121);
        const __m128d z114 = _mm_add_pd(z113, z108);
        const __m128d z127 = _mm_fmadd_pd(_ZW8_c, z119, _mm_mul_pd(_ZW8_s, _mm_permute_pd(z119, 0x1)));
        const __m128d z130 = _mm_fmadd_pd(_ZW9_c, z124, _mm_mul_pd(_ZW9_s, _mm_permute_pd(z124, 0x1)));
        const __m128d z133 = _mm_fmadd_pd(_ZW10_c, z123, _mm_mul_pd(_ZW10_s, _mm_permute_pd(z123, 0x1)));
        const __m128d z136 = _mm_fmadd_pd(_ZW11_c, z118, _mm_mul_pd(_ZW11_s, _mm_permute_pd(z118, 0x1)));
        const __m128d z125 = _mm_sub_pd(z96, z114);
        const __m128d z128 = _mm_sub_pd(z101, z127);
        const __m128d z129 = _mm_add_pd(z101, z127);
        const __m128d z131 = _mm_sub_pd(z106, z130);
        const __m128d z132 = _mm_add_pd(z106, z130);
        const __m128d z134 = _mm_sub_pd(z105, z133);
        const __m128d z135 = _mm_add_pd(z105, z133);
        const __m128d z137 = _mm_sub_pd(z100, z136);
        const __m128d z138 = _mm_add_pd(z100, z136);
        const __m128d z126 = _mm_add_pd(z96, z114);
        const __m128d z139 = _mm_sub_pd(z76, z126);
        const __m128d z140 = _mm_add_pd(z76, z126);
        const __m128d z153 = _mm_xor_pd(_mm_permute_pd(z125, 0x1), _M_IM_n);
        const __m128d z154 = _mm_sub_pd(z75, z153);
        const __m128d z155 = _mm_add_pd(z75, z153);
        const __m128d z141 = _mm_fmadd_pd(_ZW12_c, z129, _mm_mul_pd(_ZW12_s, _mm_permute_pd(z129, 0x1)));
        const __m128d z142 = _mm_sub_pd(z79, z141);
        const __m128d z143 = _mm_add_pd(z79, z141);
        const __m128d z144 = _mm_fmadd_pd(_ZW8_c, z132, _mm_mul_pd(_ZW8_s, _mm_permute_pd(z132, 0x1)));
        const __m128d z145 = _mm_sub_pd(z82, z144);
        const __m128d z146 = _mm_add_pd(z82, z144);
        const __m128d z147 = _mm_fmadd_pd(_ZW13_c, z135, _mm_mul_pd(_ZW13_s, _mm_permute_pd(z135, 0x1)));
        const __m128d z148 = _mm_sub_pd(z85, z147);
        const __m128d z149 = _mm_add_pd(z85, z147);
        const __m128d z150 = _mm_fmadd_pd(_ZW9_c, z138, _mm_mul_pd(_ZW9_s, _mm_permute_pd(z138, 0x1)));
        const __m128d z151 = _mm_sub_pd(z88, z150);
        const __m128d z152 = _mm_add_pd(z88, z150);
        const __m128d z156 = _mm_fmadd_pd(_ZW10_c, z128, _mm_mul_pd(_ZW10_s, _mm_permute_pd(z128, 0x1)));
        const __m128d z157 = _mm_sub_pd(z78, z156);
        const __m128d z158 = _mm_add_pd(z78, z156);
        const __m128d z159 = _mm_fmadd_pd(_ZW14_c, z131, _mm_mul_pd(_ZW14_s, _mm_permute_pd(z131, 0x1)));
        const __m128d z160 = _mm_sub_pd(z81, z159);
        const __m128d z161 = _mm_add_pd(z81, z159);
        const __m128d z162 = _mm_fmadd_pd(_ZW11_c, z134, _mm_mul_pd(_ZW11_s, _mm_permute_pd(z134, 0x1)));
        const __m128d z163 = _mm_sub_pd(z84, z162);
        const __m128d z164 = _mm_add_pd(z84, z162);
        const __m128d z165 = _mm_fmadd_pd(_ZW15_c, z137, _mm_mul_pd(_ZW15_s, _mm_permute_pd(z137, 0x1)));
        const __m128d z166 = _mm_sub_pd(z87, z165);
        const __m128d z167 = _mm_add_pd(z87, z165);
        _mm_storeu_pd(&zout[2*((size_t)0*OLs + k)], z140);
        _mm_storeu_pd(&zout[2*((size_t)1*OLs + k)], z143);
        _mm_storeu_pd(&zout[2*((size_t)2*OLs + k)], z146);
        _mm_storeu_pd(&zout[2*((size_t)3*OLs + k)], z149);
        _mm_storeu_pd(&zout[2*((size_t)4*OLs + k)], z152);
        _mm_storeu_pd(&zout[2*((size_t)5*OLs + k)], z155);
        _mm_storeu_pd(&zout[2*((size_t)6*OLs + k)], z158);
        _mm_storeu_pd(&zout[2*((size_t)7*OLs + k)], z161);
        _mm_storeu_pd(&zout[2*((size_t)8*OLs + k)], z164);
        _mm_storeu_pd(&zout[2*((size_t)9*OLs + k)], z167);
        _mm_storeu_pd(&zout[2*((size_t)10*OLs + k)], z139);
        _mm_storeu_pd(&zout[2*((size_t)11*OLs + k)], z142);
        _mm_storeu_pd(&zout[2*((size_t)12*OLs + k)], z145);
        _mm_storeu_pd(&zout[2*((size_t)13*OLs + k)], z148);
        _mm_storeu_pd(&zout[2*((size_t)14*OLs + k)], z151);
        _mm_storeu_pd(&zout[2*((size_t)15*OLs + k)], z154);
        _mm_storeu_pd(&zout[2*((size_t)16*OLs + k)], z157);
        _mm_storeu_pd(&zout[2*((size_t)17*OLs + k)], z160);
        _mm_storeu_pd(&zout[2*((size_t)18*OLs + k)], z163);
        _mm_storeu_pd(&zout[2*((size_t)19*OLs + k)], z166);
    }
}
