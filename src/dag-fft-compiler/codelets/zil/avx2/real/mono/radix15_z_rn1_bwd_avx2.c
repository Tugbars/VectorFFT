/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix15_z_rn1_bwd_avx2 - the whole backward transform to 15 real points.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns k: the backward DFT that gives 15 real values. Its input is the
 *   half spectrum, bin p at zin[2*(p*Ls + k)] for p = 0..7; a bin above 7 is the conjugate of its
 *   mirror. The real output l goes to zout[l*OLs + k], l = 0..14. Not normalized. No twiddle
 *   table. With count = 1 the kernel is one whole real transform.
 *   Any count of at least 1. The main loop takes 2 columns for each iteration; what it leaves:
 *   one column at a time in 128-bit vectors.
 *
 * Figures, one iteration of the main loop: 2 columns
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             137: 39 add/sub, 7 mul, 83 fused multiply-add, 8 sign flips
 *   shuffles               54
 *   loads / stores         15 / 30
 *   values alive at once   27 at most, in the order written
 *   stack, GCC 16.2 -O3    38 stores, 33 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 15 --cil-rn1 --cil-bwd --isa avx2 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m256d _M_RE = { -0.0, 0.0, -0.0, 0.0 };  /* negate re lanes: x*(+i) */
static const __m128d _M_RE_n = { -0.0, 0.0 };  /* tail twin */
static const __m256d _ZW0_c = { 0.40673664307580015, 0.40673664307580015, 0.40673664307580015, 0.40673664307580015 };
static const __m256d _ZW0_s = { -0, 0, -0, 0 };
static const __m256d _ZW1_c = { 0.74314482547739413, 0.74314482547739413, 0.74314482547739413, 0.74314482547739413 };
static const __m256d _ZW1_s = { -0, 0, -0, 0 };
static const __m256d _ZW10_c = { 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871 };
static const __m256d _ZW10_s = { -0, 0, -0, 0 };
static const __m256d _ZW11_c = { 1, 1, 1, 1 };
static const __m256d _ZW11_s = { -0.95105651629515353, 0.95105651629515353, -0.95105651629515353, 0.95105651629515353 };
static const __m256d _ZW12_c = { 1, 1, 1, 1 };
static const __m256d _ZW12_s = { -0.58778525229247325, 0.58778525229247325, -0.58778525229247325, 0.58778525229247325 };
static const __m256d _ZW13_c = { 1, 1, 1, 1 };
static const __m256d _ZW13_s = { -0.95105651629515364, 0.95105651629515364, -0.95105651629515364, 0.95105651629515364 };
static const __m256d _ZW14_c = { 1, 1, 1, 1 };
static const __m256d _ZW14_s = { -0.58778525229247303, 0.58778525229247303, -0.58778525229247303, 0.58778525229247303 };
static const __m256d _ZW15_c = { 1, 1, 1, 1 };
static const __m256d _ZW15_s = { -0.86602540378443837, 0.86602540378443837, -0.86602540378443837, 0.86602540378443837 };
static const __m256d _ZW16_c = { 1, 1, 1, 1 };
static const __m256d _ZW16_s = { -0.74314482547739402, 0.74314482547739402, -0.74314482547739402, 0.74314482547739402 };
static const __m256d _ZW17_c = { 1, 1, 1, 1 };
static const __m256d _ZW17_s = { -0.86602540378443871, 0.86602540378443871, -0.86602540378443871, 0.86602540378443871 };
static const __m256d _ZW18_c = { 1, 1, 1, 1 };
static const __m256d _ZW18_s = { -0.20791169081775931, 0.20791169081775931, -0.20791169081775931, 0.20791169081775931 };
static const __m128d _ZW19_c = { 0.40673664307580015, 0.40673664307580015 };
static const __m128d _ZW19_s = { -0, 0 };
static const __m256d _ZW2_c = { 0.9945218953682734, 0.9945218953682734, 0.9945218953682734, 0.9945218953682734 };
static const __m256d _ZW2_s = { -0, 0, -0, 0 };
static const __m128d _ZW20_c = { 0.74314482547739413, 0.74314482547739413 };
static const __m128d _ZW20_s = { -0, 0 };
static const __m128d _ZW21_c = { 0.9945218953682734, 0.9945218953682734 };
static const __m128d _ZW21_s = { -0, 0 };
static const __m128d _ZW22_c = { 0.20791169081775931, 0.20791169081775931 };
static const __m128d _ZW22_s = { -0, 0 };
static const __m128d _ZW23_c = { 0.95105651629515353, 0.95105651629515353 };
static const __m128d _ZW23_s = { -0, 0 };
static const __m128d _ZW24_c = { 0.58778525229247325, 0.58778525229247325 };
static const __m128d _ZW24_s = { -0, 0 };
static const __m128d _ZW25_c = { 1, 1 };
static const __m128d _ZW25_s = { -0.74314482547739413, 0.74314482547739413 };
static const __m128d _ZW26_c = { 1, 1 };
static const __m128d _ZW26_s = { -0.9945218953682734, 0.9945218953682734 };
static const __m128d _ZW27_c = { 1, 1 };
static const __m128d _ZW27_s = { -0.20791169081775907, 0.20791169081775907 };
static const __m128d _ZW28_c = { 1, 1 };
static const __m128d _ZW28_s = { -0.40673664307580015, 0.40673664307580015 };
static const __m128d _ZW29_c = { 0.86602540378443871, 0.86602540378443871 };
static const __m128d _ZW29_s = { -0, 0 };
static const __m256d _ZW3_c = { 0.20791169081775931, 0.20791169081775931, 0.20791169081775931, 0.20791169081775931 };
static const __m256d _ZW3_s = { -0, 0, -0, 0 };
static const __m128d _ZW30_c = { 1, 1 };
static const __m128d _ZW30_s = { -0.95105651629515353, 0.95105651629515353 };
static const __m128d _ZW31_c = { 1, 1 };
static const __m128d _ZW31_s = { -0.58778525229247325, 0.58778525229247325 };
static const __m128d _ZW32_c = { 1, 1 };
static const __m128d _ZW32_s = { -0.95105651629515364, 0.95105651629515364 };
static const __m128d _ZW33_c = { 1, 1 };
static const __m128d _ZW33_s = { -0.58778525229247303, 0.58778525229247303 };
static const __m128d _ZW34_c = { 1, 1 };
static const __m128d _ZW34_s = { -0.86602540378443837, 0.86602540378443837 };
static const __m128d _ZW35_c = { 1, 1 };
static const __m128d _ZW35_s = { -0.74314482547739402, 0.74314482547739402 };
static const __m128d _ZW36_c = { 1, 1 };
static const __m128d _ZW36_s = { -0.86602540378443871, 0.86602540378443871 };
static const __m128d _ZW37_c = { 1, 1 };
static const __m128d _ZW37_s = { -0.20791169081775931, 0.20791169081775931 };
static const __m256d _ZW4_c = { 0.95105651629515353, 0.95105651629515353, 0.95105651629515353, 0.95105651629515353 };
static const __m256d _ZW4_s = { -0, 0, -0, 0 };
static const __m256d _ZW5_c = { 0.58778525229247325, 0.58778525229247325, 0.58778525229247325, 0.58778525229247325 };
static const __m256d _ZW5_s = { -0, 0, -0, 0 };
static const __m256d _ZW6_c = { 1, 1, 1, 1 };
static const __m256d _ZW6_s = { -0.74314482547739413, 0.74314482547739413, -0.74314482547739413, 0.74314482547739413 };
static const __m256d _ZW7_c = { 1, 1, 1, 1 };
static const __m256d _ZW7_s = { -0.9945218953682734, 0.9945218953682734, -0.9945218953682734, 0.9945218953682734 };
static const __m256d _ZW8_c = { 1, 1, 1, 1 };
static const __m256d _ZW8_s = { -0.20791169081775907, 0.20791169081775907, -0.20791169081775907, 0.20791169081775907 };
static const __m256d _ZW9_c = { 1, 1, 1, 1 };
static const __m256d _ZW9_s = { -0.40673664307580015, 0.40673664307580015, -0.40673664307580015, 0.40673664307580015 };

__attribute__((target("avx2,fma")))
void radix15_z_rn1_bwd_avx2(
    const double *            zin,
    const double *            zin_unused,
    double       *            zout,
    double       *            zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im; (void)Gs; (void)OGs; (void)tw_re;
    size_t k = 0;
    for (; k + 2 <= count; k += 2) {
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m256d z2 = _mm256_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m256d z3 = _mm256_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m256d z4 = _mm256_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m256d z5 = _mm256_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m256d z6 = _mm256_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m256d z7 = _mm256_loadu_pd(&zin[2*((size_t)7*Ls + k)]);
        const __m256d z8 = _mm256_xor_pd(_mm256_loadu_pd(&zin[2*((size_t)7*Ls + k)]), _mm256_setr_pd(0.0, -0.0, 0.0, -0.0));
        const __m256d z9 = _mm256_xor_pd(_mm256_loadu_pd(&zin[2*((size_t)6*Ls + k)]), _mm256_setr_pd(0.0, -0.0, 0.0, -0.0));
        const __m256d z10 = _mm256_xor_pd(_mm256_loadu_pd(&zin[2*((size_t)5*Ls + k)]), _mm256_setr_pd(0.0, -0.0, 0.0, -0.0));
        const __m256d z11 = _mm256_xor_pd(_mm256_loadu_pd(&zin[2*((size_t)4*Ls + k)]), _mm256_setr_pd(0.0, -0.0, 0.0, -0.0));
        const __m256d z12 = _mm256_xor_pd(_mm256_loadu_pd(&zin[2*((size_t)3*Ls + k)]), _mm256_setr_pd(0.0, -0.0, 0.0, -0.0));
        const __m256d z13 = _mm256_xor_pd(_mm256_loadu_pd(&zin[2*((size_t)2*Ls + k)]), _mm256_setr_pd(0.0, -0.0, 0.0, -0.0));
        const __m256d z14 = _mm256_xor_pd(_mm256_loadu_pd(&zin[2*((size_t)1*Ls + k)]), _mm256_setr_pd(0.0, -0.0, 0.0, -0.0));
        const __m256d z34 = _mm256_sub_pd(z7, z8);
        const __m256d z21 = _mm256_add_pd(z7, z8);
        const __m256d z32 = _mm256_sub_pd(z6, z9);
        const __m256d z20 = _mm256_add_pd(z6, z9);
        const __m256d z30 = _mm256_sub_pd(z5, z10);
        const __m256d z19 = _mm256_add_pd(z5, z10);
        const __m256d z28 = _mm256_sub_pd(z4, z11);
        const __m256d z18 = _mm256_add_pd(z4, z11);
        const __m256d z26 = _mm256_sub_pd(z3, z12);
        const __m256d z17 = _mm256_add_pd(z3, z12);
        const __m256d z24 = _mm256_sub_pd(z2, z13);
        const __m256d z16 = _mm256_add_pd(z2, z13);
        const __m256d z22 = _mm256_sub_pd(z1, z14);
        const __m256d z15 = _mm256_add_pd(z1, z14);
        const __m256d z23 = _mm256_xor_pd(_mm256_permute_pd(z22, 0x5), _M_RE);
        const __m256d z43 = _mm256_fmadd_pd(_mm256_set1_pd(0.91354545764260087), z15, z0);
        const __m256d z44 = _mm256_mul_pd(_ZW0_c, z23);
        const __m256d z59 = _mm256_fmadd_pd(_mm256_set1_pd(0.66913060635885824), z15, z0);
        const __m256d z60 = _mm256_mul_pd(_ZW1_c, z23);
        const __m256d z75 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494745), z15, z0);
        const __m256d z90 = _mm256_fnmadd_pd(_mm256_set1_pd(0.10452846326765333), z15, z0);
        const __m256d z91 = _mm256_mul_pd(_ZW2_c, z23);
        const __m256d z106 = _mm256_fnmadd_pd(_mm256_set1_pd(0.49999999999999978), z15, z0);
        const __m256d z120 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494734), z15, z0);
        const __m256d z135 = _mm256_fnmadd_pd(_mm256_set1_pd(0.97814760073380569), z15, z0);
        const __m256d z136 = _mm256_mul_pd(_ZW3_c, z23);
        const __m256d z36 = _mm256_add_pd(z0, z15);
        const __m256d z76 = _mm256_mul_pd(_ZW4_c, z23);
        const __m256d z121 = _mm256_mul_pd(_ZW5_c, z23);
        const __m256d z45 = _mm256_fmadd_pd(_mm256_set1_pd(0.66913060635885824), z16, z43);
        const __m256d z46 = _mm256_fmadd_pd(_ZW6_s, _mm256_permute_pd(z24, 0x5), z44);
        const __m256d z61 = _mm256_fnmadd_pd(_mm256_set1_pd(0.10452846326765333), z16, z59);
        const __m256d z62 = _mm256_fmadd_pd(_ZW7_s, _mm256_permute_pd(z24, 0x5), z60);
        const __m256d z77 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494734), z16, z75);
        const __m256d z92 = _mm256_fnmadd_pd(_mm256_set1_pd(0.97814760073380569), z16, z90);
        const __m256d z93 = _mm256_fnmadd_pd(_ZW8_s, _mm256_permute_pd(z24, 0x5), z91);
        const __m256d z108 = _mm256_fnmadd_pd(_mm256_set1_pd(0.50000000000000044), z16, z106);
        const __m256d z122 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494723), z16, z120);
        const __m256d z137 = _mm256_fmadd_pd(_mm256_set1_pd(0.91354545764260098), z16, z135);
        const __m256d z138 = _mm256_fnmadd_pd(_ZW9_s, _mm256_permute_pd(z24, 0x5), z136);
        const __m256d z107 = _mm256_mul_pd(_ZW10_c, z23);
        const __m256d z37 = _mm256_add_pd(z36, z16);
        const __m256d z47 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494745), z17, z45);
        const __m256d z48 = _mm256_fmadd_pd(_ZW11_s, _mm256_permute_pd(z26, 0x5), z46);
        const __m256d z63 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494734), z17, z61);
        const __m256d z64 = _mm256_fmadd_pd(_ZW12_s, _mm256_permute_pd(z26, 0x5), z62);
        const __m256d z78 = _mm256_fmadd_pd(_ZW12_s, _mm256_permute_pd(z24, 0x5), z76);
        const __m256d z79 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494756), z17, z77);
        const __m256d z94 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494723), z17, z92);
        const __m256d z95 = _mm256_fnmadd_pd(_ZW13_s, _mm256_permute_pd(z26, 0x5), z93);
        const __m256d z110 = _mm256_add_pd(z108, z17);
        const __m256d z123 = _mm256_fnmadd_pd(_ZW13_s, _mm256_permute_pd(z24, 0x5), z121);
        const __m256d z124 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494745), z17, z122);
        const __m256d z139 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494734), z17, z137);
        const __m256d z140 = _mm256_fmadd_pd(_ZW12_s, _mm256_permute_pd(z26, 0x5), z138);
        const __m256d z38 = _mm256_add_pd(z37, z17);
        const __m256d z49 = _mm256_fnmadd_pd(_mm256_set1_pd(0.10452846326765333), z18, z47);
        const __m256d z50 = _mm256_fmadd_pd(_ZW7_s, _mm256_permute_pd(z28, 0x5), z48);
        const __m256d z65 = _mm256_fnmadd_pd(_mm256_set1_pd(0.97814760073380569), z18, z63);
        const __m256d z66 = _mm256_fnmadd_pd(_ZW8_s, _mm256_permute_pd(z28, 0x5), z64);
        const __m256d z80 = _mm256_fnmadd_pd(_ZW14_s, _mm256_permute_pd(z26, 0x5), z78);
        const __m256d z81 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494723), z18, z79);
        const __m256d z96 = _mm256_fmadd_pd(_mm256_set1_pd(0.91354545764260087), z18, z94);
        const __m256d z97 = _mm256_fmadd_pd(_ZW9_s, _mm256_permute_pd(z28, 0x5), z95);
        const __m256d z109 = _mm256_fnmadd_pd(_ZW15_s, _mm256_permute_pd(z24, 0x5), z107);
        const __m256d z111 = _mm256_fnmadd_pd(_mm256_set1_pd(0.49999999999999978), z18, z110);
        const __m256d z125 = _mm256_fmadd_pd(_ZW11_s, _mm256_permute_pd(z26, 0x5), z123);
        const __m256d z126 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494756), z18, z124);
        const __m256d z141 = _mm256_fmadd_pd(_mm256_set1_pd(0.66913060635885846), z18, z139);
        const __m256d z142 = _mm256_fnmadd_pd(_ZW16_s, _mm256_permute_pd(z28, 0x5), z140);
        const __m256d z39 = _mm256_add_pd(z38, z18);
        const __m256d z51 = _mm256_fnmadd_pd(_mm256_set1_pd(0.49999999999999978), z19, z49);
        const __m256d z52 = _mm256_fmadd_pd(_ZW17_s, _mm256_permute_pd(z30, 0x5), z50);
        const __m256d z67 = _mm256_fnmadd_pd(_mm256_set1_pd(0.50000000000000044), z19, z65);
        const __m256d z68 = _mm256_fnmadd_pd(_ZW15_s, _mm256_permute_pd(z30, 0x5), z66);
        const __m256d z82 = _mm256_fnmadd_pd(_ZW13_s, _mm256_permute_pd(z28, 0x5), z80);
        const __m256d z83 = _mm256_add_pd(z81, z19);
        const __m256d z98 = _mm256_fnmadd_pd(_mm256_set1_pd(0.49999999999999978), z19, z96);
        const __m256d z99 = _mm256_fmadd_pd(_ZW17_s, _mm256_permute_pd(z30, 0x5), z97);
        const __m256d z112 = _mm256_fmadd_pd(_ZW17_s, _mm256_permute_pd(z28, 0x5), z109);
        const __m256d z113 = _mm256_fnmadd_pd(_mm256_set1_pd(0.50000000000000044), z19, z111);
        const __m256d z127 = _mm256_fnmadd_pd(_ZW14_s, _mm256_permute_pd(z28, 0x5), z125);
        const __m256d z128 = _mm256_add_pd(z126, z19);
        const __m256d z143 = _mm256_fnmadd_pd(_mm256_set1_pd(0.49999999999999978), z19, z141);
        const __m256d z144 = _mm256_fmadd_pd(_ZW17_s, _mm256_permute_pd(z30, 0x5), z142);
        const __m256d z40 = _mm256_add_pd(z39, z19);
        const __m256d z53 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494734), z20, z51);
        const __m256d z54 = _mm256_fmadd_pd(_ZW12_s, _mm256_permute_pd(z32, 0x5), z52);
        const __m256d z69 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494723), z20, z67);
        const __m256d z70 = _mm256_fnmadd_pd(_ZW13_s, _mm256_permute_pd(z32, 0x5), z68);
        const __m256d z84 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494745), z20, z83);
        const __m256d z85 = _mm256_fmadd_pd(_ZW11_s, _mm256_permute_pd(z32, 0x5), z82);
        const __m256d z100 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494756), z20, z98);
        const __m256d z101 = _mm256_fnmadd_pd(_ZW14_s, _mm256_permute_pd(z32, 0x5), z99);
        const __m256d z114 = _mm256_fnmadd_pd(_ZW15_s, _mm256_permute_pd(z30, 0x5), z112);
        const __m256d z115 = _mm256_add_pd(z113, z20);
        const __m256d z129 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494734), z20, z128);
        const __m256d z130 = _mm256_fmadd_pd(_ZW12_s, _mm256_permute_pd(z32, 0x5), z127);
        const __m256d z145 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494723), z20, z143);
        const __m256d z146 = _mm256_fnmadd_pd(_ZW13_s, _mm256_permute_pd(z32, 0x5), z144);
        const __m256d z41 = _mm256_add_pd(z40, z20);
        const __m256d z42 = _mm256_add_pd(z41, z21);
        const __m256d z55 = _mm256_fnmadd_pd(_mm256_set1_pd(0.97814760073380569), z21, z53);
        const __m256d z56 = _mm256_fmadd_pd(_ZW18_s, _mm256_permute_pd(z34, 0x5), z54);
        const __m256d z57 = _mm256_sub_pd(z55, z56);
        const __m256d z58 = _mm256_add_pd(z55, z56);
        const __m256d z71 = _mm256_fmadd_pd(_mm256_set1_pd(0.91354545764260098), z21, z69);
        const __m256d z72 = _mm256_fnmadd_pd(_ZW9_s, _mm256_permute_pd(z34, 0x5), z70);
        const __m256d z73 = _mm256_sub_pd(z71, z72);
        const __m256d z74 = _mm256_add_pd(z71, z72);
        const __m256d z86 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494734), z21, z84);
        const __m256d z87 = _mm256_fmadd_pd(_ZW12_s, _mm256_permute_pd(z34, 0x5), z85);
        const __m256d z88 = _mm256_sub_pd(z86, z87);
        const __m256d z89 = _mm256_add_pd(z86, z87);
        const __m256d z102 = _mm256_fmadd_pd(_mm256_set1_pd(0.66913060635885846), z21, z100);
        const __m256d z103 = _mm256_fnmadd_pd(_ZW16_s, _mm256_permute_pd(z34, 0x5), z101);
        const __m256d z104 = _mm256_sub_pd(z102, z103);
        const __m256d z105 = _mm256_add_pd(z102, z103);
        const __m256d z116 = _mm256_fnmadd_pd(_mm256_set1_pd(0.49999999999999978), z21, z115);
        const __m256d z117 = _mm256_fmadd_pd(_ZW17_s, _mm256_permute_pd(z34, 0x5), z114);
        const __m256d z118 = _mm256_sub_pd(z116, z117);
        const __m256d z119 = _mm256_add_pd(z116, z117);
        const __m256d z131 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494723), z21, z129);
        const __m256d z132 = _mm256_fnmadd_pd(_ZW13_s, _mm256_permute_pd(z34, 0x5), z130);
        const __m256d z133 = _mm256_sub_pd(z131, z132);
        const __m256d z134 = _mm256_add_pd(z131, z132);
        const __m256d z147 = _mm256_fnmadd_pd(_mm256_set1_pd(0.10452846326765333), z21, z145);
        const __m256d z148 = _mm256_fmadd_pd(_ZW7_s, _mm256_permute_pd(z34, 0x5), z146);
        const __m256d z149 = _mm256_sub_pd(z147, z148);
        const __m256d z150 = _mm256_add_pd(z147, z148);
        _mm_store_sd(&zout[(size_t)0*OLs + k], _mm256_castpd256_pd128(z42)); _mm_store_sd(&zout[(size_t)0*OLs + k + 1], _mm256_extractf128_pd(z42, 1));
        _mm_store_sd(&zout[(size_t)1*OLs + k], _mm256_castpd256_pd128(z58)); _mm_store_sd(&zout[(size_t)1*OLs + k + 1], _mm256_extractf128_pd(z58, 1));
        _mm_store_sd(&zout[(size_t)2*OLs + k], _mm256_castpd256_pd128(z74)); _mm_store_sd(&zout[(size_t)2*OLs + k + 1], _mm256_extractf128_pd(z74, 1));
        _mm_store_sd(&zout[(size_t)3*OLs + k], _mm256_castpd256_pd128(z89)); _mm_store_sd(&zout[(size_t)3*OLs + k + 1], _mm256_extractf128_pd(z89, 1));
        _mm_store_sd(&zout[(size_t)4*OLs + k], _mm256_castpd256_pd128(z105)); _mm_store_sd(&zout[(size_t)4*OLs + k + 1], _mm256_extractf128_pd(z105, 1));
        _mm_store_sd(&zout[(size_t)5*OLs + k], _mm256_castpd256_pd128(z119)); _mm_store_sd(&zout[(size_t)5*OLs + k + 1], _mm256_extractf128_pd(z119, 1));
        _mm_store_sd(&zout[(size_t)6*OLs + k], _mm256_castpd256_pd128(z134)); _mm_store_sd(&zout[(size_t)6*OLs + k + 1], _mm256_extractf128_pd(z134, 1));
        _mm_store_sd(&zout[(size_t)7*OLs + k], _mm256_castpd256_pd128(z150)); _mm_store_sd(&zout[(size_t)7*OLs + k + 1], _mm256_extractf128_pd(z150, 1));
        _mm_store_sd(&zout[(size_t)8*OLs + k], _mm256_castpd256_pd128(z149)); _mm_store_sd(&zout[(size_t)8*OLs + k + 1], _mm256_extractf128_pd(z149, 1));
        _mm_store_sd(&zout[(size_t)9*OLs + k], _mm256_castpd256_pd128(z133)); _mm_store_sd(&zout[(size_t)9*OLs + k + 1], _mm256_extractf128_pd(z133, 1));
        _mm_store_sd(&zout[(size_t)10*OLs + k], _mm256_castpd256_pd128(z118)); _mm_store_sd(&zout[(size_t)10*OLs + k + 1], _mm256_extractf128_pd(z118, 1));
        _mm_store_sd(&zout[(size_t)11*OLs + k], _mm256_castpd256_pd128(z104)); _mm_store_sd(&zout[(size_t)11*OLs + k + 1], _mm256_extractf128_pd(z104, 1));
        _mm_store_sd(&zout[(size_t)12*OLs + k], _mm256_castpd256_pd128(z88)); _mm_store_sd(&zout[(size_t)12*OLs + k + 1], _mm256_extractf128_pd(z88, 1));
        _mm_store_sd(&zout[(size_t)13*OLs + k], _mm256_castpd256_pd128(z73)); _mm_store_sd(&zout[(size_t)13*OLs + k + 1], _mm256_extractf128_pd(z73, 1));
        _mm_store_sd(&zout[(size_t)14*OLs + k], _mm256_castpd256_pd128(z57)); _mm_store_sd(&zout[(size_t)14*OLs + k + 1], _mm256_extractf128_pd(z57, 1));
    }
    /* odd-count tail: same DAG at VEX-128, one complex per iteration */
    for (; k < count; ++k) {
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m128d z1 = _mm_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m128d z2 = _mm_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m128d z3 = _mm_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m128d z4 = _mm_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m128d z5 = _mm_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m128d z6 = _mm_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m128d z7 = _mm_loadu_pd(&zin[2*((size_t)7*Ls + k)]);
        const __m128d z8 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)7*Ls + k)]), _mm_setr_pd(0.0, -0.0));
        const __m128d z9 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)6*Ls + k)]), _mm_setr_pd(0.0, -0.0));
        const __m128d z10 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)5*Ls + k)]), _mm_setr_pd(0.0, -0.0));
        const __m128d z11 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)4*Ls + k)]), _mm_setr_pd(0.0, -0.0));
        const __m128d z12 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)3*Ls + k)]), _mm_setr_pd(0.0, -0.0));
        const __m128d z13 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)2*Ls + k)]), _mm_setr_pd(0.0, -0.0));
        const __m128d z14 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)1*Ls + k)]), _mm_setr_pd(0.0, -0.0));
        const __m128d z34 = _mm_sub_pd(z7, z8);
        const __m128d z21 = _mm_add_pd(z7, z8);
        const __m128d z32 = _mm_sub_pd(z6, z9);
        const __m128d z20 = _mm_add_pd(z6, z9);
        const __m128d z30 = _mm_sub_pd(z5, z10);
        const __m128d z19 = _mm_add_pd(z5, z10);
        const __m128d z28 = _mm_sub_pd(z4, z11);
        const __m128d z18 = _mm_add_pd(z4, z11);
        const __m128d z26 = _mm_sub_pd(z3, z12);
        const __m128d z17 = _mm_add_pd(z3, z12);
        const __m128d z24 = _mm_sub_pd(z2, z13);
        const __m128d z16 = _mm_add_pd(z2, z13);
        const __m128d z22 = _mm_sub_pd(z1, z14);
        const __m128d z15 = _mm_add_pd(z1, z14);
        const __m128d z23 = _mm_xor_pd(_mm_permute_pd(z22, 0x1), _M_RE_n);
        const __m128d z43 = _mm_fmadd_pd(_mm_set1_pd(0.91354545764260087), z15, z0);
        const __m128d z44 = _mm_mul_pd(_ZW19_c, z23);
        const __m128d z59 = _mm_fmadd_pd(_mm_set1_pd(0.66913060635885824), z15, z0);
        const __m128d z60 = _mm_mul_pd(_ZW20_c, z23);
        const __m128d z75 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494745), z15, z0);
        const __m128d z90 = _mm_fnmadd_pd(_mm_set1_pd(0.10452846326765333), z15, z0);
        const __m128d z91 = _mm_mul_pd(_ZW21_c, z23);
        const __m128d z106 = _mm_fnmadd_pd(_mm_set1_pd(0.49999999999999978), z15, z0);
        const __m128d z120 = _mm_fnmadd_pd(_mm_set1_pd(0.80901699437494734), z15, z0);
        const __m128d z135 = _mm_fnmadd_pd(_mm_set1_pd(0.97814760073380569), z15, z0);
        const __m128d z136 = _mm_mul_pd(_ZW22_c, z23);
        const __m128d z36 = _mm_add_pd(z0, z15);
        const __m128d z76 = _mm_mul_pd(_ZW23_c, z23);
        const __m128d z121 = _mm_mul_pd(_ZW24_c, z23);
        const __m128d z45 = _mm_fmadd_pd(_mm_set1_pd(0.66913060635885824), z16, z43);
        const __m128d z46 = _mm_fmadd_pd(_ZW25_s, _mm_permute_pd(z24, 0x1), z44);
        const __m128d z61 = _mm_fnmadd_pd(_mm_set1_pd(0.10452846326765333), z16, z59);
        const __m128d z62 = _mm_fmadd_pd(_ZW26_s, _mm_permute_pd(z24, 0x1), z60);
        const __m128d z77 = _mm_fnmadd_pd(_mm_set1_pd(0.80901699437494734), z16, z75);
        const __m128d z92 = _mm_fnmadd_pd(_mm_set1_pd(0.97814760073380569), z16, z90);
        const __m128d z93 = _mm_fnmadd_pd(_ZW27_s, _mm_permute_pd(z24, 0x1), z91);
        const __m128d z108 = _mm_fnmadd_pd(_mm_set1_pd(0.50000000000000044), z16, z106);
        const __m128d z122 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494723), z16, z120);
        const __m128d z137 = _mm_fmadd_pd(_mm_set1_pd(0.91354545764260098), z16, z135);
        const __m128d z138 = _mm_fnmadd_pd(_ZW28_s, _mm_permute_pd(z24, 0x1), z136);
        const __m128d z107 = _mm_mul_pd(_ZW29_c, z23);
        const __m128d z37 = _mm_add_pd(z36, z16);
        const __m128d z47 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494745), z17, z45);
        const __m128d z48 = _mm_fmadd_pd(_ZW30_s, _mm_permute_pd(z26, 0x1), z46);
        const __m128d z63 = _mm_fnmadd_pd(_mm_set1_pd(0.80901699437494734), z17, z61);
        const __m128d z64 = _mm_fmadd_pd(_ZW31_s, _mm_permute_pd(z26, 0x1), z62);
        const __m128d z78 = _mm_fmadd_pd(_ZW31_s, _mm_permute_pd(z24, 0x1), z76);
        const __m128d z79 = _mm_fnmadd_pd(_mm_set1_pd(0.80901699437494756), z17, z77);
        const __m128d z94 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494723), z17, z92);
        const __m128d z95 = _mm_fnmadd_pd(_ZW32_s, _mm_permute_pd(z26, 0x1), z93);
        const __m128d z110 = _mm_add_pd(z108, z17);
        const __m128d z123 = _mm_fnmadd_pd(_ZW32_s, _mm_permute_pd(z24, 0x1), z121);
        const __m128d z124 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494745), z17, z122);
        const __m128d z139 = _mm_fnmadd_pd(_mm_set1_pd(0.80901699437494734), z17, z137);
        const __m128d z140 = _mm_fmadd_pd(_ZW31_s, _mm_permute_pd(z26, 0x1), z138);
        const __m128d z38 = _mm_add_pd(z37, z17);
        const __m128d z49 = _mm_fnmadd_pd(_mm_set1_pd(0.10452846326765333), z18, z47);
        const __m128d z50 = _mm_fmadd_pd(_ZW26_s, _mm_permute_pd(z28, 0x1), z48);
        const __m128d z65 = _mm_fnmadd_pd(_mm_set1_pd(0.97814760073380569), z18, z63);
        const __m128d z66 = _mm_fnmadd_pd(_ZW27_s, _mm_permute_pd(z28, 0x1), z64);
        const __m128d z80 = _mm_fnmadd_pd(_ZW33_s, _mm_permute_pd(z26, 0x1), z78);
        const __m128d z81 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494723), z18, z79);
        const __m128d z96 = _mm_fmadd_pd(_mm_set1_pd(0.91354545764260087), z18, z94);
        const __m128d z97 = _mm_fmadd_pd(_ZW28_s, _mm_permute_pd(z28, 0x1), z95);
        const __m128d z109 = _mm_fnmadd_pd(_ZW34_s, _mm_permute_pd(z24, 0x1), z107);
        const __m128d z111 = _mm_fnmadd_pd(_mm_set1_pd(0.49999999999999978), z18, z110);
        const __m128d z125 = _mm_fmadd_pd(_ZW30_s, _mm_permute_pd(z26, 0x1), z123);
        const __m128d z126 = _mm_fnmadd_pd(_mm_set1_pd(0.80901699437494756), z18, z124);
        const __m128d z141 = _mm_fmadd_pd(_mm_set1_pd(0.66913060635885846), z18, z139);
        const __m128d z142 = _mm_fnmadd_pd(_ZW35_s, _mm_permute_pd(z28, 0x1), z140);
        const __m128d z39 = _mm_add_pd(z38, z18);
        const __m128d z51 = _mm_fnmadd_pd(_mm_set1_pd(0.49999999999999978), z19, z49);
        const __m128d z52 = _mm_fmadd_pd(_ZW36_s, _mm_permute_pd(z30, 0x1), z50);
        const __m128d z67 = _mm_fnmadd_pd(_mm_set1_pd(0.50000000000000044), z19, z65);
        const __m128d z68 = _mm_fnmadd_pd(_ZW34_s, _mm_permute_pd(z30, 0x1), z66);
        const __m128d z82 = _mm_fnmadd_pd(_ZW32_s, _mm_permute_pd(z28, 0x1), z80);
        const __m128d z83 = _mm_add_pd(z81, z19);
        const __m128d z98 = _mm_fnmadd_pd(_mm_set1_pd(0.49999999999999978), z19, z96);
        const __m128d z99 = _mm_fmadd_pd(_ZW36_s, _mm_permute_pd(z30, 0x1), z97);
        const __m128d z112 = _mm_fmadd_pd(_ZW36_s, _mm_permute_pd(z28, 0x1), z109);
        const __m128d z113 = _mm_fnmadd_pd(_mm_set1_pd(0.50000000000000044), z19, z111);
        const __m128d z127 = _mm_fnmadd_pd(_ZW33_s, _mm_permute_pd(z28, 0x1), z125);
        const __m128d z128 = _mm_add_pd(z126, z19);
        const __m128d z143 = _mm_fnmadd_pd(_mm_set1_pd(0.49999999999999978), z19, z141);
        const __m128d z144 = _mm_fmadd_pd(_ZW36_s, _mm_permute_pd(z30, 0x1), z142);
        const __m128d z40 = _mm_add_pd(z39, z19);
        const __m128d z53 = _mm_fnmadd_pd(_mm_set1_pd(0.80901699437494734), z20, z51);
        const __m128d z54 = _mm_fmadd_pd(_ZW31_s, _mm_permute_pd(z32, 0x1), z52);
        const __m128d z69 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494723), z20, z67);
        const __m128d z70 = _mm_fnmadd_pd(_ZW32_s, _mm_permute_pd(z32, 0x1), z68);
        const __m128d z84 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494745), z20, z83);
        const __m128d z85 = _mm_fmadd_pd(_ZW30_s, _mm_permute_pd(z32, 0x1), z82);
        const __m128d z100 = _mm_fnmadd_pd(_mm_set1_pd(0.80901699437494756), z20, z98);
        const __m128d z101 = _mm_fnmadd_pd(_ZW33_s, _mm_permute_pd(z32, 0x1), z99);
        const __m128d z114 = _mm_fnmadd_pd(_ZW34_s, _mm_permute_pd(z30, 0x1), z112);
        const __m128d z115 = _mm_add_pd(z113, z20);
        const __m128d z129 = _mm_fnmadd_pd(_mm_set1_pd(0.80901699437494734), z20, z128);
        const __m128d z130 = _mm_fmadd_pd(_ZW31_s, _mm_permute_pd(z32, 0x1), z127);
        const __m128d z145 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494723), z20, z143);
        const __m128d z146 = _mm_fnmadd_pd(_ZW32_s, _mm_permute_pd(z32, 0x1), z144);
        const __m128d z41 = _mm_add_pd(z40, z20);
        const __m128d z42 = _mm_add_pd(z41, z21);
        const __m128d z55 = _mm_fnmadd_pd(_mm_set1_pd(0.97814760073380569), z21, z53);
        const __m128d z56 = _mm_fmadd_pd(_ZW37_s, _mm_permute_pd(z34, 0x1), z54);
        const __m128d z57 = _mm_sub_pd(z55, z56);
        const __m128d z58 = _mm_add_pd(z55, z56);
        const __m128d z71 = _mm_fmadd_pd(_mm_set1_pd(0.91354545764260098), z21, z69);
        const __m128d z72 = _mm_fnmadd_pd(_ZW28_s, _mm_permute_pd(z34, 0x1), z70);
        const __m128d z73 = _mm_sub_pd(z71, z72);
        const __m128d z74 = _mm_add_pd(z71, z72);
        const __m128d z86 = _mm_fnmadd_pd(_mm_set1_pd(0.80901699437494734), z21, z84);
        const __m128d z87 = _mm_fmadd_pd(_ZW31_s, _mm_permute_pd(z34, 0x1), z85);
        const __m128d z88 = _mm_sub_pd(z86, z87);
        const __m128d z89 = _mm_add_pd(z86, z87);
        const __m128d z102 = _mm_fmadd_pd(_mm_set1_pd(0.66913060635885846), z21, z100);
        const __m128d z103 = _mm_fnmadd_pd(_ZW35_s, _mm_permute_pd(z34, 0x1), z101);
        const __m128d z104 = _mm_sub_pd(z102, z103);
        const __m128d z105 = _mm_add_pd(z102, z103);
        const __m128d z116 = _mm_fnmadd_pd(_mm_set1_pd(0.49999999999999978), z21, z115);
        const __m128d z117 = _mm_fmadd_pd(_ZW36_s, _mm_permute_pd(z34, 0x1), z114);
        const __m128d z118 = _mm_sub_pd(z116, z117);
        const __m128d z119 = _mm_add_pd(z116, z117);
        const __m128d z131 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494723), z21, z129);
        const __m128d z132 = _mm_fnmadd_pd(_ZW32_s, _mm_permute_pd(z34, 0x1), z130);
        const __m128d z133 = _mm_sub_pd(z131, z132);
        const __m128d z134 = _mm_add_pd(z131, z132);
        const __m128d z147 = _mm_fnmadd_pd(_mm_set1_pd(0.10452846326765333), z21, z145);
        const __m128d z148 = _mm_fmadd_pd(_ZW26_s, _mm_permute_pd(z34, 0x1), z146);
        const __m128d z149 = _mm_sub_pd(z147, z148);
        const __m128d z150 = _mm_add_pd(z147, z148);
        _mm_store_sd(&zout[(size_t)0*OLs + k], z42);
        _mm_store_sd(&zout[(size_t)1*OLs + k], z58);
        _mm_store_sd(&zout[(size_t)2*OLs + k], z74);
        _mm_store_sd(&zout[(size_t)3*OLs + k], z89);
        _mm_store_sd(&zout[(size_t)4*OLs + k], z105);
        _mm_store_sd(&zout[(size_t)5*OLs + k], z119);
        _mm_store_sd(&zout[(size_t)6*OLs + k], z134);
        _mm_store_sd(&zout[(size_t)7*OLs + k], z150);
        _mm_store_sd(&zout[(size_t)8*OLs + k], z149);
        _mm_store_sd(&zout[(size_t)9*OLs + k], z133);
        _mm_store_sd(&zout[(size_t)10*OLs + k], z118);
        _mm_store_sd(&zout[(size_t)11*OLs + k], z104);
        _mm_store_sd(&zout[(size_t)12*OLs + k], z88);
        _mm_store_sd(&zout[(size_t)13*OLs + k], z73);
        _mm_store_sd(&zout[(size_t)14*OLs + k], z57);
    }
}
