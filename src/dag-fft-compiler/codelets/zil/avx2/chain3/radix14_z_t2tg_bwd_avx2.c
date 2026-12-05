/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix14_z_t2tg_bwd_avx2 - a 14-point backward DFT with twiddles, stored transposed with its
 * outputs a stride apart.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns k: the backward DFT of the 14 legs zin[2*(l*Ls + k)] is taken,
 *   and then output p, for p = 1..13, is multiplied by its twiddle. Output p of column k goes to
 *   zout[2*(k*OLs + p*OGs)]. The outputs of one column stand OGs apart: this is a middle stage of
 *   a backward chain, and the next stage reads its legs at that stride. The backward DFT is not
 *   normalized.
 *   tw_re is a stream of twiddle records, one set for each group of 2 columns: for each leg 1..13
 *   one record of 8 values, the cosines of the columns, each twice, and then their sines with
 *   alternating sign, [c c ..][-s +s ..]. A set is 104 values, and the kernel reads the set of
 *   its group of columns. A twiddle costs one fused multiply-add and one swap of the real and the
 *   imaginary parts. The caller passes the conjugated table: the conjugation is in the table, not
 *   in the kernel. tw_im is not used.
 *   Any count of at least 1. The main loop takes 2 columns for each iteration; what it leaves:
 *   one column at a time in 128-bit vectors.
 *
 * Figures, one iteration of the main loop: 2 columns
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             118: 32 add/sub, 19 mul, 61 fused multiply-add, 6 sign flips
 *   shuffles               39
 *   loads / stores         40 / 28
 *   values alive at once   19 at most, in the order written
 *   stack, GCC 16.2 -O3    17 stores, 6 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 14 --cil-t2 --cil-turnst-gs --cil-bwd --isa avx2 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m256d _M_RE = { -0.0, 0.0, -0.0, 0.0 };  /* negate re lanes: x*(+i) */
static const __m128d _M_RE_n = { -0.0, 0.0 };  /* tail twin */
static const __m256d _ZW0_c = { 0.90096886790241915, 0.90096886790241915, 0.90096886790241915, 0.90096886790241915 };
static const __m256d _ZW0_s = { -0.43388373911755812, 0.43388373911755812, -0.43388373911755812, 0.43388373911755812 };
static const __m256d _ZW1_c = { 0.62348980185873359, 0.62348980185873359, 0.62348980185873359, 0.62348980185873359 };
static const __m256d _ZW1_s = { -0.7818314824680298, 0.7818314824680298, -0.7818314824680298, 0.7818314824680298 };
static const __m128d _ZW10_c = { -0.62348980185873348, -0.62348980185873348 };
static const __m128d _ZW10_s = { -0.78183148246802991, 0.78183148246802991 };
static const __m128d _ZW11_c = { -0.90096886790241903, -0.90096886790241903 };
static const __m128d _ZW11_s = { -0.43388373911755823, 0.43388373911755823 };
static const __m256d _ZW2_c = { 0.22252093395631445, 0.22252093395631445, 0.22252093395631445, 0.22252093395631445 };
static const __m256d _ZW2_s = { -0.97492791218182362, 0.97492791218182362, -0.97492791218182362, 0.97492791218182362 };
static const __m256d _ZW3_c = { -0.22252093395631434, -0.22252093395631434, -0.22252093395631434, -0.22252093395631434 };
static const __m256d _ZW3_s = { -0.97492791218182362, 0.97492791218182362, -0.97492791218182362, 0.97492791218182362 };
static const __m256d _ZW4_c = { -0.62348980185873348, -0.62348980185873348, -0.62348980185873348, -0.62348980185873348 };
static const __m256d _ZW4_s = { -0.78183148246802991, 0.78183148246802991, -0.78183148246802991, 0.78183148246802991 };
static const __m256d _ZW5_c = { -0.90096886790241903, -0.90096886790241903, -0.90096886790241903, -0.90096886790241903 };
static const __m256d _ZW5_s = { -0.43388373911755823, 0.43388373911755823, -0.43388373911755823, 0.43388373911755823 };
static const __m128d _ZW6_c = { 0.90096886790241915, 0.90096886790241915 };
static const __m128d _ZW6_s = { -0.43388373911755812, 0.43388373911755812 };
static const __m128d _ZW7_c = { 0.62348980185873359, 0.62348980185873359 };
static const __m128d _ZW7_s = { -0.7818314824680298, 0.7818314824680298 };
static const __m128d _ZW8_c = { 0.22252093395631445, 0.22252093395631445 };
static const __m128d _ZW8_s = { -0.97492791218182362, 0.97492791218182362 };
static const __m128d _ZW9_c = { -0.22252093395631434, -0.22252093395631434 };
static const __m128d _ZW9_s = { -0.97492791218182362, 0.97492791218182362 };

__attribute__((target("avx2,fma")))
void radix14_z_t2tg_bwd_avx2(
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
        const double *twp = tw_re + (k / 2) * (size_t)104;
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
        const __m256d z21 = _mm256_sub_pd(z6, z8);
        const __m256d z22 = _mm256_xor_pd(_mm256_permute_pd(z21, 0x5), _M_RE);
        const __m256d z16 = _mm256_add_pd(z6, z8);
        const __m256d z54 = _mm256_sub_pd(z7, z9);
        const __m256d z55 = _mm256_xor_pd(_mm256_permute_pd(z54, 0x5), _M_RE);
        const __m256d z49 = _mm256_add_pd(z7, z9);
        const __m256d z19 = _mm256_sub_pd(z4, z10);
        const __m256d z15 = _mm256_add_pd(z4, z10);
        const __m256d z20 = _mm256_xor_pd(_mm256_permute_pd(z19, 0x5), _M_RE);
        const __m256d z52 = _mm256_sub_pd(z5, z11);
        const __m256d z48 = _mm256_add_pd(z5, z11);
        const __m256d z53 = _mm256_xor_pd(_mm256_permute_pd(z52, 0x5), _M_RE);
        const __m256d z14 = _mm256_add_pd(z2, z12);
        const __m256d z17 = _mm256_sub_pd(z2, z12);
        const __m256d z18 = _mm256_xor_pd(_mm256_permute_pd(z17, 0x5), _M_RE);
        const __m256d z26 = _mm256_fmadd_pd(_mm256_set1_pd(0.62348980185873359), z14, z0);
        const __m256d z33 = _mm256_fnmadd_pd(_mm256_set1_pd(0.22252093395631434), z14, z0);
        const __m256d z40 = _mm256_fnmadd_pd(_mm256_set1_pd(0.90096886790241903), z14, z0);
        const __m256d z23 = _mm256_add_pd(z0, z14);
        const __m256d z27 = _mm256_fnmadd_pd(_mm256_set1_pd(0.22252093395631434), z15, z26);
        const __m256d z29 = _mm256_fmadd_pd(_mm256_set1_pd(0.80193773580483829), z18, z20);
        const __m256d z34 = _mm256_fnmadd_pd(_mm256_set1_pd(0.90096886790241915), z15, z33);
        const __m256d z36 = _mm256_fnmadd_pd(_mm256_set1_pd(0.44504186791262867), z20, z18);
        const __m256d z41 = _mm256_fmadd_pd(_mm256_set1_pd(0.62348980185873337), z15, z40);
        const __m256d z43 = _mm256_fmadd_pd(_mm256_set1_pd(0.4450418679126289), z18, z22);
        const __m256d z24 = _mm256_add_pd(z23, z15);
        const __m256d z28 = _mm256_fnmadd_pd(_mm256_set1_pd(0.90096886790241903), z16, z27);
        const __m256d z30 = _mm256_fmadd_pd(_mm256_set1_pd(0.4450418679126289), z22, z29);
        const __m256d z35 = _mm256_fmadd_pd(_mm256_set1_pd(0.62348980185873337), z16, z34);
        const __m256d z37 = _mm256_fnmadd_pd(_mm256_set1_pd(0.8019377358048384), z22, z36);
        const __m256d z42 = _mm256_fnmadd_pd(_mm256_set1_pd(0.22252093395631434), z16, z41);
        const __m256d z44 = _mm256_fnmadd_pd(_mm256_set1_pd(0.8019377358048384), z20, z43);
        const __m256d z25 = _mm256_add_pd(z24, z16);
        const __m256d z31 = _mm256_fnmadd_pd(_mm256_set1_pd(0.97492791218182362), z30, z28);
        const __m256d z32 = _mm256_fmadd_pd(_mm256_set1_pd(0.97492791218182362), z30, z28);
        const __m256d z38 = _mm256_fnmadd_pd(_mm256_set1_pd(0.97492791218182362), z37, z35);
        const __m256d z39 = _mm256_fmadd_pd(_mm256_set1_pd(0.97492791218182362), z37, z35);
        const __m256d z45 = _mm256_fnmadd_pd(_mm256_set1_pd(0.97492791218182362), z44, z42);
        const __m256d z46 = _mm256_fmadd_pd(_mm256_set1_pd(0.97492791218182362), z44, z42);
        const __m256d z47 = _mm256_add_pd(z3, z13);
        const __m256d z50 = _mm256_sub_pd(z3, z13);
        const __m256d z51 = _mm256_xor_pd(_mm256_permute_pd(z50, 0x5), _M_RE);
        const __m256d z59 = _mm256_fmadd_pd(_mm256_set1_pd(0.62348980185873359), z47, z1);
        const __m256d z66 = _mm256_fnmadd_pd(_mm256_set1_pd(0.22252093395631434), z47, z1);
        const __m256d z73 = _mm256_fnmadd_pd(_mm256_set1_pd(0.90096886790241903), z47, z1);
        const __m256d z60 = _mm256_fnmadd_pd(_mm256_set1_pd(0.22252093395631434), z48, z59);
        const __m256d z62 = _mm256_fmadd_pd(_mm256_set1_pd(0.80193773580483829), z51, z53);
        const __m256d z67 = _mm256_fnmadd_pd(_mm256_set1_pd(0.90096886790241915), z48, z66);
        const __m256d z69 = _mm256_fnmadd_pd(_mm256_set1_pd(0.44504186791262867), z53, z51);
        const __m256d z74 = _mm256_fmadd_pd(_mm256_set1_pd(0.62348980185873337), z48, z73);
        const __m256d z76 = _mm256_fmadd_pd(_mm256_set1_pd(0.4450418679126289), z51, z55);
        const __m256d z56 = _mm256_add_pd(z1, z47);
        const __m256d z61 = _mm256_fnmadd_pd(_mm256_set1_pd(0.90096886790241903), z49, z60);
        const __m256d z63 = _mm256_fmadd_pd(_mm256_set1_pd(0.4450418679126289), z55, z62);
        const __m256d z68 = _mm256_fmadd_pd(_mm256_set1_pd(0.62348980185873337), z49, z67);
        const __m256d z70 = _mm256_fnmadd_pd(_mm256_set1_pd(0.8019377358048384), z55, z69);
        const __m256d z75 = _mm256_fnmadd_pd(_mm256_set1_pd(0.22252093395631434), z49, z74);
        const __m256d z77 = _mm256_fnmadd_pd(_mm256_set1_pd(0.8019377358048384), z53, z76);
        const __m256d z57 = _mm256_add_pd(z56, z48);
        const __m256d z64 = _mm256_fnmadd_pd(_mm256_set1_pd(0.97492791218182362), z63, z61);
        const __m256d z65 = _mm256_fmadd_pd(_mm256_set1_pd(0.97492791218182362), z63, z61);
        const __m256d z71 = _mm256_fnmadd_pd(_mm256_set1_pd(0.97492791218182362), z70, z68);
        const __m256d z72 = _mm256_fmadd_pd(_mm256_set1_pd(0.97492791218182362), z70, z68);
        const __m256d z78 = _mm256_fnmadd_pd(_mm256_set1_pd(0.97492791218182362), z77, z75);
        const __m256d z79 = _mm256_fmadd_pd(_mm256_set1_pd(0.97492791218182362), z77, z75);
        const __m256d z58 = _mm256_add_pd(z57, z49);
        const __m256d z81 = _mm256_add_pd(z25, z58);
        const __m256d z82 = _mm256_fmadd_pd(_ZW0_c, z65, _mm256_mul_pd(_ZW0_s, _mm256_permute_pd(z65, 0x5)));
        const __m256d z85 = _mm256_fmadd_pd(_ZW1_c, z72, _mm256_mul_pd(_ZW1_s, _mm256_permute_pd(z72, 0x5)));
        const __m256d z88 = _mm256_fmadd_pd(_ZW2_c, z79, _mm256_mul_pd(_ZW2_s, _mm256_permute_pd(z79, 0x5)));
        const __m256d z91 = _mm256_fmadd_pd(_ZW3_c, z78, _mm256_mul_pd(_ZW3_s, _mm256_permute_pd(z78, 0x5)));
        const __m256d z94 = _mm256_fmadd_pd(_ZW4_c, z71, _mm256_mul_pd(_ZW4_s, _mm256_permute_pd(z71, 0x5)));
        const __m256d z97 = _mm256_fmadd_pd(_ZW5_c, z64, _mm256_mul_pd(_ZW5_s, _mm256_permute_pd(z64, 0x5)));
        const __m256d z80 = _mm256_sub_pd(z25, z58);
        const __m256d z106 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[48]), z80, _mm256_mul_pd(_mm256_loadu_pd(&twp[52]), _mm256_permute_pd(z80, 0x5)));
        const __m256d z83 = _mm256_sub_pd(z32, z82);
        const __m256d z107 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[56]), z83, _mm256_mul_pd(_mm256_loadu_pd(&twp[60]), _mm256_permute_pd(z83, 0x5)));
        const __m256d z84 = _mm256_add_pd(z32, z82);
        const __m256d z100 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[0]), z84, _mm256_mul_pd(_mm256_loadu_pd(&twp[4]), _mm256_permute_pd(z84, 0x5)));
        const __m256d z86 = _mm256_sub_pd(z39, z85);
        const __m256d z108 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[64]), z86, _mm256_mul_pd(_mm256_loadu_pd(&twp[68]), _mm256_permute_pd(z86, 0x5)));
        const __m256d z87 = _mm256_add_pd(z39, z85);
        const __m256d z101 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[8]), z87, _mm256_mul_pd(_mm256_loadu_pd(&twp[12]), _mm256_permute_pd(z87, 0x5)));
        const __m256d z89 = _mm256_sub_pd(z46, z88);
        const __m256d z109 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[72]), z89, _mm256_mul_pd(_mm256_loadu_pd(&twp[76]), _mm256_permute_pd(z89, 0x5)));
        const __m256d z90 = _mm256_add_pd(z46, z88);
        const __m256d z102 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[16]), z90, _mm256_mul_pd(_mm256_loadu_pd(&twp[20]), _mm256_permute_pd(z90, 0x5)));
        const __m256d z92 = _mm256_sub_pd(z45, z91);
        const __m256d z110 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[80]), z92, _mm256_mul_pd(_mm256_loadu_pd(&twp[84]), _mm256_permute_pd(z92, 0x5)));
        const __m256d z93 = _mm256_add_pd(z45, z91);
        const __m256d z103 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[24]), z93, _mm256_mul_pd(_mm256_loadu_pd(&twp[28]), _mm256_permute_pd(z93, 0x5)));
        const __m256d z95 = _mm256_sub_pd(z38, z94);
        const __m256d z111 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[88]), z95, _mm256_mul_pd(_mm256_loadu_pd(&twp[92]), _mm256_permute_pd(z95, 0x5)));
        const __m256d z96 = _mm256_add_pd(z38, z94);
        const __m256d z104 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[32]), z96, _mm256_mul_pd(_mm256_loadu_pd(&twp[36]), _mm256_permute_pd(z96, 0x5)));
        const __m256d z98 = _mm256_sub_pd(z31, z97);
        const __m256d z112 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[96]), z98, _mm256_mul_pd(_mm256_loadu_pd(&twp[100]), _mm256_permute_pd(z98, 0x5)));
        const __m256d z99 = _mm256_add_pd(z31, z97);
        const __m256d z105 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[40]), z99, _mm256_mul_pd(_mm256_loadu_pd(&twp[44]), _mm256_permute_pd(z99, 0x5)));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)0*OGs)], _mm256_castpd256_pd128(z81));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)0*OGs)], _mm256_extractf128_pd(z81, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)1*OGs)], _mm256_castpd256_pd128(z100));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)1*OGs)], _mm256_extractf128_pd(z100, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)2*OGs)], _mm256_castpd256_pd128(z101));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)2*OGs)], _mm256_extractf128_pd(z101, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)3*OGs)], _mm256_castpd256_pd128(z102));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)3*OGs)], _mm256_extractf128_pd(z102, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)4*OGs)], _mm256_castpd256_pd128(z103));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)4*OGs)], _mm256_extractf128_pd(z103, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)5*OGs)], _mm256_castpd256_pd128(z104));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)5*OGs)], _mm256_extractf128_pd(z104, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)6*OGs)], _mm256_castpd256_pd128(z105));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)6*OGs)], _mm256_extractf128_pd(z105, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)7*OGs)], _mm256_castpd256_pd128(z106));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)7*OGs)], _mm256_extractf128_pd(z106, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)8*OGs)], _mm256_castpd256_pd128(z107));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)8*OGs)], _mm256_extractf128_pd(z107, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)9*OGs)], _mm256_castpd256_pd128(z108));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)9*OGs)], _mm256_extractf128_pd(z108, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)10*OGs)], _mm256_castpd256_pd128(z109));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)10*OGs)], _mm256_extractf128_pd(z109, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)11*OGs)], _mm256_castpd256_pd128(z110));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)11*OGs)], _mm256_extractf128_pd(z110, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)12*OGs)], _mm256_castpd256_pd128(z111));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)12*OGs)], _mm256_extractf128_pd(z111, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)13*OGs)], _mm256_castpd256_pd128(z112));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)13*OGs)], _mm256_extractf128_pd(z112, 1));
    }
    /* odd-count tail: same DAG at VEX-128, one complex per iteration */
    for (; k < count; ++k) {
        const double *twp = tw_re + (k / 2) * (size_t)104;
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
        const __m128d z21 = _mm_sub_pd(z6, z8);
        const __m128d z22 = _mm_xor_pd(_mm_permute_pd(z21, 0x1), _M_RE_n);
        const __m128d z16 = _mm_add_pd(z6, z8);
        const __m128d z54 = _mm_sub_pd(z7, z9);
        const __m128d z55 = _mm_xor_pd(_mm_permute_pd(z54, 0x1), _M_RE_n);
        const __m128d z49 = _mm_add_pd(z7, z9);
        const __m128d z19 = _mm_sub_pd(z4, z10);
        const __m128d z15 = _mm_add_pd(z4, z10);
        const __m128d z20 = _mm_xor_pd(_mm_permute_pd(z19, 0x1), _M_RE_n);
        const __m128d z52 = _mm_sub_pd(z5, z11);
        const __m128d z48 = _mm_add_pd(z5, z11);
        const __m128d z53 = _mm_xor_pd(_mm_permute_pd(z52, 0x1), _M_RE_n);
        const __m128d z14 = _mm_add_pd(z2, z12);
        const __m128d z17 = _mm_sub_pd(z2, z12);
        const __m128d z18 = _mm_xor_pd(_mm_permute_pd(z17, 0x1), _M_RE_n);
        const __m128d z26 = _mm_fmadd_pd(_mm_set1_pd(0.62348980185873359), z14, z0);
        const __m128d z33 = _mm_fnmadd_pd(_mm_set1_pd(0.22252093395631434), z14, z0);
        const __m128d z40 = _mm_fnmadd_pd(_mm_set1_pd(0.90096886790241903), z14, z0);
        const __m128d z23 = _mm_add_pd(z0, z14);
        const __m128d z27 = _mm_fnmadd_pd(_mm_set1_pd(0.22252093395631434), z15, z26);
        const __m128d z29 = _mm_fmadd_pd(_mm_set1_pd(0.80193773580483829), z18, z20);
        const __m128d z34 = _mm_fnmadd_pd(_mm_set1_pd(0.90096886790241915), z15, z33);
        const __m128d z36 = _mm_fnmadd_pd(_mm_set1_pd(0.44504186791262867), z20, z18);
        const __m128d z41 = _mm_fmadd_pd(_mm_set1_pd(0.62348980185873337), z15, z40);
        const __m128d z43 = _mm_fmadd_pd(_mm_set1_pd(0.4450418679126289), z18, z22);
        const __m128d z24 = _mm_add_pd(z23, z15);
        const __m128d z28 = _mm_fnmadd_pd(_mm_set1_pd(0.90096886790241903), z16, z27);
        const __m128d z30 = _mm_fmadd_pd(_mm_set1_pd(0.4450418679126289), z22, z29);
        const __m128d z35 = _mm_fmadd_pd(_mm_set1_pd(0.62348980185873337), z16, z34);
        const __m128d z37 = _mm_fnmadd_pd(_mm_set1_pd(0.8019377358048384), z22, z36);
        const __m128d z42 = _mm_fnmadd_pd(_mm_set1_pd(0.22252093395631434), z16, z41);
        const __m128d z44 = _mm_fnmadd_pd(_mm_set1_pd(0.8019377358048384), z20, z43);
        const __m128d z25 = _mm_add_pd(z24, z16);
        const __m128d z31 = _mm_fnmadd_pd(_mm_set1_pd(0.97492791218182362), z30, z28);
        const __m128d z32 = _mm_fmadd_pd(_mm_set1_pd(0.97492791218182362), z30, z28);
        const __m128d z38 = _mm_fnmadd_pd(_mm_set1_pd(0.97492791218182362), z37, z35);
        const __m128d z39 = _mm_fmadd_pd(_mm_set1_pd(0.97492791218182362), z37, z35);
        const __m128d z45 = _mm_fnmadd_pd(_mm_set1_pd(0.97492791218182362), z44, z42);
        const __m128d z46 = _mm_fmadd_pd(_mm_set1_pd(0.97492791218182362), z44, z42);
        const __m128d z47 = _mm_add_pd(z3, z13);
        const __m128d z50 = _mm_sub_pd(z3, z13);
        const __m128d z51 = _mm_xor_pd(_mm_permute_pd(z50, 0x1), _M_RE_n);
        const __m128d z59 = _mm_fmadd_pd(_mm_set1_pd(0.62348980185873359), z47, z1);
        const __m128d z66 = _mm_fnmadd_pd(_mm_set1_pd(0.22252093395631434), z47, z1);
        const __m128d z73 = _mm_fnmadd_pd(_mm_set1_pd(0.90096886790241903), z47, z1);
        const __m128d z60 = _mm_fnmadd_pd(_mm_set1_pd(0.22252093395631434), z48, z59);
        const __m128d z62 = _mm_fmadd_pd(_mm_set1_pd(0.80193773580483829), z51, z53);
        const __m128d z67 = _mm_fnmadd_pd(_mm_set1_pd(0.90096886790241915), z48, z66);
        const __m128d z69 = _mm_fnmadd_pd(_mm_set1_pd(0.44504186791262867), z53, z51);
        const __m128d z74 = _mm_fmadd_pd(_mm_set1_pd(0.62348980185873337), z48, z73);
        const __m128d z76 = _mm_fmadd_pd(_mm_set1_pd(0.4450418679126289), z51, z55);
        const __m128d z56 = _mm_add_pd(z1, z47);
        const __m128d z61 = _mm_fnmadd_pd(_mm_set1_pd(0.90096886790241903), z49, z60);
        const __m128d z63 = _mm_fmadd_pd(_mm_set1_pd(0.4450418679126289), z55, z62);
        const __m128d z68 = _mm_fmadd_pd(_mm_set1_pd(0.62348980185873337), z49, z67);
        const __m128d z70 = _mm_fnmadd_pd(_mm_set1_pd(0.8019377358048384), z55, z69);
        const __m128d z75 = _mm_fnmadd_pd(_mm_set1_pd(0.22252093395631434), z49, z74);
        const __m128d z77 = _mm_fnmadd_pd(_mm_set1_pd(0.8019377358048384), z53, z76);
        const __m128d z57 = _mm_add_pd(z56, z48);
        const __m128d z64 = _mm_fnmadd_pd(_mm_set1_pd(0.97492791218182362), z63, z61);
        const __m128d z65 = _mm_fmadd_pd(_mm_set1_pd(0.97492791218182362), z63, z61);
        const __m128d z71 = _mm_fnmadd_pd(_mm_set1_pd(0.97492791218182362), z70, z68);
        const __m128d z72 = _mm_fmadd_pd(_mm_set1_pd(0.97492791218182362), z70, z68);
        const __m128d z78 = _mm_fnmadd_pd(_mm_set1_pd(0.97492791218182362), z77, z75);
        const __m128d z79 = _mm_fmadd_pd(_mm_set1_pd(0.97492791218182362), z77, z75);
        const __m128d z58 = _mm_add_pd(z57, z49);
        const __m128d z81 = _mm_add_pd(z25, z58);
        const __m128d z82 = _mm_fmadd_pd(_ZW6_c, z65, _mm_mul_pd(_ZW6_s, _mm_permute_pd(z65, 0x1)));
        const __m128d z85 = _mm_fmadd_pd(_ZW7_c, z72, _mm_mul_pd(_ZW7_s, _mm_permute_pd(z72, 0x1)));
        const __m128d z88 = _mm_fmadd_pd(_ZW8_c, z79, _mm_mul_pd(_ZW8_s, _mm_permute_pd(z79, 0x1)));
        const __m128d z91 = _mm_fmadd_pd(_ZW9_c, z78, _mm_mul_pd(_ZW9_s, _mm_permute_pd(z78, 0x1)));
        const __m128d z94 = _mm_fmadd_pd(_ZW10_c, z71, _mm_mul_pd(_ZW10_s, _mm_permute_pd(z71, 0x1)));
        const __m128d z97 = _mm_fmadd_pd(_ZW11_c, z64, _mm_mul_pd(_ZW11_s, _mm_permute_pd(z64, 0x1)));
        const __m128d z80 = _mm_sub_pd(z25, z58);
        const __m128d z106 = _mm_fmadd_pd(_mm_loadu_pd(&twp[48]), z80, _mm_mul_pd(_mm_loadu_pd(&twp[52]), _mm_permute_pd(z80, 0x1)));
        const __m128d z83 = _mm_sub_pd(z32, z82);
        const __m128d z107 = _mm_fmadd_pd(_mm_loadu_pd(&twp[56]), z83, _mm_mul_pd(_mm_loadu_pd(&twp[60]), _mm_permute_pd(z83, 0x1)));
        const __m128d z84 = _mm_add_pd(z32, z82);
        const __m128d z100 = _mm_fmadd_pd(_mm_loadu_pd(&twp[0]), z84, _mm_mul_pd(_mm_loadu_pd(&twp[4]), _mm_permute_pd(z84, 0x1)));
        const __m128d z86 = _mm_sub_pd(z39, z85);
        const __m128d z108 = _mm_fmadd_pd(_mm_loadu_pd(&twp[64]), z86, _mm_mul_pd(_mm_loadu_pd(&twp[68]), _mm_permute_pd(z86, 0x1)));
        const __m128d z87 = _mm_add_pd(z39, z85);
        const __m128d z101 = _mm_fmadd_pd(_mm_loadu_pd(&twp[8]), z87, _mm_mul_pd(_mm_loadu_pd(&twp[12]), _mm_permute_pd(z87, 0x1)));
        const __m128d z89 = _mm_sub_pd(z46, z88);
        const __m128d z109 = _mm_fmadd_pd(_mm_loadu_pd(&twp[72]), z89, _mm_mul_pd(_mm_loadu_pd(&twp[76]), _mm_permute_pd(z89, 0x1)));
        const __m128d z90 = _mm_add_pd(z46, z88);
        const __m128d z102 = _mm_fmadd_pd(_mm_loadu_pd(&twp[16]), z90, _mm_mul_pd(_mm_loadu_pd(&twp[20]), _mm_permute_pd(z90, 0x1)));
        const __m128d z92 = _mm_sub_pd(z45, z91);
        const __m128d z110 = _mm_fmadd_pd(_mm_loadu_pd(&twp[80]), z92, _mm_mul_pd(_mm_loadu_pd(&twp[84]), _mm_permute_pd(z92, 0x1)));
        const __m128d z93 = _mm_add_pd(z45, z91);
        const __m128d z103 = _mm_fmadd_pd(_mm_loadu_pd(&twp[24]), z93, _mm_mul_pd(_mm_loadu_pd(&twp[28]), _mm_permute_pd(z93, 0x1)));
        const __m128d z95 = _mm_sub_pd(z38, z94);
        const __m128d z111 = _mm_fmadd_pd(_mm_loadu_pd(&twp[88]), z95, _mm_mul_pd(_mm_loadu_pd(&twp[92]), _mm_permute_pd(z95, 0x1)));
        const __m128d z96 = _mm_add_pd(z38, z94);
        const __m128d z104 = _mm_fmadd_pd(_mm_loadu_pd(&twp[32]), z96, _mm_mul_pd(_mm_loadu_pd(&twp[36]), _mm_permute_pd(z96, 0x1)));
        const __m128d z98 = _mm_sub_pd(z31, z97);
        const __m128d z112 = _mm_fmadd_pd(_mm_loadu_pd(&twp[96]), z98, _mm_mul_pd(_mm_loadu_pd(&twp[100]), _mm_permute_pd(z98, 0x1)));
        const __m128d z99 = _mm_add_pd(z31, z97);
        const __m128d z105 = _mm_fmadd_pd(_mm_loadu_pd(&twp[40]), z99, _mm_mul_pd(_mm_loadu_pd(&twp[44]), _mm_permute_pd(z99, 0x1)));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)0*OGs)], z81);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)1*OGs)], z100);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)2*OGs)], z101);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)3*OGs)], z102);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)4*OGs)], z103);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)5*OGs)], z104);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)6*OGs)], z105);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)7*OGs)], z106);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)8*OGs)], z107);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)9*OGs)], z108);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)10*OGs)], z109);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)11*OGs)], z110);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)12*OGs)], z111);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)13*OGs)], z112);
    }
}
