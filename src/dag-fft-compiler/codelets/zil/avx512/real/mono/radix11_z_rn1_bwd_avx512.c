/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix11_z_rn1_bwd_avx512 - the whole backward transform to 11 real points.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns k: the backward DFT that gives 11 real values. Its input is the
 *   half spectrum, bin p at zin[2*(p*Ls + k)] for p = 0..5; a bin above 5 is the conjugate of its
 *   mirror. The real output l goes to zout[l*OLs + k], l = 0..10. Not normalized. No twiddle
 *   table. With count = 1 the kernel is one whole real transform.
 *   Any count of at least 1. The main loop takes 4 columns for each iteration; what it leaves:
 *   one column at a time in 128-bit vectors.
 *
 * Figures, one iteration of the main loop: 4 columns
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             81: 25 add/sub, 5 mul, 45 fused multiply-add, 6 sign flips
 *   shuffles               32
 *   loads / stores         11 / 11
 *   values alive at once   20 at most, in the order written
 *   stack, GCC 16.2 -O3    13 stores, 13 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 11 --cil-rn1 --cil-bwd --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m512d _M_RE = { -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0 };  /* negate re lanes: x*(+i) */
static const __m128d _M_RE_n = { -0.0, 0.0 };  /* tail twin */
static const __m512d _ZW0_c = { 0.54064081745559756, 0.54064081745559756, 0.54064081745559756, 0.54064081745559756, 0.54064081745559756, 0.54064081745559756, 0.54064081745559756, 0.54064081745559756 };
static const __m512d _ZW0_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m512d _ZW1_c = { 0.90963199535451833, 0.90963199535451833, 0.90963199535451833, 0.90963199535451833, 0.90963199535451833, 0.90963199535451833, 0.90963199535451833, 0.90963199535451833 };
static const __m512d _ZW1_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m512d _ZW10_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW10_s = { -0.9898214418809328, 0.9898214418809328, -0.9898214418809328, 0.9898214418809328, -0.9898214418809328, 0.9898214418809328, -0.9898214418809328, 0.9898214418809328 };
static const __m512d _ZW11_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW11_s = { -0.90963199535451855, 0.90963199535451855, -0.90963199535451855, 0.90963199535451855, -0.90963199535451855, 0.90963199535451855, -0.90963199535451855, 0.90963199535451855 };
static const __m512d _ZW12_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW12_s = { -0.54064081745559756, 0.54064081745559756, -0.54064081745559756, 0.54064081745559756, -0.54064081745559756, 0.54064081745559756, -0.54064081745559756, 0.54064081745559756 };
static const __m512d _ZW13_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW13_s = { -0.28173255684142967, 0.28173255684142967, -0.28173255684142967, 0.28173255684142967, -0.28173255684142967, 0.28173255684142967, -0.28173255684142967, 0.28173255684142967 };
static const __m128d _ZW14_c = { 0.54064081745559756, 0.54064081745559756 };
static const __m128d _ZW14_s = { -0, 0 };
static const __m128d _ZW15_c = { 0.90963199535451833, 0.90963199535451833 };
static const __m128d _ZW15_s = { -0, 0 };
static const __m128d _ZW16_c = { 0.9898214418809328, 0.9898214418809328 };
static const __m128d _ZW16_s = { -0, 0 };
static const __m128d _ZW17_c = { 0.75574957435425827, 0.75574957435425827 };
static const __m128d _ZW17_s = { -0, 0 };
static const __m128d _ZW18_c = { 0.28173255684142967, 0.28173255684142967 };
static const __m128d _ZW18_s = { -0, 0 };
static const __m128d _ZW19_c = { 1, 1 };
static const __m128d _ZW19_s = { -0.90963199535451833, 0.90963199535451833 };
static const __m512d _ZW2_c = { 0.9898214418809328, 0.9898214418809328, 0.9898214418809328, 0.9898214418809328, 0.9898214418809328, 0.9898214418809328, 0.9898214418809328, 0.9898214418809328 };
static const __m512d _ZW2_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m128d _ZW20_c = { 1, 1 };
static const __m128d _ZW20_s = { -0.75574957435425827, 0.75574957435425827 };
static const __m128d _ZW21_c = { 1, 1 };
static const __m128d _ZW21_s = { -0.28173255684142939, 0.28173255684142939 };
static const __m128d _ZW22_c = { 1, 1 };
static const __m128d _ZW22_s = { -0.98982144188093268, 0.98982144188093268 };
static const __m128d _ZW23_c = { 1, 1 };
static const __m128d _ZW23_s = { -0.54064081745559744, 0.54064081745559744 };
static const __m128d _ZW24_c = { 1, 1 };
static const __m128d _ZW24_s = { -0.9898214418809328, 0.9898214418809328 };
static const __m128d _ZW25_c = { 1, 1 };
static const __m128d _ZW25_s = { -0.90963199535451855, 0.90963199535451855 };
static const __m128d _ZW26_c = { 1, 1 };
static const __m128d _ZW26_s = { -0.54064081745559756, 0.54064081745559756 };
static const __m128d _ZW27_c = { 1, 1 };
static const __m128d _ZW27_s = { -0.28173255684142967, 0.28173255684142967 };
static const __m512d _ZW3_c = { 0.75574957435425827, 0.75574957435425827, 0.75574957435425827, 0.75574957435425827, 0.75574957435425827, 0.75574957435425827, 0.75574957435425827, 0.75574957435425827 };
static const __m512d _ZW3_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m512d _ZW4_c = { 0.28173255684142967, 0.28173255684142967, 0.28173255684142967, 0.28173255684142967, 0.28173255684142967, 0.28173255684142967, 0.28173255684142967, 0.28173255684142967 };
static const __m512d _ZW4_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m512d _ZW5_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW5_s = { -0.90963199535451833, 0.90963199535451833, -0.90963199535451833, 0.90963199535451833, -0.90963199535451833, 0.90963199535451833, -0.90963199535451833, 0.90963199535451833 };
static const __m512d _ZW6_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW6_s = { -0.75574957435425827, 0.75574957435425827, -0.75574957435425827, 0.75574957435425827, -0.75574957435425827, 0.75574957435425827, -0.75574957435425827, 0.75574957435425827 };
static const __m512d _ZW7_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW7_s = { -0.28173255684142939, 0.28173255684142939, -0.28173255684142939, 0.28173255684142939, -0.28173255684142939, 0.28173255684142939, -0.28173255684142939, 0.28173255684142939 };
static const __m512d _ZW8_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW8_s = { -0.98982144188093268, 0.98982144188093268, -0.98982144188093268, 0.98982144188093268, -0.98982144188093268, 0.98982144188093268, -0.98982144188093268, 0.98982144188093268 };
static const __m512d _ZW9_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW9_s = { -0.54064081745559744, 0.54064081745559744, -0.54064081745559744, 0.54064081745559744, -0.54064081745559744, 0.54064081745559744, -0.54064081745559744, 0.54064081745559744 };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix11_z_rn1_bwd_avx512(
    const double *            zin,
    const double *            zin_unused,
    double       *            zout,
    double       *            zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im; (void)Gs; (void)OGs; (void)tw_re;
    size_t k = 0;
    for (; k + 4 <= count; k += 4) {
        const __m512d z0 = _mm512_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m512d z1 = _mm512_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m512d z2 = _mm512_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m512d z3 = _mm512_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m512d z4 = _mm512_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m512d z5 = _mm512_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m512d z6 = _mm512_xor_pd(_mm512_loadu_pd(&zin[2*((size_t)5*Ls + k)]), _mm512_setr_pd(0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0));
        const __m512d z7 = _mm512_xor_pd(_mm512_loadu_pd(&zin[2*((size_t)4*Ls + k)]), _mm512_setr_pd(0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0));
        const __m512d z8 = _mm512_xor_pd(_mm512_loadu_pd(&zin[2*((size_t)3*Ls + k)]), _mm512_setr_pd(0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0));
        const __m512d z9 = _mm512_xor_pd(_mm512_loadu_pd(&zin[2*((size_t)2*Ls + k)]), _mm512_setr_pd(0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0));
        const __m512d z10 = _mm512_xor_pd(_mm512_loadu_pd(&zin[2*((size_t)1*Ls + k)]), _mm512_setr_pd(0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0));
        const __m512d z24 = _mm512_sub_pd(z5, z6);
        const __m512d z15 = _mm512_add_pd(z5, z6);
        const __m512d z22 = _mm512_sub_pd(z4, z7);
        const __m512d z14 = _mm512_add_pd(z4, z7);
        const __m512d z20 = _mm512_sub_pd(z3, z8);
        const __m512d z13 = _mm512_add_pd(z3, z8);
        const __m512d z18 = _mm512_sub_pd(z2, z9);
        const __m512d z12 = _mm512_add_pd(z2, z9);
        const __m512d z16 = _mm512_sub_pd(z1, z10);
        const __m512d z11 = _mm512_add_pd(z1, z10);
        const __m512d z17 = _mm512_xor_pd(_mm512_permute_pd(z16, 0x55), _M_RE);
        const __m512d z31 = _mm512_fmadd_pd(_mm512_set1_pd(0.84125353283118121), z11, z0);
        const __m512d z32 = _mm512_mul_pd(_ZW0_c, z17);
        const __m512d z43 = _mm512_fmadd_pd(_mm512_set1_pd(0.41541501300188644), z11, z0);
        const __m512d z44 = _mm512_mul_pd(_ZW1_c, z17);
        const __m512d z55 = _mm512_fnmadd_pd(_mm512_set1_pd(0.142314838273285), z11, z0);
        const __m512d z56 = _mm512_mul_pd(_ZW2_c, z17);
        const __m512d z67 = _mm512_fnmadd_pd(_mm512_set1_pd(0.65486073394528499), z11, z0);
        const __m512d z68 = _mm512_mul_pd(_ZW3_c, z17);
        const __m512d z79 = _mm512_fnmadd_pd(_mm512_set1_pd(0.95949297361449737), z11, z0);
        const __m512d z80 = _mm512_mul_pd(_ZW4_c, z17);
        const __m512d z26 = _mm512_add_pd(z0, z11);
        const __m512d z33 = _mm512_fmadd_pd(_mm512_set1_pd(0.41541501300188644), z12, z31);
        const __m512d z34 = _mm512_fmadd_pd(_ZW5_s, _mm512_permute_pd(z18, 0x55), z32);
        const __m512d z45 = _mm512_fnmadd_pd(_mm512_set1_pd(0.65486073394528499), z12, z43);
        const __m512d z46 = _mm512_fmadd_pd(_ZW6_s, _mm512_permute_pd(z18, 0x55), z44);
        const __m512d z57 = _mm512_fnmadd_pd(_mm512_set1_pd(0.95949297361449748), z12, z55);
        const __m512d z58 = _mm512_fnmadd_pd(_ZW7_s, _mm512_permute_pd(z18, 0x55), z56);
        const __m512d z69 = _mm512_fnmadd_pd(_mm512_set1_pd(0.14231483827328523), z12, z67);
        const __m512d z70 = _mm512_fnmadd_pd(_ZW8_s, _mm512_permute_pd(z18, 0x55), z68);
        const __m512d z81 = _mm512_fmadd_pd(_mm512_set1_pd(0.84125353283118121), z12, z79);
        const __m512d z82 = _mm512_fnmadd_pd(_ZW9_s, _mm512_permute_pd(z18, 0x55), z80);
        const __m512d z27 = _mm512_add_pd(z26, z12);
        const __m512d z35 = _mm512_fnmadd_pd(_mm512_set1_pd(0.142314838273285), z13, z33);
        const __m512d z36 = _mm512_fmadd_pd(_ZW10_s, _mm512_permute_pd(z20, 0x55), z34);
        const __m512d z47 = _mm512_fnmadd_pd(_mm512_set1_pd(0.95949297361449748), z13, z45);
        const __m512d z48 = _mm512_fnmadd_pd(_ZW7_s, _mm512_permute_pd(z20, 0x55), z46);
        const __m512d z59 = _mm512_fmadd_pd(_mm512_set1_pd(0.41541501300188605), z13, z57);
        const __m512d z60 = _mm512_fnmadd_pd(_ZW11_s, _mm512_permute_pd(z20, 0x55), z58);
        const __m512d z71 = _mm512_fmadd_pd(_mm512_set1_pd(0.84125353283118121), z13, z69);
        const __m512d z72 = _mm512_fmadd_pd(_ZW12_s, _mm512_permute_pd(z20, 0x55), z70);
        const __m512d z83 = _mm512_fnmadd_pd(_mm512_set1_pd(0.65486073394528499), z13, z81);
        const __m512d z84 = _mm512_fmadd_pd(_ZW6_s, _mm512_permute_pd(z20, 0x55), z82);
        const __m512d z28 = _mm512_add_pd(z27, z13);
        const __m512d z37 = _mm512_fnmadd_pd(_mm512_set1_pd(0.65486073394528499), z14, z35);
        const __m512d z38 = _mm512_fmadd_pd(_ZW6_s, _mm512_permute_pd(z22, 0x55), z36);
        const __m512d z49 = _mm512_fnmadd_pd(_mm512_set1_pd(0.14231483827328523), z14, z47);
        const __m512d z50 = _mm512_fnmadd_pd(_ZW8_s, _mm512_permute_pd(z22, 0x55), z48);
        const __m512d z61 = _mm512_fmadd_pd(_mm512_set1_pd(0.84125353283118121), z14, z59);
        const __m512d z62 = _mm512_fmadd_pd(_ZW12_s, _mm512_permute_pd(z22, 0x55), z60);
        const __m512d z73 = _mm512_fnmadd_pd(_mm512_set1_pd(0.95949297361449737), z14, z71);
        const __m512d z74 = _mm512_fmadd_pd(_ZW13_s, _mm512_permute_pd(z22, 0x55), z72);
        const __m512d z85 = _mm512_fmadd_pd(_mm512_set1_pd(0.41541501300188605), z14, z83);
        const __m512d z86 = _mm512_fnmadd_pd(_ZW11_s, _mm512_permute_pd(z22, 0x55), z84);
        const __m512d z29 = _mm512_add_pd(z28, z14);
        const __m512d z30 = _mm512_add_pd(z29, z15);
        const __m512d z39 = _mm512_fnmadd_pd(_mm512_set1_pd(0.95949297361449737), z15, z37);
        const __m512d z40 = _mm512_fmadd_pd(_ZW13_s, _mm512_permute_pd(z24, 0x55), z38);
        const __m512d z41 = _mm512_sub_pd(z39, z40);
        const __m512d z42 = _mm512_add_pd(z39, z40);
        const __m512d z51 = _mm512_fmadd_pd(_mm512_set1_pd(0.84125353283118121), z15, z49);
        const __m512d z52 = _mm512_fnmadd_pd(_ZW9_s, _mm512_permute_pd(z24, 0x55), z50);
        const __m512d z53 = _mm512_sub_pd(z51, z52);
        const __m512d z54 = _mm512_add_pd(z51, z52);
        const __m512d z63 = _mm512_fnmadd_pd(_mm512_set1_pd(0.65486073394528499), z15, z61);
        const __m512d z64 = _mm512_fmadd_pd(_ZW6_s, _mm512_permute_pd(z24, 0x55), z62);
        const __m512d z65 = _mm512_sub_pd(z63, z64);
        const __m512d z66 = _mm512_add_pd(z63, z64);
        const __m512d z75 = _mm512_fmadd_pd(_mm512_set1_pd(0.41541501300188605), z15, z73);
        const __m512d z76 = _mm512_fnmadd_pd(_ZW11_s, _mm512_permute_pd(z24, 0x55), z74);
        const __m512d z77 = _mm512_sub_pd(z75, z76);
        const __m512d z78 = _mm512_add_pd(z75, z76);
        const __m512d z87 = _mm512_fnmadd_pd(_mm512_set1_pd(0.142314838273285), z15, z85);
        const __m512d z88 = _mm512_fmadd_pd(_ZW10_s, _mm512_permute_pd(z24, 0x55), z86);
        const __m512d z89 = _mm512_sub_pd(z87, z88);
        const __m512d z90 = _mm512_add_pd(z87, z88);
        _mm256_storeu_pd(&zout[(size_t)0*OLs + k], _mm512_castpd512_pd256(_mm512_permutexvar_pd(_mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7), z30)));
        _mm256_storeu_pd(&zout[(size_t)1*OLs + k], _mm512_castpd512_pd256(_mm512_permutexvar_pd(_mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7), z42)));
        _mm256_storeu_pd(&zout[(size_t)2*OLs + k], _mm512_castpd512_pd256(_mm512_permutexvar_pd(_mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7), z54)));
        _mm256_storeu_pd(&zout[(size_t)3*OLs + k], _mm512_castpd512_pd256(_mm512_permutexvar_pd(_mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7), z66)));
        _mm256_storeu_pd(&zout[(size_t)4*OLs + k], _mm512_castpd512_pd256(_mm512_permutexvar_pd(_mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7), z78)));
        _mm256_storeu_pd(&zout[(size_t)5*OLs + k], _mm512_castpd512_pd256(_mm512_permutexvar_pd(_mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7), z90)));
        _mm256_storeu_pd(&zout[(size_t)6*OLs + k], _mm512_castpd512_pd256(_mm512_permutexvar_pd(_mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7), z89)));
        _mm256_storeu_pd(&zout[(size_t)7*OLs + k], _mm512_castpd512_pd256(_mm512_permutexvar_pd(_mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7), z77)));
        _mm256_storeu_pd(&zout[(size_t)8*OLs + k], _mm512_castpd512_pd256(_mm512_permutexvar_pd(_mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7), z65)));
        _mm256_storeu_pd(&zout[(size_t)9*OLs + k], _mm512_castpd512_pd256(_mm512_permutexvar_pd(_mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7), z53)));
        _mm256_storeu_pd(&zout[(size_t)10*OLs + k], _mm512_castpd512_pd256(_mm512_permutexvar_pd(_mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7), z41)));
    }
    /* odd-count tail: same DAG at VEX-128, one complex per iteration */
    for (; k < count; ++k) {
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m128d z1 = _mm_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m128d z2 = _mm_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m128d z3 = _mm_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m128d z4 = _mm_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m128d z5 = _mm_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m128d z6 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)5*Ls + k)]), _mm_setr_pd(0.0, -0.0));
        const __m128d z7 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)4*Ls + k)]), _mm_setr_pd(0.0, -0.0));
        const __m128d z8 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)3*Ls + k)]), _mm_setr_pd(0.0, -0.0));
        const __m128d z9 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)2*Ls + k)]), _mm_setr_pd(0.0, -0.0));
        const __m128d z10 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)1*Ls + k)]), _mm_setr_pd(0.0, -0.0));
        const __m128d z24 = _mm_sub_pd(z5, z6);
        const __m128d z15 = _mm_add_pd(z5, z6);
        const __m128d z22 = _mm_sub_pd(z4, z7);
        const __m128d z14 = _mm_add_pd(z4, z7);
        const __m128d z20 = _mm_sub_pd(z3, z8);
        const __m128d z13 = _mm_add_pd(z3, z8);
        const __m128d z18 = _mm_sub_pd(z2, z9);
        const __m128d z12 = _mm_add_pd(z2, z9);
        const __m128d z16 = _mm_sub_pd(z1, z10);
        const __m128d z11 = _mm_add_pd(z1, z10);
        const __m128d z17 = _mm_xor_pd(_mm_permute_pd(z16, 0x1), _M_RE_n);
        const __m128d z31 = _mm_fmadd_pd(_mm_set1_pd(0.84125353283118121), z11, z0);
        const __m128d z32 = _mm_mul_pd(_ZW14_c, z17);
        const __m128d z43 = _mm_fmadd_pd(_mm_set1_pd(0.41541501300188644), z11, z0);
        const __m128d z44 = _mm_mul_pd(_ZW15_c, z17);
        const __m128d z55 = _mm_fnmadd_pd(_mm_set1_pd(0.142314838273285), z11, z0);
        const __m128d z56 = _mm_mul_pd(_ZW16_c, z17);
        const __m128d z67 = _mm_fnmadd_pd(_mm_set1_pd(0.65486073394528499), z11, z0);
        const __m128d z68 = _mm_mul_pd(_ZW17_c, z17);
        const __m128d z79 = _mm_fnmadd_pd(_mm_set1_pd(0.95949297361449737), z11, z0);
        const __m128d z80 = _mm_mul_pd(_ZW18_c, z17);
        const __m128d z26 = _mm_add_pd(z0, z11);
        const __m128d z33 = _mm_fmadd_pd(_mm_set1_pd(0.41541501300188644), z12, z31);
        const __m128d z34 = _mm_fmadd_pd(_ZW19_s, _mm_permute_pd(z18, 0x1), z32);
        const __m128d z45 = _mm_fnmadd_pd(_mm_set1_pd(0.65486073394528499), z12, z43);
        const __m128d z46 = _mm_fmadd_pd(_ZW20_s, _mm_permute_pd(z18, 0x1), z44);
        const __m128d z57 = _mm_fnmadd_pd(_mm_set1_pd(0.95949297361449748), z12, z55);
        const __m128d z58 = _mm_fnmadd_pd(_ZW21_s, _mm_permute_pd(z18, 0x1), z56);
        const __m128d z69 = _mm_fnmadd_pd(_mm_set1_pd(0.14231483827328523), z12, z67);
        const __m128d z70 = _mm_fnmadd_pd(_ZW22_s, _mm_permute_pd(z18, 0x1), z68);
        const __m128d z81 = _mm_fmadd_pd(_mm_set1_pd(0.84125353283118121), z12, z79);
        const __m128d z82 = _mm_fnmadd_pd(_ZW23_s, _mm_permute_pd(z18, 0x1), z80);
        const __m128d z27 = _mm_add_pd(z26, z12);
        const __m128d z35 = _mm_fnmadd_pd(_mm_set1_pd(0.142314838273285), z13, z33);
        const __m128d z36 = _mm_fmadd_pd(_ZW24_s, _mm_permute_pd(z20, 0x1), z34);
        const __m128d z47 = _mm_fnmadd_pd(_mm_set1_pd(0.95949297361449748), z13, z45);
        const __m128d z48 = _mm_fnmadd_pd(_ZW21_s, _mm_permute_pd(z20, 0x1), z46);
        const __m128d z59 = _mm_fmadd_pd(_mm_set1_pd(0.41541501300188605), z13, z57);
        const __m128d z60 = _mm_fnmadd_pd(_ZW25_s, _mm_permute_pd(z20, 0x1), z58);
        const __m128d z71 = _mm_fmadd_pd(_mm_set1_pd(0.84125353283118121), z13, z69);
        const __m128d z72 = _mm_fmadd_pd(_ZW26_s, _mm_permute_pd(z20, 0x1), z70);
        const __m128d z83 = _mm_fnmadd_pd(_mm_set1_pd(0.65486073394528499), z13, z81);
        const __m128d z84 = _mm_fmadd_pd(_ZW20_s, _mm_permute_pd(z20, 0x1), z82);
        const __m128d z28 = _mm_add_pd(z27, z13);
        const __m128d z37 = _mm_fnmadd_pd(_mm_set1_pd(0.65486073394528499), z14, z35);
        const __m128d z38 = _mm_fmadd_pd(_ZW20_s, _mm_permute_pd(z22, 0x1), z36);
        const __m128d z49 = _mm_fnmadd_pd(_mm_set1_pd(0.14231483827328523), z14, z47);
        const __m128d z50 = _mm_fnmadd_pd(_ZW22_s, _mm_permute_pd(z22, 0x1), z48);
        const __m128d z61 = _mm_fmadd_pd(_mm_set1_pd(0.84125353283118121), z14, z59);
        const __m128d z62 = _mm_fmadd_pd(_ZW26_s, _mm_permute_pd(z22, 0x1), z60);
        const __m128d z73 = _mm_fnmadd_pd(_mm_set1_pd(0.95949297361449737), z14, z71);
        const __m128d z74 = _mm_fmadd_pd(_ZW27_s, _mm_permute_pd(z22, 0x1), z72);
        const __m128d z85 = _mm_fmadd_pd(_mm_set1_pd(0.41541501300188605), z14, z83);
        const __m128d z86 = _mm_fnmadd_pd(_ZW25_s, _mm_permute_pd(z22, 0x1), z84);
        const __m128d z29 = _mm_add_pd(z28, z14);
        const __m128d z30 = _mm_add_pd(z29, z15);
        const __m128d z39 = _mm_fnmadd_pd(_mm_set1_pd(0.95949297361449737), z15, z37);
        const __m128d z40 = _mm_fmadd_pd(_ZW27_s, _mm_permute_pd(z24, 0x1), z38);
        const __m128d z41 = _mm_sub_pd(z39, z40);
        const __m128d z42 = _mm_add_pd(z39, z40);
        const __m128d z51 = _mm_fmadd_pd(_mm_set1_pd(0.84125353283118121), z15, z49);
        const __m128d z52 = _mm_fnmadd_pd(_ZW23_s, _mm_permute_pd(z24, 0x1), z50);
        const __m128d z53 = _mm_sub_pd(z51, z52);
        const __m128d z54 = _mm_add_pd(z51, z52);
        const __m128d z63 = _mm_fnmadd_pd(_mm_set1_pd(0.65486073394528499), z15, z61);
        const __m128d z64 = _mm_fmadd_pd(_ZW20_s, _mm_permute_pd(z24, 0x1), z62);
        const __m128d z65 = _mm_sub_pd(z63, z64);
        const __m128d z66 = _mm_add_pd(z63, z64);
        const __m128d z75 = _mm_fmadd_pd(_mm_set1_pd(0.41541501300188605), z15, z73);
        const __m128d z76 = _mm_fnmadd_pd(_ZW25_s, _mm_permute_pd(z24, 0x1), z74);
        const __m128d z77 = _mm_sub_pd(z75, z76);
        const __m128d z78 = _mm_add_pd(z75, z76);
        const __m128d z87 = _mm_fnmadd_pd(_mm_set1_pd(0.142314838273285), z15, z85);
        const __m128d z88 = _mm_fmadd_pd(_ZW24_s, _mm_permute_pd(z24, 0x1), z86);
        const __m128d z89 = _mm_sub_pd(z87, z88);
        const __m128d z90 = _mm_add_pd(z87, z88);
        _mm_store_sd(&zout[(size_t)0*OLs + k], z30);
        _mm_store_sd(&zout[(size_t)1*OLs + k], z42);
        _mm_store_sd(&zout[(size_t)2*OLs + k], z54);
        _mm_store_sd(&zout[(size_t)3*OLs + k], z66);
        _mm_store_sd(&zout[(size_t)4*OLs + k], z78);
        _mm_store_sd(&zout[(size_t)5*OLs + k], z90);
        _mm_store_sd(&zout[(size_t)6*OLs + k], z89);
        _mm_store_sd(&zout[(size_t)7*OLs + k], z77);
        _mm_store_sd(&zout[(size_t)8*OLs + k], z65);
        _mm_store_sd(&zout[(size_t)9*OLs + k], z53);
        _mm_store_sd(&zout[(size_t)10*OLs + k], z41);
    }
}
