/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix9_z_rn1_bwd_avx512 - the whole backward transform to 9 real points.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns k: the backward DFT that gives 9 real values. Its input is the
 *   half spectrum, bin p at zin[2*(p*Ls + k)] for p = 0..4; a bin above 4 is the conjugate of its
 *   mirror. The real output l goes to zout[l*OLs + k], l = 0..8. Not normalized. No twiddle
 *   table. With count = 1 the kernel is one whole real transform.
 *   Any count of at least 1. The main loop takes 4 columns for each iteration; what it leaves:
 *   one column at a time in 128-bit vectors.
 *
 * Figures, one iteration of the main loop: 4 columns
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             56: 21 add/sub, 4 mul, 26 fused multiply-add, 5 sign flips
 *   shuffles               21
 *   loads / stores         9 / 9
 *   values alive at once   16 at most, in the order written
 *   stack, GCC 16.2 -O3    11 stores, 11 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 9 --cil-rn1 --cil-bwd --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m512d _M_RE = { -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0 };  /* negate re lanes: x*(+i) */
static const __m128d _M_RE_n = { -0.0, 0.0 };  /* tail twin */
static const __m512d _ZW0_c = { 0.64278760968653925, 0.64278760968653925, 0.64278760968653925, 0.64278760968653925, 0.64278760968653925, 0.64278760968653925, 0.64278760968653925, 0.64278760968653925 };
static const __m512d _ZW0_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m512d _ZW1_c = { 0.98480775301220802, 0.98480775301220802, 0.98480775301220802, 0.98480775301220802, 0.98480775301220802, 0.98480775301220802, 0.98480775301220802, 0.98480775301220802 };
static const __m512d _ZW1_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m128d _ZW10_c = { 0.64278760968653925, 0.64278760968653925 };
static const __m128d _ZW10_s = { -0, 0 };
static const __m128d _ZW11_c = { 0.98480775301220802, 0.98480775301220802 };
static const __m128d _ZW11_s = { -0, 0 };
static const __m128d _ZW12_c = { 0.34202014332566888, 0.34202014332566888 };
static const __m128d _ZW12_s = { -0, 0 };
static const __m128d _ZW13_c = { 0.86602540378443871, 0.86602540378443871 };
static const __m128d _ZW13_s = { -0, 0 };
static const __m128d _ZW14_c = { 1, 1 };
static const __m128d _ZW14_s = { -0.98480775301220802, 0.98480775301220802 };
static const __m128d _ZW15_c = { 1, 1 };
static const __m128d _ZW15_s = { -0.34202014332566888, 0.34202014332566888 };
static const __m128d _ZW16_c = { 1, 1 };
static const __m128d _ZW16_s = { -0.64278760968653958, 0.64278760968653958 };
static const __m128d _ZW17_c = { 1, 1 };
static const __m128d _ZW17_s = { -0.86602540378443871, 0.86602540378443871 };
static const __m128d _ZW18_c = { 1, 1 };
static const __m128d _ZW18_s = { -0.86602540378443837, 0.86602540378443837 };
static const __m128d _ZW19_c = { 1, 1 };
static const __m128d _ZW19_s = { -0.98480775301220813, 0.98480775301220813 };
static const __m512d _ZW2_c = { 0.34202014332566888, 0.34202014332566888, 0.34202014332566888, 0.34202014332566888, 0.34202014332566888, 0.34202014332566888, 0.34202014332566888, 0.34202014332566888 };
static const __m512d _ZW2_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m512d _ZW3_c = { 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871 };
static const __m512d _ZW3_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m512d _ZW4_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW4_s = { -0.98480775301220802, 0.98480775301220802, -0.98480775301220802, 0.98480775301220802, -0.98480775301220802, 0.98480775301220802, -0.98480775301220802, 0.98480775301220802 };
static const __m512d _ZW5_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW5_s = { -0.34202014332566888, 0.34202014332566888, -0.34202014332566888, 0.34202014332566888, -0.34202014332566888, 0.34202014332566888, -0.34202014332566888, 0.34202014332566888 };
static const __m512d _ZW6_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW6_s = { -0.64278760968653958, 0.64278760968653958, -0.64278760968653958, 0.64278760968653958, -0.64278760968653958, 0.64278760968653958, -0.64278760968653958, 0.64278760968653958 };
static const __m512d _ZW7_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW7_s = { -0.86602540378443871, 0.86602540378443871, -0.86602540378443871, 0.86602540378443871, -0.86602540378443871, 0.86602540378443871, -0.86602540378443871, 0.86602540378443871 };
static const __m512d _ZW8_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW8_s = { -0.86602540378443837, 0.86602540378443837, -0.86602540378443837, 0.86602540378443837, -0.86602540378443837, 0.86602540378443837, -0.86602540378443837, 0.86602540378443837 };
static const __m512d _ZW9_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW9_s = { -0.98480775301220813, 0.98480775301220813, -0.98480775301220813, 0.98480775301220813, -0.98480775301220813, 0.98480775301220813, -0.98480775301220813, 0.98480775301220813 };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix9_z_rn1_bwd_avx512(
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
        const __m512d z5 = _mm512_xor_pd(_mm512_loadu_pd(&zin[2*((size_t)4*Ls + k)]), _mm512_setr_pd(0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0));
        const __m512d z6 = _mm512_xor_pd(_mm512_loadu_pd(&zin[2*((size_t)3*Ls + k)]), _mm512_setr_pd(0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0));
        const __m512d z7 = _mm512_xor_pd(_mm512_loadu_pd(&zin[2*((size_t)2*Ls + k)]), _mm512_setr_pd(0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0));
        const __m512d z8 = _mm512_xor_pd(_mm512_loadu_pd(&zin[2*((size_t)1*Ls + k)]), _mm512_setr_pd(0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0));
        const __m512d z19 = _mm512_sub_pd(z4, z5);
        const __m512d z12 = _mm512_add_pd(z4, z5);
        const __m512d z17 = _mm512_sub_pd(z3, z6);
        const __m512d z11 = _mm512_add_pd(z3, z6);
        const __m512d z15 = _mm512_sub_pd(z2, z7);
        const __m512d z10 = _mm512_add_pd(z2, z7);
        const __m512d z13 = _mm512_sub_pd(z1, z8);
        const __m512d z9 = _mm512_add_pd(z1, z8);
        const __m512d z14 = _mm512_xor_pd(_mm512_permute_pd(z13, 0x55), _M_RE);
        const __m512d z25 = _mm512_fmadd_pd(_mm512_set1_pd(0.76604444311897801), z9, z0);
        const __m512d z26 = _mm512_mul_pd(_ZW0_c, z14);
        const __m512d z35 = _mm512_fmadd_pd(_mm512_set1_pd(0.17364817766693041), z9, z0);
        const __m512d z36 = _mm512_mul_pd(_ZW1_c, z14);
        const __m512d z45 = _mm512_fnmadd_pd(_mm512_set1_pd(0.49999999999999978), z9, z0);
        const __m512d z54 = _mm512_fnmadd_pd(_mm512_set1_pd(0.93969262078590832), z9, z0);
        const __m512d z55 = _mm512_mul_pd(_ZW2_c, z14);
        const __m512d z21 = _mm512_add_pd(z0, z9);
        const __m512d z46 = _mm512_mul_pd(_ZW3_c, z14);
        const __m512d z27 = _mm512_fmadd_pd(_mm512_set1_pd(0.17364817766693041), z10, z25);
        const __m512d z28 = _mm512_fmadd_pd(_ZW4_s, _mm512_permute_pd(z15, 0x55), z26);
        const __m512d z37 = _mm512_fnmadd_pd(_mm512_set1_pd(0.93969262078590832), z10, z35);
        const __m512d z38 = _mm512_fmadd_pd(_ZW5_s, _mm512_permute_pd(z15, 0x55), z36);
        const __m512d z47 = _mm512_fnmadd_pd(_mm512_set1_pd(0.50000000000000044), z10, z45);
        const __m512d z56 = _mm512_fmadd_pd(_mm512_set1_pd(0.76604444311897779), z10, z54);
        const __m512d z57 = _mm512_fnmadd_pd(_ZW6_s, _mm512_permute_pd(z15, 0x55), z55);
        const __m512d z22 = _mm512_add_pd(z21, z10);
        const __m512d z29 = _mm512_fnmadd_pd(_mm512_set1_pd(0.49999999999999978), z11, z27);
        const __m512d z30 = _mm512_fmadd_pd(_ZW7_s, _mm512_permute_pd(z17, 0x55), z28);
        const __m512d z39 = _mm512_fnmadd_pd(_mm512_set1_pd(0.50000000000000044), z11, z37);
        const __m512d z40 = _mm512_fnmadd_pd(_ZW8_s, _mm512_permute_pd(z17, 0x55), z38);
        const __m512d z48 = _mm512_fnmadd_pd(_ZW8_s, _mm512_permute_pd(z15, 0x55), z46);
        const __m512d z49 = _mm512_add_pd(z47, z11);
        const __m512d z58 = _mm512_fnmadd_pd(_mm512_set1_pd(0.49999999999999978), z11, z56);
        const __m512d z59 = _mm512_fmadd_pd(_ZW7_s, _mm512_permute_pd(z17, 0x55), z57);
        const __m512d z23 = _mm512_add_pd(z22, z11);
        const __m512d z24 = _mm512_add_pd(z23, z12);
        const __m512d z31 = _mm512_fnmadd_pd(_mm512_set1_pd(0.93969262078590832), z12, z29);
        const __m512d z32 = _mm512_fmadd_pd(_ZW5_s, _mm512_permute_pd(z19, 0x55), z30);
        const __m512d z33 = _mm512_sub_pd(z31, z32);
        const __m512d z34 = _mm512_add_pd(z31, z32);
        const __m512d z41 = _mm512_fmadd_pd(_mm512_set1_pd(0.76604444311897779), z12, z39);
        const __m512d z42 = _mm512_fnmadd_pd(_ZW6_s, _mm512_permute_pd(z19, 0x55), z40);
        const __m512d z43 = _mm512_sub_pd(z41, z42);
        const __m512d z44 = _mm512_add_pd(z41, z42);
        const __m512d z50 = _mm512_fnmadd_pd(_mm512_set1_pd(0.49999999999999978), z12, z49);
        const __m512d z51 = _mm512_fmadd_pd(_ZW7_s, _mm512_permute_pd(z19, 0x55), z48);
        const __m512d z52 = _mm512_sub_pd(z50, z51);
        const __m512d z53 = _mm512_add_pd(z50, z51);
        const __m512d z60 = _mm512_fmadd_pd(_mm512_set1_pd(0.17364817766692997), z12, z58);
        const __m512d z61 = _mm512_fnmadd_pd(_ZW9_s, _mm512_permute_pd(z19, 0x55), z59);
        const __m512d z62 = _mm512_sub_pd(z60, z61);
        const __m512d z63 = _mm512_add_pd(z60, z61);
        _mm256_storeu_pd(&zout[(size_t)0*OLs + k], _mm512_castpd512_pd256(_mm512_permutexvar_pd(_mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7), z24)));
        _mm256_storeu_pd(&zout[(size_t)1*OLs + k], _mm512_castpd512_pd256(_mm512_permutexvar_pd(_mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7), z34)));
        _mm256_storeu_pd(&zout[(size_t)2*OLs + k], _mm512_castpd512_pd256(_mm512_permutexvar_pd(_mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7), z44)));
        _mm256_storeu_pd(&zout[(size_t)3*OLs + k], _mm512_castpd512_pd256(_mm512_permutexvar_pd(_mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7), z53)));
        _mm256_storeu_pd(&zout[(size_t)4*OLs + k], _mm512_castpd512_pd256(_mm512_permutexvar_pd(_mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7), z63)));
        _mm256_storeu_pd(&zout[(size_t)5*OLs + k], _mm512_castpd512_pd256(_mm512_permutexvar_pd(_mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7), z62)));
        _mm256_storeu_pd(&zout[(size_t)6*OLs + k], _mm512_castpd512_pd256(_mm512_permutexvar_pd(_mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7), z52)));
        _mm256_storeu_pd(&zout[(size_t)7*OLs + k], _mm512_castpd512_pd256(_mm512_permutexvar_pd(_mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7), z43)));
        _mm256_storeu_pd(&zout[(size_t)8*OLs + k], _mm512_castpd512_pd256(_mm512_permutexvar_pd(_mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7), z33)));
    }
    /* odd-count tail: same DAG at VEX-128, one complex per iteration */
    for (; k < count; ++k) {
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m128d z1 = _mm_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m128d z2 = _mm_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m128d z3 = _mm_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m128d z4 = _mm_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m128d z5 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)4*Ls + k)]), _mm_setr_pd(0.0, -0.0));
        const __m128d z6 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)3*Ls + k)]), _mm_setr_pd(0.0, -0.0));
        const __m128d z7 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)2*Ls + k)]), _mm_setr_pd(0.0, -0.0));
        const __m128d z8 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)1*Ls + k)]), _mm_setr_pd(0.0, -0.0));
        const __m128d z19 = _mm_sub_pd(z4, z5);
        const __m128d z12 = _mm_add_pd(z4, z5);
        const __m128d z17 = _mm_sub_pd(z3, z6);
        const __m128d z11 = _mm_add_pd(z3, z6);
        const __m128d z15 = _mm_sub_pd(z2, z7);
        const __m128d z10 = _mm_add_pd(z2, z7);
        const __m128d z13 = _mm_sub_pd(z1, z8);
        const __m128d z9 = _mm_add_pd(z1, z8);
        const __m128d z14 = _mm_xor_pd(_mm_permute_pd(z13, 0x1), _M_RE_n);
        const __m128d z25 = _mm_fmadd_pd(_mm_set1_pd(0.76604444311897801), z9, z0);
        const __m128d z26 = _mm_mul_pd(_ZW10_c, z14);
        const __m128d z35 = _mm_fmadd_pd(_mm_set1_pd(0.17364817766693041), z9, z0);
        const __m128d z36 = _mm_mul_pd(_ZW11_c, z14);
        const __m128d z45 = _mm_fnmadd_pd(_mm_set1_pd(0.49999999999999978), z9, z0);
        const __m128d z54 = _mm_fnmadd_pd(_mm_set1_pd(0.93969262078590832), z9, z0);
        const __m128d z55 = _mm_mul_pd(_ZW12_c, z14);
        const __m128d z21 = _mm_add_pd(z0, z9);
        const __m128d z46 = _mm_mul_pd(_ZW13_c, z14);
        const __m128d z27 = _mm_fmadd_pd(_mm_set1_pd(0.17364817766693041), z10, z25);
        const __m128d z28 = _mm_fmadd_pd(_ZW14_s, _mm_permute_pd(z15, 0x1), z26);
        const __m128d z37 = _mm_fnmadd_pd(_mm_set1_pd(0.93969262078590832), z10, z35);
        const __m128d z38 = _mm_fmadd_pd(_ZW15_s, _mm_permute_pd(z15, 0x1), z36);
        const __m128d z47 = _mm_fnmadd_pd(_mm_set1_pd(0.50000000000000044), z10, z45);
        const __m128d z56 = _mm_fmadd_pd(_mm_set1_pd(0.76604444311897779), z10, z54);
        const __m128d z57 = _mm_fnmadd_pd(_ZW16_s, _mm_permute_pd(z15, 0x1), z55);
        const __m128d z22 = _mm_add_pd(z21, z10);
        const __m128d z29 = _mm_fnmadd_pd(_mm_set1_pd(0.49999999999999978), z11, z27);
        const __m128d z30 = _mm_fmadd_pd(_ZW17_s, _mm_permute_pd(z17, 0x1), z28);
        const __m128d z39 = _mm_fnmadd_pd(_mm_set1_pd(0.50000000000000044), z11, z37);
        const __m128d z40 = _mm_fnmadd_pd(_ZW18_s, _mm_permute_pd(z17, 0x1), z38);
        const __m128d z48 = _mm_fnmadd_pd(_ZW18_s, _mm_permute_pd(z15, 0x1), z46);
        const __m128d z49 = _mm_add_pd(z47, z11);
        const __m128d z58 = _mm_fnmadd_pd(_mm_set1_pd(0.49999999999999978), z11, z56);
        const __m128d z59 = _mm_fmadd_pd(_ZW17_s, _mm_permute_pd(z17, 0x1), z57);
        const __m128d z23 = _mm_add_pd(z22, z11);
        const __m128d z24 = _mm_add_pd(z23, z12);
        const __m128d z31 = _mm_fnmadd_pd(_mm_set1_pd(0.93969262078590832), z12, z29);
        const __m128d z32 = _mm_fmadd_pd(_ZW15_s, _mm_permute_pd(z19, 0x1), z30);
        const __m128d z33 = _mm_sub_pd(z31, z32);
        const __m128d z34 = _mm_add_pd(z31, z32);
        const __m128d z41 = _mm_fmadd_pd(_mm_set1_pd(0.76604444311897779), z12, z39);
        const __m128d z42 = _mm_fnmadd_pd(_ZW16_s, _mm_permute_pd(z19, 0x1), z40);
        const __m128d z43 = _mm_sub_pd(z41, z42);
        const __m128d z44 = _mm_add_pd(z41, z42);
        const __m128d z50 = _mm_fnmadd_pd(_mm_set1_pd(0.49999999999999978), z12, z49);
        const __m128d z51 = _mm_fmadd_pd(_ZW17_s, _mm_permute_pd(z19, 0x1), z48);
        const __m128d z52 = _mm_sub_pd(z50, z51);
        const __m128d z53 = _mm_add_pd(z50, z51);
        const __m128d z60 = _mm_fmadd_pd(_mm_set1_pd(0.17364817766692997), z12, z58);
        const __m128d z61 = _mm_fnmadd_pd(_ZW19_s, _mm_permute_pd(z19, 0x1), z59);
        const __m128d z62 = _mm_sub_pd(z60, z61);
        const __m128d z63 = _mm_add_pd(z60, z61);
        _mm_store_sd(&zout[(size_t)0*OLs + k], z24);
        _mm_store_sd(&zout[(size_t)1*OLs + k], z34);
        _mm_store_sd(&zout[(size_t)2*OLs + k], z44);
        _mm_store_sd(&zout[(size_t)3*OLs + k], z53);
        _mm_store_sd(&zout[(size_t)4*OLs + k], z63);
        _mm_store_sd(&zout[(size_t)5*OLs + k], z62);
        _mm_store_sd(&zout[(size_t)6*OLs + k], z52);
        _mm_store_sd(&zout[(size_t)7*OLs + k], z43);
        _mm_store_sd(&zout[(size_t)8*OLs + k], z33);
    }
}
