/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix9_z_t2tg_bwd_avx2 - a 9-point backward DFT with twiddles, stored transposed with its
 * outputs a stride apart.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns k: the backward DFT of the 9 legs zin[2*(l*Ls + k)] is taken, and
 *   then output p, for p = 1..8, is multiplied by its twiddle. Output p of column k goes to
 *   zout[2*(k*OLs + p*OGs)]. The outputs of one column stand OGs apart: this is a middle stage of
 *   a backward chain, and the next stage reads its legs at that stride. The backward DFT is not
 *   normalized.
 *   tw_re is a stream of twiddle records, one set for each group of 2 columns: for each leg 1..8
 *   one record of 8 values, the cosines of the columns, each twice, and then their sines with
 *   alternating sign, [c c ..][-s +s ..]. A set is 64 values, and the kernel reads the set of its
 *   group of columns. A twiddle costs one fused multiply-add and one swap of the real and the
 *   imaginary parts. The caller passes the conjugated table: the conjugation is in the table, not
 *   in the kernel. tw_im is not used.
 *   Any count of at least 1. The main loop takes 2 columns for each iteration; what it leaves:
 *   one column at a time in 128-bit vectors.
 *
 * Figures, one iteration of the main loop: 2 columns
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             68: 21 add/sub, 12 mul, 34 fused multiply-add, 1 sign flip
 *   shuffles               29
 *   loads / stores         25 / 18
 *   values alive at once   16 at most, in the order written
 *   stack, GCC 16.2 -O3    11 stores, 7 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 9 --cil-t2 --cil-turnst-gs --cil-bwd --isa avx2 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m256d _M_RE = { -0.0, 0.0, -0.0, 0.0 };  /* negate re lanes: x*(+i) */
static const __m128d _M_RE_n = { -0.0, 0.0 };  /* tail twin */
static const __m256d _ZW0_c = { 0.64278760968653925, 0.64278760968653925, 0.64278760968653925, 0.64278760968653925 };
static const __m256d _ZW0_s = { -0, 0, -0, 0 };
static const __m256d _ZW1_c = { 0.98480775301220802, 0.98480775301220802, 0.98480775301220802, 0.98480775301220802 };
static const __m256d _ZW1_s = { -0, 0, -0, 0 };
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
static const __m256d _ZW2_c = { 0.34202014332566888, 0.34202014332566888, 0.34202014332566888, 0.34202014332566888 };
static const __m256d _ZW2_s = { -0, 0, -0, 0 };
static const __m256d _ZW3_c = { 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871 };
static const __m256d _ZW3_s = { -0, 0, -0, 0 };
static const __m256d _ZW4_c = { 1, 1, 1, 1 };
static const __m256d _ZW4_s = { -0.98480775301220802, 0.98480775301220802, -0.98480775301220802, 0.98480775301220802 };
static const __m256d _ZW5_c = { 1, 1, 1, 1 };
static const __m256d _ZW5_s = { -0.34202014332566888, 0.34202014332566888, -0.34202014332566888, 0.34202014332566888 };
static const __m256d _ZW6_c = { 1, 1, 1, 1 };
static const __m256d _ZW6_s = { -0.64278760968653958, 0.64278760968653958, -0.64278760968653958, 0.64278760968653958 };
static const __m256d _ZW7_c = { 1, 1, 1, 1 };
static const __m256d _ZW7_s = { -0.86602540378443871, 0.86602540378443871, -0.86602540378443871, 0.86602540378443871 };
static const __m256d _ZW8_c = { 1, 1, 1, 1 };
static const __m256d _ZW8_s = { -0.86602540378443837, 0.86602540378443837, -0.86602540378443837, 0.86602540378443837 };
static const __m256d _ZW9_c = { 1, 1, 1, 1 };
static const __m256d _ZW9_s = { -0.98480775301220813, 0.98480775301220813, -0.98480775301220813, 0.98480775301220813 };

__attribute__((target("avx2,fma")))
void radix9_z_t2tg_bwd_avx2(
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
        const double *twp = tw_re + (k / 2) * (size_t)64;
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m256d z2 = _mm256_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m256d z3 = _mm256_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m256d z4 = _mm256_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m256d z5 = _mm256_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m256d z6 = _mm256_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m256d z7 = _mm256_loadu_pd(&zin[2*((size_t)7*Ls + k)]);
        const __m256d z8 = _mm256_loadu_pd(&zin[2*((size_t)8*Ls + k)]);
        const __m256d z19 = _mm256_sub_pd(z4, z5);
        const __m256d z12 = _mm256_add_pd(z4, z5);
        const __m256d z17 = _mm256_sub_pd(z3, z6);
        const __m256d z11 = _mm256_add_pd(z3, z6);
        const __m256d z15 = _mm256_sub_pd(z2, z7);
        const __m256d z10 = _mm256_add_pd(z2, z7);
        const __m256d z13 = _mm256_sub_pd(z1, z8);
        const __m256d z9 = _mm256_add_pd(z1, z8);
        const __m256d z14 = _mm256_xor_pd(_mm256_permute_pd(z13, 0x5), _M_RE);
        const __m256d z25 = _mm256_fmadd_pd(_mm256_set1_pd(0.76604444311897801), z9, z0);
        const __m256d z26 = _mm256_mul_pd(_ZW0_c, z14);
        const __m256d z35 = _mm256_fmadd_pd(_mm256_set1_pd(0.17364817766693041), z9, z0);
        const __m256d z36 = _mm256_mul_pd(_ZW1_c, z14);
        const __m256d z45 = _mm256_fnmadd_pd(_mm256_set1_pd(0.49999999999999978), z9, z0);
        const __m256d z54 = _mm256_fnmadd_pd(_mm256_set1_pd(0.93969262078590832), z9, z0);
        const __m256d z55 = _mm256_mul_pd(_ZW2_c, z14);
        const __m256d z46 = _mm256_mul_pd(_ZW3_c, z14);
        const __m256d z27 = _mm256_fmadd_pd(_mm256_set1_pd(0.17364817766693041), z10, z25);
        const __m256d z28 = _mm256_fmadd_pd(_ZW4_s, _mm256_permute_pd(z15, 0x5), z26);
        const __m256d z37 = _mm256_fnmadd_pd(_mm256_set1_pd(0.93969262078590832), z10, z35);
        const __m256d z38 = _mm256_fmadd_pd(_ZW5_s, _mm256_permute_pd(z15, 0x5), z36);
        const __m256d z47 = _mm256_fnmadd_pd(_mm256_set1_pd(0.50000000000000044), z10, z45);
        const __m256d z56 = _mm256_fmadd_pd(_mm256_set1_pd(0.76604444311897779), z10, z54);
        const __m256d z57 = _mm256_fnmadd_pd(_ZW6_s, _mm256_permute_pd(z15, 0x5), z55);
        const __m256d z21 = _mm256_add_pd(z0, z9);
        const __m256d z29 = _mm256_fnmadd_pd(_mm256_set1_pd(0.49999999999999978), z11, z27);
        const __m256d z30 = _mm256_fmadd_pd(_ZW7_s, _mm256_permute_pd(z17, 0x5), z28);
        const __m256d z39 = _mm256_fnmadd_pd(_mm256_set1_pd(0.50000000000000044), z11, z37);
        const __m256d z40 = _mm256_fnmadd_pd(_ZW8_s, _mm256_permute_pd(z17, 0x5), z38);
        const __m256d z48 = _mm256_fnmadd_pd(_ZW8_s, _mm256_permute_pd(z15, 0x5), z46);
        const __m256d z49 = _mm256_add_pd(z47, z11);
        const __m256d z58 = _mm256_fnmadd_pd(_mm256_set1_pd(0.49999999999999978), z11, z56);
        const __m256d z59 = _mm256_fmadd_pd(_ZW7_s, _mm256_permute_pd(z17, 0x5), z57);
        const __m256d z22 = _mm256_add_pd(z21, z10);
        const __m256d z31 = _mm256_fnmadd_pd(_mm256_set1_pd(0.93969262078590832), z12, z29);
        const __m256d z32 = _mm256_fmadd_pd(_ZW5_s, _mm256_permute_pd(z19, 0x5), z30);
        const __m256d z41 = _mm256_fmadd_pd(_mm256_set1_pd(0.76604444311897779), z12, z39);
        const __m256d z42 = _mm256_fnmadd_pd(_ZW6_s, _mm256_permute_pd(z19, 0x5), z40);
        const __m256d z50 = _mm256_fnmadd_pd(_mm256_set1_pd(0.49999999999999978), z12, z49);
        const __m256d z51 = _mm256_fmadd_pd(_ZW7_s, _mm256_permute_pd(z19, 0x5), z48);
        const __m256d z60 = _mm256_fmadd_pd(_mm256_set1_pd(0.17364817766692997), z12, z58);
        const __m256d z61 = _mm256_fnmadd_pd(_ZW9_s, _mm256_permute_pd(z19, 0x5), z59);
        const __m256d z23 = _mm256_add_pd(z22, z11);
        const __m256d z24 = _mm256_add_pd(z23, z12);
        const __m256d z33 = _mm256_sub_pd(z31, z32);
        const __m256d z71 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[56]), z33, _mm256_mul_pd(_mm256_loadu_pd(&twp[60]), _mm256_permute_pd(z33, 0x5)));
        const __m256d z34 = _mm256_add_pd(z31, z32);
        const __m256d z64 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[0]), z34, _mm256_mul_pd(_mm256_loadu_pd(&twp[4]), _mm256_permute_pd(z34, 0x5)));
        const __m256d z43 = _mm256_sub_pd(z41, z42);
        const __m256d z70 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[48]), z43, _mm256_mul_pd(_mm256_loadu_pd(&twp[52]), _mm256_permute_pd(z43, 0x5)));
        const __m256d z44 = _mm256_add_pd(z41, z42);
        const __m256d z65 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[8]), z44, _mm256_mul_pd(_mm256_loadu_pd(&twp[12]), _mm256_permute_pd(z44, 0x5)));
        const __m256d z52 = _mm256_sub_pd(z50, z51);
        const __m256d z69 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[40]), z52, _mm256_mul_pd(_mm256_loadu_pd(&twp[44]), _mm256_permute_pd(z52, 0x5)));
        const __m256d z53 = _mm256_add_pd(z50, z51);
        const __m256d z66 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[16]), z53, _mm256_mul_pd(_mm256_loadu_pd(&twp[20]), _mm256_permute_pd(z53, 0x5)));
        const __m256d z62 = _mm256_sub_pd(z60, z61);
        const __m256d z68 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[32]), z62, _mm256_mul_pd(_mm256_loadu_pd(&twp[36]), _mm256_permute_pd(z62, 0x5)));
        const __m256d z63 = _mm256_add_pd(z60, z61);
        const __m256d z67 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[24]), z63, _mm256_mul_pd(_mm256_loadu_pd(&twp[28]), _mm256_permute_pd(z63, 0x5)));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)0*OGs)], _mm256_castpd256_pd128(z24));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)0*OGs)], _mm256_extractf128_pd(z24, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)1*OGs)], _mm256_castpd256_pd128(z64));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)1*OGs)], _mm256_extractf128_pd(z64, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)2*OGs)], _mm256_castpd256_pd128(z65));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)2*OGs)], _mm256_extractf128_pd(z65, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)3*OGs)], _mm256_castpd256_pd128(z66));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)3*OGs)], _mm256_extractf128_pd(z66, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)4*OGs)], _mm256_castpd256_pd128(z67));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)4*OGs)], _mm256_extractf128_pd(z67, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)5*OGs)], _mm256_castpd256_pd128(z68));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)5*OGs)], _mm256_extractf128_pd(z68, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)6*OGs)], _mm256_castpd256_pd128(z69));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)6*OGs)], _mm256_extractf128_pd(z69, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)7*OGs)], _mm256_castpd256_pd128(z70));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)7*OGs)], _mm256_extractf128_pd(z70, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)8*OGs)], _mm256_castpd256_pd128(z71));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)8*OGs)], _mm256_extractf128_pd(z71, 1));
    }
    /* odd-count tail: same DAG at VEX-128, one complex per iteration */
    for (; k < count; ++k) {
        const double *twp = tw_re + (k / 2) * (size_t)64;
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m128d z1 = _mm_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m128d z2 = _mm_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m128d z3 = _mm_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m128d z4 = _mm_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m128d z5 = _mm_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m128d z6 = _mm_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m128d z7 = _mm_loadu_pd(&zin[2*((size_t)7*Ls + k)]);
        const __m128d z8 = _mm_loadu_pd(&zin[2*((size_t)8*Ls + k)]);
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
        const __m128d z46 = _mm_mul_pd(_ZW13_c, z14);
        const __m128d z27 = _mm_fmadd_pd(_mm_set1_pd(0.17364817766693041), z10, z25);
        const __m128d z28 = _mm_fmadd_pd(_ZW14_s, _mm_permute_pd(z15, 0x1), z26);
        const __m128d z37 = _mm_fnmadd_pd(_mm_set1_pd(0.93969262078590832), z10, z35);
        const __m128d z38 = _mm_fmadd_pd(_ZW15_s, _mm_permute_pd(z15, 0x1), z36);
        const __m128d z47 = _mm_fnmadd_pd(_mm_set1_pd(0.50000000000000044), z10, z45);
        const __m128d z56 = _mm_fmadd_pd(_mm_set1_pd(0.76604444311897779), z10, z54);
        const __m128d z57 = _mm_fnmadd_pd(_ZW16_s, _mm_permute_pd(z15, 0x1), z55);
        const __m128d z21 = _mm_add_pd(z0, z9);
        const __m128d z29 = _mm_fnmadd_pd(_mm_set1_pd(0.49999999999999978), z11, z27);
        const __m128d z30 = _mm_fmadd_pd(_ZW17_s, _mm_permute_pd(z17, 0x1), z28);
        const __m128d z39 = _mm_fnmadd_pd(_mm_set1_pd(0.50000000000000044), z11, z37);
        const __m128d z40 = _mm_fnmadd_pd(_ZW18_s, _mm_permute_pd(z17, 0x1), z38);
        const __m128d z48 = _mm_fnmadd_pd(_ZW18_s, _mm_permute_pd(z15, 0x1), z46);
        const __m128d z49 = _mm_add_pd(z47, z11);
        const __m128d z58 = _mm_fnmadd_pd(_mm_set1_pd(0.49999999999999978), z11, z56);
        const __m128d z59 = _mm_fmadd_pd(_ZW17_s, _mm_permute_pd(z17, 0x1), z57);
        const __m128d z22 = _mm_add_pd(z21, z10);
        const __m128d z31 = _mm_fnmadd_pd(_mm_set1_pd(0.93969262078590832), z12, z29);
        const __m128d z32 = _mm_fmadd_pd(_ZW15_s, _mm_permute_pd(z19, 0x1), z30);
        const __m128d z41 = _mm_fmadd_pd(_mm_set1_pd(0.76604444311897779), z12, z39);
        const __m128d z42 = _mm_fnmadd_pd(_ZW16_s, _mm_permute_pd(z19, 0x1), z40);
        const __m128d z50 = _mm_fnmadd_pd(_mm_set1_pd(0.49999999999999978), z12, z49);
        const __m128d z51 = _mm_fmadd_pd(_ZW17_s, _mm_permute_pd(z19, 0x1), z48);
        const __m128d z60 = _mm_fmadd_pd(_mm_set1_pd(0.17364817766692997), z12, z58);
        const __m128d z61 = _mm_fnmadd_pd(_ZW19_s, _mm_permute_pd(z19, 0x1), z59);
        const __m128d z23 = _mm_add_pd(z22, z11);
        const __m128d z24 = _mm_add_pd(z23, z12);
        const __m128d z33 = _mm_sub_pd(z31, z32);
        const __m128d z71 = _mm_fmadd_pd(_mm_loadu_pd(&twp[56]), z33, _mm_mul_pd(_mm_loadu_pd(&twp[60]), _mm_permute_pd(z33, 0x1)));
        const __m128d z34 = _mm_add_pd(z31, z32);
        const __m128d z64 = _mm_fmadd_pd(_mm_loadu_pd(&twp[0]), z34, _mm_mul_pd(_mm_loadu_pd(&twp[4]), _mm_permute_pd(z34, 0x1)));
        const __m128d z43 = _mm_sub_pd(z41, z42);
        const __m128d z70 = _mm_fmadd_pd(_mm_loadu_pd(&twp[48]), z43, _mm_mul_pd(_mm_loadu_pd(&twp[52]), _mm_permute_pd(z43, 0x1)));
        const __m128d z44 = _mm_add_pd(z41, z42);
        const __m128d z65 = _mm_fmadd_pd(_mm_loadu_pd(&twp[8]), z44, _mm_mul_pd(_mm_loadu_pd(&twp[12]), _mm_permute_pd(z44, 0x1)));
        const __m128d z52 = _mm_sub_pd(z50, z51);
        const __m128d z69 = _mm_fmadd_pd(_mm_loadu_pd(&twp[40]), z52, _mm_mul_pd(_mm_loadu_pd(&twp[44]), _mm_permute_pd(z52, 0x1)));
        const __m128d z53 = _mm_add_pd(z50, z51);
        const __m128d z66 = _mm_fmadd_pd(_mm_loadu_pd(&twp[16]), z53, _mm_mul_pd(_mm_loadu_pd(&twp[20]), _mm_permute_pd(z53, 0x1)));
        const __m128d z62 = _mm_sub_pd(z60, z61);
        const __m128d z68 = _mm_fmadd_pd(_mm_loadu_pd(&twp[32]), z62, _mm_mul_pd(_mm_loadu_pd(&twp[36]), _mm_permute_pd(z62, 0x1)));
        const __m128d z63 = _mm_add_pd(z60, z61);
        const __m128d z67 = _mm_fmadd_pd(_mm_loadu_pd(&twp[24]), z63, _mm_mul_pd(_mm_loadu_pd(&twp[28]), _mm_permute_pd(z63, 0x1)));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)0*OGs)], z24);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)1*OGs)], z64);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)2*OGs)], z65);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)3*OGs)], z66);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)4*OGs)], z67);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)5*OGs)], z68);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)6*OGs)], z69);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)7*OGs)], z70);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)8*OGs)], z71);
    }
}
