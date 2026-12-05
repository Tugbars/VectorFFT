/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix7_z_t2tg_bwd_avx512 - a 7-point backward DFT with twiddles, stored transposed with its
 * outputs a stride apart.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns k: the backward DFT of the 7 legs zin[2*(l*Ls + k)] is taken, and
 *   then output p, for p = 1..6, is multiplied by its twiddle. Output p of column k goes to
 *   zout[2*(k*OLs + p*OGs)]. The outputs of one column stand OGs apart: this is a middle stage of
 *   a backward chain, and the next stage reads its legs at that stride. The backward DFT is not
 *   normalized.
 *   tw_re is a stream of twiddle records, one set for each group of 4 columns: for each leg 1..6
 *   one record of 16 values, the cosines of the columns, each twice, and then their sines with
 *   alternating sign, [c c ..][-s +s ..]. A set is 96 values, and the kernel reads the set of its
 *   group of columns. A twiddle costs one fused multiply-add and one swap of the real and the
 *   imaginary parts. The caller passes the conjugated table: the conjugation is in the table, not
 *   in the kernel. tw_im is not used.
 *   Any count of at least 1. The main loop takes 4 columns for each iteration; what it leaves:
 *   one column at a time in 128-bit vectors.
 *
 * Figures, one iteration of the main loop: 4 columns
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             45: 9 add/sub, 6 mul, 27 fused multiply-add, 3 sign flips
 *   shuffles               30
 *   loads / stores         19 / 28
 *   values alive at once   12 at most, in the order written
 *   stack, GCC 16.2 -O3    1 store, 1 read (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 7 --cil-t2 --cil-turnst-gs --cil-bwd --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m512d _M_RE = { -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0 };  /* negate re lanes: x*(+i) */
static const __m128d _M_RE_n = { -0.0, 0.0 };  /* tail twin */

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix7_z_t2tg_bwd_avx512(
    const double * __restrict__ zin,
    const double * __restrict__ zin_unused,
    double       * __restrict__ zout,
    double       * __restrict__ zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im; (void)Gs;
    size_t k = 0;
    for (; k + 4 <= count; k += 4) {
        const double *twp = tw_re + (k / 4) * (size_t)96;
        const __m512d z0 = _mm512_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m512d z1 = _mm512_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m512d z2 = _mm512_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m512d z3 = _mm512_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m512d z4 = _mm512_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m512d z5 = _mm512_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m512d z6 = _mm512_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m512d z14 = _mm512_sub_pd(z3, z4);
        const __m512d z15 = _mm512_xor_pd(_mm512_permute_pd(z14, 0x55), _M_RE);
        const __m512d z9 = _mm512_add_pd(z3, z4);
        const __m512d z12 = _mm512_sub_pd(z2, z5);
        const __m512d z8 = _mm512_add_pd(z2, z5);
        const __m512d z13 = _mm512_xor_pd(_mm512_permute_pd(z12, 0x55), _M_RE);
        const __m512d z7 = _mm512_add_pd(z1, z6);
        const __m512d z10 = _mm512_sub_pd(z1, z6);
        const __m512d z11 = _mm512_xor_pd(_mm512_permute_pd(z10, 0x55), _M_RE);
        const __m512d z19 = _mm512_fmadd_pd(_mm512_set1_pd(0.62348980185873359), z7, z0);
        const __m512d z26 = _mm512_fnmadd_pd(_mm512_set1_pd(0.22252093395631434), z7, z0);
        const __m512d z33 = _mm512_fnmadd_pd(_mm512_set1_pd(0.90096886790241903), z7, z0);
        const __m512d z20 = _mm512_fnmadd_pd(_mm512_set1_pd(0.22252093395631434), z8, z19);
        const __m512d z22 = _mm512_fmadd_pd(_mm512_set1_pd(0.80193773580483829), z11, z13);
        const __m512d z27 = _mm512_fnmadd_pd(_mm512_set1_pd(0.90096886790241915), z8, z26);
        const __m512d z29 = _mm512_fnmadd_pd(_mm512_set1_pd(0.44504186791262867), z13, z11);
        const __m512d z34 = _mm512_fmadd_pd(_mm512_set1_pd(0.62348980185873337), z8, z33);
        const __m512d z36 = _mm512_fmadd_pd(_mm512_set1_pd(0.4450418679126289), z11, z15);
        const __m512d z16 = _mm512_add_pd(z0, z7);
        const __m512d z21 = _mm512_fnmadd_pd(_mm512_set1_pd(0.90096886790241903), z9, z20);
        const __m512d z23 = _mm512_fmadd_pd(_mm512_set1_pd(0.4450418679126289), z15, z22);
        const __m512d z28 = _mm512_fmadd_pd(_mm512_set1_pd(0.62348980185873337), z9, z27);
        const __m512d z30 = _mm512_fnmadd_pd(_mm512_set1_pd(0.8019377358048384), z15, z29);
        const __m512d z35 = _mm512_fnmadd_pd(_mm512_set1_pd(0.22252093395631434), z9, z34);
        const __m512d z37 = _mm512_fnmadd_pd(_mm512_set1_pd(0.8019377358048384), z13, z36);
        const __m512d z17 = _mm512_add_pd(z16, z8);
        const __m512d z18 = _mm512_add_pd(z17, z9);
        const __m512d z24 = _mm512_fnmadd_pd(_mm512_set1_pd(0.97492791218182362), z23, z21);
        const __m512d z45 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[80]), z24, _mm512_mul_pd(_mm512_loadu_pd(&twp[88]), _mm512_permute_pd(z24, 0x55)));
        const __m512d z25 = _mm512_fmadd_pd(_mm512_set1_pd(0.97492791218182362), z23, z21);
        const __m512d z40 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[0]), z25, _mm512_mul_pd(_mm512_loadu_pd(&twp[8]), _mm512_permute_pd(z25, 0x55)));
        const __m512d z31 = _mm512_fnmadd_pd(_mm512_set1_pd(0.97492791218182362), z30, z28);
        const __m512d z44 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[64]), z31, _mm512_mul_pd(_mm512_loadu_pd(&twp[72]), _mm512_permute_pd(z31, 0x55)));
        const __m512d z32 = _mm512_fmadd_pd(_mm512_set1_pd(0.97492791218182362), z30, z28);
        const __m512d z41 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[16]), z32, _mm512_mul_pd(_mm512_loadu_pd(&twp[24]), _mm512_permute_pd(z32, 0x55)));
        const __m512d z38 = _mm512_fnmadd_pd(_mm512_set1_pd(0.97492791218182362), z37, z35);
        const __m512d z43 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[48]), z38, _mm512_mul_pd(_mm512_loadu_pd(&twp[56]), _mm512_permute_pd(z38, 0x55)));
        const __m512d z39 = _mm512_fmadd_pd(_mm512_set1_pd(0.97492791218182362), z37, z35);
        const __m512d z42 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[32]), z39, _mm512_mul_pd(_mm512_loadu_pd(&twp[40]), _mm512_permute_pd(z39, 0x55)));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)0*OGs)], _mm512_castpd512_pd128(z18));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)0*OGs)], _mm512_extractf64x2_pd(z18, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + (size_t)0*OGs)], _mm512_extractf64x2_pd(z18, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + (size_t)0*OGs)], _mm512_extractf64x2_pd(z18, 3));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)1*OGs)], _mm512_castpd512_pd128(z40));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)1*OGs)], _mm512_extractf64x2_pd(z40, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + (size_t)1*OGs)], _mm512_extractf64x2_pd(z40, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + (size_t)1*OGs)], _mm512_extractf64x2_pd(z40, 3));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)2*OGs)], _mm512_castpd512_pd128(z41));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)2*OGs)], _mm512_extractf64x2_pd(z41, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + (size_t)2*OGs)], _mm512_extractf64x2_pd(z41, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + (size_t)2*OGs)], _mm512_extractf64x2_pd(z41, 3));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)3*OGs)], _mm512_castpd512_pd128(z42));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)3*OGs)], _mm512_extractf64x2_pd(z42, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + (size_t)3*OGs)], _mm512_extractf64x2_pd(z42, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + (size_t)3*OGs)], _mm512_extractf64x2_pd(z42, 3));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)4*OGs)], _mm512_castpd512_pd128(z43));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)4*OGs)], _mm512_extractf64x2_pd(z43, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + (size_t)4*OGs)], _mm512_extractf64x2_pd(z43, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + (size_t)4*OGs)], _mm512_extractf64x2_pd(z43, 3));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)5*OGs)], _mm512_castpd512_pd128(z44));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)5*OGs)], _mm512_extractf64x2_pd(z44, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + (size_t)5*OGs)], _mm512_extractf64x2_pd(z44, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + (size_t)5*OGs)], _mm512_extractf64x2_pd(z44, 3));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)6*OGs)], _mm512_castpd512_pd128(z45));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)6*OGs)], _mm512_extractf64x2_pd(z45, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + (size_t)6*OGs)], _mm512_extractf64x2_pd(z45, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + (size_t)6*OGs)], _mm512_extractf64x2_pd(z45, 3));
    }
    /* odd-count tail: same DAG at VEX-128, one complex per iteration */
    for (; k < count; ++k) {
        const double *twp = tw_re + (k / 4) * (size_t)96 + 2 * (k % 4);
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m128d z1 = _mm_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m128d z2 = _mm_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m128d z3 = _mm_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m128d z4 = _mm_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m128d z5 = _mm_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m128d z6 = _mm_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m128d z14 = _mm_sub_pd(z3, z4);
        const __m128d z15 = _mm_xor_pd(_mm_permute_pd(z14, 0x1), _M_RE_n);
        const __m128d z9 = _mm_add_pd(z3, z4);
        const __m128d z12 = _mm_sub_pd(z2, z5);
        const __m128d z8 = _mm_add_pd(z2, z5);
        const __m128d z13 = _mm_xor_pd(_mm_permute_pd(z12, 0x1), _M_RE_n);
        const __m128d z7 = _mm_add_pd(z1, z6);
        const __m128d z10 = _mm_sub_pd(z1, z6);
        const __m128d z11 = _mm_xor_pd(_mm_permute_pd(z10, 0x1), _M_RE_n);
        const __m128d z19 = _mm_fmadd_pd(_mm_set1_pd(0.62348980185873359), z7, z0);
        const __m128d z26 = _mm_fnmadd_pd(_mm_set1_pd(0.22252093395631434), z7, z0);
        const __m128d z33 = _mm_fnmadd_pd(_mm_set1_pd(0.90096886790241903), z7, z0);
        const __m128d z20 = _mm_fnmadd_pd(_mm_set1_pd(0.22252093395631434), z8, z19);
        const __m128d z22 = _mm_fmadd_pd(_mm_set1_pd(0.80193773580483829), z11, z13);
        const __m128d z27 = _mm_fnmadd_pd(_mm_set1_pd(0.90096886790241915), z8, z26);
        const __m128d z29 = _mm_fnmadd_pd(_mm_set1_pd(0.44504186791262867), z13, z11);
        const __m128d z34 = _mm_fmadd_pd(_mm_set1_pd(0.62348980185873337), z8, z33);
        const __m128d z36 = _mm_fmadd_pd(_mm_set1_pd(0.4450418679126289), z11, z15);
        const __m128d z16 = _mm_add_pd(z0, z7);
        const __m128d z21 = _mm_fnmadd_pd(_mm_set1_pd(0.90096886790241903), z9, z20);
        const __m128d z23 = _mm_fmadd_pd(_mm_set1_pd(0.4450418679126289), z15, z22);
        const __m128d z28 = _mm_fmadd_pd(_mm_set1_pd(0.62348980185873337), z9, z27);
        const __m128d z30 = _mm_fnmadd_pd(_mm_set1_pd(0.8019377358048384), z15, z29);
        const __m128d z35 = _mm_fnmadd_pd(_mm_set1_pd(0.22252093395631434), z9, z34);
        const __m128d z37 = _mm_fnmadd_pd(_mm_set1_pd(0.8019377358048384), z13, z36);
        const __m128d z17 = _mm_add_pd(z16, z8);
        const __m128d z18 = _mm_add_pd(z17, z9);
        const __m128d z24 = _mm_fnmadd_pd(_mm_set1_pd(0.97492791218182362), z23, z21);
        const __m128d z45 = _mm_fmadd_pd(_mm_loadu_pd(&twp[80]), z24, _mm_mul_pd(_mm_loadu_pd(&twp[88]), _mm_permute_pd(z24, 0x1)));
        const __m128d z25 = _mm_fmadd_pd(_mm_set1_pd(0.97492791218182362), z23, z21);
        const __m128d z40 = _mm_fmadd_pd(_mm_loadu_pd(&twp[0]), z25, _mm_mul_pd(_mm_loadu_pd(&twp[8]), _mm_permute_pd(z25, 0x1)));
        const __m128d z31 = _mm_fnmadd_pd(_mm_set1_pd(0.97492791218182362), z30, z28);
        const __m128d z44 = _mm_fmadd_pd(_mm_loadu_pd(&twp[64]), z31, _mm_mul_pd(_mm_loadu_pd(&twp[72]), _mm_permute_pd(z31, 0x1)));
        const __m128d z32 = _mm_fmadd_pd(_mm_set1_pd(0.97492791218182362), z30, z28);
        const __m128d z41 = _mm_fmadd_pd(_mm_loadu_pd(&twp[16]), z32, _mm_mul_pd(_mm_loadu_pd(&twp[24]), _mm_permute_pd(z32, 0x1)));
        const __m128d z38 = _mm_fnmadd_pd(_mm_set1_pd(0.97492791218182362), z37, z35);
        const __m128d z43 = _mm_fmadd_pd(_mm_loadu_pd(&twp[48]), z38, _mm_mul_pd(_mm_loadu_pd(&twp[56]), _mm_permute_pd(z38, 0x1)));
        const __m128d z39 = _mm_fmadd_pd(_mm_set1_pd(0.97492791218182362), z37, z35);
        const __m128d z42 = _mm_fmadd_pd(_mm_loadu_pd(&twp[32]), z39, _mm_mul_pd(_mm_loadu_pd(&twp[40]), _mm_permute_pd(z39, 0x1)));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)0*OGs)], z18);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)1*OGs)], z40);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)2*OGs)], z41);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)3*OGs)], z42);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)4*OGs)], z43);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)5*OGs)], z44);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)6*OGs)], z45);
    }
}
