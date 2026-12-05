/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix7_z_n1t_bwd_avx2 - a 7-point backward DFT on interleaved complex data, stored transposed.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns k: the backward DFT of the 7 values zin[2*(l*Ls + k)], l = 0..6.
 *   Output p of column k goes to zout[2*(k*OLs + p)]. The outputs of one column are adjacent, so
 *   the next pass reads whole columns and no pass transposes. The backward DFT is not normalized.
 *   No twiddle table: tw_re and tw_im are not used.
 *   Any count of at least 1. The main loop takes 2 columns for each iteration; what it leaves:
 *   one column at a time in 128-bit vectors.
 *
 * Figures, one iteration of the main loop: 2 columns
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             33: 9 add/sub, 0 mul, 21 fused multiply-add, 3 sign flips
 *   shuffles               10
 *   loads / stores         7 / 8
 *   values alive at once   11 at most, in the order written
 *   stack, GCC 16.2 -O3    11 stores, 8 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 7 --cil-n1t --cil-bwd --isa avx2 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m256d _M_RE = { -0.0, 0.0, -0.0, 0.0 };  /* negate re lanes: x*(+i) */
static const __m128d _M_RE_n = { -0.0, 0.0 };  /* tail twin */

__attribute__((target("avx2,fma")))
void radix7_z_n1t_bwd_avx2(
    const double * __restrict__ zin,
    const double * __restrict__ zin_unused,
    double       * __restrict__ zout,
    double       * __restrict__ zout_unused,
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
        const __m256d z14 = _mm256_sub_pd(z3, z4);
        const __m256d z15 = _mm256_xor_pd(_mm256_permute_pd(z14, 0x5), _M_RE);
        const __m256d z9 = _mm256_add_pd(z3, z4);
        const __m256d z12 = _mm256_sub_pd(z2, z5);
        const __m256d z8 = _mm256_add_pd(z2, z5);
        const __m256d z13 = _mm256_xor_pd(_mm256_permute_pd(z12, 0x5), _M_RE);
        const __m256d z7 = _mm256_add_pd(z1, z6);
        const __m256d z10 = _mm256_sub_pd(z1, z6);
        const __m256d z11 = _mm256_xor_pd(_mm256_permute_pd(z10, 0x5), _M_RE);
        const __m256d z19 = _mm256_fmadd_pd(_mm256_set1_pd(0.62348980185873359), z7, z0);
        const __m256d z26 = _mm256_fnmadd_pd(_mm256_set1_pd(0.22252093395631434), z7, z0);
        const __m256d z33 = _mm256_fnmadd_pd(_mm256_set1_pd(0.90096886790241903), z7, z0);
        const __m256d z16 = _mm256_add_pd(z0, z7);
        const __m256d z20 = _mm256_fnmadd_pd(_mm256_set1_pd(0.22252093395631434), z8, z19);
        const __m256d z22 = _mm256_fmadd_pd(_mm256_set1_pd(0.80193773580483829), z11, z13);
        const __m256d z27 = _mm256_fnmadd_pd(_mm256_set1_pd(0.90096886790241915), z8, z26);
        const __m256d z29 = _mm256_fnmadd_pd(_mm256_set1_pd(0.44504186791262867), z13, z11);
        const __m256d z34 = _mm256_fmadd_pd(_mm256_set1_pd(0.62348980185873337), z8, z33);
        const __m256d z36 = _mm256_fmadd_pd(_mm256_set1_pd(0.4450418679126289), z11, z15);
        const __m256d z17 = _mm256_add_pd(z16, z8);
        const __m256d z18 = _mm256_add_pd(z17, z9);
        const __m256d z21 = _mm256_fnmadd_pd(_mm256_set1_pd(0.90096886790241903), z9, z20);
        const __m256d z23 = _mm256_fmadd_pd(_mm256_set1_pd(0.4450418679126289), z15, z22);
        const __m256d z24 = _mm256_fnmadd_pd(_mm256_set1_pd(0.97492791218182362), z23, z21);
        const __m256d z25 = _mm256_fmadd_pd(_mm256_set1_pd(0.97492791218182362), z23, z21);
        const __m256d z28 = _mm256_fmadd_pd(_mm256_set1_pd(0.62348980185873337), z9, z27);
        const __m256d z30 = _mm256_fnmadd_pd(_mm256_set1_pd(0.8019377358048384), z15, z29);
        const __m256d z31 = _mm256_fnmadd_pd(_mm256_set1_pd(0.97492791218182362), z30, z28);
        const __m256d z32 = _mm256_fmadd_pd(_mm256_set1_pd(0.97492791218182362), z30, z28);
        const __m256d z35 = _mm256_fnmadd_pd(_mm256_set1_pd(0.22252093395631434), z9, z34);
        const __m256d z37 = _mm256_fnmadd_pd(_mm256_set1_pd(0.8019377358048384), z13, z36);
        const __m256d z38 = _mm256_fnmadd_pd(_mm256_set1_pd(0.97492791218182362), z37, z35);
        const __m256d z39 = _mm256_fmadd_pd(_mm256_set1_pd(0.97492791218182362), z37, z35);
        _mm256_storeu_pd(&zout[2*((size_t)k*OLs + 0)], _mm256_permute2f128_pd(z18, z25, 0x20));
        _mm256_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 0)], _mm256_permute2f128_pd(z18, z25, 0x31));
        _mm256_storeu_pd(&zout[2*((size_t)k*OLs + 2)], _mm256_permute2f128_pd(z32, z39, 0x20));
        _mm256_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 2)], _mm256_permute2f128_pd(z32, z39, 0x31));
        _mm256_storeu_pd(&zout[2*((size_t)k*OLs + 4)], _mm256_permute2f128_pd(z38, z31, 0x20));
        _mm256_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 4)], _mm256_permute2f128_pd(z38, z31, 0x31));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 6)], _mm256_castpd256_pd128(z24));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 6)], _mm256_extractf128_pd(z24, 1));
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
        const __m128d z16 = _mm_add_pd(z0, z7);
        const __m128d z20 = _mm_fnmadd_pd(_mm_set1_pd(0.22252093395631434), z8, z19);
        const __m128d z22 = _mm_fmadd_pd(_mm_set1_pd(0.80193773580483829), z11, z13);
        const __m128d z27 = _mm_fnmadd_pd(_mm_set1_pd(0.90096886790241915), z8, z26);
        const __m128d z29 = _mm_fnmadd_pd(_mm_set1_pd(0.44504186791262867), z13, z11);
        const __m128d z34 = _mm_fmadd_pd(_mm_set1_pd(0.62348980185873337), z8, z33);
        const __m128d z36 = _mm_fmadd_pd(_mm_set1_pd(0.4450418679126289), z11, z15);
        const __m128d z17 = _mm_add_pd(z16, z8);
        const __m128d z18 = _mm_add_pd(z17, z9);
        const __m128d z21 = _mm_fnmadd_pd(_mm_set1_pd(0.90096886790241903), z9, z20);
        const __m128d z23 = _mm_fmadd_pd(_mm_set1_pd(0.4450418679126289), z15, z22);
        const __m128d z24 = _mm_fnmadd_pd(_mm_set1_pd(0.97492791218182362), z23, z21);
        const __m128d z25 = _mm_fmadd_pd(_mm_set1_pd(0.97492791218182362), z23, z21);
        const __m128d z28 = _mm_fmadd_pd(_mm_set1_pd(0.62348980185873337), z9, z27);
        const __m128d z30 = _mm_fnmadd_pd(_mm_set1_pd(0.8019377358048384), z15, z29);
        const __m128d z31 = _mm_fnmadd_pd(_mm_set1_pd(0.97492791218182362), z30, z28);
        const __m128d z32 = _mm_fmadd_pd(_mm_set1_pd(0.97492791218182362), z30, z28);
        const __m128d z35 = _mm_fnmadd_pd(_mm_set1_pd(0.22252093395631434), z9, z34);
        const __m128d z37 = _mm_fnmadd_pd(_mm_set1_pd(0.8019377358048384), z13, z36);
        const __m128d z38 = _mm_fnmadd_pd(_mm_set1_pd(0.97492791218182362), z37, z35);
        const __m128d z39 = _mm_fmadd_pd(_mm_set1_pd(0.97492791218182362), z37, z35);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 0)], z18);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 1)], z25);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 2)], z32);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 3)], z39);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 4)], z38);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 5)], z31);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 6)], z24);
    }
}
