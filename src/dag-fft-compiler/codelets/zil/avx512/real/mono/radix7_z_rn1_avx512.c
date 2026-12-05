/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix7_z_rn1_fwd_avx512 - the whole forward transform of 7 real points.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns k: the forward DFT of the 7 real values zin[l*Ls + k], l = 0..6
 *   (real numbers, so no factor 2 in the address). The outputs 0..3 are stored, output p at
 *   zout[2*(p*OLs + k)]: the half of the spectrum that a real input does not repeat. No twiddle
 *   table. With count = 1 the kernel is one whole real transform.
 *   Any count of at least 1. The main loop takes 4 columns for each iteration; what it leaves:
 *   one column at a time in 128-bit vectors.
 *
 * Figures, one iteration of the main loop: 4 columns
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             30: 9 add/sub, 0 mul, 18 fused multiply-add, 3 sign flips
 *   shuffles               10
 *   loads / stores         7 / 4
 *   values alive at once   11 at most, in the order written
 *   stack, GCC 16.2 -O3    2 stores, 2 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 7 --cil-rn1 --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m512d _M_IM = { 0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0 };  /* negate im lanes: x*(-i) */
static const __m128d _M_IM_n = { 0.0, -0.0 };  /* tail twin */

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix7_z_rn1_fwd_avx512(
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
        const __m512d z0 = _mm512_maskz_permutexvar_pd(0x55, _mm512_setr_epi64(0, 0, 1, 1, 2, 2, 3, 3), _mm512_castpd256_pd512(_mm256_loadu_pd(&zin[(size_t)0*Ls + k])));
        const __m512d z1 = _mm512_maskz_permutexvar_pd(0x55, _mm512_setr_epi64(0, 0, 1, 1, 2, 2, 3, 3), _mm512_castpd256_pd512(_mm256_loadu_pd(&zin[(size_t)1*Ls + k])));
        const __m512d z2 = _mm512_maskz_permutexvar_pd(0x55, _mm512_setr_epi64(0, 0, 1, 1, 2, 2, 3, 3), _mm512_castpd256_pd512(_mm256_loadu_pd(&zin[(size_t)2*Ls + k])));
        const __m512d z3 = _mm512_maskz_permutexvar_pd(0x55, _mm512_setr_epi64(0, 0, 1, 1, 2, 2, 3, 3), _mm512_castpd256_pd512(_mm256_loadu_pd(&zin[(size_t)3*Ls + k])));
        const __m512d z4 = _mm512_maskz_permutexvar_pd(0x55, _mm512_setr_epi64(0, 0, 1, 1, 2, 2, 3, 3), _mm512_castpd256_pd512(_mm256_loadu_pd(&zin[(size_t)4*Ls + k])));
        const __m512d z5 = _mm512_maskz_permutexvar_pd(0x55, _mm512_setr_epi64(0, 0, 1, 1, 2, 2, 3, 3), _mm512_castpd256_pd512(_mm256_loadu_pd(&zin[(size_t)5*Ls + k])));
        const __m512d z6 = _mm512_maskz_permutexvar_pd(0x55, _mm512_setr_epi64(0, 0, 1, 1, 2, 2, 3, 3), _mm512_castpd256_pd512(_mm256_loadu_pd(&zin[(size_t)6*Ls + k])));
        const __m512d z14 = _mm512_sub_pd(z3, z4);
        const __m512d z15 = _mm512_xor_pd(_mm512_permute_pd(z14, 0x55), _M_IM);
        const __m512d z9 = _mm512_add_pd(z3, z4);
        const __m512d z12 = _mm512_sub_pd(z2, z5);
        const __m512d z8 = _mm512_add_pd(z2, z5);
        const __m512d z13 = _mm512_xor_pd(_mm512_permute_pd(z12, 0x55), _M_IM);
        const __m512d z7 = _mm512_add_pd(z1, z6);
        const __m512d z10 = _mm512_sub_pd(z1, z6);
        const __m512d z11 = _mm512_xor_pd(_mm512_permute_pd(z10, 0x55), _M_IM);
        const __m512d z19 = _mm512_fmadd_pd(_mm512_set1_pd(0.62348980185873359), z7, z0);
        const __m512d z26 = _mm512_fnmadd_pd(_mm512_set1_pd(0.22252093395631434), z7, z0);
        const __m512d z33 = _mm512_fnmadd_pd(_mm512_set1_pd(0.90096886790241903), z7, z0);
        const __m512d z16 = _mm512_add_pd(z0, z7);
        const __m512d z20 = _mm512_fnmadd_pd(_mm512_set1_pd(0.22252093395631434), z8, z19);
        const __m512d z22 = _mm512_fmadd_pd(_mm512_set1_pd(0.80193773580483829), z11, z13);
        const __m512d z27 = _mm512_fnmadd_pd(_mm512_set1_pd(0.90096886790241915), z8, z26);
        const __m512d z29 = _mm512_fnmadd_pd(_mm512_set1_pd(0.44504186791262867), z13, z11);
        const __m512d z34 = _mm512_fmadd_pd(_mm512_set1_pd(0.62348980185873337), z8, z33);
        const __m512d z36 = _mm512_fmadd_pd(_mm512_set1_pd(0.4450418679126289), z11, z15);
        const __m512d z17 = _mm512_add_pd(z16, z8);
        const __m512d z18 = _mm512_add_pd(z17, z9);
        const __m512d z21 = _mm512_fnmadd_pd(_mm512_set1_pd(0.90096886790241903), z9, z20);
        const __m512d z23 = _mm512_fmadd_pd(_mm512_set1_pd(0.4450418679126289), z15, z22);
        const __m512d z25 = _mm512_fmadd_pd(_mm512_set1_pd(0.97492791218182362), z23, z21);
        const __m512d z28 = _mm512_fmadd_pd(_mm512_set1_pd(0.62348980185873337), z9, z27);
        const __m512d z30 = _mm512_fnmadd_pd(_mm512_set1_pd(0.8019377358048384), z15, z29);
        const __m512d z32 = _mm512_fmadd_pd(_mm512_set1_pd(0.97492791218182362), z30, z28);
        const __m512d z35 = _mm512_fnmadd_pd(_mm512_set1_pd(0.22252093395631434), z9, z34);
        const __m512d z37 = _mm512_fnmadd_pd(_mm512_set1_pd(0.8019377358048384), z13, z36);
        const __m512d z39 = _mm512_fmadd_pd(_mm512_set1_pd(0.97492791218182362), z37, z35);
        _mm512_storeu_pd(&zout[2*((size_t)0*OLs + k)], z18);
        _mm512_storeu_pd(&zout[2*((size_t)1*OLs + k)], z25);
        _mm512_storeu_pd(&zout[2*((size_t)2*OLs + k)], z32);
        _mm512_storeu_pd(&zout[2*((size_t)3*OLs + k)], z39);
    }
    /* odd-count tail: same DAG at VEX-128, one complex per iteration */
    for (; k < count; ++k) {
        const __m128d z0 = _mm_load_sd(&zin[(size_t)0*Ls + k]);
        const __m128d z1 = _mm_load_sd(&zin[(size_t)1*Ls + k]);
        const __m128d z2 = _mm_load_sd(&zin[(size_t)2*Ls + k]);
        const __m128d z3 = _mm_load_sd(&zin[(size_t)3*Ls + k]);
        const __m128d z4 = _mm_load_sd(&zin[(size_t)4*Ls + k]);
        const __m128d z5 = _mm_load_sd(&zin[(size_t)5*Ls + k]);
        const __m128d z6 = _mm_load_sd(&zin[(size_t)6*Ls + k]);
        const __m128d z14 = _mm_sub_pd(z3, z4);
        const __m128d z15 = _mm_xor_pd(_mm_permute_pd(z14, 0x1), _M_IM_n);
        const __m128d z9 = _mm_add_pd(z3, z4);
        const __m128d z12 = _mm_sub_pd(z2, z5);
        const __m128d z8 = _mm_add_pd(z2, z5);
        const __m128d z13 = _mm_xor_pd(_mm_permute_pd(z12, 0x1), _M_IM_n);
        const __m128d z7 = _mm_add_pd(z1, z6);
        const __m128d z10 = _mm_sub_pd(z1, z6);
        const __m128d z11 = _mm_xor_pd(_mm_permute_pd(z10, 0x1), _M_IM_n);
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
        const __m128d z25 = _mm_fmadd_pd(_mm_set1_pd(0.97492791218182362), z23, z21);
        const __m128d z28 = _mm_fmadd_pd(_mm_set1_pd(0.62348980185873337), z9, z27);
        const __m128d z30 = _mm_fnmadd_pd(_mm_set1_pd(0.8019377358048384), z15, z29);
        const __m128d z32 = _mm_fmadd_pd(_mm_set1_pd(0.97492791218182362), z30, z28);
        const __m128d z35 = _mm_fnmadd_pd(_mm_set1_pd(0.22252093395631434), z9, z34);
        const __m128d z37 = _mm_fnmadd_pd(_mm_set1_pd(0.8019377358048384), z13, z36);
        const __m128d z39 = _mm_fmadd_pd(_mm_set1_pd(0.97492791218182362), z37, z35);
        _mm_storeu_pd(&zout[2*((size_t)0*OLs + k)], z18);
        _mm_storeu_pd(&zout[2*((size_t)1*OLs + k)], z25);
        _mm_storeu_pd(&zout[2*((size_t)2*OLs + k)], z32);
        _mm_storeu_pd(&zout[2*((size_t)3*OLs + k)], z39);
    }
}
