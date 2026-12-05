/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix8_z_t2tg_bwd_avx2 - an 8-point backward DFT with twiddles, stored transposed with its
 * outputs a stride apart.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns k: the backward DFT of the 8 legs zin[2*(l*Ls + k)] is taken, and
 *   then output p, for p = 1..7, is multiplied by its twiddle. Output p of column k goes to
 *   zout[2*(k*OLs + p*OGs)]. The outputs of one column stand OGs apart: this is a middle stage of
 *   a backward chain, and the next stage reads its legs at that stride. The backward DFT is not
 *   normalized.
 *   tw_re is a stream of twiddle records, one set for each group of 2 columns: for each leg 1..7
 *   one record of 8 values, the cosines of the columns, each twice, and then their sines with
 *   alternating sign, [c c ..][-s +s ..]. A set is 56 values, and the kernel reads the set of its
 *   group of columns. A twiddle costs one fused multiply-add and one swap of the real and the
 *   imaginary parts. The caller passes the conjugated table: the conjugation is in the table, not
 *   in the kernel. tw_im is not used.
 *   Any count of at least 1. The main loop takes 2 columns for each iteration; what it leaves:
 *   one column at a time in 128-bit vectors.
 *
 * Figures, one iteration of the main loop: 2 columns
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             41: 15 add/sub, 7 mul, 18 fused multiply-add, 1 sign flip
 *   shuffles               23
 *   loads / stores         22 / 16
 *   values alive at once   10 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 8 --cil-t2 --cil-turnst-gs --cil-bwd --isa avx2 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m256d _M_RE = { -0.0, 0.0, -0.0, 0.0 };  /* negate re lanes: x*(+i) */
static const __m128d _M_RE_n = { -0.0, 0.0 };  /* tail twin */
static const __m256d _ZW0_c = { 1, 1, 1, 1 };
static const __m256d _ZW0_s = { -1, 1, -1, 1 };
static const __m128d _ZW1_c = { 1, 1 };
static const __m128d _ZW1_s = { -1, 1 };

__attribute__((target("avx2,fma")))
void radix8_z_t2tg_bwd_avx2(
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
        const double *twp = tw_re + (k / 2) * (size_t)56;
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m256d z2 = _mm256_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m256d z3 = _mm256_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m256d z4 = _mm256_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m256d z5 = _mm256_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m256d z6 = _mm256_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m256d z7 = _mm256_loadu_pd(&zin[2*((size_t)7*Ls + k)]);
        const __m256d z8 = _mm256_sub_pd(z0, z4);
        const __m256d z9 = _mm256_add_pd(z0, z4);
        const __m256d z17 = _mm256_sub_pd(z1, z5);
        const __m256d z18 = _mm256_add_pd(z1, z5);
        const __m256d z10 = _mm256_sub_pd(z2, z6);
        const __m256d z11 = _mm256_add_pd(z2, z6);
        const __m256d z12 = _mm256_sub_pd(z9, z11);
        const __m256d z13 = _mm256_add_pd(z9, z11);
        const __m256d z15 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z10, 0x5), z8);
        const __m256d z16 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z10, 0x5), z8);
        const __m256d z19 = _mm256_sub_pd(z3, z7);
        const __m256d z20 = _mm256_add_pd(z3, z7);
        const __m256d z24 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z19, 0x5), z17);
        const __m256d z25 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z19, 0x5), z17);
        const __m256d z21 = _mm256_sub_pd(z18, z20);
        const __m256d z35 = _mm256_xor_pd(_mm256_permute_pd(z24, 0x5), _M_RE);
        const __m256d z22 = _mm256_add_pd(z18, z20);
        const __m256d z27 = _mm256_add_pd(z13, z22);
        const __m256d z29 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z25, 0x5), z25);
        const __m256d z36 = _mm256_sub_pd(z35, z24);
        const __m256d z26 = _mm256_sub_pd(z13, z22);
        const __m256d z42 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[24]), z26, _mm256_mul_pd(_mm256_loadu_pd(&twp[28]), _mm256_permute_pd(z26, 0x5)));
        const __m256d z30 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z29, z16);
        const __m256d z43 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[32]), z30, _mm256_mul_pd(_mm256_loadu_pd(&twp[36]), _mm256_permute_pd(z30, 0x5)));
        const __m256d z31 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z29, z16);
        const __m256d z39 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[0]), z31, _mm256_mul_pd(_mm256_loadu_pd(&twp[4]), _mm256_permute_pd(z31, 0x5)));
        const __m256d z33 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z21, 0x5), z12);
        const __m256d z44 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[40]), z33, _mm256_mul_pd(_mm256_loadu_pd(&twp[44]), _mm256_permute_pd(z33, 0x5)));
        const __m256d z34 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z21, 0x5), z12);
        const __m256d z40 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[8]), z34, _mm256_mul_pd(_mm256_loadu_pd(&twp[12]), _mm256_permute_pd(z34, 0x5)));
        const __m256d z37 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z36, z15);
        const __m256d z45 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[48]), z37, _mm256_mul_pd(_mm256_loadu_pd(&twp[52]), _mm256_permute_pd(z37, 0x5)));
        const __m256d z38 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z36, z15);
        const __m256d z41 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[16]), z38, _mm256_mul_pd(_mm256_loadu_pd(&twp[20]), _mm256_permute_pd(z38, 0x5)));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)0*OGs)], _mm256_castpd256_pd128(z27));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)0*OGs)], _mm256_extractf128_pd(z27, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)1*OGs)], _mm256_castpd256_pd128(z39));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)1*OGs)], _mm256_extractf128_pd(z39, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)2*OGs)], _mm256_castpd256_pd128(z40));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)2*OGs)], _mm256_extractf128_pd(z40, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)3*OGs)], _mm256_castpd256_pd128(z41));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)3*OGs)], _mm256_extractf128_pd(z41, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)4*OGs)], _mm256_castpd256_pd128(z42));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)4*OGs)], _mm256_extractf128_pd(z42, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)5*OGs)], _mm256_castpd256_pd128(z43));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)5*OGs)], _mm256_extractf128_pd(z43, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)6*OGs)], _mm256_castpd256_pd128(z44));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)6*OGs)], _mm256_extractf128_pd(z44, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)7*OGs)], _mm256_castpd256_pd128(z45));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)7*OGs)], _mm256_extractf128_pd(z45, 1));
    }
    /* odd-count tail: same DAG at VEX-128, one complex per iteration */
    for (; k < count; ++k) {
        const double *twp = tw_re + (k / 2) * (size_t)56;
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m128d z1 = _mm_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m128d z2 = _mm_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m128d z3 = _mm_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m128d z4 = _mm_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m128d z5 = _mm_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m128d z6 = _mm_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m128d z7 = _mm_loadu_pd(&zin[2*((size_t)7*Ls + k)]);
        const __m128d z8 = _mm_sub_pd(z0, z4);
        const __m128d z9 = _mm_add_pd(z0, z4);
        const __m128d z17 = _mm_sub_pd(z1, z5);
        const __m128d z18 = _mm_add_pd(z1, z5);
        const __m128d z10 = _mm_sub_pd(z2, z6);
        const __m128d z11 = _mm_add_pd(z2, z6);
        const __m128d z12 = _mm_sub_pd(z9, z11);
        const __m128d z13 = _mm_add_pd(z9, z11);
        const __m128d z15 = _mm_fnmadd_pd(_ZW1_s, _mm_permute_pd(z10, 0x1), z8);
        const __m128d z16 = _mm_fmadd_pd(_ZW1_s, _mm_permute_pd(z10, 0x1), z8);
        const __m128d z19 = _mm_sub_pd(z3, z7);
        const __m128d z20 = _mm_add_pd(z3, z7);
        const __m128d z24 = _mm_fnmadd_pd(_ZW1_s, _mm_permute_pd(z19, 0x1), z17);
        const __m128d z25 = _mm_fmadd_pd(_ZW1_s, _mm_permute_pd(z19, 0x1), z17);
        const __m128d z21 = _mm_sub_pd(z18, z20);
        const __m128d z35 = _mm_xor_pd(_mm_permute_pd(z24, 0x1), _M_RE_n);
        const __m128d z22 = _mm_add_pd(z18, z20);
        const __m128d z27 = _mm_add_pd(z13, z22);
        const __m128d z29 = _mm_fmadd_pd(_ZW1_s, _mm_permute_pd(z25, 0x1), z25);
        const __m128d z36 = _mm_sub_pd(z35, z24);
        const __m128d z26 = _mm_sub_pd(z13, z22);
        const __m128d z42 = _mm_fmadd_pd(_mm_loadu_pd(&twp[24]), z26, _mm_mul_pd(_mm_loadu_pd(&twp[28]), _mm_permute_pd(z26, 0x1)));
        const __m128d z30 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z29, z16);
        const __m128d z43 = _mm_fmadd_pd(_mm_loadu_pd(&twp[32]), z30, _mm_mul_pd(_mm_loadu_pd(&twp[36]), _mm_permute_pd(z30, 0x1)));
        const __m128d z31 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z29, z16);
        const __m128d z39 = _mm_fmadd_pd(_mm_loadu_pd(&twp[0]), z31, _mm_mul_pd(_mm_loadu_pd(&twp[4]), _mm_permute_pd(z31, 0x1)));
        const __m128d z33 = _mm_fnmadd_pd(_ZW1_s, _mm_permute_pd(z21, 0x1), z12);
        const __m128d z44 = _mm_fmadd_pd(_mm_loadu_pd(&twp[40]), z33, _mm_mul_pd(_mm_loadu_pd(&twp[44]), _mm_permute_pd(z33, 0x1)));
        const __m128d z34 = _mm_fmadd_pd(_ZW1_s, _mm_permute_pd(z21, 0x1), z12);
        const __m128d z40 = _mm_fmadd_pd(_mm_loadu_pd(&twp[8]), z34, _mm_mul_pd(_mm_loadu_pd(&twp[12]), _mm_permute_pd(z34, 0x1)));
        const __m128d z37 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z36, z15);
        const __m128d z45 = _mm_fmadd_pd(_mm_loadu_pd(&twp[48]), z37, _mm_mul_pd(_mm_loadu_pd(&twp[52]), _mm_permute_pd(z37, 0x1)));
        const __m128d z38 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z36, z15);
        const __m128d z41 = _mm_fmadd_pd(_mm_loadu_pd(&twp[16]), z38, _mm_mul_pd(_mm_loadu_pd(&twp[20]), _mm_permute_pd(z38, 0x1)));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)0*OGs)], z27);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)1*OGs)], z39);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)2*OGs)], z40);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)3*OGs)], z41);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)4*OGs)], z42);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)5*OGs)], z43);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)6*OGs)], z44);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)7*OGs)], z45);
    }
}
