/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix5_z_t2tg_bwd_avx2 - a 5-point backward DFT with twiddles, stored transposed with its
 * outputs a stride apart.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns k: the backward DFT of the 5 legs zin[2*(l*Ls + k)] is taken, and
 *   then output p, for p = 1..4, is multiplied by its twiddle. Output p of column k goes to
 *   zout[2*(k*OLs + p*OGs)]. The outputs of one column stand OGs apart: this is a middle stage of
 *   a backward chain, and the next stage reads its legs at that stride. The backward DFT is not
 *   normalized.
 *   tw_re is a stream of twiddle records, one set for each group of 2 columns: for each leg 1..4
 *   one record of 8 values, the cosines of the columns, each twice, and then their sines with
 *   alternating sign, [c c ..][-s +s ..]. A set is 32 values, and the kernel reads the set of its
 *   group of columns. A twiddle costs one fused multiply-add and one swap of the real and the
 *   imaginary parts. The caller passes the conjugated table: the conjugation is in the table, not
 *   in the kernel. tw_im is not used.
 *   Any count of at least 1. The main loop takes 2 columns for each iteration; what it leaves:
 *   one column at a time in 128-bit vectors.
 *
 * Figures, one iteration of the main loop: 2 columns
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             26: 6 add/sub, 4 mul, 14 fused multiply-add, 2 sign flips
 *   shuffles               11
 *   loads / stores         13 / 10
 *   values alive at once   8 at most, in the order written
 *   stack, GCC 16.2 -O3    14 stores, 7 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 5 --cil-t2 --cil-turnst-gs --cil-bwd --isa avx2 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m256d _M_RE = { -0.0, 0.0, -0.0, 0.0 };  /* negate re lanes: x*(+i) */
static const __m128d _M_RE_n = { -0.0, 0.0 };  /* tail twin */

__attribute__((target("avx2,fma")))
void radix5_z_t2tg_bwd_avx2(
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
        const double *twp = tw_re + (k / 2) * (size_t)32;
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m256d z2 = _mm256_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m256d z3 = _mm256_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m256d z4 = _mm256_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m256d z9 = _mm256_sub_pd(z2, z3);
        const __m256d z6 = _mm256_add_pd(z2, z3);
        const __m256d z10 = _mm256_xor_pd(_mm256_permute_pd(z9, 0x5), _M_RE);
        const __m256d z5 = _mm256_add_pd(z1, z4);
        const __m256d z7 = _mm256_sub_pd(z1, z4);
        const __m256d z8 = _mm256_xor_pd(_mm256_permute_pd(z7, 0x5), _M_RE);
        const __m256d z13 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494745), z5, z0);
        const __m256d z18 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494734), z5, z0);
        const __m256d z14 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494734), z6, z13);
        const __m256d z15 = _mm256_fmadd_pd(_mm256_set1_pd(0.61803398874989501), z10, z8);
        const __m256d z19 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494723), z6, z18);
        const __m256d z20 = _mm256_fnmadd_pd(_mm256_set1_pd(0.6180339887498949), z8, z10);
        const __m256d z11 = _mm256_add_pd(z0, z5);
        const __m256d z12 = _mm256_add_pd(z11, z6);
        const __m256d z16 = _mm256_fnmadd_pd(_mm256_set1_pd(0.95105651629515353), z15, z14);
        const __m256d z26 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[24]), z16, _mm256_mul_pd(_mm256_loadu_pd(&twp[28]), _mm256_permute_pd(z16, 0x5)));
        const __m256d z17 = _mm256_fmadd_pd(_mm256_set1_pd(0.95105651629515353), z15, z14);
        const __m256d z23 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[0]), z17, _mm256_mul_pd(_mm256_loadu_pd(&twp[4]), _mm256_permute_pd(z17, 0x5)));
        const __m256d z21 = _mm256_fmadd_pd(_mm256_set1_pd(0.95105651629515364), z20, z19);
        const __m256d z25 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[16]), z21, _mm256_mul_pd(_mm256_loadu_pd(&twp[20]), _mm256_permute_pd(z21, 0x5)));
        const __m256d z22 = _mm256_fnmadd_pd(_mm256_set1_pd(0.95105651629515364), z20, z19);
        const __m256d z24 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[8]), z22, _mm256_mul_pd(_mm256_loadu_pd(&twp[12]), _mm256_permute_pd(z22, 0x5)));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)0*OGs)], _mm256_castpd256_pd128(z12));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)0*OGs)], _mm256_extractf128_pd(z12, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)1*OGs)], _mm256_castpd256_pd128(z23));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)1*OGs)], _mm256_extractf128_pd(z23, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)2*OGs)], _mm256_castpd256_pd128(z24));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)2*OGs)], _mm256_extractf128_pd(z24, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)3*OGs)], _mm256_castpd256_pd128(z25));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)3*OGs)], _mm256_extractf128_pd(z25, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)4*OGs)], _mm256_castpd256_pd128(z26));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + (size_t)4*OGs)], _mm256_extractf128_pd(z26, 1));
    }
    /* odd-count tail: same DAG at VEX-128, one complex per iteration */
    for (; k < count; ++k) {
        const double *twp = tw_re + (k / 2) * (size_t)32;
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m128d z1 = _mm_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m128d z2 = _mm_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m128d z3 = _mm_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m128d z4 = _mm_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m128d z9 = _mm_sub_pd(z2, z3);
        const __m128d z6 = _mm_add_pd(z2, z3);
        const __m128d z10 = _mm_xor_pd(_mm_permute_pd(z9, 0x1), _M_RE_n);
        const __m128d z5 = _mm_add_pd(z1, z4);
        const __m128d z7 = _mm_sub_pd(z1, z4);
        const __m128d z8 = _mm_xor_pd(_mm_permute_pd(z7, 0x1), _M_RE_n);
        const __m128d z13 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494745), z5, z0);
        const __m128d z18 = _mm_fnmadd_pd(_mm_set1_pd(0.80901699437494734), z5, z0);
        const __m128d z14 = _mm_fnmadd_pd(_mm_set1_pd(0.80901699437494734), z6, z13);
        const __m128d z15 = _mm_fmadd_pd(_mm_set1_pd(0.61803398874989501), z10, z8);
        const __m128d z19 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494723), z6, z18);
        const __m128d z20 = _mm_fnmadd_pd(_mm_set1_pd(0.6180339887498949), z8, z10);
        const __m128d z11 = _mm_add_pd(z0, z5);
        const __m128d z12 = _mm_add_pd(z11, z6);
        const __m128d z16 = _mm_fnmadd_pd(_mm_set1_pd(0.95105651629515353), z15, z14);
        const __m128d z26 = _mm_fmadd_pd(_mm_loadu_pd(&twp[24]), z16, _mm_mul_pd(_mm_loadu_pd(&twp[28]), _mm_permute_pd(z16, 0x1)));
        const __m128d z17 = _mm_fmadd_pd(_mm_set1_pd(0.95105651629515353), z15, z14);
        const __m128d z23 = _mm_fmadd_pd(_mm_loadu_pd(&twp[0]), z17, _mm_mul_pd(_mm_loadu_pd(&twp[4]), _mm_permute_pd(z17, 0x1)));
        const __m128d z21 = _mm_fmadd_pd(_mm_set1_pd(0.95105651629515364), z20, z19);
        const __m128d z25 = _mm_fmadd_pd(_mm_loadu_pd(&twp[16]), z21, _mm_mul_pd(_mm_loadu_pd(&twp[20]), _mm_permute_pd(z21, 0x1)));
        const __m128d z22 = _mm_fnmadd_pd(_mm_set1_pd(0.95105651629515364), z20, z19);
        const __m128d z24 = _mm_fmadd_pd(_mm_loadu_pd(&twp[8]), z22, _mm_mul_pd(_mm_loadu_pd(&twp[12]), _mm_permute_pd(z22, 0x1)));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)0*OGs)], z12);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)1*OGs)], z23);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)2*OGs)], z24);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)3*OGs)], z25);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + (size_t)4*OGs)], z26);
    }
}
