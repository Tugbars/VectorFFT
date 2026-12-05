/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix5_z_rn1_bwd_avx2 - the whole backward transform to 5 real points.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns k: the backward DFT that gives 5 real values. Its input is the
 *   half spectrum, bin p at zin[2*(p*Ls + k)] for p = 0..2; a bin above 2 is the conjugate of its
 *   mirror. The real output l goes to zout[l*OLs + k], l = 0..4. Not normalized. No twiddle
 *   table. With count = 1 the kernel is one whole real transform.
 *   Any count of at least 1. The main loop takes 2 columns for each iteration; what it leaves:
 *   one column at a time in 128-bit vectors.
 *
 * Figures, one iteration of the main loop: 2 columns
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             20: 6 add/sub, 0 mul, 10 fused multiply-add, 4 sign flips
 *   shuffles               7
 *   loads / stores         5 / 10
 *   values alive at once   8 at most, in the order written
 *   stack, GCC 16.2 -O3    7 stores, 7 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 5 --cil-rn1 --cil-bwd --isa avx2 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m256d _M_RE = { -0.0, 0.0, -0.0, 0.0 };  /* negate re lanes: x*(+i) */
static const __m128d _M_RE_n = { -0.0, 0.0 };  /* tail twin */

__attribute__((target("avx2,fma")))
void radix5_z_rn1_bwd_avx2(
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
        const __m256d z3 = _mm256_xor_pd(_mm256_loadu_pd(&zin[2*((size_t)2*Ls + k)]), _mm256_setr_pd(0.0, -0.0, 0.0, -0.0));
        const __m256d z4 = _mm256_xor_pd(_mm256_loadu_pd(&zin[2*((size_t)1*Ls + k)]), _mm256_setr_pd(0.0, -0.0, 0.0, -0.0));
        const __m256d z9 = _mm256_sub_pd(z2, z3);
        const __m256d z6 = _mm256_add_pd(z2, z3);
        const __m256d z10 = _mm256_xor_pd(_mm256_permute_pd(z9, 0x5), _M_RE);
        const __m256d z5 = _mm256_add_pd(z1, z4);
        const __m256d z7 = _mm256_sub_pd(z1, z4);
        const __m256d z8 = _mm256_xor_pd(_mm256_permute_pd(z7, 0x5), _M_RE);
        const __m256d z13 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494745), z5, z0);
        const __m256d z18 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494734), z5, z0);
        const __m256d z11 = _mm256_add_pd(z0, z5);
        const __m256d z12 = _mm256_add_pd(z11, z6);
        const __m256d z14 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494734), z6, z13);
        const __m256d z15 = _mm256_fmadd_pd(_mm256_set1_pd(0.61803398874989501), z10, z8);
        const __m256d z16 = _mm256_fnmadd_pd(_mm256_set1_pd(0.95105651629515353), z15, z14);
        const __m256d z17 = _mm256_fmadd_pd(_mm256_set1_pd(0.95105651629515353), z15, z14);
        const __m256d z19 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494723), z6, z18);
        const __m256d z20 = _mm256_fnmadd_pd(_mm256_set1_pd(0.6180339887498949), z8, z10);
        const __m256d z21 = _mm256_fmadd_pd(_mm256_set1_pd(0.95105651629515364), z20, z19);
        const __m256d z22 = _mm256_fnmadd_pd(_mm256_set1_pd(0.95105651629515364), z20, z19);
        _mm_store_sd(&zout[(size_t)0*OLs + k], _mm256_castpd256_pd128(z12)); _mm_store_sd(&zout[(size_t)0*OLs + k + 1], _mm256_extractf128_pd(z12, 1));
        _mm_store_sd(&zout[(size_t)1*OLs + k], _mm256_castpd256_pd128(z17)); _mm_store_sd(&zout[(size_t)1*OLs + k + 1], _mm256_extractf128_pd(z17, 1));
        _mm_store_sd(&zout[(size_t)2*OLs + k], _mm256_castpd256_pd128(z22)); _mm_store_sd(&zout[(size_t)2*OLs + k + 1], _mm256_extractf128_pd(z22, 1));
        _mm_store_sd(&zout[(size_t)3*OLs + k], _mm256_castpd256_pd128(z21)); _mm_store_sd(&zout[(size_t)3*OLs + k + 1], _mm256_extractf128_pd(z21, 1));
        _mm_store_sd(&zout[(size_t)4*OLs + k], _mm256_castpd256_pd128(z16)); _mm_store_sd(&zout[(size_t)4*OLs + k + 1], _mm256_extractf128_pd(z16, 1));
    }
    /* odd-count tail: same DAG at VEX-128, one complex per iteration */
    for (; k < count; ++k) {
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m128d z1 = _mm_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m128d z2 = _mm_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m128d z3 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)2*Ls + k)]), _mm_setr_pd(0.0, -0.0));
        const __m128d z4 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)1*Ls + k)]), _mm_setr_pd(0.0, -0.0));
        const __m128d z9 = _mm_sub_pd(z2, z3);
        const __m128d z6 = _mm_add_pd(z2, z3);
        const __m128d z10 = _mm_xor_pd(_mm_permute_pd(z9, 0x1), _M_RE_n);
        const __m128d z5 = _mm_add_pd(z1, z4);
        const __m128d z7 = _mm_sub_pd(z1, z4);
        const __m128d z8 = _mm_xor_pd(_mm_permute_pd(z7, 0x1), _M_RE_n);
        const __m128d z13 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494745), z5, z0);
        const __m128d z18 = _mm_fnmadd_pd(_mm_set1_pd(0.80901699437494734), z5, z0);
        const __m128d z11 = _mm_add_pd(z0, z5);
        const __m128d z12 = _mm_add_pd(z11, z6);
        const __m128d z14 = _mm_fnmadd_pd(_mm_set1_pd(0.80901699437494734), z6, z13);
        const __m128d z15 = _mm_fmadd_pd(_mm_set1_pd(0.61803398874989501), z10, z8);
        const __m128d z16 = _mm_fnmadd_pd(_mm_set1_pd(0.95105651629515353), z15, z14);
        const __m128d z17 = _mm_fmadd_pd(_mm_set1_pd(0.95105651629515353), z15, z14);
        const __m128d z19 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494723), z6, z18);
        const __m128d z20 = _mm_fnmadd_pd(_mm_set1_pd(0.6180339887498949), z8, z10);
        const __m128d z21 = _mm_fmadd_pd(_mm_set1_pd(0.95105651629515364), z20, z19);
        const __m128d z22 = _mm_fnmadd_pd(_mm_set1_pd(0.95105651629515364), z20, z19);
        _mm_store_sd(&zout[(size_t)0*OLs + k], z12);
        _mm_store_sd(&zout[(size_t)1*OLs + k], z17);
        _mm_store_sd(&zout[(size_t)2*OLs + k], z22);
        _mm_store_sd(&zout[(size_t)3*OLs + k], z21);
        _mm_store_sd(&zout[(size_t)4*OLs + k], z16);
    }
}
