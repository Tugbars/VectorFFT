/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix5_z_t2cs_fwd_avx2 - a 5-point forward DFT with twiddles, on columns that stand a stride
 * apart.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns k: leg l, for l = 1..4, is multiplied by its twiddle, and then
 *   the forward DFT of the 5 legs zin[2*(l*Ls + k*Gs)] is taken. Output p of column k goes to
 *   zout[2*(p*OLs + k*OGs)]. A column is one block of a stage of the flat chain: the columns
 *   stand Gs apart in the input and OGs apart in the output. zout may be zin: an iteration loads
 *   all its inputs before it stores.
 *   tw_re is a stream of twiddle records, one set for each group of 2 columns: for each leg 1..4
 *   one record of 8 values, the cosines of the columns, each twice, and then their sines with
 *   alternating sign, [c c ..][-s +s ..]. A set is 32 values, and the kernel reads the set of its
 *   group of columns. A twiddle costs one fused multiply-add and one swap of the real and the
 *   imaginary parts. tw_im is not used.
 *   Any count of at least 1. The main loop takes 2 columns for each iteration; what it leaves:
 *   one column at a time in 128-bit vectors.
 *
 * Figures, one iteration of the main loop: 2 columns
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             26: 6 add/sub, 4 mul, 14 fused multiply-add, 2 sign flips
 *   shuffles               6
 *   loads / stores         13 / 5
 *   values alive at once   8 at most, in the order written
 *   stack, GCC 16.2 -O3    14 stores, 14 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 5 --cil-t2cs --isa avx2 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m256d _M_IM = { 0.0, -0.0, 0.0, -0.0 };  /* negate im lanes: x*(-i) */
static const __m128d _M_IM_n = { 0.0, -0.0 };  /* tail twin */

__attribute__((target("avx2,fma")))
void radix5_z_t2cs_fwd_avx2(
    const double *            zin,
    const double *            zin_unused,
    double       *            zout,
    double       *            zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im; (void)Gs; (void)OGs;
    size_t k = 0;
    for (; k + 2 <= count; k += 2) {
        const double *twp = tw_re + (k / 2) * (size_t)32;
        const __m256d z0 = _mm256_loadu2_m128d(&zin[2*((size_t)0*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)0*Ls + (size_t)k*Gs)]);
        const __m256d z1 = _mm256_loadu2_m128d(&zin[2*((size_t)1*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)1*Ls + (size_t)k*Gs)]);
        const __m256d z3 = _mm256_loadu2_m128d(&zin[2*((size_t)2*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)2*Ls + (size_t)k*Gs)]);
        const __m256d z5 = _mm256_loadu2_m128d(&zin[2*((size_t)3*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)3*Ls + (size_t)k*Gs)]);
        const __m256d z7 = _mm256_loadu2_m128d(&zin[2*((size_t)4*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)4*Ls + (size_t)k*Gs)]);
        const __m256d z2 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[0]), z1, _mm256_mul_pd(_mm256_loadu_pd(&twp[4]), _mm256_permute_pd(z1, 0x5)));
        const __m256d z4 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[8]), z3, _mm256_mul_pd(_mm256_loadu_pd(&twp[12]), _mm256_permute_pd(z3, 0x5)));
        const __m256d z6 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[16]), z5, _mm256_mul_pd(_mm256_loadu_pd(&twp[20]), _mm256_permute_pd(z5, 0x5)));
        const __m256d z13 = _mm256_sub_pd(z4, z6);
        const __m256d z10 = _mm256_add_pd(z4, z6);
        const __m256d z14 = _mm256_xor_pd(_mm256_permute_pd(z13, 0x5), _M_IM);
        const __m256d z8 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[24]), z7, _mm256_mul_pd(_mm256_loadu_pd(&twp[28]), _mm256_permute_pd(z7, 0x5)));
        const __m256d z9 = _mm256_add_pd(z2, z8);
        const __m256d z11 = _mm256_sub_pd(z2, z8);
        const __m256d z12 = _mm256_xor_pd(_mm256_permute_pd(z11, 0x5), _M_IM);
        const __m256d z17 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494745), z9, z0);
        const __m256d z22 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494734), z9, z0);
        const __m256d z15 = _mm256_add_pd(z0, z9);
        const __m256d z16 = _mm256_add_pd(z15, z10);
        const __m256d z18 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494734), z10, z17);
        const __m256d z19 = _mm256_fmadd_pd(_mm256_set1_pd(0.61803398874989501), z14, z12);
        const __m256d z20 = _mm256_fnmadd_pd(_mm256_set1_pd(0.95105651629515353), z19, z18);
        const __m256d z21 = _mm256_fmadd_pd(_mm256_set1_pd(0.95105651629515353), z19, z18);
        const __m256d z23 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494723), z10, z22);
        const __m256d z24 = _mm256_fnmadd_pd(_mm256_set1_pd(0.6180339887498949), z12, z14);
        const __m256d z25 = _mm256_fmadd_pd(_mm256_set1_pd(0.95105651629515364), z24, z23);
        const __m256d z26 = _mm256_fnmadd_pd(_mm256_set1_pd(0.95105651629515364), z24, z23);
        _mm256_storeu2_m128d(&zout[2*((size_t)0*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)0*OLs + (size_t)k*OGs)], z16);
        _mm256_storeu2_m128d(&zout[2*((size_t)1*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)1*OLs + (size_t)k*OGs)], z21);
        _mm256_storeu2_m128d(&zout[2*((size_t)2*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)2*OLs + (size_t)k*OGs)], z26);
        _mm256_storeu2_m128d(&zout[2*((size_t)3*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)3*OLs + (size_t)k*OGs)], z25);
        _mm256_storeu2_m128d(&zout[2*((size_t)4*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)4*OLs + (size_t)k*OGs)], z20);
    }
    /* odd-count tail: same DAG at VEX-128, one complex per iteration */
    for (; k < count; ++k) {
        const double *twp = tw_re + (k / 2) * (size_t)32;
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)0*Ls + (size_t)k*Gs)]);
        const __m128d z1 = _mm_loadu_pd(&zin[2*((size_t)1*Ls + (size_t)k*Gs)]);
        const __m128d z3 = _mm_loadu_pd(&zin[2*((size_t)2*Ls + (size_t)k*Gs)]);
        const __m128d z5 = _mm_loadu_pd(&zin[2*((size_t)3*Ls + (size_t)k*Gs)]);
        const __m128d z7 = _mm_loadu_pd(&zin[2*((size_t)4*Ls + (size_t)k*Gs)]);
        const __m128d z2 = _mm_fmadd_pd(_mm_loadu_pd(&twp[0]), z1, _mm_mul_pd(_mm_loadu_pd(&twp[4]), _mm_permute_pd(z1, 0x1)));
        const __m128d z4 = _mm_fmadd_pd(_mm_loadu_pd(&twp[8]), z3, _mm_mul_pd(_mm_loadu_pd(&twp[12]), _mm_permute_pd(z3, 0x1)));
        const __m128d z6 = _mm_fmadd_pd(_mm_loadu_pd(&twp[16]), z5, _mm_mul_pd(_mm_loadu_pd(&twp[20]), _mm_permute_pd(z5, 0x1)));
        const __m128d z13 = _mm_sub_pd(z4, z6);
        const __m128d z10 = _mm_add_pd(z4, z6);
        const __m128d z14 = _mm_xor_pd(_mm_permute_pd(z13, 0x1), _M_IM_n);
        const __m128d z8 = _mm_fmadd_pd(_mm_loadu_pd(&twp[24]), z7, _mm_mul_pd(_mm_loadu_pd(&twp[28]), _mm_permute_pd(z7, 0x1)));
        const __m128d z9 = _mm_add_pd(z2, z8);
        const __m128d z11 = _mm_sub_pd(z2, z8);
        const __m128d z12 = _mm_xor_pd(_mm_permute_pd(z11, 0x1), _M_IM_n);
        const __m128d z17 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494745), z9, z0);
        const __m128d z22 = _mm_fnmadd_pd(_mm_set1_pd(0.80901699437494734), z9, z0);
        const __m128d z15 = _mm_add_pd(z0, z9);
        const __m128d z16 = _mm_add_pd(z15, z10);
        const __m128d z18 = _mm_fnmadd_pd(_mm_set1_pd(0.80901699437494734), z10, z17);
        const __m128d z19 = _mm_fmadd_pd(_mm_set1_pd(0.61803398874989501), z14, z12);
        const __m128d z20 = _mm_fnmadd_pd(_mm_set1_pd(0.95105651629515353), z19, z18);
        const __m128d z21 = _mm_fmadd_pd(_mm_set1_pd(0.95105651629515353), z19, z18);
        const __m128d z23 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494723), z10, z22);
        const __m128d z24 = _mm_fnmadd_pd(_mm_set1_pd(0.6180339887498949), z12, z14);
        const __m128d z25 = _mm_fmadd_pd(_mm_set1_pd(0.95105651629515364), z24, z23);
        const __m128d z26 = _mm_fnmadd_pd(_mm_set1_pd(0.95105651629515364), z24, z23);
        _mm_storeu_pd(&zout[2*((size_t)0*OLs + (size_t)k*OGs)], z16);
        _mm_storeu_pd(&zout[2*((size_t)1*OLs + (size_t)k*OGs)], z21);
        _mm_storeu_pd(&zout[2*((size_t)2*OLs + (size_t)k*OGs)], z26);
        _mm_storeu_pd(&zout[2*((size_t)3*OLs + (size_t)k*OGs)], z25);
        _mm_storeu_pd(&zout[2*((size_t)4*OLs + (size_t)k*OGs)], z20);
    }
}
