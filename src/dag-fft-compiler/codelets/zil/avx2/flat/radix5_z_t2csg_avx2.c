/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix5_z_t2csg_fwd_avx2 - a 5-point forward DFT with twiddles that the kernel generates, on
 * columns that stand a stride apart.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns k: leg l, for l = 1..4, is multiplied by its twiddle, and then
 *   the forward DFT of the 5 legs zin[2*(l*Ls + k*Gs)] is taken. Output p of column k goes to
 *   zout[2*(p*OLs + k*OGs)]. A column is one block of a stage of the flat chain: the columns
 *   stand Gs apart in the input and OGs apart in the output. zout may be zin: an iteration loads
 *   all its inputs before it stores.
 *   The twiddles are generated from two tables. tw_re, for the stage: for each group of 2
 *   columns, one record for each base twiddle of the radix (2 of them), with the step of the
 *   twiddle from column to column raised to the base. tw_im, for the call: the twiddle of the
 *   first column raised to each base. The kernel forms a base twiddle as the product of the two,
 *   and the twiddles of the other legs from the bases. A record is 8 values: the cosines of the
 *   columns, each twice, then their sines with alternating sign.
 *   Any count of at least 1. The main loop takes 2 columns for each iteration; what it leaves:
 *   one column at a time in 128-bit vectors.
 *
 * Figures, one iteration of the main loop: 2 columns
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             42: 6 add/sub, 12 mul, 22 fused multiply-add, 2 sign flips
 *   shuffles               6
 *   loads / stores         9 / 5
 *   values alive at once   13 at most, in the order written
 *   stack, GCC 16.2 -O3    26 stores, 34 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 5 --cil-t2csg --isa avx2 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m256d _M_IM = { 0.0, -0.0, 0.0, -0.0 };  /* negate im lanes: x*(-i) */
static const __m128d _M_IM_n = { 0.0, -0.0 };  /* tail twin */

__attribute__((target("avx2,fma")))
void radix5_z_t2csg_fwd_avx2(
    const double *            zin,
    const double *            zin_unused,
    double       *            zout,
    double       *            zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im; (void)Gs; (void)OGs;
    const __m256d _wgc0 = _mm256_loadu_pd(&tw_im[0]);
    const __m256d _wgs0 = _mm256_loadu_pd(&tw_im[4]);
    const __m256d _wgc1 = _mm256_loadu_pd(&tw_im[8]);
    const __m256d _wgs1 = _mm256_loadu_pd(&tw_im[12]);
    size_t k = 0;
    for (; k + 2 <= count; k += 2) {
        const double *twp = tw_re + (k / 2) * (size_t)16;
        const __m256d _t1c0 = _mm256_loadu_pd(&twp[0]);
        const __m256d _t1s0 = _mm256_loadu_pd(&twp[4]);
        const __m256d _wc1 = _mm256_fnmadd_pd(_t1s0, _wgs0, _mm256_mul_pd(_t1c0, _wgc0));
        const __m256d _ws1 = _mm256_fmadd_pd(_t1c0, _wgs0, _mm256_mul_pd(_t1s0, _wgc0));
        const __m256d _t1c1 = _mm256_loadu_pd(&twp[8]);
        const __m256d _t1s1 = _mm256_loadu_pd(&twp[12]);
        const __m256d _wc3 = _mm256_fnmadd_pd(_t1s1, _wgs1, _mm256_mul_pd(_t1c1, _wgc1));
        const __m256d _ws3 = _mm256_fmadd_pd(_t1c1, _wgs1, _mm256_mul_pd(_t1s1, _wgc1));
        const __m256d _wc2 = _mm256_fmadd_pd(_ws1, _ws3, _mm256_mul_pd(_wc1, _wc3));
        const __m256d _ws2 = _mm256_fnmadd_pd(_ws1, _wc3, _mm256_mul_pd(_wc1, _ws3));
        const __m256d _wc4 = _mm256_fnmadd_pd(_ws1, _ws3, _mm256_mul_pd(_wc1, _wc3));
        const __m256d _ws4 = _mm256_fmadd_pd(_wc1, _ws3, _mm256_mul_pd(_ws1, _wc3));
        /* gen2/log3: 2 bases = T1[pair] x T2, 2 legs derived */
        const __m256d z0 = _mm256_loadu2_m128d(&zin[2*((size_t)0*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)0*Ls + (size_t)k*Gs)]);
        const __m256d z1 = _mm256_loadu2_m128d(&zin[2*((size_t)1*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)1*Ls + (size_t)k*Gs)]);
        const __m256d z3 = _mm256_loadu2_m128d(&zin[2*((size_t)2*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)2*Ls + (size_t)k*Gs)]);
        const __m256d z5 = _mm256_loadu2_m128d(&zin[2*((size_t)3*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)3*Ls + (size_t)k*Gs)]);
        const __m256d z7 = _mm256_loadu2_m128d(&zin[2*((size_t)4*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)4*Ls + (size_t)k*Gs)]);
        const __m256d z2 = _mm256_fmadd_pd(_wc1, z1, _mm256_mul_pd(_ws1, _mm256_permute_pd(z1, 0x5)));
        const __m256d z4 = _mm256_fmadd_pd(_wc2, z3, _mm256_mul_pd(_ws2, _mm256_permute_pd(z3, 0x5)));
        const __m256d z6 = _mm256_fmadd_pd(_wc3, z5, _mm256_mul_pd(_ws3, _mm256_permute_pd(z5, 0x5)));
        const __m256d z13 = _mm256_sub_pd(z4, z6);
        const __m256d z10 = _mm256_add_pd(z4, z6);
        const __m256d z14 = _mm256_xor_pd(_mm256_permute_pd(z13, 0x5), _M_IM);
        const __m256d z8 = _mm256_fmadd_pd(_wc4, z7, _mm256_mul_pd(_ws4, _mm256_permute_pd(z7, 0x5)));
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
    const __m128d _wgc0_n = _mm_loadu_pd(&tw_im[0]);
    const __m128d _wgs0_n = _mm_loadu_pd(&tw_im[4]);
    const __m128d _wgc1_n = _mm_loadu_pd(&tw_im[8]);
    const __m128d _wgs1_n = _mm_loadu_pd(&tw_im[12]);
    for (; k < count; ++k) {
        const double *twp = tw_re + (k / 2) * (size_t)16;
        const __m128d _t1c0_n = _mm_loadu_pd(&twp[0]);
        const __m128d _t1s0_n = _mm_loadu_pd(&twp[4]);
        const __m128d _wc1_n = _mm_fnmadd_pd(_t1s0_n, _wgs0_n, _mm_mul_pd(_t1c0_n, _wgc0_n));
        const __m128d _ws1_n = _mm_fmadd_pd(_t1c0_n, _wgs0_n, _mm_mul_pd(_t1s0_n, _wgc0_n));
        const __m128d _t1c1_n = _mm_loadu_pd(&twp[8]);
        const __m128d _t1s1_n = _mm_loadu_pd(&twp[12]);
        const __m128d _wc3_n = _mm_fnmadd_pd(_t1s1_n, _wgs1_n, _mm_mul_pd(_t1c1_n, _wgc1_n));
        const __m128d _ws3_n = _mm_fmadd_pd(_t1c1_n, _wgs1_n, _mm_mul_pd(_t1s1_n, _wgc1_n));
        const __m128d _wc2_n = _mm_fmadd_pd(_ws1_n, _ws3_n, _mm_mul_pd(_wc1_n, _wc3_n));
        const __m128d _ws2_n = _mm_fnmadd_pd(_ws1_n, _wc3_n, _mm_mul_pd(_wc1_n, _ws3_n));
        const __m128d _wc4_n = _mm_fnmadd_pd(_ws1_n, _ws3_n, _mm_mul_pd(_wc1_n, _wc3_n));
        const __m128d _ws4_n = _mm_fmadd_pd(_wc1_n, _ws3_n, _mm_mul_pd(_ws1_n, _wc3_n));
        /* gen2/log3: 2 bases = T1[pair] x T2, 2 legs derived */
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)0*Ls + (size_t)k*Gs)]);
        const __m128d z1 = _mm_loadu_pd(&zin[2*((size_t)1*Ls + (size_t)k*Gs)]);
        const __m128d z3 = _mm_loadu_pd(&zin[2*((size_t)2*Ls + (size_t)k*Gs)]);
        const __m128d z5 = _mm_loadu_pd(&zin[2*((size_t)3*Ls + (size_t)k*Gs)]);
        const __m128d z7 = _mm_loadu_pd(&zin[2*((size_t)4*Ls + (size_t)k*Gs)]);
        const __m128d z2 = _mm_fmadd_pd(_wc1_n, z1, _mm_mul_pd(_ws1_n, _mm_permute_pd(z1, 0x1)));
        const __m128d z4 = _mm_fmadd_pd(_wc2_n, z3, _mm_mul_pd(_ws2_n, _mm_permute_pd(z3, 0x1)));
        const __m128d z6 = _mm_fmadd_pd(_wc3_n, z5, _mm_mul_pd(_ws3_n, _mm_permute_pd(z5, 0x1)));
        const __m128d z13 = _mm_sub_pd(z4, z6);
        const __m128d z10 = _mm_add_pd(z4, z6);
        const __m128d z14 = _mm_xor_pd(_mm_permute_pd(z13, 0x1), _M_IM_n);
        const __m128d z8 = _mm_fmadd_pd(_wc4_n, z7, _mm_mul_pd(_ws4_n, _mm_permute_pd(z7, 0x1)));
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
