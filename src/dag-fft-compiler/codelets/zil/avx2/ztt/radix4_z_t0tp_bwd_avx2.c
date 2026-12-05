/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix4_z_t0tp_bwd_avx2 - the first stage of ZTURN-T, of radix 4: a 4-point backward DFT without
 * twiddles, into runs of the work plane.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns c: the backward DFT of the 4 legs of the column, which stand Ls =
 *   N / 4 apart in the caller's input. The 4 outputs of a column are stored as one contiguous run
 *   of the work plane, at the position 4*rb[c] in complex elements: rb is a table with one size_t
 *   for each column, passed in the place of tw_im. From here on every stage finds the data of a
 *   partial transform side by side, and no pass reorders. No twiddles: tw_re is not used. Not
 *   normalized.
 *   A kernel of the interleaved library: the caller's data is interleaved complex, and the work
 *   plane of ZTURN-T is in blocks of 4 real parts and then 4 imaginary parts.
 *   count must be a multiple of 4: the loop takes 4 columns for each iteration.
 *
 * Figures, one iteration of the column loop: 4 columns
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             18: 16 add/sub, 0 mul, 0 fused multiply-add, 2 sign flips
 *   shuffles               18
 *   loads / stores         8 / 8
 *   values alive at once   5 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 4 --zp-t0tpb --isa avx2 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m256d _zs0t_pim = { -0.0, 0.0, -0.0, 0.0 };

static __attribute__((always_inline)) inline void _zt0tp4b_body(
    const double * __restrict__ zin, double * __restrict__ zout,
    const size_t * __restrict__ rb, size_t Ls, size_t count)
{
    for (size_t k = 0; k + 4 <= count; k += 4) {
        /* ---- half A: columns k, k+1 -> runs rb[k], rb[k+1] ---- */
        const __m256d a0 = _mm256_loadu_pd(&zin[2*(size_t)k]);
        const __m256d a1 = _mm256_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m256d a2 = _mm256_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m256d a3 = _mm256_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m256d at0 = _mm256_add_pd(a0, a2);
        const __m256d at1 = _mm256_sub_pd(a0, a2);
        const __m256d at2 = _mm256_add_pd(a1, a3);
        const __m256d at3 = _mm256_sub_pd(a1, a3);
        const __m256d ar = _mm256_xor_pd(_mm256_permute_pd(at3, 0x5), _zs0t_pim);
        const __m256d aY0 = _mm256_add_pd(at0, at2);
        const __m256d aY2 = _mm256_sub_pd(at0, at2);
        const __m256d aY1 = _mm256_add_pd(at1, ar);
        const __m256d aY3 = _mm256_sub_pd(at1, ar);
        const __m256d au0 = _mm256_unpacklo_pd(aY0, aY1);
        const __m256d au1 = _mm256_unpackhi_pd(aY0, aY1);
        const __m256d au2 = _mm256_unpacklo_pd(aY2, aY3);
        const __m256d au3 = _mm256_unpackhi_pd(aY2, aY3);
        double * __restrict__ apl = zout + 8*rb[k];
        double * __restrict__ aph = zout + 8*rb[k+1];
        _mm256_storeu_pd(&apl[0], _mm256_permute2f128_pd(au0, au2, 0x20));
        _mm256_storeu_pd(&apl[4], _mm256_permute2f128_pd(au1, au3, 0x20));
        _mm256_storeu_pd(&aph[0], _mm256_permute2f128_pd(au0, au2, 0x31));
        _mm256_storeu_pd(&aph[4], _mm256_permute2f128_pd(au1, au3, 0x31));
        /* ---- half B: columns k+2, k+3 -> runs rb[k+2], rb[k+3] ---- */
        const __m256d b0 = _mm256_loadu_pd(&zin[2*(size_t)k + 4]);
        const __m256d b1 = _mm256_loadu_pd(&zin[2*((size_t)1*Ls + k) + 4]);
        const __m256d b2 = _mm256_loadu_pd(&zin[2*((size_t)2*Ls + k) + 4]);
        const __m256d b3 = _mm256_loadu_pd(&zin[2*((size_t)3*Ls + k) + 4]);
        const __m256d bt0 = _mm256_add_pd(b0, b2);
        const __m256d bt1 = _mm256_sub_pd(b0, b2);
        const __m256d bt2 = _mm256_add_pd(b1, b3);
        const __m256d bt3 = _mm256_sub_pd(b1, b3);
        const __m256d br = _mm256_xor_pd(_mm256_permute_pd(bt3, 0x5), _zs0t_pim);
        const __m256d bY0 = _mm256_add_pd(bt0, bt2);
        const __m256d bY2 = _mm256_sub_pd(bt0, bt2);
        const __m256d bY1 = _mm256_add_pd(bt1, br);
        const __m256d bY3 = _mm256_sub_pd(bt1, br);
        const __m256d bu0 = _mm256_unpacklo_pd(bY0, bY1);
        const __m256d bu1 = _mm256_unpackhi_pd(bY0, bY1);
        const __m256d bu2 = _mm256_unpacklo_pd(bY2, bY3);
        const __m256d bu3 = _mm256_unpackhi_pd(bY2, bY3);
        double * __restrict__ bpl = zout + 8*rb[k+2];
        double * __restrict__ bph = zout + 8*rb[k+3];
        _mm256_storeu_pd(&bpl[0], _mm256_permute2f128_pd(bu0, bu2, 0x20));
        _mm256_storeu_pd(&bpl[4], _mm256_permute2f128_pd(bu1, bu3, 0x20));
        _mm256_storeu_pd(&bph[0], _mm256_permute2f128_pd(bu0, bu2, 0x31));
        _mm256_storeu_pd(&bph[4], _mm256_permute2f128_pd(bu1, bu3, 0x31));
    }
}

__attribute__((target("avx2,fma")))
void radix4_z_t0tp_bwd_avx2(
    const double * __restrict__ zin,
    const double * __restrict__ zin_unused,
    double       * __restrict__ zout,
    double       * __restrict__ zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)Gs; (void)OLs; (void)OGs; (void)tw_re;
    _zt0tp4b_body(zin, zout, (const size_t *)tw_im, Ls, count);
}
