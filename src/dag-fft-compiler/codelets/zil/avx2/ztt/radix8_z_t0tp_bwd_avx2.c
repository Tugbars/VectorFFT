/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix8_z_t0tp_bwd_avx2 - the first stage of ZTURN-T, of radix 8: an 8-point backward DFT
 * without twiddles, into runs of the work plane.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns c: the backward DFT of the 8 legs of the column, which stand Ls =
 *   N / 8 apart in the caller's input. The 8 outputs of a column are stored as one contiguous run
 *   of the work plane, at the position 8*rb[c] in complex elements: rb is a table with one size_t
 *   for each column, passed in the place of tw_im. From here on every stage finds the data of a
 *   partial transform side by side, and no pass reorders. No twiddles: tw_re is not used. Not
 *   normalized.
 *   A kernel of the interleaved library: the caller's data is interleaved complex, and the work
 *   plane of ZTURN-T is in blocks of 4 real parts and then 4 imaginary parts.
 *   count must be a multiple of 4: the loop takes 4 columns for each iteration.
 *
 * Figures, one iteration of the column loop: 4 columns
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             66: 52 add/sub, 4 mul, 0 fused multiply-add, 10 sign flips
 *   shuffles               42
 *   loads / stores         16 / 16
 *   values alive at once   9 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 8 --zp-t0tpb --isa avx2 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m256d _zs0t_pim = { -0.0, 0.0, -0.0, 0.0 };

static const __m256d _zs0t_rh = { 0.70710678118654752440, 0.70710678118654752440, 0.70710678118654752440, 0.70710678118654752440 };  /* 1/sqrt2: |W8^1| */

static __attribute__((always_inline)) inline void _zt0tp8b_body(
    const double * __restrict__ zin, double * __restrict__ zout,
    const size_t * __restrict__ rb, size_t Ls, size_t count)
{
    for (size_t k = 0; k + 4 <= count; k += 4) {
        /* ---- half A: columns k, k+1 -> runs rb[k], rb[k+1] (2 blocks each) ---- */
        double * __restrict__ apl = zout + 16*rb[k];
        double * __restrict__ aph = zout + 16*rb[k+1];
        const __m256d a0 = _mm256_loadu_pd(&zin[2*(size_t)k]);
        const __m256d a1 = _mm256_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m256d a2 = _mm256_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m256d a3 = _mm256_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m256d a4 = _mm256_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m256d a5 = _mm256_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m256d a6 = _mm256_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m256d a7 = _mm256_loadu_pd(&zin[2*((size_t)7*Ls + k)]);
        const __m256d ab0 = _mm256_add_pd(a0, a4);
        const __m256d ad0 = _mm256_sub_pd(a0, a4);
        const __m256d ab1 = _mm256_add_pd(a1, a5);
        const __m256d ad1 = _mm256_sub_pd(a1, a5);
        const __m256d ab2 = _mm256_add_pd(a2, a6);
        const __m256d ad2 = _mm256_sub_pd(a2, a6);
        const __m256d ab3 = _mm256_add_pd(a3, a7);
        const __m256d ad3 = _mm256_sub_pd(a3, a7);
        const __m256d ac0 = ad0;
        const __m256d ad1i = _mm256_xor_pd(_mm256_permute_pd(ad1, 0x5), _zs0t_pim);
        const __m256d ac1 = _mm256_mul_pd(_mm256_add_pd(ad1, ad1i), _zs0t_rh);
        const __m256d ac2 = _mm256_xor_pd(_mm256_permute_pd(ad2, 0x5), _zs0t_pim);
        const __m256d ad3i = _mm256_xor_pd(_mm256_permute_pd(ad3, 0x5), _zs0t_pim);
        const __m256d ac3 = _mm256_mul_pd(_mm256_sub_pd(ad3i, ad3), _zs0t_rh);
        const __m256d aE0t0 = _mm256_add_pd(ab0, ab2);
        const __m256d aE0t1 = _mm256_sub_pd(ab0, ab2);
        const __m256d aE0t2 = _mm256_add_pd(ab1, ab3);
        const __m256d aE0t3 = _mm256_sub_pd(ab1, ab3);
        const __m256d aE0r = _mm256_xor_pd(_mm256_permute_pd(aE0t3, 0x5), _zs0t_pim);
        const __m256d aE0 = _mm256_add_pd(aE0t0, aE0t2);
        const __m256d aE2 = _mm256_sub_pd(aE0t0, aE0t2);
        const __m256d aE1 = _mm256_add_pd(aE0t1, aE0r);
        const __m256d aE3 = _mm256_sub_pd(aE0t1, aE0r);
        const __m256d aO0t0 = _mm256_add_pd(ac0, ac2);
        const __m256d aO0t1 = _mm256_sub_pd(ac0, ac2);
        const __m256d aO0t2 = _mm256_add_pd(ac1, ac3);
        const __m256d aO0t3 = _mm256_sub_pd(ac1, ac3);
        const __m256d aO0r = _mm256_xor_pd(_mm256_permute_pd(aO0t3, 0x5), _zs0t_pim);
        const __m256d aO0 = _mm256_add_pd(aO0t0, aO0t2);
        const __m256d aO2 = _mm256_sub_pd(aO0t0, aO0t2);
        const __m256d aO1 = _mm256_add_pd(aO0t1, aO0r);
        const __m256d aO3 = _mm256_sub_pd(aO0t1, aO0r);
        const __m256d aq0u0 = _mm256_unpacklo_pd(aE0, aO0);
        const __m256d aq0u1 = _mm256_unpackhi_pd(aE0, aO0);
        const __m256d aq0u2 = _mm256_unpacklo_pd(aE1, aO1);
        const __m256d aq0u3 = _mm256_unpackhi_pd(aE1, aO1);
        _mm256_storeu_pd(&apl[0], _mm256_permute2f128_pd(aq0u0, aq0u2, 0x20));
        _mm256_storeu_pd(&apl[4], _mm256_permute2f128_pd(aq0u1, aq0u3, 0x20));
        _mm256_storeu_pd(&aph[0], _mm256_permute2f128_pd(aq0u0, aq0u2, 0x31));
        _mm256_storeu_pd(&aph[4], _mm256_permute2f128_pd(aq0u1, aq0u3, 0x31));
        const __m256d aq1u0 = _mm256_unpacklo_pd(aE2, aO2);
        const __m256d aq1u1 = _mm256_unpackhi_pd(aE2, aO2);
        const __m256d aq1u2 = _mm256_unpacklo_pd(aE3, aO3);
        const __m256d aq1u3 = _mm256_unpackhi_pd(aE3, aO3);
        _mm256_storeu_pd(&apl[8], _mm256_permute2f128_pd(aq1u0, aq1u2, 0x20));
        _mm256_storeu_pd(&apl[12], _mm256_permute2f128_pd(aq1u1, aq1u3, 0x20));
        _mm256_storeu_pd(&aph[8], _mm256_permute2f128_pd(aq1u0, aq1u2, 0x31));
        _mm256_storeu_pd(&aph[12], _mm256_permute2f128_pd(aq1u1, aq1u3, 0x31));
        /* ---- half B: columns k+2, k+3 -> runs rb[k+2], rb[k+3] (2 blocks each) ---- */
        double * __restrict__ bpl = zout + 16*rb[k+2];
        double * __restrict__ bph = zout + 16*rb[k+3];
        const __m256d b0 = _mm256_loadu_pd(&zin[2*(size_t)k + 4]);
        const __m256d b1 = _mm256_loadu_pd(&zin[2*((size_t)1*Ls + k) + 4]);
        const __m256d b2 = _mm256_loadu_pd(&zin[2*((size_t)2*Ls + k) + 4]);
        const __m256d b3 = _mm256_loadu_pd(&zin[2*((size_t)3*Ls + k) + 4]);
        const __m256d b4 = _mm256_loadu_pd(&zin[2*((size_t)4*Ls + k) + 4]);
        const __m256d b5 = _mm256_loadu_pd(&zin[2*((size_t)5*Ls + k) + 4]);
        const __m256d b6 = _mm256_loadu_pd(&zin[2*((size_t)6*Ls + k) + 4]);
        const __m256d b7 = _mm256_loadu_pd(&zin[2*((size_t)7*Ls + k) + 4]);
        const __m256d bb0 = _mm256_add_pd(b0, b4);
        const __m256d bd0 = _mm256_sub_pd(b0, b4);
        const __m256d bb1 = _mm256_add_pd(b1, b5);
        const __m256d bd1 = _mm256_sub_pd(b1, b5);
        const __m256d bb2 = _mm256_add_pd(b2, b6);
        const __m256d bd2 = _mm256_sub_pd(b2, b6);
        const __m256d bb3 = _mm256_add_pd(b3, b7);
        const __m256d bd3 = _mm256_sub_pd(b3, b7);
        const __m256d bc0 = bd0;
        const __m256d bd1i = _mm256_xor_pd(_mm256_permute_pd(bd1, 0x5), _zs0t_pim);
        const __m256d bc1 = _mm256_mul_pd(_mm256_add_pd(bd1, bd1i), _zs0t_rh);
        const __m256d bc2 = _mm256_xor_pd(_mm256_permute_pd(bd2, 0x5), _zs0t_pim);
        const __m256d bd3i = _mm256_xor_pd(_mm256_permute_pd(bd3, 0x5), _zs0t_pim);
        const __m256d bc3 = _mm256_mul_pd(_mm256_sub_pd(bd3i, bd3), _zs0t_rh);
        const __m256d bE0t0 = _mm256_add_pd(bb0, bb2);
        const __m256d bE0t1 = _mm256_sub_pd(bb0, bb2);
        const __m256d bE0t2 = _mm256_add_pd(bb1, bb3);
        const __m256d bE0t3 = _mm256_sub_pd(bb1, bb3);
        const __m256d bE0r = _mm256_xor_pd(_mm256_permute_pd(bE0t3, 0x5), _zs0t_pim);
        const __m256d bE0 = _mm256_add_pd(bE0t0, bE0t2);
        const __m256d bE2 = _mm256_sub_pd(bE0t0, bE0t2);
        const __m256d bE1 = _mm256_add_pd(bE0t1, bE0r);
        const __m256d bE3 = _mm256_sub_pd(bE0t1, bE0r);
        const __m256d bO0t0 = _mm256_add_pd(bc0, bc2);
        const __m256d bO0t1 = _mm256_sub_pd(bc0, bc2);
        const __m256d bO0t2 = _mm256_add_pd(bc1, bc3);
        const __m256d bO0t3 = _mm256_sub_pd(bc1, bc3);
        const __m256d bO0r = _mm256_xor_pd(_mm256_permute_pd(bO0t3, 0x5), _zs0t_pim);
        const __m256d bO0 = _mm256_add_pd(bO0t0, bO0t2);
        const __m256d bO2 = _mm256_sub_pd(bO0t0, bO0t2);
        const __m256d bO1 = _mm256_add_pd(bO0t1, bO0r);
        const __m256d bO3 = _mm256_sub_pd(bO0t1, bO0r);
        const __m256d bq0u0 = _mm256_unpacklo_pd(bE0, bO0);
        const __m256d bq0u1 = _mm256_unpackhi_pd(bE0, bO0);
        const __m256d bq0u2 = _mm256_unpacklo_pd(bE1, bO1);
        const __m256d bq0u3 = _mm256_unpackhi_pd(bE1, bO1);
        _mm256_storeu_pd(&bpl[0], _mm256_permute2f128_pd(bq0u0, bq0u2, 0x20));
        _mm256_storeu_pd(&bpl[4], _mm256_permute2f128_pd(bq0u1, bq0u3, 0x20));
        _mm256_storeu_pd(&bph[0], _mm256_permute2f128_pd(bq0u0, bq0u2, 0x31));
        _mm256_storeu_pd(&bph[4], _mm256_permute2f128_pd(bq0u1, bq0u3, 0x31));
        const __m256d bq1u0 = _mm256_unpacklo_pd(bE2, bO2);
        const __m256d bq1u1 = _mm256_unpackhi_pd(bE2, bO2);
        const __m256d bq1u2 = _mm256_unpacklo_pd(bE3, bO3);
        const __m256d bq1u3 = _mm256_unpackhi_pd(bE3, bO3);
        _mm256_storeu_pd(&bpl[8], _mm256_permute2f128_pd(bq1u0, bq1u2, 0x20));
        _mm256_storeu_pd(&bpl[12], _mm256_permute2f128_pd(bq1u1, bq1u3, 0x20));
        _mm256_storeu_pd(&bph[8], _mm256_permute2f128_pd(bq1u0, bq1u2, 0x31));
        _mm256_storeu_pd(&bph[12], _mm256_permute2f128_pd(bq1u1, bq1u3, 0x31));
    }
}

__attribute__((target("avx2,fma")))
void radix8_z_t0tp_bwd_avx2(
    const double * __restrict__ zin,
    const double * __restrict__ zin_unused,
    double       * __restrict__ zout,
    double       * __restrict__ zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)Gs; (void)OLs; (void)OGs; (void)tw_re;
    _zt0tp8b_body(zin, zout, (const size_t *)tw_im, Ls, count);
}
