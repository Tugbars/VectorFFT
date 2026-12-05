/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix2_z_rn1_fwd_avx512 - the whole forward transform of 2 real points.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns k: the forward DFT of the 2 real values zin[l*Ls + k], l = 0..1
 *   (real numbers, so no factor 2 in the address). The outputs 0..1 are stored, output p at
 *   zout[2*(p*OLs + k)]: the half of the spectrum that a real input does not repeat. No twiddle
 *   table. With count = 1 the kernel is one whole real transform.
 *   Any count of at least 1. The main loop takes 4 columns for each iteration; what it leaves:
 *   one column at a time in 128-bit vectors.
 *
 * Figures, one iteration of the main loop: 4 columns
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             2: 2 add/sub, 0 mul, 0 fused multiply-add, 0 sign flips
 *   shuffles               2
 *   loads / stores         2 / 2
 *   values alive at once   3 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 2 --cil-rn1 --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m512d _M_IM = { 0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0 };  /* negate im lanes: x*(-i) */
static const __m128d _M_IM_n = { 0.0, -0.0 };  /* tail twin */

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix2_z_rn1_fwd_avx512(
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
        const __m512d z2 = _mm512_sub_pd(z0, z1);
        const __m512d z3 = _mm512_add_pd(z0, z1);
        _mm512_storeu_pd(&zout[2*((size_t)0*OLs + k)], z3);
        _mm512_storeu_pd(&zout[2*((size_t)1*OLs + k)], z2);
    }
    /* odd-count tail: same DAG at VEX-128, one complex per iteration */
    for (; k < count; ++k) {
        const __m128d z0 = _mm_load_sd(&zin[(size_t)0*Ls + k]);
        const __m128d z1 = _mm_load_sd(&zin[(size_t)1*Ls + k]);
        const __m128d z2 = _mm_sub_pd(z0, z1);
        const __m128d z3 = _mm_add_pd(z0, z1);
        _mm_storeu_pd(&zout[2*((size_t)0*OLs + k)], z3);
        _mm_storeu_pd(&zout[2*((size_t)1*OLs + k)], z2);
    }
}
