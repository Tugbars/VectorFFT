/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix2_z_n1c_bwd_avx512 - a 2-point backward DFT down the columns of a plane, without twiddles.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` adjacent columns k of a plane whose rows are Ls apart: the backward DFT
 *   of the 2 values zin[2*(l*Ls + k)], l = 0..1. Output p of column k goes to
 *   zout[2*(p*OLs + k)]. The backward DFT is not normalized. No twiddle table: tw_re and tw_im
 *   are not used. The stage works in place: zout may be zin.
 *   Any count of at least 1. The main loop takes 4 columns for each iteration; what it leaves:
 *   three columns in one masked 512-bit pass; otherwise two in one 256-bit pass, and then one in
 *   a 128-bit pass.
 *
 * Figures, one iteration of the main loop: 4 columns
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             2: 2 add/sub, 0 mul, 0 fused multiply-add, 0 sign flips
 *   shuffles               0
 *   loads / stores         2 / 2
 *   values alive at once   3 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 2 --cil-n1c --cil-bwd --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m512d _M_RE = { -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0 };  /* negate re lanes: x*(+i) */
static const __m128d _M_RE_n = { -0.0, 0.0 };  /* tail twin */
static const __m256d _M_RE_y = { -0.0, 0.0, -0.0, 0.0 };  /* ymm tail twin */

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix2_z_n1c_bwd_avx512(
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
        const __m512d z0 = _mm512_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m512d z1 = _mm512_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m512d z2 = _mm512_sub_pd(z0, z1);
        const __m512d z3 = _mm512_add_pd(z0, z1);
        _mm512_storeu_pd(&zout[2*((size_t)0*OLs + k)], z3);
        _mm512_storeu_pd(&zout[2*((size_t)1*OLs + k)], z2);
    }
    if (count - k == 3) {  /* 3 leftover complex: ONE k-masked zmm pass (policy.h L10) */
        const __mmask8 _tm = (__mmask8)((1u << (2u * (unsigned)(count - k))) - 1u);
        const __m512d z0 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)0*Ls + k)]);
        const __m512d z1 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)1*Ls + k)]);
        const __m512d z2 = _mm512_sub_pd(z0, z1);
        const __m512d z3 = _mm512_add_pd(z0, z1);
        _mm512_mask_storeu_pd(&zout[2*((size_t)0*OLs + k)], _tm, z3);
        _mm512_mask_storeu_pd(&zout[2*((size_t)1*OLs + k)], _tm, z2);
        k = count;
    }
    if (k + 2 <= count) {  /* ladder: ymm pass, 2 complex */
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m256d z2 = _mm256_sub_pd(z0, z1);
        const __m256d z3 = _mm256_add_pd(z0, z1);
        _mm256_storeu_pd(&zout[2*((size_t)0*OLs + k)], z3);
        _mm256_storeu_pd(&zout[2*((size_t)1*OLs + k)], z2);
        k += 2;
    }
    if (k < count) {  /* ladder: xmm pass, 1 complex */
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m128d z1 = _mm_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m128d z2 = _mm_sub_pd(z0, z1);
        const __m128d z3 = _mm_add_pd(z0, z1);
        _mm_storeu_pd(&zout[2*((size_t)0*OLs + k)], z3);
        _mm_storeu_pd(&zout[2*((size_t)1*OLs + k)], z2);
    }
}
