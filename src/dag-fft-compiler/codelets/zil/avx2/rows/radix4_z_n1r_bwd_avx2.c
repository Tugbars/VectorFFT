/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix4_z_n1r_bwd_avx2 - a 4-point backward DFT on interleaved complex data, without twiddles.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns k: the backward DFT of the 4 values zin[2*(l*Ls + k)], l = 0..3.
 *   Output p of column k goes to zout[2*(p*OLs + k)]. The backward DFT is not normalized. No
 *   twiddle table: tw_re and tw_im are not used. zout may be zin: an iteration loads all its
 *   inputs before it stores.
 *   One call runs count / Ls rows: `count` is the total number of columns, the rows times Ls, and
 *   Ls is both the stride between the legs and the number of columns of a row. A row of the input
 *   starts Gs after the one before it, and a row of the output OGs after.
 *   Any count of at least 1. The main loop takes 2 columns for each iteration; what it leaves:
 *   one column at a time in 128-bit vectors.
 *
 * Figures, one iteration of the main loop: 2 columns
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             8: 6 add/sub, 0 mul, 2 fused multiply-add, 0 sign flips
 *   shuffles               2
 *   loads / stores         4 / 4
 *   values alive at once   5 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 4 --cil-n1 --cil-rowloop --cil-bwd --isa avx2 --uarch raptor_lake_avx2 --emit-c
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
void radix4_z_n1r_bwd_avx2(
    const double *            zin,
    const double *            zin_unused,
    double       *            zout,
    double       *            zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im; (void)Gs; (void)OGs; (void)tw_re;
    const size_t rows_ = count / Ls, cnt_ = Ls;   /* the ROW LOOP: rows x Ls lanes, in pitch Gs, out pitch OGs */
    for (size_t r_ = 0; r_ < rows_; r_++) {
    size_t k = 0;
    for (; k + 2 <= cnt_; k += 2) {
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m256d z2 = _mm256_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m256d z3 = _mm256_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m256d z4 = _mm256_sub_pd(z0, z2);
        const __m256d z5 = _mm256_add_pd(z0, z2);
        const __m256d z6 = _mm256_sub_pd(z1, z3);
        const __m256d z7 = _mm256_add_pd(z1, z3);
        const __m256d z8 = _mm256_sub_pd(z5, z7);
        const __m256d z9 = _mm256_add_pd(z5, z7);
        const __m256d z11 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z6, 0x5), z4);
        const __m256d z12 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z6, 0x5), z4);
        _mm256_storeu_pd(&zout[2*((size_t)0*OLs + k)], z9);
        _mm256_storeu_pd(&zout[2*((size_t)1*OLs + k)], z12);
        _mm256_storeu_pd(&zout[2*((size_t)2*OLs + k)], z8);
        _mm256_storeu_pd(&zout[2*((size_t)3*OLs + k)], z11);
    }
    /* odd-count tail: same DAG at VEX-128, one complex per iteration */
    for (; k < cnt_; ++k) {
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m128d z1 = _mm_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m128d z2 = _mm_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m128d z3 = _mm_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m128d z4 = _mm_sub_pd(z0, z2);
        const __m128d z5 = _mm_add_pd(z0, z2);
        const __m128d z6 = _mm_sub_pd(z1, z3);
        const __m128d z7 = _mm_add_pd(z1, z3);
        const __m128d z8 = _mm_sub_pd(z5, z7);
        const __m128d z9 = _mm_add_pd(z5, z7);
        const __m128d z11 = _mm_fnmadd_pd(_ZW1_s, _mm_permute_pd(z6, 0x1), z4);
        const __m128d z12 = _mm_fmadd_pd(_ZW1_s, _mm_permute_pd(z6, 0x1), z4);
        _mm_storeu_pd(&zout[2*((size_t)0*OLs + k)], z9);
        _mm_storeu_pd(&zout[2*((size_t)1*OLs + k)], z12);
        _mm_storeu_pd(&zout[2*((size_t)2*OLs + k)], z8);
        _mm_storeu_pd(&zout[2*((size_t)3*OLs + k)], z11);
    }
    zin += 2 * Gs;
    zout += 2 * OGs;
    }
}
