/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix3_z_t2cp_bwd_avx2 - one backward stage of radix 3, in place, with one twiddle for each leg
 * and group.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   One call is one stage, in place, over OGs groups that stand Gs apart. For group d the 3 legs
 *   start at zin + 2*(l*Ls + d*Gs), l = 0..2, and `count` is the number of adjacent columns of a
 *   group. The backward DFT of the legs is taken, and then output p, for p = 1..2, is multiplied
 *   by its twiddle. Output p goes to the place of leg p. The backward DFT is not normalized. A
 *   column chain of a 2D plan passes the digits of its stage as the groups, with Gs the distance
 *   between two rows; the flat chain passes its blocks.
 *   tw_re holds, for each group d and each leg 1..2, one record [c, s] of two doubles: the
 *   twiddle c + i s, which the kernel broadcasts to all the columns. The caller builds the table,
 *   conjugated, and runs the stages of a chain in reverse. tw_im is not used.
 *   Any count of at least 1, for each group. The main loop takes 2 columns for each iteration;
 *   what it leaves: one column at a time in 128-bit vectors.
 *
 * Figures, one iteration of the main loop: 2 columns
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             12: 5 add/sub, 3 mul, 3 fused multiply-add, 1 sign flip
 *   shuffles               3
 *   loads / stores         3 / 3, and 4 broadcasts of a scalar
 *   values alive at once   4 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 3 --cil-t2cp --cil-bwd --isa avx2 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m256d _M_RE = { -0.0, 0.0, -0.0, 0.0 };  /* negate re lanes: x*(+i) */
static const __m128d _M_RE_n = { -0.0, 0.0 };  /* tail twin */
static const __m256d _ZW0_c = { 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871 };
static const __m256d _ZW0_s = { -0, 0, -0, 0 };
static const __m128d _ZW1_c = { 0.86602540378443871, 0.86602540378443871 };
static const __m128d _ZW1_s = { -0, 0 };

__attribute__((target("avx2,fma")))
void radix3_z_t2cp_bwd_avx2(
    const double *            zin,
    const double *            zin_unused,
    double       *            zout,
    double       *            zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im;
    const double *twp = tw_re;
    for (size_t d = 0; d < OGs; d++) {
    size_t k = 0;
    for (; k + 2 <= count; k += 2) {
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m256d z2 = _mm256_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m256d z4 = _mm256_sub_pd(z1, z2);
        const __m256d z3 = _mm256_add_pd(z1, z2);
        const __m256d z6 = _mm256_add_pd(z0, z3);
        const __m256d z5 = _mm256_xor_pd(_mm256_permute_pd(z4, 0x5), _M_RE);
        const __m256d z7 = _mm256_fnmadd_pd(_mm256_set1_pd(0.49999999999999978), z3, z0);
        const __m256d z8 = _mm256_mul_pd(_ZW0_c, z5);
        const __m256d z9 = _mm256_sub_pd(z7, z8);
        const __m256d z12 = _mm256_fmaddsub_pd(z9, _mm256_set1_pd(twp[2]), _mm256_mul_pd(_mm256_set1_pd(twp[3]), _mm256_permute_pd(z9, 0x5)));
        const __m256d z10 = _mm256_add_pd(z7, z8);
        const __m256d z11 = _mm256_fmaddsub_pd(z10, _mm256_set1_pd(twp[0]), _mm256_mul_pd(_mm256_set1_pd(twp[1]), _mm256_permute_pd(z10, 0x5)));
        _mm256_storeu_pd(&zout[2*((size_t)0*OLs + k)], z6);
        _mm256_storeu_pd(&zout[2*((size_t)1*OLs + k)], z11);
        _mm256_storeu_pd(&zout[2*((size_t)2*OLs + k)], z12);
    }
    /* odd-count tail: same DAG at VEX-128, one complex per iteration */
    for (; k < count; ++k) {
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m128d z1 = _mm_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m128d z2 = _mm_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m128d z4 = _mm_sub_pd(z1, z2);
        const __m128d z3 = _mm_add_pd(z1, z2);
        const __m128d z6 = _mm_add_pd(z0, z3);
        const __m128d z5 = _mm_xor_pd(_mm_permute_pd(z4, 0x1), _M_RE_n);
        const __m128d z7 = _mm_fnmadd_pd(_mm_set1_pd(0.49999999999999978), z3, z0);
        const __m128d z8 = _mm_mul_pd(_ZW1_c, z5);
        const __m128d z9 = _mm_sub_pd(z7, z8);
        const __m128d z12 = _mm_fmaddsub_pd(z9, _mm_set1_pd(twp[2]), _mm_mul_pd(_mm_set1_pd(twp[3]), _mm_permute_pd(z9, 0x1)));
        const __m128d z10 = _mm_add_pd(z7, z8);
        const __m128d z11 = _mm_fmaddsub_pd(z10, _mm_set1_pd(twp[0]), _mm_mul_pd(_mm_set1_pd(twp[1]), _mm_permute_pd(z10, 0x1)));
        _mm_storeu_pd(&zout[2*((size_t)0*OLs + k)], z6);
        _mm_storeu_pd(&zout[2*((size_t)1*OLs + k)], z11);
        _mm_storeu_pd(&zout[2*((size_t)2*OLs + k)], z12);
    }
    twp += 4;
    zin += 2 * Gs;
    zout += 2 * Gs;
    }
}
