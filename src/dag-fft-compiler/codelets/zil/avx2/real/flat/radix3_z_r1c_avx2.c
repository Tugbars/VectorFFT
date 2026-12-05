/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix3_z_r1c_fwd_avx2 - the first stage, of radix 3, of a real flat chain: the forward DFT of 3
 * real points down each column.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` adjacent columns k: the forward DFT of the 3 real values zin[l*Ls + k], l
 *   = 0..2, in real arithmetic. The output of a real input repeats itself, so only the outputs
 *   0..1 exist. Output 0 is real, and goes to zout[k]. Output p, for p = 1..1, is complex, and
 *   goes to zout[2*p*OLs + 2*k]: block p of the plane of the complex flat chain, whose stages
 *   then run on these blocks as they stand. The second half of block 0 is not used.
 *   Out of place only: the outputs of a block land on columns that the loop has not read yet. No
 *   twiddle table: tw_re, tw_im, Gs and OGs are not used.
 *   Any count. The main loop takes 4 columns for each iteration; then two in 128-bit vectors, and
 *   then a single last column.
 *
 * Figures, one iteration of the main loop: 4 real columns
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             5: 3 add/sub, 1 mul, 1 fused multiply-add, 0 sign flips
 *   shuffles               4
 *   loads / stores         3 / 3
 *   values alive at once   5 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 3 --cil-r1c --isa avx2 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m256d _ZW0_c = { -0.86602540378443871, -0.86602540378443871, -0.86602540378443871, -0.86602540378443871 };
static const __m256d _ZW0_s = { -0, 0, -0, 0 };
static const __m128d _ZW1_c = { -0.86602540378443871, -0.86602540378443871 };
static const __m128d _ZW1_s = { -0, 0 };

__attribute__((target("avx2,fma")))
void radix3_z_r1c_fwd_avx2(
    const double * __restrict__ zin,
    const double * __restrict__ zin_unused,
    double       * __restrict__ zout,
    double       * __restrict__ zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_re; (void)tw_im; (void)Gs; (void)OGs;
    size_t k = 0;
    for (; k + 4 <= count; k += 4) {
        { /* four real columns */
        const __m256d z0 = _mm256_loadu_pd(&zin[(size_t)0*Ls + k]);
        const __m256d z1 = _mm256_loadu_pd(&zin[(size_t)1*Ls + k]);
        const __m256d z2 = _mm256_loadu_pd(&zin[(size_t)2*Ls + k]);
        const __m256d z3 = _mm256_add_pd(z1, z2);
        const __m256d z5 = _mm256_add_pd(z0, z3);
        const __m256d z4 = _mm256_sub_pd(z1, z2);
        const __m256d z6 = _mm256_fmadd_pd(_mm256_set1_pd(-0.49999999999999978), z3, z0);
        const __m256d z7 = _mm256_mul_pd(_ZW0_c, z4);
        const __m256d z8 = _mm256_unpacklo_pd(z6, z7);
        const __m256d z9 = _mm256_unpackhi_pd(z6, z7);
        const __m256d z10 = _mm256_permute2f128_pd(z8, z9, 0x20);
        const __m256d z11 = _mm256_permute2f128_pd(z8, z9, 0x31);
        _mm256_storeu_pd(&zout[(size_t)0*OLs + k], z5);
        _mm256_storeu_pd(&zout[(size_t)2*OLs + 2*k + 0], z10);
        _mm256_storeu_pd(&zout[(size_t)2*OLs + 2*k + 4], z11);
        }
    }
    if (k + 2 <= count) {  /* two columns at VEX-128 */
        { /* two columns at VEX-128 */
        const __m128d z0 = _mm_loadu_pd(&zin[(size_t)0*Ls + k]);
        const __m128d z1 = _mm_loadu_pd(&zin[(size_t)1*Ls + k]);
        const __m128d z2 = _mm_loadu_pd(&zin[(size_t)2*Ls + k]);
        const __m128d z3 = _mm_add_pd(z1, z2);
        const __m128d z5 = _mm_add_pd(z0, z3);
        const __m128d z4 = _mm_sub_pd(z1, z2);
        const __m128d z6 = _mm_fmadd_pd(_mm_set1_pd(-0.49999999999999978), z3, z0);
        const __m128d z7 = _mm_mul_pd(_ZW1_c, z4);
        const __m128d z8 = _mm_unpacklo_pd(z6, z7);
        const __m128d z9 = _mm_unpackhi_pd(z6, z7);
        _mm_storeu_pd(&zout[(size_t)0*OLs + k], z5);
        _mm_storeu_pd(&zout[(size_t)2*OLs + 2*k + 0], z8);
        _mm_storeu_pd(&zout[(size_t)2*OLs + 2*k + 2], z9);
        }
        k += 2;
    }
    if (k < count) {  /* the last lone column */
        { /* the last lone column */
        const __m128d z0 = _mm_load_sd(&zin[(size_t)0*Ls + k]);
        const __m128d z1 = _mm_load_sd(&zin[(size_t)1*Ls + k]);
        const __m128d z2 = _mm_load_sd(&zin[(size_t)2*Ls + k]);
        const __m128d z3 = _mm_add_pd(z1, z2);
        const __m128d z5 = _mm_add_pd(z0, z3);
        const __m128d z4 = _mm_sub_pd(z1, z2);
        const __m128d z6 = _mm_fmadd_pd(_mm_set1_pd(-0.49999999999999978), z3, z0);
        const __m128d z7 = _mm_mul_pd(_ZW1_c, z4);
        const __m128d z8 = _mm_unpacklo_pd(z6, z7);
        _mm_store_sd(&zout[(size_t)0*OLs + k], z5);
        _mm_storeu_pd(&zout[(size_t)2*OLs + 2*k + 0], z8);
        }
    }
}
