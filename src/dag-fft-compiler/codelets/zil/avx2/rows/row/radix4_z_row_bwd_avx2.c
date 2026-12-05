/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix4_z_row_bwd_avx2 - a 4-point backward DFT of each row of a batch.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   Each of `count` rows is one whole transform of 4 adjacent points: row k starts at zin +
 *   2*k*Gs. Its output goes to the row that starts at zout + 2*k*OGs. Natural order in and out.
 *   No twiddle table: tw_re and tw_im are not used, and neither are Ls and OLs. zout may be zin.
 *   The backward DFT is not normalized.
 *   A lane is a point of the row: the row is 2 adjacent vectors, and nothing is gathered. Stage 1
 *   is the transform of 2 points across those vectors, all lanes alike. Then one transpose of 2 x
 *   2 complex values for each block of 2 registers puts the outputs of stage 1 in the lanes. The
 *   twiddles between the stages vary with the lane, and are constants of the file. Stage 2 is the
 *   transform of 2 points across each block.
 *   The loop takes one row for each iteration, so any count is legal.
 *
 * Figures, one iteration of the loop: one row
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             6: 4 add/sub, 1 mul, 1 fused multiply-add, 0 sign flips
 *   shuffles               3
 *   loads / stores         2 / 2
 *   values alive at once   3 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 4 --cil-row --cil-bwd --isa avx2 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m256d _M_RE = { -0.0, 0.0, -0.0, 0.0 };  /* negate re lanes: x*(+i) */
static const __m256d _ZW0_c = { 1, 1, 6.123233995736766e-17, 6.123233995736766e-17 };
static const __m256d _ZW0_s = { -0, 0, -1, 1 };

__attribute__((target("avx2,fma")))
void radix4_z_row_bwd_avx2(
    const double *            zin,
    const double *            zin_unused,
    double       *            zout,
    double       *            zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_re; (void)tw_im; (void)Ls; (void)OLs;
    size_t k = 0;
    for (; k < count; ++k) {
        { /* one row */
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)k*Gs + 0)]);
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)k*Gs + 2)]);
        const __m256d z2 = _mm256_sub_pd(z0, z1);
        const __m256d z3 = _mm256_add_pd(z0, z1);
        const __m256d z5 = _mm256_permute2f128_pd(z3, z2, 0x31);
        const __m256d z4 = _mm256_permute2f128_pd(z3, z2, 0x20);
        const __m256d z6 = _mm256_fmadd_pd(_ZW0_c, z5, _mm256_mul_pd(_ZW0_s, _mm256_permute_pd(z5, 0x5)));
        const __m256d z7 = _mm256_sub_pd(z4, z6);
        const __m256d z8 = _mm256_add_pd(z4, z6);
        _mm256_storeu_pd(&zout[2*((size_t)k*OGs + 0)], z8);
        _mm256_storeu_pd(&zout[2*((size_t)k*OGs + 2)], z7);
        }
    }
}
