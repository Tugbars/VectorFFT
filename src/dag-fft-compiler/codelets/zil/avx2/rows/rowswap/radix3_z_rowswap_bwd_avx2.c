/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix3_z_rowswap_bwd_avx2 - a 3-point backward DFT of each row of a batch.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   Each of `count` rows is one whole transform of 3 adjacent points: row k starts at zin +
 *   2*k*Gs. Its output goes to the row that starts at zout + 2*k*OGs. Natural order in and out.
 *   No twiddle table: tw_re and tw_im are not used, and neither are Ls and OLs. zout may be zin.
 *   The backward DFT is not normalized.
 *   A lane is a row: the main loop takes 2 rows for each iteration. The vectors of a row are
 *   loaded whole, and the 2 loads of one position are transposed in the registers into 2 legs,
 *   with one exchange of 128-bit halves for each vector. The transform of 3 points then runs
 *   across the registers, all lanes alike. The outputs are transposed back, and stored as whole
 *   vectors of a row.
 *   The last point of a row, which fills no whole vector, is loaded and stored in halves, one row
 *   to a lane.
 *   The rows that the main loop leaves run one at a time.
 *
 * Figures, one iteration of the main loop: 2 rows
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             8: 5 add/sub, 1 mul, 1 fused multiply-add, 1 sign flip
 *   shuffles               5
 *   loads / stores         3 / 3
 *   values alive at once   5 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 3 --cil-rowswap --cil-bwd --isa avx2 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m256d _M_RE = { -0.0, 0.0, -0.0, 0.0 };  /* negate re lanes: x*(+i) */
static const __m256d _ZW0_c = { 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871 };
static const __m256d _ZW0_s = { -0, 0, -0, 0 };

__attribute__((target("avx2,fma")))
void radix3_z_rowswap_bwd_avx2(
    const double *            zin,
    const double *            zin_unused,
    double       *            zout,
    double       *            zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_re; (void)tw_im; (void)Ls; (void)OLs;
    size_t k = 0;
    for (; k + 2 <= count; k += 2) {
        { /* 2 rows: whole-vector loads, 2x2 turns */
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)k*Gs + 0)]);
        const __m256d z2 = _mm256_loadu_pd(&zin[2*(((size_t)k + 1)*Gs + 0)]);
        const __m256d z5 = _mm256_loadu2_m128d(&zin[2*((size_t)2*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)2*Ls + (size_t)k*Gs)]);
        const __m256d z4 = _mm256_permute2f128_pd(z1, z2, 0x31);
        const __m256d z3 = _mm256_permute2f128_pd(z1, z2, 0x20);
        const __m256d z7 = _mm256_sub_pd(z4, z5);
        const __m256d z6 = _mm256_add_pd(z4, z5);
        const __m256d z8 = _mm256_xor_pd(_mm256_permute_pd(z7, 0x5), _M_RE);
        const __m256d z11 = _mm256_mul_pd(_ZW0_c, z8);
        const __m256d z10 = _mm256_fnmadd_pd(_mm256_set1_pd(0.49999999999999978), z6, z3);
        const __m256d z12 = _mm256_sub_pd(z10, z11);
        const __m256d z9 = _mm256_add_pd(z3, z6);
        const __m256d z13 = _mm256_add_pd(z10, z11);
        const __m256d z14 = _mm256_permute2f128_pd(z9, z13, 0x20);
        const __m256d z15 = _mm256_permute2f128_pd(z9, z13, 0x31);
        _mm256_storeu_pd(&zout[2*((size_t)k*OGs + 0)], z14);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 1)*OGs + 0)], z15);
        _mm256_storeu2_m128d(&zout[2*((size_t)2*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)2*OLs + (size_t)k*OGs)], z12);
        }
    }
    for (; k < count; ++k) {  /* the leftover rows, one at a time */
        { /* one leftover row: lane 0 */
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)k*Gs + 0)]);
        const __m256d z4 = _mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)k*Gs + 2)]));
        const __m256d z3 = _mm256_permute2f128_pd(z1, z1, 0x31);
        const __m256d z2 = _mm256_permute2f128_pd(z1, z1, 0x20);
        const __m256d z6 = _mm256_sub_pd(z3, z4);
        const __m256d z5 = _mm256_add_pd(z3, z4);
        const __m256d z7 = _mm256_xor_pd(_mm256_permute_pd(z6, 0x5), _M_RE);
        const __m256d z10 = _mm256_mul_pd(_ZW0_c, z7);
        const __m256d z9 = _mm256_fnmadd_pd(_mm256_set1_pd(0.49999999999999978), z5, z2);
        const __m256d z11 = _mm256_sub_pd(z9, z10);
        const __m256d z8 = _mm256_add_pd(z2, z5);
        const __m256d z12 = _mm256_add_pd(z9, z10);
        const __m256d z13 = _mm256_permute2f128_pd(z8, z12, 0x20);
        _mm256_storeu_pd(&zout[2*((size_t)k*OGs + 0)], z13);
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 2)], _mm256_castpd256_pd128(z11));
        }
    }
}
