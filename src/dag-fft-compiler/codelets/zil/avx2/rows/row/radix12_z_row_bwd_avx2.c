/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix12_z_row_bwd_avx2 - a 12-point backward DFT of each row of a batch.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   Each of `count` rows is one whole transform of 12 adjacent points: row k starts at zin +
 *   2*k*Gs. Its output goes to the row that starts at zout + 2*k*OGs. Natural order in and out.
 *   No twiddle table: tw_re and tw_im are not used, and neither are Ls and OLs. zout may be zin.
 *   The backward DFT is not normalized.
 *   A lane is a point of the row: the row is 6 adjacent vectors, and nothing is gathered. Stage 1
 *   is the transform of 6 points across those vectors, all lanes alike. Then one transpose of 2 x
 *   2 complex values for each block of 2 registers puts the outputs of stage 1 in the lanes. The
 *   twiddles between the stages vary with the lane, and are constants of the file. Stage 2 is the
 *   transform of 2 points across each block.
 *   The loop takes one row for each iteration, so any count is legal.
 *
 * Figures, one iteration of the loop: one row
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             38: 22 add/sub, 7 mul, 7 fused multiply-add, 2 sign flips
 *   shuffles               13
 *   loads / stores         6 / 6
 *   values alive at once   9 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 12 --cil-row --cil-bwd --isa avx2 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m256d _M_RE = { -0.0, 0.0, -0.0, 0.0 };  /* negate re lanes: x*(+i) */
static const __m256d _ZW0_c = { 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871 };
static const __m256d _ZW0_s = { -0, 0, -0, 0 };
static const __m256d _ZW1_c = { 0.50000000000000011, 0.50000000000000011, 0.50000000000000011, 0.50000000000000011 };
static const __m256d _ZW1_s = { -0.8660254037844386, 0.8660254037844386, -0.8660254037844386, 0.8660254037844386 };
static const __m256d _ZW2_c = { -0.49999999999999978, -0.49999999999999978, -0.49999999999999978, -0.49999999999999978 };
static const __m256d _ZW2_s = { -0.86602540378443871, 0.86602540378443871, -0.86602540378443871, 0.86602540378443871 };
static const __m256d _ZW3_c = { 1, 1, 0.86602540378443871, 0.86602540378443871 };
static const __m256d _ZW3_s = { -0, 0, -0.49999999999999994, 0.49999999999999994 };
static const __m256d _ZW4_c = { 0.50000000000000011, 0.50000000000000011, 6.123233995736766e-17, 6.123233995736766e-17 };
static const __m256d _ZW4_s = { -0.8660254037844386, 0.8660254037844386, -1, 1 };
static const __m256d _ZW5_c = { -0.49999999999999978, -0.49999999999999978, -0.86602540378443871, -0.86602540378443871 };
static const __m256d _ZW5_s = { -0.86602540378443871, 0.86602540378443871, -0.49999999999999994, 0.49999999999999994 };

__attribute__((target("avx2,fma")))
void radix12_z_row_bwd_avx2(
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
        const __m256d z2 = _mm256_loadu_pd(&zin[2*((size_t)k*Gs + 4)]);
        const __m256d z3 = _mm256_loadu_pd(&zin[2*((size_t)k*Gs + 6)]);
        const __m256d z4 = _mm256_loadu_pd(&zin[2*((size_t)k*Gs + 8)]);
        const __m256d z5 = _mm256_loadu_pd(&zin[2*((size_t)k*Gs + 10)]);
        const __m256d z7 = _mm256_sub_pd(z2, z4);
        const __m256d z6 = _mm256_add_pd(z2, z4);
        const __m256d z8 = _mm256_xor_pd(_mm256_permute_pd(z7, 0x5), _M_RE);
        const __m256d z10 = _mm256_fnmadd_pd(_mm256_set1_pd(0.49999999999999978), z6, z0);
        const __m256d z11 = _mm256_mul_pd(_ZW0_c, z8);
        const __m256d z9 = _mm256_add_pd(z0, z6);
        const __m256d z12 = _mm256_sub_pd(z10, z11);
        const __m256d z13 = _mm256_add_pd(z10, z11);
        const __m256d z15 = _mm256_sub_pd(z3, z5);
        const __m256d z14 = _mm256_add_pd(z3, z5);
        const __m256d z16 = _mm256_xor_pd(_mm256_permute_pd(z15, 0x5), _M_RE);
        const __m256d z18 = _mm256_fnmadd_pd(_mm256_set1_pd(0.49999999999999978), z14, z1);
        const __m256d z19 = _mm256_mul_pd(_ZW0_c, z16);
        const __m256d z20 = _mm256_sub_pd(z18, z19);
        const __m256d z21 = _mm256_add_pd(z18, z19);
        const __m256d z17 = _mm256_add_pd(z1, z14);
        const __m256d z24 = _mm256_fmadd_pd(_ZW1_c, z21, _mm256_mul_pd(_ZW1_s, _mm256_permute_pd(z21, 0x5)));
        const __m256d z27 = _mm256_fmadd_pd(_ZW2_c, z20, _mm256_mul_pd(_ZW2_s, _mm256_permute_pd(z20, 0x5)));
        const __m256d z22 = _mm256_sub_pd(z9, z17);
        const __m256d z23 = _mm256_add_pd(z9, z17);
        const __m256d z25 = _mm256_sub_pd(z13, z24);
        const __m256d z26 = _mm256_add_pd(z13, z24);
        const __m256d z28 = _mm256_sub_pd(z12, z27);
        const __m256d z29 = _mm256_add_pd(z12, z27);
        const __m256d z31 = _mm256_permute2f128_pd(z23, z26, 0x31);
        const __m256d z36 = _mm256_permute2f128_pd(z29, z22, 0x31);
        const __m256d z41 = _mm256_permute2f128_pd(z25, z28, 0x31);
        const __m256d z30 = _mm256_permute2f128_pd(z23, z26, 0x20);
        const __m256d z32 = _mm256_fmadd_pd(_ZW3_c, z31, _mm256_mul_pd(_ZW3_s, _mm256_permute_pd(z31, 0x5)));
        const __m256d z33 = _mm256_sub_pd(z30, z32);
        const __m256d z34 = _mm256_add_pd(z30, z32);
        const __m256d z35 = _mm256_permute2f128_pd(z29, z22, 0x20);
        const __m256d z37 = _mm256_fmadd_pd(_ZW4_c, z36, _mm256_mul_pd(_ZW4_s, _mm256_permute_pd(z36, 0x5)));
        const __m256d z38 = _mm256_sub_pd(z35, z37);
        const __m256d z39 = _mm256_add_pd(z35, z37);
        const __m256d z40 = _mm256_permute2f128_pd(z25, z28, 0x20);
        const __m256d z42 = _mm256_fmadd_pd(_ZW5_c, z41, _mm256_mul_pd(_ZW5_s, _mm256_permute_pd(z41, 0x5)));
        const __m256d z43 = _mm256_sub_pd(z40, z42);
        const __m256d z44 = _mm256_add_pd(z40, z42);
        _mm256_storeu_pd(&zout[2*((size_t)k*OGs + 0)], z34);
        _mm256_storeu_pd(&zout[2*((size_t)k*OGs + 2)], z39);
        _mm256_storeu_pd(&zout[2*((size_t)k*OGs + 4)], z44);
        _mm256_storeu_pd(&zout[2*((size_t)k*OGs + 6)], z33);
        _mm256_storeu_pd(&zout[2*((size_t)k*OGs + 8)], z38);
        _mm256_storeu_pd(&zout[2*((size_t)k*OGs + 10)], z43);
        }
    }
}
