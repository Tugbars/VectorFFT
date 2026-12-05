/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix16_z_row_bwd_avx512 - a 16-point backward DFT of each row of a batch.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   Each of `count` rows is one whole transform of 16 adjacent points: row k starts at zin +
 *   2*k*Gs. Its output goes to the row that starts at zout + 2*k*OGs. Natural order in and out.
 *   No twiddle table: tw_re and tw_im are not used, and neither are Ls and OLs. zout may be zin.
 *   The backward DFT is not normalized.
 *   A lane is a point of the row: the row is 4 adjacent vectors, and nothing is gathered. Stage 1
 *   is the transform of 4 points across those vectors, all lanes alike. Then one transpose of 4 x
 *   4 complex values for each block of 4 registers puts the outputs of stage 1 in the lanes. The
 *   twiddles between the stages vary with the lane, and are constants of the file. Stage 2 is the
 *   transform of 4 points across each block.
 *   The loop takes one row for each iteration, so any count is legal.
 *
 * Figures, one iteration of the loop: one row
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             22: 12 add/sub, 3 mul, 7 fused multiply-add, 0 sign flips
 *   shuffles               15
 *   loads / stores         4 / 4
 *   values alive at once   6 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 16 --cil-row --cil-bwd --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m512d _M_RE = { -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0 };  /* negate re lanes: x*(+i) */
static const __m512d _ZW0_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW0_s = { -1, 1, -1, 1, -1, 1, -1, 1 };
static const __m512d _ZW1_c = { 1, 1, 0.92387953251128674, 0.92387953251128674, 0.70710678118654757, 0.70710678118654757, 0.38268343236508984, 0.38268343236508984 };
static const __m512d _ZW1_s = { -0, 0, -0.38268343236508978, 0.38268343236508978, -0.70710678118654746, 0.70710678118654746, -0.92387953251128674, 0.92387953251128674 };
static const __m512d _ZW2_c = { 1, 1, 0.38268343236508984, 0.38268343236508984, -0.70710678118654746, -0.70710678118654746, -0.92387953251128685, -0.92387953251128685 };
static const __m512d _ZW2_s = { -0, 0, -0.92387953251128674, 0.92387953251128674, -0.70710678118654757, 0.70710678118654757, 0.38268343236508967, -0.38268343236508967 };
static const __m512d _ZW3_c = { 1, 1, 0.70710678118654757, 0.70710678118654757, 6.123233995736766e-17, 6.123233995736766e-17, -0.70710678118654746, -0.70710678118654746 };
static const __m512d _ZW3_s = { -0, 0, -0.70710678118654746, 0.70710678118654746, -1, 1, -0.70710678118654757, 0.70710678118654757 };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix16_z_row_bwd_avx512(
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
        const __m512d z0 = _mm512_loadu_pd(&zin[2*((size_t)k*Gs + 0)]);
        const __m512d z1 = _mm512_loadu_pd(&zin[2*((size_t)k*Gs + 4)]);
        const __m512d z2 = _mm512_loadu_pd(&zin[2*((size_t)k*Gs + 8)]);
        const __m512d z3 = _mm512_loadu_pd(&zin[2*((size_t)k*Gs + 12)]);
        const __m512d z4 = _mm512_sub_pd(z0, z2);
        const __m512d z5 = _mm512_add_pd(z0, z2);
        const __m512d z6 = _mm512_sub_pd(z1, z3);
        const __m512d z7 = _mm512_add_pd(z1, z3);
        const __m512d z8 = _mm512_sub_pd(z5, z7);
        const __m512d z9 = _mm512_add_pd(z5, z7);
        const __m512d z11 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z6, 0x55), z4);
        const __m512d z12 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z6, 0x55), z4);
        const __m512d z14 = _mm512_shuffle_f64x2(z9, z12, 0xDD);
        const __m512d z16 = _mm512_shuffle_f64x2(z8, z11, 0xDD);
        const __m512d z13 = _mm512_shuffle_f64x2(z9, z12, 0x88);
        const __m512d z15 = _mm512_shuffle_f64x2(z8, z11, 0x88);
        const __m512d z19 = _mm512_shuffle_f64x2(z14, z16, 0x88);
        const __m512d z20 = _mm512_shuffle_f64x2(z14, z16, 0xDD);
        const __m512d z18 = _mm512_shuffle_f64x2(z13, z15, 0xDD);
        const __m512d z21 = _mm512_fmadd_pd(_ZW1_c, z19, _mm512_mul_pd(_ZW1_s, _mm512_permute_pd(z19, 0x55)));
        const __m512d z23 = _mm512_fmadd_pd(_ZW2_c, z20, _mm512_mul_pd(_ZW2_s, _mm512_permute_pd(z20, 0x55)));
        const __m512d z17 = _mm512_shuffle_f64x2(z13, z15, 0x88);
        const __m512d z22 = _mm512_fmadd_pd(_ZW3_c, z18, _mm512_mul_pd(_ZW3_s, _mm512_permute_pd(z18, 0x55)));
        const __m512d z26 = _mm512_sub_pd(z21, z23);
        const __m512d z24 = _mm512_sub_pd(z17, z22);
        const __m512d z25 = _mm512_add_pd(z17, z22);
        const __m512d z27 = _mm512_add_pd(z21, z23);
        const __m512d z28 = _mm512_sub_pd(z25, z27);
        const __m512d z29 = _mm512_add_pd(z25, z27);
        const __m512d z31 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z26, 0x55), z24);
        const __m512d z32 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z26, 0x55), z24);
        _mm512_storeu_pd(&zout[2*((size_t)k*OGs + 0)], z29);
        _mm512_storeu_pd(&zout[2*((size_t)k*OGs + 4)], z32);
        _mm512_storeu_pd(&zout[2*((size_t)k*OGs + 8)], z28);
        _mm512_storeu_pd(&zout[2*((size_t)k*OGs + 12)], z31);
        }
    }
}
