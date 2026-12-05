/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix32_z_row_bwd_avx512 - a 32-point backward DFT of each row of a batch.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   Each of `count` rows is one whole transform of 32 adjacent points: row k starts at zin +
 *   2*k*Gs. Its output goes to the row that starts at zout + 2*k*OGs. Natural order in and out.
 *   No twiddle table: tw_re and tw_im are not used, and neither are Ls and OLs. zout may be zin.
 *   The backward DFT is not normalized.
 *   A lane is a point of the row: the row is 8 adjacent vectors, and nothing is gathered. Stage 1
 *   is the transform of 8 points across those vectors, all lanes alike. Then one transpose of 4 x
 *   4 complex values for each block of 4 registers puts the outputs of stage 1 in the lanes. The
 *   twiddles between the stages vary with the lane, and are constants of the file. Stage 2 is the
 *   transform of 4 points across each block.
 *   The loop takes one row for each iteration, so any count is legal.
 *
 * Figures, one iteration of the loop: one row
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             55: 27 add/sub, 6 mul, 21 fused multiply-add, 1 sign flip
 *   shuffles               34
 *   loads / stores         8 / 8
 *   values alive at once   12 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 32 --cil-row --cil-bwd --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m512d _M_RE = { -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0 };  /* negate re lanes: x*(+i) */
static const __m512d _ZW0_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW0_s = { -1, 1, -1, 1, -1, 1, -1, 1 };
static const __m512d _ZW1_c = { 1, 1, 0.98078528040323043, 0.98078528040323043, 0.92387953251128674, 0.92387953251128674, 0.83146961230254524, 0.83146961230254524 };
static const __m512d _ZW1_s = { -0, 0, -0.19509032201612825, 0.19509032201612825, -0.38268343236508978, 0.38268343236508978, -0.55557023301960218, 0.55557023301960218 };
static const __m512d _ZW2_c = { 1, 1, 0.83146961230254524, 0.83146961230254524, 0.38268343236508984, 0.38268343236508984, -0.19509032201612819, -0.19509032201612819 };
static const __m512d _ZW2_s = { -0, 0, -0.55557023301960218, 0.55557023301960218, -0.92387953251128674, 0.92387953251128674, -0.98078528040323043, 0.98078528040323043 };
static const __m512d _ZW3_c = { 0.70710678118654757, 0.70710678118654757, 0.55557023301960229, 0.55557023301960229, 0.38268343236508984, 0.38268343236508984, 0.19509032201612833, 0.19509032201612833 };
static const __m512d _ZW3_s = { -0.70710678118654746, 0.70710678118654746, -0.83146961230254524, 0.83146961230254524, -0.92387953251128674, 0.92387953251128674, -0.98078528040323043, 0.98078528040323043 };
static const __m512d _ZW4_c = { -0.70710678118654746, -0.70710678118654746, -0.98078528040323043, -0.98078528040323043, -0.92387953251128685, -0.92387953251128685, -0.55557023301960218, -0.55557023301960218 };
static const __m512d _ZW4_s = { -0.70710678118654757, 0.70710678118654757, -0.19509032201612861, 0.19509032201612861, 0.38268343236508967, -0.38268343236508967, 0.83146961230254524, -0.83146961230254524 };
static const __m512d _ZW5_c = { 1, 1, 0.92387953251128674, 0.92387953251128674, 0.70710678118654757, 0.70710678118654757, 0.38268343236508984, 0.38268343236508984 };
static const __m512d _ZW5_s = { -0, 0, -0.38268343236508978, 0.38268343236508978, -0.70710678118654746, 0.70710678118654746, -0.92387953251128674, 0.92387953251128674 };
static const __m512d _ZW6_c = { 6.123233995736766e-17, 6.123233995736766e-17, -0.38268343236508973, -0.38268343236508973, -0.70710678118654746, -0.70710678118654746, -0.92387953251128674, -0.92387953251128674 };
static const __m512d _ZW6_s = { -1, 1, -0.92387953251128674, 0.92387953251128674, -0.70710678118654757, 0.70710678118654757, -0.38268343236508989, 0.38268343236508989 };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix32_z_row_bwd_avx512(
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
        const __m512d z4 = _mm512_loadu_pd(&zin[2*((size_t)k*Gs + 16)]);
        const __m512d z5 = _mm512_loadu_pd(&zin[2*((size_t)k*Gs + 20)]);
        const __m512d z6 = _mm512_loadu_pd(&zin[2*((size_t)k*Gs + 24)]);
        const __m512d z7 = _mm512_loadu_pd(&zin[2*((size_t)k*Gs + 28)]);
        const __m512d z8 = _mm512_sub_pd(z0, z4);
        const __m512d z9 = _mm512_add_pd(z0, z4);
        const __m512d z17 = _mm512_sub_pd(z1, z5);
        const __m512d z18 = _mm512_add_pd(z1, z5);
        const __m512d z10 = _mm512_sub_pd(z2, z6);
        const __m512d z11 = _mm512_add_pd(z2, z6);
        const __m512d z12 = _mm512_sub_pd(z9, z11);
        const __m512d z13 = _mm512_add_pd(z9, z11);
        const __m512d z15 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z10, 0x55), z8);
        const __m512d z16 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z10, 0x55), z8);
        const __m512d z19 = _mm512_sub_pd(z3, z7);
        const __m512d z20 = _mm512_add_pd(z3, z7);
        const __m512d z24 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z19, 0x55), z17);
        const __m512d z25 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z19, 0x55), z17);
        const __m512d z21 = _mm512_sub_pd(z18, z20);
        const __m512d z35 = _mm512_xor_pd(_mm512_permute_pd(z24, 0x55), _M_RE);
        const __m512d z22 = _mm512_add_pd(z18, z20);
        const __m512d z29 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z25, 0x55), z25);
        const __m512d z36 = _mm512_sub_pd(z35, z24);
        const __m512d z26 = _mm512_sub_pd(z13, z22);
        const __m512d z27 = _mm512_add_pd(z13, z22);
        const __m512d z30 = _mm512_fnmadd_pd(_mm512_set1_pd(0.70710678118654757), z29, z16);
        const __m512d z31 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654757), z29, z16);
        const __m512d z33 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z21, 0x55), z12);
        const __m512d z34 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z21, 0x55), z12);
        const __m512d z37 = _mm512_fnmadd_pd(_mm512_set1_pd(0.70710678118654757), z36, z15);
        const __m512d z38 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654757), z36, z15);
        const __m512d z40 = _mm512_shuffle_f64x2(z27, z31, 0xDD);
        const __m512d z42 = _mm512_shuffle_f64x2(z34, z38, 0xDD);
        const __m512d z60 = _mm512_shuffle_f64x2(z26, z30, 0xDD);
        const __m512d z62 = _mm512_shuffle_f64x2(z33, z37, 0xDD);
        const __m512d z39 = _mm512_shuffle_f64x2(z27, z31, 0x88);
        const __m512d z41 = _mm512_shuffle_f64x2(z34, z38, 0x88);
        const __m512d z59 = _mm512_shuffle_f64x2(z26, z30, 0x88);
        const __m512d z61 = _mm512_shuffle_f64x2(z33, z37, 0x88);
        const __m512d z45 = _mm512_shuffle_f64x2(z40, z42, 0x88);
        const __m512d z46 = _mm512_shuffle_f64x2(z40, z42, 0xDD);
        const __m512d z65 = _mm512_shuffle_f64x2(z60, z62, 0x88);
        const __m512d z66 = _mm512_shuffle_f64x2(z60, z62, 0xDD);
        const __m512d z44 = _mm512_shuffle_f64x2(z39, z41, 0xDD);
        const __m512d z47 = _mm512_fmadd_pd(_ZW1_c, z45, _mm512_mul_pd(_ZW1_s, _mm512_permute_pd(z45, 0x55)));
        const __m512d z49 = _mm512_fmadd_pd(_ZW2_c, z46, _mm512_mul_pd(_ZW2_s, _mm512_permute_pd(z46, 0x55)));
        const __m512d z64 = _mm512_shuffle_f64x2(z59, z61, 0xDD);
        const __m512d z67 = _mm512_fmadd_pd(_ZW3_c, z65, _mm512_mul_pd(_ZW3_s, _mm512_permute_pd(z65, 0x55)));
        const __m512d z69 = _mm512_fmadd_pd(_ZW4_c, z66, _mm512_mul_pd(_ZW4_s, _mm512_permute_pd(z66, 0x55)));
        const __m512d z43 = _mm512_shuffle_f64x2(z39, z41, 0x88);
        const __m512d z48 = _mm512_fmadd_pd(_ZW5_c, z44, _mm512_mul_pd(_ZW5_s, _mm512_permute_pd(z44, 0x55)));
        const __m512d z63 = _mm512_shuffle_f64x2(z59, z61, 0x88);
        const __m512d z68 = _mm512_fmadd_pd(_ZW6_c, z64, _mm512_mul_pd(_ZW6_s, _mm512_permute_pd(z64, 0x55)));
        const __m512d z52 = _mm512_sub_pd(z47, z49);
        const __m512d z72 = _mm512_sub_pd(z67, z69);
        const __m512d z50 = _mm512_sub_pd(z43, z48);
        const __m512d z51 = _mm512_add_pd(z43, z48);
        const __m512d z53 = _mm512_add_pd(z47, z49);
        const __m512d z54 = _mm512_sub_pd(z51, z53);
        const __m512d z55 = _mm512_add_pd(z51, z53);
        const __m512d z57 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z52, 0x55), z50);
        const __m512d z58 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z52, 0x55), z50);
        const __m512d z70 = _mm512_sub_pd(z63, z68);
        const __m512d z71 = _mm512_add_pd(z63, z68);
        const __m512d z73 = _mm512_add_pd(z67, z69);
        const __m512d z74 = _mm512_sub_pd(z71, z73);
        const __m512d z75 = _mm512_add_pd(z71, z73);
        const __m512d z77 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z72, 0x55), z70);
        const __m512d z78 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z72, 0x55), z70);
        _mm512_storeu_pd(&zout[2*((size_t)k*OGs + 0)], z55);
        _mm512_storeu_pd(&zout[2*((size_t)k*OGs + 4)], z75);
        _mm512_storeu_pd(&zout[2*((size_t)k*OGs + 8)], z58);
        _mm512_storeu_pd(&zout[2*((size_t)k*OGs + 12)], z78);
        _mm512_storeu_pd(&zout[2*((size_t)k*OGs + 16)], z54);
        _mm512_storeu_pd(&zout[2*((size_t)k*OGs + 20)], z74);
        _mm512_storeu_pd(&zout[2*((size_t)k*OGs + 24)], z57);
        _mm512_storeu_pd(&zout[2*((size_t)k*OGs + 28)], z77);
        }
    }
}
