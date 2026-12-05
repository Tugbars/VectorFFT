/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix64_z_row_bwd_avx512 - a 64-point backward DFT of each row of a batch.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   Each of `count` rows is one whole transform of 64 adjacent points: row k starts at zin +
 *   2*k*Gs. Its output goes to the row that starts at zout + 2*k*OGs. Natural order in and out.
 *   No twiddle table: tw_re and tw_im are not used, and neither are Ls and OLs. zout may be zin.
 *   The backward DFT is not normalized.
 *   A lane is a point of the row: the row is 16 adjacent vectors, and nothing is gathered. Stage
 *   1 is the transform of 16 points across those vectors, all lanes alike. Then one transpose of
 *   4 x 4 complex values for each block of 4 registers puts the outputs of stage 1 in the lanes.
 *   The twiddles between the stages vary with the lane, and are constants of the file. Stage 2 is
 *   the transform of 4 points across each block.
 *   The loop takes one row for each iteration, so any count is legal.
 *
 * Figures, one iteration of the loop: one row
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             137: 65 add/sub, 16 mul, 53 fused multiply-add, 3 sign flips
 *   shuffles               76
 *   loads / stores         16 / 16
 *   values alive at once   24 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 64 --cil-row --cil-bwd --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m512d _M_RE = { -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0 };  /* negate re lanes: x*(+i) */
static const __m512d _ZW0_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW0_s = { -1, 1, -1, 1, -1, 1, -1, 1 };
static const __m512d _ZW1_c = { 0.92387953251128674, 0.92387953251128674, 0.92387953251128674, 0.92387953251128674, 0.92387953251128674, 0.92387953251128674, 0.92387953251128674, 0.92387953251128674 };
static const __m512d _ZW1_s = { -0.38268343236508978, 0.38268343236508978, -0.38268343236508978, 0.38268343236508978, -0.38268343236508978, 0.38268343236508978, -0.38268343236508978, 0.38268343236508978 };
static const __m512d _ZW10_c = { -0.70710678118654746, -0.70710678118654746, -0.88192126434835494, -0.88192126434835494, -0.98078528040323043, -0.98078528040323043, -0.99518472667219693, -0.99518472667219693 };
static const __m512d _ZW10_s = { -0.70710678118654757, 0.70710678118654757, -0.47139673682599786, 0.47139673682599786, -0.19509032201612861, 0.19509032201612861, 0.09801714032956059, -0.09801714032956059 };
static const __m512d _ZW11_c = { 0.38268343236508984, 0.38268343236508984, 0.29028467725446233, 0.29028467725446233, 0.19509032201612833, 0.19509032201612833, 0.09801714032956077, 0.09801714032956077 };
static const __m512d _ZW11_s = { -0.92387953251128674, 0.92387953251128674, -0.95694033573220894, 0.95694033573220894, -0.98078528040323043, 0.98078528040323043, -0.99518472667219682, 0.99518472667219682 };
static const __m512d _ZW12_c = { -0.92387953251128685, -0.92387953251128685, -0.7730104533627371, -0.7730104533627371, -0.55557023301960218, -0.55557023301960218, -0.29028467725446244, -0.29028467725446244 };
static const __m512d _ZW12_s = { 0.38268343236508967, -0.38268343236508967, 0.63439328416364527, -0.63439328416364527, 0.83146961230254524, -0.83146961230254524, 0.95694033573220882, -0.95694033573220882 };
static const __m512d _ZW13_c = { 1, 1, 0.98078528040323043, 0.98078528040323043, 0.92387953251128674, 0.92387953251128674, 0.83146961230254524, 0.83146961230254524 };
static const __m512d _ZW13_s = { -0, 0, -0.19509032201612825, 0.19509032201612825, -0.38268343236508978, 0.38268343236508978, -0.55557023301960218, 0.55557023301960218 };
static const __m512d _ZW14_c = { 0.70710678118654757, 0.70710678118654757, 0.55557023301960229, 0.55557023301960229, 0.38268343236508984, 0.38268343236508984, 0.19509032201612833, 0.19509032201612833 };
static const __m512d _ZW14_s = { -0.70710678118654746, 0.70710678118654746, -0.83146961230254524, 0.83146961230254524, -0.92387953251128674, 0.92387953251128674, -0.98078528040323043, 0.98078528040323043 };
static const __m512d _ZW15_c = { 6.123233995736766e-17, 6.123233995736766e-17, -0.19509032201612819, -0.19509032201612819, -0.38268343236508973, -0.38268343236508973, -0.55557023301960196, -0.55557023301960196 };
static const __m512d _ZW15_s = { -1, 1, -0.98078528040323043, 0.98078528040323043, -0.92387953251128674, 0.92387953251128674, -0.83146961230254546, 0.83146961230254546 };
static const __m512d _ZW16_c = { -0.70710678118654746, -0.70710678118654746, -0.83146961230254535, -0.83146961230254535, -0.92387953251128674, -0.92387953251128674, -0.98078528040323043, -0.98078528040323043 };
static const __m512d _ZW16_s = { -0.70710678118654757, 0.70710678118654757, -0.55557023301960218, 0.55557023301960218, -0.38268343236508989, 0.38268343236508989, -0.19509032201612861, 0.19509032201612861 };
static const __m512d _ZW2_c = { 0.38268343236508984, 0.38268343236508984, 0.38268343236508984, 0.38268343236508984, 0.38268343236508984, 0.38268343236508984, 0.38268343236508984, 0.38268343236508984 };
static const __m512d _ZW2_s = { -0.92387953251128674, 0.92387953251128674, -0.92387953251128674, 0.92387953251128674, -0.92387953251128674, 0.92387953251128674, -0.92387953251128674, 0.92387953251128674 };
static const __m512d _ZW3_c = { -0.38268343236508973, -0.38268343236508973, -0.38268343236508973, -0.38268343236508973, -0.38268343236508973, -0.38268343236508973, -0.38268343236508973, -0.38268343236508973 };
static const __m512d _ZW3_s = { -0.92387953251128674, 0.92387953251128674, -0.92387953251128674, 0.92387953251128674, -0.92387953251128674, 0.92387953251128674, -0.92387953251128674, 0.92387953251128674 };
static const __m512d _ZW4_c = { -0.92387953251128674, -0.92387953251128674, -0.92387953251128674, -0.92387953251128674, -0.92387953251128674, -0.92387953251128674, -0.92387953251128674, -0.92387953251128674 };
static const __m512d _ZW4_s = { -0.38268343236508989, 0.38268343236508989, -0.38268343236508989, 0.38268343236508989, -0.38268343236508989, 0.38268343236508989, -0.38268343236508989, 0.38268343236508989 };
static const __m512d _ZW5_c = { 1, 1, 0.99518472667219693, 0.99518472667219693, 0.98078528040323043, 0.98078528040323043, 0.95694033573220882, 0.95694033573220882 };
static const __m512d _ZW5_s = { -0, 0, -0.098017140329560604, 0.098017140329560604, -0.19509032201612825, 0.19509032201612825, -0.29028467725446233, 0.29028467725446233 };
static const __m512d _ZW6_c = { 1, 1, 0.95694033573220882, 0.95694033573220882, 0.83146961230254524, 0.83146961230254524, 0.63439328416364549, 0.63439328416364549 };
static const __m512d _ZW6_s = { -0, 0, -0.29028467725446233, 0.29028467725446233, -0.55557023301960218, 0.55557023301960218, -0.77301045336273699, 0.77301045336273699 };
static const __m512d _ZW7_c = { 0.92387953251128674, 0.92387953251128674, 0.88192126434835505, 0.88192126434835505, 0.83146961230254524, 0.83146961230254524, 0.77301045336273699, 0.77301045336273699 };
static const __m512d _ZW7_s = { -0.38268343236508978, 0.38268343236508978, -0.47139673682599764, 0.47139673682599764, -0.55557023301960218, 0.55557023301960218, -0.63439328416364549, 0.63439328416364549 };
static const __m512d _ZW8_c = { 0.38268343236508984, 0.38268343236508984, 0.09801714032956077, 0.09801714032956077, -0.19509032201612819, -0.19509032201612819, -0.4713967368259977, -0.4713967368259977 };
static const __m512d _ZW8_s = { -0.92387953251128674, 0.92387953251128674, -0.99518472667219682, 0.99518472667219682, -0.98078528040323043, 0.98078528040323043, -0.88192126434835505, 0.88192126434835505 };
static const __m512d _ZW9_c = { 0.70710678118654757, 0.70710678118654757, 0.63439328416364549, 0.63439328416364549, 0.55557023301960229, 0.55557023301960229, 0.47139673682599781, 0.47139673682599781 };
static const __m512d _ZW9_s = { -0.70710678118654746, 0.70710678118654746, -0.77301045336273699, 0.77301045336273699, -0.83146961230254524, 0.83146961230254524, -0.88192126434835494, 0.88192126434835494 };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix64_z_row_bwd_avx512(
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
        const __m512d z8 = _mm512_loadu_pd(&zin[2*((size_t)k*Gs + 32)]);
        const __m512d z9 = _mm512_loadu_pd(&zin[2*((size_t)k*Gs + 36)]);
        const __m512d z10 = _mm512_loadu_pd(&zin[2*((size_t)k*Gs + 40)]);
        const __m512d z11 = _mm512_loadu_pd(&zin[2*((size_t)k*Gs + 44)]);
        const __m512d z12 = _mm512_loadu_pd(&zin[2*((size_t)k*Gs + 48)]);
        const __m512d z13 = _mm512_loadu_pd(&zin[2*((size_t)k*Gs + 52)]);
        const __m512d z14 = _mm512_loadu_pd(&zin[2*((size_t)k*Gs + 56)]);
        const __m512d z15 = _mm512_loadu_pd(&zin[2*((size_t)k*Gs + 60)]);
        const __m512d z16 = _mm512_sub_pd(z0, z8);
        const __m512d z17 = _mm512_add_pd(z0, z8);
        const __m512d z48 = _mm512_add_pd(z1, z9);
        const __m512d z47 = _mm512_sub_pd(z1, z9);
        const __m512d z25 = _mm512_sub_pd(z2, z10);
        const __m512d z26 = _mm512_add_pd(z2, z10);
        const __m512d z56 = _mm512_sub_pd(z3, z11);
        const __m512d z57 = _mm512_add_pd(z3, z11);
        const __m512d z18 = _mm512_sub_pd(z4, z12);
        const __m512d z19 = _mm512_add_pd(z4, z12);
        const __m512d z20 = _mm512_sub_pd(z17, z19);
        const __m512d z21 = _mm512_add_pd(z17, z19);
        const __m512d z23 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z18, 0x55), z16);
        const __m512d z24 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z18, 0x55), z16);
        const __m512d z49 = _mm512_sub_pd(z5, z13);
        const __m512d z50 = _mm512_add_pd(z5, z13);
        const __m512d z51 = _mm512_sub_pd(z48, z50);
        const __m512d z52 = _mm512_add_pd(z48, z50);
        const __m512d z54 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z49, 0x55), z47);
        const __m512d z55 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z49, 0x55), z47);
        const __m512d z27 = _mm512_sub_pd(z6, z14);
        const __m512d z28 = _mm512_add_pd(z6, z14);
        const __m512d z32 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z27, 0x55), z25);
        const __m512d z33 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z27, 0x55), z25);
        const __m512d z29 = _mm512_sub_pd(z26, z28);
        const __m512d z43 = _mm512_xor_pd(_mm512_permute_pd(z32, 0x55), _M_RE);
        const __m512d z30 = _mm512_add_pd(z26, z28);
        const __m512d z37 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z33, 0x55), z33);
        const __m512d z44 = _mm512_sub_pd(z43, z32);
        const __m512d z34 = _mm512_sub_pd(z21, z30);
        const __m512d z35 = _mm512_add_pd(z21, z30);
        const __m512d z38 = _mm512_fnmadd_pd(_mm512_set1_pd(0.70710678118654757), z37, z24);
        const __m512d z39 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654757), z37, z24);
        const __m512d z41 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z29, 0x55), z20);
        const __m512d z42 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z29, 0x55), z20);
        const __m512d z45 = _mm512_fnmadd_pd(_mm512_set1_pd(0.70710678118654757), z44, z23);
        const __m512d z46 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654757), z44, z23);
        const __m512d z58 = _mm512_sub_pd(z7, z15);
        const __m512d z59 = _mm512_add_pd(z7, z15);
        const __m512d z60 = _mm512_sub_pd(z57, z59);
        const __m512d z63 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z58, 0x55), z56);
        const __m512d z64 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z58, 0x55), z56);
        const __m512d z74 = _mm512_xor_pd(_mm512_permute_pd(z63, 0x55), _M_RE);
        const __m512d z61 = _mm512_add_pd(z57, z59);
        const __m512d z68 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z64, 0x55), z64);
        const __m512d z72 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z60, 0x55), z51);
        const __m512d z73 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z60, 0x55), z51);
        const __m512d z75 = _mm512_sub_pd(z74, z63);
        const __m512d z65 = _mm512_sub_pd(z52, z61);
        const __m512d z69 = _mm512_fnmadd_pd(_mm512_set1_pd(0.70710678118654757), z68, z55);
        const __m512d z70 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654757), z68, z55);
        const __m512d z76 = _mm512_fnmadd_pd(_mm512_set1_pd(0.70710678118654757), z75, z54);
        const __m512d z77 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654757), z75, z54);
        const __m512d z96 = _mm512_xor_pd(_mm512_permute_pd(z72, 0x55), _M_RE);
        const __m512d z66 = _mm512_add_pd(z52, z61);
        const __m512d z80 = _mm512_fmadd_pd(_ZW1_c, z70, _mm512_mul_pd(_ZW1_s, _mm512_permute_pd(z70, 0x55)));
        const __m512d z87 = _mm512_fmadd_pd(_ZW2_c, z77, _mm512_mul_pd(_ZW2_s, _mm512_permute_pd(z77, 0x55)));
        const __m512d z93 = _mm512_fmadd_pd(_ZW3_c, z69, _mm512_mul_pd(_ZW3_s, _mm512_permute_pd(z69, 0x55)));
        const __m512d z100 = _mm512_fmadd_pd(_ZW4_c, z76, _mm512_mul_pd(_ZW4_s, _mm512_permute_pd(z76, 0x55)));
        const __m512d z84 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z73, 0x55), z73);
        const __m512d z97 = _mm512_sub_pd(z96, z72);
        const __m512d z78 = _mm512_sub_pd(z35, z66);
        const __m512d z79 = _mm512_add_pd(z35, z66);
        const __m512d z81 = _mm512_sub_pd(z39, z80);
        const __m512d z82 = _mm512_add_pd(z39, z80);
        const __m512d z85 = _mm512_fnmadd_pd(_mm512_set1_pd(0.70710678118654757), z84, z42);
        const __m512d z86 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654757), z84, z42);
        const __m512d z88 = _mm512_sub_pd(z46, z87);
        const __m512d z89 = _mm512_add_pd(z46, z87);
        const __m512d z91 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z65, 0x55), z34);
        const __m512d z92 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z65, 0x55), z34);
        const __m512d z94 = _mm512_sub_pd(z38, z93);
        const __m512d z95 = _mm512_add_pd(z38, z93);
        const __m512d z98 = _mm512_fnmadd_pd(_mm512_set1_pd(0.70710678118654757), z97, z41);
        const __m512d z99 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654757), z97, z41);
        const __m512d z101 = _mm512_sub_pd(z45, z100);
        const __m512d z102 = _mm512_add_pd(z45, z100);
        const __m512d z104 = _mm512_shuffle_f64x2(z79, z82, 0xDD);
        const __m512d z106 = _mm512_shuffle_f64x2(z86, z89, 0xDD);
        const __m512d z124 = _mm512_shuffle_f64x2(z92, z95, 0xDD);
        const __m512d z126 = _mm512_shuffle_f64x2(z99, z102, 0xDD);
        const __m512d z144 = _mm512_shuffle_f64x2(z78, z81, 0xDD);
        const __m512d z146 = _mm512_shuffle_f64x2(z85, z88, 0xDD);
        const __m512d z164 = _mm512_shuffle_f64x2(z91, z94, 0xDD);
        const __m512d z166 = _mm512_shuffle_f64x2(z98, z101, 0xDD);
        const __m512d z103 = _mm512_shuffle_f64x2(z79, z82, 0x88);
        const __m512d z105 = _mm512_shuffle_f64x2(z86, z89, 0x88);
        const __m512d z123 = _mm512_shuffle_f64x2(z92, z95, 0x88);
        const __m512d z125 = _mm512_shuffle_f64x2(z99, z102, 0x88);
        const __m512d z143 = _mm512_shuffle_f64x2(z78, z81, 0x88);
        const __m512d z145 = _mm512_shuffle_f64x2(z85, z88, 0x88);
        const __m512d z163 = _mm512_shuffle_f64x2(z91, z94, 0x88);
        const __m512d z165 = _mm512_shuffle_f64x2(z98, z101, 0x88);
        const __m512d z109 = _mm512_shuffle_f64x2(z104, z106, 0x88);
        const __m512d z110 = _mm512_shuffle_f64x2(z104, z106, 0xDD);
        const __m512d z129 = _mm512_shuffle_f64x2(z124, z126, 0x88);
        const __m512d z130 = _mm512_shuffle_f64x2(z124, z126, 0xDD);
        const __m512d z149 = _mm512_shuffle_f64x2(z144, z146, 0x88);
        const __m512d z150 = _mm512_shuffle_f64x2(z144, z146, 0xDD);
        const __m512d z169 = _mm512_shuffle_f64x2(z164, z166, 0x88);
        const __m512d z170 = _mm512_shuffle_f64x2(z164, z166, 0xDD);
        const __m512d z108 = _mm512_shuffle_f64x2(z103, z105, 0xDD);
        const __m512d z111 = _mm512_fmadd_pd(_ZW5_c, z109, _mm512_mul_pd(_ZW5_s, _mm512_permute_pd(z109, 0x55)));
        const __m512d z113 = _mm512_fmadd_pd(_ZW6_c, z110, _mm512_mul_pd(_ZW6_s, _mm512_permute_pd(z110, 0x55)));
        const __m512d z128 = _mm512_shuffle_f64x2(z123, z125, 0xDD);
        const __m512d z131 = _mm512_fmadd_pd(_ZW7_c, z129, _mm512_mul_pd(_ZW7_s, _mm512_permute_pd(z129, 0x55)));
        const __m512d z133 = _mm512_fmadd_pd(_ZW8_c, z130, _mm512_mul_pd(_ZW8_s, _mm512_permute_pd(z130, 0x55)));
        const __m512d z148 = _mm512_shuffle_f64x2(z143, z145, 0xDD);
        const __m512d z151 = _mm512_fmadd_pd(_ZW9_c, z149, _mm512_mul_pd(_ZW9_s, _mm512_permute_pd(z149, 0x55)));
        const __m512d z153 = _mm512_fmadd_pd(_ZW10_c, z150, _mm512_mul_pd(_ZW10_s, _mm512_permute_pd(z150, 0x55)));
        const __m512d z168 = _mm512_shuffle_f64x2(z163, z165, 0xDD);
        const __m512d z171 = _mm512_fmadd_pd(_ZW11_c, z169, _mm512_mul_pd(_ZW11_s, _mm512_permute_pd(z169, 0x55)));
        const __m512d z173 = _mm512_fmadd_pd(_ZW12_c, z170, _mm512_mul_pd(_ZW12_s, _mm512_permute_pd(z170, 0x55)));
        const __m512d z107 = _mm512_shuffle_f64x2(z103, z105, 0x88);
        const __m512d z112 = _mm512_fmadd_pd(_ZW13_c, z108, _mm512_mul_pd(_ZW13_s, _mm512_permute_pd(z108, 0x55)));
        const __m512d z127 = _mm512_shuffle_f64x2(z123, z125, 0x88);
        const __m512d z132 = _mm512_fmadd_pd(_ZW14_c, z128, _mm512_mul_pd(_ZW14_s, _mm512_permute_pd(z128, 0x55)));
        const __m512d z147 = _mm512_shuffle_f64x2(z143, z145, 0x88);
        const __m512d z152 = _mm512_fmadd_pd(_ZW15_c, z148, _mm512_mul_pd(_ZW15_s, _mm512_permute_pd(z148, 0x55)));
        const __m512d z167 = _mm512_shuffle_f64x2(z163, z165, 0x88);
        const __m512d z172 = _mm512_fmadd_pd(_ZW16_c, z168, _mm512_mul_pd(_ZW16_s, _mm512_permute_pd(z168, 0x55)));
        const __m512d z116 = _mm512_sub_pd(z111, z113);
        const __m512d z136 = _mm512_sub_pd(z131, z133);
        const __m512d z156 = _mm512_sub_pd(z151, z153);
        const __m512d z176 = _mm512_sub_pd(z171, z173);
        const __m512d z114 = _mm512_sub_pd(z107, z112);
        const __m512d z115 = _mm512_add_pd(z107, z112);
        const __m512d z117 = _mm512_add_pd(z111, z113);
        const __m512d z118 = _mm512_sub_pd(z115, z117);
        const __m512d z119 = _mm512_add_pd(z115, z117);
        const __m512d z121 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z116, 0x55), z114);
        const __m512d z122 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z116, 0x55), z114);
        const __m512d z134 = _mm512_sub_pd(z127, z132);
        const __m512d z135 = _mm512_add_pd(z127, z132);
        const __m512d z137 = _mm512_add_pd(z131, z133);
        const __m512d z138 = _mm512_sub_pd(z135, z137);
        const __m512d z139 = _mm512_add_pd(z135, z137);
        const __m512d z141 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z136, 0x55), z134);
        const __m512d z142 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z136, 0x55), z134);
        const __m512d z154 = _mm512_sub_pd(z147, z152);
        const __m512d z155 = _mm512_add_pd(z147, z152);
        const __m512d z157 = _mm512_add_pd(z151, z153);
        const __m512d z158 = _mm512_sub_pd(z155, z157);
        const __m512d z159 = _mm512_add_pd(z155, z157);
        const __m512d z161 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z156, 0x55), z154);
        const __m512d z162 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z156, 0x55), z154);
        const __m512d z174 = _mm512_sub_pd(z167, z172);
        const __m512d z175 = _mm512_add_pd(z167, z172);
        const __m512d z177 = _mm512_add_pd(z171, z173);
        const __m512d z178 = _mm512_sub_pd(z175, z177);
        const __m512d z179 = _mm512_add_pd(z175, z177);
        const __m512d z181 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z176, 0x55), z174);
        const __m512d z182 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z176, 0x55), z174);
        _mm512_storeu_pd(&zout[2*((size_t)k*OGs + 0)], z119);
        _mm512_storeu_pd(&zout[2*((size_t)k*OGs + 4)], z139);
        _mm512_storeu_pd(&zout[2*((size_t)k*OGs + 8)], z159);
        _mm512_storeu_pd(&zout[2*((size_t)k*OGs + 12)], z179);
        _mm512_storeu_pd(&zout[2*((size_t)k*OGs + 16)], z122);
        _mm512_storeu_pd(&zout[2*((size_t)k*OGs + 20)], z142);
        _mm512_storeu_pd(&zout[2*((size_t)k*OGs + 24)], z162);
        _mm512_storeu_pd(&zout[2*((size_t)k*OGs + 28)], z182);
        _mm512_storeu_pd(&zout[2*((size_t)k*OGs + 32)], z118);
        _mm512_storeu_pd(&zout[2*((size_t)k*OGs + 36)], z138);
        _mm512_storeu_pd(&zout[2*((size_t)k*OGs + 40)], z158);
        _mm512_storeu_pd(&zout[2*((size_t)k*OGs + 44)], z178);
        _mm512_storeu_pd(&zout[2*((size_t)k*OGs + 48)], z121);
        _mm512_storeu_pd(&zout[2*((size_t)k*OGs + 52)], z141);
        _mm512_storeu_pd(&zout[2*((size_t)k*OGs + 56)], z161);
        _mm512_storeu_pd(&zout[2*((size_t)k*OGs + 60)], z181);
        }
    }
}
