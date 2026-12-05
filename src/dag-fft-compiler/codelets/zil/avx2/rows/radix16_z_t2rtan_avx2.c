/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix16_z_t2rtan_fwd_avx2 - a 16-point forward DFT with twiddles.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns k: leg l, for l = 1..15, is multiplied by its twiddle, and then
 *   the forward DFT of the 16 legs zin[2*(l*Ls + k)] is taken. Output p of column k goes to
 *   zout[2*(p*OLs + k)]. zout may be zin: an iteration loads all its inputs before it stores.
 *   tw_re is a stream of twiddle records, one set for each group of 2 columns: for each leg 1..15
 *   one record of 8 values, the cosines of the columns, each twice, and then their sines with
 *   alternating sign, [c c ..][-s +s ..]. A set is 120 values, and the kernel reads the set of
 *   its group of columns. A twiddle costs one fused multiply-add and one swap of the real and the
 *   imaginary parts. tw_im is not used.
 *   One call runs count / Ls rows: `count` is the total number of columns, the rows times Ls, and
 *   Ls is both the stride between the legs and the number of columns of a row. A row of the input
 *   starts Gs after the one before it, and a row of the output OGs after.
 *   Any count of at least 1. The main loop takes 2 columns for each iteration; what it leaves:
 *   one column at a time in 128-bit vectors.
 *   Tangent form: a rotation by a twiddle is taken as cos x (1 + i tan), so that the shear by the
 *   tangent is one fused multiply-add and the cosine is folded into the fused multiply-adds of
 *   the next butterfly. The butterflies then have no add or subtract without a multiply.
 *
 * Figures, one iteration of the main loop: 2 columns
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             104: 30 add/sub, 15 mul, 59 fused multiply-add, 0 sign flips
 *   shuffles               39
 *   loads / stores         46 / 16
 *   values alive at once   18 at most, in the order written
 *   stack, GCC 16.2 -O3    9 stores, 8 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 16 --cil-t2 --cil-tangent --cil-rowloop --cil-form-tag --isa avx2 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m256d _M_IM = { 0.0, -0.0, 0.0, -0.0 };  /* negate im lanes: x*(-i) */
static const __m128d _M_IM_n = { 0.0, -0.0 };  /* tail twin */
static const __m256d _ZW0_c = { 1, 1, 1, 1 };
static const __m256d _ZW0_s = { -1, 1, -1, 1 };
static const __m256d _ZW1_c = { 1, 1, 1, 1 };
static const __m256d _ZW1_s = { 1, -1, 1, -1 };
static const __m128d _ZW10_c = { 1, 1 };
static const __m128d _ZW10_s = { -2.4142135623730954, 2.4142135623730954 };
static const __m128d _ZW11_c = { 1, 1 };
static const __m128d _ZW11_s = { -0.4142135623730952, 0.4142135623730952 };
static const __m256d _ZW2_c = { 1, 1, 1, 1 };
static const __m256d _ZW2_s = { 0.41421356237309503, -0.41421356237309503, 0.41421356237309503, -0.41421356237309503 };
static const __m256d _ZW3_c = { 1, 1, 1, 1 };
static const __m256d _ZW3_s = { 2.4142135623730949, -2.4142135623730949, 2.4142135623730949, -2.4142135623730949 };
static const __m256d _ZW4_c = { 1, 1, 1, 1 };
static const __m256d _ZW4_s = { -2.4142135623730954, 2.4142135623730954, -2.4142135623730954, 2.4142135623730954 };
static const __m256d _ZW5_c = { 1, 1, 1, 1 };
static const __m256d _ZW5_s = { -0.4142135623730952, 0.4142135623730952, -0.4142135623730952, 0.4142135623730952 };
static const __m128d _ZW6_c = { 1, 1 };
static const __m128d _ZW6_s = { -1, 1 };
static const __m128d _ZW7_c = { 1, 1 };
static const __m128d _ZW7_s = { 1, -1 };
static const __m128d _ZW8_c = { 1, 1 };
static const __m128d _ZW8_s = { 0.41421356237309503, -0.41421356237309503 };
static const __m128d _ZW9_c = { 1, 1 };
static const __m128d _ZW9_s = { 2.4142135623730949, -2.4142135623730949 };

__attribute__((target("avx2,fma")))
void radix16_z_t2rtan_fwd_avx2(
    const double *            zin,
    const double *            zin_unused,
    double       *            zout,
    double       *            zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im; (void)Gs; (void)OGs;
    const size_t rows_ = count / Ls, cnt_ = Ls;   /* the ROW LOOP: rows x Ls lanes, in pitch Gs, out pitch OGs */
    for (size_t r_ = 0; r_ < rows_; r_++) {
    size_t k = 0;
    for (; k + 2 <= cnt_; k += 2) {
        const double *twp = tw_re + (k / 2) * (size_t)120;
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m256d z3 = _mm256_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m256d z5 = _mm256_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m256d z7 = _mm256_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m256d z9 = _mm256_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m256d z11 = _mm256_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m256d z13 = _mm256_loadu_pd(&zin[2*((size_t)7*Ls + k)]);
        const __m256d z15 = _mm256_loadu_pd(&zin[2*((size_t)8*Ls + k)]);
        const __m256d z17 = _mm256_loadu_pd(&zin[2*((size_t)9*Ls + k)]);
        const __m256d z19 = _mm256_loadu_pd(&zin[2*((size_t)10*Ls + k)]);
        const __m256d z21 = _mm256_loadu_pd(&zin[2*((size_t)11*Ls + k)]);
        const __m256d z23 = _mm256_loadu_pd(&zin[2*((size_t)12*Ls + k)]);
        const __m256d z25 = _mm256_loadu_pd(&zin[2*((size_t)13*Ls + k)]);
        const __m256d z27 = _mm256_loadu_pd(&zin[2*((size_t)14*Ls + k)]);
        const __m256d z29 = _mm256_loadu_pd(&zin[2*((size_t)15*Ls + k)]);
        const __m256d z2 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[0]), z1, _mm256_mul_pd(_mm256_loadu_pd(&twp[4]), _mm256_permute_pd(z1, 0x5)));
        const __m256d z4 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[8]), z3, _mm256_mul_pd(_mm256_loadu_pd(&twp[12]), _mm256_permute_pd(z3, 0x5)));
        const __m256d z6 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[16]), z5, _mm256_mul_pd(_mm256_loadu_pd(&twp[20]), _mm256_permute_pd(z5, 0x5)));
        const __m256d z8 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[24]), z7, _mm256_mul_pd(_mm256_loadu_pd(&twp[28]), _mm256_permute_pd(z7, 0x5)));
        const __m256d z10 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[32]), z9, _mm256_mul_pd(_mm256_loadu_pd(&twp[36]), _mm256_permute_pd(z9, 0x5)));
        const __m256d z12 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[40]), z11, _mm256_mul_pd(_mm256_loadu_pd(&twp[44]), _mm256_permute_pd(z11, 0x5)));
        const __m256d z14 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[48]), z13, _mm256_mul_pd(_mm256_loadu_pd(&twp[52]), _mm256_permute_pd(z13, 0x5)));
        const __m256d z16 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[56]), z15, _mm256_mul_pd(_mm256_loadu_pd(&twp[60]), _mm256_permute_pd(z15, 0x5)));
        const __m256d z31 = _mm256_sub_pd(z0, z16);
        const __m256d z32 = _mm256_add_pd(z0, z16);
        const __m256d z18 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[64]), z17, _mm256_mul_pd(_mm256_loadu_pd(&twp[68]), _mm256_permute_pd(z17, 0x5)));
        const __m256d z60 = _mm256_sub_pd(z2, z18);
        const __m256d z61 = _mm256_add_pd(z2, z18);
        const __m256d z20 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[72]), z19, _mm256_mul_pd(_mm256_loadu_pd(&twp[76]), _mm256_permute_pd(z19, 0x5)));
        const __m256d z40 = _mm256_sub_pd(z4, z20);
        const __m256d z41 = _mm256_add_pd(z4, z20);
        const __m256d z22 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[80]), z21, _mm256_mul_pd(_mm256_loadu_pd(&twp[84]), _mm256_permute_pd(z21, 0x5)));
        const __m256d z69 = _mm256_sub_pd(z6, z22);
        const __m256d z70 = _mm256_add_pd(z6, z22);
        const __m256d z24 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[88]), z23, _mm256_mul_pd(_mm256_loadu_pd(&twp[92]), _mm256_permute_pd(z23, 0x5)));
        const __m256d z33 = _mm256_sub_pd(z8, z24);
        const __m256d z34 = _mm256_add_pd(z8, z24);
        const __m256d z35 = _mm256_sub_pd(z32, z34);
        const __m256d z36 = _mm256_add_pd(z32, z34);
        const __m256d z38 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z33, 0x5), z31);
        const __m256d z39 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z33, 0x5), z31);
        const __m256d z26 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[96]), z25, _mm256_mul_pd(_mm256_loadu_pd(&twp[100]), _mm256_permute_pd(z25, 0x5)));
        const __m256d z62 = _mm256_sub_pd(z10, z26);
        const __m256d z63 = _mm256_add_pd(z10, z26);
        const __m256d z64 = _mm256_sub_pd(z61, z63);
        const __m256d z65 = _mm256_add_pd(z61, z63);
        const __m256d z67 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z62, 0x5), z60);
        const __m256d z68 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z62, 0x5), z60);
        const __m256d z28 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[104]), z27, _mm256_mul_pd(_mm256_loadu_pd(&twp[108]), _mm256_permute_pd(z27, 0x5)));
        const __m256d z42 = _mm256_sub_pd(z12, z28);
        const __m256d z43 = _mm256_add_pd(z12, z28);
        const __m256d z44 = _mm256_sub_pd(z41, z43);
        const __m256d z47 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z42, 0x5), z40);
        const __m256d z48 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z42, 0x5), z40);
        const __m256d z45 = _mm256_add_pd(z41, z43);
        const __m256d z51 = _mm256_fmadd_pd(_ZW1_s, _mm256_permute_pd(z48, 0x5), z48);
        const __m256d z57 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z47, 0x5), z47);
        const __m256d z49 = _mm256_sub_pd(z36, z45);
        const __m256d z50 = _mm256_add_pd(z36, z45);
        const __m256d z52 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z51, z39);
        const __m256d z53 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z51, z39);
        const __m256d z55 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z44, 0x5), z35);
        const __m256d z56 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z44, 0x5), z35);
        const __m256d z58 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z57, z38);
        const __m256d z59 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z57, z38);
        const __m256d z30 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[112]), z29, _mm256_mul_pd(_mm256_loadu_pd(&twp[116]), _mm256_permute_pd(z29, 0x5)));
        const __m256d z71 = _mm256_sub_pd(z14, z30);
        const __m256d z72 = _mm256_add_pd(z14, z30);
        const __m256d z73 = _mm256_sub_pd(z70, z72);
        const __m256d z76 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z71, 0x5), z69);
        const __m256d z77 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z71, 0x5), z69);
        const __m256d z74 = _mm256_add_pd(z70, z72);
        const __m256d z80 = _mm256_fmadd_pd(_ZW1_s, _mm256_permute_pd(z77, 0x5), z77);
        const __m256d z86 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z76, 0x5), z76);
        const __m256d z78 = _mm256_sub_pd(z65, z74);
        const __m256d z81 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z80, z68);
        const __m256d z82 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z80, z68);
        const __m256d z84 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z73, 0x5), z64);
        const __m256d z85 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z73, 0x5), z64);
        const __m256d z87 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z86, z67);
        const __m256d z88 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z86, z67);
        const __m256d z79 = _mm256_add_pd(z65, z74);
        const __m256d z89 = _mm256_sub_pd(z50, z79);
        const __m256d z90 = _mm256_add_pd(z50, z79);
        const __m256d z91 = _mm256_fmadd_pd(_ZW2_s, _mm256_permute_pd(z82, 0x5), z82);
        const __m256d z92 = _mm256_fnmadd_pd(_mm256_set1_pd(0.92387953251128674), z91, z53);
        const __m256d z93 = _mm256_fmadd_pd(_mm256_set1_pd(0.92387953251128674), z91, z53);
        const __m256d z94 = _mm256_fmadd_pd(_ZW1_s, _mm256_permute_pd(z85, 0x5), z85);
        const __m256d z95 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z94, z56);
        const __m256d z96 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z94, z56);
        const __m256d z97 = _mm256_fmadd_pd(_ZW3_s, _mm256_permute_pd(z88, 0x5), z88);
        const __m256d z98 = _mm256_fnmadd_pd(_mm256_set1_pd(0.38268343236508984), z97, z59);
        const __m256d z99 = _mm256_fmadd_pd(_mm256_set1_pd(0.38268343236508984), z97, z59);
        const __m256d z101 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z78, 0x5), z49);
        const __m256d z102 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z78, 0x5), z49);
        const __m256d z103 = _mm256_fmadd_pd(_ZW4_s, _mm256_permute_pd(z81, 0x5), z81);
        const __m256d z104 = _mm256_fmadd_pd(_mm256_set1_pd(0.38268343236508973), z103, z52);
        const __m256d z105 = _mm256_fnmadd_pd(_mm256_set1_pd(0.38268343236508973), z103, z52);
        const __m256d z106 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z84, 0x5), z84);
        const __m256d z107 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z106, z55);
        const __m256d z108 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z106, z55);
        const __m256d z109 = _mm256_fmadd_pd(_ZW5_s, _mm256_permute_pd(z87, 0x5), z87);
        const __m256d z110 = _mm256_fmadd_pd(_mm256_set1_pd(0.92387953251128674), z109, z58);
        const __m256d z111 = _mm256_fnmadd_pd(_mm256_set1_pd(0.92387953251128674), z109, z58);
        _mm256_storeu_pd(&zout[2*((size_t)0*OLs + k)], z90);
        _mm256_storeu_pd(&zout[2*((size_t)1*OLs + k)], z93);
        _mm256_storeu_pd(&zout[2*((size_t)2*OLs + k)], z96);
        _mm256_storeu_pd(&zout[2*((size_t)3*OLs + k)], z99);
        _mm256_storeu_pd(&zout[2*((size_t)4*OLs + k)], z102);
        _mm256_storeu_pd(&zout[2*((size_t)5*OLs + k)], z105);
        _mm256_storeu_pd(&zout[2*((size_t)6*OLs + k)], z108);
        _mm256_storeu_pd(&zout[2*((size_t)7*OLs + k)], z111);
        _mm256_storeu_pd(&zout[2*((size_t)8*OLs + k)], z89);
        _mm256_storeu_pd(&zout[2*((size_t)9*OLs + k)], z92);
        _mm256_storeu_pd(&zout[2*((size_t)10*OLs + k)], z95);
        _mm256_storeu_pd(&zout[2*((size_t)11*OLs + k)], z98);
        _mm256_storeu_pd(&zout[2*((size_t)12*OLs + k)], z101);
        _mm256_storeu_pd(&zout[2*((size_t)13*OLs + k)], z104);
        _mm256_storeu_pd(&zout[2*((size_t)14*OLs + k)], z107);
        _mm256_storeu_pd(&zout[2*((size_t)15*OLs + k)], z110);
    }
    /* odd-count tail: same DAG at VEX-128, one complex per iteration */
    for (; k < cnt_; ++k) {
        const double *twp = tw_re + (k / 2) * (size_t)120;
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m128d z1 = _mm_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m128d z3 = _mm_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m128d z5 = _mm_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m128d z7 = _mm_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m128d z9 = _mm_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m128d z11 = _mm_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m128d z13 = _mm_loadu_pd(&zin[2*((size_t)7*Ls + k)]);
        const __m128d z15 = _mm_loadu_pd(&zin[2*((size_t)8*Ls + k)]);
        const __m128d z17 = _mm_loadu_pd(&zin[2*((size_t)9*Ls + k)]);
        const __m128d z19 = _mm_loadu_pd(&zin[2*((size_t)10*Ls + k)]);
        const __m128d z21 = _mm_loadu_pd(&zin[2*((size_t)11*Ls + k)]);
        const __m128d z23 = _mm_loadu_pd(&zin[2*((size_t)12*Ls + k)]);
        const __m128d z25 = _mm_loadu_pd(&zin[2*((size_t)13*Ls + k)]);
        const __m128d z27 = _mm_loadu_pd(&zin[2*((size_t)14*Ls + k)]);
        const __m128d z29 = _mm_loadu_pd(&zin[2*((size_t)15*Ls + k)]);
        const __m128d z2 = _mm_fmadd_pd(_mm_loadu_pd(&twp[0]), z1, _mm_mul_pd(_mm_loadu_pd(&twp[4]), _mm_permute_pd(z1, 0x1)));
        const __m128d z4 = _mm_fmadd_pd(_mm_loadu_pd(&twp[8]), z3, _mm_mul_pd(_mm_loadu_pd(&twp[12]), _mm_permute_pd(z3, 0x1)));
        const __m128d z6 = _mm_fmadd_pd(_mm_loadu_pd(&twp[16]), z5, _mm_mul_pd(_mm_loadu_pd(&twp[20]), _mm_permute_pd(z5, 0x1)));
        const __m128d z8 = _mm_fmadd_pd(_mm_loadu_pd(&twp[24]), z7, _mm_mul_pd(_mm_loadu_pd(&twp[28]), _mm_permute_pd(z7, 0x1)));
        const __m128d z10 = _mm_fmadd_pd(_mm_loadu_pd(&twp[32]), z9, _mm_mul_pd(_mm_loadu_pd(&twp[36]), _mm_permute_pd(z9, 0x1)));
        const __m128d z12 = _mm_fmadd_pd(_mm_loadu_pd(&twp[40]), z11, _mm_mul_pd(_mm_loadu_pd(&twp[44]), _mm_permute_pd(z11, 0x1)));
        const __m128d z14 = _mm_fmadd_pd(_mm_loadu_pd(&twp[48]), z13, _mm_mul_pd(_mm_loadu_pd(&twp[52]), _mm_permute_pd(z13, 0x1)));
        const __m128d z16 = _mm_fmadd_pd(_mm_loadu_pd(&twp[56]), z15, _mm_mul_pd(_mm_loadu_pd(&twp[60]), _mm_permute_pd(z15, 0x1)));
        const __m128d z31 = _mm_sub_pd(z0, z16);
        const __m128d z32 = _mm_add_pd(z0, z16);
        const __m128d z18 = _mm_fmadd_pd(_mm_loadu_pd(&twp[64]), z17, _mm_mul_pd(_mm_loadu_pd(&twp[68]), _mm_permute_pd(z17, 0x1)));
        const __m128d z60 = _mm_sub_pd(z2, z18);
        const __m128d z61 = _mm_add_pd(z2, z18);
        const __m128d z20 = _mm_fmadd_pd(_mm_loadu_pd(&twp[72]), z19, _mm_mul_pd(_mm_loadu_pd(&twp[76]), _mm_permute_pd(z19, 0x1)));
        const __m128d z40 = _mm_sub_pd(z4, z20);
        const __m128d z41 = _mm_add_pd(z4, z20);
        const __m128d z22 = _mm_fmadd_pd(_mm_loadu_pd(&twp[80]), z21, _mm_mul_pd(_mm_loadu_pd(&twp[84]), _mm_permute_pd(z21, 0x1)));
        const __m128d z69 = _mm_sub_pd(z6, z22);
        const __m128d z70 = _mm_add_pd(z6, z22);
        const __m128d z24 = _mm_fmadd_pd(_mm_loadu_pd(&twp[88]), z23, _mm_mul_pd(_mm_loadu_pd(&twp[92]), _mm_permute_pd(z23, 0x1)));
        const __m128d z33 = _mm_sub_pd(z8, z24);
        const __m128d z34 = _mm_add_pd(z8, z24);
        const __m128d z35 = _mm_sub_pd(z32, z34);
        const __m128d z36 = _mm_add_pd(z32, z34);
        const __m128d z38 = _mm_fmadd_pd(_ZW6_s, _mm_permute_pd(z33, 0x1), z31);
        const __m128d z39 = _mm_fnmadd_pd(_ZW6_s, _mm_permute_pd(z33, 0x1), z31);
        const __m128d z26 = _mm_fmadd_pd(_mm_loadu_pd(&twp[96]), z25, _mm_mul_pd(_mm_loadu_pd(&twp[100]), _mm_permute_pd(z25, 0x1)));
        const __m128d z62 = _mm_sub_pd(z10, z26);
        const __m128d z63 = _mm_add_pd(z10, z26);
        const __m128d z64 = _mm_sub_pd(z61, z63);
        const __m128d z65 = _mm_add_pd(z61, z63);
        const __m128d z67 = _mm_fmadd_pd(_ZW6_s, _mm_permute_pd(z62, 0x1), z60);
        const __m128d z68 = _mm_fnmadd_pd(_ZW6_s, _mm_permute_pd(z62, 0x1), z60);
        const __m128d z28 = _mm_fmadd_pd(_mm_loadu_pd(&twp[104]), z27, _mm_mul_pd(_mm_loadu_pd(&twp[108]), _mm_permute_pd(z27, 0x1)));
        const __m128d z42 = _mm_sub_pd(z12, z28);
        const __m128d z43 = _mm_add_pd(z12, z28);
        const __m128d z44 = _mm_sub_pd(z41, z43);
        const __m128d z47 = _mm_fmadd_pd(_ZW6_s, _mm_permute_pd(z42, 0x1), z40);
        const __m128d z48 = _mm_fnmadd_pd(_ZW6_s, _mm_permute_pd(z42, 0x1), z40);
        const __m128d z45 = _mm_add_pd(z41, z43);
        const __m128d z51 = _mm_fmadd_pd(_ZW7_s, _mm_permute_pd(z48, 0x1), z48);
        const __m128d z57 = _mm_fmadd_pd(_ZW6_s, _mm_permute_pd(z47, 0x1), z47);
        const __m128d z49 = _mm_sub_pd(z36, z45);
        const __m128d z50 = _mm_add_pd(z36, z45);
        const __m128d z52 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z51, z39);
        const __m128d z53 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z51, z39);
        const __m128d z55 = _mm_fmadd_pd(_ZW6_s, _mm_permute_pd(z44, 0x1), z35);
        const __m128d z56 = _mm_fnmadd_pd(_ZW6_s, _mm_permute_pd(z44, 0x1), z35);
        const __m128d z58 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z57, z38);
        const __m128d z59 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z57, z38);
        const __m128d z30 = _mm_fmadd_pd(_mm_loadu_pd(&twp[112]), z29, _mm_mul_pd(_mm_loadu_pd(&twp[116]), _mm_permute_pd(z29, 0x1)));
        const __m128d z71 = _mm_sub_pd(z14, z30);
        const __m128d z72 = _mm_add_pd(z14, z30);
        const __m128d z73 = _mm_sub_pd(z70, z72);
        const __m128d z76 = _mm_fmadd_pd(_ZW6_s, _mm_permute_pd(z71, 0x1), z69);
        const __m128d z77 = _mm_fnmadd_pd(_ZW6_s, _mm_permute_pd(z71, 0x1), z69);
        const __m128d z74 = _mm_add_pd(z70, z72);
        const __m128d z80 = _mm_fmadd_pd(_ZW7_s, _mm_permute_pd(z77, 0x1), z77);
        const __m128d z86 = _mm_fmadd_pd(_ZW6_s, _mm_permute_pd(z76, 0x1), z76);
        const __m128d z78 = _mm_sub_pd(z65, z74);
        const __m128d z81 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z80, z68);
        const __m128d z82 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z80, z68);
        const __m128d z84 = _mm_fmadd_pd(_ZW6_s, _mm_permute_pd(z73, 0x1), z64);
        const __m128d z85 = _mm_fnmadd_pd(_ZW6_s, _mm_permute_pd(z73, 0x1), z64);
        const __m128d z87 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z86, z67);
        const __m128d z88 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z86, z67);
        const __m128d z79 = _mm_add_pd(z65, z74);
        const __m128d z89 = _mm_sub_pd(z50, z79);
        const __m128d z90 = _mm_add_pd(z50, z79);
        const __m128d z91 = _mm_fmadd_pd(_ZW8_s, _mm_permute_pd(z82, 0x1), z82);
        const __m128d z92 = _mm_fnmadd_pd(_mm_set1_pd(0.92387953251128674), z91, z53);
        const __m128d z93 = _mm_fmadd_pd(_mm_set1_pd(0.92387953251128674), z91, z53);
        const __m128d z94 = _mm_fmadd_pd(_ZW7_s, _mm_permute_pd(z85, 0x1), z85);
        const __m128d z95 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z94, z56);
        const __m128d z96 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z94, z56);
        const __m128d z97 = _mm_fmadd_pd(_ZW9_s, _mm_permute_pd(z88, 0x1), z88);
        const __m128d z98 = _mm_fnmadd_pd(_mm_set1_pd(0.38268343236508984), z97, z59);
        const __m128d z99 = _mm_fmadd_pd(_mm_set1_pd(0.38268343236508984), z97, z59);
        const __m128d z101 = _mm_fmadd_pd(_ZW6_s, _mm_permute_pd(z78, 0x1), z49);
        const __m128d z102 = _mm_fnmadd_pd(_ZW6_s, _mm_permute_pd(z78, 0x1), z49);
        const __m128d z103 = _mm_fmadd_pd(_ZW10_s, _mm_permute_pd(z81, 0x1), z81);
        const __m128d z104 = _mm_fmadd_pd(_mm_set1_pd(0.38268343236508973), z103, z52);
        const __m128d z105 = _mm_fnmadd_pd(_mm_set1_pd(0.38268343236508973), z103, z52);
        const __m128d z106 = _mm_fmadd_pd(_ZW6_s, _mm_permute_pd(z84, 0x1), z84);
        const __m128d z107 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z106, z55);
        const __m128d z108 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z106, z55);
        const __m128d z109 = _mm_fmadd_pd(_ZW11_s, _mm_permute_pd(z87, 0x1), z87);
        const __m128d z110 = _mm_fmadd_pd(_mm_set1_pd(0.92387953251128674), z109, z58);
        const __m128d z111 = _mm_fnmadd_pd(_mm_set1_pd(0.92387953251128674), z109, z58);
        _mm_storeu_pd(&zout[2*((size_t)0*OLs + k)], z90);
        _mm_storeu_pd(&zout[2*((size_t)1*OLs + k)], z93);
        _mm_storeu_pd(&zout[2*((size_t)2*OLs + k)], z96);
        _mm_storeu_pd(&zout[2*((size_t)3*OLs + k)], z99);
        _mm_storeu_pd(&zout[2*((size_t)4*OLs + k)], z102);
        _mm_storeu_pd(&zout[2*((size_t)5*OLs + k)], z105);
        _mm_storeu_pd(&zout[2*((size_t)6*OLs + k)], z108);
        _mm_storeu_pd(&zout[2*((size_t)7*OLs + k)], z111);
        _mm_storeu_pd(&zout[2*((size_t)8*OLs + k)], z89);
        _mm_storeu_pd(&zout[2*((size_t)9*OLs + k)], z92);
        _mm_storeu_pd(&zout[2*((size_t)10*OLs + k)], z95);
        _mm_storeu_pd(&zout[2*((size_t)11*OLs + k)], z98);
        _mm_storeu_pd(&zout[2*((size_t)12*OLs + k)], z101);
        _mm_storeu_pd(&zout[2*((size_t)13*OLs + k)], z104);
        _mm_storeu_pd(&zout[2*((size_t)14*OLs + k)], z107);
        _mm_storeu_pd(&zout[2*((size_t)15*OLs + k)], z110);
    }
    zin += 2 * Gs;
    zout += 2 * OGs;
    }
}
