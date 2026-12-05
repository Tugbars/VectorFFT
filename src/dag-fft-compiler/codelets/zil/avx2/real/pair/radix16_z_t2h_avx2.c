/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix16_z_t2h_fwd_avx2 - the last forward stage, of radix 16, of a real transform of N = R1 x
 * R2 points: from the transforms of the packed columns to the half spectrum.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   R1 = 16 is the radix of this stage. The real input, read two points at a time as complex
 *   values, is R1/2 packed columns of R2 points, and the stage before left the transform of each:
 *   a packed column holds the transforms of two real columns together. For each column p this
 *   stage takes the packed values at p and at the mirror R2 - p apart into the two real
 *   transforms, multiplies each leg by its twiddle, and takes the forward DFT of the R1 legs.
 *   Output q goes to X[q*R2 + p] for q below R1/2, and otherwise, conjugated, to the mirror
 *   X[(R1 - q)*R2 - p]. The result is the half spectrum X[0..N/2], the bins that a real input
 *   does not repeat. The stage works in place: zout may be zin.
 *   tw_re holds the twiddle records: one set for each pair of columns, in sequence, and then the
 *   set of the two columns that are their own mirrors, at index count / 2. A set is 15 records of
 *   8 values: the cosines of the columns, each twice, and then their sines with alternating sign.
 *   The records are halved: they carry the factor 1/2 of taking a packed value apart, and leg 0
 *   takes it as a real scale. Ls and OLs are the distances between the legs of the input and of
 *   the output. tw_im, Gs and OGs are not used.
 *   `count` is R2/2, the number of stored columns. The columns 1 to count - 1 run two for each
 *   iteration of the main loop, and a last one in 128-bit vectors. The columns 0 and count are
 *   their own mirrors: they run together, as one pass of two lanes.
 *
 * Figures, one iteration of the main loop: 2 columns
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             152: 57 add/sub, 20 mul, 48 fused multiply-add, 27 sign flips
 *   shuffles               63
 *   loads / stores         46 / 16
 *   values alive at once   20 at most, in the order written
 *   stack, GCC 16.2 -O3    52 stores, 64 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 16 --cil-t2h --isa avx2 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m256d _M_IM = { 0.0, -0.0, 0.0, -0.0 };  /* negate im lanes: conj, x*(-i) */
static const __m128d _M_IM_n = { 0.0, -0.0 };  /* tail twin */
static const __m256d _ZW0_c = { 0.5, 0.5, 0.5, 0.5 };
static const __m256d _ZW0_s = { -0, 0, -0, 0 };
static const __m256d _ZW1_c = { 1, 1, 1, 1 };
static const __m256d _ZW1_s = { -1, 1, -1, 1 };
static const __m128d _ZW10_c = { -0.38268343236508973, -0.38268343236508973 };
static const __m128d _ZW10_s = { 0.92387953251128674, -0.92387953251128674 };
static const __m128d _ZW11_c = { -0.92387953251128674, -0.92387953251128674 };
static const __m128d _ZW11_s = { 0.38268343236508989, -0.38268343236508989 };
static const __m256d _ZW2_c = { 0.92387953251128674, 0.92387953251128674, 0.92387953251128674, 0.92387953251128674 };
static const __m256d _ZW2_s = { 0.38268343236508978, -0.38268343236508978, 0.38268343236508978, -0.38268343236508978 };
static const __m256d _ZW3_c = { 0.38268343236508984, 0.38268343236508984, 0.38268343236508984, 0.38268343236508984 };
static const __m256d _ZW3_s = { 0.92387953251128674, -0.92387953251128674, 0.92387953251128674, -0.92387953251128674 };
static const __m256d _ZW4_c = { -0.38268343236508973, -0.38268343236508973, -0.38268343236508973, -0.38268343236508973 };
static const __m256d _ZW4_s = { 0.92387953251128674, -0.92387953251128674, 0.92387953251128674, -0.92387953251128674 };
static const __m256d _ZW5_c = { -0.92387953251128674, -0.92387953251128674, -0.92387953251128674, -0.92387953251128674 };
static const __m256d _ZW5_s = { 0.38268343236508989, -0.38268343236508989, 0.38268343236508989, -0.38268343236508989 };
static const __m128d _ZW6_c = { 0.5, 0.5 };
static const __m128d _ZW6_s = { -0, 0 };
static const __m128d _ZW7_c = { 1, 1 };
static const __m128d _ZW7_s = { -1, 1 };
static const __m128d _ZW8_c = { 0.92387953251128674, 0.92387953251128674 };
static const __m128d _ZW8_s = { 0.38268343236508978, -0.38268343236508978 };
static const __m128d _ZW9_c = { 0.38268343236508984, 0.38268343236508984 };
static const __m128d _ZW9_s = { 0.92387953251128674, -0.92387953251128674 };

__attribute__((target("avx2,fma")))
void radix16_z_t2h_fwd_avx2(
    const double *            zin,
    const double *            zin_unused,
    double       *            zout,
    double       *            zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im; (void)Gs; (void)OGs;
    size_t k = 1;
    for (; k + 2 <= count; k += 2) {
        const double *twp = tw_re + ((k - 1) / 2) * (size_t)120;
        { /* the column pair (k, k+1) */
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m256d z1 = _mm256_xor_pd(_mm256_permute4x64_pd(_mm256_loadu_pd(&zin[2*((size_t)1*Ls - k - 1)]), 0x4E), _M_IM);
        const __m256d z5 = _mm256_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m256d z6 = _mm256_xor_pd(_mm256_permute4x64_pd(_mm256_loadu_pd(&zin[2*((size_t)2*Ls - k - 1)]), 0x4E), _M_IM);
        const __m256d z10 = _mm256_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m256d z11 = _mm256_xor_pd(_mm256_permute4x64_pd(_mm256_loadu_pd(&zin[2*((size_t)3*Ls - k - 1)]), 0x4E), _M_IM);
        const __m256d z15 = _mm256_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m256d z16 = _mm256_xor_pd(_mm256_permute4x64_pd(_mm256_loadu_pd(&zin[2*((size_t)4*Ls - k - 1)]), 0x4E), _M_IM);
        const __m256d z20 = _mm256_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m256d z21 = _mm256_xor_pd(_mm256_permute4x64_pd(_mm256_loadu_pd(&zin[2*((size_t)5*Ls - k - 1)]), 0x4E), _M_IM);
        const __m256d z25 = _mm256_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m256d z26 = _mm256_xor_pd(_mm256_permute4x64_pd(_mm256_loadu_pd(&zin[2*((size_t)6*Ls - k - 1)]), 0x4E), _M_IM);
        const __m256d z30 = _mm256_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m256d z31 = _mm256_xor_pd(_mm256_permute4x64_pd(_mm256_loadu_pd(&zin[2*((size_t)7*Ls - k - 1)]), 0x4E), _M_IM);
        const __m256d z35 = _mm256_loadu_pd(&zin[2*((size_t)7*Ls + k)]);
        const __m256d z36 = _mm256_xor_pd(_mm256_permute4x64_pd(_mm256_loadu_pd(&zin[2*((size_t)8*Ls - k - 1)]), 0x4E), _M_IM);
        const __m256d z2 = _mm256_sub_pd(z0, z1);
        const __m256d z3 = _mm256_xor_pd(_mm256_permute_pd(z2, 0x5), _M_IM);
        const __m256d z41 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[0]), z3, _mm256_mul_pd(_mm256_loadu_pd(&twp[4]), _mm256_permute_pd(z3, 0x5)));
        const __m256d z4 = _mm256_add_pd(z0, z1);
        const __m256d z40 = _mm256_mul_pd(_ZW0_c, z4);
        const __m256d z7 = _mm256_sub_pd(z5, z6);
        const __m256d z8 = _mm256_xor_pd(_mm256_permute_pd(z7, 0x5), _M_IM);
        const __m256d z9 = _mm256_add_pd(z5, z6);
        const __m256d z43 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[16]), z8, _mm256_mul_pd(_mm256_loadu_pd(&twp[20]), _mm256_permute_pd(z8, 0x5)));
        const __m256d z42 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[8]), z9, _mm256_mul_pd(_mm256_loadu_pd(&twp[12]), _mm256_permute_pd(z9, 0x5)));
        const __m256d z12 = _mm256_sub_pd(z10, z11);
        const __m256d z13 = _mm256_xor_pd(_mm256_permute_pd(z12, 0x5), _M_IM);
        const __m256d z14 = _mm256_add_pd(z10, z11);
        const __m256d z45 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[32]), z13, _mm256_mul_pd(_mm256_loadu_pd(&twp[36]), _mm256_permute_pd(z13, 0x5)));
        const __m256d z44 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[24]), z14, _mm256_mul_pd(_mm256_loadu_pd(&twp[28]), _mm256_permute_pd(z14, 0x5)));
        const __m256d z17 = _mm256_sub_pd(z15, z16);
        const __m256d z18 = _mm256_xor_pd(_mm256_permute_pd(z17, 0x5), _M_IM);
        const __m256d z19 = _mm256_add_pd(z15, z16);
        const __m256d z47 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[48]), z18, _mm256_mul_pd(_mm256_loadu_pd(&twp[52]), _mm256_permute_pd(z18, 0x5)));
        const __m256d z46 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[40]), z19, _mm256_mul_pd(_mm256_loadu_pd(&twp[44]), _mm256_permute_pd(z19, 0x5)));
        const __m256d z22 = _mm256_sub_pd(z20, z21);
        const __m256d z23 = _mm256_xor_pd(_mm256_permute_pd(z22, 0x5), _M_IM);
        const __m256d z49 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[64]), z23, _mm256_mul_pd(_mm256_loadu_pd(&twp[68]), _mm256_permute_pd(z23, 0x5)));
        const __m256d z24 = _mm256_add_pd(z20, z21);
        const __m256d z88 = _mm256_add_pd(z41, z49);
        const __m256d z48 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[56]), z24, _mm256_mul_pd(_mm256_loadu_pd(&twp[60]), _mm256_permute_pd(z24, 0x5)));
        const __m256d z87 = _mm256_sub_pd(z41, z49);
        const __m256d z56 = _mm256_sub_pd(z40, z48);
        const __m256d z57 = _mm256_add_pd(z40, z48);
        const __m256d z27 = _mm256_sub_pd(z25, z26);
        const __m256d z28 = _mm256_xor_pd(_mm256_permute_pd(z27, 0x5), _M_IM);
        const __m256d z29 = _mm256_add_pd(z25, z26);
        const __m256d z51 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[80]), z28, _mm256_mul_pd(_mm256_loadu_pd(&twp[84]), _mm256_permute_pd(z28, 0x5)));
        const __m256d z50 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[72]), z29, _mm256_mul_pd(_mm256_loadu_pd(&twp[76]), _mm256_permute_pd(z29, 0x5)));
        const __m256d z96 = _mm256_sub_pd(z43, z51);
        const __m256d z97 = _mm256_add_pd(z43, z51);
        const __m256d z65 = _mm256_sub_pd(z42, z50);
        const __m256d z66 = _mm256_add_pd(z42, z50);
        const __m256d z32 = _mm256_sub_pd(z30, z31);
        const __m256d z33 = _mm256_xor_pd(_mm256_permute_pd(z32, 0x5), _M_IM);
        const __m256d z34 = _mm256_add_pd(z30, z31);
        const __m256d z53 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[96]), z33, _mm256_mul_pd(_mm256_loadu_pd(&twp[100]), _mm256_permute_pd(z33, 0x5)));
        const __m256d z52 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[88]), z34, _mm256_mul_pd(_mm256_loadu_pd(&twp[92]), _mm256_permute_pd(z34, 0x5)));
        const __m256d z89 = _mm256_sub_pd(z45, z53);
        const __m256d z90 = _mm256_add_pd(z45, z53);
        const __m256d z58 = _mm256_sub_pd(z44, z52);
        const __m256d z91 = _mm256_sub_pd(z88, z90);
        const __m256d z59 = _mm256_add_pd(z44, z52);
        const __m256d z92 = _mm256_add_pd(z88, z90);
        const __m256d z94 = _mm256_fmadd_pd(_ZW1_s, _mm256_permute_pd(z89, 0x5), z87);
        const __m256d z95 = _mm256_fnmadd_pd(_ZW1_s, _mm256_permute_pd(z89, 0x5), z87);
        const __m256d z60 = _mm256_sub_pd(z57, z59);
        const __m256d z61 = _mm256_add_pd(z57, z59);
        const __m256d z63 = _mm256_fmadd_pd(_ZW1_s, _mm256_permute_pd(z58, 0x5), z56);
        const __m256d z64 = _mm256_fnmadd_pd(_ZW1_s, _mm256_permute_pd(z58, 0x5), z56);
        const __m256d z37 = _mm256_sub_pd(z35, z36);
        const __m256d z38 = _mm256_xor_pd(_mm256_permute_pd(z37, 0x5), _M_IM);
        const __m256d z39 = _mm256_add_pd(z35, z36);
        const __m256d z55 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[112]), z38, _mm256_mul_pd(_mm256_loadu_pd(&twp[116]), _mm256_permute_pd(z38, 0x5)));
        const __m256d z54 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[104]), z39, _mm256_mul_pd(_mm256_loadu_pd(&twp[108]), _mm256_permute_pd(z39, 0x5)));
        const __m256d z98 = _mm256_sub_pd(z47, z55);
        const __m256d z67 = _mm256_sub_pd(z46, z54);
        const __m256d z99 = _mm256_add_pd(z47, z55);
        const __m256d z100 = _mm256_sub_pd(z97, z99);
        const __m256d z103 = _mm256_fmadd_pd(_ZW1_s, _mm256_permute_pd(z98, 0x5), z96);
        const __m256d z104 = _mm256_fnmadd_pd(_ZW1_s, _mm256_permute_pd(z98, 0x5), z96);
        const __m256d z68 = _mm256_add_pd(z46, z54);
        const __m256d z72 = _mm256_fmadd_pd(_ZW1_s, _mm256_permute_pd(z67, 0x5), z65);
        const __m256d z73 = _mm256_fnmadd_pd(_ZW1_s, _mm256_permute_pd(z67, 0x5), z65);
        const __m256d z114 = _mm256_xor_pd(_mm256_permute_pd(z103, 0x5), _M_IM);
        const __m256d z69 = _mm256_sub_pd(z66, z68);
        const __m256d z83 = _mm256_xor_pd(_mm256_permute_pd(z72, 0x5), _M_IM);
        const __m256d z101 = _mm256_add_pd(z97, z99);
        const __m256d z108 = _mm256_fnmadd_pd(_ZW1_s, _mm256_permute_pd(z104, 0x5), z104);
        const __m256d z112 = _mm256_fmadd_pd(_ZW1_s, _mm256_permute_pd(z100, 0x5), z91);
        const __m256d z113 = _mm256_fnmadd_pd(_ZW1_s, _mm256_permute_pd(z100, 0x5), z91);
        const __m256d z115 = _mm256_sub_pd(z114, z103);
        const __m256d z70 = _mm256_add_pd(z66, z68);
        const __m256d z77 = _mm256_fnmadd_pd(_ZW1_s, _mm256_permute_pd(z73, 0x5), z73);
        const __m256d z84 = _mm256_sub_pd(z83, z72);
        const __m256d z105 = _mm256_sub_pd(z92, z101);
        const __m256d z109 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z108, z95);
        const __m256d z110 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z108, z95);
        const __m256d z116 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z115, z94);
        const __m256d z117 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z115, z94);
        const __m256d z136 = _mm256_xor_pd(_mm256_permute_pd(z112, 0x5), _M_IM);
        const __m256d z74 = _mm256_sub_pd(z61, z70);
        const __m256d z75 = _mm256_add_pd(z61, z70);
        const __m256d z78 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z77, z64);
        const __m256d z79 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z77, z64);
        const __m256d z81 = _mm256_fmadd_pd(_ZW1_s, _mm256_permute_pd(z69, 0x5), z60);
        const __m256d z82 = _mm256_fnmadd_pd(_ZW1_s, _mm256_permute_pd(z69, 0x5), z60);
        const __m256d z85 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z84, z63);
        const __m256d z86 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z84, z63);
        const __m256d z106 = _mm256_add_pd(z92, z101);
        const __m256d z118 = _mm256_sub_pd(z75, z106);
        const __m256d z119 = _mm256_add_pd(z75, z106);
        const __m256d z120 = _mm256_fmadd_pd(_ZW2_c, z110, _mm256_mul_pd(_ZW2_s, _mm256_permute_pd(z110, 0x5)));
        const __m256d z121 = _mm256_sub_pd(z79, z120);
        const __m256d z122 = _mm256_add_pd(z79, z120);
        const __m256d z127 = _mm256_fmadd_pd(_ZW3_c, z117, _mm256_mul_pd(_ZW3_s, _mm256_permute_pd(z117, 0x5)));
        const __m256d z128 = _mm256_sub_pd(z86, z127);
        const __m256d z129 = _mm256_add_pd(z86, z127);
        const __m256d z131 = _mm256_fmadd_pd(_ZW1_s, _mm256_permute_pd(z105, 0x5), z74);
        const __m256d z132 = _mm256_fnmadd_pd(_ZW1_s, _mm256_permute_pd(z105, 0x5), z74);
        const __m256d z133 = _mm256_fmadd_pd(_ZW4_c, z109, _mm256_mul_pd(_ZW4_s, _mm256_permute_pd(z109, 0x5)));
        const __m256d z134 = _mm256_sub_pd(z78, z133);
        const __m256d z135 = _mm256_add_pd(z78, z133);
        const __m256d z140 = _mm256_fmadd_pd(_ZW5_c, z116, _mm256_mul_pd(_ZW5_s, _mm256_permute_pd(z116, 0x5)));
        const __m256d z141 = _mm256_sub_pd(z85, z140);
        const __m256d z142 = _mm256_add_pd(z85, z140);
        const __m256d z124 = _mm256_fnmadd_pd(_ZW1_s, _mm256_permute_pd(z113, 0x5), z113);
        const __m256d z125 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z124, z82);
        const __m256d z126 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z124, z82);
        const __m256d z137 = _mm256_sub_pd(z136, z112);
        const __m256d z138 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z137, z81);
        const __m256d z139 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z137, z81);
        _mm256_storeu_pd(&zout[2*((size_t)0*OLs + k)], z119);
        _mm256_storeu_pd(&zout[2*((size_t)1*OLs + k)], z122);
        _mm256_storeu_pd(&zout[2*((size_t)2*OLs + k)], z126);
        _mm256_storeu_pd(&zout[2*((size_t)3*OLs + k)], z129);
        _mm256_storeu_pd(&zout[2*((size_t)4*OLs + k)], z132);
        _mm256_storeu_pd(&zout[2*((size_t)5*OLs + k)], z135);
        _mm256_storeu_pd(&zout[2*((size_t)6*OLs + k)], z139);
        _mm256_storeu_pd(&zout[2*((size_t)7*OLs + k)], z142);
        _mm256_storeu_pd(&zout[2*((size_t)8*OLs - k - 1)], _mm256_xor_pd(_mm256_permute4x64_pd(z118, 0x4E), _M_IM));
        _mm256_storeu_pd(&zout[2*((size_t)7*OLs - k - 1)], _mm256_xor_pd(_mm256_permute4x64_pd(z121, 0x4E), _M_IM));
        _mm256_storeu_pd(&zout[2*((size_t)6*OLs - k - 1)], _mm256_xor_pd(_mm256_permute4x64_pd(z125, 0x4E), _M_IM));
        _mm256_storeu_pd(&zout[2*((size_t)5*OLs - k - 1)], _mm256_xor_pd(_mm256_permute4x64_pd(z128, 0x4E), _M_IM));
        _mm256_storeu_pd(&zout[2*((size_t)4*OLs - k - 1)], _mm256_xor_pd(_mm256_permute4x64_pd(z131, 0x4E), _M_IM));
        _mm256_storeu_pd(&zout[2*((size_t)3*OLs - k - 1)], _mm256_xor_pd(_mm256_permute4x64_pd(z134, 0x4E), _M_IM));
        _mm256_storeu_pd(&zout[2*((size_t)2*OLs - k - 1)], _mm256_xor_pd(_mm256_permute4x64_pd(z138, 0x4E), _M_IM));
        _mm256_storeu_pd(&zout[2*((size_t)1*OLs - k - 1)], _mm256_xor_pd(_mm256_permute4x64_pd(z141, 0x4E), _M_IM));
        }
    }
    if (k < count) {  /* the last regular column: the same DAG at VEX-128 */
        const double *twp = tw_re + ((k - 1) / 2) * (size_t)120;
        { /* the last regular column at VEX-128 */
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m128d z1 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)1*Ls - k - 0)]), _M_IM_n);
        const __m128d z5 = _mm_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m128d z6 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)2*Ls - k - 0)]), _M_IM_n);
        const __m128d z10 = _mm_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m128d z11 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)3*Ls - k - 0)]), _M_IM_n);
        const __m128d z15 = _mm_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m128d z16 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)4*Ls - k - 0)]), _M_IM_n);
        const __m128d z20 = _mm_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m128d z21 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)5*Ls - k - 0)]), _M_IM_n);
        const __m128d z25 = _mm_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m128d z26 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)6*Ls - k - 0)]), _M_IM_n);
        const __m128d z30 = _mm_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m128d z31 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)7*Ls - k - 0)]), _M_IM_n);
        const __m128d z35 = _mm_loadu_pd(&zin[2*((size_t)7*Ls + k)]);
        const __m128d z36 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)8*Ls - k - 0)]), _M_IM_n);
        const __m128d z2 = _mm_sub_pd(z0, z1);
        const __m128d z3 = _mm_xor_pd(_mm_permute_pd(z2, 0x1), _M_IM_n);
        const __m128d z41 = _mm_fmadd_pd(_mm_loadu_pd(&twp[0]), z3, _mm_mul_pd(_mm_loadu_pd(&twp[4]), _mm_permute_pd(z3, 0x1)));
        const __m128d z4 = _mm_add_pd(z0, z1);
        const __m128d z40 = _mm_mul_pd(_ZW6_c, z4);
        const __m128d z7 = _mm_sub_pd(z5, z6);
        const __m128d z8 = _mm_xor_pd(_mm_permute_pd(z7, 0x1), _M_IM_n);
        const __m128d z9 = _mm_add_pd(z5, z6);
        const __m128d z43 = _mm_fmadd_pd(_mm_loadu_pd(&twp[16]), z8, _mm_mul_pd(_mm_loadu_pd(&twp[20]), _mm_permute_pd(z8, 0x1)));
        const __m128d z42 = _mm_fmadd_pd(_mm_loadu_pd(&twp[8]), z9, _mm_mul_pd(_mm_loadu_pd(&twp[12]), _mm_permute_pd(z9, 0x1)));
        const __m128d z12 = _mm_sub_pd(z10, z11);
        const __m128d z13 = _mm_xor_pd(_mm_permute_pd(z12, 0x1), _M_IM_n);
        const __m128d z14 = _mm_add_pd(z10, z11);
        const __m128d z45 = _mm_fmadd_pd(_mm_loadu_pd(&twp[32]), z13, _mm_mul_pd(_mm_loadu_pd(&twp[36]), _mm_permute_pd(z13, 0x1)));
        const __m128d z44 = _mm_fmadd_pd(_mm_loadu_pd(&twp[24]), z14, _mm_mul_pd(_mm_loadu_pd(&twp[28]), _mm_permute_pd(z14, 0x1)));
        const __m128d z17 = _mm_sub_pd(z15, z16);
        const __m128d z18 = _mm_xor_pd(_mm_permute_pd(z17, 0x1), _M_IM_n);
        const __m128d z19 = _mm_add_pd(z15, z16);
        const __m128d z47 = _mm_fmadd_pd(_mm_loadu_pd(&twp[48]), z18, _mm_mul_pd(_mm_loadu_pd(&twp[52]), _mm_permute_pd(z18, 0x1)));
        const __m128d z46 = _mm_fmadd_pd(_mm_loadu_pd(&twp[40]), z19, _mm_mul_pd(_mm_loadu_pd(&twp[44]), _mm_permute_pd(z19, 0x1)));
        const __m128d z22 = _mm_sub_pd(z20, z21);
        const __m128d z23 = _mm_xor_pd(_mm_permute_pd(z22, 0x1), _M_IM_n);
        const __m128d z49 = _mm_fmadd_pd(_mm_loadu_pd(&twp[64]), z23, _mm_mul_pd(_mm_loadu_pd(&twp[68]), _mm_permute_pd(z23, 0x1)));
        const __m128d z24 = _mm_add_pd(z20, z21);
        const __m128d z88 = _mm_add_pd(z41, z49);
        const __m128d z48 = _mm_fmadd_pd(_mm_loadu_pd(&twp[56]), z24, _mm_mul_pd(_mm_loadu_pd(&twp[60]), _mm_permute_pd(z24, 0x1)));
        const __m128d z87 = _mm_sub_pd(z41, z49);
        const __m128d z56 = _mm_sub_pd(z40, z48);
        const __m128d z57 = _mm_add_pd(z40, z48);
        const __m128d z27 = _mm_sub_pd(z25, z26);
        const __m128d z28 = _mm_xor_pd(_mm_permute_pd(z27, 0x1), _M_IM_n);
        const __m128d z29 = _mm_add_pd(z25, z26);
        const __m128d z51 = _mm_fmadd_pd(_mm_loadu_pd(&twp[80]), z28, _mm_mul_pd(_mm_loadu_pd(&twp[84]), _mm_permute_pd(z28, 0x1)));
        const __m128d z50 = _mm_fmadd_pd(_mm_loadu_pd(&twp[72]), z29, _mm_mul_pd(_mm_loadu_pd(&twp[76]), _mm_permute_pd(z29, 0x1)));
        const __m128d z96 = _mm_sub_pd(z43, z51);
        const __m128d z97 = _mm_add_pd(z43, z51);
        const __m128d z65 = _mm_sub_pd(z42, z50);
        const __m128d z66 = _mm_add_pd(z42, z50);
        const __m128d z32 = _mm_sub_pd(z30, z31);
        const __m128d z33 = _mm_xor_pd(_mm_permute_pd(z32, 0x1), _M_IM_n);
        const __m128d z34 = _mm_add_pd(z30, z31);
        const __m128d z53 = _mm_fmadd_pd(_mm_loadu_pd(&twp[96]), z33, _mm_mul_pd(_mm_loadu_pd(&twp[100]), _mm_permute_pd(z33, 0x1)));
        const __m128d z52 = _mm_fmadd_pd(_mm_loadu_pd(&twp[88]), z34, _mm_mul_pd(_mm_loadu_pd(&twp[92]), _mm_permute_pd(z34, 0x1)));
        const __m128d z89 = _mm_sub_pd(z45, z53);
        const __m128d z90 = _mm_add_pd(z45, z53);
        const __m128d z58 = _mm_sub_pd(z44, z52);
        const __m128d z91 = _mm_sub_pd(z88, z90);
        const __m128d z59 = _mm_add_pd(z44, z52);
        const __m128d z92 = _mm_add_pd(z88, z90);
        const __m128d z94 = _mm_fmadd_pd(_ZW7_s, _mm_permute_pd(z89, 0x1), z87);
        const __m128d z95 = _mm_fnmadd_pd(_ZW7_s, _mm_permute_pd(z89, 0x1), z87);
        const __m128d z60 = _mm_sub_pd(z57, z59);
        const __m128d z61 = _mm_add_pd(z57, z59);
        const __m128d z63 = _mm_fmadd_pd(_ZW7_s, _mm_permute_pd(z58, 0x1), z56);
        const __m128d z64 = _mm_fnmadd_pd(_ZW7_s, _mm_permute_pd(z58, 0x1), z56);
        const __m128d z37 = _mm_sub_pd(z35, z36);
        const __m128d z38 = _mm_xor_pd(_mm_permute_pd(z37, 0x1), _M_IM_n);
        const __m128d z39 = _mm_add_pd(z35, z36);
        const __m128d z55 = _mm_fmadd_pd(_mm_loadu_pd(&twp[112]), z38, _mm_mul_pd(_mm_loadu_pd(&twp[116]), _mm_permute_pd(z38, 0x1)));
        const __m128d z54 = _mm_fmadd_pd(_mm_loadu_pd(&twp[104]), z39, _mm_mul_pd(_mm_loadu_pd(&twp[108]), _mm_permute_pd(z39, 0x1)));
        const __m128d z98 = _mm_sub_pd(z47, z55);
        const __m128d z67 = _mm_sub_pd(z46, z54);
        const __m128d z99 = _mm_add_pd(z47, z55);
        const __m128d z100 = _mm_sub_pd(z97, z99);
        const __m128d z103 = _mm_fmadd_pd(_ZW7_s, _mm_permute_pd(z98, 0x1), z96);
        const __m128d z104 = _mm_fnmadd_pd(_ZW7_s, _mm_permute_pd(z98, 0x1), z96);
        const __m128d z68 = _mm_add_pd(z46, z54);
        const __m128d z72 = _mm_fmadd_pd(_ZW7_s, _mm_permute_pd(z67, 0x1), z65);
        const __m128d z73 = _mm_fnmadd_pd(_ZW7_s, _mm_permute_pd(z67, 0x1), z65);
        const __m128d z114 = _mm_xor_pd(_mm_permute_pd(z103, 0x1), _M_IM_n);
        const __m128d z69 = _mm_sub_pd(z66, z68);
        const __m128d z83 = _mm_xor_pd(_mm_permute_pd(z72, 0x1), _M_IM_n);
        const __m128d z101 = _mm_add_pd(z97, z99);
        const __m128d z108 = _mm_fnmadd_pd(_ZW7_s, _mm_permute_pd(z104, 0x1), z104);
        const __m128d z112 = _mm_fmadd_pd(_ZW7_s, _mm_permute_pd(z100, 0x1), z91);
        const __m128d z113 = _mm_fnmadd_pd(_ZW7_s, _mm_permute_pd(z100, 0x1), z91);
        const __m128d z115 = _mm_sub_pd(z114, z103);
        const __m128d z70 = _mm_add_pd(z66, z68);
        const __m128d z77 = _mm_fnmadd_pd(_ZW7_s, _mm_permute_pd(z73, 0x1), z73);
        const __m128d z84 = _mm_sub_pd(z83, z72);
        const __m128d z105 = _mm_sub_pd(z92, z101);
        const __m128d z109 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z108, z95);
        const __m128d z110 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z108, z95);
        const __m128d z116 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z115, z94);
        const __m128d z117 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z115, z94);
        const __m128d z136 = _mm_xor_pd(_mm_permute_pd(z112, 0x1), _M_IM_n);
        const __m128d z74 = _mm_sub_pd(z61, z70);
        const __m128d z75 = _mm_add_pd(z61, z70);
        const __m128d z78 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z77, z64);
        const __m128d z79 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z77, z64);
        const __m128d z81 = _mm_fmadd_pd(_ZW7_s, _mm_permute_pd(z69, 0x1), z60);
        const __m128d z82 = _mm_fnmadd_pd(_ZW7_s, _mm_permute_pd(z69, 0x1), z60);
        const __m128d z85 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z84, z63);
        const __m128d z86 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z84, z63);
        const __m128d z106 = _mm_add_pd(z92, z101);
        const __m128d z118 = _mm_sub_pd(z75, z106);
        const __m128d z119 = _mm_add_pd(z75, z106);
        const __m128d z120 = _mm_fmadd_pd(_ZW8_c, z110, _mm_mul_pd(_ZW8_s, _mm_permute_pd(z110, 0x1)));
        const __m128d z121 = _mm_sub_pd(z79, z120);
        const __m128d z122 = _mm_add_pd(z79, z120);
        const __m128d z127 = _mm_fmadd_pd(_ZW9_c, z117, _mm_mul_pd(_ZW9_s, _mm_permute_pd(z117, 0x1)));
        const __m128d z128 = _mm_sub_pd(z86, z127);
        const __m128d z129 = _mm_add_pd(z86, z127);
        const __m128d z131 = _mm_fmadd_pd(_ZW7_s, _mm_permute_pd(z105, 0x1), z74);
        const __m128d z132 = _mm_fnmadd_pd(_ZW7_s, _mm_permute_pd(z105, 0x1), z74);
        const __m128d z133 = _mm_fmadd_pd(_ZW10_c, z109, _mm_mul_pd(_ZW10_s, _mm_permute_pd(z109, 0x1)));
        const __m128d z134 = _mm_sub_pd(z78, z133);
        const __m128d z135 = _mm_add_pd(z78, z133);
        const __m128d z140 = _mm_fmadd_pd(_ZW11_c, z116, _mm_mul_pd(_ZW11_s, _mm_permute_pd(z116, 0x1)));
        const __m128d z141 = _mm_sub_pd(z85, z140);
        const __m128d z142 = _mm_add_pd(z85, z140);
        const __m128d z124 = _mm_fnmadd_pd(_ZW7_s, _mm_permute_pd(z113, 0x1), z113);
        const __m128d z125 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z124, z82);
        const __m128d z126 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z124, z82);
        const __m128d z137 = _mm_sub_pd(z136, z112);
        const __m128d z138 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z137, z81);
        const __m128d z139 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z137, z81);
        _mm_storeu_pd(&zout[2*((size_t)0*OLs + k)], z119);
        _mm_storeu_pd(&zout[2*((size_t)1*OLs + k)], z122);
        _mm_storeu_pd(&zout[2*((size_t)2*OLs + k)], z126);
        _mm_storeu_pd(&zout[2*((size_t)3*OLs + k)], z129);
        _mm_storeu_pd(&zout[2*((size_t)4*OLs + k)], z132);
        _mm_storeu_pd(&zout[2*((size_t)5*OLs + k)], z135);
        _mm_storeu_pd(&zout[2*((size_t)6*OLs + k)], z139);
        _mm_storeu_pd(&zout[2*((size_t)7*OLs + k)], z142);
        _mm_storeu_pd(&zout[2*((size_t)8*OLs - k - 0)], _mm_xor_pd(z118, _M_IM_n));
        _mm_storeu_pd(&zout[2*((size_t)7*OLs - k - 0)], _mm_xor_pd(z121, _M_IM_n));
        _mm_storeu_pd(&zout[2*((size_t)6*OLs - k - 0)], _mm_xor_pd(z125, _M_IM_n));
        _mm_storeu_pd(&zout[2*((size_t)5*OLs - k - 0)], _mm_xor_pd(z128, _M_IM_n));
        _mm_storeu_pd(&zout[2*((size_t)4*OLs - k - 0)], _mm_xor_pd(z131, _M_IM_n));
        _mm_storeu_pd(&zout[2*((size_t)3*OLs - k - 0)], _mm_xor_pd(z134, _M_IM_n));
        _mm_storeu_pd(&zout[2*((size_t)2*OLs - k - 0)], _mm_xor_pd(z138, _M_IM_n));
        _mm_storeu_pd(&zout[2*((size_t)1*OLs - k - 0)], _mm_xor_pd(z141, _M_IM_n));
        }
    }
    {  /* the self-mirrored columns 0 and count: one 2-lane pass */
        const double *twp = tw_re + (count / 2) * (size_t)120;
        { /* the self-mirrored columns 0 and count */
        const __m256d z0 = _mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)0*Ls)])), _mm_loadu_pd(&zin[2*((size_t)0*Ls + count)]), 1);
        const __m256d z1 = _mm256_xor_pd(_mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)0*Ls)])), _mm_loadu_pd(&zin[2*((size_t)0*Ls + count)]), 1), _M_IM);
        const __m256d z5 = _mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)1*Ls)])), _mm_loadu_pd(&zin[2*((size_t)1*Ls + count)]), 1);
        const __m256d z6 = _mm256_xor_pd(_mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)1*Ls)])), _mm_loadu_pd(&zin[2*((size_t)1*Ls + count)]), 1), _M_IM);
        const __m256d z10 = _mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)2*Ls)])), _mm_loadu_pd(&zin[2*((size_t)2*Ls + count)]), 1);
        const __m256d z11 = _mm256_xor_pd(_mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)2*Ls)])), _mm_loadu_pd(&zin[2*((size_t)2*Ls + count)]), 1), _M_IM);
        const __m256d z15 = _mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)3*Ls)])), _mm_loadu_pd(&zin[2*((size_t)3*Ls + count)]), 1);
        const __m256d z16 = _mm256_xor_pd(_mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)3*Ls)])), _mm_loadu_pd(&zin[2*((size_t)3*Ls + count)]), 1), _M_IM);
        const __m256d z20 = _mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)4*Ls)])), _mm_loadu_pd(&zin[2*((size_t)4*Ls + count)]), 1);
        const __m256d z21 = _mm256_xor_pd(_mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)4*Ls)])), _mm_loadu_pd(&zin[2*((size_t)4*Ls + count)]), 1), _M_IM);
        const __m256d z25 = _mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)5*Ls)])), _mm_loadu_pd(&zin[2*((size_t)5*Ls + count)]), 1);
        const __m256d z26 = _mm256_xor_pd(_mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)5*Ls)])), _mm_loadu_pd(&zin[2*((size_t)5*Ls + count)]), 1), _M_IM);
        const __m256d z30 = _mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)6*Ls)])), _mm_loadu_pd(&zin[2*((size_t)6*Ls + count)]), 1);
        const __m256d z31 = _mm256_xor_pd(_mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)6*Ls)])), _mm_loadu_pd(&zin[2*((size_t)6*Ls + count)]), 1), _M_IM);
        const __m256d z35 = _mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)7*Ls)])), _mm_loadu_pd(&zin[2*((size_t)7*Ls + count)]), 1);
        const __m256d z36 = _mm256_xor_pd(_mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)7*Ls)])), _mm_loadu_pd(&zin[2*((size_t)7*Ls + count)]), 1), _M_IM);
        const __m256d z2 = _mm256_sub_pd(z0, z1);
        const __m256d z3 = _mm256_xor_pd(_mm256_permute_pd(z2, 0x5), _M_IM);
        const __m256d z41 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[0]), z3, _mm256_mul_pd(_mm256_loadu_pd(&twp[4]), _mm256_permute_pd(z3, 0x5)));
        const __m256d z4 = _mm256_add_pd(z0, z1);
        const __m256d z40 = _mm256_mul_pd(_ZW0_c, z4);
        const __m256d z7 = _mm256_sub_pd(z5, z6);
        const __m256d z8 = _mm256_xor_pd(_mm256_permute_pd(z7, 0x5), _M_IM);
        const __m256d z9 = _mm256_add_pd(z5, z6);
        const __m256d z43 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[16]), z8, _mm256_mul_pd(_mm256_loadu_pd(&twp[20]), _mm256_permute_pd(z8, 0x5)));
        const __m256d z42 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[8]), z9, _mm256_mul_pd(_mm256_loadu_pd(&twp[12]), _mm256_permute_pd(z9, 0x5)));
        const __m256d z12 = _mm256_sub_pd(z10, z11);
        const __m256d z13 = _mm256_xor_pd(_mm256_permute_pd(z12, 0x5), _M_IM);
        const __m256d z14 = _mm256_add_pd(z10, z11);
        const __m256d z45 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[32]), z13, _mm256_mul_pd(_mm256_loadu_pd(&twp[36]), _mm256_permute_pd(z13, 0x5)));
        const __m256d z44 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[24]), z14, _mm256_mul_pd(_mm256_loadu_pd(&twp[28]), _mm256_permute_pd(z14, 0x5)));
        const __m256d z17 = _mm256_sub_pd(z15, z16);
        const __m256d z18 = _mm256_xor_pd(_mm256_permute_pd(z17, 0x5), _M_IM);
        const __m256d z19 = _mm256_add_pd(z15, z16);
        const __m256d z47 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[48]), z18, _mm256_mul_pd(_mm256_loadu_pd(&twp[52]), _mm256_permute_pd(z18, 0x5)));
        const __m256d z46 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[40]), z19, _mm256_mul_pd(_mm256_loadu_pd(&twp[44]), _mm256_permute_pd(z19, 0x5)));
        const __m256d z22 = _mm256_sub_pd(z20, z21);
        const __m256d z23 = _mm256_xor_pd(_mm256_permute_pd(z22, 0x5), _M_IM);
        const __m256d z49 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[64]), z23, _mm256_mul_pd(_mm256_loadu_pd(&twp[68]), _mm256_permute_pd(z23, 0x5)));
        const __m256d z24 = _mm256_add_pd(z20, z21);
        const __m256d z88 = _mm256_add_pd(z41, z49);
        const __m256d z48 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[56]), z24, _mm256_mul_pd(_mm256_loadu_pd(&twp[60]), _mm256_permute_pd(z24, 0x5)));
        const __m256d z87 = _mm256_sub_pd(z41, z49);
        const __m256d z56 = _mm256_sub_pd(z40, z48);
        const __m256d z57 = _mm256_add_pd(z40, z48);
        const __m256d z27 = _mm256_sub_pd(z25, z26);
        const __m256d z28 = _mm256_xor_pd(_mm256_permute_pd(z27, 0x5), _M_IM);
        const __m256d z29 = _mm256_add_pd(z25, z26);
        const __m256d z51 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[80]), z28, _mm256_mul_pd(_mm256_loadu_pd(&twp[84]), _mm256_permute_pd(z28, 0x5)));
        const __m256d z50 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[72]), z29, _mm256_mul_pd(_mm256_loadu_pd(&twp[76]), _mm256_permute_pd(z29, 0x5)));
        const __m256d z96 = _mm256_sub_pd(z43, z51);
        const __m256d z97 = _mm256_add_pd(z43, z51);
        const __m256d z65 = _mm256_sub_pd(z42, z50);
        const __m256d z66 = _mm256_add_pd(z42, z50);
        const __m256d z32 = _mm256_sub_pd(z30, z31);
        const __m256d z33 = _mm256_xor_pd(_mm256_permute_pd(z32, 0x5), _M_IM);
        const __m256d z34 = _mm256_add_pd(z30, z31);
        const __m256d z53 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[96]), z33, _mm256_mul_pd(_mm256_loadu_pd(&twp[100]), _mm256_permute_pd(z33, 0x5)));
        const __m256d z52 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[88]), z34, _mm256_mul_pd(_mm256_loadu_pd(&twp[92]), _mm256_permute_pd(z34, 0x5)));
        const __m256d z89 = _mm256_sub_pd(z45, z53);
        const __m256d z90 = _mm256_add_pd(z45, z53);
        const __m256d z58 = _mm256_sub_pd(z44, z52);
        const __m256d z91 = _mm256_sub_pd(z88, z90);
        const __m256d z59 = _mm256_add_pd(z44, z52);
        const __m256d z92 = _mm256_add_pd(z88, z90);
        const __m256d z94 = _mm256_fmadd_pd(_ZW1_s, _mm256_permute_pd(z89, 0x5), z87);
        const __m256d z95 = _mm256_fnmadd_pd(_ZW1_s, _mm256_permute_pd(z89, 0x5), z87);
        const __m256d z60 = _mm256_sub_pd(z57, z59);
        const __m256d z61 = _mm256_add_pd(z57, z59);
        const __m256d z63 = _mm256_fmadd_pd(_ZW1_s, _mm256_permute_pd(z58, 0x5), z56);
        const __m256d z64 = _mm256_fnmadd_pd(_ZW1_s, _mm256_permute_pd(z58, 0x5), z56);
        const __m256d z37 = _mm256_sub_pd(z35, z36);
        const __m256d z38 = _mm256_xor_pd(_mm256_permute_pd(z37, 0x5), _M_IM);
        const __m256d z39 = _mm256_add_pd(z35, z36);
        const __m256d z55 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[112]), z38, _mm256_mul_pd(_mm256_loadu_pd(&twp[116]), _mm256_permute_pd(z38, 0x5)));
        const __m256d z54 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[104]), z39, _mm256_mul_pd(_mm256_loadu_pd(&twp[108]), _mm256_permute_pd(z39, 0x5)));
        const __m256d z98 = _mm256_sub_pd(z47, z55);
        const __m256d z67 = _mm256_sub_pd(z46, z54);
        const __m256d z99 = _mm256_add_pd(z47, z55);
        const __m256d z100 = _mm256_sub_pd(z97, z99);
        const __m256d z103 = _mm256_fmadd_pd(_ZW1_s, _mm256_permute_pd(z98, 0x5), z96);
        const __m256d z104 = _mm256_fnmadd_pd(_ZW1_s, _mm256_permute_pd(z98, 0x5), z96);
        const __m256d z68 = _mm256_add_pd(z46, z54);
        const __m256d z72 = _mm256_fmadd_pd(_ZW1_s, _mm256_permute_pd(z67, 0x5), z65);
        const __m256d z73 = _mm256_fnmadd_pd(_ZW1_s, _mm256_permute_pd(z67, 0x5), z65);
        const __m256d z114 = _mm256_xor_pd(_mm256_permute_pd(z103, 0x5), _M_IM);
        const __m256d z69 = _mm256_sub_pd(z66, z68);
        const __m256d z83 = _mm256_xor_pd(_mm256_permute_pd(z72, 0x5), _M_IM);
        const __m256d z101 = _mm256_add_pd(z97, z99);
        const __m256d z108 = _mm256_fnmadd_pd(_ZW1_s, _mm256_permute_pd(z104, 0x5), z104);
        const __m256d z112 = _mm256_fmadd_pd(_ZW1_s, _mm256_permute_pd(z100, 0x5), z91);
        const __m256d z113 = _mm256_fnmadd_pd(_ZW1_s, _mm256_permute_pd(z100, 0x5), z91);
        const __m256d z115 = _mm256_sub_pd(z114, z103);
        const __m256d z70 = _mm256_add_pd(z66, z68);
        const __m256d z77 = _mm256_fnmadd_pd(_ZW1_s, _mm256_permute_pd(z73, 0x5), z73);
        const __m256d z84 = _mm256_sub_pd(z83, z72);
        const __m256d z105 = _mm256_sub_pd(z92, z101);
        const __m256d z109 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z108, z95);
        const __m256d z110 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z108, z95);
        const __m256d z116 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z115, z94);
        const __m256d z117 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z115, z94);
        const __m256d z136 = _mm256_xor_pd(_mm256_permute_pd(z112, 0x5), _M_IM);
        const __m256d z74 = _mm256_sub_pd(z61, z70);
        const __m256d z75 = _mm256_add_pd(z61, z70);
        const __m256d z78 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z77, z64);
        const __m256d z79 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z77, z64);
        const __m256d z81 = _mm256_fmadd_pd(_ZW1_s, _mm256_permute_pd(z69, 0x5), z60);
        const __m256d z82 = _mm256_fnmadd_pd(_ZW1_s, _mm256_permute_pd(z69, 0x5), z60);
        const __m256d z85 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z84, z63);
        const __m256d z86 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z84, z63);
        const __m256d z106 = _mm256_add_pd(z92, z101);
        const __m256d z118 = _mm256_sub_pd(z75, z106);
        const __m256d z119 = _mm256_add_pd(z75, z106);
        const __m256d z120 = _mm256_fmadd_pd(_ZW2_c, z110, _mm256_mul_pd(_ZW2_s, _mm256_permute_pd(z110, 0x5)));
        const __m256d z121 = _mm256_sub_pd(z79, z120);
        const __m256d z122 = _mm256_add_pd(z79, z120);
        const __m256d z127 = _mm256_fmadd_pd(_ZW3_c, z117, _mm256_mul_pd(_ZW3_s, _mm256_permute_pd(z117, 0x5)));
        const __m256d z128 = _mm256_sub_pd(z86, z127);
        const __m256d z129 = _mm256_add_pd(z86, z127);
        const __m256d z131 = _mm256_fmadd_pd(_ZW1_s, _mm256_permute_pd(z105, 0x5), z74);
        const __m256d z132 = _mm256_fnmadd_pd(_ZW1_s, _mm256_permute_pd(z105, 0x5), z74);
        const __m256d z133 = _mm256_fmadd_pd(_ZW4_c, z109, _mm256_mul_pd(_ZW4_s, _mm256_permute_pd(z109, 0x5)));
        const __m256d z134 = _mm256_sub_pd(z78, z133);
        const __m256d z135 = _mm256_add_pd(z78, z133);
        const __m256d z140 = _mm256_fmadd_pd(_ZW5_c, z116, _mm256_mul_pd(_ZW5_s, _mm256_permute_pd(z116, 0x5)));
        const __m256d z141 = _mm256_sub_pd(z85, z140);
        const __m256d z142 = _mm256_add_pd(z85, z140);
        const __m256d z124 = _mm256_fnmadd_pd(_ZW1_s, _mm256_permute_pd(z113, 0x5), z113);
        const __m256d z125 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z124, z82);
        const __m256d z126 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z124, z82);
        const __m256d z137 = _mm256_sub_pd(z136, z112);
        const __m256d z138 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z137, z81);
        const __m256d z139 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z137, z81);
        _mm_storeu_pd(&zout[2*((size_t)0*OLs)], _mm256_castpd256_pd128(z119));
        _mm_storeu_pd(&zout[2*((size_t)0*OLs + count)], _mm256_extractf128_pd(z119, 1));
        _mm_storeu_pd(&zout[2*((size_t)1*OLs)], _mm256_castpd256_pd128(z122));
        _mm_storeu_pd(&zout[2*((size_t)1*OLs + count)], _mm256_extractf128_pd(z122, 1));
        _mm_storeu_pd(&zout[2*((size_t)2*OLs)], _mm256_castpd256_pd128(z126));
        _mm_storeu_pd(&zout[2*((size_t)2*OLs + count)], _mm256_extractf128_pd(z126, 1));
        _mm_storeu_pd(&zout[2*((size_t)3*OLs)], _mm256_castpd256_pd128(z129));
        _mm_storeu_pd(&zout[2*((size_t)3*OLs + count)], _mm256_extractf128_pd(z129, 1));
        _mm_storeu_pd(&zout[2*((size_t)4*OLs)], _mm256_castpd256_pd128(z132));
        _mm_storeu_pd(&zout[2*((size_t)4*OLs + count)], _mm256_extractf128_pd(z132, 1));
        _mm_storeu_pd(&zout[2*((size_t)5*OLs)], _mm256_castpd256_pd128(z135));
        _mm_storeu_pd(&zout[2*((size_t)5*OLs + count)], _mm256_extractf128_pd(z135, 1));
        _mm_storeu_pd(&zout[2*((size_t)6*OLs)], _mm256_castpd256_pd128(z139));
        _mm_storeu_pd(&zout[2*((size_t)6*OLs + count)], _mm256_extractf128_pd(z139, 1));
        _mm_storeu_pd(&zout[2*((size_t)7*OLs)], _mm256_castpd256_pd128(z142));
        _mm_storeu_pd(&zout[2*((size_t)7*OLs + count)], _mm256_extractf128_pd(z142, 1));
        _mm_storeu_pd(&zout[2*((size_t)8*OLs)], _mm256_castpd256_pd128(z118));
        }
    }
}
