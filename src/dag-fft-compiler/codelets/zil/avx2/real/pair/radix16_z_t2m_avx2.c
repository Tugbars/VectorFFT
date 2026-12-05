/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix16_z_t2m_fwd_avx2 - the last forward stage, of radix 16, of a real transform of N = R1 x
 * R2 points: from the half spectra of the real columns to the half spectrum.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   R1 = 16 is the radix of this stage. Its input is the plane that the real first stage (r2z)
 *   left: R1 rows, Ls apart, each the half spectrum of one real column of R2 points, with R2/2
 *   slots stored. For each column p this stage multiplies each leg by its twiddle and takes the
 *   forward DFT of the R1 legs. Output q goes to X[q*R2 + p] for q below R1/2, and otherwise,
 *   conjugated, to the mirror X[(R1 - q)*R2 - p], which lies in the unused half of a row. The
 *   result is the half spectrum X[0..N/2], the bins that a real input does not repeat. The stage
 *   works in place: zout may be zin.
 *   tw_re holds the twiddle records: one set for each pair of columns, in sequence, and then the
 *   set of the two columns that are their own mirrors, at index count / 2. A set is 15 records of
 *   8 values: the cosines of the columns, each twice, and then their sines with alternating sign.
 *   Ls and OLs are the distances between the legs of the input and of the output. tw_im, Gs and
 *   OGs are not used.
 *   `count` is R2/2, the number of stored columns. The columns 1 to count - 1 run two for each
 *   iteration of the main loop, and a last one in 128-bit vectors. The columns 0 and count are
 *   their own mirrors: they run together, as one pass of two lanes.
 *
 * Figures, one iteration of the main loop: 2 columns
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             119: 41 add/sub, 19 mul, 48 fused multiply-add, 11 sign flips
 *   shuffles               47
 *   loads / stores         46 / 16
 *   values alive at once   18 at most, in the order written
 *   stack, GCC 16.2 -O3    45 stores, 50 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 16 --cil-t2m --isa avx2 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m256d _M_IM = { 0.0, -0.0, 0.0, -0.0 };  /* negate im lanes: conj, x*(-i) */
static const __m128d _M_IM_n = { 0.0, -0.0 };  /* tail twin */
static const __m256d _ZW0_c = { 1, 1, 1, 1 };
static const __m256d _ZW0_s = { -1, 1, -1, 1 };
static const __m256d _ZW1_c = { 0.92387953251128674, 0.92387953251128674, 0.92387953251128674, 0.92387953251128674 };
static const __m256d _ZW1_s = { 0.38268343236508978, -0.38268343236508978, 0.38268343236508978, -0.38268343236508978 };
static const __m256d _ZW2_c = { 0.38268343236508984, 0.38268343236508984, 0.38268343236508984, 0.38268343236508984 };
static const __m256d _ZW2_s = { 0.92387953251128674, -0.92387953251128674, 0.92387953251128674, -0.92387953251128674 };
static const __m256d _ZW3_c = { -0.38268343236508973, -0.38268343236508973, -0.38268343236508973, -0.38268343236508973 };
static const __m256d _ZW3_s = { 0.92387953251128674, -0.92387953251128674, 0.92387953251128674, -0.92387953251128674 };
static const __m256d _ZW4_c = { -0.92387953251128674, -0.92387953251128674, -0.92387953251128674, -0.92387953251128674 };
static const __m256d _ZW4_s = { 0.38268343236508989, -0.38268343236508989, 0.38268343236508989, -0.38268343236508989 };
static const __m128d _ZW5_c = { 1, 1 };
static const __m128d _ZW5_s = { -1, 1 };
static const __m128d _ZW6_c = { 0.92387953251128674, 0.92387953251128674 };
static const __m128d _ZW6_s = { 0.38268343236508978, -0.38268343236508978 };
static const __m128d _ZW7_c = { 0.38268343236508984, 0.38268343236508984 };
static const __m128d _ZW7_s = { 0.92387953251128674, -0.92387953251128674 };
static const __m128d _ZW8_c = { -0.38268343236508973, -0.38268343236508973 };
static const __m128d _ZW8_s = { 0.92387953251128674, -0.92387953251128674 };
static const __m128d _ZW9_c = { -0.92387953251128674, -0.92387953251128674 };
static const __m128d _ZW9_s = { 0.38268343236508989, -0.38268343236508989 };

__attribute__((target("avx2,fma")))
void radix16_z_t2m_fwd_avx2(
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
        const __m256d z63 = _mm256_add_pd(z2, z18);
        const __m256d z62 = _mm256_sub_pd(z2, z18);
        const __m256d z20 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[72]), z19, _mm256_mul_pd(_mm256_loadu_pd(&twp[76]), _mm256_permute_pd(z19, 0x5)));
        const __m256d z40 = _mm256_sub_pd(z4, z20);
        const __m256d z41 = _mm256_add_pd(z4, z20);
        const __m256d z22 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[80]), z21, _mm256_mul_pd(_mm256_loadu_pd(&twp[84]), _mm256_permute_pd(z21, 0x5)));
        const __m256d z71 = _mm256_sub_pd(z6, z22);
        const __m256d z72 = _mm256_add_pd(z6, z22);
        const __m256d z24 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[88]), z23, _mm256_mul_pd(_mm256_loadu_pd(&twp[92]), _mm256_permute_pd(z23, 0x5)));
        const __m256d z33 = _mm256_sub_pd(z8, z24);
        const __m256d z34 = _mm256_add_pd(z8, z24);
        const __m256d z35 = _mm256_sub_pd(z32, z34);
        const __m256d z36 = _mm256_add_pd(z32, z34);
        const __m256d z38 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z33, 0x5), z31);
        const __m256d z39 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z33, 0x5), z31);
        const __m256d z26 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[96]), z25, _mm256_mul_pd(_mm256_loadu_pd(&twp[100]), _mm256_permute_pd(z25, 0x5)));
        const __m256d z64 = _mm256_sub_pd(z10, z26);
        const __m256d z65 = _mm256_add_pd(z10, z26);
        const __m256d z66 = _mm256_sub_pd(z63, z65);
        const __m256d z67 = _mm256_add_pd(z63, z65);
        const __m256d z69 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z64, 0x5), z62);
        const __m256d z70 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z64, 0x5), z62);
        const __m256d z28 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[104]), z27, _mm256_mul_pd(_mm256_loadu_pd(&twp[108]), _mm256_permute_pd(z27, 0x5)));
        const __m256d z42 = _mm256_sub_pd(z12, z28);
        const __m256d z43 = _mm256_add_pd(z12, z28);
        const __m256d z47 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z42, 0x5), z40);
        const __m256d z48 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z42, 0x5), z40);
        const __m256d z44 = _mm256_sub_pd(z41, z43);
        const __m256d z58 = _mm256_xor_pd(_mm256_permute_pd(z47, 0x5), _M_IM);
        const __m256d z45 = _mm256_add_pd(z41, z43);
        const __m256d z52 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z48, 0x5), z48);
        const __m256d z59 = _mm256_sub_pd(z58, z47);
        const __m256d z49 = _mm256_sub_pd(z36, z45);
        const __m256d z50 = _mm256_add_pd(z36, z45);
        const __m256d z53 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z52, z39);
        const __m256d z54 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z52, z39);
        const __m256d z56 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z44, 0x5), z35);
        const __m256d z57 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z44, 0x5), z35);
        const __m256d z60 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z59, z38);
        const __m256d z61 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z59, z38);
        const __m256d z30 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[112]), z29, _mm256_mul_pd(_mm256_loadu_pd(&twp[116]), _mm256_permute_pd(z29, 0x5)));
        const __m256d z73 = _mm256_sub_pd(z14, z30);
        const __m256d z74 = _mm256_add_pd(z14, z30);
        const __m256d z75 = _mm256_sub_pd(z72, z74);
        const __m256d z78 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z73, 0x5), z71);
        const __m256d z79 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z73, 0x5), z71);
        const __m256d z89 = _mm256_xor_pd(_mm256_permute_pd(z78, 0x5), _M_IM);
        const __m256d z76 = _mm256_add_pd(z72, z74);
        const __m256d z83 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z79, 0x5), z79);
        const __m256d z87 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z75, 0x5), z66);
        const __m256d z88 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z75, 0x5), z66);
        const __m256d z90 = _mm256_sub_pd(z89, z78);
        const __m256d z80 = _mm256_sub_pd(z67, z76);
        const __m256d z84 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z83, z70);
        const __m256d z85 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z83, z70);
        const __m256d z91 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z90, z69);
        const __m256d z92 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z90, z69);
        const __m256d z111 = _mm256_xor_pd(_mm256_permute_pd(z87, 0x5), _M_IM);
        const __m256d z81 = _mm256_add_pd(z67, z76);
        const __m256d z93 = _mm256_sub_pd(z50, z81);
        const __m256d z94 = _mm256_add_pd(z50, z81);
        const __m256d z95 = _mm256_fmadd_pd(_ZW1_c, z85, _mm256_mul_pd(_ZW1_s, _mm256_permute_pd(z85, 0x5)));
        const __m256d z96 = _mm256_sub_pd(z54, z95);
        const __m256d z97 = _mm256_add_pd(z54, z95);
        const __m256d z102 = _mm256_fmadd_pd(_ZW2_c, z92, _mm256_mul_pd(_ZW2_s, _mm256_permute_pd(z92, 0x5)));
        const __m256d z103 = _mm256_sub_pd(z61, z102);
        const __m256d z104 = _mm256_add_pd(z61, z102);
        const __m256d z106 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z80, 0x5), z49);
        const __m256d z107 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z80, 0x5), z49);
        const __m256d z108 = _mm256_fmadd_pd(_ZW3_c, z84, _mm256_mul_pd(_ZW3_s, _mm256_permute_pd(z84, 0x5)));
        const __m256d z109 = _mm256_sub_pd(z53, z108);
        const __m256d z110 = _mm256_add_pd(z53, z108);
        const __m256d z115 = _mm256_fmadd_pd(_ZW4_c, z91, _mm256_mul_pd(_ZW4_s, _mm256_permute_pd(z91, 0x5)));
        const __m256d z116 = _mm256_sub_pd(z60, z115);
        const __m256d z117 = _mm256_add_pd(z60, z115);
        const __m256d z99 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z88, 0x5), z88);
        const __m256d z100 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z99, z57);
        const __m256d z101 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z99, z57);
        const __m256d z112 = _mm256_sub_pd(z111, z87);
        const __m256d z113 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z112, z56);
        const __m256d z114 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z112, z56);
        _mm256_storeu_pd(&zout[2*((size_t)0*OLs + k)], z94);
        _mm256_storeu_pd(&zout[2*((size_t)1*OLs + k)], z97);
        _mm256_storeu_pd(&zout[2*((size_t)2*OLs + k)], z101);
        _mm256_storeu_pd(&zout[2*((size_t)3*OLs + k)], z104);
        _mm256_storeu_pd(&zout[2*((size_t)4*OLs + k)], z107);
        _mm256_storeu_pd(&zout[2*((size_t)5*OLs + k)], z110);
        _mm256_storeu_pd(&zout[2*((size_t)6*OLs + k)], z114);
        _mm256_storeu_pd(&zout[2*((size_t)7*OLs + k)], z117);
        _mm256_storeu_pd(&zout[2*((size_t)8*OLs - k - 1)], _mm256_xor_pd(_mm256_permute4x64_pd(z93, 0x4E), _M_IM));
        _mm256_storeu_pd(&zout[2*((size_t)7*OLs - k - 1)], _mm256_xor_pd(_mm256_permute4x64_pd(z96, 0x4E), _M_IM));
        _mm256_storeu_pd(&zout[2*((size_t)6*OLs - k - 1)], _mm256_xor_pd(_mm256_permute4x64_pd(z100, 0x4E), _M_IM));
        _mm256_storeu_pd(&zout[2*((size_t)5*OLs - k - 1)], _mm256_xor_pd(_mm256_permute4x64_pd(z103, 0x4E), _M_IM));
        _mm256_storeu_pd(&zout[2*((size_t)4*OLs - k - 1)], _mm256_xor_pd(_mm256_permute4x64_pd(z106, 0x4E), _M_IM));
        _mm256_storeu_pd(&zout[2*((size_t)3*OLs - k - 1)], _mm256_xor_pd(_mm256_permute4x64_pd(z109, 0x4E), _M_IM));
        _mm256_storeu_pd(&zout[2*((size_t)2*OLs - k - 1)], _mm256_xor_pd(_mm256_permute4x64_pd(z113, 0x4E), _M_IM));
        _mm256_storeu_pd(&zout[2*((size_t)1*OLs - k - 1)], _mm256_xor_pd(_mm256_permute4x64_pd(z116, 0x4E), _M_IM));
        }
    }
    if (k < count) {  /* the last regular column: the same DAG at VEX-128 */
        const double *twp = tw_re + ((k - 1) / 2) * (size_t)120;
        { /* the last regular column at VEX-128 */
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
        const __m128d z63 = _mm_add_pd(z2, z18);
        const __m128d z62 = _mm_sub_pd(z2, z18);
        const __m128d z20 = _mm_fmadd_pd(_mm_loadu_pd(&twp[72]), z19, _mm_mul_pd(_mm_loadu_pd(&twp[76]), _mm_permute_pd(z19, 0x1)));
        const __m128d z40 = _mm_sub_pd(z4, z20);
        const __m128d z41 = _mm_add_pd(z4, z20);
        const __m128d z22 = _mm_fmadd_pd(_mm_loadu_pd(&twp[80]), z21, _mm_mul_pd(_mm_loadu_pd(&twp[84]), _mm_permute_pd(z21, 0x1)));
        const __m128d z71 = _mm_sub_pd(z6, z22);
        const __m128d z72 = _mm_add_pd(z6, z22);
        const __m128d z24 = _mm_fmadd_pd(_mm_loadu_pd(&twp[88]), z23, _mm_mul_pd(_mm_loadu_pd(&twp[92]), _mm_permute_pd(z23, 0x1)));
        const __m128d z33 = _mm_sub_pd(z8, z24);
        const __m128d z34 = _mm_add_pd(z8, z24);
        const __m128d z35 = _mm_sub_pd(z32, z34);
        const __m128d z36 = _mm_add_pd(z32, z34);
        const __m128d z38 = _mm_fmadd_pd(_ZW5_s, _mm_permute_pd(z33, 0x1), z31);
        const __m128d z39 = _mm_fnmadd_pd(_ZW5_s, _mm_permute_pd(z33, 0x1), z31);
        const __m128d z26 = _mm_fmadd_pd(_mm_loadu_pd(&twp[96]), z25, _mm_mul_pd(_mm_loadu_pd(&twp[100]), _mm_permute_pd(z25, 0x1)));
        const __m128d z64 = _mm_sub_pd(z10, z26);
        const __m128d z65 = _mm_add_pd(z10, z26);
        const __m128d z66 = _mm_sub_pd(z63, z65);
        const __m128d z67 = _mm_add_pd(z63, z65);
        const __m128d z69 = _mm_fmadd_pd(_ZW5_s, _mm_permute_pd(z64, 0x1), z62);
        const __m128d z70 = _mm_fnmadd_pd(_ZW5_s, _mm_permute_pd(z64, 0x1), z62);
        const __m128d z28 = _mm_fmadd_pd(_mm_loadu_pd(&twp[104]), z27, _mm_mul_pd(_mm_loadu_pd(&twp[108]), _mm_permute_pd(z27, 0x1)));
        const __m128d z42 = _mm_sub_pd(z12, z28);
        const __m128d z43 = _mm_add_pd(z12, z28);
        const __m128d z47 = _mm_fmadd_pd(_ZW5_s, _mm_permute_pd(z42, 0x1), z40);
        const __m128d z48 = _mm_fnmadd_pd(_ZW5_s, _mm_permute_pd(z42, 0x1), z40);
        const __m128d z44 = _mm_sub_pd(z41, z43);
        const __m128d z58 = _mm_xor_pd(_mm_permute_pd(z47, 0x1), _M_IM_n);
        const __m128d z45 = _mm_add_pd(z41, z43);
        const __m128d z52 = _mm_fnmadd_pd(_ZW5_s, _mm_permute_pd(z48, 0x1), z48);
        const __m128d z59 = _mm_sub_pd(z58, z47);
        const __m128d z49 = _mm_sub_pd(z36, z45);
        const __m128d z50 = _mm_add_pd(z36, z45);
        const __m128d z53 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z52, z39);
        const __m128d z54 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z52, z39);
        const __m128d z56 = _mm_fmadd_pd(_ZW5_s, _mm_permute_pd(z44, 0x1), z35);
        const __m128d z57 = _mm_fnmadd_pd(_ZW5_s, _mm_permute_pd(z44, 0x1), z35);
        const __m128d z60 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z59, z38);
        const __m128d z61 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z59, z38);
        const __m128d z30 = _mm_fmadd_pd(_mm_loadu_pd(&twp[112]), z29, _mm_mul_pd(_mm_loadu_pd(&twp[116]), _mm_permute_pd(z29, 0x1)));
        const __m128d z73 = _mm_sub_pd(z14, z30);
        const __m128d z74 = _mm_add_pd(z14, z30);
        const __m128d z75 = _mm_sub_pd(z72, z74);
        const __m128d z78 = _mm_fmadd_pd(_ZW5_s, _mm_permute_pd(z73, 0x1), z71);
        const __m128d z79 = _mm_fnmadd_pd(_ZW5_s, _mm_permute_pd(z73, 0x1), z71);
        const __m128d z89 = _mm_xor_pd(_mm_permute_pd(z78, 0x1), _M_IM_n);
        const __m128d z76 = _mm_add_pd(z72, z74);
        const __m128d z83 = _mm_fnmadd_pd(_ZW5_s, _mm_permute_pd(z79, 0x1), z79);
        const __m128d z87 = _mm_fmadd_pd(_ZW5_s, _mm_permute_pd(z75, 0x1), z66);
        const __m128d z88 = _mm_fnmadd_pd(_ZW5_s, _mm_permute_pd(z75, 0x1), z66);
        const __m128d z90 = _mm_sub_pd(z89, z78);
        const __m128d z80 = _mm_sub_pd(z67, z76);
        const __m128d z84 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z83, z70);
        const __m128d z85 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z83, z70);
        const __m128d z91 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z90, z69);
        const __m128d z92 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z90, z69);
        const __m128d z111 = _mm_xor_pd(_mm_permute_pd(z87, 0x1), _M_IM_n);
        const __m128d z81 = _mm_add_pd(z67, z76);
        const __m128d z93 = _mm_sub_pd(z50, z81);
        const __m128d z94 = _mm_add_pd(z50, z81);
        const __m128d z95 = _mm_fmadd_pd(_ZW6_c, z85, _mm_mul_pd(_ZW6_s, _mm_permute_pd(z85, 0x1)));
        const __m128d z96 = _mm_sub_pd(z54, z95);
        const __m128d z97 = _mm_add_pd(z54, z95);
        const __m128d z102 = _mm_fmadd_pd(_ZW7_c, z92, _mm_mul_pd(_ZW7_s, _mm_permute_pd(z92, 0x1)));
        const __m128d z103 = _mm_sub_pd(z61, z102);
        const __m128d z104 = _mm_add_pd(z61, z102);
        const __m128d z106 = _mm_fmadd_pd(_ZW5_s, _mm_permute_pd(z80, 0x1), z49);
        const __m128d z107 = _mm_fnmadd_pd(_ZW5_s, _mm_permute_pd(z80, 0x1), z49);
        const __m128d z108 = _mm_fmadd_pd(_ZW8_c, z84, _mm_mul_pd(_ZW8_s, _mm_permute_pd(z84, 0x1)));
        const __m128d z109 = _mm_sub_pd(z53, z108);
        const __m128d z110 = _mm_add_pd(z53, z108);
        const __m128d z115 = _mm_fmadd_pd(_ZW9_c, z91, _mm_mul_pd(_ZW9_s, _mm_permute_pd(z91, 0x1)));
        const __m128d z116 = _mm_sub_pd(z60, z115);
        const __m128d z117 = _mm_add_pd(z60, z115);
        const __m128d z99 = _mm_fnmadd_pd(_ZW5_s, _mm_permute_pd(z88, 0x1), z88);
        const __m128d z100 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z99, z57);
        const __m128d z101 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z99, z57);
        const __m128d z112 = _mm_sub_pd(z111, z87);
        const __m128d z113 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z112, z56);
        const __m128d z114 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z112, z56);
        _mm_storeu_pd(&zout[2*((size_t)0*OLs + k)], z94);
        _mm_storeu_pd(&zout[2*((size_t)1*OLs + k)], z97);
        _mm_storeu_pd(&zout[2*((size_t)2*OLs + k)], z101);
        _mm_storeu_pd(&zout[2*((size_t)3*OLs + k)], z104);
        _mm_storeu_pd(&zout[2*((size_t)4*OLs + k)], z107);
        _mm_storeu_pd(&zout[2*((size_t)5*OLs + k)], z110);
        _mm_storeu_pd(&zout[2*((size_t)6*OLs + k)], z114);
        _mm_storeu_pd(&zout[2*((size_t)7*OLs + k)], z117);
        _mm_storeu_pd(&zout[2*((size_t)8*OLs - k - 0)], _mm_xor_pd(z93, _M_IM_n));
        _mm_storeu_pd(&zout[2*((size_t)7*OLs - k - 0)], _mm_xor_pd(z96, _M_IM_n));
        _mm_storeu_pd(&zout[2*((size_t)6*OLs - k - 0)], _mm_xor_pd(z100, _M_IM_n));
        _mm_storeu_pd(&zout[2*((size_t)5*OLs - k - 0)], _mm_xor_pd(z103, _M_IM_n));
        _mm_storeu_pd(&zout[2*((size_t)4*OLs - k - 0)], _mm_xor_pd(z106, _M_IM_n));
        _mm_storeu_pd(&zout[2*((size_t)3*OLs - k - 0)], _mm_xor_pd(z109, _M_IM_n));
        _mm_storeu_pd(&zout[2*((size_t)2*OLs - k - 0)], _mm_xor_pd(z113, _M_IM_n));
        _mm_storeu_pd(&zout[2*((size_t)1*OLs - k - 0)], _mm_xor_pd(z116, _M_IM_n));
        }
    }
    {  /* the self-mirrored columns 0 and count: one 2-lane pass */
        const double *twp = tw_re + (count / 2) * (size_t)120;
        { /* the self-mirrored columns 0 and count */
        const __m256d z0 = _mm256_blend_pd(_mm256_permute4x64_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)0*Ls)])), 0x50), _mm256_setzero_pd(), 0xA);
        const __m256d z1 = _mm256_blend_pd(_mm256_permute4x64_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)1*Ls)])), 0x50), _mm256_setzero_pd(), 0xA);
        const __m256d z3 = _mm256_blend_pd(_mm256_permute4x64_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)2*Ls)])), 0x50), _mm256_setzero_pd(), 0xA);
        const __m256d z5 = _mm256_blend_pd(_mm256_permute4x64_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)3*Ls)])), 0x50), _mm256_setzero_pd(), 0xA);
        const __m256d z7 = _mm256_blend_pd(_mm256_permute4x64_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)4*Ls)])), 0x50), _mm256_setzero_pd(), 0xA);
        const __m256d z9 = _mm256_blend_pd(_mm256_permute4x64_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)5*Ls)])), 0x50), _mm256_setzero_pd(), 0xA);
        const __m256d z11 = _mm256_blend_pd(_mm256_permute4x64_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)6*Ls)])), 0x50), _mm256_setzero_pd(), 0xA);
        const __m256d z13 = _mm256_blend_pd(_mm256_permute4x64_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)7*Ls)])), 0x50), _mm256_setzero_pd(), 0xA);
        const __m256d z15 = _mm256_blend_pd(_mm256_permute4x64_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)8*Ls)])), 0x50), _mm256_setzero_pd(), 0xA);
        const __m256d z17 = _mm256_blend_pd(_mm256_permute4x64_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)9*Ls)])), 0x50), _mm256_setzero_pd(), 0xA);
        const __m256d z19 = _mm256_blend_pd(_mm256_permute4x64_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)10*Ls)])), 0x50), _mm256_setzero_pd(), 0xA);
        const __m256d z21 = _mm256_blend_pd(_mm256_permute4x64_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)11*Ls)])), 0x50), _mm256_setzero_pd(), 0xA);
        const __m256d z23 = _mm256_blend_pd(_mm256_permute4x64_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)12*Ls)])), 0x50), _mm256_setzero_pd(), 0xA);
        const __m256d z25 = _mm256_blend_pd(_mm256_permute4x64_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)13*Ls)])), 0x50), _mm256_setzero_pd(), 0xA);
        const __m256d z27 = _mm256_blend_pd(_mm256_permute4x64_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)14*Ls)])), 0x50), _mm256_setzero_pd(), 0xA);
        const __m256d z29 = _mm256_blend_pd(_mm256_permute4x64_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)15*Ls)])), 0x50), _mm256_setzero_pd(), 0xA);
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
        const __m256d z63 = _mm256_add_pd(z2, z18);
        const __m256d z62 = _mm256_sub_pd(z2, z18);
        const __m256d z20 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[72]), z19, _mm256_mul_pd(_mm256_loadu_pd(&twp[76]), _mm256_permute_pd(z19, 0x5)));
        const __m256d z40 = _mm256_sub_pd(z4, z20);
        const __m256d z41 = _mm256_add_pd(z4, z20);
        const __m256d z22 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[80]), z21, _mm256_mul_pd(_mm256_loadu_pd(&twp[84]), _mm256_permute_pd(z21, 0x5)));
        const __m256d z71 = _mm256_sub_pd(z6, z22);
        const __m256d z72 = _mm256_add_pd(z6, z22);
        const __m256d z24 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[88]), z23, _mm256_mul_pd(_mm256_loadu_pd(&twp[92]), _mm256_permute_pd(z23, 0x5)));
        const __m256d z33 = _mm256_sub_pd(z8, z24);
        const __m256d z34 = _mm256_add_pd(z8, z24);
        const __m256d z35 = _mm256_sub_pd(z32, z34);
        const __m256d z36 = _mm256_add_pd(z32, z34);
        const __m256d z38 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z33, 0x5), z31);
        const __m256d z39 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z33, 0x5), z31);
        const __m256d z26 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[96]), z25, _mm256_mul_pd(_mm256_loadu_pd(&twp[100]), _mm256_permute_pd(z25, 0x5)));
        const __m256d z64 = _mm256_sub_pd(z10, z26);
        const __m256d z65 = _mm256_add_pd(z10, z26);
        const __m256d z66 = _mm256_sub_pd(z63, z65);
        const __m256d z67 = _mm256_add_pd(z63, z65);
        const __m256d z69 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z64, 0x5), z62);
        const __m256d z70 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z64, 0x5), z62);
        const __m256d z28 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[104]), z27, _mm256_mul_pd(_mm256_loadu_pd(&twp[108]), _mm256_permute_pd(z27, 0x5)));
        const __m256d z42 = _mm256_sub_pd(z12, z28);
        const __m256d z43 = _mm256_add_pd(z12, z28);
        const __m256d z47 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z42, 0x5), z40);
        const __m256d z48 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z42, 0x5), z40);
        const __m256d z44 = _mm256_sub_pd(z41, z43);
        const __m256d z58 = _mm256_xor_pd(_mm256_permute_pd(z47, 0x5), _M_IM);
        const __m256d z45 = _mm256_add_pd(z41, z43);
        const __m256d z52 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z48, 0x5), z48);
        const __m256d z59 = _mm256_sub_pd(z58, z47);
        const __m256d z49 = _mm256_sub_pd(z36, z45);
        const __m256d z50 = _mm256_add_pd(z36, z45);
        const __m256d z53 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z52, z39);
        const __m256d z54 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z52, z39);
        const __m256d z56 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z44, 0x5), z35);
        const __m256d z57 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z44, 0x5), z35);
        const __m256d z60 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z59, z38);
        const __m256d z61 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z59, z38);
        const __m256d z30 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[112]), z29, _mm256_mul_pd(_mm256_loadu_pd(&twp[116]), _mm256_permute_pd(z29, 0x5)));
        const __m256d z73 = _mm256_sub_pd(z14, z30);
        const __m256d z74 = _mm256_add_pd(z14, z30);
        const __m256d z75 = _mm256_sub_pd(z72, z74);
        const __m256d z78 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z73, 0x5), z71);
        const __m256d z79 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z73, 0x5), z71);
        const __m256d z89 = _mm256_xor_pd(_mm256_permute_pd(z78, 0x5), _M_IM);
        const __m256d z76 = _mm256_add_pd(z72, z74);
        const __m256d z83 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z79, 0x5), z79);
        const __m256d z87 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z75, 0x5), z66);
        const __m256d z88 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z75, 0x5), z66);
        const __m256d z90 = _mm256_sub_pd(z89, z78);
        const __m256d z80 = _mm256_sub_pd(z67, z76);
        const __m256d z84 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z83, z70);
        const __m256d z85 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z83, z70);
        const __m256d z91 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z90, z69);
        const __m256d z92 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z90, z69);
        const __m256d z111 = _mm256_xor_pd(_mm256_permute_pd(z87, 0x5), _M_IM);
        const __m256d z81 = _mm256_add_pd(z67, z76);
        const __m256d z93 = _mm256_sub_pd(z50, z81);
        const __m256d z94 = _mm256_add_pd(z50, z81);
        const __m256d z95 = _mm256_fmadd_pd(_ZW1_c, z85, _mm256_mul_pd(_ZW1_s, _mm256_permute_pd(z85, 0x5)));
        const __m256d z96 = _mm256_sub_pd(z54, z95);
        const __m256d z97 = _mm256_add_pd(z54, z95);
        const __m256d z102 = _mm256_fmadd_pd(_ZW2_c, z92, _mm256_mul_pd(_ZW2_s, _mm256_permute_pd(z92, 0x5)));
        const __m256d z103 = _mm256_sub_pd(z61, z102);
        const __m256d z104 = _mm256_add_pd(z61, z102);
        const __m256d z106 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z80, 0x5), z49);
        const __m256d z107 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z80, 0x5), z49);
        const __m256d z108 = _mm256_fmadd_pd(_ZW3_c, z84, _mm256_mul_pd(_ZW3_s, _mm256_permute_pd(z84, 0x5)));
        const __m256d z109 = _mm256_sub_pd(z53, z108);
        const __m256d z110 = _mm256_add_pd(z53, z108);
        const __m256d z115 = _mm256_fmadd_pd(_ZW4_c, z91, _mm256_mul_pd(_ZW4_s, _mm256_permute_pd(z91, 0x5)));
        const __m256d z116 = _mm256_sub_pd(z60, z115);
        const __m256d z117 = _mm256_add_pd(z60, z115);
        const __m256d z99 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z88, 0x5), z88);
        const __m256d z100 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z99, z57);
        const __m256d z101 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z99, z57);
        const __m256d z112 = _mm256_sub_pd(z111, z87);
        const __m256d z113 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z112, z56);
        const __m256d z114 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z112, z56);
        _mm_storeu_pd(&zout[2*((size_t)0*OLs)], _mm256_castpd256_pd128(z94));
        _mm_storeu_pd(&zout[2*((size_t)0*OLs + count)], _mm256_extractf128_pd(z94, 1));
        _mm_storeu_pd(&zout[2*((size_t)1*OLs)], _mm256_castpd256_pd128(z97));
        _mm_storeu_pd(&zout[2*((size_t)1*OLs + count)], _mm256_extractf128_pd(z97, 1));
        _mm_storeu_pd(&zout[2*((size_t)2*OLs)], _mm256_castpd256_pd128(z101));
        _mm_storeu_pd(&zout[2*((size_t)2*OLs + count)], _mm256_extractf128_pd(z101, 1));
        _mm_storeu_pd(&zout[2*((size_t)3*OLs)], _mm256_castpd256_pd128(z104));
        _mm_storeu_pd(&zout[2*((size_t)3*OLs + count)], _mm256_extractf128_pd(z104, 1));
        _mm_storeu_pd(&zout[2*((size_t)4*OLs)], _mm256_castpd256_pd128(z107));
        _mm_storeu_pd(&zout[2*((size_t)4*OLs + count)], _mm256_extractf128_pd(z107, 1));
        _mm_storeu_pd(&zout[2*((size_t)5*OLs)], _mm256_castpd256_pd128(z110));
        _mm_storeu_pd(&zout[2*((size_t)5*OLs + count)], _mm256_extractf128_pd(z110, 1));
        _mm_storeu_pd(&zout[2*((size_t)6*OLs)], _mm256_castpd256_pd128(z114));
        _mm_storeu_pd(&zout[2*((size_t)6*OLs + count)], _mm256_extractf128_pd(z114, 1));
        _mm_storeu_pd(&zout[2*((size_t)7*OLs)], _mm256_castpd256_pd128(z117));
        _mm_storeu_pd(&zout[2*((size_t)7*OLs + count)], _mm256_extractf128_pd(z117, 1));
        _mm_storeu_pd(&zout[2*((size_t)8*OLs)], _mm256_castpd256_pd128(z93));
        }
    }
}
