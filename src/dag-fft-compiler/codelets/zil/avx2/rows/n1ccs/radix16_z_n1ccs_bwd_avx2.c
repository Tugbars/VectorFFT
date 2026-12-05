/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix16_z_n1ccs_bwd_avx2 - a batch of whole 16-point backward DFTs that stand a pitch apart,
 * without twiddles.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   Column k is one whole transform: the backward DFT of the 16 points zin[2*(l*Ls + k*Gs)], l =
 *   0..15, with output p at zout[2*(p*OLs + k*OGs)]. With Ls = OLs = 1 the points of a transform
 *   are adjacent and the transforms stand Gs apart: the rows of a plane, or the transforms of a
 *   batch. The lanes of a vector hold different transforms. The backward DFT is not normalized.
 *   No twiddle table: tw_re and tw_im are not used. In place: zout may be zin.
 *   Any count of at least 1. The main loop takes 2 columns for each iteration; what it leaves:
 *   one column at a time in 128-bit vectors.
 *
 * Figures, one iteration of the main loop: 2 columns
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             81: 41 add/sub, 4 mul, 33 fused multiply-add, 3 sign flips
 *   shuffles               24
 *   loads / stores         16 / 16
 *   values alive at once   18 at most, in the order written
 *   stack, GCC 16.2 -O3    16 stores, 12 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 16 --cil-n1ccs --cil-bwd --isa avx2 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m256d _M_RE = { -0.0, 0.0, -0.0, 0.0 };  /* negate re lanes: x*(+i) */
static const __m128d _M_RE_n = { -0.0, 0.0 };  /* tail twin */
static const __m256d _ZW0_c = { 1, 1, 1, 1 };
static const __m256d _ZW0_s = { -1, 1, -1, 1 };
static const __m256d _ZW1_c = { 0.92387953251128674, 0.92387953251128674, 0.92387953251128674, 0.92387953251128674 };
static const __m256d _ZW1_s = { -0.38268343236508978, 0.38268343236508978, -0.38268343236508978, 0.38268343236508978 };
static const __m256d _ZW2_c = { 0.38268343236508984, 0.38268343236508984, 0.38268343236508984, 0.38268343236508984 };
static const __m256d _ZW2_s = { -0.92387953251128674, 0.92387953251128674, -0.92387953251128674, 0.92387953251128674 };
static const __m256d _ZW3_c = { -0.38268343236508973, -0.38268343236508973, -0.38268343236508973, -0.38268343236508973 };
static const __m256d _ZW3_s = { -0.92387953251128674, 0.92387953251128674, -0.92387953251128674, 0.92387953251128674 };
static const __m256d _ZW4_c = { -0.92387953251128674, -0.92387953251128674, -0.92387953251128674, -0.92387953251128674 };
static const __m256d _ZW4_s = { -0.38268343236508989, 0.38268343236508989, -0.38268343236508989, 0.38268343236508989 };
static const __m128d _ZW5_c = { 1, 1 };
static const __m128d _ZW5_s = { -1, 1 };
static const __m128d _ZW6_c = { 0.92387953251128674, 0.92387953251128674 };
static const __m128d _ZW6_s = { -0.38268343236508978, 0.38268343236508978 };
static const __m128d _ZW7_c = { 0.38268343236508984, 0.38268343236508984 };
static const __m128d _ZW7_s = { -0.92387953251128674, 0.92387953251128674 };
static const __m128d _ZW8_c = { -0.38268343236508973, -0.38268343236508973 };
static const __m128d _ZW8_s = { -0.92387953251128674, 0.92387953251128674 };
static const __m128d _ZW9_c = { -0.92387953251128674, -0.92387953251128674 };
static const __m128d _ZW9_s = { -0.38268343236508989, 0.38268343236508989 };

__attribute__((target("avx2,fma")))
void radix16_z_n1ccs_bwd_avx2(
    const double *            zin,
    const double *            zin_unused,
    double       *            zout,
    double       *            zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im; (void)Gs; (void)OGs; (void)tw_re;
    size_t k = 0;
    for (; k + 2 <= count; k += 2) {
        const __m256d z0 = _mm256_loadu2_m128d(&zin[2*((size_t)0*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)0*Ls + (size_t)k*Gs)]);
        const __m256d z1 = _mm256_loadu2_m128d(&zin[2*((size_t)1*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)1*Ls + (size_t)k*Gs)]);
        const __m256d z2 = _mm256_loadu2_m128d(&zin[2*((size_t)2*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)2*Ls + (size_t)k*Gs)]);
        const __m256d z3 = _mm256_loadu2_m128d(&zin[2*((size_t)3*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)3*Ls + (size_t)k*Gs)]);
        const __m256d z4 = _mm256_loadu2_m128d(&zin[2*((size_t)4*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)4*Ls + (size_t)k*Gs)]);
        const __m256d z5 = _mm256_loadu2_m128d(&zin[2*((size_t)5*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)5*Ls + (size_t)k*Gs)]);
        const __m256d z6 = _mm256_loadu2_m128d(&zin[2*((size_t)6*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)6*Ls + (size_t)k*Gs)]);
        const __m256d z7 = _mm256_loadu2_m128d(&zin[2*((size_t)7*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)7*Ls + (size_t)k*Gs)]);
        const __m256d z8 = _mm256_loadu2_m128d(&zin[2*((size_t)8*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)8*Ls + (size_t)k*Gs)]);
        const __m256d z9 = _mm256_loadu2_m128d(&zin[2*((size_t)9*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)9*Ls + (size_t)k*Gs)]);
        const __m256d z10 = _mm256_loadu2_m128d(&zin[2*((size_t)10*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)10*Ls + (size_t)k*Gs)]);
        const __m256d z11 = _mm256_loadu2_m128d(&zin[2*((size_t)11*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)11*Ls + (size_t)k*Gs)]);
        const __m256d z12 = _mm256_loadu2_m128d(&zin[2*((size_t)12*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)12*Ls + (size_t)k*Gs)]);
        const __m256d z13 = _mm256_loadu2_m128d(&zin[2*((size_t)13*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)13*Ls + (size_t)k*Gs)]);
        const __m256d z14 = _mm256_loadu2_m128d(&zin[2*((size_t)14*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)14*Ls + (size_t)k*Gs)]);
        const __m256d z15 = _mm256_loadu2_m128d(&zin[2*((size_t)15*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)15*Ls + (size_t)k*Gs)]);
        const __m256d z16 = _mm256_sub_pd(z0, z8);
        const __m256d z17 = _mm256_add_pd(z0, z8);
        const __m256d z48 = _mm256_add_pd(z1, z9);
        const __m256d z47 = _mm256_sub_pd(z1, z9);
        const __m256d z25 = _mm256_sub_pd(z2, z10);
        const __m256d z26 = _mm256_add_pd(z2, z10);
        const __m256d z56 = _mm256_sub_pd(z3, z11);
        const __m256d z57 = _mm256_add_pd(z3, z11);
        const __m256d z18 = _mm256_sub_pd(z4, z12);
        const __m256d z19 = _mm256_add_pd(z4, z12);
        const __m256d z20 = _mm256_sub_pd(z17, z19);
        const __m256d z21 = _mm256_add_pd(z17, z19);
        const __m256d z23 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z18, 0x5), z16);
        const __m256d z24 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z18, 0x5), z16);
        const __m256d z49 = _mm256_sub_pd(z5, z13);
        const __m256d z50 = _mm256_add_pd(z5, z13);
        const __m256d z51 = _mm256_sub_pd(z48, z50);
        const __m256d z52 = _mm256_add_pd(z48, z50);
        const __m256d z54 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z49, 0x5), z47);
        const __m256d z55 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z49, 0x5), z47);
        const __m256d z27 = _mm256_sub_pd(z6, z14);
        const __m256d z28 = _mm256_add_pd(z6, z14);
        const __m256d z32 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z27, 0x5), z25);
        const __m256d z33 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z27, 0x5), z25);
        const __m256d z29 = _mm256_sub_pd(z26, z28);
        const __m256d z43 = _mm256_xor_pd(_mm256_permute_pd(z32, 0x5), _M_RE);
        const __m256d z30 = _mm256_add_pd(z26, z28);
        const __m256d z37 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z33, 0x5), z33);
        const __m256d z44 = _mm256_sub_pd(z43, z32);
        const __m256d z34 = _mm256_sub_pd(z21, z30);
        const __m256d z35 = _mm256_add_pd(z21, z30);
        const __m256d z38 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z37, z24);
        const __m256d z39 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z37, z24);
        const __m256d z41 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z29, 0x5), z20);
        const __m256d z42 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z29, 0x5), z20);
        const __m256d z45 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z44, z23);
        const __m256d z46 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z44, z23);
        const __m256d z58 = _mm256_sub_pd(z7, z15);
        const __m256d z59 = _mm256_add_pd(z7, z15);
        const __m256d z60 = _mm256_sub_pd(z57, z59);
        const __m256d z63 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z58, 0x5), z56);
        const __m256d z64 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z58, 0x5), z56);
        const __m256d z74 = _mm256_xor_pd(_mm256_permute_pd(z63, 0x5), _M_RE);
        const __m256d z61 = _mm256_add_pd(z57, z59);
        const __m256d z68 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z64, 0x5), z64);
        const __m256d z72 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z60, 0x5), z51);
        const __m256d z73 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z60, 0x5), z51);
        const __m256d z75 = _mm256_sub_pd(z74, z63);
        const __m256d z65 = _mm256_sub_pd(z52, z61);
        const __m256d z69 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z68, z55);
        const __m256d z70 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z68, z55);
        const __m256d z76 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z75, z54);
        const __m256d z77 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z75, z54);
        const __m256d z96 = _mm256_xor_pd(_mm256_permute_pd(z72, 0x5), _M_RE);
        const __m256d z66 = _mm256_add_pd(z52, z61);
        const __m256d z78 = _mm256_sub_pd(z35, z66);
        const __m256d z79 = _mm256_add_pd(z35, z66);
        const __m256d z80 = _mm256_fmadd_pd(_ZW1_c, z70, _mm256_mul_pd(_ZW1_s, _mm256_permute_pd(z70, 0x5)));
        const __m256d z81 = _mm256_sub_pd(z39, z80);
        const __m256d z82 = _mm256_add_pd(z39, z80);
        const __m256d z87 = _mm256_fmadd_pd(_ZW2_c, z77, _mm256_mul_pd(_ZW2_s, _mm256_permute_pd(z77, 0x5)));
        const __m256d z88 = _mm256_sub_pd(z46, z87);
        const __m256d z89 = _mm256_add_pd(z46, z87);
        const __m256d z91 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z65, 0x5), z34);
        const __m256d z92 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z65, 0x5), z34);
        const __m256d z93 = _mm256_fmadd_pd(_ZW3_c, z69, _mm256_mul_pd(_ZW3_s, _mm256_permute_pd(z69, 0x5)));
        const __m256d z94 = _mm256_sub_pd(z38, z93);
        const __m256d z95 = _mm256_add_pd(z38, z93);
        const __m256d z100 = _mm256_fmadd_pd(_ZW4_c, z76, _mm256_mul_pd(_ZW4_s, _mm256_permute_pd(z76, 0x5)));
        const __m256d z101 = _mm256_sub_pd(z45, z100);
        const __m256d z102 = _mm256_add_pd(z45, z100);
        const __m256d z84 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z73, 0x5), z73);
        const __m256d z85 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z84, z42);
        const __m256d z86 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z84, z42);
        const __m256d z97 = _mm256_sub_pd(z96, z72);
        const __m256d z98 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z97, z41);
        const __m256d z99 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z97, z41);
        _mm256_storeu2_m128d(&zout[2*((size_t)0*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)0*OLs + (size_t)k*OGs)], z79);
        _mm256_storeu2_m128d(&zout[2*((size_t)1*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)1*OLs + (size_t)k*OGs)], z82);
        _mm256_storeu2_m128d(&zout[2*((size_t)2*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)2*OLs + (size_t)k*OGs)], z86);
        _mm256_storeu2_m128d(&zout[2*((size_t)3*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)3*OLs + (size_t)k*OGs)], z89);
        _mm256_storeu2_m128d(&zout[2*((size_t)4*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)4*OLs + (size_t)k*OGs)], z92);
        _mm256_storeu2_m128d(&zout[2*((size_t)5*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)5*OLs + (size_t)k*OGs)], z95);
        _mm256_storeu2_m128d(&zout[2*((size_t)6*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)6*OLs + (size_t)k*OGs)], z99);
        _mm256_storeu2_m128d(&zout[2*((size_t)7*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)7*OLs + (size_t)k*OGs)], z102);
        _mm256_storeu2_m128d(&zout[2*((size_t)8*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)8*OLs + (size_t)k*OGs)], z78);
        _mm256_storeu2_m128d(&zout[2*((size_t)9*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)9*OLs + (size_t)k*OGs)], z81);
        _mm256_storeu2_m128d(&zout[2*((size_t)10*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)10*OLs + (size_t)k*OGs)], z85);
        _mm256_storeu2_m128d(&zout[2*((size_t)11*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)11*OLs + (size_t)k*OGs)], z88);
        _mm256_storeu2_m128d(&zout[2*((size_t)12*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)12*OLs + (size_t)k*OGs)], z91);
        _mm256_storeu2_m128d(&zout[2*((size_t)13*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)13*OLs + (size_t)k*OGs)], z94);
        _mm256_storeu2_m128d(&zout[2*((size_t)14*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)14*OLs + (size_t)k*OGs)], z98);
        _mm256_storeu2_m128d(&zout[2*((size_t)15*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)15*OLs + (size_t)k*OGs)], z101);
    }
    /* odd-count tail: same DAG at VEX-128, one complex per iteration */
    for (; k < count; ++k) {
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)0*Ls + (size_t)k*Gs)]);
        const __m128d z1 = _mm_loadu_pd(&zin[2*((size_t)1*Ls + (size_t)k*Gs)]);
        const __m128d z2 = _mm_loadu_pd(&zin[2*((size_t)2*Ls + (size_t)k*Gs)]);
        const __m128d z3 = _mm_loadu_pd(&zin[2*((size_t)3*Ls + (size_t)k*Gs)]);
        const __m128d z4 = _mm_loadu_pd(&zin[2*((size_t)4*Ls + (size_t)k*Gs)]);
        const __m128d z5 = _mm_loadu_pd(&zin[2*((size_t)5*Ls + (size_t)k*Gs)]);
        const __m128d z6 = _mm_loadu_pd(&zin[2*((size_t)6*Ls + (size_t)k*Gs)]);
        const __m128d z7 = _mm_loadu_pd(&zin[2*((size_t)7*Ls + (size_t)k*Gs)]);
        const __m128d z8 = _mm_loadu_pd(&zin[2*((size_t)8*Ls + (size_t)k*Gs)]);
        const __m128d z9 = _mm_loadu_pd(&zin[2*((size_t)9*Ls + (size_t)k*Gs)]);
        const __m128d z10 = _mm_loadu_pd(&zin[2*((size_t)10*Ls + (size_t)k*Gs)]);
        const __m128d z11 = _mm_loadu_pd(&zin[2*((size_t)11*Ls + (size_t)k*Gs)]);
        const __m128d z12 = _mm_loadu_pd(&zin[2*((size_t)12*Ls + (size_t)k*Gs)]);
        const __m128d z13 = _mm_loadu_pd(&zin[2*((size_t)13*Ls + (size_t)k*Gs)]);
        const __m128d z14 = _mm_loadu_pd(&zin[2*((size_t)14*Ls + (size_t)k*Gs)]);
        const __m128d z15 = _mm_loadu_pd(&zin[2*((size_t)15*Ls + (size_t)k*Gs)]);
        const __m128d z16 = _mm_sub_pd(z0, z8);
        const __m128d z17 = _mm_add_pd(z0, z8);
        const __m128d z48 = _mm_add_pd(z1, z9);
        const __m128d z47 = _mm_sub_pd(z1, z9);
        const __m128d z25 = _mm_sub_pd(z2, z10);
        const __m128d z26 = _mm_add_pd(z2, z10);
        const __m128d z56 = _mm_sub_pd(z3, z11);
        const __m128d z57 = _mm_add_pd(z3, z11);
        const __m128d z18 = _mm_sub_pd(z4, z12);
        const __m128d z19 = _mm_add_pd(z4, z12);
        const __m128d z20 = _mm_sub_pd(z17, z19);
        const __m128d z21 = _mm_add_pd(z17, z19);
        const __m128d z23 = _mm_fnmadd_pd(_ZW5_s, _mm_permute_pd(z18, 0x1), z16);
        const __m128d z24 = _mm_fmadd_pd(_ZW5_s, _mm_permute_pd(z18, 0x1), z16);
        const __m128d z49 = _mm_sub_pd(z5, z13);
        const __m128d z50 = _mm_add_pd(z5, z13);
        const __m128d z51 = _mm_sub_pd(z48, z50);
        const __m128d z52 = _mm_add_pd(z48, z50);
        const __m128d z54 = _mm_fnmadd_pd(_ZW5_s, _mm_permute_pd(z49, 0x1), z47);
        const __m128d z55 = _mm_fmadd_pd(_ZW5_s, _mm_permute_pd(z49, 0x1), z47);
        const __m128d z27 = _mm_sub_pd(z6, z14);
        const __m128d z28 = _mm_add_pd(z6, z14);
        const __m128d z32 = _mm_fnmadd_pd(_ZW5_s, _mm_permute_pd(z27, 0x1), z25);
        const __m128d z33 = _mm_fmadd_pd(_ZW5_s, _mm_permute_pd(z27, 0x1), z25);
        const __m128d z29 = _mm_sub_pd(z26, z28);
        const __m128d z43 = _mm_xor_pd(_mm_permute_pd(z32, 0x1), _M_RE_n);
        const __m128d z30 = _mm_add_pd(z26, z28);
        const __m128d z37 = _mm_fmadd_pd(_ZW5_s, _mm_permute_pd(z33, 0x1), z33);
        const __m128d z44 = _mm_sub_pd(z43, z32);
        const __m128d z34 = _mm_sub_pd(z21, z30);
        const __m128d z35 = _mm_add_pd(z21, z30);
        const __m128d z38 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z37, z24);
        const __m128d z39 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z37, z24);
        const __m128d z41 = _mm_fnmadd_pd(_ZW5_s, _mm_permute_pd(z29, 0x1), z20);
        const __m128d z42 = _mm_fmadd_pd(_ZW5_s, _mm_permute_pd(z29, 0x1), z20);
        const __m128d z45 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z44, z23);
        const __m128d z46 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z44, z23);
        const __m128d z58 = _mm_sub_pd(z7, z15);
        const __m128d z59 = _mm_add_pd(z7, z15);
        const __m128d z60 = _mm_sub_pd(z57, z59);
        const __m128d z63 = _mm_fnmadd_pd(_ZW5_s, _mm_permute_pd(z58, 0x1), z56);
        const __m128d z64 = _mm_fmadd_pd(_ZW5_s, _mm_permute_pd(z58, 0x1), z56);
        const __m128d z74 = _mm_xor_pd(_mm_permute_pd(z63, 0x1), _M_RE_n);
        const __m128d z61 = _mm_add_pd(z57, z59);
        const __m128d z68 = _mm_fmadd_pd(_ZW5_s, _mm_permute_pd(z64, 0x1), z64);
        const __m128d z72 = _mm_fnmadd_pd(_ZW5_s, _mm_permute_pd(z60, 0x1), z51);
        const __m128d z73 = _mm_fmadd_pd(_ZW5_s, _mm_permute_pd(z60, 0x1), z51);
        const __m128d z75 = _mm_sub_pd(z74, z63);
        const __m128d z65 = _mm_sub_pd(z52, z61);
        const __m128d z69 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z68, z55);
        const __m128d z70 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z68, z55);
        const __m128d z76 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z75, z54);
        const __m128d z77 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z75, z54);
        const __m128d z96 = _mm_xor_pd(_mm_permute_pd(z72, 0x1), _M_RE_n);
        const __m128d z66 = _mm_add_pd(z52, z61);
        const __m128d z78 = _mm_sub_pd(z35, z66);
        const __m128d z79 = _mm_add_pd(z35, z66);
        const __m128d z80 = _mm_fmadd_pd(_ZW6_c, z70, _mm_mul_pd(_ZW6_s, _mm_permute_pd(z70, 0x1)));
        const __m128d z81 = _mm_sub_pd(z39, z80);
        const __m128d z82 = _mm_add_pd(z39, z80);
        const __m128d z87 = _mm_fmadd_pd(_ZW7_c, z77, _mm_mul_pd(_ZW7_s, _mm_permute_pd(z77, 0x1)));
        const __m128d z88 = _mm_sub_pd(z46, z87);
        const __m128d z89 = _mm_add_pd(z46, z87);
        const __m128d z91 = _mm_fnmadd_pd(_ZW5_s, _mm_permute_pd(z65, 0x1), z34);
        const __m128d z92 = _mm_fmadd_pd(_ZW5_s, _mm_permute_pd(z65, 0x1), z34);
        const __m128d z93 = _mm_fmadd_pd(_ZW8_c, z69, _mm_mul_pd(_ZW8_s, _mm_permute_pd(z69, 0x1)));
        const __m128d z94 = _mm_sub_pd(z38, z93);
        const __m128d z95 = _mm_add_pd(z38, z93);
        const __m128d z100 = _mm_fmadd_pd(_ZW9_c, z76, _mm_mul_pd(_ZW9_s, _mm_permute_pd(z76, 0x1)));
        const __m128d z101 = _mm_sub_pd(z45, z100);
        const __m128d z102 = _mm_add_pd(z45, z100);
        const __m128d z84 = _mm_fmadd_pd(_ZW5_s, _mm_permute_pd(z73, 0x1), z73);
        const __m128d z85 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z84, z42);
        const __m128d z86 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z84, z42);
        const __m128d z97 = _mm_sub_pd(z96, z72);
        const __m128d z98 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z97, z41);
        const __m128d z99 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z97, z41);
        _mm_storeu_pd(&zout[2*((size_t)0*OLs + (size_t)k*OGs)], z79);
        _mm_storeu_pd(&zout[2*((size_t)1*OLs + (size_t)k*OGs)], z82);
        _mm_storeu_pd(&zout[2*((size_t)2*OLs + (size_t)k*OGs)], z86);
        _mm_storeu_pd(&zout[2*((size_t)3*OLs + (size_t)k*OGs)], z89);
        _mm_storeu_pd(&zout[2*((size_t)4*OLs + (size_t)k*OGs)], z92);
        _mm_storeu_pd(&zout[2*((size_t)5*OLs + (size_t)k*OGs)], z95);
        _mm_storeu_pd(&zout[2*((size_t)6*OLs + (size_t)k*OGs)], z99);
        _mm_storeu_pd(&zout[2*((size_t)7*OLs + (size_t)k*OGs)], z102);
        _mm_storeu_pd(&zout[2*((size_t)8*OLs + (size_t)k*OGs)], z78);
        _mm_storeu_pd(&zout[2*((size_t)9*OLs + (size_t)k*OGs)], z81);
        _mm_storeu_pd(&zout[2*((size_t)10*OLs + (size_t)k*OGs)], z85);
        _mm_storeu_pd(&zout[2*((size_t)11*OLs + (size_t)k*OGs)], z88);
        _mm_storeu_pd(&zout[2*((size_t)12*OLs + (size_t)k*OGs)], z91);
        _mm_storeu_pd(&zout[2*((size_t)13*OLs + (size_t)k*OGs)], z94);
        _mm_storeu_pd(&zout[2*((size_t)14*OLs + (size_t)k*OGs)], z98);
        _mm_storeu_pd(&zout[2*((size_t)15*OLs + (size_t)k*OGs)], z101);
    }
}
