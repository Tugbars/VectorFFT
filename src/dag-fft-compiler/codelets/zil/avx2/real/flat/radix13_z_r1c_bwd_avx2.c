/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix13_z_r1c_bwd_avx2 - the last backward stage, of radix 13, of a real flat chain: back to 13
 * real points down each column.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` adjacent columns k: the input is output 0 of the forward stage, real, at
 *   zin[k], and its outputs p = 1..6, complex, at zin[2*p*Ls + 2*k]. The backward real DFT gives
 *   the 13 real values zout[l*OLs + k], l = 0..12. Not normalized: forward and then backward
 *   gives 13 times the input.
 *   Out of place only: the outputs of a block land on columns that the loop has not read yet. No
 *   twiddle table: tw_re, tw_im, Gs and OGs are not used.
 *   Any count. The main loop takes 4 columns for each iteration; then two in 128-bit vectors, and
 *   then a single last column.
 *
 * Figures, one iteration of the main loop: 4 real columns
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             90: 12 add/sub, 6 mul, 72 fused multiply-add, 0 sign flips
 *   shuffles               24
 *   loads / stores         13 / 13
 *   values alive at once   24 at most, in the order written
 *   stack, GCC 16.2 -O3    25 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 13 --cil-r1c --cil-bwd --isa avx2 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m256d _ZW0_c = { 0.92944634408753701, 0.92944634408753701, 0.92944634408753701, 0.92944634408753701 };
static const __m256d _ZW0_s = { -0, 0, -0, 0 };
static const __m256d _ZW1_c = { 1.6459677317873127, 1.6459677317873127, 1.6459677317873127, 1.6459677317873127 };
static const __m256d _ZW1_s = { -0, 0, -0, 0 };
static const __m128d _ZW10_c = { 1.3262453164815904, 1.3262453164815904 };
static const __m128d _ZW10_s = { -0, 0 };
static const __m128d _ZW11_c = { 0.47863132857511537, 0.47863132857511537 };
static const __m128d _ZW11_s = { -0, 0 };
static const __m256d _ZW2_c = { 1.9854177481961079, 1.9854177481961079, 1.9854177481961079, 1.9854177481961079 };
static const __m256d _ZW2_s = { -0, 0, -0, 0 };
static const __m256d _ZW3_c = { 1.8700324853708297, 1.8700324853708297, 1.8700324853708297, 1.8700324853708297 };
static const __m256d _ZW3_s = { -0, 0, -0, 0 };
static const __m256d _ZW4_c = { 1.3262453164815904, 1.3262453164815904, 1.3262453164815904, 1.3262453164815904 };
static const __m256d _ZW4_s = { -0, 0, -0, 0 };
static const __m256d _ZW5_c = { 0.47863132857511537, 0.47863132857511537, 0.47863132857511537, 0.47863132857511537 };
static const __m256d _ZW5_s = { -0, 0, -0, 0 };
static const __m128d _ZW6_c = { 0.92944634408753701, 0.92944634408753701 };
static const __m128d _ZW6_s = { -0, 0 };
static const __m128d _ZW7_c = { 1.6459677317873127, 1.6459677317873127 };
static const __m128d _ZW7_s = { -0, 0 };
static const __m128d _ZW8_c = { 1.9854177481961079, 1.9854177481961079 };
static const __m128d _ZW8_s = { -0, 0 };
static const __m128d _ZW9_c = { 1.8700324853708297, 1.8700324853708297 };
static const __m128d _ZW9_s = { -0, 0 };

__attribute__((target("avx2,fma")))
void radix13_z_r1c_bwd_avx2(
    const double * __restrict__ zin,
    const double * __restrict__ zin_unused,
    double       * __restrict__ zout,
    double       * __restrict__ zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_re; (void)tw_im; (void)Gs; (void)OGs;
    size_t k = 0;
    for (; k + 4 <= count; k += 4) {
        { /* four real columns */
        const __m256d z0 = _mm256_loadu_pd(&zin[(size_t)0*Ls + k]);
        const __m256d z1 = _mm256_loadu_pd(&zin[(size_t)2*Ls + 2*k + 0]);
        const __m256d z2 = _mm256_loadu_pd(&zin[(size_t)2*Ls + 2*k + 4]);
        const __m256d z7 = _mm256_loadu_pd(&zin[(size_t)4*Ls + 2*k + 0]);
        const __m256d z8 = _mm256_loadu_pd(&zin[(size_t)4*Ls + 2*k + 4]);
        const __m256d z13 = _mm256_loadu_pd(&zin[(size_t)6*Ls + 2*k + 0]);
        const __m256d z14 = _mm256_loadu_pd(&zin[(size_t)6*Ls + 2*k + 4]);
        const __m256d z19 = _mm256_loadu_pd(&zin[(size_t)8*Ls + 2*k + 0]);
        const __m256d z20 = _mm256_loadu_pd(&zin[(size_t)8*Ls + 2*k + 4]);
        const __m256d z25 = _mm256_loadu_pd(&zin[(size_t)10*Ls + 2*k + 0]);
        const __m256d z26 = _mm256_loadu_pd(&zin[(size_t)10*Ls + 2*k + 4]);
        const __m256d z31 = _mm256_loadu_pd(&zin[(size_t)12*Ls + 2*k + 0]);
        const __m256d z32 = _mm256_loadu_pd(&zin[(size_t)12*Ls + 2*k + 4]);
        const __m256d z3 = _mm256_permute2f128_pd(z1, z2, 0x20);
        const __m256d z4 = _mm256_permute2f128_pd(z1, z2, 0x31);
        const __m256d z5 = _mm256_unpackhi_pd(z3, z4);
        const __m256d z6 = _mm256_unpacklo_pd(z3, z4);
        const __m256d z43 = _mm256_fmadd_pd(_mm256_set1_pd(1.7709120513064198), z6, z0);
        const __m256d z44 = _mm256_mul_pd(_ZW0_c, z5);
        const __m256d z57 = _mm256_fmadd_pd(_mm256_set1_pd(1.1361294934623118), z6, z0);
        const __m256d z58 = _mm256_mul_pd(_ZW1_c, z5);
        const __m256d z71 = _mm256_fmadd_pd(_mm256_set1_pd(0.24107336051064601), z6, z0);
        const __m256d z72 = _mm256_mul_pd(_ZW2_c, z5);
        const __m256d z85 = _mm256_fmadd_pd(_mm256_set1_pd(-0.70920977408507091), z6, z0);
        const __m256d z86 = _mm256_mul_pd(_ZW3_c, z5);
        const __m256d z99 = _mm256_fmadd_pd(_mm256_set1_pd(-1.4970214963422024), z6, z0);
        const __m256d z100 = _mm256_mul_pd(_ZW4_c, z5);
        const __m256d z113 = _mm256_fmadd_pd(_mm256_set1_pd(-1.941883634852104), z6, z0);
        const __m256d z114 = _mm256_mul_pd(_ZW5_c, z5);
        const __m256d z37 = _mm256_fmadd_pd(_mm256_set1_pd(2), z6, z0);
        const __m256d z9 = _mm256_permute2f128_pd(z7, z8, 0x20);
        const __m256d z10 = _mm256_permute2f128_pd(z7, z8, 0x31);
        const __m256d z11 = _mm256_unpackhi_pd(z9, z10);
        const __m256d z12 = _mm256_unpacklo_pd(z9, z10);
        const __m256d z45 = _mm256_fmadd_pd(_mm256_set1_pd(1.1361294934623118), z12, z43);
        const __m256d z46 = _mm256_fmadd_pd(_mm256_set1_pd(1.6459677317873127), z11, z44);
        const __m256d z59 = _mm256_fmadd_pd(_mm256_set1_pd(-0.70920977408507091), z12, z57);
        const __m256d z60 = _mm256_fmadd_pd(_mm256_set1_pd(1.8700324853708297), z11, z58);
        const __m256d z73 = _mm256_fmadd_pd(_mm256_set1_pd(-1.941883634852104), z12, z71);
        const __m256d z74 = _mm256_fmadd_pd(_mm256_set1_pd(0.47863132857511537), z11, z72);
        const __m256d z87 = _mm256_fmadd_pd(_mm256_set1_pd(-1.4970214963422026), z12, z85);
        const __m256d z88 = _mm256_fmadd_pd(_mm256_set1_pd(-1.3262453164815899), z11, z86);
        const __m256d z101 = _mm256_fmadd_pd(_mm256_set1_pd(0.2410733605106464), z12, z99);
        const __m256d z102 = _mm256_fmadd_pd(_mm256_set1_pd(-1.9854177481961079), z11, z100);
        const __m256d z115 = _mm256_fmadd_pd(_mm256_set1_pd(1.77091205130642), z12, z113);
        const __m256d z116 = _mm256_fmadd_pd(_mm256_set1_pd(-0.92944634408753679), z11, z114);
        const __m256d z38 = _mm256_fmadd_pd(_mm256_set1_pd(2), z12, z37);
        const __m256d z15 = _mm256_permute2f128_pd(z13, z14, 0x20);
        const __m256d z16 = _mm256_permute2f128_pd(z13, z14, 0x31);
        const __m256d z17 = _mm256_unpackhi_pd(z15, z16);
        const __m256d z18 = _mm256_unpacklo_pd(z15, z16);
        const __m256d z47 = _mm256_fmadd_pd(_mm256_set1_pd(0.24107336051064601), z18, z45);
        const __m256d z48 = _mm256_fmadd_pd(_mm256_set1_pd(1.9854177481961079), z17, z46);
        const __m256d z61 = _mm256_fmadd_pd(_mm256_set1_pd(-1.941883634852104), z18, z59);
        const __m256d z62 = _mm256_fmadd_pd(_mm256_set1_pd(0.47863132857511537), z17, z60);
        const __m256d z75 = _mm256_fmadd_pd(_mm256_set1_pd(-0.7092097740850718), z18, z73);
        const __m256d z76 = _mm256_fmadd_pd(_mm256_set1_pd(-1.8700324853708294), z17, z74);
        const __m256d z89 = _mm256_fmadd_pd(_mm256_set1_pd(1.77091205130642), z18, z87);
        const __m256d z90 = _mm256_fmadd_pd(_mm256_set1_pd(-0.92944634408753679), z17, z88);
        const __m256d z103 = _mm256_fmadd_pd(_mm256_set1_pd(1.1361294934623118), z18, z101);
        const __m256d z104 = _mm256_fmadd_pd(_mm256_set1_pd(1.6459677317873127), z17, z102);
        const __m256d z117 = _mm256_fmadd_pd(_mm256_set1_pd(-1.4970214963422024), z18, z115);
        const __m256d z118 = _mm256_fmadd_pd(_mm256_set1_pd(1.3262453164815904), z17, z116);
        const __m256d z39 = _mm256_fmadd_pd(_mm256_set1_pd(2), z18, z38);
        const __m256d z21 = _mm256_permute2f128_pd(z19, z20, 0x20);
        const __m256d z22 = _mm256_permute2f128_pd(z19, z20, 0x31);
        const __m256d z23 = _mm256_unpackhi_pd(z21, z22);
        const __m256d z24 = _mm256_unpacklo_pd(z21, z22);
        const __m256d z49 = _mm256_fmadd_pd(_mm256_set1_pd(-0.70920977408507091), z24, z47);
        const __m256d z50 = _mm256_fmadd_pd(_mm256_set1_pd(1.8700324853708297), z23, z48);
        const __m256d z63 = _mm256_fmadd_pd(_mm256_set1_pd(-1.4970214963422026), z24, z61);
        const __m256d z64 = _mm256_fmadd_pd(_mm256_set1_pd(-1.3262453164815899), z23, z62);
        const __m256d z77 = _mm256_fmadd_pd(_mm256_set1_pd(1.77091205130642), z24, z75);
        const __m256d z78 = _mm256_fmadd_pd(_mm256_set1_pd(-0.92944634408753679), z23, z76);
        const __m256d z91 = _mm256_fmadd_pd(_mm256_set1_pd(0.24107336051064601), z24, z89);
        const __m256d z92 = _mm256_fmadd_pd(_mm256_set1_pd(1.9854177481961079), z23, z90);
        const __m256d z105 = _mm256_fmadd_pd(_mm256_set1_pd(-1.9418836348521042), z24, z103);
        const __m256d z106 = _mm256_fmadd_pd(_mm256_set1_pd(-0.47863132857511487), z23, z104);
        const __m256d z119 = _mm256_fmadd_pd(_mm256_set1_pd(1.1361294934623096), z24, z117);
        const __m256d z120 = _mm256_fmadd_pd(_mm256_set1_pd(-1.645967731787314), z23, z118);
        const __m256d z40 = _mm256_fmadd_pd(_mm256_set1_pd(2), z24, z39);
        const __m256d z27 = _mm256_permute2f128_pd(z25, z26, 0x20);
        const __m256d z28 = _mm256_permute2f128_pd(z25, z26, 0x31);
        const __m256d z29 = _mm256_unpackhi_pd(z27, z28);
        const __m256d z30 = _mm256_unpacklo_pd(z27, z28);
        const __m256d z51 = _mm256_fmadd_pd(_mm256_set1_pd(-1.4970214963422024), z30, z49);
        const __m256d z52 = _mm256_fmadd_pd(_mm256_set1_pd(1.3262453164815904), z29, z50);
        const __m256d z65 = _mm256_fmadd_pd(_mm256_set1_pd(0.2410733605106464), z30, z63);
        const __m256d z66 = _mm256_fmadd_pd(_mm256_set1_pd(-1.9854177481961079), z29, z64);
        const __m256d z79 = _mm256_fmadd_pd(_mm256_set1_pd(1.1361294934623118), z30, z77);
        const __m256d z80 = _mm256_fmadd_pd(_mm256_set1_pd(1.6459677317873127), z29, z78);
        const __m256d z93 = _mm256_fmadd_pd(_mm256_set1_pd(-1.9418836348521042), z30, z91);
        const __m256d z94 = _mm256_fmadd_pd(_mm256_set1_pd(-0.47863132857511487), z29, z92);
        const __m256d z107 = _mm256_fmadd_pd(_mm256_set1_pd(1.77091205130642), z30, z105);
        const __m256d z108 = _mm256_fmadd_pd(_mm256_set1_pd(-0.92944634408753679), z29, z106);
        const __m256d z121 = _mm256_fmadd_pd(_mm256_set1_pd(-0.70920977408507091), z30, z119);
        const __m256d z122 = _mm256_fmadd_pd(_mm256_set1_pd(1.8700324853708297), z29, z120);
        const __m256d z41 = _mm256_fmadd_pd(_mm256_set1_pd(2), z30, z40);
        const __m256d z33 = _mm256_permute2f128_pd(z31, z32, 0x20);
        const __m256d z34 = _mm256_permute2f128_pd(z31, z32, 0x31);
        const __m256d z35 = _mm256_unpackhi_pd(z33, z34);
        const __m256d z36 = _mm256_unpacklo_pd(z33, z34);
        const __m256d z42 = _mm256_fmadd_pd(_mm256_set1_pd(2), z36, z41);
        const __m256d z53 = _mm256_fmadd_pd(_mm256_set1_pd(-1.941883634852104), z36, z51);
        const __m256d z54 = _mm256_fmadd_pd(_mm256_set1_pd(0.47863132857511537), z35, z52);
        const __m256d z55 = _mm256_sub_pd(z53, z54);
        const __m256d z56 = _mm256_add_pd(z53, z54);
        const __m256d z67 = _mm256_fmadd_pd(_mm256_set1_pd(1.77091205130642), z36, z65);
        const __m256d z68 = _mm256_fmadd_pd(_mm256_set1_pd(-0.92944634408753679), z35, z66);
        const __m256d z69 = _mm256_sub_pd(z67, z68);
        const __m256d z70 = _mm256_add_pd(z67, z68);
        const __m256d z81 = _mm256_fmadd_pd(_mm256_set1_pd(-1.4970214963422024), z36, z79);
        const __m256d z82 = _mm256_fmadd_pd(_mm256_set1_pd(1.3262453164815904), z35, z80);
        const __m256d z83 = _mm256_sub_pd(z81, z82);
        const __m256d z84 = _mm256_add_pd(z81, z82);
        const __m256d z95 = _mm256_fmadd_pd(_mm256_set1_pd(1.1361294934623096), z36, z93);
        const __m256d z96 = _mm256_fmadd_pd(_mm256_set1_pd(-1.645967731787314), z35, z94);
        const __m256d z97 = _mm256_sub_pd(z95, z96);
        const __m256d z98 = _mm256_add_pd(z95, z96);
        const __m256d z109 = _mm256_fmadd_pd(_mm256_set1_pd(-0.70920977408507091), z36, z107);
        const __m256d z110 = _mm256_fmadd_pd(_mm256_set1_pd(1.8700324853708297), z35, z108);
        const __m256d z111 = _mm256_sub_pd(z109, z110);
        const __m256d z112 = _mm256_add_pd(z109, z110);
        const __m256d z123 = _mm256_fmadd_pd(_mm256_set1_pd(0.2410733605106464), z36, z121);
        const __m256d z124 = _mm256_fmadd_pd(_mm256_set1_pd(-1.9854177481961079), z35, z122);
        const __m256d z125 = _mm256_sub_pd(z123, z124);
        const __m256d z126 = _mm256_add_pd(z123, z124);
        _mm256_storeu_pd(&zout[(size_t)0*OLs + k], z42);
        _mm256_storeu_pd(&zout[(size_t)1*OLs + k], z55);
        _mm256_storeu_pd(&zout[(size_t)2*OLs + k], z69);
        _mm256_storeu_pd(&zout[(size_t)3*OLs + k], z83);
        _mm256_storeu_pd(&zout[(size_t)4*OLs + k], z97);
        _mm256_storeu_pd(&zout[(size_t)5*OLs + k], z111);
        _mm256_storeu_pd(&zout[(size_t)6*OLs + k], z125);
        _mm256_storeu_pd(&zout[(size_t)7*OLs + k], z126);
        _mm256_storeu_pd(&zout[(size_t)8*OLs + k], z112);
        _mm256_storeu_pd(&zout[(size_t)9*OLs + k], z98);
        _mm256_storeu_pd(&zout[(size_t)10*OLs + k], z84);
        _mm256_storeu_pd(&zout[(size_t)11*OLs + k], z70);
        _mm256_storeu_pd(&zout[(size_t)12*OLs + k], z56);
        }
    }
    if (k + 2 <= count) {  /* two columns at VEX-128 */
        { /* two columns at VEX-128 */
        const __m128d z0 = _mm_loadu_pd(&zin[(size_t)0*Ls + k]);
        const __m128d z1 = _mm_loadu_pd(&zin[(size_t)2*Ls + 2*k + 0]);
        const __m128d z2 = _mm_loadu_pd(&zin[(size_t)2*Ls + 2*k + 2]);
        const __m128d z5 = _mm_loadu_pd(&zin[(size_t)4*Ls + 2*k + 0]);
        const __m128d z6 = _mm_loadu_pd(&zin[(size_t)4*Ls + 2*k + 2]);
        const __m128d z9 = _mm_loadu_pd(&zin[(size_t)6*Ls + 2*k + 0]);
        const __m128d z10 = _mm_loadu_pd(&zin[(size_t)6*Ls + 2*k + 2]);
        const __m128d z13 = _mm_loadu_pd(&zin[(size_t)8*Ls + 2*k + 0]);
        const __m128d z14 = _mm_loadu_pd(&zin[(size_t)8*Ls + 2*k + 2]);
        const __m128d z17 = _mm_loadu_pd(&zin[(size_t)10*Ls + 2*k + 0]);
        const __m128d z18 = _mm_loadu_pd(&zin[(size_t)10*Ls + 2*k + 2]);
        const __m128d z21 = _mm_loadu_pd(&zin[(size_t)12*Ls + 2*k + 0]);
        const __m128d z22 = _mm_loadu_pd(&zin[(size_t)12*Ls + 2*k + 2]);
        const __m128d z3 = _mm_unpackhi_pd(z1, z2);
        const __m128d z4 = _mm_unpacklo_pd(z1, z2);
        const __m128d z31 = _mm_fmadd_pd(_mm_set1_pd(1.7709120513064198), z4, z0);
        const __m128d z32 = _mm_mul_pd(_ZW6_c, z3);
        const __m128d z45 = _mm_fmadd_pd(_mm_set1_pd(1.1361294934623118), z4, z0);
        const __m128d z46 = _mm_mul_pd(_ZW7_c, z3);
        const __m128d z59 = _mm_fmadd_pd(_mm_set1_pd(0.24107336051064601), z4, z0);
        const __m128d z60 = _mm_mul_pd(_ZW8_c, z3);
        const __m128d z73 = _mm_fmadd_pd(_mm_set1_pd(-0.70920977408507091), z4, z0);
        const __m128d z74 = _mm_mul_pd(_ZW9_c, z3);
        const __m128d z87 = _mm_fmadd_pd(_mm_set1_pd(-1.4970214963422024), z4, z0);
        const __m128d z88 = _mm_mul_pd(_ZW10_c, z3);
        const __m128d z101 = _mm_fmadd_pd(_mm_set1_pd(-1.941883634852104), z4, z0);
        const __m128d z102 = _mm_mul_pd(_ZW11_c, z3);
        const __m128d z25 = _mm_fmadd_pd(_mm_set1_pd(2), z4, z0);
        const __m128d z7 = _mm_unpackhi_pd(z5, z6);
        const __m128d z8 = _mm_unpacklo_pd(z5, z6);
        const __m128d z33 = _mm_fmadd_pd(_mm_set1_pd(1.1361294934623118), z8, z31);
        const __m128d z34 = _mm_fmadd_pd(_mm_set1_pd(1.6459677317873127), z7, z32);
        const __m128d z47 = _mm_fmadd_pd(_mm_set1_pd(-0.70920977408507091), z8, z45);
        const __m128d z48 = _mm_fmadd_pd(_mm_set1_pd(1.8700324853708297), z7, z46);
        const __m128d z61 = _mm_fmadd_pd(_mm_set1_pd(-1.941883634852104), z8, z59);
        const __m128d z62 = _mm_fmadd_pd(_mm_set1_pd(0.47863132857511537), z7, z60);
        const __m128d z75 = _mm_fmadd_pd(_mm_set1_pd(-1.4970214963422026), z8, z73);
        const __m128d z76 = _mm_fmadd_pd(_mm_set1_pd(-1.3262453164815899), z7, z74);
        const __m128d z89 = _mm_fmadd_pd(_mm_set1_pd(0.2410733605106464), z8, z87);
        const __m128d z90 = _mm_fmadd_pd(_mm_set1_pd(-1.9854177481961079), z7, z88);
        const __m128d z103 = _mm_fmadd_pd(_mm_set1_pd(1.77091205130642), z8, z101);
        const __m128d z104 = _mm_fmadd_pd(_mm_set1_pd(-0.92944634408753679), z7, z102);
        const __m128d z26 = _mm_fmadd_pd(_mm_set1_pd(2), z8, z25);
        const __m128d z11 = _mm_unpackhi_pd(z9, z10);
        const __m128d z12 = _mm_unpacklo_pd(z9, z10);
        const __m128d z35 = _mm_fmadd_pd(_mm_set1_pd(0.24107336051064601), z12, z33);
        const __m128d z36 = _mm_fmadd_pd(_mm_set1_pd(1.9854177481961079), z11, z34);
        const __m128d z49 = _mm_fmadd_pd(_mm_set1_pd(-1.941883634852104), z12, z47);
        const __m128d z50 = _mm_fmadd_pd(_mm_set1_pd(0.47863132857511537), z11, z48);
        const __m128d z63 = _mm_fmadd_pd(_mm_set1_pd(-0.7092097740850718), z12, z61);
        const __m128d z64 = _mm_fmadd_pd(_mm_set1_pd(-1.8700324853708294), z11, z62);
        const __m128d z77 = _mm_fmadd_pd(_mm_set1_pd(1.77091205130642), z12, z75);
        const __m128d z78 = _mm_fmadd_pd(_mm_set1_pd(-0.92944634408753679), z11, z76);
        const __m128d z91 = _mm_fmadd_pd(_mm_set1_pd(1.1361294934623118), z12, z89);
        const __m128d z92 = _mm_fmadd_pd(_mm_set1_pd(1.6459677317873127), z11, z90);
        const __m128d z105 = _mm_fmadd_pd(_mm_set1_pd(-1.4970214963422024), z12, z103);
        const __m128d z106 = _mm_fmadd_pd(_mm_set1_pd(1.3262453164815904), z11, z104);
        const __m128d z27 = _mm_fmadd_pd(_mm_set1_pd(2), z12, z26);
        const __m128d z15 = _mm_unpackhi_pd(z13, z14);
        const __m128d z16 = _mm_unpacklo_pd(z13, z14);
        const __m128d z37 = _mm_fmadd_pd(_mm_set1_pd(-0.70920977408507091), z16, z35);
        const __m128d z38 = _mm_fmadd_pd(_mm_set1_pd(1.8700324853708297), z15, z36);
        const __m128d z51 = _mm_fmadd_pd(_mm_set1_pd(-1.4970214963422026), z16, z49);
        const __m128d z52 = _mm_fmadd_pd(_mm_set1_pd(-1.3262453164815899), z15, z50);
        const __m128d z65 = _mm_fmadd_pd(_mm_set1_pd(1.77091205130642), z16, z63);
        const __m128d z66 = _mm_fmadd_pd(_mm_set1_pd(-0.92944634408753679), z15, z64);
        const __m128d z79 = _mm_fmadd_pd(_mm_set1_pd(0.24107336051064601), z16, z77);
        const __m128d z80 = _mm_fmadd_pd(_mm_set1_pd(1.9854177481961079), z15, z78);
        const __m128d z93 = _mm_fmadd_pd(_mm_set1_pd(-1.9418836348521042), z16, z91);
        const __m128d z94 = _mm_fmadd_pd(_mm_set1_pd(-0.47863132857511487), z15, z92);
        const __m128d z107 = _mm_fmadd_pd(_mm_set1_pd(1.1361294934623096), z16, z105);
        const __m128d z108 = _mm_fmadd_pd(_mm_set1_pd(-1.645967731787314), z15, z106);
        const __m128d z28 = _mm_fmadd_pd(_mm_set1_pd(2), z16, z27);
        const __m128d z19 = _mm_unpackhi_pd(z17, z18);
        const __m128d z20 = _mm_unpacklo_pd(z17, z18);
        const __m128d z39 = _mm_fmadd_pd(_mm_set1_pd(-1.4970214963422024), z20, z37);
        const __m128d z40 = _mm_fmadd_pd(_mm_set1_pd(1.3262453164815904), z19, z38);
        const __m128d z53 = _mm_fmadd_pd(_mm_set1_pd(0.2410733605106464), z20, z51);
        const __m128d z54 = _mm_fmadd_pd(_mm_set1_pd(-1.9854177481961079), z19, z52);
        const __m128d z67 = _mm_fmadd_pd(_mm_set1_pd(1.1361294934623118), z20, z65);
        const __m128d z68 = _mm_fmadd_pd(_mm_set1_pd(1.6459677317873127), z19, z66);
        const __m128d z81 = _mm_fmadd_pd(_mm_set1_pd(-1.9418836348521042), z20, z79);
        const __m128d z82 = _mm_fmadd_pd(_mm_set1_pd(-0.47863132857511487), z19, z80);
        const __m128d z95 = _mm_fmadd_pd(_mm_set1_pd(1.77091205130642), z20, z93);
        const __m128d z96 = _mm_fmadd_pd(_mm_set1_pd(-0.92944634408753679), z19, z94);
        const __m128d z109 = _mm_fmadd_pd(_mm_set1_pd(-0.70920977408507091), z20, z107);
        const __m128d z110 = _mm_fmadd_pd(_mm_set1_pd(1.8700324853708297), z19, z108);
        const __m128d z29 = _mm_fmadd_pd(_mm_set1_pd(2), z20, z28);
        const __m128d z23 = _mm_unpackhi_pd(z21, z22);
        const __m128d z24 = _mm_unpacklo_pd(z21, z22);
        const __m128d z30 = _mm_fmadd_pd(_mm_set1_pd(2), z24, z29);
        const __m128d z41 = _mm_fmadd_pd(_mm_set1_pd(-1.941883634852104), z24, z39);
        const __m128d z42 = _mm_fmadd_pd(_mm_set1_pd(0.47863132857511537), z23, z40);
        const __m128d z43 = _mm_sub_pd(z41, z42);
        const __m128d z44 = _mm_add_pd(z41, z42);
        const __m128d z55 = _mm_fmadd_pd(_mm_set1_pd(1.77091205130642), z24, z53);
        const __m128d z56 = _mm_fmadd_pd(_mm_set1_pd(-0.92944634408753679), z23, z54);
        const __m128d z57 = _mm_sub_pd(z55, z56);
        const __m128d z58 = _mm_add_pd(z55, z56);
        const __m128d z69 = _mm_fmadd_pd(_mm_set1_pd(-1.4970214963422024), z24, z67);
        const __m128d z70 = _mm_fmadd_pd(_mm_set1_pd(1.3262453164815904), z23, z68);
        const __m128d z71 = _mm_sub_pd(z69, z70);
        const __m128d z72 = _mm_add_pd(z69, z70);
        const __m128d z83 = _mm_fmadd_pd(_mm_set1_pd(1.1361294934623096), z24, z81);
        const __m128d z84 = _mm_fmadd_pd(_mm_set1_pd(-1.645967731787314), z23, z82);
        const __m128d z85 = _mm_sub_pd(z83, z84);
        const __m128d z86 = _mm_add_pd(z83, z84);
        const __m128d z97 = _mm_fmadd_pd(_mm_set1_pd(-0.70920977408507091), z24, z95);
        const __m128d z98 = _mm_fmadd_pd(_mm_set1_pd(1.8700324853708297), z23, z96);
        const __m128d z99 = _mm_sub_pd(z97, z98);
        const __m128d z100 = _mm_add_pd(z97, z98);
        const __m128d z111 = _mm_fmadd_pd(_mm_set1_pd(0.2410733605106464), z24, z109);
        const __m128d z112 = _mm_fmadd_pd(_mm_set1_pd(-1.9854177481961079), z23, z110);
        const __m128d z113 = _mm_sub_pd(z111, z112);
        const __m128d z114 = _mm_add_pd(z111, z112);
        _mm_storeu_pd(&zout[(size_t)0*OLs + k], z30);
        _mm_storeu_pd(&zout[(size_t)1*OLs + k], z43);
        _mm_storeu_pd(&zout[(size_t)2*OLs + k], z57);
        _mm_storeu_pd(&zout[(size_t)3*OLs + k], z71);
        _mm_storeu_pd(&zout[(size_t)4*OLs + k], z85);
        _mm_storeu_pd(&zout[(size_t)5*OLs + k], z99);
        _mm_storeu_pd(&zout[(size_t)6*OLs + k], z113);
        _mm_storeu_pd(&zout[(size_t)7*OLs + k], z114);
        _mm_storeu_pd(&zout[(size_t)8*OLs + k], z100);
        _mm_storeu_pd(&zout[(size_t)9*OLs + k], z86);
        _mm_storeu_pd(&zout[(size_t)10*OLs + k], z72);
        _mm_storeu_pd(&zout[(size_t)11*OLs + k], z58);
        _mm_storeu_pd(&zout[(size_t)12*OLs + k], z44);
        }
        k += 2;
    }
    if (k < count) {  /* the last lone column */
        { /* the last lone column */
        const __m128d z0 = _mm_load_sd(&zin[(size_t)0*Ls + k]);
        const __m128d z1 = _mm_loadu_pd(&zin[(size_t)2*Ls + 2*k + 0]);
        const __m128d z3 = _mm_loadu_pd(&zin[(size_t)4*Ls + 2*k + 0]);
        const __m128d z5 = _mm_loadu_pd(&zin[(size_t)6*Ls + 2*k + 0]);
        const __m128d z7 = _mm_loadu_pd(&zin[(size_t)8*Ls + 2*k + 0]);
        const __m128d z9 = _mm_loadu_pd(&zin[(size_t)10*Ls + 2*k + 0]);
        const __m128d z11 = _mm_loadu_pd(&zin[(size_t)12*Ls + 2*k + 0]);
        const __m128d z2 = _mm_unpackhi_pd(z1, z1);
        const __m128d z19 = _mm_fmadd_pd(_mm_set1_pd(1.7709120513064198), z1, z0);
        const __m128d z20 = _mm_mul_pd(_ZW6_c, z2);
        const __m128d z33 = _mm_fmadd_pd(_mm_set1_pd(1.1361294934623118), z1, z0);
        const __m128d z34 = _mm_mul_pd(_ZW7_c, z2);
        const __m128d z47 = _mm_fmadd_pd(_mm_set1_pd(0.24107336051064601), z1, z0);
        const __m128d z48 = _mm_mul_pd(_ZW8_c, z2);
        const __m128d z61 = _mm_fmadd_pd(_mm_set1_pd(-0.70920977408507091), z1, z0);
        const __m128d z62 = _mm_mul_pd(_ZW9_c, z2);
        const __m128d z75 = _mm_fmadd_pd(_mm_set1_pd(-1.4970214963422024), z1, z0);
        const __m128d z76 = _mm_mul_pd(_ZW10_c, z2);
        const __m128d z89 = _mm_fmadd_pd(_mm_set1_pd(-1.941883634852104), z1, z0);
        const __m128d z90 = _mm_mul_pd(_ZW11_c, z2);
        const __m128d z13 = _mm_fmadd_pd(_mm_set1_pd(2), z1, z0);
        const __m128d z4 = _mm_unpackhi_pd(z3, z3);
        const __m128d z21 = _mm_fmadd_pd(_mm_set1_pd(1.1361294934623118), z3, z19);
        const __m128d z35 = _mm_fmadd_pd(_mm_set1_pd(-0.70920977408507091), z3, z33);
        const __m128d z49 = _mm_fmadd_pd(_mm_set1_pd(-1.941883634852104), z3, z47);
        const __m128d z63 = _mm_fmadd_pd(_mm_set1_pd(-1.4970214963422026), z3, z61);
        const __m128d z77 = _mm_fmadd_pd(_mm_set1_pd(0.2410733605106464), z3, z75);
        const __m128d z91 = _mm_fmadd_pd(_mm_set1_pd(1.77091205130642), z3, z89);
        const __m128d z22 = _mm_fmadd_pd(_mm_set1_pd(1.6459677317873127), z4, z20);
        const __m128d z36 = _mm_fmadd_pd(_mm_set1_pd(1.8700324853708297), z4, z34);
        const __m128d z50 = _mm_fmadd_pd(_mm_set1_pd(0.47863132857511537), z4, z48);
        const __m128d z64 = _mm_fmadd_pd(_mm_set1_pd(-1.3262453164815899), z4, z62);
        const __m128d z78 = _mm_fmadd_pd(_mm_set1_pd(-1.9854177481961079), z4, z76);
        const __m128d z92 = _mm_fmadd_pd(_mm_set1_pd(-0.92944634408753679), z4, z90);
        const __m128d z14 = _mm_fmadd_pd(_mm_set1_pd(2), z3, z13);
        const __m128d z6 = _mm_unpackhi_pd(z5, z5);
        const __m128d z23 = _mm_fmadd_pd(_mm_set1_pd(0.24107336051064601), z5, z21);
        const __m128d z37 = _mm_fmadd_pd(_mm_set1_pd(-1.941883634852104), z5, z35);
        const __m128d z51 = _mm_fmadd_pd(_mm_set1_pd(-0.7092097740850718), z5, z49);
        const __m128d z65 = _mm_fmadd_pd(_mm_set1_pd(1.77091205130642), z5, z63);
        const __m128d z79 = _mm_fmadd_pd(_mm_set1_pd(1.1361294934623118), z5, z77);
        const __m128d z93 = _mm_fmadd_pd(_mm_set1_pd(-1.4970214963422024), z5, z91);
        const __m128d z24 = _mm_fmadd_pd(_mm_set1_pd(1.9854177481961079), z6, z22);
        const __m128d z38 = _mm_fmadd_pd(_mm_set1_pd(0.47863132857511537), z6, z36);
        const __m128d z52 = _mm_fmadd_pd(_mm_set1_pd(-1.8700324853708294), z6, z50);
        const __m128d z66 = _mm_fmadd_pd(_mm_set1_pd(-0.92944634408753679), z6, z64);
        const __m128d z80 = _mm_fmadd_pd(_mm_set1_pd(1.6459677317873127), z6, z78);
        const __m128d z94 = _mm_fmadd_pd(_mm_set1_pd(1.3262453164815904), z6, z92);
        const __m128d z15 = _mm_fmadd_pd(_mm_set1_pd(2), z5, z14);
        const __m128d z8 = _mm_unpackhi_pd(z7, z7);
        const __m128d z25 = _mm_fmadd_pd(_mm_set1_pd(-0.70920977408507091), z7, z23);
        const __m128d z39 = _mm_fmadd_pd(_mm_set1_pd(-1.4970214963422026), z7, z37);
        const __m128d z53 = _mm_fmadd_pd(_mm_set1_pd(1.77091205130642), z7, z51);
        const __m128d z67 = _mm_fmadd_pd(_mm_set1_pd(0.24107336051064601), z7, z65);
        const __m128d z81 = _mm_fmadd_pd(_mm_set1_pd(-1.9418836348521042), z7, z79);
        const __m128d z95 = _mm_fmadd_pd(_mm_set1_pd(1.1361294934623096), z7, z93);
        const __m128d z26 = _mm_fmadd_pd(_mm_set1_pd(1.8700324853708297), z8, z24);
        const __m128d z40 = _mm_fmadd_pd(_mm_set1_pd(-1.3262453164815899), z8, z38);
        const __m128d z54 = _mm_fmadd_pd(_mm_set1_pd(-0.92944634408753679), z8, z52);
        const __m128d z68 = _mm_fmadd_pd(_mm_set1_pd(1.9854177481961079), z8, z66);
        const __m128d z82 = _mm_fmadd_pd(_mm_set1_pd(-0.47863132857511487), z8, z80);
        const __m128d z96 = _mm_fmadd_pd(_mm_set1_pd(-1.645967731787314), z8, z94);
        const __m128d z16 = _mm_fmadd_pd(_mm_set1_pd(2), z7, z15);
        const __m128d z10 = _mm_unpackhi_pd(z9, z9);
        const __m128d z27 = _mm_fmadd_pd(_mm_set1_pd(-1.4970214963422024), z9, z25);
        const __m128d z41 = _mm_fmadd_pd(_mm_set1_pd(0.2410733605106464), z9, z39);
        const __m128d z55 = _mm_fmadd_pd(_mm_set1_pd(1.1361294934623118), z9, z53);
        const __m128d z69 = _mm_fmadd_pd(_mm_set1_pd(-1.9418836348521042), z9, z67);
        const __m128d z83 = _mm_fmadd_pd(_mm_set1_pd(1.77091205130642), z9, z81);
        const __m128d z97 = _mm_fmadd_pd(_mm_set1_pd(-0.70920977408507091), z9, z95);
        const __m128d z28 = _mm_fmadd_pd(_mm_set1_pd(1.3262453164815904), z10, z26);
        const __m128d z42 = _mm_fmadd_pd(_mm_set1_pd(-1.9854177481961079), z10, z40);
        const __m128d z56 = _mm_fmadd_pd(_mm_set1_pd(1.6459677317873127), z10, z54);
        const __m128d z70 = _mm_fmadd_pd(_mm_set1_pd(-0.47863132857511487), z10, z68);
        const __m128d z84 = _mm_fmadd_pd(_mm_set1_pd(-0.92944634408753679), z10, z82);
        const __m128d z98 = _mm_fmadd_pd(_mm_set1_pd(1.8700324853708297), z10, z96);
        const __m128d z17 = _mm_fmadd_pd(_mm_set1_pd(2), z9, z16);
        const __m128d z18 = _mm_fmadd_pd(_mm_set1_pd(2), z11, z17);
        const __m128d z12 = _mm_unpackhi_pd(z11, z11);
        const __m128d z29 = _mm_fmadd_pd(_mm_set1_pd(-1.941883634852104), z11, z27);
        const __m128d z43 = _mm_fmadd_pd(_mm_set1_pd(1.77091205130642), z11, z41);
        const __m128d z57 = _mm_fmadd_pd(_mm_set1_pd(-1.4970214963422024), z11, z55);
        const __m128d z71 = _mm_fmadd_pd(_mm_set1_pd(1.1361294934623096), z11, z69);
        const __m128d z85 = _mm_fmadd_pd(_mm_set1_pd(-0.70920977408507091), z11, z83);
        const __m128d z99 = _mm_fmadd_pd(_mm_set1_pd(0.2410733605106464), z11, z97);
        const __m128d z30 = _mm_fmadd_pd(_mm_set1_pd(0.47863132857511537), z12, z28);
        const __m128d z31 = _mm_sub_pd(z29, z30);
        const __m128d z32 = _mm_add_pd(z29, z30);
        const __m128d z44 = _mm_fmadd_pd(_mm_set1_pd(-0.92944634408753679), z12, z42);
        const __m128d z45 = _mm_sub_pd(z43, z44);
        const __m128d z46 = _mm_add_pd(z43, z44);
        const __m128d z58 = _mm_fmadd_pd(_mm_set1_pd(1.3262453164815904), z12, z56);
        const __m128d z59 = _mm_sub_pd(z57, z58);
        const __m128d z60 = _mm_add_pd(z57, z58);
        const __m128d z72 = _mm_fmadd_pd(_mm_set1_pd(-1.645967731787314), z12, z70);
        const __m128d z73 = _mm_sub_pd(z71, z72);
        const __m128d z74 = _mm_add_pd(z71, z72);
        const __m128d z86 = _mm_fmadd_pd(_mm_set1_pd(1.8700324853708297), z12, z84);
        const __m128d z87 = _mm_sub_pd(z85, z86);
        const __m128d z88 = _mm_add_pd(z85, z86);
        const __m128d z100 = _mm_fmadd_pd(_mm_set1_pd(-1.9854177481961079), z12, z98);
        const __m128d z101 = _mm_sub_pd(z99, z100);
        const __m128d z102 = _mm_add_pd(z99, z100);
        _mm_store_sd(&zout[(size_t)0*OLs + k], z18);
        _mm_store_sd(&zout[(size_t)1*OLs + k], z31);
        _mm_store_sd(&zout[(size_t)2*OLs + k], z45);
        _mm_store_sd(&zout[(size_t)3*OLs + k], z59);
        _mm_store_sd(&zout[(size_t)4*OLs + k], z73);
        _mm_store_sd(&zout[(size_t)5*OLs + k], z87);
        _mm_store_sd(&zout[(size_t)6*OLs + k], z101);
        _mm_store_sd(&zout[(size_t)7*OLs + k], z102);
        _mm_store_sd(&zout[(size_t)8*OLs + k], z88);
        _mm_store_sd(&zout[(size_t)9*OLs + k], z74);
        _mm_store_sd(&zout[(size_t)10*OLs + k], z60);
        _mm_store_sd(&zout[(size_t)11*OLs + k], z46);
        _mm_store_sd(&zout[(size_t)12*OLs + k], z32);
        }
    }
}
