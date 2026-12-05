/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix15_z_t2t_ct_bwd_avx2 - a 15-point backward DFT with twiddles, stored transposed.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns k: the backward DFT of the 15 legs zin[2*(l*Ls + k)] is taken,
 *   and then output p, for p = 1..14, is multiplied by its twiddle. Output p of column k goes to
 *   zout[2*(k*OLs + p)]. The outputs of one column are adjacent, so the next pass reads whole
 *   columns and no pass transposes. The backward DFT is not normalized.
 *   tw_re is a stream of twiddle records, one set for each group of 2 columns: for each leg 1..14
 *   one record of 8 values, the cosines of the columns, each twice, and then their sines with
 *   alternating sign, [c c ..][-s +s ..]. A set is 112 values, and the kernel reads the set of
 *   its group of columns. A twiddle costs one fused multiply-add and one swap of the real and the
 *   imaginary parts. The caller passes the conjugated table: the conjugation is in the table, not
 *   in the kernel. tw_im is not used.
 *   Any count of at least 1. The main loop takes 2 columns for each iteration; what it leaves:
 *   one column at a time in 128-bit vectors.
 *   The radix is taken as the product of its factors, 3 x 5, not as one direct transform of 15
 *   points.
 *
 * Figures, one iteration of the main loop: 2 columns
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             138: 43 add/sub, 27 mul, 57 fused multiply-add, 11 sign flips
 *   shuffles               48
 *   loads / stores         43 / 16
 *   values alive at once   20 at most, in the order written
 *   stack, GCC 16.2 -O3    20 stores, 13 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 15 --cil-t2 --cil-oddct --cil-turnst --cil-bwd --isa avx2 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m256d _M_RE = { -0.0, 0.0, -0.0, 0.0 };  /* negate re lanes: x*(+i) */
static const __m128d _M_RE_n = { -0.0, 0.0 };  /* tail twin */
static const __m256d _ZW0_c = { 0.91354545764260087, 0.91354545764260087, 0.91354545764260087, 0.91354545764260087 };
static const __m256d _ZW0_s = { -0.40673664307580015, 0.40673664307580015, -0.40673664307580015, 0.40673664307580015 };
static const __m256d _ZW1_c = { 0.66913060635885824, 0.66913060635885824, 0.66913060635885824, 0.66913060635885824 };
static const __m256d _ZW1_s = { -0.74314482547739413, 0.74314482547739413, -0.74314482547739413, 0.74314482547739413 };
static const __m128d _ZW10_c = { -0.10452846326765333, -0.10452846326765333 };
static const __m128d _ZW10_s = { -0.9945218953682734, 0.9945218953682734 };
static const __m128d _ZW11_c = { -0.80901699437494734, -0.80901699437494734 };
static const __m128d _ZW11_s = { -0.58778525229247325, 0.58778525229247325 };
static const __m128d _ZW12_c = { -0.97814760073380569, -0.97814760073380569 };
static const __m128d _ZW12_s = { 0.20791169081775907, -0.20791169081775907 };
static const __m128d _ZW13_c = { 0.86602540378443871, 0.86602540378443871 };
static const __m128d _ZW13_s = { -0, 0 };
static const __m256d _ZW2_c = { 0.30901699437494745, 0.30901699437494745, 0.30901699437494745, 0.30901699437494745 };
static const __m256d _ZW2_s = { -0.95105651629515353, 0.95105651629515353, -0.95105651629515353, 0.95105651629515353 };
static const __m256d _ZW3_c = { -0.10452846326765333, -0.10452846326765333, -0.10452846326765333, -0.10452846326765333 };
static const __m256d _ZW3_s = { -0.9945218953682734, 0.9945218953682734, -0.9945218953682734, 0.9945218953682734 };
static const __m256d _ZW4_c = { -0.80901699437494734, -0.80901699437494734, -0.80901699437494734, -0.80901699437494734 };
static const __m256d _ZW4_s = { -0.58778525229247325, 0.58778525229247325, -0.58778525229247325, 0.58778525229247325 };
static const __m256d _ZW5_c = { -0.97814760073380569, -0.97814760073380569, -0.97814760073380569, -0.97814760073380569 };
static const __m256d _ZW5_s = { 0.20791169081775907, -0.20791169081775907, 0.20791169081775907, -0.20791169081775907 };
static const __m256d _ZW6_c = { 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871 };
static const __m256d _ZW6_s = { -0, 0, -0, 0 };
static const __m128d _ZW7_c = { 0.91354545764260087, 0.91354545764260087 };
static const __m128d _ZW7_s = { -0.40673664307580015, 0.40673664307580015 };
static const __m128d _ZW8_c = { 0.66913060635885824, 0.66913060635885824 };
static const __m128d _ZW8_s = { -0.74314482547739413, 0.74314482547739413 };
static const __m128d _ZW9_c = { 0.30901699437494745, 0.30901699437494745 };
static const __m128d _ZW9_s = { -0.95105651629515353, 0.95105651629515353 };

__attribute__((target("avx2,fma")))
void radix15_z_t2t_ct_bwd_avx2(
    const double * __restrict__ zin,
    const double * __restrict__ zin_unused,
    double       * __restrict__ zout,
    double       * __restrict__ zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im; (void)Gs; (void)OGs;
    size_t k = 0;
    for (; k + 2 <= count; k += 2) {
        const double *twp = tw_re + (k / 2) * (size_t)112;
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m256d z2 = _mm256_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m256d z3 = _mm256_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m256d z4 = _mm256_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m256d z5 = _mm256_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m256d z6 = _mm256_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m256d z7 = _mm256_loadu_pd(&zin[2*((size_t)7*Ls + k)]);
        const __m256d z8 = _mm256_loadu_pd(&zin[2*((size_t)8*Ls + k)]);
        const __m256d z9 = _mm256_loadu_pd(&zin[2*((size_t)9*Ls + k)]);
        const __m256d z10 = _mm256_loadu_pd(&zin[2*((size_t)10*Ls + k)]);
        const __m256d z11 = _mm256_loadu_pd(&zin[2*((size_t)11*Ls + k)]);
        const __m256d z12 = _mm256_loadu_pd(&zin[2*((size_t)12*Ls + k)]);
        const __m256d z13 = _mm256_loadu_pd(&zin[2*((size_t)13*Ls + k)]);
        const __m256d z14 = _mm256_loadu_pd(&zin[2*((size_t)14*Ls + k)]);
        const __m256d z19 = _mm256_sub_pd(z6, z9);
        const __m256d z16 = _mm256_add_pd(z6, z9);
        const __m256d z20 = _mm256_xor_pd(_mm256_permute_pd(z19, 0x5), _M_RE);
        const __m256d z37 = _mm256_sub_pd(z7, z10);
        const __m256d z34 = _mm256_add_pd(z7, z10);
        const __m256d z38 = _mm256_xor_pd(_mm256_permute_pd(z37, 0x5), _M_RE);
        const __m256d z55 = _mm256_sub_pd(z8, z11);
        const __m256d z52 = _mm256_add_pd(z8, z11);
        const __m256d z56 = _mm256_xor_pd(_mm256_permute_pd(z55, 0x5), _M_RE);
        const __m256d z15 = _mm256_add_pd(z3, z12);
        const __m256d z17 = _mm256_sub_pd(z3, z12);
        const __m256d z18 = _mm256_xor_pd(_mm256_permute_pd(z17, 0x5), _M_RE);
        const __m256d z23 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494745), z15, z0);
        const __m256d z28 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494734), z15, z0);
        const __m256d z21 = _mm256_add_pd(z0, z15);
        const __m256d z24 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494734), z16, z23);
        const __m256d z25 = _mm256_fmadd_pd(_mm256_set1_pd(0.61803398874989501), z20, z18);
        const __m256d z29 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494723), z16, z28);
        const __m256d z30 = _mm256_fnmadd_pd(_mm256_set1_pd(0.6180339887498949), z18, z20);
        const __m256d z22 = _mm256_add_pd(z21, z16);
        const __m256d z26 = _mm256_fnmadd_pd(_mm256_set1_pd(0.95105651629515353), z25, z24);
        const __m256d z27 = _mm256_fmadd_pd(_mm256_set1_pd(0.95105651629515353), z25, z24);
        const __m256d z31 = _mm256_fmadd_pd(_mm256_set1_pd(0.95105651629515364), z30, z29);
        const __m256d z32 = _mm256_fnmadd_pd(_mm256_set1_pd(0.95105651629515364), z30, z29);
        const __m256d z33 = _mm256_add_pd(z4, z13);
        const __m256d z35 = _mm256_sub_pd(z4, z13);
        const __m256d z36 = _mm256_xor_pd(_mm256_permute_pd(z35, 0x5), _M_RE);
        const __m256d z41 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494745), z33, z1);
        const __m256d z46 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494734), z33, z1);
        const __m256d z42 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494734), z34, z41);
        const __m256d z43 = _mm256_fmadd_pd(_mm256_set1_pd(0.61803398874989501), z38, z36);
        const __m256d z47 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494723), z34, z46);
        const __m256d z48 = _mm256_fnmadd_pd(_mm256_set1_pd(0.6180339887498949), z36, z38);
        const __m256d z39 = _mm256_add_pd(z1, z33);
        const __m256d z44 = _mm256_fnmadd_pd(_mm256_set1_pd(0.95105651629515353), z43, z42);
        const __m256d z45 = _mm256_fmadd_pd(_mm256_set1_pd(0.95105651629515353), z43, z42);
        const __m256d z49 = _mm256_fmadd_pd(_mm256_set1_pd(0.95105651629515364), z48, z47);
        const __m256d z50 = _mm256_fnmadd_pd(_mm256_set1_pd(0.95105651629515364), z48, z47);
        const __m256d z40 = _mm256_add_pd(z39, z34);
        const __m256d z77 = _mm256_fmadd_pd(_ZW0_c, z45, _mm256_mul_pd(_ZW0_s, _mm256_permute_pd(z45, 0x5)));
        const __m256d z87 = _mm256_fmadd_pd(_ZW1_c, z50, _mm256_mul_pd(_ZW1_s, _mm256_permute_pd(z50, 0x5)));
        const __m256d z97 = _mm256_fmadd_pd(_ZW2_c, z49, _mm256_mul_pd(_ZW2_s, _mm256_permute_pd(z49, 0x5)));
        const __m256d z107 = _mm256_fmadd_pd(_ZW3_c, z44, _mm256_mul_pd(_ZW3_s, _mm256_permute_pd(z44, 0x5)));
        const __m256d z51 = _mm256_add_pd(z5, z14);
        const __m256d z53 = _mm256_sub_pd(z5, z14);
        const __m256d z54 = _mm256_xor_pd(_mm256_permute_pd(z53, 0x5), _M_RE);
        const __m256d z59 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494745), z51, z2);
        const __m256d z64 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494734), z51, z2);
        const __m256d z60 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494734), z52, z59);
        const __m256d z61 = _mm256_fmadd_pd(_mm256_set1_pd(0.61803398874989501), z56, z54);
        const __m256d z65 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494723), z52, z64);
        const __m256d z66 = _mm256_fnmadd_pd(_mm256_set1_pd(0.6180339887498949), z54, z56);
        const __m256d z57 = _mm256_add_pd(z2, z51);
        const __m256d z62 = _mm256_fnmadd_pd(_mm256_set1_pd(0.95105651629515353), z61, z60);
        const __m256d z63 = _mm256_fmadd_pd(_mm256_set1_pd(0.95105651629515353), z61, z60);
        const __m256d z67 = _mm256_fmadd_pd(_mm256_set1_pd(0.95105651629515364), z66, z65);
        const __m256d z68 = _mm256_fnmadd_pd(_mm256_set1_pd(0.95105651629515364), z66, z65);
        const __m256d z58 = _mm256_add_pd(z57, z52);
        const __m256d z78 = _mm256_fmadd_pd(_ZW1_c, z63, _mm256_mul_pd(_ZW1_s, _mm256_permute_pd(z63, 0x5)));
        const __m256d z88 = _mm256_fmadd_pd(_ZW3_c, z68, _mm256_mul_pd(_ZW3_s, _mm256_permute_pd(z68, 0x5)));
        const __m256d z98 = _mm256_fmadd_pd(_ZW4_c, z67, _mm256_mul_pd(_ZW4_s, _mm256_permute_pd(z67, 0x5)));
        const __m256d z108 = _mm256_fmadd_pd(_ZW5_c, z62, _mm256_mul_pd(_ZW5_s, _mm256_permute_pd(z62, 0x5)));
        const __m256d z70 = _mm256_sub_pd(z40, z58);
        const __m256d z80 = _mm256_sub_pd(z77, z78);
        const __m256d z90 = _mm256_sub_pd(z87, z88);
        const __m256d z100 = _mm256_sub_pd(z97, z98);
        const __m256d z110 = _mm256_sub_pd(z107, z108);
        const __m256d z69 = _mm256_add_pd(z40, z58);
        const __m256d z72 = _mm256_add_pd(z22, z69);
        const __m256d z71 = _mm256_xor_pd(_mm256_permute_pd(z70, 0x5), _M_RE);
        const __m256d z79 = _mm256_add_pd(z77, z78);
        const __m256d z81 = _mm256_xor_pd(_mm256_permute_pd(z80, 0x5), _M_RE);
        const __m256d z89 = _mm256_add_pd(z87, z88);
        const __m256d z91 = _mm256_xor_pd(_mm256_permute_pd(z90, 0x5), _M_RE);
        const __m256d z99 = _mm256_add_pd(z97, z98);
        const __m256d z101 = _mm256_xor_pd(_mm256_permute_pd(z100, 0x5), _M_RE);
        const __m256d z109 = _mm256_add_pd(z107, z108);
        const __m256d z111 = _mm256_xor_pd(_mm256_permute_pd(z110, 0x5), _M_RE);
        const __m256d z73 = _mm256_fnmadd_pd(_mm256_set1_pd(0.49999999999999978), z69, z22);
        const __m256d z74 = _mm256_mul_pd(_ZW6_c, z71);
        const __m256d z83 = _mm256_fnmadd_pd(_mm256_set1_pd(0.49999999999999978), z79, z27);
        const __m256d z84 = _mm256_mul_pd(_ZW6_c, z81);
        const __m256d z93 = _mm256_fnmadd_pd(_mm256_set1_pd(0.49999999999999978), z89, z32);
        const __m256d z94 = _mm256_mul_pd(_ZW6_c, z91);
        const __m256d z103 = _mm256_fnmadd_pd(_mm256_set1_pd(0.49999999999999978), z99, z31);
        const __m256d z104 = _mm256_mul_pd(_ZW6_c, z101);
        const __m256d z113 = _mm256_fnmadd_pd(_mm256_set1_pd(0.49999999999999978), z109, z26);
        const __m256d z114 = _mm256_mul_pd(_ZW6_c, z111);
        const __m256d z75 = _mm256_sub_pd(z73, z74);
        const __m256d z126 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[72]), z75, _mm256_mul_pd(_mm256_loadu_pd(&twp[76]), _mm256_permute_pd(z75, 0x5)));
        const __m256d z76 = _mm256_add_pd(z73, z74);
        const __m256d z121 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[32]), z76, _mm256_mul_pd(_mm256_loadu_pd(&twp[36]), _mm256_permute_pd(z76, 0x5)));
        const __m256d z82 = _mm256_add_pd(z27, z79);
        const __m256d z117 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[0]), z82, _mm256_mul_pd(_mm256_loadu_pd(&twp[4]), _mm256_permute_pd(z82, 0x5)));
        const __m256d z92 = _mm256_add_pd(z32, z89);
        const __m256d z118 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[8]), z92, _mm256_mul_pd(_mm256_loadu_pd(&twp[12]), _mm256_permute_pd(z92, 0x5)));
        const __m256d z102 = _mm256_add_pd(z31, z99);
        const __m256d z119 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[16]), z102, _mm256_mul_pd(_mm256_loadu_pd(&twp[20]), _mm256_permute_pd(z102, 0x5)));
        const __m256d z112 = _mm256_add_pd(z26, z109);
        const __m256d z120 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[24]), z112, _mm256_mul_pd(_mm256_loadu_pd(&twp[28]), _mm256_permute_pd(z112, 0x5)));
        const __m256d z85 = _mm256_sub_pd(z83, z84);
        const __m256d z127 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[80]), z85, _mm256_mul_pd(_mm256_loadu_pd(&twp[84]), _mm256_permute_pd(z85, 0x5)));
        const __m256d z86 = _mm256_add_pd(z83, z84);
        const __m256d z122 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[40]), z86, _mm256_mul_pd(_mm256_loadu_pd(&twp[44]), _mm256_permute_pd(z86, 0x5)));
        const __m256d z95 = _mm256_sub_pd(z93, z94);
        const __m256d z128 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[88]), z95, _mm256_mul_pd(_mm256_loadu_pd(&twp[92]), _mm256_permute_pd(z95, 0x5)));
        const __m256d z96 = _mm256_add_pd(z93, z94);
        const __m256d z123 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[48]), z96, _mm256_mul_pd(_mm256_loadu_pd(&twp[52]), _mm256_permute_pd(z96, 0x5)));
        const __m256d z105 = _mm256_sub_pd(z103, z104);
        const __m256d z129 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[96]), z105, _mm256_mul_pd(_mm256_loadu_pd(&twp[100]), _mm256_permute_pd(z105, 0x5)));
        const __m256d z106 = _mm256_add_pd(z103, z104);
        const __m256d z124 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[56]), z106, _mm256_mul_pd(_mm256_loadu_pd(&twp[60]), _mm256_permute_pd(z106, 0x5)));
        const __m256d z115 = _mm256_sub_pd(z113, z114);
        const __m256d z130 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[104]), z115, _mm256_mul_pd(_mm256_loadu_pd(&twp[108]), _mm256_permute_pd(z115, 0x5)));
        const __m256d z116 = _mm256_add_pd(z113, z114);
        const __m256d z125 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[64]), z116, _mm256_mul_pd(_mm256_loadu_pd(&twp[68]), _mm256_permute_pd(z116, 0x5)));
        _mm256_storeu_pd(&zout[2*((size_t)k*OLs + 0)], _mm256_permute2f128_pd(z72, z117, 0x20));
        _mm256_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 0)], _mm256_permute2f128_pd(z72, z117, 0x31));
        _mm256_storeu_pd(&zout[2*((size_t)k*OLs + 2)], _mm256_permute2f128_pd(z118, z119, 0x20));
        _mm256_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 2)], _mm256_permute2f128_pd(z118, z119, 0x31));
        _mm256_storeu_pd(&zout[2*((size_t)k*OLs + 4)], _mm256_permute2f128_pd(z120, z121, 0x20));
        _mm256_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 4)], _mm256_permute2f128_pd(z120, z121, 0x31));
        _mm256_storeu_pd(&zout[2*((size_t)k*OLs + 6)], _mm256_permute2f128_pd(z122, z123, 0x20));
        _mm256_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 6)], _mm256_permute2f128_pd(z122, z123, 0x31));
        _mm256_storeu_pd(&zout[2*((size_t)k*OLs + 8)], _mm256_permute2f128_pd(z124, z125, 0x20));
        _mm256_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 8)], _mm256_permute2f128_pd(z124, z125, 0x31));
        _mm256_storeu_pd(&zout[2*((size_t)k*OLs + 10)], _mm256_permute2f128_pd(z126, z127, 0x20));
        _mm256_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 10)], _mm256_permute2f128_pd(z126, z127, 0x31));
        _mm256_storeu_pd(&zout[2*((size_t)k*OLs + 12)], _mm256_permute2f128_pd(z128, z129, 0x20));
        _mm256_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 12)], _mm256_permute2f128_pd(z128, z129, 0x31));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 14)], _mm256_castpd256_pd128(z130));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 14)], _mm256_extractf128_pd(z130, 1));
    }
    /* odd-count tail: same DAG at VEX-128, one complex per iteration */
    for (; k < count; ++k) {
        const double *twp = tw_re + (k / 2) * (size_t)112;
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m128d z1 = _mm_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m128d z2 = _mm_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m128d z3 = _mm_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m128d z4 = _mm_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m128d z5 = _mm_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m128d z6 = _mm_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m128d z7 = _mm_loadu_pd(&zin[2*((size_t)7*Ls + k)]);
        const __m128d z8 = _mm_loadu_pd(&zin[2*((size_t)8*Ls + k)]);
        const __m128d z9 = _mm_loadu_pd(&zin[2*((size_t)9*Ls + k)]);
        const __m128d z10 = _mm_loadu_pd(&zin[2*((size_t)10*Ls + k)]);
        const __m128d z11 = _mm_loadu_pd(&zin[2*((size_t)11*Ls + k)]);
        const __m128d z12 = _mm_loadu_pd(&zin[2*((size_t)12*Ls + k)]);
        const __m128d z13 = _mm_loadu_pd(&zin[2*((size_t)13*Ls + k)]);
        const __m128d z14 = _mm_loadu_pd(&zin[2*((size_t)14*Ls + k)]);
        const __m128d z19 = _mm_sub_pd(z6, z9);
        const __m128d z16 = _mm_add_pd(z6, z9);
        const __m128d z20 = _mm_xor_pd(_mm_permute_pd(z19, 0x1), _M_RE_n);
        const __m128d z37 = _mm_sub_pd(z7, z10);
        const __m128d z34 = _mm_add_pd(z7, z10);
        const __m128d z38 = _mm_xor_pd(_mm_permute_pd(z37, 0x1), _M_RE_n);
        const __m128d z55 = _mm_sub_pd(z8, z11);
        const __m128d z52 = _mm_add_pd(z8, z11);
        const __m128d z56 = _mm_xor_pd(_mm_permute_pd(z55, 0x1), _M_RE_n);
        const __m128d z15 = _mm_add_pd(z3, z12);
        const __m128d z17 = _mm_sub_pd(z3, z12);
        const __m128d z18 = _mm_xor_pd(_mm_permute_pd(z17, 0x1), _M_RE_n);
        const __m128d z23 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494745), z15, z0);
        const __m128d z28 = _mm_fnmadd_pd(_mm_set1_pd(0.80901699437494734), z15, z0);
        const __m128d z21 = _mm_add_pd(z0, z15);
        const __m128d z24 = _mm_fnmadd_pd(_mm_set1_pd(0.80901699437494734), z16, z23);
        const __m128d z25 = _mm_fmadd_pd(_mm_set1_pd(0.61803398874989501), z20, z18);
        const __m128d z29 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494723), z16, z28);
        const __m128d z30 = _mm_fnmadd_pd(_mm_set1_pd(0.6180339887498949), z18, z20);
        const __m128d z22 = _mm_add_pd(z21, z16);
        const __m128d z26 = _mm_fnmadd_pd(_mm_set1_pd(0.95105651629515353), z25, z24);
        const __m128d z27 = _mm_fmadd_pd(_mm_set1_pd(0.95105651629515353), z25, z24);
        const __m128d z31 = _mm_fmadd_pd(_mm_set1_pd(0.95105651629515364), z30, z29);
        const __m128d z32 = _mm_fnmadd_pd(_mm_set1_pd(0.95105651629515364), z30, z29);
        const __m128d z33 = _mm_add_pd(z4, z13);
        const __m128d z35 = _mm_sub_pd(z4, z13);
        const __m128d z36 = _mm_xor_pd(_mm_permute_pd(z35, 0x1), _M_RE_n);
        const __m128d z41 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494745), z33, z1);
        const __m128d z46 = _mm_fnmadd_pd(_mm_set1_pd(0.80901699437494734), z33, z1);
        const __m128d z42 = _mm_fnmadd_pd(_mm_set1_pd(0.80901699437494734), z34, z41);
        const __m128d z43 = _mm_fmadd_pd(_mm_set1_pd(0.61803398874989501), z38, z36);
        const __m128d z47 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494723), z34, z46);
        const __m128d z48 = _mm_fnmadd_pd(_mm_set1_pd(0.6180339887498949), z36, z38);
        const __m128d z39 = _mm_add_pd(z1, z33);
        const __m128d z44 = _mm_fnmadd_pd(_mm_set1_pd(0.95105651629515353), z43, z42);
        const __m128d z45 = _mm_fmadd_pd(_mm_set1_pd(0.95105651629515353), z43, z42);
        const __m128d z49 = _mm_fmadd_pd(_mm_set1_pd(0.95105651629515364), z48, z47);
        const __m128d z50 = _mm_fnmadd_pd(_mm_set1_pd(0.95105651629515364), z48, z47);
        const __m128d z40 = _mm_add_pd(z39, z34);
        const __m128d z77 = _mm_fmadd_pd(_ZW7_c, z45, _mm_mul_pd(_ZW7_s, _mm_permute_pd(z45, 0x1)));
        const __m128d z87 = _mm_fmadd_pd(_ZW8_c, z50, _mm_mul_pd(_ZW8_s, _mm_permute_pd(z50, 0x1)));
        const __m128d z97 = _mm_fmadd_pd(_ZW9_c, z49, _mm_mul_pd(_ZW9_s, _mm_permute_pd(z49, 0x1)));
        const __m128d z107 = _mm_fmadd_pd(_ZW10_c, z44, _mm_mul_pd(_ZW10_s, _mm_permute_pd(z44, 0x1)));
        const __m128d z51 = _mm_add_pd(z5, z14);
        const __m128d z53 = _mm_sub_pd(z5, z14);
        const __m128d z54 = _mm_xor_pd(_mm_permute_pd(z53, 0x1), _M_RE_n);
        const __m128d z59 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494745), z51, z2);
        const __m128d z64 = _mm_fnmadd_pd(_mm_set1_pd(0.80901699437494734), z51, z2);
        const __m128d z60 = _mm_fnmadd_pd(_mm_set1_pd(0.80901699437494734), z52, z59);
        const __m128d z61 = _mm_fmadd_pd(_mm_set1_pd(0.61803398874989501), z56, z54);
        const __m128d z65 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494723), z52, z64);
        const __m128d z66 = _mm_fnmadd_pd(_mm_set1_pd(0.6180339887498949), z54, z56);
        const __m128d z57 = _mm_add_pd(z2, z51);
        const __m128d z62 = _mm_fnmadd_pd(_mm_set1_pd(0.95105651629515353), z61, z60);
        const __m128d z63 = _mm_fmadd_pd(_mm_set1_pd(0.95105651629515353), z61, z60);
        const __m128d z67 = _mm_fmadd_pd(_mm_set1_pd(0.95105651629515364), z66, z65);
        const __m128d z68 = _mm_fnmadd_pd(_mm_set1_pd(0.95105651629515364), z66, z65);
        const __m128d z58 = _mm_add_pd(z57, z52);
        const __m128d z78 = _mm_fmadd_pd(_ZW8_c, z63, _mm_mul_pd(_ZW8_s, _mm_permute_pd(z63, 0x1)));
        const __m128d z88 = _mm_fmadd_pd(_ZW10_c, z68, _mm_mul_pd(_ZW10_s, _mm_permute_pd(z68, 0x1)));
        const __m128d z98 = _mm_fmadd_pd(_ZW11_c, z67, _mm_mul_pd(_ZW11_s, _mm_permute_pd(z67, 0x1)));
        const __m128d z108 = _mm_fmadd_pd(_ZW12_c, z62, _mm_mul_pd(_ZW12_s, _mm_permute_pd(z62, 0x1)));
        const __m128d z70 = _mm_sub_pd(z40, z58);
        const __m128d z80 = _mm_sub_pd(z77, z78);
        const __m128d z90 = _mm_sub_pd(z87, z88);
        const __m128d z100 = _mm_sub_pd(z97, z98);
        const __m128d z110 = _mm_sub_pd(z107, z108);
        const __m128d z69 = _mm_add_pd(z40, z58);
        const __m128d z72 = _mm_add_pd(z22, z69);
        const __m128d z71 = _mm_xor_pd(_mm_permute_pd(z70, 0x1), _M_RE_n);
        const __m128d z79 = _mm_add_pd(z77, z78);
        const __m128d z81 = _mm_xor_pd(_mm_permute_pd(z80, 0x1), _M_RE_n);
        const __m128d z89 = _mm_add_pd(z87, z88);
        const __m128d z91 = _mm_xor_pd(_mm_permute_pd(z90, 0x1), _M_RE_n);
        const __m128d z99 = _mm_add_pd(z97, z98);
        const __m128d z101 = _mm_xor_pd(_mm_permute_pd(z100, 0x1), _M_RE_n);
        const __m128d z109 = _mm_add_pd(z107, z108);
        const __m128d z111 = _mm_xor_pd(_mm_permute_pd(z110, 0x1), _M_RE_n);
        const __m128d z73 = _mm_fnmadd_pd(_mm_set1_pd(0.49999999999999978), z69, z22);
        const __m128d z74 = _mm_mul_pd(_ZW13_c, z71);
        const __m128d z83 = _mm_fnmadd_pd(_mm_set1_pd(0.49999999999999978), z79, z27);
        const __m128d z84 = _mm_mul_pd(_ZW13_c, z81);
        const __m128d z93 = _mm_fnmadd_pd(_mm_set1_pd(0.49999999999999978), z89, z32);
        const __m128d z94 = _mm_mul_pd(_ZW13_c, z91);
        const __m128d z103 = _mm_fnmadd_pd(_mm_set1_pd(0.49999999999999978), z99, z31);
        const __m128d z104 = _mm_mul_pd(_ZW13_c, z101);
        const __m128d z113 = _mm_fnmadd_pd(_mm_set1_pd(0.49999999999999978), z109, z26);
        const __m128d z114 = _mm_mul_pd(_ZW13_c, z111);
        const __m128d z75 = _mm_sub_pd(z73, z74);
        const __m128d z126 = _mm_fmadd_pd(_mm_loadu_pd(&twp[72]), z75, _mm_mul_pd(_mm_loadu_pd(&twp[76]), _mm_permute_pd(z75, 0x1)));
        const __m128d z76 = _mm_add_pd(z73, z74);
        const __m128d z121 = _mm_fmadd_pd(_mm_loadu_pd(&twp[32]), z76, _mm_mul_pd(_mm_loadu_pd(&twp[36]), _mm_permute_pd(z76, 0x1)));
        const __m128d z82 = _mm_add_pd(z27, z79);
        const __m128d z117 = _mm_fmadd_pd(_mm_loadu_pd(&twp[0]), z82, _mm_mul_pd(_mm_loadu_pd(&twp[4]), _mm_permute_pd(z82, 0x1)));
        const __m128d z92 = _mm_add_pd(z32, z89);
        const __m128d z118 = _mm_fmadd_pd(_mm_loadu_pd(&twp[8]), z92, _mm_mul_pd(_mm_loadu_pd(&twp[12]), _mm_permute_pd(z92, 0x1)));
        const __m128d z102 = _mm_add_pd(z31, z99);
        const __m128d z119 = _mm_fmadd_pd(_mm_loadu_pd(&twp[16]), z102, _mm_mul_pd(_mm_loadu_pd(&twp[20]), _mm_permute_pd(z102, 0x1)));
        const __m128d z112 = _mm_add_pd(z26, z109);
        const __m128d z120 = _mm_fmadd_pd(_mm_loadu_pd(&twp[24]), z112, _mm_mul_pd(_mm_loadu_pd(&twp[28]), _mm_permute_pd(z112, 0x1)));
        const __m128d z85 = _mm_sub_pd(z83, z84);
        const __m128d z127 = _mm_fmadd_pd(_mm_loadu_pd(&twp[80]), z85, _mm_mul_pd(_mm_loadu_pd(&twp[84]), _mm_permute_pd(z85, 0x1)));
        const __m128d z86 = _mm_add_pd(z83, z84);
        const __m128d z122 = _mm_fmadd_pd(_mm_loadu_pd(&twp[40]), z86, _mm_mul_pd(_mm_loadu_pd(&twp[44]), _mm_permute_pd(z86, 0x1)));
        const __m128d z95 = _mm_sub_pd(z93, z94);
        const __m128d z128 = _mm_fmadd_pd(_mm_loadu_pd(&twp[88]), z95, _mm_mul_pd(_mm_loadu_pd(&twp[92]), _mm_permute_pd(z95, 0x1)));
        const __m128d z96 = _mm_add_pd(z93, z94);
        const __m128d z123 = _mm_fmadd_pd(_mm_loadu_pd(&twp[48]), z96, _mm_mul_pd(_mm_loadu_pd(&twp[52]), _mm_permute_pd(z96, 0x1)));
        const __m128d z105 = _mm_sub_pd(z103, z104);
        const __m128d z129 = _mm_fmadd_pd(_mm_loadu_pd(&twp[96]), z105, _mm_mul_pd(_mm_loadu_pd(&twp[100]), _mm_permute_pd(z105, 0x1)));
        const __m128d z106 = _mm_add_pd(z103, z104);
        const __m128d z124 = _mm_fmadd_pd(_mm_loadu_pd(&twp[56]), z106, _mm_mul_pd(_mm_loadu_pd(&twp[60]), _mm_permute_pd(z106, 0x1)));
        const __m128d z115 = _mm_sub_pd(z113, z114);
        const __m128d z130 = _mm_fmadd_pd(_mm_loadu_pd(&twp[104]), z115, _mm_mul_pd(_mm_loadu_pd(&twp[108]), _mm_permute_pd(z115, 0x1)));
        const __m128d z116 = _mm_add_pd(z113, z114);
        const __m128d z125 = _mm_fmadd_pd(_mm_loadu_pd(&twp[64]), z116, _mm_mul_pd(_mm_loadu_pd(&twp[68]), _mm_permute_pd(z116, 0x1)));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 0)], z72);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 1)], z117);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 2)], z118);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 3)], z119);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 4)], z120);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 5)], z121);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 6)], z122);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 7)], z123);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 8)], z124);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 9)], z125);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 10)], z126);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 11)], z127);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 12)], z128);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 13)], z129);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 14)], z130);
    }
}
