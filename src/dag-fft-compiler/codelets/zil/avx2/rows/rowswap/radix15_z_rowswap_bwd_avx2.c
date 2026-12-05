/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix15_z_rowswap_bwd_avx2 - a 15-point backward DFT of each row of a batch.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   Each of `count` rows is one whole transform of 15 adjacent points: row k starts at zin +
 *   2*k*Gs. Its output goes to the row that starts at zout + 2*k*OGs. Natural order in and out.
 *   No twiddle table: tw_re and tw_im are not used, and neither are Ls and OLs. zout may be zin.
 *   The backward DFT is not normalized.
 *   A lane is a row: the main loop takes 2 rows for each iteration. The vectors of a row are
 *   loaded whole, and the 2 loads of one position are transposed in the registers into 2 legs,
 *   with one exchange of 128-bit halves for each vector. The transform of 15 points then runs
 *   across the registers, all lanes alike. The outputs are transposed back, and stored as whole
 *   vectors of a row.
 *   The last point of a row, which fills no whole vector, is loaded and stored in halves, one row
 *   to a lane.
 *   The rows that the main loop leaves run one at a time.
 *
 * Figures, one iteration of the main loop: 2 rows
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             110: 43 add/sub, 13 mul, 43 fused multiply-add, 11 sign flips
 *   shuffles               53
 *   loads / stores         15 / 15
 *   values alive at once   22 at most, in the order written
 *   stack, GCC 16.2 -O3    48 stores, 60 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 15 --cil-rowswap --cil-oddct --cil-bwd --isa avx2 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m256d _M_RE = { -0.0, 0.0, -0.0, 0.0 };  /* negate re lanes: x*(+i) */
static const __m256d _ZW0_c = { 1, 1, 1, 1 };
static const __m256d _ZW0_s = { -0.61803398874989501, 0.61803398874989501, -0.61803398874989501, 0.61803398874989501 };
static const __m256d _ZW1_c = { 1, 1, 1, 1 };
static const __m256d _ZW1_s = { -0.6180339887498949, 0.6180339887498949, -0.6180339887498949, 0.6180339887498949 };
static const __m256d _ZW2_c = { 0.91354545764260087, 0.91354545764260087, 0.91354545764260087, 0.91354545764260087 };
static const __m256d _ZW2_s = { -0.40673664307580015, 0.40673664307580015, -0.40673664307580015, 0.40673664307580015 };
static const __m256d _ZW3_c = { 0.66913060635885824, 0.66913060635885824, 0.66913060635885824, 0.66913060635885824 };
static const __m256d _ZW3_s = { -0.74314482547739413, 0.74314482547739413, -0.74314482547739413, 0.74314482547739413 };
static const __m256d _ZW4_c = { 0.30901699437494745, 0.30901699437494745, 0.30901699437494745, 0.30901699437494745 };
static const __m256d _ZW4_s = { -0.95105651629515353, 0.95105651629515353, -0.95105651629515353, 0.95105651629515353 };
static const __m256d _ZW5_c = { -0.10452846326765333, -0.10452846326765333, -0.10452846326765333, -0.10452846326765333 };
static const __m256d _ZW5_s = { -0.9945218953682734, 0.9945218953682734, -0.9945218953682734, 0.9945218953682734 };
static const __m256d _ZW6_c = { -0.80901699437494734, -0.80901699437494734, -0.80901699437494734, -0.80901699437494734 };
static const __m256d _ZW6_s = { -0.58778525229247325, 0.58778525229247325, -0.58778525229247325, 0.58778525229247325 };
static const __m256d _ZW7_c = { -0.97814760073380569, -0.97814760073380569, -0.97814760073380569, -0.97814760073380569 };
static const __m256d _ZW7_s = { 0.20791169081775907, -0.20791169081775907, 0.20791169081775907, -0.20791169081775907 };
static const __m256d _ZW8_c = { 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871 };
static const __m256d _ZW8_s = { -0, 0, -0, 0 };

__attribute__((target("avx2,fma")))
void radix15_z_rowswap_bwd_avx2(
    const double *            zin,
    const double *            zin_unused,
    double       *            zout,
    double       *            zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_re; (void)tw_im; (void)Ls; (void)OLs;
    size_t k = 0;
    for (; k + 2 <= count; k += 2) {
        { /* 2 rows: whole-vector loads, 2x2 turns */
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)k*Gs + 0)]);
        const __m256d z2 = _mm256_loadu_pd(&zin[2*(((size_t)k + 1)*Gs + 0)]);
        const __m256d z5 = _mm256_loadu_pd(&zin[2*((size_t)k*Gs + 2)]);
        const __m256d z6 = _mm256_loadu_pd(&zin[2*(((size_t)k + 1)*Gs + 2)]);
        const __m256d z9 = _mm256_loadu_pd(&zin[2*((size_t)k*Gs + 4)]);
        const __m256d z10 = _mm256_loadu_pd(&zin[2*(((size_t)k + 1)*Gs + 4)]);
        const __m256d z13 = _mm256_loadu_pd(&zin[2*((size_t)k*Gs + 6)]);
        const __m256d z14 = _mm256_loadu_pd(&zin[2*(((size_t)k + 1)*Gs + 6)]);
        const __m256d z17 = _mm256_loadu_pd(&zin[2*((size_t)k*Gs + 8)]);
        const __m256d z18 = _mm256_loadu_pd(&zin[2*(((size_t)k + 1)*Gs + 8)]);
        const __m256d z21 = _mm256_loadu_pd(&zin[2*((size_t)k*Gs + 10)]);
        const __m256d z22 = _mm256_loadu_pd(&zin[2*(((size_t)k + 1)*Gs + 10)]);
        const __m256d z25 = _mm256_loadu_pd(&zin[2*((size_t)k*Gs + 12)]);
        const __m256d z26 = _mm256_loadu_pd(&zin[2*(((size_t)k + 1)*Gs + 12)]);
        const __m256d z29 = _mm256_loadu2_m128d(&zin[2*((size_t)14*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)14*Ls + (size_t)k*Gs)]);
        const __m256d z4 = _mm256_permute2f128_pd(z1, z2, 0x31);
        const __m256d z3 = _mm256_permute2f128_pd(z1, z2, 0x20);
        const __m256d z7 = _mm256_permute2f128_pd(z5, z6, 0x20);
        const __m256d z8 = _mm256_permute2f128_pd(z5, z6, 0x31);
        const __m256d z11 = _mm256_permute2f128_pd(z9, z10, 0x20);
        const __m256d z12 = _mm256_permute2f128_pd(z9, z10, 0x31);
        const __m256d z16 = _mm256_permute2f128_pd(z13, z14, 0x31);
        const __m256d z15 = _mm256_permute2f128_pd(z13, z14, 0x20);
        const __m256d z19 = _mm256_permute2f128_pd(z17, z18, 0x20);
        const __m256d z20 = _mm256_permute2f128_pd(z17, z18, 0x31);
        const __m256d z34 = _mm256_sub_pd(z15, z20);
        const __m256d z31 = _mm256_add_pd(z15, z20);
        const __m256d z35 = _mm256_xor_pd(_mm256_permute_pd(z34, 0x5), _M_RE);
        const __m256d z23 = _mm256_permute2f128_pd(z21, z22, 0x20);
        const __m256d z24 = _mm256_permute2f128_pd(z21, z22, 0x31);
        const __m256d z52 = _mm256_sub_pd(z16, z23);
        const __m256d z70 = _mm256_sub_pd(z19, z24);
        const __m256d z49 = _mm256_add_pd(z16, z23);
        const __m256d z53 = _mm256_xor_pd(_mm256_permute_pd(z52, 0x5), _M_RE);
        const __m256d z67 = _mm256_add_pd(z19, z24);
        const __m256d z71 = _mm256_xor_pd(_mm256_permute_pd(z70, 0x5), _M_RE);
        const __m256d z28 = _mm256_permute2f128_pd(z25, z26, 0x31);
        const __m256d z48 = _mm256_add_pd(z11, z28);
        const __m256d z50 = _mm256_sub_pd(z11, z28);
        const __m256d z51 = _mm256_xor_pd(_mm256_permute_pd(z50, 0x5), _M_RE);
        const __m256d z56 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494745), z48, z4);
        const __m256d z61 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494734), z48, z4);
        const __m256d z27 = _mm256_permute2f128_pd(z25, z26, 0x20);
        const __m256d z57 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494734), z49, z56);
        const __m256d z58 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z52, 0x5), z51);
        const __m256d z62 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494723), z49, z61);
        const __m256d z63 = _mm256_fnmadd_pd(_ZW1_s, _mm256_permute_pd(z50, 0x5), z53);
        const __m256d z30 = _mm256_add_pd(z8, z27);
        const __m256d z32 = _mm256_sub_pd(z8, z27);
        const __m256d z54 = _mm256_add_pd(z4, z48);
        const __m256d z59 = _mm256_fnmadd_pd(_mm256_set1_pd(0.95105651629515353), z58, z57);
        const __m256d z60 = _mm256_fmadd_pd(_mm256_set1_pd(0.95105651629515353), z58, z57);
        const __m256d z64 = _mm256_fmadd_pd(_mm256_set1_pd(0.95105651629515364), z63, z62);
        const __m256d z65 = _mm256_fnmadd_pd(_mm256_set1_pd(0.95105651629515364), z63, z62);
        const __m256d z33 = _mm256_xor_pd(_mm256_permute_pd(z32, 0x5), _M_RE);
        const __m256d z38 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494745), z30, z3);
        const __m256d z43 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494734), z30, z3);
        const __m256d z55 = _mm256_add_pd(z54, z49);
        const __m256d z92 = _mm256_fmadd_pd(_ZW2_c, z60, _mm256_mul_pd(_ZW2_s, _mm256_permute_pd(z60, 0x5)));
        const __m256d z102 = _mm256_fmadd_pd(_ZW3_c, z65, _mm256_mul_pd(_ZW3_s, _mm256_permute_pd(z65, 0x5)));
        const __m256d z112 = _mm256_fmadd_pd(_ZW4_c, z64, _mm256_mul_pd(_ZW4_s, _mm256_permute_pd(z64, 0x5)));
        const __m256d z122 = _mm256_fmadd_pd(_ZW5_c, z59, _mm256_mul_pd(_ZW5_s, _mm256_permute_pd(z59, 0x5)));
        const __m256d z36 = _mm256_add_pd(z3, z30);
        const __m256d z39 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494734), z31, z38);
        const __m256d z40 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z34, 0x5), z33);
        const __m256d z44 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494723), z31, z43);
        const __m256d z45 = _mm256_fnmadd_pd(_ZW1_s, _mm256_permute_pd(z32, 0x5), z35);
        const __m256d z37 = _mm256_add_pd(z36, z31);
        const __m256d z41 = _mm256_fnmadd_pd(_mm256_set1_pd(0.95105651629515353), z40, z39);
        const __m256d z42 = _mm256_fmadd_pd(_mm256_set1_pd(0.95105651629515353), z40, z39);
        const __m256d z46 = _mm256_fmadd_pd(_mm256_set1_pd(0.95105651629515364), z45, z44);
        const __m256d z47 = _mm256_fnmadd_pd(_mm256_set1_pd(0.95105651629515364), z45, z44);
        const __m256d z66 = _mm256_add_pd(z12, z29);
        const __m256d z68 = _mm256_sub_pd(z12, z29);
        const __m256d z69 = _mm256_xor_pd(_mm256_permute_pd(z68, 0x5), _M_RE);
        const __m256d z74 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494745), z66, z7);
        const __m256d z79 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494734), z66, z7);
        const __m256d z76 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z70, 0x5), z69);
        const __m256d z81 = _mm256_fnmadd_pd(_ZW1_s, _mm256_permute_pd(z68, 0x5), z71);
        const __m256d z75 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494734), z67, z74);
        const __m256d z80 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494723), z67, z79);
        const __m256d z72 = _mm256_add_pd(z7, z66);
        const __m256d z77 = _mm256_fnmadd_pd(_mm256_set1_pd(0.95105651629515353), z76, z75);
        const __m256d z78 = _mm256_fmadd_pd(_mm256_set1_pd(0.95105651629515353), z76, z75);
        const __m256d z82 = _mm256_fmadd_pd(_mm256_set1_pd(0.95105651629515364), z81, z80);
        const __m256d z83 = _mm256_fnmadd_pd(_mm256_set1_pd(0.95105651629515364), z81, z80);
        const __m256d z73 = _mm256_add_pd(z72, z67);
        const __m256d z93 = _mm256_fmadd_pd(_ZW3_c, z78, _mm256_mul_pd(_ZW3_s, _mm256_permute_pd(z78, 0x5)));
        const __m256d z103 = _mm256_fmadd_pd(_ZW5_c, z83, _mm256_mul_pd(_ZW5_s, _mm256_permute_pd(z83, 0x5)));
        const __m256d z113 = _mm256_fmadd_pd(_ZW6_c, z82, _mm256_mul_pd(_ZW6_s, _mm256_permute_pd(z82, 0x5)));
        const __m256d z123 = _mm256_fmadd_pd(_ZW7_c, z77, _mm256_mul_pd(_ZW7_s, _mm256_permute_pd(z77, 0x5)));
        const __m256d z85 = _mm256_sub_pd(z55, z73);
        const __m256d z95 = _mm256_sub_pd(z92, z93);
        const __m256d z105 = _mm256_sub_pd(z102, z103);
        const __m256d z115 = _mm256_sub_pd(z112, z113);
        const __m256d z125 = _mm256_sub_pd(z122, z123);
        const __m256d z84 = _mm256_add_pd(z55, z73);
        const __m256d z86 = _mm256_xor_pd(_mm256_permute_pd(z85, 0x5), _M_RE);
        const __m256d z94 = _mm256_add_pd(z92, z93);
        const __m256d z96 = _mm256_xor_pd(_mm256_permute_pd(z95, 0x5), _M_RE);
        const __m256d z104 = _mm256_add_pd(z102, z103);
        const __m256d z106 = _mm256_xor_pd(_mm256_permute_pd(z105, 0x5), _M_RE);
        const __m256d z114 = _mm256_add_pd(z112, z113);
        const __m256d z116 = _mm256_xor_pd(_mm256_permute_pd(z115, 0x5), _M_RE);
        const __m256d z124 = _mm256_add_pd(z122, z123);
        const __m256d z126 = _mm256_xor_pd(_mm256_permute_pd(z125, 0x5), _M_RE);
        const __m256d z88 = _mm256_fnmadd_pd(_mm256_set1_pd(0.49999999999999978), z84, z37);
        const __m256d z89 = _mm256_mul_pd(_ZW8_c, z86);
        const __m256d z99 = _mm256_mul_pd(_ZW8_c, z96);
        const __m256d z109 = _mm256_mul_pd(_ZW8_c, z106);
        const __m256d z119 = _mm256_mul_pd(_ZW8_c, z116);
        const __m256d z129 = _mm256_mul_pd(_ZW8_c, z126);
        const __m256d z98 = _mm256_fnmadd_pd(_mm256_set1_pd(0.49999999999999978), z94, z42);
        const __m256d z108 = _mm256_fnmadd_pd(_mm256_set1_pd(0.49999999999999978), z104, z47);
        const __m256d z118 = _mm256_fnmadd_pd(_mm256_set1_pd(0.49999999999999978), z114, z46);
        const __m256d z128 = _mm256_fnmadd_pd(_mm256_set1_pd(0.49999999999999978), z124, z41);
        const __m256d z130 = _mm256_sub_pd(z128, z129);
        const __m256d z87 = _mm256_add_pd(z37, z84);
        const __m256d z90 = _mm256_sub_pd(z88, z89);
        const __m256d z91 = _mm256_add_pd(z88, z89);
        const __m256d z97 = _mm256_add_pd(z42, z94);
        const __m256d z132 = _mm256_permute2f128_pd(z87, z97, 0x20);
        const __m256d z133 = _mm256_permute2f128_pd(z87, z97, 0x31);
        const __m256d z100 = _mm256_sub_pd(z98, z99);
        const __m256d z142 = _mm256_permute2f128_pd(z90, z100, 0x20);
        const __m256d z143 = _mm256_permute2f128_pd(z90, z100, 0x31);
        const __m256d z101 = _mm256_add_pd(z98, z99);
        const __m256d z107 = _mm256_add_pd(z47, z104);
        const __m256d z110 = _mm256_sub_pd(z108, z109);
        const __m256d z111 = _mm256_add_pd(z108, z109);
        const __m256d z138 = _mm256_permute2f128_pd(z101, z111, 0x20);
        const __m256d z139 = _mm256_permute2f128_pd(z101, z111, 0x31);
        const __m256d z117 = _mm256_add_pd(z46, z114);
        const __m256d z134 = _mm256_permute2f128_pd(z107, z117, 0x20);
        const __m256d z135 = _mm256_permute2f128_pd(z107, z117, 0x31);
        const __m256d z120 = _mm256_sub_pd(z118, z119);
        const __m256d z144 = _mm256_permute2f128_pd(z110, z120, 0x20);
        const __m256d z145 = _mm256_permute2f128_pd(z110, z120, 0x31);
        const __m256d z121 = _mm256_add_pd(z118, z119);
        const __m256d z127 = _mm256_add_pd(z41, z124);
        const __m256d z136 = _mm256_permute2f128_pd(z127, z91, 0x20);
        const __m256d z137 = _mm256_permute2f128_pd(z127, z91, 0x31);
        const __m256d z131 = _mm256_add_pd(z128, z129);
        const __m256d z140 = _mm256_permute2f128_pd(z121, z131, 0x20);
        const __m256d z141 = _mm256_permute2f128_pd(z121, z131, 0x31);
        _mm256_storeu_pd(&zout[2*((size_t)k*OGs + 0)], z132);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 1)*OGs + 0)], z133);
        _mm256_storeu_pd(&zout[2*((size_t)k*OGs + 2)], z134);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 1)*OGs + 2)], z135);
        _mm256_storeu_pd(&zout[2*((size_t)k*OGs + 4)], z136);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 1)*OGs + 4)], z137);
        _mm256_storeu_pd(&zout[2*((size_t)k*OGs + 6)], z138);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 1)*OGs + 6)], z139);
        _mm256_storeu_pd(&zout[2*((size_t)k*OGs + 8)], z140);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 1)*OGs + 8)], z141);
        _mm256_storeu_pd(&zout[2*((size_t)k*OGs + 10)], z142);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 1)*OGs + 10)], z143);
        _mm256_storeu_pd(&zout[2*((size_t)k*OGs + 12)], z144);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 1)*OGs + 12)], z145);
        _mm256_storeu2_m128d(&zout[2*((size_t)14*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)14*OLs + (size_t)k*OGs)], z130);
        }
    }
    for (; k < count; ++k) {  /* the leftover rows, one at a time */
        { /* one leftover row: lane 0 */
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)k*Gs + 0)]);
        const __m256d z4 = _mm256_loadu_pd(&zin[2*((size_t)k*Gs + 2)]);
        const __m256d z7 = _mm256_loadu_pd(&zin[2*((size_t)k*Gs + 4)]);
        const __m256d z10 = _mm256_loadu_pd(&zin[2*((size_t)k*Gs + 6)]);
        const __m256d z13 = _mm256_loadu_pd(&zin[2*((size_t)k*Gs + 8)]);
        const __m256d z16 = _mm256_loadu_pd(&zin[2*((size_t)k*Gs + 10)]);
        const __m256d z19 = _mm256_loadu_pd(&zin[2*((size_t)k*Gs + 12)]);
        const __m256d z22 = _mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)k*Gs + 14)]));
        const __m256d z3 = _mm256_permute2f128_pd(z1, z1, 0x31);
        const __m256d z2 = _mm256_permute2f128_pd(z1, z1, 0x20);
        const __m256d z5 = _mm256_permute2f128_pd(z4, z4, 0x20);
        const __m256d z6 = _mm256_permute2f128_pd(z4, z4, 0x31);
        const __m256d z8 = _mm256_permute2f128_pd(z7, z7, 0x20);
        const __m256d z9 = _mm256_permute2f128_pd(z7, z7, 0x31);
        const __m256d z12 = _mm256_permute2f128_pd(z10, z10, 0x31);
        const __m256d z11 = _mm256_permute2f128_pd(z10, z10, 0x20);
        const __m256d z14 = _mm256_permute2f128_pd(z13, z13, 0x20);
        const __m256d z15 = _mm256_permute2f128_pd(z13, z13, 0x31);
        const __m256d z27 = _mm256_sub_pd(z11, z15);
        const __m256d z24 = _mm256_add_pd(z11, z15);
        const __m256d z28 = _mm256_xor_pd(_mm256_permute_pd(z27, 0x5), _M_RE);
        const __m256d z17 = _mm256_permute2f128_pd(z16, z16, 0x20);
        const __m256d z18 = _mm256_permute2f128_pd(z16, z16, 0x31);
        const __m256d z45 = _mm256_sub_pd(z12, z17);
        const __m256d z63 = _mm256_sub_pd(z14, z18);
        const __m256d z42 = _mm256_add_pd(z12, z17);
        const __m256d z46 = _mm256_xor_pd(_mm256_permute_pd(z45, 0x5), _M_RE);
        const __m256d z60 = _mm256_add_pd(z14, z18);
        const __m256d z64 = _mm256_xor_pd(_mm256_permute_pd(z63, 0x5), _M_RE);
        const __m256d z21 = _mm256_permute2f128_pd(z19, z19, 0x31);
        const __m256d z41 = _mm256_add_pd(z8, z21);
        const __m256d z43 = _mm256_sub_pd(z8, z21);
        const __m256d z44 = _mm256_xor_pd(_mm256_permute_pd(z43, 0x5), _M_RE);
        const __m256d z49 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494745), z41, z3);
        const __m256d z54 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494734), z41, z3);
        const __m256d z20 = _mm256_permute2f128_pd(z19, z19, 0x20);
        const __m256d z50 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494734), z42, z49);
        const __m256d z51 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z45, 0x5), z44);
        const __m256d z55 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494723), z42, z54);
        const __m256d z56 = _mm256_fnmadd_pd(_ZW1_s, _mm256_permute_pd(z43, 0x5), z46);
        const __m256d z23 = _mm256_add_pd(z6, z20);
        const __m256d z25 = _mm256_sub_pd(z6, z20);
        const __m256d z47 = _mm256_add_pd(z3, z41);
        const __m256d z52 = _mm256_fnmadd_pd(_mm256_set1_pd(0.95105651629515353), z51, z50);
        const __m256d z53 = _mm256_fmadd_pd(_mm256_set1_pd(0.95105651629515353), z51, z50);
        const __m256d z57 = _mm256_fmadd_pd(_mm256_set1_pd(0.95105651629515364), z56, z55);
        const __m256d z58 = _mm256_fnmadd_pd(_mm256_set1_pd(0.95105651629515364), z56, z55);
        const __m256d z26 = _mm256_xor_pd(_mm256_permute_pd(z25, 0x5), _M_RE);
        const __m256d z31 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494745), z23, z2);
        const __m256d z36 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494734), z23, z2);
        const __m256d z48 = _mm256_add_pd(z47, z42);
        const __m256d z85 = _mm256_fmadd_pd(_ZW2_c, z53, _mm256_mul_pd(_ZW2_s, _mm256_permute_pd(z53, 0x5)));
        const __m256d z95 = _mm256_fmadd_pd(_ZW3_c, z58, _mm256_mul_pd(_ZW3_s, _mm256_permute_pd(z58, 0x5)));
        const __m256d z105 = _mm256_fmadd_pd(_ZW4_c, z57, _mm256_mul_pd(_ZW4_s, _mm256_permute_pd(z57, 0x5)));
        const __m256d z115 = _mm256_fmadd_pd(_ZW5_c, z52, _mm256_mul_pd(_ZW5_s, _mm256_permute_pd(z52, 0x5)));
        const __m256d z29 = _mm256_add_pd(z2, z23);
        const __m256d z32 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494734), z24, z31);
        const __m256d z33 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z27, 0x5), z26);
        const __m256d z37 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494723), z24, z36);
        const __m256d z38 = _mm256_fnmadd_pd(_ZW1_s, _mm256_permute_pd(z25, 0x5), z28);
        const __m256d z30 = _mm256_add_pd(z29, z24);
        const __m256d z34 = _mm256_fnmadd_pd(_mm256_set1_pd(0.95105651629515353), z33, z32);
        const __m256d z35 = _mm256_fmadd_pd(_mm256_set1_pd(0.95105651629515353), z33, z32);
        const __m256d z39 = _mm256_fmadd_pd(_mm256_set1_pd(0.95105651629515364), z38, z37);
        const __m256d z40 = _mm256_fnmadd_pd(_mm256_set1_pd(0.95105651629515364), z38, z37);
        const __m256d z59 = _mm256_add_pd(z9, z22);
        const __m256d z61 = _mm256_sub_pd(z9, z22);
        const __m256d z62 = _mm256_xor_pd(_mm256_permute_pd(z61, 0x5), _M_RE);
        const __m256d z67 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494745), z59, z5);
        const __m256d z72 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494734), z59, z5);
        const __m256d z69 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z63, 0x5), z62);
        const __m256d z74 = _mm256_fnmadd_pd(_ZW1_s, _mm256_permute_pd(z61, 0x5), z64);
        const __m256d z68 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494734), z60, z67);
        const __m256d z73 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494723), z60, z72);
        const __m256d z65 = _mm256_add_pd(z5, z59);
        const __m256d z70 = _mm256_fnmadd_pd(_mm256_set1_pd(0.95105651629515353), z69, z68);
        const __m256d z71 = _mm256_fmadd_pd(_mm256_set1_pd(0.95105651629515353), z69, z68);
        const __m256d z75 = _mm256_fmadd_pd(_mm256_set1_pd(0.95105651629515364), z74, z73);
        const __m256d z76 = _mm256_fnmadd_pd(_mm256_set1_pd(0.95105651629515364), z74, z73);
        const __m256d z66 = _mm256_add_pd(z65, z60);
        const __m256d z86 = _mm256_fmadd_pd(_ZW3_c, z71, _mm256_mul_pd(_ZW3_s, _mm256_permute_pd(z71, 0x5)));
        const __m256d z96 = _mm256_fmadd_pd(_ZW5_c, z76, _mm256_mul_pd(_ZW5_s, _mm256_permute_pd(z76, 0x5)));
        const __m256d z106 = _mm256_fmadd_pd(_ZW6_c, z75, _mm256_mul_pd(_ZW6_s, _mm256_permute_pd(z75, 0x5)));
        const __m256d z116 = _mm256_fmadd_pd(_ZW7_c, z70, _mm256_mul_pd(_ZW7_s, _mm256_permute_pd(z70, 0x5)));
        const __m256d z78 = _mm256_sub_pd(z48, z66);
        const __m256d z88 = _mm256_sub_pd(z85, z86);
        const __m256d z98 = _mm256_sub_pd(z95, z96);
        const __m256d z108 = _mm256_sub_pd(z105, z106);
        const __m256d z118 = _mm256_sub_pd(z115, z116);
        const __m256d z77 = _mm256_add_pd(z48, z66);
        const __m256d z79 = _mm256_xor_pd(_mm256_permute_pd(z78, 0x5), _M_RE);
        const __m256d z87 = _mm256_add_pd(z85, z86);
        const __m256d z89 = _mm256_xor_pd(_mm256_permute_pd(z88, 0x5), _M_RE);
        const __m256d z97 = _mm256_add_pd(z95, z96);
        const __m256d z99 = _mm256_xor_pd(_mm256_permute_pd(z98, 0x5), _M_RE);
        const __m256d z107 = _mm256_add_pd(z105, z106);
        const __m256d z109 = _mm256_xor_pd(_mm256_permute_pd(z108, 0x5), _M_RE);
        const __m256d z117 = _mm256_add_pd(z115, z116);
        const __m256d z119 = _mm256_xor_pd(_mm256_permute_pd(z118, 0x5), _M_RE);
        const __m256d z81 = _mm256_fnmadd_pd(_mm256_set1_pd(0.49999999999999978), z77, z30);
        const __m256d z82 = _mm256_mul_pd(_ZW8_c, z79);
        const __m256d z92 = _mm256_mul_pd(_ZW8_c, z89);
        const __m256d z102 = _mm256_mul_pd(_ZW8_c, z99);
        const __m256d z112 = _mm256_mul_pd(_ZW8_c, z109);
        const __m256d z122 = _mm256_mul_pd(_ZW8_c, z119);
        const __m256d z91 = _mm256_fnmadd_pd(_mm256_set1_pd(0.49999999999999978), z87, z35);
        const __m256d z101 = _mm256_fnmadd_pd(_mm256_set1_pd(0.49999999999999978), z97, z40);
        const __m256d z111 = _mm256_fnmadd_pd(_mm256_set1_pd(0.49999999999999978), z107, z39);
        const __m256d z121 = _mm256_fnmadd_pd(_mm256_set1_pd(0.49999999999999978), z117, z34);
        const __m256d z123 = _mm256_sub_pd(z121, z122);
        const __m256d z80 = _mm256_add_pd(z30, z77);
        const __m256d z83 = _mm256_sub_pd(z81, z82);
        const __m256d z84 = _mm256_add_pd(z81, z82);
        const __m256d z90 = _mm256_add_pd(z35, z87);
        const __m256d z125 = _mm256_permute2f128_pd(z80, z90, 0x20);
        const __m256d z93 = _mm256_sub_pd(z91, z92);
        const __m256d z135 = _mm256_permute2f128_pd(z83, z93, 0x20);
        const __m256d z94 = _mm256_add_pd(z91, z92);
        const __m256d z100 = _mm256_add_pd(z40, z97);
        const __m256d z103 = _mm256_sub_pd(z101, z102);
        const __m256d z104 = _mm256_add_pd(z101, z102);
        const __m256d z131 = _mm256_permute2f128_pd(z94, z104, 0x20);
        const __m256d z110 = _mm256_add_pd(z39, z107);
        const __m256d z127 = _mm256_permute2f128_pd(z100, z110, 0x20);
        const __m256d z113 = _mm256_sub_pd(z111, z112);
        const __m256d z137 = _mm256_permute2f128_pd(z103, z113, 0x20);
        const __m256d z114 = _mm256_add_pd(z111, z112);
        const __m256d z120 = _mm256_add_pd(z34, z117);
        const __m256d z129 = _mm256_permute2f128_pd(z120, z84, 0x20);
        const __m256d z124 = _mm256_add_pd(z121, z122);
        const __m256d z133 = _mm256_permute2f128_pd(z114, z124, 0x20);
        _mm256_storeu_pd(&zout[2*((size_t)k*OGs + 0)], z125);
        _mm256_storeu_pd(&zout[2*((size_t)k*OGs + 2)], z127);
        _mm256_storeu_pd(&zout[2*((size_t)k*OGs + 4)], z129);
        _mm256_storeu_pd(&zout[2*((size_t)k*OGs + 6)], z131);
        _mm256_storeu_pd(&zout[2*((size_t)k*OGs + 8)], z133);
        _mm256_storeu_pd(&zout[2*((size_t)k*OGs + 10)], z135);
        _mm256_storeu_pd(&zout[2*((size_t)k*OGs + 12)], z137);
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 14)], _mm256_castpd256_pd128(z123));
        }
    }
}
