/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix11_z_rowswap_bwd_avx2 - an 11-point backward DFT of each row of a batch.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   Each of `count` rows is one whole transform of 11 adjacent points: row k starts at zin +
 *   2*k*Gs. Its output goes to the row that starts at zout + 2*k*OGs. Natural order in and out.
 *   No twiddle table: tw_re and tw_im are not used, and neither are Ls and OLs. zout may be zin.
 *   The backward DFT is not normalized.
 *   A lane is a row: the main loop takes 2 rows for each iteration. The vectors of a row are
 *   loaded whole, and the 2 loads of one position are transposed in the registers into 2 legs,
 *   with one exchange of 128-bit halves for each vector. The transform of 11 points then runs
 *   across the registers, all lanes alike. The outputs are transposed back, and stored as whole
 *   vectors of a row.
 *   The last point of a row, which fills no whole vector, is loaded and stored in halves, one row
 *   to a lane.
 *   The rows that the main loop leaves run one at a time.
 *
 * Figures, one iteration of the main loop: 2 rows
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             76: 25 add/sub, 5 mul, 45 fused multiply-add, 1 sign flip
 *   shuffles               41
 *   loads / stores         11 / 11
 *   values alive at once   20 at most, in the order written
 *   stack, GCC 16.2 -O3    38 stores, 51 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 11 --cil-rowswap --cil-bwd --isa avx2 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m256d _M_RE = { -0.0, 0.0, -0.0, 0.0 };  /* negate re lanes: x*(+i) */
static const __m256d _ZW0_c = { 0.54064081745559756, 0.54064081745559756, 0.54064081745559756, 0.54064081745559756 };
static const __m256d _ZW0_s = { -0, 0, -0, 0 };
static const __m256d _ZW1_c = { 0.90963199535451833, 0.90963199535451833, 0.90963199535451833, 0.90963199535451833 };
static const __m256d _ZW1_s = { -0, 0, -0, 0 };
static const __m256d _ZW10_c = { 1, 1, 1, 1 };
static const __m256d _ZW10_s = { -0.9898214418809328, 0.9898214418809328, -0.9898214418809328, 0.9898214418809328 };
static const __m256d _ZW11_c = { 1, 1, 1, 1 };
static const __m256d _ZW11_s = { -0.90963199535451855, 0.90963199535451855, -0.90963199535451855, 0.90963199535451855 };
static const __m256d _ZW12_c = { 1, 1, 1, 1 };
static const __m256d _ZW12_s = { -0.54064081745559756, 0.54064081745559756, -0.54064081745559756, 0.54064081745559756 };
static const __m256d _ZW13_c = { 1, 1, 1, 1 };
static const __m256d _ZW13_s = { -0.28173255684142967, 0.28173255684142967, -0.28173255684142967, 0.28173255684142967 };
static const __m256d _ZW2_c = { 0.9898214418809328, 0.9898214418809328, 0.9898214418809328, 0.9898214418809328 };
static const __m256d _ZW2_s = { -0, 0, -0, 0 };
static const __m256d _ZW3_c = { 0.75574957435425827, 0.75574957435425827, 0.75574957435425827, 0.75574957435425827 };
static const __m256d _ZW3_s = { -0, 0, -0, 0 };
static const __m256d _ZW4_c = { 0.28173255684142967, 0.28173255684142967, 0.28173255684142967, 0.28173255684142967 };
static const __m256d _ZW4_s = { -0, 0, -0, 0 };
static const __m256d _ZW5_c = { 1, 1, 1, 1 };
static const __m256d _ZW5_s = { -0.90963199535451833, 0.90963199535451833, -0.90963199535451833, 0.90963199535451833 };
static const __m256d _ZW6_c = { 1, 1, 1, 1 };
static const __m256d _ZW6_s = { -0.75574957435425827, 0.75574957435425827, -0.75574957435425827, 0.75574957435425827 };
static const __m256d _ZW7_c = { 1, 1, 1, 1 };
static const __m256d _ZW7_s = { -0.28173255684142939, 0.28173255684142939, -0.28173255684142939, 0.28173255684142939 };
static const __m256d _ZW8_c = { 1, 1, 1, 1 };
static const __m256d _ZW8_s = { -0.98982144188093268, 0.98982144188093268, -0.98982144188093268, 0.98982144188093268 };
static const __m256d _ZW9_c = { 1, 1, 1, 1 };
static const __m256d _ZW9_s = { -0.54064081745559744, 0.54064081745559744, -0.54064081745559744, 0.54064081745559744 };

__attribute__((target("avx2,fma")))
void radix11_z_rowswap_bwd_avx2(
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
        const __m256d z21 = _mm256_loadu2_m128d(&zin[2*((size_t)10*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)10*Ls + (size_t)k*Gs)]);
        const __m256d z4 = _mm256_permute2f128_pd(z1, z2, 0x31);
        const __m256d z3 = _mm256_permute2f128_pd(z1, z2, 0x20);
        const __m256d z7 = _mm256_permute2f128_pd(z5, z6, 0x20);
        const __m256d z8 = _mm256_permute2f128_pd(z5, z6, 0x31);
        const __m256d z11 = _mm256_permute2f128_pd(z9, z10, 0x20);
        const __m256d z12 = _mm256_permute2f128_pd(z9, z10, 0x31);
        const __m256d z16 = _mm256_permute2f128_pd(z13, z14, 0x31);
        const __m256d z15 = _mm256_permute2f128_pd(z13, z14, 0x20);
        const __m256d z33 = _mm256_sub_pd(z11, z16);
        const __m256d z25 = _mm256_add_pd(z11, z16);
        const __m256d z35 = _mm256_sub_pd(z12, z15);
        const __m256d z26 = _mm256_add_pd(z12, z15);
        const __m256d z20 = _mm256_permute2f128_pd(z17, z18, 0x31);
        const __m256d z19 = _mm256_permute2f128_pd(z17, z18, 0x20);
        const __m256d z29 = _mm256_sub_pd(z7, z20);
        const __m256d z23 = _mm256_add_pd(z7, z20);
        const __m256d z31 = _mm256_sub_pd(z8, z19);
        const __m256d z24 = _mm256_add_pd(z8, z19);
        const __m256d z27 = _mm256_sub_pd(z4, z21);
        const __m256d z22 = _mm256_add_pd(z4, z21);
        const __m256d z28 = _mm256_xor_pd(_mm256_permute_pd(z27, 0x5), _M_RE);
        const __m256d z43 = _mm256_mul_pd(_ZW0_c, z28);
        const __m256d z55 = _mm256_mul_pd(_ZW1_c, z28);
        const __m256d z67 = _mm256_mul_pd(_ZW2_c, z28);
        const __m256d z79 = _mm256_mul_pd(_ZW3_c, z28);
        const __m256d z91 = _mm256_mul_pd(_ZW4_c, z28);
        const __m256d z42 = _mm256_fmadd_pd(_mm256_set1_pd(0.84125353283118121), z22, z3);
        const __m256d z54 = _mm256_fmadd_pd(_mm256_set1_pd(0.41541501300188644), z22, z3);
        const __m256d z66 = _mm256_fnmadd_pd(_mm256_set1_pd(0.142314838273285), z22, z3);
        const __m256d z78 = _mm256_fnmadd_pd(_mm256_set1_pd(0.65486073394528499), z22, z3);
        const __m256d z90 = _mm256_fnmadd_pd(_mm256_set1_pd(0.95949297361449737), z22, z3);
        const __m256d z37 = _mm256_add_pd(z3, z22);
        const __m256d z45 = _mm256_fmadd_pd(_ZW5_s, _mm256_permute_pd(z29, 0x5), z43);
        const __m256d z57 = _mm256_fmadd_pd(_ZW6_s, _mm256_permute_pd(z29, 0x5), z55);
        const __m256d z69 = _mm256_fnmadd_pd(_ZW7_s, _mm256_permute_pd(z29, 0x5), z67);
        const __m256d z81 = _mm256_fnmadd_pd(_ZW8_s, _mm256_permute_pd(z29, 0x5), z79);
        const __m256d z93 = _mm256_fnmadd_pd(_ZW9_s, _mm256_permute_pd(z29, 0x5), z91);
        const __m256d z44 = _mm256_fmadd_pd(_mm256_set1_pd(0.41541501300188644), z23, z42);
        const __m256d z56 = _mm256_fnmadd_pd(_mm256_set1_pd(0.65486073394528499), z23, z54);
        const __m256d z68 = _mm256_fnmadd_pd(_mm256_set1_pd(0.95949297361449748), z23, z66);
        const __m256d z80 = _mm256_fnmadd_pd(_mm256_set1_pd(0.14231483827328523), z23, z78);
        const __m256d z92 = _mm256_fmadd_pd(_mm256_set1_pd(0.84125353283118121), z23, z90);
        const __m256d z38 = _mm256_add_pd(z37, z23);
        const __m256d z46 = _mm256_fnmadd_pd(_mm256_set1_pd(0.142314838273285), z24, z44);
        const __m256d z47 = _mm256_fmadd_pd(_ZW10_s, _mm256_permute_pd(z31, 0x5), z45);
        const __m256d z58 = _mm256_fnmadd_pd(_mm256_set1_pd(0.95949297361449748), z24, z56);
        const __m256d z59 = _mm256_fnmadd_pd(_ZW7_s, _mm256_permute_pd(z31, 0x5), z57);
        const __m256d z70 = _mm256_fmadd_pd(_mm256_set1_pd(0.41541501300188605), z24, z68);
        const __m256d z71 = _mm256_fnmadd_pd(_ZW11_s, _mm256_permute_pd(z31, 0x5), z69);
        const __m256d z82 = _mm256_fmadd_pd(_mm256_set1_pd(0.84125353283118121), z24, z80);
        const __m256d z83 = _mm256_fmadd_pd(_ZW12_s, _mm256_permute_pd(z31, 0x5), z81);
        const __m256d z94 = _mm256_fnmadd_pd(_mm256_set1_pd(0.65486073394528499), z24, z92);
        const __m256d z95 = _mm256_fmadd_pd(_ZW6_s, _mm256_permute_pd(z31, 0x5), z93);
        const __m256d z39 = _mm256_add_pd(z38, z24);
        const __m256d z48 = _mm256_fnmadd_pd(_mm256_set1_pd(0.65486073394528499), z25, z46);
        const __m256d z49 = _mm256_fmadd_pd(_ZW6_s, _mm256_permute_pd(z33, 0x5), z47);
        const __m256d z60 = _mm256_fnmadd_pd(_mm256_set1_pd(0.14231483827328523), z25, z58);
        const __m256d z61 = _mm256_fnmadd_pd(_ZW8_s, _mm256_permute_pd(z33, 0x5), z59);
        const __m256d z72 = _mm256_fmadd_pd(_mm256_set1_pd(0.84125353283118121), z25, z70);
        const __m256d z73 = _mm256_fmadd_pd(_ZW12_s, _mm256_permute_pd(z33, 0x5), z71);
        const __m256d z84 = _mm256_fnmadd_pd(_mm256_set1_pd(0.95949297361449737), z25, z82);
        const __m256d z85 = _mm256_fmadd_pd(_ZW13_s, _mm256_permute_pd(z33, 0x5), z83);
        const __m256d z96 = _mm256_fmadd_pd(_mm256_set1_pd(0.41541501300188605), z25, z94);
        const __m256d z97 = _mm256_fnmadd_pd(_ZW11_s, _mm256_permute_pd(z33, 0x5), z95);
        const __m256d z40 = _mm256_add_pd(z39, z25);
        const __m256d z50 = _mm256_fnmadd_pd(_mm256_set1_pd(0.95949297361449737), z26, z48);
        const __m256d z51 = _mm256_fmadd_pd(_ZW13_s, _mm256_permute_pd(z35, 0x5), z49);
        const __m256d z52 = _mm256_sub_pd(z50, z51);
        const __m256d z62 = _mm256_fmadd_pd(_mm256_set1_pd(0.84125353283118121), z26, z60);
        const __m256d z63 = _mm256_fnmadd_pd(_ZW9_s, _mm256_permute_pd(z35, 0x5), z61);
        const __m256d z74 = _mm256_fnmadd_pd(_mm256_set1_pd(0.65486073394528499), z26, z72);
        const __m256d z75 = _mm256_fmadd_pd(_ZW6_s, _mm256_permute_pd(z35, 0x5), z73);
        const __m256d z86 = _mm256_fmadd_pd(_mm256_set1_pd(0.41541501300188605), z26, z84);
        const __m256d z87 = _mm256_fnmadd_pd(_ZW11_s, _mm256_permute_pd(z35, 0x5), z85);
        const __m256d z98 = _mm256_fnmadd_pd(_mm256_set1_pd(0.142314838273285), z26, z96);
        const __m256d z99 = _mm256_fmadd_pd(_ZW10_s, _mm256_permute_pd(z35, 0x5), z97);
        const __m256d z41 = _mm256_add_pd(z40, z26);
        const __m256d z53 = _mm256_add_pd(z50, z51);
        const __m256d z102 = _mm256_permute2f128_pd(z41, z53, 0x20);
        const __m256d z103 = _mm256_permute2f128_pd(z41, z53, 0x31);
        const __m256d z64 = _mm256_sub_pd(z62, z63);
        const __m256d z65 = _mm256_add_pd(z62, z63);
        const __m256d z76 = _mm256_sub_pd(z74, z75);
        const __m256d z110 = _mm256_permute2f128_pd(z76, z64, 0x20);
        const __m256d z111 = _mm256_permute2f128_pd(z76, z64, 0x31);
        const __m256d z77 = _mm256_add_pd(z74, z75);
        const __m256d z104 = _mm256_permute2f128_pd(z65, z77, 0x20);
        const __m256d z105 = _mm256_permute2f128_pd(z65, z77, 0x31);
        const __m256d z88 = _mm256_sub_pd(z86, z87);
        const __m256d z89 = _mm256_add_pd(z86, z87);
        const __m256d z100 = _mm256_sub_pd(z98, z99);
        const __m256d z108 = _mm256_permute2f128_pd(z100, z88, 0x20);
        const __m256d z109 = _mm256_permute2f128_pd(z100, z88, 0x31);
        const __m256d z101 = _mm256_add_pd(z98, z99);
        const __m256d z106 = _mm256_permute2f128_pd(z89, z101, 0x20);
        const __m256d z107 = _mm256_permute2f128_pd(z89, z101, 0x31);
        _mm256_storeu_pd(&zout[2*((size_t)k*OGs + 0)], z102);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 1)*OGs + 0)], z103);
        _mm256_storeu_pd(&zout[2*((size_t)k*OGs + 2)], z104);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 1)*OGs + 2)], z105);
        _mm256_storeu_pd(&zout[2*((size_t)k*OGs + 4)], z106);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 1)*OGs + 4)], z107);
        _mm256_storeu_pd(&zout[2*((size_t)k*OGs + 6)], z108);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 1)*OGs + 6)], z109);
        _mm256_storeu_pd(&zout[2*((size_t)k*OGs + 8)], z110);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 1)*OGs + 8)], z111);
        _mm256_storeu2_m128d(&zout[2*((size_t)10*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)10*OLs + (size_t)k*OGs)], z52);
        }
    }
    for (; k < count; ++k) {  /* the leftover rows, one at a time */
        { /* one leftover row: lane 0 */
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)k*Gs + 0)]);
        const __m256d z4 = _mm256_loadu_pd(&zin[2*((size_t)k*Gs + 2)]);
        const __m256d z7 = _mm256_loadu_pd(&zin[2*((size_t)k*Gs + 4)]);
        const __m256d z10 = _mm256_loadu_pd(&zin[2*((size_t)k*Gs + 6)]);
        const __m256d z13 = _mm256_loadu_pd(&zin[2*((size_t)k*Gs + 8)]);
        const __m256d z16 = _mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)k*Gs + 10)]));
        const __m256d z3 = _mm256_permute2f128_pd(z1, z1, 0x31);
        const __m256d z2 = _mm256_permute2f128_pd(z1, z1, 0x20);
        const __m256d z5 = _mm256_permute2f128_pd(z4, z4, 0x20);
        const __m256d z6 = _mm256_permute2f128_pd(z4, z4, 0x31);
        const __m256d z8 = _mm256_permute2f128_pd(z7, z7, 0x20);
        const __m256d z9 = _mm256_permute2f128_pd(z7, z7, 0x31);
        const __m256d z12 = _mm256_permute2f128_pd(z10, z10, 0x31);
        const __m256d z11 = _mm256_permute2f128_pd(z10, z10, 0x20);
        const __m256d z28 = _mm256_sub_pd(z8, z12);
        const __m256d z20 = _mm256_add_pd(z8, z12);
        const __m256d z30 = _mm256_sub_pd(z9, z11);
        const __m256d z21 = _mm256_add_pd(z9, z11);
        const __m256d z15 = _mm256_permute2f128_pd(z13, z13, 0x31);
        const __m256d z14 = _mm256_permute2f128_pd(z13, z13, 0x20);
        const __m256d z24 = _mm256_sub_pd(z5, z15);
        const __m256d z18 = _mm256_add_pd(z5, z15);
        const __m256d z26 = _mm256_sub_pd(z6, z14);
        const __m256d z19 = _mm256_add_pd(z6, z14);
        const __m256d z22 = _mm256_sub_pd(z3, z16);
        const __m256d z17 = _mm256_add_pd(z3, z16);
        const __m256d z23 = _mm256_xor_pd(_mm256_permute_pd(z22, 0x5), _M_RE);
        const __m256d z38 = _mm256_mul_pd(_ZW0_c, z23);
        const __m256d z50 = _mm256_mul_pd(_ZW1_c, z23);
        const __m256d z62 = _mm256_mul_pd(_ZW2_c, z23);
        const __m256d z74 = _mm256_mul_pd(_ZW3_c, z23);
        const __m256d z86 = _mm256_mul_pd(_ZW4_c, z23);
        const __m256d z37 = _mm256_fmadd_pd(_mm256_set1_pd(0.84125353283118121), z17, z2);
        const __m256d z49 = _mm256_fmadd_pd(_mm256_set1_pd(0.41541501300188644), z17, z2);
        const __m256d z61 = _mm256_fnmadd_pd(_mm256_set1_pd(0.142314838273285), z17, z2);
        const __m256d z73 = _mm256_fnmadd_pd(_mm256_set1_pd(0.65486073394528499), z17, z2);
        const __m256d z85 = _mm256_fnmadd_pd(_mm256_set1_pd(0.95949297361449737), z17, z2);
        const __m256d z32 = _mm256_add_pd(z2, z17);
        const __m256d z40 = _mm256_fmadd_pd(_ZW5_s, _mm256_permute_pd(z24, 0x5), z38);
        const __m256d z52 = _mm256_fmadd_pd(_ZW6_s, _mm256_permute_pd(z24, 0x5), z50);
        const __m256d z64 = _mm256_fnmadd_pd(_ZW7_s, _mm256_permute_pd(z24, 0x5), z62);
        const __m256d z76 = _mm256_fnmadd_pd(_ZW8_s, _mm256_permute_pd(z24, 0x5), z74);
        const __m256d z88 = _mm256_fnmadd_pd(_ZW9_s, _mm256_permute_pd(z24, 0x5), z86);
        const __m256d z39 = _mm256_fmadd_pd(_mm256_set1_pd(0.41541501300188644), z18, z37);
        const __m256d z51 = _mm256_fnmadd_pd(_mm256_set1_pd(0.65486073394528499), z18, z49);
        const __m256d z63 = _mm256_fnmadd_pd(_mm256_set1_pd(0.95949297361449748), z18, z61);
        const __m256d z75 = _mm256_fnmadd_pd(_mm256_set1_pd(0.14231483827328523), z18, z73);
        const __m256d z87 = _mm256_fmadd_pd(_mm256_set1_pd(0.84125353283118121), z18, z85);
        const __m256d z33 = _mm256_add_pd(z32, z18);
        const __m256d z41 = _mm256_fnmadd_pd(_mm256_set1_pd(0.142314838273285), z19, z39);
        const __m256d z42 = _mm256_fmadd_pd(_ZW10_s, _mm256_permute_pd(z26, 0x5), z40);
        const __m256d z53 = _mm256_fnmadd_pd(_mm256_set1_pd(0.95949297361449748), z19, z51);
        const __m256d z54 = _mm256_fnmadd_pd(_ZW7_s, _mm256_permute_pd(z26, 0x5), z52);
        const __m256d z65 = _mm256_fmadd_pd(_mm256_set1_pd(0.41541501300188605), z19, z63);
        const __m256d z66 = _mm256_fnmadd_pd(_ZW11_s, _mm256_permute_pd(z26, 0x5), z64);
        const __m256d z77 = _mm256_fmadd_pd(_mm256_set1_pd(0.84125353283118121), z19, z75);
        const __m256d z78 = _mm256_fmadd_pd(_ZW12_s, _mm256_permute_pd(z26, 0x5), z76);
        const __m256d z89 = _mm256_fnmadd_pd(_mm256_set1_pd(0.65486073394528499), z19, z87);
        const __m256d z90 = _mm256_fmadd_pd(_ZW6_s, _mm256_permute_pd(z26, 0x5), z88);
        const __m256d z34 = _mm256_add_pd(z33, z19);
        const __m256d z43 = _mm256_fnmadd_pd(_mm256_set1_pd(0.65486073394528499), z20, z41);
        const __m256d z44 = _mm256_fmadd_pd(_ZW6_s, _mm256_permute_pd(z28, 0x5), z42);
        const __m256d z55 = _mm256_fnmadd_pd(_mm256_set1_pd(0.14231483827328523), z20, z53);
        const __m256d z56 = _mm256_fnmadd_pd(_ZW8_s, _mm256_permute_pd(z28, 0x5), z54);
        const __m256d z67 = _mm256_fmadd_pd(_mm256_set1_pd(0.84125353283118121), z20, z65);
        const __m256d z68 = _mm256_fmadd_pd(_ZW12_s, _mm256_permute_pd(z28, 0x5), z66);
        const __m256d z79 = _mm256_fnmadd_pd(_mm256_set1_pd(0.95949297361449737), z20, z77);
        const __m256d z80 = _mm256_fmadd_pd(_ZW13_s, _mm256_permute_pd(z28, 0x5), z78);
        const __m256d z91 = _mm256_fmadd_pd(_mm256_set1_pd(0.41541501300188605), z20, z89);
        const __m256d z92 = _mm256_fnmadd_pd(_ZW11_s, _mm256_permute_pd(z28, 0x5), z90);
        const __m256d z35 = _mm256_add_pd(z34, z20);
        const __m256d z45 = _mm256_fnmadd_pd(_mm256_set1_pd(0.95949297361449737), z21, z43);
        const __m256d z46 = _mm256_fmadd_pd(_ZW13_s, _mm256_permute_pd(z30, 0x5), z44);
        const __m256d z47 = _mm256_sub_pd(z45, z46);
        const __m256d z57 = _mm256_fmadd_pd(_mm256_set1_pd(0.84125353283118121), z21, z55);
        const __m256d z58 = _mm256_fnmadd_pd(_ZW9_s, _mm256_permute_pd(z30, 0x5), z56);
        const __m256d z69 = _mm256_fnmadd_pd(_mm256_set1_pd(0.65486073394528499), z21, z67);
        const __m256d z70 = _mm256_fmadd_pd(_ZW6_s, _mm256_permute_pd(z30, 0x5), z68);
        const __m256d z81 = _mm256_fmadd_pd(_mm256_set1_pd(0.41541501300188605), z21, z79);
        const __m256d z82 = _mm256_fnmadd_pd(_ZW11_s, _mm256_permute_pd(z30, 0x5), z80);
        const __m256d z93 = _mm256_fnmadd_pd(_mm256_set1_pd(0.142314838273285), z21, z91);
        const __m256d z94 = _mm256_fmadd_pd(_ZW10_s, _mm256_permute_pd(z30, 0x5), z92);
        const __m256d z36 = _mm256_add_pd(z35, z21);
        const __m256d z48 = _mm256_add_pd(z45, z46);
        const __m256d z97 = _mm256_permute2f128_pd(z36, z48, 0x20);
        const __m256d z59 = _mm256_sub_pd(z57, z58);
        const __m256d z60 = _mm256_add_pd(z57, z58);
        const __m256d z71 = _mm256_sub_pd(z69, z70);
        const __m256d z105 = _mm256_permute2f128_pd(z71, z59, 0x20);
        const __m256d z72 = _mm256_add_pd(z69, z70);
        const __m256d z99 = _mm256_permute2f128_pd(z60, z72, 0x20);
        const __m256d z83 = _mm256_sub_pd(z81, z82);
        const __m256d z84 = _mm256_add_pd(z81, z82);
        const __m256d z95 = _mm256_sub_pd(z93, z94);
        const __m256d z103 = _mm256_permute2f128_pd(z95, z83, 0x20);
        const __m256d z96 = _mm256_add_pd(z93, z94);
        const __m256d z101 = _mm256_permute2f128_pd(z84, z96, 0x20);
        _mm256_storeu_pd(&zout[2*((size_t)k*OGs + 0)], z97);
        _mm256_storeu_pd(&zout[2*((size_t)k*OGs + 2)], z99);
        _mm256_storeu_pd(&zout[2*((size_t)k*OGs + 4)], z101);
        _mm256_storeu_pd(&zout[2*((size_t)k*OGs + 6)], z103);
        _mm256_storeu_pd(&zout[2*((size_t)k*OGs + 8)], z105);
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 10)], _mm256_castpd256_pd128(z47));
        }
    }
}
