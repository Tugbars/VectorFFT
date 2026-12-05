/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix9_z_rowswap_bwd_avx2 - a 9-point backward DFT of each row of a batch.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   Each of `count` rows is one whole transform of 9 adjacent points: row k starts at zin +
 *   2*k*Gs. Its output goes to the row that starts at zout + 2*k*OGs. Natural order in and out.
 *   No twiddle table: tw_re and tw_im are not used, and neither are Ls and OLs. zout may be zin.
 *   The backward DFT is not normalized.
 *   A lane is a row: the main loop takes 2 rows for each iteration. The vectors of a row are
 *   loaded whole, and the 2 loads of one position are transposed in the registers into 2 legs,
 *   with one exchange of 128-bit halves for each vector. The transform of 9 points then runs
 *   across the registers, all lanes alike. The outputs are transposed back, and stored as whole
 *   vectors of a row.
 *   The last point of a row, which fills no whole vector, is loaded and stored in halves, one row
 *   to a lane.
 *   The rows that the main loop leaves run one at a time.
 *
 * Figures, one iteration of the main loop: 2 rows
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             52: 21 add/sub, 4 mul, 26 fused multiply-add, 1 sign flip
 *   shuffles               28
 *   loads / stores         9 / 9
 *   values alive at once   16 at most, in the order written
 *   stack, GCC 16.2 -O3    67 stores, 93 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 9 --cil-rowswap --cil-bwd --isa avx2 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m256d _M_RE = { -0.0, 0.0, -0.0, 0.0 };  /* negate re lanes: x*(+i) */
static const __m256d _ZW0_c = { 0.64278760968653925, 0.64278760968653925, 0.64278760968653925, 0.64278760968653925 };
static const __m256d _ZW0_s = { -0, 0, -0, 0 };
static const __m256d _ZW1_c = { 0.98480775301220802, 0.98480775301220802, 0.98480775301220802, 0.98480775301220802 };
static const __m256d _ZW1_s = { -0, 0, -0, 0 };
static const __m256d _ZW2_c = { 0.34202014332566888, 0.34202014332566888, 0.34202014332566888, 0.34202014332566888 };
static const __m256d _ZW2_s = { -0, 0, -0, 0 };
static const __m256d _ZW3_c = { 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871 };
static const __m256d _ZW3_s = { -0, 0, -0, 0 };
static const __m256d _ZW4_c = { 1, 1, 1, 1 };
static const __m256d _ZW4_s = { -0.98480775301220802, 0.98480775301220802, -0.98480775301220802, 0.98480775301220802 };
static const __m256d _ZW5_c = { 1, 1, 1, 1 };
static const __m256d _ZW5_s = { -0.34202014332566888, 0.34202014332566888, -0.34202014332566888, 0.34202014332566888 };
static const __m256d _ZW6_c = { 1, 1, 1, 1 };
static const __m256d _ZW6_s = { -0.64278760968653958, 0.64278760968653958, -0.64278760968653958, 0.64278760968653958 };
static const __m256d _ZW7_c = { 1, 1, 1, 1 };
static const __m256d _ZW7_s = { -0.86602540378443837, 0.86602540378443837, -0.86602540378443837, 0.86602540378443837 };
static const __m256d _ZW8_c = { 1, 1, 1, 1 };
static const __m256d _ZW8_s = { -0.86602540378443871, 0.86602540378443871, -0.86602540378443871, 0.86602540378443871 };
static const __m256d _ZW9_c = { 1, 1, 1, 1 };
static const __m256d _ZW9_s = { -0.98480775301220813, 0.98480775301220813, -0.98480775301220813, 0.98480775301220813 };

__attribute__((target("avx2,fma")))
void radix9_z_rowswap_bwd_avx2(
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
        const __m256d z17 = _mm256_loadu2_m128d(&zin[2*((size_t)8*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)8*Ls + (size_t)k*Gs)]);
        const __m256d z4 = _mm256_permute2f128_pd(z1, z2, 0x31);
        const __m256d z3 = _mm256_permute2f128_pd(z1, z2, 0x20);
        const __m256d z7 = _mm256_permute2f128_pd(z5, z6, 0x20);
        const __m256d z8 = _mm256_permute2f128_pd(z5, z6, 0x31);
        const __m256d z11 = _mm256_permute2f128_pd(z9, z10, 0x20);
        const __m256d z12 = _mm256_permute2f128_pd(z9, z10, 0x31);
        const __m256d z28 = _mm256_sub_pd(z11, z12);
        const __m256d z21 = _mm256_add_pd(z11, z12);
        const __m256d z16 = _mm256_permute2f128_pd(z13, z14, 0x31);
        const __m256d z15 = _mm256_permute2f128_pd(z13, z14, 0x20);
        const __m256d z24 = _mm256_sub_pd(z7, z16);
        const __m256d z19 = _mm256_add_pd(z7, z16);
        const __m256d z26 = _mm256_sub_pd(z8, z15);
        const __m256d z20 = _mm256_add_pd(z8, z15);
        const __m256d z22 = _mm256_sub_pd(z4, z17);
        const __m256d z18 = _mm256_add_pd(z4, z17);
        const __m256d z23 = _mm256_xor_pd(_mm256_permute_pd(z22, 0x5), _M_RE);
        const __m256d z35 = _mm256_mul_pd(_ZW0_c, z23);
        const __m256d z45 = _mm256_mul_pd(_ZW1_c, z23);
        const __m256d z64 = _mm256_mul_pd(_ZW2_c, z23);
        const __m256d z34 = _mm256_fmadd_pd(_mm256_set1_pd(0.76604444311897801), z18, z3);
        const __m256d z44 = _mm256_fmadd_pd(_mm256_set1_pd(0.17364817766693041), z18, z3);
        const __m256d z54 = _mm256_fnmadd_pd(_mm256_set1_pd(0.49999999999999978), z18, z3);
        const __m256d z63 = _mm256_fnmadd_pd(_mm256_set1_pd(0.93969262078590832), z18, z3);
        const __m256d z55 = _mm256_mul_pd(_ZW3_c, z23);
        const __m256d z30 = _mm256_add_pd(z3, z18);
        const __m256d z37 = _mm256_fmadd_pd(_ZW4_s, _mm256_permute_pd(z24, 0x5), z35);
        const __m256d z47 = _mm256_fmadd_pd(_ZW5_s, _mm256_permute_pd(z24, 0x5), z45);
        const __m256d z66 = _mm256_fnmadd_pd(_ZW6_s, _mm256_permute_pd(z24, 0x5), z64);
        const __m256d z36 = _mm256_fmadd_pd(_mm256_set1_pd(0.17364817766693041), z19, z34);
        const __m256d z46 = _mm256_fnmadd_pd(_mm256_set1_pd(0.93969262078590832), z19, z44);
        const __m256d z56 = _mm256_fnmadd_pd(_mm256_set1_pd(0.50000000000000044), z19, z54);
        const __m256d z65 = _mm256_fmadd_pd(_mm256_set1_pd(0.76604444311897779), z19, z63);
        const __m256d z57 = _mm256_fnmadd_pd(_ZW7_s, _mm256_permute_pd(z24, 0x5), z55);
        const __m256d z31 = _mm256_add_pd(z30, z19);
        const __m256d z38 = _mm256_fnmadd_pd(_mm256_set1_pd(0.49999999999999978), z20, z36);
        const __m256d z39 = _mm256_fmadd_pd(_ZW8_s, _mm256_permute_pd(z26, 0x5), z37);
        const __m256d z48 = _mm256_fnmadd_pd(_mm256_set1_pd(0.50000000000000044), z20, z46);
        const __m256d z49 = _mm256_fnmadd_pd(_ZW7_s, _mm256_permute_pd(z26, 0x5), z47);
        const __m256d z58 = _mm256_add_pd(z56, z20);
        const __m256d z67 = _mm256_fnmadd_pd(_mm256_set1_pd(0.49999999999999978), z20, z65);
        const __m256d z68 = _mm256_fmadd_pd(_ZW8_s, _mm256_permute_pd(z26, 0x5), z66);
        const __m256d z32 = _mm256_add_pd(z31, z20);
        const __m256d z40 = _mm256_fnmadd_pd(_mm256_set1_pd(0.93969262078590832), z21, z38);
        const __m256d z41 = _mm256_fmadd_pd(_ZW5_s, _mm256_permute_pd(z28, 0x5), z39);
        const __m256d z42 = _mm256_sub_pd(z40, z41);
        const __m256d z50 = _mm256_fmadd_pd(_mm256_set1_pd(0.76604444311897779), z21, z48);
        const __m256d z51 = _mm256_fnmadd_pd(_ZW6_s, _mm256_permute_pd(z28, 0x5), z49);
        const __m256d z59 = _mm256_fnmadd_pd(_mm256_set1_pd(0.49999999999999978), z21, z58);
        const __m256d z60 = _mm256_fmadd_pd(_ZW8_s, _mm256_permute_pd(z28, 0x5), z57);
        const __m256d z69 = _mm256_fmadd_pd(_mm256_set1_pd(0.17364817766692997), z21, z67);
        const __m256d z70 = _mm256_fnmadd_pd(_ZW9_s, _mm256_permute_pd(z28, 0x5), z68);
        const __m256d z33 = _mm256_add_pd(z32, z21);
        const __m256d z43 = _mm256_add_pd(z40, z41);
        const __m256d z73 = _mm256_permute2f128_pd(z33, z43, 0x20);
        const __m256d z74 = _mm256_permute2f128_pd(z33, z43, 0x31);
        const __m256d z52 = _mm256_sub_pd(z50, z51);
        const __m256d z53 = _mm256_add_pd(z50, z51);
        const __m256d z61 = _mm256_sub_pd(z59, z60);
        const __m256d z79 = _mm256_permute2f128_pd(z61, z52, 0x20);
        const __m256d z80 = _mm256_permute2f128_pd(z61, z52, 0x31);
        const __m256d z62 = _mm256_add_pd(z59, z60);
        const __m256d z75 = _mm256_permute2f128_pd(z53, z62, 0x20);
        const __m256d z76 = _mm256_permute2f128_pd(z53, z62, 0x31);
        const __m256d z71 = _mm256_sub_pd(z69, z70);
        const __m256d z72 = _mm256_add_pd(z69, z70);
        const __m256d z77 = _mm256_permute2f128_pd(z72, z71, 0x20);
        const __m256d z78 = _mm256_permute2f128_pd(z72, z71, 0x31);
        _mm256_storeu_pd(&zout[2*((size_t)k*OGs + 0)], z73);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 1)*OGs + 0)], z74);
        _mm256_storeu_pd(&zout[2*((size_t)k*OGs + 2)], z75);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 1)*OGs + 2)], z76);
        _mm256_storeu_pd(&zout[2*((size_t)k*OGs + 4)], z77);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 1)*OGs + 4)], z78);
        _mm256_storeu_pd(&zout[2*((size_t)k*OGs + 6)], z79);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 1)*OGs + 6)], z80);
        _mm256_storeu2_m128d(&zout[2*((size_t)8*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)8*OLs + (size_t)k*OGs)], z42);
        }
    }
    for (; k < count; ++k) {  /* the leftover rows, one at a time */
        { /* one leftover row: lane 0 */
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)k*Gs + 0)]);
        const __m256d z4 = _mm256_loadu_pd(&zin[2*((size_t)k*Gs + 2)]);
        const __m256d z7 = _mm256_loadu_pd(&zin[2*((size_t)k*Gs + 4)]);
        const __m256d z10 = _mm256_loadu_pd(&zin[2*((size_t)k*Gs + 6)]);
        const __m256d z13 = _mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)k*Gs + 8)]));
        const __m256d z3 = _mm256_permute2f128_pd(z1, z1, 0x31);
        const __m256d z2 = _mm256_permute2f128_pd(z1, z1, 0x20);
        const __m256d z5 = _mm256_permute2f128_pd(z4, z4, 0x20);
        const __m256d z6 = _mm256_permute2f128_pd(z4, z4, 0x31);
        const __m256d z8 = _mm256_permute2f128_pd(z7, z7, 0x20);
        const __m256d z9 = _mm256_permute2f128_pd(z7, z7, 0x31);
        const __m256d z24 = _mm256_sub_pd(z8, z9);
        const __m256d z17 = _mm256_add_pd(z8, z9);
        const __m256d z12 = _mm256_permute2f128_pd(z10, z10, 0x31);
        const __m256d z11 = _mm256_permute2f128_pd(z10, z10, 0x20);
        const __m256d z20 = _mm256_sub_pd(z5, z12);
        const __m256d z15 = _mm256_add_pd(z5, z12);
        const __m256d z22 = _mm256_sub_pd(z6, z11);
        const __m256d z16 = _mm256_add_pd(z6, z11);
        const __m256d z18 = _mm256_sub_pd(z3, z13);
        const __m256d z14 = _mm256_add_pd(z3, z13);
        const __m256d z19 = _mm256_xor_pd(_mm256_permute_pd(z18, 0x5), _M_RE);
        const __m256d z31 = _mm256_mul_pd(_ZW0_c, z19);
        const __m256d z41 = _mm256_mul_pd(_ZW1_c, z19);
        const __m256d z60 = _mm256_mul_pd(_ZW2_c, z19);
        const __m256d z30 = _mm256_fmadd_pd(_mm256_set1_pd(0.76604444311897801), z14, z2);
        const __m256d z40 = _mm256_fmadd_pd(_mm256_set1_pd(0.17364817766693041), z14, z2);
        const __m256d z50 = _mm256_fnmadd_pd(_mm256_set1_pd(0.49999999999999978), z14, z2);
        const __m256d z59 = _mm256_fnmadd_pd(_mm256_set1_pd(0.93969262078590832), z14, z2);
        const __m256d z51 = _mm256_mul_pd(_ZW3_c, z19);
        const __m256d z26 = _mm256_add_pd(z2, z14);
        const __m256d z33 = _mm256_fmadd_pd(_ZW4_s, _mm256_permute_pd(z20, 0x5), z31);
        const __m256d z43 = _mm256_fmadd_pd(_ZW5_s, _mm256_permute_pd(z20, 0x5), z41);
        const __m256d z62 = _mm256_fnmadd_pd(_ZW6_s, _mm256_permute_pd(z20, 0x5), z60);
        const __m256d z32 = _mm256_fmadd_pd(_mm256_set1_pd(0.17364817766693041), z15, z30);
        const __m256d z42 = _mm256_fnmadd_pd(_mm256_set1_pd(0.93969262078590832), z15, z40);
        const __m256d z52 = _mm256_fnmadd_pd(_mm256_set1_pd(0.50000000000000044), z15, z50);
        const __m256d z61 = _mm256_fmadd_pd(_mm256_set1_pd(0.76604444311897779), z15, z59);
        const __m256d z53 = _mm256_fnmadd_pd(_ZW7_s, _mm256_permute_pd(z20, 0x5), z51);
        const __m256d z27 = _mm256_add_pd(z26, z15);
        const __m256d z34 = _mm256_fnmadd_pd(_mm256_set1_pd(0.49999999999999978), z16, z32);
        const __m256d z35 = _mm256_fmadd_pd(_ZW8_s, _mm256_permute_pd(z22, 0x5), z33);
        const __m256d z44 = _mm256_fnmadd_pd(_mm256_set1_pd(0.50000000000000044), z16, z42);
        const __m256d z45 = _mm256_fnmadd_pd(_ZW7_s, _mm256_permute_pd(z22, 0x5), z43);
        const __m256d z54 = _mm256_add_pd(z52, z16);
        const __m256d z63 = _mm256_fnmadd_pd(_mm256_set1_pd(0.49999999999999978), z16, z61);
        const __m256d z64 = _mm256_fmadd_pd(_ZW8_s, _mm256_permute_pd(z22, 0x5), z62);
        const __m256d z28 = _mm256_add_pd(z27, z16);
        const __m256d z36 = _mm256_fnmadd_pd(_mm256_set1_pd(0.93969262078590832), z17, z34);
        const __m256d z37 = _mm256_fmadd_pd(_ZW5_s, _mm256_permute_pd(z24, 0x5), z35);
        const __m256d z38 = _mm256_sub_pd(z36, z37);
        const __m256d z46 = _mm256_fmadd_pd(_mm256_set1_pd(0.76604444311897779), z17, z44);
        const __m256d z47 = _mm256_fnmadd_pd(_ZW6_s, _mm256_permute_pd(z24, 0x5), z45);
        const __m256d z55 = _mm256_fnmadd_pd(_mm256_set1_pd(0.49999999999999978), z17, z54);
        const __m256d z56 = _mm256_fmadd_pd(_ZW8_s, _mm256_permute_pd(z24, 0x5), z53);
        const __m256d z65 = _mm256_fmadd_pd(_mm256_set1_pd(0.17364817766692997), z17, z63);
        const __m256d z66 = _mm256_fnmadd_pd(_ZW9_s, _mm256_permute_pd(z24, 0x5), z64);
        const __m256d z29 = _mm256_add_pd(z28, z17);
        const __m256d z39 = _mm256_add_pd(z36, z37);
        const __m256d z69 = _mm256_permute2f128_pd(z29, z39, 0x20);
        const __m256d z48 = _mm256_sub_pd(z46, z47);
        const __m256d z49 = _mm256_add_pd(z46, z47);
        const __m256d z57 = _mm256_sub_pd(z55, z56);
        const __m256d z75 = _mm256_permute2f128_pd(z57, z48, 0x20);
        const __m256d z58 = _mm256_add_pd(z55, z56);
        const __m256d z71 = _mm256_permute2f128_pd(z49, z58, 0x20);
        const __m256d z67 = _mm256_sub_pd(z65, z66);
        const __m256d z68 = _mm256_add_pd(z65, z66);
        const __m256d z73 = _mm256_permute2f128_pd(z68, z67, 0x20);
        _mm256_storeu_pd(&zout[2*((size_t)k*OGs + 0)], z69);
        _mm256_storeu_pd(&zout[2*((size_t)k*OGs + 2)], z71);
        _mm256_storeu_pd(&zout[2*((size_t)k*OGs + 4)], z73);
        _mm256_storeu_pd(&zout[2*((size_t)k*OGs + 6)], z75);
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 8)], _mm256_castpd256_pd128(z38));
        }
    }
}
