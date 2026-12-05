/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix32_z_n1b216_bwd_avx2 - a 32-point backward DFT on interleaved complex data, without
 * twiddles.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns k: the backward DFT of the 32 values zin[2*(l*Ls + k)], l =
 *   0..31. Output p of column k goes to zout[2*(p*OLs + k)]. The backward DFT is not normalized.
 *   No twiddle table: tw_re and tw_im are not used. zout may be zin: an iteration loads all its
 *   inputs before it stores.
 *   Any count of at least 1. The main loop takes 2 columns for each iteration; what it leaves:
 *   one column at a time in 128-bit vectors.
 *   Blocked, 2 x 16: the kernel takes its transform in two passes inside itself. Pass 1 runs 2
 *   transforms of 16 points, each on the legs of one residue modulo 2, and parks their results in
 *   the array S[] on its stack; pass 2 runs the 16 transforms of 2 points across them, and
 *   stores. A pass holds at most 16 values, where a body of one pass holds 32 and the compiler
 *   moves the excess to and from the stack.
 *
 * Figures, one iteration of the main loop: 2 columns
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             221: 109 add/sub, 20 mul, 85 fused multiply-add, 7 sign flips
 *   shuffles               64
 *   loads / stores         64 / 64
 *   values alive at once   18 at most, in the order written
 *   stack, GCC 16.2 -O3    52 stores, 42 reads (whole function, widest registers, S[] included)
 *
 * Made by
 *   gen_radix.exe 32 --cil-n1 --cil-blocked --cil-split 2.16 --cil-form-tag --cil-bwd --isa avx2 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m256d _M_RE = { -0.0, 0.0, -0.0, 0.0 };  /* negate re lanes: x*(+i) */
static const __m128d _M_RE_n = { -0.0, 0.0 };  /* tail twin */
static const __m256d _ZW0_c = { 1, 1, 1, 1 };
static const __m256d _ZW0_s = { -1, 1, -1, 1 };
static const __m256d _ZW1_c = { 0.92387953251128674, 0.92387953251128674, 0.92387953251128674, 0.92387953251128674 };
static const __m256d _ZW1_s = { -0.38268343236508978, 0.38268343236508978, -0.38268343236508978, 0.38268343236508978 };
static const __m256d _ZW10_c = { -0.55557023301960196, -0.55557023301960196, -0.55557023301960196, -0.55557023301960196 };
static const __m256d _ZW10_s = { -0.83146961230254546, 0.83146961230254546, -0.83146961230254546, 0.83146961230254546 };
static const __m256d _ZW11_c = { -0.83146961230254535, -0.83146961230254535, -0.83146961230254535, -0.83146961230254535 };
static const __m256d _ZW11_s = { -0.55557023301960218, 0.55557023301960218, -0.55557023301960218, 0.55557023301960218 };
static const __m256d _ZW12_c = { -0.98078528040323043, -0.98078528040323043, -0.98078528040323043, -0.98078528040323043 };
static const __m256d _ZW12_s = { -0.19509032201612861, 0.19509032201612861, -0.19509032201612861, 0.19509032201612861 };
static const __m128d _ZW13_c = { 1, 1 };
static const __m128d _ZW13_s = { -1, 1 };
static const __m128d _ZW14_c = { 0.92387953251128674, 0.92387953251128674 };
static const __m128d _ZW14_s = { -0.38268343236508978, 0.38268343236508978 };
static const __m128d _ZW15_c = { 0.38268343236508984, 0.38268343236508984 };
static const __m128d _ZW15_s = { -0.92387953251128674, 0.92387953251128674 };
static const __m128d _ZW16_c = { -0.38268343236508973, -0.38268343236508973 };
static const __m128d _ZW16_s = { -0.92387953251128674, 0.92387953251128674 };
static const __m128d _ZW17_c = { -0.92387953251128674, -0.92387953251128674 };
static const __m128d _ZW17_s = { -0.38268343236508989, 0.38268343236508989 };
static const __m128d _ZW18_c = { 0.98078528040323043, 0.98078528040323043 };
static const __m128d _ZW18_s = { -0.19509032201612825, 0.19509032201612825 };
static const __m128d _ZW19_c = { 0.83146961230254524, 0.83146961230254524 };
static const __m128d _ZW19_s = { -0.55557023301960218, 0.55557023301960218 };
static const __m256d _ZW2_c = { 0.38268343236508984, 0.38268343236508984, 0.38268343236508984, 0.38268343236508984 };
static const __m256d _ZW2_s = { -0.92387953251128674, 0.92387953251128674, -0.92387953251128674, 0.92387953251128674 };
static const __m128d _ZW20_c = { 0.55557023301960229, 0.55557023301960229 };
static const __m128d _ZW20_s = { -0.83146961230254524, 0.83146961230254524 };
static const __m128d _ZW21_c = { 0.19509032201612833, 0.19509032201612833 };
static const __m128d _ZW21_s = { -0.98078528040323043, 0.98078528040323043 };
static const __m128d _ZW22_c = { -0.19509032201612819, -0.19509032201612819 };
static const __m128d _ZW22_s = { -0.98078528040323043, 0.98078528040323043 };
static const __m128d _ZW23_c = { -0.55557023301960196, -0.55557023301960196 };
static const __m128d _ZW23_s = { -0.83146961230254546, 0.83146961230254546 };
static const __m128d _ZW24_c = { -0.83146961230254535, -0.83146961230254535 };
static const __m128d _ZW24_s = { -0.55557023301960218, 0.55557023301960218 };
static const __m128d _ZW25_c = { -0.98078528040323043, -0.98078528040323043 };
static const __m128d _ZW25_s = { -0.19509032201612861, 0.19509032201612861 };
static const __m256d _ZW3_c = { -0.38268343236508973, -0.38268343236508973, -0.38268343236508973, -0.38268343236508973 };
static const __m256d _ZW3_s = { -0.92387953251128674, 0.92387953251128674, -0.92387953251128674, 0.92387953251128674 };
static const __m256d _ZW4_c = { -0.92387953251128674, -0.92387953251128674, -0.92387953251128674, -0.92387953251128674 };
static const __m256d _ZW4_s = { -0.38268343236508989, 0.38268343236508989, -0.38268343236508989, 0.38268343236508989 };
static const __m256d _ZW5_c = { 0.98078528040323043, 0.98078528040323043, 0.98078528040323043, 0.98078528040323043 };
static const __m256d _ZW5_s = { -0.19509032201612825, 0.19509032201612825, -0.19509032201612825, 0.19509032201612825 };
static const __m256d _ZW6_c = { 0.83146961230254524, 0.83146961230254524, 0.83146961230254524, 0.83146961230254524 };
static const __m256d _ZW6_s = { -0.55557023301960218, 0.55557023301960218, -0.55557023301960218, 0.55557023301960218 };
static const __m256d _ZW7_c = { 0.55557023301960229, 0.55557023301960229, 0.55557023301960229, 0.55557023301960229 };
static const __m256d _ZW7_s = { -0.83146961230254524, 0.83146961230254524, -0.83146961230254524, 0.83146961230254524 };
static const __m256d _ZW8_c = { 0.19509032201612833, 0.19509032201612833, 0.19509032201612833, 0.19509032201612833 };
static const __m256d _ZW8_s = { -0.98078528040323043, 0.98078528040323043, -0.98078528040323043, 0.98078528040323043 };
static const __m256d _ZW9_c = { -0.19509032201612819, -0.19509032201612819, -0.19509032201612819, -0.19509032201612819 };
static const __m256d _ZW9_s = { -0.98078528040323043, 0.98078528040323043, -0.98078528040323043, 0.98078528040323043 };

__attribute__((target("avx2,fma")))
void radix32_z_n1b216_bwd_avx2(
    const double *            zin,
    const double *            zin_unused,
    double       *            zout,
    double       *            zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im; (void)Gs; (void)OGs; (void)tw_re;
    double S[128];  /* half-DFT spill: function-scope, L1-hot across iterations */
    size_t k = 0;
    for (; k + 2 <= count; k += 2) {
        { /* PASS 1.0: legs {a*2+0} -> S[0..15] */
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m256d z2 = _mm256_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m256d z3 = _mm256_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m256d z4 = _mm256_loadu_pd(&zin[2*((size_t)8*Ls + k)]);
        const __m256d z5 = _mm256_loadu_pd(&zin[2*((size_t)10*Ls + k)]);
        const __m256d z6 = _mm256_loadu_pd(&zin[2*((size_t)12*Ls + k)]);
        const __m256d z7 = _mm256_loadu_pd(&zin[2*((size_t)14*Ls + k)]);
        const __m256d z8 = _mm256_loadu_pd(&zin[2*((size_t)16*Ls + k)]);
        const __m256d z9 = _mm256_loadu_pd(&zin[2*((size_t)18*Ls + k)]);
        const __m256d z10 = _mm256_loadu_pd(&zin[2*((size_t)20*Ls + k)]);
        const __m256d z11 = _mm256_loadu_pd(&zin[2*((size_t)22*Ls + k)]);
        const __m256d z12 = _mm256_loadu_pd(&zin[2*((size_t)24*Ls + k)]);
        const __m256d z13 = _mm256_loadu_pd(&zin[2*((size_t)26*Ls + k)]);
        const __m256d z14 = _mm256_loadu_pd(&zin[2*((size_t)28*Ls + k)]);
        const __m256d z15 = _mm256_loadu_pd(&zin[2*((size_t)30*Ls + k)]);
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
        _mm256_storeu_pd(&S[0], z79);
        _mm256_storeu_pd(&S[4], z82);
        _mm256_storeu_pd(&S[8], z86);
        _mm256_storeu_pd(&S[12], z89);
        _mm256_storeu_pd(&S[16], z92);
        _mm256_storeu_pd(&S[20], z95);
        _mm256_storeu_pd(&S[24], z99);
        _mm256_storeu_pd(&S[28], z102);
        _mm256_storeu_pd(&S[32], z78);
        _mm256_storeu_pd(&S[36], z81);
        _mm256_storeu_pd(&S[40], z85);
        _mm256_storeu_pd(&S[44], z88);
        _mm256_storeu_pd(&S[48], z91);
        _mm256_storeu_pd(&S[52], z94);
        _mm256_storeu_pd(&S[56], z98);
        _mm256_storeu_pd(&S[60], z101);
        }
        { /* PASS 1.1: legs {a*2+1} -> S[16..31] */
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m256d z2 = _mm256_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m256d z3 = _mm256_loadu_pd(&zin[2*((size_t)7*Ls + k)]);
        const __m256d z4 = _mm256_loadu_pd(&zin[2*((size_t)9*Ls + k)]);
        const __m256d z5 = _mm256_loadu_pd(&zin[2*((size_t)11*Ls + k)]);
        const __m256d z6 = _mm256_loadu_pd(&zin[2*((size_t)13*Ls + k)]);
        const __m256d z7 = _mm256_loadu_pd(&zin[2*((size_t)15*Ls + k)]);
        const __m256d z8 = _mm256_loadu_pd(&zin[2*((size_t)17*Ls + k)]);
        const __m256d z9 = _mm256_loadu_pd(&zin[2*((size_t)19*Ls + k)]);
        const __m256d z10 = _mm256_loadu_pd(&zin[2*((size_t)21*Ls + k)]);
        const __m256d z11 = _mm256_loadu_pd(&zin[2*((size_t)23*Ls + k)]);
        const __m256d z12 = _mm256_loadu_pd(&zin[2*((size_t)25*Ls + k)]);
        const __m256d z13 = _mm256_loadu_pd(&zin[2*((size_t)27*Ls + k)]);
        const __m256d z14 = _mm256_loadu_pd(&zin[2*((size_t)29*Ls + k)]);
        const __m256d z15 = _mm256_loadu_pd(&zin[2*((size_t)31*Ls + k)]);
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
        _mm256_storeu_pd(&S[64], z79);
        _mm256_storeu_pd(&S[68], z82);
        _mm256_storeu_pd(&S[72], z86);
        _mm256_storeu_pd(&S[76], z89);
        _mm256_storeu_pd(&S[80], z92);
        _mm256_storeu_pd(&S[84], z95);
        _mm256_storeu_pd(&S[88], z99);
        _mm256_storeu_pd(&S[92], z102);
        _mm256_storeu_pd(&S[96], z78);
        _mm256_storeu_pd(&S[100], z81);
        _mm256_storeu_pd(&S[104], z85);
        _mm256_storeu_pd(&S[108], z88);
        _mm256_storeu_pd(&S[112], z91);
        _mm256_storeu_pd(&S[116], z94);
        _mm256_storeu_pd(&S[120], z98);
        _mm256_storeu_pd(&S[124], z101);
        }
        { /* PASS 2.0: S[i*16+0] -> X[0 + 16*k2] */
        const __m256d z0 = _mm256_loadu_pd(&S[0]);
        const __m256d z1 = _mm256_loadu_pd(&S[64]);
        const __m256d z2 = _mm256_sub_pd(z0, z1);
        const __m256d z3 = _mm256_add_pd(z0, z1);
        _mm256_storeu_pd(&zout[2*((size_t)0*OLs + k)], z3);
        _mm256_storeu_pd(&zout[2*((size_t)16*OLs + k)], z2);
        }
        { /* PASS 2.1: S[i*16+1] -> X[1 + 16*k2] */
        const __m256d z0 = _mm256_loadu_pd(&S[4]);
        const __m256d z1 = _mm256_loadu_pd(&S[68]);
        const __m256d z2 = _mm256_fmadd_pd(_ZW5_c, z1, _mm256_mul_pd(_ZW5_s, _mm256_permute_pd(z1, 0x5)));
        const __m256d z3 = _mm256_sub_pd(z0, z2);
        const __m256d z4 = _mm256_add_pd(z0, z2);
        _mm256_storeu_pd(&zout[2*((size_t)1*OLs + k)], z4);
        _mm256_storeu_pd(&zout[2*((size_t)17*OLs + k)], z3);
        }
        { /* PASS 2.2: S[i*16+2] -> X[2 + 16*k2] */
        const __m256d z0 = _mm256_loadu_pd(&S[8]);
        const __m256d z1 = _mm256_loadu_pd(&S[72]);
        const __m256d z2 = _mm256_fmadd_pd(_ZW1_c, z1, _mm256_mul_pd(_ZW1_s, _mm256_permute_pd(z1, 0x5)));
        const __m256d z3 = _mm256_sub_pd(z0, z2);
        const __m256d z4 = _mm256_add_pd(z0, z2);
        _mm256_storeu_pd(&zout[2*((size_t)2*OLs + k)], z4);
        _mm256_storeu_pd(&zout[2*((size_t)18*OLs + k)], z3);
        }
        { /* PASS 2.3: S[i*16+3] -> X[3 + 16*k2] */
        const __m256d z0 = _mm256_loadu_pd(&S[12]);
        const __m256d z1 = _mm256_loadu_pd(&S[76]);
        const __m256d z2 = _mm256_fmadd_pd(_ZW6_c, z1, _mm256_mul_pd(_ZW6_s, _mm256_permute_pd(z1, 0x5)));
        const __m256d z3 = _mm256_sub_pd(z0, z2);
        const __m256d z4 = _mm256_add_pd(z0, z2);
        _mm256_storeu_pd(&zout[2*((size_t)3*OLs + k)], z4);
        _mm256_storeu_pd(&zout[2*((size_t)19*OLs + k)], z3);
        }
        { /* PASS 2.4: S[i*16+4] -> X[4 + 16*k2] */
        const __m256d z0 = _mm256_loadu_pd(&S[16]);
        const __m256d z1 = _mm256_loadu_pd(&S[80]);
        const __m256d z3 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z1, 0x5), z1);
        const __m256d z4 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z3, z0);
        const __m256d z5 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z3, z0);
        _mm256_storeu_pd(&zout[2*((size_t)4*OLs + k)], z5);
        _mm256_storeu_pd(&zout[2*((size_t)20*OLs + k)], z4);
        }
        { /* PASS 2.5: S[i*16+5] -> X[5 + 16*k2] */
        const __m256d z0 = _mm256_loadu_pd(&S[20]);
        const __m256d z1 = _mm256_loadu_pd(&S[84]);
        const __m256d z2 = _mm256_fmadd_pd(_ZW7_c, z1, _mm256_mul_pd(_ZW7_s, _mm256_permute_pd(z1, 0x5)));
        const __m256d z3 = _mm256_sub_pd(z0, z2);
        const __m256d z4 = _mm256_add_pd(z0, z2);
        _mm256_storeu_pd(&zout[2*((size_t)5*OLs + k)], z4);
        _mm256_storeu_pd(&zout[2*((size_t)21*OLs + k)], z3);
        }
        { /* PASS 2.6: S[i*16+6] -> X[6 + 16*k2] */
        const __m256d z0 = _mm256_loadu_pd(&S[24]);
        const __m256d z1 = _mm256_loadu_pd(&S[88]);
        const __m256d z2 = _mm256_fmadd_pd(_ZW2_c, z1, _mm256_mul_pd(_ZW2_s, _mm256_permute_pd(z1, 0x5)));
        const __m256d z3 = _mm256_sub_pd(z0, z2);
        const __m256d z4 = _mm256_add_pd(z0, z2);
        _mm256_storeu_pd(&zout[2*((size_t)6*OLs + k)], z4);
        _mm256_storeu_pd(&zout[2*((size_t)22*OLs + k)], z3);
        }
        { /* PASS 2.7: S[i*16+7] -> X[7 + 16*k2] */
        const __m256d z0 = _mm256_loadu_pd(&S[28]);
        const __m256d z1 = _mm256_loadu_pd(&S[92]);
        const __m256d z2 = _mm256_fmadd_pd(_ZW8_c, z1, _mm256_mul_pd(_ZW8_s, _mm256_permute_pd(z1, 0x5)));
        const __m256d z3 = _mm256_sub_pd(z0, z2);
        const __m256d z4 = _mm256_add_pd(z0, z2);
        _mm256_storeu_pd(&zout[2*((size_t)7*OLs + k)], z4);
        _mm256_storeu_pd(&zout[2*((size_t)23*OLs + k)], z3);
        }
        { /* PASS 2.8: S[i*16+8] -> X[8 + 16*k2] */
        const __m256d z0 = _mm256_loadu_pd(&S[32]);
        const __m256d z1 = _mm256_loadu_pd(&S[96]);
        const __m256d z3 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z1, 0x5), z0);
        const __m256d z4 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z1, 0x5), z0);
        _mm256_storeu_pd(&zout[2*((size_t)8*OLs + k)], z4);
        _mm256_storeu_pd(&zout[2*((size_t)24*OLs + k)], z3);
        }
        { /* PASS 2.9: S[i*16+9] -> X[9 + 16*k2] */
        const __m256d z0 = _mm256_loadu_pd(&S[36]);
        const __m256d z1 = _mm256_loadu_pd(&S[100]);
        const __m256d z2 = _mm256_fmadd_pd(_ZW9_c, z1, _mm256_mul_pd(_ZW9_s, _mm256_permute_pd(z1, 0x5)));
        const __m256d z3 = _mm256_sub_pd(z0, z2);
        const __m256d z4 = _mm256_add_pd(z0, z2);
        _mm256_storeu_pd(&zout[2*((size_t)9*OLs + k)], z4);
        _mm256_storeu_pd(&zout[2*((size_t)25*OLs + k)], z3);
        }
        { /* PASS 2.10: S[i*16+10] -> X[10 + 16*k2] */
        const __m256d z0 = _mm256_loadu_pd(&S[40]);
        const __m256d z1 = _mm256_loadu_pd(&S[104]);
        const __m256d z2 = _mm256_fmadd_pd(_ZW3_c, z1, _mm256_mul_pd(_ZW3_s, _mm256_permute_pd(z1, 0x5)));
        const __m256d z3 = _mm256_sub_pd(z0, z2);
        const __m256d z4 = _mm256_add_pd(z0, z2);
        _mm256_storeu_pd(&zout[2*((size_t)10*OLs + k)], z4);
        _mm256_storeu_pd(&zout[2*((size_t)26*OLs + k)], z3);
        }
        { /* PASS 2.11: S[i*16+11] -> X[11 + 16*k2] */
        const __m256d z0 = _mm256_loadu_pd(&S[44]);
        const __m256d z1 = _mm256_loadu_pd(&S[108]);
        const __m256d z2 = _mm256_fmadd_pd(_ZW10_c, z1, _mm256_mul_pd(_ZW10_s, _mm256_permute_pd(z1, 0x5)));
        const __m256d z3 = _mm256_sub_pd(z0, z2);
        const __m256d z4 = _mm256_add_pd(z0, z2);
        _mm256_storeu_pd(&zout[2*((size_t)11*OLs + k)], z4);
        _mm256_storeu_pd(&zout[2*((size_t)27*OLs + k)], z3);
        }
        { /* PASS 2.12: S[i*16+12] -> X[12 + 16*k2] */
        const __m256d z0 = _mm256_loadu_pd(&S[48]);
        const __m256d z1 = _mm256_loadu_pd(&S[112]);
        const __m256d z2 = _mm256_xor_pd(_mm256_permute_pd(z1, 0x5), _M_RE);
        const __m256d z3 = _mm256_sub_pd(z2, z1);
        const __m256d z4 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z3, z0);
        const __m256d z5 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z3, z0);
        _mm256_storeu_pd(&zout[2*((size_t)12*OLs + k)], z5);
        _mm256_storeu_pd(&zout[2*((size_t)28*OLs + k)], z4);
        }
        { /* PASS 2.13: S[i*16+13] -> X[13 + 16*k2] */
        const __m256d z0 = _mm256_loadu_pd(&S[52]);
        const __m256d z1 = _mm256_loadu_pd(&S[116]);
        const __m256d z2 = _mm256_fmadd_pd(_ZW11_c, z1, _mm256_mul_pd(_ZW11_s, _mm256_permute_pd(z1, 0x5)));
        const __m256d z3 = _mm256_sub_pd(z0, z2);
        const __m256d z4 = _mm256_add_pd(z0, z2);
        _mm256_storeu_pd(&zout[2*((size_t)13*OLs + k)], z4);
        _mm256_storeu_pd(&zout[2*((size_t)29*OLs + k)], z3);
        }
        { /* PASS 2.14: S[i*16+14] -> X[14 + 16*k2] */
        const __m256d z0 = _mm256_loadu_pd(&S[56]);
        const __m256d z1 = _mm256_loadu_pd(&S[120]);
        const __m256d z2 = _mm256_fmadd_pd(_ZW4_c, z1, _mm256_mul_pd(_ZW4_s, _mm256_permute_pd(z1, 0x5)));
        const __m256d z3 = _mm256_sub_pd(z0, z2);
        const __m256d z4 = _mm256_add_pd(z0, z2);
        _mm256_storeu_pd(&zout[2*((size_t)14*OLs + k)], z4);
        _mm256_storeu_pd(&zout[2*((size_t)30*OLs + k)], z3);
        }
        { /* PASS 2.15: S[i*16+15] -> X[15 + 16*k2] */
        const __m256d z0 = _mm256_loadu_pd(&S[60]);
        const __m256d z1 = _mm256_loadu_pd(&S[124]);
        const __m256d z2 = _mm256_fmadd_pd(_ZW12_c, z1, _mm256_mul_pd(_ZW12_s, _mm256_permute_pd(z1, 0x5)));
        const __m256d z3 = _mm256_sub_pd(z0, z2);
        const __m256d z4 = _mm256_add_pd(z0, z2);
        _mm256_storeu_pd(&zout[2*((size_t)15*OLs + k)], z4);
        _mm256_storeu_pd(&zout[2*((size_t)31*OLs + k)], z3);
        }
    }
    /* odd-count tail: same DAG at VEX-128, one complex per iteration */
    for (; k < count; ++k) {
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
        const __m128d z15 = _mm_loadu_pd(&zin[2*((size_t)15*Ls + k)]);
        const __m128d z16 = _mm_loadu_pd(&zin[2*((size_t)16*Ls + k)]);
        const __m128d z17 = _mm_loadu_pd(&zin[2*((size_t)17*Ls + k)]);
        const __m128d z18 = _mm_loadu_pd(&zin[2*((size_t)18*Ls + k)]);
        const __m128d z19 = _mm_loadu_pd(&zin[2*((size_t)19*Ls + k)]);
        const __m128d z20 = _mm_loadu_pd(&zin[2*((size_t)20*Ls + k)]);
        const __m128d z21 = _mm_loadu_pd(&zin[2*((size_t)21*Ls + k)]);
        const __m128d z22 = _mm_loadu_pd(&zin[2*((size_t)22*Ls + k)]);
        const __m128d z23 = _mm_loadu_pd(&zin[2*((size_t)23*Ls + k)]);
        const __m128d z24 = _mm_loadu_pd(&zin[2*((size_t)24*Ls + k)]);
        const __m128d z25 = _mm_loadu_pd(&zin[2*((size_t)25*Ls + k)]);
        const __m128d z26 = _mm_loadu_pd(&zin[2*((size_t)26*Ls + k)]);
        const __m128d z27 = _mm_loadu_pd(&zin[2*((size_t)27*Ls + k)]);
        const __m128d z28 = _mm_loadu_pd(&zin[2*((size_t)28*Ls + k)]);
        const __m128d z29 = _mm_loadu_pd(&zin[2*((size_t)29*Ls + k)]);
        const __m128d z30 = _mm_loadu_pd(&zin[2*((size_t)30*Ls + k)]);
        const __m128d z31 = _mm_loadu_pd(&zin[2*((size_t)31*Ls + k)]);
        const __m128d z32 = _mm_sub_pd(z0, z16);
        const __m128d z33 = _mm_add_pd(z0, z16);
        const __m128d z120 = _mm_add_pd(z1, z17);
        const __m128d z119 = _mm_sub_pd(z1, z17);
        const __m128d z64 = _mm_add_pd(z2, z18);
        const __m128d z63 = _mm_sub_pd(z2, z18);
        const __m128d z151 = _mm_add_pd(z3, z19);
        const __m128d z150 = _mm_sub_pd(z3, z19);
        const __m128d z41 = _mm_sub_pd(z4, z20);
        const __m128d z42 = _mm_add_pd(z4, z20);
        const __m128d z128 = _mm_sub_pd(z5, z21);
        const __m128d z129 = _mm_add_pd(z5, z21);
        const __m128d z72 = _mm_sub_pd(z6, z22);
        const __m128d z73 = _mm_add_pd(z6, z22);
        const __m128d z159 = _mm_sub_pd(z7, z23);
        const __m128d z160 = _mm_add_pd(z7, z23);
        const __m128d z34 = _mm_sub_pd(z8, z24);
        const __m128d z35 = _mm_add_pd(z8, z24);
        const __m128d z36 = _mm_sub_pd(z33, z35);
        const __m128d z37 = _mm_add_pd(z33, z35);
        const __m128d z39 = _mm_fnmadd_pd(_ZW13_s, _mm_permute_pd(z34, 0x1), z32);
        const __m128d z40 = _mm_fmadd_pd(_ZW13_s, _mm_permute_pd(z34, 0x1), z32);
        const __m128d z121 = _mm_sub_pd(z9, z25);
        const __m128d z122 = _mm_add_pd(z9, z25);
        const __m128d z124 = _mm_add_pd(z120, z122);
        const __m128d z123 = _mm_sub_pd(z120, z122);
        const __m128d z126 = _mm_fnmadd_pd(_ZW13_s, _mm_permute_pd(z121, 0x1), z119);
        const __m128d z127 = _mm_fmadd_pd(_ZW13_s, _mm_permute_pd(z121, 0x1), z119);
        const __m128d z65 = _mm_sub_pd(z10, z26);
        const __m128d z66 = _mm_add_pd(z10, z26);
        const __m128d z67 = _mm_sub_pd(z64, z66);
        const __m128d z68 = _mm_add_pd(z64, z66);
        const __m128d z70 = _mm_fnmadd_pd(_ZW13_s, _mm_permute_pd(z65, 0x1), z63);
        const __m128d z71 = _mm_fmadd_pd(_ZW13_s, _mm_permute_pd(z65, 0x1), z63);
        const __m128d z152 = _mm_sub_pd(z11, z27);
        const __m128d z153 = _mm_add_pd(z11, z27);
        const __m128d z154 = _mm_sub_pd(z151, z153);
        const __m128d z155 = _mm_add_pd(z151, z153);
        const __m128d z157 = _mm_fnmadd_pd(_ZW13_s, _mm_permute_pd(z152, 0x1), z150);
        const __m128d z158 = _mm_fmadd_pd(_ZW13_s, _mm_permute_pd(z152, 0x1), z150);
        const __m128d z43 = _mm_sub_pd(z12, z28);
        const __m128d z44 = _mm_add_pd(z12, z28);
        const __m128d z48 = _mm_fnmadd_pd(_ZW13_s, _mm_permute_pd(z43, 0x1), z41);
        const __m128d z49 = _mm_fmadd_pd(_ZW13_s, _mm_permute_pd(z43, 0x1), z41);
        const __m128d z45 = _mm_sub_pd(z42, z44);
        const __m128d z59 = _mm_xor_pd(_mm_permute_pd(z48, 0x1), _M_RE_n);
        const __m128d z46 = _mm_add_pd(z42, z44);
        const __m128d z53 = _mm_fmadd_pd(_ZW13_s, _mm_permute_pd(z49, 0x1), z49);
        const __m128d z60 = _mm_sub_pd(z59, z48);
        const __m128d z50 = _mm_sub_pd(z37, z46);
        const __m128d z51 = _mm_add_pd(z37, z46);
        const __m128d z54 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z53, z40);
        const __m128d z55 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z53, z40);
        const __m128d z57 = _mm_fnmadd_pd(_ZW13_s, _mm_permute_pd(z45, 0x1), z36);
        const __m128d z58 = _mm_fmadd_pd(_ZW13_s, _mm_permute_pd(z45, 0x1), z36);
        const __m128d z61 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z60, z39);
        const __m128d z62 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z60, z39);
        const __m128d z130 = _mm_sub_pd(z13, z29);
        const __m128d z131 = _mm_add_pd(z13, z29);
        const __m128d z135 = _mm_fnmadd_pd(_ZW13_s, _mm_permute_pd(z130, 0x1), z128);
        const __m128d z136 = _mm_fmadd_pd(_ZW13_s, _mm_permute_pd(z130, 0x1), z128);
        const __m128d z132 = _mm_sub_pd(z129, z131);
        const __m128d z133 = _mm_add_pd(z129, z131);
        const __m128d z146 = _mm_xor_pd(_mm_permute_pd(z135, 0x1), _M_RE_n);
        const __m128d z137 = _mm_sub_pd(z124, z133);
        const __m128d z140 = _mm_fmadd_pd(_ZW13_s, _mm_permute_pd(z136, 0x1), z136);
        const __m128d z147 = _mm_sub_pd(z146, z135);
        const __m128d z138 = _mm_add_pd(z124, z133);
        const __m128d z141 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z140, z127);
        const __m128d z142 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z140, z127);
        const __m128d z144 = _mm_fnmadd_pd(_ZW13_s, _mm_permute_pd(z132, 0x1), z123);
        const __m128d z145 = _mm_fmadd_pd(_ZW13_s, _mm_permute_pd(z132, 0x1), z123);
        const __m128d z148 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z147, z126);
        const __m128d z149 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z147, z126);
        const __m128d z74 = _mm_sub_pd(z14, z30);
        const __m128d z75 = _mm_add_pd(z14, z30);
        const __m128d z76 = _mm_sub_pd(z73, z75);
        const __m128d z79 = _mm_fnmadd_pd(_ZW13_s, _mm_permute_pd(z74, 0x1), z72);
        const __m128d z80 = _mm_fmadd_pd(_ZW13_s, _mm_permute_pd(z74, 0x1), z72);
        const __m128d z90 = _mm_xor_pd(_mm_permute_pd(z79, 0x1), _M_RE_n);
        const __m128d z77 = _mm_add_pd(z73, z75);
        const __m128d z84 = _mm_fmadd_pd(_ZW13_s, _mm_permute_pd(z80, 0x1), z80);
        const __m128d z88 = _mm_fnmadd_pd(_ZW13_s, _mm_permute_pd(z76, 0x1), z67);
        const __m128d z89 = _mm_fmadd_pd(_ZW13_s, _mm_permute_pd(z76, 0x1), z67);
        const __m128d z91 = _mm_sub_pd(z90, z79);
        const __m128d z81 = _mm_sub_pd(z68, z77);
        const __m128d z85 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z84, z71);
        const __m128d z86 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z84, z71);
        const __m128d z92 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z91, z70);
        const __m128d z93 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z91, z70);
        const __m128d z112 = _mm_xor_pd(_mm_permute_pd(z88, 0x1), _M_RE_n);
        const __m128d z82 = _mm_add_pd(z68, z77);
        const __m128d z96 = _mm_fmadd_pd(_ZW14_c, z86, _mm_mul_pd(_ZW14_s, _mm_permute_pd(z86, 0x1)));
        const __m128d z103 = _mm_fmadd_pd(_ZW15_c, z93, _mm_mul_pd(_ZW15_s, _mm_permute_pd(z93, 0x1)));
        const __m128d z109 = _mm_fmadd_pd(_ZW16_c, z85, _mm_mul_pd(_ZW16_s, _mm_permute_pd(z85, 0x1)));
        const __m128d z116 = _mm_fmadd_pd(_ZW17_c, z92, _mm_mul_pd(_ZW17_s, _mm_permute_pd(z92, 0x1)));
        const __m128d z100 = _mm_fmadd_pd(_ZW13_s, _mm_permute_pd(z89, 0x1), z89);
        const __m128d z113 = _mm_sub_pd(z112, z88);
        const __m128d z94 = _mm_sub_pd(z51, z82);
        const __m128d z95 = _mm_add_pd(z51, z82);
        const __m128d z97 = _mm_sub_pd(z55, z96);
        const __m128d z98 = _mm_add_pd(z55, z96);
        const __m128d z101 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z100, z58);
        const __m128d z102 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z100, z58);
        const __m128d z104 = _mm_sub_pd(z62, z103);
        const __m128d z105 = _mm_add_pd(z62, z103);
        const __m128d z107 = _mm_fnmadd_pd(_ZW13_s, _mm_permute_pd(z81, 0x1), z50);
        const __m128d z108 = _mm_fmadd_pd(_ZW13_s, _mm_permute_pd(z81, 0x1), z50);
        const __m128d z110 = _mm_sub_pd(z54, z109);
        const __m128d z111 = _mm_add_pd(z54, z109);
        const __m128d z114 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z113, z57);
        const __m128d z115 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z113, z57);
        const __m128d z117 = _mm_sub_pd(z61, z116);
        const __m128d z118 = _mm_add_pd(z61, z116);
        const __m128d z161 = _mm_sub_pd(z15, z31);
        const __m128d z162 = _mm_add_pd(z15, z31);
        const __m128d z163 = _mm_sub_pd(z160, z162);
        const __m128d z166 = _mm_fnmadd_pd(_ZW13_s, _mm_permute_pd(z161, 0x1), z159);
        const __m128d z167 = _mm_fmadd_pd(_ZW13_s, _mm_permute_pd(z161, 0x1), z159);
        const __m128d z164 = _mm_add_pd(z160, z162);
        const __m128d z177 = _mm_xor_pd(_mm_permute_pd(z166, 0x1), _M_RE_n);
        const __m128d z168 = _mm_sub_pd(z155, z164);
        const __m128d z171 = _mm_fmadd_pd(_ZW13_s, _mm_permute_pd(z167, 0x1), z167);
        const __m128d z175 = _mm_fnmadd_pd(_ZW13_s, _mm_permute_pd(z163, 0x1), z154);
        const __m128d z176 = _mm_fmadd_pd(_ZW13_s, _mm_permute_pd(z163, 0x1), z154);
        const __m128d z178 = _mm_sub_pd(z177, z166);
        const __m128d z172 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z171, z158);
        const __m128d z173 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z171, z158);
        const __m128d z179 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z178, z157);
        const __m128d z180 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z178, z157);
        const __m128d z199 = _mm_xor_pd(_mm_permute_pd(z175, 0x1), _M_RE_n);
        const __m128d z169 = _mm_add_pd(z155, z164);
        const __m128d z183 = _mm_fmadd_pd(_ZW14_c, z173, _mm_mul_pd(_ZW14_s, _mm_permute_pd(z173, 0x1)));
        const __m128d z190 = _mm_fmadd_pd(_ZW15_c, z180, _mm_mul_pd(_ZW15_s, _mm_permute_pd(z180, 0x1)));
        const __m128d z196 = _mm_fmadd_pd(_ZW16_c, z172, _mm_mul_pd(_ZW16_s, _mm_permute_pd(z172, 0x1)));
        const __m128d z203 = _mm_fmadd_pd(_ZW17_c, z179, _mm_mul_pd(_ZW17_s, _mm_permute_pd(z179, 0x1)));
        const __m128d z187 = _mm_fmadd_pd(_ZW13_s, _mm_permute_pd(z176, 0x1), z176);
        const __m128d z194 = _mm_fnmadd_pd(_ZW13_s, _mm_permute_pd(z168, 0x1), z137);
        const __m128d z195 = _mm_fmadd_pd(_ZW13_s, _mm_permute_pd(z168, 0x1), z137);
        const __m128d z200 = _mm_sub_pd(z199, z175);
        const __m128d z181 = _mm_sub_pd(z138, z169);
        const __m128d z184 = _mm_sub_pd(z142, z183);
        const __m128d z185 = _mm_add_pd(z142, z183);
        const __m128d z188 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z187, z145);
        const __m128d z189 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z187, z145);
        const __m128d z191 = _mm_sub_pd(z149, z190);
        const __m128d z192 = _mm_add_pd(z149, z190);
        const __m128d z197 = _mm_sub_pd(z141, z196);
        const __m128d z198 = _mm_add_pd(z141, z196);
        const __m128d z201 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z200, z144);
        const __m128d z202 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z200, z144);
        const __m128d z204 = _mm_sub_pd(z148, z203);
        const __m128d z205 = _mm_add_pd(z148, z203);
        const __m128d z242 = _mm_xor_pd(_mm_permute_pd(z194, 0x1), _M_RE_n);
        const __m128d z182 = _mm_add_pd(z138, z169);
        const __m128d z206 = _mm_sub_pd(z95, z182);
        const __m128d z207 = _mm_add_pd(z95, z182);
        const __m128d z208 = _mm_fmadd_pd(_ZW18_c, z185, _mm_mul_pd(_ZW18_s, _mm_permute_pd(z185, 0x1)));
        const __m128d z209 = _mm_sub_pd(z98, z208);
        const __m128d z210 = _mm_add_pd(z98, z208);
        const __m128d z211 = _mm_fmadd_pd(_ZW14_c, z189, _mm_mul_pd(_ZW14_s, _mm_permute_pd(z189, 0x1)));
        const __m128d z212 = _mm_sub_pd(z102, z211);
        const __m128d z213 = _mm_add_pd(z102, z211);
        const __m128d z214 = _mm_fmadd_pd(_ZW19_c, z192, _mm_mul_pd(_ZW19_s, _mm_permute_pd(z192, 0x1)));
        const __m128d z215 = _mm_sub_pd(z105, z214);
        const __m128d z216 = _mm_add_pd(z105, z214);
        const __m128d z221 = _mm_fmadd_pd(_ZW20_c, z198, _mm_mul_pd(_ZW20_s, _mm_permute_pd(z198, 0x1)));
        const __m128d z222 = _mm_sub_pd(z111, z221);
        const __m128d z223 = _mm_add_pd(z111, z221);
        const __m128d z224 = _mm_fmadd_pd(_ZW15_c, z202, _mm_mul_pd(_ZW15_s, _mm_permute_pd(z202, 0x1)));
        const __m128d z225 = _mm_sub_pd(z115, z224);
        const __m128d z226 = _mm_add_pd(z115, z224);
        const __m128d z227 = _mm_fmadd_pd(_ZW21_c, z205, _mm_mul_pd(_ZW21_s, _mm_permute_pd(z205, 0x1)));
        const __m128d z228 = _mm_sub_pd(z118, z227);
        const __m128d z229 = _mm_add_pd(z118, z227);
        const __m128d z231 = _mm_fnmadd_pd(_ZW13_s, _mm_permute_pd(z181, 0x1), z94);
        const __m128d z232 = _mm_fmadd_pd(_ZW13_s, _mm_permute_pd(z181, 0x1), z94);
        const __m128d z233 = _mm_fmadd_pd(_ZW22_c, z184, _mm_mul_pd(_ZW22_s, _mm_permute_pd(z184, 0x1)));
        const __m128d z234 = _mm_sub_pd(z97, z233);
        const __m128d z235 = _mm_add_pd(z97, z233);
        const __m128d z236 = _mm_fmadd_pd(_ZW16_c, z188, _mm_mul_pd(_ZW16_s, _mm_permute_pd(z188, 0x1)));
        const __m128d z237 = _mm_sub_pd(z101, z236);
        const __m128d z238 = _mm_add_pd(z101, z236);
        const __m128d z239 = _mm_fmadd_pd(_ZW23_c, z191, _mm_mul_pd(_ZW23_s, _mm_permute_pd(z191, 0x1)));
        const __m128d z240 = _mm_sub_pd(z104, z239);
        const __m128d z241 = _mm_add_pd(z104, z239);
        const __m128d z246 = _mm_fmadd_pd(_ZW24_c, z197, _mm_mul_pd(_ZW24_s, _mm_permute_pd(z197, 0x1)));
        const __m128d z247 = _mm_sub_pd(z110, z246);
        const __m128d z248 = _mm_add_pd(z110, z246);
        const __m128d z249 = _mm_fmadd_pd(_ZW17_c, z201, _mm_mul_pd(_ZW17_s, _mm_permute_pd(z201, 0x1)));
        const __m128d z250 = _mm_sub_pd(z114, z249);
        const __m128d z251 = _mm_add_pd(z114, z249);
        const __m128d z252 = _mm_fmadd_pd(_ZW25_c, z204, _mm_mul_pd(_ZW25_s, _mm_permute_pd(z204, 0x1)));
        const __m128d z253 = _mm_sub_pd(z117, z252);
        const __m128d z254 = _mm_add_pd(z117, z252);
        const __m128d z218 = _mm_fmadd_pd(_ZW13_s, _mm_permute_pd(z195, 0x1), z195);
        const __m128d z219 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z218, z108);
        const __m128d z220 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z218, z108);
        const __m128d z243 = _mm_sub_pd(z242, z194);
        const __m128d z244 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z243, z107);
        const __m128d z245 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z243, z107);
        _mm_storeu_pd(&zout[2*((size_t)0*OLs + k)], z207);
        _mm_storeu_pd(&zout[2*((size_t)1*OLs + k)], z210);
        _mm_storeu_pd(&zout[2*((size_t)2*OLs + k)], z213);
        _mm_storeu_pd(&zout[2*((size_t)3*OLs + k)], z216);
        _mm_storeu_pd(&zout[2*((size_t)4*OLs + k)], z220);
        _mm_storeu_pd(&zout[2*((size_t)5*OLs + k)], z223);
        _mm_storeu_pd(&zout[2*((size_t)6*OLs + k)], z226);
        _mm_storeu_pd(&zout[2*((size_t)7*OLs + k)], z229);
        _mm_storeu_pd(&zout[2*((size_t)8*OLs + k)], z232);
        _mm_storeu_pd(&zout[2*((size_t)9*OLs + k)], z235);
        _mm_storeu_pd(&zout[2*((size_t)10*OLs + k)], z238);
        _mm_storeu_pd(&zout[2*((size_t)11*OLs + k)], z241);
        _mm_storeu_pd(&zout[2*((size_t)12*OLs + k)], z245);
        _mm_storeu_pd(&zout[2*((size_t)13*OLs + k)], z248);
        _mm_storeu_pd(&zout[2*((size_t)14*OLs + k)], z251);
        _mm_storeu_pd(&zout[2*((size_t)15*OLs + k)], z254);
        _mm_storeu_pd(&zout[2*((size_t)16*OLs + k)], z206);
        _mm_storeu_pd(&zout[2*((size_t)17*OLs + k)], z209);
        _mm_storeu_pd(&zout[2*((size_t)18*OLs + k)], z212);
        _mm_storeu_pd(&zout[2*((size_t)19*OLs + k)], z215);
        _mm_storeu_pd(&zout[2*((size_t)20*OLs + k)], z219);
        _mm_storeu_pd(&zout[2*((size_t)21*OLs + k)], z222);
        _mm_storeu_pd(&zout[2*((size_t)22*OLs + k)], z225);
        _mm_storeu_pd(&zout[2*((size_t)23*OLs + k)], z228);
        _mm_storeu_pd(&zout[2*((size_t)24*OLs + k)], z231);
        _mm_storeu_pd(&zout[2*((size_t)25*OLs + k)], z234);
        _mm_storeu_pd(&zout[2*((size_t)26*OLs + k)], z237);
        _mm_storeu_pd(&zout[2*((size_t)27*OLs + k)], z240);
        _mm_storeu_pd(&zout[2*((size_t)28*OLs + k)], z244);
        _mm_storeu_pd(&zout[2*((size_t)29*OLs + k)], z247);
        _mm_storeu_pd(&zout[2*((size_t)30*OLs + k)], z250);
        _mm_storeu_pd(&zout[2*((size_t)31*OLs + k)], z253);
    }
}
