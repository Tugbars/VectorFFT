/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix32_z_t2b_fwd_avx2 - a 32-point forward DFT with twiddles.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns k: leg l, for l = 1..31, is multiplied by its twiddle, and then
 *   the forward DFT of the 32 legs zin[2*(l*Ls + k)] is taken. Output p of column k goes to
 *   zout[2*(p*OLs + k)]. zout may be zin: an iteration loads all its inputs before it stores.
 *   tw_re is a stream of twiddle records, one set for each group of 2 columns: for each leg 1..31
 *   one record of 8 values, the cosines of the columns, each twice, and then their sines with
 *   alternating sign, [c c ..][-s +s ..]. A set is 248 values, and the kernel reads the set of
 *   its group of columns. A twiddle costs one fused multiply-add and one swap of the real and the
 *   imaginary parts. tw_im is not used.
 *   Any count of at least 1. The main loop takes 2 columns for each iteration; what it leaves:
 *   one column at a time in 128-bit vectors.
 *   Blocked: the kernel takes its transform in two passes inside itself, with the values between
 *   the passes in the array S[] on its stack, so that a pass holds half of the values of a body
 *   of one pass.
 *
 * Figures, one iteration of the main loop: 2 columns
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             283: 109 add/sub, 51 mul, 116 fused multiply-add, 7 sign flips
 *   shuffles               95
 *   loads / stores         126 / 64
 *   values alive at once   18 at most, in the order written
 *   stack, GCC 16.2 -O3    51 stores, 43 reads (whole function, widest registers, S[] included)
 *
 * Made by
 *   gen_radix.exe 32 --cil-t2 --cil-blocked --isa avx2 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m256d _M_IM = { 0.0, -0.0, 0.0, -0.0 };  /* negate im lanes: x*(-i) */
static const __m128d _M_IM_n = { 0.0, -0.0 };  /* tail twin */
static const __m256d _ZW0_c = { 1, 1, 1, 1 };
static const __m256d _ZW0_s = { -1, 1, -1, 1 };
static const __m256d _ZW1_c = { 0.92387953251128674, 0.92387953251128674, 0.92387953251128674, 0.92387953251128674 };
static const __m256d _ZW1_s = { 0.38268343236508978, -0.38268343236508978, 0.38268343236508978, -0.38268343236508978 };
static const __m256d _ZW10_c = { -0.55557023301960196, -0.55557023301960196, -0.55557023301960196, -0.55557023301960196 };
static const __m256d _ZW10_s = { 0.83146961230254546, -0.83146961230254546, 0.83146961230254546, -0.83146961230254546 };
static const __m256d _ZW11_c = { -0.83146961230254535, -0.83146961230254535, -0.83146961230254535, -0.83146961230254535 };
static const __m256d _ZW11_s = { 0.55557023301960218, -0.55557023301960218, 0.55557023301960218, -0.55557023301960218 };
static const __m256d _ZW12_c = { -0.98078528040323043, -0.98078528040323043, -0.98078528040323043, -0.98078528040323043 };
static const __m256d _ZW12_s = { 0.19509032201612861, -0.19509032201612861, 0.19509032201612861, -0.19509032201612861 };
static const __m128d _ZW13_c = { 1, 1 };
static const __m128d _ZW13_s = { -1, 1 };
static const __m128d _ZW14_c = { 0.92387953251128674, 0.92387953251128674 };
static const __m128d _ZW14_s = { 0.38268343236508978, -0.38268343236508978 };
static const __m128d _ZW15_c = { 0.38268343236508984, 0.38268343236508984 };
static const __m128d _ZW15_s = { 0.92387953251128674, -0.92387953251128674 };
static const __m128d _ZW16_c = { -0.38268343236508973, -0.38268343236508973 };
static const __m128d _ZW16_s = { 0.92387953251128674, -0.92387953251128674 };
static const __m128d _ZW17_c = { -0.92387953251128674, -0.92387953251128674 };
static const __m128d _ZW17_s = { 0.38268343236508989, -0.38268343236508989 };
static const __m128d _ZW18_c = { 0.98078528040323043, 0.98078528040323043 };
static const __m128d _ZW18_s = { 0.19509032201612825, -0.19509032201612825 };
static const __m128d _ZW19_c = { 0.83146961230254524, 0.83146961230254524 };
static const __m128d _ZW19_s = { 0.55557023301960218, -0.55557023301960218 };
static const __m256d _ZW2_c = { 0.38268343236508984, 0.38268343236508984, 0.38268343236508984, 0.38268343236508984 };
static const __m256d _ZW2_s = { 0.92387953251128674, -0.92387953251128674, 0.92387953251128674, -0.92387953251128674 };
static const __m128d _ZW20_c = { 0.55557023301960229, 0.55557023301960229 };
static const __m128d _ZW20_s = { 0.83146961230254524, -0.83146961230254524 };
static const __m128d _ZW21_c = { 0.19509032201612833, 0.19509032201612833 };
static const __m128d _ZW21_s = { 0.98078528040323043, -0.98078528040323043 };
static const __m128d _ZW22_c = { -0.19509032201612819, -0.19509032201612819 };
static const __m128d _ZW22_s = { 0.98078528040323043, -0.98078528040323043 };
static const __m128d _ZW23_c = { -0.55557023301960196, -0.55557023301960196 };
static const __m128d _ZW23_s = { 0.83146961230254546, -0.83146961230254546 };
static const __m128d _ZW24_c = { -0.83146961230254535, -0.83146961230254535 };
static const __m128d _ZW24_s = { 0.55557023301960218, -0.55557023301960218 };
static const __m128d _ZW25_c = { -0.98078528040323043, -0.98078528040323043 };
static const __m128d _ZW25_s = { 0.19509032201612861, -0.19509032201612861 };
static const __m256d _ZW3_c = { -0.38268343236508973, -0.38268343236508973, -0.38268343236508973, -0.38268343236508973 };
static const __m256d _ZW3_s = { 0.92387953251128674, -0.92387953251128674, 0.92387953251128674, -0.92387953251128674 };
static const __m256d _ZW4_c = { -0.92387953251128674, -0.92387953251128674, -0.92387953251128674, -0.92387953251128674 };
static const __m256d _ZW4_s = { 0.38268343236508989, -0.38268343236508989, 0.38268343236508989, -0.38268343236508989 };
static const __m256d _ZW5_c = { 0.98078528040323043, 0.98078528040323043, 0.98078528040323043, 0.98078528040323043 };
static const __m256d _ZW5_s = { 0.19509032201612825, -0.19509032201612825, 0.19509032201612825, -0.19509032201612825 };
static const __m256d _ZW6_c = { 0.83146961230254524, 0.83146961230254524, 0.83146961230254524, 0.83146961230254524 };
static const __m256d _ZW6_s = { 0.55557023301960218, -0.55557023301960218, 0.55557023301960218, -0.55557023301960218 };
static const __m256d _ZW7_c = { 0.55557023301960229, 0.55557023301960229, 0.55557023301960229, 0.55557023301960229 };
static const __m256d _ZW7_s = { 0.83146961230254524, -0.83146961230254524, 0.83146961230254524, -0.83146961230254524 };
static const __m256d _ZW8_c = { 0.19509032201612833, 0.19509032201612833, 0.19509032201612833, 0.19509032201612833 };
static const __m256d _ZW8_s = { 0.98078528040323043, -0.98078528040323043, 0.98078528040323043, -0.98078528040323043 };
static const __m256d _ZW9_c = { -0.19509032201612819, -0.19509032201612819, -0.19509032201612819, -0.19509032201612819 };
static const __m256d _ZW9_s = { 0.98078528040323043, -0.98078528040323043, 0.98078528040323043, -0.98078528040323043 };

__attribute__((target("avx2,fma")))
void radix32_z_t2b_fwd_avx2(
    const double *            zin,
    const double *            zin_unused,
    double       *            zout,
    double       *            zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im; (void)Gs; (void)OGs;
    double S[128];  /* half-DFT spill: function-scope, L1-hot across iterations */
    size_t k = 0;
    for (; k + 2 <= count; k += 2) {
        const double *twp = tw_re + (k / 2) * (size_t)248;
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
        const __m256d z16 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[8]), z1, _mm256_mul_pd(_mm256_loadu_pd(&twp[12]), _mm256_permute_pd(z1, 0x5)));
        const __m256d z17 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[24]), z2, _mm256_mul_pd(_mm256_loadu_pd(&twp[28]), _mm256_permute_pd(z2, 0x5)));
        const __m256d z18 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[40]), z3, _mm256_mul_pd(_mm256_loadu_pd(&twp[44]), _mm256_permute_pd(z3, 0x5)));
        const __m256d z19 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[56]), z4, _mm256_mul_pd(_mm256_loadu_pd(&twp[60]), _mm256_permute_pd(z4, 0x5)));
        const __m256d z20 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[72]), z5, _mm256_mul_pd(_mm256_loadu_pd(&twp[76]), _mm256_permute_pd(z5, 0x5)));
        const __m256d z21 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[88]), z6, _mm256_mul_pd(_mm256_loadu_pd(&twp[92]), _mm256_permute_pd(z6, 0x5)));
        const __m256d z22 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[104]), z7, _mm256_mul_pd(_mm256_loadu_pd(&twp[108]), _mm256_permute_pd(z7, 0x5)));
        const __m256d z23 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[120]), z8, _mm256_mul_pd(_mm256_loadu_pd(&twp[124]), _mm256_permute_pd(z8, 0x5)));
        const __m256d z31 = _mm256_sub_pd(z0, z23);
        const __m256d z32 = _mm256_add_pd(z0, z23);
        const __m256d z24 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[136]), z9, _mm256_mul_pd(_mm256_loadu_pd(&twp[140]), _mm256_permute_pd(z9, 0x5)));
        const __m256d z63 = _mm256_add_pd(z16, z24);
        const __m256d z62 = _mm256_sub_pd(z16, z24);
        const __m256d z25 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[152]), z10, _mm256_mul_pd(_mm256_loadu_pd(&twp[156]), _mm256_permute_pd(z10, 0x5)));
        const __m256d z40 = _mm256_sub_pd(z17, z25);
        const __m256d z41 = _mm256_add_pd(z17, z25);
        const __m256d z26 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[168]), z11, _mm256_mul_pd(_mm256_loadu_pd(&twp[172]), _mm256_permute_pd(z11, 0x5)));
        const __m256d z71 = _mm256_sub_pd(z18, z26);
        const __m256d z72 = _mm256_add_pd(z18, z26);
        const __m256d z27 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[184]), z12, _mm256_mul_pd(_mm256_loadu_pd(&twp[188]), _mm256_permute_pd(z12, 0x5)));
        const __m256d z33 = _mm256_sub_pd(z19, z27);
        const __m256d z34 = _mm256_add_pd(z19, z27);
        const __m256d z35 = _mm256_sub_pd(z32, z34);
        const __m256d z36 = _mm256_add_pd(z32, z34);
        const __m256d z38 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z33, 0x5), z31);
        const __m256d z39 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z33, 0x5), z31);
        const __m256d z28 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[200]), z13, _mm256_mul_pd(_mm256_loadu_pd(&twp[204]), _mm256_permute_pd(z13, 0x5)));
        const __m256d z64 = _mm256_sub_pd(z20, z28);
        const __m256d z65 = _mm256_add_pd(z20, z28);
        const __m256d z66 = _mm256_sub_pd(z63, z65);
        const __m256d z67 = _mm256_add_pd(z63, z65);
        const __m256d z69 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z64, 0x5), z62);
        const __m256d z70 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z64, 0x5), z62);
        const __m256d z29 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[216]), z14, _mm256_mul_pd(_mm256_loadu_pd(&twp[220]), _mm256_permute_pd(z14, 0x5)));
        const __m256d z42 = _mm256_sub_pd(z21, z29);
        const __m256d z43 = _mm256_add_pd(z21, z29);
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
        const __m256d z30 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[232]), z15, _mm256_mul_pd(_mm256_loadu_pd(&twp[236]), _mm256_permute_pd(z15, 0x5)));
        const __m256d z73 = _mm256_sub_pd(z22, z30);
        const __m256d z74 = _mm256_add_pd(z22, z30);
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
        _mm256_storeu_pd(&S[0], z94);
        _mm256_storeu_pd(&S[4], z97);
        _mm256_storeu_pd(&S[8], z101);
        _mm256_storeu_pd(&S[12], z104);
        _mm256_storeu_pd(&S[16], z107);
        _mm256_storeu_pd(&S[20], z110);
        _mm256_storeu_pd(&S[24], z114);
        _mm256_storeu_pd(&S[28], z117);
        _mm256_storeu_pd(&S[32], z93);
        _mm256_storeu_pd(&S[36], z96);
        _mm256_storeu_pd(&S[40], z100);
        _mm256_storeu_pd(&S[44], z103);
        _mm256_storeu_pd(&S[48], z106);
        _mm256_storeu_pd(&S[52], z109);
        _mm256_storeu_pd(&S[56], z113);
        _mm256_storeu_pd(&S[60], z116);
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
        const __m256d z16 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[0]), z0, _mm256_mul_pd(_mm256_loadu_pd(&twp[4]), _mm256_permute_pd(z0, 0x5)));
        const __m256d z17 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[16]), z1, _mm256_mul_pd(_mm256_loadu_pd(&twp[20]), _mm256_permute_pd(z1, 0x5)));
        const __m256d z18 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[32]), z2, _mm256_mul_pd(_mm256_loadu_pd(&twp[36]), _mm256_permute_pd(z2, 0x5)));
        const __m256d z19 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[48]), z3, _mm256_mul_pd(_mm256_loadu_pd(&twp[52]), _mm256_permute_pd(z3, 0x5)));
        const __m256d z20 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[64]), z4, _mm256_mul_pd(_mm256_loadu_pd(&twp[68]), _mm256_permute_pd(z4, 0x5)));
        const __m256d z21 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[80]), z5, _mm256_mul_pd(_mm256_loadu_pd(&twp[84]), _mm256_permute_pd(z5, 0x5)));
        const __m256d z22 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[96]), z6, _mm256_mul_pd(_mm256_loadu_pd(&twp[100]), _mm256_permute_pd(z6, 0x5)));
        const __m256d z23 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[112]), z7, _mm256_mul_pd(_mm256_loadu_pd(&twp[116]), _mm256_permute_pd(z7, 0x5)));
        const __m256d z24 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[128]), z8, _mm256_mul_pd(_mm256_loadu_pd(&twp[132]), _mm256_permute_pd(z8, 0x5)));
        const __m256d z32 = _mm256_sub_pd(z16, z24);
        const __m256d z33 = _mm256_add_pd(z16, z24);
        const __m256d z25 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[144]), z9, _mm256_mul_pd(_mm256_loadu_pd(&twp[148]), _mm256_permute_pd(z9, 0x5)));
        const __m256d z64 = _mm256_add_pd(z17, z25);
        const __m256d z63 = _mm256_sub_pd(z17, z25);
        const __m256d z26 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[160]), z10, _mm256_mul_pd(_mm256_loadu_pd(&twp[164]), _mm256_permute_pd(z10, 0x5)));
        const __m256d z41 = _mm256_sub_pd(z18, z26);
        const __m256d z42 = _mm256_add_pd(z18, z26);
        const __m256d z27 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[176]), z11, _mm256_mul_pd(_mm256_loadu_pd(&twp[180]), _mm256_permute_pd(z11, 0x5)));
        const __m256d z72 = _mm256_sub_pd(z19, z27);
        const __m256d z73 = _mm256_add_pd(z19, z27);
        const __m256d z28 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[192]), z12, _mm256_mul_pd(_mm256_loadu_pd(&twp[196]), _mm256_permute_pd(z12, 0x5)));
        const __m256d z34 = _mm256_sub_pd(z20, z28);
        const __m256d z35 = _mm256_add_pd(z20, z28);
        const __m256d z36 = _mm256_sub_pd(z33, z35);
        const __m256d z37 = _mm256_add_pd(z33, z35);
        const __m256d z39 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z34, 0x5), z32);
        const __m256d z40 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z34, 0x5), z32);
        const __m256d z29 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[208]), z13, _mm256_mul_pd(_mm256_loadu_pd(&twp[212]), _mm256_permute_pd(z13, 0x5)));
        const __m256d z65 = _mm256_sub_pd(z21, z29);
        const __m256d z66 = _mm256_add_pd(z21, z29);
        const __m256d z67 = _mm256_sub_pd(z64, z66);
        const __m256d z68 = _mm256_add_pd(z64, z66);
        const __m256d z70 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z65, 0x5), z63);
        const __m256d z71 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z65, 0x5), z63);
        const __m256d z30 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[224]), z14, _mm256_mul_pd(_mm256_loadu_pd(&twp[228]), _mm256_permute_pd(z14, 0x5)));
        const __m256d z43 = _mm256_sub_pd(z22, z30);
        const __m256d z44 = _mm256_add_pd(z22, z30);
        const __m256d z48 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z43, 0x5), z41);
        const __m256d z49 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z43, 0x5), z41);
        const __m256d z45 = _mm256_sub_pd(z42, z44);
        const __m256d z59 = _mm256_xor_pd(_mm256_permute_pd(z48, 0x5), _M_IM);
        const __m256d z46 = _mm256_add_pd(z42, z44);
        const __m256d z53 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z49, 0x5), z49);
        const __m256d z60 = _mm256_sub_pd(z59, z48);
        const __m256d z50 = _mm256_sub_pd(z37, z46);
        const __m256d z51 = _mm256_add_pd(z37, z46);
        const __m256d z54 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z53, z40);
        const __m256d z55 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z53, z40);
        const __m256d z57 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z45, 0x5), z36);
        const __m256d z58 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z45, 0x5), z36);
        const __m256d z61 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z60, z39);
        const __m256d z62 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z60, z39);
        const __m256d z31 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[240]), z15, _mm256_mul_pd(_mm256_loadu_pd(&twp[244]), _mm256_permute_pd(z15, 0x5)));
        const __m256d z74 = _mm256_sub_pd(z23, z31);
        const __m256d z75 = _mm256_add_pd(z23, z31);
        const __m256d z76 = _mm256_sub_pd(z73, z75);
        const __m256d z79 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z74, 0x5), z72);
        const __m256d z80 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z74, 0x5), z72);
        const __m256d z90 = _mm256_xor_pd(_mm256_permute_pd(z79, 0x5), _M_IM);
        const __m256d z77 = _mm256_add_pd(z73, z75);
        const __m256d z84 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z80, 0x5), z80);
        const __m256d z88 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z76, 0x5), z67);
        const __m256d z89 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z76, 0x5), z67);
        const __m256d z91 = _mm256_sub_pd(z90, z79);
        const __m256d z81 = _mm256_sub_pd(z68, z77);
        const __m256d z85 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z84, z71);
        const __m256d z86 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z84, z71);
        const __m256d z92 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z91, z70);
        const __m256d z93 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z91, z70);
        const __m256d z112 = _mm256_xor_pd(_mm256_permute_pd(z88, 0x5), _M_IM);
        const __m256d z82 = _mm256_add_pd(z68, z77);
        const __m256d z94 = _mm256_sub_pd(z51, z82);
        const __m256d z95 = _mm256_add_pd(z51, z82);
        const __m256d z96 = _mm256_fmadd_pd(_ZW1_c, z86, _mm256_mul_pd(_ZW1_s, _mm256_permute_pd(z86, 0x5)));
        const __m256d z97 = _mm256_sub_pd(z55, z96);
        const __m256d z98 = _mm256_add_pd(z55, z96);
        const __m256d z103 = _mm256_fmadd_pd(_ZW2_c, z93, _mm256_mul_pd(_ZW2_s, _mm256_permute_pd(z93, 0x5)));
        const __m256d z104 = _mm256_sub_pd(z62, z103);
        const __m256d z105 = _mm256_add_pd(z62, z103);
        const __m256d z107 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z81, 0x5), z50);
        const __m256d z108 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z81, 0x5), z50);
        const __m256d z109 = _mm256_fmadd_pd(_ZW3_c, z85, _mm256_mul_pd(_ZW3_s, _mm256_permute_pd(z85, 0x5)));
        const __m256d z110 = _mm256_sub_pd(z54, z109);
        const __m256d z111 = _mm256_add_pd(z54, z109);
        const __m256d z116 = _mm256_fmadd_pd(_ZW4_c, z92, _mm256_mul_pd(_ZW4_s, _mm256_permute_pd(z92, 0x5)));
        const __m256d z117 = _mm256_sub_pd(z61, z116);
        const __m256d z118 = _mm256_add_pd(z61, z116);
        const __m256d z100 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z89, 0x5), z89);
        const __m256d z101 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z100, z58);
        const __m256d z102 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z100, z58);
        const __m256d z113 = _mm256_sub_pd(z112, z88);
        const __m256d z114 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z113, z57);
        const __m256d z115 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z113, z57);
        _mm256_storeu_pd(&S[64], z95);
        _mm256_storeu_pd(&S[68], z98);
        _mm256_storeu_pd(&S[72], z102);
        _mm256_storeu_pd(&S[76], z105);
        _mm256_storeu_pd(&S[80], z108);
        _mm256_storeu_pd(&S[84], z111);
        _mm256_storeu_pd(&S[88], z115);
        _mm256_storeu_pd(&S[92], z118);
        _mm256_storeu_pd(&S[96], z94);
        _mm256_storeu_pd(&S[100], z97);
        _mm256_storeu_pd(&S[104], z101);
        _mm256_storeu_pd(&S[108], z104);
        _mm256_storeu_pd(&S[112], z107);
        _mm256_storeu_pd(&S[116], z110);
        _mm256_storeu_pd(&S[120], z114);
        _mm256_storeu_pd(&S[124], z117);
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
        const __m256d z3 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z1, 0x5), z1);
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
        const __m256d z3 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z1, 0x5), z0);
        const __m256d z4 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z1, 0x5), z0);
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
        const __m256d z2 = _mm256_xor_pd(_mm256_permute_pd(z1, 0x5), _M_IM);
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
        const double *twp = tw_re + (k / 2) * (size_t)248;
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
        const __m128d z31 = _mm_loadu_pd(&zin[2*((size_t)16*Ls + k)]);
        const __m128d z33 = _mm_loadu_pd(&zin[2*((size_t)17*Ls + k)]);
        const __m128d z35 = _mm_loadu_pd(&zin[2*((size_t)18*Ls + k)]);
        const __m128d z37 = _mm_loadu_pd(&zin[2*((size_t)19*Ls + k)]);
        const __m128d z39 = _mm_loadu_pd(&zin[2*((size_t)20*Ls + k)]);
        const __m128d z41 = _mm_loadu_pd(&zin[2*((size_t)21*Ls + k)]);
        const __m128d z43 = _mm_loadu_pd(&zin[2*((size_t)22*Ls + k)]);
        const __m128d z45 = _mm_loadu_pd(&zin[2*((size_t)23*Ls + k)]);
        const __m128d z47 = _mm_loadu_pd(&zin[2*((size_t)24*Ls + k)]);
        const __m128d z49 = _mm_loadu_pd(&zin[2*((size_t)25*Ls + k)]);
        const __m128d z51 = _mm_loadu_pd(&zin[2*((size_t)26*Ls + k)]);
        const __m128d z53 = _mm_loadu_pd(&zin[2*((size_t)27*Ls + k)]);
        const __m128d z55 = _mm_loadu_pd(&zin[2*((size_t)28*Ls + k)]);
        const __m128d z57 = _mm_loadu_pd(&zin[2*((size_t)29*Ls + k)]);
        const __m128d z59 = _mm_loadu_pd(&zin[2*((size_t)30*Ls + k)]);
        const __m128d z61 = _mm_loadu_pd(&zin[2*((size_t)31*Ls + k)]);
        const __m128d z2 = _mm_fmadd_pd(_mm_loadu_pd(&twp[0]), z1, _mm_mul_pd(_mm_loadu_pd(&twp[4]), _mm_permute_pd(z1, 0x1)));
        const __m128d z4 = _mm_fmadd_pd(_mm_loadu_pd(&twp[8]), z3, _mm_mul_pd(_mm_loadu_pd(&twp[12]), _mm_permute_pd(z3, 0x1)));
        const __m128d z6 = _mm_fmadd_pd(_mm_loadu_pd(&twp[16]), z5, _mm_mul_pd(_mm_loadu_pd(&twp[20]), _mm_permute_pd(z5, 0x1)));
        const __m128d z8 = _mm_fmadd_pd(_mm_loadu_pd(&twp[24]), z7, _mm_mul_pd(_mm_loadu_pd(&twp[28]), _mm_permute_pd(z7, 0x1)));
        const __m128d z10 = _mm_fmadd_pd(_mm_loadu_pd(&twp[32]), z9, _mm_mul_pd(_mm_loadu_pd(&twp[36]), _mm_permute_pd(z9, 0x1)));
        const __m128d z12 = _mm_fmadd_pd(_mm_loadu_pd(&twp[40]), z11, _mm_mul_pd(_mm_loadu_pd(&twp[44]), _mm_permute_pd(z11, 0x1)));
        const __m128d z14 = _mm_fmadd_pd(_mm_loadu_pd(&twp[48]), z13, _mm_mul_pd(_mm_loadu_pd(&twp[52]), _mm_permute_pd(z13, 0x1)));
        const __m128d z16 = _mm_fmadd_pd(_mm_loadu_pd(&twp[56]), z15, _mm_mul_pd(_mm_loadu_pd(&twp[60]), _mm_permute_pd(z15, 0x1)));
        const __m128d z18 = _mm_fmadd_pd(_mm_loadu_pd(&twp[64]), z17, _mm_mul_pd(_mm_loadu_pd(&twp[68]), _mm_permute_pd(z17, 0x1)));
        const __m128d z20 = _mm_fmadd_pd(_mm_loadu_pd(&twp[72]), z19, _mm_mul_pd(_mm_loadu_pd(&twp[76]), _mm_permute_pd(z19, 0x1)));
        const __m128d z22 = _mm_fmadd_pd(_mm_loadu_pd(&twp[80]), z21, _mm_mul_pd(_mm_loadu_pd(&twp[84]), _mm_permute_pd(z21, 0x1)));
        const __m128d z24 = _mm_fmadd_pd(_mm_loadu_pd(&twp[88]), z23, _mm_mul_pd(_mm_loadu_pd(&twp[92]), _mm_permute_pd(z23, 0x1)));
        const __m128d z26 = _mm_fmadd_pd(_mm_loadu_pd(&twp[96]), z25, _mm_mul_pd(_mm_loadu_pd(&twp[100]), _mm_permute_pd(z25, 0x1)));
        const __m128d z28 = _mm_fmadd_pd(_mm_loadu_pd(&twp[104]), z27, _mm_mul_pd(_mm_loadu_pd(&twp[108]), _mm_permute_pd(z27, 0x1)));
        const __m128d z30 = _mm_fmadd_pd(_mm_loadu_pd(&twp[112]), z29, _mm_mul_pd(_mm_loadu_pd(&twp[116]), _mm_permute_pd(z29, 0x1)));
        const __m128d z32 = _mm_fmadd_pd(_mm_loadu_pd(&twp[120]), z31, _mm_mul_pd(_mm_loadu_pd(&twp[124]), _mm_permute_pd(z31, 0x1)));
        const __m128d z63 = _mm_sub_pd(z0, z32);
        const __m128d z64 = _mm_add_pd(z0, z32);
        const __m128d z34 = _mm_fmadd_pd(_mm_loadu_pd(&twp[128]), z33, _mm_mul_pd(_mm_loadu_pd(&twp[132]), _mm_permute_pd(z33, 0x1)));
        const __m128d z151 = _mm_add_pd(z2, z34);
        const __m128d z150 = _mm_sub_pd(z2, z34);
        const __m128d z36 = _mm_fmadd_pd(_mm_loadu_pd(&twp[136]), z35, _mm_mul_pd(_mm_loadu_pd(&twp[140]), _mm_permute_pd(z35, 0x1)));
        const __m128d z95 = _mm_add_pd(z4, z36);
        const __m128d z94 = _mm_sub_pd(z4, z36);
        const __m128d z38 = _mm_fmadd_pd(_mm_loadu_pd(&twp[144]), z37, _mm_mul_pd(_mm_loadu_pd(&twp[148]), _mm_permute_pd(z37, 0x1)));
        const __m128d z182 = _mm_add_pd(z6, z38);
        const __m128d z181 = _mm_sub_pd(z6, z38);
        const __m128d z40 = _mm_fmadd_pd(_mm_loadu_pd(&twp[152]), z39, _mm_mul_pd(_mm_loadu_pd(&twp[156]), _mm_permute_pd(z39, 0x1)));
        const __m128d z72 = _mm_sub_pd(z8, z40);
        const __m128d z73 = _mm_add_pd(z8, z40);
        const __m128d z42 = _mm_fmadd_pd(_mm_loadu_pd(&twp[160]), z41, _mm_mul_pd(_mm_loadu_pd(&twp[164]), _mm_permute_pd(z41, 0x1)));
        const __m128d z159 = _mm_sub_pd(z10, z42);
        const __m128d z160 = _mm_add_pd(z10, z42);
        const __m128d z44 = _mm_fmadd_pd(_mm_loadu_pd(&twp[168]), z43, _mm_mul_pd(_mm_loadu_pd(&twp[172]), _mm_permute_pd(z43, 0x1)));
        const __m128d z103 = _mm_sub_pd(z12, z44);
        const __m128d z104 = _mm_add_pd(z12, z44);
        const __m128d z46 = _mm_fmadd_pd(_mm_loadu_pd(&twp[176]), z45, _mm_mul_pd(_mm_loadu_pd(&twp[180]), _mm_permute_pd(z45, 0x1)));
        const __m128d z190 = _mm_sub_pd(z14, z46);
        const __m128d z191 = _mm_add_pd(z14, z46);
        const __m128d z48 = _mm_fmadd_pd(_mm_loadu_pd(&twp[184]), z47, _mm_mul_pd(_mm_loadu_pd(&twp[188]), _mm_permute_pd(z47, 0x1)));
        const __m128d z65 = _mm_sub_pd(z16, z48);
        const __m128d z66 = _mm_add_pd(z16, z48);
        const __m128d z67 = _mm_sub_pd(z64, z66);
        const __m128d z68 = _mm_add_pd(z64, z66);
        const __m128d z70 = _mm_fmadd_pd(_ZW13_s, _mm_permute_pd(z65, 0x1), z63);
        const __m128d z71 = _mm_fnmadd_pd(_ZW13_s, _mm_permute_pd(z65, 0x1), z63);
        const __m128d z50 = _mm_fmadd_pd(_mm_loadu_pd(&twp[192]), z49, _mm_mul_pd(_mm_loadu_pd(&twp[196]), _mm_permute_pd(z49, 0x1)));
        const __m128d z152 = _mm_sub_pd(z18, z50);
        const __m128d z153 = _mm_add_pd(z18, z50);
        const __m128d z155 = _mm_add_pd(z151, z153);
        const __m128d z154 = _mm_sub_pd(z151, z153);
        const __m128d z157 = _mm_fmadd_pd(_ZW13_s, _mm_permute_pd(z152, 0x1), z150);
        const __m128d z158 = _mm_fnmadd_pd(_ZW13_s, _mm_permute_pd(z152, 0x1), z150);
        const __m128d z52 = _mm_fmadd_pd(_mm_loadu_pd(&twp[200]), z51, _mm_mul_pd(_mm_loadu_pd(&twp[204]), _mm_permute_pd(z51, 0x1)));
        const __m128d z96 = _mm_sub_pd(z20, z52);
        const __m128d z97 = _mm_add_pd(z20, z52);
        const __m128d z98 = _mm_sub_pd(z95, z97);
        const __m128d z99 = _mm_add_pd(z95, z97);
        const __m128d z101 = _mm_fmadd_pd(_ZW13_s, _mm_permute_pd(z96, 0x1), z94);
        const __m128d z102 = _mm_fnmadd_pd(_ZW13_s, _mm_permute_pd(z96, 0x1), z94);
        const __m128d z54 = _mm_fmadd_pd(_mm_loadu_pd(&twp[208]), z53, _mm_mul_pd(_mm_loadu_pd(&twp[212]), _mm_permute_pd(z53, 0x1)));
        const __m128d z183 = _mm_sub_pd(z22, z54);
        const __m128d z184 = _mm_add_pd(z22, z54);
        const __m128d z185 = _mm_sub_pd(z182, z184);
        const __m128d z186 = _mm_add_pd(z182, z184);
        const __m128d z188 = _mm_fmadd_pd(_ZW13_s, _mm_permute_pd(z183, 0x1), z181);
        const __m128d z189 = _mm_fnmadd_pd(_ZW13_s, _mm_permute_pd(z183, 0x1), z181);
        const __m128d z56 = _mm_fmadd_pd(_mm_loadu_pd(&twp[216]), z55, _mm_mul_pd(_mm_loadu_pd(&twp[220]), _mm_permute_pd(z55, 0x1)));
        const __m128d z74 = _mm_sub_pd(z24, z56);
        const __m128d z75 = _mm_add_pd(z24, z56);
        const __m128d z79 = _mm_fmadd_pd(_ZW13_s, _mm_permute_pd(z74, 0x1), z72);
        const __m128d z80 = _mm_fnmadd_pd(_ZW13_s, _mm_permute_pd(z74, 0x1), z72);
        const __m128d z76 = _mm_sub_pd(z73, z75);
        const __m128d z90 = _mm_xor_pd(_mm_permute_pd(z79, 0x1), _M_IM_n);
        const __m128d z77 = _mm_add_pd(z73, z75);
        const __m128d z84 = _mm_fnmadd_pd(_ZW13_s, _mm_permute_pd(z80, 0x1), z80);
        const __m128d z91 = _mm_sub_pd(z90, z79);
        const __m128d z81 = _mm_sub_pd(z68, z77);
        const __m128d z82 = _mm_add_pd(z68, z77);
        const __m128d z85 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z84, z71);
        const __m128d z86 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z84, z71);
        const __m128d z88 = _mm_fmadd_pd(_ZW13_s, _mm_permute_pd(z76, 0x1), z67);
        const __m128d z89 = _mm_fnmadd_pd(_ZW13_s, _mm_permute_pd(z76, 0x1), z67);
        const __m128d z92 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z91, z70);
        const __m128d z93 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z91, z70);
        const __m128d z58 = _mm_fmadd_pd(_mm_loadu_pd(&twp[224]), z57, _mm_mul_pd(_mm_loadu_pd(&twp[228]), _mm_permute_pd(z57, 0x1)));
        const __m128d z161 = _mm_sub_pd(z26, z58);
        const __m128d z162 = _mm_add_pd(z26, z58);
        const __m128d z166 = _mm_fmadd_pd(_ZW13_s, _mm_permute_pd(z161, 0x1), z159);
        const __m128d z167 = _mm_fnmadd_pd(_ZW13_s, _mm_permute_pd(z161, 0x1), z159);
        const __m128d z163 = _mm_sub_pd(z160, z162);
        const __m128d z164 = _mm_add_pd(z160, z162);
        const __m128d z177 = _mm_xor_pd(_mm_permute_pd(z166, 0x1), _M_IM_n);
        const __m128d z168 = _mm_sub_pd(z155, z164);
        const __m128d z171 = _mm_fnmadd_pd(_ZW13_s, _mm_permute_pd(z167, 0x1), z167);
        const __m128d z178 = _mm_sub_pd(z177, z166);
        const __m128d z169 = _mm_add_pd(z155, z164);
        const __m128d z172 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z171, z158);
        const __m128d z173 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z171, z158);
        const __m128d z175 = _mm_fmadd_pd(_ZW13_s, _mm_permute_pd(z163, 0x1), z154);
        const __m128d z176 = _mm_fnmadd_pd(_ZW13_s, _mm_permute_pd(z163, 0x1), z154);
        const __m128d z179 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z178, z157);
        const __m128d z180 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z178, z157);
        const __m128d z60 = _mm_fmadd_pd(_mm_loadu_pd(&twp[232]), z59, _mm_mul_pd(_mm_loadu_pd(&twp[236]), _mm_permute_pd(z59, 0x1)));
        const __m128d z105 = _mm_sub_pd(z28, z60);
        const __m128d z106 = _mm_add_pd(z28, z60);
        const __m128d z107 = _mm_sub_pd(z104, z106);
        const __m128d z110 = _mm_fmadd_pd(_ZW13_s, _mm_permute_pd(z105, 0x1), z103);
        const __m128d z111 = _mm_fnmadd_pd(_ZW13_s, _mm_permute_pd(z105, 0x1), z103);
        const __m128d z121 = _mm_xor_pd(_mm_permute_pd(z110, 0x1), _M_IM_n);
        const __m128d z108 = _mm_add_pd(z104, z106);
        const __m128d z115 = _mm_fnmadd_pd(_ZW13_s, _mm_permute_pd(z111, 0x1), z111);
        const __m128d z119 = _mm_fmadd_pd(_ZW13_s, _mm_permute_pd(z107, 0x1), z98);
        const __m128d z120 = _mm_fnmadd_pd(_ZW13_s, _mm_permute_pd(z107, 0x1), z98);
        const __m128d z122 = _mm_sub_pd(z121, z110);
        const __m128d z112 = _mm_sub_pd(z99, z108);
        const __m128d z116 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z115, z102);
        const __m128d z117 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z115, z102);
        const __m128d z123 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z122, z101);
        const __m128d z124 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z122, z101);
        const __m128d z143 = _mm_xor_pd(_mm_permute_pd(z119, 0x1), _M_IM_n);
        const __m128d z113 = _mm_add_pd(z99, z108);
        const __m128d z127 = _mm_fmadd_pd(_ZW14_c, z117, _mm_mul_pd(_ZW14_s, _mm_permute_pd(z117, 0x1)));
        const __m128d z134 = _mm_fmadd_pd(_ZW15_c, z124, _mm_mul_pd(_ZW15_s, _mm_permute_pd(z124, 0x1)));
        const __m128d z140 = _mm_fmadd_pd(_ZW16_c, z116, _mm_mul_pd(_ZW16_s, _mm_permute_pd(z116, 0x1)));
        const __m128d z147 = _mm_fmadd_pd(_ZW17_c, z123, _mm_mul_pd(_ZW17_s, _mm_permute_pd(z123, 0x1)));
        const __m128d z131 = _mm_fnmadd_pd(_ZW13_s, _mm_permute_pd(z120, 0x1), z120);
        const __m128d z144 = _mm_sub_pd(z143, z119);
        const __m128d z125 = _mm_sub_pd(z82, z113);
        const __m128d z126 = _mm_add_pd(z82, z113);
        const __m128d z128 = _mm_sub_pd(z86, z127);
        const __m128d z129 = _mm_add_pd(z86, z127);
        const __m128d z132 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z131, z89);
        const __m128d z133 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z131, z89);
        const __m128d z135 = _mm_sub_pd(z93, z134);
        const __m128d z136 = _mm_add_pd(z93, z134);
        const __m128d z138 = _mm_fmadd_pd(_ZW13_s, _mm_permute_pd(z112, 0x1), z81);
        const __m128d z139 = _mm_fnmadd_pd(_ZW13_s, _mm_permute_pd(z112, 0x1), z81);
        const __m128d z141 = _mm_sub_pd(z85, z140);
        const __m128d z142 = _mm_add_pd(z85, z140);
        const __m128d z145 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z144, z88);
        const __m128d z146 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z144, z88);
        const __m128d z148 = _mm_sub_pd(z92, z147);
        const __m128d z149 = _mm_add_pd(z92, z147);
        const __m128d z62 = _mm_fmadd_pd(_mm_loadu_pd(&twp[240]), z61, _mm_mul_pd(_mm_loadu_pd(&twp[244]), _mm_permute_pd(z61, 0x1)));
        const __m128d z192 = _mm_sub_pd(z30, z62);
        const __m128d z193 = _mm_add_pd(z30, z62);
        const __m128d z194 = _mm_sub_pd(z191, z193);
        const __m128d z197 = _mm_fmadd_pd(_ZW13_s, _mm_permute_pd(z192, 0x1), z190);
        const __m128d z198 = _mm_fnmadd_pd(_ZW13_s, _mm_permute_pd(z192, 0x1), z190);
        const __m128d z195 = _mm_add_pd(z191, z193);
        const __m128d z208 = _mm_xor_pd(_mm_permute_pd(z197, 0x1), _M_IM_n);
        const __m128d z199 = _mm_sub_pd(z186, z195);
        const __m128d z202 = _mm_fnmadd_pd(_ZW13_s, _mm_permute_pd(z198, 0x1), z198);
        const __m128d z206 = _mm_fmadd_pd(_ZW13_s, _mm_permute_pd(z194, 0x1), z185);
        const __m128d z207 = _mm_fnmadd_pd(_ZW13_s, _mm_permute_pd(z194, 0x1), z185);
        const __m128d z209 = _mm_sub_pd(z208, z197);
        const __m128d z203 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z202, z189);
        const __m128d z204 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z202, z189);
        const __m128d z210 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z209, z188);
        const __m128d z211 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z209, z188);
        const __m128d z230 = _mm_xor_pd(_mm_permute_pd(z206, 0x1), _M_IM_n);
        const __m128d z200 = _mm_add_pd(z186, z195);
        const __m128d z214 = _mm_fmadd_pd(_ZW14_c, z204, _mm_mul_pd(_ZW14_s, _mm_permute_pd(z204, 0x1)));
        const __m128d z221 = _mm_fmadd_pd(_ZW15_c, z211, _mm_mul_pd(_ZW15_s, _mm_permute_pd(z211, 0x1)));
        const __m128d z227 = _mm_fmadd_pd(_ZW16_c, z203, _mm_mul_pd(_ZW16_s, _mm_permute_pd(z203, 0x1)));
        const __m128d z234 = _mm_fmadd_pd(_ZW17_c, z210, _mm_mul_pd(_ZW17_s, _mm_permute_pd(z210, 0x1)));
        const __m128d z218 = _mm_fnmadd_pd(_ZW13_s, _mm_permute_pd(z207, 0x1), z207);
        const __m128d z225 = _mm_fmadd_pd(_ZW13_s, _mm_permute_pd(z199, 0x1), z168);
        const __m128d z226 = _mm_fnmadd_pd(_ZW13_s, _mm_permute_pd(z199, 0x1), z168);
        const __m128d z231 = _mm_sub_pd(z230, z206);
        const __m128d z212 = _mm_sub_pd(z169, z200);
        const __m128d z215 = _mm_sub_pd(z173, z214);
        const __m128d z216 = _mm_add_pd(z173, z214);
        const __m128d z219 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z218, z176);
        const __m128d z220 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z218, z176);
        const __m128d z222 = _mm_sub_pd(z180, z221);
        const __m128d z223 = _mm_add_pd(z180, z221);
        const __m128d z228 = _mm_sub_pd(z172, z227);
        const __m128d z229 = _mm_add_pd(z172, z227);
        const __m128d z232 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z231, z175);
        const __m128d z233 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z231, z175);
        const __m128d z235 = _mm_sub_pd(z179, z234);
        const __m128d z236 = _mm_add_pd(z179, z234);
        const __m128d z273 = _mm_xor_pd(_mm_permute_pd(z225, 0x1), _M_IM_n);
        const __m128d z213 = _mm_add_pd(z169, z200);
        const __m128d z237 = _mm_sub_pd(z126, z213);
        const __m128d z238 = _mm_add_pd(z126, z213);
        const __m128d z239 = _mm_fmadd_pd(_ZW18_c, z216, _mm_mul_pd(_ZW18_s, _mm_permute_pd(z216, 0x1)));
        const __m128d z240 = _mm_sub_pd(z129, z239);
        const __m128d z241 = _mm_add_pd(z129, z239);
        const __m128d z242 = _mm_fmadd_pd(_ZW14_c, z220, _mm_mul_pd(_ZW14_s, _mm_permute_pd(z220, 0x1)));
        const __m128d z243 = _mm_sub_pd(z133, z242);
        const __m128d z244 = _mm_add_pd(z133, z242);
        const __m128d z245 = _mm_fmadd_pd(_ZW19_c, z223, _mm_mul_pd(_ZW19_s, _mm_permute_pd(z223, 0x1)));
        const __m128d z246 = _mm_sub_pd(z136, z245);
        const __m128d z247 = _mm_add_pd(z136, z245);
        const __m128d z252 = _mm_fmadd_pd(_ZW20_c, z229, _mm_mul_pd(_ZW20_s, _mm_permute_pd(z229, 0x1)));
        const __m128d z253 = _mm_sub_pd(z142, z252);
        const __m128d z254 = _mm_add_pd(z142, z252);
        const __m128d z255 = _mm_fmadd_pd(_ZW15_c, z233, _mm_mul_pd(_ZW15_s, _mm_permute_pd(z233, 0x1)));
        const __m128d z256 = _mm_sub_pd(z146, z255);
        const __m128d z257 = _mm_add_pd(z146, z255);
        const __m128d z258 = _mm_fmadd_pd(_ZW21_c, z236, _mm_mul_pd(_ZW21_s, _mm_permute_pd(z236, 0x1)));
        const __m128d z259 = _mm_sub_pd(z149, z258);
        const __m128d z260 = _mm_add_pd(z149, z258);
        const __m128d z262 = _mm_fmadd_pd(_ZW13_s, _mm_permute_pd(z212, 0x1), z125);
        const __m128d z263 = _mm_fnmadd_pd(_ZW13_s, _mm_permute_pd(z212, 0x1), z125);
        const __m128d z264 = _mm_fmadd_pd(_ZW22_c, z215, _mm_mul_pd(_ZW22_s, _mm_permute_pd(z215, 0x1)));
        const __m128d z265 = _mm_sub_pd(z128, z264);
        const __m128d z266 = _mm_add_pd(z128, z264);
        const __m128d z267 = _mm_fmadd_pd(_ZW16_c, z219, _mm_mul_pd(_ZW16_s, _mm_permute_pd(z219, 0x1)));
        const __m128d z268 = _mm_sub_pd(z132, z267);
        const __m128d z269 = _mm_add_pd(z132, z267);
        const __m128d z270 = _mm_fmadd_pd(_ZW23_c, z222, _mm_mul_pd(_ZW23_s, _mm_permute_pd(z222, 0x1)));
        const __m128d z271 = _mm_sub_pd(z135, z270);
        const __m128d z272 = _mm_add_pd(z135, z270);
        const __m128d z277 = _mm_fmadd_pd(_ZW24_c, z228, _mm_mul_pd(_ZW24_s, _mm_permute_pd(z228, 0x1)));
        const __m128d z278 = _mm_sub_pd(z141, z277);
        const __m128d z279 = _mm_add_pd(z141, z277);
        const __m128d z280 = _mm_fmadd_pd(_ZW17_c, z232, _mm_mul_pd(_ZW17_s, _mm_permute_pd(z232, 0x1)));
        const __m128d z281 = _mm_sub_pd(z145, z280);
        const __m128d z282 = _mm_add_pd(z145, z280);
        const __m128d z283 = _mm_fmadd_pd(_ZW25_c, z235, _mm_mul_pd(_ZW25_s, _mm_permute_pd(z235, 0x1)));
        const __m128d z284 = _mm_sub_pd(z148, z283);
        const __m128d z285 = _mm_add_pd(z148, z283);
        const __m128d z249 = _mm_fnmadd_pd(_ZW13_s, _mm_permute_pd(z226, 0x1), z226);
        const __m128d z250 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z249, z139);
        const __m128d z251 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z249, z139);
        const __m128d z274 = _mm_sub_pd(z273, z225);
        const __m128d z275 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z274, z138);
        const __m128d z276 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z274, z138);
        _mm_storeu_pd(&zout[2*((size_t)0*OLs + k)], z238);
        _mm_storeu_pd(&zout[2*((size_t)1*OLs + k)], z241);
        _mm_storeu_pd(&zout[2*((size_t)2*OLs + k)], z244);
        _mm_storeu_pd(&zout[2*((size_t)3*OLs + k)], z247);
        _mm_storeu_pd(&zout[2*((size_t)4*OLs + k)], z251);
        _mm_storeu_pd(&zout[2*((size_t)5*OLs + k)], z254);
        _mm_storeu_pd(&zout[2*((size_t)6*OLs + k)], z257);
        _mm_storeu_pd(&zout[2*((size_t)7*OLs + k)], z260);
        _mm_storeu_pd(&zout[2*((size_t)8*OLs + k)], z263);
        _mm_storeu_pd(&zout[2*((size_t)9*OLs + k)], z266);
        _mm_storeu_pd(&zout[2*((size_t)10*OLs + k)], z269);
        _mm_storeu_pd(&zout[2*((size_t)11*OLs + k)], z272);
        _mm_storeu_pd(&zout[2*((size_t)12*OLs + k)], z276);
        _mm_storeu_pd(&zout[2*((size_t)13*OLs + k)], z279);
        _mm_storeu_pd(&zout[2*((size_t)14*OLs + k)], z282);
        _mm_storeu_pd(&zout[2*((size_t)15*OLs + k)], z285);
        _mm_storeu_pd(&zout[2*((size_t)16*OLs + k)], z237);
        _mm_storeu_pd(&zout[2*((size_t)17*OLs + k)], z240);
        _mm_storeu_pd(&zout[2*((size_t)18*OLs + k)], z243);
        _mm_storeu_pd(&zout[2*((size_t)19*OLs + k)], z246);
        _mm_storeu_pd(&zout[2*((size_t)20*OLs + k)], z250);
        _mm_storeu_pd(&zout[2*((size_t)21*OLs + k)], z253);
        _mm_storeu_pd(&zout[2*((size_t)22*OLs + k)], z256);
        _mm_storeu_pd(&zout[2*((size_t)23*OLs + k)], z259);
        _mm_storeu_pd(&zout[2*((size_t)24*OLs + k)], z262);
        _mm_storeu_pd(&zout[2*((size_t)25*OLs + k)], z265);
        _mm_storeu_pd(&zout[2*((size_t)26*OLs + k)], z268);
        _mm_storeu_pd(&zout[2*((size_t)27*OLs + k)], z271);
        _mm_storeu_pd(&zout[2*((size_t)28*OLs + k)], z275);
        _mm_storeu_pd(&zout[2*((size_t)29*OLs + k)], z278);
        _mm_storeu_pd(&zout[2*((size_t)30*OLs + k)], z281);
        _mm_storeu_pd(&zout[2*((size_t)31*OLs + k)], z284);
    }
}
