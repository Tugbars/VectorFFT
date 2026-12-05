/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix32_z_t2bw32m128_fwd_avx2 - a 32-point forward DFT with twiddles.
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
 *   Blocked, 2 x 16: the kernel takes its transform in two passes inside itself. Pass 1 runs 2
 *   transforms of 16 points, each on the legs of one residue modulo 2, and parks their results in
 *   the array S[] on its stack; pass 2 runs the 16 transforms of 2 points across them, and
 *   stores. A pass holds at most 16 values, where a body of one pass holds 32 and the compiler
 *   moves the excess to and from the stack.
 *   Tangent form: a rotation by a twiddle is taken as cos x (1 + i tan), so that the shear by the
 *   tangent is one fused multiply-add and the cosine is folded into the fused multiply-adds of
 *   the next butterfly. The butterflies then have no add or subtract without a multiply.
 *
 * Figures, one iteration of the main loop: 2 columns
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             252: 92 add/sub, 31 mul, 129 fused multiply-add, 0 sign flips
 *   shuffles               121
 *   loads / stores         126 / 96
 *   values alive at once   20 at most, in the order written
 *   stack, GCC 16.2 -O3    39 stores, 34 reads (whole function, widest registers, S[] included)
 *
 * Made by
 *   gen_radix.exe 32 --cil-t2 --cil-tangent --cil-blocked --cil-split 2.16 --isa avx2 --uarch raptor_lake_avx2 --emit-c
 *   with the environment: VFFT_CX_W32TG=1 VFFT_CX_WING=1 VFFT_CX_ROTFMA=1 VFFT_CX_LAZYLOAD=1 VFFT_CX_LAZYSTORE=1 VFFT_CX_STORE128=1
 */
#include <immintrin.h>
#include <stddef.h>

static const __m256d _M_IM = { 0.0, -0.0, 0.0, -0.0 };  /* negate im lanes: x*(-i) */
static const __m128d _M_IM_n = { 0.0, -0.0 };  /* tail twin */
static const __m256d _ZW0_c = { 1, 1, 1, 1 };
static const __m256d _ZW0_s = { -1, 1, -1, 1 };
static const __m256d _ZW1_c = { 1, 1, 1, 1 };
static const __m256d _ZW1_s = { 0.19891236737965801, -0.19891236737965801, 0.19891236737965801, -0.19891236737965801 };
static const __m256d _ZW10_c = { 1, 1, 1, 1 };
static const __m256d _ZW10_s = { -0.83146961230254524, 0.83146961230254524, -0.83146961230254524, 0.83146961230254524 };
static const __m256d _ZW11_c = { 1, 1, 1, 1 };
static const __m256d _ZW11_s = { -0.70710678118654757, 0.70710678118654757, -0.70710678118654757, 0.70710678118654757 };
static const __m256d _ZW12_c = { 1, 1, 1, 1 };
static const __m256d _ZW12_s = { -0.55557023301960229, 0.55557023301960229, -0.55557023301960229, 0.55557023301960229 };
static const __m256d _ZW13_c = { 1, 1, 1, 1 };
static const __m256d _ZW13_s = { -0.38268343236508984, 0.38268343236508984, -0.38268343236508984, 0.38268343236508984 };
static const __m256d _ZW14_c = { 1, 1, 1, 1 };
static const __m256d _ZW14_s = { -0.19509032201612833, 0.19509032201612833, -0.19509032201612833, 0.19509032201612833 };
static const __m128d _ZW15_c = { 1, 1 };
static const __m128d _ZW15_s = { -1, 1 };
static const __m128d _ZW16_c = { 1, 1 };
static const __m128d _ZW16_s = { 0.19891236737965801, -0.19891236737965801 };
static const __m128d _ZW17_c = { 1, 1 };
static const __m128d _ZW17_s = { 0.41421356237309503, -0.41421356237309503 };
static const __m128d _ZW18_c = { 1, 1 };
static const __m128d _ZW18_s = { 0.66817863791929888, -0.66817863791929888 };
static const __m128d _ZW19_c = { 1, 1 };
static const __m128d _ZW19_s = { 1, -1 };
static const __m256d _ZW2_c = { 1, 1, 1, 1 };
static const __m256d _ZW2_s = { 0.41421356237309503, -0.41421356237309503, 0.41421356237309503, -0.41421356237309503 };
static const __m128d _ZW20_c = { 1, 1 };
static const __m128d _ZW20_s = { 1.4966057626654889, -1.4966057626654889 };
static const __m128d _ZW21_c = { 1, 1 };
static const __m128d _ZW21_s = { 2.4142135623730949, -2.4142135623730949 };
static const __m128d _ZW22_c = { 1, 1 };
static const __m128d _ZW22_s = { 5.0273394921258463, -5.0273394921258463 };
static const __m128d _ZW23_c = { 1, 1 };
static const __m128d _ZW23_s = { -5.0273394921258499, 5.0273394921258499 };
static const __m128d _ZW24_c = { 1, 1 };
static const __m128d _ZW24_s = { -2.4142135623730954, 2.4142135623730954 };
static const __m128d _ZW25_c = { 1, 1 };
static const __m128d _ZW25_s = { -1.4966057626654901, 1.4966057626654901 };
static const __m128d _ZW26_c = { 1, 1 };
static const __m128d _ZW26_s = { -0.66817863791929877, 0.66817863791929877 };
static const __m128d _ZW27_c = { 1, 1 };
static const __m128d _ZW27_s = { -0.4142135623730952, 0.4142135623730952 };
static const __m128d _ZW28_c = { 1, 1 };
static const __m128d _ZW28_s = { -0.19891236737965837, 0.19891236737965837 };
static const __m256d _ZW3_c = { 1, 1, 1, 1 };
static const __m256d _ZW3_s = { 0.66817863791929888, -0.66817863791929888, 0.66817863791929888, -0.66817863791929888 };
static const __m256d _ZW4_c = { 1, 1, 1, 1 };
static const __m256d _ZW4_s = { 1, -1, 1, -1 };
static const __m256d _ZW5_c = { 1, 1, 1, 1 };
static const __m256d _ZW5_s = { 1.4966057626654889, -1.4966057626654889, 1.4966057626654889, -1.4966057626654889 };
static const __m256d _ZW6_c = { 1, 1, 1, 1 };
static const __m256d _ZW6_s = { 2.4142135623730949, -2.4142135623730949, 2.4142135623730949, -2.4142135623730949 };
static const __m256d _ZW7_c = { 1, 1, 1, 1 };
static const __m256d _ZW7_s = { 5.0273394921258463, -5.0273394921258463, 5.0273394921258463, -5.0273394921258463 };
static const __m256d _ZW8_c = { 1, 1, 1, 1 };
static const __m256d _ZW8_s = { -0.98078528040323043, 0.98078528040323043, -0.98078528040323043, 0.98078528040323043 };
static const __m256d _ZW9_c = { 1, 1, 1, 1 };
static const __m256d _ZW9_s = { -0.92387953251128674, 0.92387953251128674, -0.92387953251128674, 0.92387953251128674 };

__attribute__((target("avx2,fma")))
void radix32_z_t2bw32m128_fwd_avx2(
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
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m256d z16 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[8]), z1, _mm256_mul_pd(_mm256_loadu_pd(&twp[12]), _mm256_permute_pd(z1, 0x5)));
        const __m256d z2 = _mm256_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m256d z17 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[24]), z2, _mm256_mul_pd(_mm256_loadu_pd(&twp[28]), _mm256_permute_pd(z2, 0x5)));
        const __m256d z3 = _mm256_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m256d z18 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[40]), z3, _mm256_mul_pd(_mm256_loadu_pd(&twp[44]), _mm256_permute_pd(z3, 0x5)));
        const __m256d z4 = _mm256_loadu_pd(&zin[2*((size_t)8*Ls + k)]);
        const __m256d z19 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[56]), z4, _mm256_mul_pd(_mm256_loadu_pd(&twp[60]), _mm256_permute_pd(z4, 0x5)));
        const __m256d z5 = _mm256_loadu_pd(&zin[2*((size_t)10*Ls + k)]);
        const __m256d z20 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[72]), z5, _mm256_mul_pd(_mm256_loadu_pd(&twp[76]), _mm256_permute_pd(z5, 0x5)));
        const __m256d z6 = _mm256_loadu_pd(&zin[2*((size_t)12*Ls + k)]);
        const __m256d z21 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[88]), z6, _mm256_mul_pd(_mm256_loadu_pd(&twp[92]), _mm256_permute_pd(z6, 0x5)));
        const __m256d z7 = _mm256_loadu_pd(&zin[2*((size_t)14*Ls + k)]);
        const __m256d z22 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[104]), z7, _mm256_mul_pd(_mm256_loadu_pd(&twp[108]), _mm256_permute_pd(z7, 0x5)));
        const __m256d z8 = _mm256_loadu_pd(&zin[2*((size_t)16*Ls + k)]);
        const __m256d z23 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[120]), z8, _mm256_mul_pd(_mm256_loadu_pd(&twp[124]), _mm256_permute_pd(z8, 0x5)));
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m256d z31 = _mm256_add_pd(z0, z23);
        const __m256d z32 = _mm256_sub_pd(z0, z23);
        const __m256d z9 = _mm256_loadu_pd(&zin[2*((size_t)18*Ls + k)]);
        const __m256d z24 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[136]), z9, _mm256_mul_pd(_mm256_loadu_pd(&twp[140]), _mm256_permute_pd(z9, 0x5)));
        const __m256d z41 = _mm256_add_pd(z16, z24);
        const __m256d z42 = _mm256_sub_pd(z16, z24);
        const __m256d z10 = _mm256_loadu_pd(&zin[2*((size_t)20*Ls + k)]);
        const __m256d z25 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[152]), z10, _mm256_mul_pd(_mm256_loadu_pd(&twp[156]), _mm256_permute_pd(z10, 0x5)));
        const __m256d z37 = _mm256_sub_pd(z17, z25);
        const __m256d z38 = _mm256_add_pd(z17, z25);
        const __m256d z11 = _mm256_loadu_pd(&zin[2*((size_t)22*Ls + k)]);
        const __m256d z26 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[168]), z11, _mm256_mul_pd(_mm256_loadu_pd(&twp[172]), _mm256_permute_pd(z11, 0x5)));
        const __m256d z51 = _mm256_add_pd(z26, z18);
        const __m256d z52 = _mm256_sub_pd(z26, z18);
        const __m256d z12 = _mm256_loadu_pd(&zin[2*((size_t)24*Ls + k)]);
        const __m256d z27 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[184]), z12, _mm256_mul_pd(_mm256_loadu_pd(&twp[188]), _mm256_permute_pd(z12, 0x5)));
        const __m256d z34 = _mm256_sub_pd(z19, z27);
        const __m256d z33 = _mm256_add_pd(z19, z27);
        const __m256d z59 = _mm256_sub_pd(z31, z33);
        const __m256d z68 = _mm256_add_pd(z33, z31);
        const __m256d z13 = _mm256_loadu_pd(&zin[2*((size_t)26*Ls + k)]);
        const __m256d z28 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[200]), z13, _mm256_mul_pd(_mm256_loadu_pd(&twp[204]), _mm256_permute_pd(z13, 0x5)));
        const __m256d z43 = _mm256_sub_pd(z20, z28);
        const __m256d z44 = _mm256_add_pd(z28, z20);
        const __m256d z45 = _mm256_sub_pd(z41, z44);
        const __m256d z47 = _mm256_fmadd_pd(_mm256_set1_pd(0.41421356237309503), z42, z43);
        const __m256d z48 = _mm256_fnmadd_pd(_mm256_set1_pd(0.41421356237309503), z43, z42);
        const __m256d z46 = _mm256_add_pd(z41, z44);
        const __m256d z14 = _mm256_loadu_pd(&zin[2*((size_t)28*Ls + k)]);
        const __m256d z29 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[216]), z14, _mm256_mul_pd(_mm256_loadu_pd(&twp[220]), _mm256_permute_pd(z14, 0x5)));
        const __m256d z36 = _mm256_sub_pd(z29, z21);
        const __m256d z35 = _mm256_add_pd(z21, z29);
        const __m256d z40 = _mm256_sub_pd(z36, z37);
        const __m256d z39 = _mm256_add_pd(z36, z37);
        const __m256d z62 = _mm256_sub_pd(z35, z38);
        const __m256d z78 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z40, z34);
        const __m256d z88 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z40, z34);
        const __m256d z72 = _mm256_add_pd(z38, z35);
        const __m256d z73 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z39, z32);
        const __m256d z74 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z39, z32);
        const __m256d z91 = _mm256_add_pd(z68, z72);
        const __m256d z92 = _mm256_sub_pd(z68, z72);
        const __m256d z15 = _mm256_loadu_pd(&zin[2*((size_t)30*Ls + k)]);
        const __m256d z30 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[232]), z15, _mm256_mul_pd(_mm256_loadu_pd(&twp[236]), _mm256_permute_pd(z15, 0x5)));
        const __m256d z49 = _mm256_sub_pd(z30, z22);
        const __m256d z50 = _mm256_add_pd(z30, z22);
        const __m256d z54 = _mm256_sub_pd(z50, z51);
        const __m256d z55 = _mm256_fnmadd_pd(_mm256_set1_pd(0.41421356237309503), z52, z49);
        const __m256d z56 = _mm256_fmadd_pd(_mm256_set1_pd(0.41421356237309503), z49, z52);
        const __m256d z53 = _mm256_add_pd(z51, z50);
        const __m256d z57 = _mm256_sub_pd(z54, z45);
        const __m256d z79 = _mm256_sub_pd(z55, z48);
        const __m256d z86 = _mm256_sub_pd(z47, z56);
        const __m256d z58 = _mm256_add_pd(z45, z54);
        const __m256d z63 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z57, z62);
        const __m256d z64 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z57, z62);
        const __m256d z75 = _mm256_add_pd(z56, z47);
        const __m256d z80 = _mm256_fnmadd_pd(_mm256_set1_pd(0.92387953251128674), z79, z78);
        const __m256d z81 = _mm256_fmadd_pd(_mm256_set1_pd(0.92387953251128674), z79, z78);
        const __m256d z90 = _mm256_add_pd(z55, z48);
        const __m256d z94 = _mm256_sub_pd(z53, z46);
        const __m256d z96 = _mm256_addsub_pd(z92, _mm256_permute_pd(z94, 0x5));
        const __m256d z102 = _mm256_fnmadd_pd(_mm256_set1_pd(0.92387953251128674), z86, z88);
        const __m256d z103 = _mm256_fmadd_pd(_mm256_set1_pd(0.92387953251128674), z86, z88);
        const __m256d z60 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z58, z59);
        const __m256d z69 = _mm256_addsub_pd(z60, _mm256_permute_pd(z63, 0x5));
        const __m256d z61 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z58, z59);
        const __m256d z67 = _mm256_addsub_pd(z61, _mm256_permute_pd(z64, 0x5));
        const __m256d z66 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z63, 0x5), z60);
        const __m256d z71 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z64, 0x5), z61);
        const __m256d z76 = _mm256_fnmadd_pd(_mm256_set1_pd(0.92387953251128674), z75, z73);
        const __m256d z87 = _mm256_addsub_pd(z76, _mm256_permute_pd(z80, 0x5));
        const __m256d z77 = _mm256_fmadd_pd(_mm256_set1_pd(0.92387953251128674), z75, z73);
        const __m256d z89 = _mm256_addsub_pd(z77, _mm256_permute_pd(z81, 0x5));
        const __m256d z83 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z80, 0x5), z76);
        const __m256d z85 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z81, 0x5), z77);
        const __m256d z93 = _mm256_add_pd(z46, z53);
        const __m256d z95 = _mm256_sub_pd(z91, z93);
        const __m256d z97 = _mm256_add_pd(z91, z93);
        const __m256d z99 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z94, 0x5), z92);
        const __m256d z100 = _mm256_fnmadd_pd(_mm256_set1_pd(0.92387953251128674), z90, z74);
        const __m256d z107 = _mm256_addsub_pd(z100, _mm256_permute_pd(z102, 0x5));
        const __m256d z101 = _mm256_fmadd_pd(_mm256_set1_pd(0.92387953251128674), z90, z74);
        const __m256d z106 = _mm256_addsub_pd(z101, _mm256_permute_pd(z103, 0x5));
        const __m256d z105 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z102, 0x5), z100);
        const __m256d z109 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z103, 0x5), z101);
        _mm256_storeu_pd(&S[0], z97);
        _mm256_storeu_pd(&S[4], z109);
        _mm256_storeu_pd(&S[8], z67);
        _mm256_storeu_pd(&S[12], z89);
        _mm256_storeu_pd(&S[16], z96);
        _mm256_storeu_pd(&S[20], z83);
        _mm256_storeu_pd(&S[24], z66);
        _mm256_storeu_pd(&S[28], z107);
        _mm256_storeu_pd(&S[32], z95);
        _mm256_storeu_pd(&S[36], z105);
        _mm256_storeu_pd(&S[40], z69);
        _mm256_storeu_pd(&S[44], z87);
        _mm256_storeu_pd(&S[48], z99);
        _mm256_storeu_pd(&S[52], z85);
        _mm256_storeu_pd(&S[56], z71);
        _mm256_storeu_pd(&S[60], z106);
        }
        { /* PASS 1.1: legs {a*2+1} -> S[16..31] */
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m256d z16 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[0]), z0, _mm256_mul_pd(_mm256_loadu_pd(&twp[4]), _mm256_permute_pd(z0, 0x5)));
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m256d z17 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[16]), z1, _mm256_mul_pd(_mm256_loadu_pd(&twp[20]), _mm256_permute_pd(z1, 0x5)));
        const __m256d z2 = _mm256_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m256d z18 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[32]), z2, _mm256_mul_pd(_mm256_loadu_pd(&twp[36]), _mm256_permute_pd(z2, 0x5)));
        const __m256d z3 = _mm256_loadu_pd(&zin[2*((size_t)7*Ls + k)]);
        const __m256d z19 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[48]), z3, _mm256_mul_pd(_mm256_loadu_pd(&twp[52]), _mm256_permute_pd(z3, 0x5)));
        const __m256d z4 = _mm256_loadu_pd(&zin[2*((size_t)9*Ls + k)]);
        const __m256d z20 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[64]), z4, _mm256_mul_pd(_mm256_loadu_pd(&twp[68]), _mm256_permute_pd(z4, 0x5)));
        const __m256d z5 = _mm256_loadu_pd(&zin[2*((size_t)11*Ls + k)]);
        const __m256d z21 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[80]), z5, _mm256_mul_pd(_mm256_loadu_pd(&twp[84]), _mm256_permute_pd(z5, 0x5)));
        const __m256d z6 = _mm256_loadu_pd(&zin[2*((size_t)13*Ls + k)]);
        const __m256d z22 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[96]), z6, _mm256_mul_pd(_mm256_loadu_pd(&twp[100]), _mm256_permute_pd(z6, 0x5)));
        const __m256d z7 = _mm256_loadu_pd(&zin[2*((size_t)15*Ls + k)]);
        const __m256d z23 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[112]), z7, _mm256_mul_pd(_mm256_loadu_pd(&twp[116]), _mm256_permute_pd(z7, 0x5)));
        const __m256d z8 = _mm256_loadu_pd(&zin[2*((size_t)17*Ls + k)]);
        const __m256d z24 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[128]), z8, _mm256_mul_pd(_mm256_loadu_pd(&twp[132]), _mm256_permute_pd(z8, 0x5)));
        const __m256d z32 = _mm256_add_pd(z16, z24);
        const __m256d z33 = _mm256_sub_pd(z16, z24);
        const __m256d z9 = _mm256_loadu_pd(&zin[2*((size_t)19*Ls + k)]);
        const __m256d z25 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[144]), z9, _mm256_mul_pd(_mm256_loadu_pd(&twp[148]), _mm256_permute_pd(z9, 0x5)));
        const __m256d z42 = _mm256_add_pd(z17, z25);
        const __m256d z43 = _mm256_sub_pd(z17, z25);
        const __m256d z10 = _mm256_loadu_pd(&zin[2*((size_t)21*Ls + k)]);
        const __m256d z26 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[160]), z10, _mm256_mul_pd(_mm256_loadu_pd(&twp[164]), _mm256_permute_pd(z10, 0x5)));
        const __m256d z38 = _mm256_sub_pd(z18, z26);
        const __m256d z39 = _mm256_add_pd(z18, z26);
        const __m256d z11 = _mm256_loadu_pd(&zin[2*((size_t)23*Ls + k)]);
        const __m256d z27 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[176]), z11, _mm256_mul_pd(_mm256_loadu_pd(&twp[180]), _mm256_permute_pd(z11, 0x5)));
        const __m256d z52 = _mm256_add_pd(z27, z19);
        const __m256d z53 = _mm256_sub_pd(z27, z19);
        const __m256d z12 = _mm256_loadu_pd(&zin[2*((size_t)25*Ls + k)]);
        const __m256d z28 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[192]), z12, _mm256_mul_pd(_mm256_loadu_pd(&twp[196]), _mm256_permute_pd(z12, 0x5)));
        const __m256d z35 = _mm256_sub_pd(z20, z28);
        const __m256d z34 = _mm256_add_pd(z20, z28);
        const __m256d z60 = _mm256_sub_pd(z32, z34);
        const __m256d z69 = _mm256_add_pd(z34, z32);
        const __m256d z13 = _mm256_loadu_pd(&zin[2*((size_t)27*Ls + k)]);
        const __m256d z29 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[208]), z13, _mm256_mul_pd(_mm256_loadu_pd(&twp[212]), _mm256_permute_pd(z13, 0x5)));
        const __m256d z44 = _mm256_sub_pd(z21, z29);
        const __m256d z45 = _mm256_add_pd(z29, z21);
        const __m256d z46 = _mm256_sub_pd(z42, z45);
        const __m256d z48 = _mm256_fmadd_pd(_mm256_set1_pd(0.41421356237309503), z43, z44);
        const __m256d z49 = _mm256_fnmadd_pd(_mm256_set1_pd(0.41421356237309503), z44, z43);
        const __m256d z47 = _mm256_add_pd(z42, z45);
        const __m256d z14 = _mm256_loadu_pd(&zin[2*((size_t)29*Ls + k)]);
        const __m256d z30 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[224]), z14, _mm256_mul_pd(_mm256_loadu_pd(&twp[228]), _mm256_permute_pd(z14, 0x5)));
        const __m256d z37 = _mm256_sub_pd(z30, z22);
        const __m256d z36 = _mm256_add_pd(z22, z30);
        const __m256d z41 = _mm256_sub_pd(z37, z38);
        const __m256d z40 = _mm256_add_pd(z37, z38);
        const __m256d z63 = _mm256_sub_pd(z36, z39);
        const __m256d z79 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z41, z35);
        const __m256d z89 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z41, z35);
        const __m256d z73 = _mm256_add_pd(z39, z36);
        const __m256d z74 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z40, z33);
        const __m256d z75 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z40, z33);
        const __m256d z92 = _mm256_add_pd(z69, z73);
        const __m256d z93 = _mm256_sub_pd(z69, z73);
        const __m256d z15 = _mm256_loadu_pd(&zin[2*((size_t)31*Ls + k)]);
        const __m256d z31 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[240]), z15, _mm256_mul_pd(_mm256_loadu_pd(&twp[244]), _mm256_permute_pd(z15, 0x5)));
        const __m256d z50 = _mm256_sub_pd(z31, z23);
        const __m256d z51 = _mm256_add_pd(z31, z23);
        const __m256d z55 = _mm256_sub_pd(z51, z52);
        const __m256d z56 = _mm256_fnmadd_pd(_mm256_set1_pd(0.41421356237309503), z53, z50);
        const __m256d z57 = _mm256_fmadd_pd(_mm256_set1_pd(0.41421356237309503), z50, z53);
        const __m256d z54 = _mm256_add_pd(z52, z51);
        const __m256d z58 = _mm256_sub_pd(z55, z46);
        const __m256d z80 = _mm256_sub_pd(z56, z49);
        const __m256d z87 = _mm256_sub_pd(z48, z57);
        const __m256d z59 = _mm256_add_pd(z46, z55);
        const __m256d z64 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z58, z63);
        const __m256d z65 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z58, z63);
        const __m256d z76 = _mm256_add_pd(z57, z48);
        const __m256d z81 = _mm256_fnmadd_pd(_mm256_set1_pd(0.92387953251128674), z80, z79);
        const __m256d z82 = _mm256_fmadd_pd(_mm256_set1_pd(0.92387953251128674), z80, z79);
        const __m256d z91 = _mm256_add_pd(z56, z49);
        const __m256d z95 = _mm256_sub_pd(z54, z47);
        const __m256d z97 = _mm256_addsub_pd(z93, _mm256_permute_pd(z95, 0x5));
        const __m256d z103 = _mm256_fnmadd_pd(_mm256_set1_pd(0.92387953251128674), z87, z89);
        const __m256d z104 = _mm256_fmadd_pd(_mm256_set1_pd(0.92387953251128674), z87, z89);
        const __m256d z61 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z59, z60);
        const __m256d z70 = _mm256_addsub_pd(z61, _mm256_permute_pd(z64, 0x5));
        const __m256d z62 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z59, z60);
        const __m256d z68 = _mm256_addsub_pd(z62, _mm256_permute_pd(z65, 0x5));
        const __m256d z67 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z64, 0x5), z61);
        const __m256d z72 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z65, 0x5), z62);
        const __m256d z77 = _mm256_fnmadd_pd(_mm256_set1_pd(0.92387953251128674), z76, z74);
        const __m256d z88 = _mm256_addsub_pd(z77, _mm256_permute_pd(z81, 0x5));
        const __m256d z78 = _mm256_fmadd_pd(_mm256_set1_pd(0.92387953251128674), z76, z74);
        const __m256d z90 = _mm256_addsub_pd(z78, _mm256_permute_pd(z82, 0x5));
        const __m256d z84 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z81, 0x5), z77);
        const __m256d z86 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z82, 0x5), z78);
        const __m256d z94 = _mm256_add_pd(z47, z54);
        const __m256d z96 = _mm256_sub_pd(z92, z94);
        const __m256d z98 = _mm256_add_pd(z92, z94);
        const __m256d z100 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z95, 0x5), z93);
        const __m256d z101 = _mm256_fnmadd_pd(_mm256_set1_pd(0.92387953251128674), z91, z75);
        const __m256d z108 = _mm256_addsub_pd(z101, _mm256_permute_pd(z103, 0x5));
        const __m256d z102 = _mm256_fmadd_pd(_mm256_set1_pd(0.92387953251128674), z91, z75);
        const __m256d z107 = _mm256_addsub_pd(z102, _mm256_permute_pd(z104, 0x5));
        const __m256d z106 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z103, 0x5), z101);
        const __m256d z110 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z104, 0x5), z102);
        _mm256_storeu_pd(&S[64], z98);
        _mm256_storeu_pd(&S[68], z110);
        _mm256_storeu_pd(&S[72], z68);
        _mm256_storeu_pd(&S[76], z90);
        _mm256_storeu_pd(&S[80], z97);
        _mm256_storeu_pd(&S[84], z84);
        _mm256_storeu_pd(&S[88], z67);
        _mm256_storeu_pd(&S[92], z108);
        _mm256_storeu_pd(&S[96], z96);
        _mm256_storeu_pd(&S[100], z106);
        _mm256_storeu_pd(&S[104], z70);
        _mm256_storeu_pd(&S[108], z88);
        _mm256_storeu_pd(&S[112], z100);
        _mm256_storeu_pd(&S[116], z86);
        _mm256_storeu_pd(&S[120], z72);
        _mm256_storeu_pd(&S[124], z107);
        }
        { /* PASS 2.0: S[i*16+0] -> X[0 + 16*k2] */
        const __m256d z0 = _mm256_loadu_pd(&S[0]);
        const __m256d z1 = _mm256_loadu_pd(&S[64]);
        const __m256d z2 = _mm256_sub_pd(z0, z1);
        const __m256d z3 = _mm256_add_pd(z0, z1);
        _mm_storeu_pd(&zout[2*((size_t)0*OLs + k)], _mm256_castpd256_pd128(z3)); _mm_storeu_pd(&zout[2*((size_t)0*OLs + k)] + 2, _mm256_extractf128_pd(z3, 1));
        _mm_storeu_pd(&zout[2*((size_t)16*OLs + k)], _mm256_castpd256_pd128(z2)); _mm_storeu_pd(&zout[2*((size_t)16*OLs + k)] + 2, _mm256_extractf128_pd(z2, 1));
        }
        { /* PASS 2.1: S[i*16+1] -> X[1 + 16*k2] */
        const __m256d z1 = _mm256_loadu_pd(&S[68]);
        const __m256d z2 = _mm256_fmadd_pd(_ZW1_s, _mm256_permute_pd(z1, 0x5), z1);
        const __m256d z0 = _mm256_loadu_pd(&S[4]);
        const __m256d z3 = _mm256_fnmadd_pd(_mm256_set1_pd(0.98078528040323043), z2, z0);
        const __m256d z4 = _mm256_fmadd_pd(_mm256_set1_pd(0.98078528040323043), z2, z0);
        _mm_storeu_pd(&zout[2*((size_t)1*OLs + k)], _mm256_castpd256_pd128(z4)); _mm_storeu_pd(&zout[2*((size_t)1*OLs + k)] + 2, _mm256_extractf128_pd(z4, 1));
        _mm_storeu_pd(&zout[2*((size_t)17*OLs + k)], _mm256_castpd256_pd128(z3)); _mm_storeu_pd(&zout[2*((size_t)17*OLs + k)] + 2, _mm256_extractf128_pd(z3, 1));
        }
        { /* PASS 2.2: S[i*16+2] -> X[2 + 16*k2] */
        const __m256d z1 = _mm256_loadu_pd(&S[72]);
        const __m256d z2 = _mm256_fmadd_pd(_ZW2_s, _mm256_permute_pd(z1, 0x5), z1);
        const __m256d z0 = _mm256_loadu_pd(&S[8]);
        const __m256d z3 = _mm256_fnmadd_pd(_mm256_set1_pd(0.92387953251128674), z2, z0);
        const __m256d z4 = _mm256_fmadd_pd(_mm256_set1_pd(0.92387953251128674), z2, z0);
        _mm_storeu_pd(&zout[2*((size_t)2*OLs + k)], _mm256_castpd256_pd128(z4)); _mm_storeu_pd(&zout[2*((size_t)2*OLs + k)] + 2, _mm256_extractf128_pd(z4, 1));
        _mm_storeu_pd(&zout[2*((size_t)18*OLs + k)], _mm256_castpd256_pd128(z3)); _mm_storeu_pd(&zout[2*((size_t)18*OLs + k)] + 2, _mm256_extractf128_pd(z3, 1));
        }
        { /* PASS 2.3: S[i*16+3] -> X[3 + 16*k2] */
        const __m256d z1 = _mm256_loadu_pd(&S[76]);
        const __m256d z2 = _mm256_fmadd_pd(_ZW3_s, _mm256_permute_pd(z1, 0x5), z1);
        const __m256d z0 = _mm256_loadu_pd(&S[12]);
        const __m256d z3 = _mm256_fnmadd_pd(_mm256_set1_pd(0.83146961230254524), z2, z0);
        const __m256d z4 = _mm256_fmadd_pd(_mm256_set1_pd(0.83146961230254524), z2, z0);
        _mm_storeu_pd(&zout[2*((size_t)3*OLs + k)], _mm256_castpd256_pd128(z4)); _mm_storeu_pd(&zout[2*((size_t)3*OLs + k)] + 2, _mm256_extractf128_pd(z4, 1));
        _mm_storeu_pd(&zout[2*((size_t)19*OLs + k)], _mm256_castpd256_pd128(z3)); _mm_storeu_pd(&zout[2*((size_t)19*OLs + k)] + 2, _mm256_extractf128_pd(z3, 1));
        }
        { /* PASS 2.4: S[i*16+4] -> X[4 + 16*k2] */
        const __m256d z1 = _mm256_loadu_pd(&S[80]);
        const __m256d z2 = _mm256_fmadd_pd(_ZW4_s, _mm256_permute_pd(z1, 0x5), z1);
        const __m256d z0 = _mm256_loadu_pd(&S[16]);
        const __m256d z3 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z2, z0);
        const __m256d z4 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z2, z0);
        _mm_storeu_pd(&zout[2*((size_t)4*OLs + k)], _mm256_castpd256_pd128(z4)); _mm_storeu_pd(&zout[2*((size_t)4*OLs + k)] + 2, _mm256_extractf128_pd(z4, 1));
        _mm_storeu_pd(&zout[2*((size_t)20*OLs + k)], _mm256_castpd256_pd128(z3)); _mm_storeu_pd(&zout[2*((size_t)20*OLs + k)] + 2, _mm256_extractf128_pd(z3, 1));
        }
        { /* PASS 2.5: S[i*16+5] -> X[5 + 16*k2] */
        const __m256d z1 = _mm256_loadu_pd(&S[84]);
        const __m256d z2 = _mm256_fmadd_pd(_ZW5_s, _mm256_permute_pd(z1, 0x5), z1);
        const __m256d z0 = _mm256_loadu_pd(&S[20]);
        const __m256d z3 = _mm256_fnmadd_pd(_mm256_set1_pd(0.55557023301960229), z2, z0);
        const __m256d z4 = _mm256_fmadd_pd(_mm256_set1_pd(0.55557023301960229), z2, z0);
        _mm_storeu_pd(&zout[2*((size_t)5*OLs + k)], _mm256_castpd256_pd128(z4)); _mm_storeu_pd(&zout[2*((size_t)5*OLs + k)] + 2, _mm256_extractf128_pd(z4, 1));
        _mm_storeu_pd(&zout[2*((size_t)21*OLs + k)], _mm256_castpd256_pd128(z3)); _mm_storeu_pd(&zout[2*((size_t)21*OLs + k)] + 2, _mm256_extractf128_pd(z3, 1));
        }
        { /* PASS 2.6: S[i*16+6] -> X[6 + 16*k2] */
        const __m256d z1 = _mm256_loadu_pd(&S[88]);
        const __m256d z2 = _mm256_fmadd_pd(_ZW6_s, _mm256_permute_pd(z1, 0x5), z1);
        const __m256d z0 = _mm256_loadu_pd(&S[24]);
        const __m256d z3 = _mm256_fnmadd_pd(_mm256_set1_pd(0.38268343236508984), z2, z0);
        const __m256d z4 = _mm256_fmadd_pd(_mm256_set1_pd(0.38268343236508984), z2, z0);
        _mm_storeu_pd(&zout[2*((size_t)6*OLs + k)], _mm256_castpd256_pd128(z4)); _mm_storeu_pd(&zout[2*((size_t)6*OLs + k)] + 2, _mm256_extractf128_pd(z4, 1));
        _mm_storeu_pd(&zout[2*((size_t)22*OLs + k)], _mm256_castpd256_pd128(z3)); _mm_storeu_pd(&zout[2*((size_t)22*OLs + k)] + 2, _mm256_extractf128_pd(z3, 1));
        }
        { /* PASS 2.7: S[i*16+7] -> X[7 + 16*k2] */
        const __m256d z1 = _mm256_loadu_pd(&S[92]);
        const __m256d z2 = _mm256_fmadd_pd(_ZW7_s, _mm256_permute_pd(z1, 0x5), z1);
        const __m256d z0 = _mm256_loadu_pd(&S[28]);
        const __m256d z3 = _mm256_fnmadd_pd(_mm256_set1_pd(0.19509032201612833), z2, z0);
        const __m256d z4 = _mm256_fmadd_pd(_mm256_set1_pd(0.19509032201612833), z2, z0);
        _mm_storeu_pd(&zout[2*((size_t)7*OLs + k)], _mm256_castpd256_pd128(z4)); _mm_storeu_pd(&zout[2*((size_t)7*OLs + k)] + 2, _mm256_extractf128_pd(z4, 1));
        _mm_storeu_pd(&zout[2*((size_t)23*OLs + k)], _mm256_castpd256_pd128(z3)); _mm_storeu_pd(&zout[2*((size_t)23*OLs + k)] + 2, _mm256_extractf128_pd(z3, 1));
        }
        { /* PASS 2.8: S[i*16+8] -> X[8 + 16*k2] */
        const __m256d z1 = _mm256_loadu_pd(&S[96]);
        const __m256d z0 = _mm256_loadu_pd(&S[32]);
        const __m256d z3 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z1, 0x5), z0);
        const __m256d z4 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z1, 0x5), z0);
        _mm_storeu_pd(&zout[2*((size_t)8*OLs + k)], _mm256_castpd256_pd128(z4)); _mm_storeu_pd(&zout[2*((size_t)8*OLs + k)] + 2, _mm256_extractf128_pd(z4, 1));
        _mm_storeu_pd(&zout[2*((size_t)24*OLs + k)], _mm256_castpd256_pd128(z3)); _mm_storeu_pd(&zout[2*((size_t)24*OLs + k)] + 2, _mm256_extractf128_pd(z3, 1));
        }
        { /* PASS 2.9: S[i*16+9] -> X[9 + 16*k2] */
        const __m256d z1 = _mm256_loadu_pd(&S[100]);
        const __m256d z2 = _mm256_fmadd_pd(_ZW1_s, _mm256_permute_pd(z1, 0x5), z1);
        const __m256d z0 = _mm256_loadu_pd(&S[36]);
        const __m256d z4 = _mm256_fmadd_pd(_ZW8_s, _mm256_permute_pd(z2, 0x5), z0);
        const __m256d z5 = _mm256_fnmadd_pd(_ZW8_s, _mm256_permute_pd(z2, 0x5), z0);
        _mm_storeu_pd(&zout[2*((size_t)9*OLs + k)], _mm256_castpd256_pd128(z5)); _mm_storeu_pd(&zout[2*((size_t)9*OLs + k)] + 2, _mm256_extractf128_pd(z5, 1));
        _mm_storeu_pd(&zout[2*((size_t)25*OLs + k)], _mm256_castpd256_pd128(z4)); _mm_storeu_pd(&zout[2*((size_t)25*OLs + k)] + 2, _mm256_extractf128_pd(z4, 1));
        }
        { /* PASS 2.10: S[i*16+10] -> X[10 + 16*k2] */
        const __m256d z1 = _mm256_loadu_pd(&S[104]);
        const __m256d z2 = _mm256_fmadd_pd(_ZW2_s, _mm256_permute_pd(z1, 0x5), z1);
        const __m256d z0 = _mm256_loadu_pd(&S[40]);
        const __m256d z4 = _mm256_fmadd_pd(_ZW9_s, _mm256_permute_pd(z2, 0x5), z0);
        const __m256d z5 = _mm256_fnmadd_pd(_ZW9_s, _mm256_permute_pd(z2, 0x5), z0);
        _mm_storeu_pd(&zout[2*((size_t)10*OLs + k)], _mm256_castpd256_pd128(z5)); _mm_storeu_pd(&zout[2*((size_t)10*OLs + k)] + 2, _mm256_extractf128_pd(z5, 1));
        _mm_storeu_pd(&zout[2*((size_t)26*OLs + k)], _mm256_castpd256_pd128(z4)); _mm_storeu_pd(&zout[2*((size_t)26*OLs + k)] + 2, _mm256_extractf128_pd(z4, 1));
        }
        { /* PASS 2.11: S[i*16+11] -> X[11 + 16*k2] */
        const __m256d z1 = _mm256_loadu_pd(&S[108]);
        const __m256d z2 = _mm256_fmadd_pd(_ZW3_s, _mm256_permute_pd(z1, 0x5), z1);
        const __m256d z0 = _mm256_loadu_pd(&S[44]);
        const __m256d z4 = _mm256_fmadd_pd(_ZW10_s, _mm256_permute_pd(z2, 0x5), z0);
        const __m256d z5 = _mm256_fnmadd_pd(_ZW10_s, _mm256_permute_pd(z2, 0x5), z0);
        _mm_storeu_pd(&zout[2*((size_t)11*OLs + k)], _mm256_castpd256_pd128(z5)); _mm_storeu_pd(&zout[2*((size_t)11*OLs + k)] + 2, _mm256_extractf128_pd(z5, 1));
        _mm_storeu_pd(&zout[2*((size_t)27*OLs + k)], _mm256_castpd256_pd128(z4)); _mm_storeu_pd(&zout[2*((size_t)27*OLs + k)] + 2, _mm256_extractf128_pd(z4, 1));
        }
        { /* PASS 2.12: S[i*16+12] -> X[12 + 16*k2] */
        const __m256d z1 = _mm256_loadu_pd(&S[112]);
        const __m256d z2 = _mm256_fmadd_pd(_ZW4_s, _mm256_permute_pd(z1, 0x5), z1);
        const __m256d z0 = _mm256_loadu_pd(&S[48]);
        const __m256d z4 = _mm256_fmadd_pd(_ZW11_s, _mm256_permute_pd(z2, 0x5), z0);
        const __m256d z5 = _mm256_fnmadd_pd(_ZW11_s, _mm256_permute_pd(z2, 0x5), z0);
        _mm_storeu_pd(&zout[2*((size_t)12*OLs + k)], _mm256_castpd256_pd128(z5)); _mm_storeu_pd(&zout[2*((size_t)12*OLs + k)] + 2, _mm256_extractf128_pd(z5, 1));
        _mm_storeu_pd(&zout[2*((size_t)28*OLs + k)], _mm256_castpd256_pd128(z4)); _mm_storeu_pd(&zout[2*((size_t)28*OLs + k)] + 2, _mm256_extractf128_pd(z4, 1));
        }
        { /* PASS 2.13: S[i*16+13] -> X[13 + 16*k2] */
        const __m256d z1 = _mm256_loadu_pd(&S[116]);
        const __m256d z2 = _mm256_fmadd_pd(_ZW5_s, _mm256_permute_pd(z1, 0x5), z1);
        const __m256d z0 = _mm256_loadu_pd(&S[52]);
        const __m256d z4 = _mm256_fmadd_pd(_ZW12_s, _mm256_permute_pd(z2, 0x5), z0);
        const __m256d z5 = _mm256_fnmadd_pd(_ZW12_s, _mm256_permute_pd(z2, 0x5), z0);
        _mm_storeu_pd(&zout[2*((size_t)13*OLs + k)], _mm256_castpd256_pd128(z5)); _mm_storeu_pd(&zout[2*((size_t)13*OLs + k)] + 2, _mm256_extractf128_pd(z5, 1));
        _mm_storeu_pd(&zout[2*((size_t)29*OLs + k)], _mm256_castpd256_pd128(z4)); _mm_storeu_pd(&zout[2*((size_t)29*OLs + k)] + 2, _mm256_extractf128_pd(z4, 1));
        }
        { /* PASS 2.14: S[i*16+14] -> X[14 + 16*k2] */
        const __m256d z1 = _mm256_loadu_pd(&S[120]);
        const __m256d z2 = _mm256_fmadd_pd(_ZW6_s, _mm256_permute_pd(z1, 0x5), z1);
        const __m256d z0 = _mm256_loadu_pd(&S[56]);
        const __m256d z4 = _mm256_fmadd_pd(_ZW13_s, _mm256_permute_pd(z2, 0x5), z0);
        const __m256d z5 = _mm256_fnmadd_pd(_ZW13_s, _mm256_permute_pd(z2, 0x5), z0);
        _mm_storeu_pd(&zout[2*((size_t)14*OLs + k)], _mm256_castpd256_pd128(z5)); _mm_storeu_pd(&zout[2*((size_t)14*OLs + k)] + 2, _mm256_extractf128_pd(z5, 1));
        _mm_storeu_pd(&zout[2*((size_t)30*OLs + k)], _mm256_castpd256_pd128(z4)); _mm_storeu_pd(&zout[2*((size_t)30*OLs + k)] + 2, _mm256_extractf128_pd(z4, 1));
        }
        { /* PASS 2.15: S[i*16+15] -> X[15 + 16*k2] */
        const __m256d z1 = _mm256_loadu_pd(&S[124]);
        const __m256d z2 = _mm256_fmadd_pd(_ZW7_s, _mm256_permute_pd(z1, 0x5), z1);
        const __m256d z0 = _mm256_loadu_pd(&S[60]);
        const __m256d z4 = _mm256_fmadd_pd(_ZW14_s, _mm256_permute_pd(z2, 0x5), z0);
        const __m256d z5 = _mm256_fnmadd_pd(_ZW14_s, _mm256_permute_pd(z2, 0x5), z0);
        _mm_storeu_pd(&zout[2*((size_t)15*OLs + k)], _mm256_castpd256_pd128(z5)); _mm_storeu_pd(&zout[2*((size_t)15*OLs + k)] + 2, _mm256_extractf128_pd(z5, 1));
        _mm_storeu_pd(&zout[2*((size_t)31*OLs + k)], _mm256_castpd256_pd128(z4)); _mm_storeu_pd(&zout[2*((size_t)31*OLs + k)] + 2, _mm256_extractf128_pd(z4, 1));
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
        const __m128d z63 = _mm_add_pd(z0, z32);
        const __m128d z64 = _mm_sub_pd(z0, z32);
        const __m128d z34 = _mm_fmadd_pd(_mm_loadu_pd(&twp[128]), z33, _mm_mul_pd(_mm_loadu_pd(&twp[132]), _mm_permute_pd(z33, 0x1)));
        const __m128d z142 = _mm_add_pd(z2, z34);
        const __m128d z143 = _mm_sub_pd(z2, z34);
        const __m128d z36 = _mm_fmadd_pd(_mm_loadu_pd(&twp[136]), z35, _mm_mul_pd(_mm_loadu_pd(&twp[140]), _mm_permute_pd(z35, 0x1)));
        const __m128d z73 = _mm_add_pd(z4, z36);
        const __m128d z74 = _mm_sub_pd(z4, z36);
        const __m128d z38 = _mm_fmadd_pd(_mm_loadu_pd(&twp[144]), z37, _mm_mul_pd(_mm_loadu_pd(&twp[148]), _mm_permute_pd(z37, 0x1)));
        const __m128d z152 = _mm_add_pd(z6, z38);
        const __m128d z153 = _mm_sub_pd(z6, z38);
        const __m128d z40 = _mm_fmadd_pd(_mm_loadu_pd(&twp[152]), z39, _mm_mul_pd(_mm_loadu_pd(&twp[156]), _mm_permute_pd(z39, 0x1)));
        const __m128d z69 = _mm_sub_pd(z8, z40);
        const __m128d z70 = _mm_add_pd(z8, z40);
        const __m128d z42 = _mm_fmadd_pd(_mm_loadu_pd(&twp[160]), z41, _mm_mul_pd(_mm_loadu_pd(&twp[164]), _mm_permute_pd(z41, 0x1)));
        const __m128d z148 = _mm_sub_pd(z10, z42);
        const __m128d z149 = _mm_add_pd(z10, z42);
        const __m128d z44 = _mm_fmadd_pd(_mm_loadu_pd(&twp[168]), z43, _mm_mul_pd(_mm_loadu_pd(&twp[172]), _mm_permute_pd(z43, 0x1)));
        const __m128d z83 = _mm_add_pd(z44, z12);
        const __m128d z84 = _mm_sub_pd(z44, z12);
        const __m128d z46 = _mm_fmadd_pd(_mm_loadu_pd(&twp[176]), z45, _mm_mul_pd(_mm_loadu_pd(&twp[180]), _mm_permute_pd(z45, 0x1)));
        const __m128d z162 = _mm_add_pd(z46, z14);
        const __m128d z163 = _mm_sub_pd(z46, z14);
        const __m128d z48 = _mm_fmadd_pd(_mm_loadu_pd(&twp[184]), z47, _mm_mul_pd(_mm_loadu_pd(&twp[188]), _mm_permute_pd(z47, 0x1)));
        const __m128d z66 = _mm_sub_pd(z16, z48);
        const __m128d z65 = _mm_add_pd(z16, z48);
        const __m128d z91 = _mm_sub_pd(z63, z65);
        const __m128d z100 = _mm_add_pd(z65, z63);
        const __m128d z50 = _mm_fmadd_pd(_mm_loadu_pd(&twp[192]), z49, _mm_mul_pd(_mm_loadu_pd(&twp[196]), _mm_permute_pd(z49, 0x1)));
        const __m128d z145 = _mm_sub_pd(z18, z50);
        const __m128d z144 = _mm_add_pd(z18, z50);
        const __m128d z170 = _mm_sub_pd(z142, z144);
        const __m128d z179 = _mm_add_pd(z144, z142);
        const __m128d z52 = _mm_fmadd_pd(_mm_loadu_pd(&twp[200]), z51, _mm_mul_pd(_mm_loadu_pd(&twp[204]), _mm_permute_pd(z51, 0x1)));
        const __m128d z75 = _mm_sub_pd(z20, z52);
        const __m128d z76 = _mm_add_pd(z52, z20);
        const __m128d z77 = _mm_sub_pd(z73, z76);
        const __m128d z79 = _mm_fmadd_pd(_mm_set1_pd(0.41421356237309503), z74, z75);
        const __m128d z80 = _mm_fnmadd_pd(_mm_set1_pd(0.41421356237309503), z75, z74);
        const __m128d z78 = _mm_add_pd(z73, z76);
        const __m128d z54 = _mm_fmadd_pd(_mm_loadu_pd(&twp[208]), z53, _mm_mul_pd(_mm_loadu_pd(&twp[212]), _mm_permute_pd(z53, 0x1)));
        const __m128d z154 = _mm_sub_pd(z22, z54);
        const __m128d z155 = _mm_add_pd(z54, z22);
        const __m128d z156 = _mm_sub_pd(z152, z155);
        const __m128d z158 = _mm_fmadd_pd(_mm_set1_pd(0.41421356237309503), z153, z154);
        const __m128d z159 = _mm_fnmadd_pd(_mm_set1_pd(0.41421356237309503), z154, z153);
        const __m128d z157 = _mm_add_pd(z152, z155);
        const __m128d z56 = _mm_fmadd_pd(_mm_loadu_pd(&twp[216]), z55, _mm_mul_pd(_mm_loadu_pd(&twp[220]), _mm_permute_pd(z55, 0x1)));
        const __m128d z68 = _mm_sub_pd(z56, z24);
        const __m128d z67 = _mm_add_pd(z24, z56);
        const __m128d z72 = _mm_sub_pd(z68, z69);
        const __m128d z71 = _mm_add_pd(z68, z69);
        const __m128d z94 = _mm_sub_pd(z67, z70);
        const __m128d z110 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z72, z66);
        const __m128d z120 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z72, z66);
        const __m128d z104 = _mm_add_pd(z70, z67);
        const __m128d z105 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z71, z64);
        const __m128d z106 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z71, z64);
        const __m128d z123 = _mm_add_pd(z100, z104);
        const __m128d z124 = _mm_sub_pd(z100, z104);
        const __m128d z58 = _mm_fmadd_pd(_mm_loadu_pd(&twp[224]), z57, _mm_mul_pd(_mm_loadu_pd(&twp[228]), _mm_permute_pd(z57, 0x1)));
        const __m128d z147 = _mm_sub_pd(z58, z26);
        const __m128d z146 = _mm_add_pd(z26, z58);
        const __m128d z151 = _mm_sub_pd(z147, z148);
        const __m128d z150 = _mm_add_pd(z147, z148);
        const __m128d z173 = _mm_sub_pd(z146, z149);
        const __m128d z189 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z151, z145);
        const __m128d z199 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z151, z145);
        const __m128d z183 = _mm_add_pd(z149, z146);
        const __m128d z184 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z150, z143);
        const __m128d z185 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z150, z143);
        const __m128d z202 = _mm_add_pd(z179, z183);
        const __m128d z203 = _mm_sub_pd(z179, z183);
        const __m128d z60 = _mm_fmadd_pd(_mm_loadu_pd(&twp[232]), z59, _mm_mul_pd(_mm_loadu_pd(&twp[236]), _mm_permute_pd(z59, 0x1)));
        const __m128d z81 = _mm_sub_pd(z60, z28);
        const __m128d z82 = _mm_add_pd(z60, z28);
        const __m128d z86 = _mm_sub_pd(z82, z83);
        const __m128d z87 = _mm_fnmadd_pd(_mm_set1_pd(0.41421356237309503), z84, z81);
        const __m128d z88 = _mm_fmadd_pd(_mm_set1_pd(0.41421356237309503), z81, z84);
        const __m128d z85 = _mm_add_pd(z83, z82);
        const __m128d z89 = _mm_sub_pd(z86, z77);
        const __m128d z111 = _mm_sub_pd(z87, z80);
        const __m128d z118 = _mm_sub_pd(z79, z88);
        const __m128d z90 = _mm_add_pd(z77, z86);
        const __m128d z95 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z89, z94);
        const __m128d z96 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z89, z94);
        const __m128d z107 = _mm_add_pd(z88, z79);
        const __m128d z112 = _mm_fnmadd_pd(_mm_set1_pd(0.92387953251128674), z111, z110);
        const __m128d z113 = _mm_fmadd_pd(_mm_set1_pd(0.92387953251128674), z111, z110);
        const __m128d z122 = _mm_add_pd(z87, z80);
        const __m128d z126 = _mm_sub_pd(z85, z78);
        const __m128d z134 = _mm_fnmadd_pd(_mm_set1_pd(0.92387953251128674), z118, z120);
        const __m128d z135 = _mm_fmadd_pd(_mm_set1_pd(0.92387953251128674), z118, z120);
        const __m128d z92 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z90, z91);
        const __m128d z93 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z90, z91);
        const __m128d z108 = _mm_fnmadd_pd(_mm_set1_pd(0.92387953251128674), z107, z105);
        const __m128d z109 = _mm_fmadd_pd(_mm_set1_pd(0.92387953251128674), z107, z105);
        const __m128d z125 = _mm_add_pd(z78, z85);
        const __m128d z132 = _mm_fnmadd_pd(_mm_set1_pd(0.92387953251128674), z122, z106);
        const __m128d z133 = _mm_fmadd_pd(_mm_set1_pd(0.92387953251128674), z122, z106);
        const __m128d z98 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z95, 0x1), z92);
        const __m128d z99 = _mm_addsub_pd(z93, _mm_permute_pd(z96, 0x1));
        const __m128d z101 = _mm_addsub_pd(z92, _mm_permute_pd(z95, 0x1));
        const __m128d z103 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z96, 0x1), z93);
        const __m128d z115 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z112, 0x1), z108);
        const __m128d z117 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z113, 0x1), z109);
        const __m128d z119 = _mm_addsub_pd(z108, _mm_permute_pd(z112, 0x1));
        const __m128d z121 = _mm_addsub_pd(z109, _mm_permute_pd(z113, 0x1));
        const __m128d z127 = _mm_sub_pd(z123, z125);
        const __m128d z128 = _mm_addsub_pd(z124, _mm_permute_pd(z126, 0x1));
        const __m128d z129 = _mm_add_pd(z123, z125);
        const __m128d z131 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z126, 0x1), z124);
        const __m128d z137 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z134, 0x1), z132);
        const __m128d z138 = _mm_addsub_pd(z133, _mm_permute_pd(z135, 0x1));
        const __m128d z139 = _mm_addsub_pd(z132, _mm_permute_pd(z134, 0x1));
        const __m128d z141 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z135, 0x1), z133);
        const __m128d z62 = _mm_fmadd_pd(_mm_loadu_pd(&twp[240]), z61, _mm_mul_pd(_mm_loadu_pd(&twp[244]), _mm_permute_pd(z61, 0x1)));
        const __m128d z160 = _mm_sub_pd(z62, z30);
        const __m128d z161 = _mm_add_pd(z62, z30);
        const __m128d z165 = _mm_sub_pd(z161, z162);
        const __m128d z166 = _mm_fnmadd_pd(_mm_set1_pd(0.41421356237309503), z163, z160);
        const __m128d z167 = _mm_fmadd_pd(_mm_set1_pd(0.41421356237309503), z160, z163);
        const __m128d z164 = _mm_add_pd(z162, z161);
        const __m128d z168 = _mm_sub_pd(z165, z156);
        const __m128d z190 = _mm_sub_pd(z166, z159);
        const __m128d z197 = _mm_sub_pd(z158, z167);
        const __m128d z169 = _mm_add_pd(z156, z165);
        const __m128d z174 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z168, z173);
        const __m128d z175 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z168, z173);
        const __m128d z186 = _mm_add_pd(z167, z158);
        const __m128d z191 = _mm_fnmadd_pd(_mm_set1_pd(0.92387953251128674), z190, z189);
        const __m128d z192 = _mm_fmadd_pd(_mm_set1_pd(0.92387953251128674), z190, z189);
        const __m128d z201 = _mm_add_pd(z166, z159);
        const __m128d z205 = _mm_sub_pd(z164, z157);
        const __m128d z213 = _mm_fnmadd_pd(_mm_set1_pd(0.92387953251128674), z197, z199);
        const __m128d z214 = _mm_fmadd_pd(_mm_set1_pd(0.92387953251128674), z197, z199);
        const __m128d z171 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z169, z170);
        const __m128d z172 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z169, z170);
        const __m128d z187 = _mm_fnmadd_pd(_mm_set1_pd(0.92387953251128674), z186, z184);
        const __m128d z188 = _mm_fmadd_pd(_mm_set1_pd(0.92387953251128674), z186, z184);
        const __m128d z204 = _mm_add_pd(z157, z164);
        const __m128d z211 = _mm_fnmadd_pd(_mm_set1_pd(0.92387953251128674), z201, z185);
        const __m128d z212 = _mm_fmadd_pd(_mm_set1_pd(0.92387953251128674), z201, z185);
        const __m128d z177 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z174, 0x1), z171);
        const __m128d z178 = _mm_addsub_pd(z172, _mm_permute_pd(z175, 0x1));
        const __m128d z180 = _mm_addsub_pd(z171, _mm_permute_pd(z174, 0x1));
        const __m128d z182 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z175, 0x1), z172);
        const __m128d z194 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z191, 0x1), z187);
        const __m128d z196 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z192, 0x1), z188);
        const __m128d z198 = _mm_addsub_pd(z187, _mm_permute_pd(z191, 0x1));
        const __m128d z200 = _mm_addsub_pd(z188, _mm_permute_pd(z192, 0x1));
        const __m128d z206 = _mm_sub_pd(z202, z204);
        const __m128d z207 = _mm_addsub_pd(z203, _mm_permute_pd(z205, 0x1));
        const __m128d z210 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z205, 0x1), z203);
        const __m128d z216 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z213, 0x1), z211);
        const __m128d z217 = _mm_addsub_pd(z212, _mm_permute_pd(z214, 0x1));
        const __m128d z218 = _mm_addsub_pd(z211, _mm_permute_pd(z213, 0x1));
        const __m128d z220 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z214, 0x1), z212);
        const __m128d z208 = _mm_add_pd(z202, z204);
        const __m128d z221 = _mm_sub_pd(z129, z208);
        const __m128d z222 = _mm_add_pd(z129, z208);
        const __m128d z223 = _mm_fmadd_pd(_ZW16_s, _mm_permute_pd(z220, 0x1), z220);
        const __m128d z224 = _mm_fnmadd_pd(_mm_set1_pd(0.98078528040323043), z223, z141);
        const __m128d z225 = _mm_fmadd_pd(_mm_set1_pd(0.98078528040323043), z223, z141);
        const __m128d z226 = _mm_fmadd_pd(_ZW17_s, _mm_permute_pd(z178, 0x1), z178);
        const __m128d z227 = _mm_fnmadd_pd(_mm_set1_pd(0.92387953251128674), z226, z99);
        const __m128d z228 = _mm_fmadd_pd(_mm_set1_pd(0.92387953251128674), z226, z99);
        const __m128d z229 = _mm_fmadd_pd(_ZW18_s, _mm_permute_pd(z200, 0x1), z200);
        const __m128d z230 = _mm_fnmadd_pd(_mm_set1_pd(0.83146961230254524), z229, z121);
        const __m128d z231 = _mm_fmadd_pd(_mm_set1_pd(0.83146961230254524), z229, z121);
        const __m128d z232 = _mm_fmadd_pd(_ZW19_s, _mm_permute_pd(z207, 0x1), z207);
        const __m128d z233 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z232, z128);
        const __m128d z234 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z232, z128);
        const __m128d z235 = _mm_fmadd_pd(_ZW20_s, _mm_permute_pd(z194, 0x1), z194);
        const __m128d z236 = _mm_fnmadd_pd(_mm_set1_pd(0.55557023301960229), z235, z115);
        const __m128d z237 = _mm_fmadd_pd(_mm_set1_pd(0.55557023301960229), z235, z115);
        const __m128d z238 = _mm_fmadd_pd(_ZW21_s, _mm_permute_pd(z177, 0x1), z177);
        const __m128d z239 = _mm_fnmadd_pd(_mm_set1_pd(0.38268343236508984), z238, z98);
        const __m128d z240 = _mm_fmadd_pd(_mm_set1_pd(0.38268343236508984), z238, z98);
        const __m128d z241 = _mm_fmadd_pd(_ZW22_s, _mm_permute_pd(z218, 0x1), z218);
        const __m128d z242 = _mm_fnmadd_pd(_mm_set1_pd(0.19509032201612833), z241, z139);
        const __m128d z243 = _mm_fmadd_pd(_mm_set1_pd(0.19509032201612833), z241, z139);
        const __m128d z245 = _mm_fmadd_pd(_ZW15_s, _mm_permute_pd(z206, 0x1), z127);
        const __m128d z246 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z206, 0x1), z127);
        const __m128d z247 = _mm_fmadd_pd(_ZW23_s, _mm_permute_pd(z216, 0x1), z216);
        const __m128d z248 = _mm_fmadd_pd(_mm_set1_pd(0.19509032201612819), z247, z137);
        const __m128d z249 = _mm_fnmadd_pd(_mm_set1_pd(0.19509032201612819), z247, z137);
        const __m128d z250 = _mm_fmadd_pd(_ZW24_s, _mm_permute_pd(z180, 0x1), z180);
        const __m128d z251 = _mm_fmadd_pd(_mm_set1_pd(0.38268343236508973), z250, z101);
        const __m128d z252 = _mm_fnmadd_pd(_mm_set1_pd(0.38268343236508973), z250, z101);
        const __m128d z253 = _mm_fmadd_pd(_ZW25_s, _mm_permute_pd(z198, 0x1), z198);
        const __m128d z254 = _mm_fmadd_pd(_mm_set1_pd(0.55557023301960196), z253, z119);
        const __m128d z255 = _mm_fnmadd_pd(_mm_set1_pd(0.55557023301960196), z253, z119);
        const __m128d z256 = _mm_fmadd_pd(_ZW15_s, _mm_permute_pd(z210, 0x1), z210);
        const __m128d z257 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z256, z131);
        const __m128d z258 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z256, z131);
        const __m128d z259 = _mm_fmadd_pd(_ZW26_s, _mm_permute_pd(z196, 0x1), z196);
        const __m128d z260 = _mm_fmadd_pd(_mm_set1_pd(0.83146961230254535), z259, z117);
        const __m128d z261 = _mm_fnmadd_pd(_mm_set1_pd(0.83146961230254535), z259, z117);
        const __m128d z262 = _mm_fmadd_pd(_ZW27_s, _mm_permute_pd(z182, 0x1), z182);
        const __m128d z263 = _mm_fmadd_pd(_mm_set1_pd(0.92387953251128674), z262, z103);
        const __m128d z264 = _mm_fnmadd_pd(_mm_set1_pd(0.92387953251128674), z262, z103);
        const __m128d z265 = _mm_fmadd_pd(_ZW28_s, _mm_permute_pd(z217, 0x1), z217);
        const __m128d z266 = _mm_fmadd_pd(_mm_set1_pd(0.98078528040323043), z265, z138);
        const __m128d z267 = _mm_fnmadd_pd(_mm_set1_pd(0.98078528040323043), z265, z138);
        _mm_storeu_pd(&zout[2*((size_t)0*OLs + k)], z222);
        _mm_storeu_pd(&zout[2*((size_t)1*OLs + k)], z225);
        _mm_storeu_pd(&zout[2*((size_t)2*OLs + k)], z228);
        _mm_storeu_pd(&zout[2*((size_t)3*OLs + k)], z231);
        _mm_storeu_pd(&zout[2*((size_t)4*OLs + k)], z234);
        _mm_storeu_pd(&zout[2*((size_t)5*OLs + k)], z237);
        _mm_storeu_pd(&zout[2*((size_t)6*OLs + k)], z240);
        _mm_storeu_pd(&zout[2*((size_t)7*OLs + k)], z243);
        _mm_storeu_pd(&zout[2*((size_t)8*OLs + k)], z246);
        _mm_storeu_pd(&zout[2*((size_t)9*OLs + k)], z249);
        _mm_storeu_pd(&zout[2*((size_t)10*OLs + k)], z252);
        _mm_storeu_pd(&zout[2*((size_t)11*OLs + k)], z255);
        _mm_storeu_pd(&zout[2*((size_t)12*OLs + k)], z258);
        _mm_storeu_pd(&zout[2*((size_t)13*OLs + k)], z261);
        _mm_storeu_pd(&zout[2*((size_t)14*OLs + k)], z264);
        _mm_storeu_pd(&zout[2*((size_t)15*OLs + k)], z267);
        _mm_storeu_pd(&zout[2*((size_t)16*OLs + k)], z221);
        _mm_storeu_pd(&zout[2*((size_t)17*OLs + k)], z224);
        _mm_storeu_pd(&zout[2*((size_t)18*OLs + k)], z227);
        _mm_storeu_pd(&zout[2*((size_t)19*OLs + k)], z230);
        _mm_storeu_pd(&zout[2*((size_t)20*OLs + k)], z233);
        _mm_storeu_pd(&zout[2*((size_t)21*OLs + k)], z236);
        _mm_storeu_pd(&zout[2*((size_t)22*OLs + k)], z239);
        _mm_storeu_pd(&zout[2*((size_t)23*OLs + k)], z242);
        _mm_storeu_pd(&zout[2*((size_t)24*OLs + k)], z245);
        _mm_storeu_pd(&zout[2*((size_t)25*OLs + k)], z248);
        _mm_storeu_pd(&zout[2*((size_t)26*OLs + k)], z251);
        _mm_storeu_pd(&zout[2*((size_t)27*OLs + k)], z254);
        _mm_storeu_pd(&zout[2*((size_t)28*OLs + k)], z257);
        _mm_storeu_pd(&zout[2*((size_t)29*OLs + k)], z260);
        _mm_storeu_pd(&zout[2*((size_t)30*OLs + k)], z263);
        _mm_storeu_pd(&zout[2*((size_t)31*OLs + k)], z266);
    }
}
