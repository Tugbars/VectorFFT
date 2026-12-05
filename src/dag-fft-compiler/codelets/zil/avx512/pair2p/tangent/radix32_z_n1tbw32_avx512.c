/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix32_z_n1tbw32_fwd_avx512 - a 32-point forward DFT on interleaved complex data, stored
 * transposed.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns k: the forward DFT of the 32 values zin[2*(l*Ls + k)], l = 0..31.
 *   Output p of column k goes to zout[2*(k*OLs + p)]. The outputs of one column are adjacent, so
 *   the next pass reads whole columns and no pass transposes. No twiddle table: tw_re and tw_im
 *   are not used.
 *   Any count of at least 1. The main loop takes 4 columns for each iteration; what it leaves:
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
 * Figures, one iteration of the main loop: 4 columns
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             204: 92 add/sub, 0 mul, 98 fused multiply-add, 14 sign flips
 *   shuffles               154
 *   loads / stores         64 / 160
 *   values alive at once   20 at most, in the order written
 *   stack, GCC 16.2 -O3    17 stores, 17 reads (whole function, widest registers, S[] included)
 *
 * Made by
 *   gen_radix.exe 32 --cil-n1t --cil-tangent --cil-blocked --cil-split 2.16 --isa avx512 --uarch sapphire_rapids_avx512 --emit-c --cil-form-tag
 *   with the environment: VFFT_CX_W32TG=1 VFFT_CX_WING=1 VFFT_CX_ROTFMA=1 VFFT_CX_LAZYLOAD=1 VFFT_CX_LAZYSTORE=1 VFFT_CX_TURN128=1
 */
#include <immintrin.h>
#include <stddef.h>

static const __m512d _M_IM = { 0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0 };  /* negate im lanes: x*(-i) */
static const __m128d _M_IM_n = { 0.0, -0.0 };  /* tail twin */
static const __m512d _ZW0_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW0_s = { -1, 1, -1, 1, -1, 1, -1, 1 };
static const __m512d _ZW1_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW1_s = { 0.19891236737965801, -0.19891236737965801, 0.19891236737965801, -0.19891236737965801, 0.19891236737965801, -0.19891236737965801, 0.19891236737965801, -0.19891236737965801 };
static const __m512d _ZW10_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW10_s = { -0.83146961230254524, 0.83146961230254524, -0.83146961230254524, 0.83146961230254524, -0.83146961230254524, 0.83146961230254524, -0.83146961230254524, 0.83146961230254524 };
static const __m512d _ZW11_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW11_s = { -0.70710678118654757, 0.70710678118654757, -0.70710678118654757, 0.70710678118654757, -0.70710678118654757, 0.70710678118654757, -0.70710678118654757, 0.70710678118654757 };
static const __m512d _ZW12_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW12_s = { -0.55557023301960229, 0.55557023301960229, -0.55557023301960229, 0.55557023301960229, -0.55557023301960229, 0.55557023301960229, -0.55557023301960229, 0.55557023301960229 };
static const __m512d _ZW13_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW13_s = { -0.38268343236508984, 0.38268343236508984, -0.38268343236508984, 0.38268343236508984, -0.38268343236508984, 0.38268343236508984, -0.38268343236508984, 0.38268343236508984 };
static const __m512d _ZW14_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW14_s = { -0.19509032201612833, 0.19509032201612833, -0.19509032201612833, 0.19509032201612833, -0.19509032201612833, 0.19509032201612833, -0.19509032201612833, 0.19509032201612833 };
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
static const __m512d _ZW2_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW2_s = { 0.41421356237309503, -0.41421356237309503, 0.41421356237309503, -0.41421356237309503, 0.41421356237309503, -0.41421356237309503, 0.41421356237309503, -0.41421356237309503 };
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
static const __m512d _ZW3_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW3_s = { 0.66817863791929888, -0.66817863791929888, 0.66817863791929888, -0.66817863791929888, 0.66817863791929888, -0.66817863791929888, 0.66817863791929888, -0.66817863791929888 };
static const __m512d _ZW4_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW4_s = { 1, -1, 1, -1, 1, -1, 1, -1 };
static const __m512d _ZW5_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW5_s = { 1.4966057626654889, -1.4966057626654889, 1.4966057626654889, -1.4966057626654889, 1.4966057626654889, -1.4966057626654889, 1.4966057626654889, -1.4966057626654889 };
static const __m512d _ZW6_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW6_s = { 2.4142135623730949, -2.4142135623730949, 2.4142135623730949, -2.4142135623730949, 2.4142135623730949, -2.4142135623730949, 2.4142135623730949, -2.4142135623730949 };
static const __m512d _ZW7_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW7_s = { 5.0273394921258463, -5.0273394921258463, 5.0273394921258463, -5.0273394921258463, 5.0273394921258463, -5.0273394921258463, 5.0273394921258463, -5.0273394921258463 };
static const __m512d _ZW8_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW8_s = { -0.98078528040323043, 0.98078528040323043, -0.98078528040323043, 0.98078528040323043, -0.98078528040323043, 0.98078528040323043, -0.98078528040323043, 0.98078528040323043 };
static const __m512d _ZW9_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW9_s = { -0.92387953251128674, 0.92387953251128674, -0.92387953251128674, 0.92387953251128674, -0.92387953251128674, 0.92387953251128674, -0.92387953251128674, 0.92387953251128674 };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix32_z_n1tbw32_fwd_avx512(
    const double * __restrict__ zin,
    const double * __restrict__ zin_unused,
    double       * __restrict__ zout,
    double       * __restrict__ zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im; (void)Gs; (void)OGs; (void)tw_re;
    double S[256];  /* half-DFT spill: function-scope, L1-hot across iterations */
    size_t k = 0;
    for (; k + 4 <= count; k += 4) {
        { /* PASS 1.0: legs {a*2+0} -> S[0..15] */
        const __m512d z0 = _mm512_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m512d z8 = _mm512_loadu_pd(&zin[2*((size_t)16*Ls + k)]);
        const __m512d z16 = _mm512_add_pd(z0, z8);
        const __m512d z17 = _mm512_sub_pd(z0, z8);
        const __m512d z1 = _mm512_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m512d z9 = _mm512_loadu_pd(&zin[2*((size_t)18*Ls + k)]);
        const __m512d z26 = _mm512_add_pd(z1, z9);
        const __m512d z27 = _mm512_sub_pd(z1, z9);
        const __m512d z2 = _mm512_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m512d z10 = _mm512_loadu_pd(&zin[2*((size_t)20*Ls + k)]);
        const __m512d z22 = _mm512_sub_pd(z2, z10);
        const __m512d z23 = _mm512_add_pd(z2, z10);
        const __m512d z11 = _mm512_loadu_pd(&zin[2*((size_t)22*Ls + k)]);
        const __m512d z3 = _mm512_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m512d z36 = _mm512_add_pd(z11, z3);
        const __m512d z37 = _mm512_sub_pd(z11, z3);
        const __m512d z4 = _mm512_loadu_pd(&zin[2*((size_t)8*Ls + k)]);
        const __m512d z12 = _mm512_loadu_pd(&zin[2*((size_t)24*Ls + k)]);
        const __m512d z19 = _mm512_sub_pd(z4, z12);
        const __m512d z18 = _mm512_add_pd(z4, z12);
        const __m512d z44 = _mm512_sub_pd(z16, z18);
        const __m512d z53 = _mm512_add_pd(z18, z16);
        const __m512d z5 = _mm512_loadu_pd(&zin[2*((size_t)10*Ls + k)]);
        const __m512d z13 = _mm512_loadu_pd(&zin[2*((size_t)26*Ls + k)]);
        const __m512d z28 = _mm512_sub_pd(z5, z13);
        const __m512d z29 = _mm512_add_pd(z13, z5);
        const __m512d z30 = _mm512_sub_pd(z26, z29);
        const __m512d z32 = _mm512_fmadd_pd(_mm512_set1_pd(0.41421356237309503), z27, z28);
        const __m512d z33 = _mm512_fnmadd_pd(_mm512_set1_pd(0.41421356237309503), z28, z27);
        const __m512d z31 = _mm512_add_pd(z26, z29);
        const __m512d z14 = _mm512_loadu_pd(&zin[2*((size_t)28*Ls + k)]);
        const __m512d z6 = _mm512_loadu_pd(&zin[2*((size_t)12*Ls + k)]);
        const __m512d z21 = _mm512_sub_pd(z14, z6);
        const __m512d z20 = _mm512_add_pd(z6, z14);
        const __m512d z25 = _mm512_sub_pd(z21, z22);
        const __m512d z24 = _mm512_add_pd(z21, z22);
        const __m512d z47 = _mm512_sub_pd(z20, z23);
        const __m512d z63 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654757), z25, z19);
        const __m512d z73 = _mm512_fnmadd_pd(_mm512_set1_pd(0.70710678118654757), z25, z19);
        const __m512d z57 = _mm512_add_pd(z23, z20);
        const __m512d z58 = _mm512_fnmadd_pd(_mm512_set1_pd(0.70710678118654757), z24, z17);
        const __m512d z59 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654757), z24, z17);
        const __m512d z76 = _mm512_add_pd(z53, z57);
        const __m512d z77 = _mm512_sub_pd(z53, z57);
        const __m512d z15 = _mm512_loadu_pd(&zin[2*((size_t)30*Ls + k)]);
        const __m512d z7 = _mm512_loadu_pd(&zin[2*((size_t)14*Ls + k)]);
        const __m512d z34 = _mm512_sub_pd(z15, z7);
        const __m512d z35 = _mm512_add_pd(z15, z7);
        const __m512d z39 = _mm512_sub_pd(z35, z36);
        const __m512d z40 = _mm512_fnmadd_pd(_mm512_set1_pd(0.41421356237309503), z37, z34);
        const __m512d z41 = _mm512_fmadd_pd(_mm512_set1_pd(0.41421356237309503), z34, z37);
        const __m512d z38 = _mm512_add_pd(z36, z35);
        const __m512d z42 = _mm512_sub_pd(z39, z30);
        const __m512d z64 = _mm512_sub_pd(z40, z33);
        const __m512d z71 = _mm512_sub_pd(z32, z41);
        const __m512d z43 = _mm512_add_pd(z30, z39);
        const __m512d z48 = _mm512_fnmadd_pd(_mm512_set1_pd(0.70710678118654757), z42, z47);
        const __m512d z49 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654757), z42, z47);
        const __m512d z60 = _mm512_add_pd(z41, z32);
        const __m512d z65 = _mm512_fnmadd_pd(_mm512_set1_pd(0.92387953251128674), z64, z63);
        const __m512d z66 = _mm512_fmadd_pd(_mm512_set1_pd(0.92387953251128674), z64, z63);
        const __m512d z75 = _mm512_add_pd(z40, z33);
        const __m512d z79 = _mm512_sub_pd(z38, z31);
        const __m512d z81 = _mm512_sub_pd(z77, _mm512_xor_pd(_mm512_permute_pd(z79, 0x55), _M_IM));
        const __m512d z87 = _mm512_fnmadd_pd(_mm512_set1_pd(0.92387953251128674), z71, z73);
        const __m512d z88 = _mm512_fmadd_pd(_mm512_set1_pd(0.92387953251128674), z71, z73);
        const __m512d z45 = _mm512_fnmadd_pd(_mm512_set1_pd(0.70710678118654757), z43, z44);
        const __m512d z54 = _mm512_sub_pd(z45, _mm512_xor_pd(_mm512_permute_pd(z48, 0x55), _M_IM));
        const __m512d z46 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654757), z43, z44);
        const __m512d z52 = _mm512_sub_pd(z46, _mm512_xor_pd(_mm512_permute_pd(z49, 0x55), _M_IM));
        const __m512d z51 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z48, 0x55), z45);
        const __m512d z56 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z49, 0x55), z46);
        const __m512d z61 = _mm512_fnmadd_pd(_mm512_set1_pd(0.92387953251128674), z60, z58);
        const __m512d z72 = _mm512_sub_pd(z61, _mm512_xor_pd(_mm512_permute_pd(z65, 0x55), _M_IM));
        const __m512d z62 = _mm512_fmadd_pd(_mm512_set1_pd(0.92387953251128674), z60, z58);
        const __m512d z74 = _mm512_sub_pd(z62, _mm512_xor_pd(_mm512_permute_pd(z66, 0x55), _M_IM));
        const __m512d z68 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z65, 0x55), z61);
        const __m512d z70 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z66, 0x55), z62);
        const __m512d z78 = _mm512_add_pd(z31, z38);
        const __m512d z80 = _mm512_sub_pd(z76, z78);
        const __m512d z82 = _mm512_add_pd(z76, z78);
        const __m512d z84 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z79, 0x55), z77);
        const __m512d z85 = _mm512_fnmadd_pd(_mm512_set1_pd(0.92387953251128674), z75, z59);
        const __m512d z92 = _mm512_sub_pd(z85, _mm512_xor_pd(_mm512_permute_pd(z87, 0x55), _M_IM));
        const __m512d z86 = _mm512_fmadd_pd(_mm512_set1_pd(0.92387953251128674), z75, z59);
        const __m512d z91 = _mm512_sub_pd(z86, _mm512_xor_pd(_mm512_permute_pd(z88, 0x55), _M_IM));
        const __m512d z90 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z87, 0x55), z85);
        const __m512d z94 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z88, 0x55), z86);
        _mm512_storeu_pd(&S[0], z82);
        _mm512_storeu_pd(&S[8], z94);
        _mm512_storeu_pd(&S[16], z52);
        _mm512_storeu_pd(&S[24], z74);
        _mm512_storeu_pd(&S[32], z81);
        _mm512_storeu_pd(&S[40], z68);
        _mm512_storeu_pd(&S[48], z51);
        _mm512_storeu_pd(&S[56], z92);
        _mm512_storeu_pd(&S[64], z80);
        _mm512_storeu_pd(&S[72], z90);
        _mm512_storeu_pd(&S[80], z54);
        _mm512_storeu_pd(&S[88], z72);
        _mm512_storeu_pd(&S[96], z84);
        _mm512_storeu_pd(&S[104], z70);
        _mm512_storeu_pd(&S[112], z56);
        _mm512_storeu_pd(&S[120], z91);
        }
        { /* PASS 1.1: legs {a*2+1} -> S[16..31] */
        const __m512d z0 = _mm512_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m512d z8 = _mm512_loadu_pd(&zin[2*((size_t)17*Ls + k)]);
        const __m512d z16 = _mm512_add_pd(z0, z8);
        const __m512d z17 = _mm512_sub_pd(z0, z8);
        const __m512d z1 = _mm512_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m512d z9 = _mm512_loadu_pd(&zin[2*((size_t)19*Ls + k)]);
        const __m512d z26 = _mm512_add_pd(z1, z9);
        const __m512d z27 = _mm512_sub_pd(z1, z9);
        const __m512d z2 = _mm512_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m512d z10 = _mm512_loadu_pd(&zin[2*((size_t)21*Ls + k)]);
        const __m512d z22 = _mm512_sub_pd(z2, z10);
        const __m512d z23 = _mm512_add_pd(z2, z10);
        const __m512d z11 = _mm512_loadu_pd(&zin[2*((size_t)23*Ls + k)]);
        const __m512d z3 = _mm512_loadu_pd(&zin[2*((size_t)7*Ls + k)]);
        const __m512d z36 = _mm512_add_pd(z11, z3);
        const __m512d z37 = _mm512_sub_pd(z11, z3);
        const __m512d z4 = _mm512_loadu_pd(&zin[2*((size_t)9*Ls + k)]);
        const __m512d z12 = _mm512_loadu_pd(&zin[2*((size_t)25*Ls + k)]);
        const __m512d z19 = _mm512_sub_pd(z4, z12);
        const __m512d z18 = _mm512_add_pd(z4, z12);
        const __m512d z44 = _mm512_sub_pd(z16, z18);
        const __m512d z53 = _mm512_add_pd(z18, z16);
        const __m512d z5 = _mm512_loadu_pd(&zin[2*((size_t)11*Ls + k)]);
        const __m512d z13 = _mm512_loadu_pd(&zin[2*((size_t)27*Ls + k)]);
        const __m512d z28 = _mm512_sub_pd(z5, z13);
        const __m512d z29 = _mm512_add_pd(z13, z5);
        const __m512d z30 = _mm512_sub_pd(z26, z29);
        const __m512d z32 = _mm512_fmadd_pd(_mm512_set1_pd(0.41421356237309503), z27, z28);
        const __m512d z33 = _mm512_fnmadd_pd(_mm512_set1_pd(0.41421356237309503), z28, z27);
        const __m512d z31 = _mm512_add_pd(z26, z29);
        const __m512d z14 = _mm512_loadu_pd(&zin[2*((size_t)29*Ls + k)]);
        const __m512d z6 = _mm512_loadu_pd(&zin[2*((size_t)13*Ls + k)]);
        const __m512d z21 = _mm512_sub_pd(z14, z6);
        const __m512d z20 = _mm512_add_pd(z6, z14);
        const __m512d z25 = _mm512_sub_pd(z21, z22);
        const __m512d z24 = _mm512_add_pd(z21, z22);
        const __m512d z47 = _mm512_sub_pd(z20, z23);
        const __m512d z63 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654757), z25, z19);
        const __m512d z73 = _mm512_fnmadd_pd(_mm512_set1_pd(0.70710678118654757), z25, z19);
        const __m512d z57 = _mm512_add_pd(z23, z20);
        const __m512d z58 = _mm512_fnmadd_pd(_mm512_set1_pd(0.70710678118654757), z24, z17);
        const __m512d z59 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654757), z24, z17);
        const __m512d z76 = _mm512_add_pd(z53, z57);
        const __m512d z77 = _mm512_sub_pd(z53, z57);
        const __m512d z15 = _mm512_loadu_pd(&zin[2*((size_t)31*Ls + k)]);
        const __m512d z7 = _mm512_loadu_pd(&zin[2*((size_t)15*Ls + k)]);
        const __m512d z34 = _mm512_sub_pd(z15, z7);
        const __m512d z35 = _mm512_add_pd(z15, z7);
        const __m512d z39 = _mm512_sub_pd(z35, z36);
        const __m512d z40 = _mm512_fnmadd_pd(_mm512_set1_pd(0.41421356237309503), z37, z34);
        const __m512d z41 = _mm512_fmadd_pd(_mm512_set1_pd(0.41421356237309503), z34, z37);
        const __m512d z38 = _mm512_add_pd(z36, z35);
        const __m512d z42 = _mm512_sub_pd(z39, z30);
        const __m512d z64 = _mm512_sub_pd(z40, z33);
        const __m512d z71 = _mm512_sub_pd(z32, z41);
        const __m512d z43 = _mm512_add_pd(z30, z39);
        const __m512d z48 = _mm512_fnmadd_pd(_mm512_set1_pd(0.70710678118654757), z42, z47);
        const __m512d z49 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654757), z42, z47);
        const __m512d z60 = _mm512_add_pd(z41, z32);
        const __m512d z65 = _mm512_fnmadd_pd(_mm512_set1_pd(0.92387953251128674), z64, z63);
        const __m512d z66 = _mm512_fmadd_pd(_mm512_set1_pd(0.92387953251128674), z64, z63);
        const __m512d z75 = _mm512_add_pd(z40, z33);
        const __m512d z79 = _mm512_sub_pd(z38, z31);
        const __m512d z81 = _mm512_sub_pd(z77, _mm512_xor_pd(_mm512_permute_pd(z79, 0x55), _M_IM));
        const __m512d z87 = _mm512_fnmadd_pd(_mm512_set1_pd(0.92387953251128674), z71, z73);
        const __m512d z88 = _mm512_fmadd_pd(_mm512_set1_pd(0.92387953251128674), z71, z73);
        const __m512d z45 = _mm512_fnmadd_pd(_mm512_set1_pd(0.70710678118654757), z43, z44);
        const __m512d z54 = _mm512_sub_pd(z45, _mm512_xor_pd(_mm512_permute_pd(z48, 0x55), _M_IM));
        const __m512d z46 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654757), z43, z44);
        const __m512d z52 = _mm512_sub_pd(z46, _mm512_xor_pd(_mm512_permute_pd(z49, 0x55), _M_IM));
        const __m512d z51 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z48, 0x55), z45);
        const __m512d z56 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z49, 0x55), z46);
        const __m512d z61 = _mm512_fnmadd_pd(_mm512_set1_pd(0.92387953251128674), z60, z58);
        const __m512d z72 = _mm512_sub_pd(z61, _mm512_xor_pd(_mm512_permute_pd(z65, 0x55), _M_IM));
        const __m512d z62 = _mm512_fmadd_pd(_mm512_set1_pd(0.92387953251128674), z60, z58);
        const __m512d z74 = _mm512_sub_pd(z62, _mm512_xor_pd(_mm512_permute_pd(z66, 0x55), _M_IM));
        const __m512d z68 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z65, 0x55), z61);
        const __m512d z70 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z66, 0x55), z62);
        const __m512d z78 = _mm512_add_pd(z31, z38);
        const __m512d z80 = _mm512_sub_pd(z76, z78);
        const __m512d z82 = _mm512_add_pd(z76, z78);
        const __m512d z84 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z79, 0x55), z77);
        const __m512d z85 = _mm512_fnmadd_pd(_mm512_set1_pd(0.92387953251128674), z75, z59);
        const __m512d z92 = _mm512_sub_pd(z85, _mm512_xor_pd(_mm512_permute_pd(z87, 0x55), _M_IM));
        const __m512d z86 = _mm512_fmadd_pd(_mm512_set1_pd(0.92387953251128674), z75, z59);
        const __m512d z91 = _mm512_sub_pd(z86, _mm512_xor_pd(_mm512_permute_pd(z88, 0x55), _M_IM));
        const __m512d z90 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z87, 0x55), z85);
        const __m512d z94 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z88, 0x55), z86);
        _mm512_storeu_pd(&S[128], z82);
        _mm512_storeu_pd(&S[136], z94);
        _mm512_storeu_pd(&S[144], z52);
        _mm512_storeu_pd(&S[152], z74);
        _mm512_storeu_pd(&S[160], z81);
        _mm512_storeu_pd(&S[168], z68);
        _mm512_storeu_pd(&S[176], z51);
        _mm512_storeu_pd(&S[184], z92);
        _mm512_storeu_pd(&S[192], z80);
        _mm512_storeu_pd(&S[200], z90);
        _mm512_storeu_pd(&S[208], z54);
        _mm512_storeu_pd(&S[216], z72);
        _mm512_storeu_pd(&S[224], z84);
        _mm512_storeu_pd(&S[232], z70);
        _mm512_storeu_pd(&S[240], z56);
        _mm512_storeu_pd(&S[248], z91);
        }
        { /* PASS 2.0 TURNED-128: S[i*16+0] -> columns k,k+1 */
        const __m512d z0 = _mm512_loadu_pd(&S[0]);
        const __m512d z1 = _mm512_loadu_pd(&S[128]);
        const __m512d z2 = _mm512_sub_pd(z0, z1);
        const __m512d z3 = _mm512_add_pd(z0, z1);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 0)], _mm512_castpd512_pd128(z3));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 0)], _mm512_extractf64x2_pd(z3, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 0)], _mm512_extractf64x2_pd(z3, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 0)], _mm512_extractf64x2_pd(z3, 3));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 16)], _mm512_castpd512_pd128(z2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 16)], _mm512_extractf64x2_pd(z2, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 16)], _mm512_extractf64x2_pd(z2, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 16)], _mm512_extractf64x2_pd(z2, 3));
        }
        { /* PASS 2.1 TURNED-128: S[i*16+1] -> columns k,k+1 */
        const __m512d z1 = _mm512_loadu_pd(&S[136]);
        const __m512d z2 = _mm512_fmadd_pd(_ZW1_s, _mm512_permute_pd(z1, 0x55), z1);
        const __m512d z0 = _mm512_loadu_pd(&S[8]);
        const __m512d z3 = _mm512_fnmadd_pd(_mm512_set1_pd(0.98078528040323043), z2, z0);
        const __m512d z4 = _mm512_fmadd_pd(_mm512_set1_pd(0.98078528040323043), z2, z0);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 1)], _mm512_castpd512_pd128(z4));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 1)], _mm512_extractf64x2_pd(z4, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 1)], _mm512_extractf64x2_pd(z4, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 1)], _mm512_extractf64x2_pd(z4, 3));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 17)], _mm512_castpd512_pd128(z3));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 17)], _mm512_extractf64x2_pd(z3, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 17)], _mm512_extractf64x2_pd(z3, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 17)], _mm512_extractf64x2_pd(z3, 3));
        }
        { /* PASS 2.2 TURNED-128: S[i*16+2] -> columns k,k+1 */
        const __m512d z1 = _mm512_loadu_pd(&S[144]);
        const __m512d z2 = _mm512_fmadd_pd(_ZW2_s, _mm512_permute_pd(z1, 0x55), z1);
        const __m512d z0 = _mm512_loadu_pd(&S[16]);
        const __m512d z3 = _mm512_fnmadd_pd(_mm512_set1_pd(0.92387953251128674), z2, z0);
        const __m512d z4 = _mm512_fmadd_pd(_mm512_set1_pd(0.92387953251128674), z2, z0);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 2)], _mm512_castpd512_pd128(z4));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 2)], _mm512_extractf64x2_pd(z4, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 2)], _mm512_extractf64x2_pd(z4, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 2)], _mm512_extractf64x2_pd(z4, 3));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 18)], _mm512_castpd512_pd128(z3));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 18)], _mm512_extractf64x2_pd(z3, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 18)], _mm512_extractf64x2_pd(z3, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 18)], _mm512_extractf64x2_pd(z3, 3));
        }
        { /* PASS 2.3 TURNED-128: S[i*16+3] -> columns k,k+1 */
        const __m512d z1 = _mm512_loadu_pd(&S[152]);
        const __m512d z2 = _mm512_fmadd_pd(_ZW3_s, _mm512_permute_pd(z1, 0x55), z1);
        const __m512d z0 = _mm512_loadu_pd(&S[24]);
        const __m512d z3 = _mm512_fnmadd_pd(_mm512_set1_pd(0.83146961230254524), z2, z0);
        const __m512d z4 = _mm512_fmadd_pd(_mm512_set1_pd(0.83146961230254524), z2, z0);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 3)], _mm512_castpd512_pd128(z4));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 3)], _mm512_extractf64x2_pd(z4, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 3)], _mm512_extractf64x2_pd(z4, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 3)], _mm512_extractf64x2_pd(z4, 3));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 19)], _mm512_castpd512_pd128(z3));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 19)], _mm512_extractf64x2_pd(z3, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 19)], _mm512_extractf64x2_pd(z3, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 19)], _mm512_extractf64x2_pd(z3, 3));
        }
        { /* PASS 2.4 TURNED-128: S[i*16+4] -> columns k,k+1 */
        const __m512d z1 = _mm512_loadu_pd(&S[160]);
        const __m512d z2 = _mm512_fmadd_pd(_ZW4_s, _mm512_permute_pd(z1, 0x55), z1);
        const __m512d z0 = _mm512_loadu_pd(&S[32]);
        const __m512d z3 = _mm512_fnmadd_pd(_mm512_set1_pd(0.70710678118654757), z2, z0);
        const __m512d z4 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654757), z2, z0);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 4)], _mm512_castpd512_pd128(z4));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 4)], _mm512_extractf64x2_pd(z4, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 4)], _mm512_extractf64x2_pd(z4, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 4)], _mm512_extractf64x2_pd(z4, 3));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 20)], _mm512_castpd512_pd128(z3));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 20)], _mm512_extractf64x2_pd(z3, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 20)], _mm512_extractf64x2_pd(z3, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 20)], _mm512_extractf64x2_pd(z3, 3));
        }
        { /* PASS 2.5 TURNED-128: S[i*16+5] -> columns k,k+1 */
        const __m512d z1 = _mm512_loadu_pd(&S[168]);
        const __m512d z2 = _mm512_fmadd_pd(_ZW5_s, _mm512_permute_pd(z1, 0x55), z1);
        const __m512d z0 = _mm512_loadu_pd(&S[40]);
        const __m512d z3 = _mm512_fnmadd_pd(_mm512_set1_pd(0.55557023301960229), z2, z0);
        const __m512d z4 = _mm512_fmadd_pd(_mm512_set1_pd(0.55557023301960229), z2, z0);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 5)], _mm512_castpd512_pd128(z4));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 5)], _mm512_extractf64x2_pd(z4, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 5)], _mm512_extractf64x2_pd(z4, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 5)], _mm512_extractf64x2_pd(z4, 3));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 21)], _mm512_castpd512_pd128(z3));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 21)], _mm512_extractf64x2_pd(z3, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 21)], _mm512_extractf64x2_pd(z3, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 21)], _mm512_extractf64x2_pd(z3, 3));
        }
        { /* PASS 2.6 TURNED-128: S[i*16+6] -> columns k,k+1 */
        const __m512d z1 = _mm512_loadu_pd(&S[176]);
        const __m512d z2 = _mm512_fmadd_pd(_ZW6_s, _mm512_permute_pd(z1, 0x55), z1);
        const __m512d z0 = _mm512_loadu_pd(&S[48]);
        const __m512d z3 = _mm512_fnmadd_pd(_mm512_set1_pd(0.38268343236508984), z2, z0);
        const __m512d z4 = _mm512_fmadd_pd(_mm512_set1_pd(0.38268343236508984), z2, z0);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 6)], _mm512_castpd512_pd128(z4));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 6)], _mm512_extractf64x2_pd(z4, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 6)], _mm512_extractf64x2_pd(z4, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 6)], _mm512_extractf64x2_pd(z4, 3));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 22)], _mm512_castpd512_pd128(z3));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 22)], _mm512_extractf64x2_pd(z3, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 22)], _mm512_extractf64x2_pd(z3, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 22)], _mm512_extractf64x2_pd(z3, 3));
        }
        { /* PASS 2.7 TURNED-128: S[i*16+7] -> columns k,k+1 */
        const __m512d z1 = _mm512_loadu_pd(&S[184]);
        const __m512d z2 = _mm512_fmadd_pd(_ZW7_s, _mm512_permute_pd(z1, 0x55), z1);
        const __m512d z0 = _mm512_loadu_pd(&S[56]);
        const __m512d z3 = _mm512_fnmadd_pd(_mm512_set1_pd(0.19509032201612833), z2, z0);
        const __m512d z4 = _mm512_fmadd_pd(_mm512_set1_pd(0.19509032201612833), z2, z0);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 7)], _mm512_castpd512_pd128(z4));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 7)], _mm512_extractf64x2_pd(z4, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 7)], _mm512_extractf64x2_pd(z4, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 7)], _mm512_extractf64x2_pd(z4, 3));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 23)], _mm512_castpd512_pd128(z3));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 23)], _mm512_extractf64x2_pd(z3, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 23)], _mm512_extractf64x2_pd(z3, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 23)], _mm512_extractf64x2_pd(z3, 3));
        }
        { /* PASS 2.8 TURNED-128: S[i*16+8] -> columns k,k+1 */
        const __m512d z1 = _mm512_loadu_pd(&S[192]);
        const __m512d z0 = _mm512_loadu_pd(&S[64]);
        const __m512d z3 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z1, 0x55), z0);
        const __m512d z4 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z1, 0x55), z0);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 8)], _mm512_castpd512_pd128(z4));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 8)], _mm512_extractf64x2_pd(z4, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 8)], _mm512_extractf64x2_pd(z4, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 8)], _mm512_extractf64x2_pd(z4, 3));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 24)], _mm512_castpd512_pd128(z3));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 24)], _mm512_extractf64x2_pd(z3, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 24)], _mm512_extractf64x2_pd(z3, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 24)], _mm512_extractf64x2_pd(z3, 3));
        }
        { /* PASS 2.9 TURNED-128: S[i*16+9] -> columns k,k+1 */
        const __m512d z1 = _mm512_loadu_pd(&S[200]);
        const __m512d z2 = _mm512_fmadd_pd(_ZW1_s, _mm512_permute_pd(z1, 0x55), z1);
        const __m512d z0 = _mm512_loadu_pd(&S[72]);
        const __m512d z4 = _mm512_fmadd_pd(_ZW8_s, _mm512_permute_pd(z2, 0x55), z0);
        const __m512d z5 = _mm512_fnmadd_pd(_ZW8_s, _mm512_permute_pd(z2, 0x55), z0);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 9)], _mm512_castpd512_pd128(z5));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 9)], _mm512_extractf64x2_pd(z5, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 9)], _mm512_extractf64x2_pd(z5, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 9)], _mm512_extractf64x2_pd(z5, 3));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 25)], _mm512_castpd512_pd128(z4));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 25)], _mm512_extractf64x2_pd(z4, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 25)], _mm512_extractf64x2_pd(z4, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 25)], _mm512_extractf64x2_pd(z4, 3));
        }
        { /* PASS 2.10 TURNED-128: S[i*16+10] -> columns k,k+1 */
        const __m512d z1 = _mm512_loadu_pd(&S[208]);
        const __m512d z2 = _mm512_fmadd_pd(_ZW2_s, _mm512_permute_pd(z1, 0x55), z1);
        const __m512d z0 = _mm512_loadu_pd(&S[80]);
        const __m512d z4 = _mm512_fmadd_pd(_ZW9_s, _mm512_permute_pd(z2, 0x55), z0);
        const __m512d z5 = _mm512_fnmadd_pd(_ZW9_s, _mm512_permute_pd(z2, 0x55), z0);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 10)], _mm512_castpd512_pd128(z5));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 10)], _mm512_extractf64x2_pd(z5, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 10)], _mm512_extractf64x2_pd(z5, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 10)], _mm512_extractf64x2_pd(z5, 3));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 26)], _mm512_castpd512_pd128(z4));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 26)], _mm512_extractf64x2_pd(z4, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 26)], _mm512_extractf64x2_pd(z4, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 26)], _mm512_extractf64x2_pd(z4, 3));
        }
        { /* PASS 2.11 TURNED-128: S[i*16+11] -> columns k,k+1 */
        const __m512d z1 = _mm512_loadu_pd(&S[216]);
        const __m512d z2 = _mm512_fmadd_pd(_ZW3_s, _mm512_permute_pd(z1, 0x55), z1);
        const __m512d z0 = _mm512_loadu_pd(&S[88]);
        const __m512d z4 = _mm512_fmadd_pd(_ZW10_s, _mm512_permute_pd(z2, 0x55), z0);
        const __m512d z5 = _mm512_fnmadd_pd(_ZW10_s, _mm512_permute_pd(z2, 0x55), z0);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 11)], _mm512_castpd512_pd128(z5));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 11)], _mm512_extractf64x2_pd(z5, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 11)], _mm512_extractf64x2_pd(z5, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 11)], _mm512_extractf64x2_pd(z5, 3));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 27)], _mm512_castpd512_pd128(z4));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 27)], _mm512_extractf64x2_pd(z4, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 27)], _mm512_extractf64x2_pd(z4, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 27)], _mm512_extractf64x2_pd(z4, 3));
        }
        { /* PASS 2.12 TURNED-128: S[i*16+12] -> columns k,k+1 */
        const __m512d z1 = _mm512_loadu_pd(&S[224]);
        const __m512d z2 = _mm512_fmadd_pd(_ZW4_s, _mm512_permute_pd(z1, 0x55), z1);
        const __m512d z0 = _mm512_loadu_pd(&S[96]);
        const __m512d z4 = _mm512_fmadd_pd(_ZW11_s, _mm512_permute_pd(z2, 0x55), z0);
        const __m512d z5 = _mm512_fnmadd_pd(_ZW11_s, _mm512_permute_pd(z2, 0x55), z0);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 12)], _mm512_castpd512_pd128(z5));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 12)], _mm512_extractf64x2_pd(z5, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 12)], _mm512_extractf64x2_pd(z5, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 12)], _mm512_extractf64x2_pd(z5, 3));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 28)], _mm512_castpd512_pd128(z4));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 28)], _mm512_extractf64x2_pd(z4, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 28)], _mm512_extractf64x2_pd(z4, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 28)], _mm512_extractf64x2_pd(z4, 3));
        }
        { /* PASS 2.13 TURNED-128: S[i*16+13] -> columns k,k+1 */
        const __m512d z1 = _mm512_loadu_pd(&S[232]);
        const __m512d z2 = _mm512_fmadd_pd(_ZW5_s, _mm512_permute_pd(z1, 0x55), z1);
        const __m512d z0 = _mm512_loadu_pd(&S[104]);
        const __m512d z4 = _mm512_fmadd_pd(_ZW12_s, _mm512_permute_pd(z2, 0x55), z0);
        const __m512d z5 = _mm512_fnmadd_pd(_ZW12_s, _mm512_permute_pd(z2, 0x55), z0);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 13)], _mm512_castpd512_pd128(z5));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 13)], _mm512_extractf64x2_pd(z5, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 13)], _mm512_extractf64x2_pd(z5, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 13)], _mm512_extractf64x2_pd(z5, 3));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 29)], _mm512_castpd512_pd128(z4));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 29)], _mm512_extractf64x2_pd(z4, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 29)], _mm512_extractf64x2_pd(z4, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 29)], _mm512_extractf64x2_pd(z4, 3));
        }
        { /* PASS 2.14 TURNED-128: S[i*16+14] -> columns k,k+1 */
        const __m512d z1 = _mm512_loadu_pd(&S[240]);
        const __m512d z2 = _mm512_fmadd_pd(_ZW6_s, _mm512_permute_pd(z1, 0x55), z1);
        const __m512d z0 = _mm512_loadu_pd(&S[112]);
        const __m512d z4 = _mm512_fmadd_pd(_ZW13_s, _mm512_permute_pd(z2, 0x55), z0);
        const __m512d z5 = _mm512_fnmadd_pd(_ZW13_s, _mm512_permute_pd(z2, 0x55), z0);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 14)], _mm512_castpd512_pd128(z5));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 14)], _mm512_extractf64x2_pd(z5, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 14)], _mm512_extractf64x2_pd(z5, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 14)], _mm512_extractf64x2_pd(z5, 3));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 30)], _mm512_castpd512_pd128(z4));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 30)], _mm512_extractf64x2_pd(z4, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 30)], _mm512_extractf64x2_pd(z4, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 30)], _mm512_extractf64x2_pd(z4, 3));
        }
        { /* PASS 2.15 TURNED-128: S[i*16+15] -> columns k,k+1 */
        const __m512d z1 = _mm512_loadu_pd(&S[248]);
        const __m512d z2 = _mm512_fmadd_pd(_ZW7_s, _mm512_permute_pd(z1, 0x55), z1);
        const __m512d z0 = _mm512_loadu_pd(&S[120]);
        const __m512d z4 = _mm512_fmadd_pd(_ZW14_s, _mm512_permute_pd(z2, 0x55), z0);
        const __m512d z5 = _mm512_fnmadd_pd(_ZW14_s, _mm512_permute_pd(z2, 0x55), z0);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 15)], _mm512_castpd512_pd128(z5));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 15)], _mm512_extractf64x2_pd(z5, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 15)], _mm512_extractf64x2_pd(z5, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 15)], _mm512_extractf64x2_pd(z5, 3));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 31)], _mm512_castpd512_pd128(z4));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 31)], _mm512_extractf64x2_pd(z4, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 31)], _mm512_extractf64x2_pd(z4, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 31)], _mm512_extractf64x2_pd(z4, 3));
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
        const __m128d z32 = _mm_add_pd(z0, z16);
        const __m128d z33 = _mm_sub_pd(z0, z16);
        const __m128d z111 = _mm_add_pd(z1, z17);
        const __m128d z112 = _mm_sub_pd(z1, z17);
        const __m128d z42 = _mm_add_pd(z2, z18);
        const __m128d z43 = _mm_sub_pd(z2, z18);
        const __m128d z121 = _mm_add_pd(z3, z19);
        const __m128d z122 = _mm_sub_pd(z3, z19);
        const __m128d z38 = _mm_sub_pd(z4, z20);
        const __m128d z39 = _mm_add_pd(z4, z20);
        const __m128d z117 = _mm_sub_pd(z5, z21);
        const __m128d z118 = _mm_add_pd(z5, z21);
        const __m128d z52 = _mm_add_pd(z22, z6);
        const __m128d z53 = _mm_sub_pd(z22, z6);
        const __m128d z131 = _mm_add_pd(z23, z7);
        const __m128d z132 = _mm_sub_pd(z23, z7);
        const __m128d z35 = _mm_sub_pd(z8, z24);
        const __m128d z34 = _mm_add_pd(z8, z24);
        const __m128d z60 = _mm_sub_pd(z32, z34);
        const __m128d z69 = _mm_add_pd(z34, z32);
        const __m128d z114 = _mm_sub_pd(z9, z25);
        const __m128d z113 = _mm_add_pd(z9, z25);
        const __m128d z139 = _mm_sub_pd(z111, z113);
        const __m128d z148 = _mm_add_pd(z113, z111);
        const __m128d z44 = _mm_sub_pd(z10, z26);
        const __m128d z45 = _mm_add_pd(z26, z10);
        const __m128d z46 = _mm_sub_pd(z42, z45);
        const __m128d z48 = _mm_fmadd_pd(_mm_set1_pd(0.41421356237309503), z43, z44);
        const __m128d z49 = _mm_fnmadd_pd(_mm_set1_pd(0.41421356237309503), z44, z43);
        const __m128d z47 = _mm_add_pd(z42, z45);
        const __m128d z123 = _mm_sub_pd(z11, z27);
        const __m128d z124 = _mm_add_pd(z27, z11);
        const __m128d z125 = _mm_sub_pd(z121, z124);
        const __m128d z127 = _mm_fmadd_pd(_mm_set1_pd(0.41421356237309503), z122, z123);
        const __m128d z128 = _mm_fnmadd_pd(_mm_set1_pd(0.41421356237309503), z123, z122);
        const __m128d z126 = _mm_add_pd(z121, z124);
        const __m128d z37 = _mm_sub_pd(z28, z12);
        const __m128d z36 = _mm_add_pd(z12, z28);
        const __m128d z41 = _mm_sub_pd(z37, z38);
        const __m128d z40 = _mm_add_pd(z37, z38);
        const __m128d z63 = _mm_sub_pd(z36, z39);
        const __m128d z79 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z41, z35);
        const __m128d z89 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z41, z35);
        const __m128d z73 = _mm_add_pd(z39, z36);
        const __m128d z74 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z40, z33);
        const __m128d z75 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z40, z33);
        const __m128d z92 = _mm_add_pd(z69, z73);
        const __m128d z93 = _mm_sub_pd(z69, z73);
        const __m128d z116 = _mm_sub_pd(z29, z13);
        const __m128d z115 = _mm_add_pd(z13, z29);
        const __m128d z120 = _mm_sub_pd(z116, z117);
        const __m128d z119 = _mm_add_pd(z116, z117);
        const __m128d z142 = _mm_sub_pd(z115, z118);
        const __m128d z158 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z120, z114);
        const __m128d z168 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z120, z114);
        const __m128d z152 = _mm_add_pd(z118, z115);
        const __m128d z153 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z119, z112);
        const __m128d z154 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z119, z112);
        const __m128d z171 = _mm_add_pd(z148, z152);
        const __m128d z172 = _mm_sub_pd(z148, z152);
        const __m128d z50 = _mm_sub_pd(z30, z14);
        const __m128d z51 = _mm_add_pd(z30, z14);
        const __m128d z55 = _mm_sub_pd(z51, z52);
        const __m128d z56 = _mm_fnmadd_pd(_mm_set1_pd(0.41421356237309503), z53, z50);
        const __m128d z57 = _mm_fmadd_pd(_mm_set1_pd(0.41421356237309503), z50, z53);
        const __m128d z54 = _mm_add_pd(z52, z51);
        const __m128d z58 = _mm_sub_pd(z55, z46);
        const __m128d z80 = _mm_sub_pd(z56, z49);
        const __m128d z87 = _mm_sub_pd(z48, z57);
        const __m128d z59 = _mm_add_pd(z46, z55);
        const __m128d z64 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z58, z63);
        const __m128d z65 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z58, z63);
        const __m128d z76 = _mm_add_pd(z57, z48);
        const __m128d z81 = _mm_fnmadd_pd(_mm_set1_pd(0.92387953251128674), z80, z79);
        const __m128d z82 = _mm_fmadd_pd(_mm_set1_pd(0.92387953251128674), z80, z79);
        const __m128d z91 = _mm_add_pd(z56, z49);
        const __m128d z95 = _mm_sub_pd(z54, z47);
        const __m128d z103 = _mm_fnmadd_pd(_mm_set1_pd(0.92387953251128674), z87, z89);
        const __m128d z104 = _mm_fmadd_pd(_mm_set1_pd(0.92387953251128674), z87, z89);
        const __m128d z61 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z59, z60);
        const __m128d z62 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z59, z60);
        const __m128d z77 = _mm_fnmadd_pd(_mm_set1_pd(0.92387953251128674), z76, z74);
        const __m128d z78 = _mm_fmadd_pd(_mm_set1_pd(0.92387953251128674), z76, z74);
        const __m128d z94 = _mm_add_pd(z47, z54);
        const __m128d z101 = _mm_fnmadd_pd(_mm_set1_pd(0.92387953251128674), z91, z75);
        const __m128d z102 = _mm_fmadd_pd(_mm_set1_pd(0.92387953251128674), z91, z75);
        const __m128d z67 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z64, 0x1), z61);
        const __m128d z68 = _mm_addsub_pd(z62, _mm_permute_pd(z65, 0x1));
        const __m128d z70 = _mm_addsub_pd(z61, _mm_permute_pd(z64, 0x1));
        const __m128d z72 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z65, 0x1), z62);
        const __m128d z84 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z81, 0x1), z77);
        const __m128d z86 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z82, 0x1), z78);
        const __m128d z88 = _mm_addsub_pd(z77, _mm_permute_pd(z81, 0x1));
        const __m128d z90 = _mm_addsub_pd(z78, _mm_permute_pd(z82, 0x1));
        const __m128d z96 = _mm_sub_pd(z92, z94);
        const __m128d z97 = _mm_addsub_pd(z93, _mm_permute_pd(z95, 0x1));
        const __m128d z98 = _mm_add_pd(z92, z94);
        const __m128d z100 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z95, 0x1), z93);
        const __m128d z106 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z103, 0x1), z101);
        const __m128d z107 = _mm_addsub_pd(z102, _mm_permute_pd(z104, 0x1));
        const __m128d z108 = _mm_addsub_pd(z101, _mm_permute_pd(z103, 0x1));
        const __m128d z110 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z104, 0x1), z102);
        const __m128d z129 = _mm_sub_pd(z31, z15);
        const __m128d z130 = _mm_add_pd(z31, z15);
        const __m128d z134 = _mm_sub_pd(z130, z131);
        const __m128d z135 = _mm_fnmadd_pd(_mm_set1_pd(0.41421356237309503), z132, z129);
        const __m128d z136 = _mm_fmadd_pd(_mm_set1_pd(0.41421356237309503), z129, z132);
        const __m128d z133 = _mm_add_pd(z131, z130);
        const __m128d z137 = _mm_sub_pd(z134, z125);
        const __m128d z159 = _mm_sub_pd(z135, z128);
        const __m128d z166 = _mm_sub_pd(z127, z136);
        const __m128d z138 = _mm_add_pd(z125, z134);
        const __m128d z143 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z137, z142);
        const __m128d z144 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z137, z142);
        const __m128d z155 = _mm_add_pd(z136, z127);
        const __m128d z160 = _mm_fnmadd_pd(_mm_set1_pd(0.92387953251128674), z159, z158);
        const __m128d z161 = _mm_fmadd_pd(_mm_set1_pd(0.92387953251128674), z159, z158);
        const __m128d z170 = _mm_add_pd(z135, z128);
        const __m128d z174 = _mm_sub_pd(z133, z126);
        const __m128d z182 = _mm_fnmadd_pd(_mm_set1_pd(0.92387953251128674), z166, z168);
        const __m128d z183 = _mm_fmadd_pd(_mm_set1_pd(0.92387953251128674), z166, z168);
        const __m128d z140 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z138, z139);
        const __m128d z141 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z138, z139);
        const __m128d z156 = _mm_fnmadd_pd(_mm_set1_pd(0.92387953251128674), z155, z153);
        const __m128d z157 = _mm_fmadd_pd(_mm_set1_pd(0.92387953251128674), z155, z153);
        const __m128d z173 = _mm_add_pd(z126, z133);
        const __m128d z180 = _mm_fnmadd_pd(_mm_set1_pd(0.92387953251128674), z170, z154);
        const __m128d z181 = _mm_fmadd_pd(_mm_set1_pd(0.92387953251128674), z170, z154);
        const __m128d z146 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z143, 0x1), z140);
        const __m128d z147 = _mm_addsub_pd(z141, _mm_permute_pd(z144, 0x1));
        const __m128d z149 = _mm_addsub_pd(z140, _mm_permute_pd(z143, 0x1));
        const __m128d z151 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z144, 0x1), z141);
        const __m128d z163 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z160, 0x1), z156);
        const __m128d z165 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z161, 0x1), z157);
        const __m128d z167 = _mm_addsub_pd(z156, _mm_permute_pd(z160, 0x1));
        const __m128d z169 = _mm_addsub_pd(z157, _mm_permute_pd(z161, 0x1));
        const __m128d z175 = _mm_sub_pd(z171, z173);
        const __m128d z176 = _mm_addsub_pd(z172, _mm_permute_pd(z174, 0x1));
        const __m128d z179 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z174, 0x1), z172);
        const __m128d z185 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z182, 0x1), z180);
        const __m128d z186 = _mm_addsub_pd(z181, _mm_permute_pd(z183, 0x1));
        const __m128d z187 = _mm_addsub_pd(z180, _mm_permute_pd(z182, 0x1));
        const __m128d z189 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z183, 0x1), z181);
        const __m128d z177 = _mm_add_pd(z171, z173);
        const __m128d z190 = _mm_sub_pd(z98, z177);
        const __m128d z191 = _mm_add_pd(z98, z177);
        const __m128d z192 = _mm_fmadd_pd(_ZW16_s, _mm_permute_pd(z189, 0x1), z189);
        const __m128d z193 = _mm_fnmadd_pd(_mm_set1_pd(0.98078528040323043), z192, z110);
        const __m128d z194 = _mm_fmadd_pd(_mm_set1_pd(0.98078528040323043), z192, z110);
        const __m128d z195 = _mm_fmadd_pd(_ZW17_s, _mm_permute_pd(z147, 0x1), z147);
        const __m128d z196 = _mm_fnmadd_pd(_mm_set1_pd(0.92387953251128674), z195, z68);
        const __m128d z197 = _mm_fmadd_pd(_mm_set1_pd(0.92387953251128674), z195, z68);
        const __m128d z198 = _mm_fmadd_pd(_ZW18_s, _mm_permute_pd(z169, 0x1), z169);
        const __m128d z199 = _mm_fnmadd_pd(_mm_set1_pd(0.83146961230254524), z198, z90);
        const __m128d z200 = _mm_fmadd_pd(_mm_set1_pd(0.83146961230254524), z198, z90);
        const __m128d z201 = _mm_fmadd_pd(_ZW19_s, _mm_permute_pd(z176, 0x1), z176);
        const __m128d z202 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z201, z97);
        const __m128d z203 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z201, z97);
        const __m128d z204 = _mm_fmadd_pd(_ZW20_s, _mm_permute_pd(z163, 0x1), z163);
        const __m128d z205 = _mm_fnmadd_pd(_mm_set1_pd(0.55557023301960229), z204, z84);
        const __m128d z206 = _mm_fmadd_pd(_mm_set1_pd(0.55557023301960229), z204, z84);
        const __m128d z207 = _mm_fmadd_pd(_ZW21_s, _mm_permute_pd(z146, 0x1), z146);
        const __m128d z208 = _mm_fnmadd_pd(_mm_set1_pd(0.38268343236508984), z207, z67);
        const __m128d z209 = _mm_fmadd_pd(_mm_set1_pd(0.38268343236508984), z207, z67);
        const __m128d z210 = _mm_fmadd_pd(_ZW22_s, _mm_permute_pd(z187, 0x1), z187);
        const __m128d z211 = _mm_fnmadd_pd(_mm_set1_pd(0.19509032201612833), z210, z108);
        const __m128d z212 = _mm_fmadd_pd(_mm_set1_pd(0.19509032201612833), z210, z108);
        const __m128d z214 = _mm_fmadd_pd(_ZW15_s, _mm_permute_pd(z175, 0x1), z96);
        const __m128d z215 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z175, 0x1), z96);
        const __m128d z216 = _mm_fmadd_pd(_ZW23_s, _mm_permute_pd(z185, 0x1), z185);
        const __m128d z217 = _mm_fmadd_pd(_mm_set1_pd(0.19509032201612819), z216, z106);
        const __m128d z218 = _mm_fnmadd_pd(_mm_set1_pd(0.19509032201612819), z216, z106);
        const __m128d z219 = _mm_fmadd_pd(_ZW24_s, _mm_permute_pd(z149, 0x1), z149);
        const __m128d z220 = _mm_fmadd_pd(_mm_set1_pd(0.38268343236508973), z219, z70);
        const __m128d z221 = _mm_fnmadd_pd(_mm_set1_pd(0.38268343236508973), z219, z70);
        const __m128d z222 = _mm_fmadd_pd(_ZW25_s, _mm_permute_pd(z167, 0x1), z167);
        const __m128d z223 = _mm_fmadd_pd(_mm_set1_pd(0.55557023301960196), z222, z88);
        const __m128d z224 = _mm_fnmadd_pd(_mm_set1_pd(0.55557023301960196), z222, z88);
        const __m128d z225 = _mm_fmadd_pd(_ZW15_s, _mm_permute_pd(z179, 0x1), z179);
        const __m128d z226 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z225, z100);
        const __m128d z227 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z225, z100);
        const __m128d z228 = _mm_fmadd_pd(_ZW26_s, _mm_permute_pd(z165, 0x1), z165);
        const __m128d z229 = _mm_fmadd_pd(_mm_set1_pd(0.83146961230254535), z228, z86);
        const __m128d z230 = _mm_fnmadd_pd(_mm_set1_pd(0.83146961230254535), z228, z86);
        const __m128d z231 = _mm_fmadd_pd(_ZW27_s, _mm_permute_pd(z151, 0x1), z151);
        const __m128d z232 = _mm_fmadd_pd(_mm_set1_pd(0.92387953251128674), z231, z72);
        const __m128d z233 = _mm_fnmadd_pd(_mm_set1_pd(0.92387953251128674), z231, z72);
        const __m128d z234 = _mm_fmadd_pd(_ZW28_s, _mm_permute_pd(z186, 0x1), z186);
        const __m128d z235 = _mm_fmadd_pd(_mm_set1_pd(0.98078528040323043), z234, z107);
        const __m128d z236 = _mm_fnmadd_pd(_mm_set1_pd(0.98078528040323043), z234, z107);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 0)], z191);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 1)], z194);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 2)], z197);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 3)], z200);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 4)], z203);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 5)], z206);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 6)], z209);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 7)], z212);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 8)], z215);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 9)], z218);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 10)], z221);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 11)], z224);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 12)], z227);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 13)], z230);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 14)], z233);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 15)], z236);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 16)], z190);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 17)], z193);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 18)], z196);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 19)], z199);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 20)], z202);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 21)], z205);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 22)], z208);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 23)], z211);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 24)], z214);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 25)], z217);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 26)], z220);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 27)], z223);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 28)], z226);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 29)], z229);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 30)], z232);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 31)], z235);
    }
}
