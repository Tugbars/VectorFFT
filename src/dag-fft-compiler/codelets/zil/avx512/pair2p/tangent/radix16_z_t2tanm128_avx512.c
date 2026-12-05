/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix16_z_t2tanm128_fwd_avx512 - a 16-point forward DFT with twiddles.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns k: leg l, for l = 1..15, is multiplied by its twiddle, and then
 *   the forward DFT of the 16 legs zin[2*(l*Ls + k)] is taken. Output p of column k goes to
 *   zout[2*(p*OLs + k)]. zout may be zin: an iteration loads all its inputs before it stores.
 *   tw_re is a stream of twiddle records, one set for each group of 4 columns: for each leg 1..15
 *   one record of 16 values, the cosines of the columns, each twice, and then their sines with
 *   alternating sign, [c c ..][-s +s ..]. A set is 240 values, and the kernel reads the set of
 *   its group of columns. A twiddle costs one fused multiply-add and one swap of the real and the
 *   imaginary parts. tw_im is not used.
 *   Any count of at least 1. The main loop takes 4 columns for each iteration; what it leaves:
 *   three columns in one masked 512-bit pass; otherwise two in one 256-bit pass, and then one in
 *   a 128-bit pass.
 *   Tangent form: a rotation by a twiddle is taken as cos x (1 + i tan), so that the shear by the
 *   tangent is one fused multiply-add and the cosine is folded into the fused multiply-adds of
 *   the next butterfly. The butterflies then have no add or subtract without a multiply.
 *
 * Figures, one iteration of the main loop: 4 columns
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             109: 45 add/sub, 15 mul, 42 fused multiply-add, 7 sign flips
 *   shuffles               29
 *   loads / stores         46 / 16
 *   values alive at once   19 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 16 --cil-t2 --cil-tangent --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
 *   with the environment: VFFT_CX_WING=1 VFFT_CX_SCHED=asis VFFT_CX_LAZYLOAD=1 VFFT_CX_STORE128=1
 */
#include <immintrin.h>
#include <stddef.h>

static const __m512d _M_IM = { 0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0 };  /* negate im lanes: x*(-i) */
static const __m128d _M_IM_n = { 0.0, -0.0 };  /* tail twin */
static const __m256d _M_IM_y = { 0.0, -0.0, 0.0, -0.0 };  /* ymm tail twin */
static const __m512d _ZW0_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW0_s = { -1, 1, -1, 1, -1, 1, -1, 1 };
static const __m256d _ZW1_c = { 1, 1, 1, 1 };
static const __m256d _ZW1_s = { -1, 1, -1, 1 };
static const __m128d _ZW2_c = { 1, 1 };
static const __m128d _ZW2_s = { -1, 1 };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix16_z_t2tanm128_fwd_avx512(
    const double *            zin,
    const double *            zin_unused,
    double       *            zout,
    double       *            zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im; (void)Gs; (void)OGs;
    size_t k = 0;
    for (; k + 4 <= count; k += 4) {
        const double *twp = tw_re + (k / 4) * (size_t)240;
        const __m512d z0 = _mm512_loadu_pd(&zin[2*((size_t)8*Ls + k)]);
        const __m512d z1 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[112]), z0, _mm512_mul_pd(_mm512_loadu_pd(&twp[120]), _mm512_permute_pd(z0, 0x55)));
        const __m512d z2 = _mm512_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m512d z3 = _mm512_add_pd(z2, z1);
        const __m512d z4 = _mm512_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m512d z5 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[48]), z4, _mm512_mul_pd(_mm512_loadu_pd(&twp[56]), _mm512_permute_pd(z4, 0x55)));
        const __m512d z7 = _mm512_sub_pd(z2, z1);
        const __m512d z6 = _mm512_loadu_pd(&zin[2*((size_t)12*Ls + k)]);
        const __m512d z8 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[176]), z6, _mm512_mul_pd(_mm512_loadu_pd(&twp[184]), _mm512_permute_pd(z6, 0x55)));
        const __m512d z9 = _mm512_add_pd(z5, z8);
        const __m512d z10 = _mm512_loadu_pd(&zin[2*((size_t)14*Ls + k)]);
        const __m512d z11 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[208]), z10, _mm512_mul_pd(_mm512_loadu_pd(&twp[216]), _mm512_permute_pd(z10, 0x55)));
        const __m512d z12 = _mm512_loadu_pd(&zin[2*((size_t)10*Ls + k)]);
        const __m512d z13 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[144]), z12, _mm512_mul_pd(_mm512_loadu_pd(&twp[152]), _mm512_permute_pd(z12, 0x55)));
        const __m512d z14 = _mm512_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m512d z15 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[80]), z14, _mm512_mul_pd(_mm512_loadu_pd(&twp[88]), _mm512_permute_pd(z14, 0x55)));
        const __m512d z16 = _mm512_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m512d z17 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[16]), z16, _mm512_mul_pd(_mm512_loadu_pd(&twp[24]), _mm512_permute_pd(z16, 0x55)));
        const __m512d z18 = _mm512_sub_pd(z5, z8);
        const __m512d z19 = _mm512_add_pd(z15, z11);
        const __m512d z20 = _mm512_sub_pd(z11, z15);
        const __m512d z21 = _mm512_sub_pd(z17, z13);
        const __m512d z22 = _mm512_add_pd(z17, z13);
        const __m512d z23 = _mm512_add_pd(z20, z21);
        const __m512d z24 = _mm512_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m512d z25 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[0]), z24, _mm512_mul_pd(_mm512_loadu_pd(&twp[8]), _mm512_permute_pd(z24, 0x55)));
        const __m512d z26 = _mm512_loadu_pd(&zin[2*((size_t)13*Ls + k)]);
        const __m512d z27 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[192]), z26, _mm512_mul_pd(_mm512_loadu_pd(&twp[200]), _mm512_permute_pd(z26, 0x55)));
        const __m512d z28 = _mm512_loadu_pd(&zin[2*((size_t)9*Ls + k)]);
        const __m512d z29 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[128]), z28, _mm512_mul_pd(_mm512_loadu_pd(&twp[136]), _mm512_permute_pd(z28, 0x55)));
        const __m512d z31 = _mm512_sub_pd(z20, z21);
        const __m512d z30 = _mm512_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m512d z32 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[64]), z30, _mm512_mul_pd(_mm512_loadu_pd(&twp[72]), _mm512_permute_pd(z30, 0x55)));
        const __m512d z33 = _mm512_add_pd(z25, z29);
        const __m512d z34 = _mm512_sub_pd(z25, z29);
        const __m512d z35 = _mm512_sub_pd(z32, z27);
        const __m512d z36 = _mm512_loadu_pd(&zin[2*((size_t)15*Ls + k)]);
        const __m512d z37 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[224]), z36, _mm512_mul_pd(_mm512_loadu_pd(&twp[232]), _mm512_permute_pd(z36, 0x55)));
        const __m512d z39 = _mm512_add_pd(z27, z32);
        const __m512d z38 = _mm512_loadu_pd(&zin[2*((size_t)11*Ls + k)]);
        const __m512d z40 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[160]), z38, _mm512_mul_pd(_mm512_loadu_pd(&twp[168]), _mm512_permute_pd(z38, 0x55)));
        const __m512d z42 = _mm512_sub_pd(z33, z39);
        const __m512d z43 = _mm512_add_pd(z33, z39);
        const __m512d z41 = _mm512_loadu_pd(&zin[2*((size_t)7*Ls + k)]);
        const __m512d z44 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[96]), z41, _mm512_mul_pd(_mm512_loadu_pd(&twp[104]), _mm512_permute_pd(z41, 0x55)));
        const __m512d z45 = _mm512_fmadd_pd(_mm512_set1_pd(0.41421356237309503), z34, z35);
        const __m512d z47 = _mm512_fnmadd_pd(_mm512_set1_pd(0.41421356237309503), z35, z34);
        const __m512d z46 = _mm512_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m512d z48 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[32]), z46, _mm512_mul_pd(_mm512_loadu_pd(&twp[40]), _mm512_permute_pd(z46, 0x55)));
        const __m512d z49 = _mm512_sub_pd(z37, z44);
        const __m512d z50 = _mm512_add_pd(z37, z44);
        const __m512d z51 = _mm512_add_pd(z40, z48);
        const __m512d z52 = _mm512_sub_pd(z40, z48);
        const __m512d z53 = _mm512_add_pd(z51, z50);
        const __m512d z54 = _mm512_sub_pd(z50, z51);
        const __m512d z55 = _mm512_fnmadd_pd(_mm512_set1_pd(0.41421356237309503), z52, z49);
        const __m512d z56 = _mm512_fmadd_pd(_mm512_set1_pd(0.41421356237309503), z49, z52);
        const __m512d z57 = _mm512_sub_pd(z54, z42);
        const __m512d z58 = _mm512_add_pd(z42, z54);
        const __m512d z59 = _mm512_sub_pd(z3, z9);
        const __m512d z60 = _mm512_fnmadd_pd(_mm512_set1_pd(0.70710678118654757), z58, z59);
        const __m512d z61 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654757), z58, z59);
        const __m512d z62 = _mm512_sub_pd(z19, z22);
        const __m512d z63 = _mm512_fnmadd_pd(_mm512_set1_pd(0.70710678118654757), z57, z62);
        const __m512d z64 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654757), z57, z62);
        const __m512d z66 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z63, 0x55), z60);
        _mm512_storeu_pd(&zout[2*((size_t)6*OLs + k)], z66);
        const __m512d z67 = _mm512_sub_pd(z61, _mm512_xor_pd(_mm512_permute_pd(z64, 0x55), _M_IM));
        _mm512_storeu_pd(&zout[2*((size_t)2*OLs + k)], z67);
        const __m512d z68 = _mm512_add_pd(z9, z3);
        const __m512d z69 = _mm512_sub_pd(z60, _mm512_xor_pd(_mm512_permute_pd(z63, 0x55), _M_IM));
        _mm512_storeu_pd(&zout[2*((size_t)10*OLs + k)], z69);
        const __m512d z71 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z64, 0x55), z61);
        _mm512_storeu_pd(&zout[2*((size_t)14*OLs + k)], z71);
        const __m512d z72 = _mm512_add_pd(z22, z19);
        const __m512d z73 = _mm512_fnmadd_pd(_mm512_set1_pd(0.70710678118654757), z23, z7);
        const __m512d z74 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654757), z23, z7);
        const __m512d z75 = _mm512_add_pd(z56, z45);
        const __m512d z76 = _mm512_fnmadd_pd(_mm512_set1_pd(0.92387953251128674), z75, z73);
        const __m512d z77 = _mm512_fmadd_pd(_mm512_set1_pd(0.92387953251128674), z75, z73);
        const __m512d z78 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654757), z31, z18);
        const __m512d z79 = _mm512_sub_pd(z55, z47);
        const __m512d z80 = _mm512_fnmadd_pd(_mm512_set1_pd(0.92387953251128674), z79, z78);
        const __m512d z81 = _mm512_fmadd_pd(_mm512_set1_pd(0.92387953251128674), z79, z78);
        const __m512d z83 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z80, 0x55), z76);
        _mm512_storeu_pd(&zout[2*((size_t)5*OLs + k)], z83);
        const __m512d z85 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z81, 0x55), z77);
        _mm512_storeu_pd(&zout[2*((size_t)13*OLs + k)], z85);
        const __m512d z86 = _mm512_sub_pd(z45, z56);
        const __m512d z87 = _mm512_sub_pd(z76, _mm512_xor_pd(_mm512_permute_pd(z80, 0x55), _M_IM));
        _mm512_storeu_pd(&zout[2*((size_t)11*OLs + k)], z87);
        const __m512d z88 = _mm512_fnmadd_pd(_mm512_set1_pd(0.70710678118654757), z31, z18);
        const __m512d z89 = _mm512_sub_pd(z77, _mm512_xor_pd(_mm512_permute_pd(z81, 0x55), _M_IM));
        _mm512_storeu_pd(&zout[2*((size_t)3*OLs + k)], z89);
        const __m512d z90 = _mm512_add_pd(z55, z47);
        const __m512d z91 = _mm512_add_pd(z68, z72);
        const __m512d z92 = _mm512_sub_pd(z68, z72);
        const __m512d z93 = _mm512_add_pd(z43, z53);
        const __m512d z94 = _mm512_sub_pd(z53, z43);
        const __m512d z95 = _mm512_sub_pd(z91, z93);
        _mm512_storeu_pd(&zout[2*((size_t)8*OLs + k)], z95);
        const __m512d z96 = _mm512_sub_pd(z92, _mm512_xor_pd(_mm512_permute_pd(z94, 0x55), _M_IM));
        _mm512_storeu_pd(&zout[2*((size_t)4*OLs + k)], z96);
        const __m512d z97 = _mm512_add_pd(z91, z93);
        _mm512_storeu_pd(&zout[2*((size_t)0*OLs + k)], z97);
        const __m512d z99 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z94, 0x55), z92);
        _mm512_storeu_pd(&zout[2*((size_t)12*OLs + k)], z99);
        const __m512d z100 = _mm512_fnmadd_pd(_mm512_set1_pd(0.92387953251128674), z90, z74);
        const __m512d z101 = _mm512_fmadd_pd(_mm512_set1_pd(0.92387953251128674), z90, z74);
        const __m512d z102 = _mm512_fnmadd_pd(_mm512_set1_pd(0.92387953251128674), z86, z88);
        const __m512d z103 = _mm512_fmadd_pd(_mm512_set1_pd(0.92387953251128674), z86, z88);
        const __m512d z105 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z102, 0x55), z100);
        _mm512_storeu_pd(&zout[2*((size_t)9*OLs + k)], z105);
        const __m512d z106 = _mm512_sub_pd(z101, _mm512_xor_pd(_mm512_permute_pd(z103, 0x55), _M_IM));
        _mm512_storeu_pd(&zout[2*((size_t)15*OLs + k)], z106);
        const __m512d z107 = _mm512_sub_pd(z100, _mm512_xor_pd(_mm512_permute_pd(z102, 0x55), _M_IM));
        _mm512_storeu_pd(&zout[2*((size_t)7*OLs + k)], z107);
        const __m512d z109 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z103, 0x55), z101);
        _mm512_storeu_pd(&zout[2*((size_t)1*OLs + k)], z109);
    }
    if (count - k == 3) {  /* 3 leftover complex: ONE k-masked zmm pass (policy.h L10) */
        const __mmask8 _tm = (__mmask8)((1u << (2u * (unsigned)(count - k))) - 1u);
        const double *twp = tw_re + (k / 4) * (size_t)240;
        const __m512d z2 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)0*Ls + k)]);
        const __m512d z24 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)1*Ls + k)]);
        const __m512d z16 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)2*Ls + k)]);
        const __m512d z46 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)3*Ls + k)]);
        const __m512d z4 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)4*Ls + k)]);
        const __m512d z30 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)5*Ls + k)]);
        const __m512d z14 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)6*Ls + k)]);
        const __m512d z41 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)7*Ls + k)]);
        const __m512d z0 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)8*Ls + k)]);
        const __m512d z28 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)9*Ls + k)]);
        const __m512d z12 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)10*Ls + k)]);
        const __m512d z38 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)11*Ls + k)]);
        const __m512d z6 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)12*Ls + k)]);
        const __m512d z26 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)13*Ls + k)]);
        const __m512d z10 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)14*Ls + k)]);
        const __m512d z36 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)15*Ls + k)]);
        const __m512d z1 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(_tm, &twp[112]), z0, _mm512_mul_pd(_mm512_maskz_loadu_pd(_tm, &twp[120]), _mm512_permute_pd(z0, 0x55)));
        const __m512d z3 = _mm512_add_pd(z2, z1);
        const __m512d z5 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(_tm, &twp[48]), z4, _mm512_mul_pd(_mm512_maskz_loadu_pd(_tm, &twp[56]), _mm512_permute_pd(z4, 0x55)));
        const __m512d z7 = _mm512_sub_pd(z2, z1);
        const __m512d z8 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(_tm, &twp[176]), z6, _mm512_mul_pd(_mm512_maskz_loadu_pd(_tm, &twp[184]), _mm512_permute_pd(z6, 0x55)));
        const __m512d z9 = _mm512_add_pd(z5, z8);
        const __m512d z11 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(_tm, &twp[208]), z10, _mm512_mul_pd(_mm512_maskz_loadu_pd(_tm, &twp[216]), _mm512_permute_pd(z10, 0x55)));
        const __m512d z13 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(_tm, &twp[144]), z12, _mm512_mul_pd(_mm512_maskz_loadu_pd(_tm, &twp[152]), _mm512_permute_pd(z12, 0x55)));
        const __m512d z15 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(_tm, &twp[80]), z14, _mm512_mul_pd(_mm512_maskz_loadu_pd(_tm, &twp[88]), _mm512_permute_pd(z14, 0x55)));
        const __m512d z17 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(_tm, &twp[16]), z16, _mm512_mul_pd(_mm512_maskz_loadu_pd(_tm, &twp[24]), _mm512_permute_pd(z16, 0x55)));
        const __m512d z18 = _mm512_sub_pd(z5, z8);
        const __m512d z19 = _mm512_add_pd(z15, z11);
        const __m512d z20 = _mm512_sub_pd(z11, z15);
        const __m512d z21 = _mm512_sub_pd(z17, z13);
        const __m512d z22 = _mm512_add_pd(z17, z13);
        const __m512d z23 = _mm512_add_pd(z20, z21);
        const __m512d z25 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(_tm, &twp[0]), z24, _mm512_mul_pd(_mm512_maskz_loadu_pd(_tm, &twp[8]), _mm512_permute_pd(z24, 0x55)));
        const __m512d z27 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(_tm, &twp[192]), z26, _mm512_mul_pd(_mm512_maskz_loadu_pd(_tm, &twp[200]), _mm512_permute_pd(z26, 0x55)));
        const __m512d z29 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(_tm, &twp[128]), z28, _mm512_mul_pd(_mm512_maskz_loadu_pd(_tm, &twp[136]), _mm512_permute_pd(z28, 0x55)));
        const __m512d z31 = _mm512_sub_pd(z20, z21);
        const __m512d z32 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(_tm, &twp[64]), z30, _mm512_mul_pd(_mm512_maskz_loadu_pd(_tm, &twp[72]), _mm512_permute_pd(z30, 0x55)));
        const __m512d z33 = _mm512_add_pd(z25, z29);
        const __m512d z34 = _mm512_sub_pd(z25, z29);
        const __m512d z35 = _mm512_sub_pd(z32, z27);
        const __m512d z37 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(_tm, &twp[224]), z36, _mm512_mul_pd(_mm512_maskz_loadu_pd(_tm, &twp[232]), _mm512_permute_pd(z36, 0x55)));
        const __m512d z39 = _mm512_add_pd(z27, z32);
        const __m512d z40 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(_tm, &twp[160]), z38, _mm512_mul_pd(_mm512_maskz_loadu_pd(_tm, &twp[168]), _mm512_permute_pd(z38, 0x55)));
        const __m512d z42 = _mm512_sub_pd(z33, z39);
        const __m512d z43 = _mm512_add_pd(z33, z39);
        const __m512d z44 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(_tm, &twp[96]), z41, _mm512_mul_pd(_mm512_maskz_loadu_pd(_tm, &twp[104]), _mm512_permute_pd(z41, 0x55)));
        const __m512d z45 = _mm512_fmadd_pd(_mm512_set1_pd(0.41421356237309503), z34, z35);
        const __m512d z47 = _mm512_fnmadd_pd(_mm512_set1_pd(0.41421356237309503), z35, z34);
        const __m512d z48 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(_tm, &twp[32]), z46, _mm512_mul_pd(_mm512_maskz_loadu_pd(_tm, &twp[40]), _mm512_permute_pd(z46, 0x55)));
        const __m512d z49 = _mm512_sub_pd(z37, z44);
        const __m512d z50 = _mm512_add_pd(z37, z44);
        const __m512d z51 = _mm512_add_pd(z40, z48);
        const __m512d z52 = _mm512_sub_pd(z40, z48);
        const __m512d z53 = _mm512_add_pd(z51, z50);
        const __m512d z54 = _mm512_sub_pd(z50, z51);
        const __m512d z55 = _mm512_fnmadd_pd(_mm512_set1_pd(0.41421356237309503), z52, z49);
        const __m512d z56 = _mm512_fmadd_pd(_mm512_set1_pd(0.41421356237309503), z49, z52);
        const __m512d z57 = _mm512_sub_pd(z54, z42);
        const __m512d z58 = _mm512_add_pd(z42, z54);
        const __m512d z59 = _mm512_sub_pd(z3, z9);
        const __m512d z60 = _mm512_fnmadd_pd(_mm512_set1_pd(0.70710678118654757), z58, z59);
        const __m512d z61 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654757), z58, z59);
        const __m512d z62 = _mm512_sub_pd(z19, z22);
        const __m512d z63 = _mm512_fnmadd_pd(_mm512_set1_pd(0.70710678118654757), z57, z62);
        const __m512d z64 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654757), z57, z62);
        const __m512d z66 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z63, 0x55), z60);
        const __m512d z67 = _mm512_sub_pd(z61, _mm512_xor_pd(_mm512_permute_pd(z64, 0x55), _M_IM));
        const __m512d z68 = _mm512_add_pd(z9, z3);
        const __m512d z69 = _mm512_sub_pd(z60, _mm512_xor_pd(_mm512_permute_pd(z63, 0x55), _M_IM));
        const __m512d z71 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z64, 0x55), z61);
        const __m512d z72 = _mm512_add_pd(z22, z19);
        const __m512d z73 = _mm512_fnmadd_pd(_mm512_set1_pd(0.70710678118654757), z23, z7);
        const __m512d z74 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654757), z23, z7);
        const __m512d z75 = _mm512_add_pd(z56, z45);
        const __m512d z76 = _mm512_fnmadd_pd(_mm512_set1_pd(0.92387953251128674), z75, z73);
        const __m512d z77 = _mm512_fmadd_pd(_mm512_set1_pd(0.92387953251128674), z75, z73);
        const __m512d z78 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654757), z31, z18);
        const __m512d z79 = _mm512_sub_pd(z55, z47);
        const __m512d z80 = _mm512_fnmadd_pd(_mm512_set1_pd(0.92387953251128674), z79, z78);
        const __m512d z81 = _mm512_fmadd_pd(_mm512_set1_pd(0.92387953251128674), z79, z78);
        const __m512d z83 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z80, 0x55), z76);
        const __m512d z85 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z81, 0x55), z77);
        const __m512d z86 = _mm512_sub_pd(z45, z56);
        const __m512d z87 = _mm512_sub_pd(z76, _mm512_xor_pd(_mm512_permute_pd(z80, 0x55), _M_IM));
        const __m512d z88 = _mm512_fnmadd_pd(_mm512_set1_pd(0.70710678118654757), z31, z18);
        const __m512d z89 = _mm512_sub_pd(z77, _mm512_xor_pd(_mm512_permute_pd(z81, 0x55), _M_IM));
        const __m512d z90 = _mm512_add_pd(z55, z47);
        const __m512d z91 = _mm512_add_pd(z68, z72);
        const __m512d z92 = _mm512_sub_pd(z68, z72);
        const __m512d z93 = _mm512_add_pd(z43, z53);
        const __m512d z94 = _mm512_sub_pd(z53, z43);
        const __m512d z95 = _mm512_sub_pd(z91, z93);
        const __m512d z96 = _mm512_sub_pd(z92, _mm512_xor_pd(_mm512_permute_pd(z94, 0x55), _M_IM));
        const __m512d z97 = _mm512_add_pd(z91, z93);
        const __m512d z99 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z94, 0x55), z92);
        const __m512d z100 = _mm512_fnmadd_pd(_mm512_set1_pd(0.92387953251128674), z90, z74);
        const __m512d z101 = _mm512_fmadd_pd(_mm512_set1_pd(0.92387953251128674), z90, z74);
        const __m512d z102 = _mm512_fnmadd_pd(_mm512_set1_pd(0.92387953251128674), z86, z88);
        const __m512d z103 = _mm512_fmadd_pd(_mm512_set1_pd(0.92387953251128674), z86, z88);
        const __m512d z105 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z102, 0x55), z100);
        const __m512d z106 = _mm512_sub_pd(z101, _mm512_xor_pd(_mm512_permute_pd(z103, 0x55), _M_IM));
        const __m512d z107 = _mm512_sub_pd(z100, _mm512_xor_pd(_mm512_permute_pd(z102, 0x55), _M_IM));
        const __m512d z109 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z103, 0x55), z101);
        _mm512_mask_storeu_pd(&zout[2*((size_t)0*OLs + k)], _tm, z97);
        _mm512_mask_storeu_pd(&zout[2*((size_t)1*OLs + k)], _tm, z109);
        _mm512_mask_storeu_pd(&zout[2*((size_t)2*OLs + k)], _tm, z67);
        _mm512_mask_storeu_pd(&zout[2*((size_t)3*OLs + k)], _tm, z89);
        _mm512_mask_storeu_pd(&zout[2*((size_t)4*OLs + k)], _tm, z96);
        _mm512_mask_storeu_pd(&zout[2*((size_t)5*OLs + k)], _tm, z83);
        _mm512_mask_storeu_pd(&zout[2*((size_t)6*OLs + k)], _tm, z66);
        _mm512_mask_storeu_pd(&zout[2*((size_t)7*OLs + k)], _tm, z107);
        _mm512_mask_storeu_pd(&zout[2*((size_t)8*OLs + k)], _tm, z95);
        _mm512_mask_storeu_pd(&zout[2*((size_t)9*OLs + k)], _tm, z105);
        _mm512_mask_storeu_pd(&zout[2*((size_t)10*OLs + k)], _tm, z69);
        _mm512_mask_storeu_pd(&zout[2*((size_t)11*OLs + k)], _tm, z87);
        _mm512_mask_storeu_pd(&zout[2*((size_t)12*OLs + k)], _tm, z99);
        _mm512_mask_storeu_pd(&zout[2*((size_t)13*OLs + k)], _tm, z85);
        _mm512_mask_storeu_pd(&zout[2*((size_t)14*OLs + k)], _tm, z71);
        _mm512_mask_storeu_pd(&zout[2*((size_t)15*OLs + k)], _tm, z106);
        k = count;
    }
    if (k + 2 <= count) {  /* ladder: ymm pass, 2 complex */
        const double *twp = tw_re + (k / 4) * (size_t)240 + 2 * (k % 4);
        const __m256d z2 = _mm256_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m256d z24 = _mm256_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m256d z16 = _mm256_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m256d z46 = _mm256_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m256d z4 = _mm256_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m256d z30 = _mm256_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m256d z14 = _mm256_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m256d z41 = _mm256_loadu_pd(&zin[2*((size_t)7*Ls + k)]);
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)8*Ls + k)]);
        const __m256d z28 = _mm256_loadu_pd(&zin[2*((size_t)9*Ls + k)]);
        const __m256d z12 = _mm256_loadu_pd(&zin[2*((size_t)10*Ls + k)]);
        const __m256d z38 = _mm256_loadu_pd(&zin[2*((size_t)11*Ls + k)]);
        const __m256d z6 = _mm256_loadu_pd(&zin[2*((size_t)12*Ls + k)]);
        const __m256d z26 = _mm256_loadu_pd(&zin[2*((size_t)13*Ls + k)]);
        const __m256d z10 = _mm256_loadu_pd(&zin[2*((size_t)14*Ls + k)]);
        const __m256d z36 = _mm256_loadu_pd(&zin[2*((size_t)15*Ls + k)]);
        const __m256d z1 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[112]), z0, _mm256_mul_pd(_mm256_loadu_pd(&twp[120]), _mm256_permute_pd(z0, 0x5)));
        const __m256d z3 = _mm256_add_pd(z2, z1);
        const __m256d z5 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[48]), z4, _mm256_mul_pd(_mm256_loadu_pd(&twp[56]), _mm256_permute_pd(z4, 0x5)));
        const __m256d z7 = _mm256_sub_pd(z2, z1);
        const __m256d z8 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[176]), z6, _mm256_mul_pd(_mm256_loadu_pd(&twp[184]), _mm256_permute_pd(z6, 0x5)));
        const __m256d z9 = _mm256_add_pd(z5, z8);
        const __m256d z11 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[208]), z10, _mm256_mul_pd(_mm256_loadu_pd(&twp[216]), _mm256_permute_pd(z10, 0x5)));
        const __m256d z13 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[144]), z12, _mm256_mul_pd(_mm256_loadu_pd(&twp[152]), _mm256_permute_pd(z12, 0x5)));
        const __m256d z15 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[80]), z14, _mm256_mul_pd(_mm256_loadu_pd(&twp[88]), _mm256_permute_pd(z14, 0x5)));
        const __m256d z17 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[16]), z16, _mm256_mul_pd(_mm256_loadu_pd(&twp[24]), _mm256_permute_pd(z16, 0x5)));
        const __m256d z18 = _mm256_sub_pd(z5, z8);
        const __m256d z19 = _mm256_add_pd(z15, z11);
        const __m256d z20 = _mm256_sub_pd(z11, z15);
        const __m256d z21 = _mm256_sub_pd(z17, z13);
        const __m256d z22 = _mm256_add_pd(z17, z13);
        const __m256d z23 = _mm256_add_pd(z20, z21);
        const __m256d z25 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[0]), z24, _mm256_mul_pd(_mm256_loadu_pd(&twp[8]), _mm256_permute_pd(z24, 0x5)));
        const __m256d z27 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[192]), z26, _mm256_mul_pd(_mm256_loadu_pd(&twp[200]), _mm256_permute_pd(z26, 0x5)));
        const __m256d z29 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[128]), z28, _mm256_mul_pd(_mm256_loadu_pd(&twp[136]), _mm256_permute_pd(z28, 0x5)));
        const __m256d z31 = _mm256_sub_pd(z20, z21);
        const __m256d z32 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[64]), z30, _mm256_mul_pd(_mm256_loadu_pd(&twp[72]), _mm256_permute_pd(z30, 0x5)));
        const __m256d z33 = _mm256_add_pd(z25, z29);
        const __m256d z34 = _mm256_sub_pd(z25, z29);
        const __m256d z35 = _mm256_sub_pd(z32, z27);
        const __m256d z37 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[224]), z36, _mm256_mul_pd(_mm256_loadu_pd(&twp[232]), _mm256_permute_pd(z36, 0x5)));
        const __m256d z39 = _mm256_add_pd(z27, z32);
        const __m256d z40 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[160]), z38, _mm256_mul_pd(_mm256_loadu_pd(&twp[168]), _mm256_permute_pd(z38, 0x5)));
        const __m256d z42 = _mm256_sub_pd(z33, z39);
        const __m256d z43 = _mm256_add_pd(z33, z39);
        const __m256d z44 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[96]), z41, _mm256_mul_pd(_mm256_loadu_pd(&twp[104]), _mm256_permute_pd(z41, 0x5)));
        const __m256d z45 = _mm256_fmadd_pd(_mm256_set1_pd(0.41421356237309503), z34, z35);
        const __m256d z47 = _mm256_fnmadd_pd(_mm256_set1_pd(0.41421356237309503), z35, z34);
        const __m256d z48 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[32]), z46, _mm256_mul_pd(_mm256_loadu_pd(&twp[40]), _mm256_permute_pd(z46, 0x5)));
        const __m256d z49 = _mm256_sub_pd(z37, z44);
        const __m256d z50 = _mm256_add_pd(z37, z44);
        const __m256d z51 = _mm256_add_pd(z40, z48);
        const __m256d z52 = _mm256_sub_pd(z40, z48);
        const __m256d z53 = _mm256_add_pd(z51, z50);
        const __m256d z54 = _mm256_sub_pd(z50, z51);
        const __m256d z55 = _mm256_fnmadd_pd(_mm256_set1_pd(0.41421356237309503), z52, z49);
        const __m256d z56 = _mm256_fmadd_pd(_mm256_set1_pd(0.41421356237309503), z49, z52);
        const __m256d z57 = _mm256_sub_pd(z54, z42);
        const __m256d z58 = _mm256_add_pd(z42, z54);
        const __m256d z59 = _mm256_sub_pd(z3, z9);
        const __m256d z60 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z58, z59);
        const __m256d z61 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z58, z59);
        const __m256d z62 = _mm256_sub_pd(z19, z22);
        const __m256d z63 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z57, z62);
        const __m256d z64 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z57, z62);
        const __m256d z66 = _mm256_fnmadd_pd(_ZW1_s, _mm256_permute_pd(z63, 0x5), z60);
        const __m256d z67 = _mm256_addsub_pd(z61, _mm256_permute_pd(z64, 0x5));
        const __m256d z68 = _mm256_add_pd(z9, z3);
        const __m256d z69 = _mm256_addsub_pd(z60, _mm256_permute_pd(z63, 0x5));
        const __m256d z71 = _mm256_fnmadd_pd(_ZW1_s, _mm256_permute_pd(z64, 0x5), z61);
        const __m256d z72 = _mm256_add_pd(z22, z19);
        const __m256d z73 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z23, z7);
        const __m256d z74 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z23, z7);
        const __m256d z75 = _mm256_add_pd(z56, z45);
        const __m256d z76 = _mm256_fnmadd_pd(_mm256_set1_pd(0.92387953251128674), z75, z73);
        const __m256d z77 = _mm256_fmadd_pd(_mm256_set1_pd(0.92387953251128674), z75, z73);
        const __m256d z78 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z31, z18);
        const __m256d z79 = _mm256_sub_pd(z55, z47);
        const __m256d z80 = _mm256_fnmadd_pd(_mm256_set1_pd(0.92387953251128674), z79, z78);
        const __m256d z81 = _mm256_fmadd_pd(_mm256_set1_pd(0.92387953251128674), z79, z78);
        const __m256d z83 = _mm256_fnmadd_pd(_ZW1_s, _mm256_permute_pd(z80, 0x5), z76);
        const __m256d z85 = _mm256_fnmadd_pd(_ZW1_s, _mm256_permute_pd(z81, 0x5), z77);
        const __m256d z86 = _mm256_sub_pd(z45, z56);
        const __m256d z87 = _mm256_addsub_pd(z76, _mm256_permute_pd(z80, 0x5));
        const __m256d z88 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z31, z18);
        const __m256d z89 = _mm256_addsub_pd(z77, _mm256_permute_pd(z81, 0x5));
        const __m256d z90 = _mm256_add_pd(z55, z47);
        const __m256d z91 = _mm256_add_pd(z68, z72);
        const __m256d z92 = _mm256_sub_pd(z68, z72);
        const __m256d z93 = _mm256_add_pd(z43, z53);
        const __m256d z94 = _mm256_sub_pd(z53, z43);
        const __m256d z95 = _mm256_sub_pd(z91, z93);
        const __m256d z96 = _mm256_addsub_pd(z92, _mm256_permute_pd(z94, 0x5));
        const __m256d z97 = _mm256_add_pd(z91, z93);
        const __m256d z99 = _mm256_fnmadd_pd(_ZW1_s, _mm256_permute_pd(z94, 0x5), z92);
        const __m256d z100 = _mm256_fnmadd_pd(_mm256_set1_pd(0.92387953251128674), z90, z74);
        const __m256d z101 = _mm256_fmadd_pd(_mm256_set1_pd(0.92387953251128674), z90, z74);
        const __m256d z102 = _mm256_fnmadd_pd(_mm256_set1_pd(0.92387953251128674), z86, z88);
        const __m256d z103 = _mm256_fmadd_pd(_mm256_set1_pd(0.92387953251128674), z86, z88);
        const __m256d z105 = _mm256_fnmadd_pd(_ZW1_s, _mm256_permute_pd(z102, 0x5), z100);
        const __m256d z106 = _mm256_addsub_pd(z101, _mm256_permute_pd(z103, 0x5));
        const __m256d z107 = _mm256_addsub_pd(z100, _mm256_permute_pd(z102, 0x5));
        const __m256d z109 = _mm256_fnmadd_pd(_ZW1_s, _mm256_permute_pd(z103, 0x5), z101);
        _mm_storeu_pd(&zout[2*((size_t)0*OLs + k)], _mm256_castpd256_pd128(z97)); _mm_storeu_pd(&zout[2*((size_t)0*OLs + k)] + 2, _mm256_extractf128_pd(z97, 1));
        _mm_storeu_pd(&zout[2*((size_t)1*OLs + k)], _mm256_castpd256_pd128(z109)); _mm_storeu_pd(&zout[2*((size_t)1*OLs + k)] + 2, _mm256_extractf128_pd(z109, 1));
        _mm_storeu_pd(&zout[2*((size_t)2*OLs + k)], _mm256_castpd256_pd128(z67)); _mm_storeu_pd(&zout[2*((size_t)2*OLs + k)] + 2, _mm256_extractf128_pd(z67, 1));
        _mm_storeu_pd(&zout[2*((size_t)3*OLs + k)], _mm256_castpd256_pd128(z89)); _mm_storeu_pd(&zout[2*((size_t)3*OLs + k)] + 2, _mm256_extractf128_pd(z89, 1));
        _mm_storeu_pd(&zout[2*((size_t)4*OLs + k)], _mm256_castpd256_pd128(z96)); _mm_storeu_pd(&zout[2*((size_t)4*OLs + k)] + 2, _mm256_extractf128_pd(z96, 1));
        _mm_storeu_pd(&zout[2*((size_t)5*OLs + k)], _mm256_castpd256_pd128(z83)); _mm_storeu_pd(&zout[2*((size_t)5*OLs + k)] + 2, _mm256_extractf128_pd(z83, 1));
        _mm_storeu_pd(&zout[2*((size_t)6*OLs + k)], _mm256_castpd256_pd128(z66)); _mm_storeu_pd(&zout[2*((size_t)6*OLs + k)] + 2, _mm256_extractf128_pd(z66, 1));
        _mm_storeu_pd(&zout[2*((size_t)7*OLs + k)], _mm256_castpd256_pd128(z107)); _mm_storeu_pd(&zout[2*((size_t)7*OLs + k)] + 2, _mm256_extractf128_pd(z107, 1));
        _mm_storeu_pd(&zout[2*((size_t)8*OLs + k)], _mm256_castpd256_pd128(z95)); _mm_storeu_pd(&zout[2*((size_t)8*OLs + k)] + 2, _mm256_extractf128_pd(z95, 1));
        _mm_storeu_pd(&zout[2*((size_t)9*OLs + k)], _mm256_castpd256_pd128(z105)); _mm_storeu_pd(&zout[2*((size_t)9*OLs + k)] + 2, _mm256_extractf128_pd(z105, 1));
        _mm_storeu_pd(&zout[2*((size_t)10*OLs + k)], _mm256_castpd256_pd128(z69)); _mm_storeu_pd(&zout[2*((size_t)10*OLs + k)] + 2, _mm256_extractf128_pd(z69, 1));
        _mm_storeu_pd(&zout[2*((size_t)11*OLs + k)], _mm256_castpd256_pd128(z87)); _mm_storeu_pd(&zout[2*((size_t)11*OLs + k)] + 2, _mm256_extractf128_pd(z87, 1));
        _mm_storeu_pd(&zout[2*((size_t)12*OLs + k)], _mm256_castpd256_pd128(z99)); _mm_storeu_pd(&zout[2*((size_t)12*OLs + k)] + 2, _mm256_extractf128_pd(z99, 1));
        _mm_storeu_pd(&zout[2*((size_t)13*OLs + k)], _mm256_castpd256_pd128(z85)); _mm_storeu_pd(&zout[2*((size_t)13*OLs + k)] + 2, _mm256_extractf128_pd(z85, 1));
        _mm_storeu_pd(&zout[2*((size_t)14*OLs + k)], _mm256_castpd256_pd128(z71)); _mm_storeu_pd(&zout[2*((size_t)14*OLs + k)] + 2, _mm256_extractf128_pd(z71, 1));
        _mm_storeu_pd(&zout[2*((size_t)15*OLs + k)], _mm256_castpd256_pd128(z106)); _mm_storeu_pd(&zout[2*((size_t)15*OLs + k)] + 2, _mm256_extractf128_pd(z106, 1));
        k += 2;
    }
    if (k < count) {  /* ladder: xmm pass, 1 complex */
        const double *twp = tw_re + (k / 4) * (size_t)240 + 2 * (k % 4);
        const __m128d z2 = _mm_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m128d z24 = _mm_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m128d z16 = _mm_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m128d z46 = _mm_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m128d z4 = _mm_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m128d z30 = _mm_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m128d z14 = _mm_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m128d z41 = _mm_loadu_pd(&zin[2*((size_t)7*Ls + k)]);
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)8*Ls + k)]);
        const __m128d z28 = _mm_loadu_pd(&zin[2*((size_t)9*Ls + k)]);
        const __m128d z12 = _mm_loadu_pd(&zin[2*((size_t)10*Ls + k)]);
        const __m128d z38 = _mm_loadu_pd(&zin[2*((size_t)11*Ls + k)]);
        const __m128d z6 = _mm_loadu_pd(&zin[2*((size_t)12*Ls + k)]);
        const __m128d z26 = _mm_loadu_pd(&zin[2*((size_t)13*Ls + k)]);
        const __m128d z10 = _mm_loadu_pd(&zin[2*((size_t)14*Ls + k)]);
        const __m128d z36 = _mm_loadu_pd(&zin[2*((size_t)15*Ls + k)]);
        const __m128d z1 = _mm_fmadd_pd(_mm_loadu_pd(&twp[112]), z0, _mm_mul_pd(_mm_loadu_pd(&twp[120]), _mm_permute_pd(z0, 0x1)));
        const __m128d z3 = _mm_add_pd(z2, z1);
        const __m128d z5 = _mm_fmadd_pd(_mm_loadu_pd(&twp[48]), z4, _mm_mul_pd(_mm_loadu_pd(&twp[56]), _mm_permute_pd(z4, 0x1)));
        const __m128d z7 = _mm_sub_pd(z2, z1);
        const __m128d z8 = _mm_fmadd_pd(_mm_loadu_pd(&twp[176]), z6, _mm_mul_pd(_mm_loadu_pd(&twp[184]), _mm_permute_pd(z6, 0x1)));
        const __m128d z9 = _mm_add_pd(z5, z8);
        const __m128d z11 = _mm_fmadd_pd(_mm_loadu_pd(&twp[208]), z10, _mm_mul_pd(_mm_loadu_pd(&twp[216]), _mm_permute_pd(z10, 0x1)));
        const __m128d z13 = _mm_fmadd_pd(_mm_loadu_pd(&twp[144]), z12, _mm_mul_pd(_mm_loadu_pd(&twp[152]), _mm_permute_pd(z12, 0x1)));
        const __m128d z15 = _mm_fmadd_pd(_mm_loadu_pd(&twp[80]), z14, _mm_mul_pd(_mm_loadu_pd(&twp[88]), _mm_permute_pd(z14, 0x1)));
        const __m128d z17 = _mm_fmadd_pd(_mm_loadu_pd(&twp[16]), z16, _mm_mul_pd(_mm_loadu_pd(&twp[24]), _mm_permute_pd(z16, 0x1)));
        const __m128d z18 = _mm_sub_pd(z5, z8);
        const __m128d z19 = _mm_add_pd(z15, z11);
        const __m128d z20 = _mm_sub_pd(z11, z15);
        const __m128d z21 = _mm_sub_pd(z17, z13);
        const __m128d z22 = _mm_add_pd(z17, z13);
        const __m128d z23 = _mm_add_pd(z20, z21);
        const __m128d z25 = _mm_fmadd_pd(_mm_loadu_pd(&twp[0]), z24, _mm_mul_pd(_mm_loadu_pd(&twp[8]), _mm_permute_pd(z24, 0x1)));
        const __m128d z27 = _mm_fmadd_pd(_mm_loadu_pd(&twp[192]), z26, _mm_mul_pd(_mm_loadu_pd(&twp[200]), _mm_permute_pd(z26, 0x1)));
        const __m128d z29 = _mm_fmadd_pd(_mm_loadu_pd(&twp[128]), z28, _mm_mul_pd(_mm_loadu_pd(&twp[136]), _mm_permute_pd(z28, 0x1)));
        const __m128d z31 = _mm_sub_pd(z20, z21);
        const __m128d z32 = _mm_fmadd_pd(_mm_loadu_pd(&twp[64]), z30, _mm_mul_pd(_mm_loadu_pd(&twp[72]), _mm_permute_pd(z30, 0x1)));
        const __m128d z33 = _mm_add_pd(z25, z29);
        const __m128d z34 = _mm_sub_pd(z25, z29);
        const __m128d z35 = _mm_sub_pd(z32, z27);
        const __m128d z37 = _mm_fmadd_pd(_mm_loadu_pd(&twp[224]), z36, _mm_mul_pd(_mm_loadu_pd(&twp[232]), _mm_permute_pd(z36, 0x1)));
        const __m128d z39 = _mm_add_pd(z27, z32);
        const __m128d z40 = _mm_fmadd_pd(_mm_loadu_pd(&twp[160]), z38, _mm_mul_pd(_mm_loadu_pd(&twp[168]), _mm_permute_pd(z38, 0x1)));
        const __m128d z42 = _mm_sub_pd(z33, z39);
        const __m128d z43 = _mm_add_pd(z33, z39);
        const __m128d z44 = _mm_fmadd_pd(_mm_loadu_pd(&twp[96]), z41, _mm_mul_pd(_mm_loadu_pd(&twp[104]), _mm_permute_pd(z41, 0x1)));
        const __m128d z45 = _mm_fmadd_pd(_mm_set1_pd(0.41421356237309503), z34, z35);
        const __m128d z47 = _mm_fnmadd_pd(_mm_set1_pd(0.41421356237309503), z35, z34);
        const __m128d z48 = _mm_fmadd_pd(_mm_loadu_pd(&twp[32]), z46, _mm_mul_pd(_mm_loadu_pd(&twp[40]), _mm_permute_pd(z46, 0x1)));
        const __m128d z49 = _mm_sub_pd(z37, z44);
        const __m128d z50 = _mm_add_pd(z37, z44);
        const __m128d z51 = _mm_add_pd(z40, z48);
        const __m128d z52 = _mm_sub_pd(z40, z48);
        const __m128d z53 = _mm_add_pd(z51, z50);
        const __m128d z54 = _mm_sub_pd(z50, z51);
        const __m128d z55 = _mm_fnmadd_pd(_mm_set1_pd(0.41421356237309503), z52, z49);
        const __m128d z56 = _mm_fmadd_pd(_mm_set1_pd(0.41421356237309503), z49, z52);
        const __m128d z57 = _mm_sub_pd(z54, z42);
        const __m128d z58 = _mm_add_pd(z42, z54);
        const __m128d z59 = _mm_sub_pd(z3, z9);
        const __m128d z60 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z58, z59);
        const __m128d z61 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z58, z59);
        const __m128d z62 = _mm_sub_pd(z19, z22);
        const __m128d z63 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z57, z62);
        const __m128d z64 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z57, z62);
        const __m128d z66 = _mm_fnmadd_pd(_ZW2_s, _mm_permute_pd(z63, 0x1), z60);
        const __m128d z67 = _mm_addsub_pd(z61, _mm_permute_pd(z64, 0x1));
        const __m128d z68 = _mm_add_pd(z9, z3);
        const __m128d z69 = _mm_addsub_pd(z60, _mm_permute_pd(z63, 0x1));
        const __m128d z71 = _mm_fnmadd_pd(_ZW2_s, _mm_permute_pd(z64, 0x1), z61);
        const __m128d z72 = _mm_add_pd(z22, z19);
        const __m128d z73 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z23, z7);
        const __m128d z74 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z23, z7);
        const __m128d z75 = _mm_add_pd(z56, z45);
        const __m128d z76 = _mm_fnmadd_pd(_mm_set1_pd(0.92387953251128674), z75, z73);
        const __m128d z77 = _mm_fmadd_pd(_mm_set1_pd(0.92387953251128674), z75, z73);
        const __m128d z78 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z31, z18);
        const __m128d z79 = _mm_sub_pd(z55, z47);
        const __m128d z80 = _mm_fnmadd_pd(_mm_set1_pd(0.92387953251128674), z79, z78);
        const __m128d z81 = _mm_fmadd_pd(_mm_set1_pd(0.92387953251128674), z79, z78);
        const __m128d z83 = _mm_fnmadd_pd(_ZW2_s, _mm_permute_pd(z80, 0x1), z76);
        const __m128d z85 = _mm_fnmadd_pd(_ZW2_s, _mm_permute_pd(z81, 0x1), z77);
        const __m128d z86 = _mm_sub_pd(z45, z56);
        const __m128d z87 = _mm_addsub_pd(z76, _mm_permute_pd(z80, 0x1));
        const __m128d z88 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z31, z18);
        const __m128d z89 = _mm_addsub_pd(z77, _mm_permute_pd(z81, 0x1));
        const __m128d z90 = _mm_add_pd(z55, z47);
        const __m128d z91 = _mm_add_pd(z68, z72);
        const __m128d z92 = _mm_sub_pd(z68, z72);
        const __m128d z93 = _mm_add_pd(z43, z53);
        const __m128d z94 = _mm_sub_pd(z53, z43);
        const __m128d z95 = _mm_sub_pd(z91, z93);
        const __m128d z96 = _mm_addsub_pd(z92, _mm_permute_pd(z94, 0x1));
        const __m128d z97 = _mm_add_pd(z91, z93);
        const __m128d z99 = _mm_fnmadd_pd(_ZW2_s, _mm_permute_pd(z94, 0x1), z92);
        const __m128d z100 = _mm_fnmadd_pd(_mm_set1_pd(0.92387953251128674), z90, z74);
        const __m128d z101 = _mm_fmadd_pd(_mm_set1_pd(0.92387953251128674), z90, z74);
        const __m128d z102 = _mm_fnmadd_pd(_mm_set1_pd(0.92387953251128674), z86, z88);
        const __m128d z103 = _mm_fmadd_pd(_mm_set1_pd(0.92387953251128674), z86, z88);
        const __m128d z105 = _mm_fnmadd_pd(_ZW2_s, _mm_permute_pd(z102, 0x1), z100);
        const __m128d z106 = _mm_addsub_pd(z101, _mm_permute_pd(z103, 0x1));
        const __m128d z107 = _mm_addsub_pd(z100, _mm_permute_pd(z102, 0x1));
        const __m128d z109 = _mm_fnmadd_pd(_ZW2_s, _mm_permute_pd(z103, 0x1), z101);
        _mm_storeu_pd(&zout[2*((size_t)0*OLs + k)], z97);
        _mm_storeu_pd(&zout[2*((size_t)1*OLs + k)], z109);
        _mm_storeu_pd(&zout[2*((size_t)2*OLs + k)], z67);
        _mm_storeu_pd(&zout[2*((size_t)3*OLs + k)], z89);
        _mm_storeu_pd(&zout[2*((size_t)4*OLs + k)], z96);
        _mm_storeu_pd(&zout[2*((size_t)5*OLs + k)], z83);
        _mm_storeu_pd(&zout[2*((size_t)6*OLs + k)], z66);
        _mm_storeu_pd(&zout[2*((size_t)7*OLs + k)], z107);
        _mm_storeu_pd(&zout[2*((size_t)8*OLs + k)], z95);
        _mm_storeu_pd(&zout[2*((size_t)9*OLs + k)], z105);
        _mm_storeu_pd(&zout[2*((size_t)10*OLs + k)], z69);
        _mm_storeu_pd(&zout[2*((size_t)11*OLs + k)], z87);
        _mm_storeu_pd(&zout[2*((size_t)12*OLs + k)], z99);
        _mm_storeu_pd(&zout[2*((size_t)13*OLs + k)], z85);
        _mm_storeu_pd(&zout[2*((size_t)14*OLs + k)], z71);
        _mm_storeu_pd(&zout[2*((size_t)15*OLs + k)], z106);
    }
}
